"""Numba JIT 캐시 폴더를 커널 소스 전체의 해시로 가른다 (패키지 루트 공통 모듈: 서브패키지를 import하지 않는다).

왜 필요한가 — numba `cache=True`는 **정의한 파일 하나**의 수정 시각·크기로만 캐시를 무효화한다. 그런데
커널은 다른 모듈의 `@kernel`을 인라인하고 다른 모듈의 상수를 컴파일 시점에 굳힌다. 그래서 `intersect.py`만
바뀌면 `step.py`의 캐시된 `step_one_ray`는 옛 `intersect` 논리를 그대로 돌린다 — 업데이트 뒤 조용히 틀린
물리가 나온다(v0.7 M2 R1 뒤 실제로 겪었다).

해결: 캐시 폴더를 `<기준>/<키 16자>`로 둔다. 키 = sha256(커널 소스 집합 + numba·Python 버전). 커널 소스
집합은 `jitconfig`를 쓰는 모듈 전부와, 그 모듈들이 import하는 패키지 모듈의 **추이 폐포**다(상수를 가져오는
`scene/compile.py`·`trace/eventlog.py` 등도 포함된다). 어느 하나가 바뀌면 새 폴더에 처음부터 컴파일한다.
import 없이 소스 글자로만 읽으므로 numba보다 먼저 부를 수 있다.

오래된 키 폴더(`KEEP_DAYS` 동안 안 쓴 것)는 지운다. 지금 키 폴더는 쓸 때마다 수정 시각을 갱신한다 — 다른
작업 트리가 다른 소스로 같은 기준 폴더를 써도 서로의 캐시를 지우지 않는다.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import time
from pathlib import Path

PACKAGE = "zmx_optics3d"
PACKAGE_DIR = Path(__file__).resolve().parent
KEY_LENGTH = 16
KEY_PATTERN = re.compile(rf"^[0-9a-f]{{{KEY_LENGTH}}}$")
KEEP_DAYS = 30
_JIT_MARKER = f"{PACKAGE}.jitconfig"


def default_root() -> Path:
    """기준 폴더: OneDrive 동기화를 피해 %LOCALAPPDATA% 아래."""
    return Path(os.environ.get("LOCALAPPDATA", os.path.expanduser("~"))) / PACKAGE / "numba_cache"


def _module_name(package_dir: Path, path: Path) -> tuple[str, bool]:
    parts = [package_dir.name, *path.relative_to(package_dir).with_suffix("").parts]
    if parts[-1] == "__init__":
        return ".".join(parts[:-1]), True
    return ".".join(parts), False


_IMPORT = re.compile(rb"^import[ \t]+([^\r\n#]+)", re.MULTILINE)
_FROM = re.compile(rb"^from[ \t]+(\.*)([\w.]*)[ \t]+import[ \t]+(\([^)]*\)|[^\r\n#]+)", re.MULTILINE)


def _imports(source: bytes, module: str, is_package: bool):
    """모듈 수준(0열) import가 가리키는 이름들(점 표기, 절대). `from a import b`는 a와 a.b를 모두 낸다.

    AST 대신 0열 정규식을 쓴다 — 패키지 import 때마다 도는데 AST 파싱은 0.1 s가 넘는다. 함수 안의 지연
    import와 `if TYPE_CHECKING:` 블록은 커널 전역을 바꾸지 않으므로 빠지는 것이 맞다.
    """
    for match in _IMPORT.finditer(source):
        for alias in match.group(1).decode().split(","):
            yield alias.split(" as ")[0].strip()
    for match in _FROM.finditer(source):
        level = len(match.group(1))
        name = match.group(2).decode()
        if level == 0:
            base = name
        else:
            anchor = module.split(".") if is_package else module.split(".")[:-1]
            anchor = anchor[: len(anchor) - (level - 1)]
            base = ".".join(anchor + ([name] if name else []))
        yield base
        names = re.sub(r"#[^\n]*", "", match.group(3).decode())  # 괄호 안 줄 끝 주석
        for alias in names.strip("() \t\r\n").split(","):
            alias = alias.split(" as ")[0].strip()
            if alias:
                yield f"{base}.{alias}"


def kernel_sources(package_dir: Path = PACKAGE_DIR) -> list[Path]:
    """커널 소스 집합: jitconfig를 import하는 모듈 + jitconfig 자신 + 그들이 import하는 패키지 모듈의 추이 폐포.

    패키지 모듈을 import할 때 실행되는 상위 패키지 `__init__.py`도 넣는다. 정렬된 경로 목록을 돌려준다.
    """
    package = package_dir.name
    files = {}
    for path in package_dir.rglob("*.py"):
        name, is_package = _module_name(package_dir, path)
        files[name] = (path, is_package)
    source = {name: path.read_bytes() for name, (path, _) in files.items()}

    def deps(name):
        found = set()
        for imported in _imports(source[name], name, files[name][1]):
            parts = imported.split(".")
            for n in range(1, len(parts) + 1):  # 실행되는 상위 패키지까지 (상대 import도 절대 이름이다)
                if ".".join(parts[:n]) in files:
                    found.add(".".join(parts[:n]))
        return found

    jit = f"{package}.jitconfig"
    marker = b"jitconfig"
    todo = [name for name in files if name == jit or (marker in source[name] and jit in deps(name))]
    seen = set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        todo.extend(deps(name) - seen)
    return sorted((files[name][0] for name in seen), key=lambda p: p.relative_to(package_dir).as_posix())


def _numba_version() -> str:
    try:
        from importlib.metadata import version

        return version("numba")
    except Exception:  # pragma: no cover - 설치 메타데이터가 없는 환경
        return "unknown"


def cache_key(package_dir: Path = PACKAGE_DIR) -> str:
    """커널 소스 집합(상대 경로 + 내용)과 numba·Python 버전의 sha256 앞 16자. 경로·import 순서와 무관하다."""
    digest = hashlib.sha256()
    digest.update(f"numba={_numba_version()};python={sys.version_info[:3]}\n".encode())
    for path in kernel_sources(package_dir):
        digest.update(path.relative_to(package_dir).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()[:KEY_LENGTH]


def prune(root: Path, keep: str, days: float = KEEP_DAYS) -> list[Path]:
    """`root` 아래 키 모양 폴더 중 `keep`이 아니고 `days`일 넘게 안 쓴 것을 지운다. 지운 폴더 목록."""
    removed = []
    cutoff = time.time() - days * 86400.0
    try:
        entries = list(root.iterdir())
    except OSError:
        return removed
    for entry in entries:
        if entry.name == keep or not KEY_PATTERN.match(entry.name):
            continue
        try:
            if entry.is_dir() and entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry)
                removed.append(entry)
        except OSError:  # 다른 프로세스가 쓰는 중 등 — 다음 기회에
            continue
    return removed


def configure(environ=os.environ) -> Path:
    """NUMBA_CACHE_DIR를 `<기준>/<키>`로 정하고 그 경로를 돌려준다. numba import 전에 부른다.

    기준은 이미 설정된 NUMBA_CACHE_DIR(마지막 칸이 이미 이 키면 그대로 둔다 — 자식 프로세스가 물려받은 경우),
    없으면 `default_root()`다.
    """
    key = cache_key()
    preset = environ.get("NUMBA_CACHE_DIR")
    if preset and Path(preset).name == key:
        target = Path(preset)
    else:
        root = Path(preset) if preset else default_root()
        target = root / key
    environ["NUMBA_CACHE_DIR"] = str(target)
    numba = sys.modules.get("numba")
    if numba is not None:  # numba가 먼저 import됐으면 환경 변수는 이미 읽혔다 — 설정값을 직접 바꾼다
        numba.config.CACHE_DIR = str(target)
    try:
        target.mkdir(parents=True, exist_ok=True)
        os.utime(target)
        prune(target.parent, key)
    except OSError:  # 캐시 폴더를 못 만들어도 numba가 알아서 대체 위치를 쓴다
        pass
    return target
