import importlib
import ipaddress
import json
import os
import shutil
import socket
import uuid
from pathlib import Path

import pytest

import zmx_optics3d  # noqa: F401  NUMBA_CACHE_DIR 기본값을 numba보다 먼저 설정

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "tests" / "data"
REFERENCE_DIR = REPO_ROOT / "tests" / "reference"
RUN_LIBRARY_ENV = "ZMX_OPTICS3D_RUN_LIBRARY"
REALDATA_RELEASE_ENV = "ZMX_OPTICS3D_REALDATA_RELEASE"
REALDATA_FOLDER = ("zmx_optics3d", "v012_realdata")  # %LOCALAPPDATA% 아래 실데이터 승인 meta·산출물 폴더(v0.12 §2)
# 실데이터 산출물 폴더를 바꾼다(절대 경로, 같은 경로 검사) — v0.17 한 번짜리 square·ring 비교가 v0.16 사본을 덮지 않게(critic M1)
REALDATA_OUT_ENV = "ZMX_OPTICS3D_REALDATA_OUT"
# 127.0.0.1 합성 서버(http.server)에 붙는 모듈. 이 밖의 테스트는 루프백도 막는다 (M4 리뷰 L11)
LOCAL_SERVER_MODULES = frozenset({"test_vendor_fetch", "test_thorlabs_downloader"})
REAL_SETTINGS_MARKER = "real_settings"  # hermetic_settings 자동 적용을 끄는 표시(사용자 설정 경로 자체를 보는 시험)


def pytest_addoption(parser):
    parser.addoption(
        "--library",
        action="store_true",
        default=False,
        help="library 마커(실제 벤더 라이브러리 데이터) 테스트를 수집한다",
    )
    parser.addoption(
        "--efl-release",
        action="store_true",
        default=False,
        help="EFL 전수 대조(test_library_efl_crosscheck) 릴리스 실행: 기준선·오버라이드 CSV가 없으면 skip이 아니라 실패 "
             "(ZMX_OPTICS3D_EFL_RELEASE=1과 같다)",
    )
    parser.addoption(
        "--realdata-release",
        action="store_true",
        default=False,
        help="실물 4f 실데이터 재분석(test_library_fourf_realdata) 릴리스 실행: 아카이브·부품·문서가 없으면 skip이 아니라 실패 "
             "(ZMX_OPTICS3D_REALDATA_RELEASE=1과 같다, --library 필요)",
    )


def _library_requested(config) -> bool:
    return config.getoption("--library") or os.environ.get(RUN_LIBRARY_ENV) == "1"


def realdata_release(config) -> bool:
    """실데이터 릴리스 실행인가(`--realdata-release` 또는 ZMX_OPTICS3D_REALDATA_RELEASE=1)."""
    return config.getoption("--realdata-release") or os.environ.get(REALDATA_RELEASE_ENV) == "1"


def pytest_collection_modifyitems(config, items):
    # library 항목은 명시 요청이 없으면 선택 해제한다 — 기본 게이트에 들어가지 않고 skip으로도 세지 않는다
    if _library_requested(config):
        return
    kept, deselected = [], []
    for item in items:
        (deselected if item.get_closest_marker("library") else kept).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


class NetworkBlocked(AssertionError):
    """테스트가 네트워크에 붙으려 했다. OSError가 아니라서 코드의 네트워크 오류 처리에 삼켜지지 않는다."""


def _is_loopback(host) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(str(host).split("%", 1)[0]).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _no_network(request, monkeypatch):
    """모든 테스트의 소켓 연결·이름 풀이를 막는다(게이트 네트워크 0회, M4 리뷰 L11).

    `LOCAL_SERVER_MODULES`만 루프백(127.0.0.1·::1·localhost)을 쓸 수 있다. 하위 프로세스(PowerShell 다운로더)는
    이 파이썬 프로세스 밖이라 막지 못한다 — 그 테스트는 `-BaseUrl`로 합성 서버만 가리킨다.
    """
    allow_loopback = request.module.__name__.rpartition(".")[2] in LOCAL_SERVER_MODULES

    def check(host, what):
        if not (allow_loopback and _is_loopback(host)):
            raise NetworkBlocked(f"{request.node.nodeid}: 네트워크 {what} 시도 ({host!r}) — 테스트는 네트워크를 쓰지 않는다")

    real_connect, real_connect_ex, real_getaddrinfo = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo

    def connect(self, address):
        check(address[0] if isinstance(address, tuple) else address, "연결")
        return real_connect(self, address)

    def connect_ex(self, address):
        check(address[0] if isinstance(address, tuple) else address, "연결")
        return real_connect_ex(self, address)

    def getaddrinfo(host, *args, **kwargs):
        if host is not None:
            check(host.decode() if isinstance(host, bytes) else host, "이름 풀이")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def _require(module: str, extra: str):
    # 게이트 환경(.[viz,app,dev,cad])에는 반드시 있어야 하므로 없으면 skip이 아니라 fail
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        pytest.fail(f"{module}를 import할 수 없다 — `pip install -e .[{extra}]` 필요: {exc}", pytrace=False)


@pytest.fixture(scope="session")
def ocp():
    """cadquery-ocp(`cad` extra). 없으면 실패한다."""
    return _require("OCP", "cad")


@pytest.fixture(scope="session")
def fcl():
    """python-fcl(`dev` extra, 간섭 검사 테스트 oracle). 없으면 실패한다."""
    return _require("fcl", "dev")


@pytest.fixture(scope="session")
def library_root() -> Path:
    """설정의 library_root. --library로 요청했는데 경로가 없으면 실패한다."""
    from zmx_optics3d.io.settings import load_settings

    root = load_settings().library_path
    if not root.is_dir():
        pytest.fail(f"library_root가 없다: {root}", pytrace=False)
    return root


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return DATA_DIR


@pytest.fixture
def hermetic_settings(request, tmp_path_factory, monkeypatch):
    """사용자 설정 대신 tmp settings.json(`library_root=<tmp>`, `glass_catalogs=[]`)을 읽게 한다 → 그 경로(시험이 고쳐 써도 된다).

    설정 파일이 없으면 기본값을 쓰는데 `io/default_settings.json`의 `library_root`가 실제 라이브러리이고 그 `_materials`에 AGF가 있다 —
    CLI가 설정 AGF를 기본으로 읽으므로(v0.11.1) 결과가 사용자 환경에 따라 바뀌지 않게 막는다. library 항목에는 아무것도 하지 않는다."""
    if request.node.get_closest_marker("library") or request.node.get_closest_marker(REAL_SETTINGS_MARKER):
        return None
    root = tmp_path_factory.mktemp("hermetic_library")
    path = root / "settings.json"
    path.write_text(json.dumps({"library_root": str(root), "glass_catalogs": []}), encoding="utf-8")
    monkeypatch.setattr("zmx_optics3d.io.settings.user_settings_path", lambda: path)
    return path


def pytest_configure(config):
    config.addinivalue_line("markers", f"{REAL_SETTINGS_MARKER}: hermetic_settings 자동 적용을 끈다(사용자 설정 경로 자체를 시험)")
    if realdata_release(config) and not _library_requested(config):  # library 항목이 모두 빠져 0개 수집으로 통과하지 않게(플랜 R9)
        raise pytest.UsageError("--realdata-release(ZMX_OPTICS3D_REALDATA_RELEASE=1)에는 --library(또는 ZMX_OPTICS3D_RUN_LIBRARY=1)가 필요하다")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """단계별 결과를 항목에 남긴다(`realdata_meta`가 실패한 시험의 meta를 지우지 않으려고 본다)."""
    outcome = yield
    report = outcome.get_result()
    setattr(item, f"rep_{report.when}", report)


def check_realdata_path(path, user_meta_dir, repo_root=REPO_ROOT) -> Path:
    """실데이터 승인 meta·산출물 경로 검사(v0.12 §2, R6): 사용자 meta_dir와 같거나 그 아래, 저장소 아래, 경로에 OneDrive가 있으면
    ValueError. 확인한 절대 경로를 돌려준다."""
    resolved = Path(os.path.abspath(path))
    for root, what in ((user_meta_dir, "사용자 meta_dir"), (repo_root, "저장소")):
        root = Path(os.path.abspath(root))
        if resolved == root or root in resolved.parents:
            raise ValueError(f"실데이터 경로가 {what}({root}) 안에 있음: {resolved}")
    if "onedrive" in str(resolved).lower():
        raise ValueError(f"실데이터 경로에 OneDrive가 있음: {resolved}")
    return resolved


def _realdata_root() -> Path:
    if os.environ.get(REALDATA_OUT_ENV):
        return Path(os.environ[REALDATA_OUT_ENV])
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        pytest.fail("LOCALAPPDATA가 없다 — 실데이터 산출물 폴더를 정할 수 없다", pytrace=False)
    return Path(local).joinpath(*REALDATA_FOLDER)


def _user_meta_dir() -> Path:
    from zmx_optics3d.io.settings import load_settings

    return load_settings().meta_dir


@pytest.fixture(scope="session")
def realdata_out() -> Path:
    """실데이터 산출물 폴더 `%LOCALAPPDATA%\\zmx_optics3d\\v012_realdata`(저장소·OneDrive·사용자 meta 밖, 지우지 않는다).
    `ZMX_OPTICS3D_REALDATA_OUT`(REALDATA_OUT_ENV)가 있으면 그 폴더(같은 경로 검사)."""
    root = _realdata_root()
    try:
        check_realdata_path(root, _user_meta_dir())
    except ValueError as error:
        pytest.fail(str(error), pytrace=False)
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def realdata_meta(request, realdata_out) -> Path:
    """시험마다 새 승인 meta `<realdata_out>/meta_<uuid>`. 통과하면 지우고, 실패하면 남기고 경로를 출력한다."""
    meta = realdata_out / f"meta_{uuid.uuid4().hex}"
    try:
        check_realdata_path(meta, _user_meta_dir())
    except ValueError as error:
        pytest.fail(str(error), pytrace=False)
    meta.mkdir()
    yield meta
    failed = any(getattr(getattr(request.node, f"rep_{when}", None), "failed", False) for when in ("setup", "call"))
    if failed:
        print(f"실데이터 meta를 남김(시험 실패): {meta}")
    else:
        shutil.rmtree(meta)


@pytest.fixture(autouse=True)
def _hermetic_by_default(request):
    """library가 아닌 모든 항목은 `hermetic_settings`를 쓴다(v0.11.1 리뷰 M4) — CLI가 설정 AGF를 기본으로 읽으므로 사용자 환경과 분리.
    v09/v010 핀 파일은 고치지 않는다. 끄려면 `@pytest.mark.real_settings`."""
    if not (request.node.get_closest_marker("library") or request.node.get_closest_marker(REAL_SETTINGS_MARKER)):
        request.getfixturevalue("hermetic_settings")


@pytest.fixture(scope="session")
def reference_dir() -> Path:
    return REFERENCE_DIR
