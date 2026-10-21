"""refractiveindex.info-database 고정 커밋을 공유 읽기 전용 캐시로 내려받는다.

대상 폴더: $OPTRAY_GLASSDB_RAW, 없으면 %LOCALAPPDATA%/optray/glassdb-raw/<short-commit>.
이미 유효한 캐시(FETCH_INFO.json의 커밋 일치 + 폴더 구조 확인)가 있으면 아무것도 하지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = "polyanskiy/refractiveindex.info-database"
COMMIT = "c5c2f188e848453def5970e347399d653df2ffc2"
URL = f"https://codeload.github.com/{REPO}/zip/{COMMIT}"
LICENSE_ID = "CC0-1.0"
REQUIRED_DIRS = ("main", "glass", "specs", "other", "organic")
KEEP_TOP = ("LICENSE", "README")  # 최상위 파일 접두어
SHORT = COMMIT[:8]


class FetchError(RuntimeError):
    pass


def default_target() -> Path:
    env = os.environ.get("OPTRAY_GLASSDB_RAW")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        raise FetchError("LOCALAPPDATA가 없다. OPTRAY_GLASSDB_RAW로 대상 폴더를 지정하라.")
    return Path(base) / "optray" / "glassdb-raw" / SHORT


def is_valid_cache(target: Path) -> bool:
    info = target / "FETCH_INFO.json"
    try:
        data = json.loads(info.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if data.get("commit") != COMMIT:
        return False
    db = target / "database"
    return (db / "catalog-nk.yml").is_file() and all(
        (db / "data" / d).is_dir() for d in REQUIRED_DIRS
    )


def download(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=120) as resp:
            return resp.read()
    except (urllib.error.URLError, OSError) as exc:
        raise FetchError(f"다운로드 실패(오프라인이거나 접근 불가): {url}: {exc}") from exc


def extract(blob: bytes, target: Path) -> int:
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        comment = zf.comment.decode("ascii", "replace").strip()
        top = zf.namelist()[0].split("/", 1)[0]
        if comment != COMMIT or not top.endswith(COMMIT):
            raise FetchError(f"커밋 불일치: zip comment={comment!r}, top={top!r}, 기대={COMMIT}")
        count = 0
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel = member.filename.split("/", 1)[1]
            if not (rel.startswith("database/") or rel.startswith(KEEP_TOP)):
                continue
            dest = target / rel
            if target.resolve() not in dest.resolve().parents:
                raise FetchError(f"경로 탈출 거부: {member.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
            count += 1
    return count


def fetch(target: Path) -> Path:
    if is_valid_cache(target):
        print(f"이미 유효함: {target}")
        return target
    blob = download(URL)
    sha = hashlib.sha256(blob).hexdigest()
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    try:
        count = extract(blob, target)
        db = target / "database"
        missing = [d for d in REQUIRED_DIRS if not (db / "data" / d).is_dir()]
        if missing or not (db / "catalog-nk.yml").is_file():
            raise FetchError(f"레이아웃 불일치: 없는 항목 {missing or 'catalog-nk.yml'}")
        info = {
            "repo": REPO,
            "commit": COMMIT,
            "url": URL,
            "license": LICENSE_ID,
            "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "archive_sha256": sha,
            "archive_bytes": len(blob),
            "file_count": count,
        }
        (target / "FETCH_INFO.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise
    print(f"완료: {count}개 파일 -> {target}")
    return target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=Path, help="대상 폴더(기본: OPTRAY_GLASSDB_RAW 또는 LOCALAPPDATA)")
    args = ap.parse_args(argv)
    try:
        fetch(args.target or default_target())
    except FetchError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
