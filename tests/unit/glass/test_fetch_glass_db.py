import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "fetch_glass_db", Path(__file__).parents[3] / "scripts" / "fetch_glass_db.py"
)
fetch_glass_db = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch_glass_db)


@pytest.fixture
def cache() -> Path:
    path = fetch_glass_db.default_target()
    if not fetch_glass_db.is_valid_cache(path):
        pytest.fail(
            f"유리 DB 캐시가 없다: {path} — scripts/fetch_glass_db.py를 먼저 실행한다"
        )
    return path


def test_fetch_info_schema(cache):
    info = json.loads((cache / "FETCH_INFO.json").read_text(encoding="utf-8"))
    assert info["commit"] == fetch_glass_db.COMMIT
    assert info["license"] == "CC0-1.0"
    assert info["url"] == fetch_glass_db.URL
    assert len(info["archive_sha256"]) == 64
    assert info["file_count"] > 1000
    assert info["fetched_utc"].endswith("Z")


def test_layout(cache):
    db = cache / "database"
    assert (db / "catalog-nk.yml").is_file()
    for d in fetch_glass_db.REQUIRED_DIRS:
        assert (db / "data" / d).is_dir()


def test_idempotent_no_network(cache, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("유효한 캐시가 있으면 다운로드하면 안 된다")

    monkeypatch.setattr(fetch_glass_db, "download", boom)
    before = (cache / "FETCH_INFO.json").read_bytes()
    assert fetch_glass_db.fetch(cache) == cache
    assert (cache / "FETCH_INFO.json").read_bytes() == before


def test_offline_fails_clearly(tmp_path, monkeypatch):
    def offline(*a, **k):
        raise fetch_glass_db.FetchError("오프라인")

    monkeypatch.setattr(fetch_glass_db, "download", offline)
    target = tmp_path / "raw"
    with pytest.raises(fetch_glass_db.FetchError):
        fetch_glass_db.fetch(target)
    assert fetch_glass_db.main(["--target", str(target)]) == 1
    assert not target.exists()
