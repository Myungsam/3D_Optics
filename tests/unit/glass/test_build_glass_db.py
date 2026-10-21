"""scripts/build_glass_db.py: deterministic merge of parts/*.json + supplement.yaml."""

from __future__ import annotations

import importlib.util
import json
import shutil

import pytest

from optray.config import repo_root
from optray.contracts.glass_types import GlassRecord
from optray.glass.catalog import GlassCatalog

_SPEC = importlib.util.spec_from_file_location("build_glass_db", repo_root() / "scripts" / "build_glass_db.py")
build_glass_db = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build_glass_db)

GLASS_DIR = repo_root() / "data" / "glass"
COMMITTED = GLASS_DIR / "glass_db.json"


def _key(row: dict) -> tuple[str, str]:
    return (row["record"]["catalog"], row["record"]["name"])


def test_build_is_deterministic():
    a = build_glass_db.render(build_glass_db.build(GLASS_DIR))
    b = build_glass_db.render(build_glass_db.build(GLASS_DIR))
    assert a == b


def test_sorted():
    rows = build_glass_db.build(GLASS_DIR)
    keys = [build_glass_db._sort_key(r) for r in rows]
    assert keys == sorted(keys)


def test_no_duplicate_catalog_name():
    rows = json.loads(COMMITTED.read_text(encoding="utf-8"))
    keys = [_key(r) for r in rows]
    assert len(keys) == len(set(keys))


def test_every_parts_record_present():
    committed = {_key(r): r for r in json.loads(COMMITTED.read_text(encoding="utf-8"))}
    parts = build_glass_db.load_parts(GLASS_DIR)
    assert len(parts) > 1000
    for row in parts:
        assert committed[_key(row)] == row


def test_supplement_included():
    committed = {_key(r): r for r in json.loads(COMMITTED.read_text(encoding="utf-8"))}
    row = committed[("LIGHTPATH", "ECO550")]
    assert row["record"]["formula"] == "tabulated n"
    assert row["record"]["tabulated"][0] == [0.365, 1.633]
    assert row["provenance"]["source_url"].startswith("https://")


def test_committed_is_up_to_date():
    assert build_glass_db.main(["--check"]) == 0


def test_check_detects_stale(tmp_path):
    shutil.copytree(GLASS_DIR / "parts", tmp_path / "parts")
    shutil.copy(GLASS_DIR / "supplement.yaml", tmp_path / "supplement.yaml")
    (tmp_path / "glass_db.json").write_text("[]\n", encoding="utf-8")
    assert build_glass_db.main(["--check", "--glass-dir", str(tmp_path)]) == 1
    assert build_glass_db.main(["--glass-dir", str(tmp_path)]) == 0
    assert build_glass_db.main(["--check", "--glass-dir", str(tmp_path)]) == 0


def test_duplicate_detected(tmp_path):
    (tmp_path / "parts").mkdir()
    row = json.loads((GLASS_DIR / "parts" / "schott.json").read_text(encoding="utf-8"))[0]
    for n in ("a", "b"):
        (tmp_path / "parts" / f"{n}.json").write_text(json.dumps([row]), encoding="utf-8")
    with pytest.raises(ValueError, match="중복"):
        build_glass_db.build(tmp_path)


def test_n_bk7_nd_round_trip():
    rows = json.loads(COMMITTED.read_text(encoding="utf-8"))
    records = [
        GlassRecord(
            **{
                **r["record"],
                "coefficients": tuple(r["record"]["coefficients"]),
                "wl_range_um": tuple(r["record"]["wl_range_um"]),
                "tabulated": tuple(tuple(p) for p in r["record"]["tabulated"]),
            }
        )
        for r in rows
    ]
    catalog = GlassCatalog(lambda: records, [])
    nd = catalog.index(catalog.resolve("N-BK7"), 0.5875618)
    assert nd == pytest.approx(1.5168, abs=2e-4)


def test_committed_glass_db_is_fresh_and_backs_the_default_provider():
    """The committed DB equals a rebuild, and default_glass_provider reads it with the supplement step intact."""
    import subprocess
    import sys

    from optray.glass.catalog import default_glass_provider

    proc = subprocess.run(
        [sys.executable, str(repo_root() / "scripts" / "build_glass_db.py"), "--check"], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    res = default_glass_provider().resolve("ECO550", gcat=("LIGHTPATH",))
    assert res.step.name == "SUPPLEMENT"


def test_glass_db_provider_resolves_like_parts_and_supplement(tmp_path):
    """The built DB and the raw parts + supplement give identical resolutions (I2 R1 LOW-11)."""
    import tomllib

    from optray.glass.catalog import default_glass_provider

    raw = tmp_path / "glass"
    shutil.copytree(GLASS_DIR, raw, ignore=shutil.ignore_patterns("glass_db.json"))
    db, parts = default_glass_provider(GLASS_DIR), default_glass_provider(raw)
    aliases = tomllib.loads((GLASS_DIR / "aliases.toml").read_text(encoding="utf-8"))
    names = sorted({a["name"] for a in aliases["alias"] if not a.get("wildcard")})
    names += ["N-BK7", "SF10", "CAF2", "ECO550", "BAF2", "D-ZK3M", "PTFE", "MIRROR"]
    for gcat in [(), ("SCHOTT",), ("INFRARED",), ("CDGM", "SCHOTT"), ("MISC",), ("LIGHTPATH",)]:
        for name in names:
            a, b = db.resolve(name, gcat=gcat), parts.resolve(name, gcat=gcat)
            key_a = (a.step, a.match_type, a.record.db_path if a.record else None, a.warnings)
            key_b = (b.step, b.match_type, b.record.db_path if b.record else None, b.warnings)
            assert key_a == key_b, (name, gcat)


def test_glass_db_rejects_unknown_origin(tmp_path):
    from optray.glass.catalog import default_glass_provider

    root = tmp_path / "glass"
    shutil.copytree(GLASS_DIR, root)
    rows = json.loads((root / "glass_db.json").read_text(encoding="utf-8"))
    rows[0]["origin"] = "mystery"
    (root / "glass_db.json").write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="origin"):
        default_glass_provider(root)
