"""VITRON glass DB conversion: schema, formula evaluation, and deterministic output."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from optray.contracts.glass_types import GLASS_DB_COMMIT, GlassRecord
from optray.glass.formulas import refractive_index

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "glassdb" / "vitron.py"
PARTS = REPO / "data" / "glass" / "parts" / "vitron.json"
RAW_SUBDIR = Path("database") / "data" / "specs" / "vitron" / "infrared"
RECORD_FIELDS = [f.name for f in dataclasses.fields(GlassRecord)]


def _load() -> list[dict]:
    if not PARTS.is_file():
        pytest.fail(f"변환 결과가 없다: {PARTS} — scripts/glassdb/vitron.py를 실행한다")
    return json.loads(PARTS.read_text(encoding="utf-8"))


def _raw_dir() -> Path:
    env = os.environ.get("OPTRAY_GLASSDB_RAW")
    raw = Path(env) if env else Path(os.environ["LOCALAPPDATA"]) / "optray" / "glassdb-raw" / GLASS_DB_COMMIT[:8]
    path = raw / RAW_SUBDIR
    if not path.is_dir():
        pytest.fail(f"유리 DB 원본이 없다: {path} — scripts/fetch_glass_db.py를 먼저 실행한다")
    return path


def _glass(record: dict) -> GlassRecord:
    """JSON lists back to the tuple fields of GlassRecord."""
    return GlassRecord(
        **{
            **record,
            "coefficients": tuple(record["coefficients"]),
            "wl_range_um": tuple(record["wl_range_um"]),
            "tabulated": tuple(tuple(p) for p in record["tabulated"]),
        }
    )


def _formula1(c: list[float], wl_um: float) -> float:
    """Independent refractiveindex.info formula 1: n^2 = 1 + c0 + sum c[i] wl^2 / (wl^2 - c[i+1]^2)."""
    n2 = 1.0 + c[0]
    for i in range(1, len(c) - 1, 2):
        n2 += c[i] * wl_um**2 / (wl_um**2 - c[i + 1] ** 2)
    return n2**0.5


def test_schema_matches_glass_record_and_provenance():
    items = _load()
    names = [item["record"]["name"] for item in items]
    assert names == ["IG2", "IG3", "IG4", "IG5", "IG6"]
    for item in items:
        assert set(item) == {"record", "provenance"}
        record = item["record"]
        assert list(record) == RECORD_FIELDS, record["name"]
        glass = _glass(record)
        assert glass.catalog == "VITRON"
        assert glass.db_path == f"specs/vitron/infrared/{glass.name}.yml"
        assert glass.formula == "formula 1", glass.name
        assert glass.wl_range_um == (1.0, 12.0), glass.name
        assert len(glass.coefficients) == 5 and glass.tabulated == ()
        assert glass.birefringent is False
        assert item["provenance"] == {
            "db_commit": GLASS_DB_COMMIT,
            "db_path": f"database/data/{glass.db_path}",
            "license": "CC0-1.0",
        }


def test_ig6_matches_independent_formula1_from_raw_yaml():
    record = _glass(next(item["record"] for item in _load() if item["record"]["name"] == "IG6"))
    raw = yaml.safe_load((_raw_dir() / "IG6.yml").read_text(encoding="utf-8"))
    block = next(e for e in raw["DATA"] if e["type"] == "formula 1")
    c = [float(x) for x in str(block["coefficients"]).split()]
    for wl in (1.0, 2.0, 4.0, 8.0, 10.6, 12.0):
        expected = _formula1(c, wl)
        assert abs(refractive_index(record, wl) - expected) < 1e-5, wl
    assert 2.5 < refractive_index(record, 10.6) < 2.9  # chalcogenide IG6 (As40Se60), n ~ 2.78 at 10.6 um


def test_rerun_is_byte_identical(tmp_path: Path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    for out in (first, second):
        subprocess.run(
            [sys.executable, str(SCRIPT), "--out", str(out)],
            check=True,
            cwd=REPO,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() == PARTS.read_bytes(), "committed vitron.json is stale; rerun the script"
