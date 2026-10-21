import dataclasses
import importlib.util
import json
import tomllib
from pathlib import Path
from typing import get_args

import pytest
import yaml

from optray.contracts.glass_types import GLASS_DB_COMMIT, DispersionFormula, GlassRecord
from optray.glass.formulas import refractive_index

ROOT = Path(__file__).parents[3]
SCRIPT = ROOT / "scripts" / "glassdb" / "other_organic_lightpath_crystran.py"
PARTS = ROOT / "data" / "glass" / "parts" / "other_organic_lightpath_crystran.json"
TOL = tomllib.loads((ROOT / "tests" / "data" / "ac_constants.toml").read_text(encoding="utf-8"))["ac04"][
    "tol_abs_index"
]
CATALOGS = {"LIGHTPATH", "CRYSTRAN", "CORNING", "OTHER", "ORGANIC", "GLASS"}
NOA61_NORLAND = "other/optical adhesives/NOA-61/nk/Norland.yml"
BD2 = "specs/lightpath/infrared/BD-2.yml"


def load_script():
    spec = importlib.util.spec_from_file_location("other_organic_lightpath_crystran", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def raw_data() -> Path:
    data = load_script().default_raw() / "database" / "data"
    if not data.is_dir():
        pytest.fail(f"유리 DB 원본이 없다: {data} — scripts/fetch_glass_db.py를 먼저 실행한다")
    return data


@pytest.fixture
def entries() -> list[dict]:
    if not PARTS.is_file():
        pytest.fail(f"변환 결과가 없다: {PARTS} — scripts/glassdb/other_organic_lightpath_crystran.py를 실행한다")
    return json.loads(PARTS.read_text(encoding="utf-8"))


def by_db_path(entries: list[dict], db_path: str) -> dict:
    matches = [e for e in entries if e["record"]["db_path"] == db_path]
    assert len(matches) == 1, db_path
    return matches[0]


def test_schema_valid(entries):
    fields = {f.name for f in dataclasses.fields(GlassRecord)}
    formulas = set(get_args(DispersionFormula))
    seen = set()
    for entry in entries:
        assert set(entry) == {"record", "provenance"}
        record = entry["record"]
        assert set(record) == fields
        assert record["catalog"] in CATALOGS
        assert record["formula"] in formulas
        assert record["db_path"] not in seen
        seen.add(record["db_path"])
        lo, hi = record["wl_range_um"]
        assert 0 < lo < hi
        assert entry["provenance"] == {
            "db_commit": GLASS_DB_COMMIT,
            "db_path": f"database/data/{record['db_path']}",
            "license": "CC0-1.0",
        }
        if record["formula"].startswith("tabulated"):
            assert not record["coefficients"]
            wls = [row[0] for row in record["tabulated"]]
            assert wls == sorted(wls)
            assert (wls[0], wls[-1]) == (lo, hi)
            assert all(row[1] > 0 for row in record["tabulated"])
        else:
            assert record["coefficients"]
            assert not record["tabulated"]


def test_required_entries_present(entries):
    paths = {e["record"]["db_path"] for e in entries}
    assert BD2 in paths
    assert "specs/lightpath/infrared/BD6.yml" in paths
    assert "specs/lightpath/infrared/BDNL4.yml" in paths
    assert NOA61_NORLAND in paths
    assert "other/optical adhesives/NOA-61/nk/Joseph.yml" in paths
    pmma = [p for p in paths if p.startswith("organic/(C5H8O2)n - poly(methyl methacrylate)/")]
    assert pmma


def test_formula_record_matches_independent_evaluation(entries, raw_data):
    record = GlassRecord(**by_db_path(entries, NOA61_NORLAND)["record"])
    block = yaml.safe_load((raw_data / NOA61_NORLAND).read_text(encoding="utf-8"))["DATA"][0]
    c = [float(x) for x in block["coefficients"].split()]
    lam = 0.6328
    # formula 5: n = c0 + c1 λ^c2 + c3 λ^c4 + ...
    expected = c[0] + sum(c[i] * lam ** c[i + 1] for i in range(1, len(c) - 1, 2))
    assert abs(refractive_index(record, lam) - expected) <= TOL


def test_tabulated_record_matches_raw_table_point(entries, raw_data):
    record = GlassRecord(**by_db_path(entries, BD2)["record"])
    block = yaml.safe_load((raw_data / BD2).read_text(encoding="utf-8"))["DATA"][0]
    row = next(line.split() for line in block["data"].splitlines() if line.split()[0] == "3")
    assert abs(refractive_index(record, 3.0) - float(row[1])) <= TOL


def test_rerun_is_byte_identical(tmp_path, raw_data):
    script = load_script()
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    assert script.main(["--out", str(first)]) == 0
    assert script.main(["--out", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() == PARTS.read_bytes()
