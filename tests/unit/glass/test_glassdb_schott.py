import dataclasses
import importlib.util
import json
import tomllib
from pathlib import Path

import pytest

from optray.contracts.glass_types import GLASS_DB_COMMIT, GlassRecord
from optray.glass.formulas import refractive_index

_SPEC = importlib.util.spec_from_file_location(
    "glassdb_schott", Path(__file__).parents[3] / "scripts" / "glassdb" / "schott.py"
)
schott = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(schott)

DATA = Path(__file__).parents[2] / "data"
OUT = DATA.parent.parent / "data" / "glass" / "parts" / "schott.json"
AC04 = tomllib.loads((DATA / "ac_constants.toml").read_text(encoding="utf-8"))["ac04"]
RECORD_FIELDS = {f.name for f in dataclasses.fields(GlassRecord)}
ALLOWED_FORMULAS = set(schott.FORMULA_TYPES | schott.TABULATED_TYPES)


@pytest.fixture(scope="module")
def parts() -> list[dict]:
    return json.loads(OUT.read_text(encoding="utf-8"))


def _by_name(parts: list[dict], name: str) -> GlassRecord:
    matches = [GlassRecord(**p["record"]) for p in parts if p["record"]["name"] == name]
    assert len(matches) == 1, f"{name} 항목이 {len(matches)}개다"
    return matches[0]


def test_schema(parts):
    assert parts, "schott.json이 비어 있다"
    db_paths = [p["record"]["db_path"] for p in parts]
    assert db_paths == sorted(db_paths), "db_path 순서로 정렬되어 있지 않다"
    assert len(set(db_paths)) == len(db_paths)
    for p in parts:
        assert set(p) == {"record", "provenance"}
        rec = p["record"]
        assert set(rec) == RECORD_FIELDS
        assert rec["catalog"] == "SCHOTT"
        assert rec["formula"] in ALLOWED_FORMULAS
        assert rec["birefringent"] is False
        lo, hi = rec["wl_range_um"]
        assert 0 < lo <= hi  # DURAN is a one-row table, so its range is a single wavelength
        if rec["formula"] in schott.FORMULA_TYPES:
            assert len(rec["coefficients"]) >= 1
            assert rec["tabulated"] == []
        else:
            assert rec["coefficients"] == []
            assert rec["tabulated"][0][0] == lo and rec["tabulated"][-1][0] == hi
        prov = p["provenance"]
        assert prov == {
            "db_commit": GLASS_DB_COMMIT,
            "db_path": f"database/data/{rec['db_path']}",
            "license": "CC0-1.0",
        }
        GlassRecord(**rec)


def test_nbk7_present_and_nd(parts):
    record = _by_name(parts, "N-BK7")
    assert record.db_path == "specs/schott/optical/N-BK7.yml"
    nd = refractive_index(record, AC04["lambda_d_um"])
    assert nd == pytest.approx(AC04["catalog_values"]["N-BK7_nd"], abs=AC04["tol_abs_index"])


def test_first_usable_entry_wins_and_k_is_ignored(tmp_path):
    data = [
        {"type": "tabulated k", "data": "0.4 1e-8\n0.5 1e-8\n"},
        {"type": "formula 2", "wavelength_range": "0.3 2.5", "coefficients": "0 1.0 0.01 0.2 0.02 1.0 100"},
        {"type": "tabulated n2", "data": "0.4 1e-20\n"},
        {"type": "tabulated nk", "data": "0.4 1.5 0.001\n0.6 1.4 0.002\n"},
    ]
    warnings: list[str] = []
    record = schott.parse_entry("X", "specs/schott/optical/X.yml", data, warnings)
    assert record.formula == "formula 2"
    assert record.coefficients == (0.0, 1.0, 0.01, 0.2, 0.02, 1.0, 100.0)
    assert record.wl_range_um == (0.3, 2.5)
    assert len(warnings) == 1


def test_tabulated_nk_keeps_n_column_and_ends_define_range():
    data = [{"type": "tabulated nk", "data": "0.4 1.5 0.001\n0.6 1.4 0.002\n"}]
    record = schott.parse_entry("X", "specs/schott/optical/X.yml", data, [])
    assert record.tabulated == ((0.4, 1.5), (0.6, 1.4))
    assert record.wl_range_um == (0.4, 0.6)


def test_material_without_usable_entry_is_absent():
    data = [{"type": "tabulated k", "data": "0.4 1e-8\n"}, {"type": "tabulated n2", "data": "0.4 1e-20\n"}]
    assert schott.parse_entry("X", "specs/schott/optical/X.yml", data, []) is None


def test_rerun_is_byte_identical(tmp_path):
    out = tmp_path / "schott.json"
    assert schott.main(["--out", str(out)]) == 0
    first = out.read_bytes()
    assert schott.main(["--out", str(out)]) == 0
    assert out.read_bytes() == first
    assert first == OUT.read_bytes(), "커밋된 schott.json이 스크립트 출력과 다르다"
