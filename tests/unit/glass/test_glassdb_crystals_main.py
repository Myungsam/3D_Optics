import importlib.util
import json
import math
from pathlib import Path

import pytest
import yaml

from optray.contracts.glass_types import GlassRangeError, GlassRecord
from optray.glass.formulas import refractive_index

_ROOT = Path(__file__).parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "crystals_main", _ROOT / "scripts" / "glassdb" / "crystals_main.py"
)
crystals_main = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(crystals_main)

PARTS = _ROOT / "data" / "glass" / "parts" / "crystals_main.json"
LAMBDA_D = 0.5875618

REQUIRED = [
    "SiO2-Malitson",
    "CaF2-Malitson",
    "BaF2-Malitson",
    "MgF2-Dodge-o",
    "MgF2-Dodge-e",
    "Al2O3-Malitson-o",
    "Al2O3-Malitson-e",
    "ZnSe-Connolly",
    "ZnS-Debenham",
    "Ge-Burnett",
    "Si-Salzberg",
    "SiO2-Ghosh-o",
    "SiO2-Ghosh-e",
]
BIREFRINGENT = {
    "MgF2-Dodge-o",
    "MgF2-Dodge-e",
    "Al2O3-Malitson-o",
    "Al2O3-Malitson-e",
    "SiO2-Ghosh-o",
    "SiO2-Ghosh-e",
}


@pytest.fixture(scope="module")
def raw_db() -> Path:
    path = crystals_main.default_raw() / "database"
    if not (path / "data" / "main").is_dir():
        pytest.fail(f"유리 DB 캐시가 없다: {path} — scripts/fetch_glass_db.py를 먼저 실행한다")
    return path


@pytest.fixture(scope="module")
def records() -> dict[str, dict]:
    assert PARTS.is_file(), f"{PARTS} 없음: scripts/glassdb/crystals_main.py를 실행한다"
    data = json.loads(PARTS.read_text(encoding="utf-8"))
    return {r["record"]["name"]: r["record"] for r in data}


def _to_record(d: dict) -> GlassRecord:
    return GlassRecord(
        name=d["name"],
        catalog=d["catalog"],
        db_path=d["db_path"],
        formula=d["formula"],
        coefficients=tuple(d["coefficients"]),
        wl_range_um=tuple(d["wl_range_um"]),
        tabulated=tuple(tuple(p) for p in d["tabulated"]),
        birefringent=d["birefringent"],
    )


def test_schema(records):
    fields = set(GlassRecord.__dataclass_fields__)
    rows = json.loads(PARTS.read_text(encoding="utf-8"))
    names = [r["record"]["name"] for r in rows]
    for r in rows:
        assert set(r) == {"record", "provenance"}
        assert set(r["provenance"]) == {"db_commit", "db_path", "license"}
        assert r["provenance"]["db_path"] == "database/data/" + r["record"]["db_path"]
    assert len(names) == len(set(names))
    for d in records.values():
        assert set(d) == fields
        assert d["catalog"] == "MAIN"
        assert d["name"] == d["db_path"].split("/")[1] + "-" + Path(d["db_path"]).stem
        assert d["db_path"].startswith("main/") and d["db_path"].endswith(".yml")
        lo, hi = d["wl_range_um"]
        assert 0 < lo < hi
        assert d["formula"] in crystals_main.USABLE_TYPES
        _to_record(d)  # 생성 가능


def test_required_materials_present(records):
    for name in REQUIRED:
        assert name in records, name
    assert any(n.startswith("Si-") for n in records)
    assert any(n.startswith("Ge-") for n in records)


def test_birefringent_flags(records):
    for name, d in records.items():
        assert d["birefringent"] == (name in BIREFRINGENT), name


def test_sio2_malitson_matches_independent_sellmeier(records):
    d = records["SiO2-Malitson"]
    c = d["coefficients"]
    assert d["formula"] == "formula 1" and c[0] == 0.0
    l2 = LAMBDA_D**2
    n2m1 = c[0] + sum(b * l2 / (l2 - p**2) for b, p in zip(c[1::2], c[2::2], strict=True))
    n_indep = math.sqrt(1.0 + n2m1)
    assert refractive_index(_to_record(d), LAMBDA_D) == pytest.approx(n_indep, abs=1e-12)
    assert abs(n_indep - 1.45846) < 1e-5


def test_sio2_malitson_matches_raw_yaml(records, raw_db):
    doc = yaml.safe_load((raw_db / "data" / "main" / "SiO2" / "nk" / "Malitson.yml").read_text(encoding="utf-8"))
    entry = doc["DATA"][0]
    assert records["SiO2-Malitson"]["coefficients"] == [float(x) for x in entry["coefficients"].split()]
    assert records["SiO2-Malitson"]["wl_range_um"] == [float(x) for x in entry["wavelength_range"].split()]


@pytest.mark.parametrize("name", ["BaF2-Querry", "Ge-Li-293K", "Si-Li-293K"])
def test_tabulated_range_from_table(records, raw_db, name):
    d = records[name]
    assert d["formula"] in ("tabulated n", "tabulated nk")
    assert d["coefficients"] == []
    table = d["tabulated"]
    assert len(table) > 5
    assert d["wl_range_um"] == [table[0][0], table[-1][0]]
    assert all(len(p) == 2 for p in table)
    assert [p[0] for p in table] == sorted(p[0] for p in table)
    # 원본 YAML의 첫/마지막 줄과 일치 (nk의 k 열은 버려졌다)
    rel = d["db_path"]
    doc = yaml.safe_load((raw_db / "data" / rel).read_text(encoding="utf-8"))
    lines = [ln.split() for ln in doc["DATA"][0]["data"].splitlines() if ln.strip()]
    assert d["wl_range_um"] == [float(lines[0][0]), float(lines[-1][0])]
    rec = _to_record(d)
    assert refractive_index(rec, table[2][0]) == pytest.approx(table[2][1], abs=1e-12)
    with pytest.raises(GlassRangeError):
        refractive_index(rec, d["wl_range_um"][1] * 1.01)


def test_every_record_evaluates_inside_range(records):
    for d in records.values():
        rec = _to_record(d)
        lo, hi = d["wl_range_um"]
        n = refractive_index(rec, (lo + hi) / 2)
        assert 1.2 < n < 4.5, d["name"]


def test_formula_entries_match_raw(records, raw_db):
    for d in records.values():
        if d["formula"].startswith("tabulated"):
            continue
        doc = yaml.safe_load((raw_db / "data" / d["db_path"]).read_text(encoding="utf-8"))
        entry = doc["DATA"][0]
        assert d["formula"] == entry["type"]
        assert d["coefficients"] == [float(x) for x in str(entry["coefficients"]).split()]


def test_output_is_byte_identical(tmp_path, raw_db):
    out1, out2 = tmp_path / "a.json", tmp_path / "b.json"
    raw = raw_db.parent
    assert crystals_main.main(["--raw", str(raw), "--out", str(out1)]) == 0
    assert crystals_main.main(["--raw", str(raw), "--out", str(out2)]) == 0
    assert out1.read_bytes() == out2.read_bytes()
    assert out1.read_bytes() == PARTS.read_bytes()
