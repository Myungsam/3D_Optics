import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from optray.contracts.glass_types import GLASS_DB_COMMIT, GlassRecord

_SCRIPT = Path(__file__).parents[3] / "scripts" / "glassdb" / "hikari_sumita.py"
_SPEC = importlib.util.spec_from_file_location("hikari_sumita", _SCRIPT)
hikari_sumita = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hikari_sumita)

OUTPUT = Path(__file__).parents[3] / "data" / "glass" / "parts" / "hikari_sumita.json"
RECORD_FIELDS = [f.name for f in dataclasses.fields(GlassRecord)]
FORMULA_TYPES = {f"formula {i}" for i in range(1, 10)} | {"tabulated n", "tabulated nk", "conrady"}


@pytest.fixture(scope="module")
def entries() -> list[dict]:
    if not OUTPUT.is_file():
        pytest.fail(f"출력이 없다: {OUTPUT} — scripts/glassdb/hikari_sumita.py를 먼저 실행한다")
    return json.loads(OUTPUT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def raw_root() -> Path:
    root = hikari_sumita.default_raw_root()
    if not (root / "data" / "specs").is_dir():
        pytest.fail(f"유리 DB 원본이 없다: {root} — scripts/fetch_glass_db.py를 먼저 실행한다")
    return root


def _find(entries: list[dict], catalog: str, name: str) -> GlassRecord:
    matches = [e for e in entries if e["record"]["catalog"] == catalog and e["record"]["name"] == name]
    assert len(matches) == 1, f"{catalog}/{name} 항목이 {len(matches)}개다"
    raw = matches[0]["record"]
    return GlassRecord(
        name=raw["name"],
        catalog=raw["catalog"],
        db_path=raw["db_path"],
        formula=raw["formula"],
        coefficients=tuple(raw["coefficients"]),
        wl_range_um=tuple(raw["wl_range_um"]),
        tabulated=tuple(tuple(row) for row in raw["tabulated"]),
        birefringent=raw["birefringent"],
    )


def test_schema(entries):
    assert entries, "항목이 없다"
    for entry in entries:
        assert set(entry) == {"record", "provenance"}
        record = entry["record"]
        assert list(record) == RECORD_FIELDS
        assert record["catalog"] in {"HIKARI", "SUMITA"}
        assert isinstance(record["name"], str) and record["name"]
        assert record["db_path"].startswith(("specs/hikari/", "specs/sumita/"))
        assert record["formula"] in FORMULA_TYPES
        assert isinstance(record["coefficients"], list) and record["coefficients"]
        assert all(isinstance(c, float) for c in record["coefficients"])
        lo, hi = record["wl_range_um"]
        assert 0 < lo < hi
        assert record["tabulated"] == [] or all(len(row) == 2 for row in record["tabulated"])
        assert record["birefringent"] is False

        provenance = entry["provenance"]
        assert provenance["db_commit"] == GLASS_DB_COMMIT
        assert provenance["db_path"] == f"database/data/{record['db_path']}"
        assert provenance["license"] == "CC0-1.0"


def test_both_catalogs_present(entries):
    catalogs = {e["record"]["catalog"] for e in entries}
    assert catalogs == {"HIKARI", "SUMITA"}
    assert _find(entries, "HIKARI", "BAF10")
    assert _find(entries, "SUMITA", "K-BK7")


def _independent_index(coefficients: list[float], formula: str, wl: np.ndarray) -> np.ndarray:
    """YAML 계수에서 직접 계산한 굴절률. 아래 식은 refractiveindex.info 정의를 따로 적은 것이다."""
    c = coefficients
    wl2 = wl**2
    if formula == "formula 2":
        # n² = 1 + c0 + Σ c[2i-1] λ²/(λ² − c[2i])
        n2 = 1.0 + c[0] + sum(c[i] * wl2 / (wl2 - c[i + 1]) for i in range(1, len(c) - 1, 2))
    elif formula == "formula 3":
        # n² = c0 + Σ c[2i-1] λ^c[2i]
        n2 = c[0] + sum(c[i] * wl ** c[i + 1] for i in range(1, len(c) - 1, 2))
    else:
        raise AssertionError(f"이 테스트가 모르는 분산식: {formula}")
    return np.sqrt(n2)


@pytest.mark.parametrize(
    ("catalog", "name"),
    [("HIKARI", "BAF10"), ("HIKARI", "NICF-A"), ("SUMITA", "K-BK7")],
)
def test_sample_glass_matches_raw_entry(entries, raw_root, catalog, name):
    from optray.glass.formulas import refractive_index

    record = _find(entries, catalog, name)
    subdir = record.db_path.removeprefix("specs/")
    raw = yaml.safe_load((raw_root / "data" / "specs" / subdir).read_text(encoding="utf-8"))
    raw_entry = next(d for d in raw["DATA"] if d["type"] == record.formula)
    raw_coefficients = [float(x) for x in str(raw_entry["coefficients"]).split()]
    lo, hi = (float(x) for x in str(raw_entry["wavelength_range"]).split())

    assert record.coefficients == tuple(raw_coefficients)
    assert record.wl_range_um == (lo, hi)

    wl = np.linspace(lo, hi, 9)
    expected = _independent_index(raw_coefficients, record.formula, wl)
    actual = refractive_index(record, wl)
    assert np.max(np.abs(actual - expected)) < 1e-5


def test_output_is_byte_identical_on_rerun(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    assert hikari_sumita.main(["--out", str(first)]) == 0
    assert hikari_sumita.main(["--out", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() == OUTPUT.read_bytes()
