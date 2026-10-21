"""HOYA glass DB conversion: schema, formula evaluation, and deterministic output."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

from optray.contracts.glass_types import GLASS_DB_COMMIT, GlassRecord

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "glassdb" / "hoya.py"
PARTS = REPO / "data" / "glass" / "parts" / "hoya.json"
KNOWN_GLASS = "FCD1"
RECORD_FIELDS = [f.name for f in dataclasses.fields(GlassRecord)]
ALLOWED_FORMULAS = {f"formula {i}" for i in range(1, 10)} | {"tabulated n", "tabulated nk"}


def _load() -> list[dict]:
    return json.loads(PARTS.read_text(encoding="utf-8"))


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


def _formula3(coefficients: list[float], wl_um: float) -> float:
    """Independent evaluation of refractiveindex.info formula 3: n^2 = c0 + sum c[i] * wl^c[i+1]."""
    n2 = coefficients[0]
    for i in range(1, len(coefficients) - 1, 2):
        n2 += coefficients[i] * wl_um ** coefficients[i + 1]
    return n2**0.5


def test_schema_matches_glass_record_and_provenance():
    items = _load()
    assert items, "data/glass/parts/hoya.json is empty"
    names = [item["record"]["name"] for item in items]
    assert names == sorted(names), "output must be sorted by glass name"
    assert len(set(names)) == len(names), "glass names must be unique"

    for item in items:
        assert set(item) == {"record", "provenance"}
        record = item["record"]
        assert list(record) == RECORD_FIELDS, record["name"]
        glass = _glass(record)
        assert glass.catalog == "HOYA"
        assert glass.formula in ALLOWED_FORMULAS, glass.name
        lo, hi = glass.wl_range_um
        assert 0.0 < lo < hi, glass.name
        assert glass.birefringent is False
        if glass.formula.startswith("formula "):
            assert len(glass.coefficients) >= 2, glass.name
            assert glass.tabulated == ()
        else:
            assert glass.coefficients == ()
            assert len(glass.tabulated) >= 2, glass.name
            assert glass.wl_range_um == (glass.tabulated[0][0], glass.tabulated[-1][0])

        provenance = item["provenance"]
        assert provenance["db_commit"] == GLASS_DB_COMMIT
        assert provenance["db_path"] == f"database/data/{glass.db_path}"
        assert provenance["license"] == "CC0-1.0"


def test_known_glass_matches_independent_formula_evaluation():
    items = {item["record"]["name"]: item["record"] for item in _load()}
    record = items[KNOWN_GLASS]
    assert record["formula"] == "formula 3"
    glass = _glass(record)

    from optray.glass.formulas import refractive_index

    lo, hi = glass.wl_range_um
    for wl in [lo + (hi - lo) * t for t in (0.0, 0.25, 0.5, 0.75, 1.0)]:
        expected = _formula3(list(glass.coefficients), wl)
        assert abs(refractive_index(glass, wl) - expected) < 1e-5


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
    assert first.read_bytes() == PARTS.read_bytes(), "committed hoya.json is stale; rerun the script"
