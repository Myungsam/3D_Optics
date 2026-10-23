"""data/glass/supplement.yaml: schema, cited sources, evaluable coefficients, plausible nd."""

from __future__ import annotations

from datetime import date
from typing import get_args

import numpy as np
import pytest
import yaml

from optray.config import repo_root
from optray.contracts.glass_types import DispersionFormula, GlassRecord
from optray.glass.formulas import refractive_index

ND_WL_UM = 0.5875618


@pytest.fixture(scope="module")
def doc() -> dict:
    path = repo_root() / "data" / "glass" / "supplement.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _record(entry: dict) -> GlassRecord:
    return GlassRecord(
        name=entry["name"],
        catalog=entry["catalog"],
        db_path=entry["db_path"],
        formula=entry["formula"],
        coefficients=tuple(float(c) for c in entry["coefficients"]),
        wl_range_um=(float(entry["wl_range_um"][0]), float(entry["wl_range_um"][1])),
        tabulated=tuple((float(w), float(n)) for w, n in entry.get("tabulated", [])),
        birefringent=bool(entry.get("birefringent", False)),
    )


def test_has_entries(doc):
    assert doc["entries"], "supplement must hold at least one sourced glass"


def test_schema(doc):
    names = set()
    for e in doc["entries"]:
        for key in ("name", "catalog", "db_path", "formula", "coefficients", "wl_range_um"):
            assert key in e, f"{e.get('name')}: missing {key}"
        assert e["formula"] in get_args(DispersionFormula)
        assert e["formula"] != "conrady"
        assert e["name"] not in names
        names.add(e["name"])
        lo, hi = e["wl_range_um"]
        assert 0 < lo < hi
        if e["formula"].startswith("tabulated"):
            wl = [row[0] for row in e["tabulated"]]
            assert wl == sorted(wl)
            assert (wl[0], wl[-1]) == (lo, hi)
        else:
            assert e["coefficients"]


def test_every_entry_cites_source(doc):
    for e in doc["entries"]:
        src = e["source"]
        assert src["url"].startswith("https://")
        assert src["document"]
        assert isinstance(src["accessed"], date)
        assert str(e["confidence"]).strip()


def test_coefficients_evaluate_within_range(doc):
    for e in doc["entries"]:
        rec = _record(e)
        wl = np.linspace(rec.wl_range_um[0], rec.wl_range_um[1], 25)
        n = refractive_index(rec, wl)
        assert np.all(np.isfinite(n)), e["name"]
        assert np.all(np.diff(n) <= 1e-9), f"{e['name']}: normal dispersion expected"


def test_nd_plausible(doc):
    for e in doc["entries"]:
        rec = _record(e)
        lo, hi = rec.wl_range_um
        assert lo <= ND_WL_UM <= hi
        assert 1.3 <= refractive_index(rec, ND_WL_UM) <= 2.5


def test_eco550_matches_datasheet(doc):
    rec = _record(next(e for e in doc["entries"] if e["name"] == "ECO550"))
    assert refractive_index(rec, 0.588) == pytest.approx(1.603, abs=1e-9)
    assert refractive_index(rec, 1.970) == pytest.approx(1.578, abs=1e-9)


def test_unresolved_documented_and_disjoint(doc):
    resolved = {e["name"] for e in doc["entries"]}
    for u in doc["unresolved"]:
        assert u["name"] not in resolved
        assert u["searched"].strip()
    assert {u["name"] for u in doc["unresolved"]} >= {
        "ECO550_E",
        "ECO550M",
        "SLW-1.8",
        "BAFN11",
        "SK5",
        "VIG06",
        "PTFE",
        "FD10",
    }
    assert "___BLANK" not in resolved
