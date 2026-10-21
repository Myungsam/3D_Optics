"""gui/adapters/lens_data_real: LensDataView from a LensSystem (M7, §2(e), AC-6, AC-22)."""

from __future__ import annotations

import json
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import LensDataView
from optray.contracts.glass_types import GlassRecord, GlassResolution, ResolutionStep
from optray.contracts.zmx_types import build_system, make_surface
from optray.glass.formulas import refractive_index
from optray.gui.adapters.lens_data_real import build_lens_data

_DATA = Path(__file__).parents[2] / "data"
_AC06 = tomllib.loads((_DATA / "ac_constants.toml").read_text(encoding="utf-8"))["ac06"]
_RECORDS = {
    e["record"]["name"]: GlassRecord(**e["record"])
    for e in json.loads((_DATA / "glass_fixture.json").read_text(encoding="utf-8"))
}

# LA1131 (tests/data/zmx/LA1131.zmx)
_C1 = 3.883495145631069700e-002
_T = 5.34
_DISZ2 = 4.420486329487e1
_WL = 0.5876
_MATCH = {"N-BK7": "exact", "PROXY-G": "proxy", "MODEL-G": "model", "NOPE": "missing"}


class _Glass:
    """Fixture-backed provider: every name but NOPE uses the N-BK7 record; the match type is
    chosen by name (the real catalog's resolution is tested in tests/unit/glass)."""

    def resolve(self, glass_name, *, gcat=(), glas_fields=(), surface_index=None):
        match = _MATCH[glass_name]
        record = None if match == "missing" else _RECORDS["N-BK7"]
        return GlassResolution(glass_name, match, ResolutionStep.CATALOG_EXACT, record, "fixture")

    def index(self, resolution, wl_um):
        if resolution.record is None:
            raise ValueError(f"no index: {resolution.requested_name}")
        return float(refractive_index(resolution.record, wl_um))

    def indices(self, system, wl_um):
        out: list[float] = []
        for s in system.surfaces:
            if s.is_mirror:
                out.append(out[-1] if out else 1.0)
            elif s.glass_name is None:
                out.append(1.0)
            else:
                out.append(self.index(self.resolve(s.glass_name), wl_um))
        return tuple(out)


def _la1131(glass_name: str = "N-BK7", object_mm: float = math.inf):
    return build_system(
        [
            make_surface(0, thickness=object_mm),
            make_surface(1, curv=_C1, thickness=_T, glass_name=glass_name, semi_diameter=12.7, is_stop=True),
            make_surface(2, thickness=_DISZ2),
            make_surface(3),
        ]
    )


@pytest.mark.ac("AC-6")
def test_la1131_cardinal_summary():
    view = build_lens_data(_la1131(), _Glass(), _WL)
    assert isinstance(view, LensDataView)
    c = _AC06["LA1131"]
    tol = _AC06["tol_rel_self_consistency"]
    p = view.paraxial
    assert p.wl_um == _WL
    for card, axis in ((p.cardinal_y, "y"), (p.cardinal_x, "x")):
        assert card.axis == axis
        assert card.efl_mm == pytest.approx(c["expected_efl_mm"], rel=tol)
        assert card.bfl_mm == pytest.approx(c["expected_bfl_mm"], rel=tol)
    assert math.isinf(p.object_distance_mm)
    assert p.magnification == 0.0
    assert p.image_s_mm == pytest.approx(p.cardinal_y.hp_s_mm + p.cardinal_y.efl_mm)
    assert view.warnings == ()


def test_finite_object_conjugate():
    view = build_lens_data(_la1131(object_mm=200.0), _Glass(), _WL)
    p = view.paraxial
    f = p.cardinal_y.efl_mm
    so = -(200.0 + p.cardinal_y.h_s_mm)
    si = 1.0 / (1.0 / f + 1.0 / so)
    assert p.object_distance_mm == 200.0
    assert p.image_s_mm == pytest.approx(p.cardinal_y.hp_s_mm + si, rel=1e-9)
    assert p.magnification == pytest.approx(si / so, rel=1e-9)


def test_rows():
    view = build_lens_data(_la1131(), _Glass(), _WL)
    assert [r.index for r in view.rows] == [0, 1, 2, 3]
    obj, s1, s2, img = view.rows
    assert s1.kind == "STANDARD"
    assert s1.radius_mm == pytest.approx(1.0 / _C1)
    assert s1.thickness_mm == _T
    assert (s1.glass, s1.match_type) == ("N-BK7", "exact")
    assert s1.n_primary == pytest.approx(float(refractive_index(_RECORDS["N-BK7"], _WL)))
    assert 1.51 < s1.n_primary < 1.52
    assert s1.semi_diameter_mm == 12.7
    assert s1.conic == 0.0
    assert [r.is_stop for r in view.rows] == [False, True, False, False]
    assert math.isinf(obj.radius_mm) and math.isinf(obj.thickness_mm)
    assert math.isinf(s2.radius_mm)
    for r in (obj, s2, img):
        assert (r.glass, r.match_type, r.n_primary) == (None, None, None)


@pytest.mark.parametrize("name", ["PROXY-G", "MODEL-G"])
def test_proxy_and_model_badges_keep_index(name):
    view = build_lens_data(_la1131(name), _Glass(), _WL)
    row = view.rows[1]
    assert row.match_type == _MATCH[name]
    assert row.glass == name
    assert row.n_primary is not None
    assert view.paraxial.cardinal_y.efl_mm == pytest.approx(_AC06["LA1131"]["expected_efl_mm"], rel=1e-4)


def test_missing_glass_gives_badge_nan_summary_and_warnings():
    view = build_lens_data(_la1131("NOPE"), _Glass(), _WL)
    row = view.rows[1]
    assert (row.glass, row.match_type, row.n_primary) == ("NOPE", "missing", None)
    assert view.element_matrices_e1 == ()
    assert math.isnan(view.paraxial.cardinal_y.efl_mm) and math.isnan(view.paraxial.image_s_mm)
    assert len(view.warnings) == 2
    assert "NOPE" in view.warnings[0] and "paraxial" in view.warnings[1]


def test_mirror_row_has_no_badge():
    system = build_system(
        [
            make_surface(0),
            make_surface(1, curv=-0.01, thickness=-50.0, is_mirror=True, glass_name=None),
            make_surface(2),
        ]
    )
    row = build_lens_data(system, _Glass(), _WL).rows[1]
    assert (row.glass, row.match_type, row.n_primary) == ("MIRROR", None, None)
    assert row.radius_mm == pytest.approx(-100.0)


def test_e1_matrices_determinants_and_system_product():
    view = build_lens_data(_la1131(), _Glass(), _WL)
    n = float(refractive_index(_RECORDS["N-BK7"], _WL))
    mats = dict(view.element_matrices_e1)
    labels = [label for label, _ in view.element_matrices_e1]
    assert labels[0].startswith("S1") and labels[-1] == "system"
    assert np.linalg.det(mats[labels[0]]) == pytest.approx(1.0 / n, rel=1e-12)  # air -> glass: n/n'
    s2 = next(m for label, m in view.element_matrices_e1 if label.startswith("S2"))
    assert np.linalg.det(s2) == pytest.approx(n, rel=1e-12)  # glass -> air
    assert np.linalg.det(mats["T1"]) == pytest.approx(1.0)
    # air in, air out: det of the whole system is 1 and C = -1/EFL
    total = mats["system"]
    assert np.linalg.det(total) == pytest.approx(1.0, rel=1e-12)
    assert total[1, 0] == pytest.approx(-1.0 / view.paraxial.cardinal_y.efl_mm, rel=1e-12)
