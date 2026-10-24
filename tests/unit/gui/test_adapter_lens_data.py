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


# --- image at infinity, afocal and anamorphic systems (I2 R4 M4, L1-L3) ----------------------------------

_FOCAL_OFFSET_FINITE_MM = 1e-3  # object this far from F still has a finite (if distant) image


def _front_focal_object_mm() -> float:
    """Object distance from SURF 1 that puts the object on F (air in object space: F = H − EFL)."""
    card = build_lens_data(_la1131(), _Glass(), _WL).paraxial.cardinal_y
    return card.efl_mm - card.h_s_mm


@pytest.mark.parametrize("offset_mm", [0.0, 1e-9], ids=["at_F", "1e-9_from_F"])
def test_object_at_front_focal_point_images_at_infinity(offset_mm):
    view = build_lens_data(_la1131(object_mm=_front_focal_object_mm() + offset_mm), _Glass(), _WL)
    p = view.paraxial
    assert p.image_s_mm == math.inf
    assert math.isnan(p.magnification)
    assert any("image at infinity" in w and "front focal point" in w for w in view.warnings)


def test_object_near_front_focal_point_keeps_a_finite_image():
    view = build_lens_data(_la1131(object_mm=_front_focal_object_mm() + _FOCAL_OFFSET_FINITE_MM), _Glass(), _WL)
    assert math.isfinite(view.paraxial.image_s_mm) and math.isfinite(view.paraxial.magnification)
    assert view.warnings == ()


def _plate():
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=5.0, glass_name="N-BK7", semi_diameter=10.0),
            make_surface(2, thickness=20.0),
            make_surface(3),
        ]
    )


def _flat_fold_mirror():
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=-50.0, is_mirror=True, glass_name=None),
            make_surface(2),
        ]
    )


@pytest.mark.parametrize("system", [_plate(), _flat_fold_mirror()], ids=["plate", "flat_fold_mirror"])
def test_afocal_system_with_object_at_infinity_warns_instead_of_silent_nan(system):
    view = build_lens_data(system, _Glass(), _WL)
    p = view.paraxial
    assert math.isinf(p.cardinal_x.efl_mm) and math.isinf(p.cardinal_y.efl_mm)
    assert p.image_s_mm == math.inf
    assert math.isnan(p.magnification)
    assert any("afocal" in w and "x/y" in w for w in view.warnings)
    assert any("image at infinity" in w and "afocal" in w for w in view.warnings)


def test_afocal_system_with_finite_object_has_a_finite_image():
    plate = _plate()
    system = build_system([make_surface(0, thickness=100.0), *plate.surfaces[1:]])
    view = build_lens_data(system, _Glass(), _WL)
    assert math.isfinite(view.paraxial.image_s_mm)
    assert view.paraxial.magnification == pytest.approx(1.0)
    assert not any("image at infinity" in w for w in view.warnings)
    assert any("afocal" in w for w in view.warnings)


def test_cylinder_notes_the_y_only_table_and_the_afocal_x_axis():
    """TOROIDAL with a flat x (rotation) radius: the table and e1 matrices are y-axis only (the
    contract has one radius column), so the view says so; x is afocal, y has a finite image."""
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, "TOROIDAL", curv=_C1, thickness=_T, glass_name="N-BK7", semi_diameter=12.7),
            make_surface(2, thickness=_DISZ2),
            make_surface(3),
        ]
    )
    view = build_lens_data(system, _Glass(), _WL)
    p = view.paraxial
    assert math.isinf(p.cardinal_x.efl_mm) and math.isfinite(p.cardinal_y.efl_mm)
    assert math.isfinite(p.image_s_mm)
    assert any("afocal" in w and "x axis" in w for w in view.warnings)
    assert any("anamorphic" in w and "y axis" in w for w in view.warnings)


@pytest.mark.parametrize("exc", [ZeroDivisionError("0"), np.linalg.LinAlgError("singular")])
def test_numeric_failures_in_paraxial_become_a_warning(monkeypatch, exc):
    from optray.gui.adapters import lens_data_real as mod

    def boom(*args, **kwargs):
        raise exc

    monkeypatch.setattr(mod, "cardinal_points", boom)
    view = build_lens_data(_la1131(), _Glass(), _WL)
    assert math.isnan(view.paraxial.cardinal_y.efl_mm) and math.isnan(view.paraxial.image_s_mm)
    assert view.element_matrices_e1 == ()
    assert any("paraxial data unavailable" in w for w in view.warnings)


def test_programming_errors_in_paraxial_still_raise(monkeypatch):
    from optray.gui.adapters import lens_data_real as mod

    def boom(*args, **kwargs):
        raise TypeError("bug")

    monkeypatch.setattr(mod, "cardinal_points", boom)
    with pytest.raises(TypeError):
        build_lens_data(_la1131(), _Glass(), _WL)


# -- real fixture lenses (tests/data/zmx) with the shipped glass DB ------------------------------


@pytest.fixture(scope="module")
def real_glass():
    from optray.glass.catalog import default_glass_provider

    return default_glass_provider()


def _load(name):
    from optray.zmx.load import load_zmx

    res = load_zmx(_DATA / "zmx" / f"{name}.zmx")
    assert res.ok, res.message
    return res.system


def test_real_la1131_row_badges_and_summary_at_primary_wavelength(real_glass):
    system = _load("LA1131")
    view = build_lens_data(system, real_glass, system.wavelengths_um[system.primary_wl_index])
    glassy = [r for r in view.rows if r.glass]
    assert [r.match_type for r in glassy] == ["exact"]
    assert glassy[0].n_primary == pytest.approx(1.5168, abs=2e-4)
    assert view.paraxial.cardinal_y.efl_mm == pytest.approx(
        _AC06["LA1131"]["expected_efl_mm"], rel=_AC06["tol_rel_self_consistency"]
    )
    assert view.paraxial.cardinal_y.bfl_mm == pytest.approx(
        _AC06["LA1131"]["expected_bfl_mm"], rel=_AC06["tol_rel_self_consistency"]
    )
    assert view.warnings == ()


def test_real_la1131_outside_glass_range_marks_the_row_not_the_whole_view(real_glass):
    system = _load("LA1131")
    view = build_lens_data(system, real_glass, 10.0)  # N-BK7 is valid to 2.5 µm only
    row = next(r for r in view.rows if r.glass)
    assert row.match_type == "exact" and row.n_primary is None
    assert any("유효 범위" in w for w in view.warnings)
    assert math.isnan(view.paraxial.cardinal_y.efl_mm)


def test_real_proxy_glass_warns_with_substitute_name(real_glass):
    system = _load("LA1131")
    surfaces = tuple(
        make_surface(s.index, curv=s.curv, thickness=s.thickness, glass_name="BAFN11" if s.glass_name else None,
                     semi_diameter=s.semi_diameter, is_stop=s.is_stop)
        for s in system.surfaces
    )  # fmt: skip
    view = build_lens_data(build_system(list(surfaces)), real_glass, 0.5876)
    row = next(r for r in view.rows if r.glass)
    assert row.match_type == "proxy" and row.n_primary is not None
    assert any("SURF" in w and "BAFN11" in w and "BAF11" in w for w in view.warnings)


@pytest.mark.parametrize("name", ["AL100200G", "45-089", "mirror_fold", "cyl45"])
def test_real_fixture_lenses_build_without_error(real_glass, name):
    system = _load(name)
    wl = system.wavelengths_um[system.primary_wl_index]
    view = build_lens_data(system, real_glass, wl)
    assert len(view.rows) == len(system.surfaces)
    assert view.paraxial.wl_um == wl


def test_radius_column_is_the_zmx_radius_not_the_paraxial_one():
    """W7 core L4 follow-up (lead): the table shows 1/CURV as Zemax's lens editor does. ACL3026 S2 (EVENASPH,
    CURV 0.072152675..., PARM 1 = 7.9e-6) shows 13.8595, not the paraxial vertex radius 1/(c + 2·α1) = 13.8565;
    the paraxial summary still uses the vertex curvature."""
    c = 7.215267506042785700e-002
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=5.0),
            make_surface(2, "EVENASPH", curv=c, parm=((1, 7.9e-6),), thickness=11.0, glass_name="N-BK7", is_stop=True),
            make_surface(3, thickness=22.6),
            make_surface(4),
        ]
    )
    rows = build_lens_data(system, _Glass(), _WL).rows
    assert rows[2].radius_mm == 1.0 / c
    assert round(rows[2].radius_mm, 4) == 13.8595
    assert math.isinf(rows[1].radius_mm) and math.isinf(rows[3].radius_mm)


def _ball(image_gap: float):
    """Edmund 67-380 shape (R = ±0.5 mm ball, SURF 2 DISZ = ``image_gap``), glass by the fixture."""
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=2.0, thickness=1.0, glass_name="N-BK7", is_stop=True),
            make_surface(2, curv=-2.0, thickness=image_gap),
            make_surface(3),
        ]
    )


def test_infinite_image_gap_gives_a_finite_system_matrix_to_the_last_vertex():
    """W7 core round 2 N1: with ``DISZ INFINITY`` before the image (14 ball lenses) the e1 product stops at the last
    real vertex, as cardinal does: finite, det 1, C = −1/EFL, and no RuntimeWarning (it was [[−inf, inf], [nan,
    nan]]). The infinite gap stays its own row, with a note. A finite image gap keeps the product over every row."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        view = build_lens_data(_ball(math.inf), _Glass(), _WL)
    mats = dict(view.element_matrices_e1)
    total = mats["system"]
    assert np.all(np.isfinite(total))
    assert np.linalg.det(total) == pytest.approx(1.0, rel=1e-12)
    assert total[1, 0] == pytest.approx(-1.0 / view.paraxial.cardinal_y.efl_mm, rel=1e-12)
    assert mats["T2"][0, 1] == math.inf
    assert any("image gap" in w for w in view.warnings)
    finite = build_lens_data(_ball(7.0), _Glass(), _WL)
    product = np.eye(2)
    for _, m in finite.element_matrices_e1[:-1]:
        product = m @ product
    np.testing.assert_array_equal(dict(finite.element_matrices_e1)["system"], product)
    assert not any("image gap" in w for w in finite.warnings)
