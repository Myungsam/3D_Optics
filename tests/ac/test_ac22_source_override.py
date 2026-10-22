"""AC-22: ZMX values seed the session on open; a source override moves the paraxial image.

Plan §5 AC-22 (l.808), decision D12, constants in ``tests/data/ac_constants.toml`` ``[ac22]``.
Independent oracle: a y-nu paraxial trace of LA1131 written inside this file (N-BK7 Sellmeier
coefficients are read from ``tests/data/glass_fixture.json``, not from the code under test).
"""

from __future__ import annotations

import importlib
import json
import math
import re
import tomllib
from pathlib import Path

import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LaserSource, LedSource, Spectrum

DATA = Path(__file__).resolve().parents[1] / "data"
with (DATA / "ac_constants.toml").open("rb") as _f:
    C = tomllib.load(_f)["ac22"]

LA1131 = DATA / "zmx" / "LA1131.zmx"


def _zmx_surf1_values() -> tuple[float, float]:
    """(CURV, DISZ) of SURF 1, regex-read from the fixture so the oracle cannot desync from it."""
    text = LA1131.read_text(encoding="utf-8")
    block = re.search(r"^SURF 1\s*$(.*?)^SURF 2\s*$", text, re.M | re.S)
    assert block, "SURF 1 block not found in LA1131.zmx"
    curv = re.search(r"^\s*CURV\s+(\S+)", block.group(1), re.M)
    disz = re.search(r"^\s*DISZ\s+(\S+)", block.group(1), re.M)
    assert curv and disz
    return float(curv.group(1)), float(disz.group(1))


_CURV1, THICKNESS_MM = _zmx_surf1_values()  # D19: s = 0 at the SURF 1 vertex; plano-convex, back face flat
R1_MM = 1.0 / _CURV1
V2_S_MM = THICKNESS_MM  # second vertex sits one centre thickness behind the SURF 1 vertex
# Wavelengths that name the 0.6328 reference line in AC-22 (F17); the table gives only the H' value.
WL_HENE_UM = 0.6328
pytestmark = [pytest.mark.ac("AC-22"), pytest.mark.wip]


def _resolve(name: str):
    mod, attr = ENTRYPOINTS[name].split(":")
    return getattr(importlib.import_module(mod), attr)


_OPEN_SESSIONS: list = []  # each runs real cache builds in the background; closed after every test


@pytest.fixture(autouse=True)
def _close_sessions():
    yield
    while _OPEN_SESSIONS:
        _OPEN_SESSIONS.pop().close()


def _open_session():
    session = _resolve("session")()
    _OPEN_SESSIONS.append(session)
    res = session.open_lens(LA1131)
    assert res.ok, res.message
    return session


def _bk7_index(wl_um: float) -> float:
    """Schott Sellmeier (formula 2: c0 then B_i, C_i pairs) from the glass fixture."""
    with (DATA / "glass_fixture.json").open(encoding="utf-8") as f:
        rec = next(r["record"] for r in json.load(f) if r["record"]["name"] == "N-BK7")
    c = rec["coefficients"]
    l2 = wl_um * wl_um
    n2 = 1.0 + c[0] + sum(c[i] * l2 / (l2 - c[i + 1]) for i in (1, 3, 5))
    return math.sqrt(n2)


def _yu_image_after_v2(wl_um: float, object_mm: float) -> float:
    """Independent y-nu trace through LA1131; object ``object_mm`` before V1 (math.inf allowed)."""
    n = _bk7_index(wl_um)
    u0 = 0.01
    y1 = 1.0 if math.isinf(object_mm) else object_mm * u0
    nu = 0.0 if math.isinf(object_mm) else u0
    # refraction at the convex front face: n'u' = n u - y (n' - n) / R
    nu = nu - y1 * (n - 1.0) / R1_MM
    y2 = y1 + THICKNESS_MM * nu / n
    # flat back face: n u = n' u'  ->  u' = n u / 1.0, with n u = nu (reduced slope is unchanged)
    return -y2 / nu


def _gauss_image_after_v2(cardinal, object_mm: float) -> float:
    """Gauss lens formula measured from H and H' (path coordinate s, V1 at s = 0)."""
    x_o = -object_mm - cardinal.h_s_mm
    x_i = 1.0 / (1.0 / cardinal.efl_mm + 1.0 / x_o)
    return cardinal.hp_s_mm + x_i - V2_S_MM


def _laser(wl_um: float) -> LaserSource:
    return LaserSource(wl_um=wl_um, w0_mm=(1.0, 1.0), waist_s_mm=-50.0, m2=(1.0, 1.0))


def test_oracle_reproduces_expected_image_distance():
    # Guards the in-test oracle itself against the table value (not the code under test).
    got = _yu_image_after_v2(C["override_lambda_um"], C["override_object_before_v1_mm"])
    assert got == pytest.approx(C["image_after_v2_mm"], abs=5e-4)
    assert abs(got - C["thin_lens_image_mm"]) > 1.0


def test_open_lens_seeds_wavelength_from_pwav():
    session = _open_session()
    d = session.zmx_defaults()
    assert d is not None
    assert d.wl_um == pytest.approx(C["default_lambda_um"], abs=1e-12)  # PWAV 2 of 3 active (F14)


def test_open_lens_seeds_object_at_infinity():
    session = _open_session()
    d = session.zmx_defaults()
    assert d is not None
    assert math.isinf(d.object_distance_mm) and C["default_object"] == "infinity"


def test_open_lens_seeds_beam_diameter_from_enpd():
    session = _open_session()
    d = session.zmx_defaults()
    assert d is not None
    assert d.beam_diameter_mm == pytest.approx(C["default_beam_diameter_mm"], abs=1e-12)


def test_active_wavelength_count_is_three():
    session = _open_session()
    assert len(session.system.wavelengths_um) == C["n_active_wavelengths"]


def test_default_paraxial_summary_uses_zmx_values():
    session = _open_session()
    p = session.paraxial()
    assert p.wl_um == pytest.approx(C["default_lambda_um"], abs=1e-12)
    assert math.isinf(p.object_distance_mm)


def test_override_image_matches_expected_value_to_tolerance():
    session = _open_session()
    session.set_source(_laser(C["override_lambda_um"]))
    session.set_object_distance(C["override_object_before_v1_mm"])
    image_after_v2 = session.paraxial().image_s_mm - V2_S_MM
    assert image_after_v2 == pytest.approx(C["image_after_v2_mm"], abs=5e-4)  # 57.648 is quoted to 5 digits


def test_override_image_matches_independent_yu_trace_to_tol_rel():
    session = _open_session()
    session.set_source(_laser(C["override_lambda_um"]))
    session.set_object_distance(C["override_object_before_v1_mm"])
    image_after_v2 = session.paraxial().image_s_mm - V2_S_MM
    expected = _yu_image_after_v2(C["override_lambda_um"], C["override_object_before_v1_mm"])
    assert image_after_v2 == pytest.approx(expected, rel=C["tol_rel"])  # [ac22].tol_rel (b)


def test_override_image_matches_gauss_formula_from_cardinal_points_to_tol_rel():
    session = _open_session()
    session.set_source(_laser(C["override_lambda_um"]))
    session.set_object_distance(C["override_object_before_v1_mm"])
    p = session.paraxial()
    expected = _gauss_image_after_v2(p.cardinal_y, C["override_object_before_v1_mm"])
    assert p.image_s_mm - V2_S_MM == pytest.approx(expected, rel=C["tol_rel"])  # [ac22].tol_rel (a)


def test_override_image_is_not_the_thin_lens_answer():
    session = _open_session()
    session.set_source(_laser(C["override_lambda_um"]))
    session.set_object_distance(C["override_object_before_v1_mm"])
    image_after_v2 = session.paraxial().image_s_mm - V2_S_MM
    assert abs(image_after_v2 - C["thin_lens_image_mm"]) > 1.0  # 6 % apart; the thin-lens value is wrong


def test_override_wavelength_is_reported_by_paraxial_summary():
    session = _open_session()
    session.set_source(_laser(C["override_lambda_um"]))
    assert session.paraxial().wl_um == pytest.approx(C["override_lambda_um"], abs=1e-12)  # D12


def test_override_object_distance_is_reported_by_paraxial_summary():
    session = _open_session()
    session.set_object_distance(C["override_object_before_v1_mm"])
    assert session.paraxial().object_distance_mm == pytest.approx(C["override_object_before_v1_mm"], abs=1e-12)


@pytest.mark.parametrize(
    ("wl_key", "wl_um"),
    [
        ("h_prime_before_v2_mm_at_1064", C["override_lambda_um"]),
        ("h_prime_before_v2_mm_at_5876", C["default_lambda_um"]),
        ("h_prime_before_v2_mm_at_6328", WL_HENE_UM),
    ],
)
def test_rear_principal_plane_lies_before_v2_by_tabulated_distance(wl_key, wl_um):
    system = _open_session().system
    glass = _resolve("default_glass_provider")()
    card = _resolve("cardinal_points")(system, wl_um, glass, "y")
    assert V2_S_MM - card.hp_s_mm == pytest.approx(C[wl_key], abs=5e-4)  # table values have 4-5 digits


def test_session_h_prime_at_override_wavelength_is_before_v2():
    session = _open_session()
    session.set_source(_laser(C["override_lambda_um"]))
    card = session.paraxial().cardinal_y
    assert V2_S_MM - card.hp_s_mm == pytest.approx(C["h_prime_before_v2_mm_at_1064"], abs=5e-4)


def test_override_image_differs_from_zmx_wavelength_result_by_at_least_min_shift():
    session = _open_session()
    session.set_object_distance(C["override_object_before_v1_mm"])
    session.set_source(_laser(C["default_lambda_um"]))
    image_zmx_wl = session.paraxial().image_s_mm
    session.set_source(_laser(C["override_lambda_um"]))
    image_override = session.paraxial().image_s_mm
    assert abs(image_override - image_zmx_wl) >= C["min_shift_vs_zmx_lambda_mm"]


def test_override_image_differs_from_zmx_default_state_by_at_least_min_shift():
    session = _open_session()
    default_image = session.paraxial().image_s_mm  # object at infinity, ZMX wavelength
    session.set_source(_laser(C["override_lambda_um"]))
    session.set_object_distance(C["override_object_before_v1_mm"])
    assert abs(session.paraxial().image_s_mm - default_image) >= C["min_shift_vs_zmx_lambda_mm"]


def test_override_leaves_system_surfaces_unchanged():
    session = _open_session()
    surfaces_before = tuple(session.system.surfaces)
    session.set_source(_laser(C["override_lambda_um"]))
    session.set_object_distance(C["override_object_before_v1_mm"])
    assert tuple(session.system.surfaces) == surfaces_before


def test_override_leaves_lens_system_equal_to_original():
    session = _open_session()
    system_before = session.system
    session.set_source(_laser(C["override_lambda_um"]))
    session.set_object_distance(C["override_object_before_v1_mm"])
    assert session.system == system_before
    assert hash(session.system) == hash(system_before)  # plan l.808: equal and equal hash


def test_override_leaves_zmx_defaults_unchanged():
    session = _open_session()
    defaults_before = session.zmx_defaults()
    session.set_source(_laser(C["override_lambda_um"]))
    session.set_object_distance(C["override_object_before_v1_mm"])
    assert session.zmx_defaults() == defaults_before


def test_override_changes_session_source_wavelength():
    session = _open_session()
    session.set_source(_laser(C["override_lambda_um"]))
    assert session.source.wl_um == C["override_lambda_um"]


def test_reopening_lens_restores_zmx_values():
    session = _open_session()
    session.set_source(_laser(C["override_lambda_um"]))
    session.set_object_distance(C["override_object_before_v1_mm"])
    assert session.open_lens(LA1131).ok
    p = session.paraxial()
    assert p.wl_um == pytest.approx(C["default_lambda_um"], abs=1e-12)
    assert math.isinf(p.object_distance_mm)


def test_led_source_distance_syncs_object_distance_last_write_wins():
    # D12: set_source(LED) sets the session distance to source.distance_mm.
    session = _open_session()
    led = LedSource(
        emitter_mm=(0.1, 0.1),
        spectrum=Spectrum(center_um=C["override_lambda_um"], fwhm_um=0.0),
        pattern="lambertian",
        pattern_param=1.0,
        distance_mm=C["override_object_before_v1_mm"],
    )
    session.set_source(led)
    p = session.paraxial()
    assert p.object_distance_mm == pytest.approx(C["override_object_before_v1_mm"], abs=1e-12)
    assert p.wl_um == pytest.approx(C["override_lambda_um"], abs=1e-12)
    expected = _yu_image_after_v2(C["override_lambda_um"], C["override_object_before_v1_mm"])
    assert p.image_s_mm - V2_S_MM == pytest.approx(expected, rel=C["tol_rel"])


def test_set_object_distance_replaces_led_distance_last_write_wins():
    session = _open_session()
    led = LedSource(
        emitter_mm=(0.1, 0.1),
        spectrum=Spectrum(center_um=C["override_lambda_um"], fwhm_um=0.0),
        pattern="lambertian",
        pattern_param=1.0,
        distance_mm=100.0,
    )
    session.set_source(led)
    session.set_object_distance(C["override_object_before_v1_mm"])
    assert session.source.distance_mm == pytest.approx(C["override_object_before_v1_mm"], abs=1e-12)


@pytest.mark.gui
def test_source_panel_shows_zmx_defaults_after_attach():
    # GUI part of AC-22 (W6): panel widgets are filled from SourceDefaults.
    # Spin boxes are located by the objectNames fixed in source_panel.py.
    from PySide6.QtWidgets import QApplication, QDoubleSpinBox

    app = QApplication.instance() or QApplication([])
    assert app is not None
    session = _open_session()
    panel = _resolve("gui.source_panel")(parent=None)
    panel.set_session(session)
    wl_box = panel.findChild(QDoubleSpinBox, "laser_wl_nm")
    d_box = panel.findChild(QDoubleSpinBox, "laser_diameter_mm")
    assert wl_box is not None and d_box is not None
    wl = C["default_lambda_um"]
    assert math.isclose(wl_box.value(), wl * 1000.0, abs_tol=1e-3)  # objectName says nm
    assert math.isclose(d_box.value(), C["default_beam_diameter_mm"], abs_tol=1e-6)
