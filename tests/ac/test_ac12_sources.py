"""AC-12: source parameters through the GUI panel and the GSM M² laser model (plan l.798, M5, R6).

GUI part: the source panel is driven only through widgets found by ``objectName``
(convention in ``ccr/ac12-sources.md``), and the result is read back from ``session.source``.
Model part: ``gsm_modes`` is checked against independent formulas written in this file.
Constants come from ``tests/data/ac_constants.toml`` [ac12].
"""

from __future__ import annotations

import importlib
import math
import tomllib
from pathlib import Path

import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import (
    GSM_POWER_CUT,
    MAX_REALTIME_MODES,
    LaserSource,
    LedSource,
    Spectrum,
)

pytestmark = [pytest.mark.ac("AC-12")]

_CONSTANTS = tomllib.loads((Path(__file__).resolve().parents[1] / "data" / "ac_constants.toml").read_text("utf-8"))
C = _CONSTANTS["ac12"]
M2C = C["m2_model"]
LASER_IN = C["gui_laser"]
LED_IN = C["gui_led"]


def _resolve(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


# --- GUI helpers ------------------------------------------------------------------------------


def _qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _widget(panel, name: str):
    from PySide6.QtWidgets import QWidget

    w = panel.findChild(QWidget, name)
    assert w is not None, f"source panel has no widget with objectName {name!r}"
    return w


def _set(panel, name: str, value) -> None:
    """Enter ``value`` into the named widget the way a user would (spin box, combo, line edit)."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QAbstractSpinBox, QComboBox, QLineEdit

    w = _widget(panel, name)
    if isinstance(w, QAbstractSpinBox):
        w.setValue(value)
    elif isinstance(w, QComboBox):
        idx = w.findData(value)
        if idx < 0:
            idx = w.findText(str(value), Qt.MatchFlag.MatchFixedString)
        assert idx >= 0, f"combo {name!r} has no entry {value!r}"
        w.setCurrentIndex(idx)
    elif isinstance(w, QLineEdit):
        w.setText(repr(value) if isinstance(value, float) else str(value))
        w.editingFinished.emit()
    else:
        raise AssertionError(f"unsupported widget {type(w).__name__} for {name!r}")
    _qapp().processEvents()


def _new_panel():
    from optray.engine.mock import MockSession

    _qapp()
    panel = _resolve("gui.source_panel")(parent=None)
    session = MockSession()
    panel.set_session(session)
    _qapp().processEvents()
    return panel, session


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


# --- GUI: dataclass round trip ----------------------------------------------------------------


@pytest.mark.gui
@pytest.mark.wip
def test_laser_gui_inputs_reach_the_session_laser_source_within_roundtrip_tolerance():
    panel, session = _new_panel()
    _set(panel, "source_kind", "laser")
    _set(panel, "laser_wl_nm", LASER_IN["lambda_nm"])
    _set(panel, "laser_w0_mm", LASER_IN["w0_mm"])
    _set(panel, "laser_waist_mm", LASER_IN["waist_mm"])
    _set(panel, "laser_m2", LASER_IN["m2"])

    src = session.source
    tol = C["tol_gui_roundtrip"]
    assert isinstance(src, LaserSource)
    assert _close(src.wl_um, LASER_IN["lambda_nm"] / 1000.0, tol)
    assert all(_close(w, LASER_IN["w0_mm"], tol) for w in src.w0_mm)
    assert _close(src.waist_s_mm, LASER_IN["waist_mm"], tol)
    assert all(_close(m, LASER_IN["m2"], tol) for m in src.m2)


@pytest.mark.gui
@pytest.mark.wip
def test_led_gui_inputs_reach_the_session_led_source_within_roundtrip_tolerance():
    panel, session = _new_panel()
    _set(panel, "source_kind", "led")
    _set(panel, "led_emitter_x_mm", LED_IN["emitter_mm"][0])
    _set(panel, "led_emitter_y_mm", LED_IN["emitter_mm"][1])
    _set(panel, "led_center_nm", LED_IN["center_nm"])
    _set(panel, "led_fwhm_nm", LED_IN["fwhm_nm"])
    _set(panel, "led_pattern", LED_IN["pattern"])
    _set(panel, "led_pattern_param", float(LED_IN["lambertian_m"]))
    _set(panel, "led_illumination", LED_IN["illumination"])
    _set(panel, "led_f_condenser_mm", LED_IN["kohler_f_mm"])

    src = session.source
    tol = C["tol_gui_roundtrip"]
    assert isinstance(src, LedSource)
    assert all(_close(a, b, tol) for a, b in zip(src.emitter_mm, LED_IN["emitter_mm"], strict=True))
    assert isinstance(src.spectrum, Spectrum)
    assert _close(src.spectrum.center_um, LED_IN["center_nm"] / 1000.0, tol)
    assert _close(src.spectrum.fwhm_um, LED_IN["fwhm_nm"] / 1000.0, tol)
    assert src.pattern == LED_IN["pattern"]
    assert _close(src.pattern_param, float(LED_IN["lambertian_m"]), tol)
    assert src.illumination == LED_IN["illumination"]
    assert src.f_condenser_mm is not None
    assert _close(src.f_condenser_mm, LED_IN["kohler_f_mm"], tol)


@pytest.mark.gui
@pytest.mark.wip
def test_panel_shows_session_laser_values_back_in_widgets_without_drift():
    from optray.engine.mock import MockSession

    _qapp()
    session = MockSession()
    laser = LaserSource(
        wl_um=LASER_IN["lambda_nm"] / 1000.0,
        w0_mm=(LASER_IN["w0_mm"], LASER_IN["w0_mm"]),
        waist_s_mm=LASER_IN["waist_mm"],
        m2=(LASER_IN["m2"], LASER_IN["m2"]),
    )
    session.set_source(laser)
    panel = _resolve("gui.source_panel")(parent=None)
    panel.set_session(session)
    _qapp().processEvents()

    assert _widget(panel, "laser_wl_nm").value() == pytest.approx(LASER_IN["lambda_nm"], abs=C["tol_gui_roundtrip"] * 1e3)
    assert _widget(panel, "laser_w0_mm").value() == pytest.approx(LASER_IN["w0_mm"], abs=C["tol_gui_roundtrip"])
    assert _widget(panel, "laser_waist_mm").value() == pytest.approx(LASER_IN["waist_mm"], abs=C["tol_gui_roundtrip"])
    assert _widget(panel, "laser_m2").value() == pytest.approx(LASER_IN["m2"], abs=C["tol_gui_roundtrip"])


# --- Model: independent GSM oracle ------------------------------------------------------------


def _true_beta(m2: float) -> float:
    return (m2 - 1.0) / (m2 + 1.0)


def _smallest_k(beta: float, cut: float) -> int:
    k = 1
    while 1.0 - beta**k < cut:
        k += 1
    return k


def _renormalised_beta(m2: float, k: int) -> float:
    """Solve M² = Σ (2n+1) p_n for the truncated geometric weights p_n ∝ β^n, n < k, by bisection."""

    def m2_eff(b: float) -> float:
        p = [b**n for n in range(k)]
        return sum((2 * n + 1) * w for n, w in enumerate(p)) / sum(p)

    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if m2_eff(mid) < m2:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _laser(m2=(M2C["m2"], M2C["m2"]), w0=(LASER_IN["w0_mm"],) * 2, wl_um=LASER_IN["lambda_nm"] / 1000.0):
    return LaserSource(wl_um=wl_um, w0_mm=w0, waist_s_mm=0.0, m2=m2)


def _modes(laser: LaserSource):
    return _resolve("gsm_modes")(laser)


def test_oracle_true_beta_and_renormalised_beta_match_table_constants():
    beta = _true_beta(M2C["m2"])
    k = _smallest_k(beta, M2C["power_cut"])
    assert beta == pytest.approx(M2C["beta_true"], abs=5e-5)
    assert k == M2C["modes_per_axis"]
    assert _renormalised_beta(M2C["m2"], k) == pytest.approx(M2C["beta_renorm"], abs=5e-5)


def test_gsm_power_cut_constant_equals_table_power_cut():
    assert GSM_POWER_CUT == M2C["power_cut"]


def test_gsm_modes_returns_nine_modes_for_m2_1p2_isotropic():
    assert len(_modes(_laser())) == M2C["n_modes_2d"]


def test_gsm_mode_orders_cover_zero_to_two_on_each_axis():
    modes = _modes(_laser())
    orders = {(mode.m, mode.n) for mode in modes}
    k = M2C["modes_per_axis"]
    assert orders == {(m, n) for m in range(k) for n in range(k)}


def test_gsm_mode_count_fits_the_realtime_budget():
    assert len(_modes(_laser())) <= M2C["max_realtime_modes"] == MAX_REALTIME_MODES


def test_gsm_mode_weights_sum_to_one():
    assert sum(mode.weight for mode in _modes(_laser())) == pytest.approx(1.0, abs=1e-9)


def test_gsm_mode_weights_are_positive_and_decrease_with_order():
    w = {(mode.m, mode.n): mode.weight for mode in _modes(_laser())}
    assert all(v > 0 for v in w.values())
    assert w[(0, 0)] > w[(1, 0)] > w[(2, 0)]
    assert w[(0, 0)] > w[(0, 1)] > w[(0, 2)]


def test_gsm_renormalised_beta_is_recovered_from_weight_ratios():
    w = {(mode.m, mode.n): mode.weight for mode in _modes(_laser())}
    beta_prime = _renormalised_beta(M2C["m2"], M2C["modes_per_axis"])
    assert w[(1, 0)] / w[(0, 0)] == pytest.approx(beta_prime, rel=1e-3)
    assert w[(2, 0)] / w[(1, 0)] == pytest.approx(beta_prime, rel=1e-3)


def test_gsm_2d_weights_factorise_into_per_axis_weights():
    w = {(mode.m, mode.n): mode.weight for mode in _modes(_laser())}
    for m in range(3):
        for n in range(3):
            assert w[(m, n)] * w[(0, 0)] == pytest.approx(w[(m, 0)] * w[(0, n)], rel=1e-9)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_gsm_effective_m2_matches_requested_m2_within_tolerance(axis):
    modes = _modes(_laser())
    order = (lambda mode: mode.m) if axis == "x" else (lambda mode: mode.n)
    m2_eff = sum(mode.weight * (2 * order(mode) + 1) for mode in modes)
    assert m2_eff == pytest.approx(M2C["m2"], rel=M2C["tol_rel_m2_eff"])


def test_gsm_basis_width_equals_w0_over_sqrt_m2_on_both_axes():
    laser = _laser(w0=(2.5, 1.5))
    for mode in _modes(laser):
        assert mode.w_b_mm[0] == pytest.approx(2.5 / math.sqrt(M2C["m2"]), rel=1e-9)
        assert mode.w_b_mm[1] == pytest.approx(1.5 / math.sqrt(M2C["m2"]), rel=1e-9)


def test_gsm_waist_second_moment_radius_equals_w0_at_the_waist():
    modes = _modes(_laser())
    # Intensity second-moment radius² of HG_m with basis width w_b is w_b²(2m+1); modes add as intensities.
    w2 = sum(mode.weight * mode.w_b_mm[0] ** 2 * (2 * mode.m + 1) for mode in modes)
    assert math.sqrt(w2) == pytest.approx(LASER_IN["w0_mm"], rel=M2C["tol_rel_m2_eff"])


def test_gsm_beam_radius_at_three_rayleigh_lengths_matches_embedded_gaussian_formula():
    laser = _laser()
    wl_mm = laser.wl_um * 1e-3
    w0, m2 = LASER_IN["w0_mm"], M2C["m2"]
    z = M2C["wz_check_at_zR"] * math.pi * w0**2 / (m2 * wl_mm)  # z = 3 z_R with z_R = π w0² / (M² λ)
    expected = w0 * math.sqrt(1.0 + (m2 * wl_mm * z / (math.pi * w0**2)) ** 2)
    # Every HG mode of basis width w_b spreads with the same Rayleigh length z_b = π w_b² / λ = z_R.
    w2 = 0.0
    for mode in _modes(laser):
        z_b = math.pi * mode.w_b_mm[0] ** 2 / wl_mm
        w2 += mode.weight * mode.w_b_mm[0] ** 2 * (2 * mode.m + 1) * (1.0 + (z / z_b) ** 2)
    assert math.sqrt(w2) == pytest.approx(expected, rel=M2C["tol_rel_wz"])


def test_gsm_single_mode_for_unit_m2():
    modes = _modes(_laser(m2=(1.0, 1.0)))
    assert len(modes) == 1
    assert (modes[0].m, modes[0].n) == (0, 0)
    assert modes[0].weight == pytest.approx(1.0, abs=1e-12)
    assert modes[0].w_b_mm == pytest.approx((LASER_IN["w0_mm"],) * 2, rel=1e-12)


def test_gsm_anisotropic_m2_gives_three_by_one_mode_grid():
    modes = _modes(_laser(m2=(M2C["m2"], 1.0)))
    assert {(mode.m, mode.n) for mode in modes} == {(m, 0) for m in range(M2C["modes_per_axis"])}
    assert sum(mode.weight for mode in modes) == pytest.approx(1.0, abs=1e-9)
