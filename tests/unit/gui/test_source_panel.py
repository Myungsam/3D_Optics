"""Unit tests for the source panel against MockSession (AC-12 GUI round trip, AC-22 defaults)."""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QWidget

from optray.contracts.engine_api import SourceDefaults
from optray.contracts.source_imaging_types import LaserSource, LedSource, SourcePreset, Spectrum
from optray.engine.mock import MockSession
from optray.gui.source_panel import SourcePanel

pytestmark = pytest.mark.gui

_C = tomllib.loads((Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml").read_text("utf-8"))
TOL = _C["ac12"]["tol_gui_roundtrip"]


def _w(panel: SourcePanel, name: str):
    w = panel.findChild(QWidget, name)
    assert w is not None, name
    return w


@pytest.fixture
def env(qtbot):
    session = MockSession()
    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(session)
    return panel, session


def test_constructible_as_panel_factory_without_session(qtbot):
    panel = SourcePanel(parent=None)
    qtbot.addWidget(panel)
    panel.set_session  # noqa: B018 - protocol member exists
    assert panel.current_source() is not None


def test_edit_pushes_laser_immediately(env):
    panel, session = env
    _w(panel, "source_kind").setCurrentIndex(0)
    _w(panel, "laser_wl_nm").setValue(1030.0)
    _w(panel, "laser_w0_mm").setValue(2.5)
    _w(panel, "laser_waist_mm").setValue(-20.0)
    _w(panel, "laser_m2").setValue(1.2)
    src = session.source
    assert isinstance(src, LaserSource)
    assert math.isclose(src.wl_um, 1.03, rel_tol=TOL)
    assert src.w0_mm == (2.5, 2.5)
    assert src.waist_s_mm == -20.0
    assert src.m2 == (1.2, 1.2)


def test_led_kohler_and_direct_condenser(env):
    panel, session = env
    kind = _w(panel, "source_kind")
    kind.setCurrentIndex(kind.findData("led"))
    illum = _w(panel, "led_illumination")
    illum.setCurrentIndex(illum.findData("kohler"))
    _w(panel, "led_f_condenser_mm").setValue(100.0)
    src = session.source
    assert isinstance(src, LedSource)
    assert src.illumination == "kohler" and src.f_condenser_mm == 100.0
    assert _w(panel, "led_f_condenser_mm").isEnabled()
    illum.setCurrentIndex(illum.findData("direct"))
    assert session.source.f_condenser_mm is None
    assert not _w(panel, "led_f_condenser_mm").isEnabled()


def test_led_pattern_param_label_and_values(env):
    panel, session = env
    kind = _w(panel, "source_kind")
    kind.setCurrentIndex(kind.findData("led"))
    pat = _w(panel, "led_pattern")
    pat.setCurrentIndex(pat.findData("gaussian"))
    _w(panel, "led_pattern_param").setValue(0.3)
    assert session.source.pattern == "gaussian"
    assert session.source.pattern_param == 0.3
    assert "rad" in panel.led_param_label.text()
    _w(panel, "led_center_nm").setValue(530.0)
    _w(panel, "led_fwhm_nm").setValue(30.0)
    assert session.source.spectrum == Spectrum(center_um=0.53, fwhm_um=0.03)


def test_session_source_shown_without_drift_and_no_push(qtbot):
    session = MockSession()
    laser = LaserSource(wl_um=1.03, w0_mm=(2.5, 2.5), waist_s_mm=-20.0, m2=(1.2, 1.2))
    session.set_source(laser)
    gen = session.generation
    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(session)
    assert session.generation == gen
    assert _w(panel, "laser_wl_nm").value() == pytest.approx(1030.0, abs=TOL)
    assert _w(panel, "laser_w0_mm").value() == pytest.approx(2.5, abs=TOL)
    assert _w(panel, "laser_diameter_mm").value() == pytest.approx(5.0, abs=TOL)
    assert _w(panel, "laser_waist_mm").value() == pytest.approx(-20.0, abs=TOL)
    assert _w(panel, "laser_m2").value() == pytest.approx(1.2, abs=TOL)


def test_diameter_and_w0_stay_linked(env):
    panel, session = env
    _w(panel, "laser_diameter_mm").setValue(8.0)
    assert _w(panel, "laser_w0_mm").value() == 4.0
    assert session.source.w0_mm == (4.0, 4.0)
    _w(panel, "laser_w0_mm").setValue(1.5)
    assert _w(panel, "laser_diameter_mm").value() == 3.0


class _NoSourceSession(MockSession):
    @property
    def source(self):
        return None

    def zmx_defaults(self):
        return SourceDefaults(wl_um=0.5876, object_distance_mm=math.inf, beam_diameter_mm=22.86)


def test_zmx_defaults_seed_widgets_when_no_source(qtbot):
    session = _NoSourceSession()
    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(session)
    vals = [w.value() for w in panel.findChildren(QDoubleSpinBox)]
    assert any(math.isclose(v, 587.6, abs_tol=1e-6) for v in vals)
    assert any(math.isclose(v, 22.86, abs_tol=1e-9) for v in vals)
    assert _w(panel, "led_distance_mm").value() == 100.0  # infinity falls back


def test_reset_button_pushes_zmx_defaults(qtbot):
    session = _NoSourceSession()
    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(session)
    btn = _w(panel, "source_reset")
    assert btn.isEnabled()
    btn.click()
    src = session._source
    assert isinstance(src, LaserSource)
    assert math.isclose(src.wl_um, 0.5876, rel_tol=1e-12)
    assert math.isclose(src.w0_mm[0], 11.43, rel_tol=1e-12)


def test_preset_applies_and_edit_returns_to_custom(qtbot):
    preset = SourcePreset(
        name="Test laser",
        source=LaserSource(wl_um=1.03, w0_mm=(3.0, 3.0), waist_s_mm=5.0, m2=(1.1, 1.1)),
        provenance="unit test",
    )
    session = MockSession()
    panel = SourcePanel(presets=[preset])
    qtbot.addWidget(panel)
    panel.set_session(session)
    combo = _w(panel, "source_preset")
    combo.setCurrentIndex(1)
    assert session.source == preset.source
    assert _w(panel, "laser_w0_mm").value() == 3.0
    _w(panel, "laser_m2").setValue(1.5)
    assert combo.currentIndex() == 0
    assert session.source.m2 == (1.5, 1.5)


def test_pushed_signal_emits_source(env, qtbot):
    panel, _ = env
    with qtbot.waitSignal(panel.source_pushed, timeout=500) as sig:
        _w(panel, "laser_m2").setValue(2.0)
    assert isinstance(sig.args[0], LaserSource)
    assert QApplication.instance() is not None


def test_anisotropic_laser_keeps_its_ratio_when_edited(env):
    """Review R7 L1: editing an isotropic widget must not flatten a loaded w0=(1,2), M2=(1,3) source."""
    panel, session = env
    session.set_source(LaserSource(wl_um=0.55, w0_mm=(1.0, 2.0), waist_s_mm=0.0, m2=(1.0, 3.0)))
    panel.refresh()
    _w(panel, "laser_w0_mm").setValue(3.0)
    assert session.source.w0_mm == pytest.approx((3.0, 6.0), abs=TOL)
    _w(panel, "laser_m2").setValue(2.0)
    assert session.source.m2 == pytest.approx((2.0, 6.0), abs=TOL)


def test_emitter_size_cannot_be_zero(env):
    """Review R7 L2: a zero-size emitter is rejected by the spin box (minimum > 0)."""
    panel, _session = env
    for name in ("led_emitter_x_mm", "led_emitter_y_mm"):
        sb = _w(panel, name)
        sb.setValue(0.0)
        assert sb.value() > 0.0
