"""Unit tests for the source panel against MockSession (AC-12 GUI round trip, AC-22 defaults)."""

from __future__ import annotations

import math
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6 import QtCore
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QWidget

from optray.contracts.engine_api import SourceDefaults
from optray.contracts.source_imaging_types import LaserSource, LedSource, SourcePreset, Spectrum
from optray.engine.mock import MockSession
from optray.gui.source_panel import SourcePanel, validate_source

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


def test_xy_w0_and_m2_are_edited_independently(env):
    """W6: a loaded astigmatic source (w0=(1,2), M2=(1,3)) keeps y when x is edited, and y edits leave x."""
    panel, session = env
    session.set_source(LaserSource(wl_um=0.55, w0_mm=(1.0, 2.0), waist_s_mm=0.0, m2=(1.0, 3.0)))
    panel.refresh()
    assert not _w(panel, "laser_w0_linked").isChecked()
    assert not _w(panel, "laser_m2_linked").isChecked()
    _w(panel, "laser_w0_mm").setValue(3.0)
    assert session.source.w0_mm == pytest.approx((3.0, 2.0), abs=TOL)
    _w(panel, "laser_m2").setValue(2.0)
    assert session.source.m2 == pytest.approx((2.0, 3.0), abs=TOL)
    _w(panel, "laser_w0_y_mm").setValue(0.5)
    _w(panel, "laser_m2_y").setValue(1.5)
    assert session.source.w0_mm == pytest.approx((3.0, 0.5), abs=TOL)
    assert session.source.m2 == pytest.approx((2.0, 1.5), abs=TOL)


def test_y_follows_x_until_edited_then_relinks(env):
    panel, session = env
    link = _w(panel, "laser_w0_linked")
    assert link.isChecked()
    _w(panel, "laser_w0_mm").setValue(2.0)
    assert session.source.w0_mm == (2.0, 2.0)
    _w(panel, "laser_w0_y_mm").setValue(4.0)
    assert not link.isChecked()
    _w(panel, "laser_w0_mm").setValue(3.0)
    assert session.source.w0_mm == (3.0, 4.0)
    link.setChecked(True)
    assert session.source.w0_mm == (3.0, 3.0)
    _w(panel, "laser_diameter_mm").setValue(10.0)
    assert session.source.w0_mm == (5.0, 5.0)


def test_isotropic_source_loads_linked(env):
    panel, session = env
    session.set_source(LaserSource(wl_um=0.55, w0_mm=(1.5, 1.5), waist_s_mm=0.0, m2=(2.0, 2.0)))
    panel.refresh()
    assert _w(panel, "laser_w0_linked").isChecked() and _w(panel, "laser_m2_linked").isChecked()
    assert _w(panel, "laser_w0_y_mm").value() == 1.5 and _w(panel, "laser_m2_y").value() == 2.0


class _CountingSession(MockSession):
    def __init__(self):
        super().__init__()
        self.pushed: list = []

    def set_source(self, source):
        self.pushed.append(source)
        return super().set_source(source)


def _led_panel(qtbot, session):
    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(session)
    kind = _w(panel, "source_kind")
    kind.setCurrentIndex(kind.findData("led"))
    return panel


def test_invalid_input_never_reaches_set_source(qtbot):
    session = _CountingSession()
    panel = _led_panel(qtbot, session)
    pat = _w(panel, "led_pattern")
    pat.setCurrentIndex(pat.findData("gaussian"))
    n = len(session.pushed)
    _w(panel, "led_pattern_param").setValue(0.0)  # Gaussian divergence 0 is not a source
    assert len(session.pushed) == n
    assert _w(panel, "source_error").isVisibleTo(panel) and "Gaussian" in _w(panel, "source_error").text()
    _w(panel, "led_pattern_param").setValue(2.0)  # > pi/2
    assert len(session.pushed) == n
    _w(panel, "led_pattern_param").setValue(0.4)
    assert len(session.pushed) == n + 1 and not _w(panel, "source_error").isVisibleTo(panel)
    assert all(validate_source(s) is None for s in session.pushed)


def test_validate_source_rejects_bad_values():
    ok = LaserSource(wl_um=0.5, w0_mm=(1.0, 1.0), waist_s_mm=0.0, m2=(1.0, 1.0))
    assert validate_source(ok) is None
    for bad in (
        replace(ok, wl_um=0.0),
        replace(ok, wl_um=math.nan),
        replace(ok, w0_mm=(1.0, 0.0)),
        replace(ok, w0_mm=(math.inf, 1.0)),
        replace(ok, m2=(1.0, 0.9)),
        replace(ok, waist_s_mm=math.nan),
    ):
        assert validate_source(bad)
    led = LedSource(
        emitter_mm=(1.0, 1.0), spectrum=Spectrum(0.53, 0.03), pattern="lambertian", pattern_param=1.0, distance_mm=100.0
    )
    assert validate_source(led) is None
    for bad in (
        replace(led, emitter_mm=(0.0, 1.0)),
        replace(led, distance_mm=math.inf),
        replace(led, distance_mm=-1.0),
        replace(led, spectrum=Spectrum(0.53, -0.01)),
        replace(led, pattern_param=-1.0),
        replace(led, pattern="gaussian", pattern_param=0.0),
        replace(led, illumination="kohler", f_condenser_mm=None),
        replace(led, illumination="kohler", f_condenser_mm=0.0),
    ):
        assert validate_source(bad)


def test_engine_rejection_is_shown_not_raised(qtbot):
    class _Rejecting(MockSession):
        def set_source(self, source):
            raise ValueError("needs too many modes")

    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(_Rejecting())
    got = []
    panel.source_pushed.connect(got.append)
    _w(panel, "laser_m2").setValue(5.0)
    assert not got
    assert "too many modes" in _w(panel, "source_error").text()


def test_pattern_parameter_is_remembered_per_pattern(qtbot):
    session = _CountingSession()
    panel = _led_panel(qtbot, session)
    pat = _w(panel, "led_pattern")
    _w(panel, "led_pattern_param").setValue(20.0)  # Lambertian m
    pat.setCurrentIndex(pat.findData("gaussian"))
    assert 0.0 < _w(panel, "led_pattern_param").value() < math.pi / 2
    assert validate_source(session.source) is None
    pat.setCurrentIndex(pat.findData("lambertian"))
    assert _w(panel, "led_pattern_param").value() == 20.0
    assert session.source.pattern_param == 20.0


def test_d12_object_distance_write_is_shown_back(qtbot):
    """D12 last write wins: set_object_distance replaces the LED distance and the widget follows on refresh."""
    session = MockSession()
    panel = _led_panel(qtbot, session)
    _w(panel, "led_distance_mm").setValue(120.0)
    assert session.paraxial().object_distance_mm == 120.0
    assert "120" in _w(panel, "source_distance_note").text()
    session.set_object_distance(80.0)
    panel.refresh()
    assert _w(panel, "led_distance_mm").value() == 80.0
    assert "80" in _w(panel, "source_distance_note").text()
    # a laser keeps its own position; the LED page still starts from the session distance
    session.set_source(LaserSource(wl_um=0.55, w0_mm=(1.0, 1.0), waist_s_mm=-5.0, m2=(1.0, 1.0)))
    session.set_object_distance(60.0)
    panel.refresh()
    assert _w(panel, "led_distance_mm").value() == 60.0
    assert _w(panel, "laser_waist_mm").value() == -5.0
    assert "laser keeps" in _w(panel, "source_distance_note").text()


def test_led_widgets_round_trip_all_fields(qtbot):
    led = LedSource(
        emitter_mm=(0.5, 1.5), spectrum=Spectrum(0.62, 0.02), pattern="gaussian", pattern_param=0.35,
        distance_mm=75.0, illumination="kohler", f_condenser_mm=40.0,
    )  # fmt: skip
    session = MockSession()
    session.set_source(led)
    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(session)
    assert panel.current_source() == led


def test_preset_tooltips_carry_provenance_and_invalid_preset_is_refused(qtbot):
    good = SourcePreset(
        "Good", LaserSource(wl_um=1.03, w0_mm=(3.0, 3.0), waist_s_mm=0.0, m2=(1.1, 1.1)), "datasheet A p.3"
    )
    bad = SourcePreset("Bad", LaserSource(wl_um=1.03, w0_mm=(0.0, 3.0), waist_s_mm=0.0, m2=(1.1, 1.1)), "typo")
    session = _CountingSession()
    panel = SourcePanel(presets=[good, bad])
    qtbot.addWidget(panel)
    panel.set_session(session)
    combo = _w(panel, "source_preset")
    tip = QtCore.Qt.ItemDataRole.ToolTipRole
    assert combo.itemData(1, tip) == "datasheet A p.3" and combo.itemData(2, tip) == "typo"
    combo.setCurrentIndex(1)
    assert combo.toolTip() == "datasheet A p.3"
    n = len(session.pushed)
    combo.setCurrentIndex(2)
    assert len(session.pushed) == n and "Bad" in _w(panel, "source_error").text()


def test_builtin_presets_all_valid_and_have_provenance(qtbot):
    from optray.sources.presets import list_presets

    presets = list_presets()
    assert presets
    for p in presets:
        assert p.provenance.strip(), p.name
        assert validate_source(p.source) is None, p.name
    panel = SourcePanel(presets=presets)
    qtbot.addWidget(panel)
    combo = _w(panel, "source_preset")
    assert combo.count() == len(presets) + 1
    for i, p in enumerate(presets, start=1):
        assert combo.itemData(i, QtCore.Qt.ItemDataRole.ToolTipRole) == p.provenance


@pytest.fixture
def real_session():
    from optray.engine.session import Session

    s = Session()
    yield s
    s.close()


def test_panel_with_real_session_round_trip(qtbot, real_session):
    """Real Session (closed in teardown): astigmatic laser edit and LED distance, D12, both reflected back."""
    lens = Path(__file__).resolve().parents[2] / "data" / "zmx" / "LA1131.zmx"
    assert real_session.open_lens(lens).ok
    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(real_session)
    assert _w(panel, "laser_diameter_mm").value() == pytest.approx(real_session.zmx_defaults().beam_diameter_mm)
    _w(panel, "laser_w0_y_mm").setValue(0.7)
    _w(panel, "laser_m2_y").setValue(1.3)
    src = real_session.source
    assert src.w0_mm[1] == pytest.approx(0.7) and src.w0_mm[0] != src.w0_mm[1]
    assert src.m2 == pytest.approx((1.0, 1.3))
    kind = _w(panel, "source_kind")
    kind.setCurrentIndex(kind.findData("led"))
    _w(panel, "led_distance_mm").setValue(150.0)
    assert real_session.paraxial().object_distance_mm == 150.0
    real_session.set_object_distance(90.0)
    panel.refresh()
    assert _w(panel, "led_distance_mm").value() == 90.0


def test_emitter_size_cannot_be_zero(env):
    """Review R7 L2: a zero-size emitter is rejected by the spin box (minimum > 0)."""
    panel, _session = env
    for name in ("led_emitter_x_mm", "led_emitter_y_mm"):
        sb = _w(panel, name)
        sb.setValue(0.0)
        assert sb.value() > 0.0


def test_refused_preset_reverts_combo_to_last_accepted_entry(qtbot):
    """I6 R3 LOW-5: the combo must not keep showing a preset that was refused."""
    good = SourcePreset("Good", LaserSource(wl_um=1.03, w0_mm=(3.0, 3.0), waist_s_mm=0.0, m2=(1.1, 1.1)), "prov A")
    bad = SourcePreset("Bad", LaserSource(wl_um=1.03, w0_mm=(0.0, 3.0), waist_s_mm=0.0, m2=(1.1, 1.1)), "typo")
    session = _CountingSession()
    panel = SourcePanel(presets=[good, bad])
    qtbot.addWidget(panel)
    panel.set_session(session)
    combo = _w(panel, "source_preset")
    combo.setCurrentIndex(2)  # refused from Custom -> back to Custom
    assert combo.currentIndex() == 0 and combo.toolTip() == ""
    assert "Bad" in _w(panel, "source_error").text()
    combo.setCurrentIndex(1)
    assert combo.currentIndex() == 1
    combo.setCurrentIndex(2)  # refused after an accepted preset -> back to it
    assert combo.currentIndex() == 1 and combo.toolTip() == "prov A"
    assert session.source == good.source and "Bad" in _w(panel, "source_error").text()
    _w(panel, "laser_m2").setValue(2.0)  # an edit returns to Custom, which becomes the last accepted entry
    combo.setCurrentIndex(2)
    assert combo.currentIndex() == 0


# -- W7 M1: object (mask) distance for every source ---------------------------------------------


class _InfSession(MockSession):
    """Mock whose ZMX object is at infinity, like LA1131."""

    def zmx_defaults(self):
        return SourceDefaults(wl_um=0.5876, object_distance_mm=math.inf, beam_diameter_mm=22.86)

    def __init__(self):
        super().__init__()
        self.set_object_distance(math.inf)
        self.distances: list[float] = []

    def set_object_distance(self, distance_mm):
        if hasattr(self, "distances"):
            self.distances.append(distance_mm)
        return super().set_object_distance(distance_mm)


def _inf_panel(qtbot):
    session = _InfSession()
    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(session)
    return panel, session


def test_laser_page_shows_zmx_object_at_infinity(qtbot):
    panel, _ = _inf_panel(qtbot)
    assert _w(panel, "laser_object_infinity").isChecked()
    assert not _w(panel, "laser_object_distance_mm").isEnabled()


def test_laser_object_distance_calls_set_object_distance(qtbot):
    panel, session = _inf_panel(qtbot)
    inf = _w(panel, "laser_object_infinity")
    inf.setChecked(False)
    assert math.isfinite(session.paraxial().object_distance_mm)
    assert _w(panel, "laser_object_distance_mm").isEnabled()
    _w(panel, "laser_object_distance_mm").setValue(250.0)
    assert session.paraxial().object_distance_mm == 250.0
    assert isinstance(session.source, LaserSource)  # the laser keeps its own position (D12)
    inf.setChecked(True)
    assert math.isinf(session.paraxial().object_distance_mm)
    assert not _w(panel, "laser_object_distance_mm").isEnabled()


def test_object_distance_echoes_external_write_on_refresh(qtbot):
    panel, session = _inf_panel(qtbot)
    session.set_object_distance(80.0)
    panel.refresh()
    assert not _w(panel, "laser_object_infinity").isChecked()
    assert _w(panel, "laser_object_distance_mm").value() == 80.0
    session.set_object_distance(math.inf)
    panel.refresh()
    assert _w(panel, "laser_object_infinity").isChecked()


def test_reset_restores_object_distance_written_by_led_page(qtbot):
    """AC-22 style: ZMX values are the initial values; Reset brings the distance back, not only wl/beam."""
    panel, session = _inf_panel(qtbot)
    kind = _w(panel, "source_kind")
    kind.setCurrentIndex(kind.findData("led"))
    _w(panel, "led_distance_mm").setValue(150.0)
    assert session.paraxial().object_distance_mm == 150.0
    _w(panel, "source_reset").click()
    assert isinstance(session.source, LaserSource)
    assert math.isinf(session.paraxial().object_distance_mm)
    assert _w(panel, "laser_object_infinity").isChecked()


def test_reset_restores_finite_zmx_distance_after_laser_override(qtbot):
    session = MockSession()
    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(session)
    zmx_d = session.zmx_defaults().object_distance_mm
    _w(panel, "laser_object_infinity").setChecked(True)
    assert math.isinf(session.paraxial().object_distance_mm)
    _w(panel, "source_reset").click()
    assert session.paraxial().object_distance_mm == zmx_d
    assert _w(panel, "laser_object_distance_mm").value() == zmx_d


def test_object_distance_rejection_is_shown(qtbot):
    class _Rejecting(_InfSession):
        def set_object_distance(self, distance_mm):
            if distance_mm == 123.0:
                raise ValueError("bad distance")
            return super().set_object_distance(distance_mm)

    session = _Rejecting()
    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(session)
    _w(panel, "laser_object_infinity").setChecked(False)
    _w(panel, "laser_object_distance_mm").setValue(123.0)
    assert "bad distance" in _w(panel, "source_error").text()


def test_real_session_la1131_object_distance_from_laser_page(qtbot, real_session):
    lens = Path(__file__).resolve().parents[2] / "data" / "zmx" / "LA1131.zmx"
    assert real_session.open_lens(lens).ok
    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(real_session)
    assert _w(panel, "laser_object_infinity").isChecked()
    _w(panel, "laser_object_infinity").setChecked(False)
    _w(panel, "laser_object_distance_mm").setValue(300.0)
    assert real_session.paraxial().object_distance_mm == 300.0
    _w(panel, "source_reset").click()
    assert math.isinf(real_session.paraxial().object_distance_mm)


# -- W7 round 2 ---------------------------------------------------------------------------------


class _OrderSession(_InfSession):
    """Records set_source / set_object_distance order and refuses an LED at a non-finite distance."""

    def __init__(self):
        self.events: list[str] = []
        super().__init__()

    def set_source(self, source):
        self.events.append("source")
        return super().set_source(source)

    def set_object_distance(self, distance_mm):
        self.events.append("distance")
        if isinstance(self.source, LedSource) and not math.isfinite(distance_mm):
            raise ValueError("an LED needs a finite distance")
        return super().set_object_distance(distance_mm)


def test_laser_page_distance_survives_switch_to_led(qtbot):
    """R2-1: a distance written on the laser page must not be overwritten by a stale LED spin."""
    panel, session = _inf_panel(qtbot)
    _w(panel, "laser_object_infinity").setChecked(False)
    _w(panel, "laser_object_distance_mm").setValue(200.0)
    kind = _w(panel, "source_kind")
    kind.setCurrentIndex(kind.findData("led"))
    assert _w(panel, "led_distance_mm").value() == 200.0
    assert session.source.distance_mm == 200.0
    assert session.paraxial().object_distance_mm == 200.0


def test_led_page_distance_survives_switch_to_laser_and_back(qtbot):
    panel, session = _inf_panel(qtbot)
    kind = _w(panel, "source_kind")
    kind.setCurrentIndex(kind.findData("led"))
    _w(panel, "led_distance_mm").setValue(80.0)
    kind.setCurrentIndex(kind.findData("laser"))
    assert _w(panel, "laser_object_distance_mm").value() == 80.0
    assert session.paraxial().object_distance_mm == 80.0
    _w(panel, "laser_object_distance_mm").setValue(90.0)
    kind.setCurrentIndex(kind.findData("led"))
    assert session.source.distance_mm == 90.0


def test_switch_to_led_after_infinite_laser_distance_uses_a_finite_distance(qtbot):
    panel, session = _inf_panel(qtbot)
    assert _w(panel, "laser_object_infinity").isChecked()
    kind = _w(panel, "source_kind")
    kind.setCurrentIndex(kind.findData("led"))
    assert math.isfinite(session.source.distance_mm)
    assert not _w(panel, "source_error").isVisibleTo(panel)


def test_reset_from_led_pushes_source_before_distance(qtbot):
    """R2-2: never install an LED at infinite distance, not even briefly."""
    session = _OrderSession()
    panel = SourcePanel()
    qtbot.addWidget(panel)
    panel.set_session(session)
    kind = _w(panel, "source_kind")
    kind.setCurrentIndex(kind.findData("led"))
    _w(panel, "led_distance_mm").setValue(150.0)
    session.events.clear()
    _w(panel, "source_reset").click()
    assert session.events == ["source", "distance"]
    assert isinstance(session.source, LaserSource)
    assert math.isinf(session.paraxial().object_distance_mm)
    assert not _w(panel, "source_error").isVisibleTo(panel)
