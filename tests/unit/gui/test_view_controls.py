"""ViewControls tests (offscreen): z end, grid size; against MockSession and fakes."""

from __future__ import annotations

from functools import partial

import pytest
from PySide6 import QtCore, QtWidgets

from optray.contracts.engine_api import S_PANELS
from optray.contracts.wave_types import GridSpec
from optray.engine.mock import MockSession
from optray.gui.view_controls import GRID_SIZES, ViewControls


@pytest.fixture
def session():
    s = MockSession(step_s=0)
    yield s
    s.close()


@pytest.fixture
def controls(qtbot, session):
    c = ViewControls()
    qtbot.addWidget(c)
    c.set_session(session)
    return c


def _commit_z(c: ViewControls, value: float) -> None:
    c.z_end.setValue(value)
    c.z_end.editingFinished.emit()


def test_starts_in_auto_and_shows_the_session_end(controls, session):
    assert controls.z_auto.isChecked() and not controls.z_end.isEnabled()
    assert controls.z_end.value() == pytest.approx(session.s_range()[1], abs=1e-3)


def test_unchecking_auto_enables_the_spin_without_touching_the_session(controls, session):
    gen = session.generation
    controls.z_auto.setChecked(False)
    assert controls.z_end.isEnabled()
    assert session.generation == gen


def test_value_sets_the_end_and_announces_the_change(controls, session, qtbot):
    controls.z_auto.setChecked(False)
    target = session.s_range()[1] + 25.0
    with qtbot.waitSignal(controls.changed, timeout=1000):
        _commit_z(controls, target)
    assert session.s_range()[1] == pytest.approx(target, abs=1e-3)
    assert controls.message.text() == ""


def test_auto_restores_the_automatic_end(controls, session, qtbot):
    auto_end = session.s_range()[1]
    controls.z_auto.setChecked(False)
    _commit_z(controls, auto_end + 25.0)
    with qtbot.waitSignal(controls.changed, timeout=1000):
        controls.z_auto.setChecked(True)
    assert session.s_range()[1] == pytest.approx(auto_end, abs=1e-3)
    assert controls.z_end.value() == pytest.approx(auto_end, abs=1e-3)
    assert not controls.z_end.isEnabled()


def test_session_error_is_a_message_not_a_crash(controls, session, qtbot):
    before = session.s_range()
    controls.z_auto.setChecked(False)
    with qtbot.assertNotEmitted(controls.changed):
        _commit_z(controls, before[0] - 5.0)  # before the range start: the session raises ValueError
    assert controls.message.text() != ""
    assert session.s_range() == before
    assert controls.z_end.value() == pytest.approx(before[1], abs=1e-3)  # the spin falls back to the real end


def test_successful_commit_clears_an_earlier_message(controls, session):
    controls.z_auto.setChecked(False)
    _commit_z(controls, session.s_range()[0] - 5.0)
    assert controls.message.text()
    _commit_z(controls, session.s_range()[1] + 5.0)
    assert controls.message.text() == ""


def test_spin_follows_the_session_end_while_auto_is_on(controls, session):
    session.set_s_end(55.0)  # e.g. a source change moved the automatic end
    controls.refresh()
    assert controls.z_end.value() == pytest.approx(55.0)


def test_spin_keeps_the_user_value_while_auto_is_off(controls, session):
    controls.z_auto.setChecked(False)
    controls.z_end.setValue(61.0)
    controls.refresh()
    assert controls.z_end.value() == pytest.approx(61.0)


def test_lens_change_resets_to_auto_without_calling_the_session(controls, session):
    controls.z_auto.setChecked(False)
    gen = session.generation
    controls.refresh(reset_auto=True)
    assert controls.z_auto.isChecked() and not controls.z_end.isEnabled()
    assert session.generation == gen


def test_replacing_the_session_resets_the_controls(controls, qtbot):
    controls.z_auto.setChecked(False)
    other = MockSession(step_s=0)
    try:
        controls.set_session(other)
        assert controls.z_auto.isChecked()
        assert controls.z_end.value() == pytest.approx(other.s_range()[1], abs=1e-3)
    finally:
        other.close()


# -- grid size -----------------------------------------------------------------------------------


class _GridSpy(MockSession):
    def __init__(self) -> None:
        super().__init__(step_s=0)
        self.grids: list[GridSpec] = []

    def set_grid(self, grid: GridSpec):
        self.grids.append(grid)
        return super().set_grid(grid)


@pytest.fixture
def spy_controls(qtbot):
    s = _GridSpy()
    c = ViewControls()
    qtbot.addWidget(c)
    c.set_session(s)
    yield c, s
    s.close()


def test_grid_combo_offers_the_four_sizes_with_512_default(spy_controls):
    c, s = spy_controls
    assert [c.grid_n.itemData(i) for i in range(c.grid_n.count())] == [256, 512, 1024, 2048] == list(GRID_SIZES)
    assert c.grid_n.currentData() == 512 and c.auto_promote.isChecked()
    assert s.grids == []  # nothing is pushed at start-up


@pytest.mark.parametrize("n,preview", [(256, 256), (1024, 256), (2048, 256)])
def test_grid_choice_maps_to_gridspec(spy_controls, qtbot, n, preview):
    c, s = spy_controls
    idx = c.grid_n.findData(n)
    with qtbot.waitSignal(c.changed, timeout=1000):
        c.grid_n.setCurrentIndex(idx)
    assert s.grids == [GridSpec(n=n, preview_n=preview, auto_promote=True)]


def test_auto_promote_checkbox_maps_to_gridspec(spy_controls, qtbot):
    c, s = spy_controls
    with qtbot.waitSignal(c.changed, timeout=1000):
        c.auto_promote.setChecked(False)
    assert s.grids == [GridSpec(n=512, preview_n=256, auto_promote=False)]


def test_2048_warns_in_its_tooltip_only(spy_controls):
    c, _ = spy_controls
    tips = {c.grid_n.itemData(i): c.grid_n.itemData(i, QtCore.Qt.ItemDataRole.ToolTipRole) for i in range(4)}
    assert tips[2048] and tips[256] is None and tips[512] is None


def test_set_grid_error_is_a_message(qtbot):
    class Bad(MockSession):
        def set_grid(self, grid):
            raise ValueError("grid too big")

    s = Bad(step_s=0)
    c = ViewControls()
    qtbot.addWidget(c)
    c.set_session(s)
    try:
        with qtbot.assertNotEmitted(c.changed):
            c.grid_n.setCurrentIndex(c.grid_n.findData(1024))
        assert "grid too big" in c.message.text()
        assert c.grid_n.currentData() == 512  # back to what the session has
    finally:
        s.close()


# -- main window: one refresh path -----------------------------------------------------------------


class _SPanel(QtWidgets.QWidget):
    current_s_changed = QtCore.Signal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.sessions: list[object] = []
        self._s = 0.0

    def set_session(self, session) -> None:
        self.sessions.append(session)

    @property
    def current_s(self) -> float:
        return self._s

    def set_current_s(self, s_mm: float) -> None:
        self._s = s_mm


class _NoIndex:
    def search(self, term, limit=50):
        return []


def _window(qtbot, session, factories=None):
    from optray.gui.main_window import MainWindow

    w = MainWindow(session, factories or {n: partial(_SPanel) for n in S_PANELS})
    qtbot.addWidget(w)
    return w


def test_window_hosts_view_controls(qtbot, session):
    w = _window(qtbot, session)
    assert isinstance(w.view_controls, ViewControls)
    assert w.view_controls.z_end.value() == pytest.approx(session.s_range()[1], abs=1e-3)


def test_z_end_change_refreshes_every_panel_once(qtbot, session):
    w = _window(qtbot, session)
    before = {n: len(p.sessions) for n, p in w.panels.items()}
    w.view_controls.z_auto.setChecked(False)
    _commit_z(w.view_controls, session.s_range()[1] + 20.0)
    assert {n: len(p.sessions) for n, p in w.panels.items()} == {n: v + 1 for n, v in before.items()}
    w._poll()  # the generation was already handled by the same path: no second refresh
    assert {n: len(p.sessions) for n, p in w.panels.items()} == {n: v + 1 for n, v in before.items()}


def test_z_end_change_moves_the_real_side_view_range(qtbot):
    from optray.gui.app import build_factories

    s = MockSession(step_s=0)
    try:
        w = _window(qtbot, s, build_factories({"lens_browser": {"lens_index": _NoIndex()}}))
        end = s.s_range()[1] + 30.0
        w.view_controls.z_auto.setChecked(False)
        _commit_z(w.view_controls, end)
        assert w.panels["side_view"]._s_range[1] == pytest.approx(end, abs=1e-3)
        w.panels["side_view"].set_current_s(end + 100.0)  # the cursor is bounded by the new end
        assert w.panels["side_view"].current_s == pytest.approx(end, abs=1e-3)
    finally:
        s.close()


def test_grid_change_refreshes_every_panel(qtbot, session):
    w = _window(qtbot, session)
    before = len(w.panels["section_view"].sessions)
    w.view_controls.grid_n.setCurrentIndex(w.view_controls.grid_n.findData(1024))
    assert len(w.panels["section_view"].sessions) == before + 1


def test_external_generation_change_goes_through_the_same_refresh(qtbot, session):
    w = _window(qtbot, session)
    before = len(w.panels["side_view"].sessions)
    session.set_object_distance(321.0)  # someone else's setter
    w._poll()
    assert len(w.panels["side_view"].sessions) == before + 1
    w._poll()
    assert len(w.panels["side_view"].sessions) == before + 1


def test_opening_a_lens_resets_the_z_end_to_auto(qtbot, session):
    class Browser(QtWidgets.QWidget):
        lens_opened = QtCore.Signal(object)

        def set_session(self, session) -> None:
            pass

    class Ok:
        ok = True

    f = {n: partial(_SPanel) for n in S_PANELS}
    f["lens_browser"] = partial(Browser)
    w = _window(qtbot, session, f)
    w.view_controls.z_auto.setChecked(False)
    w.panels["lens_browser"].lens_opened.emit(Ok())
    assert w.view_controls.z_auto.isChecked()


# -- W7 round 2: no lens is a normal state (R2-3); the controls never show a state the session dropped (R2-4) ----


class _NoLens:
    """Just enough session for ViewControls before a lens is opened: s_range() raises like the real one."""

    system = None
    generation = 0

    def s_range(self):
        raise ValueError("no lens: open a ZMX file first")

    def set_s_end(self, v):
        raise AssertionError("must not be called without a lens")

    def set_grid(self, g):
        raise AssertionError("must not be called without a lens")


def test_no_lens_disables_the_controls_and_logs_nothing(qtbot, caplog):
    c = ViewControls()
    qtbot.addWidget(c)
    with caplog.at_level("DEBUG"):
        c.set_session(_NoLens())
        c.refresh()
    assert [r for r in caplog.records if r.levelname in ("ERROR", "WARNING")] == []
    assert not any(w.isEnabled() for w in (c.z_end, c.z_auto, c.grid_n, c.auto_promote))
    assert c.message.text() == ""


def test_controls_enable_when_a_lens_appears(qtbot):
    s = MockSession(step_s=0)
    try:
        s._system = None  # no lens yet
        c = ViewControls()
        qtbot.addWidget(c)
        c.set_session(s)
        assert not c.z_auto.isEnabled()
        s._system = object()
        c.refresh()
        assert c.z_auto.isEnabled() and c.grid_n.isEnabled() and c.auto_promote.isEnabled()
        assert not c.z_end.isEnabled()  # auto is on
    finally:
        s.close()


def test_manual_end_dropped_by_the_session_switches_back_to_auto(controls, session):
    controls.z_auto.setChecked(False)
    _commit_z(controls, session.s_range()[1] + 20.0)
    session.set_s_end(None)  # e.g. open_lens / set_system restored the automatic end
    controls.refresh()
    assert controls.z_auto.isChecked() and not controls.z_end.isEnabled()
    assert controls.z_end.value() == pytest.approx(session.s_range()[1], abs=1e-3)
    assert controls.message.text().startswith("z 끝이 자동으로 바뀌었습니다")  # said, not silent
    assert f"{session.s_range()[1]:.3f}" in controls.message.text()


def test_manual_end_the_session_still_has_is_kept(controls, session):
    controls.z_auto.setChecked(False)
    end = session.s_range()[1] + 20.0
    _commit_z(controls, end)
    controls.refresh()
    assert not controls.z_auto.isChecked()
    assert controls.z_end.value() == pytest.approx(end, abs=1e-3)
    assert controls.message.text() == ""


def test_manual_end_moved_by_the_session_shows_the_session_value(controls, session):
    controls.z_auto.setChecked(False)
    _commit_z(controls, session.s_range()[1] + 20.0)
    session.set_s_end(90.0)  # someone else pinned another end
    controls.refresh()
    assert controls.z_end.value() == pytest.approx(90.0, abs=1e-3)


def test_grid_choice_survives_a_lens_change(spy_controls):
    c, s = spy_controls
    c.grid_n.setCurrentIndex(c.grid_n.findData(1024))
    c.refresh(reset_auto=True)  # open_lens does not reset the session's grid, so neither do the widgets
    assert c.grid_n.currentData() == 1024
