"""AC-23: dragging the side-view z cursor updates the section views (wave + ABCD) and the profile
view to the same s, within the latency budget (plan l.809, spec l.111; constants: [ac23]).

All implementation imports are inside the fixtures/tests so the file collects without them.
The drag is a real press-move-release through QTest on the SideView viewport (offscreen Qt).
"""

from __future__ import annotations

import importlib
import inspect
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS, S_PANELS

pytestmark = [pytest.mark.ac("AC-23"), pytest.mark.wip]

_TESTS = Path(__file__).resolve().parents[1]
_C = tomllib.loads((_TESTS / "data" / "ac_constants.toml").read_text(encoding="utf-8"))["ac23"]
S_TARGET = _C["cursor_s_mm"]  # [ac23].cursor_s_mm
TOL_S = _C["tol_abs_s_mm"]  # [ac23].tol_abs_s_mm
MAX_UPDATE_S = _C["max_update_s"]  # [ac23].max_update_s
N_WIDGETS = _C["n_widgets"]  # [ac23].n_widgets
GRID_N = _C["n"]  # [ac23].n
LENS = _TESTS / "data" / "zmx" / f"{_C['part']}.zmx"  # [ac23].part


def _resolve(key: str):
    mod, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(mod), attr)


def _pump(qapp, seconds: float) -> None:
    # A QEventLoop releases the GIL while idle; QTest.qWait holds it for the whole wait and starves the
    # scheduler's build thread (I4: the cache stayed in building_preview for 40 s).
    from PySide6 import QtCore

    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(int(seconds * 1000), loop.quit)
    loop.exec()
    qapp.processEvents()


def _wait_until(qapp, predicate, timeout_s: float = 30.0) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        qapp.processEvents()
        if predicate():
            return True
        _pump(qapp, 0.01)
    return predicate()


class _Rig:
    """Real session + main window built from the ENTRYPOINTS panel classes."""

    def __init__(self, qapp) -> None:
        from functools import partial

        from optray.contracts.wave_types import GridSpec

        self.qapp = qapp
        self.session = _resolve("session")()
        self.session.set_grid(GridSpec(n=GRID_N, auto_promote=False))
        self.session.open_lens(LENS)
        self.section_calls: list[float] = []
        self.section_results: list = []
        real_section_at = self.session.section_at

        def spy(s_mm, *args, **kwargs):
            res = real_section_at(s_mm, *args, **kwargs)
            self.section_calls.append(float(res.s_mm))
            self.section_results.append(res)
            return res

        self.session.section_at = spy
        self.session.rebuild_cache()
        assert _wait_until(qapp, lambda: self.session.cache_status().state == "ready", 60.0), (
            f"cache never became ready: {self.session.cache_status()}"
        )

        factories = {name: partial(_resolve(f"gui.{name}")) for name in S_PANELS}
        window_cls = _resolve("gui.main_window")
        params = inspect.signature(window_cls).parameters
        kwargs: dict[str, object] = {}
        positional: list[object] = []
        for pname in params:
            if pname in ("session", "sess"):
                kwargs[pname] = self.session
            elif pname in ("panels", "factories", "panel_factories"):
                kwargs[pname] = factories
        if not kwargs:
            positional = [self.session, factories]
        self.window = window_cls(*positional, **kwargs)
        if hasattr(self.window, "set_session"):
            self.window.set_session(self.session)
        self.window.resize(1400, 900)
        self.window.show()
        qapp.processEvents()
        self.panels = {}
        for name in S_PANELS:
            cls = _resolve(f"gui.{name}")
            found = self.window.findChildren(cls)
            assert len(found) == 1, f"expected exactly one {name} in main window, found {len(found)}"
            self.panels[name] = found[0]
        _pump(qapp, 0.2)

    def close(self) -> None:
        self.window.close()
        self.session.close()


@pytest.fixture(scope="module")
def rig(qapp):
    r = _Rig(qapp)
    yield r
    r.close()


def _send_move(vp, pos, buttons) -> None:
    """Deliver one mouse move to ``vp``.

    QTest.mouseMove carries no held button in offscreen PySide6, so the cursor line never sees a drag;
    an explicit QMouseEvent with ``buttons`` set does."""
    from PySide6 import QtCore, QtGui, QtWidgets

    local = QtCore.QPointF(pos)
    ev = QtGui.QMouseEvent(
        QtCore.QEvent.Type.MouseMove,
        local,
        QtCore.QPointF(vp.mapToGlobal(pos)),
        QtCore.Qt.MouseButton.NoButton,
        buttons,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(vp, ev)


def _drag_cursor_to(rig: _Rig, s_target: float) -> tuple[float, float]:
    """Real mouse drag of the SideView cursor to ``s_target``.

    Returns (t_start, t_end) around the final mouse event (the update trigger)."""
    import pyqtgraph as pg
    from PySide6 import QtCore
    from PySide6.QtTest import QTest

    qapp = rig.qapp
    view = rig.panels["side_view"]
    vb = view.plotItem.vb
    vp = view.viewport()
    left, nomod = QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier
    none = QtCore.Qt.MouseButton.NoButton

    def px(s: float) -> QtCore.QPoint:
        return view.mapFromScene(vb.mapViewToScene(QtCore.QPointF(s, 0.0)))

    # pyqtgraph drops moves arriving within 1000 / mouseRateLimit ms of the last one; a synthetic drag
    # would lose moves depending on timing, so the limit is off for the duration of the drag.
    old_rate = pg.getConfigOption("mouseRateLimit")
    pg.setConfigOptions(mouseRateLimit=-1)
    try:
        s0 = view.current_s
        steps = 12
        _send_move(vp, px(s0), none)  # hover first so the cursor line is the drag target
        qapp.processEvents()
        QTest.mousePress(vp, left, nomod, px(s0))
        for k in range(1, steps):
            s_k = s0 + (s_target - s0) * k / steps
            _send_move(vp, px(s_k), left)
            # wait on the observable condition (the cursor followed the mouse), not on a sleep
            _wait_until(qapp, lambda s_k=s_k: abs(view.current_s - s_k) <= 2 * _pixel_s(rig), 2.0)
        t_start = time.perf_counter()
        _send_move(vp, px(s_target), left)
        QTest.mouseRelease(vp, left, nomod, px(s_target))
        t_end = time.perf_counter()
    finally:
        pg.setConfigOptions(mouseRateLimit=old_rate)
    return t_start, t_end


def _rendered(rig: _Rig, s_ref: float) -> bool:
    """The section view's wave and ideal ImageItems hold the arrays fetched for ``s_ref``.

    SectionView coalesces fetches on the event loop, so "fetched" is not "painted"; the ImageItems
    holding the fetched data is the painted state.
    """
    import pyqtgraph as pg

    fetched = [r for r in rig.section_results if abs(float(r.s_mm) - s_ref) <= TOL_S]
    if not fetched:
        return False
    res = fetched[-1]
    (layout,) = rig.panels["section_view"].findChildren(pg.GraphicsLayoutWidget)
    images = [i.image for i in layout.scene().items() if isinstance(i, pg.ImageItem) and i.image is not None]
    return any(np.array_equal(im, res.wave) for im in images) and any(np.array_equal(im, res.ideal) for im in images)


def _settled(rig: _Rig, s_ref: float) -> bool:
    panels_ok = all(abs(p.current_s - s_ref) <= TOL_S for p in rig.panels.values())
    return panels_ok and any(abs(s - s_ref) <= TOL_S for s in rig.section_calls) and _rendered(rig, s_ref)


def _pixel_s(rig: _Rig) -> float:
    """Size of one screen pixel of the side view in mm (the resolution of a mouse drag)."""
    view = rig.panels["side_view"]
    (x0, x1), _ = view.plotItem.vb.viewRange()
    return (x1 - x0) / max(view.viewport().width(), 1)


@pytest.fixture(scope="module")
def dragged(rig):
    lo, hi = rig.session.s_range()
    assert lo < S_TARGET < hi, f"s={S_TARGET} outside s_range {(lo, hi)}"
    rig.section_calls.clear()
    rig.section_results.clear()
    rig.panels["side_view"].set_current_s(lo)
    _pump(rig.qapp, 0.05)
    rig.section_calls.clear()
    rig.section_results.clear()
    t_start, t_end = _drag_cursor_to(rig, S_TARGET)
    s_side = rig.panels["side_view"].current_s
    ok = _wait_until(rig.qapp, lambda: _settled(rig, s_side), 10.0)
    t_done = time.perf_counter()
    return {"s": s_side, "settled": ok, "update_s": t_done - t_start, "t_release": t_end - t_start}


@pytest.mark.ac("AC-23")
@pytest.mark.wip
def test_main_window_hosts_all_three_s_panels(rig):
    from optray.contracts.engine_api import SPanel

    assert len(rig.panels) == N_WIDGETS
    for name, panel in rig.panels.items():
        assert isinstance(panel, SPanel), f"{name} does not implement SPanel"


@pytest.mark.ac("AC-23")
@pytest.mark.wip
def test_mouse_drag_places_side_view_cursor_at_target_s(rig, dragged):
    # a mouse can only land on a pixel; the target must be reached to within one pixel
    assert abs(dragged["s"] - S_TARGET) <= _pixel_s(rig)


@pytest.mark.ac("AC-23")
@pytest.mark.wip
def test_section_view_current_s_equals_side_view_after_drag(rig, dragged):
    assert abs(rig.panels["section_view"].current_s - rig.panels["side_view"].current_s) <= TOL_S


@pytest.mark.ac("AC-23")
@pytest.mark.wip
def test_profile_view_current_s_equals_side_view_after_drag(rig, dragged):
    assert abs(rig.panels["profile_view"].current_s - rig.panels["side_view"].current_s) <= TOL_S


@pytest.mark.ac("AC-23")
@pytest.mark.wip
def test_all_three_widgets_hold_the_same_s_after_drag(rig, dragged):
    values = [p.current_s for p in rig.panels.values()]
    assert len(values) == N_WIDGETS
    assert max(values) - min(values) <= TOL_S


@pytest.mark.ac("AC-23")
@pytest.mark.wip
def test_session_is_asked_for_the_dragged_s_section(rig, dragged):
    assert dragged["settled"], "section_at never served the dragged s"
    assert any(abs(s - dragged["s"]) <= TOL_S for s in rig.section_calls)


@pytest.mark.ac("AC-23")
@pytest.mark.wip
@pytest.mark.perf
def test_update_after_final_drag_event_within_budget(rig, dragged):
    assert dragged["settled"], "widgets did not settle on the dragged s"
    assert dragged["update_s"] <= MAX_UPDATE_S  # [ac23].max_update_s


@pytest.mark.ac("AC-23")
@pytest.mark.wip
def test_cache_grid_is_512_during_measurement(rig, dragged):
    assert rig.session.cache_status().state == "ready"
    result = rig.session.section_at(dragged["s"], tier="full")
    assert result.wave.shape == (GRID_N, GRID_N)  # [ac23].n
    assert result.ideal.shape == (GRID_N, GRID_N)
    assert not result.is_preview


@pytest.mark.ac("AC-23")
@pytest.mark.wip
def test_side_view_signal_path_puts_all_three_widgets_at_exactly_the_target_s(rig, dragged):
    # the drag test above is limited to one pixel; this is the exact-value path through the main
    # window: the side view moves its cursor and emits current_s_changed, the window forwards it
    lo, _ = rig.session.s_range()
    side = rig.panels["side_view"]
    side.set_current_s(lo)
    _pump(rig.qapp, 0.05)
    rig.section_calls.clear()
    rig.section_results.clear()
    side.set_current_s(S_TARGET)
    side.current_s_changed.emit(S_TARGET)
    assert _wait_until(rig.qapp, lambda: _settled(rig, S_TARGET), 10.0), "widgets did not settle on S_TARGET"
    for name, panel in rig.panels.items():
        assert panel.current_s == pytest.approx(S_TARGET, abs=TOL_S), name  # [ac23].tol_abs_s_mm


@pytest.mark.ac("AC-23")
@pytest.mark.wip
def test_second_drag_back_moves_all_three_widgets_together(rig, dragged):
    lo, _ = rig.session.s_range()
    target = 0.5 * (lo + S_TARGET)
    rig.section_calls.clear()
    rig.section_results.clear()
    _drag_cursor_to(rig, target)
    s_side = rig.panels["side_view"].current_s
    assert _wait_until(rig.qapp, lambda: _settled(rig, s_side), 10.0)
    values = [p.current_s for p in rig.panels.values()]
    assert max(values) - min(values) <= TOL_S
    assert abs(s_side - target) <= _pixel_s(rig)
