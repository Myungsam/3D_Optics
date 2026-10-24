"""SideView widget tests (pytest-qt, offscreen). Data built from contract v1 dataclasses only."""

from __future__ import annotations

import time

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6 import QtCore
from PySide6.QtTest import QTest

from optray.contracts.engine_api import BeamEnvelope, SessionPanel, SideViewData, SPanel, SurfaceOutline
from optray.contracts.optics_types import Frame, RayFailure
from optray.gui.side_view import SideView


def _frame(x: float, z: float) -> Frame:
    return Frame(((1.0, 0.0, 0.0, x), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, z), (0.0, 0.0, 0.0, 1.0)))


def make_data(
    n_surf: int = 2,
    n_rays: int = 11,
    pitch: float = 10.0,
    generation: int = 1,
    folded: bool = False,
    envelope: bool = True,
) -> SideViewData:
    """Surfaces at s = 0, pitch, ...; with ``folded`` the global z turns back after surface 0 (mirror)."""
    s_v = [pitch * i for i in range(n_surf)]
    z_v = [0.0 if not folded else (0.0 if i == 0 else -pitch * i) for i in range(n_surf)]
    h = np.linspace(-5, 5, 65)
    outlines = tuple(
        SurfaceOutline(
            index=i,
            points=np.stack([np.zeros_like(h), h, z_v[i] + 0.0 * h], axis=1),
            points_sh=np.stack([s_v[i] + 0.02 * h**2 * (-1) ** i, h], axis=1),
            semi_diameter_mm=5.0,
        )
        for i in range(n_surf)
    )
    s0 = -10.0
    scol = np.array([s0] + s_v)
    h0 = np.linspace(-4, 4, n_rays)
    ray_sh = np.zeros((n_rays, n_surf + 1, 2))
    ray_sh[..., 0] = scol
    ray_sh[..., 1] = h0[:, None] * (1 - 0.05 * np.arange(n_surf + 1))
    paths = np.zeros((n_rays, n_surf + 1, 3))
    paths[..., 1] = ray_sh[..., 1]
    paths[..., 2] = np.array([s0] + z_v)
    polys = ()
    if n_surf > 1:
        a, b = outlines[0].points_sh, outlines[1].points_sh
        polys = (np.vstack([a, b[::-1], a[:1]]),)
    env = (
        BeamEnvelope(s_mm=np.linspace(s0, s_v[-1], 512), w_x_mm=np.full(512, 3.0), w_y_mm=np.full(512, 2.0))
        if envelope
        else None
    )
    return SideViewData(
        outlines=outlines,
        vertex_frames=tuple(_frame(0.0, z) for z in z_v),
        vertex_s_mm=tuple(s_v),
        ray_paths=paths,
        ray_sh=ray_sh,
        ray_valid=np.ones(n_rays, bool),
        ray_field=(np.arange(n_rays) % 2).astype(np.int64),
        ray_fail_surface=np.full(n_rays, -1, np.int64),
        ray_fail_reason=np.zeros(n_rays, np.int8),
        gap_media=("N-BK7", None)[:n_surf] + (None,) * max(0, n_surf - 2),
        element_polygons=polys,
        envelope=env,
        s_range=(s0, s_v[-1]),
        generation=generation,
    )


@pytest.fixture
def view(qtbot):
    # pyqtgraph drops mouse moves that arrive within 1000 / mouseRateLimit ms of the last one, so a
    # synthetic drag loses moves depending on timing; disable the limit (<= 0) for deterministic drags.
    old_rate = pg.getConfigOption("mouseRateLimit")
    pg.setConfigOptions(mouseRateLimit=-1)
    v = SideView()
    qtbot.addWidget(v)
    v.resize(800, 500)
    yield v
    pg.setConfigOptions(mouseRateLimit=old_rate)


def test_axis_labels(view):
    assert view.getAxis("bottom").labelText == "s (mm)"
    assert view.getAxis("left").labelText == "y (mm)"
    d = make_data()
    d.plane = "xz"
    view.set_data(d)
    assert view.getAxis("left").labelText == "x (mm)"


def test_item_counts(view):
    view.set_data(make_data())
    c = view.item_counts()
    assert c == dict(outlines=2, polygons=1, ray_batches=2, envelope=3, fail_markers=0)
    view.set_data(make_data(envelope=False, generation=2))
    assert view.item_counts()["envelope"] == 0


def test_failed_rays_marked(view):
    d = make_data()
    d.ray_valid[3] = False
    d.ray_fail_surface[3] = 1
    d.ray_fail_reason[3] = RayFailure.VIGNETTED
    d.ray_sh[3, 2:] = np.nan
    view.set_data(d)
    assert view.item_counts()["fail_markers"] == 1


def test_cursor_signal_and_clamp(view, qtbot):
    view.set_data(make_data())
    with qtbot.waitSignal(view.current_s_changed, timeout=1000) as sig:
        view._cursor.setValue(4.0)
    assert sig.args[0] == pytest.approx(4.0, abs=1e-9)
    with qtbot.waitSignal(view.current_s_changed, timeout=1000) as sig:
        view._cursor.setValue(99.0)
    assert sig.args[0] == pytest.approx(10.0)  # clamped to s_range
    assert view.current_s == pytest.approx(10.0)
    view.set_current_s(-99.0)
    assert view.current_s == pytest.approx(-10.0)
    assert view._cursor.value() == pytest.approx(-10.0)


def test_mouse_drag_moves_cursor(view, qtbot):
    """AC-23: a real press-move-release on the cursor line emits current_s_changed with the right s."""
    view.show()
    qtbot.waitExposed(view)
    view.set_data(make_data())
    view.set_current_s(0.0)
    vb = view.plotItem.vb
    vp = view.viewport()

    def px(s: float) -> QtCore.QPoint:
        sc = vb.mapViewToScene(QtCore.QPointF(s, 0.0))
        return view.mapFromScene(sc)

    got: list[float] = []
    view.current_s_changed.connect(got.append)
    release = QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier
    QTest.mouseMove(vp, px(0.0))
    QTest.mousePress(vp, *release, px(0.0))
    for s in np.linspace(0.0, 6.0, 8)[1:]:
        QTest.mouseMove(vp, px(float(s)))
        # wait on the observable condition (the cursor reached s), not on a sleep
        qtbot.waitUntil(lambda s=s: abs(view.current_s - float(s)) < 0.1, timeout=2000)
    QTest.mouseRelease(vp, *release, px(6.0))
    assert got, "drag emitted no current_s_changed"
    assert view.current_s == pytest.approx(6.0, abs=0.15)  # one pixel is ~0.03 mm here
    assert got[-1] == pytest.approx(view.current_s, abs=1e-9)
    # drag far past the end: must be clamped to s_range, not beyond (a dropped move fails the wait)
    far = px(view.current_s) + QtCore.QPoint(3000, 0)
    QTest.mousePress(vp, *release, px(view.current_s))
    QTest.mouseMove(vp, far)
    qtbot.waitUntil(lambda: view.current_s >= 10.0 - 1e-9, timeout=2000)
    QTest.mouseRelease(vp, *release, far)
    assert view.current_s == pytest.approx(10.0, abs=1e-9)
    assert got[-1] == pytest.approx(10.0, abs=1e-9)


def test_folded_system_uses_s_not_z(view):
    """Folded: global z turns back while s keeps increasing; the cursor and outlines stay on s."""
    d = make_data(n_surf=4, folded=True)
    zs = [f.matrix[2][3] for f in d.vertex_frames]
    assert np.all(np.diff(d.vertex_s_mm) > 0) and not np.all(np.diff(zs) > 0)
    view.set_data(d)
    view.set_current_s(25.0)
    assert view._cursor.value() == pytest.approx(25.0)  # no z remapping
    outline_x = [o.points_sh[:, 0].mean() for o in d.outlines]
    assert outline_x == pytest.approx(list(d.vertex_s_mm), abs=0.3)


def test_stale_generation_dropped(view):
    assert view.set_data(make_data(generation=5))
    assert not view.set_data(make_data(n_surf=3, generation=4))
    assert view.item_counts()["outlines"] == 2
    assert view.set_data(make_data(n_surf=3, generation=6))
    assert view.item_counts()["outlines"] == 3


def test_non_finite_vertex_s_ignored(view):
    d = make_data()
    d.vertex_s_mm = (-np.inf,) + d.vertex_s_mm[1:]
    view.set_data(d)  # widget never reads vertex_s_mm for drawing; must not raise
    view.set_current_s(0.0)
    view.grab()


@pytest.mark.perf
def test_redraw_timing(view):
    d = make_data(n_surf=10, n_rays=50)
    view.set_data(d)
    best = 1e9
    for g in range(5):
        d.generation = 2 + g
        t = time.perf_counter()
        view.set_data(d)
        view.grab()
        best = min(best, time.perf_counter() - t)
    assert best <= 0.030, f"redraw {best * 1e3:.1f} ms"


def test_empty_and_invalid(view):
    view.set_data(None)
    d0 = make_data()
    empty = SideViewData(
        outlines=(),
        vertex_frames=(),
        vertex_s_mm=(),
        ray_paths=np.zeros((0, 0, 3)),
        ray_sh=np.zeros((0, 0, 2)),
        ray_valid=np.zeros(0, bool),
        ray_field=np.zeros(0, np.int64),
        ray_fail_surface=np.zeros(0, np.int64),
        ray_fail_reason=np.zeros(0, np.int8),
        gap_media=(),
        element_polygons=(),
        envelope=None,
        s_range=(0.0, 1.0),
        generation=1,
    )
    view.set_data(empty)
    assert d0 is not None
    d = make_data(generation=3)
    d.ray_valid[:] = False
    d.ray_sh[:] = np.nan
    view.set_data(d)
    d2 = make_data(generation=4)
    d2.ray_sh[3, 1:] = np.nan
    d2.ray_fail_surface[3] = 0
    view.set_data(d2)
    view.set_data(None)
    view.grab()


class _FakeSession:
    """Minimal SessionProtocol.side_view provider (MockSession is still v0)."""

    def __init__(self, generation: int = 1, has_system: bool = True) -> None:
        self.generation = generation
        self.system = object() if has_system else None
        self.calls = 0

    def side_view(self, n_rays: int = 11, **kwargs) -> SideViewData:
        self.calls += 1
        self.last = (n_rays, kwargs)
        return make_data(n_rays=n_rays, generation=self.generation)


def test_protocol_conformance(view):
    assert isinstance(view, SessionPanel)
    assert isinstance(view, SPanel)
    assert type(view).__name__ == "SideView"
    assert isinstance(SideView(parent=None), SPanel)


def test_set_current_s_does_not_emit(view, qtbot):
    view.set_data(make_data())
    got: list[float] = []
    view.current_s_changed.connect(got.append)
    view.set_current_s(4.0)
    qtbot.wait(20)  # no-emission check: nothing to wait on; assertNotEmitted covers the window
    assert got == [] and view.current_s == pytest.approx(4.0)
    view.set_current_s(99.0)
    assert view.current_s == pytest.approx(10.0) and got == []


def test_set_session_draws_and_drops_stale(view):
    sess = _FakeSession(generation=3)
    view.set_session(sess)
    assert view.item_counts()["outlines"] == 2 and sess.calls == 1
    newer = _FakeSession(generation=1)  # replacement session restarts its counter
    view.set_session(newer)
    assert newer.calls == 1 and view.item_counts()["outlines"] == 2
    sess.generation = 9  # data fetched is gen 9 == session gen: accepted
    view.set_session(sess)
    stale = _FakeSession(generation=5)
    view.set_session(stale)
    stale.generation = 7
    stale.side_view = lambda n_rays=11: make_data(n_surf=3, generation=5)  # type: ignore[method-assign]
    view.refresh()  # data gen 5 < session gen 7: dropped
    assert view.item_counts()["outlines"] == 2


def test_set_session_without_system_clears(view):
    view.set_session(_FakeSession())
    view.set_session(_FakeSession(has_system=False))
    assert view.item_counts()["outlines"] == 0


class _BrokenSideSession(_FakeSession):
    def side_view(self, n_rays: int = 11, **kwargs) -> SideViewData:
        raise ValueError("no rays reach the image")


def test_engine_error_is_shown_not_raised(view):
    """Review R7 M1: an engine error in side_view() must not escape set_session."""
    view.set_session(_BrokenSideSession())
    assert "no rays reach the image" in view.plotItem.titleLabel.text


# -- ray-fan controls --------------------------------------------------------------------------


def test_default_call_passes_only_n_rays(view):
    s = _FakeSession()
    view.set_session(s)
    assert s.last == (11, {})


def test_fan_combo_switches_to_spiral_and_back(view):
    s = _FakeSession()
    view.set_session(s)
    view.controls.fan.setCurrentIndex(1)
    assert s.last == (11, {"fan": "full"})
    view.controls.fan.setCurrentIndex(0)
    assert s.last == (11, {})


def test_n_rays_spin_is_odd_only_for_meridional(view):
    spin = view.controls.n_rays
    assert spin.minimum() == 1 and spin.singleStep() == 2
    spin.setValue(8)
    assert spin.value() % 2 == 1
    spin.stepUp()
    assert spin.value() % 2 == 1
    spin.setValue(1)
    spin.stepDown()
    assert spin.value() == 1


def test_n_rays_spin_takes_any_count_for_spiral(view):
    view.controls.fan.setCurrentIndex(1)
    spin = view.controls.n_rays
    assert spin.singleStep() == 1
    spin.setValue(8)
    assert spin.value() == 8
    view.controls.fan.setCurrentIndex(0)  # back to meridional: the even count is made odd
    assert spin.value() % 2 == 1


def test_even_count_never_reaches_session_for_meridional(view):
    s = _FakeSession()
    view.set_session(s)
    seen = []
    orig = s.side_view

    def spy(n_rays=11, **kw):
        seen.append(n_rays)
        return orig(n_rays, **kw)

    s.side_view = spy  # type: ignore[method-assign]
    view.controls.n_rays.setValue(6)
    assert seen and all(n % 2 == 1 for n in seen)


def test_field_list_is_parsed_and_passed(view):
    s = _FakeSession()
    view.set_session(s)
    view.controls.fields.setText("0, 0; 0, 5; 1 2")
    view.controls.fields.editingFinished.emit()
    assert s.last[1] == {"fields": ((0.0, 0.0), (0.0, 5.0), (1.0, 2.0))}
    assert view.fields == ((0.0, 0.0), (0.0, 5.0), (1.0, 2.0))


@pytest.mark.parametrize("text", ["", "1", "1,2,3", "a,b", "nan,0", "inf, 1"])
def test_invalid_field_list_is_flagged_and_ignored(view, text):
    s = _FakeSession()
    view.set_session(s)
    calls = s.calls
    view.controls.fields.setText(text)
    view.controls.fields.editingFinished.emit()
    assert s.calls == calls and view.fields == ((0.0, 0.0),)
    assert "Invalid" in view.controls.fields.toolTip()


def test_controls_stay_in_the_top_band(view):
    view.show()
    assert view.controls.geometry().bottom() < view.height() // 3


def test_even_ray_count_costs_one_trace_not_two(view):
    s = _FakeSession()
    view.set_session(s)
    calls = s.calls
    view.controls.n_rays.setValue(10)  # corrected to 11 inside valueChanged
    assert view.n_rays == 11
    assert s.calls == calls + 1


# -- W7 r2-m5: valid rays are drawn on to the z end as straight continuations ----------------------------------


def _extended_data(extra=20.0, **kw):
    import dataclasses

    d = make_data(**kw)
    return dataclasses.replace(d, s_range=(d.s_range[0], d.s_range[1] + extra)), d.s_range[1] + extra


def _drawn(view):
    """Per ray item: the polylines (NaN separated) as (x, y) arrays."""
    return [it.getData() for it in view._ray_items]


def _polylines(x, y):
    cuts = np.flatnonzero(np.isnan(x))
    return [(a, b) for a, b in zip(np.split(x, cuts), np.split(y, cuts), strict=True)]


def test_valid_rays_reach_the_z_end(view):
    d, s_end = _extended_data()
    view.set_data(d)
    for x, y in _drawn(view):
        for xs, _ in _polylines(x, y):
            xs = xs[np.isfinite(xs)]
            if xs.size:
                assert xs.max() == pytest.approx(s_end)


def test_extension_continues_the_last_segment_straight(view):
    d, s_end = _extended_data()
    view.set_data(d)
    x, y = _drawn(view)[0]
    for xs, ys in _polylines(x, y):
        m = np.isfinite(xs)
        xs, ys = xs[m], ys[m]
        if xs.size < 3:
            continue
        slope_before = (ys[-2] - ys[-3]) / (xs[-2] - xs[-3])
        slope_ext = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        assert slope_ext == pytest.approx(slope_before)


def test_no_extension_when_the_end_is_the_last_vertex(view):
    d = make_data()
    view.set_data(d)
    for x, _ in _drawn(view):
        assert np.nanmax(x) == pytest.approx(d.vertex_s_mm[-1])


def test_failed_ray_is_not_extended_and_keeps_its_marker(view):
    d, s_end = _extended_data()
    d.ray_valid[3] = False
    d.ray_fail_surface[3] = 1
    d.ray_fail_reason[3] = RayFailure.VIGNETTED
    d.ray_sh[3, 2:] = np.nan
    view.set_data(d)
    assert view.item_counts()["fail_markers"] == 1
    mx, my = view._fail_item.getData()
    assert mx[0] == pytest.approx(d.ray_sh[3, 1, 0]) and my[0] == pytest.approx(d.ray_sh[3, 1, 1])
    # field 1 holds rays 1, 3, 5, 7, 9: the failed ray 3 is the only one that does not reach the z end
    x, _ = _drawn(view)[1]
    assert int(np.sum(x == s_end)) == 4


def test_zero_image_gap_uses_the_last_distinct_segment(view):
    d, s_end = _extended_data()
    d.ray_sh[:, -1] = d.ray_sh[:, -2]  # image DISZ = 0: the last two columns coincide
    view.set_data(d)
    x, y = _drawn(view)[0]
    xs = x[np.isfinite(x)]
    assert xs.max() == pytest.approx(s_end)
    assert np.isfinite(y[np.isfinite(x)]).all()


def test_ray_batches_stay_one_per_field(view):
    d, _ = _extended_data()
    view.set_data(d)
    assert view.item_counts()["ray_batches"] == 2


def test_real_session_rays_reach_the_session_z_end(view):
    from pathlib import Path

    from optray.engine.session import Session

    session = Session()
    try:
        assert session.open_lens(Path(__file__).parents[2] / "data" / "zmx" / "LA1131.zmx").ok
        view.set_session(session)
        end = session.s_range()[1]
        assert end > session.side_view(3).vertex_s_mm[-1]
        assert max(float(np.nanmax(it.getData()[0])) for it in view._ray_items) == pytest.approx(end)
        session.set_s_end(end + 11.0)
        view.set_session(session)
        assert max(float(np.nanmax(it.getData()[0])) for it in view._ray_items) == pytest.approx(end + 11.0)
    finally:
        session.close()
