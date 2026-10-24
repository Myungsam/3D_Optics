"""MaskTab tests (pytest-qt, offscreen) against MockSession with an injected fake loader."""

from __future__ import annotations

import time
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ProgressUpdate, SessionPanel
from optray.contracts.source_imaging_types import ABBE_POINTS_DEFAULT, Mask
from optray.engine.mock import MockSession
from optray.gui.tabs.mask_tab import MaskTab

pytestmark = pytest.mark.gui


def fake_loader(path: Path, width_mm: float) -> Mask:
    if path.name == "bad.png":
        raise ValueError("지원하지 않는 형식")
    t = np.zeros((40, 60))
    t[10:30, 20:40] = 1.0
    return Mask(t=t, dx_mm=width_mm / 60, dy_mm=width_mm / 60, name=path.name)


@pytest.fixture
def session():
    s = MockSession(step_s=0.0)
    yield s
    s.close()


@pytest.fixture
def tab(qtbot, session):
    w = partial(MaskTab, load_mask=fake_loader)(parent=None)
    qtbot.addWidget(w)
    w.set_session(session)
    return w


def test_is_session_panel_and_constructible_without_loader(qtbot):
    w = MaskTab()
    qtbot.addWidget(w)
    assert isinstance(w, SessionPanel)
    assert not w.load_file("x.png")
    assert "로더" in w.status_text()


def test_buttons_follow_state(tab, qtbot):
    assert not tab._start_btn.isEnabled() and not tab._cancel_btn.isEnabled()
    assert tab.load_file("kor/마스크.png")
    assert tab._start_btn.isEnabled() and not tab._cancel_btn.isEnabled()
    assert tab.mask.name == "마스크.png"
    assert tab._mask_plot.image_shape() == (40, 60)


def test_load_uses_current_width(tab):
    tab.set_mask_width_mm(6.0)
    tab.load_file("a.png")
    assert tab.mask.dx_mm == pytest.approx(0.1)


def test_load_error_is_shown_not_raised(tab):
    assert not tab.load_file("bad.png")
    assert "지원하지 않는 형식" in tab.status_text()
    assert tab.mask is None


def test_run_to_completion(tab, qtbot):
    tab.load_file("a.png")
    with qtbot.waitSignal(tab.job_finished, timeout=10_000) as sig:
        assert tab.start()
    assert sig.args == [False]
    assert not tab.running
    assert tab._progress.value() == tab._progress.maximum()
    assert tab.result_image() is not None
    assert tab._image_plot.image_shape() == tab.result_image().shape
    assert "완료" in tab.status_text()
    assert tab._start_btn.isEnabled() and not tab._cancel_btn.isEnabled()


def test_start_passes_parameters(qtbot, session):
    calls = []
    orig = session.start_mask_imaging

    def spy(mask, s, cb, *, n_points=ABBE_POINTS_DEFAULT):
        calls.append((s, n_points))
        return orig(mask, s, cb, n_points=n_points)

    session.start_mask_imaging = spy
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(session)
    w.load_file("a.png")
    w.set_out_s_mm(42.5)
    w.set_n_points(123)
    with qtbot.waitSignal(w.job_finished, timeout=10_000):
        w.start()
    assert calls == [(42.5, 123)]


def test_progress_is_monotonic_in_display(qtbot):
    s = MockSession(step_s=0.03)
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(s)
    w.load_file("a.png")
    seen = []
    w._progress.valueChanged.connect(seen.append)
    with qtbot.waitSignal(w.job_finished, timeout=10_000):
        w.start()
    assert len(seen) >= 3
    assert all(b >= a for a, b in zip(seen, seen[1:], strict=False))
    s.close()


def _cancel_running_job(qtbot) -> float:
    """Cancel a running job; returns the seconds from the click to ``job_finished`` (hang guard 3 s)."""
    s = MockSession(step_s=0.2)
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(s)
    w.load_file("a.png")
    w.start()
    qtbot.waitUntil(lambda: w._progress.value() > 0, timeout=5_000)
    assert w._cancel_btn.isEnabled()
    t0 = time.perf_counter()
    with qtbot.waitSignal(w.job_finished, timeout=3_000) as sig:
        w._cancel_btn.click()
    assert sig.args == [True]
    elapsed = time.perf_counter() - t0
    assert not w.running and "취소됨" in w.status_text()
    s.close()
    return elapsed


def test_cancel_ends_job(qtbot):
    _cancel_running_job(qtbot)  # the waitSignal timeout is a hang guard; no wall-clock assert


@pytest.mark.perf  # wall-clock assert: opt-in with --perf
def test_cancel_ends_job_within_limit(qtbot):
    assert _cancel_running_job(qtbot) <= 1.0


def test_restart_supersedes_previous_job(qtbot):
    s = MockSession(step_s=0.2)
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(s)
    w.load_file("a.png")
    w.start()
    qtbot.waitUntil(lambda: w._progress.value() > 0, timeout=5_000)
    w.start()  # second job cancels the first inside the session
    assert w.running
    # the cancelled update of the first job must not end the second
    qtbot.wait(200)
    assert w.running
    w.cancel()
    qtbot.waitUntil(lambda: not w.running, timeout=3_000)
    s.close()


def test_stale_token_updates_are_ignored(tab, qtbot):
    tab.load_file("a.png")
    tab._running = True
    old = tab._token
    tab._invalidate_job()
    tab._running = True
    upd = ProgressUpdate("mask", 0, 1.0, 5, 5, np.ones((4, 4)), 1.0, 1.0, False, True)
    tab._post(old, upd)
    qtbot.wait(50)
    assert tab.running and tab.result_image() is None


def test_older_generation_image_is_not_displayed(tab, qtbot, session):
    tab.load_file("a.png")
    session.set_grid(session._grid)  # bumps generation above the update's
    tab._running = True
    tab._t_start = time.perf_counter()
    upd = ProgressUpdate("mask", 0, 0.5, 1, 2, np.ones((4, 4)), 1.0, 1.0, False, False)
    tab._post(tab._token, upd)
    qtbot.wait(50)
    assert tab.result_image() is None
    assert tab._progress.value() == 500


def test_heartbeat_keeps_last_image(tab, qtbot, session):
    tab.load_file("a.png")
    tab._running = True
    tab._t_start = time.perf_counter()
    g = session.generation
    tab._post(tab._token, ProgressUpdate("mask", g, 0.2, 1, 5, np.ones((4, 4)), 1.0, 1.0, True, False))
    tab._post(tab._token, ProgressUpdate("mask", g, 0.3, 2, 5, None, 0.0, 0.0, True, False))
    qtbot.waitUntil(lambda: tab._progress.value() == 300, timeout=2_000)
    assert tab.result_image() is not None


def test_replacing_session_cancels_running_job(qtbot):
    s1, s2 = MockSession(step_s=0.2), MockSession(step_s=0.0)
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(s1)
    w.load_file("a.png")
    w.start()
    qtbot.waitUntil(lambda: w._progress.value() > 0, timeout=5_000)
    w.set_session(s2)
    assert not w.running and w._progress.value() == 0
    assert w._start_btn.isEnabled()
    with qtbot.waitSignal(w.job_finished, timeout=10_000):
        w.start()
    s1.close()
    s2.close()


def test_set_mask_direct_for_gratings(tab):
    tab.set_mask(Mask(t=np.ones((8, 8)), dx_mm=0.01, dy_mm=0.01, periodic=True, name="grating"))
    assert tab._start_btn.isEnabled()
    assert tab._path_edit.text() == "grating"


def test_start_without_session_or_mask_is_noop(qtbot):
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    assert not w.start()
    w.cancel()  # no raise


def _done(generation: int, progress: float = 1.0) -> ProgressUpdate:
    return ProgressUpdate("mask", generation, progress, 5, 5, np.ones((4, 4)), 1.0, 1.0, False, True)


def test_late_callback_of_old_job_cannot_displace_final_update(tab, qtbot, session):
    """Review R7 M4: job 1's late heartbeat must not replace job 2's parked final update."""
    tab.load_file("a.png")
    tab._running = True
    old = tab._token
    tab._invalidate_job()
    tab._running = True
    tab._t_start = time.perf_counter()
    with qtbot.waitSignal(tab.job_finished, timeout=2_000) as sig:
        tab._post(tab._token, _done(session.generation))
        tab._post(old, ProgressUpdate("mask", 0, 0.4, 2, 5, None, 0.0, 0.0, True, False))
    assert sig.args == [False]
    assert not tab.running


def test_stale_image_shows_restart_message(tab, qtbot, session):
    """Review R7 M5: a withheld (older generation) image is explained, not silently frozen."""
    tab.load_file("a.png")
    old_gen = session.generation
    session.set_grid(session._grid)  # bump
    tab._running = True
    tab._t_start = time.perf_counter()
    tab._post(tab._token, ProgressUpdate("mask", old_gen, 0.5, 1, 2, np.ones((4, 4)), 1.0, 1.0, False, False))
    qtbot.waitUntil(lambda: "다시 시작" in tab.status_text(), timeout=2_000)
    assert tab.result_image() is None


def test_cancel_watchdog_ends_run_when_session_never_reports(qtbot, monkeypatch):
    """Review R7 M5: a session that swallows cancel() must not leave the tab running forever."""
    from optray.gui.tabs import mask_tab

    monkeypatch.setattr(mask_tab, "_CANCEL_WATCHDOG_MS", 50)
    s = MockSession(step_s=0.2)
    cancels: list = []
    s.cancel = lambda generation=None, kind=None: cancels.append(generation)
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(s)
    w.load_file("a.png")
    w.start()
    qtbot.waitUntil(lambda: w._progress.value() > 0, timeout=5_000)
    with qtbot.waitSignal(w.job_finished, timeout=2_000) as sig:
        w._cancel_btn.click()
    assert sig.args == [True]
    assert not w.running and w._start_btn.isEnabled()
    assert cancels and all(isinstance(g, int) for g in cancels)
    MockSession.cancel(s)  # stop the real worker
    s.close()


def test_cancel_without_job_id_never_cancels_everything(tab, session):
    """Review R7 M5: session.cancel(None) cancels all work, so it must not be called."""
    cancels: list = []
    session.cancel = lambda generation=None, kind=None: cancels.append(generation)
    tab.load_file("a.png")
    tab._running = True
    tab._job_gen = None
    tab.cancel()
    assert cancels == []
    assert not tab.running


# -- built-in masks, image-plane default, preview then refinement ----------------------------
from optray.gui.tabs.mask_tab import (  # noqa: E402
    BUILTIN_SIN_AMP,
    BUILTIN_SIN_INT,
    BUILTIN_USAF,
    build_builtin_mask,
)


def test_out_s_defaults_to_paraxial_image_plane(tab, session):
    assert tab.out_s_mm() == pytest.approx(session.paraxial().image_s_mm)


def test_typed_out_s_is_kept_until_image_plane_button(tab, session):
    tab.set_out_s_mm(12.0)
    tab.set_session(session)
    assert tab.out_s_mm() == 12.0
    tab._image_plane_btn.click()
    assert tab.out_s_mm() == pytest.approx(session.paraxial().image_s_mm)


def test_auto_out_s_follows_session_changes_at_start(qtbot, session):
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(session)
    w.load_file("a.png")
    session.paraxial = lambda: type("P", (), {"image_s_mm": 77.0})()
    with qtbot.waitSignal(w.job_finished, timeout=10_000):
        w.start()
    assert w.out_s_mm() == 77.0


def test_start_uses_default_image_plane(qtbot, session):
    calls = []
    orig = session.start_mask_imaging
    session.start_mask_imaging = lambda m, s, cb, **kw: (calls.append(s), orig(m, s, cb, **kw))[1]
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(session)
    w.load_file("a.png")
    with qtbot.waitSignal(w.job_finished, timeout=10_000):
        w.start()
    assert calls == [pytest.approx(session.paraxial().image_s_mm)]


def test_paraxial_failure_keeps_value(qtbot, session):
    def boom():
        raise RuntimeError("no lens")

    session.paraxial = boom
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(session)
    assert w.out_s_mm() == 0.0


def test_n_points_default(tab):
    assert tab._n_points.value() == ABBE_POINTS_DEFAULT


@pytest.mark.parametrize("kind", [BUILTIN_SIN_AMP, BUILTIN_SIN_INT])
def test_builtin_grating_spans_width(kind):
    m = build_builtin_mask(kind, 4.0, 10)
    assert m.periodic
    assert m.t.shape[1] * m.dx_mm == pytest.approx(4.0)
    assert 0.0 <= m.t.min() and m.t.max() <= 1.0


def test_builtin_usaf_is_square_window_of_given_width():
    m = build_builtin_mask(BUILTIN_USAF, 5.0)
    assert m.t.shape == (512, 512)
    assert m.t.shape[1] * m.dx_mm == pytest.approx(5.0)
    assert m.t.min() == 0.0 and m.t.max() == 1.0 and not m.periodic


def test_builtin_usaf_too_narrow_raises():
    with pytest.raises(ValueError):
        build_builtin_mask(BUILTIN_USAF, 1e-3)


def test_builtin_buttons_make_startable_mask(tab):
    tab._builtin.setCurrentText(BUILTIN_USAF)
    assert not tab._periods.isEnabled()
    tab._builtin_btn.click()
    assert tab.mask is not None and tab._start_btn.isEnabled()
    assert tab._mask_plot.image_shape() == (512, 512)
    tab._builtin.setCurrentText(BUILTIN_SIN_AMP)
    assert tab._periods.isEnabled()
    tab.set_n_periods(6)
    tab.set_mask_width_mm(3.0)
    tab._builtin_btn.click()
    assert tab.mask.dx_mm * tab.mask.t.shape[1] == pytest.approx(3.0)


def test_builtin_failure_is_shown(tab):
    tab.set_mask_width_mm(0.001)
    assert not tab.build_builtin(BUILTIN_USAF)
    assert "내장 마스크 실패" in tab.status_text()


def test_preview_then_refinement_updates_in_order(tab, qtbot, session):
    tab.load_file("a.png")
    tab._running = True
    tab._t_start = time.perf_counter()
    g = session.generation
    tab._post(tab._token, ProgressUpdate("mask", g, 0.1, 1, 10, np.ones((4, 4)), 1.0, 1.0, True, False))
    qtbot.waitUntil(lambda: "미리보기" in tab.status_text(), timeout=2_000)
    tab._post(tab._token, ProgressUpdate("mask", g, 0.6, 6, 10, np.full((8, 8), 2.0), 0.5, 0.5, False, False))
    qtbot.waitUntil(lambda: "정밀" in tab.status_text(), timeout=2_000)
    assert tab.result_image().shape == (8, 8)


# -- I5 R3a H2: failed jobs, warnings, kind-scoped cancel helper ------------------------------
def _failed(generation: int, message: str = "ValueError: object plane is at infinity") -> ProgressUpdate:
    return ProgressUpdate("mask", generation, 0.0, 0, 0, None, 0.0, 0.0, False, True, False, message, True)


def test_failed_job_is_reported_not_completed(tab, qtbot, session):
    tab.load_file("a.png")
    tab._running = True
    tab._t_start = time.perf_counter()
    reasons: list[str] = []
    tab.job_failed.connect(reasons.append)
    with qtbot.waitSignal(tab.job_finished, timeout=2_000) as sig:
        tab._post(tab._token, _failed(session.generation))
    assert sig.args == [False]
    assert len(reasons) == 1 and "ValueError: object plane is at infinity" in reasons[0]
    assert "물체 거리" in reasons[0]  # W7: points to the distance control
    assert "완료" not in tab.status_text()
    assert "실패" in tab.status_text() and "object plane is at infinity" in tab.status_text()
    assert not tab.running and tab._start_btn.isEnabled()


def test_heartbeat_merge_keeps_warnings(tab, qtbot, session):
    tab.load_file("a.png")
    tab._running = True
    tab._t_start = time.perf_counter()
    g = session.generation
    w = ("nyquist", "격자 Nyquist 초과")
    tab._post(tab._token, ProgressUpdate("mask", g, 0.2, 1, 5, np.ones((4, 4)), 1.0, 1.0, True, False))
    tab._post(tab._token, ProgressUpdate("mask", g, 0.3, 2, 5, None, 0.0, 0.0, True, False, warnings=(w,)))
    qtbot.waitUntil(lambda: tab._progress.value() == 300, timeout=2_000)
    assert tab.result_image() is not None
    assert tab.warnings() == [w]
    assert "Nyquist" in tab._warn_label.text()


def test_warnings_are_deduplicated_and_reset_on_start(tab, qtbot, session):
    tab.load_file("a.png")
    tab._running = True
    tab._t_start = time.perf_counter()
    g = session.generation
    w1, w2 = ("nyquist", "A"), ("energy_loss", "B")
    for ws, p in (((w1,), 0.2), ((w1, w2), 0.4)):
        tab._post(tab._token, ProgressUpdate("mask", g, p, 1, 5, None, 0.0, 0.0, False, False, warnings=ws))
        qtbot.waitUntil(lambda p=p: tab._progress.value() == round(p * 1000), timeout=2_000)
    assert tab.warnings() == [w1, w2]
    assert tab._warn_label.text().count("A") == 1
    with qtbot.waitSignal(tab.job_finished, timeout=10_000):
        tab.start()
    assert tab.warnings() == []


def test_cancel_goes_through_single_helper(tab, session, monkeypatch):
    seen = []
    monkeypatch.setattr(tab, "_cancel_session_job", lambda gen: seen.append(gen))
    tab._running = True
    tab._job_gen = 7
    tab.cancel()
    assert seen == [7]


def test_close_and_session_swap_never_cancel_everything(qtbot):
    """Closing the tab or swapping the session cancels only the job's generation (never cancel(None))."""
    cancels: list = []
    s1, s2 = MockSession(step_s=0.2), MockSession(step_s=0.0)
    s1.cancel = lambda generation=None, kind=None: cancels.append(generation)
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(s1)
    w.load_file("a.png")
    w.start()
    gen = w._job_gen
    assert isinstance(gen, int)
    w.set_session(s2)  # cancels the running job on s1
    w.set_session(s1)
    w.start()
    gen2 = w._job_gen
    w.close()
    assert cancels and None not in cancels
    assert cancels[0] == gen and cancels[-1] == gen2
    MockSession.cancel(s1)
    s1.close()
    s2.close()


def test_mask_cancel_leaves_same_generation_led_job_running(qtbot):
    """v1.12: the tab cancels kind "mask" only; a same-generation LED job must finish normally."""
    s = MockSession(step_s=0.1)
    led_updates: list[ProgressUpdate] = []
    gen_led = s.start_led_section(0.0, led_updates.append)
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(s)
    w.load_file("a.png")
    w.start()
    assert w._job_gen == gen_led  # same generation: a bare cancel(gen) would kill both
    qtbot.waitUntil(lambda: w._progress.value() > 0, timeout=5_000)
    with qtbot.waitSignal(w.job_finished, timeout=3_000) as sig:
        w.cancel()
    assert sig.args == [True]
    qtbot.waitUntil(lambda: any(u.done for u in led_updates), timeout=10_000)
    assert not any(u.cancelled for u in led_updates)
    s.close()


def test_every_tab_cancel_passes_mask_kind(qtbot):
    calls: list = []
    s = MockSession(step_s=0.2)
    orig = s.cancel
    s.cancel = lambda generation=None, kind=None: (calls.append((generation, kind)), orig(generation, kind))[1]
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(s)
    w.load_file("a.png")
    w.start()
    w.cancel()
    w.start()
    w.set_session(MockSession(step_s=0.0))  # swap cancels the running job
    w.start()
    w.close()
    assert calls and all(isinstance(g, int) and k == "mask" for g, k in calls)
    s.close()


# -- I6 R3 forms: width follows the mask, grating bound, signals, out_s notes ------------------
def _width_of(m: Mask) -> float:
    return m.t.shape[1] * m.dx_mm


def test_width_edit_rebuilds_builtin_grating(tab):
    tab.set_n_periods(10)
    assert tab.build_builtin(BUILTIN_SIN_AMP)
    tab.set_mask_width_mm(20.0)
    assert _width_of(tab.mask) == pytest.approx(20.0)
    assert tab.mask.t.shape[1] == build_builtin_mask(BUILTIN_SIN_AMP, 5.0, 10).t.shape[1]


def test_width_edit_rebuilds_builtin_usaf(tab):
    tab.build_builtin(BUILTIN_USAF)
    tab.set_mask_width_mm(12.0)
    assert _width_of(tab.mask) == pytest.approx(12.0)


def test_width_edit_rescales_file_mask(tab):
    tab.load_file("a.png")
    t_before = tab.mask.t
    tab.set_mask_width_mm(20.0)
    assert _width_of(tab.mask) == pytest.approx(20.0)
    assert tab.mask.dx_mm == pytest.approx(tab.mask.dy_mm)
    assert tab.mask.t is t_before  # pixels untouched, no reload


def test_width_edit_rescales_caller_built_mask(tab):
    tab.set_mask(Mask(t=np.ones((8, 16)), dx_mm=0.5, dy_mm=0.25, name="custom"))
    tab.set_mask_width_mm(16.0)
    assert _width_of(tab.mask) == pytest.approx(16.0)
    assert tab.mask.dy_mm / tab.mask.dx_mm == pytest.approx(0.5)  # aspect kept


def test_width_too_narrow_for_usaf_disables_start(tab):
    tab.build_builtin(BUILTIN_USAF)
    tab.set_mask_width_mm(0.001)
    assert tab.mask is None and not tab._start_btn.isEnabled()
    assert "내장 마스크 실패" in tab.status_text()


def test_periods_edit_rebuilds_builtin_grating(tab):
    tab.set_n_periods(8)
    tab.build_builtin(BUILTIN_SIN_INT)
    tab.set_n_periods(16)
    assert "k16" in tab.mask.name


def test_grating_period_count_is_bounded(tab):
    from optray.gui.tabs.mask_tab import N_PERIODS_MAX

    assert tab._periods.maximum() == N_PERIODS_MAX <= 128
    m = build_builtin_mask(BUILTIN_SIN_AMP, 4.0, N_PERIODS_MAX)
    assert m.t.nbytes <= 16e6
    with pytest.raises(ValueError, match="주기"):
        build_builtin_mask(BUILTIN_SIN_AMP, 4.0, 512)


def test_set_session_during_job_emits_job_finished(qtbot):
    s1, s2 = MockSession(step_s=0.2), MockSession(step_s=0.0)
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(s1)
    w.load_file("a.png")
    w.start()
    qtbot.waitUntil(lambda: w._progress.value() > 0, timeout=5_000)
    with qtbot.waitSignal(w.job_finished, timeout=2_000) as sig:
        w.set_session(s2)
    assert sig.args == [True]
    s1.close()
    s2.close()


def test_failed_start_emits_job_failed_and_finished(qtbot, session):
    def boom(*a, **k):
        raise RuntimeError("no lens")

    session.start_mask_imaging = boom
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(session)
    w.load_file("a.png")
    reasons: list[str] = []
    w.job_failed.connect(reasons.append)
    with qtbot.waitSignal(w.job_finished, timeout=2_000) as sig:
        assert not w.start()
    assert sig.args == [False] and reasons == ["no lens"]
    assert not w.running and "시작 실패" in w.status_text()


def test_start_notes_unknown_image_plane(qtbot, session):
    def boom():
        raise RuntimeError("no lens")

    session.paraxial = boom
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(session)
    w.load_file("a.png")
    w.start()
    assert "근축 상면을 알 수 없어" in w.status_text()
    w.cancel()


def test_out_of_range_image_plane_is_not_clamped_silently(qtbot, session):
    session.paraxial = lambda: type("P", (), {"image_s_mm": 5e7})()
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(session)
    w.load_file("a.png")
    w.start()
    assert w.out_s_mm() == 0.0
    assert "근축 상면을 알 수 없어" in w.status_text()
    w.cancel()


def test_watchdog_retries_cancel_once(qtbot, monkeypatch):
    from optray.gui.tabs import mask_tab

    monkeypatch.setattr(mask_tab, "_CANCEL_WATCHDOG_MS", 50)
    s = MockSession(step_s=0.2)
    cancels: list = []
    s.cancel = lambda generation=None, kind=None: cancels.append((generation, kind))
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(s)
    w.load_file("a.png")
    w.start()
    qtbot.waitUntil(lambda: w._progress.value() > 0, timeout=5_000)
    with qtbot.waitSignal(w.job_finished, timeout=2_000):
        w._cancel_btn.click()
    assert len(cancels) == 2 and cancels[0] == cancels[1] and cancels[0][1] == "mask"
    MockSession.cancel(s)
    s.close()


# -- progress_updated (status panel feed) ---------------------------------------------------------
def test_progress_updated_streams_mask_updates_ending_terminal(tab, qtbot):
    tab.load_file("a.png")
    seen: list[ProgressUpdate] = []
    tab.progress_updated.connect(seen.append)
    with qtbot.waitSignal(tab.job_finished, timeout=10_000):
        tab.start()
    assert seen and all(u.kind == "mask" for u in seen)
    assert seen[-1].done and not seen[-1].cancelled and not seen[-1].failed
    assert [u.done for u in seen[:-1]] == [False] * (len(seen) - 1)


def test_progress_updated_includes_heartbeats_without_image(tab, qtbot, session):
    tab.load_file("a.png")
    tab._running = True
    tab._t_start = time.perf_counter()
    seen: list[ProgressUpdate] = []
    tab.progress_updated.connect(seen.append)
    g = session.generation
    tab._post(tab._token, ProgressUpdate("mask", g, 0.3, 2, 5, None, 0.0, 0.0, True, False))
    qtbot.waitUntil(lambda: len(seen) == 1, timeout=2_000)
    assert seen[0].progress == 0.3


def test_progress_updated_cleared_on_session_swap(qtbot):
    s1, s2 = MockSession(step_s=0.2), MockSession(step_s=0.0)
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(s1)
    w.load_file("a.png")
    w.start()
    qtbot.waitUntil(lambda: w._progress.value() > 0, timeout=5_000)
    seen: list[ProgressUpdate] = []
    w.progress_updated.connect(seen.append)
    w.set_session(s2)
    assert seen and seen[-1].kind == "mask" and seen[-1].done and seen[-1].cancelled
    s1.close()
    s2.close()


def test_progress_updated_reports_cancel_and_failed_start(qtbot, session):
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(session)
    w.load_file("a.png")
    seen: list[ProgressUpdate] = []
    w.progress_updated.connect(seen.append)

    def boom(*a, **k):
        raise RuntimeError("x")

    orig, session.start_mask_imaging = session.start_mask_imaging, boom
    w.start()
    assert seen[-1].failed and seen[-1].done and seen[-1].kind == "mask"
    session.start_mask_imaging = orig
    session.close()


def test_periods_spin_is_disabled_while_a_job_runs(tab, session):
    """I6 N2: an edit during a run would leave the mask in use at the old period count."""
    tab._builtin.setCurrentText(BUILTIN_SIN_AMP)
    tab.build_builtin(BUILTIN_SIN_AMP)
    assert tab._periods.isEnabled()
    tab._running = True
    tab._refresh_enabled()
    assert not tab._periods.isEnabled() and not tab._width.isEnabled()
    tab._running = False
    tab._refresh_enabled()
    assert tab._periods.isEnabled()
    tab._builtin.setCurrentText(BUILTIN_USAF)
    assert not tab._periods.isEnabled()


def test_periods_spin_follows_job_lifecycle(tab, qtbot):
    tab._builtin.setCurrentText(BUILTIN_SIN_INT)
    tab.build_builtin(BUILTIN_SIN_INT)
    with qtbot.waitSignal(tab.job_finished, timeout=10_000):
        tab.start()
        assert not tab._periods.isEnabled()
    assert tab._periods.isEnabled()
    assert "k" + str(tab._periods.value()) in tab.mask.name  # spin and mask agree after the run


# -- W7 L3: out_s follows session changes; infinite object distance message ------------------------
import math  # noqa: E402

from optray.contracts.source_imaging_types import LaserSource, LedSource, Spectrum  # noqa: E402

_LASER = LaserSource(wl_um=0.55, w0_mm=(1.0, 1.0), waist_s_mm=-100.0, m2=(1.0, 1.0))
_LED = LedSource((1.0, 1.0), Spectrum(0.53, 0.03), "lambertian", 1.0, 100.0)


def test_out_s_follows_object_distance_change_without_start(tab, session):
    before = tab.out_s_mm()
    session.set_object_distance(session.paraxial().object_distance_mm * 0.5)
    tab.refresh_image_plane()
    assert tab.out_s_mm() == pytest.approx(session.paraxial().image_s_mm)
    assert tab.out_s_mm() != before


def test_out_s_poll_follows_generation_changes(tab, session):
    session.set_object_distance(session.paraxial().object_distance_mm * 0.5)  # bumps the generation
    tab._poll_generation()
    assert tab.out_s_mm() == pytest.approx(session.paraxial().image_s_mm)


def test_typed_out_s_survives_generation_changes(tab, session):
    tab.set_out_s_mm(33.0)
    session.set_object_distance(session.paraxial().object_distance_mm * 0.5)
    tab._poll_generation()
    tab.refresh_image_plane()
    assert tab.out_s_mm() == 33.0


def test_refresh_does_not_touch_a_running_job_display(tab, qtbot, session):
    tab.load_file("a.png")
    tab._running = True
    tab._post(tab._token, ProgressUpdate("mask", session.generation, 0.4, 2, 5, np.ones((4, 4)), 1.0, 1.0, True, False))
    qtbot.waitUntil(lambda: tab._progress.value() == 400, timeout=2_000)
    shown = tab.result_image()
    status = tab.status_text()
    tab.refresh_image_plane()
    assert tab.result_image() is shown and tab.status_text() == status and tab._progress.value() == 400


def test_infinite_object_distance_blocks_laser_start_with_message(qtbot, session):
    session.set_source(_LASER)
    session.set_object_distance(math.inf)
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(session)
    w.load_file("a.png")
    started = []
    session.start_mask_imaging = lambda *a, **k: started.append(1)
    assert not w.start()
    assert not started and not w.running
    assert "물체 거리" in w.status_text() and "무한대" in w.status_text()
    assert "Object distance" in w.status_text() and "∞" in w.status_text()  # names the Source-panel control


def test_infinite_object_distance_does_not_block_led(qtbot, session):
    session.set_source(_LED)
    w = MaskTab(load_mask=fake_loader)
    qtbot.addWidget(w)
    w.set_session(session)
    w.load_file("a.png")
    with qtbot.waitSignal(w.job_finished, timeout=10_000):
        assert w.start()


def test_failed_update_about_infinity_points_to_distance_control(tab, qtbot, session):
    tab.load_file("a.png")
    tab._running = True
    tab._t_start = time.perf_counter()
    msg = "ValueError: image_mask: the object plane is at infinity; the mask needs a finite object distance"
    with qtbot.waitSignal(tab.job_finished, timeout=2_000):
        tab._post(tab._token, _failed(session.generation, msg))
    assert "물체 거리" in tab.status_text()


def test_idle_hint_when_distance_becomes_infinite(tab, session):
    tab.load_file("a.png")
    session.set_source(_LASER)
    session.set_object_distance(math.inf)
    tab._poll_generation()
    assert "물체 거리" in tab.status_text()
