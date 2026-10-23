"""StatusPanel tests (offscreen): cache line with elapsed time, job progress, cancel."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from optray.contracts.engine_api import CacheStatus, ProgressUpdate
from optray.gui.status_panel import StatusPanel


class _Session:
    def __init__(self, status: CacheStatus) -> None:
        self.status = status
        self.generation = status.generation
        self.cancelled: list[tuple[int | None, str | None]] = []

    def cache_status(self) -> CacheStatus:
        return self.status

    def cancel(self, generation: int | None = None, kind: str | None = None) -> None:
        self.cancelled.append((generation, kind))


def _update(kind="led", gen=3, progress=0.4, n_done=4, n_total=10, done=False, **kw) -> ProgressUpdate:
    return ProgressUpdate(
        kind,
        gen,
        progress,
        n_done,
        n_total,
        None if done else np.zeros((2, 2)),
        1.0,
        1.0,
        kw.pop("is_preview", False),
        done,
        **kw,
    )


@pytest.fixture
def panel(qtbot):
    p = StatusPanel()
    qtbot.addWidget(p)
    return p


def test_no_session_text_and_cancel_disabled(panel):
    assert "no session" in panel.cache_label.text()
    assert not panel.cancel_button.isEnabled()
    panel.cancel()  # no-op


def test_cache_state_and_elapsed_shown(panel):
    s = _Session(CacheStatus(2, "building_full", "", 0.426))
    panel.set_session(s)
    assert panel.cache_label.text() == "Cache: Building full grid, 0.43 s"
    assert panel.cancel_button.isEnabled()
    s.status = CacheStatus(2, "ready", "", 0.9)
    panel.poll()
    assert "Ready" in panel.cache_label.text() and "0.90 s" in panel.cache_label.text()
    assert not panel.cancel_button.isEnabled()


def test_failed_state_shows_message(panel):
    panel.set_session(_Session(CacheStatus(1, "failed", "boom", 0.1)))
    assert "boom" in panel.cache_label.text()


def test_cancel_cache_generation_when_no_job(panel):
    s = _Session(CacheStatus(7, "building_preview", "", 0.0))
    panel.set_session(s)
    panel.cancel_button.click()
    assert s.cancelled == [(7, "cache")]


def test_job_progress_then_done(panel):
    s = _Session(CacheStatus(3, "ready", "", 1.0))
    panel.set_session(s)
    panel.report_progress(_update(is_preview=True))
    assert "LED section (preview) 4/10" in panel.job_label.text()
    assert panel.bar.value() == 400
    assert panel.cancel_button.isEnabled()
    panel.cancel_button.click()
    assert s.cancelled == [(3, "led")]  # the job's generation and kind, never a bare cancel(gen)
    panel.report_progress(_update(done=True, progress=1.0, n_done=10))
    assert panel.job_label.text() == "LED section done"
    assert not panel.cancel_button.isEnabled()


def test_cancelled_and_failed_terminals(panel):
    panel.set_session(_Session(CacheStatus(3, "ready", "", 1.0)))
    panel.report_progress(_update(kind="mask", done=True, cancelled=True))
    assert panel.job_label.text() == "Mask imaging cancelled"
    panel.report_progress(_update(kind="mask", done=True, failed=True, message="ValueError: x"))
    assert panel.job_label.text() == "Mask imaging failed: ValueError: x"


def test_superseded_job_update_is_ignored(panel):
    s = _Session(CacheStatus(5, "ready", "", 1.0))
    panel.set_session(s)
    panel.report_progress(_update(gen=2))  # older than session.generation
    assert panel.job_label.text() == ""


def test_reattaching_same_session_keeps_job(panel):
    s = _Session(CacheStatus(3, "ready", "", 1.0))
    panel.set_session(s)
    panel.report_progress(_update())
    panel.set_session(s)
    assert "LED section" in panel.job_label.text() and panel.can_cancel


def test_worker_thread_updates_reach_gui_thread(panel, qtbot):
    panel.set_session(_Session(CacheStatus(3, "ready", "", 1.0)))
    t = threading.Thread(target=lambda: panel.report_progress(_update(progress=0.9, n_done=9)))
    t.start()
    t.join()
    qtbot.waitUntil(lambda: "9/10" in panel.job_label.text(), timeout=2000)


def test_poll_survives_engine_error(panel):
    s = _Session(CacheStatus(1, "idle"))
    panel.set_session(s)

    def boom():
        raise RuntimeError("x")

    s.cache_status = boom  # type: ignore[method-assign]
    panel.poll()
    assert "unavailable" in panel.cache_label.text()


def test_cancel_mask_job_names_its_kind(panel):
    s = _Session(CacheStatus(4, "building_full", "", 0.1))
    panel.set_session(s)
    panel.report_progress(_update(kind="mask", gen=4))
    panel.cancel()
    assert s.cancelled == [(4, "mask")]  # a running job wins over a busy cache


def test_cancel_uses_generation_of_the_shown_cache_status(panel):
    s = _Session(CacheStatus(5, "building_preview", "", 0.0))
    panel.set_session(s)
    s.generation = 9  # a setter ran after the last poll; the button acts on what the panel shows
    panel.cancel()
    assert s.cancelled == [(5, "cache")]


# -- against MockSession (supports ``kind``) ------------------------------------------------------


def _until(predicate, timeout_s=5.0):
    import time

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def test_cancel_ends_a_cache_build_and_the_preview_stays_served(panel):
    from optray.engine.mock import MockSession

    session = MockSession(step_s=0.15)
    try:
        session.rebuild_cache()
        panel.set_session(session)
        assert _until(lambda: session.cache_status().state in ("preview_ready", "building_full"))
        panel.poll()
        assert panel.can_cancel
        panel.cancel_button.click()
        assert _until(lambda: session.cache_status().state == "cancelled")
        res = session.section_at(0.0)  # the published preview is still served
        assert res.is_preview
    finally:
        session.close()


def test_led_cancel_does_not_touch_a_mask_job(panel):
    import numpy as np

    from optray.contracts.source_imaging_types import Mask
    from optray.engine.mock import MockSession

    session = MockSession(step_s=0.05)
    led, mask = [], []
    try:
        panel.set_session(session)
        session.start_led_section(0.0, led.append)
        session.start_mask_imaging(Mask(np.ones((16, 16)), 0.1, 0.1), 0.0, mask.append)
        panel.report_progress(_update(kind="led", gen=session.generation))
        panel.cancel_button.click()
        assert _until(lambda: led and led[-1].done and led[-1].cancelled)
        assert _until(lambda: mask and mask[-1].done)
        assert not any(u.cancelled for u in mask)
    finally:
        session.close()


# -- I6 R2 M1: a job of an older generation is dropped; Cancel acts on what the panel shows ------------


def test_job_of_an_older_generation_is_dropped_on_poll_and_cancel_targets_the_cache(panel):
    s = _Session(CacheStatus(1, "ready", "", 1.0))
    panel.set_session(s)
    panel.report_progress(_update(gen=1))
    assert panel.can_cancel and "LED section" in panel.job_label.text()
    s.generation = 2  # LED -> laser: the setter superseded the LED job, its terminal never arrived
    s.status = CacheStatus(2, "building_full", "", 0.1)
    panel.poll()
    assert panel.job_label.text() == "" and panel.bar.isHidden()
    panel.cancel_button.click()
    assert s.cancelled == [(2, "cache")]


def test_stale_job_is_not_cancelled_even_before_the_next_poll(panel):
    s = _Session(CacheStatus(1, "ready", "", 1.0))
    panel.set_session(s)
    panel.report_progress(_update(gen=1))
    s.generation = 2
    panel.cancel()  # no poll in between: the stale LED job must not be the target
    assert s.cancelled == []


# -- I6 R2 M2: one job per kind ----------------------------------------------------------------


def test_jobs_are_tracked_per_kind_and_a_terminal_clears_only_its_own(panel):
    s = _Session(CacheStatus(3, "ready", "", 1.0))
    panel.set_session(s)
    panel.report_progress(_update(kind="led"))
    panel.report_progress(_update(kind="mask", n_done=2, n_total=5, progress=0.4))
    assert "Mask imaging 2/5" in panel.job_label.text() and "+1 more" in panel.job_label.text()
    panel.cancel()
    assert s.cancelled == [(3, "mask")]  # the newest job is the one shown
    panel.report_progress(_update(kind="mask", done=True, cancelled=True))
    assert "LED section" in panel.job_label.text() and panel.can_cancel  # the LED job survives
    panel.cancel()
    assert s.cancelled[-1] == (3, "led")
    panel.report_progress(_update(kind="led", done=True, progress=1.0))
    assert panel.job_label.text() == "LED section done" and not panel.can_cancel


def test_mask_progress_signal_reaches_the_status_strip_through_main_window(qtbot):
    from functools import partial

    from PySide6 import QtCore, QtWidgets

    from optray.engine.mock import MockSession
    from optray.gui.main_window import MainWindow

    class MaskLike(QtWidgets.QWidget):
        progress_updated = QtCore.Signal(object)

        def set_session(self, session) -> None:
            pass

    session = MockSession(step_s=0)
    try:
        w = MainWindow(session, {"mask_tab": partial(MaskLike)})
        qtbot.addWidget(w)
        w.panels["mask_tab"].progress_updated.emit(_update(kind="mask", gen=session.generation))
        qtbot.waitUntil(lambda: "Mask imaging" in w.status_panel.job_label.text(), timeout=2000)
        assert w.status_panel.can_cancel
    finally:
        session.close()


def test_real_session_led_to_laser_switch_drops_the_led_job(panel, qtbot):
    from pathlib import Path

    from optray.contracts.source_imaging_types import LaserSource, LedSource, Spectrum
    from optray.engine.session import Session
    from optray.gui.led_feed import LedFeed

    lens = Path(__file__).resolve().parents[2] / "data" / "zmx" / "LA1131.zmx"
    session = Session()
    feed = LedFeed(parent=None)
    try:
        session.open_lens(lens)
        session.set_source(LedSource((1.0, 1.0), Spectrum(0.53, 0.03), "lambertian", 1.0, 40.0))
        panel.set_session(session)
        feed.set_session(session)
        feed.progress_updated.connect(panel.report_progress)
        feed.request(0.0)
        qtbot.waitUntil(lambda: "LED section" in panel.job_label.text(), timeout=20000)
        session.set_source(LaserSource(0.6328, (1.0, 1.0), -100.0, (1.0, 1.0)))
        panel.poll()
        assert "LED section" not in panel.job_label.text()
        session.cancel()
    finally:
        session.close()
