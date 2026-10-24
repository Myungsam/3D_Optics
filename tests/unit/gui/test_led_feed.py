"""LedFeed tests (pytest-qt, offscreen): one progressive LED job for the section/profile views."""

from __future__ import annotations

import dataclasses
import math
import threading

import numpy as np
import pytest
from PySide6 import QtCore

from optray.contracts.engine_api import S_CLAMPED_WARNING, ProgressUpdate, SectionResult
from optray.contracts.source_imaging_types import LaserSource, LedSource, Spectrum
from optray.engine.mock import MockSession
from optray.gui.led_feed import DEBOUNCE_MS, LedFeed

_TIMEOUT = 5000
LED = LedSource((1.0, 1.0), Spectrum(0.53, 0.03), "lambertian", 1.0, 40.0)
LASER = LaserSource(0.6328, (1.0, 1.0), -100.0, (1.0, 1.0))


class FakeLedSession:
    """The part of SessionProtocol the feed uses; jobs are driven by the test through the callbacks."""

    def __init__(self, source=LED) -> None:
        self.source = source
        self.generation = 1
        self.system = object()
        self.starts: list[float] = []
        self.callbacks: list = []
        self.fail_with: Exception | None = None
        self.attempts = 0  # start_led_section calls, including the ones that raise
        self.cancels: list[tuple[int | None, str | None]] = []

    def cancel(self, generation=None, kind=None) -> None:
        self.cancels.append((generation, kind))

    def s_range(self) -> tuple[float, float]:
        return (-40.0, 60.0)

    def start_led_section(self, s_mm, on_progress):
        self.attempts += 1
        if self.fail_with is not None:
            raise self.fail_with
        self.starts.append(s_mm)
        self.callbacks.append(on_progress)
        return self.generation


def upd(gen=1, image=True, *, preview=True, done=False, n=8, warnings=(), failed=False, cancelled=False, value=1.0):
    img = np.full((n, n), value) if image else None
    return ProgressUpdate(
        "led", gen, 0.5, 1, 9, img, 0.1, 0.2, preview, done, cancelled=cancelled, failed=failed, warnings=warnings
    )


def from_worker(fn, *args) -> None:
    t = threading.Thread(target=fn, args=args)
    t.start()
    t.join()


@pytest.fixture
def session():
    return FakeLedSession()


@pytest.fixture
def feed(qtbot, session):
    f = LedFeed(parent=None)
    f.set_session(session)
    return f


@pytest.fixture
def received(feed):
    out: dict[str, list] = {"section": [], "progress": [], "threads": []}

    def on_section(res):
        out["section"].append(res)
        out["threads"].append(QtCore.QThread.currentThread())

    feed.section_updated.connect(on_section)
    feed.progress_updated.connect(out["progress"].append)
    return out


def _started(qtbot, session, n=1) -> None:
    qtbot.waitUntil(lambda: len(session.starts) >= n, timeout=_TIMEOUT)


def test_constructible_with_parent_none_and_has_the_main_window_hooks(qtbot):
    f = LedFeed(parent=None)
    assert isinstance(f, QtCore.QObject)
    assert callable(f.set_session)
    assert hasattr(f.progress_updated, "connect") and hasattr(f.section_updated, "connect")
    f.request(1.0)  # no session: nothing happens
    assert f.result() is None


def test_a_burst_of_requests_starts_one_job_at_the_last_s(qtbot, feed, session):
    for s in (1.0, 2.0, 3.0, 4.0):
        feed.request(s)
    assert session.starts == []  # debounced, never started inside request()
    _started(qtbot, session)
    qtbot.wait(3 * DEBOUNCE_MS)
    assert session.starts == [4.0]
    assert DEBOUNCE_MS > 0


def test_the_same_s_and_generation_does_not_restart(qtbot, feed, session):
    feed.request(5.0)
    _started(qtbot, session)
    feed.request(5.0)
    feed.request(5.0)
    qtbot.wait(3 * DEBOUNCE_MS)
    assert session.starts == [5.0]


def test_a_new_generation_restarts_at_the_same_s(qtbot, feed, session):
    feed.request(5.0)
    _started(qtbot, session)
    session.generation = 2  # e.g. the LED emitter was edited (set_source)
    feed.request(5.0)
    _started(qtbot, session, 2)
    assert session.starts == [5.0, 5.0]


def test_s_is_clamped_to_the_session_range(qtbot, feed, session, received):
    feed.request(1000.0)
    _started(qtbot, session)
    assert session.starts == [60.0]
    session.callbacks[0](upd())
    qtbot.waitUntil(lambda: bool(received["section"]), timeout=_TIMEOUT)
    assert received["section"][-1].s_mm == 60.0


def test_the_section_carries_the_s_the_job_computed(qtbot, feed, session, received):
    """I6 re-verify N1 (v1.13): the session clamps an s in front of the LED cache floor onto the floor and
    reports it in ``ProgressUpdate.s_mm``; the section must show that s, not the requested one."""
    feed.request(-13.1)
    _started(qtbot, session)
    assert session.starts == [-13.1]  # inside s_range: the feed itself does not move it
    w = (("s_clamped", S_CLAMPED_WARNING),)
    from_worker(session.callbacks[0], dataclasses.replace(upd(warnings=w), s_mm=0.0))
    qtbot.waitUntil(lambda: bool(received["section"]), timeout=_TIMEOUT)
    assert received["section"][-1].s_mm == 0.0
    assert received["section"][-1].warnings == w
    assert feed.result().s_mm == 0.0


def test_an_update_without_s_keeps_the_requested_s(qtbot, feed, session, received):
    feed.request(-13.1)
    _started(qtbot, session)
    from_worker(session.callbacks[0], upd())  # s_mm None: a producer that does not report it
    qtbot.waitUntil(lambda: bool(received["section"]), timeout=_TIMEOUT)
    assert received["section"][-1].s_mm == -13.1


def test_worker_thread_update_arrives_on_the_gui_thread_as_a_section(qtbot, feed, session, received):
    feed.request(7.5)
    _started(qtbot, session)
    sent = upd(gen=1, preview=True)
    from_worker(session.callbacks[0], sent)
    qtbot.waitUntil(lambda: bool(received["section"]), timeout=_TIMEOUT)
    res = received["section"][0]
    assert isinstance(res, SectionResult)
    assert received["threads"][0] is QtCore.QCoreApplication.instance().thread()
    np.testing.assert_array_equal(res.wave, sent.image)
    assert not np.asarray(res.ideal).any()  # no ABCD reference for an LED
    assert all(math.isnan(r) for r in res.radius_ideal_mm)
    assert res.s_mm == 7.5 and res.generation == 1 and res.is_preview
    assert (res.dx_mm, res.dy_mm) == (0.1, 0.2)
    assert feed.result() is res
    assert received["progress"] and received["progress"][-1].generation == 1


def test_only_the_newest_parked_update_is_emitted(qtbot, feed, session, received):
    feed.request(1.0)
    _started(qtbot, session)
    cb = session.callbacks[0]

    def burst():
        for k in range(5):
            cb(upd(value=float(k + 1)))

    from_worker(burst)
    qtbot.waitUntil(lambda: bool(received["section"]), timeout=_TIMEOUT)
    with qtbot.assertNotEmitted(feed.section_updated, wait=50):
        pass
    assert len(received["section"]) == 1
    assert received["section"][0].wave[0, 0] == 5.0


def test_an_image_less_update_keeps_the_parked_image(qtbot, feed, session, received):
    feed.request(1.0)
    _started(qtbot, session)
    cb = session.callbacks[0]

    def two():
        cb(upd(value=3.0, preview=False))
        cb(upd(image=False, done=True, preview=False))  # terminal heartbeat without an image

    from_worker(two)
    qtbot.waitUntil(lambda: bool(received["progress"]), timeout=_TIMEOUT)
    assert received["progress"][-1].done
    assert received["section"] and received["section"][-1].wave[0, 0] == 3.0


def test_updates_of_a_superseded_job_are_dropped(qtbot, feed, session, received):
    feed.request(1.0)
    _started(qtbot, session)
    feed.request(2.0)
    _started(qtbot, session, 2)
    old, new = session.callbacks
    from_worker(old, upd(value=1.0))
    with qtbot.assertNotEmitted(feed.section_updated, wait=50):
        pass
    from_worker(new, upd(value=2.0))
    qtbot.waitUntil(lambda: bool(received["section"]), timeout=_TIMEOUT)
    assert [r.s_mm for r in received["section"]] == [2.0]


def test_an_update_older_than_the_session_generation_is_dropped_and_the_feed_restarts(qtbot, feed, session, received):
    feed.request(3.0)
    _started(qtbot, session)
    session.generation = 2  # a setter ran; nobody re-requested yet
    from_worker(session.callbacks[0], upd(gen=1))
    _started(qtbot, session, 2)  # the feed restarts at its cursor for the new generation
    assert session.starts == [3.0, 3.0]
    assert received["section"] == []
    from_worker(session.callbacks[1], upd(gen=2))
    qtbot.waitUntil(lambda: bool(received["section"]), timeout=_TIMEOUT)
    assert received["section"][-1].generation == 2


def test_warnings_ride_on_the_section(qtbot, feed, session, received):
    feed.request(1000.0)
    _started(qtbot, session)
    w = (("s_clamped", S_CLAMPED_WARNING),)
    from_worker(session.callbacks[0], upd(warnings=w))
    qtbot.waitUntil(lambda: bool(received["section"]), timeout=_TIMEOUT)
    assert received["section"][-1].warnings == w


def test_a_start_that_raises_is_reported_as_a_failed_terminal(qtbot, feed, session, received):
    session.fail_with = ValueError("an LED section needs an LED source")
    feed.request(1.0)
    qtbot.waitUntil(lambda: bool(received["progress"]), timeout=_TIMEOUT)
    last = received["progress"][-1]
    assert last.kind == "led" and last.done and last.failed and not last.cancelled
    assert "ValueError" in last.message and "LED source" in last.message
    assert received["section"] == []


# --- W7 w7-cr-app L2: a cancelled / failed job is re-run by the next request at the same (generation, s) ----


@pytest.mark.parametrize("ending", ["cancelled", "failed"])
def test_a_request_after_a_terminal_cancel_or_failure_reruns_the_same_s(qtbot, feed, session, received, ending):
    feed.request(5.0)
    _started(qtbot, session)
    end = upd(image=False, done=True, cancelled=ending == "cancelled", failed=ending == "failed")
    from_worker(session.callbacks[0], end)
    qtbot.waitUntil(lambda: bool(received["progress"]) and received["progress"][-1].done, timeout=_TIMEOUT)
    feed.request(5.0)  # the user returns to the same s (or a view refreshes)
    _started(qtbot, session, 2)
    assert session.starts == [5.0, 5.0]


def test_a_finished_job_is_not_rerun_at_the_same_s(qtbot, feed, session, received):
    feed.request(5.0)
    _started(qtbot, session)
    from_worker(session.callbacks[0], upd(done=True, preview=False))
    qtbot.waitUntil(lambda: bool(received["section"]), timeout=_TIMEOUT)
    feed.request(5.0)
    qtbot.wait(3 * DEBOUNCE_MS)
    assert session.starts == [5.0]


def test_a_start_that_raises_is_retried_once_per_request_and_never_loops(qtbot, feed, session, received):
    session.fail_with = RuntimeError("transient")
    feed.request(5.0)
    qtbot.waitUntil(lambda: session.attempts == 1, timeout=_TIMEOUT)
    qtbot.wait(3 * DEBOUNCE_MS)
    assert session.attempts == 1  # a persistent failure does not restart by itself
    feed.request(5.0)
    feed.request(5.0)  # one debounced burst = one retry
    qtbot.waitUntil(lambda: session.attempts == 2, timeout=_TIMEOUT)
    qtbot.wait(3 * DEBOUNCE_MS)
    assert session.attempts == 2
    session.fail_with = None
    feed.request(5.0)
    _started(qtbot, session)
    assert session.starts == [5.0]


def test_a_persistent_async_failure_does_not_loop(qtbot, feed, session, received):
    feed.request(5.0)
    _started(qtbot, session)
    from_worker(session.callbacks[0], upd(image=False, done=True, failed=True))
    qtbot.waitUntil(lambda: bool(received["progress"]) and received["progress"][-1].failed, timeout=_TIMEOUT)
    qtbot.wait(3 * DEBOUNCE_MS)
    assert session.starts == [5.0]  # only a new request re-runs it


def test_a_laser_source_starts_nothing(qtbot, feed, session):
    session.source = LASER
    feed.request(1.0)
    qtbot.wait(3 * DEBOUNCE_MS)
    assert session.starts == []


def test_replacing_the_session_drops_the_old_job(qtbot, feed, session, received):
    feed.request(1.0)
    _started(qtbot, session)
    other = FakeLedSession()
    feed.set_session(other)
    assert feed.result() is None
    from_worker(session.callbacks[0], upd())
    with qtbot.assertNotEmitted(feed.section_updated, wait=50):
        pass
    feed.request(2.0)
    _started(qtbot, other)
    assert other.starts == [2.0]


def test_set_session_with_the_same_session_keeps_the_job(qtbot, feed, session, received):
    feed.request(1.0)
    _started(qtbot, session)
    feed.set_session(session)  # main_window re-attaches the same session on every source push
    from_worker(session.callbacks[0], upd())
    qtbot.waitUntil(lambda: bool(received["section"]), timeout=_TIMEOUT)


def test_mock_session_led_job_reaches_a_full_section(qtbot):
    s = MockSession(step_s=0.0)
    try:
        s.set_source(LED)
        f = LedFeed()
        sections: list[SectionResult] = []
        f.section_updated.connect(sections.append)
        f.set_session(s)
        f.request(10.0)
        qtbot.waitUntil(lambda: bool(sections) and not sections[-1].is_preview, timeout=20_000)
        # the feed parks only the newest update, so a GUI thread that is starved for a while may see the full
        # tier first; what must hold is the order: no preview after a full section
        tiers = [r.is_preview for r in sections]
        assert tiers == sorted(tiers, reverse=True)
        assert sections[-1].wave.shape == (512, 512)
        assert sections[-1].generation == s.generation
    finally:
        s.close()


# -- v1.12: the feed stops its own job by (generation, "led"), never a bare cancel(gen) ----------------


def test_a_new_job_cancels_the_previous_one_by_kind(qtbot, feed, session):
    feed.request(1.0)
    _started(qtbot, session)
    feed.request(2.0)
    _started(qtbot, session, 2)
    assert session.cancels == [(1, "led")]


def test_the_first_job_cancels_nothing(qtbot, feed, session):
    feed.request(1.0)
    _started(qtbot, session)
    assert session.cancels == []


def test_switching_to_a_laser_source_cancels_the_running_job(qtbot, feed, session):
    feed.request(1.0)
    _started(qtbot, session)
    session.source = LASER
    feed.request(1.0)
    qtbot.waitUntil(lambda: session.cancels == [(1, "led")], timeout=_TIMEOUT)
    feed.request(1.0)  # still a laser: the job is already stopped, no second cancel
    qtbot.waitUntil(lambda: not feed._timer.isActive(), timeout=_TIMEOUT)
    assert session.cancels == [(1, "led")]


def test_replacing_the_session_cancels_the_job_on_the_old_session(qtbot, feed, session):
    feed.request(1.0)
    _started(qtbot, session)
    feed.set_session(FakeLedSession())
    assert session.cancels == [(1, "led")]


def test_a_session_without_cancel_is_tolerated(qtbot, feed, session):
    feed.request(1.0)
    _started(qtbot, session)
    del FakeLedSession.cancel
    try:
        feed.request(2.0)
        _started(qtbot, session, 2)
    finally:
        FakeLedSession.cancel = lambda self, generation=None, kind=None: self.cancels.append((generation, kind))
