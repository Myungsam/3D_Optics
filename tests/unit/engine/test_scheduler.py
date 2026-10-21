"""Scheduler: generations, heartbeat, cancel, supersession, lanes, shutdown (condition waits only)."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from optray.contracts.engine_api import CANCEL_DEADLINE_S, HEARTBEAT_S, ProgressUpdate
from optray.engine.scheduler import LANE_FFT_WORKERS, LANE_THREADS, JobContext, Scheduler

_WAIT = 10.0  # generous condition timeout; never a pass criterion


class Sink:
    def __init__(self) -> None:
        self.events: list[tuple[float, ProgressUpdate]] = []
        self.done = threading.Event()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

    def __call__(self, upd: ProgressUpdate) -> None:
        with self._cond:
            self.events.append((time.perf_counter(), upd))
            if upd.done:
                self.done.set()
            self._cond.notify_all()

    def wait_count(self, n: int, pred=lambda u: True) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: sum(1 for _, u in self.events if pred(u)) >= n, timeout=_WAIT)

    def updates(self) -> list[ProgressUpdate]:
        with self._lock:
            return [u for _, u in self.events]


@pytest.fixture
def sched():
    s = Scheduler()
    yield s
    s.shutdown()


def _blocker(started: threading.Event, release: threading.Event):
    def fn(ctx: JobContext) -> None:
        ctx.report(0.25, n_done=1, n_total=4, image=np.ones((2, 2)), dx_mm=0.1, dy_mm=0.2, is_preview=True)
        started.set()
        while not release.wait(0.005):
            if ctx.token.is_cancelled():
                return

    return fn


def test_lane_policy():
    assert LANE_THREADS == {"interactive": 1, "background": 2}
    assert LANE_FFT_WORKERS == {"interactive": 6, "background": 1}


def test_normal_job_reports_generation_and_final_done(sched):
    sink = Sink()

    def fn(ctx: JobContext) -> None:
        for i in range(1, 5):
            ctx.report(
                i / 4, n_done=i, n_total=4, image=np.full((2, 2), float(i)), dx_mm=0.5, dy_mm=0.5, is_preview=i < 4
            )

    job = sched.submit("led", 7, fn, sink)
    assert sink.done.wait(_WAIT)
    assert job.finished.wait(_WAIT)
    ups = sink.updates()
    assert {u.generation for u in ups} == {7}
    assert all(u.kind == "led" for u in ups)
    last = ups[-1]
    assert last.done and not last.cancelled and not last.is_preview
    assert last.progress == 1.0 and last.n_done == last.n_total == 4
    assert last.image is not None and last.image[0, 0] == 4.0
    assert sum(u.done for u in ups) == 1


def test_progress_is_monotonic_even_if_job_regresses(sched):
    sink = Sink()

    def fn(ctx: JobContext) -> None:
        ctx.report(0.5)
        ctx.report(0.2)
        ctx.report(0.7)

    sched.submit("mask", 1, fn, sink)
    assert sink.done.wait(_WAIT)
    p = [u.progress for u in sink.updates()]
    assert p == sorted(p) and p[-1] == 1.0


def test_exception_in_job_yields_done_with_message(sched):
    sink = Sink()

    def fn(ctx: JobContext) -> None:
        raise ValueError("boom")

    sched.submit("cache", 1, fn, sink, lane="interactive")
    assert sink.done.wait(_WAIT)
    last = sink.updates()[-1]
    assert last.done and not last.cancelled and "boom" in last.message


def test_raising_callback_does_not_kill_the_job(sched):
    calls = []
    finished = threading.Event()

    def bad(upd: ProgressUpdate) -> None:
        calls.append(upd)
        if upd.done:
            finished.set()
        raise RuntimeError("sink failure")

    sched.submit("led", 1, lambda ctx: ctx.report(0.5), bad)
    assert finished.wait(_WAIT)


def test_heartbeats_repeat_last_progress_without_image(sched):
    sink = Sink()
    started, release = threading.Event(), threading.Event()
    sched.submit("mask", 3, _blocker(started, release), sink)
    assert started.wait(_WAIT)
    assert sink.wait_count(4, lambda u: u.image is None and not u.done)
    release.set()
    assert sink.done.wait(_WAIT)
    beats = [u for u in sink.updates() if u.image is None and not u.done]
    assert all(u.progress == 0.25 and u.n_done == 1 and u.n_total == 4 and u.generation == 3 for u in beats)
    assert all(u.is_preview and u.dx_mm == 0.1 for u in beats)


@pytest.mark.perf
def test_heartbeat_gap_within_limit(sched):
    sink = Sink()
    started, release = threading.Event(), threading.Event()
    sched.submit("mask", 1, _blocker(started, release), sink)
    assert started.wait(_WAIT)
    assert sink.wait_count(20, lambda u: u.image is None)
    release.set()
    assert sink.done.wait(_WAIT)
    times = [t for t, _ in sink.events]
    assert max(b - a for a, b in zip(times, times[1:], strict=False)) <= 5 * HEARTBEAT_S


def test_no_heartbeat_before_start_or_after_done(sched):
    sink = Sink()
    sched.submit("led", 1, lambda ctx: ctx.report(1.0), sink)
    assert sink.done.wait(_WAIT)
    n = len(sink.updates())
    # heartbeat thread keeps scanning; wait for several periods on a condition that never fires
    assert not threading.Event().wait(10 * HEARTBEAT_S)
    assert len(sink.updates()) == n


def test_cancel_emits_single_cancelled_done_and_nothing_after(sched):
    sink = Sink()
    started, release = threading.Event(), threading.Event()
    job = sched.submit("mask", 5, _blocker(started, release), sink)
    assert started.wait(_WAIT)
    assert sched.cancel(5) == 1
    assert sink.done.wait(CANCEL_DEADLINE_S)
    assert job.cancelled
    release.set()
    assert job.finished.wait(_WAIT)
    assert not threading.Event().wait(5 * HEARTBEAT_S)
    ups = sink.updates()
    assert ups[-1].done and ups[-1].cancelled
    assert sum(u.done for u in ups) == 1
    assert ups[-1].generation == 5


def test_updates_reported_after_cancel_are_dropped(sched):
    sink = Sink()
    cancelled, proceed = threading.Event(), threading.Event()

    def fn(ctx: JobContext) -> None:
        ctx.report(0.1, n_done=1, n_total=10, image=np.zeros((1, 1)))
        cancelled.wait(_WAIT)
        ctx.report(0.9, n_done=9, n_total=10, image=np.zeros((1, 1)))  # must be swallowed
        proceed.set()

    job = sched.submit("led", 2, fn, sink)
    assert sink.wait_count(1, lambda u: u.image is not None)
    sched.cancel(2)
    cancelled.set()
    assert proceed.wait(_WAIT)
    assert job.finished.wait(_WAIT)
    ups = sink.updates()
    assert ups[-1].done and ups[-1].cancelled
    assert all(u.progress < 0.9 for u in ups)


def test_cancel_pending_job_never_runs(sched):
    s1, s2, s3 = Sink(), Sink(), Sink()
    st1, st2, rel = threading.Event(), threading.Event(), threading.Event()
    ran = threading.Event()
    sched.submit("led", 1, _blocker(st1, rel), s1)
    sched.submit("cache", 1, _blocker(st2, rel), s2)
    assert st1.wait(_WAIT) and st2.wait(_WAIT)
    # background lane holds 2 threads; a third background job waits in the queue
    third = sched.submit("mask", 1, lambda ctx: ran.set(), s3)
    assert not third.finished.is_set()
    sched.cancel(kind="mask")
    assert s3.done.wait(CANCEL_DEADLINE_S)
    assert s3.updates()[-1].cancelled
    rel.set()
    assert s1.done.wait(_WAIT) and s2.done.wait(_WAIT)
    assert not ran.is_set()


def test_new_job_of_same_kind_supersedes_previous(sched):
    first, second = Sink(), Sink()
    started, release = threading.Event(), threading.Event()
    sched.submit("mask", 4, _blocker(started, release), first)
    assert started.wait(_WAIT)
    sched.submit("mask", 4, lambda ctx: ctx.report(1.0), second)  # same generation, same kind
    assert first.done.wait(CANCEL_DEADLINE_S)
    assert first.updates()[-1].cancelled
    assert second.done.wait(_WAIT)
    assert not any(u.cancelled for u in second.updates())
    release.set()


def test_other_kinds_survive_a_new_job(sched):
    led, mask = Sink(), Sink()
    started, release = threading.Event(), threading.Event()
    sched.submit("led", 1, _blocker(started, release), led)
    assert started.wait(_WAIT)
    sched.submit("mask", 1, lambda ctx: ctx.report(1.0), mask)
    assert mask.done.wait(_WAIT)
    assert not led.done.is_set()
    release.set()
    assert led.done.wait(_WAIT)
    assert not any(u.cancelled for u in led.updates())


def test_supersede_cancels_only_older_generations(sched):
    old, new = Sink(), Sink()
    st_old, st_new, rel = threading.Event(), threading.Event(), threading.Event()
    sched.submit("led", 1, _blocker(st_old, rel), old)
    sched.submit("mask", 2, _blocker(st_new, rel), new)
    assert st_old.wait(_WAIT) and st_new.wait(_WAIT)
    assert sched.supersede(2) == 1
    assert old.done.wait(CANCEL_DEADLINE_S)
    assert old.updates()[-1].cancelled
    assert not new.done.is_set()
    rel.set()
    assert new.done.wait(_WAIT)


def test_cancel_all(sched):
    sinks = [Sink(), Sink()]
    started = [threading.Event(), threading.Event()]
    rel = threading.Event()
    sched.submit("led", 1, _blocker(started[0], rel), sinks[0])
    sched.submit("mask", 1, _blocker(started[1], rel), sinks[1])
    assert all(e.wait(_WAIT) for e in started)
    assert sched.cancel() == 2
    assert all(s.done.wait(CANCEL_DEADLINE_S) and s.updates()[-1].cancelled for s in sinks)
    rel.set()


def test_background_checkpoint_yields_to_interactive(sched):
    bg, fg = Sink(), Sink()
    bg_waiting, fg_started, fg_release = threading.Event(), threading.Event(), threading.Event()
    order: list[str] = []
    lock = threading.Lock()

    def bg_fn(ctx: JobContext) -> None:
        assert fg_started.wait(_WAIT)
        bg_waiting.set()
        ctx.checkpoint()  # blocks until the interactive job is gone
        with lock:
            order.append("bg")

    def fg_fn(ctx: JobContext) -> None:
        fg_started.set()
        assert bg_waiting.wait(_WAIT)
        fg_release.wait(_WAIT)
        with lock:
            order.append("fg")

    sched.submit("led", 1, bg_fn, bg)
    sched.submit("cache", 1, fg_fn, fg, lane="interactive")
    assert bg_waiting.wait(_WAIT)
    assert not bg.done.wait(10 * HEARTBEAT_S)  # held at the checkpoint
    fg_release.set()
    assert bg.done.wait(_WAIT) and fg.done.wait(_WAIT)
    assert order == ["fg", "bg"]


def test_checkpoint_returns_when_cancelled(sched):
    sink = Sink()
    fg_started, fg_release, result = threading.Event(), threading.Event(), []
    in_checkpoint, returned = threading.Event(), threading.Event()
    fg_sink = Sink()
    sched.submit("cache", 1, lambda ctx: (fg_started.set(), fg_release.wait(_WAIT)), fg_sink, lane="interactive")
    assert fg_started.wait(_WAIT)

    def bg_fn(ctx: JobContext) -> None:
        in_checkpoint.set()
        result.append(ctx.checkpoint())
        returned.set()

    sched.submit("led", 1, bg_fn, sink)
    assert in_checkpoint.wait(_WAIT)
    sched.cancel(kind="led")
    assert sink.done.wait(CANCEL_DEADLINE_S)
    # the checkpoint wakes on cancel even though the interactive job is still running
    assert returned.wait(_WAIT)
    assert not fg_sink.done.is_set()
    fg_release.set()
    assert fg_sink.done.wait(_WAIT)
    assert result == [True]


def test_context_exposes_lane_fft_workers(sched):
    seen: dict[str, int] = {}
    s1, s2 = Sink(), Sink()
    sched.submit("cache", 1, lambda ctx: seen.__setitem__("i", ctx.fft_workers), s1, lane="interactive")
    sched.submit("led", 1, lambda ctx: seen.__setitem__("b", ctx.fft_workers), s2)
    assert s1.done.wait(_WAIT) and s2.done.wait(_WAIT)
    assert seen == {"i": 6, "b": 1}


def test_shutdown_cancels_live_jobs_and_rejects_new_ones():
    s = Scheduler()
    sink = Sink()
    started, release = threading.Event(), threading.Event()
    s.submit("mask", 1, _blocker(started, release), sink)
    assert started.wait(_WAIT)
    s.shutdown()
    assert sink.done.is_set() and sink.updates()[-1].cancelled
    with pytest.raises(RuntimeError):
        s.submit("led", 2, lambda ctx: None, sink)
    s.shutdown()  # idempotent
