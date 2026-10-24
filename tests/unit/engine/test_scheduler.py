"""Scheduler: generations, heartbeat, cancel, supersession, lanes, shutdown (condition waits only)."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from optray.contracts.engine_api import CANCEL_DEADLINE_S, HEARTBEAT_S, ProgressUpdate
from optray.engine import scheduler as sch
from optray.engine.scheduler import LANE_THREAD_BUDGET, LANE_THREADS, JobContext, Scheduler, job_fft_threads
from optray.wave import fft as wave_fft

_WAIT = 10.0  # generous condition timeout; never a pass criterion
_SHORT_SHUTDOWN_S = 0.2  # shutdown timeout for the uncooperative-job test (well under _WAIT)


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
    assert LANE_THREAD_BUDGET == {"interactive": 4, "background": 4}
    assert [job_fft_threads("background", k) for k in (1, 2)] == [4, 2]
    assert job_fft_threads("interactive", 1) == 4


def test_lane_policy_stays_within_eight_cores():
    """R8: 2 lanes x 4 threads; a lane full of jobs at their fair share stays within the lane's budget."""
    assert sum(LANE_THREAD_BUDGET.values()) <= 8
    for lane, budget in LANE_THREAD_BUDGET.items():
        assert LANE_THREADS[lane] * job_fft_threads(lane, LANE_THREADS[lane]) <= budget
        assert job_fft_threads(lane, 1) <= wave_fft.FFT_THREADS_DEFAULT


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


def test_context_exposes_the_jobs_fft_thread_budget(sched):
    seen: dict[str, int] = {}
    s1, s2 = Sink(), Sink()
    sched.submit("cache", 1, lambda ctx: seen.__setitem__("i", ctx.fft_threads), s1, lane="interactive")
    sched.submit("led", 1, lambda ctx: seen.__setitem__("b", ctx.fft_threads), s2)
    assert s1.done.wait(_WAIT) and s2.done.wait(_WAIT)
    assert seen == {"i": 4, "b": 4}  # a lone background job gets the lane's whole budget


def test_jobs_run_inside_their_lanes_fft_thread_budget(sched):
    """R8: a job runs under ``wave.fft.fft_threads_scope`` of its share, so ``fft_threads()`` (and with it
    ``thread_map`` and the batch FFT split) inside the job is the scheduler's value; the pool thread is back at the
    default afterwards."""
    seen: dict[str, tuple[int, int]] = {}

    def probe(key: str):
        return lambda ctx: seen.__setitem__(key, (wave_fft.fft_threads(), ctx.fft_threads))

    s1, s2 = Sink(), Sink()
    sched.submit("cache", 1, probe("i"), s1, lane="interactive")
    sched.submit("led", 1, probe("b"), s2)
    assert s1.done.wait(_WAIT) and s2.done.wait(_WAIT)
    assert seen == {"i": (4, 4), "b": (4, 4)}
    s3 = Sink()
    sched.submit("cache", 2, lambda ctx: None, s3, lane="interactive")
    assert s3.done.wait(_WAIT)
    after: list[int] = []
    with wave_fft.fft_threads_scope(3):  # the job's scope never leaks into the pool thread
        sched._pool.submit(lambda: after.append(wave_fft.fft_threads())).result(_WAIT)
    assert after == [wave_fft.FFT_THREADS_DEFAULT]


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


# --- re-entrant and blocking sinks (I2 R4 H1) ----------------------------------------------------------


def test_sink_can_submit_from_its_own_done_update(sched):
    """Chain the next job on done: the sink re-enters submit for the same kind."""
    first, chained = Sink(), Sink()

    def chain(upd: ProgressUpdate) -> None:
        first(upd)
        if upd.done:
            sched.submit("led", 2, lambda ctx: ctx.report(1.0), chained)

    job = sched.submit("led", 1, lambda ctx: ctx.report(0.5), chain)
    assert job.finished.wait(_WAIT)
    assert chained.done.wait(_WAIT)
    assert not chained.updates()[-1].cancelled
    ups = first.updates()
    assert sum(u.done for u in ups) == 1 and not ups[-1].cancelled


def test_sink_can_cancel_its_own_job(sched):
    """A sink cancels its job on a progress update: the cancelled done follows that update and
    nothing follows the done, although the job keeps reporting."""
    sink = Sink()
    cancelled = threading.Event()
    reported_after_cancel = threading.Event()

    def cancel_on_first(upd: ProgressUpdate) -> None:
        sink(upd)
        if upd.image is not None and not cancelled.is_set():
            assert sched.cancel(kind="mask") == 1
            cancelled.set()

    def fn(ctx: JobContext) -> None:
        ctx.report(0.2, image=np.zeros((1, 1)))
        assert cancelled.wait(_WAIT)
        ctx.report(0.6, image=np.zeros((1, 1)))  # dropped
        reported_after_cancel.set()

    job = sched.submit("mask", 3, fn, cancel_on_first)
    assert job.finished.wait(_WAIT)
    assert reported_after_cancel.wait(_WAIT)
    ups = sink.updates()
    assert ups[0].image is not None and ups[0].progress == 0.2
    assert ups[-1].done and ups[-1].cancelled
    assert sum(u.done for u in ups) == 1
    assert all(u.progress < 0.6 for u in ups)


def test_blocking_sink_does_not_stall_other_jobs_or_cancel(sched):
    """Job A's sink blocks; job B's heartbeats keep flowing and cancelling A returns at once."""
    a_sink, b_sink = Sink(), Sink()
    a_blocked, a_unblock = threading.Event(), threading.Event()
    b_started, b_release, a_release = threading.Event(), threading.Event(), threading.Event()

    def blocking(upd: ProgressUpdate) -> None:
        a_sink(upd)
        if upd.image is not None:
            a_blocked.set()
            a_unblock.wait(_WAIT)

    def a_fn(ctx: JobContext) -> None:
        ctx.report(0.3, image=np.zeros((1, 1)))
        a_release.wait(_WAIT)

    try:
        sched.submit("mask", 1, _blocker(b_started, b_release), b_sink)
        assert b_started.wait(_WAIT)
        sched.submit("led", 1, a_fn, blocking)
        assert a_blocked.wait(_WAIT)
        n_beats = sum(1 for u in b_sink.updates() if u.image is None)
        assert b_sink.wait_count(n_beats + 4, lambda u: u.image is None and not u.done)

        returned = threading.Event()
        canceller = threading.Thread(target=lambda: (sched.cancel(kind="led"), returned.set()), daemon=True)
        canceller.start()
        assert returned.wait(CANCEL_DEADLINE_S)
    finally:
        a_unblock.set()
        a_release.set()
        b_release.set()
    assert a_sink.done.wait(_WAIT)
    ups = a_sink.updates()
    assert ups[-1].done and ups[-1].cancelled and sum(u.done for u in ups) == 1
    assert b_sink.done.wait(_WAIT)


# --- failing jobs (I2 R4 M1, L5) ---------------------------------------------------------------------


def test_raising_job_reports_an_error_terminal_update(sched):
    sink = Sink()

    def fn(ctx: JobContext) -> None:
        ctx.report(0.4, n_done=2, n_total=5, image=np.ones((2, 2)), dx_mm=0.1, dy_mm=0.1, is_preview=True)
        raise RuntimeError("fft blew up")

    job = sched.submit("led", 6, fn, sink)
    assert job.finished.wait(_WAIT)
    ups = sink.updates()
    last = ups[-1]
    assert last.done and not last.cancelled
    assert sch.is_error(last)
    assert last.message.startswith(sch.ERROR_PREFIX) and "RuntimeError: fft blew up" in last.message
    assert last.progress == 0.4 and (last.n_done, last.n_total) == (2, 5)  # not forced to 1
    assert last.image is None  # the partial image is not passed off as final
    assert sum(u.done for u in ups) == 1
    assert not any(sch.is_error(u) for u in ups[:-1])


def test_success_and_cancel_are_not_errors(sched):
    ok, cancelled = Sink(), Sink()
    started, release = threading.Event(), threading.Event()
    sched.submit("led", 1, lambda ctx: ctx.report(1.0), ok)
    sched.submit("mask", 1, _blocker(started, release), cancelled)
    assert ok.done.wait(_WAIT) and started.wait(_WAIT)
    sched.cancel(kind="mask")
    assert cancelled.done.wait(CANCEL_DEADLINE_S)
    release.set()
    assert not any(sch.is_error(u) for u in ok.updates() + cancelled.updates())


def test_base_exception_in_job_still_terminates(sched):
    sink = Sink()

    def fn(ctx: JobContext) -> None:
        ctx.report(0.5)
        raise KeyboardInterrupt

    job = sched.submit("mask", 1, fn, sink)
    assert job.finished.wait(_WAIT)
    last = sink.updates()[-1]
    assert last.done and sch.is_error(last) and "KeyboardInterrupt" in last.message
    # the lane is free again
    after = Sink()
    sched.submit("led", 2, lambda ctx: ctx.report(1.0), after)
    assert after.done.wait(_WAIT)


# --- bounded shutdown (I2 R4 M2) ---------------------------------------------------------------------


def test_shutdown_waits_for_a_cooperative_job_to_return():
    s = Scheduler()
    sink = Sink()
    started, returned = threading.Event(), threading.Event()

    def fn(ctx: JobContext) -> None:
        started.set()
        while not ctx.token.is_cancelled():
            threading.Event().wait(0.005)
        returned.set()

    s.submit("led", 1, fn, sink)
    assert started.wait(_WAIT)
    s.shutdown(wait=True)
    assert returned.is_set()
    assert sink.updates()[-1].cancelled


def test_shutdown_abandons_an_uncooperative_job_with_a_warning(caplog):
    s = Scheduler()
    sink = Sink()
    started, release = threading.Event(), threading.Event()

    def stubborn(ctx: JobContext) -> None:  # never polls its token
        started.set()
        release.wait(_WAIT)

    s.submit("mask", 9, stubborn, sink)
    assert started.wait(_WAIT)
    returned = threading.Event()
    closer = threading.Thread(target=lambda: (s.shutdown(wait=True, timeout=_SHORT_SHUTDOWN_S), returned.set()))
    try:
        with caplog.at_level("WARNING", logger=sch.__name__):
            closer.start()
            assert returned.wait(_WAIT)  # bounded: the stubborn job is still running
            assert not release.is_set()
        assert sink.updates()[-1].cancelled
        assert any("abandon" in r.getMessage() and "mask" in r.getMessage() for r in caplog.records)
    finally:
        release.set()
        closer.join(_WAIT)


def test_default_shutdown_timeout_covers_the_cancel_deadline():
    assert sch.SHUTDOWN_TIMEOUT_S >= CANCEL_DEADLINE_S


# --- checkpoint policy (I2 R4 M3) --------------------------------------------------------------------


def _held_interactive(started: threading.Event, release: threading.Event):
    def fn(ctx: JobContext) -> None:
        started.set()
        while not release.wait(0.005):
            if ctx.token.is_cancelled():
                return

    return fn


def test_checkpoint_holds_while_an_interactive_job_is_queued(sched, monkeypatch):
    """Between two back-to-back interactive jobs nothing runs on the interactive lane for a moment;
    the queued second job must still hold the background checkpoint. The gap is widened on purpose."""
    bg = Sink()
    i1_started, i1_release = threading.Event(), threading.Event()
    i2_started, i2_release = threading.Event(), threading.Event()
    at_checkpoint, passed = threading.Event(), threading.Event()
    original_pump = sched._pump
    widened = threading.Event()

    def widened_pump() -> None:
        on_worker = threading.current_thread().name.startswith("optray-engine")
        if i1_release.is_set() and on_worker and not widened.is_set():
            widened.set()
            passed.wait(10 * HEARTBEAT_S)  # gap: I1 has finished, I2 is still queued
        original_pump()

    monkeypatch.setattr(sched, "_pump", widened_pump)

    def bg_fn(ctx: JobContext) -> None:
        at_checkpoint.set()
        ctx.checkpoint()
        passed.set()

    sched.submit("cache", 1, _held_interactive(i1_started, i1_release), Sink(), lane="interactive")
    assert i1_started.wait(_WAIT)
    sched.submit("mask", 1, _held_interactive(i2_started, i2_release), Sink(), lane="interactive")  # queued
    sched.submit("led", 1, bg_fn, bg)
    assert at_checkpoint.wait(_WAIT)
    i1_release.set()
    assert i2_started.wait(_WAIT)
    assert widened.is_set()
    assert not passed.wait(5 * HEARTBEAT_S)
    i2_release.set()
    assert passed.wait(_WAIT)
    assert bg.done.wait(_WAIT)


def test_background_progresses_after_a_bounded_number_of_interactive_jobs(sched):
    """A continuous interactive burst (z-cursor drag: each job supersedes the last) holds a background
    checkpoint for at most BG_MAX_YIELD_JOBS interactive starts."""
    bg = Sink()
    at_checkpoint, passed = threading.Event(), threading.Event()
    release = threading.Event()

    def bg_fn(ctx: JobContext) -> None:
        at_checkpoint.set()
        ctx.checkpoint()
        passed.set()
        release.wait(_WAIT)

    started = threading.Event()
    sched.submit("cache", 0, _held_interactive(started, release), Sink(), lane="interactive")
    assert started.wait(_WAIT)
    sched.submit("led", 0, bg_fn, bg)
    assert at_checkpoint.wait(_WAIT)
    try:
        for gen in range(1, sch.BG_MAX_YIELD_JOBS + 1):
            assert not passed.is_set()
            started = threading.Event()
            sched.submit("cache", gen, _held_interactive(started, release), Sink(), lane="interactive")
            assert started.wait(_WAIT)
        # interactive work is still running, yet the background job got past its checkpoint
        assert passed.wait(_WAIT)
    finally:
        release.set()
    assert bg.done.wait(_WAIT)


def test_error_terminal_update_sets_contract_failed_flag():
    """Contract v1.6: the terminal update of a raising job carries failed=True; success and cancel do not."""
    done = threading.Event()
    got = []

    def boom(ctx):
        raise RuntimeError("boom")

    def sink(upd):
        got.append(upd)
        if upd.done:
            done.set()

    s = sch.Scheduler()
    try:
        s.submit("mask", 1, boom, sink)
        assert done.wait(5.0)
    finally:
        s.shutdown()
    last = got[-1]
    assert last.failed and last.done and not last.cancelled and last.image is None
    assert all(not u.failed for u in got[:-1])


_W1 = ("nyquist", "grid too coarse")
_W2 = ("proxy_glass", "proxy")


def test_report_warnings_ride_on_every_later_update_including_the_terminal(sched):
    """Contract v1.10 ProgressUpdate.warnings (CCR progressive-real): de-duplicated, arrival order, kept
    on heartbeats and on the done, cancelled and failed terminals."""
    for ending in ("done", "cancelled", "failed"):
        sink = Sink()
        started, release = threading.Event(), threading.Event()

        def fn(ctx: JobContext, ending=ending, started=started, release=release) -> None:
            ctx.report(0.1)
            ctx.report(0.2, warnings=(_W1,))
            ctx.report(0.3, warnings=(_W2, _W1))
            started.set()
            while not release.wait(0.005):
                if ctx.token.is_cancelled():
                    return
            if ending == "failed":
                raise RuntimeError("boom")

        sched.submit("led", 3, fn, sink)
        assert started.wait(_WAIT)
        assert sink.wait_count(2, lambda u: u.image is None and not u.done and u.progress == 0.3)  # heartbeats
        if ending == "cancelled":
            sched.cancel(3)
        else:
            release.set()
        assert sink.done.wait(_WAIT)
        ups = sink.updates()
        assert ups[0].warnings == ()
        assert ups[1].warnings == (_W1,)
        assert all(u.warnings == (_W1, _W2) for u in ups[2:]), [u.warnings for u in ups]
        last = ups[-1]
        assert last.done and (last.cancelled, last.failed) == (ending == "cancelled", ending == "failed")


_W3 = ("energy_loss", "preview-only spill")


def test_full_tier_updates_drop_the_preview_tiers_warnings(sched):
    """R3a carry-over (perf-sources): warnings reset per tier. Warnings reported before the first preview
    update (a job-wide note, e.g. the session's s_clamped) ride on every update; the preview's own ride on
    the preview updates only; from the first full-tier update on, only the full tier's are added."""
    sink = Sink()
    img = np.ones((2, 2))

    def fn(ctx: JobContext) -> None:
        ctx.report(0.0, warnings=(_W2,))  # job-wide, before any tier
        ctx.report(0.05, image=img, is_preview=True, warnings=(_W3,))
        ctx.report(0.1, is_preview=True)
        ctx.report(0.5, image=img, is_preview=False, warnings=(_W1,))
        ctx.report(0.9, image=img, is_preview=False)

    sched.submit("led", 1, fn, sink)
    assert sink.done.wait(_WAIT)
    ups = sink.updates()
    assert [u.warnings for u in ups] == [(_W2,), (_W2, _W3), (_W2, _W3), (_W2, _W1), (_W2, _W1), (_W2, _W1)]
    assert ups[-1].done and not ups[-1].is_preview


def test_a_job_cancelled_in_its_preview_keeps_the_preview_warnings(sched):
    sink = Sink()
    started, release = threading.Event(), threading.Event()

    def fn(ctx: JobContext) -> None:
        ctx.report(0.05, image=np.ones((2, 2)), is_preview=True, warnings=(_W3,))
        started.set()
        while not release.wait(0.005):
            if ctx.token.is_cancelled():
                return

    sched.submit("led", 1, fn, sink)
    assert started.wait(_WAIT)
    sched.cancel(1)
    assert sink.done.wait(_WAIT)
    release.set()
    last = sink.updates()[-1]
    assert last.cancelled and last.warnings == (_W3,)


def test_submit_without_supersede_leaves_same_kind_jobs_running(sched):
    """A helper job (the session's interior warming, kind "cache") must not cancel the build it follows; a later
    superseding submit still cancels both."""
    started, release = threading.Event(), threading.Event()
    first, helper, newer = Sink(), Sink(), Sink()
    sched.submit("cache", 1, _blocker(started, release), first, lane="interactive")
    assert started.wait(_WAIT)
    helper_started = threading.Event()
    sched.submit("cache", 1, _blocker(helper_started, release), helper, supersede=False)
    assert helper_started.wait(_WAIT)
    assert not first.done.is_set()
    sched.submit("cache", 2, lambda ctx: None, newer, lane="interactive")
    assert first.done.wait(_WAIT) and helper.done.wait(_WAIT) and newer.done.wait(_WAIT)
    assert first.updates()[-1].cancelled and helper.updates()[-1].cancelled


def test_background_jobs_share_the_lane_budget_dynamically(sched):
    """Abbe miss (W6 drain): a lone background job gets the lane's 4 threads; when a second starts, the two
    converge to 2 each at their checkpoints (the newcomer takes what the other leaves, at least 1), never both
    4; when one ends the other gets 4 back at its next checkpoint."""
    seen: dict[str, list[int]] = {"a": [], "b": []}
    b_started, b_release, a_release = threading.Event(), threading.Event(), threading.Event()
    lock = threading.Lock()

    def note(key: str) -> None:
        with lock:
            seen[key].append(wave_fft.fft_threads())

    def job_a(ctx: JobContext) -> None:
        note("a")
        b_started.wait(_WAIT)
        while not a_release.is_set():
            if ctx.checkpoint():
                return
            note("a")
            time.sleep(0.005)

    def job_b(ctx: JobContext) -> None:
        note("b")
        b_started.set()
        while not b_release.is_set():
            if ctx.checkpoint():
                return
            note("b")
            time.sleep(0.005)

    sa, sb = Sink(), Sink()
    sched.submit("led", 1, job_a, sa)
    deadline = time.monotonic() + _WAIT
    while not seen["a"] and time.monotonic() < deadline:
        time.sleep(0.002)
    sched.submit("mask", 1, job_b, sb)
    deadline = time.monotonic() + _WAIT
    while not (seen["a"][-1:] == [2] and seen["b"][-1:] == [2]) and time.monotonic() < deadline:
        time.sleep(0.005)
    with lock:
        assert seen["a"][0] == 4  # alone
        assert seen["b"][0] < 4  # never both at 4
        assert seen["a"][-1] == 2 and seen["b"][-1] == 2
    b_release.set()
    assert sb.done.wait(_WAIT)
    deadline = time.monotonic() + _WAIT
    while seen["a"][-1] != 4 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert seen["a"][-1] == 4  # the survivor takes the lane back at its next checkpoint
    a_release.set()
    assert sa.done.wait(_WAIT)
    assert sched._held == {}  # nothing held after the jobs end


def test_a_helper_job_takes_one_thread_and_leaves_the_rest_to_a_user_job(sched):
    """The session's cache warming is a helper job: 1 thread, not a peer, so a user job beside it gets >= 3
    (budget - 1), and 4 once the helper ends."""
    seen: dict[str, list[int]] = {"helper": [], "user": []}
    helper_running, helper_release, user_release = threading.Event(), threading.Event(), threading.Event()

    def helper(ctx: JobContext) -> None:
        seen["helper"].append(wave_fft.fft_threads())
        helper_running.set()
        helper_release.wait(_WAIT)

    def user(ctx: JobContext) -> None:
        seen["user"].append(wave_fft.fft_threads())
        while not user_release.is_set():
            if ctx.checkpoint():
                return
            seen["user"].append(wave_fft.fft_threads())
            time.sleep(0.005)

    sh, su = Sink(), Sink()
    sched.submit("cache", 1, helper, sh, supersede=False, helper=True)
    assert helper_running.wait(_WAIT)
    sched.submit("mask", 1, user, su)
    deadline = time.monotonic() + _WAIT
    while len(seen["user"]) < 3 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert seen["helper"] == [1]
    assert min(seen["user"]) >= 3 and seen["user"][0] == 3
    helper_release.set()
    assert sh.done.wait(_WAIT)
    deadline = time.monotonic() + _WAIT
    while seen["user"][-1] != 4 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert seen["user"][-1] == 4
    user_release.set()
    assert su.done.wait(_WAIT)


def test_a_queued_job_gets_no_heartbeat_before_it_has_run_for_heartbeat_s(sched):
    """The heartbeat interval counts from the moment a job starts running, not from its submit (the W6 flake of
    test_sink_can_cancel_its_own_job under load: a job queued longer than HEARTBEAT_S got a heartbeat before its
    first image). Ordering, not timing: the job's last-emit stamp is not older than the moment it could start."""
    releases = [threading.Event(), threading.Event()]
    starts = [threading.Event(), threading.Event()]
    blockers = [Sink(), Sink()]
    for k in range(2):  # fill the background lane
        sched.submit("led" if k == 0 else "cache", 1, _blocker(starts[k], releases[k]), blockers[k], supersede=False)
        assert starts[k].wait(_WAIT)
    sink = Sink()
    stamps: dict[str, float] = {}

    def fn(ctx: JobContext) -> None:
        stamps["last_emit"] = ctx._job._last_emit

    sched.submit("mask", 2, fn, sink)
    time.sleep(3 * HEARTBEAT_S)  # queued past one interval (only makes the old stamp older)
    stamps["released"] = time.monotonic()
    releases[0].set()  # the queued job can start only after this
    assert sink.done.wait(_WAIT)
    assert stamps["last_emit"] >= stamps["released"]
    releases[1].set()


def test_a_jobs_s_mm_rides_on_every_update_and_a_pending_s_holds_heartbeats(sched):
    """v1.13: ``submit(s_mm=...)`` puts the s on every update, heartbeats and the terminal included; with
    ``s_pending`` no heartbeat is sent until the job settles its s with ``ctx.set_s_mm`` (event order)."""
    sink = Sink()
    settle, release = threading.Event(), threading.Event()

    def fn(ctx: JobContext) -> None:
        settle.wait(_WAIT)
        ctx.set_s_mm(4.5)
        ctx.report(0.1, image=np.zeros((1, 1)))
        release.wait(_WAIT)

    sched.submit("led", 1, fn, sink, s_mm=-3.0, s_pending=True)
    time.sleep(5 * HEARTBEAT_S)  # long enough for several heartbeats, were they allowed
    assert sink.updates() == []  # held while the s is pending
    settle.set()
    assert sink.wait_count(3, lambda u: u.image is None and not u.done)  # heartbeats after the s is settled
    release.set()
    assert sink.done.wait(_WAIT)
    assert {u.s_mm for u in sink.updates()} == {4.5}
    other = Sink()
    sched.submit("mask", 1, lambda ctx: None, other)
    assert other.done.wait(_WAIT) and {u.s_mm for u in other.updates()} == {None}
