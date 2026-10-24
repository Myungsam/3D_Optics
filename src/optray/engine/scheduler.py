"""Job scheduler for the engine session (plan §2(c) thread policy). No Qt.

One ``ThreadPoolExecutor`` serves two lanes: ``interactive`` (1 thread) for z queries and cache
rebuilds and ``background`` (2 threads) for LED and mask accumulation and cache warming. R8: each lane
has a budget of ``LANE_THREAD_BUDGET`` threads (2 lanes × 4 ≤ 8 cores), shared by the lane's running
jobs: a job runs under ``wave.fft.fft_threads_scope`` of its share, which bounds ``thread_map`` and the
batch FFT split inside it (scipy.fft workers > 1 gain nothing on this build, prof-led, so parallel work
means threads). The share is recomputed when the job starts and at every ``checkpoint()`` (its batch
boundary): the fair share ``job_fft_threads(lane, running)``, but never more than the other running
jobs of the lane leave (at least 1). A lone background job gets 4; a second one starts with what the
first leaves (1) and both settle at 2 once the first passes a checkpoint; the survivor gets 4 back at
its next checkpoint. Until the older job's next checkpoint the lane may hold one thread more than its
budget (the newcomer's floor of 1), never two jobs at 4. A ``helper`` job (``submit(helper=True)``: the
session's cache warming) always gets 1 thread and is not a peer, so a user job running beside it gets
``budget - 1`` (3) and the whole budget once it ends. Background jobs yield at
``JobContext.checkpoint()`` while interactive work is queued or running (bounded, see below).

A job is ``fn(ctx)``. It reports progress through ``ctx.report`` and polls ``ctx.token`` (and calls
``ctx.checkpoint()``) at sample boundaries. The scheduler adds:

- generation tags: every ``ProgressUpdate`` carries the job's generation;
- heartbeats: while a job runs, an image-less update repeats the last progress every
  ``HEARTBEAT_S`` (counted from the job's start, not its submit) unless a real update was just sent;
- one terminal update: ``done`` (progress 1) when ``fn`` returns, ``done`` + ``cancelled`` the
  moment the job is cancelled, or an error update when ``fn`` raises (see :func:`is_error`).
  Cancelling queues the terminal update at once (well inside ``CANCEL_DEADLINE_S``) and every
  later update of that job is dropped, so nothing arrives after the terminal update;
- supersession: ``submit`` cancels earlier jobs of the same kind (unless ``supersede=False``, for a
  helper job that must not stop the job it follows); ``cancel`` selects by generation
  and/or kind (no arguments cancels everything).

Delivery. A job's updates go through a per-job FIFO and are delivered **outside** the job lock by
one drainer at a time, so a callback may re-enter the scheduler (submit, cancel, supersede) for its
own job, and the order (terminal last, nothing after it) holds. Real updates and the terminal update
are delivered on the reporting thread (worker or cancelling thread) unless a delivery of that job is
already in progress, in which case that drainer delivers them. Heartbeats are delivered on a small
pool, one thread per running job at most (a job whose delivery is in progress gets no heartbeat), so
a blocking callback stalls only its own job. Callbacks should still return quickly.

Errors (I2 R4 M1). ``ProgressUpdate`` has no error field (CCR ``fix-i2-engine``): a job that raises
ends with ``done=True``, ``cancelled=False``, ``message = ERROR_PREFIX + "<Type>: <text>"``, its
progress and counts left at their last values and ``image=None`` (no partial image passed off as
final). A successful ``done`` always has an empty message.

Checkpoint policy (I2 R4 M3). A background job waits in ``checkpoint()`` while an interactive job is
queued or running, but for at most ``BG_MAX_YIELD_JOBS`` interactive job starts per checkpoint, so a
continuous interactive burst (each job superseding the last) cannot starve it: it advances at least
one sample per ``BG_MAX_YIELD_JOBS`` interactive jobs. A single long interactive job still holds it.

Shutdown (I2 R4 M2). ``shutdown(wait=True, timeout=...)`` cancels every token first, then waits up to
``timeout`` for running jobs to return. A job that does not poll its token is abandoned with a log
warning; its pool thread keeps running until ``fn`` returns (Python cannot stop a thread, and the
executor's threads are joined at interpreter exit).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from optray.contracts.engine_api import (
    CANCEL_DEADLINE_S,
    HEARTBEAT_S,
    Generation,
    ProgressCallback,
    ProgressKind,
    ProgressUpdate,
)
from optray.contracts.wave_types import WaveWarning
from optray.wave.fft import fft_threads_scope

Lane = Literal["interactive", "background"]

LANE_THREADS: dict[Lane, int] = {"interactive": 1, "background": 2}
LANE_THREAD_BUDGET: dict[Lane, int] = {"interactive": 4, "background": 4}
"""Threads a lane may use at once (R8: 2 lanes × 4 ≤ 8 cores), shared by its concurrent jobs."""


def job_fft_threads(lane: Lane, running: int) -> int:
    """Fair ``wave.fft.fft_threads`` share of one of ``running`` concurrent jobs of ``lane``."""
    return max(1, LANE_THREAD_BUDGET[lane] // max(1, running))


ERROR_PREFIX = "error: "
"""Message prefix of the terminal update of a job that raised (no error field in the contract)."""

BG_MAX_YIELD_JOBS = 4
"""A background checkpoint lets at most this many interactive jobs start before it returns."""

SHUTDOWN_TIMEOUT_S = 2.0 * CANCEL_DEADLINE_S
"""Default bound on ``shutdown(wait=True)``: a cooperative job stops within ``CANCEL_DEADLINE_S``."""

_log = logging.getLogger(__name__)

__all__ = [
    "BG_MAX_YIELD_JOBS",
    "CANCEL_DEADLINE_S",
    "ERROR_PREFIX",
    "HEARTBEAT_S",
    "SHUTDOWN_TIMEOUT_S",
    "Job",
    "JobContext",
    "Lane",
    "Scheduler",
    "Token",
    "is_error",
    "job_fft_threads",
]


def is_error(upd: ProgressUpdate) -> bool:
    """True for the terminal update of a job that raised."""
    return upd.failed  # contract v1.6; the message still starts with ERROR_PREFIX for logs


class Token:
    """Cancel token of a job (``CancelToken``); ``set`` cancels."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def set(self) -> None:
        self._event.set()


class Job:
    """Handle returned by ``Scheduler.submit``."""

    def __init__(
        self,
        kind: ProgressKind,
        lane: Lane,
        generation: Generation,
        on_progress: ProgressCallback,
        helper: bool = False,
        s_mm: float | None = None,
        s_pending: bool = False,
    ) -> None:
        self.kind = kind
        self.lane = lane
        self.helper = helper  # 1 thread, never a peer (module docstring)
        self._s_mm = s_mm  # ProgressUpdate.s_mm (v1.13) of every update of this job
        self._s_pending = s_pending  # until JobContext.set_s_mm: no heartbeat (it would carry a provisional s)
        self.generation = generation
        self.token = Token()
        self._on_progress = on_progress
        self._lock = threading.Lock()  # guards the state below; never held while a callback runs
        self._terminal = False
        self._running = False
        self._progress = 0.0
        self._n_done = 0
        self._n_total = 0
        self._image: NDArray[np.float64] | None = None
        self._warnings: tuple[WaveWarning, ...] = ()  # job-wide + current tier, de-duplicated, arrival order
        self._job_warnings: tuple[WaveWarning, ...] = ()  # reported before the first preview update
        self._tier_warnings: tuple[WaveWarning, ...] = ()  # of the current tier (reset at preview -> full)
        self._tier: Literal["preview", "full"] | None = None
        self._dx = 0.0
        self._dy = 0.0
        self._is_preview = False
        self._last_emit = time.monotonic()
        self._outbox: deque[ProgressUpdate] = deque()
        self._draining = False
        self.finished = threading.Event()  # set after the terminal update was delivered

    @property
    def cancelled(self) -> bool:
        return self.token.is_cancelled()

    def _queue(
        self,
        *,
        image: NDArray[np.float64] | None,
        done: bool,
        cancelled: bool = False,
        message: str = "",
        failed: bool = False,
    ) -> bool:
        """Snapshot the state into an update and queue it (lock held). True: the caller must drain."""
        self._outbox.append(
            ProgressUpdate(
                kind=self.kind,
                generation=self.generation,
                progress=self._progress,
                n_done=self._n_done,
                n_total=self._n_total,
                image=image,
                dx_mm=self._dx,
                dy_mm=self._dy,
                is_preview=self._is_preview,
                done=done,
                cancelled=cancelled,
                message=message,
                failed=failed,
                warnings=self._warnings,
                s_mm=self._s_mm,
            )
        )
        self._last_emit = time.monotonic()
        if self._draining:
            return False
        self._draining = True
        return True

    def _drain(self) -> None:
        """Deliver queued updates in order, outside the lock (the single active drainer)."""
        while True:
            with self._lock:
                if not self._outbox:
                    self._draining = False
                    return
                upd = self._outbox.popleft()
            try:
                self._on_progress(upd)
            except Exception:  # a failing sink must not kill the worker
                _log.debug("progress callback raised", exc_info=True)
            if upd.done:
                self.finished.set()

    def _report(
        self,
        progress: float,
        n_done: int,
        n_total: int,
        image: NDArray[np.float64] | None,
        dx_mm: float,
        dy_mm: float,
        is_preview: bool,
        message: str,
        warnings: tuple[WaveWarning, ...] = (),
    ) -> None:
        with self._lock:
            if self._terminal:
                return
            if is_preview:
                self._tier = "preview"
            elif self._tier == "preview":  # the first full-tier update: the preview's warnings no longer apply
                self._tier, self._tier_warnings = "full", ()
            if self._tier is None:
                self._job_warnings = tuple(dict.fromkeys((*self._job_warnings, *warnings)))
            else:
                self._tier_warnings = tuple(dict.fromkeys((*self._tier_warnings, *warnings)))
            self._warnings = tuple(dict.fromkeys((*self._job_warnings, *self._tier_warnings)))
            self._progress = min(1.0, max(self._progress, float(progress)))
            self._n_done, self._n_total = n_done, n_total
            if image is not None:
                self._image, self._dx, self._dy = image, dx_mm, dy_mm
            self._is_preview = is_preview
            drain = self._queue(image=image, done=False, message=message)
        if drain:
            self._drain()

    def _heartbeat(self, now: float) -> bool:
        """Queue a heartbeat if one is due; True if the caller must ``_drain`` (on another thread)."""
        with self._lock:
            if (
                self._terminal
                or not self._running
                or self._draining
                or self._s_pending
                or now - self._last_emit < HEARTBEAT_S
            ):
                return False
            return self._queue(image=None, done=False)

    def _finish(self, *, cancelled: bool, error: str = "") -> bool:
        """Queue the terminal update (once) and deliver it unless another drainer is active."""
        with self._lock:
            if self._terminal:
                return False
            self._terminal = True
            image = self._image
            if error:
                image = None
            elif not cancelled:
                self._progress = 1.0
                if self._n_total:
                    self._n_done = self._n_total
                self._is_preview = False
            drain = self._queue(
                image=image,
                done=True,
                cancelled=cancelled,
                message=ERROR_PREFIX + error if error else "",
                failed=bool(error),
            )
        if drain:
            self._drain()
        return True


class JobContext:
    """What a job function sees."""

    def __init__(self, job: Job, scheduler: Scheduler, fft_threads: int) -> None:
        self._job = job
        self._scheduler = scheduler
        self._scope = ExitStack()  # this thread's fft_threads_scope (entered by the job's thread in _run)
        self._scoped = False
        self.token = job.token
        self.generation = job.generation
        self.kind = job.kind
        self.fft_threads = fft_threads

    def report(
        self,
        progress: float,
        *,
        n_done: int = 0,
        n_total: int = 0,
        image: NDArray[np.float64] | None = None,
        dx_mm: float = 0.0,
        dy_mm: float = 0.0,
        is_preview: bool = False,
        message: str = "",
        warnings: tuple[WaveWarning, ...] = (),
    ) -> None:
        """Send a progress update (progress is clamped monotone). Dropped after cancel. ``warnings`` join
        the job's de-duplicated list (arrival order), which rides on every later update, the heartbeats
        and the terminal update included (contract v1.10 ``ProgressUpdate.warnings``), per tier: warnings
        reported before the first ``is_preview`` update are job-wide; those of the preview tier stop at
        the first full-tier (``is_preview=False``) update after it, which starts the full tier's list."""
        self._job._report(progress, n_done, n_total, image, dx_mm, dy_mm, is_preview, message, warnings)

    def checkpoint(self) -> bool:
        """Sample boundary: background jobs wait here while interactive work is queued or running
        (for at most ``BG_MAX_YIELD_JOBS`` interactive starts), then take the job's current thread share
        (module docstring). Returns True if the job was cancelled (the caller should return)."""
        if self._scheduler._yield_point(self._job):
            return True
        self._rescope(self._scheduler._reshare(self._job))
        return False

    def yield_to_interactive(self) -> bool:
        """The waiting part of :meth:`checkpoint` only (no budget change), callable from any thread: a background
        job waits while interactive work is queued or running (bounded likewise). True if the job was cancelled."""
        return self._scheduler._yield_point(self._job)

    def interactive_busy(self) -> bool:
        """True while interactive work is queued or running (non-blocking; any thread)."""
        return self._scheduler._interactive_busy()

    def set_s_mm(self, s_mm: float | None) -> None:
        """The s this job computes (``ProgressUpdate.s_mm``, v1.13) from now on; ends a ``submit(s_pending=True)``
        hold on heartbeats."""
        with self._job._lock:
            self._job._s_mm = s_mm
            self._job._s_pending = False

    def _rescope(self, share: int) -> None:
        """Run the rest of the job (on its own thread) under ``fft_threads_scope(share)``."""
        if self._scoped and share == self.fft_threads:
            return
        self._scope.close()
        self._scope.enter_context(fft_threads_scope(share))
        self._scoped = True
        self.fft_threads = share


class Scheduler:
    def __init__(self) -> None:
        total = sum(LANE_THREADS.values())
        self._pool = ThreadPoolExecutor(max_workers=total, thread_name_prefix="optray-engine")
        # heartbeat delivery: a running job uses at most one thread, and at most `total` jobs run
        self._hb_pool = ThreadPoolExecutor(max_workers=total, thread_name_prefix="optray-heartbeat-cb")
        self._cond = threading.Condition()
        self._pending: dict[Lane, deque[tuple[Job, Callable[[JobContext], None]]]] = {
            "interactive": deque(),
            "background": deque(),
        }
        self._running: dict[Lane, int] = {"interactive": 0, "background": 0}
        self._interactive_starts = 0
        self._jobs: list[Job] = []  # live (pending or running) jobs
        self._held: dict[Job, int] = {}  # thread share of every running job (R8)
        self._closed = False
        self._hb_stop = threading.Event()
        self._hb = threading.Thread(target=self._heartbeat_loop, name="optray-heartbeat", daemon=True)
        self._hb.start()

    # -- public ---------------------------------------------------------------------------------

    def submit(
        self,
        kind: ProgressKind,
        generation: Generation,
        fn: Callable[[JobContext], None],
        on_progress: ProgressCallback,
        *,
        lane: Lane = "background",
        supersede: bool = True,
        helper: bool = False,
        s_mm: float | None = None,
        s_pending: bool = False,
    ) -> Job:
        """Queue a job. Earlier live jobs of the same kind are cancelled first (``supersede``); a ``helper``
        job runs on 1 thread and leaves the rest of the lane's budget to the other jobs. ``s_mm`` rides on
        every update (v1.13); ``s_pending``: no heartbeat until the job settles it with ``ctx.set_s_mm``."""
        job = Job(kind, lane, generation, on_progress, helper, s_mm, s_pending)
        with self._cond:
            if self._closed:
                raise RuntimeError("scheduler is shut down")
            stale = [j for j in self._jobs if j.kind == kind] if supersede else []
            self._jobs.append(job)
            self._pending[lane].append((job, fn))
        for j in stale:
            self._cancel_job(j)
        self._pump()
        return job

    def cancel(self, generation: Generation | None = None, kind: ProgressKind | None = None) -> int:
        """Cancel live jobs with this generation and/or kind; no arguments cancels all."""
        with self._cond:
            hit = [
                j
                for j in self._jobs
                if (generation is None or j.generation == generation) and (kind is None or j.kind == kind)
            ]
        for j in hit:
            self._cancel_job(j)
        return len(hit)

    def supersede(self, generation: Generation) -> int:
        """Cancel every live job with a generation older than ``generation``."""
        with self._cond:
            hit = [j for j in self._jobs if j.generation < generation]
        for j in hit:
            self._cancel_job(j)
        return len(hit)

    def shutdown(self, wait: bool = True, timeout: float = SHUTDOWN_TIMEOUT_S) -> None:
        """Cancel everything, then (``wait``) wait up to ``timeout`` s for running jobs to return;
        jobs still running are abandoned with a warning. Stops the heartbeat and the pools. Idempotent."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
        self.cancel()
        self._hb_stop.set()
        idle = False
        if wait:
            with self._cond:
                idle = self._cond.wait_for(lambda: not any(self._running.values()), timeout=timeout)
                stuck = [j for j in self._jobs if j._running]
            if not idle:
                _log.warning(
                    "scheduler shutdown: abandoning %d job(s) that ignored cancel for %.2f s: %s",
                    len(stuck),
                    timeout,
                    ", ".join(f"{j.kind} (generation {j.generation})" for j in stuck),
                )
        self._pool.shutdown(wait=idle, cancel_futures=True)
        self._hb_pool.shutdown(wait=False)  # queued deliveries still run (a terminal may be among them)
        if wait:
            self._hb.join()

    # -- internals ------------------------------------------------------------------------------

    def _cancel_job(self, job: Job) -> None:
        job.token.set()
        with self._cond:
            for entry in list(self._pending[job.lane]):
                if entry[0] is job:
                    self._pending[job.lane].remove(entry)
                    self._jobs.remove(job)
                    break
            self._cond.notify_all()
        job._finish(cancelled=True)

    def _pump(self) -> None:
        with self._cond:
            if self._closed:
                return
            for lane, cap in LANE_THREADS.items():
                while self._pending[lane] and self._running[lane] < cap:
                    job, fn = self._pending[lane].popleft()
                    self._running[lane] += 1
                    job._running = True
                    if lane == "interactive":
                        self._interactive_starts += 1
                        self._cond.notify_all()
                    self._pool.submit(self._run, job, fn)

    def _share_locked(self, job: Job) -> int:
        """The job's thread share now (module docstring), recorded in ``_held``."""
        running = [j for j in self._jobs if j.lane == job.lane and j._running]
        if job.helper:
            share = 1
        else:
            peers = [j for j in running if not j.helper]
            others = sum(self._held.get(j, 1 if j.helper else 0) for j in running if j is not job)
            fair = job_fft_threads(job.lane, len(peers))
            share = max(1, min(fair, LANE_THREAD_BUDGET[job.lane] - others))
        self._held[job] = share
        return share

    def _reshare(self, job: Job) -> int:
        with self._cond:
            return self._share_locked(job)

    def _run(self, job: Job, fn: Callable[[JobContext], None]) -> None:
        try:
            if not job.cancelled:
                with job._lock:  # the heartbeat interval counts from the start, not from the submit
                    job._last_emit = time.monotonic()
                ctx = JobContext(job, self, self._reshare(job))
                ctx._rescope(ctx.fft_threads)
                try:
                    fn(ctx)
                finally:
                    ctx._scope.close()
        except BaseException as exc:  # report, never crash the pool thread
            error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            job._finish(cancelled=job.cancelled, error=error)
            if not isinstance(exc, Exception):
                raise
        else:
            job._finish(cancelled=job.cancelled)
        finally:
            with self._cond:
                self._running[job.lane] -= 1
                job._running = False
                self._held.pop(job, None)
                if job in self._jobs:
                    self._jobs.remove(job)
                self._cond.notify_all()
            self._pump()

    def _interactive_busy(self) -> bool:
        with self._cond:
            return bool(self._running["interactive"] or self._pending["interactive"])

    def _yield_point(self, job: Job) -> bool:
        if job.lane == "interactive":
            return job.cancelled
        with self._cond:
            start = self._interactive_starts
            self._cond.wait_for(
                lambda: (
                    job.cancelled
                    or self._closed
                    or not (self._running["interactive"] or self._pending["interactive"])
                    or self._interactive_starts - start >= BG_MAX_YIELD_JOBS
                )
            )
        return job.cancelled

    def _heartbeat_loop(self) -> None:
        while not self._hb_stop.wait(HEARTBEAT_S / 2):
            now = time.monotonic()
            with self._cond:
                live = [j for j in self._jobs if j._running]
            for j in live:
                if j._heartbeat(now):
                    try:
                        self._hb_pool.submit(j._drain)
                    except RuntimeError:  # pool shut down between the check and submit: drain here instead
                        j._drain()
