"""Job scheduler for the engine session (plan §2(c) thread policy). No Qt.

One ``ThreadPoolExecutor`` serves two lanes: ``interactive`` (1 thread, ``scipy.fft`` workers = 6)
for z queries and cache rebuilds and ``background`` (2 threads, workers = 1) for LED and mask
accumulation. Background jobs yield at ``JobContext.checkpoint()`` while an interactive job runs.

A job is ``fn(ctx)``. It reports progress through ``ctx.report`` and polls ``ctx.token`` (and calls
``ctx.checkpoint()``) at sample boundaries. The scheduler adds:

- generation tags: every ``ProgressUpdate`` carries the job's generation;
- heartbeats: while a job runs, an image-less update repeats the last progress every
  ``HEARTBEAT_S`` unless a real update was just sent;
- one terminal update: ``done`` (progress 1) when ``fn`` returns, or ``done`` + ``cancelled`` the
  moment the job is cancelled. Cancelling emits at once (well inside ``CANCEL_DEADLINE_S``) and
  every later update of that job is dropped, so nothing arrives after the terminal update;
- supersession: ``submit`` cancels earlier jobs of the same kind; ``cancel`` selects by generation
  and/or kind (no arguments cancels everything).

Callbacks run on worker or heartbeat threads (or the cancelling thread) and must not block.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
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

Lane = Literal["interactive", "background"]

LANE_THREADS: dict[Lane, int] = {"interactive": 1, "background": 2}
LANE_FFT_WORKERS: dict[Lane, int] = {"interactive": 6, "background": 1}

__all__ = ["CANCEL_DEADLINE_S", "HEARTBEAT_S", "Job", "JobContext", "Lane", "Scheduler"]


class _Token:
    def __init__(self) -> None:
        self._event = threading.Event()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def set(self) -> None:
        self._event.set()


class Job:
    """Handle returned by ``Scheduler.submit``."""

    def __init__(self, kind: ProgressKind, lane: Lane, generation: Generation, on_progress: ProgressCallback) -> None:
        self.kind = kind
        self.lane = lane
        self.generation = generation
        self.token = _Token()
        self._on_progress = on_progress
        self._lock = threading.Lock()  # serialises emission and the terminal flag
        self._terminal = False
        self._running = False
        self._progress = 0.0
        self._n_done = 0
        self._n_total = 0
        self._image: NDArray[np.float64] | None = None
        self._dx = 0.0
        self._dy = 0.0
        self._is_preview = False
        self._last_emit = time.monotonic()
        self.finished = threading.Event()  # set after the terminal update was emitted

    @property
    def cancelled(self) -> bool:
        return self.token.is_cancelled()

    def _emit(
        self, *, image: NDArray[np.float64] | None, done: bool, cancelled: bool = False, message: str = ""
    ) -> None:
        upd = ProgressUpdate(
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
        )
        self._last_emit = time.monotonic()
        with contextlib.suppress(Exception):  # a failing sink must not kill the worker
            self._on_progress(upd)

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
    ) -> None:
        with self._lock:
            if self._terminal:
                return
            self._progress = min(1.0, max(self._progress, float(progress)))
            self._n_done, self._n_total = n_done, n_total
            if image is not None:
                self._image, self._dx, self._dy = image, dx_mm, dy_mm
            self._is_preview = is_preview
            self._emit(image=image, done=False, message=message)

    def _heartbeat(self, now: float) -> None:
        with self._lock:
            if self._terminal or not self._running or now - self._last_emit < HEARTBEAT_S:
                return
            self._emit(image=None, done=False)

    def _finish(self, *, cancelled: bool, message: str = "") -> bool:
        with self._lock:
            if self._terminal:
                return False
            self._terminal = True
            if not cancelled:
                self._progress = 1.0
                if self._n_total:
                    self._n_done = self._n_total
                self._is_preview = False
            self._emit(image=self._image, done=True, cancelled=cancelled, message=message)
        self.finished.set()
        return True


class JobContext:
    """What a job function sees."""

    def __init__(self, job: Job, scheduler: Scheduler) -> None:
        self._job = job
        self._scheduler = scheduler
        self.token = job.token
        self.generation = job.generation
        self.kind = job.kind
        self.fft_workers = LANE_FFT_WORKERS[job.lane]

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
    ) -> None:
        """Send a progress update (progress is clamped monotone). Dropped after cancel."""
        self._job._report(progress, n_done, n_total, image, dx_mm, dy_mm, is_preview, message)

    def checkpoint(self) -> bool:
        """Sample boundary: background jobs wait here while an interactive job runs.
        Returns True if the job was cancelled (the caller should return)."""
        return self._scheduler._yield_point(self._job)


class Scheduler:
    def __init__(self) -> None:
        total = sum(LANE_THREADS.values())
        self._pool = ThreadPoolExecutor(max_workers=total, thread_name_prefix="optray-engine")
        self._cond = threading.Condition()
        self._pending: dict[Lane, deque[tuple[Job, Callable[[JobContext], None]]]] = {
            "interactive": deque(),
            "background": deque(),
        }
        self._running: dict[Lane, int] = {"interactive": 0, "background": 0}
        self._jobs: list[Job] = []  # live (pending or running) jobs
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
    ) -> Job:
        """Queue a job. Earlier live jobs of the same kind are cancelled first."""
        job = Job(kind, lane, generation, on_progress)
        with self._cond:
            if self._closed:
                raise RuntimeError("scheduler is shut down")
            stale = [j for j in self._jobs if j.kind == kind]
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

    def shutdown(self, wait: bool = True) -> None:
        """Cancel everything, stop the heartbeat and the pool. Idempotent."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
        self.cancel()
        self._hb_stop.set()
        self._pool.shutdown(wait=wait, cancel_futures=True)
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
                    self._pool.submit(self._run, job, fn)

    def _run(self, job: Job, fn: Callable[[JobContext], None]) -> None:
        try:
            if not job.cancelled:
                fn(JobContext(job, self))
        except Exception as exc:  # report, never crash the pool thread
            job._finish(cancelled=job.cancelled, message=f"{type(exc).__name__}: {exc}")
        else:
            job._finish(cancelled=job.cancelled)
        finally:
            with self._cond:
                self._running[job.lane] -= 1
                job._running = False
                if job in self._jobs:
                    self._jobs.remove(job)
                self._cond.notify_all()
            self._pump()

    def _yield_point(self, job: Job) -> bool:
        if job.lane == "interactive":
            return job.cancelled
        with self._cond:
            self._cond.wait_for(lambda: job.cancelled or self._running["interactive"] == 0 or self._closed)
        return job.cancelled

    def _heartbeat_loop(self) -> None:
        while not self._hb_stop.wait(HEARTBEAT_S / 2):
            now = time.monotonic()
            with self._cond:
                live = [j for j in self._jobs if j._running]
            for j in live:
                j._heartbeat(now)
