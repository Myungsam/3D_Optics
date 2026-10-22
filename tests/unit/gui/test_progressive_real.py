"""progressive_real: fake accumulator iterators through the real scheduler (condition waits only)."""

from __future__ import annotations

import threading
import types

import numpy as np
import pytest

from optray.contracts.engine_api import ProgressUpdate
from optray.contracts.source_imaging_types import ProgressiveAccumulator
from optray.engine.scheduler import ERROR_PREFIX, Scheduler
from optray.gui.adapters.progressive_real import PREVIEW_SHARE, progressive_job
from optray.imaging.accumulate import IntensityAccumulator

_WAIT = 10.0


class Sink:
    def __init__(self) -> None:
        self.updates: list[ProgressUpdate] = []
        self.done = threading.Event()

    def __call__(self, upd: ProgressUpdate) -> None:
        self.updates.append(upd)
        if upd.done:
            self.done.set()


@pytest.fixture
def sched():
    s = Scheduler()
    yield s
    s.shutdown()


def tiers(preview_n: int, full_n: int, shape=(4, 4)):
    """Preview tier then full tier, one accumulator object per tier, yielded after every add."""
    for n, is_preview in ((preview_n, True), (full_n, False)):
        acc = IntensityAccumulator(n, 0.5, 0.25, is_preview=is_preview)
        for k in range(n):
            acc.add(np.full(shape, float(k + 1)))
            yield acc


def assert_single_terminal(ups: list[ProgressUpdate]) -> ProgressUpdate:
    """Exactly one done update, last; earlier ones (heartbeats or progress) are not done."""
    assert ups and ups[-1].done
    assert sum(u.done for u in ups) == 1
    return ups[-1]


def run(sched, make_iter, kind="led"):
    sink = Sink()
    sched.submit(kind, 1, progressive_job(make_iter), sink)
    assert sink.done.wait(_WAIT)
    return sink.updates


def test_preview_first_progress_monotonic_one_terminal(sched):
    ups = run(sched, lambda tok: tiers(2, 4))
    real = [u for u in ups if u.image is not None and not u.done]
    assert real[0].is_preview and real[-1].is_preview is False
    assert [u.is_preview for u in real] == [True, True, False, False, False, False]
    prog = [u.progress for u in ups]
    assert prog == sorted(prog)
    assert real[1].progress == pytest.approx(PREVIEW_SHARE)
    assert real[2].progress > PREVIEW_SHARE
    terminals = [u for u in ups if u.done]
    assert len(terminals) == 1 and ups[-1] is terminals[0]
    assert terminals[0].progress == 1.0 and not terminals[0].cancelled and not terminals[0].failed
    assert (real[0].dx_mm, real[0].dy_mm) == (0.5, 0.25)
    assert terminals[0].image is not None and terminals[0].is_preview is False


def test_kind_and_generation_tagged(sched):
    ups = run(sched, lambda tok: tiers(1, 1), kind="mask")
    assert {(u.kind, u.generation) for u in ups} == {("mask", 1)}


def test_cancel_stops_within_a_batch_and_one_cancelled_terminal(sched):
    started = threading.Event()
    produced = []
    gate = threading.Event()

    def endless(tok):
        acc = IntensityAccumulator(10_000)
        while True:
            acc.add(np.ones((2, 2)))
            produced.append(acc.n_done)
            started.set()
            if not gate.wait(0.001) and tok.is_cancelled():
                return
            yield acc

    sink = Sink()
    job = sched.submit("mask", 1, progressive_job(endless), sink)
    assert started.wait(_WAIT)
    sched.cancel(kind="mask")
    assert sink.done.wait(_WAIT) and job.finished.wait(_WAIT)
    n_at_cancel = len(produced)
    gate.set()
    ups = sink.updates
    assert ups[-1].done and ups[-1].cancelled and sum(u.done for u in ups) == 1
    assert len(produced) <= n_at_cancel + 2  # at most the in-flight batch after cancel


def test_iterator_error_gives_failed_terminal(sched):
    def bad(tok):
        acc = IntensityAccumulator(3, is_preview=True)
        acc.add(np.ones((2, 2)))
        yield acc
        raise RuntimeError("boom")

    ups = run(sched, bad)
    last = ups[-1]
    assert last.done and last.failed and not last.cancelled and last.image is None
    assert last.message == ERROR_PREFIX + "RuntimeError: boom"
    assert sum(u.done for u in ups) == 1


def test_empty_iterator_is_done(sched):
    ups = run(sched, lambda tok: iter(()))
    last = assert_single_terminal(ups)
    assert not last.failed and not last.cancelled and last.progress == 1.0


def test_token_is_passed_to_the_factory(sched):
    seen = []

    def make(tok):
        seen.append(tok)
        return iter(())

    run(sched, make)
    assert seen and callable(seen[0].is_cancelled)


def test_protocol_only_accumulator(sched):
    class Plain:
        n_done = 0
        n_total = 2
        is_preview = False

        def add(self, intensity, weight=1.0):
            self.n_done += 1

        def image(self):
            return np.ones((2, 2))

        @property
        def progress(self):
            return self.n_done / self.n_total

    assert isinstance(Plain(), ProgressiveAccumulator)

    def make(tok):
        acc = Plain()
        for _ in range(2):
            acc.add(None)
            yield acc

    ups = run(sched, make)
    imgs = [u for u in ups if u.image is not None and not u.done]
    assert [u.n_done for u in imgs] == [1, 2] and ups[-1].done


def test_slow_first_batch_heartbeats_precede_single_terminal(sched):
    """Force the slow path: the first next() blocks until the scheduler has sent a heartbeat."""
    cond = threading.Condition()
    beats: list[ProgressUpdate] = []

    class BeatSink(Sink):
        def __call__(self, upd: ProgressUpdate) -> None:
            super().__call__(upd)
            with cond:
                beats.append(upd)
                cond.notify_all()

    def slow(tok):
        with cond:
            assert cond.wait_for(lambda: any(not u.done for u in beats), timeout=_WAIT)
        return iter(())

    sink = BeatSink()
    sched.submit("led", 1, progressive_job(slow), sink)
    assert sink.done.wait(_WAIT)
    ups = sink.updates
    assert len(ups) >= 2
    last = assert_single_terminal(ups)
    assert not last.failed and not last.cancelled and last.progress == 1.0
    assert all(u.image is None for u in ups[:-1])


class _Scripted:
    """Accumulator whose reported progress, preview flag and n_done are scripted."""

    n_total = 10

    def __init__(self, progress: float, is_preview: bool, n_done: int) -> None:
        self._p, self.is_preview, self.n_done = progress, is_preview, n_done

    @property
    def progress(self) -> float:
        return self._p

    def add(self, intensity, weight=1.0) -> None: ...

    def image(self):
        return np.ones((2, 2))


def _scripted_run(sched, script):
    def make(tok):
        for p, prev in script:
            yield _Scripted(p, prev, 1)

    ups = run(sched, make)
    return [u for u in ups if u.image is not None and not u.done]


def test_progress_never_decreases_when_the_accumulator_regresses():
    """Calls the job fn with a recording ctx: the scheduler clamps too, so only this sees the job's own values."""

    class Ctx:
        token = types.SimpleNamespace(is_cancelled=lambda: False)
        kind, generation = "led", 1

        def __init__(self) -> None:
            self.progress: list[float] = []

        def checkpoint(self) -> bool:
            return False

        def report(self, progress, **kw) -> None:
            self.progress.append(progress)

    ctx = Ctx()
    script = [0.2, 0.6, 0.4, 0.5, 0.9]
    progressive_job(lambda tok: (_Scripted(p, False, 1) for p in script))(ctx)
    assert len(ctx.progress) == len(script)
    assert ctx.progress == sorted(ctx.progress)
    assert ctx.progress[2] == ctx.progress[1]  # the regression is clamped, not passed on


def test_preview_tier_stays_below_share_and_full_tier_above(sched):
    real = _scripted_run(sched, [(0.5, True), (1.0, True), (0.0, False), (0.3, False), (1.0, False)])
    prev = [u.progress for u in real if u.is_preview]
    full = [u.progress for u in real if not u.is_preview]
    assert prev and full
    assert max(prev) <= PREVIEW_SHARE
    assert min(full) >= PREVIEW_SHARE


def test_accumulator_warnings_reach_updates_and_terminal(sched):
    w1, w2 = ("nyquist", "ratio 2"), ("proxy", "glass")

    def make(tok):
        acc = IntensityAccumulator(2, is_preview=True)
        acc.warnings = [w1, w1]
        acc.add(np.ones((2, 2)))
        yield acc
        acc.warnings = [w1, w2, w1]
        acc.add(np.ones((2, 2)))
        yield acc

    ups = run(sched, make, kind="mask")
    real = [u for u in ups if u.image is not None and not u.done]
    assert real[0].warnings == (w1,)
    assert real[1].warnings == (w1, w2)
    assert assert_single_terminal(ups).warnings == (w1, w2)
