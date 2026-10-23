"""AC-19: progressive LED section and Abbe mask imaging stay responsive (plan l.805).

Runs headless through ``SessionProtocol`` callbacks (callbacks arrive on worker threads, so no Qt
event loop is needed). Constants come from ``tests/data/ac_constants.toml`` table ``[ac19]``.

Cost control: one job per kind runs to completion in a module-scoped fixture and one cancelled job per
kind in another; the tests assert on the recorded events. Wall-clock assertions (first preview,
heartbeat gap, completion, per-point cost, cancel latency) carry ``perf`` and run only in the exclusive
``--perf`` lane; the rest are load-independent.
"""

from __future__ import annotations

import importlib
import threading
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS, Generation, ProgressUpdate
from optray.contracts.source_imaging_types import LedSource, Mask, Spectrum
from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface

_C = tomllib.loads((Path(__file__).resolve().parents[1] / "data" / "ac_constants.toml").read_text("utf-8"))["ac19"]

_F_MM = 100.0
_LED_DISTANCE_MM = 200.0  # object at 2f -> image at s = +200 mm (m = -1)
_OUT_S_MM = 200.0

# Recording waits are generous so a loaded machine still yields a recording; the real time limits are
# asserted from the recorded timestamps in the perf tests.
_RECORD_TIMEOUT_FACTOR = 4.0
_FIRST_IMAGE_WAIT_S = 30.0  # hang guard only (loaded machines, -n 2/3)
_KINDS = ["led", "mask"]

pytestmark = [pytest.mark.ac("AC-19")]
_perf = pytest.mark.perf


def _resolve(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _led() -> LedSource:
    # [ac19] led_emitter_mm, led_pattern, led_center_nm, led_fwhm_nm
    return LedSource(
        emitter_mm=tuple(_C["led_emitter_mm"]),
        spectrum=Spectrum(center_um=_C["led_center_nm"] * 1e-3, fwhm_um=_C["led_fwhm_nm"] * 1e-3),
        pattern=_C["led_pattern"],
        pattern_param=1.0,  # Lambertian m = 1
        distance_mm=_LED_DISTANCE_MM,
    )


def _mask() -> Mask:
    # [ac19] n: 512 x 512 amplitude mask, a bright disc plus an off-centre bar (asymmetric)
    n = _C["n"]
    dx = 2.0 / n
    ax = (np.arange(n) - n / 2) * dx
    xx, yy = np.meshgrid(ax, ax)
    t = ((xx**2 + yy**2) < 0.6**2).astype(np.float64)
    t[(np.abs(yy - 0.3) < 0.05) & (xx > 0.0)] = 0.0
    return Mask(t=t, dx_mm=dx, dy_mm=dx, name="ac19-mask")


def _new_session():
    session = _resolve("session")()
    lens = build_system(
        [
            make_surface(0, thickness=_LED_DISTANCE_MM),
            paraxial_surface(1, _F_MM, _OUT_S_MM, aperture_radius_mm=5.0, is_stop=True),
            make_surface(2),
        ],
        wavelengths_um=(_C["led_center_nm"] * 1e-3,),
    )
    session.set_system(lens)
    session.set_source(_led())
    return session


class _Recorder:
    """Thread-safe progress sink: (perf_counter, update) pairs plus a done event."""

    def __init__(self) -> None:
        self.events: list[tuple[float, ProgressUpdate]] = []
        self.finished = threading.Event()
        self.first_image = threading.Event()
        self._lock = threading.Lock()

    def __call__(self, upd: ProgressUpdate) -> None:
        now = time.perf_counter()
        with self._lock:
            self.events.append((now, upd))
        if upd.image is not None:
            self.first_image.set()
        if upd.done:
            self.finished.set()

    def snapshot(self) -> list[tuple[float, ProgressUpdate]]:
        with self._lock:
            return list(self.events)


@dataclass
class _Job:
    t0: float
    gen: Generation
    events: list[tuple[float, ProgressUpdate]]


@dataclass
class _CancelJob:
    t_cancel: float
    gen: Generation
    settled: list[tuple[float, ProgressUpdate]]  # snapshot taken after a quiet period


def _start(session, which: str, rec: _Recorder) -> tuple[float, Generation]:
    """Start a job; returns (t0, the generation that ``start_*`` returned)."""
    t0 = time.perf_counter()
    if which == "led":
        gen = session.start_led_section(_OUT_S_MM, rec)
    else:
        gen = session.start_mask_imaging(_mask(), _OUT_S_MM, rec, n_points=_C["abbe_points"])
    return t0, gen


@pytest.fixture
def session():
    s = _new_session()
    yield s
    s.close()


@pytest.fixture(scope="module")
def jobs() -> dict[str, _Job]:
    """One recorded run to completion per kind (the 500-point Abbe job is expensive)."""
    out: dict[str, _Job] = {}
    for which in _KINDS:
        session = _new_session()
        try:
            rec = _Recorder()
            t0, gen = _start(session, which, rec)
            if not rec.finished.wait(timeout=_RECORD_TIMEOUT_FACTOR * _C["max_complete_s"]):
                session.cancel()
                pytest.fail(f"{which}: job did not finish within {_RECORD_TIMEOUT_FACTOR:g} x max_complete_s")
            out[which] = _Job(t0=t0, gen=gen, events=rec.snapshot())
        finally:
            session.close()
    return out


@pytest.fixture(scope="module")
def cancel_jobs() -> dict[str, _CancelJob]:
    """One cancelled run per kind: cancel(gen) right after the first image-bearing update."""
    out: dict[str, _CancelJob] = {}
    for which in _KINDS:
        session = _new_session()
        try:
            rec = _Recorder()
            _, gen = _start(session, which, rec)
            if not rec.first_image.wait(timeout=_FIRST_IMAGE_WAIT_S):
                session.cancel()
                pytest.fail(f"{which}: no image-bearing update before cancel")
            t_cancel = time.perf_counter()
            session.cancel(gen)  # the generation start_* returned, not the pre-start one
            if not rec.finished.wait(timeout=_RECORD_TIMEOUT_FACTOR * _C["max_cancel_s"]):
                session.cancel()
                pytest.fail(f"{which}: cancel(gen) produced no done update")
            session.close()  # joins the worker (scheduler shutdown waits for running jobs): nothing can arrive later
            out[which] = _CancelJob(t_cancel=t_cancel, gen=gen, settled=rec.snapshot())
        finally:
            session.close()
    return out


def _first_image_index(events: list[tuple[float, ProgressUpdate]]) -> int:
    return next(i for i, (_, u) in enumerate(events) if u.image is not None)


@_perf
@pytest.mark.parametrize("which", _KINDS)
def test_first_preview_arrives_within_limit(jobs, which):
    job = jobs[which]
    first_t = job.events[_first_image_index(job.events)][0]
    assert first_t - job.t0 <= _C["max_first_preview_s"]  # [ac19] max_first_preview_s


@pytest.mark.parametrize("which", _KINDS)
def test_first_preview_is_flagged_preview_on_preview_grid(jobs, which):
    events = jobs[which].events
    upd = events[_first_image_index(events)][1]
    assert upd.is_preview
    assert max(upd.image.shape) <= _C["preview_n"]  # [ac19] preview_n = 256
    assert upd.kind == which


@pytest.mark.parametrize("which", _KINDS)
def test_updates_carry_the_generation_returned_by_start(jobs, which):
    job = jobs[which]
    assert {u.generation for _, u in job.events} == {job.gen}


@_perf
@pytest.mark.parametrize("which", _KINDS)
def test_heartbeat_gap_stays_within_limit_while_accumulating(jobs, which):
    # plan l.805: the first preview may take up to max_first_preview_s; only the gaps from the first
    # image-bearing update on are limited.
    events = jobs[which].events
    times = [t for t, _ in events[_first_image_index(events) :]]
    gaps_ms = [(b - a) * 1e3 for a, b in zip(times, times[1:], strict=False)]
    assert max(gaps_ms) <= _C["max_heartbeat_gap_ms"]  # [ac19] max_heartbeat_gap_ms


@_perf
@pytest.mark.parametrize("which", _KINDS)
def test_updates_arrive_at_heartbeat_rate_not_only_at_the_end(jobs, which):
    events = jobs[which].events
    first = _first_image_index(events)
    duration_ms = (events[-1][0] - events[first][0]) * 1e3
    # at least one update per max_heartbeat_gap_ms over the accumulation; heartbeat_ms is the nominal period
    assert len(events) - first - 1 >= int(duration_ms // _C["max_heartbeat_gap_ms"])
    assert _C["heartbeat_ms"] < _C["max_heartbeat_gap_ms"]


@pytest.mark.parametrize("which", _KINDS)
def test_progress_is_monotonic_and_ends_at_one(jobs, which):
    progress = [u.progress for _, u in jobs[which].events]
    assert all(b >= a for a, b in zip(progress, progress[1:], strict=False))
    assert all(0.0 <= p <= 1.0 for p in progress)
    assert progress[-1] == pytest.approx(1.0)


@pytest.mark.parametrize("which", _KINDS)
def test_final_update_is_done_non_preview_and_not_cancelled(jobs, which):
    last = jobs[which].events[-1][1]
    assert last.done and not last.cancelled
    assert not last.is_preview
    assert last.n_done == last.n_total


@_perf
@pytest.mark.parametrize("which", _KINDS)
def test_completes_within_limit(jobs, which):
    job = jobs[which]
    assert job.events[-1][0] - job.t0 <= _C["max_complete_s"]  # [ac19] max_complete_s


def test_mask_imaging_processes_all_abbe_points(jobs):
    last = jobs["mask"].events[-1][1]
    assert last.n_total == _C["abbe_points"]  # [ac19] abbe_points = 500
    assert last.n_done == _C["abbe_points"]


def test_final_mask_image_is_finite_nonnegative_and_nonzero(jobs):
    img = next(u.image for _, u in reversed(jobs["mask"].events) if u.image is not None)
    assert np.all(np.isfinite(img))
    assert img.min() >= -1e-12
    assert img.max() > 0.0


@_perf
def test_cost_per_abbe_point_within_limit(jobs):
    job = jobs["mask"]
    per_point_ms = (job.events[-1][0] - job.t0) * 1e3 / _C["abbe_points"]
    assert per_point_ms <= _C["max_abbe_point_ms"]  # [ac19] max_abbe_point_ms


@pytest.mark.parametrize("which", _KINDS)
def test_cancel_by_returned_generation_ends_with_cancelled_done_update(cancel_jobs, which):
    job = cancel_jobs[which]
    done = next(u for _, u in job.settled if u.done)
    assert done.cancelled
    assert done.generation == job.gen


@_perf
@pytest.mark.parametrize("which", _KINDS)
def test_cancel_takes_effect_within_limit(cancel_jobs, which):
    job = cancel_jobs[which]
    final_t = next(t for t, u in job.settled if u.done)
    assert final_t - job.t_cancel <= _C["max_cancel_s"]  # [ac19] max_cancel_s


@pytest.mark.parametrize("which", _KINDS)
def test_no_updates_after_cancelled_update(cancel_jobs, which):
    events = cancel_jobs[which].settled
    done_idx = next(i for i, (_, u) in enumerate(events) if u.done)
    assert done_idx == len(events) - 1


def _restart_mask_job(session):
    """Start a mask job, wait for its first image, start a second one; returns the recorders and times."""
    first, second = _Recorder(), _Recorder()
    _, gen1 = _start(session, "mask", first)
    assert first.first_image.wait(timeout=_FIRST_IMAGE_WAIT_S)
    t_restart = time.perf_counter()
    _, gen2 = _start(session, "mask", second)
    # start_* never bumps the generation (only the setters do), so both jobs share it; the first job
    # must be ended by the restart itself, not by a generation change.
    assert gen2 == gen1
    return first, second, gen2, t_restart


def test_new_mask_job_cancels_previous_mask_job_and_leaves_the_new_one_running(session):
    first, second, gen, _ = _restart_mask_job(session)
    assert first.finished.wait(timeout=_RECORD_TIMEOUT_FACTOR * _C["max_cancel_s"])
    assert next(u for _, u in first.snapshot() if u.done).cancelled
    # the new job survives its own start: no cancelled update, no generation mix-up
    assert not any(u.cancelled for _, u in second.snapshot())
    assert all(u.generation == gen for _, u in second.snapshot())
    session.cancel(gen)
    assert second.finished.wait(timeout=_RECORD_TIMEOUT_FACTOR * _C["max_cancel_s"])
    assert next(u for _, u in second.snapshot() if u.done).cancelled


@_perf
def test_restart_cancels_previous_mask_job_within_limit(session):
    first, _, _, t_restart = _restart_mask_job(session)
    assert first.finished.wait(timeout=_RECORD_TIMEOUT_FACTOR * _C["max_cancel_s"])
    done_t = next(t for t, u in first.snapshot() if u.done)
    assert done_t - t_restart <= _C["max_cancel_s"]  # [ac19] max_cancel_s
