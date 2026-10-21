"""AC-19: progressive LED section and Abbe mask imaging stay responsive (plan l.805).

Runs headless through ``SessionProtocol`` callbacks (callbacks arrive on worker threads, so no Qt
event loop is needed). Constants come from ``tests/data/ac_constants.toml`` table ``[ac19]``.
"""

from __future__ import annotations

import importlib
import threading
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS, ProgressUpdate
from optray.contracts.source_imaging_types import LedSource, Mask, Spectrum
from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface

_C = tomllib.loads((Path(__file__).resolve().parents[1] / "data" / "ac_constants.toml").read_text("utf-8"))["ac19"]

_F_MM = 100.0
_LED_DISTANCE_MM = 200.0  # object at 2f -> image at s = +200 mm (m = -1)
_OUT_S_MM = 200.0

pytestmark = [pytest.mark.ac("AC-19"), pytest.mark.wip]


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


@pytest.fixture
def session():
    s = _new_session()
    yield s
    s.close()


def _start(session, which: str, rec: _Recorder) -> float:
    t0 = time.perf_counter()
    if which == "led":
        session.start_led_section(_OUT_S_MM, rec)
    else:
        session.start_mask_imaging(_mask(), _OUT_S_MM, rec, n_points=_C["abbe_points"])
    return t0


def _gaps_ms(t0: float, events: list[tuple[float, ProgressUpdate]]) -> list[float]:
    times = [t0] + [t for t, _ in events]
    return [(b - a) * 1e3 for a, b in zip(times, times[1:], strict=False)]


@pytest.mark.parametrize("which", ["led", "mask"])
def test_first_preview_arrives_within_limit(session, which):
    rec = _Recorder()
    t0 = _start(session, which, rec)
    assert rec.first_image.wait(timeout=5.0), "no image-bearing update arrived"
    first = next((t, u) for t, u in rec.snapshot() if u.image is not None)
    assert first[0] - t0 <= _C["max_first_preview_s"]  # [ac19] max_first_preview_s
    session.cancel()


@pytest.mark.parametrize("which", ["led", "mask"])
def test_first_preview_is_flagged_preview_on_preview_grid(session, which):
    rec = _Recorder()
    _start(session, which, rec)
    assert rec.first_image.wait(timeout=5.0)
    upd = next(u for _, u in rec.snapshot() if u.image is not None)
    assert upd.is_preview
    assert max(upd.image.shape) <= _C["preview_n"]  # [ac19] preview_n = 256
    assert upd.kind == which
    session.cancel()


@pytest.mark.parametrize("which", ["led", "mask"])
def test_heartbeat_gap_stays_within_limit_while_accumulating(session, which):
    rec = _Recorder()
    t0 = _start(session, which, rec)
    assert rec.finished.wait(timeout=_C["max_complete_s"])
    gaps = _gaps_ms(t0, rec.snapshot())
    assert max(gaps) <= _C["max_heartbeat_gap_ms"]  # [ac19] max_heartbeat_gap_ms


@pytest.mark.parametrize("which", ["led", "mask"])
def test_updates_arrive_at_heartbeat_rate_not_only_at_the_end(session, which):
    rec = _Recorder()
    t0 = _start(session, which, rec)
    assert rec.finished.wait(timeout=_C["max_complete_s"])
    events = rec.snapshot()
    duration_ms = (events[-1][0] - t0) * 1e3
    # at least one update per max_heartbeat_gap_ms over the run; heartbeat_ms is the nominal period
    assert len(events) >= int(duration_ms // _C["max_heartbeat_gap_ms"])
    assert _C["heartbeat_ms"] < _C["max_heartbeat_gap_ms"]


@pytest.mark.parametrize("which", ["led", "mask"])
def test_progress_is_monotonic_and_ends_at_one(session, which):
    rec = _Recorder()
    _start(session, which, rec)
    assert rec.finished.wait(timeout=_C["max_complete_s"])
    progress = [u.progress for _, u in rec.snapshot()]
    assert all(b >= a for a, b in zip(progress, progress[1:], strict=False))
    assert all(0.0 <= p <= 1.0 for p in progress)
    assert progress[-1] == pytest.approx(1.0)


@pytest.mark.parametrize("which", ["led", "mask"])
def test_completes_within_limit_with_final_non_preview_image(session, which):
    rec = _Recorder()
    t0 = _start(session, which, rec)
    assert rec.finished.wait(timeout=_C["max_complete_s"]), "timeout counts as failure"  # [ac19] max_complete_s
    events = rec.snapshot()
    assert events[-1][0] - t0 <= _C["max_complete_s"]
    last = events[-1][1]
    assert last.done and not last.cancelled
    assert not last.is_preview
    assert last.n_done == last.n_total


def test_mask_imaging_processes_all_abbe_points(session):
    rec = _Recorder()
    _start(session, "mask", rec)
    assert rec.finished.wait(timeout=_C["max_complete_s"])
    last = rec.snapshot()[-1][1]
    assert last.n_total == _C["abbe_points"]  # [ac19] abbe_points = 500
    assert last.n_done == _C["abbe_points"]


def test_final_mask_image_is_finite_nonnegative_and_nonzero(session):
    rec = _Recorder()
    _start(session, "mask", rec)
    assert rec.finished.wait(timeout=_C["max_complete_s"])
    img = next(u.image for _, u in reversed(rec.snapshot()) if u.image is not None)
    assert np.all(np.isfinite(img))
    assert img.min() >= -1e-12
    assert img.max() > 0.0


def test_cost_per_abbe_point_within_limit(session):
    rec = _Recorder()
    t0 = _start(session, "mask", rec)
    assert rec.finished.wait(timeout=_C["max_complete_s"])
    total_s = rec.snapshot()[-1][0] - t0
    per_point_ms = total_s * 1e3 / _C["abbe_points"]
    assert per_point_ms <= _C["max_abbe_point_ms"]  # [ac19] max_abbe_point_ms


@pytest.mark.parametrize("which", ["led", "mask"])
def test_cancel_takes_effect_within_limit(session, which):
    rec = _Recorder()
    gen = session.generation
    _start(session, which, rec)
    assert rec.first_image.wait(timeout=5.0)
    t_cancel = time.perf_counter()
    session.cancel(gen)
    assert rec.finished.wait(timeout=_C["max_cancel_s"] + 1.0)
    final_t, final = next((t, u) for t, u in rec.snapshot() if u.done)
    assert final.cancelled
    assert final_t - t_cancel <= _C["max_cancel_s"]  # [ac19] max_cancel_s


@pytest.mark.parametrize("which", ["led", "mask"])
def test_no_updates_after_cancelled_update(session, which):
    rec = _Recorder()
    _start(session, which, rec)
    assert rec.first_image.wait(timeout=5.0)
    session.cancel()
    assert rec.finished.wait(timeout=_C["max_cancel_s"] + 1.0)
    time.sleep(0.2)
    events = rec.snapshot()
    done_idx = next(i for i, (_, u) in enumerate(events) if u.done)
    assert done_idx == len(events) - 1


def test_new_mask_job_cancels_previous_mask_job_only_within_limit(session):
    first, second = _Recorder(), _Recorder()
    _start(session, "mask", first)
    assert first.first_image.wait(timeout=5.0)
    t_restart = time.perf_counter()
    _start(session, "mask", second)
    assert first.finished.wait(timeout=_C["max_cancel_s"] + 1.0)
    done_t, done = next((t, u) for t, u in first.snapshot() if u.done)
    assert done.cancelled
    assert done_t - t_restart <= _C["max_cancel_s"]
    session.cancel()
