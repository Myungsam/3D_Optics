"""M4 gate: cost of one Abbe source point at N = 512 (plan l.189-192; limit [ac19].max_abbe_point_ms).

Run with ``uv run pytest --perf -m perf`` on an idle machine, never while other lanes run. Every
test here carries ``perf`` (wall-clock asserts).

Two measurements, both on the 512^2 cache of the real pipeline:

- ``test_abbe_point_cost_within_limit``: the cache part alone. ``FieldCache.at(s)`` at uniformly random s over
  the whole cache range (upstream free space included; one transform per query, surface operators reused).
  It is a lower bound of an Abbe point (which adds the mask-plane input field and a 4-6 FFT replay), not the
  verdict.
- ``test_imager_replay_cost_per_point_within_limit``: the verdict. ``image_mask`` (``ENTRYPOINTS['image_mask']``,
  the real imager: reference build once, then one ``replay`` per Abbe point) drained over ``N_IMAGER_POINTS``
  points; the cost per point is the marginal time between the first and the last full-tier accumulator, so the
  one-off reference build and preview are excluded. The end-to-end session figure (500 points in 30 s) is
  ``tests/ac/test_ac19_progressive.py::test_cost_per_abbe_point_within_limit``. Lens, grid and limit come from
  ``tests/data/ac_constants.toml`` ([ac18].parts, [ac19]).
"""

from __future__ import annotations

import importlib
import os
import statistics
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LaserSource, LedSource, Mask, Spectrum
from optray.contracts.wave_types import GridSpec

pytestmark = [pytest.mark.ac("AC-19"), pytest.mark.perf]

_DATA = Path(__file__).resolve().parents[1] / "data"
with (_DATA / "ac_constants.toml").open("rb") as _fh:
    _CONST = tomllib.load(_fh)
C = _CONST["ac19"]
LENS = _CONST["ac18"]["parts"][0]  # the plan's reference lens (LA1131)
N_POINTS = 30  # timed queries per pass
N_PASSES = 3
N_IMAGER_POINTS = 100  # Abbe points drained by the imager test (marginal cost per point)
_LASER_W0_MM = 1.0  # as in tests/ac/test_ac18_laser_latency.py
_LASER_WAIST_S_MM = -50.0


@pytest.fixture(scope="module")
def exclusive():
    """Perf exclusivity and the CPU idle check (as the AC-18 bench fixture)."""
    from tests._infra import idle, locks, semaphore

    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.fail(
            "perf tests need an exclusive machine: run with -n 0 (an xdist worker would wait for its own slots)"
        )

    stack = getattr(semaphore, "_stack", None)
    if stack is not None:
        stack.close()
        semaphore._stack = None
    with locks.acquire_perf_exclusive(timeout=locks.default_timeout()):
        yield idle.assert_cpu_idle()


@pytest.fixture(scope="module")
def cache(exclusive):
    from optray.glass.catalog import default_glass_provider
    from optray.zmx.load import load_zmx

    module, attr = ENTRYPOINTS["wave_pipeline"].split(":")
    try:
        factory = getattr(importlib.import_module(module), attr)
    except (ImportError, AttributeError) as exc:
        pytest.fail(f"ENTRYPOINTS['wave_pipeline'] does not resolve: {exc}")
    res = load_zmx(_DATA / "zmx" / f"{LENS}.zmx")
    assert res.ok and res.system is not None, res.message
    system = res.system
    wl = system.wavelengths_um[system.primary_wl_index]
    source = LaserSource(wl, (_LASER_W0_MM, _LASER_W0_MM), _LASER_WAIST_S_MM, (1.0, 1.0))
    grid = GridSpec(n=C["n"], preview_n=C["preview_n"], auto_promote=False)
    return factory(system, default_glass_provider(), source, grid).build_cache()


def _point_times_ms(cache, seed: int) -> list[float]:
    lo, hi = cache.s_range()
    out = []
    for s in np.random.default_rng(seed).uniform(lo, hi, size=N_POINTS):
        t0 = time.perf_counter()
        field = cache.at(float(s))
        _ = float(np.max(np.abs(field.u)))  # consume the field as an accumulator would
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def test_abbe_point_field_is_full_512_tier(cache):
    lo, hi = cache.s_range()
    assert cache.at(0.5 * (lo + hi)).u.shape == (C["n"], C["n"])  # [ac19] n


def test_abbe_point_cost_within_limit(cache):
    _point_times_ms(cache, 0)  # warm-up
    medians = [statistics.median(_point_times_ms(cache, 19 + k)) for k in range(N_PASSES)]
    cost = statistics.median(medians)  # median of the per-pass medians
    assert cost <= C["max_abbe_point_ms"], f"{cost:.1f} ms > {C['max_abbe_point_ms']} ms (passes {medians})"


def _imager_ms_per_point(system, glass) -> float:
    """Marginal ms per Abbe point over the full-tier accumulators of one ``image_mask`` run."""
    image_mask = importlib.import_module(ENTRYPOINTS["image_mask"].split(":")[0]).image_mask
    n = C["n"]
    dx = 2.0 / n
    ax = (np.arange(n) - n / 2) * dx
    xx, yy = np.meshgrid(ax, ax)
    mask = Mask(t=((xx**2 + yy**2) < 0.6**2).astype(np.float64), dx_mm=dx, dy_mm=dx, name="perf-mask")
    led = LedSource(
        emitter_mm=tuple(C["led_emitter_mm"]),
        spectrum=Spectrum(center_um=C["led_center_nm"] * 1e-3, fwhm_um=C["led_fwhm_nm"] * 1e-3),
        pattern=C["led_pattern"],
        pattern_param=1.0,
        distance_mm=200.0,
    )
    grid = GridSpec(n=n, preview_n=C["preview_n"], auto_promote=False)
    marks: list[tuple[float, int]] = []  # (time, points done) of every full-tier accumulator
    for acc in image_mask(system, glass, led, mask, 200.0, grid, None, n_points=N_IMAGER_POINTS):
        if not acc.is_preview:
            marks.append((time.perf_counter(), int(acc.n_done)))
    assert len(marks) >= 2 and marks[-1][1] > marks[0][1], f"need >= 2 full-tier batches, got {marks}"
    return (marks[-1][0] - marks[0][0]) * 1e3 / (marks[-1][1] - marks[0][1])


def test_imager_replay_cost_per_point_within_limit(exclusive):
    """Abbe point = ``replay`` of the imager's reference build at 512^2 (the real imager, not the proxy)."""
    from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface
    from optray.glass.catalog import default_glass_provider

    system = build_system(
        [
            make_surface(0, thickness=200.0),
            paraxial_surface(1, 100.0, 200.0, aperture_radius_mm=5.0, is_stop=True),  # 2f-2f, as AC-19
            make_surface(2),
        ],
        wavelengths_um=(C["led_center_nm"] * 1e-3,),
    )
    glass = default_glass_provider()
    _imager_ms_per_point(system, glass)  # warm-up (imports, FFT plans)
    costs = [_imager_ms_per_point(system, glass) for _ in range(N_PASSES)]
    cost = statistics.median(costs)
    assert cost <= C["max_abbe_point_ms"], f"{cost:.1f} ms/point > {C['max_abbe_point_ms']} ms (passes {costs})"
