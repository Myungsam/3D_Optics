"""M4 gate: cost of one Abbe source point at N = 512 (plan l.189-192; limit [ac19].max_abbe_point_ms).

Run with ``uv run pytest --perf -m perf`` on an idle machine, never while other lanes run. Every
test here carries ``perf`` (wall-clock asserts).

W4 has no imager yet (``image_mask`` is W5), so this times a PROXY: ``FieldCache.at(s)`` of the
real ``ENTRYPOINTS['wave_pipeline']`` on the 512^2 cache at uniformly random s over the whole
cache range (upstream free space included; one transform per query, surface operators reused).
It is neither an Abbe point (4-6 FFTs) nor the in-glass worst case, so it is not the verdict; the
end-to-end per-point cost is asserted by
``tests/ac/test_ac19_progressive.py::test_cost_per_abbe_point_within_limit``. Lens,
grid and limit come from ``tests/data/ac_constants.toml`` ([ac18].parts, [ac19]).
"""

from __future__ import annotations

import importlib
import statistics
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LaserSource
from optray.contracts.wave_types import GridSpec

pytestmark = [pytest.mark.ac("AC-19"), pytest.mark.perf]

_DATA = Path(__file__).resolve().parents[1] / "data"
with (_DATA / "ac_constants.toml").open("rb") as _fh:
    _CONST = tomllib.load(_fh)
C = _CONST["ac19"]
LENS = _CONST["ac18"]["parts"][0]  # the plan's reference lens (LA1131)
N_POINTS = 30  # timed queries per pass
N_PASSES = 3
_LASER_W0_MM = 1.0  # as in tests/ac/test_ac18_laser_latency.py
_LASER_WAIST_S_MM = -50.0


@pytest.fixture(scope="module")
def exclusive():
    """Perf exclusivity and the CPU idle check (as the AC-18 bench fixture)."""
    from tests._infra import idle, locks, semaphore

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
