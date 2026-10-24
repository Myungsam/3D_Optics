"""A11 cache perf on the real session: rebuild clocks, in-glass sections and the 9-mode GSM section.

Run with ``uv run pytest --perf -m perf -n 0`` on an idle machine, never while other lanes run (W6 drain).
Every test carries ``perf`` (wall-clock asserts). Limits come from ``tests/data/ac_constants.toml``
([ac18] for the rebuild clocks and N, [perf] for GSM and in-glass), none are hard-coded here.

- ``test_rebuild_*``: ONE 512^2 rebuild after ``set_source`` on a ready session, preview and full clocks both
  from the setter call (``[perf].rebuild_clock``), median of ``N_REBUILDS`` rebuilds per lens.
- ``test_in_glass_*``: ``section_at`` at random s inside the glass gaps (the slow in-glass queries), both tiers.
- ``test_gsm_*``: ``section_at`` on a cache of the M2 = ``[perf].gsm_m2`` laser (9 Hermite-Gauss modes).

Rebuild clock: "t0 = setter call; preview = first CacheStatus in {preview_ready, building_full,
ready} of that generation; full = ready of that generation (cumulative, includes the preview tier)". The clock is
cold-cache by definition: ``optray.wave.fft.clear_caches()`` runs right before the timed setter (outside the
clock). A user changing w0 has no beam-dependent Debye kernels cached, whereas an earlier rebuild in the same
process leaves them warm, so without the clear the result depended on test order (45-089: 0.215 s cold vs the
0.2 s preview limit).

The clocks and the glass-gap positions come from ``scripts/bench_realtime.py`` so the bench and these tests
share one definition.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import statistics
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LaserSource
from optray.contracts.wave_types import GridSpec

pytestmark = [pytest.mark.ac("AC-18"), pytest.mark.perf]

_ROOT = Path(__file__).resolve().parents[2]
_DATA = _ROOT / "tests" / "data"
with (_DATA / "ac_constants.toml").open("rb") as _fh:
    _CONST = tomllib.load(_fh)
C = _CONST["ac18"]
P = _CONST["perf"]
PARTS = list(C["parts"])
N_FULL = int(C["n"])
N_PREVIEW = 256
N_REBUILDS = 3
N_WARMUP = 4
N_SAMPLES = int(C["n_random_z"])
N_PASSES = 3  # the minimum p95 over the passes is asserted (rejects one noisy pass)
_W0_MM = 1.0
_WAIST_S_MM = -50.0
_READY_TIMEOUT_S = 120.0


def _bench_module():
    spec = importlib.util.spec_from_file_location("bench_realtime", _ROOT / "scripts" / "bench_realtime.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("bench_realtime", module)
    spec.loader.exec_module(module)
    return module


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


def _laser(wl_um: float, w0_mm: float = _W0_MM, m2: float = 1.0) -> LaserSource:
    return LaserSource(wl_um=wl_um, w0_mm=(w0_mm, w0_mm), waist_s_mm=_WAIST_S_MM, m2=(m2, m2))


def _wait_ready(session, gen: int) -> None:
    t0 = time.perf_counter()
    while True:
        st = session.cache_status()
        if st.generation >= gen and st.state == "ready":
            return
        if st.generation >= gen and st.state in ("failed", "cancelled"):
            pytest.fail(f"cache build ended in state {st.state!r}: {st.message}")
        if time.perf_counter() - t0 > _READY_TIMEOUT_S:
            pytest.fail(f"cache not ready within {_READY_TIMEOUT_S:g} s (last: {st.state!r})")
        time.sleep(0.0005)


@pytest.fixture
def make_session(exclusive):
    """``make_session(part, m2)``: a real session with ``part`` open, 512^2 fixed grid, the cache ready."""
    sessions = []

    def make(part: str, m2: float = 1.0):
        module, attr = ENTRYPOINTS["session"].split(":")
        session = getattr(importlib.import_module(module), attr)()
        sessions.append(session)
        result = session.open_lens(_DATA / "zmx" / f"{part}.zmx")
        assert result.ok, f"{part}: {result.message}"
        session.set_grid(GridSpec(n=N_FULL, preview_n=N_PREVIEW, auto_promote=False))
        wl = session.source.wl_um
        gen = session.set_source(_laser(wl, m2=m2))
        _wait_ready(session, gen)
        return session

    yield make
    for session in sessions:
        close = getattr(session, "close", None)
        if close is not None:
            close()


def _p95(times: list[float]) -> float:
    return float(np.percentile(np.asarray(times, dtype=np.float64), 95))


def _timed_sections(session, positions: np.ndarray, tier: str) -> list[float]:
    times = []
    for s in positions:
        t0 = time.perf_counter()
        res = session.section_at(float(s), tier=tier)
        _ = float(np.max(res.wave)) + float(np.max(res.ideal))  # consume what the widgets draw
        times.append(time.perf_counter() - t0)
    return times


def _min_p95(session, positions_of_pass, tier: str) -> float:
    """Minimum over ``N_PASSES`` passes of the p95 section latency (after an untimed warm-up).

    The warm-up uses its own positions (pass index ``N_PASSES``, a seed no timed pass has), so no timed
    sample is an LRU hit of the warm-up (session LRU key is ``(gen, cache, s)``)."""
    _timed_sections(session, positions_of_pass(N_PASSES)[:N_WARMUP], tier)
    return min(_p95(_timed_sections(session, positions_of_pass(k), tier)) for k in range(N_PASSES))


@pytest.mark.parametrize("part", PARTS)
def test_rebuild_clocks_within_limits(make_session, part):
    """Preview (256^2) and full (512^2) clocks of one rebuild, cumulative from the setter call."""
    session = make_session(part)
    from optray.wave.fft import clear_caches

    clock = _bench_module().time_rebuild_clocks
    wl = session.source.wl_um
    previews, fulls = [], []
    for k in range(N_REBUILDS):
        source = _laser(wl, w0_mm=_W0_MM * (0.8, 1.2, 0.9)[k % 3])  # a different source every time
        clear_caches()  # cold FFT caches, outside the clock (module docstring)
        t_preview, t_full = clock(lambda src=source: session.set_source(src), session.cache_status)
        previews.append(t_preview)
        fulls.append(t_full)
    preview, full = statistics.median(previews), statistics.median(fulls)
    assert preview <= C["max_cache_preview_256_s"], f"{part}: preview {preview:.3f} s (runs {previews})"
    assert full <= C["max_cache_full_512_s"], f"{part}: full {full:.3f} s (runs {fulls})"
    assert full >= preview  # cumulative clocks


def _glass_gaps(session) -> list[tuple[float, float]]:
    system = session.system
    from optray.geometry.frames import vertex_s_mm

    vs = vertex_s_mm(system)
    lo, hi = session.s_range()
    gaps = []
    for k in range(1, len(system.surfaces) - 1):
        surf = system.surfaces[k]
        if surf.glass_name is None and surf.model_glass is None:
            continue
        a, b = max(vs[k], lo), min(vs[k + 1], hi)
        if b > a:
            gaps.append((a, b))
    assert gaps, "no glass gap inside the s range"
    return gaps


@pytest.mark.parametrize("tier", ["preview", "full"])
@pytest.mark.parametrize("part", PARTS)
def test_in_glass_section_p95_within_limit(make_session, part, tier):
    session = make_session(part)
    gaps = _glass_gaps(session)

    def positions(k: int) -> np.ndarray:
        rng = np.random.default_rng(1800 + k)
        out = []
        for _ in range(N_SAMPLES):
            a, b = gaps[int(rng.integers(len(gaps)))]
            out.append(rng.uniform(a + 0.1 * (b - a), b - 0.1 * (b - a)))  # strictly inside the glass
        return np.asarray(out)

    p95 = _min_p95(session, positions, tier)
    assert p95 <= P["in_glass_max_p95_s"], f"{part} {tier}: in-glass p95 {p95:.4f} s > {P['in_glass_max_p95_s']} s"


@pytest.mark.parametrize("part", PARTS)
def test_gsm_nine_mode_section_p95_within_limit(make_session, part):
    session = make_session(part, m2=P["gsm_m2"])
    lo, hi = session.s_range()

    def positions(k: int) -> np.ndarray:
        return np.random.default_rng(1200 + k).uniform(lo, hi, size=N_SAMPLES)

    p95 = _min_p95(session, positions, "full")
    assert p95 <= P["gsm_max_p95_s"], f"{part}: GSM section p95 {p95:.4f} s > {P['gsm_max_p95_s']} s"
