"""AC-18: laser section latency and cache rebuild time on the real session (plan l.804).

N = 512 fixed (auto_promote off), M2 = 1, three lenses, 30 random z per lens. Run with
``uv run pytest --perf -m perf``; the machine is held exclusively and must be idle first
(plan 4A.1 item 8). Every measurement is appended to a bench CSV together with ``idle_pct``.
Tolerances come from tests/data/ac_constants.toml [ac18].
"""
from __future__ import annotations

import csv
import importlib
import math
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LaserSource
from optray.contracts.wave_types import GridSpec

pytestmark = [pytest.mark.ac("AC-18"), pytest.mark.wip, pytest.mark.perf]

_DATA = Path(__file__).resolve().parents[1] / "data"
with (_DATA / "ac_constants.toml").open("rb") as _fh:
    C = tomllib.load(_fh)["ac18"]

PARTS = list(C["parts"])  # [ac18] parts
N_FULL = int(C["n"])  # [ac18] n
N_PREVIEW = 256  # preview tier size (engine_api.SessionProtocol.rebuild_cache, plan l.804)
WAIT_READY_S = 60.0
_CSV_FIELDS = ["test", "lens", "metric", "value", "limit", "n", "idle_pct"]

_LASER_WL_UM = 0.6328
_LASER_W0_MM = 1.0
_LASER_WAIST_S_MM = -50.0


def _resolve(name: str):
    module, attr = ENTRYPOINTS[name].split(":")
    return getattr(importlib.import_module(module), attr)


def _laser(m2: float, w0_mm: float = _LASER_W0_MM) -> LaserSource:
    return LaserSource(
        wl_um=_LASER_WL_UM,
        w0_mm=(w0_mm, w0_mm),
        waist_s_mm=_LASER_WAIST_S_MM,
        m2=(m2, m2),
    )


def _wait_state(session, states: tuple[str, ...], t0: float, timeout_s: float = WAIT_READY_S) -> float:
    """Poll until the cache reaches one of ``states``; return seconds since ``t0``."""
    while True:
        st = session.cache_status()
        if st.state in states:
            return time.perf_counter() - t0
        if st.state in ("failed", "cancelled"):
            pytest.fail(f"cache build ended in state {st.state!r}: {st.message}")
        if time.perf_counter() - t0 > timeout_s:
            pytest.fail(f"cache did not reach {states} within {timeout_s:g} s (last: {st.state!r})")
        time.sleep(0.0005)


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """Perf exclusivity, CPU idle check, and the bench CSV. Yields a ``record`` callable."""
    from tests._infra import idle, locks, semaphore

    # The pytest slot plugin holds a slot for the whole session; exclusivity needs all of them.
    stack = getattr(semaphore, "_stack", None)
    if stack is not None:
        stack.close()
        semaphore._stack = None

    csv_path = tmp_path_factory.mktemp("bench_ac18") / "bench_ac18.csv"
    with locks.acquire_perf_exclusive():
        idle_pct = idle.assert_cpu_idle()
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
            writer.writeheader()

            def record(test: str, lens: str, metric: str, value: float, limit: float) -> None:
                writer.writerow(
                    {
                        "test": test,
                        "lens": lens,
                        "metric": metric,
                        "value": f"{value:.6f}",
                        "limit": f"{limit:.6f}",
                        "n": N_FULL,
                        "idle_pct": f"{idle_pct:.2f}",
                    }
                )
                fh.flush()

            record.idle_pct = idle_pct
            record.csv_path = csv_path
            yield record


@pytest.fixture
def ready_session(request, bench):
    """Real session with ``request.param`` opened, 512² fixed grid, M2 = 1 laser, cache ready."""
    session = _resolve("session")()
    lens_path = _DATA / "zmx" / f"{request.param}.zmx"
    result = session.open_lens(lens_path)
    assert result.ok, f"{lens_path.name}: {result.message}"
    session.set_grid(GridSpec(n=N_FULL, preview_n=N_PREVIEW, auto_promote=False))
    session.set_source(_laser(C["m2"]))
    _wait_state(session, ("ready",), time.perf_counter())
    yield session
    close = getattr(session, "close", None)
    if close is not None:
        close()


@pytest.mark.parametrize("ready_session", PARTS, indirect=True)
def test_idle_check_recorded_before_measurement(bench, ready_session):
    # plan 4A.1 item 8: CPU idle >= 90 % over 5 s, recorded as idle_pct in the bench CSV
    assert 90.0 <= bench.idle_pct <= 100.0
    assert bench.csv_path.is_file()


@pytest.mark.parametrize("ready_session", PARTS, indirect=True)
def test_section_at_returns_full_512_tier_after_cache_ready(ready_session):
    session = ready_session
    lo, hi = session.s_range()
    res = session.section_at(0.5 * (lo + hi))
    assert res.wave.shape == (N_FULL, N_FULL)  # [ac18] n, auto_promote off
    assert res.ideal.shape == res.wave.shape
    assert res.is_preview is False
    assert res.generation == session.generation


@pytest.mark.parametrize("ready_session", PARTS, indirect=True)
def test_section_at_p95_latency_within_limit(bench, ready_session):
    session = ready_session
    lo, hi = session.s_range()
    rng = np.random.default_rng(18)
    zs = rng.uniform(lo, hi, size=int(C["n_random_z"]))  # [ac18] n_random_z
    times: list[float] = []
    for s in zs:
        t0 = time.perf_counter()
        res = session.section_at(float(s))
        # consume the arrays the widget would draw so lazy results are included
        _ = float(np.max(res.wave)) + float(np.max(res.ideal))
        times.append(time.perf_counter() - t0)
        assert res.wave.shape == (N_FULL, N_FULL)
        assert math.isfinite(res.s_mm)
    p95 = _percentile(times, 95)
    bench("section_at", ready_session_name(session), "p95_s", p95, C["max_p95_s"])
    assert p95 <= C["max_p95_s"], f"p95 {p95:.4f} s > {C['max_p95_s']} s (max {max(times):.4f} s)"


@pytest.mark.parametrize("ready_session", PARTS, indirect=True)
def test_section_at_median_latency_within_limit(bench, ready_session):
    session = ready_session
    lo, hi = session.s_range()
    rng = np.random.default_rng(1018)
    zs = rng.uniform(lo, hi, size=int(C["n_random_z"]))
    times: list[float] = []
    for s in zs:
        t0 = time.perf_counter()
        res = session.section_at(float(s))
        _ = float(np.max(res.wave)) + float(np.max(res.ideal))
        times.append(time.perf_counter() - t0)
    median = _percentile(times, 50)
    bench("section_at", ready_session_name(session), "median_s", median, C["max_median_s"])
    assert median <= C["max_median_s"], f"median {median:.4f} s > {C['max_median_s']} s"


def ready_session_name(session) -> str:
    system = session.system
    return str(getattr(system, "name", "") or "lens")


def _rebuild_after_source_change(session, w0_mm: float) -> tuple[float, float]:
    """Change the laser; return (seconds to a usable preview, seconds to the full cache)."""
    t0 = time.perf_counter()
    session.set_source(_laser(C["m2"], w0_mm=w0_mm))
    t_preview = _wait_state(session, ("preview_ready", "building_full", "ready"), t0)
    t_full = _wait_state(session, ("ready",), t0)
    return t_preview, t_full


@pytest.mark.parametrize("ready_session", PARTS, indirect=True)
def test_cache_rebuild_preview_256_within_limit(bench, ready_session):
    session = ready_session
    t_preview, _ = _rebuild_after_source_change(session, 0.8 * _LASER_W0_MM)
    bench("cache_rebuild", ready_session_name(session), "preview_256_s", t_preview, C["max_cache_preview_256_s"])
    assert t_preview <= C["max_cache_preview_256_s"], (
        f"256² preview {t_preview:.3f} s > {C['max_cache_preview_256_s']} s"
    )


@pytest.mark.parametrize("ready_session", PARTS, indirect=True)
def test_cache_rebuild_full_512_within_limit(bench, ready_session):
    session = ready_session
    _, t_full = _rebuild_after_source_change(session, 1.2 * _LASER_W0_MM)
    bench("cache_rebuild", ready_session_name(session), "full_512_s", t_full, C["max_cache_full_512_s"])
    assert t_full <= C["max_cache_full_512_s"], f"512² full {t_full:.3f} s > {C['max_cache_full_512_s']} s"


@pytest.mark.parametrize("ready_session", PARTS, indirect=True)
def test_preview_tier_is_256_and_full_tier_is_512_after_rebuild(ready_session):
    session = ready_session
    _rebuild_after_source_change(session, 0.9 * _LASER_W0_MM)
    lo, hi = session.s_range()
    s = 0.5 * (lo + hi)
    assert session.section_at(s, tier="preview").wave.shape == (N_PREVIEW, N_PREVIEW)
    assert session.section_at(s, tier="full").wave.shape == (N_FULL, N_FULL)
