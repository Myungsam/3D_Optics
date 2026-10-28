"""Harness math, CLI parsing and the provider interface of scripts/bench_realtime.py.

No wall-clock asserts: timing is exercised only through a fake provider and a fake clock.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.source_imaging_types import LaserSource

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("bench_realtime", ROOT / "scripts" / "bench_realtime.py")
assert _spec is not None and _spec.loader is not None
br = importlib.util.module_from_spec(_spec)
import sys  # noqa: E402

sys.modules["bench_realtime"] = br
_spec.loader.exec_module(br)


class FakeProvider:
    def __init__(self) -> None:
        self.rebuilt: list[int] = []
        self.queried: list[float] = []
        self.n = 0

    def rebuild(self, n: int) -> None:
        self.rebuilt.append(n)
        self.n = n

    def s_range(self) -> tuple[float, float]:
        return (0.0, 10.0)

    def section(self, s_mm: float) -> np.ndarray:
        self.queried.append(s_mm)
        return np.full((self.n, self.n), s_mm, dtype=np.float32)


@pytest.mark.parametrize("q", [0, 5, 25, 50, 95, 99.5, 100])
def test_percentile_matches_numpy(q: float) -> None:
    xs = [0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 1.5, 0.05]
    assert br.percentile(xs, q) == pytest.approx(float(np.percentile(xs, q)))


def test_percentile_single_and_errors() -> None:
    assert br.percentile([2.0], 95) == 2.0
    with pytest.raises(ValueError):
        br.percentile([], 50)
    with pytest.raises(ValueError):
        br.percentile([1.0], 101)


def test_summarize() -> None:
    s = br.summarize([float(i) for i in range(1, 101)])
    assert s.n == 100
    assert s.p50 == pytest.approx(50.5)
    assert s.p95 == pytest.approx(95.05)
    assert s.max == 100.0


def test_time_calls_counts_warmup_and_repeats() -> None:
    calls = []
    out = br.time_calls(lambda: calls.append(1), repeats=5, warmup=2)
    assert len(calls) == 7
    assert len(out) == 5
    assert all(t >= 0.0 for t in out)
    with pytest.raises(ValueError):
        br.time_calls(lambda: None, repeats=0)


def test_time_passes_min_of_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    # pass 1 is slow (noisy), pass 2 fast, pass 3 medium: min p95 comes from pass 2
    per_pass = iter([[1.0] * 4, [0.1] * 4, [0.5] * 4])

    def fake_time_calls(fn, repeats, warmup=3):  # noqa: ANN001
        return next(per_pass)

    monkeypatch.setattr(br, "time_calls", fake_time_calls)
    res = br.time_passes(lambda: None, repeats=4, passes=3)
    assert [s.p95 for s in res.passes] == pytest.approx([1.0, 0.1, 0.5])
    assert res.min_p95 == pytest.approx(0.1)
    assert res.median_p95 == pytest.approx(0.5)
    assert res.max_p95 == pytest.approx(1.0)
    assert res.best.p50 == pytest.approx(0.1)
    with pytest.raises(ValueError):
        br.time_passes(lambda: None, repeats=1, passes=0)


def test_time_passes_warmup_only_first_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    monkeypatch.setattr(br, "time_calls", lambda fn, repeats, warmup=3: seen.append(warmup) or [0.0])
    br.time_passes(lambda: None, repeats=1, passes=3, warmup=4)
    assert seen == [4, 0, 0]


def test_cli_defaults_and_flags() -> None:
    a = br.parse_args([])
    assert (a.lens, a.n, a.repeats, a.headless_render, a.out) == (["LA1131"], 512, 30, False, None)
    a = br.parse_args(["--lens", "AL100200G", "--n", "256", "--repeats", "2", "--headless-render", "--out", "x.csv"])
    assert (a.lens, a.n, a.repeats, a.headless_render, a.out) == (["AL100200G"], 256, 2, True, Path("x.csv"))


def test_cli_lens_is_repeatable() -> None:
    a = br.parse_args(["--lens", "LA1131", "--lens", "45-089", "--lens", "AL100200G"])
    assert a.lens == ["LA1131", "45-089", "AL100200G"]


@pytest.mark.parametrize("bad", [["--n", "2"], ["--repeats", "0"], ["--passes", "0"]])
def test_cli_rejects_bad_values(bad: list[str]) -> None:
    with pytest.raises(SystemExit):
        br.parse_args(bad)


def test_fake_provider_satisfies_protocol_and_is_driven() -> None:
    p = FakeProvider()
    m = br.measure_section(p, n=16, repeats=3, passes=2, warmup=1, render=None)
    assert p.rebuilt == [16]
    assert len(p.queried) == 1 + 3 + 3  # warmup + two passes
    assert all(0.0 <= s <= 10.0 for s in p.queried)
    assert m.name == "section" and m.limit_s is None  # no render: the section + setImage gate does not apply


def test_render_hook_receives_provider_image() -> None:
    p = FakeProvider()
    shapes = []
    m = br.measure_section(p, n=8, repeats=2, passes=1, warmup=0, render=lambda img: shapes.append(img.shape))
    assert shapes == [(8, 8)] * 2
    assert m.name == "section_render" and m.limit_s == br.SECTION_P95_LIMIT_S


def test_rebuild_hooks_use_gate_sizes() -> None:
    args = br.parse_args(["--repeats", "1", "--passes", "1", "--warmup", "0", "--n", "16"])
    p = FakeProvider()
    metrics = br.run(args, provider=p)
    assert [m.name for m in metrics] == ["section", "sweep17", "rebuild_256", "rebuild_512"]
    assert 256 in p.rebuilt and 512 in p.rebuilt
    assert [m.limit_s for m in metrics] == [None, None, 0.2, 1.0]
    assert not any(m.stand_in for m in metrics)


def test_stand_in_provider_flags_every_metric() -> None:
    p = FakeProvider()
    p.stand_in = True  # type: ignore[attr-defined]
    args = br.parse_args(["--repeats", "1", "--passes", "1", "--warmup", "0", "--n", "16"])
    assert all(m.stand_in for m in br.run(args, provider=p))
    assert br.GaussianAsmProvider.stand_in is True


def test_metric_ok_follows_limit() -> None:
    fast = br.PassesResult((br.Stats(1, 0.01, 0.02, 0.03),))
    slow = br.PassesResult((br.Stats(1, 0.5, 0.9, 1.0),))
    assert br.Metric("m", 8, 1, fast, 0.15).ok
    assert not br.Metric("m", 8, 1, slow, 0.15).ok
    assert br.Metric("m", 8, 1, slow, None).ok


def test_gate_uses_median_of_pass_p95_not_the_best_pass() -> None:
    # p95 per pass: 0.05 (lucky), 0.30, 0.31 -> min passes the 0.15 limit, the median does not
    res = br.PassesResult((br.Stats(5, 0.01, 0.05, 0.06), br.Stats(5, 0.2, 0.30, 0.31), br.Stats(5, 0.2, 0.31, 0.32)))
    assert res.min_p95 <= 0.15 < res.median_p95
    assert not br.Metric("section_render", 8, 5, res, 0.15).ok


def test_main_enforce_exit_code(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    slow = br.PassesResult((br.Stats(1, 0.5, 0.9, 1.0),))
    monkeypatch.setattr(br, "run", lambda args, provider=None: [br.Metric("section", 8, 1, slow, 0.15)])
    assert br.main(["--out", str(tmp_path / "o.csv")]) == 0
    assert br.main(["--enforce", "--headless-render"]) == 1


def test_csv_output(tmp_path: Path) -> None:
    res = br.PassesResult((br.Stats(3, 0.01, 0.02, 0.03),))
    out = tmp_path / "sub" / "r.csv"
    br.write_csv(out, [br.Metric("section", 512, 3, res, 0.15, lens="LA1131", provider="session")], 1, idle_pct=97.5)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == list(br.CSV_FIELDS)
    row = dict(zip(br.CSV_FIELDS, lines[1].split(","), strict=True))
    assert row["metric"] == "section" and row["n"] == "512" and row["ok"] == "True"
    assert float(row["min_p95_s"]) == pytest.approx(0.02)
    assert float(row["median_p95_s"]) == pytest.approx(0.02) and float(row["max_p95_s"]) == pytest.approx(0.02)
    assert row["stand_in"] == "False"
    assert (row["lens"], row["provider"], row["idle_pct"]) == ("LA1131", "session", "97.50")


def test_provider_registry_default() -> None:
    assert {"gaussian-asm", "field-cache"} <= set(br.PROVIDERS)
    assert br.build_parser().get_default("provider") == ["field-cache"]
    assert {"field-cache", "session", "session-default-beam"} <= set(br.PROVIDERS)


# --- 17-z sweep and the FieldCache-backed provider --------------------------------------------


def test_sweep_positions_are_17_even_points_with_endpoints() -> None:
    zs = br.sweep_positions(2.0, 18.0)
    assert len(zs) == br.SWEEP_POINTS == 17
    assert zs[0] == 2.0 and zs[-1] == 18.0
    assert np.allclose(np.diff(zs), 1.0)


def test_measure_sweep_visits_every_position_equally_often() -> None:
    p = FakeProvider()
    m = br.measure_sweep(p, n=8, sweeps=2, passes=2, warmup=1, render=None)
    zs = br.sweep_positions(0.0, 10.0)
    assert len(p.queried) == 17 + 2 * 2 * 17  # warm-up sweep + 2 passes x 2 sweeps
    for z in zs:
        assert p.queried.count(float(z)) == 5
    assert (m.name, m.n, m.repeats, m.limit_s) == ("sweep17", 8, 2, None)
    assert len(m.result.passes) == 2 and all(s.n == 34 for s in m.result.passes)
    with pytest.raises(ValueError):
        br.measure_sweep(p, n=8, sweeps=0, passes=1, warmup=0, render=None)


def test_measure_sweep_with_render_is_gated_like_section() -> None:
    p = FakeProvider()
    m = br.measure_sweep(p, n=8, sweeps=1, passes=1, warmup=0, render=lambda img: None)
    assert m.name == "sweep17_render" and m.limit_s == br.SECTION_P95_LIMIT_S


def test_cli_sweeps_option() -> None:
    assert br.parse_args([]).sweeps == 2
    assert br.parse_args(["--sweeps", "5"]).sweeps == 5
    with pytest.raises(SystemExit):
        br.parse_args(["--sweeps", "0"])


class _FakeCache:
    """Implements the FieldCache Protocol: a plane-wave Gaussian that ignores s except its amplitude."""

    is_preview = False

    def __init__(self, n: int) -> None:
        self.n = n
        self.at_calls: list[float] = []

    def at(self, s_mm: float):  # noqa: ANN201
        from optray.contracts.optics_types import IDENTITY_FRAME
        from optray.contracts.wave_types import Field

        self.at_calls.append(s_mm)
        u = np.full((self.n, self.n), (1.0 + 2.0j) * (1 + s_mm), dtype=np.complex64)
        return Field(u, 0.1, 0.1, 0.5, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)

    def medium_mask(self, s_mm: float):  # noqa: ANN201
        return np.ones((self.n, self.n), dtype=bool)

    def ideal_at(self, s_mm: float):  # noqa: ANN201
        return np.ones((self.n, self.n))

    def warnings_at(self, s_mm: float) -> list:
        return []

    def s_range(self) -> tuple[float, float]:
        return (-5.0, 45.0)


class _FakePipeline:
    def __init__(self, cache: _FakeCache) -> None:
        self.cache = cache
        self.built = 0

    def build_cache(self, cancel=None, preview=False):  # noqa: ANN001, ANN201
        self.built += 1
        return self.cache


def _fake_factory(log: list):  # noqa: ANN202
    def factory(system, glass, source, grid, surface_model="ray"):  # noqa: ANN001, ANN202
        log.append((system, glass, source, grid))
        return _FakePipeline(_FakeCache(grid.n))

    return factory


def test_fake_cache_and_pipeline_satisfy_the_protocols() -> None:
    from optray.contracts.wave_types import FieldCache, WavePipeline

    cache = _FakeCache(4)
    assert isinstance(cache, FieldCache) and isinstance(_FakePipeline(cache), WavePipeline)


def test_field_cache_provider_builds_cache_and_returns_intensity() -> None:
    log: list = []
    p = br.FieldCacheProvider("LA1131", factory=_fake_factory(log))
    assert p.stand_in is False and br.FieldCacheProvider.stand_in is False
    with pytest.raises(RuntimeError):
        p.s_range()
    with pytest.raises(RuntimeError):
        p.section(0.0)
    p.rebuild(16)
    _, _, source, grid = log[-1]
    assert (grid.n, grid.auto_promote) == (16, False) and grid.preview_n == 16
    assert source.wl_um > 0 and source.m2 == (1.0, 1.0)
    assert p.s_range() == (-5.0, 45.0)
    img = p.section(1.0)
    assert img.shape == (16, 16) and img.dtype == np.float32
    assert img[0, 0] == pytest.approx(abs((1 + 2j) * 2) ** 2)
    p.rebuild(512)
    assert log[-1][3].n == 512 and log[-1][3].preview_n == 256


def test_field_cache_provider_runs_through_the_harness_unflagged() -> None:
    log: list = []
    p = br.FieldCacheProvider("LA1131", factory=_fake_factory(log))
    args = br.parse_args(["--repeats", "1", "--passes", "1", "--warmup", "0", "--sweeps", "1", "--n", "16"])
    metrics = br.run(args, provider=p)
    assert [m.name for m in metrics] == ["section", "sweep17", "rebuild_256", "rebuild_512"]
    assert not any(m.stand_in for m in metrics)
    assert {g.n for *_, g in log} == {16, 256, 512}


def test_resolve_wave_pipeline_is_lazy_and_reports_missing_module() -> None:
    from optray.config import data_root

    with pytest.raises(RuntimeError, match="not importable"):
        br.resolve_wave_pipeline("optray.no_such_module_xyz:WavePipeline")
    assert br.resolve_wave_pipeline("optray.config:data_root") is data_root


# --- sweep placement, enforce on stand-ins, session provider ------------------------------------


def test_sweep_positions_include_extras_and_stay_17() -> None:
    zs = br.sweep_positions(-50.0, 50.0, extra=[2.5, 9.0])
    assert len(zs) == 17 and zs[0] == -50.0 and zs[-1] == 50.0
    assert 2.5 in zs and 9.0 in zs and list(zs) == sorted(zs)
    assert len(br.sweep_positions(0.0, 1.0, extra=[0.5] * 40)) == 17


@pytest.mark.parametrize("name", ["LA1131", "45-089", "AL100200G", "AL100200G.zmx"])
def test_resolve_lens_finds_the_bundled_fixture_copy(name: str) -> None:
    assert br.resolve_lens(name) == ROOT / "tests" / "data" / "zmx" / f"{Path(name).stem}.zmx"


def test_resolve_lens_without_a_fixture_copy_is_not_found() -> None:
    with pytest.raises(FileNotFoundError, match="tests/data/zmx"):
        br.resolve_lens("LA1002")


def test_la1131_sweep_covers_the_glass_and_spans_first_to_last_surface() -> None:
    from optray.glass.catalog import default_glass_provider
    from optray.zmx.load import load_zmx

    res = load_zmx(br.resolve_lens("LA1131"), glass=default_glass_provider())
    assert res.ok and res.system is not None
    first, last, mids = br.surface_sweep_s(res.system)
    assert first == 0.0 and last > first and len(mids) == 1
    assert first < mids[0] < first + res.system.surfaces[1].thickness + 1e-9  # inside the lens glass
    zs = br.sweep_positions(first, last, mids)
    assert zs[0] == first and zs[-1] == last and mids[0] in zs
    inside = [z for z in zs if first < z < first + res.system.surfaces[1].thickness]
    assert inside


def test_provider_sweep_s_is_used_when_available() -> None:
    class P(FakeProvider):
        def sweep_s(self) -> np.ndarray:
            return np.array([1.0, 2.0])

    p = P()
    br.measure_section(p, n=8, repeats=2, passes=1, warmup=0, render=None)
    assert p.queried == [1.0, 2.0]


def test_enforce_fails_on_stand_in_gated_metric_even_when_it_passes() -> None:
    fast = br.PassesResult((br.Stats(1, 0.001, 0.002, 0.003),))
    gated = br.Metric("rebuild_256", 256, 1, fast, 0.2, stand_in=True)
    assert gated.ok and br.enforce_failed([gated])
    assert not br.enforce_failed([br.Metric("rebuild_256", 256, 1, fast, 0.2, stand_in=False)])
    assert not br.enforce_failed([br.Metric("section", 8, 1, fast, None, stand_in=True)])  # not gated


def test_main_enforce_exits_nonzero_on_stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    fast = br.PassesResult((br.Stats(1, 0.001, 0.002, 0.003),))
    monkeypatch.setattr(br, "run", lambda args, provider=None: [br.Metric("rebuild_256", 256, 1, fast, 0.2, True)])
    assert br.main([]) == 0
    assert br.main(["--enforce", "--headless-render"]) == 1


class _FakeSession:
    def __init__(self) -> None:
        self.calls: list[float] = []
        self.grid = None
        self.closed = False
        self.gen = 0
        self.system = None
        self.sources: list[LaserSource] = []
        self.source = LaserSource(0.55, (2.5, 2.5), 0.0, (1.0, 1.0))  # the session default beam

    def set_source(self, source):  # noqa: ANN001, ANN201
        self.sources.append(source)
        self.gen += 1
        return self.gen

    def open_lens(self, path):  # noqa: ANN001, ANN201
        from types import SimpleNamespace

        return SimpleNamespace(ok=True, message="", system=None, path=path)

    def set_grid(self, grid):  # noqa: ANN001, ANN201
        self.grid = grid
        self.gen += 1
        return self.gen

    def cache_status(self):  # noqa: ANN201
        from optray.contracts.engine_api import CacheStatus

        return CacheStatus(self.gen, "ready")

    def s_range(self) -> tuple[float, float]:
        return (-10.0, 30.0)

    def section_at(self, s_mm, *, tier="auto"):  # noqa: ANN001, ANN201
        from types import SimpleNamespace

        self.calls.append(s_mm)
        return SimpleNamespace(wave=np.full((4, 4), s_mm))

    def close(self) -> None:
        self.closed = True


def test_session_provider_makes_two_section_calls_per_move_and_waits_for_ready() -> None:
    ses = _FakeSession()
    p = br.SessionProvider("LA1131", factory=lambda: ses)
    assert p.stand_in is False
    p.rebuild(256)
    assert (ses.grid.n, ses.grid.preview_n, ses.grid.auto_promote) == (256, 256, False)
    assert p.s_range() == (-10.0, 30.0)
    img = p.section(3.0)
    assert ses.calls == [3.0, 3.0] and img.shape == (4, 4) and img.dtype == np.float32
    p.close()
    assert ses.closed


def test_session_provider_fails_on_a_failed_build() -> None:
    from optray.contracts.engine_api import CacheStatus

    ses = _FakeSession()
    ses.cache_status = lambda: CacheStatus(ses.gen, "failed", "boom")  # type: ignore[method-assign]
    p = br.SessionProvider("LA1131", factory=lambda: ses)
    with pytest.raises(RuntimeError, match="boom"):
        p.rebuild(16)


def test_run_labels_each_provider_and_closes_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from optray.glass.catalog import default_glass_provider
    from optray.zmx.load import load_zmx

    ses = _FakeSession()
    ses.system = load_zmx(br.resolve_lens("LA1131"), glass=default_glass_provider()).system
    monkeypatch.setitem(br.PROVIDERS, "session", lambda lens: br.SessionProvider(lens, factory=lambda: ses))
    args = br.parse_args(
        ["--provider", "session", "--repeats", "1", "--passes", "1", "--warmup", "0", "--sweeps", "1", "--n", "16"]
    )
    metrics = br.run(args)
    assert {m.provider for m in metrics} == {"session"} and ses.closed
    assert len(ses.calls) % 2 == 0
    glass_mid = br.surface_sweep_s(ses.system)[2][0]
    assert glass_mid in ses.calls  # the sweep reached the lens glass


# --- rebuild clocks (A11, [perf].rebuild_clock) -------------------------------------------------


class _FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += dt


def _scripted_status(clock: _FakeClock, script: list[tuple[float, str]], gen_of):  # noqa: ANN202
    """cache_status over a fake clock: ``script`` = [(seconds since the setter, state)] for the new generation;
    before the first entry the status is the stale "ready" of the previous generation."""
    from optray.contracts.engine_api import CacheStatus

    t_set = {"t": float("-inf")}  # before any setter the cache is simply ready

    def mark() -> None:
        t_set["t"] = clock.t

    def status() -> CacheStatus:
        dt = clock.t - t_set["t"]
        state = None
        for at, st in script:
            if dt >= at:
                state = st
        if state is None:
            return CacheStatus(gen_of() - 1, "ready")
        return CacheStatus(gen_of(), state)  # type: ignore[arg-type]

    return mark, status


def test_rebuild_clocks_preview_and_full_are_cumulative_from_the_setter() -> None:
    clock = _FakeClock()
    gen = [5]
    mark, status = _scripted_status(
        clock,
        [(0.050, "building_preview"), (0.150, "preview_ready"), (0.160, "building_full"), (0.800, "ready")],
        lambda: gen[0],
    )

    def setter() -> int:
        mark()
        return gen[0]

    preview, full = br.time_rebuild_clocks(setter, status, clock=clock.now, sleep=clock.sleep, poll_s=0.001)
    assert preview == pytest.approx(0.150, abs=0.002)  # first of preview_ready / building_full / ready
    assert full == pytest.approx(0.800, abs=0.002)  # cumulative: includes the preview tier
    assert full > preview


def test_rebuild_clock_ignores_a_ready_status_of_an_older_generation() -> None:
    clock = _FakeClock()
    gen = [3]
    mark, status = _scripted_status(clock, [(0.3, "ready")], lambda: gen[0])
    preview, full = br.time_rebuild_clocks(
        lambda: (mark(), gen[0])[1], status, clock=clock.now, sleep=clock.sleep, poll_s=0.001
    )
    assert preview == full == pytest.approx(0.3, abs=0.002)  # single build: ready is both clocks
    assert full > 0.0


def test_rebuild_clock_preview_from_building_full_when_preview_state_is_skipped() -> None:
    clock = _FakeClock()
    gen = [2]
    mark, status = _scripted_status(clock, [(0.1, "building_full"), (0.6, "ready")], lambda: gen[0])
    preview, full = br.time_rebuild_clocks(
        lambda: (mark(), gen[0])[1], status, clock=clock.now, sleep=clock.sleep, poll_s=0.001
    )
    assert preview == pytest.approx(0.1, abs=0.002) and full == pytest.approx(0.6, abs=0.002)


def test_rebuild_clock_raises_on_failed_build_and_on_timeout() -> None:
    from optray.contracts.engine_api import CacheStatus

    clock = _FakeClock()
    with pytest.raises(RuntimeError, match="boom"):
        br.time_rebuild_clocks(lambda: 1, lambda: CacheStatus(1, "failed", "boom"), clock=clock.now, sleep=clock.sleep)
    with pytest.raises(TimeoutError):
        br.time_rebuild_clocks(
            lambda: 1, lambda: CacheStatus(1, "building_preview"), clock=clock.now, sleep=clock.sleep, timeout_s=1.0
        )


class _ClockProvider(FakeProvider):
    def __init__(self, samples: list[tuple[float, float]]) -> None:
        super().__init__()
        self.samples = iter(samples)
        self.clock_calls = 0

    def rebuild_clocks(self, n: int) -> tuple[float, float]:
        self.clock_calls += 1
        return next(self.samples)


def test_measure_rebuild_clocks_reports_both_clocks_of_one_rebuild() -> None:
    p = _ClockProvider([(0.9, 0.9), (0.1, 0.5), (0.12, 0.6), (0.11, 0.7)])  # warm-up, then 3 repeats
    metrics = br.measure_rebuild_clocks(p, 512, repeats=3, passes=1, warmup=1)
    assert [m.name for m in metrics] == ["rebuild_256", "rebuild_512"]
    assert [m.n for m in metrics] == [256, 512]
    assert [m.limit_s for m in metrics] == [0.2, 1.0]
    assert p.clock_calls == 4 and p.rebuilt == [512]
    assert metrics[0].result.best.p50 == pytest.approx(0.11)
    assert metrics[1].result.best.p50 == pytest.approx(0.6)
    assert metrics[0].ok and metrics[1].ok


def test_measure_rebuild_clocks_gates_the_full_clock_on_its_own_limit() -> None:
    p = _ClockProvider([(0.1, 1.5)])
    pre, full = br.measure_rebuild_clocks(p, 512, repeats=1, passes=1, warmup=0)
    assert pre.ok and not full.ok


def test_measure_rebuild_clocks_single_tier_grid_reports_only_the_full_clock() -> None:
    p = _ClockProvider([(0.1, 0.1)])
    metrics = br.measure_rebuild_clocks(p, 256, repeats=1, passes=1, warmup=0)
    assert [m.name for m in metrics] == ["rebuild_256"]
    with pytest.raises(ValueError):
        br.measure_rebuild_clocks(p, 512, repeats=0, passes=1, warmup=0)


def test_run_uses_rebuild_clocks_for_providers_that_have_them() -> None:
    p = _ClockProvider([(0.1, 0.4)] * 10)
    args = br.parse_args(["--repeats", "1", "--passes", "1", "--warmup", "0", "--n", "512"])
    names = [m.name for m in br.run(args, provider=p)]
    assert names == ["section", "sweep17", "rebuild_256", "rebuild_512"]
    assert 256 not in p.rebuilt and p.clock_calls == 1  # no per-size rebuild(256) loop


def test_session_provider_rebuild_clocks_set_a_fresh_source_on_a_ready_session() -> None:
    clock = _FakeClock()
    ses = _FakeSession()
    mark, status = _scripted_status(clock, [(0.05, "preview_ready"), (0.4, "ready")], lambda: ses.gen)
    set_source = ses.set_source

    def counting_set_source(source):  # noqa: ANN001, ANN201
        gen = set_source(source)
        mark()
        return gen

    ses.set_source = counting_set_source  # type: ignore[method-assign]
    ses.cache_status = status  # type: ignore[method-assign]
    p = br.SessionProvider("LA1131", factory=lambda: ses, clock=clock.now, sleep=clock.sleep)
    # the reference laser (M2 = 1, w0 = 1 mm, waist -50 mm) replaced the session default beam (w0 2.5 mm)
    assert [s.w0_mm for s in ses.sources] == [(1.0, 1.0)]
    p.rebuild_clocks(512)
    p.rebuild_clocks(512)
    assert (ses.grid.n, ses.grid.preview_n) == (512, 256)
    w0s = [s.w0_mm[0] for s in ses.sources[-2:]]
    assert w0s == pytest.approx([0.8, 1.2])
    assert all(s.m2 == (1.0, 1.0) and s.waist_s_mm == -50.0 for s in ses.sources)


def test_default_beam_provider_keeps_the_session_source_and_is_info_only() -> None:
    ses = _FakeSession()
    p = br.DefaultBeamSessionProvider("LA1131", factory=lambda: ses)
    assert ses.sources == [] and p.info_only is True
    assert br.SessionProvider.info_only is False


def test_info_only_provider_rows_have_no_limit_and_carry_lens_and_label(monkeypatch: pytest.MonkeyPatch) -> None:
    p = _ClockProvider([(0.1, 5.0)] * 10)
    p.info_only = True  # type: ignore[attr-defined]
    args = br.parse_args(["--repeats", "1", "--passes", "1", "--warmup", "0", "--n", "512", "--headless-render"])
    monkeypatch.setattr(br, "OffscreenRenderer", lambda: type("R", (), {"render": staticmethod(lambda img: None)})())
    metrics = br.run_provider(args, p, "session-default-beam", "45-089")
    assert all(m.limit_s is None and m.ok for m in metrics)
    assert {(m.provider, m.lens) for m in metrics} == {("session-default-beam", "45-089")}
    assert not br.enforce_failed(metrics)


def test_run_loops_over_lenses_and_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[str] = []

    def make(lens: str):  # noqa: ANN202
        made.append(lens)
        return _ClockProvider([(0.1, 0.4)] * 10)

    monkeypatch.setitem(br.PROVIDERS, "session", make)
    args = br.parse_args(
        ["--provider", "session", "--lens", "LA1131", "--lens", "45-089", "--repeats", "1", "--passes", "1",
         "--warmup", "0", "--n", "512"]
    )  # fmt: skip
    metrics = br.run(args)
    assert made == ["LA1131", "45-089"]
    assert {m.lens for m in metrics} == {"LA1131", "45-089"}


def test_idle_meter_reports_the_mean_over_the_run() -> None:
    calls: list[object] = []

    def cpu_percent(interval: object) -> float:
        calls.append(interval)
        return 4.0 if len(calls) > 1 else 0.0  # the first call only primes the counter

    meter = br.IdleMeter(cpu_percent)
    meter.start()
    assert calls == [None]  # non-blocking: utilisation since the previous call
    assert meter.stop() == pytest.approx(96.0)
    assert calls == [None, None]


def test_bench_limits_equal_the_ac_constants_toml() -> None:
    import tomllib

    with (ROOT / "tests" / "data" / "ac_constants.toml").open("rb") as fh:
        c = tomllib.load(fh)["ac18"]
    assert br.SECTION_P95_LIMIT_S == c["m4_gate_max_p95_s"]
    assert br.REBUILD_LIMITS_S == {256: c["max_cache_preview_256_s"], 512: c["max_cache_full_512_s"]}


def test_enforce_without_headless_render_is_an_error() -> None:
    with pytest.raises(SystemExit, match="headless-render"):
        br.parse_args(["--enforce"])
    assert br.parse_args(["--enforce", "--headless-render"]).enforce


def test_csv_has_lens_provider_and_idle_columns() -> None:
    assert {"lens", "provider", "idle_pct"} <= set(br.CSV_FIELDS)
