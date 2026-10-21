"""Harness math, CLI parsing and the provider interface of scripts/bench_realtime.py.

No wall-clock asserts: timing is exercised only through a fake provider and a fake clock.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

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
    assert (a.lens, a.n, a.repeats, a.headless_render, a.out) == ("LA1131", 512, 30, False, None)
    a = br.parse_args(["--lens", "AL100200G", "--n", "256", "--repeats", "2", "--headless-render", "--out", "x.csv"])
    assert (a.lens, a.n, a.repeats, a.headless_render, a.out) == ("AL100200G", 256, 2, True, Path("x.csv"))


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
    assert [m.name for m in metrics] == ["section", "rebuild_256", "rebuild_512"]
    assert 256 in p.rebuilt and 512 in p.rebuilt
    assert [m.limit_s for m in metrics] == [None, 0.2, 1.0]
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
    assert br.main(["--enforce"]) == 1


def test_csv_output(tmp_path: Path) -> None:
    res = br.PassesResult((br.Stats(3, 0.01, 0.02, 0.03),))
    out = tmp_path / "sub" / "r.csv"
    br.write_csv(out, "LA1131", [br.Metric("section", 512, 3, res, 0.15)], passes=1)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == list(br.CSV_FIELDS)
    row = dict(zip(br.CSV_FIELDS, lines[1].split(","), strict=True))
    assert row["metric"] == "section" and row["n"] == "512" and row["ok"] == "True"
    assert float(row["min_p95_s"]) == pytest.approx(0.02)
    assert float(row["median_p95_s"]) == pytest.approx(0.02) and float(row["max_p95_s"]) == pytest.approx(0.02)
    assert row["stand_in"] == "False"


def test_provider_registry_default() -> None:
    assert "gaussian-asm" in br.PROVIDERS
    assert br.build_parser().get_default("provider") in br.PROVIDERS
