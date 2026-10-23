"""Real-time section benchmark (M4 exit A11).

    uv run python scripts/bench_realtime.py --headless-render --lens LA1131 --n 512

Measures (1) one z-cursor update = ``provider.section(s)`` + pyqtgraph ``ImageItem.setImage`` render
(offscreen) and (2) the cache rebuild. Gate (plan M4 exit): section p95 <= 0.15 s,
rebuild 256² <= 0.2 s, rebuild 512² <= 1.0 s.

Rebuild clocks (A11, ac_constants [perf].rebuild_clock): providers with ``rebuild_clocks(n)`` (``session``) time ONE
512² rebuild after ``set_source`` on a ready session; ``rebuild_256`` = setter call -> first CacheStatus in
{preview_ready, building_full, ready} of that generation,
``rebuild_512`` = setter call -> ready (cumulative).
Other providers keep the old per-size ``rebuild(n)`` timing. ``session-default-beam`` (w0 = ENPD/2) is an info
provider: its rows carry no limit. ``--lens`` is repeatable; the CSV has ``lens``, ``provider`` and ``idle_pct``.
Each metric is run in several passes; the gate is the
median over the passes of the per-pass p95 (the max and the minimum, the noise-rejected best case,
are reported too). The section gate (section + setImage) applies only with ``--headless-render``;
without it ``section`` is reported but not gated. ``--enforce`` (exit 1 on a missed gate) is opt-in.

The section source is a :class:`SectionProvider`. W3 ships a stand-in (ASM propagation of a Gaussian
on N², no lens, no interpolation: its numbers are a lower bound and a PASS is not the M4 verdict;
output rows are flagged ``stand_in``); ``--provider`` defaults to
``field-cache`` (the real ``ENTRYPOINTS['wave_pipeline']`` -> ``FieldCache.at`` path, plan l.514);
``session`` times ``Session.section_at`` as the GUI calls it (two calls per cursor move) and several
providers can be given (``--provider field-cache session``). ``sweep17`` times whole 17-position
z-cursor sweeps from the first to the last surface including the midpoint of every glass gap (the
slow in-glass queries). ``--enforce`` also fails when a gated metric comes from a stand-in provider.
Never run under pytest ``--perf``; the unit tests only cover the harness math and the CLI.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


def _load_gate_limits() -> tuple[float, dict[int, float]]:
    """(section render gate, rebuild gates) from ``tests/data/ac_constants.toml`` [ac18]: no second copy."""
    import tomllib

    path = Path(__file__).resolve().parents[1] / "tests" / "data" / "ac_constants.toml"
    with path.open("rb") as fh:
        c = tomllib.load(fh)["ac18"]
    return float(c["m4_gate_max_p95_s"]), {
        256: float(c["max_cache_preview_256_s"]),
        512: float(c["max_cache_full_512_s"]),
    }


SECTION_P95_LIMIT_S, REBUILD_LIMITS_S = _load_gate_limits()
SWEEP_POINTS = 17
CSV_FIELDS = (
    "metric",
    "lens",
    "n",
    "repeats",
    "passes",
    "p50_s",
    "p95_s",
    "max_s",
    "median_p95_s",
    "max_p95_s",
    "min_p95_s",
    "limit_s",
    "ok",
    "stand_in",
    "provider",
    "idle_pct",
)
PREVIEW_N = 256
PREVIEW_STATES = ("preview_ready", "building_full", "ready")  # [perf].rebuild_clock
REBUILD_TIMEOUT_S = 120.0


# --- timing harness ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stats:
    n: int
    p50: float
    p95: float
    max: float


def percentile(samples: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (numpy's default method), ``q`` in [0, 100]."""
    if not samples:
        raise ValueError("percentile of an empty sample")
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"q must be in [0, 100], got {q}")
    xs = sorted(samples)
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(samples: Sequence[float]) -> Stats:
    return Stats(len(samples), percentile(samples, 50.0), percentile(samples, 95.0), max(samples))


def time_calls(fn: Callable[[], object], repeats: int, warmup: int = 3) -> list[float]:
    """Seconds per call: ``warmup`` untimed calls, then ``repeats`` timed ones."""
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be >= 1 and warmup >= 0")
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


@dataclass(frozen=True)
class PassesResult:
    passes: tuple[Stats, ...]

    @property
    def best(self) -> Stats:
        """The pass with the smallest p95."""
        return min(self.passes, key=lambda s: s.p95)

    @property
    def min_p95(self) -> float:
        return self.best.p95

    @property
    def median_p95(self) -> float:
        """Median over the passes of the per-pass p95: the gated figure."""
        return percentile([s.p95 for s in self.passes], 50.0)

    @property
    def max_p95(self) -> float:
        return max(s.p95 for s in self.passes)


def time_passes(fn: Callable[[], object], repeats: int, passes: int = 3, warmup: int = 3) -> PassesResult:
    """``passes`` independent :func:`time_calls` runs (warm-up only before the first)."""
    if passes < 1:
        raise ValueError("passes must be >= 1")
    stats = [summarize(time_calls(fn, repeats, warmup if i == 0 else 0)) for i in range(passes)]
    return PassesResult(tuple(stats))


def time_rebuild_clocks(
    set_source: Callable[[], int],
    cache_status: Callable[[], object],
    *,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
    poll_s: float = 0.0005,
    timeout_s: float = REBUILD_TIMEOUT_S,
) -> tuple[float, float]:
    """(preview_s, full_s) of one rebuild, both from the setter call (``[perf].rebuild_clock``).

    Statuses of older generations are ignored, so a rebuild is never timed as instantaneous. A session that
    builds once (preview_n == n) reaches ``ready`` first: preview == full."""
    t0 = clock()
    gen = set_source()
    t_preview: float | None = None
    while True:
        st = cache_status()
        now = clock() - t0
        if st.generation >= gen:  # type: ignore[attr-defined]
            state = st.state  # type: ignore[attr-defined]
            if state in ("failed", "cancelled"):
                raise RuntimeError(f"cache build {state}: {st.message}")  # type: ignore[attr-defined]
            if t_preview is None and state in PREVIEW_STATES:
                t_preview = now
            if state == "ready":
                return (now if t_preview is None else t_preview), now
        if now > timeout_s:
            raise TimeoutError(f"cache not ready after {timeout_s:g} s")
        sleep(poll_s)


# --- section provider -------------------------------------------------------------------------


class SectionProvider(Protocol):
    """What the benchmark needs from the wave engine. W4 implements it over ``FieldCache``."""

    def rebuild(self, n: int) -> None:
        """Rebuild the cache at ``n``x``n`` (timed by the rebuild hooks)."""
        ...

    def s_range(self) -> tuple[float, float]: ...

    def section(self, s_mm: float) -> np.ndarray:
        """Real 2-D intensity at ``s_mm`` on the current grid (the ``FieldCache.at`` stand-in)."""
        ...


def resolve_lens(lens: str) -> Path:
    """A file path, or a bare name looked up in ``tests/data/zmx`` then the vendor manifests."""
    from optray.config import data_root, repo_root

    p = Path(lens)
    if p.suffix.lower() == ".zmx" and p.is_file():
        return p
    stem = p.stem if p.suffix.lower() == ".zmx" else lens
    cand = repo_root() / "tests" / "data" / "zmx" / f"{stem}.zmx"
    if cand.is_file():
        return cand
    for vendor in ("thorlabs", "edmundoptics"):
        manifest = data_root() / vendor / "download_manifest.csv"
        if not manifest.is_file():
            continue
        with manifest.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                zp = row.get("ZmxPath") or ""
                if zp and Path(zp).stem.lower() == stem.lower():
                    q = Path(zp)
                    return q if q.is_absolute() else data_root() / q
    raise FileNotFoundError(f"lens {lens!r} not found (path, tests/data/zmx, vendor manifests)")


class GaussianAsmProvider:
    """Stand-in: Gaussian on N^2 at surface 1, ASM-propagated to ``s`` for each query.

    Not the M4 workload: ``rebuild`` is one exp over N^2 and ``section`` is free-space ASM on one array
    (no lens, no interpolation), so its timings are a lower bound."""

    stand_in = True

    def __init__(self, lens: str | Path) -> None:
        from optray.zmx.load import load_zmx

        res = load_zmx(resolve_lens(str(lens)))
        if not res.ok or res.system is None:
            raise ValueError(f"cannot load {lens!r}: {res.message}")
        sys_ = res.system
        surfaces = sys_.surfaces
        self.wl_um = sys_.wavelengths_um[sys_.primary_wl_index]
        self.semi_mm = float(surfaces[1].semi_diameter) if len(surfaces) > 1 else 5.0
        track = sum(s.thickness for s in surfaces[1:-1] if math.isfinite(s.thickness))
        self._range = (0.0, max(float(track), 1.0))
        self._field = None
        self._n = 0

    def rebuild(self, n: int) -> None:
        from optray.contracts.optics_types import IDENTITY_FRAME
        from optray.contracts.wave_types import FIELD_DTYPE, Field

        half = 1.5 * self.semi_mm
        d = 2.0 * half / n
        ax = (np.arange(n) - n // 2) * d
        r2 = ax[None, :] ** 2 + ax[:, None] ** 2
        w = 0.5 * self.semi_mm
        u = np.exp(-r2 / (w * w)).astype(FIELD_DTYPE)
        self._field = Field(u, d, d, self.wl_um, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
        self._n = n

    def s_range(self) -> tuple[float, float]:
        return self._range

    def section(self, s_mm: float) -> np.ndarray:
        from optray.contracts.wave_types import Medium, pilot_from_waist
        from optray.wave.propagators.asm import asm

        f = self._field
        if f is None:
            raise RuntimeError("rebuild() first")
        w = 0.5 * self.semi_mm
        pilot = pilot_from_waist((w, w), (0.0, 0.0), 0.0, 1.0, f.wl0_um, f.frame)
        out = asm(f, pilot, float(s_mm), Medium(1.0, None)).field.u
        return out.real.astype(np.float32) ** 2 + out.imag.astype(np.float32) ** 2


def resolve_wave_pipeline(target: str | None = None) -> Callable[..., object]:
    """``ENTRYPOINTS['wave_pipeline']`` (a ``WavePipelineFactory``), resolved on demand: the module is
    written by a parallel lane, so a missing one is a clear error here, not at import."""
    import importlib

    from optray.contracts.engine_api import ENTRYPOINTS

    target = target or ENTRYPOINTS["wave_pipeline"]
    module, attr = target.split(":")
    try:
        return getattr(importlib.import_module(module), attr)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(f"wave_pipeline entry point {target!r} is not importable: {exc}") from exc


class FieldCacheProvider:
    """The real workload: ``WavePipeline.build_cache`` (``rebuild``) and ``FieldCache.at`` (``section``).

    A laser (M2 = 1, waist before SURF 1) at the lens' primary wavelength, a fixed ``n``x``n`` grid
    (``auto_promote`` off, as in AC-18). ``factory`` is injectable for tests."""

    stand_in = False
    WAIST_S_MM = -50.0  # as in tests/ac/test_ac18_laser_latency.py
    W0_MM = 1.0

    def __init__(self, lens: str | Path, factory: Callable[..., object] | None = None) -> None:
        from optray.contracts.source_imaging_types import LaserSource
        from optray.glass.catalog import default_glass_provider
        from optray.zmx.load import load_zmx

        res = load_zmx(resolve_lens(str(lens)))
        if not res.ok or res.system is None:
            raise ValueError(f"cannot load {lens!r}: {res.message}")
        self._system = res.system
        self._glass = default_glass_provider()
        wl = self._system.wavelengths_um[self._system.primary_wl_index]
        self._source = LaserSource(wl, (self.W0_MM, self.W0_MM), self.WAIST_S_MM, (1.0, 1.0))
        self._factory = factory if factory is not None else resolve_wave_pipeline()
        self._cache = None

    def rebuild(self, n: int) -> None:
        from optray.contracts.wave_types import GRID_N_PREVIEW, GridSpec

        grid = GridSpec(n=n, preview_n=min(GRID_N_PREVIEW, n), auto_promote=False)
        pipeline = self._factory(self._system, self._glass, self._source, grid)
        self._cache = pipeline.build_cache()  # type: ignore[attr-defined]

    def s_range(self) -> tuple[float, float]:
        if self._cache is None:
            raise RuntimeError("rebuild() first")
        return self._cache.s_range()

    def sweep_s(self) -> np.ndarray:
        """First to last surface plus every glass-gap midpoint, within the cache range."""
        first, last, mids = surface_sweep_s(self._system)
        lo, hi = self.s_range()
        return sweep_positions(max(first, lo), min(last, hi), mids)

    def section(self, s_mm: float) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("rebuild() first")
        u = self._cache.at(float(s_mm)).u
        return u.real.astype(np.float32) ** 2 + u.imag.astype(np.float32) ** 2


class SessionProvider:
    """The GUI path: ``Session.section_at`` (session overhead, |u|^2, ideal, medium mask, moments).

    One cursor move costs two calls (section view and profile view each ask for the section), so
    ``section`` makes two. Works with or without a per-generation result cache in the session.
    The beam is the A11 reference laser (M2 = 1, w0 = 1 mm, waist at s = -50 mm) unless ``default_beam``
    keeps the session default (w0 = ENPD/2). ``clock``/``sleep`` are injectable for the unit tests."""

    stand_in = False
    info_only = False
    CALLS_PER_MOVE = 2
    READY_TIMEOUT_S = 120.0
    W0_MM = 1.0
    WAIST_S_MM = -50.0
    W0_SCALES = (0.8, 1.2)  # alternated per rebuild so every setter really changes the source

    def __init__(
        self,
        lens: str | Path,
        factory: Callable[[], object] | None = None,
        *,
        default_beam: bool = False,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if factory is None:
            import importlib

            from optray.contracts.engine_api import ENTRYPOINTS

            module, attr = ENTRYPOINTS["session"].split(":")
            factory = getattr(importlib.import_module(module), attr)
        self._clock = clock
        self._sleep = sleep
        self._session = factory()  # type: ignore[misc]
        res = self._session.open_lens(resolve_lens(str(lens)))  # type: ignore[attr-defined]
        if not res.ok:
            raise ValueError(f"cannot load {lens!r}: {res.message}")
        self._base = self._session.source  # type: ignore[attr-defined]
        if not default_beam:
            self._base = dataclasses.replace(
                self._base, w0_mm=(self.W0_MM, self.W0_MM), waist_s_mm=self.WAIST_S_MM, m2=(1.0, 1.0)
            )
            self._session.set_source(self._base)  # type: ignore[attr-defined]
        self._flips = 0
        self._ready_n = 0

    def _wait_ready(self, gen: int) -> None:
        ses = self._session
        t0 = self._clock()
        while True:
            st = ses.cache_status()  # type: ignore[attr-defined]
            if st.generation >= gen and st.state == "ready":
                return
            if st.generation >= gen and st.state in ("failed", "cancelled"):
                raise RuntimeError(f"cache build {st.state}: {st.message}")
            if self._clock() - t0 > self.READY_TIMEOUT_S:
                raise TimeoutError(f"cache not ready after {self.READY_TIMEOUT_S} s ({st.state})")
            self._sleep(0.0005)

    def rebuild(self, n: int) -> None:
        from optray.contracts.wave_types import GridSpec

        gen = self._session.set_grid(GridSpec(n=n, preview_n=min(PREVIEW_N, n), auto_promote=False))  # type: ignore[attr-defined]
        self._wait_ready(gen)
        self._ready_n = n

    def rebuild_clocks(self, n: int) -> tuple[float, float]:
        """(preview_s, full_s) of one ``n``x``n`` rebuild after ``set_source`` on a ready session."""
        if self._ready_n != n:
            self.rebuild(n)
        scale = self.W0_SCALES[self._flips % len(self.W0_SCALES)]
        self._flips += 1
        w0 = self._base.w0_mm  # type: ignore[attr-defined]
        src = dataclasses.replace(self._base, w0_mm=(w0[0] * scale, w0[1] * scale))
        ses = self._session
        from optray.wave.fft import clear_caches

        clear_caches()  # cold FFT caches before the setter, as the AC-18 clock (kernels of an earlier rebuild are warm)
        return time_rebuild_clocks(
            lambda: ses.set_source(src),  # type: ignore[attr-defined]
            ses.cache_status,  # type: ignore[attr-defined]
            clock=self._clock,
            sleep=self._sleep,
            timeout_s=self.READY_TIMEOUT_S,
        )

    def s_range(self) -> tuple[float, float]:
        return self._session.s_range()  # type: ignore[attr-defined]

    def sweep_s(self) -> np.ndarray:
        first, last, mids = surface_sweep_s(self._session.system)  # type: ignore[attr-defined]
        lo, hi = self.s_range()
        return sweep_positions(max(first, lo), min(last, hi), mids)

    def section(self, s_mm: float) -> np.ndarray:
        res = None
        for _ in range(self.CALLS_PER_MOVE):
            res = self._session.section_at(float(s_mm))  # type: ignore[attr-defined]
        return np.asarray(res.wave, dtype=np.float32)  # type: ignore[union-attr]

    def close(self) -> None:
        close = getattr(self._session, "close", None)
        if close is not None:
            close()


class DefaultBeamSessionProvider(SessionProvider):
    """Info rows for the session default beam (w0 = ENPD/2): never gated (A11)."""

    info_only = True

    def __init__(self, lens: str | Path, factory: Callable[[], object] | None = None) -> None:
        super().__init__(lens, factory, default_beam=True)


PROVIDERS: dict[str, Callable[[str], SectionProvider]] = {
    "gaussian-asm": GaussianAsmProvider,
    "field-cache": FieldCacheProvider,
    "session": SessionProvider,
    "session-default-beam": DefaultBeamSessionProvider,
}


# --- render -----------------------------------------------------------------------------------


class OffscreenRenderer:
    """pyqtgraph ``ImageItem.setImage`` + a widget grab, with ``QT_QPA_PLATFORM=offscreen``."""

    def __init__(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import pyqtgraph as pg
        from PySide6.QtWidgets import QApplication

        self._app = QApplication.instance() or QApplication([])
        self._win = pg.GraphicsLayoutWidget()
        self._win.resize(640, 640)
        self._item = pg.ImageItem()
        self._win.addViewBox().addItem(self._item)
        self._win.show()

    def render(self, img: np.ndarray) -> None:
        self._item.setImage(img, autoLevels=True)
        self._win.grab()


# --- measurement ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Metric:
    name: str
    n: int
    repeats: int
    result: PassesResult
    limit_s: float | None
    stand_in: bool = False
    provider: str = ""
    lens: str = ""

    @property
    def ok(self) -> bool:
        return self.limit_s is None or self.result.median_p95 <= self.limit_s


def sweep_positions(lo: float, hi: float, extra: Sequence[float] = ()) -> np.ndarray:
    """The 17 z-cursor positions: ``extra`` (clipped to [lo, hi]) plus an even fill of [lo, hi]
    including both ends, sorted."""
    ex = [min(max(float(e), lo), hi) for e in extra][: SWEEP_POINTS - 2]
    return np.sort(np.concatenate([np.linspace(lo, hi, SWEEP_POINTS - len(ex)), ex]))


def surface_sweep_s(system: object) -> tuple[float, float, list[float]]:
    """(first surface s, last surface s, midpoint s of every glass gap) of a ``LensSystem``."""
    from optray.geometry.frames import vertex_s_mm

    vs = vertex_s_mm(system)  # type: ignore[arg-type]
    surfaces = system.surfaces  # type: ignore[attr-defined]
    mids = [
        0.5 * (vs[k] + vs[k + 1])
        for k in range(1, len(surfaces) - 1)
        if (surfaces[k].glass_name is not None or surfaces[k].model_glass is not None)
        and math.isfinite(vs[k])
        and math.isfinite(vs[k + 1])
    ]
    return vs[1], vs[-1], mids


def _sweep_of(provider: SectionProvider) -> np.ndarray:
    """Providers that know the lens give ``sweep_s()``; others sweep their whole ``s_range``."""
    fn = getattr(provider, "sweep_s", None)
    return fn() if fn is not None else sweep_positions(*provider.s_range())


def measure_section(
    provider: SectionProvider,
    n: int,
    repeats: int,
    passes: int,
    warmup: int,
    render: Callable[[np.ndarray], None] | None,
    stand_in: bool = False,
) -> Metric:
    provider.rebuild(n)
    zs = _sweep_of(provider)
    state = {"i": 0}

    def step() -> None:
        s = float(zs[state["i"] % len(zs)])
        state["i"] += 1
        img = provider.section(s)
        if render is not None:
            render(img)

    name = "section_render" if render is not None else "section"
    limit = SECTION_P95_LIMIT_S if render is not None else None  # the gate is section + setImage
    return Metric(name, n, repeats, time_passes(step, repeats, passes, warmup), limit, stand_in)


def measure_sweep(
    provider: SectionProvider,
    n: int,
    sweeps: int,
    passes: int,
    warmup: int,
    render: Callable[[np.ndarray], None] | None,
    stand_in: bool = False,
) -> Metric:
    """Per-z latency over ``sweeps`` whole 17-position cursor sweeps (every position equally often)."""
    if sweeps < 1:
        raise ValueError("sweeps must be >= 1")
    m = measure_section(provider, n, sweeps * SWEEP_POINTS, passes, warmup * SWEEP_POINTS, render, stand_in)
    return Metric("sweep17_render" if render is not None else "sweep17", n, sweeps, m.result, m.limit_s, stand_in)


def measure_rebuild(
    provider: SectionProvider, n: int, repeats: int, passes: int, warmup: int, stand_in: bool = False
) -> Metric:
    result = time_passes(lambda: provider.rebuild(n), repeats, passes, warmup)
    return Metric(f"rebuild_{n}", n, repeats, result, REBUILD_LIMITS_S.get(n), stand_in)


def measure_rebuild_clocks(
    provider: SectionProvider, n: int, repeats: int, passes: int, warmup: int, stand_in: bool = False
) -> list[Metric]:
    """``rebuild_256`` (preview clock) and ``rebuild_<n>`` (full clock) from the same rebuilds.

    A grid with ``n <= PREVIEW_N`` builds once, so only the full clock is reported."""
    if repeats < 1 or passes < 1 or warmup < 0:
        raise ValueError("repeats and passes must be >= 1 and warmup >= 0")
    clocks = provider.rebuild_clocks  # type: ignore[attr-defined]
    provider.rebuild(n)
    for _ in range(warmup):
        clocks(n)
    previews, fulls = [], []
    for _ in range(passes):
        samples = [clocks(n) for _ in range(repeats)]
        previews.append(summarize([p for p, _ in samples]))
        fulls.append(summarize([f for _, f in samples]))

    def metric(size: int, stats: list[Stats]) -> Metric:
        return Metric(
            f"rebuild_{size}", size, repeats, PassesResult(tuple(stats)), REBUILD_LIMITS_S.get(size), stand_in
        )

    out = [metric(n, fulls)]
    return out if n <= PREVIEW_N else [metric(PREVIEW_N, previews), *out]


class IdleMeter:
    """Mean CPU idle percentage over the measured run (``nan`` without psutil).

    ``cpu_percent(interval=None)`` reports the utilisation since its previous call, so ``start()`` primes it and
    ``stop()`` returns the mean over the whole run (the CSV ``idle_pct``)."""

    def __init__(self, cpu_percent: Callable[..., float] | None = None) -> None:
        if cpu_percent is None:
            try:
                import psutil

                cpu_percent = psutil.cpu_percent
            except ImportError:
                cpu_percent = None
        self._cpu_percent = cpu_percent

    def start(self) -> None:
        if self._cpu_percent is not None:
            self._cpu_percent(interval=None)

    def stop(self) -> float:
        if self._cpu_percent is None:
            return float("nan")
        return 100.0 - float(self._cpu_percent(interval=None))


def write_csv(path: Path, metrics: Sequence[Metric], passes: int, idle_pct: float = float("nan")) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_FIELDS)
        for m in metrics:
            b = m.result.best
            w.writerow(
                [m.name, m.lens, m.n, m.repeats, passes, f"{b.p50:.6f}", f"{b.p95:.6f}", f"{b.max:.6f}",
                 f"{m.result.median_p95:.6f}", f"{m.result.max_p95:.6f}", f"{m.result.min_p95:.6f}",
                 "" if m.limit_s is None else m.limit_s, m.ok, m.stand_in, m.provider, f"{idle_pct:.2f}"]
            )  # fmt: skip


# --- CLI --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-time section benchmark (A11).")
    p.add_argument("--lens", action="append", help="lens name or .zmx path; repeatable (default LA1131)")
    p.add_argument("--n", type=int, default=512, help="section grid size N (N x N)")
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--sweeps", type=int, default=2, help="17-z sweeps per pass for the sweep17 metric")
    p.add_argument("--passes", type=int, default=3, help="passes; the gate is the median of the per-pass p95")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument(
        "--headless-render",
        action="store_true",
        help="include offscreen ImageItem.setImage in the timing (required for the section gate)",
    )
    p.add_argument("--provider", nargs="+", choices=sorted(PROVIDERS), default=["field-cache"])
    p.add_argument("--out", type=Path, default=None, help="CSV output path")
    p.add_argument("--enforce", action="store_true", help="exit 1 when a gate is missed")
    return p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    args.lens = args.lens or ["LA1131"]
    if args.n < 8 or args.repeats < 1 or args.passes < 1 or args.warmup < 0 or args.sweeps < 1:
        raise SystemExit("--n >= 8, --repeats >= 1, --passes >= 1, --warmup >= 0, --sweeps >= 1 required")
    if args.enforce and not args.headless_render:
        raise SystemExit("--enforce requires --headless-render (the latency gate is section + setImage)")
    return args


def run_provider(args: argparse.Namespace, provider: SectionProvider, label: str, lens: str = "") -> list[Metric]:
    render = OffscreenRenderer().render if args.headless_render else None
    stand_in = bool(getattr(provider, "stand_in", False))
    metrics = [measure_section(provider, args.n, args.repeats, args.passes, args.warmup, render, stand_in)]
    metrics.append(measure_sweep(provider, args.n, args.sweeps, args.passes, args.warmup, render, stand_in))
    if hasattr(provider, "rebuild_clocks"):
        metrics += measure_rebuild_clocks(provider, args.n, args.repeats, args.passes, args.warmup, stand_in)
    else:
        metrics += [
            measure_rebuild(provider, n, args.repeats, args.passes, args.warmup, stand_in)
            for n in sorted(REBUILD_LIMITS_S)
        ]
    if getattr(provider, "info_only", False):
        metrics = [dataclasses.replace(m, limit_s=None) for m in metrics]
    return [dataclasses.replace(m, provider=label, lens=lens) for m in metrics]


def run(args: argparse.Namespace, provider: SectionProvider | None = None) -> list[Metric]:
    if provider is not None:
        return run_provider(args, provider, type(provider).__name__)
    metrics: list[Metric] = []
    for lens in args.lens:
        for name in args.provider:
            prov = PROVIDERS[name](lens)
            try:
                metrics += run_provider(args, prov, name, lens)
            finally:
                close = getattr(prov, "close", None)
                if close is not None:
                    close()
    return metrics


def enforce_failed(metrics: Sequence[Metric]) -> bool:
    """A gated metric missed its limit, or was measured on a stand-in (a stand-in PASS proves nothing)."""
    return any((not m.ok) or (m.limit_s is not None and m.stand_in) for m in metrics)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    meter = IdleMeter()
    meter.start()
    metrics = run(args)
    idle_pct = meter.stop()
    for m in metrics:
        b = m.result.best
        lim = "  (not gated)" if m.limit_s is None else f"  limit {m.limit_s:.3f}  {'PASS' if m.ok else 'FAIL'}"
        tag = "  [stand-in provider: lower bound, not the M4 verdict]" if m.stand_in else ""
        print(
            f"{m.provider:20s} {m.lens:10s} {m.name:16s} n={m.n:4d} p50 {b.p50:.4f}  p95 {b.p95:.4f}  max {b.max:.4f}"
            f"  p95 median {m.result.median_p95:.4f} max {m.result.max_p95:.4f} min {m.result.min_p95:.4f}{lim}{tag}"
        )
    if args.out is not None:
        write_csv(args.out, metrics, args.passes, idle_pct)
    return 1 if args.enforce and enforce_failed(metrics) else 0


if __name__ == "__main__":
    sys.exit(main())
