"""Gaussian-Schell-model wave pipeline (plan M5 laser, A7/R6; ``ENTRYPOINTS["gsm_pipeline"]``, contract v1.9 C6).

``GsmPipeline`` is a ``WavePipelineFactory``. A partially coherent laser (``LaserSource.m2 != (1, 1)``) is the
incoherent sum of Hermite-Gaussian modes of width ``w_b = w0/√M²`` (``sources.laser``).

- ``M² = (1, 1)`` delegates to ``wave_pipeline`` unchanged.
- Otherwise the base ``wave_pipeline`` is built once with ``input_field`` (C1) = the HG00 mode on the input plane
  it reports (``input_plane``). Every other mode is the HG00 field times Hermite polynomials, re-powered to the
  same input power, and goes through the cache's ``replay`` (C2), so all modes share the fundamental's operators,
  routes and grids. Mode fields are made per query (nothing per mode is kept).
- Input window (I5 R1 H1): the pipeline sizes the plane from the source's own coherent beam, so the window source
  is a TEM00 whose radius AT THE INPUT PLANE equals the true GSM radius ``w0·√(1+(M²λz/πw0²)²)`` times
  ``max(1, √((2K−1)/M²))`` (the widest mode), z = distance from the waist to the plane. The power the window
  still cuts is measured per mode on the 1-D profiles against the analytic ``2^(m+n) m! n!`` and reported as
  ``energy_loss`` (``warnings_at``) when it exceeds ``ENERGY_LOSS_WARN_REL``.
- Mode count: at most 4 modes per axis on the preview tier (16 modes = ``MAX_REALTIME_MODES``) and 32 per axis on
  the full tier (1024 = ``MAX_GSM_MODES``); the weights ``p_n ∝ β'^n`` are re-solved for the truncated count so
  the effective M² stays exact. When K modes cannot reach M² (M² > K) the effective M² is lower and an
  ``energy_loss`` note says so; ``max_modes`` further keeps the heaviest modes (renormalised). ``ideal_at`` always
  uses the nominal M².
- ``cache.at(s)`` is the real √I field (``plane`` representation, phase dropped) of ``Σ_m w_m |u_m(s)|²`` on mode
  0's grid; a mode that comes back on another grid goes through ``resample_to_grid`` (C3, square grids only).
  Intensities are added only in the shared axial-chief frame (A5). ``cache.ideal_at(s)`` is the M²-embedded
  Gaussian: the pilot intensity of the w_b basis beam stretched by √M² per axis about the chief pixel.

Gouy phases of the modes are dropped: modes are summed incoherently, so only ``|u_m|²`` matters. The sum is lazy
per query (a small LRU keeps the last planes, a lock serialises queries): ``at(s)`` takes mode 0's ``base.at(s)``
and K²−1 replays, run by ``wave.fft.thread_map`` (the process-wide pool, within the caller's ``fft_threads()``
budget; ``replay_warnings`` are per calling thread, contract v1.11) and summed in mode order, so the sum does not
depend on the thread timing. Up to ``MEMO_MAX_MODES`` modes (the realtime set) keep their input field and a
``PipelineCache.replay`` memo (W6 perf-cache), so a query on a new plane repeats only each mode's own last
transform. The memos of one cache stay within ``GSM_MEMO_MAX_BYTES``; a lighter mode past it replays plainly.
Both are bit-identical to a plain replay.

Cancel: ``build_cache`` raises ``concurrent.futures.CancelledError`` when its ``cancel`` token is set. ``at`` and
``warnings_at`` take a per-query ``cancel`` keyword (I5 re-review N2: the session never sets the build token once
the build has finished) and check it, with the build's token, before every mode (a running mode finishes its
replay); a cancelled query raises ``CancelledError`` and leaves the LRU unchanged.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import CancelledError
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import affine_transform
from scipy.special import eval_hermite

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.glass_types import GlassProvider
from optray.contracts.source_imaging_types import GSM_POWER_CUT, MAX_REALTIME_MODES, LaserSource, Mode, Source
from optray.contracts.wave_types import (
    ENERGY_LOSS_WARN_REL,
    FIELD_DTYPE,
    CancelToken,
    Field,
    FieldCache,
    GridSpec,
    InputPlane,
    PilotState,
    SurfaceModel,
    WavePipeline,
    WaveWarning,
    pilot_from_waist,
)
from optray.contracts.zmx_types import LensSystem
from optray.sources.laser import _axis_mode_count, _axis_weights
from optray.wave.fft import thread_map
from optray.wave.pilot import is_in

LRU_QUERIES = 8  # mode sums of the last planes
IDEAL_SPLINE_ORDER = 3
PREVIEW_MODES_PER_AXIS = 4  # 4 x 4 = MAX_REALTIME_MODES
FULL_MODES_PER_AXIS = 32  # 32 x 32 = MAX_GSM_MODES
MEMO_MAX_MODES = MAX_REALTIME_MODES  # modes that keep a replay memo (its planes cost memory per mode)
GSM_MEMO_MAX_BYTES = 256 * 2**20  # replay memos of one cache (lead, W6); past it the lighter modes replay plainly

F64 = NDArray[np.float64]


def _resolve(key: str) -> Callable[..., object]:
    module, attr = ENTRYPOINTS[key].split(":")
    return cast(Callable[..., object], getattr(importlib.import_module(module), attr))


def _coords(shape: tuple[int, int], dx: float, dy: float) -> tuple[F64, F64]:
    ny, nx = shape
    return (np.arange(nx) - nx // 2)[None, :] * dx, (np.arange(ny) - ny // 2)[:, None] * dy


def _gsm_modes(laser: LaserSource, per_axis_cap: int, max_modes: int | None) -> list[Mode]:
    """HG modes with at most ``per_axis_cap`` per axis and β' re-solved for that count (descending weight order
    along each axis, so mode (0, 0) comes first); ``max_modes`` keeps the heaviest and renormalises."""
    for name, pair in (("M²", laser.m2), ("w0_mm", laser.w0_mm)):
        if not all(math.isfinite(v) for v in pair):
            raise ValueError(f"{name} must be finite, got {pair}")
    if min(laser.m2) < 1.0:
        raise ValueError(f"M² must be >= 1, got {laser.m2}")
    if min(laser.w0_mm) <= 0.0:
        raise ValueError(f"w0_mm must be positive, got {laser.w0_mm}")
    ks = [min(_axis_mode_count(m2, GSM_POWER_CUT), per_axis_cap) for m2 in laser.m2]
    px, py = (_axis_weights(m2, k) for m2, k in zip(laser.m2, ks, strict=True))
    w_b = (laser.w0_mm[0] / math.sqrt(laser.m2[0]), laser.w0_mm[1] / math.sqrt(laser.m2[1]))
    cand = [(wx * wy, m, n) for m, wx in enumerate(px) for n, wy in enumerate(py)]
    if max_modes is not None and len(cand) > max_modes:
        cand = sorted(cand, key=lambda c: -c[0])[:max_modes]  # stable: ties keep (m, n) order
    total = math.fsum(c[0] for c in cand)
    return [Mode(m=m, n=n, weight=w / total, w_b_mm=w_b) for w, m, n in cand]


def _effective_m2(modes: list[Mode]) -> tuple[float, float]:
    return (
        math.fsum(m.weight * (2 * m.m + 1) for m in modes),
        math.fsum(m.weight * (2 * m.n + 1) for m in modes),
    )


def _window_waist(m2: float, w0: float, k: int, wl_mm: float, z: float) -> float:
    """TEM00 waist whose radius at distance ``z`` is the true GSM radius times the widest-mode factor."""
    w_true = w0 * math.sqrt(1.0 + (m2 * wl_mm * z / (math.pi * w0 * w0)) ** 2)
    r = w_true * max(1.0, math.sqrt((2 * k - 1) / m2))
    a = wl_mm * z / math.pi  # w(z)² = w² + a²/w²  ->  w⁴ − r² w² + a² = 0, larger root
    return math.sqrt(0.5 * (r * r + math.sqrt(max(r**4 - 4.0 * a * a, 0.0))))


class GsmPipeline:
    """``WavePipelineFactory`` for a partially coherent laser (module docstring).

    ``pipeline_factory`` (keyword extension, default ``ENTRYPOINTS["wave_pipeline"]``) builds the base pipeline;
    ``max_modes`` keeps only that many heaviest modes on every tier; ``s_end_mm`` (W7, contract v1.14 ``set_s_end``)
    is passed on to every base pipeline (``WavePipeline(..., s_end_mm=)``), so the cache, mode 0 and every mode
    replay, covers the user's z range past the image label; None passes nothing.
    """

    def __init__(
        self,
        system: LensSystem,
        glass: GlassProvider,
        source: Source,
        grid: GridSpec,
        surface_model: SurfaceModel = "ray",
        *,
        input_field: tuple[Field, PilotState] | None = None,
        pipeline_factory: Callable[..., WavePipeline] | None = None,
        max_modes: int | None = None,
        s_end_mm: float | None = None,
    ) -> None:
        if not isinstance(source, LaserSource):
            raise ValueError("GsmPipeline needs a LaserSource")
        if input_field is not None:
            raise ValueError("GsmPipeline builds its own input field (the HG modes)")
        if max_modes is not None and max_modes < 1:
            raise ValueError(f"max_modes must be >= 1, got {max_modes}")
        self.system = system
        self.glass = glass
        self.source = source
        self.grid = grid
        self.surface_model = surface_model
        self.max_modes = max_modes
        self.s_end_mm = s_end_mm
        self._factory = pipeline_factory

    def _make(self, source: Source, input_field: tuple[Field, PilotState] | None = None) -> WavePipeline:
        factory = self._factory or cast(Callable[..., WavePipeline], _resolve("wave_pipeline"))
        kw: dict[str, object] = {} if self.s_end_mm is None else {"s_end_mm": self.s_end_mm}
        if input_field is not None:
            kw["input_field"] = input_field
        return factory(self.system, self.glass, source, self.grid, self.surface_model, **kw)

    def _plane(self, win_src: LaserSource, preview: bool) -> InputPlane:
        return cast(InputPlane, self._make(win_src).input_plane(preview))  # type: ignore[attr-defined]

    def build_cache(self, cancel: CancelToken | None = None, preview: bool = False) -> FieldCache:
        src = self.source
        if src.m2 == (1.0, 1.0):
            return self._make(src).build_cache(cancel, preview)  # type: ignore[return-value]
        modes = _gsm_modes(src, PREVIEW_MODES_PER_AXIS if preview else FULL_MODES_PER_AXIS, self.max_modes)
        build_notes: list[WaveWarning] = []
        eff = _effective_m2(modes)
        if min(e / m for e, m in zip(eff, src.m2, strict=True)) < 1.0 - ENERGY_LOSS_WARN_REL:
            build_notes.append(
                ("energy_loss", f"GSM 모드 {len(modes)}개로 절단: 유효 M² ({eff[0]:.3g}, {eff[1]:.3g}) < 지정 {src.m2}")
            )
        _check(cancel)
        # window source: a TEM00 of the true GSM radius at the input plane (two queries: the plane's s first)
        kx = 1 + max(m.m for m in modes)
        ky = 1 + max(m.n for m in modes)
        wl_mm = src.wl_um * 1e-3
        plane = self._plane(dataclasses.replace(src, m2=(1.0, 1.0)), preview)
        z = abs(src.waist_s_mm - plane.s_mm)
        win_src = dataclasses.replace(
            src,
            w0_mm=(
                _window_waist(src.m2[0], src.w0_mm[0], kx, wl_mm, z),
                _window_waist(src.m2[1], src.w0_mm[1], ky, wl_mm, z),
            ),
            m2=(1.0, 1.0),
        )
        plane = self._plane(win_src, preview)
        pilot = pilot_from_waist(
            modes[0].w_b_mm, (src.waist_s_mm, src.waist_s_mm), plane.s_mm, plane.n, src.wl_um, plane.frame
        )
        field0 = _gauss_mode(plane, pilot)
        _check(cancel)
        base = self._make(win_src, (field0, pilot)).build_cache(cancel, preview)
        return GsmCache(base, modes, field0, pilot, src.m2, build_notes, cancel)  # type: ignore[arg-type]


def _check(cancel: CancelToken | None) -> None:
    if cancel is not None and cancel.is_cancelled():
        raise CancelledError("gsm pipeline cancelled")


def _held_bytes(obj: object, seen: set[int]) -> int:
    """Bytes of every numpy array reachable from ``obj`` through tuples, lists, dicts and dataclasses (``Field``,
    ``PropResult`` and its extras, any future entry type), each array counted once (I6 R1 M1: an in-glass memo entry
    is a ``PropResult``). Other objects (the memo's ``"cache"``) hold nothing of the memo's own."""
    if isinstance(obj, np.ndarray):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(_held_bytes(v, seen) for v in obj.values())
    if isinstance(obj, tuple | list):
        return sum(_held_bytes(v, seen) for v in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return sum(_held_bytes(getattr(obj, f.name), seen) for f in dataclasses.fields(obj))
    return 0


class _Either:
    """``CancelToken`` set when the build's token or the query's own token is."""

    def __init__(self, *tokens: CancelToken | None) -> None:
        self._tokens = [t for t in tokens if t is not None]

    def is_cancelled(self) -> bool:
        return any(t.is_cancelled() for t in self._tokens)


def _gauss_mode(plane: InputPlane, pilot: PilotState) -> Field:
    """HG00 of the basis pilot on the input plane: ``plane`` inside the Rayleigh range, else ``sphere_quad``."""
    x, y = _coords(plane.shape, plane.dx_mm, plane.dy_mm)
    q_inv = np.linalg.inv(np.asarray(pilot.Q))
    quad = x * x * q_inv[0, 0] + x * y * (q_inv[0, 1] + q_inv[1, 0]) + y * y * q_inv[1, 1]
    k0 = pilot.k0_per_mm
    if is_in(pilot):
        u, rep, ref_q = np.exp(-0.5j * k0 * quad), "plane", None
    else:
        u, rep, ref_q = np.exp(0.5 * k0 * quad.imag), "sphere_quad", np.asarray(pilot.Q)
    return Field(
        u.astype(FIELD_DTYPE),
        plane.dx_mm,
        plane.dy_mm,
        pilot.wl0_um,
        plane.n,
        plane.s_mm,
        rep,  # type: ignore[arg-type]
        ref_q,
        None,
        plane.frame,
    )


class GsmCache:
    """``FieldCache`` of a GSM build (module docstring); ``base`` is the cache of mode 0."""

    def __init__(
        self,
        base: FieldCache,
        modes: list[Mode],
        field0: Field,
        pilot: PilotState,
        m2: tuple[float, float],
        build_notes: list[WaveWarning] | None = None,
        cancel: CancelToken | None = None,
    ) -> None:
        self.base = base
        self.field0, self.pilot0 = field0, pilot
        self.modes = modes
        self.m2 = m2
        self.is_preview = base.is_preview
        self._cancel = cancel
        self._lock = threading.RLock()
        self._memos: dict[int, tuple[Field, dict]] = {}  # mode index -> (its input field, the base's replay memo)
        self._plain: set[int] = set()  # modes past GSM_MEMO_MAX_BYTES: plain replays from then on
        # one replay per memo at a time (the PipelineCache.replay(memo=) contract): a cancelled query's still-running
        # mode task keeps its mode's lock, so the next query's task for that mode waits for it (I6 R1 L2). Lock order:
        # self._lock (the RLock) may be held when a mode lock is taken (_sum -> _trim_memos), never the reverse; a mode
        # task holds its mode lock only inside _replay_mode, which never takes the RLock, so no cycle can form.
        self._memo_locks = {k: threading.Lock() for k in range(1, len(modes))}
        replay = getattr(base, "replay", None)
        self._memo_ok = (
            len(modes) <= MEMO_MAX_MODES
            and replay is not None
            and "memo" in inspect.signature(replay).parameters  # PipelineCache.replay(..., *, memo=) (W6 perf-cache)
        )
        self._lru: OrderedDict[float, tuple[Field, list[WaveWarning]]] = OrderedDict()
        # 1-D Hermite profiles of the input plane: the sampled power of H_m(√2 x/w) g(x) against its analytic value
        b = np.linalg.inv(np.asarray(pilot.Q)).imag
        ny, nx = field0.u.shape
        self._wx = math.sqrt(-2.0 / (pilot.k0_per_mm * b[0, 0]))
        self._wy = math.sqrt(-2.0 / (pilot.k0_per_mm * b[1, 1]))
        self._tx = math.sqrt(2.0) * (np.arange(nx) - nx // 2) * field0.dx / self._wx
        self._ty = math.sqrt(2.0) * (np.arange(ny) - ny // 2) * field0.dy / self._wy
        gx2 = np.abs(field0.u[ny // 2, :]).astype(np.float64) ** 2
        gy2 = np.abs(field0.u[:, nx // 2]).astype(np.float64) ** 2
        self._rx = {m: self._ratio(m, self._tx, gx2) for m in {mode.m for mode in modes}}
        self._ry = {n: self._ratio(n, self._ty, gy2) for n in {mode.n for mode in modes}}
        short = math.fsum(
            mode.weight * (1.0 - self._rx[mode.m] * self._ry[mode.n] / self._analytic(mode)) for mode in modes
        )
        self.build_notes = list(build_notes or [])
        if short > ENERGY_LOSS_WARN_REL:
            self.build_notes.append(("energy_loss", f"입력면 창이 GSM 모드 전력의 {100 * short:.1f}%를 잘라냄"))

    @staticmethod
    def _ratio(order: int, t: F64, g2: F64) -> float:
        """Sampled ∫H_order² g² / ∫g² along one axis (analytic value 2^order · order! when nothing is cut)."""
        return float(np.sum(eval_hermite(order, t) ** 2 * g2) / np.sum(g2))

    @staticmethod
    def _analytic(mode: Mode) -> float:
        return 2.0 ** (mode.m + mode.n) * math.factorial(mode.m) * math.factorial(mode.n)

    def _mode_field(self, mode: Mode) -> Field:
        """HG_mn on the input plane: HG00 times ``H_m H_n`` (separable), re-powered to HG00's sampled power."""
        if mode.m == 0 and mode.n == 0:
            return self.field0
        poly = eval_hermite(mode.n, self._ty)[:, None] * eval_hermite(mode.m, self._tx)[None, :]
        scale = 1.0 / math.sqrt(self._rx[mode.m] * self._ry[mode.n])
        return dataclasses.replace(self.field0, u=(self.field0.u * (poly * scale)).astype(FIELD_DTYPE))

    # --- FieldCache -------------------------------------------------------------------------------------

    def _intensity(self, f: Field, ref: Field) -> F64:
        """|f|² on ``ref``'s grid; another grid goes through ``resample_to_grid`` (C3)."""
        inten = np.abs(f.u.astype(np.complex128)) ** 2
        if (
            f.u.shape == ref.u.shape
            and math.isclose(f.dx, ref.dx, rel_tol=1e-9)
            and math.isclose(f.dy, ref.dy, rel_tol=1e-9)
        ):
            return inten
        ny, nx = ref.u.shape
        if ny != nx:
            raise ValueError(f"a replayed mode is off mode 0's non-square grid {ref.u.shape}; cannot resample")
        target = GridSpec(n=nx, preview_n=nx, n_max=nx, dx_mm=ref.dx, dy_mm=ref.dy)
        resample = cast(Callable[..., object], _resolve("resample_to_grid"))
        return np.asarray(resample(inten, target, src_dx_mm=f.dx, src_dy_mm=f.dy), dtype=np.float64)

    def _replay_mode(self, k: int, mode: Mode, s_mm: float, stop: _Either) -> tuple[Field, list[WaveWarning]]:
        """Mode ``k`` at ``s_mm`` by replay (a pool task; ``replay_warnings`` are the calling thread's, v1.11). Up
        to ``MEMO_MAX_MODES`` modes keep their input field and the base's replay memo, so a new plane costs the
        target piece's own transform only (bit-identical to a plain replay). One task per mode memo at a time, as the
        memo wants: queries are serialised, and the mode's lock also holds off a task a cancelled query left running."""
        _check(stop)
        if not self._memo_ok or k in self._plain:
            f = self.base.replay(self._mode_field(mode), s_mm)  # type: ignore[attr-defined]
        else:
            with self._memo_locks[k]:
                # trimmed while this task waited for the lock (a cancelled query's leftover, W7 L7)
                if k in self._plain:
                    f = self.base.replay(self._mode_field(mode), s_mm)  # type: ignore[attr-defined]
                else:
                    entry = self._memos.get(k)
                    if entry is None:
                        entry = self._memos[k] = (self._mode_field(mode), {})
                    f = self.base.replay(entry[0], s_mm, memo=entry[1])  # type: ignore[attr-defined]
        return f, self.base.replay_warnings()  # type: ignore[attr-defined]

    def _mode_intensity(
        self, k: int, mode: Mode, s_mm: float, stop: _Either, f0: Field
    ) -> tuple[F64, list[WaveWarning]]:
        """Mode ``k``'s ``|u|²`` on mode 0's grid (:meth:`_intensity`) and its replay warnings, in the pool task: a mode
        that comes back on another grid is resampled there, not serially after the pool (drain #6: 13-17 ms per mode
        past the image label)."""
        f, warnings = self._replay_mode(k, mode, s_mm, stop)
        return self._intensity(f, f0), warnings

    def _sum(self, s_mm: float, cancel: CancelToken | None = None) -> tuple[Field, list[WaveWarning]]:
        with self._lock:
            hit = self._lru.get(s_mm)
            if hit is not None:
                self._lru.move_to_end(s_mm)
                return hit
            stop = _Either(self._cancel, cancel)
            _check(stop)
            # first: every replay reads it as its landing grid (LRU); the query's tokens reach its polls (W7 R2-L1)
            f0 = self.base.at(s_mm, cancel=stop)
            modes = list(enumerate(self.modes[1:], 1))
            replays = thread_map(lambda km: self._mode_intensity(km[0], km[1], s_mm, stop, f0), modes)
            total = self.modes[0].weight * np.abs(f0.u.astype(np.complex128)) ** 2
            replay_warnings: list[WaveWarning] = []
            for (_, mode), (inten, warnings) in zip(
                modes, replays, strict=True
            ):  # summed in mode order (bit-identical)
                replay_warnings.extend(warnings)
                total += mode.weight * inten
            self._trim_memos()
            out = dataclasses.replace(
                f0, u=np.sqrt(total).astype(FIELD_DTYPE), representation="plane", ref_Q=None, ref_R=None
            )
            warnings = list(dict.fromkeys(replay_warnings))
            self._lru[s_mm] = (out, warnings)
            while len(self._lru) > LRU_QUERIES:
                self._lru.popitem(last=False)
            return out, warnings

    def memo_bytes(self) -> int:
        """Bytes the kept replay memos hold (their mode input fields and stored planes)."""
        return sum(_held_bytes((field, memo), set()) for field, memo in self._memos.values())

    def _trim_memos(self) -> None:
        """Keep the memos of the heaviest modes within ``GSM_MEMO_MAX_BYTES`` (modes in weight order, mode 1 first);
        a mode past it drops its memo and replays plainly from then on (the same bits, more time)."""
        total = 0
        for k in sorted(self._memos):
            with self._memo_locks[k]:  # not while a cancelled query's leftover task still uses it
                field, memo = self._memos[k]
                total += _held_bytes((field, memo), set())
                if total > GSM_MEMO_MAX_BYTES:
                    del self._memos[k]
                    self._plain.add(k)

    def at(self, s_mm: float, *, cancel: CancelToken | None = None) -> Field:
        """The mode sum at ``s_mm``; ``cancel`` (keyword extension, I5 re-review N2) is this query's own token,
        checked with the build's before every mode and polled with it inside mode 0's ``base.at`` (W7 R2-L1: a new
        in-glass plane stops in its a2 element entry or hop; the mode replays run frozen transforms and poll nothing)
        (``CancelledError``; neither LRU keeps anything of it)."""
        return self._sum(s_mm, cancel)[0]

    def warnings_at(self, s_mm: float, *, cancel: CancelToken | None = None) -> list[WaveWarning]:
        merged = list(self.base.warnings_at(s_mm, cancel=_Either(self._cancel, cancel)))
        for w in [*self._sum(s_mm, cancel)[1], *self.build_notes]:
            if w not in merged:
                merged.append(w)
        return merged

    def medium_mask(self, s_mm: float) -> NDArray[np.bool_]:
        return self.base.medium_mask(s_mm)

    def ideal_at(self, s_mm: float) -> F64:
        """The pilot (w_b) intensity stretched by √M² per axis about the chief pixel, power kept."""
        pilot_i = np.asarray(self.base.ideal_at(s_mm), dtype=np.float64)
        ny, nx = pilot_i.shape
        cy, cx = ny // 2, nx // 2
        sy, sx = 1.0 / math.sqrt(self.m2[1]), 1.0 / math.sqrt(self.m2[0])
        # output pixel o samples the pilot at c + (o − c)/√M² per axis: a diagonal affine map, no coordinate arrays
        # (W6, lead-approved: the map_coordinates form to ~1e-15 of the peak, 29 vs 40 ms at 512²)
        stretched = affine_transform(
            pilot_i, (sy, sx), offset=(cy - cy * sy, cx - cx * sx), order=IDEAL_SPLINE_ORDER, mode="nearest"
        )
        out = np.clip(stretched, 0.0, None)
        total = float(out.sum())
        return out * (float(pilot_i.sum()) / total) if total > 0.0 else out

    def s_range(self) -> tuple[float, float]:
        return self.base.s_range()
