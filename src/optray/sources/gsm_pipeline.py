"""Gaussian-Schell-model wave pipeline (plan M5 laser, A7/R6; ``ENTRYPOINTS["gsm_pipeline"]``, contract v1.9 C6).

``GsmPipeline`` is a ``WavePipelineFactory``. A partially coherent laser (``LaserSource.m2 != (1, 1)``) is the
incoherent sum of Hermite-Gaussian modes of width ``w_b = w0/√M²`` (``sources.laser.gsm_modes``).

- ``M² = (1, 1)`` delegates to ``wave_pipeline`` unchanged.
- Otherwise the base ``wave_pipeline`` is built once with ``input_field`` (C1) = the HG00 mode on the input plane
  it reports (``input_plane``), the plane window being sized for the whole M²-embedded beam. Every other mode is
  the HG00 field times Hermite polynomials, re-powered to the same input power, and goes through the cache's
  ``replay`` (C2), so all modes share the fundamental's operators, routes and grids.
- ``cache.at(s)`` is the real √I field (``plane`` representation, phase dropped) of ``Σ_m w_m |u_m(s)|²`` on mode
  0's grid (a mode whose grid differs goes through ``resample_to_grid``, C3). Intensities are added only in the
  shared axial-chief frame (A5). ``cache.ideal_at(s)`` is the M²-embedded Gaussian: the pilot intensity of the
  w_b basis beam stretched by √M² per axis about the chief pixel, renormalised to the pilot's power.
- The preview tier keeps the ``MAX_REALTIME_MODES`` heaviest modes (renormalised).

Gouy phases of the modes are dropped: modes are summed incoherently, so only ``|u_m|²`` matters. Mode sums are
evaluated lazily per query (a small LRU keeps the last planes), so the cost of ``at(s)`` is one replay per mode.
``build_cache`` raises ``concurrent.futures.CancelledError`` when ``cancel`` is set between modes' setup steps.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import CancelledError
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates
from scipy.special import eval_hermite

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.glass_types import GlassProvider
from optray.contracts.source_imaging_types import MAX_REALTIME_MODES, LaserSource, Mode, Source
from optray.contracts.wave_types import (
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
from optray.sources.laser import gsm_modes_truncated
from optray.wave.pilot import is_in

LRU_QUERIES = 8  # mode sums of the last planes
IDEAL_SPLINE_ORDER = 3

F64 = NDArray[np.float64]


def _resolve(key: str) -> Callable[..., object]:
    module, attr = ENTRYPOINTS[key].split(":")
    return cast(Callable[..., object], getattr(importlib.import_module(module), attr))


def _coords(shape: tuple[int, int], dx: float, dy: float) -> tuple[F64, F64]:
    ny, nx = shape
    return (np.arange(nx) - nx // 2)[None, :] * dx, (np.arange(ny) - ny // 2)[:, None] * dy


def _power(u: NDArray[np.complex64], dx: float, dy: float) -> float:
    return float(np.sum(np.abs(u) ** 2, dtype=np.float64)) * dx * dy


class GsmPipeline:
    """``WavePipelineFactory`` for a partially coherent laser (module docstring).

    ``pipeline_factory`` (keyword extension, default ``ENTRYPOINTS["wave_pipeline"]``) builds the base pipeline;
    ``max_modes`` caps the mode count on every tier (the preview tier is capped at ``MAX_REALTIME_MODES``).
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
    ) -> None:
        if not isinstance(source, LaserSource):
            raise ValueError("GsmPipeline needs a LaserSource")
        if input_field is not None:
            raise ValueError("GsmPipeline builds its own input field (the HG modes)")
        self.system = system
        self.glass = glass
        self.source = source
        self.grid = grid
        self.surface_model = surface_model
        self.max_modes = max_modes
        self._factory = pipeline_factory

    def _make(self, source: Source, input_field: tuple[Field, PilotState] | None = None) -> WavePipeline:
        factory = self._factory or cast(Callable[..., WavePipeline], _resolve("wave_pipeline"))
        if input_field is None:
            return factory(self.system, self.glass, source, self.grid, self.surface_model)
        return factory(self.system, self.glass, source, self.grid, self.surface_model, input_field=input_field)

    def build_cache(self, cancel: CancelToken | None = None, preview: bool = False) -> FieldCache:
        src = self.source
        if src.m2 == (1.0, 1.0):
            return self._make(src).build_cache(cancel, preview)  # type: ignore[return-value]
        cap = MAX_REALTIME_MODES if preview else None
        if self.max_modes is not None:
            cap = self.max_modes if cap is None else min(cap, self.max_modes)
        modes, _ = gsm_modes_truncated(src, max_modes=cap)
        if cancel is not None and cancel.is_cancelled():
            raise CancelledError("gsm pipeline build cancelled")
        # plane window for the whole M²-embedded beam: the true waist widened by √M² per axis
        win_src = dataclasses.replace(
            src,
            w0_mm=(src.w0_mm[0] * math.sqrt(src.m2[0]), src.w0_mm[1] * math.sqrt(src.m2[1])),
            m2=(1.0, 1.0),
        )
        plane = cast(InputPlane, self._make(win_src).input_plane(preview))  # type: ignore[attr-defined]
        w_b = modes[0].w_b_mm
        pilot = pilot_from_waist(w_b, (src.waist_s_mm, src.waist_s_mm), plane.s_mm, plane.n, src.wl_um, plane.frame)
        field0 = _gauss_mode(plane, pilot)
        if cancel is not None and cancel.is_cancelled():
            raise CancelledError("gsm pipeline build cancelled")
        base = self._make(win_src, (field0, pilot)).build_cache(cancel, preview)
        return GsmCache(base, modes, field0, pilot, src.m2)  # type: ignore[arg-type]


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


def _mode_field(field0: Field, pilot: PilotState, mode: Mode) -> Field:
    """HG_mn on the input plane: the HG00 field times ``H_m(√2 x/w_x) H_n(√2 y/w_y)``, re-powered to HG00's power."""
    if mode.m == 0 and mode.n == 0:
        return field0
    b = np.linalg.inv(np.asarray(pilot.Q)).imag
    wx = math.sqrt(-2.0 / (pilot.k0_per_mm * b[0, 0]))
    wy = math.sqrt(-2.0 / (pilot.k0_per_mm * b[1, 1]))
    x, y = _coords(field0.u.shape, field0.dx, field0.dy)
    poly = eval_hermite(mode.m, math.sqrt(2.0) * x / wx) * eval_hermite(mode.n, math.sqrt(2.0) * y / wy)
    u = field0.u * poly
    scale = math.sqrt(_power(field0.u, field0.dx, field0.dy) / _power(u, field0.dx, field0.dy))
    return dataclasses.replace(field0, u=(u * scale).astype(FIELD_DTYPE))


class GsmCache:
    """``FieldCache`` of a GSM build (module docstring); ``base`` is the cache of mode 0."""

    def __init__(
        self,
        base: FieldCache,
        modes: list[Mode],
        field0: Field,
        pilot: PilotState,
        m2: tuple[float, float],
    ) -> None:
        self.base = base
        self.field0, self.pilot0 = field0, pilot
        self.modes = modes
        self.m2 = m2
        self.is_preview = base.is_preview
        self._fields = [_mode_field(field0, pilot, mode) for mode in modes[1:]]
        self._lru: OrderedDict[float, tuple[Field, list[WaveWarning]]] = OrderedDict()

    # --- FieldCache -------------------------------------------------------------------------------------

    def _sum(self, s_mm: float) -> tuple[Field, list[WaveWarning]]:
        hit = self._lru.get(s_mm)
        if hit is not None:
            self._lru.move_to_end(s_mm)
            return hit
        f0 = self.base.at(s_mm)
        total = self.modes[0].weight * np.abs(f0.u.astype(np.complex128)) ** 2
        replay_warnings: list[WaveWarning] = []
        for mode, field_in in zip(self.modes[1:], self._fields, strict=True):
            f = self.base.replay(field_in, s_mm)  # type: ignore[attr-defined]
            replay_warnings.extend(self.base.replay_warnings())  # type: ignore[attr-defined]
            total += mode.weight * self._on_grid(f, f0)
        out = dataclasses.replace(
            f0, u=np.sqrt(total).astype(FIELD_DTYPE), representation="plane", ref_Q=None, ref_R=None
        )
        seen: set[WaveWarning] = set()
        warnings = [w for w in replay_warnings if not (w in seen or seen.add(w))]
        self._lru[s_mm] = (out, warnings)
        while len(self._lru) > LRU_QUERIES:
            self._lru.popitem(last=False)
        return out, warnings

    @staticmethod
    def _on_grid(f: Field, ref: Field) -> F64:
        """|f|² on ``ref``'s grid (identical grid: no resampling)."""
        inten = np.abs(f.u.astype(np.complex128)) ** 2
        same = (
            f.u.shape == ref.u.shape
            and math.isclose(f.dx, ref.dx, rel_tol=1e-9)
            and math.isclose(f.dy, ref.dy, rel_tol=1e-9)
        )
        if same:
            return inten
        ny, nx = ref.u.shape
        if ny != nx:
            raise ValueError(f"mode grid {f.u.shape} differs from mode 0's non-square grid {ref.u.shape}")
        target = GridSpec(n=nx, preview_n=nx, n_max=nx, dx_mm=ref.dx, dy_mm=ref.dy)
        resample = cast(Callable[..., object], _resolve("resample_to_grid"))
        out = resample(inten, target)
        return np.asarray(out, dtype=np.float64)

    def at(self, s_mm: float) -> Field:
        return self._sum(s_mm)[0]

    def warnings_at(self, s_mm: float) -> list[WaveWarning]:
        merged = list(self.base.warnings_at(s_mm))
        for w in self._sum(s_mm)[1]:
            if w not in merged:
                merged.append(w)
        return merged

    def medium_mask(self, s_mm: float) -> NDArray[np.bool_]:
        return self.base.medium_mask(s_mm)

    def ideal_at(self, s_mm: float) -> F64:
        """The pilot (w_b) intensity stretched by √M² per axis about the chief pixel, power kept."""
        pilot_i = np.asarray(self.base.ideal_at(s_mm), dtype=np.float64)
        ny, nx = pilot_i.shape
        row, col = np.mgrid[0:ny, 0:nx].astype(np.float64)
        cy, cx = ny // 2, nx // 2
        src = (cy + (row - cy) / math.sqrt(self.m2[1]), cx + (col - cx) / math.sqrt(self.m2[0]))
        out = np.clip(map_coordinates(pilot_i, src, order=IDEAL_SPLINE_ORDER, mode="nearest"), 0.0, None)
        total = float(out.sum())
        return out * (float(pilot_i.sum()) / total) if total > 0.0 else out

    def s_range(self) -> tuple[float, float]:
        return self.base.s_range()
