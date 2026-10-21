"""Engine/session API used by the GUI (contract v0).

Implements plan §4A.3 ``SessionProtocol`` (the GUI talks only to this; W0-mock's
``MockSession`` and W4's ``engine/session.py`` implement it), §2.3(c) realtime
strategy (one-transform z queries, preview-then-full cache rebuild, generation
ids, cancel tokens, progressive LED/mask accumulation), and the GUI-facing
results of AC-7, 11, 12, 18, 19, 20, 22 and 23.

Threading: session methods are called from the GUI thread and return quickly;
heavy work runs on ``engine/scheduler.py``'s executor. Callbacks are invoked on
worker threads; GUI adapters re-emit them as Qt signals. Only the newest
generation is computed; results of older generations are dropped.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from optray.contracts.glass_types import GlassProvider, MatchType
from optray.contracts.optics_types import Cardinal, Frame
from optray.contracts.source_imaging_types import ABBE_POINTS_DEFAULT, Mask, Source
from optray.contracts.wave_types import GridSpec, SurfaceModel, WavePipeline
from optray.contracts.zmx_types import LensSystem, LoadResult, SurfaceKind

Generation = int

CacheState = Literal["idle", "building_preview", "preview_ready", "building_full", "ready", "failed", "cancelled"]
ProgressKind = Literal["cache", "led", "mask"]

HEARTBEAT_S = 0.020  # progressive updates are emitted at least this often (AC-19 max gap ≤ 100 ms)
CANCEL_DEADLINE_S = 1.0  # AC-19


@dataclass(frozen=True)
class CacheStatus:
    generation: Generation
    state: CacheState
    message: str = ""
    elapsed_s: float = 0.0


@dataclass(eq=False)
class ProgressUpdate:
    kind: ProgressKind
    generation: Generation
    progress: float  # monotonic in [0, 1]
    n_done: int
    n_total: int
    image: NDArray[np.float64] | None  # current intensity estimate (None for heartbeat-only updates)
    dx_mm: float
    dy_mm: float
    is_preview: bool
    done: bool
    cancelled: bool = False
    message: str = ""


CacheCallback = Callable[[CacheStatus], None]
ProgressCallback = Callable[[ProgressUpdate], None]


@dataclass(frozen=True)
class SourceDefaults:
    """Values taken from the ZMX when a lens is opened (AC-22). Reset only on re-open."""

    wl_um: float  # primary active wavelength (PWAV)
    object_distance_mm: float  # SURF 0 DISZ, math.inf for an object at infinity
    beam_diameter_mm: float | None  # ENPD


@dataclass(frozen=True)
class ParaxialSummary:
    wl_um: float
    cardinal_x: Cardinal
    cardinal_y: Cardinal
    object_distance_mm: float  # from SURF 1 vertex (V1)
    image_s_mm: float  # paraxial image position on the unfolded axis (via H, H′)
    magnification: float


@dataclass(eq=False)
class SectionResult:
    """Wave and ideal (ABCD/Gaussian q) sections at the same s, on the same grid (AC-11)."""

    s_mm: float
    generation: Generation
    wave: NDArray[np.float64]  # intensity (ny, nx)
    ideal: NDArray[np.float64]  # ideal intensity, same grid
    medium_mask: NDArray[np.bool_]
    dx_mm: float
    dy_mm: float
    frame: Frame
    radius_wave_mm: tuple[float, float]  # ISO 11146 (x, y)
    radius_ideal_mm: tuple[float, float]
    is_preview: bool
    warnings: tuple[str, ...] = ()  # proxy glass, near-caustic, Nyquist, NA > 0.5 badges


@dataclass(eq=False)
class SurfaceOutline:
    index: int
    points: NDArray[np.float64]  # (M, 3) global, sag profile in the meridional plane


@dataclass(eq=False)
class SideViewData:
    outlines: tuple[SurfaceOutline, ...]
    vertex_frames: tuple[Frame, ...]  # surface_frames() result
    vertex_s_mm: tuple[float, ...]  # unfolded path coordinate of each vertex (Σ|DISZ|)
    ray_paths: NDArray[np.float64]  # (K, n+1, 3) global polylines, NaN after failure
    ray_valid: NDArray[np.bool_]  # (K,)
    s_range: tuple[float, float]


@dataclass(frozen=True)
class LensDataRow:
    index: int
    kind: SurfaceKind
    radius_mm: float  # math.inf for flat
    thickness_mm: float
    glass: str | None
    match_type: MatchType | None
    n_primary: float | None
    semi_diameter_mm: float
    conic: float
    is_stop: bool


@dataclass(eq=False)
class LensDataView:
    rows: tuple[LensDataRow, ...]
    paraxial: ParaxialSummary
    element_matrices_e1: tuple[tuple[str, NDArray[np.float64]], ...]  # Mondal [y, θ] form for display
    warnings: tuple[str, ...] = ()


class WavePipelineFactory(Protocol):
    """Constructor signature of ``wave/pipeline.WavePipeline``."""

    def __call__(
        self,
        system: LensSystem,
        glass: GlassProvider,
        source: Source,
        grid: GridSpec,
        surface_model: SurfaceModel = "ray",
    ) -> WavePipeline: ...


@runtime_checkable
class SessionProtocol(Protocol):
    """Everything the GUI calls. Setters bump and return the generation and schedule a cache
    rebuild (256² preview ≤ 0.2 s, then 512² ≤ 1.0 s)."""

    @property
    def system(self) -> LensSystem | None: ...

    @property
    def source(self) -> Source | None: ...

    @property
    def generation(self) -> Generation: ...

    def open_lens(self, path: Path) -> LoadResult:
        """Load a ZMX and reset source, object distance and wavelength to its defaults."""
        ...

    def set_system(self, system: LensSystem) -> Generation:
        """Use an already-built system (e.g. ``build_system`` lenses in tests)."""
        ...

    def zmx_defaults(self) -> SourceDefaults | None: ...

    def set_source(self, source: Source) -> Generation: ...

    def set_object_distance(self, distance_mm: float) -> Generation:
        """Object distance from V1 (mm; math.inf allowed)."""
        ...

    def set_grid(self, grid: GridSpec) -> Generation: ...

    def set_surface_model(self, model: SurfaceModel) -> Generation: ...

    def rebuild_cache(self, on_status: CacheCallback | None = None) -> Generation: ...

    def cache_status(self) -> CacheStatus: ...

    def s_range(self) -> tuple[float, float]: ...

    def section_at(self, s_mm: float) -> SectionResult:
        """Laser path: one transform from the cache (p95 ≤ 0.2 s incl. render, AC-18/23)."""
        ...

    def side_view(self, n_rays: int = 11) -> SideViewData: ...

    def lens_data(self) -> LensDataView: ...

    def paraxial(self) -> ParaxialSummary: ...

    def start_led_section(self, s_mm: float, on_progress: ProgressCallback) -> Generation:
        """Progressive LED section: 256²·1 patch·1 λ preview, then 512²·3×3·9 λ."""
        ...

    def start_mask_imaging(
        self,
        mask: Mask,
        out_s_mm: float,
        on_progress: ProgressCallback,
        *,
        n_points: int = ABBE_POINTS_DEFAULT,
    ) -> Generation:
        """Progressive Abbe mask imaging (first preview ≤ 0.2 s, done ≤ 30 s, AC-19)."""
        ...

    def cancel(self, generation: Generation | None = None) -> None:
        """Cancel one generation's background work, or all when None (≤ 1 s)."""
        ...

    def close(self) -> None: ...
