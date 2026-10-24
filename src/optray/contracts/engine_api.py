"""Engine/session API used by the GUI, lens index and entry points (contract v1).

Implements plan §4A.3 ``SessionProtocol`` (the GUI talks only to this; W0-mock's
``MockSession`` and W4's ``engine/session.py`` implement it), §2.3(c) realtime
strategy (one-transform z queries, preview-then-full cache rebuild, generation
ids, cancel tokens, progressive LED/mask accumulation), the GUI-facing results
of AC-7, 11, 12, 18, 19, 20, 22 and 23, and I0 decisions D12, D19, F-gui-1..14,
F-mock-3..7, F-asm-10 and V6.5/V6.6.

Units: mm, µm. The display axis is the unfolded chief-ray coordinate s (D19:
0 at the SURF 1 vertex, negative upstream); ``h`` is the transverse coordinate
in the chief-ray frame.

Threading: session methods are called from the GUI thread and return quickly;
heavy work runs on ``engine/scheduler.py``'s executor. Callbacks are invoked on
worker threads; GUI adapters re-emit them as Qt signals.

Generations (F-mock-6/7): every setter and ``rebuild_cache`` bumps the
generation, returns the new one and cancels all background jobs of older
generations. ``start_led_section``/``start_mask_imaging`` return the current
generation without bumping it; a new LED job cancels only the previous LED job
and a new mask job only the previous mask job. ``cancel(None)`` cancels
everything. Results carry their generation; the GUI drops older ones.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from optray.contracts.glass_types import GlassProvider, MatchType
from optray.contracts.optics_types import Cardinal, Frame
from optray.contracts.source_imaging_types import ABBE_POINTS_DEFAULT, Mask, Source
from optray.contracts.wave_types import (
    Field,
    GridSpec,
    PilotState,
    SurfaceModel,
    WavePipeline,
    WaveWarning,
)
from optray.contracts.zmx_types import LensSystem, LoadResult, SurfaceKind

Generation = int
"""Strictly increasing for the lifetime of a session object, including across ``open_lens``;
it never resets. Widgets rely on this to drop stale results."""

CacheState = Literal["idle", "building_preview", "preview_ready", "building_full", "ready", "failed", "cancelled"]
ProgressKind = Literal["cache", "led", "mask"]
SectionTier = Literal["auto", "preview", "full"]
SideViewPlane = Literal["yz", "xz"]
FanKind = Literal["meridional", "full"]

HEARTBEAT_S = 0.020  # progressive updates are emitted at least this often (AC-19 max gap ≤ 100 ms)
CANCEL_DEADLINE_S = 1.0  # AC-19
OUTLINE_SAMPLES = 65  # points per SurfaceOutline (odd, includes the axis) (F-gui-10)
ENVELOPE_MIN_SAMPLES = 512  # BeamEnvelope grid size lower bound (F-gui-5)
S_CLAMPED_WARNING = "s 범위 밖: 경계로 고정"  # WarningCode "s_clamped" (F-gui-14)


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
    failed: bool = False
    """v1.6 (CCR fix-i2-engine): terminal update of a job that raised. Implies ``done`` and not
    ``cancelled``; ``image`` is None and ``message`` holds ``"<Type>: <text>"``."""
    warnings: tuple[WaveWarning, ...] = ()
    """v1.10 (CCR imager): wave warnings of the accumulated result so far (de-duplicated, arrival
    order), forwarded from the accumulator's optional ``warnings`` attribute."""
    s_mm: float | None = None
    """v1.13 (I6 re-verify N1): the s the job actually computes, after the session's clamp (an LED
    section's s in front of its cache floor is moved onto it, with ``s_clamped``). None where the job
    has no single s (mask) or the producer does not report it; consumers then keep the s they asked for."""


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
    wl_um: float  # the source's centre wavelength (wl_um or spectrum.center_um) (D12)
    cardinal_x: Cardinal
    cardinal_y: Cardinal
    object_distance_mm: float  # from SURF 1 vertex (V1)
    image_s_mm: float  # paraxial image position s (via H, H′)
    magnification: float


@dataclass(eq=False)
class SectionResult:
    """Wave and ideal (ABCD/Gaussian q) sections at the same s, on the same grid (AC-11).

    A section requested exactly at a surface's s is the field just AFTER that surface
    (post-operator, post-aperture), as ``FieldCache.at`` (v1.2, CCR ac13-led-coherent 2); the
    same holds for LED sections (``start_led_section``, ``led_section``).
    """

    s_mm: float  # after clamping to s_range() (F-gui-14)
    generation: Generation
    wave: NDArray[np.float64]  # intensity (ny, nx)
    ideal: NDArray[np.float64]  # ideal intensity, same grid
    medium_mask: NDArray[np.bool_]
    """(ny, nx); True where the pixel is inside glass at this s, i.e. between an element's two
    sag surfaces at that plane; all False in air (F-mock-4)."""
    dx_mm: float
    dy_mm: float
    frame: Frame
    radius_wave_mm: tuple[float, float]  # ISO 11146 (x, y)
    radius_ideal_mm: tuple[float, float]
    is_preview: bool  # tier actually returned
    warnings: tuple[WaveWarning, ...] = ()  # proxy glass, near-caustic, Nyquist, NA > 0.5, s_clamped


@dataclass(frozen=True, eq=False)
class BeamEnvelope:
    """Ideal Gaussian/ABCD beam radius w(s) on a dense grid (≥ ENVELOPE_MIN_SAMPLES) (F-gui-5)."""

    s_mm: NDArray[np.float64]
    w_x_mm: NDArray[np.float64]
    w_y_mm: NDArray[np.float64]


@dataclass(eq=False)
class SurfaceOutline:
    """Sag profile over [−sd, +sd] in the display plane (OUTLINE_SAMPLES points); not assumed
    symmetric (OAPs, decentres). Rims come from ``SideViewData.element_polygons``."""

    index: int
    points: NDArray[np.float64]  # (M, 3) global
    points_sh: NDArray[np.float64]  # (M, 2) display (s, h)
    semi_diameter_mm: float


@dataclass(eq=False)
class SideViewData:
    """Side view in the chosen plane (F-gui-1..13, F-mock-3).

    - Rays start at the source plane: LED/point source ``s = −distance_mm``; laser
      ``s = min(waist_s_mm, −10)``; plane wave or object at infinity
      ``s = min(−0.2·vertex_s_mm[-1], −10)`` (F-gui-7). They end at the last surface (image
      plane); no extension row. If the image DISZ is 0 the last two rows coincide.
    - ``vertex_s_mm[0] = −DISZ(SURF 0)`` (may be −inf; consumers skip non-finite values);
      ``vertex_s_mm[k ≥ 1] = Σ|DISZ|`` from SURF 1 (D19).
    - ``s_range`` equals ``SessionProtocol.s_range()``: [ray start s, last-surface s].
    - Clipping: ``ray_fail_reason == RayFailure.VIGNETTED`` plus ``ray_fail_surface`` (F-gui-9).
    - Segments are straight in both the global and the (s, h) representation.
    - ``generation``: generation is strictly increasing for the lifetime of a session object,
      including across open_lens; it never resets.
    """

    outlines: tuple[SurfaceOutline, ...]
    vertex_frames: tuple[Frame, ...]  # surface_frames() result
    vertex_s_mm: tuple[float, ...]
    ray_paths: NDArray[np.float64]  # (K, n+1, 3) global polylines, NaN after failure
    ray_sh: NDArray[np.float64]  # (K, n+1, 2) display (s, h)
    ray_valid: NDArray[np.bool_]  # (K,)
    ray_field: NDArray[np.int64]  # (K,) index into the requested fields
    ray_fail_surface: NDArray[np.int64]  # (K,), −1 = ok
    ray_fail_reason: NDArray[np.int8]  # (K,), RayFailure values
    gap_media: tuple[str | None, ...]  # len n_surf; medium after surface i (D4 for mirrors)
    element_polygons: tuple[NDArray[np.float64], ...]  # closed (M, 2) (s, h) per glass element, rims included
    envelope: BeamEnvelope | None  # None for LED
    s_range: tuple[float, float]
    generation: Generation  # session generation it was computed for; strictly increasing, never resets
    plane: SideViewPlane = "yz"


@dataclass(frozen=True)
class LensDataRow:
    index: int
    kind: SurfaceKind
    radius_mm: float  # math.inf for flat
    thickness_mm: float
    glass: str | None
    match_type: MatchType | None  # None for air and mirrors (D4)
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


# --- Lens index (V6.5) -------------------------------------------------------------


@dataclass(frozen=True)
class ManifestEntry:
    vendor: str  # "thorlabs" | "edmundoptics"
    part: str
    category: str
    zmx_path: Path  # absolute, under OPTRAY_DATA_ROOT


@runtime_checkable
class LensIndex(Protocol):
    """``archive/manifest`` index over both vendor manifests (the W1 registry's "ManifestIndex");
    duplicate ZMX paths are dropped (6,503 rows -> 6,500 entries). ``search`` ≤ 50 ms (AC-20);
    a row's file is ``entry.zmx_path``."""

    def search(self, term: str, limit: int = 50) -> list[ManifestEntry]: ...


class OpenLensIndexFn(Protocol):
    """``archive/manifest.open_lens_index``: build the index from ``data_root``'s manifest CSVs."""

    def __call__(self, data_root: Path) -> LensIndex: ...


# --- Pipeline and session ---------------------------------------------------------


class WavePipelineFactory(Protocol):
    """Constructor signature of ``wave/pipeline.WavePipeline`` (and, v1.9 C6, of
    ``sources/gsm_pipeline.GsmPipeline``).

    v1.9 (C1, CCR w5-registry): ``input_field`` replaces the source-built field on the pipeline's
    input plane (``InputFieldPipeline.input_plane``, at or before the first operator); ``source``
    still fixes λ, the chief ray and the frame. Used by LED patches, GSM modes and the Abbe
    imager. ``LedSource`` is still rejected.

    v1.9 (C6): a ``GsmPipeline`` cache's ``at(s)`` is a real √I field (``plane``, phase dropped)
    on mode 0's grid, the incoherent sum of the GSM modes; ``ideal_at`` is the M²-embedded
    Gaussian. The session uses it when ``LaserSource.m2 != (1, 1)``.
    """

    def __call__(
        self,
        system: LensSystem,
        glass: GlassProvider,
        source: Source,
        grid: GridSpec,
        surface_model: SurfaceModel = "ray",
        *,
        input_field: tuple[Field, PilotState] | None = None,
    ) -> WavePipeline: ...


@runtime_checkable
class SessionProtocol(Protocol):
    """Everything the GUI calls. Setters bump and return the generation and schedule a cache
    rebuild (256² preview ≤ 0.2 s, then 512² ≤ 1.0 s); see the module docstring for generations.

    Object distance vs source (D12): last write wins. ``set_object_distance(d)`` stores d and,
    for an LED or point source, replaces its ``distance_mm``; ``set_source`` with an LED or
    point source sets the session distance to ``source.distance_mm``. Laser and plane-wave
    sources keep their own position; for them the distance only drives ``paraxial()``.
    """

    @property
    def system(self) -> LensSystem | None: ...

    @property
    def source(self) -> Source | None: ...

    @property
    def generation(self) -> Generation:
        """Current generation. It is strictly increasing for the lifetime of a session object,
        including across ``open_lens``; it never resets. Widgets rely on this to drop stale results."""
        ...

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

    def set_s_end(self, s_end_mm: float | None) -> Generation:
        """v1.14 (W7 plan audit M-1; user decision 2026-10-24): the end of the z range, in mm of s from V1.

        ``None`` restores the automatic end: the last vertex, or past it the paraxial image of the current
        source (a laser's output waist) plus a margin, whichever is further; always finite. A finite value
        must lie after the range start (``ValueError`` otherwise). ``open_lens`` / ``set_system`` restore the
        automatic end. Bumps the generation, so the cache is rebuilt over the new range."""
        ...

    def rebuild_cache(self, on_status: CacheCallback | None = None) -> Generation:
        """Bump the generation and rebuild (F-mock-6)."""
        ...

    def cache_status(self) -> CacheStatus: ...

    def s_range(self) -> tuple[float, float]:
        """Authoritative s range (F-gui-8). v1.14: both ends are finite (a lens whose image gap is infinite,
        such as a ball lens, still gets a finite range); the end is ``set_s_end``'s value or the automatic end."""
        ...

    def section_at(self, s_mm: float, *, tier: SectionTier = "auto") -> SectionResult:
        """Laser path: one transform from the cache (p95 ≤ 0.2 s incl. render, AC-18/23).

        s outside ``s_range()`` is clamped, the clamped ``s_mm`` is returned with the warning
        ``("s_clamped", S_CLAMPED_WARNING)`` (F-gui-14). ``auto`` returns the best tier
        available; ``full`` before it exists returns the preview with ``is_preview=True`` (F-mock-5).
        """
        ...

    def side_view(
        self,
        n_rays: int = 11,
        *,
        fields: tuple[tuple[float, float], ...] = ((0.0, 0.0),),
        fan: FanKind = "meridional",
        plane: SideViewPlane = "yz",
    ) -> SideViewData:
        """``fields`` are object-plane (x, y) in mm for a finite object, field angles in degrees
        for an object at infinity; the wavelength is the source's (F-gui-12).
        v1.7: a ``meridional`` fan needs an odd ``n_rays`` (it always contains the chief ray); an even
        value raises ``ValueError``. Field angles must be below 90 degrees."""
        ...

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

    def cancel(self, generation: Generation | None = None, kind: ProgressKind | None = None) -> None:
        """Cancel work of ``generation`` (``None``: every generation), narrowed to ``kind`` when given (≤ 1 s).

        v1.12 (CCR perf-session 2). ``kind=None``: a given ``generation`` cancels that generation's background
        jobs (LED and mask), never its laser cache build (R3a H1); ``generation=None`` cancels everything, the
        build and in-flight sections included. ``kind="cache"``: the laser cache build of ``generation`` (its
        status ends ``cancelled``; a published preview stays served) and that generation's in-flight sections.
        ``kind="led"`` / ``"mask"``: only that job kind. A generation with no such work is a no-op. Never bumps
        the generation."""
        ...

    def close(self) -> None: ...


# --- GUI panels (W1 registry ask 6) --------------------------------------------------

PanelName = Literal[
    "side_view", "section_view", "profile_view", "source_panel", "lens_browser", "mask_tab", "lens_data_tab"
]
S_PANELS: tuple[str, ...] = ("side_view", "section_view", "profile_view")
"""Panels that show the z cursor and implement :class:`SPanel`."""


class SignalLike(Protocol):
    """The part of a Qt ``SignalInstance`` the contract relies on (no Qt import here)."""

    def connect(self, slot: Callable[..., object]) -> object: ...

    def emit(self, *args: object) -> None: ...


@runtime_checkable
class SessionPanel(Protocol):
    """A QWidget panel hosted by ``gui/main_window``. Panel-specific dependencies (presets, lens
    index, mask loader) are bound into its factory with ``functools.partial``."""

    def set_session(self, session: SessionProtocol) -> None:
        """Attach (or replace) the session; the panel refreshes from it and drops results whose
        generation is older than ``session.generation``."""
        ...


@runtime_checkable
class SPanel(SessionPanel, Protocol):
    """Panel with the shared z cursor (AC-11 GUI, AC-23).

    ``current_s_changed`` emits ``float`` s (mm, D19) when the user moves the cursor;
    ``main_window`` forwards it to ``set_current_s`` of the other S panels. ``set_current_s``
    does not re-emit, so there are no loops.
    """

    current_s_changed: SignalLike

    @property
    def current_s(self) -> float: ...

    def set_current_s(self, s_mm: float) -> None: ...


class PanelFactory(Protocol):
    """Builds one panel; ``main_window`` receives ``Mapping[PanelName, PanelFactory]``."""

    def __call__(self, parent: object | None = None) -> SessionPanel: ...


# --- Entry points (V6.6) ---------------------------------------------------------

_SAG_KINDS = ("STANDARD", "EVENASPH", "ODDASPHE", "TOROIDAL")

ENTRYPOINTS: MappingProxyType[str, str] = MappingProxyType(
    {
        # ZMX
        "load_zmx": "optray.zmx.load:load_zmx",
        "zmx.parse_header": "optray.zmx.parser:parse_header",
        "zmx.parse_common": "optray.zmx.surfaces.standard:parse_common",
        **{f"zmx.surface.{k}": f"optray.zmx.surfaces.{k.lower()}:parse_kind" for k in _SAG_KINDS},
        "zmx.surface.COORDBRK": "optray.zmx.surfaces.coordbrk_scbd:parse_kind",
        "zmx.parse_decenters": "optray.zmx.surfaces.coordbrk_scbd:parse_decenters",
        "zmx.coordbrk_decenter": "optray.zmx.surfaces.coordbrk_scbd:coordbrk_decenter",
        # glass
        "default_glass_provider": "optray.glass.catalog:default_glass_provider",
        "index_formula": "optray.glass.formulas:refractive_index",
        "model_glass": "optray.glass.model_glass:model_glass",
        # geometry and tracing
        **{f"sag.{k}": f"optray.geometry.sag.{k.lower()}:sag" for k in _SAG_KINDS},
        "sag.COORDBRK": "optray.geometry.sag.standard:plane_sag",
        "sag.PARAXIAL": "optray.geometry.sag.standard:plane_sag",
        "surface_frames": "optray.geometry.frames:surface_frames",
        "aperture_mask": "optray.geometry.apertures:aperture_mask",
        "trace": "optray.trace.tracer:trace",
        "aim_chief_ray": "optray.trace.aiming:aim_chief_ray",
        "paraxial_element.abcd": "optray.optics.paraxial_element:abcd",
        "paraxial_element.deflect": "optray.optics.paraxial_element:deflect",
        "paraxial_element.operator": "optray.optics.paraxial_element:operator",
        # paraxial
        "element_matrices": "optray.paraxial.reduced:element_matrices",
        "element_matrices_e1": "optray.paraxial.mondal:element_matrices",
        "mondal_to_reduced": "optray.paraxial.mondal:to_reduced",
        "cardinal_points": "optray.paraxial.cardinal:cardinal_points",
        "conjugate": "optray.paraxial.cardinal:conjugate",
        "parabasal_matrices": "optray.paraxial.parabasal:parabasal_matrices",
        "propagate_Q": "optray.paraxial.parabasal:propagate_Q",
        # wave
        **{
            f"propagator.{p}": f"optray.wave.propagators.{p}:{p}"
            for p in ("asm", "fresnel1", "fresnel2", "debye", "concentric", "pop4")
        },
        "surface_op.ray": "optray.wave.surface_op.inverse_aim:build_operator",
        "surface_op.thin": "optray.wave.surface_op.thin:build_operator",
        "surface_op.hybrid": "optray.wave.surface_op.hybrid:build_operator",
        "second_moment_radius": "optray.wave.metrics:second_moment_radius",
        "wave_pipeline": "optray.wave.pipeline:WavePipeline",
        "resample_to_grid": "optray.wave.resample:resample_to_grid",  # v1.9 C3
        # sources and imaging
        "gsm_modes": "optray.sources.laser:gsm_modes",
        "gsm_pipeline": "optray.sources.gsm_pipeline:GsmPipeline",  # v1.9 C6
        "led_section": "optray.sources.led_section:led_section",
        "led_section_iter": "optray.sources.led_section:led_section_iter",  # v1.9 C5
        "image_mask": "optray.imaging.imager:image_mask",
        "grating_mask": "optray.imaging.gratings:grating_mask",
        "load_mask": "optray.imaging.mask:load_mask",
        "imaging.usaf_mask": "optray.imaging.usaf:usaf_mask",
        "sources.presets": "optray.sources.presets:list_presets",
        # imaging analysis (v1.2, CCR ac14-2f2f)
        **{
            f"imaging.{name}": f"optray.imaging.analysis:{name}"
            for name in ("centroid", "magnification", "contrast", "mtf_cutoff_fit")
        },
        # engine and archive
        "session": "optray.engine.session:Session",
        "lens_index": "optray.archive.manifest:open_lens_index",
        # GUI panel factories (classes; extra dependencies bound by app.main)
        "gui.side_view": "optray.gui.side_view:SideView",
        "gui.section_view": "optray.gui.section_view:SectionView",
        "gui.profile_view": "optray.gui.profile_view:ProfileView",
        "gui.source_panel": "optray.gui.source_panel:SourcePanel",
        "gui.lens_browser": "optray.gui.lens_browser:LensBrowser",
        "gui.mask_tab": "optray.gui.tabs.mask_tab:MaskTab",
        "gui.lens_data_tab": "optray.gui.tabs.lens_data_tab:LensDataTab",
        "gui.main_window": "optray.gui.main_window:MainWindow",
    }
)
"""``"module:attribute"`` for every contract Fn/factory (V6.6); test-first lanes resolve
implementations only through these names.

- ``propagator.*`` names a module-level ``Propagator`` instance with default options.
- ``surface_op.*`` names a ``SurfaceOperatorFactory``; ``wave_pipeline`` a
  ``WavePipelineFactory``; ``session`` a zero-argument ``SessionProtocol`` constructor;
  ``lens_index`` an ``OpenLensIndexFn``.
- ``sag.*`` names a ``SagFn`` (the SurfaceKind registry the tracer dispatches on); ``zmx.*`` the
  parser stage Fns of ``zmx_types``.
- ``paraxial_element.*``: ``ParaxialAbcdFn``, ``ParaxialElementFn``, ``ParaxialOperatorFn``;
  ``mondal_to_reduced``: ``ToReducedFn``.
- ``gui.*`` names a panel class usable as a ``PanelFactory`` (after binding extra dependencies).
- ``imaging.*`` (v1.2) names the measurement helpers of ``imaging/analysis.py`` (no contract
  Protocol; signatures are the lane's)."""
