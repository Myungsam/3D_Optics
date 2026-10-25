"""Real engine session (plan §4A.3, §2(c); W4): ``SessionProtocol`` over the merged engine.

``Session()`` (``ENTRYPOINTS["session"]``, no arguments) loads lenses with ``zmx.load``, draws the
side view and the lens data through the GUI adapters (``side_view_real``, ``lens_data_real``) and
serves laser sections from a ``FieldCache`` built by the wave pipeline on the scheduler's
interactive lane.

Injection seam: ``Session(pipeline_factory=..., gsm_factory=..., led_section_iter=..., image_mask=...,
glass=...)``, all keywords. ``pipeline_factory`` and ``gsm_factory`` are ``WavePipelineFactory``s (the
latter for a laser with M² ≠ (1, 1), C6); ``led_section_iter`` is a ``LedSectionIterFn`` (C5) and
``image_mask`` an ``ImageMaskFn`` (C4). ``None`` resolves ``ENTRYPOINTS["wave_pipeline" / "gsm_pipeline" /
"led_section_iter" / "image_mask"]`` lazily inside each job, so a missing module only fails that job.
``glass`` defaults to the process-wide ``default_glass_provider()``, loaded on first use.

State rules:

- Generations: every setter, ``open_lens`` (when it loads) and ``rebuild_cache`` bump the
  generation, drop the caches, cancel every older job (``Scheduler.supersede``) and schedule a
  cache rebuild. Builds are submitted under a lock in strictly increasing generation order, and a
  generation already overtaken by a newer setter is not submitted at all (the scheduler's
  same-kind supersession would otherwise let an older submit cancel a newer job); one overtaken
  between that check and its submit (a setter on another thread) is cancelled right after it, and a
  build whose publish finds its generation overtaken stops at that tier (W7 app L1).
- Z range (v1.14): ``s_range()`` is always finite. Its start is the side view's rule (``start_s``),
  or for a non-finite one (an infinite image gap behind an object at infinity) the plane-wave lead
  before the last finite vertex. Its end is ``set_s_end``'s value (finite, after the start, else
  ``ValueError``; a setter bumps the generation; ``open_lens`` / ``set_system`` restore the automatic
  end) or :func:`auto_s_end` (the paraxial image of the current source plus a margin, computed once
  per generation). ``side_view().s_range`` is the same range. Each laser / GSM build, and each LED job
  (its point-source pipelines, r2-m1), gets the end as ``s_end_mm`` when its factory / iterator takes the
  keyword (``WavePipeline``: the cache appends one free segment from the image-surface label to it,
  planes before it bit-identical; lead decision b'), so sections up to the end are wave fields of the
  cache, not clamped or extrapolated. An LED job gets it only for a plane past the image surface: one
  inside the old range is bitwise the same without the extension, which only costs its first preview
  (drain #8).
- Defaults (AC-22): ``open_lens`` and ``set_system`` set ``zmx_defaults()`` from the system (PWAV,
  SURF 0 DISZ, ENPD). ``open_lens`` resets the source to the default laser and the object distance
  to SURF 0 DISZ; ``set_system`` seeds the default laser only when no source is set and keeps an
  LED or point source's distance. The default laser is collimated, fills the entrance pupil
  (``w0 = ENPD / 2``, else ``DEFAULT_W0_MM``) and has its waist on the SURF 1 vertex.
- Object distance (D12): last write wins between ``set_object_distance`` and an LED or point
  source's ``distance_mm``. ``session.system`` is never modified; side view, paraxial data, lens
  data and the pipeline get a copy whose SURF 0 DISZ is the session distance. An LED or point source
  always lies a finite positive distance before V1 (W7 R2-2): ``set_source`` with such a source of
  another distance, or ``set_object_distance`` of a non-finite or non-positive value while one is set,
  raises ``ValueError`` and changes nothing (no bump). A laser or plane wave keeps accepting any
  non-NaN distance, infinity included (it only drives ``paraxial()``); switching to an LED or point
  source then takes that source's own distance.
- Cache: preview (``GridSpec.preview_n``) then full (``GridSpec.n``), states ``building_preview``
  -> ``preview_ready`` -> ``building_full`` -> ``ready``; ``failed`` (message ``"<Type>: <text>"``)
  or ``cancelled`` end a build (never followed by a building state of that generation). One job builds
  both tiers in turn: the full build starts as soon as the preview is published, and the preview is
  served until the full tier is ready (A11; running the two builds concurrently measured slower, the
  preview losing the GIL to the full build). ``preview_n == n`` builds the full tier once
  (``building_preview`` -> ``ready``), which then serves every tier. No cache is built without a lens or
  a source, or for an LED source (state ``idle``; LED sections are ``start_led_section``).
- Warming (perf-cache 3648dec): after the full tier's ``ready`` (never after ``preview_ready``: a preview
  warm ran into the full build and the next rebuild), a cache with ``warm_interiors`` (PipelineCache;
  GsmCache and fakes have none and are skipped) makes its in-glass entry planes in a background-lane job
  of kind ``"cache"`` that does not supersede the build. The job waits at its checkpoint while a build
  runs, then ``WARM_DELAY_S``, and starts only if no setter came meanwhile (rebuild clock x1.2-2.5 in the
  W6 warm A/B). Its token (``_WarmToken``) is the job's plus the tier's build token, so a bump,
  ``cancel(gen | None, "cache")``, ``cancel()`` and ``close()`` stop it at its next check: before the next
  gap, and inside an entry at the next ``wave.cancel`` poll (the pipeline scopes each entry); ``cancel(gen)``
  (LED / mask) does not. While an interactive job (a build) is queued or running the token reads as set too,
  so the warm stops at its next check instead of competing with the build (drain #3: +41 ms on a 45-089
  preview), never waiting inside an entry (it holds no gap lock a section query needs); the job then waits
  for the build outside any lock and warms again, kept entries untouched. It never delays a publish. It is
  a scheduler ``helper`` job: 1 thread, so an LED or mask job beside it keeps 3 of the lane's 4.
- ``section_at`` serves the newest cache of the current generation; while none exists yet it waits
  up to ``SECTION_WAIT_S`` for the preview (``TimeoutError`` after that), and it raises
  ``RuntimeError`` when the build failed or was cancelled. The wait is for non-GUI callers (AC tests,
  scripts, the bench): GUI code must not block, so it calls ``section_at`` only while
  ``cache_status()`` of the current generation is ``preview_ready``, ``building_full`` or ``ready`` and
  keeps polling otherwise (``gui.section_view``, ``gui.profile_view``). The last ``SECTION_LRU``
  results are kept per generation and cache, keyed by the requested s, so the panels that follow the
  same cursor share one computation: each call returns its own shallow copy (``dataclasses.replace``),
  so a panel that edits a result never changes another's, and the shared arrays are read-only. ``s`` is
  clamped to ``s_range()`` and to the cache's own range (warning ``s_clamped``) and passed to the
  cache unchanged, so a section at a surface's s is the post-surface field (``FieldCache.at``). The
  warnings
  are ``s_clamped`` followed by ``FieldCache.warnings_at(s)`` (v1.8), identical tuples once. Radii are
  ISO 11146 (``wave.metrics``); a dark section gets NaN radii. Every query gets its own token, passed
  to ``build_section`` and on to ``FieldCache.at`` / ``warnings_at`` (v1.12; a GSM cache checks it once
  per mode). It is set by a bump (queries of older generations), ``cancel(None)``,
  ``cancel(gen | None, "cache")`` and ``close``; a query cancelled that way raises ``RuntimeError``
  ("section cancelled: ...", I5 N2), a non-blocking terminal for the panels, which keep polling.
  Each tier's build token is cancelled with its job only while that tier builds, and again when the
  session drops the caches, so a cache that also checks its build token (GsmCache) stops stale queries
  and still serves a published preview after the full build was cancelled.
- ``start_led_section`` (LED source only, else ``ValueError``) and ``start_mask_imaging`` run
  ``gui.adapters.progressive_real.progressive_job`` over ``led_section_iter`` / ``image_mask`` on the
  scheduler's background lane, with the session's system copy (D12), source and grid. The iterators
  yield the preview first (LED: preview grid, one patch, the centre wavelength; then the full
  ``LED_PATCHES_DEFAULT`` patches × spectrum samples on ``GridSpec.n``; mask: one point, then
  ``n_points`` Abbe points). They return the current generation without bumping it; a new LED job
  cancels only the previous LED job and a new mask job only the previous mask job (scheduler same-kind
  supersession), and a setter cancels both (older generation). Starts are submitted under the submit
  lock: a start whose generation was overtaken meanwhile submits nothing and gets one cancelled terminal
  update, so it can never supersede the newer job. The LED ``s`` follows the ``section_at`` rule: NaN is
  a ``ValueError``, an s outside ``s_range()`` is clamped and every update carries ``s_clamped``; so does an
  s between the emitter and the LED cache floor (the input plane of led_section's point-source pipeline,
  computed once per generation on the job thread), which is clamped onto that floor (I6 R2 M3). The
  mask ``out_s_mm`` must be finite and is passed unchanged: the image of a finite-conjugate mask may lie
  past the last surface, where ``s_range()`` ends (the cache extrapolates along the last free
  segment). Mask imaging of a laser with M² ≠ (1, 1) carries ``M2_NOT_MODELLED_WARNING`` (the imager's illumination is
  coherent).
- ``cancel(generation, kind)`` (v1.12): ``kind=None`` with a generation cancels that generation's
  background work only (LED and mask jobs), never its laser cache build; ``cancel(None)`` cancels
  everything, the build and in-flight sections included. ``kind="cache"`` cancels the laser build of the
  generation (``None``: any) and its in-flight sections (a published preview stays served); ``"led"`` /
  ``"mask"`` only that job kind. Never bumps the generation.
- A laser with M² ≠ (1, 1) builds its cache with ``gsm_pipeline`` (C6), every other source with
  ``wave_pipeline``. The resolved ``GsmPipeline`` builds the preview tier with ``max_modes =
  GSM_PREVIEW_MODES`` (the embedded Gaussian: HG00 of w_b = w0/√M², with GsmPipeline's truncation note
  and the nominal-M² ideal) and the full tier with every mode; an injected ``gsm_factory`` is called as
  for any other tier. ``section_at`` builds its result with ``gui.adapters.section_real.build_section``.
- A lens query without a lens raises ``ValueError("no lens ...")``.

Threading: state lives behind one condition variable; callbacks run on scheduler threads. Jobs
reference the session weakly, so a session dropped without ``close()`` cancels its jobs. The first
``set_system`` / ``open_lens`` of a session imports ``PREIMPORT_MODULES`` on a daemon thread, so the
first job does not pay the cold imports (prof-led C3, +0.28 s); an import error is left to the job.

FFT-layer caches (``wave.fft.clear_caches``, I6 R1 M3: kernels, concentric input/scratch, ASM kernels, imager
bands; process-wide): ``close()`` empties them once its jobs have stopped, and the first build job after a new
system (``set_system`` / ``open_lens``) empties them before it makes its pipeline (off the GUI thread). Source,
grid and other setters keep them: most kernels are reused, and clearing there cost the rebuild clock (+47 ms
preview, +0.1 s full on LA1131, W6 measurement).
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import math
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable
from concurrent.futures import CancelledError
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from optray.contracts.engine_api import (
    ENTRYPOINTS,
    ENVELOPE_MIN_SAMPLES,
    S_CLAMPED_WARNING,
    BeamEnvelope,
    CacheCallback,
    CacheState,
    CacheStatus,
    FanKind,
    Generation,
    LensDataView,
    ParaxialSummary,
    ProgressCallback,
    ProgressKind,
    ProgressUpdate,
    SectionResult,
    SectionTier,
    SideViewData,
    SideViewPlane,
    SourceDefaults,
    WavePipelineFactory,
)
from optray.contracts.glass_types import GlassProvider
from optray.contracts.source_imaging_types import (
    ABBE_POINTS_DEFAULT,
    LED_PATCHES_DEFAULT,
    ImageMaskFn,
    LaserSource,
    LedSectionIterFn,
    LedSource,
    Mask,
    PointSource,
    ProgressiveAccumulator,
    Source,
)
from optray.contracts.wave_types import CancelToken, FieldCache, GridSpec, SurfaceModel, WaveWarning
from optray.contracts.zmx_types import LensSystem, LoadResult
from optray.engine.scheduler import ERROR_PREFIX, LANE_THREAD_BUDGET, JobContext, Scheduler, Token
from optray.geometry.frames import vertex_s_mm
from optray.gui.adapters.lens_data_real import build_lens_data
from optray.gui.adapters.progressive_real import progressive_job
from optray.gui.adapters.section_real import SECTION_HELPER_THREADS, build_section
from optray.gui.adapters.side_view_real import build_side_view
from optray.paraxial.cardinal import cardinal_points, conjugate
from optray.paraxial.gaussian import q_from_waist
from optray.paraxial.reduced import element_matrices
from optray.trace.source_start import MIN_LEAD_MM, start_s
from optray.wave.fft import clear_caches, fft_threads_scope
from optray.zmx.load import load_zmx

F64 = NDArray[np.float64]

DEFAULT_W0_MM = 1.0
"""Waist radius of the default laser when the ZMX has no ENPD."""
_IMAGE_LABEL_TOL_MM = 1e-9
"""An LED plane within this of the image surface is the point cache's own range end (no appended segment)."""
AUTO_END_MIN_MARGIN_MM = 5.0
"""Least margin past the paraxial image of the source in the automatic z-range end (:func:`auto_s_end`)."""
AUTO_END_FALLBACK_MM = 50.0
"""Automatic end past the last vertex when the image is undefined (afocal, infinite image gap)."""
AUTO_END_CAP_EFL = 10.0
"""The automatic end lies at most this many |EFL| past the last vertex ..."""
AUTO_END_CAP_MM = 500.0
"""... or this far without a finite EFL."""
SECTION_WAIT_S = 10.0
"""Longest ``section_at`` waits for the first (preview) cache of the current generation (non-GUI callers)."""
SECTION_LRU = 8
"""Section results kept per generation (two panels on one cursor, plus their polls)."""
SECTION_FFT_THREADS = max(1, LANE_THREAD_BUDGET["interactive"] - SECTION_HELPER_THREADS)
"""``wave.fft`` budget of a section query (R8, I6 R2 L1): the interactive lane's threads minus the
``build_section`` helpers that run beside it, so a GSM mode pool plus the helpers stay within the lane."""
NO_LENS = "no lens: call open_lens or set_system first"
LED_SECTION_NEEDS_LED = "an LED section needs an LED source (set_source(LedSource))"
M2_NOT_MODELLED_WARNING: WaveWarning = ("m2_not_modelled", "M² 미적용: 마스크 결상은 결맞음 조명(M² = 1)으로 계산")
"""Mask imaging of a laser with M² ≠ (1, 1) (WarningCode v1.11, I5 R3a L5)."""
_BACKGROUND_KINDS: tuple[ProgressKind, ...] = ("led", "mask")

PREIMPORT_MODULES: tuple[str, ...] = tuple(
    dict.fromkeys(
        ENTRYPOINTS[key].split(":")[0]
        for key in (
            "wave_pipeline",
            *(k for k in ENTRYPOINTS if k.startswith(("propagator.", "surface_op."))),
            "resample_to_grid",
            "gsm_pipeline",
            "led_section_iter",
            "image_mask",
        )
    )
)
"""Modules the jobs resolve lazily, imported at the first ``set_system`` / ``open_lens`` (the build's first)."""

_TERMINAL: tuple[CacheState, ...] = ("failed", "cancelled")
_BuildStep = tuple[bool, CacheState, str, CacheState, str]
_BUILD_STEPS: tuple[_BuildStep, ...] = (
    (True, "building_preview", "preview", "preview_ready", "preview ready"),
    (False, "building_full", "full", "ready", "ready"),
)
_ONE_BUILD: tuple[_BuildStep, ...] = ((False, "building_preview", "full (preview_n == n)", "ready", "ready"),)
"""``preview_n == n``: the full tier only (the preview would be a second build of the same grid)."""

GSM_PREVIEW_MODES = 1
"""Modes of the GSM preview tier: the embedded Gaussian, no replay per section; the modes are the full tier's."""

WARM_DELAY_S = 0.3
"""Wait after ``ready`` before warming; a setter inside it skips the warm (a slider drag never warms)."""

_import_module = importlib.import_module


def _resolve(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _preimport() -> None:
    for name in PREIMPORT_MODULES:
        try:
            _import_module(name)
        except Exception:  # noqa: BLE001 - the job that needs the module reports the error
            pass


@lru_cache(maxsize=1)
def _default_glass() -> GlassProvider:
    from optray.glass.catalog import default_glass_provider

    return default_glass_provider()


def _source_wl(source: Source) -> float:
    return source.spectrum.center_um if isinstance(source, LedSource) else source.wl_um


def _defaults_of(system: LensSystem) -> SourceDefaults:
    return SourceDefaults(
        wl_um=system.wavelengths_um[system.primary_wl_index],
        object_distance_mm=system.surfaces[0].thickness,
        beam_diameter_mm=system.enpd_mm,
    )


def _default_source(defaults: SourceDefaults) -> LaserSource:
    d = defaults.beam_diameter_mm
    r = d / 2.0 if d is not None and d > 0.0 else DEFAULT_W0_MM
    return LaserSource(wl_um=defaults.wl_um, w0_mm=(r, r), waist_s_mm=0.0, m2=(1.0, 1.0))


def _check_point_distance(distance_mm: float) -> None:
    """An LED or point source lies a finite positive distance before V1 (W7 R2-2): ``ValueError`` otherwise."""
    if not (math.isfinite(distance_mm) and distance_mm > 0.0):
        raise ValueError(f"an LED or point source needs a finite positive distance to V1, got {distance_mm!r}")


def _with_object_distance(system: LensSystem, distance_mm: float) -> LensSystem:
    s0 = system.surfaces[0]
    if s0.thickness == distance_mm:
        return system
    return dataclasses.replace(system, surfaces=(dataclasses.replace(s0, thickness=distance_mm), *system.surfaces[1:]))


def laser_envelope(system: LensSystem, glass: GlassProvider, laser: LaserSource, s_mm: F64) -> tuple[F64, F64]:
    """Ideal Gaussian radius (x, y) at the unfolded ``s_mm`` (BeamEnvelope, F-gui-5).

    The reduced Q starts at the laser waist in object space and goes through the reduced element
    matrices (``paraxial.reduced``, signed indices, mirrors included) per axis; at a surface's s the
    value after that surface is returned. Raises ``ValueError`` / ``ArithmeticError`` when the system
    has no paraxial trace (unresolved glass, infinite gap, Q mapped to infinity)."""
    s = np.asarray(s_mm, dtype=np.float64)
    out = []
    for a, axis in enumerate(("x", "y")):
        start, ref, q, rate = _q_segments(system, glass, laser, a, axis)
        k = np.searchsorted(np.asarray(start), s, side="right") - 1
        qq = np.asarray(q)[k] + (s - np.asarray(ref)[k]) * np.asarray(rate)[k]
        out.append(np.sqrt(laser.m2[a] * laser.wl_um * 1e-3 / (math.pi * -(1.0 / qq).imag)))
    return out[0], out[1]


def _q_segments(
    system: LensSystem, glass: GlassProvider, laser: LaserSource, a: int, axis: str
) -> tuple[list[float], list[float], list[complex], list[float]]:
    """Reduced-Q segments of axis ``a``: Q(s) = q[k] + (s - ref[k]) * rate[k] for start[k] <= s < start[k + 1]."""
    indices = glass.indices(system, laser.wl_um)
    n0 = abs(indices[0])
    start, ref = [-math.inf], [0.0]
    q = [q_from_waist(laser.w0_mm[a], laser.wl_um, n0, -laser.waist_s_mm, laser.m2[a])]
    rate = [1.0 / n0]
    for label, m, s_el in element_matrices(system, laser.wl_um, glass, axis):  # type: ignore[arg-type]
        if label.startswith("gap"):
            k = int(label[3:].split("-")[0])
            t = abs(system.surfaces[k].thickness)
            if math.isinf(t):  # an infinite gap (ball lens image gap): T = [[1, ±inf], [0, 1]], m01 / t is inf / inf
                rate[-1] = 1.0 / abs(indices[k])  # the value a finite gap of that medium gives
            elif t > 0.0:
                rate[-1] = float(m[0, 1]) / t
            continue
        if not math.isfinite(s_el):  # the image surface behind an infinite gap: no element to apply
            break
        qs = q[-1] + (s_el - ref[-1]) * rate[-1]
        start.append(s_el)
        ref.append(s_el)
        q.append((m[0, 0] * qs + m[0, 1]) / (m[1, 0] * qs + m[1, 1]))
        rate.append(rate[-1])
    return start, ref, q, rate


def laser_output_waist(system: LensSystem, glass: GlassProvider, laser: LaserSource) -> tuple[float, float]:
    """(s of the output waist, its Rayleigh range z_R) after the last surface, the further and longer of the x / y
    axes, from the ABCD Q trace of :func:`laser_envelope`. A virtual (diverging) output waist lies before the last
    surface. Raises ``ValueError`` / ``ArithmeticError`` as ``laser_envelope``, or when the output Q is degenerate."""
    s_w, z_r = [], []
    for a, axis in enumerate(("x", "y")):
        _, ref, q, rate = _q_segments(system, glass, laser, a, axis)
        if not (math.isfinite(rate[-1]) and rate[-1] > 0.0 and np.isfinite(q[-1])):
            raise ArithmeticError("degenerate output beam (no finite Q after the last surface)")
        s_w.append(ref[-1] - q[-1].real / rate[-1])
        z_r.append(q[-1].imag / rate[-1])
    return max(s_w), max(z_r)


def auto_s_end(system: LensSystem, glass: GlassProvider, source: Source | None) -> float:
    """The automatic end of the z range (v1.14, user decision 2026-10-24): ``max(last vertex, s_img + margin)``, with
    ``s_img`` the paraxial image of the source (a laser's output waist; an LED / point source's object image; the back
    focal point for an object at infinity) and margin ``max(0.25·|EFL|, 3·z_R (laser), AUTO_END_MIN_MARGIN_MM)``. An
    undefined or infinite image (afocal, infinite image gap) gives ``last + max(0.25·|EFL|, AUTO_END_FALLBACK_MM)``
    (``last + AUTO_END_FALLBACK_MM`` without a finite EFL). Capped at ``last + AUTO_END_CAP_EFL·|EFL|`` (or
    ``+ AUTO_END_CAP_MM``). ``last`` is the last finite vertex. Always finite."""
    vs = vertex_s_mm(system)
    last = max(v for v in vs if math.isfinite(v))
    wl = _source_wl(source) if source is not None else system.wavelengths_um[system.primary_wl_index]
    try:
        card = cardinal_points(system, wl, glass, "y")
        efl = abs(card.efl_mm) if math.isfinite(card.efl_mm) and card.efl_mm != 0.0 else None
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        card, efl = None, None
    s_img, z_r = math.nan, 0.0
    try:
        if isinstance(source, LaserSource):
            s_img, z_r = laser_output_waist(system, glass, source)
        elif isinstance(source, LedSource | PointSource) and math.isfinite(source.distance_mm):
            s_img = conjugate(system, wl, glass, -source.distance_mm)[0]
        elif card is not None and efl is not None:  # plane wave, or an object at infinity: the back focal point
            s_img = card.hp_s_mm + card.efl_mm
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        s_img = math.nan
    quarter = 0.25 * efl if efl is not None else 0.0
    if math.isfinite(s_img):
        end = max(last, s_img + max(quarter, 3.0 * z_r if math.isfinite(z_r) else 0.0, AUTO_END_MIN_MARGIN_MM))
    else:
        end = last + max(quarter, AUTO_END_FALLBACK_MM)
    return float(min(end, last + (AUTO_END_CAP_EFL * efl if efl is not None else AUTO_END_CAP_MM)))


def _emit(cb: Callable[[CacheStatus], None] | None, status: CacheStatus) -> None:
    if cb is None:
        return
    try:
        cb(status)
    except Exception:  # noqa: BLE001 - a failing sink must not stop the build
        pass


@dataclasses.dataclass(frozen=True)
class _BuildInputs:
    factory: WavePipelineFactory | None
    entrypoint: str  # resolved when ``factory`` is None: "wave_pipeline" or "gsm_pipeline"
    system: LensSystem
    glass: GlassProvider
    source: Source
    grid: GridSpec
    model: SurfaceModel
    clear_caches: bool = False  # a new system: empty the FFT-layer caches before building (I6 R1 M3)
    s_end_mm: float | None = None  # the session's z-range end: the cache's appended segment reaches it (v1.14)


@lru_cache(maxsize=32)
def _takes_s_end(factory: object) -> bool:
    """True when ``factory`` accepts the ``s_end_mm`` keyword (WavePipeline, perf-cache; GsmPipeline once it passes it
    on); an injected factory without it (a test fake) is called as before."""
    try:
        params = inspect.signature(factory).parameters.values()  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return any(p.name == "s_end_mm" for p in params)  # by name: a **kwargs pass-through wrapper does not count


class _TierToken:
    """Build token of one cache tier: cancelled with its job while the tier builds, and by ``set`` when the
    session drops the cache. A built tier outlives a later cancel of its job (the preview stays served)."""

    def __init__(self, job: CancelToken) -> None:
        self._job = job
        self._built = False
        self._dropped = threading.Event()

    def is_cancelled(self) -> bool:
        return self._dropped.is_set() or (not self._built and self._job.is_cancelled())

    def built(self) -> None:
        self._built = True

    def set(self) -> None:
        self._dropped.set()


class _AnyToken:
    """Cancelled as soon as one of its tokens is."""

    def __init__(self, *tokens: CancelToken) -> None:
        self._tokens = tokens

    def is_cancelled(self) -> bool:
        return any(token.is_cancelled() for token in self._tokens)


class _WarmToken:
    """The warm's ``CancelToken``: set with its job or its tier, and also while an interactive job (a build) is
    queued or running (``preempted``). Read at every gap and, through ``wave.cancel`` polls, inside an entry, so a
    build or a bump stops the warm at its next check, with nothing stored; it never waits inside an entry, so it
    never holds a gap lock that a section query needs. :func:`_warm_job` waits for the build outside any lock and
    warms again (kept entries are not remade)."""

    def __init__(self, ctx: JobContext, tier: _TierToken) -> None:
        self._ctx = ctx
        self._tier = tier
        self.preempted = False

    def stopped(self) -> bool:
        return self._ctx.token.is_cancelled() or self._tier.is_cancelled()

    def is_cancelled(self) -> bool:
        if self.stopped():
            return True
        if self._ctx.interactive_busy():
            self.preempted = True
            return True
        return False


def _ignore(_: ProgressUpdate) -> None:
    pass


def _warm_job(warm: Callable[[CancelToken], None], tier: _TierToken, ctx: JobContext) -> None:
    """Background job: wait out any build (checkpoint) and ``WARM_DELAY_S``, then ``warm_interiors`` under a
    :class:`_WarmToken` unless the job or tier token was set meanwhile. A warm preempted by interactive work waits for
    it here (no entry, no lock held) and warms again."""
    if ctx.checkpoint():
        return
    token = _AnyToken(ctx.token, tier)
    deadline = time.monotonic() + WARM_DELAY_S
    while (rest := deadline - time.monotonic()) > 0.0:
        if token.is_cancelled():
            return
        time.sleep(min(rest, 0.01))
    while not token.is_cancelled():
        warm_token = _WarmToken(ctx, tier)
        warm(warm_token)
        if not warm_token.preempted or ctx.yield_to_interactive():
            return


def _publish(
    ref: weakref.ref[Session],
    status: CacheStatus,
    on_status: CacheCallback | None,
    cache: FieldCache | None = None,
    preview: bool = False,
    token: _TierToken | None = None,
) -> bool:
    """Store ``status`` (and a built cache with its build ``token``) if its generation is current. False when
    the session is gone, the generation already ended (failed / cancelled), or it was overtaken (the status is
    still delivered to ``on_status``, nothing is stored): a late or stale job stops at its next tier (L1)."""
    sess = ref()
    if sess is None:
        return False
    with sess._cond:
        current = sess._gen == status.generation
        if current:
            if sess._cache.generation == status.generation and sess._cache.state in _TERMINAL:
                return False
            sess._cache = status
            if token is not None:
                sess._cache_tokens.append(token)
            if cache is not None and preview:
                sess._preview = cache
            elif cache is not None:
                sess._full = cache
            sess._cond.notify_all()
    del sess
    _emit(on_status, status)
    return current


def _build_job(
    ref: weakref.ref[Session], gen: Generation, inputs: _BuildInputs, on_status: CacheCallback | None, t0: float,
    ctx: JobContext,
) -> None:  # fmt: skip
    if inputs.clear_caches:
        clear_caches()
    factory = inputs.factory if inputs.factory is not None else _resolve(inputs.entrypoint)
    args = (inputs.system, inputs.glass, inputs.source, inputs.grid)
    kw: dict[str, object] = {"surface_model": inputs.model}
    if inputs.s_end_mm is not None and _takes_s_end(factory):
        kw["s_end_mm"] = inputs.s_end_mm
    pipeline = factory(*args, **kw)
    preview_pipeline = pipeline
    if inputs.factory is None and inputs.entrypoint == "gsm_pipeline":
        preview_pipeline = factory(*args, **kw, max_modes=GSM_PREVIEW_MODES)
    steps = _ONE_BUILD if inputs.grid.preview_n == inputs.grid.n else _BUILD_STEPS
    for preview, building, building_msg, built, built_msg in steps:
        if not _publish(ref, CacheStatus(gen, building, building_msg, time.perf_counter() - t0), on_status):
            return
        token = _TierToken(ctx.token)
        cache = (preview_pipeline if preview else pipeline).build_cache(cancel=token, preview=preview)
        if ctx.token.is_cancelled():
            return
        token.built()
        status = CacheStatus(gen, built, built_msg, time.perf_counter() - t0)
        if not _publish(ref, status, on_status, cache, preview, token):
            return
        warm = None if preview else getattr(cache, "warm_interiors", None)
        sess = ref()
        if warm is not None and sess is not None:
            sess._submit_warm(gen, warm, token)
        del sess


def _on_cache_update(
    ref: weakref.ref[Session], gen: Generation, on_status: CacheCallback | None, t0: float, upd: ProgressUpdate
) -> None:
    """Terminal scheduler update of a build: ``failed`` or ``cancelled`` (success is published by the job)."""
    if not upd.done or not (upd.failed or upd.cancelled):
        return
    # the worker's CancelledError can reach the scheduler before the cancel: both flags, a user cancel
    state: CacheState = "cancelled" if upd.cancelled else "failed"
    message = "cancelled" if upd.cancelled else upd.message.removeprefix(ERROR_PREFIX)
    _publish(ref, CacheStatus(gen, state, message, time.perf_counter() - t0), on_status)


class Session:
    """``SessionProtocol`` implementation; see the module docstring."""

    def __init__(
        self,
        *,
        pipeline_factory: WavePipelineFactory | None = None,
        gsm_factory: WavePipelineFactory | None = None,
        led_section_iter: LedSectionIterFn | None = None,
        image_mask: ImageMaskFn | None = None,
        glass: GlassProvider | None = None,
    ) -> None:
        self._cond = threading.Condition(threading.RLock())
        self._pipeline_factory = pipeline_factory
        self._gsm_factory = gsm_factory
        self._led_section_iter = led_section_iter
        self._image_mask = image_mask
        self._glass = glass
        self._gen: Generation = 0
        self._system: LensSystem | None = None
        self._source: Source | None = None
        self._object_distance = math.inf
        self._defaults: SourceDefaults | None = None
        self._grid = GridSpec()
        self._surface_model: SurfaceModel = "ray"
        self._cache = CacheStatus(0, "idle", NO_LENS)
        self._preview: FieldCache | None = None
        self._full: FieldCache | None = None
        self._cache_tokens: list[_TierToken] = []  # build tokens of _preview / _full (set when they are dropped)
        self._queries: dict[Token, Generation] = {}  # in-flight section_at tokens
        self._preimport_thread: threading.Thread | None = None
        self._led_floors: dict[Generation, float | None] = {}  # LED cache floor of the current generation
        self._clear_pending = False  # a new system since the last build: its job clears the FFT caches first
        self._s_end: float | None = None  # set_s_end (v1.14); None: the automatic end
        self._auto_end: tuple[Generation, float] | None = None  # auto_s_end of that generation
        self._sections: OrderedDict[tuple[Generation, int, float], SectionResult] = OrderedDict()
        self._closed = False
        self._submit_lock = threading.RLock()
        self._last_submitted: Generation = 0
        self._scheduler = Scheduler()
        weakref.finalize(self, self._scheduler.shutdown, False)

    # -- state ------------------------------------------------------------------------------------

    @property
    def system(self) -> LensSystem | None:
        with self._cond:
            return self._system

    @property
    def source(self) -> Source | None:
        with self._cond:
            return self._source

    @property
    def generation(self) -> Generation:
        with self._cond:
            return self._gen

    def _glass_provider(self) -> GlassProvider:
        return self._glass if self._glass is not None else _default_glass()

    def _bump_locked(self) -> Generation:
        self._gen += 1
        self._drop_caches_locked()
        return self._gen

    def _drop_caches_locked(self) -> None:
        """Forget the caches and cancel their in-flight queries (a GSM cache checks its build token per mode)."""
        for token in self._cache_tokens:
            token.set()
        self._cache_tokens = []
        self._cancel_queries_locked(lambda g: g < self._gen)
        self._preview = self._full = None
        self._sections.clear()

    def _cancel_queries_locked(self, which: Callable[[Generation], bool]) -> None:
        for token, g in self._queries.items():
            if which(g):
                token.set()

    def _submit_warm(self, gen: Generation, warm: Callable[[CancelToken], None], tier: _TierToken) -> None:
        """Queue the warming of a published tier (module docstring); nothing for an overtaken generation."""
        with self._submit_lock:
            if self.generation != gen:
                return
            try:
                self._scheduler.submit(
                    "cache",
                    gen,
                    partial(_warm_job, warm, tier),
                    _ignore,
                    lane="background",
                    supersede=False,
                    helper=True,
                )
            except RuntimeError:  # closed meanwhile
                pass

    def _start_preimport(self) -> None:
        with self._cond:
            if self._preimport_thread is not None:
                return
            thread = self._preimport_thread = threading.Thread(target=_preimport, name="optray-preimport", daemon=True)
        thread.start()

    def _set_and_schedule(self, update: Callable[[], None], on_status: CacheCallback | None = None) -> Generation:
        with self._cond:
            update()
            gen = self._bump_locked()
        self._schedule(gen, on_status)
        return gen

    def open_lens(self, path: Path) -> LoadResult:
        result = load_zmx(Path(path), glass=self._glass_provider())
        if not result.ok or result.system is None:
            return result
        system = result.system
        self._start_preimport()

        def update() -> None:
            self._system = system
            self._clear_pending = True
            self._s_end = None
            self._defaults = _defaults_of(system)
            self._source = _default_source(self._defaults)
            self._object_distance = self._defaults.object_distance_mm

        self._set_and_schedule(update)
        return result

    def set_system(self, system: LensSystem) -> Generation:
        self._start_preimport()

        def update() -> None:
            self._system = system
            self._clear_pending = True
            self._s_end = None
            self._defaults = _defaults_of(system)
            if self._source is None:
                self._source = _default_source(self._defaults)
            if isinstance(self._source, LedSource | PointSource):
                self._object_distance = self._source.distance_mm
            else:
                self._object_distance = self._defaults.object_distance_mm

        return self._set_and_schedule(update)

    def zmx_defaults(self) -> SourceDefaults | None:
        with self._cond:
            return self._defaults

    def set_source(self, source: Source) -> Generation:
        if isinstance(source, LedSource | PointSource):
            _check_point_distance(source.distance_mm)

        def update() -> None:
            self._source = source
            if isinstance(source, LedSource | PointSource):  # D12: last write wins
                self._object_distance = source.distance_mm

        return self._set_and_schedule(update)

    def set_object_distance(self, distance_mm: float) -> Generation:
        if math.isnan(distance_mm):
            raise ValueError("object distance is NaN")

        def update() -> None:  # under the lock, before the bump: a rejected distance changes nothing
            if isinstance(self._source, LedSource | PointSource):
                _check_point_distance(distance_mm)
            self._object_distance = float(distance_mm)
            if isinstance(self._source, LedSource | PointSource):
                self._source = dataclasses.replace(self._source, distance_mm=float(distance_mm))

        return self._set_and_schedule(update)

    def set_grid(self, grid: GridSpec) -> Generation:
        def update() -> None:
            self._grid = grid

        return self._set_and_schedule(update)

    def set_surface_model(self, model: SurfaceModel) -> Generation:
        def update() -> None:
            self._surface_model = model

        return self._set_and_schedule(update)

    def set_s_end(self, s_end_mm: float | None) -> Generation:
        """v1.14: the end of the z range; ``None`` restores the automatic end (module docstring)."""
        end = None if s_end_mm is None else float(s_end_mm)
        if end is not None and not math.isfinite(end):
            raise ValueError(f"the z range end must be finite, got {end!r}")

        def update() -> None:
            if end is not None:
                start = self._s_range_locked()[0]
                if not end > start:
                    raise ValueError(f"the z range end {end} mm must lie after its start {start} mm")
            self._s_end = end

        return self._set_and_schedule(update)

    # -- cache ------------------------------------------------------------------------------------

    def rebuild_cache(self, on_status: CacheCallback | None = None) -> Generation:
        return self._set_and_schedule(lambda: None, on_status)

    def cache_status(self) -> CacheStatus:
        with self._cond:
            return self._cache

    def _idle_reason_locked(self) -> str:
        if self._system is None:
            return NO_LENS
        if self._source is None:
            return "no source"
        if isinstance(self._source, LedSource):
            return "LED source: sections come from start_led_section"
        if self._closed:
            return "session closed"
        return ""

    def _schedule(self, gen: Generation, on_status: CacheCallback | None) -> None:
        """Cancel older jobs and submit the cache build of ``gen`` (unless a newer generation exists)."""
        self._scheduler.supersede(gen)
        t0 = time.perf_counter()
        with self._cond:
            if gen != self._gen:
                return  # a newer setter schedules its own build
            reason = self._idle_reason_locked()
            if reason:
                status = CacheStatus(gen, "idle", reason)
            else:
                status = CacheStatus(gen, "building_preview", "preview")
                assert self._system is not None and self._source is not None
                gsm = isinstance(self._source, LaserSource) and tuple(self._source.m2) != (1.0, 1.0)
                inputs = _BuildInputs(
                    self._gsm_factory if gsm else self._pipeline_factory,
                    "gsm_pipeline" if gsm else "wave_pipeline",
                    _with_object_distance(self._system, self._object_distance),
                    self._glass_provider(),
                    self._source,
                    self._grid,
                    self._surface_model,
                    self._clear_pending,
                    self._s_range_locked()[1],
                )
                self._clear_pending = False
            self._cache = status
            self._cond.notify_all()
        if reason:
            _emit(on_status, status)
            return
        ref = weakref.ref(self)
        with self._submit_lock:
            if gen <= self._last_submitted or gen != self.generation:
                return
            self._last_submitted = gen
            try:
                self._scheduler.submit(
                    "cache",
                    gen,
                    partial(_build_job, ref, gen, inputs, on_status, t0),
                    partial(_on_cache_update, ref, gen, on_status, t0),
                    lane="interactive",
                )
            except RuntimeError:  # closed between the check above and the submit
                return
            if self.generation != gen:  # a setter on another thread bumped meanwhile (L1): no stale two-tier build
                self._scheduler.cancel(gen, "cache")

    # -- sections and views -----------------------------------------------------------------------

    def _system_locked(self) -> LensSystem:
        """The system with the session object distance (D12); ``ValueError`` without a lens."""
        if self._system is None:
            raise ValueError(NO_LENS)
        return _with_object_distance(self._system, self._object_distance)

    def _s_range_locked(self) -> tuple[float, float]:
        """(start, end), both finite (v1.14): the side view's start rule (F-gui-8), with a non-finite start (a ball
        lens's infinite image gap behind an object at infinity) replaced by the plane-wave lead before the last finite
        vertex; the end is ``set_s_end``'s value or :func:`auto_s_end`, computed once per generation."""
        system = self._system_locked()
        vs = vertex_s_mm(system)
        start = start_s(system, vs, self._source)
        if not math.isfinite(start):
            start = min(-0.2 * max(v for v in vs if math.isfinite(v)), -MIN_LEAD_MM)
        if self._s_end is not None and self._s_end > start:  # a later source may move the start past it: then auto
            return start, self._s_end
        if self._auto_end is None or self._auto_end[0] != self._gen:
            self._auto_end = (self._gen, auto_s_end(system, self._glass_provider(), self._source))
        return start, self._auto_end[1]

    def s_range(self) -> tuple[float, float]:
        with self._cond:
            return self._s_range_locked()

    def section_at(self, s_mm: float, *, tier: SectionTier = "auto") -> SectionResult:
        s_req = float(s_mm)
        if math.isnan(s_req):
            raise ValueError("s_mm is NaN")
        deadline = time.monotonic() + SECTION_WAIT_S
        with self._cond:
            while True:
                self._system_locked()
                gen, st = self._gen, self._cache
                if isinstance(self._source, LedSource):
                    raise ValueError(self._idle_reason_locked())
                best = self._full if self._full is not None else self._preview
                cache = self._preview if tier == "preview" and self._preview is not None else best
                if cache is not None:
                    break
                if st.generation == gen and st.state in ("failed", "cancelled", "idle"):
                    raise RuntimeError(f"no section cache ({st.state}): {st.message}")
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError(f"no section cache after {SECTION_WAIT_S} s ({st.state})")
                self._cond.wait(remaining)
            key = (gen, id(cache), s_req)
            hit = self._sections.get(key)
            if hit is not None:
                self._sections.move_to_end(key)
                return dataclasses.replace(hit)
            lo, hi = self._s_range_locked()
            query = Token()
            self._queries[query] = gen
            tokens = (query, *self._cache_tokens)
        try:
            with fft_threads_scope(SECTION_FFT_THREADS):
                result = build_section(cache, s_req, (lo, hi), gen, tier, cancel=query)
        except CancelledError as exc:
            if not any(token.is_cancelled() for token in tokens):
                raise
            with self._cond:
                why = (
                    "a newer generation exists"
                    if self._gen != gen
                    else "the session was closed"
                    if self._closed
                    else "cancelled"
                )
            raise RuntimeError(f"section cancelled: {why}") from exc
        finally:
            with self._cond:
                self._queries.pop(query, None)
        result.ideal = np.array(result.ideal, dtype=np.float64)  # may alias the cache's own arrays
        result.medium_mask = np.array(result.medium_mask, dtype=np.bool_)
        for arr in (result.wave, result.ideal, result.medium_mask):
            arr.flags.writeable = False  # shared between panels
        with self._cond:
            if self._gen == gen:
                self._sections[key] = result
                while len(self._sections) > SECTION_LRU:
                    self._sections.popitem(last=False)
        return dataclasses.replace(result)

    def side_view(
        self,
        n_rays: int = 11,
        *,
        fields: tuple[tuple[float, float], ...] = ((0.0, 0.0),),
        fan: FanKind = "meridional",
        plane: SideViewPlane = "yz",
    ) -> SideViewData:
        with self._cond:
            system = self._system_locked()
            source, gen = self._source, self._gen
            lo, hi = self._s_range_locked()
        assert source is not None  # a lens always has a source (set_system / open_lens seed one)
        glass = self._glass_provider()
        envelope = None
        if isinstance(source, LaserSource) and math.isfinite(lo) and math.isfinite(hi):
            s = np.linspace(lo, hi, ENVELOPE_MIN_SAMPLES)
            try:
                envelope = BeamEnvelope(s, *laser_envelope(system, glass, source, s))
            except (ValueError, ArithmeticError):  # no paraxial trace: the side view is still drawn
                envelope = None
        view = build_side_view(
            system, glass, _source_wl(source), n_rays, fields=fields, fan=fan, plane=plane, source=source,
            envelope=envelope, generation=gen,
        )  # fmt: skip
        view.s_range = (lo, hi)  # F-gui-8: the session's range (v1.14: its end may lie past the last surface)
        return view

    def lens_data(self) -> LensDataView:
        with self._cond:
            system, source = self._system_locked(), self._source
        assert source is not None
        return build_lens_data(system, self._glass_provider(), _source_wl(source))

    def paraxial(self) -> ParaxialSummary:
        return self.lens_data().paraxial

    # -- progressive jobs (W5) --------------------------------------------------------------------

    def _progressive_inputs(
        self, s_mm: float, *, clamp: bool = True
    ) -> tuple[LensSystem, Source, GridSpec, Generation, float, bool]:
        """(system copy, source, grid, generation, s, clamped?). ``clamp``: the section rule (NaN is a
        ValueError, s clamped to s_range()); otherwise s must be finite and is passed unchanged."""
        s_req = float(s_mm)
        if not clamp and not math.isfinite(s_req):
            raise ValueError(f"the image plane s must be finite, got {s_req}")
        if math.isnan(s_req):
            raise ValueError("s_mm is NaN")
        with self._cond:
            system, source, grid, gen = self._system_locked(), self._source, self._grid, self._gen
            lo, hi = self._s_range_locked()
        assert source is not None
        s = min(max(s_req, lo), hi) if clamp else s_req
        return system, source, grid, gen, s, s != s_req

    def start_led_section(self, s_mm: float, on_progress: ProgressCallback) -> Generation:
        system, led, grid, gen, s, clamped = self._progressive_inputs(s_mm)
        if not isinstance(led, LedSource):
            raise ValueError(LED_SECTION_NEEDS_LED)
        glass, fn, factory = self._glass_provider(), self._led_section_iter, self._pipeline_factory
        s_end = self.s_range()[1]  # r2-m1: the LED point-source cache also reaches the session end (b')
        label = vertex_s_mm(system)[-1]  # the image surface: the point cache's own range ends there
        ref = weakref.ref(self)
        s_used = [s]

        def floor_clamp() -> tuple[WaveWarning, ...]:
            """On the job thread: s below the LED cache floor is clamped onto it (I6 R2 M3)."""
            sess = ref()
            floor = sess._led_floor(gen, system, glass, led, grid, factory) if sess is not None else None
            if floor is None or s_used[0] >= floor:
                return ()
            s_used[0] = floor
            return () if clamped else (("s_clamped", S_CLAMPED_WARNING),)

        def make_iter(token: CancelToken) -> Iterable[ProgressiveAccumulator]:
            led_iter = fn if fn is not None else _resolve("led_section_iter")
            # only a plane past the image label needs the appended segment; one inside the old range is bitwise the
            # same without it, and the extension costs the first preview (drain #8: 165 -> 231 ms on AC-19)
            past = math.isfinite(label) and s_used[0] > label + _IMAGE_LABEL_TOL_MM
            kw = {"s_end_mm": s_end} if past and _takes_s_end(led_iter) else {}
            return led_iter(system, glass, led, s_used[0], grid, LED_PATCHES_DEFAULT, cancel=token, **kw)

        warnings = (("s_clamped", S_CLAMPED_WARNING),) if clamped else ()
        return self._start_progressive(
            "led", gen, make_iter, on_progress, warnings, floor_clamp, s_of=lambda: s_used[0]
        )  # fmt: skip

    def _led_floor(
        self,
        gen: Generation,
        system: LensSystem,
        glass: GlassProvider,
        led: LedSource,
        grid: GridSpec,
        factory: WavePipelineFactory | None,
    ) -> float | None:
        """s of the LED cache floor of generation ``gen`` (computed once per generation, on a job thread): the input
        plane of the on-axis point-source pipeline that ``led_section`` builds, behind which its cache has no field.
        None when the pipeline has no ``input_plane`` (an injected fake)."""
        with self._cond:
            if gen in self._led_floors:
                return self._led_floors[gen]
        try:
            make = factory if factory is not None else _resolve("wave_pipeline")
            cone_na = importlib.import_module(ENTRYPOINTS["led_section_iter"].split(":")[0]).cone_na
            point = PointSource(led.spectrum.center_um, (0.0, 0.0), led.distance_mm, cone_na(system, led))
            plane = getattr(make(system, glass, point, grid), "input_plane", None)
            floor = None if plane is None else float(plane(True).s_mm)
        except Exception:  # noqa: BLE001 - no floor: the LED iterator reports its own error for this system
            floor = None
        with self._cond:
            if gen == self._gen:
                self._led_floors = {gen: floor}
        return floor

    def start_mask_imaging(
        self,
        mask: Mask,
        out_s_mm: float,
        on_progress: ProgressCallback,
        *,
        n_points: int = ABBE_POINTS_DEFAULT,
    ) -> Generation:
        # the image of a finite-conjugate mask may lie past the last surface (s_range() ends there): no clamp
        system, source, grid, gen, s, _ = self._progressive_inputs(out_s_mm, clamp=False)
        glass, fn = self._glass_provider(), self._image_mask

        def make_iter(token: CancelToken) -> Iterable[ProgressiveAccumulator]:
            image = fn if fn is not None else _resolve("image_mask")
            return image(system, glass, source, mask, s, grid, token, n_points=n_points)

        warnings: tuple[WaveWarning, ...] = ()
        if isinstance(source, LaserSource) and tuple(source.m2) != (1.0, 1.0):
            warnings += (M2_NOT_MODELLED_WARNING,)
        return self._start_progressive("mask", gen, make_iter, on_progress, warnings)

    def _start_progressive(
        self,
        kind: ProgressKind,
        gen: Generation,
        make_iter: Callable[[CancelToken], Iterable[ProgressiveAccumulator]],
        on_progress: ProgressCallback,
        warnings: tuple[WaveWarning, ...] = (),
        prepare: Callable[[], tuple[WaveWarning, ...]] | None = None,
        *,
        s_of: Callable[[], float] | None = None,
    ) -> Generation:
        """Submit a background job of ``gen`` under the submit lock (same-kind supersession, generations in
        order). A start whose generation is already overtaken, or one after ``close()`` (W7 app L4), submits
        nothing and gets one cancelled terminal update ("cancelled: a newer generation exists" / "cancelled:
        session closed"); it never raises. A bump between that check and the submit (the setter's supersede may
        run first) is caught by the check after it. ``warnings``, and those ``prepare`` returns (run on the job thread
        before the iterator is made), ride on every update of the job. ``s_of`` gives the s the job computes
        (``ProgressUpdate.s_mm``, v1.13; an LED job, after ``prepare``'s floor clamp): it rides on every update,
        heartbeats and the terminal included; no heartbeat is sent before ``prepare`` has settled it (a
        cancel during ``prepare`` carries the s before the floor clamp)."""
        job = progressive_job(make_iter)

        def fn(ctx: JobContext) -> None:
            all_warnings = warnings + (prepare() if prepare is not None else ())
            if s_of is not None:
                ctx.set_s_mm(s_of())
            if all_warnings:
                ctx.report(0.0, warnings=all_warnings)
            job(ctx)

        s_now = s_of() if s_of is not None else None
        why = ""
        with self._submit_lock:  # re-entrant: a sink may start a job from a terminal delivered in here
            if self.generation != gen:
                why = "a newer generation exists"
            else:
                try:
                    self._scheduler.submit(
                        kind, gen, fn, on_progress, lane="background", s_mm=s_now, s_pending=s_of is not None
                    )  # fmt: skip
                except RuntimeError:  # the scheduler is shut down (L4): the same terminal as a stale start
                    why = "session closed"
                else:
                    if self.generation != gen:
                        self._scheduler.cancel(gen, kind)
        if why:  # delivered outside the lock
            upd = ProgressUpdate(
                kind, gen, 0.0, 0, 0, None, 0.0, 0.0, False, True, cancelled=True,
                message=f"cancelled: {why}", warnings=warnings, s_mm=s_now,
            )  # fmt: skip
            try:
                on_progress(upd)
            except Exception:  # noqa: BLE001 - a failing sink must not break the caller
                pass
        return gen

    # -- lifecycle --------------------------------------------------------------------------------

    def cancel(self, generation: Generation | None = None, kind: ProgressKind | None = None) -> None:
        """v1.12 (module docstring): ``kind=None`` with a generation is its background work (LED and mask jobs)
        only, never its laser cache build; ``cancel()`` is everything, in-flight sections included;
        ``"cache"`` is the laser build and the in-flight sections of ``generation`` (``None``: any);
        ``"led"`` / ``"mask"`` only that job kind."""
        if kind == "cache" or (kind is None and generation is None):
            with self._cond:
                self._cancel_queries_locked(lambda g: generation is None or g == generation)
        if kind is None and generation is not None:
            for k in _BACKGROUND_KINDS:
                self._scheduler.cancel(generation, k)
        else:
            self._scheduler.cancel(generation, kind)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            for token in self._cache_tokens:  # in-flight sections stop; the caches stay readable
                token.set()
            self._cancel_queries_locked(lambda g: True)
        self._scheduler.shutdown(wait=True)
        clear_caches()  # the jobs are stopped: free the FFT-layer caches (I6 R1 M3)
