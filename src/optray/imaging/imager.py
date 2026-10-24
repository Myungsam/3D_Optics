"""Abbe mask imaging (plan M6 l.542-548, §2(c) isoplanatic l.189-199, A5; ``ENTRYPOINTS["image_mask"]``).

:func:`image_mask` implements ``ImageMaskFn`` (contract v1.9, C4 ``n_points``): the incoherent sum, over
Abbe source points × spectrum samples, of the coherent image of ``illumination · t``. It yields a preview
accumulator first, then one full-grid accumulator after every batch of points.

Mask plane
----------
The contract ``Mask`` carries no position. The mask sits on the source's object plane (D12 keeps the
source distance and the object distance in sync):

- ``LedSource`` and ``PointSource``: ``s_m = −distance_mm``;
- ``PlaneWaveSource`` and ``LaserSource``: ``s_m = −DISZ`` of SURF 0 (``ValueError`` when infinite).

``s_m`` must lie before the SURF 1 vertex (``s_m < 0``). ``t`` is placed with its centre pixel
``(ny // 2, nx // 2)`` on the axis; outside its window the mask is opaque.

Illumination and source points (D18: a point of spatial frequency ν multiplies by ``exp(−2πi ν·r)``)
-----------------------------------------------------------------------------------------------------
- ``PlaneWaveSource``: one point (ν = 0). The envelope is the uniform disc of ``diameter_mm`` (area
  anti-aliased).
- ``LaserSource``: one point. The illumination is the TEM00 field of ``w0_mm``/``waist_s_mm`` on the mask
  plane. M² is not modelled: the illumination is coherent.
- ``PointSource``: one point, the direct-LED backlight rule below for the single emitter point ``xy_mm``.
- ``LedSource`` ``kohler``: an ideal (sine-condition) condenser of focal length ``f_condenser_mm`` maps
  the emitter point ``x_e`` to the plane wave ``n·sin θ = −x_e/f``, so ``ν = −x_e/(f·λ)``. Every point
  has the same weight (uniform emitter). The emission pattern becomes the mask envelope
  ``√(pattern(φ)/cos φ)`` with ``n·sin φ = r/f`` (radiometry below).
- ``LedSource`` ``direct`` (LEAD DECISION, W5): the emitter lies on the mask plane (D12), so the LED is a
  backlight. Each emitter sample ``x_e`` lights the whole mask as a unit-amplitude plane wave along its
  chief direction to the SURF 1 vertex, ``α = −x_e/√(x_e² + y_e² + D²)`` (``D = distance_mm``,
  ``ν = n·α/λ``), with the weight of the emitted power in its lattice cell, ``pattern(θ)/cos θ``
  (radiometry below, :func:`_direct_backlight_lattice`). This is partially coherent illumination with
  ``σ = (emitter half size)/(D·NA_obj)``, Köhler with ``f_cond = D`` to first order in ``x_e/D``: an
  emitter point at +x tilts the wave toward −x in both. (The lead brief writes Köhler as
  ``sin θ = x_e/f`` and so calls the direct sign opposite.) The sphere case "mask after the emitter"
  (``s_m > s_e``) cannot occur, because the mask plane IS ``−distance_mm`` for an LED.
- Radiometry (I5 R2 M3; LEAD DECISION: a weight is the emitted power into its lattice cell for the
  sampling measure used). ``pattern(θ) = emission_weight`` is the radiant intensity per steradian of an
  emitter patch (``cos^m θ`` for Lambertian m). Both LED lattices are uniform in the direction cosines
  (α, β) of the wave, so a lattice cell is ``dα·dβ``, and its solid angle is ``dΩ = dα·dβ/cos θ`` (the
  Jacobian of (α, β) on the unit sphere). Its power is therefore ``pattern(θ)·dΩ ∝ pattern(θ)/cos θ``,
  which is ``cos^(m−1) θ``. Lambertian m = 1 gives uniform weights: radiance is invariant.

  The same result comes per unit emitter area. The lead rule ``pattern·cos³θ`` (pattern × the lens's
  projected solid angle) holds per unit emitter area. A direction cell covers the emitter area
  ``dA_e = D²·dα·dβ/cos⁴θ`` (``x_e = −D·α/γ``), and ``cos^(m+3)/cos⁴ = cos^(m−1)``.

  Köhler with a sine-condition condenser maps mask height to direction cosine, ``r = n·f·α``. The mask
  irradiance is the power per direction cell divided by the cell's mask area ``(n f)²·dα·dβ``, again
  ``∝ pattern(φ)/cos φ``, so the amplitude envelope is its square root. The tests check this against a
  brute-force sphere quadrature, not against this formula.
- The emitter is the hard-edged RECTANGLE ``emitter_mm`` (full x/y sizes), as in
  ``sources.led.make_patches`` (USER DECISION 2026-10-22, replacing the inscribed ellipse). So the Köhler
  source is the square of half side σNA/λ in ν (AC-15: σ = NA_ill/NA with NA_ill = (emitter/2)/f, and a
  uniform square source in its Hopkins oracle).
- Spectrum: ``sources.led.sample_spectrum`` gives the λ samples. Each λ has its own lattice, its own
  reference build, and the weight of its spectrum sample.

Source lattice (C4)
-------------------
The points are the lattice ``ν = (i/L_x, j/L_y)`` (L = the mask window ``n·d``) whose emitter position
lies inside the emitter (rim included, 1e-12). For a window-periodic mask this sampling makes the
incoherent sum exact. AC-15 gives 121² = 14,641 points (L = 2.5 mm, half side 24 lp/mm). The on-axis point comes
first, then the rest in van der Corput order of their raster index, so every prefix is spread over the
source.

``n_points=None`` uses the whole lattice. ``n_points = K`` takes a stratified subset of K points over all
λ: K is split over λ by largest remainder of ``K·w_λ``, at least one point per λ when K reaches the number
of λ. Below that, some λ get no point, and a ``nyquist`` note says how many were computed. Within one λ the
subset is a farthest-point selection from the on-axis point, in lattice steps, up to ``FPS_MAX_POINTS``
points, and the first k points of the van der Corput order above that. Every lattice point adds its weight
to the nearest selected point (Voronoi weights), so each λ keeps its total weight.

Build and replay (C1, C2; plan l.195 isoplanatic reuse)
-------------------------------------------------------
For each λ, one reference build is made with ``ENTRYPOINTS["wave_pipeline"]`` and
``input_field = (on-axis illumination · t, pilot)``. The carrier source is a ``LaserSource`` with its
waist on the mask plane: it fixes λ, the axial chief ray and the frame. Its input plane
(``InputFieldPipeline.input_plane``) is then the mask plane whenever the pipeline allows it. Otherwise the
masked field is carried there by ``propagator.asm`` (forward or backward) in the object medium.

- The input-plane pitch is the mask pitch, coarsened to ``L/N`` when the mask would not fit in the tier's
  N. The pipeline grid is the caller's ``GridSpec`` with that pitch. The caller's pitch is the output
  pitch.
- The pilot is the second-moment (ISO 11146) embedded Gaussian of the masked on-axis field
  (:func:`_moment_pilot`): its waist and Rayleigh range follow the real beam, mask diffraction included.
  Plan §2.3(b) says "the illumination's pilot", but a TEM00 pilot as wide as the mask has a far too long
  z_R. Behind a lens it then predicts a tiny focus, and the Fresnel focus window cuts the mask's
  spectrum: AC-14 paraxial lost 40 % at the 2f plane. A TEM00 laser alone gives back its own Q. The full
  build's pilot holds the moments of the whole partially coherent beam (all tilts of that λ), so the frozen
  windows of the build (the Fresnel focus grid follows the pilot waist) also fit the tilted points. The
  preview build carries the on-axis point only. The input field is ``plane``, or ``sphere_quad`` when the
  mask plane lies outside the pilot's Rayleigh range.
- The reference build's input is the λ's first point: the on-axis point of a lattice, or the single tilted
  point of an off-axis ``PointSource`` (the preview too). That point is the build's own
  ``cache.at(out_s_mm)``. Every other point is
  ``cache.replay(illumination_p · t, out_s_mm)``: a linear phase in the shared axial-chief frame (A5) on
  the frozen grids of that build. ``replay_warnings()`` is read after every replay. A ``nyquist`` warning
  of a kind the build itself does not carry at ``out_s_mm`` (numbers ignored) means the tilted point broke
  the frozen grids. That point then gets a build of its own (exact, one build more). A ``nyquist`` note is
  added and ``MaskImageAccumulator.n_own_builds`` counts these points.
- Replay windows (W6 perf-sources owns this design): ONE reference build per λ, its pilot spanning all of that
  λ's tilts, is the tilt band; the own-build fallback above is the per-point escape. No band split or
  ``replay_na`` hint (W6-C3) is needed while the fallback stays rare (0 own builds on AC-14/AC-19).
- Threads (W6, prof-mask G): the replays of a λ run on a pool of the caller's ``wave.fft.fft_threads()`` budget
  (at most ``REPLAY_THREADS``), read live at every submit so a budget that drops mid-job stops new work until the
  running tasks drain (:class:`_InFlight`), each task under ``fft_threads_scope(1)`` (``replay_warnings`` are
  per calling thread, contract v1.11), the next λ's reference build overlapping them. Point images, notes and
  own-build counts are applied in point order, so the image and the warnings do not depend on thread timing.
  Every task checks ``cancel`` before its replay or build, and the iterator checks it every ``POLL_S`` while it
  waits, so a cancel ends the job within one replay.
- Output grid rule (I5 rca-mask C3). A coherent image's intensity has twice its field's band, so it is
  under-sampled at the field's own pitch, and area-resampling it to another pitch blurs it (rel. L2 0.084 at
  19.53 → 20 µm). On the build/replay path every point's complex FIELD is therefore resampled band-limited
  onto the output ``GridSpec`` (:func:`_field_intensity`, separable). For a finer target this is sinc
  interpolation at the native pitch. For a coarser one it is the anti-aliased decimation
  ``(d_in/d_out)·sinc((x_out − x_in)/d_out)``. An equal pitch is an exact crop/pad. Only then is it squared
  and summed. The Fourier-4f path returns an incoherent intensity sum only, with no field, so it alone uses
  ``ENTRYPOINTS["resample_to_grid"]`` (C3, area kernel). That resample is exact when the image pitch
  ``|m|·d`` equals the output pitch, as in AC-15. When ``grid.dx_mm`` is None, the output pitch is the
  native pitch of the first full-tier result; on the 4f path it is ``max(|m|·d, n_mask·|m|·d/grid.n)`` per axis,
  as ``_tier`` sizes the build path, so a mask wider than ``grid.n`` samples is shown whole on both tiers (W7 L1).

Fourier-4f dispatch (AC-15 path, ``imaging.fourier4f.fourier4f_image``)
-----------------------------------------------------------------------
``fourier4f_image`` replaces build and replay (same result as the periodic ASM on the same grid) when ALL
of these hold (:func:`fourier4f_layout`):

1. ``mask.periodic``;
2. SURF 0 and every surface after it are in air. Every surface is ``PARAXIAL`` or a flat ``STANDARD``
   without decenters, mirrors or COORDBRK, and every DISZ is finite (the image surface's DISZ is free);
3. exactly two ``PARAXIAL`` surfaces, with finite ``f1, f2 > 0``, separated by ``f1 + f2``;
4. exactly one aperture in the system: a centred, unobscured circle (``r_min = 0``, ``a = b``) on a
   non-PARAXIAL surface ``f1`` after lens 1 (the shared Fourier plane);
5. the mask plane is ``f1`` before lens 1, and ``out_s_mm`` is ``f2`` after lens 2;
6. the on-axis illumination is flat over the mask window: ``|u/u(0) − 1| ≤ ILLUMINATION_FLAT_TOL`` at
   every pixel centre. A plane-wave disc must cover every pixel centre.

Positions agree within ``FOURIER4F_GEOM_TOL·(f1 + f2)``. The 4f image is computed on the mask grid in
mask orientation. It is turned onto the image (``m = −f2/f1``: both axes reversed about the centre pixel,
pitch ``|m|·d``) and resampled to the output ``GridSpec``. The 4f stop is paraxial
(``|ν| ≤ ρ/(λ f1)``, NA = ρ/f1), as AC-15 defines it.
The 4f result equals the periodic ASM on the same grid. The non-periodic build/replay path through the real
pipeline currently differs from it by 20-25 % (rel. L2) on hard-edged asymmetric masks (I5 R2 H2). That is a
pipeline routing issue for pilot-m2 P3; gratings (AC-15 full-path check) are not affected.

Output and progress
-------------------
- The preview (``IntensityAccumulator(1, is_preview=True)``) is the first point of the centre λ, built at
  the preview tier (``preview_n``) and resampled with ``tier="preview"``. When ``preview_n >= n`` the full
  build of the centre λ gives it (one build less). The centre λ is processed first.
- Then one full accumulator (``n_total`` = all points over all λ) is yielded after every batch
  (``BATCH_POINTS`` replays; ``FOURIER4F_BATCH_POINTS`` 4f points, ``FOURIER4F_BATCH_POINTS_2D`` for a mask
  that is not y-invariant). The last one has
  ``n_done == n_total``.
- ``image()`` is the weight-normalised incoherent sum. The accumulators are :class:`MaskImageAccumulator`
  and carry ``warnings``: the build warnings at ``out_s_mm``, the replay warnings, and the fallback notes,
  with the first warning of each kind kept.
- ``cancel`` is checked before every build and batch. A cancelled token raises
  ``concurrent.futures.CancelledError``, as ``WavePipeline.build_cache`` does.
"""

from __future__ import annotations

import importlib
import math
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.spatial import cKDTree

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.glass_types import GlassProvider
from optray.contracts.source_imaging_types import (
    LaserSource,
    LedSource,
    Mask,
    PlaneWaveSource,
    PointSource,
    ProgressiveAccumulator,
    Source,
)
from optray.contracts.wave_types import (
    APERTURE_SUPERSAMPLE,
    FIELD_DTYPE,
    CancelToken,
    Field,
    GridSpec,
    InputPlane,
    Medium,
    PilotState,
    ReplayableFieldCache,
    WaveWarning,
)
from optray.contracts.zmx_types import PARAXIAL_FOCAL_PARM, LensSystem
from optray.imaging.accumulate import IntensityAccumulator
from optray.sources.led import emission_weight, sample_spectrum
from optray.wave.fft import fft_threads, fft_threads_scope, on_clear_caches

__all__ = [
    "BATCH_POINTS",
    "FOURIER4F_BATCH_POINTS",
    "FOURIER4F_BATCH_POINTS_2D",
    "FOURIER4F_GEOM_TOL",
    "ILLUMINATION_FLAT_TOL",
    "AbbePoints",
    "MaskImageAccumulator",
    "abbe_points",
    "fourier4f_layout",
    "image_mask",
    "mask_plane_s",
]

BATCH_POINTS = 8  # replays per yielded full accumulator
REPLAY_THREADS = 4  # cap of the Abbe point pool (prof-mask G; R8 / wave.fft budget <= 4)
POLL_S = 0.02  # the iterator checks cancel this often while it waits for a pool task
FOURIER4F_BATCH_POINTS = 2048  # source points per fourier4f call / yield (y-invariant mask: 1D transforms)
FOURIER4F_BATCH_POINTS_2D = 64  # the same for a 2D mask, so cancel is checked every few hundred ms
FOURIER4F_GEOM_TOL = 1e-9  # relative to f1 + f2
ILLUMINATION_FLAT_TOL = 1e-3  # |u/u(0) − 1| over the mask window for the 4f dispatch
_RIM_TOL = 1e-12  # lattice points on the emitter rim are inside
BAND_CACHE_MAX_BYTES = 96 * 2**20  # band-operator LRU cap (two 2048² operators plus small ones)
FPS_MAX_POINTS = 1024  # farthest-point subsets up to this size, van der Corput prefix above
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_SURFACE_ID = re.compile(r"((?:면|surface|Surface|surfaces) )(\d+(?:\.\.\d+)?)")

F64 = NDArray[np.float64]
C128 = NDArray[np.complex128]


# --- lazily resolved collaborators (monkeypatched by the unit tests) ----------------------------------


def _resolve(key: str) -> Callable[..., object]:
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _pipeline_factory() -> Callable[..., object]:
    return _resolve("wave_pipeline")


def _resample() -> Callable[..., object]:
    return _resolve("resample_to_grid")


def _asm() -> Callable[..., object]:
    return _resolve("propagator.asm")


def _fourier4f() -> Callable[..., NDArray[np.float64]]:
    return importlib.import_module("optray.imaging.fourier4f").fourier4f_image


# --- geometry -------------------------------------------------------------------------------------------


def _wavelengths(source: Source) -> tuple[F64, F64]:
    if isinstance(source, LedSource):
        return sample_spectrum(source.spectrum)
    return np.array([source.wl_um]), np.array([1.0])


def mask_plane_s(system: LensSystem, source: Source) -> float:
    """The mask plane s (D19) for ``source`` (module docstring, "Mask plane")."""
    if isinstance(source, LedSource | PointSource):
        s = -float(source.distance_mm)
    else:
        s = -float(system.surfaces[0].thickness)
    if not math.isfinite(s):
        raise ValueError("image_mask: the object plane is at infinity; the mask needs a finite object distance")
    if s >= 0.0:
        raise ValueError(f"image_mask: the mask plane s = {s:g} mm must lie before the SURF 1 vertex")
    return s


def _vertex_s(system: LensSystem) -> list[float]:
    """Unfolded vertex s of every surface (D19, s = 0 at SURF 1; SURF 0 gets −DISZ0)."""
    out = [-float(system.surfaces[0].thickness), 0.0]
    for surf in system.surfaces[1:-1]:
        out.append(out[-1] + float(surf.thickness))
    return out


def fourier4f_layout(system: LensSystem, s_mask: float, out_s_mm: float) -> tuple[float, float, float] | None:
    """``(f1, f2, stop radius)`` when the system, mask plane and output plane form the Fourier-4f
    telecentric layout of the module docstring (rules 2-5), else None."""
    surfs = system.surfaces
    if surfs[0].glass_name is not None or surfs[0].model_glass is not None:
        return None
    vs = _vertex_s(system)
    lenses: list[tuple[int, float]] = []
    stops: list[int] = []
    for k, surf in enumerate(surfs[1:], start=1):
        if surf.kind not in ("STANDARD", "PARAXIAL") or (surf.kind == "STANDARD" and surf.curv != 0.0):
            return None
        if surf.glass_name is not None or surf.model_glass is not None or surf.is_mirror:
            return None
        if surf.before is not None or surf.after is not None:
            return None
        if k < len(surfs) - 1 and not math.isfinite(surf.thickness):
            return None
        if surf.kind == "PARAXIAL":
            f = dict(surf.parm).get(PARAXIAL_FOCAL_PARM, math.inf)
            if not (math.isfinite(f) and f > 0.0) or surf.apertures:
                return None
            lenses.append((k, float(f)))
        elif surf.apertures:
            stops.append(k)
    if len(lenses) != 2 or len(stops) != 1 or len(surfs[stops[0]].apertures) != 1:
        return None
    ap = surfs[stops[0]].apertures[0]
    if ap.kind != "circ" or ap.obscuration or ap.r_min != 0.0 or ap.a != ap.b or ap.dx != 0.0 or ap.dy != 0.0:
        return None
    if not ap.a > 0.0:
        return None
    (k1, f1), (k2, f2) = lenses
    tol = FOURIER4F_GEOM_TOL * (f1 + f2)
    checks = (
        vs[k2] - vs[k1] - (f1 + f2),
        vs[stops[0]] - (vs[k1] + f1),
        s_mask - (vs[k1] - f1),
        out_s_mm - (vs[k2] + f2),
    )
    if any(abs(c) > tol for c in checks):
        return None
    return f1, f2, float(ap.a)


# --- source points --------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class AbbePoints:
    """Abbe points of one wavelength: ``nu`` (K, 2) in lp/mm (D18 tilt ``exp(−2πi ν·r)``), on-axis point
    first, and ``weight`` (K,) summing to the spectrum weight of ``wl_um``."""

    wl_um: float
    nu: F64
    weight: F64


def _inside_emitter(x: F64, y: F64, full: tuple[float, float]) -> NDArray[np.bool_]:
    """Inside the rectangular emitter of full sizes ``full`` centred on the axis (rim included, USER
    DECISION 2026-10-22); a zero size keeps only v = 0."""
    inside = np.ones(np.broadcast_shapes(x.shape, y.shape), bool)
    for v, size in ((x, full[0]), (y, full[1])):
        inside &= np.abs(v) <= 0.5 * size * (1.0 + _RIM_TOL)
    return inside


def _radical_inverse(i: NDArray[np.int64]) -> F64:
    """Base-2 van der Corput value of each index."""
    out = np.zeros(i.shape)
    f = 0.5
    i = i.copy()
    while np.any(i):
        out += f * (i & 1)
        i >>= 1
        f *= 0.5
    return out


def _direct_backlight_lattice(
    led: LedSource, wl_um: float, n_obj: float, window: tuple[float, float]
) -> tuple[F64, F64]:
    """LEAD DECISION (W5, direct LED as a backlight): emitter point ``x_e`` on the mask plane lights the whole
    mask as a unit-amplitude plane wave along its chief direction to the SURF 1 vertex,
    ``α = −x_e/√(x_e² + y_e² + D²)`` (``D = distance_mm``, ``ν = n·α/λ``), weighted by the emitted power in
    its direction-cosine cell, ``emission_weight/cos θ`` (module docstring, "Radiometry"). Partially coherent
    illumination with σ = (emitter half size)/(D·NA_obj), i.e. Köhler with ``f_cond = D`` to first order.
    Points are the 1/L lattice inside the emitter rectangle; unordered."""
    lam = wl_um * 1e-3
    d = float(led.distance_mm)
    ex, ey = led.emitter_mm
    nux, nuy = _lattice_box(
        window, n_obj * 0.5 * ex / math.hypot(0.5 * ex, d) / lam, n_obj * 0.5 * ey / math.hypot(0.5 * ey, d) / lam
    )
    a, b = lam * nux / n_obj, lam * nuy / n_obj  # direction cosines of the wave
    g2 = 1.0 - a * a - b * b
    g = np.sqrt(np.where(g2 > 0.0, g2, 1.0))  # cos θ
    xe, ye = -d * a / g, -d * b / g  # the emitter point whose chief ray has that direction
    keep = (g2 > 0.0) & _inside_emitter(xe, ye, led.emitter_mm)
    w = emission_weight(led, xe[keep] / d, ye[keep] / d) / g[keep]  # pattern · dΩ/(dα dβ)
    return np.stack([nux[keep], nuy[keep]], axis=1), np.asarray(w, dtype=np.float64)


def _lattice_box(window: tuple[float, float], rx: float, ry: float) -> tuple[F64, F64]:
    """Every 1/L lattice frequency (x, y) of the box of half sides (rx, ry) in lp/mm, one step of margin."""
    lx, ly = window
    mx, my = math.ceil(rx * lx) + 1, math.ceil(ry * ly) + 1
    jj, ii = np.meshgrid(np.arange(-my, my + 1), np.arange(-mx, mx + 1), indexing="ij")
    return ii.ravel() / lx, jj.ravel() / ly


def _lattice(
    source: Source, wl_um: float, index: Callable[[float], float], window: tuple[float, float]
) -> tuple[F64, F64]:
    """Unordered points ``nu`` (K, 2) in lp/mm and relative weights (K,) of one λ."""
    lam = wl_um * 1e-3
    if isinstance(source, PlaneWaveSource | LaserSource):
        return np.zeros((1, 2)), np.ones(1)
    if isinstance(source, PointSource):  # one backlight point (the direct-LED rule)
        x, y = source.xy_mm
        rho = math.sqrt(x * x + y * y + source.distance_mm**2)
        return np.array([[-x, -y]]) * float(index(wl_um)) / (rho * lam), np.ones(1)
    if source.illumination != "kohler":
        return _direct_backlight_lattice(source, wl_um, float(index(wl_um)), window)
    if source.f_condenser_mm is None or not source.f_condenser_mm > 0.0:
        raise ValueError("image_mask: a Köhler LED needs f_condenser_mm > 0")
    f = float(source.f_condenser_mm)  # ν = −x_e/(f·λ) holds in any object medium
    nux, nuy = _lattice_box(window, 0.5 * source.emitter_mm[0] / (f * lam), 0.5 * source.emitter_mm[1] / (f * lam))
    keep = _inside_emitter(-f * lam * nux, -f * lam * nuy, source.emitter_mm)
    return np.stack([nux[keep], nuy[keep]], axis=1), np.ones(int(keep.sum()))


def _order(steps: F64) -> NDArray[np.int64]:
    """On-axis point first, the rest in van der Corput order of their raster index."""
    on_axis = np.all(steps == 0.0, axis=1)
    centre, rest = np.flatnonzero(on_axis), np.flatnonzero(~on_axis)
    rest = rest[np.argsort(_radical_inverse(np.arange(len(rest), dtype=np.int64)), kind="stable")]
    return np.concatenate([centre, rest])


def _subset(steps: F64, w: F64, k: int) -> tuple[NDArray[np.int64], F64]:
    """Stratified subset of ``k`` points (nearest to the axis first) with Voronoi-summed weights.

    Up to ``FPS_MAX_POINTS`` it is a farthest-point selection (O(N·k)). Above that it is the first k points
    of the van der Corput order (:func:`_order`), with the Voronoi weights from a k-d tree (O(N log k)), so
    subsets of 10⁵ points stay cheap."""
    if k > FPS_MAX_POINTS:
        sel = _order(steps)[:k]
        owner = cKDTree(steps[sel]).query(steps)[1]
        return sel.astype(np.int64), np.bincount(owner, weights=w, minlength=k)
    first = int(np.argmin(np.einsum("ij,ij->i", steps, steps)))
    chosen = [first]
    diff = steps - steps[first]
    d2 = np.einsum("ij,ij->i", diff, diff)
    nearest = np.zeros(len(steps), np.int64)
    for c in range(1, k):
        nxt = int(np.argmax(d2))
        chosen.append(nxt)
        diff = steps - steps[nxt]
        dn = np.einsum("ij,ij->i", diff, diff)
        nearest[dn < d2] = c
        d2 = np.minimum(d2, dn)
    return np.asarray(chosen, np.int64), np.bincount(nearest, weights=w, minlength=k)


def _split(total: int, w: F64) -> NDArray[np.int64]:
    """Split of ``total`` points over the λ weights ``w``: one point per λ first when ``total >= len(w)``,
    then the rest by largest remainder of ``rest·w`` (one pass, no recursion; I5 re-review N1)."""
    base = np.ones(len(w), np.int64) if total >= len(w) else np.zeros(len(w), np.int64)
    rest = total - int(base.sum())
    share = rest * w / w.sum()
    out = np.floor(share).astype(np.int64)
    out[np.argsort(-(share - out), kind="stable")[: rest - int(out.sum())]] += 1
    return base + out


def abbe_points(
    source: Source,
    window: tuple[float, float],
    *,
    n_obj: Callable[[float], float] | float = 1.0,
    n_points: int | None = None,
) -> list[AbbePoints]:
    """Abbe points per λ for a mask window ``(L_x, L_y)`` in mm (module docstring, C4).

    ``n_obj`` is the object-medium index, or a function of λ (µm) giving it. ``n_points`` None takes the
    whole lattice, an int a stratified subset of that size over all λ."""
    if n_points is not None and n_points < 1:
        raise ValueError(f"n_points must be >= 1 or None, got {n_points}")
    index = n_obj if callable(n_obj) else (lambda _wl: float(n_obj))  # type: ignore[misc]
    wls, wws = _wavelengths(source)
    lattices = [_lattice(source, float(wl), index, window) for wl in wls]
    counts = np.array([len(w) for _, w in lattices])
    take = counts if n_points is None or n_points >= counts.sum() else np.minimum(_split(n_points, wws), counts)
    out: list[AbbePoints] = []
    for wl, wv, (nu, w), k in zip(wls, wws, lattices, take, strict=True):
        if k == 0:
            continue
        steps = nu * np.asarray(window, dtype=np.float64)  # lattice steps (integers on the 1/L lattice)
        if k < len(w):
            sel, w = _subset(steps, w, int(k))
        else:
            sel = _order(steps)
            w = w[sel]
        out.append(AbbePoints(float(wl), nu[sel], float(wv) * w / w.sum()))
    return out


# --- illumination ---------------------------------------------------------------------------------------


def _coords(shape: tuple[int, ...], dx: float, dy: float) -> tuple[F64, F64]:
    ny, nx = shape
    return (np.arange(nx) - nx // 2)[None, :] * dx, (np.arange(ny) - ny // 2)[:, None] * dy


def _disc(radius: float, shape: tuple[int, ...], dx: float, dy: float) -> F64:
    """Area-anti-aliased uniform disc (``APERTURE_SUPERSAMPLE``² sub-samples per pixel)."""
    x, y = _coords(shape, dx, dy)
    offsets = (np.arange(APERTURE_SUPERSAMPLE) + 0.5) / APERTURE_SUPERSAMPLE - 0.5
    acc = np.zeros(shape)
    for oy in offsets:
        for ox in offsets:
            acc += np.hypot(x + ox * dx, y + oy * dy) <= radius
    return acc / APERTURE_SUPERSAMPLE**2


def _laser_q(source: LaserSource, s_mm: float, n: float) -> C128:
    """Reduced 2×2 Q of the TEM00 illumination at ``s_mm`` (contract: Q = q/n, q = z + i·zR)."""
    lam = source.wl_um * 1e-3
    q = [(s_mm - source.waist_s_mm) + 1j * math.pi * w0 * w0 * n / lam for w0 in source.w0_mm]
    return np.diag(q).astype(np.complex128) / n


def _envelope(
    source: Source, s_mask: float, wl_um: float, n: float, shape: tuple[int, ...], dx: float, dy: float
) -> C128:
    """On-axis illumination on the mask plane: the full field without the per-point tilt."""
    if isinstance(source, PlaneWaveSource):
        return _disc(0.5 * source.diameter_mm, shape, dx, dy).astype(np.complex128)
    x, y = _coords(shape, dx, dy)
    if isinstance(source, LaserSource):
        q_inv = np.linalg.inv(_laser_q(source, s_mask, n))
        k0 = 2.0 * math.pi / (wl_um * 1e-3)
        return np.exp(-0.5j * k0 * (q_inv[0, 0] * x * x + q_inv[1, 1] * y * y))
    if isinstance(source, LedSource) and source.illumination == "kohler":
        f = float(source.f_condenser_mm)  # type: ignore[arg-type]
        s2 = (x * x + y * y) / (n * f) ** 2  # sin²φ of the emitter ray landing at r
        inside = s2 < 1.0
        c = np.sqrt(np.where(inside, 1.0 - s2, 1.0))
        amp = np.sqrt(emission_weight(source, x / (n * f) / c, y / (n * f) / c) / c)  # pattern · dΩ/dA_mask
        return np.where(inside, amp, 0.0).astype(np.complex128)
    return np.ones(shape, np.complex128)


def _flat_for_4f(source: Source, s_mask: float, shape: tuple[int, ...], dx: float, dy: float) -> bool:
    """Dispatch rule 6: the on-axis illumination is flat over the mask window."""
    if isinstance(source, PlaneWaveSource):
        x, y = _coords(shape, dx, dy)
        return bool(np.max(np.hypot(x, y)) <= 0.5 * source.diameter_mm * (1.0 + FOURIER4F_GEOM_TOL))
    env = _envelope(source, s_mask, float(_wavelengths(source)[0][0]), 1.0, shape, dx, dy)
    u0 = env[shape[0] // 2, shape[1] // 2]
    return bool(abs(u0) > 0.0 and np.max(np.abs(env / u0 - 1.0)) <= ILLUMINATION_FLAT_TOL)


def _tilt(nu: F64, x: F64, y: F64) -> C128:
    """``exp(−2πi ν·r)`` on the (1, nx) × (ny, 1) axes, as the outer product of its two 1-D factors."""
    return np.exp(-2j * math.pi * nu[1] * y) * np.exp(-2j * math.pi * nu[0] * x)


# --- mask placement and output --------------------------------------------------------------------------


def _mask_on_grid(mask: Mask, t: NDArray, shape: tuple[int, ...], dx: float, dy: float) -> C128:
    """``t`` on a centred ``shape`` grid of pitch (dx, dy); opaque outside the mask window."""
    nym, nxm = t.shape
    ny, nx = shape
    if math.isclose(dx, mask.dx_mm, rel_tol=1e-9) and math.isclose(dy, mask.dy_mm, rel_tol=1e-9):
        out = np.zeros((ny, nx), np.complex128)
        oy, ox = ny // 2 - nym // 2, nx // 2 - nxm // 2
        y0, x0, y1, x1 = max(oy, 0), max(ox, 0), min(oy + nym, ny), min(ox + nxm, nx)
        out[y0:y1, x0:x1] = t[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
        return out
    src = np.asarray(t, dtype=np.complex128)
    size = (max(1, round(dy / mask.dy_mm)), max(1, round(dx / mask.dx_mm)))
    parts = [src.real, src.imag] if np.iscomplexobj(t) else [src.real]  # a real mask has no imaginary part to map
    if size != (1, 1):  # coarser target: box anti-alias first
        parts = [ndimage.uniform_filter(p, size, mode="constant") for p in parts]
    # an even box is centred half a pixel before its index (scipy origin 0): sample half a pixel later
    shift = [0.5 if s % 2 == 0 else 0.0 for s in size]
    x, y = _coords(shape, dx, dy)
    coords = np.stack(np.broadcast_arrays(y / mask.dy_mm + nym // 2 + shift[0], x / mask.dx_mm + nxm // 2 + shift[1]))
    mapped = [ndimage.map_coordinates(p, coords, order=1, mode="constant", cval=0.0) for p in parts]
    return mapped[0] + 1j * mapped[1] if len(mapped) == 2 else mapped[0].astype(np.complex128)


def _reverse_about_centre(img: F64) -> F64:
    """Both axes reversed about the centre pixel ``n // 2`` (periodic wrap for even n)."""
    ny, nx = img.shape
    iy = (2 * (ny // 2) - np.arange(ny)) % ny
    ix = (2 * (nx // 2) - np.arange(nx)) % nx
    return img[np.ix_(iy, ix)]


def _kind(warning: WaveWarning) -> tuple[str, str]:
    """A warning with every measured value blanked, so the same check on another point or call is the same
    kind. Only surface ids (``면 k``, ``면 a..b``, ``surface k``) are kept, so a new surface is a new kind.
    A value is blanked whether it prints as a float or as an integer: ``.3g`` prints 3.0 as ``3``."""
    text = warning[1]
    parts, pos = [], 0
    for m in _SURFACE_ID.finditer(text):
        parts += [_NUMBER.sub("#", text[pos : m.start()]), m.group(1), m.group(2)]
        pos = m.end()
    parts.append(_NUMBER.sub("#", text[pos:]))
    return warning[0], "".join(parts)


class MaskImageAccumulator(IntensityAccumulator):
    """``IntensityAccumulator`` with two documented extra attributes (not in the ``ProgressiveAccumulator``
    Protocol; the session reads them with ``getattr``):

    - ``warnings: list[WaveWarning]``: the wave warnings of the points summed so far (build warnings at
      ``out_s_mm``, per-point replay warnings, fallback notes), the first of each kind (:func:`_kind`), in
      arrival order;
    - ``n_own_builds``: the number of points that needed a build of their own."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.warnings: list[WaveWarning] = []
        self.n_own_builds = 0

    def note(self, warnings: Iterable[WaveWarning]) -> None:
        seen = {_kind(w) for w in self.warnings}
        new = []
        for w in warnings:
            if _kind(w) not in seen:
                seen.add(_kind(w))
                new.append(w)
        self.warnings.extend(new)


_BAND_CACHE: OrderedDict[tuple[int, int, float, float], F64] = OrderedDict()
_BAND_CACHE_LOCK = threading.Lock()


def _band_cache_bytes() -> int:
    with _BAND_CACHE_LOCK:
        return sum(op.nbytes for op in _BAND_CACHE.values())


@on_clear_caches  # wave.fft.clear_caches() (a session's close, cache drops) empties it too (I6 R1 M3)
def _band_cache_clear() -> None:
    with _BAND_CACHE_LOCK:
        _BAND_CACHE.clear()


def _band_operator(n_out: int, n_in: int, d_out: float, d_in: float) -> F64:
    """(n_out, n_in) band-limited resampling matrix between centred grids (chief at ``n // 2``): sinc at the
    input pitch for a finer or equal target (exact crop/pad when equal), anti-aliased decimation
    ``(d_in/d_out)·sinc((x_out − x_in)/d_out)`` for a coarser one.

    Cached in an LRU bounded by ``BAND_CACHE_MAX_BYTES`` (I5 R3c F8: a 2048² operator is 33.5 MB, and own
    builds bring new pitches); an operator larger than the cap is not cached. Thread-safe (background lanes)."""
    key = (n_out, n_in, d_out, d_in)
    with _BAND_CACHE_LOCK:
        op = _BAND_CACHE.get(key)
        if op is not None:
            _BAND_CACHE.move_to_end(key)
            return op
    op = _make_band_operator(n_out, n_in, d_out, d_in)
    if op.nbytes <= BAND_CACHE_MAX_BYTES:
        with _BAND_CACHE_LOCK:
            _BAND_CACHE[key] = op
            total = sum(o.nbytes for o in _BAND_CACHE.values())
            while total > BAND_CACHE_MAX_BYTES:
                total -= _BAND_CACHE.popitem(last=False)[1].nbytes
    return op


def _make_band_operator(n_out: int, n_in: int, d_out: float, d_in: float) -> F64:
    x_out = (np.arange(n_out) - n_out // 2) * d_out
    x_in = (np.arange(n_in) - n_in // 2) * d_in
    if math.isclose(d_out, d_in, rel_tol=1e-9):
        op = (np.rint(x_out[:, None] / d_in) == np.rint(x_in[None, :] / d_in)).astype(np.float64)
    elif d_out < d_in:
        op = np.sinc((x_out[:, None] - x_in[None, :]) / d_in)
    else:
        op = (d_in / d_out) * np.sinc((x_out[:, None] - x_in[None, :]) / d_out)
    op.flags.writeable = False
    return op


def _field_intensity(field: Field, n: int, dx: float, dy: float) -> F64:
    """|u|² of ``field`` after band-limited resampling of the complex envelope onto the centred ``n × n``
    grid of pitch (dx, dy) (module docstring, "Output grid rule"). The reference phase is unit-modulus, so the
    envelope's intensity is the field's."""
    if field.representation == "pupil_dc":
        raise ValueError("image_mask: the pipeline returned a pupil_dc field at the image plane")
    u = np.asarray(field.u, dtype=np.complex128)
    ny, nx = u.shape
    if math.isclose(dx, field.dx, rel_tol=1e-9) and math.isclose(dy, field.dy, rel_tol=1e-9):
        v = np.zeros((n, n), np.complex128)  # equal pitch: exact centred crop/pad, no matmul
        oy, ox = n // 2 - ny // 2, n // 2 - nx // 2
        y0, x0, y1, x1 = max(oy, 0), max(ox, 0), min(oy + ny, n), min(ox + nx, n)
        v[y0:y1, x0:x1] = u[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
    else:
        oy, ox = _band_operator(n, ny, dy, field.dy), _band_operator(n, nx, dx, field.dx).T
        v = (oy @ u.real @ ox) + 1j * (oy @ u.imag @ ox)  # real matmuls: no complex upcast of the operators
    return v.real**2 + v.imag**2


class _Output:
    """Puts point images on the output ``GridSpec`` and feeds the accumulators: fields band-limited
    (:meth:`field_image`), 4f intensities through ``resample_to_grid`` (:meth:`add`)."""

    def __init__(self, grid: GridSpec, n_total: int) -> None:
        self.grid = grid
        self.n_total = n_total
        self.acc: MaskImageAccumulator | None = None
        self.pending: list[WaveWarning] = []  # warnings seen before the full accumulator exists
        self.own_builds = 0

    def preview(self, img: F64, dx: float, dy: float, warnings: Iterable[WaveWarning] = ()) -> MaskImageAccumulator:
        g = self.grid
        if g.dx_mm is None or g.dy_mm is None:
            pitch = (dx, dy)
        else:
            pitch = (g.dx_mm * g.n / g.preview_n, g.dy_mm * g.n / g.preview_n)
        acc = MaskImageAccumulator(1, *pitch, is_preview=True)
        acc.note(warnings)
        acc.add(np.asarray(_resample()(img, g, tier="preview", src_dx_mm=dx, src_dy_mm=dy), dtype=np.float64))
        return acc

    def field_image(self, field: Field, preview: bool) -> F64:
        """``field`` as an intensity on the output grid of its tier (fixes the full pitch on first use)."""
        g = self.grid
        if g.dx_mm is None or g.dy_mm is None:
            if preview:
                return _field_intensity(field, g.preview_n, field.dx, field.dy)
            self.grid = g = replace(g, dx_mm=field.dx, dy_mm=field.dy)
        if preview:
            s = g.n / g.preview_n
            return _field_intensity(field, g.preview_n, g.dx_mm * s, g.dy_mm * s)  # type: ignore[operator]
        return _field_intensity(field, g.n, g.dx_mm, g.dy_mm)  # type: ignore[arg-type]

    def preview_image(
        self, img: F64, pitch: tuple[float, float], warnings: Iterable[WaveWarning]
    ) -> MaskImageAccumulator:
        """A preview accumulator holding ``img``, already on the preview grid."""
        acc = MaskImageAccumulator(1, *pitch, is_preview=True)
        acc.note(warnings)
        acc.add(img)
        return acc

    def preview_pitch(self, field: Field) -> tuple[float, float]:
        g = self.grid
        if g.dx_mm is None or g.dy_mm is None:
            return field.dx, field.dy
        return g.dx_mm * g.n / g.preview_n, g.dy_mm * g.n / g.preview_n

    def add_on_grid(self, img_mean: F64, weight: float, count: int) -> MaskImageAccumulator:
        """Add the weighted mean ``img_mean`` (already on the output grid) of ``count`` points of ``weight``."""
        if self.acc is None:
            self.acc = MaskImageAccumulator(self.n_total, self.grid.dx_mm, self.grid.dy_mm)  # type: ignore[arg-type]
            self.acc.note(self.pending)
        self.acc.n_own_builds = self.own_builds
        self.acc.add(img_mean, weight)
        self.acc.n_done += count - 1  # one add per batch, n_done counts points
        return self.acc

    def note(self, warnings: Iterable[WaveWarning]) -> None:
        if self.acc is None:
            self.pending.extend(warnings)
        else:
            self.acc.note(warnings)

    def add(self, img_mean: F64, dx: float, dy: float, weight: float, count: int) -> MaskImageAccumulator:
        """Add the weighted mean INTENSITY ``img_mean`` (native pitch dx, dy) of ``count`` points of total
        ``weight``, area-resampled (the 4f path: no field exists)."""
        if self.grid.dx_mm is None or self.grid.dy_mm is None:
            self.grid = replace(self.grid, dx_mm=dx, dy_mm=dy)
        img = _resample()(img_mean, self.grid, tier="full", src_dx_mm=dx, src_dy_mm=dy)
        return self.add_on_grid(np.asarray(img, dtype=np.float64), weight, count)


def _check(cancel: CancelToken | None) -> None:
    if cancel is not None and cancel.is_cancelled():
        raise CancelledError("image_mask cancelled")


# --- Fourier-4f path ------------------------------------------------------------------------------------


def _image_4f(
    t: NDArray,
    mask: Mask,
    layout: tuple[float, float, float],
    points: list[AbbePoints],
    preview_wl: int,
    out: _Output,
    cancel: CancelToken | None,
) -> Iterator[ProgressiveAccumulator]:
    f1, f2, rho = layout
    f4 = _fourier4f()
    dx, dy = f2 / f1 * mask.dx_mm, f2 / f1 * mask.dy_mm  # image pitch |m|·d

    def image(p: AbbePoints, sl: slice) -> F64:
        img = f4(
            t,
            mask.dx_mm,
            mask.dy_mm,
            f1_mm=f1,
            f2_mm=f2,
            stop_radius_mm=rho,
            wl_um=p.wl_um,
            source_points=-p.nu[sl],  # fourier4f tilts by exp(+2πi s·r)
            weights=p.weight[sl],
        )
        return _reverse_about_centre(np.asarray(img, dtype=np.float64))  # m < 0

    batch = FOURIER4F_BATCH_POINTS if bool(np.all(t == t[:1])) else FOURIER4F_BATCH_POINTS_2D
    g = out.grid
    if g.dx_mm is None or g.dy_mm is None:  # like _tier: coarsen |m|·d so the whole mask fits grid.n (W7 wave L1)
        nym, nxm = t.shape
        out.grid = replace(g, dx_mm=max(dx, nxm * dx / g.n), dy_mm=max(dy, nym * dy / g.n))
    _check(cancel)
    yield out.preview(image(points[preview_wl], slice(0, 1)), dx, dy)
    for p in points:
        for a in range(0, len(p.weight), batch):
            _check(cancel)
            sl = slice(a, a + batch)
            yield out.add(image(p, sl), dx, dy, float(p.weight[sl].sum()), len(p.weight[sl]))


# --- build + replay path --------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Tier:
    """One λ at one tier: the pipeline grid, its input plane, and the mask-plane data on that grid."""

    grid: GridSpec
    plane: InputPlane
    base: C128  # on-axis illumination · t on the mask plane
    pilot: PilotState  # illumination pilot on the mask plane
    representation: str


def _carrier(wl_um: float, s_mask: float, w: tuple[float, float]) -> LaserSource:
    """The pipeline source: fixes λ, the axial chief ray and the frame; its waist sits on the mask plane."""
    return LaserSource(wl_um=wl_um, w0_mm=w, waist_s_mm=s_mask, m2=(1.0, 1.0))


def _pilot_radius(pilot: PilotState) -> tuple[float, float]:
    b = -np.linalg.inv(np.asarray(pilot.Q)).imag
    return math.sqrt(pilot.wl0_mm / (math.pi * b[0, 0])), math.sqrt(pilot.wl0_mm / (math.pi * b[1, 1]))


def _tier(
    system: LensSystem,
    glass: object,
    source: Source,
    mask: Mask,
    t: NDArray,
    s_mask: float,
    wl_um: float,
    grid: GridSpec,
    preview: bool,
    points: AbbePoints | None = None,
) -> _Tier:
    """Input plane of one λ at one tier (queried from a probe pipeline), the masked on-axis field on it
    and its pilot (spanning the tilts of ``points`` when given)."""
    nym, nxm = t.shape
    n = grid.preview_n if preview else grid.n
    pitch = (max(mask.dx_mm, nxm * mask.dx_mm / n), max(mask.dy_mm, nym * mask.dy_mm / n))
    pipe_grid = replace(grid, dx_mm=pitch[0], dy_mm=pitch[1])
    probe = _pipeline_factory()(
        system, glass, _carrier(wl_um, s_mask, (0.5 * nxm * mask.dx_mm, 0.5 * nym * mask.dy_mm)), pipe_grid
    )
    plane: InputPlane = probe.input_plane(preview)  # type: ignore[attr-defined]
    base = _mask_on_grid(mask, t, plane.shape, plane.dx_mm, plane.dy_mm) * _envelope(
        source, s_mask, wl_um, plane.n, plane.shape, plane.dx_mm, plane.dy_mm
    )
    pilot = _moment_pilot(base, plane, s_mask, wl_um, points)
    z = s_mask - np.asarray(pilot.s_waist_mm)
    rep = "plane" if np.all(np.abs(z) <= np.asarray(pilot.zR_mm)) else "sphere_quad"
    return _Tier(pipe_grid, plane, base, pilot, rep)


def _moment_pilot(
    u: C128, plane: InputPlane, s_mask: float, wl_um: float, points: AbbePoints | None = None
) -> PilotState:
    """Embedded Gaussian of the masked field ``u`` on the mask plane, per frame axis (ISO 11146 second moments).

    Raw moments about the axis, ``⟨x²⟩``, ``⟨x·α⟩`` and ``⟨α²⟩`` (α the direction cosine, D18:
    ``α = −λ0·f/n`` for the FFT frequency f), give ``w(z)² = 4⟨(x + zα)²⟩``. The waist then lies at
    ``z_w = −⟨xα⟩/⟨α²⟩`` with ``W0² = 4(⟨x²⟩ − ⟨xα⟩²/⟨α²⟩)``, and ``z_R = W0/(2√⟨α²⟩)`` is the beam's own
    Rayleigh range (at most the TEM00 one, M² ≥ 1). So ``Q = ((s − s_w) + i·z_R)/n`` follows where the
    beam really focuses and how fast it spreads. A mask's edges spread the light far more than a
    Gaussian of the same width, and a TEM00 pilot of width W0 would put the image-side focus where the
    window is far too small.

    With ``points`` the moments are those of the whole partially coherent beam, the weighted incoherent sum
    over the tilts ``α_p = λ_m·ν_p``: ``⟨α²⟩ += 2⟨α⟩·Σwα_p + Σwα_p²`` and ``⟨xα⟩ += ⟨x⟩·Σwα_p``. The build
    made with this pilot sizes its frozen windows (the Fresnel focus grid follows the pilot waist) for
    every Abbe point, not only for the on-axis one (P2 caveat: a tilted spot walks out of a focus window
    sized for the on-axis beam)."""
    inten = np.abs(u) ** 2
    total = float(inten.sum())
    if not total > 0.0:
        raise ValueError("image_mask: the illuminated mask transmits no light")
    lam_m = wl_um * 1e-3 / plane.n
    spec = np.abs(np.fft.fft2(u)) ** 2
    if points is None:
        tilt, tw = np.zeros((1, 2)), np.ones(1)
    else:
        tilt, tw = lam_m * points.nu, points.weight / points.weight.sum()
    q = []
    for k, (axis, d) in enumerate(((1, plane.dx_mm), (0, plane.dy_mm))):
        n_ax = u.shape[axis]
        x = (np.arange(n_ax) - n_ax // 2) * d
        f = np.fft.fftfreq(n_ax, d)
        shape = (1, n_ax) if axis == 1 else (n_ax, 1)
        x2 = float((inten * x.reshape(shape) ** 2).sum()) / total
        a2 = lam_m**2 * float((spec * f.reshape(shape) ** 2).sum()) / float(spec.sum())
        f_d = f.copy()
        if n_ax % 2 == 0:
            f_d[n_ax // 2] = 0.0  # no Nyquist term: the derivative of a real field stays real
        du = np.fft.ifft(2j * math.pi * f_d.reshape(shape) * np.fft.fft(u, axis=axis), axis=axis)
        xa = -lam_m / (2.0 * math.pi) * float((x.reshape(shape) * np.imag(np.conj(u) * du)).sum()) / total
        x1 = float((inten * x.reshape(shape)).sum()) / total
        a1 = -lam_m * float((spec * f.reshape(shape)).sum()) / float(spec.sum())
        t1, t2 = float(tw @ tilt[:, k]), float(tw @ tilt[:, k] ** 2)
        a2, xa = a2 + 2.0 * a1 * t1 + t2, xa + x1 * t1
        x2 = max(x2, (0.5 * d) ** 2)
        a2 = max(a2, (lam_m / (4.0 * math.pi * math.sqrt(x2))) ** 2)  # never below the TEM00 spread
        z_w = -xa / a2
        w0 = 2.0 * math.sqrt(max(x2 - xa * xa / a2, (0.5 * d) ** 2))
        z_r = min(w0 / (2.0 * math.sqrt(a2)), math.pi * w0 * w0 / lam_m)
        q.append((-z_w + 1j * z_r) / plane.n)
    frame = plane.frame.translated_along_z(s_mask - plane.s_mm)
    return PilotState(np.diag(q).astype(np.complex128), s_mask, plane.n, wl_um, frame)


def _input(tier: _Tier, u_mask: C128) -> tuple[Field, PilotState]:
    """The full field ``u_mask`` on the mask plane as an ``input_field`` on the tier's input plane."""
    plane, pm = tier.plane, tier.pilot
    wl = pm.wl0_um
    d = plane.s_mm - pm.s_mm
    u, q = u_mask, pm.Q
    if d != 0.0:  # carry the masked field to the input plane in the object medium (either direction)
        f_mask = Field(
            u_mask.astype(FIELD_DTYPE), plane.dx_mm, plane.dy_mm, wl, plane.n, pm.s_mm, "plane", None, None, pm.frame
        )
        res = _asm()(f_mask, pm, d, Medium(plane.n, None))
        u, q = np.asarray(res.field.u, np.complex128), res.pilot.Q  # type: ignore[attr-defined]
    pilot = PilotState(q, plane.s_mm, plane.n, wl, plane.frame)
    if tier.representation == "sphere_quad":
        x, y = _coords(plane.shape, plane.dx_mm, plane.dy_mm)
        c = np.linalg.inv(np.asarray(q)).real
        ref = -0.5 * pilot.k0_per_mm * (c[0, 0] * x * x + (c[0, 1] + c[1, 0]) * x * y + c[1, 1] * y * y)
        u = u * np.exp(-1j * ref)
        field = Field(
            u.astype(FIELD_DTYPE),
            plane.dx_mm,
            plane.dy_mm,
            wl,
            plane.n,
            plane.s_mm,
            "sphere_quad",
            pilot.Q,
            None,
            plane.frame,
        )
    else:
        field = Field(
            u.astype(FIELD_DTYPE), plane.dx_mm, plane.dy_mm, wl, plane.n, plane.s_mm, "plane", None, None, plane.frame
        )
    return field, pilot


def _build(
    system: LensSystem,
    glass: object,
    source: Source,
    mask: Mask,
    t: NDArray,
    s_mask: float,
    wl_um: float,
    grid: GridSpec,
    preview: bool,
    cancel: CancelToken | None,
    points: AbbePoints,
) -> tuple[ReplayableFieldCache, _Tier]:
    """Reference build of one λ (C1): ``input_field`` = illumination · t of the λ's FIRST point (the on-axis
    point of a lattice, the one tilted point of an off-axis ``PointSource``); pilot spanning ``points``."""
    tier = _tier(system, glass, source, mask, t, s_mask, wl_um, grid, preview, points)
    return _build_input(system, glass, tier, _point_input(tier, points.nu[0]), preview, cancel), tier


def _point_input(tier: _Tier, nu: F64) -> C128:
    """Illumination · t of the Abbe point ``nu`` on the mask plane (the tier's grid)."""
    if not nu.any():
        return tier.base
    x, y = _coords(tier.plane.shape, tier.plane.dx_mm, tier.plane.dy_mm)
    return tier.base * _tilt(nu, x, y)


def _build_input(
    system: LensSystem, glass: object, tier: _Tier, u_mask: C128, preview: bool, cancel: CancelToken | None
) -> ReplayableFieldCache:
    """A build whose input is ``u_mask`` (on the mask plane) with the tier's pilot."""
    carrier = _carrier(tier.pilot.wl0_um, tier.pilot.s_mm, _pilot_radius(tier.pilot))
    pipe = _pipeline_factory()(system, glass, carrier, tier.grid, input_field=_input(tier, u_mask))
    _check(cancel)
    cache = pipe.build_cache(cancel, preview)  # type: ignore[attr-defined]
    if not preview and not isinstance(cache, ReplayableFieldCache):
        raise TypeError("image_mask: the wave pipeline cache has no replay (contract v1.9 C2)")
    return cache


class _Stop:
    """``CancelToken`` of the job's own work: the caller's ``cancel``, or the iterator closed (pool tasks stop)."""

    def __init__(self, cancel: CancelToken | None) -> None:
        self._cancel = cancel
        self.closed = threading.Event()

    def is_cancelled(self) -> bool:
        return self.closed.is_set() or (self._cancel is not None and self._cancel.is_cancelled())


def _pool_size() -> int:
    """Tasks this job may have running now: the calling thread's live FFT budget (``wave.fft.fft_threads``, the
    scheduler's R8 lane budget), at most ``REPLAY_THREADS`` (the pool's size). The caller only waits while they run."""
    return max(1, min(REPLAY_THREADS, fft_threads()))


def _submit(pool: ThreadPoolExecutor, fn: Callable[..., object], *args: object) -> Future:  # type: ignore[type-arg]
    """``pool.submit`` with the task under ``fft_threads_scope(1)``: pools never nest (n x 1 threads, not n x 4)."""

    def task() -> object:
        with fft_threads_scope(1):
            return fn(*args)

    return pool.submit(task)


def _wait(future: Future, stop: _Stop):  # type: ignore[type-arg]
    """``future.result()``, checking ``stop`` every ``POLL_S`` while it runs (cancel latency ≤ one replay)."""
    while True:
        try:
            return future.result(timeout=POLL_S)
        except TimeoutError:
            _check(stop)


class _InFlight:
    """The futures of one job's pool kept within the LIVE thread budget (R8, perf-session's dynamic lanes): a task is
    submitted only while fewer than ``wave.fft.fft_threads()`` of them are unfinished, read at every check, so a
    budget that drops mid-job stops new work until the running tasks drain. The pool itself is sized to the cap."""

    def __init__(self, pool: ThreadPoolExecutor, stop: _Stop) -> None:
        self.pool, self.stop = pool, stop
        self.live: list[Future] = []  # type: ignore[type-arg]

    def room(self) -> bool:
        self.live = [f for f in self.live if not f.done()]
        return len(self.live) < fft_threads()

    def submit(self, fn: Callable[..., object], *args: object) -> Future:  # type: ignore[type-arg]
        fut = _submit(self.pool, fn, *args)
        self.live.append(fut)
        return fut

    def wait_room(self) -> None:
        """Until a running task ends (``stop`` checked every ``POLL_S``)."""
        while not self.room():
            wait(self.live, timeout=POLL_S, return_when=FIRST_COMPLETED)
            _check(self.stop)


def _image_replay(
    system: LensSystem,
    glass: object,
    source: Source,
    mask: Mask,
    t: NDArray,
    s_mask: float,
    out_s_mm: float,
    grid: GridSpec,
    points: list[AbbePoints],
    preview_wl: int,
    out: _Output,
    cancel: CancelToken | None,
) -> Iterator[ProgressiveAccumulator]:
    stop = _Stop(cancel)
    pool = ThreadPoolExecutor(REPLAY_THREADS, thread_name_prefix="abbe")
    try:
        yield from _image_replay_on(
            system, glass, source, mask, t, s_mask, out_s_mm, grid, points, preview_wl, out, stop, pool
        )
    finally:
        stop.closed.set()
        pool.shutdown(wait=False, cancel_futures=True)


def _image_replay_on(
    system: LensSystem,
    glass: object,
    source: Source,
    mask: Mask,
    t: NDArray,
    s_mask: float,
    out_s_mm: float,
    grid: GridSpec,
    points: list[AbbePoints],
    preview_wl: int,
    out: _Output,
    stop: _Stop,
    pool: ThreadPoolExecutor,
) -> Iterator[ProgressiveAccumulator]:
    """The build + replay path (module docstring): the preview inline, then per λ the replays of its points on
    ``pool`` (the next λ's reference build overlaps them), summed in point order."""
    _check(stop)
    shared = grid.preview_n >= grid.n  # the preview tier is the full tier: one build serves both
    if not shared:  # the preview is the first point of the centre λ, with a pilot for that point only
        pv = points[preview_wl]
        first = AbbePoints(pv.wl_um, pv.nu[:1], pv.weight[:1])
        cache, _ = _build(system, glass, source, mask, t, s_mask, pv.wl_um, grid, True, stop, first)
        f0 = cache.at(out_s_mm)
        yield out.preview_image(out.field_image(f0, True), out.preview_pitch(f0), cache.warnings_at(out_s_mm))
    order = [points[preview_wl], *points[:preview_wl], *points[preview_wl + 1 :]]

    def build(p: AbbePoints) -> tuple[ReplayableFieldCache, _Tier, list[WaveWarning], Field]:
        _check(stop)
        cache, tier = _build(system, glass, source, mask, t, s_mask, p.wl_um, grid, False, stop, p)
        return cache, tier, cache.warnings_at(out_s_mm), cache.at(out_s_mm)  # the λ's first point itself

    flight = _InFlight(pool, stop)
    pending: Future | None = flight.submit(build, order[0])  # type: ignore[type-arg]
    for k, p in enumerate(order):
        cache, tier, build_warnings, f0 = _wait(pending, stop)  # type: ignore[arg-type]
        pending = None
        out.note(build_warnings)
        if shared:
            yield out.preview_image(out.field_image(f0, True), out.preview_pitch(f0), build_warnings)
            shared = False
        reference = out.field_image(f0, False)  # fixes the full pitch before any replay task needs it

        def point(i: int, cache=cache, tier=tier, build_warnings=build_warnings, p=p):  # type: ignore[no-untyped-def]
            field, notes, own = _replay_point(system, glass, cache, tier, p.nu[i], out_s_mm, build_warnings, stop)
            return out.field_image(field, False), notes, own

        tasks: dict[int, Future] = {}  # type: ignore[type-arg]
        queued = 1  # point 0 is the reference

        def top_up(upto: int, k: int = k, point=point, tasks=tasks) -> None:  # type: ignore[no-untyped-def]
            """While the live budget has room: the next λ's reference build first (it overlaps this λ's replays),
            then the points in order up to ``upto`` (this batch and the next: no idle pool at a yield)."""
            nonlocal queued, pending
            while flight.room():
                if pending is None and k + 1 < len(order):
                    pending = flight.submit(build, order[k + 1])
                elif queued < upto:
                    tasks[queued] = flight.submit(point, queued)
                    queued += 1
                else:
                    return

        for a in range(0, len(p.weight), BATCH_POINTS):
            _check(stop)
            ahead = min(a + 2 * BATCH_POINTS, len(p.weight))
            top_up(ahead)
            img_sum, w_sum, count = 0.0, 0.0, 0
            for i in range(a, min(a + BATCH_POINTS, len(p.weight))):
                if i == 0:
                    img = reference
                else:
                    while i not in tasks:  # the budget is full of earlier work (the next build): wait for room
                        flight.wait_room()
                        top_up(ahead)
                    img, notes, own = _wait(tasks.pop(i), stop)
                    top_up(ahead)
                    out.own_builds += own
                    out.note(notes)
                img_sum, w_sum, count = img_sum + p.weight[i] * img, w_sum + float(p.weight[i]), count + 1
            yield out.add_on_grid(img_sum / w_sum if w_sum > 0.0 else img_sum, w_sum, count)  # type: ignore[arg-type]
        if pending is None and k + 1 < len(order):  # the budget never had room for it during this λ
            pending = flight.submit(build, order[k + 1])


def _replay_point(
    system: LensSystem,
    glass: object,
    cache: ReplayableFieldCache,
    tier: _Tier,
    nu: F64,
    out_s_mm: float,
    build_warnings: list[WaveWarning],
    cancel: CancelToken | None,
) -> tuple[Field, list[WaveWarning], int]:
    """One tilted Abbe point by replay: its field at ``out_s_mm``, its warnings and the own builds it took (0 or
    1). A ``nyquist`` warning of a kind (:func:`_kind`) the build itself does not carry at ``out_s_mm`` means the
    point broke the frozen grids. It then gets a build of its own (exact for that point, one build more).
    Thread-safe: ``replay_warnings`` are the calling thread's (contract v1.11)."""
    _check(cancel)
    u = _point_input(tier, nu)
    field = cache.replay(_input(tier, u)[0], out_s_mm)
    warnings = cache.replay_warnings()
    known = {_kind(w) for w in build_warnings}
    if not any(w[0] == "nyquist" and _kind(w) not in known for w in warnings):
        return field, warnings, 0
    own = _build_input(system, glass, tier, u, False, cancel)
    notes = [("nyquist", "Abbe 점이 replay 고정 격자를 벗어남 → 그 점만 단독 빌드"), *own.warnings_at(out_s_mm)]
    return own.at(out_s_mm), notes, 1


# --- entry point ----------------------------------------------------------------------------------------


def image_mask(
    system: LensSystem,
    glass: GlassProvider,
    source: Source,
    mask: Mask,
    out_s_mm: float,
    grid: GridSpec,
    cancel: CancelToken | None,
    *,
    n_points: int | None = None,
) -> Iterator[ProgressiveAccumulator]:
    """``ImageMaskFn``: Abbe source-point sum of the mask image at ``out_s_mm`` (module docstring).

    Arguments are checked when called; the work runs as the iterator is drained."""
    t = np.asarray(mask.t)
    if t.ndim != 2 or t.size == 0 or not np.all(np.isfinite(t)):
        raise ValueError("image_mask: mask.t must be a finite, non-empty 2-D array")
    if not (mask.dx_mm > 0.0 and mask.dy_mm > 0.0):
        raise ValueError("image_mask: mask pitch must be positive")
    s_mask = mask_plane_s(system, source)
    window = (t.shape[1] * mask.dx_mm, t.shape[0] * mask.dy_mm)
    layout = fourier4f_layout(system, s_mask, out_s_mm) if mask.periodic else None
    if layout is not None and not _flat_for_4f(source, s_mask, t.shape, mask.dx_mm, mask.dy_mm):
        layout = None
    if layout is not None:  # air in object space (rule 2)
        points = abbe_points(source, window, n_points=n_points)
    else:
        points = abbe_points(source, window, n_obj=lambda wl: glass.indices(system, wl)[0], n_points=n_points)
    centre = source.spectrum.center_um if isinstance(source, LedSource) else points[0].wl_um
    preview_wl = int(np.argmin([abs(p.wl_um - centre) for p in points]))
    out = _Output(grid, sum(len(p.weight) for p in points))
    n_wl = len(_wavelengths(source)[0])
    if len(points) < n_wl:  # n_points below the number of λ samples: some λ get no point
        out.note([("nyquist", f"스펙트럼 샘플 {n_wl}개 중 {len(points)}개만 계산 (n_points {n_points} < λ 수)")])
    if layout is not None:
        return _image_4f(t, mask, layout, points, preview_wl, out, cancel)
    return _image_replay(system, glass, source, mask, t, s_mask, out_s_mm, grid, points, preview_wl, out, cancel)
