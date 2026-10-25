"""LED section by isoplanatic convolution (plan M5 LED, A6/R4/RC-5; contract v1.9 C1/C2/C3/C5).

``ENTRYPOINTS["led_section"]`` = :func:`led_section`, ``ENTRYPOINTS["led_section_iter"]`` =
:func:`led_section_iter`. The section at ``s`` is

    I(s) = Σ_λ w_λ · Σ_p w_p · splat(J_eff,p · x_e) ⊗ |U_p(s; λ)|²

- ``U_p`` is the coherent field of a point emitter at the patch centre: an exact sphere about the point
  on the pipeline's input plane (``InputFieldPipeline.input_plane``, C1), apodised by
  ``√(W(θ)·cos γ)·r0/ρ`` with ``W`` the emission pattern (``sources.led.emission_weight``: ``cos^m θ``
  or the Gaussian), ``ρ`` the distance to the point, ``r0`` the on-axis distance and ``γ`` the angle to
  the plane normal. On a plane normal to the axis this is ``√(cos^(m+3) θ)`` for a Lambertian
  (intensity × projected solid angle, w2-notes). The on-axis point builds the cache (C1); every patch
  point is a replay of that build (C2), so all patches sit in the shared axial-chief frame (A5) and an
  off-axis point enters as the exact sphere about itself, i.e. the on-axis sphere times a (nearly)
  linear phase. Every point field is confined to the accepting cone (I5 R1 M3): the disc of radius
  ``a = r0·tan(asin(na))`` about the plane origin (``na`` = :func:`cone_na`, the same ``a`` the pipeline
  sizes its window from, 1.25·a), with a raised-cosine roll-off from ``a`` to ``(1 + CONE_TAPER)·a`` so
  the edge does not ring; without it a Lambertian fills the whole square window (46 % of ``|u|²`` outside
  the cone on LA1131 at 50 mm) and the window's hard edge diffracts.
- ``J_eff`` (2×2) is the finite difference of the ``|U|²`` centroids of the patch centre and of the
  points shifted by ``δ = patch/4`` along x and y (2 replays more, at ``s``), measured per patch at the
  centre wavelength only (W6 perf, prof-led C2). At another wavelength a patch takes its centre-λ J plus the
  chromatic change ``J_ref(λ) − J_ref(λ_c)`` measured on the reference patch (the one nearest the axis),
  so lateral colour stays in, at 1 replay per (patch, λ) instead of 3.
- The on-axis patch's field is the build's own ``cache.at(s)``: its point IS the build's input, so this is
  its replay without the replay.
- The kernel is the patch's emitter samples mapped forward by ``J_eff`` and bilinearly splatted
  (``sources.led.splat_kernel``): no division by det J, so ``J_eff → 0`` (pupil image) gives a delta.
- ``|U_p|²`` is put on the requested grid by ``resample_to_grid`` (C3) before the convolution, so the
  kernel and the image share that grid.

Scale (I5 R1 L5): the image is irradiance relative to the on-axis irradiance of one point on the input
plane, averaged over patches (weights = emitter area fractions, sum 1) and wavelengths (spectrum weights,
sum 1). It is the emitter-AVERAGE of point images, i.e. a fixed total emitted power: at the same radiance a
twice larger emitter gives the same image power here, not twice. Multiply by the emitter area
(``emitter_mm[0]·emitter_mm[1]``) to compare LEDs of equal radiance. Rows are y, columns x, pixel i at
``(i − n//2)·d``. At exactly a surface's s the section is post-surface (v1.2).

Illumination (I5 R1 L4): ``led.illumination`` is not read. A section is always the direct point-emitter
model of plan M5 (emitter at ``s = −distance_mm`` lighting the lens); ``"kohler"`` (and
``f_condenser_mm``) only changes mask imaging (``imaging.imager``), not the free LED section.

Progressive form (C5): :func:`led_section_iter` first yields a preview accumulator (preview grid, the
whole emitter as one patch, the centre wavelength) and then the full one after every (patch, λ) batch,
wavelengths centre-out, patches centre-out. :func:`led_section` returns the final full image (it skips the
preview, which does not change it).

- Preview tier (AC-19 ≤ 0.2 s, prof-led C2): one preview build, ``cache.at(s)`` and the paraxial ``J_eff`` of
  :func:`paraxial_j` (no replay). Where that has no answer (mirrors, COORDBRK, decentres) J is measured as in
  the full tier.
- Full tier: per λ one build task (the reference patch: ``at(s)`` and its two J replays, which also record the
  frozen plan) and one task per other patch, on a pool of the caller's ``wave.fft.fft_threads()`` budget (at most
  ``LED_POOL_THREADS``; read live at every submit, :class:`_InFlight`), every task under ``fft_threads_scope(1)``
  so pools never nest (``replay_warnings`` are per calling thread, contract v1.11). The next λ's build runs while
  this λ's patches do. Results are added in the serial order, so the image does not depend on the thread timing.
- ``cancel`` is checked before every build and replay, and while the iterator waits for a task (every
  ``POLL_S``), so a cancel ends the iterator within one replay; a cancelled run raises
  ``concurrent.futures.CancelledError`` like ``WavePipeline.build_cache``. Closing the iterator early stops its
  pool tasks the same way.

Output grid: when ``grid.dx_mm`` is None the pitch is the first field's (``× preview_n/n`` on the preview
tier, so both tiers share one window), coarsened if needed so the window holds
``WINDOW_MARGIN·(|J|·emitter + D4σ)`` of the point image (:func:`_output_grid`).

Warnings: the yielded :class:`LedAccumulator` carries ``warnings`` (contract v1.10), the de-duplicated
``WaveWarning`` list of its tier: each build's ``warnings_at(s)``, every ``replay_warnings()`` (e.g.
``nyquist`` when a patch's tilt leaves the frozen on-axis grids or focus window, C2), and two of this
module's own ``energy_loss`` notes:

- the cone cap (I5 R1 M3): when the lens rim or the pattern accepts more than ``LED_MAX_NA``, only
  :func:`cone_kept_fraction` of the light the system accepts is computed; the note gives that fraction.
  The cap stays because NA > 0.5 is outside the scalar paraxial-pilot model the pipeline routes with
  (``na_gt_0p5``), not because of sampling (``sphere_exact`` removes the curvature);
- the kernel spill (I5 R1 L1): a patch image ``J_eff``·patch wider than the n × n grid falls partly off
  it; ``splat_kernel`` renormalises the rest, and the note gives the fraction that fell off. It is noted once
  per tier, at the first patch that spills (the patches of a tier share one size).

The internal pipeline grid is ``grid.n`` (``preview_n``) samples with the pitch chosen by the pipeline
from the point source's cone (``na`` below) and ``auto_promote`` on: the requested ``dx_mm``/``dy_mm``
belong to the output section, not to the input plane.
"""

from __future__ import annotations

import functools
import importlib
import math
import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, ThreadPoolExecutor, wait
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy import fft as sfft
from scipy.integrate import quad

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import Frame
from optray.contracts.source_imaging_types import (
    LED_PATCHES_DEFAULT,
    LedPatch,
    LedSource,
    PointSource,
)
from optray.contracts.wave_types import (
    ENERGY_LOSS_WARN_REL,
    FIELD_DTYPE,
    CancelToken,
    Field,
    GridSpec,
    InputPlane,
    PilotState,
    ReplayableFieldCache,
    WaveWarning,
)
from optray.contracts.zmx_types import LensSystem
from optray.imaging.accumulate import IntensityAccumulator
from optray.sources.led import emission_weight, make_patches, patch_size_mm, sample_spectrum, splat_kernel
from optray.wave.fft import fft_threads, fft_threads_scope

DELTA_PER_PATCH = 0.25  # J_eff finite-difference step δ = patch size / 4 (RC-5)
GAUSS_CONE_WIDTHS = 3.0  # a Gaussian pattern's cone is kept to 3θ (intensity tail exp(−18))
LED_MAX_NA = 0.5  # cap of the point cone (a Lambertian fills the hemisphere; the lens rim usually binds first)
CONE_TAPER = 0.2  # raised-cosine roll-off of the cone edge, as a fraction of the cone radius (inside the 1.25·a window)
LED_POOL_THREADS = 4  # cap of the full-tier patch pool (prof-led C2: threads scale; R8 / wave.fft budget <= 4)
POLL_S = 0.02  # the iterator checks cancel this often while it waits for a pool task
WINDOW_MARGIN = 1.05  # output window >= this x (|J|·emitter + D4σ of the point image) when the grid has no pitch
S_TOL_MM = 1e-9  # planes this close are the same (paraxial J)

F64 = NDArray[np.float64]
Factory = Callable[..., object]
Resample = Callable[..., object]


def _resolve(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _check_cancel(cancel: CancelToken | None) -> None:
    if cancel is not None and cancel.is_cancelled():
        raise CancelledError("LED section cancelled")


# --- the point emitter on the input plane ----------------------------------------------------------


def _first_rim(system: LensSystem) -> tuple[float, float] | None:
    """(rim radius, distance from SURF 1's vertex) of the first surface that bounds the beam: its explicit
    clipping apertures (outer radius + decenter), else its drawn semi-diameter; None when no surface has
    either."""
    z = 0.0
    for s in system.surfaces[1:-1]:
        if s.kind != "COORDBRK":
            clips = [
                (ap.a if ap.kind == "circ" else math.hypot(ap.a, ap.b)) + math.hypot(ap.dx, ap.dy)
                for ap in s.apertures
                if not ap.obscuration and ap.a > 0.0
            ]
            if clips:
                return min(clips), z
            if s.semi_diameter > 0.0:
                return s.semi_diameter, z
        if not math.isfinite(s.thickness):
            return None
        z += s.thickness
    return None


def _accepted_na(system: LensSystem, led: LedSource) -> float:
    """NA the system and pattern accept before the ``LED_MAX_NA`` cap: the emission pattern (Gaussian: 3θ;
    Lambertian: the hemisphere, 1) and the first beam-bounding surface, each widened by the emitter's half
    diagonal so the off-axis patch points fit too."""
    half_diag = 0.5 * math.hypot(*led.emitter_mm)
    tans = []
    if led.pattern == "gaussian":
        tans.append(
            math.tan(min(GAUSS_CONE_WIDTHS * led.pattern_param, 0.5 * math.pi - 1e-6)) + half_diag / led.distance_mm
        )
    rim = _first_rim(system)
    if rim is not None and led.distance_mm + rim[1] > 0.0:
        tans.append((rim[0] + half_diag) / (led.distance_mm + rim[1]))
    return min((math.sin(math.atan(t)) for t in tans), default=1.0)


def cone_na(system: LensSystem, led: LedSource) -> float:
    """NA of the ``PointSource`` cone that sizes the input window and confines the point fields: the
    accepted NA (pattern and first rim, widened by the emitter half diagonal) capped at ``LED_MAX_NA``."""
    return min(_accepted_na(system, led), LED_MAX_NA)


def cone_kept_fraction(system: LensSystem, led: LedSource) -> float:
    """Fraction of the accepted light (on-axis point, cone of :func:`_accepted_na`) that the capped cone
    keeps: ``∫₀^θc W sin θ dθ / ∫₀^θa W sin θ dθ`` (``W`` the emission pattern per solid angle; for a
    Lambertian ``(1 − cos^(m+1) θc)/(1 − cos^(m+1) θa)``). 1.0 when the cap does not bind."""
    na_a = _accepted_na(system, led)
    if na_a <= LED_MAX_NA:
        return 1.0

    def power(na: float) -> float:
        theta = math.asin(min(na, 1.0))
        return quad(lambda t: float(emission_weight(led, np.tan(t), 0.0)) * math.sin(t), 0.0, theta)[0]

    return power(LED_MAX_NA) / power(na_a)


def _offsets(x: F64, y: F64, m: F64, base: F64) -> tuple[F64, F64, F64]:
    """Global components of ``P − base`` for the plane points ``P = O + x·e_x + y·e_y`` (frame matrix ``m``),
    each an (ny, nx) outer sum of 1-D terms (no (ny, nx, 3) array)."""
    o = m[:3, 3] - base
    return tuple(o[c] + y[:, None] * m[c, 1] + x[None, :] * m[c, 0] for c in range(3))  # type: ignore[return-value]


def point_field(
    plane: InputPlane, led: LedSource, wl_um: float, xy_mm: tuple[float, float], *, na: float | None = None
) -> tuple[Field, PilotState]:
    """Field of a point emitter at ``(x, y, −distance_mm)`` (global) on ``plane``, as ``sphere_exact``
    about the on-axis emitter point ``C = O − r0·z`` (``r0`` = its distance to the plane origin ``O``).

    ``u = √(W·cos γ)·(r0/ρ)·exp(−i·k0·n·(ρ − ρ_C))`` (D18: phase = −k0·OPL), ``ρ``/``ρ_C`` the distances
    to the point and to ``C``, ``W`` the emission pattern toward the ray and ``cos γ`` its obliquity on the
    plane; zero behind the emitter. The pilot is the reference sphere with the D4σ/2 width of ``|u|²``.

    ``na`` confines the field to the cone disc ``r ≤ a = r0·tan(asin(na))`` about the plane origin with a
    raised-cosine roll-off to ``(1 + CONE_TAPER)·a`` (module docstring); None keeps the whole window.
    """
    ny, nx = plane.shape
    x = (np.arange(nx) - nx // 2) * plane.dx_mm
    y = (np.arange(ny) - ny // 2) * plane.dy_mm
    m = np.asarray(plane.frame.matrix, dtype=np.float64)
    ez, origin = m[:3, 2], m[:3, 3]
    axial = np.array([0.0, 0.0, -led.distance_mm])
    r0 = float(np.linalg.norm(origin - axial))
    if not r0 > 0.0:
        raise ValueError("the input plane passes through the emitter")
    centre = origin - r0 * ez
    point = np.array([xy_mm[0], xy_mm[1], -led.distance_mm])
    dx, dy, dz = _offsets(x, y, m, point)  # d = P − E
    ce = centre - point
    rho = np.sqrt(dx * dx + dy * dy + dz * dz)
    rho_c = np.sqrt((dx - ce[0]) ** 2 + (dy - ce[1]) ** 2 + (dz - ce[2]) ** 2)
    ahead = dz > 0.0
    dz_ahead = np.where(ahead, dz, 1.0)
    weight = emission_weight(led, dx / dz_ahead, dy / dz_ahead)
    oblique = np.clip((dx * ez[0] + dy * ez[1] + dz * ez[2]) / rho, 0.0, None)
    amp = np.where(ahead, np.sqrt(weight * oblique) * (r0 / rho), 0.0)
    if na is not None:
        a = r0 * math.tan(math.asin(min(na, 1.0 - 1e-12)))
        t = (np.hypot(x[None, :], y[:, None]) - a) / (CONE_TAPER * a)
        amp = amp * np.where(t <= 0.0, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(t, 0.0, 1.0))))
    # ρ − ρ_C without cancellation: (|P−E|² − |P−C|²)/(ρ + ρ_C) = (2(P − E)·(C − E) − |C − E|²)/(ρ + ρ_C)
    diff = (2.0 * (dx * ce[0] + dy * ce[1] + dz * ce[2]) - float(ce @ ce)) / (rho + rho_c)
    phase = (2.0 * math.pi / (wl_um * 1e-3) * plane.n) * diff
    u = np.empty(plane.shape, FIELD_DTYPE)
    u.real = amp * np.cos(phase)
    u.imag = -amp * np.sin(phase)  # D18: exp(−i·k0·n·(ρ − ρ_C))
    field = Field(u, plane.dx_mm, plane.dy_mm, wl_um, plane.n, plane.s_mm, "sphere_exact", None, (r0, r0), plane.frame)

    inten = amp * amp
    total = float(inten.sum())
    moment = float(inten.sum(axis=0) @ (x * x)) + float(inten.sum(axis=1) @ (y * y))
    w2 = 2.0 * moment / total if total > 0.0 else plane.dx_mm**2
    q_inv = plane.n / r0 - 1j * (wl_um * 1e-3) / (math.pi * max(w2, plane.dx_mm * plane.dy_mm))
    pilot = PilotState(np.eye(2, dtype=np.complex128) / q_inv, plane.s_mm, plane.n, wl_um, plane.frame)
    return field, pilot


# --- one patch -------------------------------------------------------------------------------------


def _intensity(field: Field) -> F64:
    """``|u|²`` in float64 (no complex128 copy of the field)."""
    re, im = field.u.real.astype(np.float64), field.u.imag.astype(np.float64)
    return re * re + im * im


def _marginals(field: Field) -> tuple[F64, F64, F64, F64, float]:
    """x, y coordinates of the field's grid, the ``|u|²`` marginals along them and the total."""
    inten = _intensity(field)
    ny, nx = inten.shape
    x = (np.arange(nx) - nx // 2) * field.dx
    y = (np.arange(ny) - ny // 2) * field.dy
    return x, y, inten.sum(axis=0), inten.sum(axis=1), float(inten.sum())


def centroid(field: Field) -> tuple[float, float] | None:
    """``|u|²`` centroid (x, y) in the field's frame; None for a dark field."""
    x, y, mx, my, total = _marginals(field)
    if not total > 0.0:
        return None
    return float(mx @ x) / total, float(my @ y) / total


def measure_j_eff(
    cache: ReplayableFieldCache,
    plane: InputPlane,
    led: LedSource,
    wl_um: float,
    centre: tuple[float, float],
    size_mm: tuple[float, float],
    s_mm: float,
    notes: list[WaveWarning] | None = None,
    na: float | None = None,
    *,
    f0: Field | None = None,
    cancel: CancelToken | None = None,
) -> tuple[Field, NDArray[np.float64]]:
    """The patch-centre field at ``s_mm`` and ``J_eff = ∂centroid/∂(x_p, y_p)`` from two more replays at
    ``δ = DELTA_PER_PATCH``·patch size per axis. A zero-size axis or a dark field gives a zero column.
    Each replay's ``replay_warnings()`` is appended to ``notes`` when given; ``na`` is the point fields'
    cone (:func:`point_field`). ``f0``, when given, is the patch-centre field already at ``s_mm`` (the
    on-axis patch: the build's own ``cache.at(s_mm)``, identical to its replay), so only the two shifted
    points are replayed; ``cancel`` is checked before every replay."""

    def replay(xy: tuple[float, float]) -> Field:
        _check_cancel(cancel)
        out = cache.replay(point_field(plane, led, wl_um, xy, na=na)[0], s_mm)
        if notes is not None:
            notes.extend(cache.replay_warnings())
        return out

    if f0 is None:
        f0 = replay(centre)
    c0 = centroid(f0)
    j = np.zeros((2, 2))
    for axis in (0, 1):
        delta = DELTA_PER_PATCH * size_mm[axis]
        if c0 is None or delta <= 0.0:
            continue
        shifted = (centre[0] + delta, centre[1]) if axis == 0 else (centre[0], centre[1] + delta)
        c1 = centroid(replay(shifted))
        if c1 is not None:
            j[:, axis] = ((c1[0] - c0[0]) / delta, (c1[1] - c0[1]) / delta)
    return f0, j


def _convolve(image: F64, kernel: F64) -> F64:
    """Linear convolution of two equal-shape arrays, the kernel centred at ``(ny//2, nx//2)``."""
    ny, nx = image.shape
    shape = (2 * ny, 2 * nx)
    full = sfft.irfft2(sfft.rfft2(image, shape) * sfft.rfft2(kernel, shape), shape)
    return np.clip(full[ny // 2 : ny // 2 + ny, nx // 2 : nx // 2 + nx], 0.0, None)


# --- the preview tier's paraxial J and the output window ---------------------------------------------


def _abcd_to(elements: list, d0: float, n0: float, s_mm: float, s_end_mm: float | None = None) -> F64 | None:
    """Reduced 2×2 (``[y, n·θ]``) from the emitter plane ``d0`` before SURF 1 to the plane ``s_mm`` (post-surface
    at a vertex), from ``element_matrices`` rows; None past the last element and inside an infinite image gap. Up to
    ``s_end_mm`` (the point pipeline's range end, W7 r2-m1) a plane past the image label continues the image gap, as
    the pipeline's appended free segment does: the matrix of the lens with its image surface moved there."""
    m = np.array([[1.0, (d0 + min(s_mm, 0.0)) / n0], [0.0, 1.0]])
    if s_mm <= 0.0:
        return m
    for k, (name, mat, s0) in enumerate(elements):
        if s0 > s_mm + S_TOL_MM:
            return m
        if name.startswith("S"):
            m = np.asarray(mat, dtype=np.float64) @ m
            continue
        if math.isinf(mat[0][1]):  # an infinite image gap (DISZ INFINITY, W7 core M1): no paraxial J inside it
            return m if s_mm <= s0 + S_TOL_MM else None
        end = elements[k + 1][2] if k + 1 < len(elements) else math.inf
        frac = 1.0 if s_mm >= end - S_TOL_MM else (s_mm - s0) / (end - s0)
        if k + 2 == len(elements) and s_end_mm is not None and end + S_TOL_MM < s_mm <= s_end_mm + S_TOL_MM:
            frac = (s_mm - s0) / (end - s0)  # the image gap (the image surface's row follows) carried on to s_mm
        m = np.array([[1.0, frac * mat[0][1]], [0.0, 1.0]]) @ m
        if frac != 1.0:
            return m
    return m if s_mm <= elements[-1][2] + S_TOL_MM else None


def paraxial_j(
    system: LensSystem,
    glass: GlassProvider,
    led: LedSource,
    wl_um: float,
    s_mm: float,
    *,
    s_end_mm: float | None = None,
) -> NDArray[np.float64] | None:
    """``J_eff`` of the preview tier from the paraxial system (prof-led C2: no replays): per axis the height at
    ``s_mm`` of the ray from an emitter point at unit height that carries the centroid of its light,
    ``A − B·A_L/B_L``, ``L`` the limiting surface (the stop when it has a clipping aperture, else the first
    beam-bounding surface of :func:`_first_rim`, else SURF 1). A Gaussian pattern with no clipping stop keeps
    its axis-parallel mean ray, ``A``. None (measure J by replay instead) for mirrors, COORDBRK, decentred
    surfaces, a plane past the image surface (past ``s_end_mm`` when given: up to it the image gap goes on, as in the
    point pipeline's appended segment, :func:`_abcd_to`) or an emitter conjugate to ``L`` (``B_L = 0``)."""
    surfaces = system.surfaces
    if any(s.is_mirror or s.kind == "COORDBRK" or s.before is not None or s.after is not None for s in surfaces):
        return None
    vs = [0.0]
    for s in surfaces[1:-1]:
        vs.append(vs[-1] + abs(s.thickness))
    stop = next((k for k in range(1, len(surfaces)) if surfaces[k].is_stop and surfaces[k].apertures), None)
    if stop is not None:
        s_lim: float | None = vs[stop - 1]
    elif led.pattern == "gaussian":
        s_lim = None
    else:
        rim = _first_rim(system)
        s_lim = 0.0 if rim is None else rim[1]
    n0 = float(glass.indices(system, wl_um)[0])
    j = np.zeros((2, 2))
    for axis, name in ((0, "x"), (1, "y")):
        elements = _resolve("element_matrices")(system, wl_um, glass, name)
        m = _abcd_to(elements, led.distance_mm, n0, s_mm, s_end_mm)
        if m is None:
            return None
        if s_lim is None:
            j[axis, axis] = m[0, 0]
            continue
        lim = _abcd_to(elements, led.distance_mm, n0, s_lim)  # a surface's own power leaves the height row alone
        if lim is None or abs(lim[0, 1]) <= S_TOL_MM:
            return None
        j[axis, axis] = m[0, 0] - m[0, 1] * lim[0, 0] / lim[0, 1]
    return j


def _output_grid(grid: GridSpec, field: Field, j: NDArray[np.float64], led: LedSource, preview: bool) -> GridSpec:
    """The output grid: ``grid`` when it fixes the pitch, else the first field's pitch (``× preview_n/n`` on the
    preview tier, so both tiers share the ``grid.n`` window), coarsened when needed so the window holds
    ``WINDOW_MARGIN·(|J|·emitter + D4σ)`` of the point image (prof-led side finding 1: a 0.95 mm window for a 1 mm
    image cut the edge patches and spilled the kernel)."""
    if grid.dx_mm is not None:
        return grid
    scale = grid.preview_n / grid.n if preview else 1.0
    x, y, mx, my, total = _marginals(field)
    pitch = []
    for k, (c, marg, d) in enumerate(((x, mx, field.dx), (y, my, field.dy))):
        mean = float(marg @ c) / total if total > 0.0 else 0.0
        d4s = 4.0 * math.sqrt(max(float(marg @ (c - mean) ** 2) / total, 0.0)) if total > 0.0 else 0.0
        extent = abs(j[k, 0]) * led.emitter_mm[0] + abs(j[k, 1]) * led.emitter_mm[1] + d4s
        pitch.append(max(d * scale, WINDOW_MARGIN * extent / grid.n))
    return replace(grid, dx_mm=pitch[0], dy_mm=pitch[1])


# --- the iterator ----------------------------------------------------------------------------------


class LedAccumulator(IntensityAccumulator):
    """``IntensityAccumulator`` with the tier's de-duplicated wave ``warnings`` (module docstring) and the section
    plane's ``frame``: the frame of the computed point fields at ``s``, i.e. the one the laser section reports there
    (``FieldCache.at(s).frame``, the axial-chief frame shared by every patch, A5; I6 R2 L4). Both are extra
    attributes, not in the ``ProgressiveAccumulator`` Protocol; ``ProgressUpdate`` carries no frame (contract), so a
    consumer reads it from the accumulator."""

    def __init__(self, n_total: int, dx_mm: float, dy_mm: float, *, is_preview: bool, frame: Frame) -> None:
        super().__init__(n_total, dx_mm, dy_mm, is_preview=is_preview)
        self.warnings: list[WaveWarning] = []
        self.frame = frame

    def note(self, warnings: list[WaveWarning]) -> None:
        for w in warnings:
            if w not in self.warnings:
                self.warnings.append(w)


def _centre_out(patches: list[LedPatch]) -> list[LedPatch]:
    return sorted(patches, key=lambda p: math.hypot(*p.center_mm))


def _build(
    system: LensSystem,
    glass: GlassProvider,
    led: LedSource,
    wl_um: float,
    grid: GridSpec,
    preview: bool,
    cancel: CancelToken | None,
    factory: Factory,
) -> tuple[ReplayableFieldCache, InputPlane]:
    """Cache of the on-axis point (C1) on the pipeline's own input plane, for replays (C2)."""
    na = cone_na(system, led)
    source = PointSource(wl_um, (0.0, 0.0), led.distance_mm, na)
    inner = GridSpec(n=grid.n, preview_n=grid.preview_n, n_max=grid.n_max, auto_promote=True, pad=grid.pad)
    probe = factory(system, glass, source, inner)
    if not hasattr(probe, "input_plane"):
        raise TypeError("led_section needs a pipeline with input_field and input_plane (contract v1.9 C1)")
    plane = probe.input_plane(preview)
    cache = factory(
        system, glass, source, inner, input_field=point_field(plane, led, wl_um, (0.0, 0.0), na=na)
    ).build_cache(cancel, preview)
    if not isinstance(cache, ReplayableFieldCache):
        raise TypeError("led_section needs a field cache with replay (contract v1.9 C2)")
    return cache, plane


def _led_iter(
    system: LensSystem,
    glass: GlassProvider,
    led: LedSource,
    s_mm: float,
    grid: GridSpec,
    patches: tuple[int, int],
    cancel: CancelToken | None,
    *,
    preview: bool,
    factory: Factory | None = None,
    resample: Resample | None = None,
    s_end_mm: float | None = None,
) -> Iterator[LedAccumulator]:
    factory = factory if factory is not None else _resolve("wave_pipeline")
    if s_end_mm is not None:  # the probe and every build (W7 r2-m1, contract v1.14 set_s_end); None: today's calls
        factory = functools.partial(factory, s_end_mm=s_end_mm)
    resample = resample if resample is not None else _resolve("resample_to_grid")
    wls, wts = sample_spectrum(led.spectrum)
    order = np.argsort(np.abs(wls - led.spectrum.center_um), kind="stable")
    spectrum = [(float(wls[i]), float(wts[i])) for i in order]
    na = cone_na(system, led)
    kept = cone_kept_fraction(system, led)
    cap_note: WaveWarning = (
        "energy_loss",
        f"LED 원뿔 NA {_accepted_na(system, led):.3g} → {LED_MAX_NA:g} 제한: 계가 받는 빛의 {kept:.1%}만 계산",
    )
    cap = [cap_note] if kept < 1.0 - ENERGY_LOSS_WARN_REL else []
    stop = _Stop(cancel)
    pool = ThreadPoolExecutor(LED_POOL_THREADS, thread_name_prefix="led-section")
    target = None if grid.dx_mm is None else grid
    try:
        if preview:  # prof-led C2: build + cache.at(s) + paraxial J, no replay
            wl0 = led.spectrum.center_um
            _check_cancel(stop)
            cache, plane = _build(system, glass, led, wl0, grid, True, stop, factory)
            notes = [*cap, *cache.warnings_at(s_mm)]
            j = paraxial_j(system, glass, led, wl0, s_mm, s_end_mm=s_end_mm)
            if j is None:
                field, j = measure_j_eff(
                    cache, plane, led, wl0, (0.0, 0.0), led.emitter_mm, s_mm, notes, na, cancel=stop
                )
            else:
                field = cache.at(s_mm)  # the whole-emitter patch's centre is the build's own on-axis point
            if target is None:
                target = _output_grid(grid, field, j, led, True)
            image, lost, dx, dy, frame = _patch_image(field, j, led.emitter_mm, target, "preview", resample)
            acc = LedAccumulator(1, dx, dy, is_preview=True, frame=frame)
            acc.note([*notes, *_spill(lost)])
            acc.add(image, 1.0)
            yield acc
        yield from _full_tier(
            system, glass, led, s_mm, grid, target, patches, spectrum, cap, na, stop, pool, factory, resample
        )
    finally:
        stop.closed.set()
        pool.shutdown(wait=False, cancel_futures=True)


def _spill(lost: float) -> list[WaveWarning]:
    if lost > ENERGY_LOSS_WARN_REL:
        return [("energy_loss", f"LED 커널이 격자 밖으로 {lost:.1%} 넘침 (패치 상이 창보다 큼, 재정규화)")]
    return []


def _patch_image(
    field: Field, j: NDArray[np.float64], size: tuple[float, float], target: GridSpec, tier: str, resample: Resample
) -> tuple[F64, float, float, float, Frame]:
    """``|U_p|²`` on the output grid convolved with the patch kernel; the kernel's spill, the output pitch and the
    plane's frame."""
    out = resample(field, target, tier=tier)
    image = np.abs(np.asarray(out.u, dtype=np.complex128)) ** 2  # type: ignore[attr-defined]
    kernel, lost = splat_kernel(size, j, image.shape[0], out.dx, out.dy, return_lost=True)  # type: ignore[attr-defined,misc]
    return _convolve(image, kernel), lost, out.dx, out.dy, out.frame  # type: ignore[attr-defined]


class _Stop:
    """``CancelToken`` of the iterator's work: the caller's ``cancel``, or the iterator closed (pool tasks stop)."""

    def __init__(self, cancel: CancelToken | None) -> None:
        self._cancel = cancel
        self.closed = threading.Event()

    def is_cancelled(self) -> bool:
        return self.closed.is_set() or (self._cancel is not None and self._cancel.is_cancelled())


def _pool_size() -> int:
    """Tasks this job may have running now: the calling thread's live FFT budget (``wave.fft.fft_threads``, the
    scheduler's R8 lane budget), at most ``LED_POOL_THREADS`` (the pool's size). The caller only waits while they
    run."""
    return max(1, min(LED_POOL_THREADS, fft_threads()))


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
            _check_cancel(stop)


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
            _check_cancel(self.stop)


def _full_tier(
    system: LensSystem,
    glass: GlassProvider,
    led: LedSource,
    s_mm: float,
    grid: GridSpec,
    target: GridSpec | None,
    patches: tuple[int, int],
    spectrum: list[tuple[float, float]],
    cap: list[WaveWarning],
    na: float,
    stop: _Stop,
    pool: ThreadPoolExecutor,
    factory: Factory,
    resample: Resample,
) -> Iterator[LedAccumulator]:
    """The full tier (module docstring, "Full tier"): per λ one build task (the reference patch's field and J,
    which also records the frozen plan before the patch replays start), then one task per other patch on the
    pool; the next λ's build runs while this λ's patches do. Results are added in the serial order."""
    plist = _centre_out(make_patches(led, patches))
    size = patch_size_mm(led, patches)
    ref = plist[0]
    on_axis = ref.center_mm == (0.0, 0.0)

    def build(wl: float) -> tuple[ReplayableFieldCache, InputPlane, list[WaveWarning], Field, NDArray[np.float64]]:
        _check_cancel(stop)
        cache, plane = _build(system, glass, led, wl, grid, False, stop, factory)
        notes = list(cache.warnings_at(s_mm))
        f0 = cache.at(s_mm) if on_axis else None  # the build's own input: identical to its replay
        field, j = measure_j_eff(cache, plane, led, wl, ref.center_mm, size, s_mm, notes, na, f0=f0, cancel=stop)
        return cache, plane, notes, field, j

    def patch_image(
        out: GridSpec,
        cache: ReplayableFieldCache,
        plane: InputPlane,
        wl: float,
        centre: tuple[float, float],
        j: NDArray[np.float64] | None,
        field: Field | None = None,
    ) -> tuple[F64, float, float, float, Frame, NDArray[np.float64], list[WaveWarning]]:
        """One patch on the output grid ``out``: ``field``/``j`` given (the reference patch), ``j`` given (one
        replay of the patch centre) or neither (centre + two J replays, :func:`measure_j_eff`)."""
        notes: list[WaveWarning] = []
        if j is None:
            field, j = measure_j_eff(cache, plane, led, wl, centre, size, s_mm, notes, na, cancel=stop)
        elif field is None:
            _check_cancel(stop)
            field = cache.replay(point_field(plane, led, wl, centre, na=na)[0], s_mm)
            notes.extend(cache.replay_warnings())
        return (*_patch_image(field, j, size, out, "full", resample), j, notes)

    acc: LedAccumulator | None = None
    j_first: list[NDArray[np.float64]] = []  # J of every patch at the first (centre) λ
    spilled = False
    flight = _InFlight(pool, stop)
    pending: Future | None = flight.submit(build, spectrum[0][0])  # type: ignore[type-arg]
    for k, (wl, w_wl) in enumerate(spectrum):
        cache, plane, build_notes, field, j_ref = _wait(pending, stop)  # type: ignore[arg-type]
        pending = None
        if target is None:
            target = _output_grid(grid, field, j_ref, led, False)
        specs = [(target, cache, plane, wl, ref.center_mm, j_ref, field)]
        for i, patch in enumerate(plist[1:], start=1):
            # J once per patch at the centre λ, moved by the reference patch's measured chromatic change
            j = None if k == 0 else j_first[i] + (j_ref - j_first[0])
            specs.append((target, cache, plane, wl, patch.center_mm, j, None))
        tasks: list[Future] = []  # type: ignore[type-arg]

        def top_up(k: int = k, specs=specs, tasks=tasks) -> None:  # type: ignore[no-untyped-def]
            """While the live budget has room: the next λ's build first (it overlaps this λ's patches), then the
            patches in order."""
            nonlocal pending
            while flight.room():
                if pending is None and k + 1 < len(spectrum):
                    pending = flight.submit(build, spectrum[k + 1][0])
                elif len(tasks) < len(specs):
                    tasks.append(flight.submit(patch_image, *specs[len(tasks)]))
                else:
                    return

        top_up()
        for i, patch in enumerate(plist):
            _check_cancel(stop)
            while i >= len(tasks):  # the budget is full of earlier work (the next build): wait for room
                flight.wait_room()
                top_up()
            image, lost, dx, dy, frame, j, notes = _wait(tasks[i], stop)
            top_up()
            if k == 0:
                j_first.append(j)
            if i == 0:
                notes = [*build_notes, *notes]
            if not spilled and lost > ENERGY_LOSS_WARN_REL:  # one spill note per tier (I5 R1 LOW: not per patch)
                notes = [*notes, *_spill(lost)]
                spilled = True
            if acc is None:
                acc = LedAccumulator(len(plist) * len(spectrum), dx, dy, is_preview=False, frame=frame)
                acc.note(cap)
            acc.note(notes)
            acc.add(image, patch.weight * w_wl)
            yield acc
        if pending is None and k + 1 < len(spectrum):  # the budget never had room for it during this λ
            pending = flight.submit(build, spectrum[k + 1][0])


def led_section_iter(
    system: LensSystem,
    glass: GlassProvider,
    led: LedSource,
    s_mm: float,
    grid: GridSpec,
    patches: tuple[int, int] = LED_PATCHES_DEFAULT,
    *,
    cancel: CancelToken | None = None,
    s_end_mm: float | None = None,
) -> Iterator[LedAccumulator]:
    """``LedSectionIterFn`` (v1.9 C5): the running accumulator after each (patch, λ) batch, preview first
    (module docstring). ``s_end_mm`` (keyword extension, W7 r2-m1) is the point pipeline's range end
    (``WavePipeline(..., s_end_mm=)``): a plane past the image label is the lens with its image surface moved there."""
    return _led_iter(system, glass, led, s_mm, grid, patches, cancel, preview=True, s_end_mm=s_end_mm)


def led_section(
    system: LensSystem,
    glass: GlassProvider,
    led: LedSource,
    s_mm: float,
    grid: GridSpec,
    patches: tuple[int, int] = LED_PATCHES_DEFAULT,
    *,
    s_end_mm: float | None = None,
) -> NDArray[np.float64]:
    """``LedSectionFn``: the full isoplanatic-convolution section at ``s_mm`` on ``grid`` (``grid.n``²); ``s_end_mm``
    as in :func:`led_section_iter`."""
    (acc,) = deque(_led_iter(system, glass, led, s_mm, grid, patches, None, preview=False, s_end_mm=s_end_mm), maxlen=1)
    return acc.image()
