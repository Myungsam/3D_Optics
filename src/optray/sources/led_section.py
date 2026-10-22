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
  points shifted by ``δ = patch/4`` along x and y (3 replays per patch and wavelength, at ``s``).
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
wavelengths centre-out, patches centre-out. ``cancel`` is checked per batch and before each pipeline
build; a cancelled run raises ``concurrent.futures.CancelledError`` like ``WavePipeline.build_cache``.
:func:`led_section` returns the final full image (it skips the preview, which does not change it).

Warnings: the yielded :class:`LedAccumulator` carries ``warnings`` (contract v1.10), the de-duplicated
``WaveWarning`` list of its tier: each build's ``warnings_at(s)``, every ``replay_warnings()`` (e.g.
``nyquist`` when a patch's tilt leaves the frozen on-axis grids or focus window, C2), and two of this
module's own ``energy_loss`` notes:

- the cone cap (I5 R1 M3): when the lens rim or the pattern accepts more than ``LED_MAX_NA``, only
  :func:`cone_kept_fraction` of the light the system accepts is computed; the note gives that fraction.
  The cap stays because NA > 0.5 is outside the scalar paraxial-pilot model the pipeline routes with
  (``na_gt_0p5``), not because of sampling (``sphere_exact`` removes the curvature);
- the kernel spill (I5 R1 L1): a patch image ``J_eff``·patch wider than the n × n grid falls partly off
  it; ``splat_kernel`` renormalises the rest, and the note gives the fraction that fell off.

The internal pipeline grid is ``grid.n`` (``preview_n``) samples with the pitch chosen by the pipeline
from the point source's cone (``na`` below) and ``auto_promote`` on: the requested ``dx_mm``/``dy_mm``
belong to the output section, not to the input plane. When ``grid.dx_mm`` is None the output keeps the
pitch of the first computed patch field.
"""

from __future__ import annotations

import importlib
import math
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import CancelledError
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy import fft as sfft
from scipy.integrate import quad

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.glass_types import GlassProvider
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

DELTA_PER_PATCH = 0.25  # J_eff finite-difference step δ = patch size / 4 (RC-5)
GAUSS_CONE_WIDTHS = 3.0  # a Gaussian pattern's cone is kept to 3θ (intensity tail exp(−18))
LED_MAX_NA = 0.5  # cap of the point cone (a Lambertian fills the hemisphere; the lens rim usually binds first)
CONE_TAPER = 0.2  # raised-cosine roll-off of the cone edge, as a fraction of the cone radius (inside the 1.25·a window)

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


def _plane_points(plane: InputPlane) -> tuple[F64, F64, F64, F64]:
    """Local x, y grids of the plane, their global points ``P`` (ny, nx, 3) and the frame matrix."""
    ny, nx = plane.shape
    x = (np.arange(nx) - nx // 2) * plane.dx_mm
    y = (np.arange(ny) - ny // 2) * plane.dy_mm
    m = np.asarray(plane.frame.matrix, dtype=np.float64)
    p = m[:3, 3] + x[None, :, None] * m[:3, 0] + y[:, None, None] * m[:3, 1]
    return x, y, p, m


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
    x, y, p, m = _plane_points(plane)
    ez, origin = m[:3, 2], m[:3, 3]
    axial = np.array([0.0, 0.0, -led.distance_mm])
    r0 = float(np.linalg.norm(origin - axial))
    if not r0 > 0.0:
        raise ValueError("the input plane passes through the emitter")
    centre = origin - r0 * ez
    point = np.array([xy_mm[0], xy_mm[1], -led.distance_mm])
    d = p - point
    rho = np.linalg.norm(d, axis=-1)
    rho_c = np.linalg.norm(p - centre, axis=-1)
    ahead = d[..., 2] > 0.0
    dz = np.where(ahead, d[..., 2], 1.0)
    weight = emission_weight(led, d[..., 0] / dz, d[..., 1] / dz)
    oblique = np.clip((d @ ez) / rho, 0.0, None)
    amp = np.where(ahead, np.sqrt(weight * oblique) * (r0 / rho), 0.0)
    if na is not None:
        a = r0 * math.tan(math.asin(min(na, 1.0 - 1e-12)))
        t = (np.hypot(x[None, :], y[:, None]) - a) / (CONE_TAPER * a)
        amp = amp * np.where(t <= 0.0, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(t, 0.0, 1.0))))
    # ρ − ρ_C without cancellation: (|P−E|² − |P−C|²)/(ρ + ρ_C) = (C − E)·(2P − E − C)/(ρ + ρ_C)
    diff = ((2.0 * p - point - centre) @ (centre - point)) / (rho + rho_c)
    k0 = 2.0 * math.pi / (wl_um * 1e-3)
    u = (amp * np.exp(-1j * k0 * plane.n * diff)).astype(FIELD_DTYPE)
    field = Field(u, plane.dx_mm, plane.dy_mm, wl_um, plane.n, plane.s_mm, "sphere_exact", None, (r0, r0), plane.frame)

    inten = amp * amp
    total = float(inten.sum())
    w2 = 2.0 * float((inten * (x[None, :] ** 2 + y[:, None] ** 2)).sum()) / total if total > 0.0 else plane.dx_mm**2
    q_inv = plane.n / r0 - 1j * (wl_um * 1e-3) / (math.pi * max(w2, plane.dx_mm * plane.dy_mm))
    pilot = PilotState(np.eye(2, dtype=np.complex128) / q_inv, plane.s_mm, plane.n, wl_um, plane.frame)
    return field, pilot


# --- one patch -------------------------------------------------------------------------------------


def centroid(field: Field) -> tuple[float, float] | None:
    """``|u|²`` centroid (x, y) in the field's frame; None for a dark field."""
    inten = np.abs(field.u.astype(np.complex128)) ** 2
    total = float(inten.sum())
    if not total > 0.0:
        return None
    ny, nx = inten.shape
    x = (np.arange(nx) - nx // 2) * field.dx
    y = (np.arange(ny) - ny // 2) * field.dy
    return float(inten.sum(axis=0) @ x) / total, float(inten.sum(axis=1) @ y) / total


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
) -> tuple[Field, NDArray[np.float64]]:
    """The patch-centre field at ``s_mm`` and ``J_eff = ∂centroid/∂(x_p, y_p)`` from two more replays at
    ``δ = DELTA_PER_PATCH``·patch size per axis. A zero-size axis or a dark field gives a zero column.
    Each replay's ``replay_warnings()`` is appended to ``notes`` when given; ``na`` is the point fields'
    cone (:func:`point_field`)."""

    def replay(xy: tuple[float, float]) -> Field:
        out = cache.replay(point_field(plane, led, wl_um, xy, na=na)[0], s_mm)
        if notes is not None:
            notes.extend(cache.replay_warnings())
        return out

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


# --- the iterator ----------------------------------------------------------------------------------


class LedAccumulator(IntensityAccumulator):
    """``IntensityAccumulator`` with the tier's de-duplicated wave ``warnings`` (module docstring)."""

    def __init__(self, n_total: int, dx_mm: float, dy_mm: float, *, is_preview: bool) -> None:
        super().__init__(n_total, dx_mm, dy_mm, is_preview=is_preview)
        self.warnings: list[WaveWarning] = []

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
) -> Iterator[LedAccumulator]:
    factory = factory if factory is not None else _resolve("wave_pipeline")
    resample = resample if resample is not None else _resolve("resample_to_grid")
    wls, wts = sample_spectrum(led.spectrum)
    order = np.argsort(np.abs(wls - led.spectrum.center_um), kind="stable")
    stages: list[tuple[bool, tuple[int, int], list[tuple[float, float]]]] = []
    if preview:
        stages.append((True, (1, 1), [(led.spectrum.center_um, 1.0)]))
    stages.append((False, patches, [(float(wls[i]), float(wts[i])) for i in order]))
    target = grid
    na = cone_na(system, led)
    kept = cone_kept_fraction(system, led)
    cap_note: WaveWarning = (
        "energy_loss",
        f"LED 원뿔 NA {_accepted_na(system, led):.3g} → {LED_MAX_NA:g} 제한: 계가 받는 빛의 {kept:.1%}만 계산",
    )
    for is_preview, counts, spectrum in stages:
        tier = "preview" if is_preview else "full"
        plist = _centre_out(make_patches(led, counts))
        size = patch_size_mm(led, counts)
        acc: LedAccumulator | None = None
        notes: list[WaveWarning] = [cap_note] if kept < 1.0 - ENERGY_LOSS_WARN_REL else []
        for wl, w_wl in spectrum:
            _check_cancel(cancel)
            cache, plane = _build(system, glass, led, wl, grid, is_preview, cancel, factory)
            notes.extend(cache.warnings_at(s_mm))
            for patch in plist:
                _check_cancel(cancel)
                field, j = measure_j_eff(cache, plane, led, wl, patch.center_mm, size, s_mm, notes, na)
                if target.dx_mm is None:  # keep the first field's pitch (the preview tier's when it runs first)
                    scale = grid.preview_n / grid.n if is_preview else 1.0
                    target = replace(grid, dx_mm=field.dx * scale, dy_mm=field.dy * scale)
                out = resample(field, target, tier=tier)
                image = np.abs(np.asarray(out.u, dtype=np.complex128)) ** 2  # type: ignore[attr-defined]
                kernel, lost = splat_kernel(size, j, image.shape[0], out.dx, out.dy, return_lost=True)  # type: ignore[attr-defined,misc]
                if lost > ENERGY_LOSS_WARN_REL:
                    notes.append(
                        ("energy_loss", f"LED 커널이 격자 밖으로 {lost:.1%} 넘침 (패치 상이 창보다 큼, 재정규화)")
                    )
                if acc is None:
                    n_total = len(plist) * len(spectrum)
                    acc = LedAccumulator(n_total, out.dx, out.dy, is_preview=is_preview)  # type: ignore[attr-defined]
                acc.note(notes)
                notes.clear()
                acc.add(_convolve(image, kernel), patch.weight * w_wl)
                yield acc


def led_section_iter(
    system: LensSystem,
    glass: GlassProvider,
    led: LedSource,
    s_mm: float,
    grid: GridSpec,
    patches: tuple[int, int] = LED_PATCHES_DEFAULT,
    *,
    cancel: CancelToken | None = None,
) -> Iterator[LedAccumulator]:
    """``LedSectionIterFn`` (v1.9 C5): the running accumulator after each (patch, λ) batch, preview first
    (module docstring)."""
    return _led_iter(system, glass, led, s_mm, grid, patches, cancel, preview=True)


def led_section(
    system: LensSystem,
    glass: GlassProvider,
    led: LedSource,
    s_mm: float,
    grid: GridSpec,
    patches: tuple[int, int] = LED_PATCHES_DEFAULT,
) -> NDArray[np.float64]:
    """``LedSectionFn``: the full isoplanatic-convolution section at ``s_mm`` on ``grid`` (``grid.n``²)."""
    (acc,) = deque(_led_iter(system, glass, led, s_mm, grid, patches, None, preview=False), maxlen=1)
    return acc.image()
