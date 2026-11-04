"""Fringe metrics: plan §6.1, §6.2, §6.3, §6.4 (lines 641-668); lane sheet p0-compose.

Pure numpy and scipy, no ``optray`` import. Maps are ``(ny, nx)`` arrays with pixel ``i`` at ``(i − n//2)·d``; ``dx``,
``dy`` are in mm, so frequencies are per mm and periods come back in µm.

Fringe spacing (§6.1). ``fringe_period(I, dx, dy, background=None, hint=None)`` picks the plan's estimator: the FFT peak
at ≥ 5 fringes across the beam (``n_fringes = 2w·|f|``, w from the second moment), else the linear fit of the
demodulated phase. Both return ``FringeEstimate`` (``period_um``, ``fx_per_mm``, ``fy_per_mm``, ``n_fringes``,
``px_per_fringe``, ``method``, ``phase_rad``, ``warnings``). No fringe raises ``FringeNotFound``: an estimator never
invents a number.

- ``fft_peak(I, dx, dy, background=None)``: Hann window, zero-padded 2-D FFT, highest local maximum off DC, refined by
  iterated log-parabolas on the exact DTFT. ``warnings`` holds ``few_fringes`` (< 5) and ``undersampled`` (< 4
  px/fringe).
- ``phase_fit(I, dx, dy, background=None, hint=None)``: demodulate at a first frequency, fit a plane to the phase,
  iterate. Pass ``background`` (``I1 + I2`` from ``compose``). It holds ±0.5 % from 1.4 fringes up (2.4e-5 at 2, 1.6e-3
  at 1.5); below that the sidebands of the map overlap (1.0 % at 1.25, 5.5 % at 1), it warns ``below_phase_fit_range``,
  and the fit to use is the next one.
- ``linear_phase_fit(c, dx, dy, weight=None)``: frequency, phase and rms of a complex map such as ``mutual``, without
  unwrapping, at any number of fringes. Fringe frequency is reported with the sign of the phase gradient of ``c``, in
  cycles per mm.

Visibility (§6.2, never from maxima and minima).

- ``demodulate(I, dx, dy, f, background=None, relative_width=0.2)`` returns ``Demodulated``: ``c`` the sideband at
  ``+f``, ``b`` the baseband, ``v_map = 2|c|/b``, ``phase``, and ``area_visibility(weight)``. Both channels pass the
  same low-pass filter, so a beam envelope cancels in the ratio.
- ``v_map_from_mutual(M, Ia, Ib)``: ``2|M|/(Ia + Ib)``. ``v_mutual(M, Ia, Ib)``: the ratio of sums over the map, ``V``
  of fringeless scenes (S-S, S-TS, S-L, Michelson + LA1131).
- ``v_area(M, Ia, Ib, shear_mm=0, w_mm=None)``: §6.4's ``V_area``, with the beam-shear overlap ``O(d) = exp(−d²/(2w²))``
  divided out.
- ``v_pixel_reference(g, phi)``: ``V_ref(P) = |Σ_e g_e(P) e^{iφ_e}| / Σ_e g_e(P)`` with the emitter on axis 0.
- ``compare_v_pixels(V, V_ref, I, frac=0.1)``: ``|V − V_ref|`` against ``v_tolerance(V_ref) = 0.02·max(V_ref, 0.2)`` on
  the pixels with ``I ≥ frac·max I``; returns ``PixelVCompare`` (``max_abs_err``, ``max_usage``, ``passed``,
  ``n_pixels``, ``worst_index``).

Others. ``rel_l2(a, ref)``, ``four_step(I0, I1, I2, I3)`` (``FourStep``: ``phase``, ``v``, ``mean``; steps of the
arm-phase difference ``+kπ/2``), ``fwhm(x, y)`` (main lobe, linear interpolation; it cannot see aliases, F33).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

MIN_FFT_FRINGES = 5.0  # below this: phase fit, not FFT (plan line 642)
MIN_PHASE_FIT_FRINGES = 1.4  # phase_fit on the map itself loses ±0.5 % below this; fit ``mutual`` there instead
PHASE_FIT_STOP_REL = 1e-5
MIN_PX_PER_FRINGE = 4.0
MIN_PEAK_REL = 1e-5  # fft_peak: amplitude below this × the windowed mean intensity is no fringe (V about 2e-5)
LOBE_FRINGES = 3.0  # fft_peak without background: the beam envelope's own lobe fills 2w·f below this
V_TOL_REL = 0.02
V_TOL_FLOOR = 0.2


class FringeNotFound(ValueError):
    """The map holds no fringe peak: an estimator must fail loudly, not return a number."""


@dataclass(frozen=True)
class FringeEstimate:
    """``I ≈ b(1 + V cos(2π(fx·x + fy·y) + phase_rad))``; ``fx ≥ 0`` is chosen, the conjugate being the same fringe."""

    period_um: float
    fx_per_mm: float
    fy_per_mm: float
    n_fringes: float
    px_per_fringe: float
    method: str
    phase_rad: float
    warnings: tuple[str, ...] = ()


def _coords(shape: tuple[int, int], dx: float, dy: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ny, nx = shape
    return (np.arange(nx) - nx // 2) * dx, (np.arange(ny) - ny // 2) * dy


def _beam_width_mm(
    env: NDArray[np.float64], x: NDArray[np.float64], y: NDArray[np.float64], fx: float, fy: float
) -> float:
    """``2w`` along the fringe normal from the second moment (``⟨s²⟩ = w²/4`` for a Gaussian); capped by the map."""
    norm = math.hypot(fx, fy)
    cx, cy = fx / norm, fy / norm
    weight = np.clip(env, 0.0, None)
    total = weight.sum()
    if total <= 0.0:
        return float(np.ptp(x))
    s = cx * x[None, :] + cy * y[:, None]
    mean = float((weight * s).sum() / total)
    var = float((weight * (s - mean) ** 2).sum() / total)
    extent = float(abs(cx) * np.ptp(x) + abs(cy) * np.ptp(y))
    return min(4.0 * math.sqrt(max(var, 0.0)), extent)


def _dtft_power(signal, x, y, fx: float, fy: float) -> float:
    ex = np.exp(-2j * np.pi * fx * x)
    ey = np.exp(-2j * np.pi * fy * y)
    value = ey @ (signal @ ex)
    return float(value.real * value.real + value.imag * value.imag)


def _refine_peak(signal, x, y, fx: float, fy: float, step_x: float, step_y: float) -> tuple[float, float]:
    """Iterated log-parabolas per axis on the exact DTFT, from the coarse FFT bin until the peak stops moving."""
    for _ in range(12):
        moved = 0.0
        for axis, step in ((0, step_x), (1, step_y)):
            p = [
                _dtft_power(signal, x, y, fx + s * step * (axis == 0), fy + s * step * (axis == 1))
                for s in (-1.0, 0.0, 1.0)
            ]
            lo, mid, hi = (math.log(max(v, 1e-300)) for v in p)
            curve = lo - 2.0 * mid + hi
            shift = 0.5 * (lo - hi) / curve if curve < 0.0 else 0.0
            shift = float(np.clip(shift, -1.0, 1.0))
            if axis == 0:
                fx += shift * step
            else:
                fy += shift * step
            moved = max(moved, abs(shift))
        if moved < 0.25:
            step_x, step_y = 0.5 * step_x, 0.5 * step_y
        if moved < 1e-3 and step_x < 1e-3 / (np.ptp(x) + 1e-300):
            break
    return fx, fy


def _estimate(env, x, y, dx, dy, fx, fy, phase, method) -> FringeEstimate:
    freq = math.hypot(fx, fy)
    if not freq > 0.0:
        raise FringeNotFound("zero fringe frequency")
    tie = 1e-6 * freq  # a fringe along y must not take its sign from rounding in fx
    if fx < -tie or (abs(fx) <= tie and fy < 0.0):
        fx, fy, phase = -fx, -fy, -phase
    width = _beam_width_mm(env, x, y, fx, fy)
    n_fringes = width * freq
    px = 1.0 / (freq * max(dx, dy))
    warnings = []
    if n_fringes < MIN_FFT_FRINGES:
        warnings.append("few_fringes")
    if n_fringes < MIN_PHASE_FIT_FRINGES:
        warnings.append("below_phase_fit_range")
    if px < MIN_PX_PER_FRINGE:
        warnings.append("undersampled")
    return FringeEstimate(1e3 / freq, fx, fy, n_fringes, px, method, phase, tuple(warnings))


def fft_peak(
    intensity: ArrayLike,
    dx: float,
    dy: float,
    background: ArrayLike | None = None,
    *,
    pad: int = 2,
) -> FringeEstimate:
    """§6.1's estimator for ≥ 5 fringes. ``background`` is ``I1 + I2`` when the arms are known. Without it a high-pass
    takes the envelope out and frequencies below 3 fringes across the beam are not searched, because that lobe lives
    there."""
    image = np.asarray(intensity, dtype=np.float64)
    ny, nx = image.shape
    env = image if background is None else np.asarray(background, dtype=np.float64)
    x, y = _coords(image.shape, dx, dy)
    width_x, width_y = _beam_width_mm(env, x, y, 1.0, 0.0), _beam_width_mm(env, x, y, 0.0, 1.0)
    if background is None:
        fx_all, fy_all = np.fft.fftfreq(nx, dx)[None, :], np.fft.fftfreq(ny, dy)[:, None]
        reach2 = (fx_all * width_x) ** 2 + (fy_all * width_y) ** 2
        lowpass = np.exp(-0.5 * reach2 / (0.25 * LOBE_FRINGES) ** 2)  # 3e-4 at the edge of the search
        signal = image - np.fft.ifft2(np.fft.fft2(image) * lowpass).real
    else:
        signal = image - env
    win = np.hanning(ny + 2)[1:-1][:, None] * np.hanning(nx + 2)[1:-1][None, :]
    windowed = signal * win
    spec = np.abs(np.fft.fftshift(np.fft.fft2(windowed, s=(pad * ny, pad * nx)))) ** 2
    cy, cx = pad * ny // 2, pad * nx // 2
    local_max = spec == ndimage.maximum_filter(spec, size=3, mode="constant", cval=0.0)
    local_max[: cy + 1, :] = False  # the half plane fy > 0; a conjugate peak is the same fringe
    local_max[cy, cx + 1 :] = spec[cy, cx + 1 :] == ndimage.maximum_filter1d(spec[cy, :], 3)[cx + 1 :]
    local_max[cy, cx - 1 : cx + 2] = False
    fx_bins = (np.arange(pad * nx) - cx) / (pad * nx * dx)
    fy_bins = (np.arange(pad * ny) - cy) / (pad * ny * dy)
    if background is None:
        local_max &= np.hypot(fx_bins[None, :] * width_x, fy_bins[:, None] * width_y) >= LOBE_FRINGES
    floor = (MIN_PEAK_REL * float(np.sum(np.clip(env, 0.0, None) * win))) ** 2
    rows, cols = np.nonzero(local_max & (spec > floor))
    if rows.size == 0:
        raise FringeNotFound(
            "no fringe peak off DC; below 3 fringes across the beam pass background or use phase_fit's hint"
        )
    best = int(np.argmax(spec[rows, cols]))
    step_x, step_y = 1.0 / (pad * nx * dx), 1.0 / (pad * ny * dy)
    fx, fy = _refine_peak(windowed, x, y, float(fx_bins[cols[best]]), float(fy_bins[rows[best]]), step_x, step_y)
    value = np.exp(-2j * np.pi * fy * y) @ (windowed @ np.exp(-2j * np.pi * fx * x))
    return _estimate(env, x, y, dx, dy, fx, fy, float(np.angle(value)), "fft_peak")


@dataclass(frozen=True)
class PhasePlane:
    """``arg c ≈ 2π(fx·x + fy·y) + phase0``, with the weighted rms of the remainder."""

    fx_per_mm: float
    fy_per_mm: float
    phase0_rad: float
    rms_rad: float


def linear_phase_fit(c: ArrayLike, dx: float, dy: float, weight: ArrayLike | None = None) -> PhasePlane:
    """Plane through the phase of ``c``, weighted by ``weight`` (default ``|c|²``). No unwrapping: the gradient comes
    from weighted products of neighbours, and the remainder then has no wraps left to fit."""
    field = np.asarray(c, dtype=np.complex128)
    w = np.abs(field) ** 2 if weight is None else np.asarray(weight, dtype=np.float64)
    if not np.any(w > 0.0):
        raise FringeNotFound("a phase fit needs a non-zero weight")
    x, y = _coords(field.shape, dx, dy)
    root = np.sqrt(np.clip(w, 0.0, None))
    unit = np.where(np.abs(field) > 0.0, field / np.where(np.abs(field) > 0.0, np.abs(field), 1.0), 0.0) * root
    fx = float(np.angle(np.sum(unit[:, 1:] * np.conj(unit[:, :-1])))) / (2.0 * np.pi * dx)
    fy = float(np.angle(np.sum(unit[1:, :] * np.conj(unit[:-1, :])))) / (2.0 * np.pi * dy)
    xx, yy = np.meshgrid(x, y)
    normal = np.array(
        [
            [np.sum(w * xx * xx), np.sum(w * xx * yy), np.sum(w * xx)],
            [np.sum(w * xx * yy), np.sum(w * yy * yy), np.sum(w * yy)],
            [np.sum(w * xx), np.sum(w * yy), np.sum(w)],
        ]
    )
    # A one-pixel-wide map has no slope along its short axis: that row and column of the normal matrix are zero.
    free = np.diag(normal) > 0.0
    phase0 = 0.0
    for _ in range(3):
        rest = field * np.exp(-2j * np.pi * (fx * xx + fy * yy))
        phase0 = float(np.angle(np.sum(w * rest / np.where(np.abs(rest) > 0.0, np.abs(rest), 1.0))))
        small = np.angle(rest * np.exp(-1j * phase0))
        moments = np.array([np.sum(w * xx * small), np.sum(w * yy * small), np.sum(w * small)])
        coef = np.zeros(3)
        coef[free] = np.linalg.solve(normal[np.ix_(free, free)], moments[free])
        fx += float(coef[0]) / (2.0 * np.pi)
        fy += float(coef[1]) / (2.0 * np.pi)
        phase0 += float(coef[2])
    rest = field * np.exp(-1j * (2.0 * np.pi * (fx * xx + fy * yy) + phase0))
    remainder = np.angle(rest)
    rms = math.sqrt(float(np.sum(w * remainder**2) / np.sum(w)))
    return PhasePlane(fx, fy, float(np.angle(np.exp(1j * phase0))), rms)


@dataclass(frozen=True, eq=False)
class Demodulated:
    c: NDArray[np.complex128]
    b: NDArray[np.float64]
    fx_per_mm: float
    fy_per_mm: float

    @property
    def v_map(self) -> NDArray[np.float64]:
        floor = 1e-12 * float(np.abs(self.b).max())
        return 2.0 * np.abs(self.c) / np.where(np.abs(self.b) > floor, self.b, np.inf)

    @property
    def phase(self) -> NDArray[np.float64]:
        return np.angle(self.c)

    def area_visibility(self, weight: ArrayLike | None = None) -> float:
        """``2|Σ c·weight|/Σ b·weight``: the map's coherent ratio, with the carrier taken out of ``c``."""
        w = 1.0 if weight is None else np.asarray(weight, dtype=np.float64)
        total = float(np.sum(self.b * w))
        return 2.0 * abs(complex(np.sum(self.c * w))) / total


def demodulate(
    intensity: ArrayLike,
    dx: float,
    dy: float,
    f_per_mm: tuple[float, float],
    background: ArrayLike | None = None,
    *,
    relative_width: float = 0.2,
) -> Demodulated:
    """Complex demodulation at ``f_per_mm`` (§6.2). The filter is a Gaussian of σ ``relative_width·|f|`` around 0 after
    the shift. With 0.2 the DC lobe leaks in at ``exp(−12.5)``. ``c`` keeps the small remaining carrier when
    ``f_per_mm`` is only an estimate. ``background`` (``I1 + I2``) removes the DC lobe first, for few fringes."""
    image = np.asarray(intensity, dtype=np.float64)
    fx0, fy0 = f_per_mm
    freq = math.hypot(fx0, fy0)
    if not freq > 0.0:
        raise FringeNotFound("demodulation needs a non-zero carrier")
    x, y = _coords(image.shape, dx, dy)
    xx, yy = np.meshgrid(x, y)
    base = image if background is None else np.asarray(background, dtype=np.float64)
    ac = image if background is None else image - base
    carrier = np.exp(-2j * np.pi * (fx0 * xx + fy0 * yy))
    sigma_f = relative_width * freq
    ny, nx = image.shape
    fxs = np.fft.fftfreq(nx, dx)[None, :]
    fys = np.fft.fftfreq(ny, dy)[:, None]
    lowpass = np.exp(-0.5 * (fxs**2 + fys**2) / (sigma_f * sigma_f))
    c = np.fft.ifft2(np.fft.fft2(ac * carrier) * lowpass)
    b = np.fft.ifft2(np.fft.fft2(base) * lowpass).real
    return Demodulated(c, b, fx0, fy0)


def phase_fit(
    intensity: ArrayLike,
    dx: float,
    dy: float,
    background: ArrayLike | None = None,
    *,
    hint: tuple[float, float] | None = None,
    relative_width: float | None = None,
    max_iterations: int = 40,
) -> FringeEstimate:
    """§6.1's estimator for few fringes: demodulate, fit the phase, repeat with the corrected carrier until it stops
    moving (each pass only contracts: 12 passes at 2 fringes, about 20 at 1.5, from a first frequency 20 % off).

    With ``background`` there is no DC lobe, so the filter is wider (σ = 0.4·|f|): the envelope of a few-fringe beam is
    wide in frequency. Without it the filter stays at 0.2·|f| and a ``hint`` is required below 3 fringes across the
    beam."""
    image = np.asarray(intensity, dtype=np.float64)
    x, y = _coords(image.shape, dx, dy)
    if hint is None:
        coarse = fft_peak(image, dx, dy, background)
        fx, fy = coarse.fx_per_mm, coarse.fy_per_mm
    else:
        fx, fy = hint
    width = (0.2 if background is None else 0.4) if relative_width is None else relative_width
    env = np.clip(image if background is None else np.asarray(background, dtype=np.float64), 0.0, None)
    phase = 0.0
    for _ in range(max_iterations):
        demod = demodulate(image, dx, dy, (fx, fy), background, relative_width=width)
        plane = linear_phase_fit(demod.c, dx, dy, weight=env * env)
        fx, fy, phase = fx + plane.fx_per_mm, fy + plane.fy_per_mm, plane.phase0_rad
        if math.hypot(plane.fx_per_mm, plane.fy_per_mm) <= PHASE_FIT_STOP_REL * math.hypot(fx, fy):
            break
    return _estimate(env, x, y, dx, dy, fx, fy, phase, "phase_fit")


def fringe_period(
    intensity: ArrayLike,
    dx: float,
    dy: float,
    background: ArrayLike | None = None,
    *,
    hint: tuple[float, float] | None = None,
) -> FringeEstimate:
    """The plan's choice: FFT peak at ≥ 5 fringes, phase fit otherwise."""
    if hint is None:
        coarse = fft_peak(intensity, dx, dy, background)
        if coarse.n_fringes >= MIN_FFT_FRINGES:
            return coarse
        hint = (coarse.fx_per_mm, coarse.fy_per_mm)
    return phase_fit(intensity, dx, dy, background, hint=hint)


def v_map_from_mutual(mutual: ArrayLike, ia: ArrayLike, ib: ArrayLike) -> NDArray[np.float64]:
    """``2|M|/(Ia + Ib)`` per pixel; 0 where both arms are dark."""
    total = np.asarray(ia, dtype=np.float64) + np.asarray(ib, dtype=np.float64)
    positive = total > 0.0
    return np.where(positive, 2.0 * np.abs(mutual) / np.where(positive, total, 1.0), 0.0)


def v_mutual(mutual: ArrayLike, ia: ArrayLike, ib: ArrayLike) -> float:
    """``2|⟨U_aU_b*⟩|/(⟨|U_a|²⟩ + ⟨|U_b|²⟩)``: means over the map (§6.2), so for arms of one direction. Over fringes the
    mutual term averages out; use ``demodulate`` or ``v_map_from_mutual`` there."""
    return 2.0 * abs(complex(np.sum(mutual))) / float(np.sum(ia) + np.sum(ib))


def v_area(
    mutual: ArrayLike, ia: ArrayLike, ib: ArrayLike, *, shear_mm: float = 0.0, w_mm: float | None = None
) -> float:
    """``V_area`` of §6.4, the integrals taken over the map: arms of one direction, as in ``v_mutual``. The detector
    must cover ``S/2 + 3w + |d|``."""
    overlap = 1.0
    if shear_mm != 0.0:
        if w_mm is None:
            raise ValueError("a sheared V_area needs the beam radius w_mm")
        overlap = math.exp(-(shear_mm * shear_mm) / (2.0 * w_mm * w_mm))
    return v_mutual(mutual, ia, ib) / overlap


def v_tolerance(v_ref: ArrayLike) -> NDArray[np.float64]:
    """``0.02·max(V_ref, 0.2)``: the §6.4 limit, also the pixel limit."""
    return V_TOL_REL * np.maximum(np.asarray(v_ref, dtype=np.float64), V_TOL_FLOOR)


def v_pixel_reference(g: ArrayLike, phi: ArrayLike) -> NDArray[np.float64]:
    """Dense pixel reference with the emitter on axis 0 of ``g`` (weights per pixel) and ``phi``."""
    weight = np.asarray(g, dtype=np.float64)
    numerator = np.abs(np.sum(weight * np.exp(1j * np.asarray(phi, dtype=np.float64)), axis=0))
    denominator = np.sum(weight, axis=0)
    return numerator / np.where(denominator > 0.0, denominator, np.inf)


@dataclass(frozen=True)
class PixelVCompare:
    max_abs_err: float
    max_usage: float
    n_pixels: int
    worst_index: tuple[int, ...]

    @property
    def passed(self) -> bool:
        return self.max_usage <= 1.0


def compare_v_pixels(v: ArrayLike, v_ref: ArrayLike, intensity: ArrayLike, *, frac: float = 0.1) -> PixelVCompare:
    """``|V − V_ref|`` over the pixels with ``I ≥ frac·max I``; ``max_usage`` is the largest error/tolerance there."""
    v_arr = np.asarray(v, dtype=np.float64)
    ref = np.asarray(v_ref, dtype=np.float64)
    image = np.asarray(intensity, dtype=np.float64)
    if v_arr.shape != ref.shape or v_arr.shape != image.shape:
        raise ValueError(f"shapes differ: {v_arr.shape}, {ref.shape}, {image.shape}")
    lit = image >= frac * float(image.max())
    err = np.abs(v_arr - ref)
    usage = np.where(lit, err / v_tolerance(ref), 0.0)
    index = np.unravel_index(int(np.argmax(usage)), usage.shape)
    return PixelVCompare(float(err[lit].max()), float(usage.max()), int(lit.sum()), tuple(int(i) for i in index))


def rel_l2(values: ArrayLike, reference: ArrayLike) -> float:
    """``‖a − ref‖₂/‖ref‖₂`` over all pixels; complex maps compare complex."""
    a, ref = np.asarray(values), np.asarray(reference)
    if a.shape != ref.shape:
        raise ValueError(f"shapes differ: {a.shape}, {ref.shape}")
    return float(np.linalg.norm((a - ref).ravel()) / np.linalg.norm(ref.ravel()))


@dataclass(frozen=True)
class FourStep:
    phase: float | NDArray[np.float64]
    v: float | NDArray[np.float64]
    mean: float | NDArray[np.float64]


def four_step(i0: ArrayLike, i1: ArrayLike, i2: ArrayLike, i3: ArrayLike) -> FourStep:
    """``I_k = b(1 + V cos(φ + kπ/2))``: ``φ = atan2(I3 − I1, I0 − I2)``, ``V = √((I0−I2)² + (I3−I1)²)/(2b)``."""
    i0, i1, i2, i3 = (np.asarray(i, dtype=np.float64) for i in (i0, i1, i2, i3))
    mean = 0.25 * (i0 + i1 + i2 + i3)
    cosine, sine = i0 - i2, i3 - i1
    return FourStep(np.arctan2(sine, cosine), 0.5 * np.hypot(cosine, sine) / np.where(mean > 0.0, mean, np.inf), mean)


def fwhm(x: ArrayLike, y: ArrayLike) -> float:
    """Full width at half maximum of the main lobe around the largest ``y``, linearly interpolated.

    Raises when the half level is not crossed on one side: that is a truncated scan, not a width."""
    xs, ys = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    peak = int(np.argmax(ys))
    half = 0.5 * float(ys[peak])
    right = peak
    while right < ys.size - 1 and ys[right] > half:
        right += 1
    left = peak
    while left > 0 and ys[left] > half:
        left -= 1
    if ys[right] > half or ys[left] > half:
        raise ValueError("fwhm: the scan does not reach half maximum on both sides")
    x_right = xs[right - 1] + (half - ys[right - 1]) / (ys[right] - ys[right - 1]) * (xs[right] - xs[right - 1])
    x_left = xs[left] + (half - ys[left]) / (ys[left + 1] - ys[left]) * (xs[left + 1] - xs[left])
    return float(x_right - x_left)
