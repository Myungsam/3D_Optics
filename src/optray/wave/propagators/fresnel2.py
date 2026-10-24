"""Two-step (scaled) Fresnel propagator, plan §2.3(b) ``out→out`` case (A4).

sphere → waist → sphere: the segment ``s1 → s2`` is split at the pilot waist plane
``s_m = pilot.waist_plane_s_mm`` (the canonical cached plane; for an astigmatic pilot the
zR⁻²-weighted mean of the principal waists), which may lie outside the segment (virtual waist,
e.g. when the beam does not pass a focus). Each step is one Fresnel
transform evaluated as a scaled DFT (Bluestein chirp-z), so the waist and output grids are
free: by default they follow :func:`fresnel2_grids` (the pilot beam radius, widened to hold the
field's own band); ``dx_out_mm`` / ``dx_waist_mm`` override them.

Default grids (:func:`fresnel2_grids`, per axis, ``λ_m = λ0/n``, ``N`` samples, input pitch ``dx``):

- waist ``dx_w = min(max(dx·w_m/w_1, 2·λ_m·|d1|·B/N), λ_m·|d1|/(N·dx))``. Step 1 maps the spatial
  frequency ``f`` of its pre-chirped input to the waist position ``λ_m·d1·f``; ``B`` is the half-band
  holding all but ``WAIST_TAIL_REL`` of that input's power (above its round-off floor,
  :func:`band_half_width_px`), so the waist window ``N·dx_w`` holds the
  field's spectrum (a hard-edged beam's Airy rings, not only the pilot waist). The cap is the step-1
  DFT period (every angle the input grid holds).
- output ``dx_2 = min(dx·w_2/w_1, λ_m·|d2|/(N·dx_w))``: the step-2 window never exceeds its DFT period.
- A skipped step keeps its grid (``d1 = 0``: the input grid; ``d2 = 0``: the waist grid).

For a Gaussian on a window of at least ±1.7 w (its 1e-3 tail), and for any field whose step-1
spectrum the pilot-scaled waist band holds to ``WAIST_TAIL_REL``, both reduce to the pilot-scaled
grids ``dx·w_m/w_1``, ``dx·w_2/w_1`` (same pixels per beam radius as the input).

Replay binding: a caller that must land another input on the grids of an earlier call (pop4's
frozen plan) passes that call's realised pitches, ``extras["waist"].dx/.dy`` and ``field.dx/.dy``,
as ``TwoStepFresnel(dx_waist_mm=, dy_waist_mm=, dx_out_mm=, dy_out_mm=)``; the band rule is then
not evaluated. A skipped step ignores its override (``d1 = 0``: the input grid; ``d2 = 0``: the
waist grid), which the recorded values of the same span already equal.

Conventions (``contracts.wave_types``, D18 revision 2):

- Envelope Fresnel kernel over ``d`` in index ``n`` (e^{−ikz}, carrier not stored, F-asm-2):
  ``U_b(x_b) = i·n/(λ0·d) ∬ U_a(x_a)·exp(−i·k0·n·|x_b − x_a|²/(2d)) d²x_a``. Negative ``d``
  is the inverse transform. The prefactor carries ``dx_a·dy_a`` per step, so the power
  ``P = Σ|u|²·dx·dy`` is conserved with per-axis ``dx`` (Parseval) when ``dx`` changes.
- Quadratic phases are written ``−(k0/2)·rᵀ C r``; ``C = Re(ref_Q⁻¹)`` for ``sphere_quad``.
  Expanding the kernel turns each step into pre-chirp → scaled DFT → post-chirp.
- Input: ``plane`` or ``sphere_quad``. Output: ``sphere_quad`` against the output pilot Q.
  ``extras["waist"]``: the (possibly virtual) waist-plane field as ``plane``, for the FieldCache.
- The frame origin moves by ``ds`` along local z (F-asm-4); outputs carry ``medium.n`` (F-asm-3).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import get_args

import numpy as np
import scipy.fft as sfft
from numpy.typing import NDArray

from optray.contracts.wave_types import (
    FIELD_DTYPE,
    FRESNEL_VALIDITY_MAX_RAD,
    NYQUIST_GRADIENT_LIMIT,
    Field,
    Medium,
    OutRoute,
    PilotState,
    PropResult,
    WaveWarning,
)
from optray.wave import cancel as wcancel
from optray.wave import fft as wfft
from optray.wave.pilot import fresnel_eps_rad, waist_plane_s_mm
from optray.wave.propagators._common import check_inputs, make_result

STEP_SKIP_MM = 1e-6  # a step shorter than this is the identity (plane already at the waist)
STEP_DTYPE = np.complex64
"""Working precision of a TwoStepFresnel step (W6 perf-fft, lead decision: builds and replays alike; the chirp phases
are float64 and the band estimate stays complex128). AC-8..16 keep ≥ 50 % of their tolerance margins; the AC-19 mask
image moves by 4.3e-7 rel L2 against complex128."""
# Step-1 spectral power the pilot-scaled waist window may drop per axis before the band widens it. It is
# cut away at the waist for every later plane, so each fresnel2 leg may lose up to about this much, silently
# (a hard disc: 0.18 % at the waist, 0.38 % at the output); only the build-side ledger sums a chain of such
# legs. The trade (I5 R3c F2, R3d N8): pop4's window budget (WINDOW_TAIL_REL = 1e-6) or 1e-8 counted the
# truncation tails pop4 leaves in a windowed input's spectrum (1e-6..1e-4, an HG_m≤3 on a TEM00's ±3 w window)
# as band and pushed the waist to the DFT cap: L2 0.0175 against band-limited ASM and a window-edge Nyquist of
# 8–19. 1e-3 gives L2 0.0017 (HG50 0.045 → 0.016); 1e-2 loses 1.4 % (energy_loss). A clipped beam whose rings
# carry more (a hard disc: 6 % outside the pilot band) still widens to them.
WAIST_TAIL_REL = 1e-3
NOISE_FLOOR_REL = 1e-8  # an outer-marginal median at most this × its peak is round-off (1e-15..1e-12), subtracted first


def scaled_dft(
    f: NDArray, alpha: float, m: int, axis: int, workers: int | None = None, dtype: type = np.complex128
) -> NDArray:
    """``X[q] = Σ_p f[p]·exp(+2πi·alpha·p·q)`` along ``axis`` with centred indices
    ``p = j − N//2``, ``q = i − m//2`` (Bluestein: ``pq = (p² + q² − (q − p)²)/2``). The chirps and the transformed
    kernel depend on (n, m, alpha) only and are cached in ``wave.fft.kernel_cache`` (W6 perf-fft). ``dtype`` is the
    working precision (complex128, or complex64 for TwoStepFresnel's steps); the chirps are computed in float64
    phase and stored in that precision."""
    f = np.moveaxis(np.asarray(f, dtype), axis, -1)
    n = f.shape[-1]
    size = sfft.next_fast_len(n + m - 1)
    w = wfft.workers(workers)

    def build():
        return tuple(np.asarray(v, dtype) for v in _bluestein(n, m, alpha, size, w))

    chirp_p, kernel, chirp_q = wfft.kernel_cache.get(("bluestein", n, m, float(alpha), np.dtype(dtype).str), build)
    buf = np.zeros(f.shape[:-1] + (size,), dtype)  # the zero padding fft(x, size) would add
    np.multiply(f, chirp_p, out=buf[..., :n])
    a = sfft.fft(buf, axis=-1, overwrite_x=True, workers=w)
    a *= kernel
    c = sfft.ifft(a, axis=-1, overwrite_x=True, workers=w)[..., n - 1 : n - 1 + m]
    return np.moveaxis(c * chirp_q, -1, axis)


def _bluestein(n: int, m: int, alpha: float, size: int, workers: int):
    """(chirp over p, FFT of the conjugate chirp over q − p, chirp over q) of :func:`scaled_dft`."""
    p = np.arange(n) - n // 2
    q = np.arange(m) - m // 2
    t = np.arange(-(m // 2) - (n - 1 - n // 2), m - m // 2 + n // 2)  # all q − p, length n + m − 1

    def chirp(x: NDArray) -> NDArray[np.complex128]:  # exp(iπ·alpha·x²), reduced mod 1 turn
        return np.exp(2j * math.pi * np.mod(0.5 * alpha * x.astype(np.float64) ** 2, 1.0))

    return chirp(p), sfft.fft(np.conj(chirp(t)), size, workers=workers), chirp(q)


def _pre_chirp(
    shape: tuple[int, int],
    dx: float,
    dy: float,
    c: NDArray,
    d: float,
    n: float,
    wl0_mm: float,
    dtype: type = np.complex128,
) -> NDArray:
    """``exp(−i·k0/2·(rᵀ C r + (n/d)·r²))``: a step's input chirp (complex64) and the band estimate's (complex128),
    phase in float64, cached."""

    def build():
        k0 = 2.0 * math.pi / wl0_mm
        x, y = _coords(shape, dx, dy)

        out = np.empty(shape, dtype)

        def fill(r: slice) -> None:  # row blocks on wave.fft.map_rows (elementwise: the same bits)
            yr = y[r]
            out[r] = np.exp(-0.5j * k0 * (_quad(c, x, yr) + (n / d) * (x * x + yr * yr))).astype(dtype, copy=False)

        wfft.map_rows(shape[0], fill)
        return out

    key = wfft.kernel_key(
        "fresnel2_pre", shape, dx, dy, wl0_mm, d, n, np.asarray(c, np.float64).tobytes(), np.dtype(dtype).str
    )
    return wfft.kernel_cache.get(key, build)


def _post_chirp(
    shape: tuple[int, int],
    dx: float,
    dy: float,
    c: NDArray,
    d: float,
    n: float,
    wl0_mm: float,
    dtype: type = np.complex128,
) -> NDArray:
    """``exp(i·post)``, ``post = −k0/2·((n/d)·r² − rᵀ C r)``: a step's output chirp, phase in float64, cached in
    ``dtype``."""

    def build():
        k0 = 2.0 * math.pi / wl0_mm
        x, y = _coords(shape, dx, dy)

        out = np.empty(shape, dtype)

        def fill(r: slice) -> None:  # row blocks on wave.fft.map_rows (elementwise: the same bits)
            yr = y[r]
            post = -0.5 * k0 * ((n / d) * (x * x + yr * yr) - _quad(c, x, yr))
            out[r] = np.exp(1j * post).astype(dtype, copy=False)

        wfft.map_rows(shape[0], fill)
        return out

    key = wfft.kernel_key(
        "fresnel2_post", shape, dx, dy, wl0_mm, d, n, np.asarray(c, np.float64).tobytes(), np.dtype(dtype).str
    )
    return wfft.kernel_cache.get(key, build)


def _coords(shape: tuple[int, int], dx: float, dy: float) -> tuple[NDArray, NDArray]:
    ny, nx = shape
    return (np.arange(nx) - nx // 2)[None, :] * dx, (np.arange(ny) - ny // 2)[:, None] * dy


def _quad(c: NDArray, x: NDArray, y: NDArray) -> NDArray:
    """``rᵀ C r`` for a real 2×2 ``C``."""
    return c[0, 0] * x * x + (c[0, 1] + c[1, 0]) * x * y + c[1, 1] * y * y


def _q_at(pilot: PilotState, s_mm: float) -> NDArray[np.complex128]:
    return np.asarray(pilot.Q, np.complex128) + ((s_mm - pilot.s_mm) / pilot.n) * np.eye(2)


def _beam_radius(q: NDArray[np.complex128], wl0_mm: float) -> tuple[float, float]:
    """Pilot 1/e² radius per grid axis from ``Im(Q⁻¹) = −λ0/(π·w²)``."""
    im = np.linalg.inv(q).imag
    return math.sqrt(wl0_mm / (math.pi * -im[0, 0])), math.sqrt(wl0_mm / (math.pi * -im[1, 1]))


def _rms_radius(u: NDArray, dx: float, dy: float) -> float:
    """Largest per-axis second-moment radius 2σ (= w for a Gaussian)."""
    x, y = _coords(u.shape, dx, dy)
    i = np.abs(u.astype(np.complex128)) ** 2
    p = float(i.sum())
    if p <= 0.0:
        return 0.0
    ix, iy = i.sum(axis=0), i.sum(axis=1)
    xc, yc = float((ix * x[0]).sum() / p), float((iy * y[:, 0]).sum() / p)
    sx = float((ix * (x[0] - xc) ** 2).sum() / p)
    sy = float((iy * (y[:, 0] - yc) ** 2).sum() / p)
    return 2.0 * math.sqrt(max(sx, sy))


def _tail_half_width_px(marginal: NDArray[np.float64], rel: float) -> int:
    """Smallest k such that the marginal power outside pixels ``c − k .. c + k`` is ≤ rel·total."""
    n = marginal.size
    c = n // 2
    cs = np.concatenate(([0.0], np.cumsum(marginal, dtype=np.float64)))  # float32 sums lose a 1e-8 tail
    total = cs[-1]
    k = np.arange(max(c, n - 1 - c) + 1)
    outside = cs[np.clip(c - k, 0, n)] + (total - cs[np.clip(c + k + 1, 0, n)])
    return int(np.argmax(outside <= rel * total))


def _power_spectrum(u: NDArray, workers: int | None = None) -> NDArray[np.float64]:
    """Centred ``|FFT|²`` in float64 from a complex128 FFT (c64 round-off would set the band floor)."""
    a = wfft.to_wrapped(np.asarray(u), np.shape(u), dtype=np.complex128)  # = ifftshift(u.astype(complex128))
    return np.abs(wfft.from_wrapped(sfft.fft2(a, overwrite_x=True, workers=wfft.workers(workers)), a.shape)) ** 2


def _marginal_band_px(marginal: NDArray[np.float64], rel: float) -> int:
    """Noise-aware half-band of one spectral marginal: when the median of the outer ``n//8`` bins on
    each side is ≤ ``NOISE_FLOOR_REL``·max (a round-off floor, not signal), twice it is subtracted
    before :func:`_tail_half_width_px`; a field that fills the band keeps its marginal. At least 1 px."""
    m = np.asarray(marginal, np.float64)
    edge = m.size // 8
    if edge > 0:
        floor = float(np.median(np.concatenate((m[:edge], m[-edge:]))))
        if floor <= NOISE_FLOOR_REL * float(m.max()):
            m = np.clip(m - 2.0 * floor, 0.0, None)
    return max(_tail_half_width_px(m, rel), 1)


def band_half_width_px(u: NDArray, axis: int, rel: float, workers: int | None = None) -> int:
    """Spectral half-band (pixels from the centred DC bin) of ``u`` along array ``axis`` (1 = x, 0 = y)
    holding all but ``rel`` of the power above the round-off floor (:func:`_marginal_band_px`)."""
    return _marginal_band_px(_power_spectrum(u, workers).sum(axis=1 - axis), rel)


def fresnel2_grids(
    field: Field,
    pilot: PilotState,
    d1: float,
    d2: float,
    waist_mm: tuple[float | None, float | None] = (None, None),
    workers: int | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Default ``((dx_w, dy_w), (dx_2, dy_2))`` of :class:`TwoStepFresnel` for the steps
    ``d1 = s_m − s1`` and ``d2 = s2 − s_m`` (module docstring, "Default grids").

    ``field`` is the segment input (``plane`` or ``sphere_quad``) and ``pilot`` its pilot at ``s1``.
    A non-``None`` ``waist_mm`` axis is taken as given (an override) and still caps that output axis.
    """
    n, wl0_mm = pilot.n, pilot.wl0_mm
    wl_m = wl0_mm / n
    q1 = _q_at(pilot, field.s_mm)
    w1 = _beam_radius(q1, wl0_mm)
    wm = _beam_radius(q1 + (d1 / n) * np.eye(2), wl0_mm)
    w2 = _beam_radius(q1 + ((d1 + d2) / n) * np.eye(2), wl0_mm)
    pitch = (field.dx, field.dy)
    ny, nx = field.u.shape
    sizes = (nx, ny)

    if d1 == 0.0:
        waist = pitch
    else:
        band: list[float] = [0.0, 0.0]
        if None in waist_mm:
            c1 = np.linalg.inv(field.ref_Q).real if field.representation == "sphere_quad" else np.zeros((2, 2))
            g = np.asarray(field.u, np.complex128) * _pre_chirp(field.u.shape, field.dx, field.dy, c1, d1, n, wl0_mm)
            spec = _power_spectrum(g, workers)  # step-1 pre-chirped input
            for i, axis in enumerate((1, 0)):  # x, y
                band_px = _marginal_band_px(spec.sum(axis=1 - axis), WAIST_TAIL_REL) + 1  # + the last bin's edge
                band[i] = band_px / (sizes[i] * pitch[i])  # cycles/mm
        waist = tuple(
            given
            if given is not None
            else min(
                max(pitch[i] * wm[i] / w1[i], 2.0 * wl_m * abs(d1) * band[i] / sizes[i]),
                wl_m * abs(d1) / (sizes[i] * pitch[i]),
            )
            for i, given in enumerate(waist_mm)
        )
    if d2 == 0.0:
        return (waist[0], waist[1]), (waist[0], waist[1])
    out = tuple(min(pitch[i] * w2[i] / w1[i], wl_m * abs(d2) / (sizes[i] * waist[i])) for i in range(2))
    return (waist[0], waist[1]), (out[0], out[1])


def _nyquist_ratio(
    shape_a: tuple[int, int],
    dxa: float,
    dya: float,
    c_eff: NDArray,
    k0: float,
    alpha: tuple[float, float],
    shape_b: tuple[int, int],
) -> float:
    """Worst of: pre-chirp gradient at the window edge over ``NYQUIST_GRADIENT_LIMIT`` (with the pilot
    curvature as the field's own), and the output window over the DFT period (``m·|alpha| ≤ 1``)."""
    xe, ye = (shape_a[1] // 2) * dxa, (shape_a[0] // 2) * dya
    off = 0.5 * abs(c_eff[0, 1] + c_eff[1, 0])
    gx = k0 * (abs(c_eff[0, 0]) * xe + off * ye) * dxa
    gy = k0 * (abs(c_eff[1, 1]) * ye + off * xe) * dya
    return max(
        max(gx, gy) / NYQUIST_GRADIENT_LIMIT,
        shape_b[1] * abs(alpha[0]),
        shape_b[0] * abs(alpha[1]),
    )


@dataclass(frozen=True)
class TwoStepFresnel:
    """``Propagator`` for one ``out→out`` segment: sphere → pilot waist → sphere.

    ``dx_out_mm``/``dy_out_mm`` (output grid) and ``dx_waist_mm``/``dy_waist_mm`` (waist grid)
    default to :func:`fresnel2_grids` (the pilot-scaled pitch, widened to the field's band and capped
    at each step's DFT period). The grid shape is kept.
    A step shorter than ``STEP_SKIP_MM`` (an end plane at the waist) is skipped and keeps its grid.
    ``workers=None`` defers to the caller's ``scipy.fft.set_workers`` context (F-asm-8).
    """

    dx_out_mm: float | None = None
    dy_out_mm: float | None = None
    dx_waist_mm: float | None = None
    dy_waist_mm: float | None = None
    workers: int | None = None

    def __post_init__(self) -> None:
        for name in ("dx_out_mm", "dy_out_mm", "dx_waist_mm", "dy_waist_mm"):
            v = getattr(self, name)
            if v is not None and not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"{name} must be finite and > 0, got {v!r}")

    def _step(
        self,
        u: NDArray,
        dxa: float,
        dya: float,
        ca: NDArray,
        d: float,
        dxb: float,
        dyb: float,
        cb: NDArray,
        n: float,
        wl0_mm: float,
    ) -> NDArray[np.complex128]:
        """One Fresnel step: residual ``u`` against ``ca`` on grid a → residual against ``cb`` on grid b, in complex64
        (W6 perf-fft, lead decision: builds and replays alike, so a replay equals its build's at(s); the chirp phases
        are float64 and the band estimate in :func:`fresnel2_grids` stays complex128)."""
        dt = STEP_DTYPE
        g = np.multiply(u, _pre_chirp(u.shape, dxa, dya, ca, d, n, wl0_mm, dt), dtype=dt)
        g = scaled_dft(g, dxa * dxb * n / (wl0_mm * d), u.shape[1], axis=1, workers=self.workers, dtype=dt)
        g = scaled_dft(g, dya * dyb * n / (wl0_mm * d), u.shape[0], axis=0, workers=self.workers, dtype=dt)
        return dt((1j * n / (wl0_mm * d)) * dxa * dya) * g * _post_chirp(u.shape, dxb, dyb, cb, d, n, wl0_mm, dt)

    def __call__(self, field: Field, pilot: PilotState, ds: float, medium: Medium) -> PropResult:
        if field.representation not in ("plane", "sphere_quad"):
            raise ValueError(f"fresnel2 needs a 'plane' or 'sphere_quad' field, got {field.representation!r}")
        check_inputs(field, pilot, ds, medium)
        if ds == 0.0:
            return make_result(dataclasses.replace(field), dataclasses.replace(pilot), pilot, ds, {"energy_ratio": 1.0})

        n, wl0_mm = medium.n, field.wl0_mm
        k0 = 2.0 * math.pi / wl0_mm
        s1, s2 = field.s_mm, field.s_mm + ds
        s_m = waist_plane_s_mm(pilot)
        if abs(s_m - s1) < STEP_SKIP_MM:
            s_m = s1
        elif abs(s2 - s_m) < STEP_SKIP_MM:
            s_m = s2
        d1, d2 = s_m - s1, s2 - s_m
        q1, qm, q2 = _q_at(pilot, s1), _q_at(pilot, s_m), _q_at(pilot, s2)

        u = np.asarray(field.u)
        zero = np.zeros((2, 2))
        c1 = np.linalg.inv(field.ref_Q).real if field.representation == "sphere_quad" else zero
        c2 = np.linalg.inv(q2).real
        nyq, eps_f, theta = 0.0, 0.0, 0.0
        (dxw, dyw), (dx2, dy2) = fresnel2_grids(
            field, pilot, d1, d2, (self.dx_waist_mm, self.dy_waist_mm), workers=self.workers
        )
        dx2, dy2 = self.dx_out_mm or dx2, self.dy_out_mm or dy2
        wcancel.poll()  # before each of the two steps (I6 R2; reads the token only)

        if d1 == 0.0:
            x, y = _coords(u.shape, field.dx, field.dy)
            u_w = u.astype(np.complex128) * np.exp(-0.5j * k0 * _quad(c1, x, y))
        else:
            u_w = self._step(u, field.dx, field.dy, c1, d1, dxw, dyw, zero, n, wl0_mm)
            alpha = (field.dx * dxw * n / (wl0_mm * d1), field.dy * dyw * n / (wl0_mm * d1))
            c_eff = np.linalg.inv(q1).real + (n / d1) * np.eye(2)
            nyq = max(nyq, _nyquist_ratio(u.shape, field.dx, field.dy, c_eff, k0, alpha, u.shape))
            th = math.atan(2.0 * _rms_radius(u, field.dx, field.dy) / abs(d1))
            theta, eps_f = max(theta, th), max(eps_f, fresnel_eps_rad(n, field.wl0_um, d1, th))

        wcancel.poll()
        if d2 == 0.0:
            x, y = _coords(u.shape, dxw, dyw)
            u2 = u_w * np.exp(0.5j * k0 * _quad(c2, x, y))
            dx2, dy2 = dxw, dyw
        else:
            u2 = self._step(u_w, dxw, dyw, zero, d2, dx2, dy2, c2, n, wl0_mm)
            alpha = (dxw * dx2 * n / (wl0_mm * d2), dyw * dy2 * n / (wl0_mm * d2))
            c_eff = np.linalg.inv(qm).real + (n / d2) * np.eye(2)
            nyq = max(nyq, _nyquist_ratio(u.shape, dxw, dyw, c_eff, k0, alpha, u.shape))
            th = math.atan(2.0 * _rms_radius(u2, dx2, dy2) / abs(d2))
            theta, eps_f = max(theta, th), max(eps_f, fresnel_eps_rad(n, field.wl0_um, d2, th))

        u64 = u.astype(np.complex128)
        p_in = float(np.vdot(u64, u64).real) * field.dx * field.dy
        u2_128 = np.asarray(u2, np.complex128)
        p_out = float(np.vdot(u2_128, u2_128).real) * dx2 * dy2
        energy_ratio = p_out / p_in if p_in > 0.0 else 1.0

        warnings: list[WaveWarning] = []
        if nyq > 1.0:
            warnings.append(("nyquist", f"Fresnel 2단계 샘플링 부족: Nyquist 비 {nyq:.3g} > 1"))
        if eps_f > FRESNEL_VALIDITY_MAX_RAD:
            warnings.append(
                ("fresnel_invalid", f"Fresnel 근사 부적합: ε_F = {eps_f:.3g} rad > {FRESNEL_VALIDITY_MAX_RAD} rad")
            )

        waist = Field(
            u=u_w.astype(FIELD_DTYPE),
            dx=dxw,
            dy=dyw,
            wl0_um=field.wl0_um,
            n=n,
            s_mm=s_m,
            representation="plane",
            ref_Q=None,
            ref_R=None,
            frame=field.frame.translated_along_z(d1),
        )
        out = Field(
            u=u2.astype(FIELD_DTYPE),
            dx=dx2,
            dy=dy2,
            wl0_um=field.wl0_um,
            n=n,
            s_mm=s2,
            representation="sphere_quad",
            ref_Q=q2,
            ref_R=None,
            frame=field.frame.translated_along_z(ds),
        )
        new_pilot = PilotState(q2, s2, n, pilot.wl0_um, pilot.frame.translated_along_z(ds))
        diagnostics = {
            "energy_ratio": energy_ratio,
            "nyquist_ratio": nyq,
            "theta_max_rad": theta,
            "eps_F_rad": eps_f,
            "route": float(get_args(OutRoute).index("fresnel")),
        }
        return make_result(out, new_pilot, pilot, ds, diagnostics, warnings, extras={"waist": waist})


fresnel2 = TwoStepFresnel()
"""Default two-step Fresnel propagator (pilot-scaled waist and output grids, ambient FFT workers)."""
