"""Two-step (scaled) Fresnel propagator, plan §2.3(b) ``out→out`` case (A4).

sphere → waist → sphere: the segment ``s1 → s2`` is split at the pilot waist plane
``s_m = pilot.waist_plane_s_mm`` (the canonical cached plane; for an astigmatic pilot the
zR⁻²-weighted mean of the principal waists), which may lie outside the segment (virtual waist,
e.g. when the beam does not pass a focus). Each step is one Fresnel
transform evaluated as a scaled DFT (Bluestein chirp-z), so the waist and output grids are
free: by default ``dx`` follows the pilot beam radius (same pixels per beam radius as the
input); ``dx_out_mm`` / ``dx_waist_mm`` override it.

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
from optray.wave import fft as wfft
from optray.wave.pilot import fresnel_eps_rad, waist_plane_s_mm
from optray.wave.propagators._common import check_inputs, make_result

STEP_SKIP_MM = 1e-6  # a step shorter than this is the identity (plane already at the waist)


def scaled_dft(f: NDArray, alpha: float, m: int, axis: int, workers: int | None = None) -> NDArray[np.complex128]:
    """``X[q] = Σ_p f[p]·exp(+2πi·alpha·p·q)`` along ``axis`` with centred indices
    ``p = j − N//2``, ``q = i − m//2`` (Bluestein: ``pq = (p² + q² − (q − p)²)/2``). The chirps and the
    transformed kernel are cached in ``wave.fft.kernel_cache`` keyed (n, m, alpha); workers are capped by
    ``wave.fft.workers``."""
    f = np.moveaxis(np.asarray(f, np.complex128), axis, -1)
    n = f.shape[-1]
    size = sfft.next_fast_len(n + m - 1)
    w = wfft.workers(workers)
    chirp_p, kernel, chirp_q = wfft.kernel_cache.get(
        ("bluestein", n, m, float(alpha)), lambda: _bluestein(n, m, alpha, size, w)
    )
    a = sfft.fft(f * chirp_p, size, axis=-1, workers=w)
    a *= kernel
    c = sfft.ifft(a, axis=-1, overwrite_x=True, workers=w)[..., n - 1 : n - 1 + m]
    return np.moveaxis(c * chirp_q, -1, axis)


def _bluestein(n: int, m: int, alpha: float, size: int, workers: int):
    """(chirp over p, FFT of the conjugate chirp over q − p, chirp over q) of ``scaled_dft``."""
    p = np.arange(n) - n // 2
    q = np.arange(m) - m // 2
    t = np.arange(-(m // 2) - (n - 1 - n // 2), m - m // 2 + n // 2)  # all q − p, length n + m − 1

    def chirp(x: NDArray) -> NDArray[np.complex128]:  # exp(iπ·alpha·x²), reduced mod 1 turn
        return np.exp(2j * math.pi * np.mod(0.5 * alpha * x.astype(np.float64) ** 2, 1.0))

    return chirp(p), sfft.fft(np.conj(chirp(t)), size, workers=workers), chirp(q)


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
    default to the input pitch scaled by the pilot beam radius ratio. The grid shape is kept.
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
        """One Fresnel step: residual ``u`` against ``ca`` on grid a → residual against ``cb`` on grid b."""
        k0 = 2.0 * math.pi / wl0_mm

        def pre_chirp():
            x, y = _coords(u.shape, dxa, dya)
            return np.exp(-0.5j * k0 * (_quad(ca, x, y) + (n / d) * (x * x + y * y)))

        def post_chirp():
            x, y = _coords(u.shape, dxb, dyb)
            return np.exp(1j * (-0.5 * k0 * ((n / d) * (x * x + y * y) - _quad(cb, x, y))))

        # Both chirps are kernels of (grid, d, n, λ0, reference): cached in ``wave.fft.kernel_cache``.
        pre = wfft.kernel_cache.get(
            wfft.kernel_key("fresnel2_pre", u.shape, dxa, dya, wl0_mm, d, n, *np.ravel(ca).tolist()), pre_chirp
        )
        post = wfft.kernel_cache.get(
            wfft.kernel_key("fresnel2_post", u.shape, dxb, dyb, wl0_mm, d, n, *np.ravel(cb).tolist()), post_chirp
        )
        g = u.astype(np.complex128) * pre
        g = scaled_dft(g, dxa * dxb * n / (wl0_mm * d), u.shape[1], axis=1, workers=self.workers)
        g = scaled_dft(g, dya * dyb * n / (wl0_mm * d), u.shape[0], axis=0, workers=self.workers)
        return (1j * n / (wl0_mm * d)) * dxa * dya * g * post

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
        w1, wm, w2 = (_beam_radius(q, wl0_mm) for q in (q1, qm, q2))

        u = np.asarray(field.u)
        zero = np.zeros((2, 2))
        c1 = np.linalg.inv(field.ref_Q).real if field.representation == "sphere_quad" else zero
        c2 = np.linalg.inv(q2).real
        nyq, eps_f, theta = 0.0, 0.0, 0.0

        if d1 == 0.0:
            x, y = _coords(u.shape, field.dx, field.dy)
            u_w = u.astype(np.complex128) * np.exp(-0.5j * k0 * _quad(c1, x, y))
            dxw, dyw = field.dx, field.dy
        else:
            dxw = self.dx_waist_mm or field.dx * wm[0] / w1[0]
            dyw = self.dy_waist_mm or field.dy * wm[1] / w1[1]
            u_w = self._step(u, field.dx, field.dy, c1, d1, dxw, dyw, zero, n, wl0_mm)
            alpha = (field.dx * dxw * n / (wl0_mm * d1), field.dy * dyw * n / (wl0_mm * d1))
            c_eff = np.linalg.inv(q1).real + (n / d1) * np.eye(2)
            nyq = max(nyq, _nyquist_ratio(u.shape, field.dx, field.dy, c_eff, k0, alpha, u.shape))
            th = math.atan(2.0 * _rms_radius(u, field.dx, field.dy) / abs(d1))
            theta, eps_f = max(theta, th), max(eps_f, fresnel_eps_rad(n, field.wl0_um, d1, th))

        if d2 == 0.0:
            x, y = _coords(u.shape, dxw, dyw)
            u2 = u_w * np.exp(0.5j * k0 * _quad(c2, x, y))
            dx2, dy2 = dxw, dyw
        else:
            dx2 = self.dx_out_mm or field.dx * w2[0] / w1[0]
            dy2 = self.dy_out_mm or field.dy * w2[1] / w1[1]
            u2 = self._step(u_w, dxw, dyw, zero, d2, dx2, dy2, c2, n, wl0_mm)
            alpha = (dxw * dx2 * n / (wl0_mm * d2), dyw * dy2 * n / (wl0_mm * d2))
            c_eff = np.linalg.inv(qm).real + (n / d2) * np.eye(2)
            nyq = max(nyq, _nyquist_ratio(u.shape, dxw, dyw, c_eff, k0, alpha, u.shape))
            th = math.atan(2.0 * _rms_radius(u2, dx2, dy2) / abs(d2))
            theta, eps_f = max(theta, th), max(eps_f, fresnel_eps_rad(n, field.wl0_um, d2, th))

        u64 = u.astype(np.complex128)
        p_in = float(np.vdot(u64, u64).real) * field.dx * field.dy
        p_out = float(np.vdot(u2, u2).real) * dx2 * dy2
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
