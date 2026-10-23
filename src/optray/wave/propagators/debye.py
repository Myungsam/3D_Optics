"""Scalar Debye focusing step, plan §2.3(b) "상공간 Debye 단계" (R1, RC-1), M4.

Used near the focus of a converging ``out`` segment, where the exact-sphere residual
k·a⁴/(8z³) rules out a single Fresnel step. The trigger (``DEBYE_THRESHOLD_RAD``) is the
pipeline's decision (``pilot.segment_route``); the criterion is :func:`optray.wave.pilot.debye_criterion_rad`.

Steps (input ``sphere_exact`` field on a plane, reference sphere of signed radius R):

1. The exact reference sphere is removed (D18 rev2,
   ``φ_ref = −k0·n·sgn(R)·(√(r² + R²) − |R|)``); a ``plane`` field is converted with
   :func:`subtract_reference_sphere`, a ``sphere_exact`` field already holds the residual.
2. The residual is resampled onto a regular direction-cosine grid (α, β) with
   ``scipy.interpolate.RegularGridInterpolator`` (regular → regular, no Delaunay).
   A plane point (x, y) maps to the direction of the reference ray through the sphere centre:
   ``(α, β) = sgn(R)·(x, y)/ρ`` with ``ρ = √(x² + y² + R²)``, i.e. α is the propagation
   direction cosine (negative for x > 0 on a converging wave).
3. Strength factor: the energy Jacobian between the plane grid and the (α, β) grid,
   ``g = √|∂(x, y)/∂(α, β)| = |R|/γ²`` (γ = √(1 − α² − β²)), not the aplanatic γ^(−1/2).
   Then ``∬|P|² dα dβ = ∬|u|² dx dy``. ``P = u·g`` is stored as a ``pupil_dc`` Field (D9).
4. Focal-region envelope at ``Δz = ds + R`` from the centre of curvature (output plane
   ``s_mm + ds``)::

       u_out(x, y) = (−i·sgn(R)/λ_m) · exp(i·k·(x² + y²)/(2R))
                     · ∬ P(α, β) · exp(−i·k·(γ − 1)·Δz) · exp(−i·k·(α·x + β·y)) dα dβ

   with k = k0·n. The prefactor follows from stationary phase against the incoming
   (R < 0) or outgoing (R > 0) spherical wave, and the chief-ray carrier ``exp(−i·k·ds)`` is
   removed (F-asm-2), so the focus shows the +π/2 Gouy step of the D18 convention. The
   lateral factor restores the (x² + y²)/(2R) path term the plain Debye integral drops, so
   ``u_out`` is a valid ``plane`` envelope (it matches BL-ASM off axis; intensity is
   unchanged). The integral is one centred forward FFT; ``dx_out = λ_m/(pad·N·dα)``.

Scalar model: polarisation is ignored (``na_gt_0p5`` warning above NA 0.5).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import NamedTuple, get_args

import numpy as np
import scipy.fft as sfft
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator

from optray.contracts.wave_types import (
    FIELD_DTYPE,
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
from optray.wave.pilot import debye_criterion_rad
from optray.wave.propagators._common import check_inputs, make_result

AIRY_R1_COEF = 3.8317059702075125 / (2.0 * math.pi)  # r1 = AIRY_R1_COEF·λ_m/sin u′
PX_PER_R1_DEFAULT = 8.5  # AC-9(1) asks for ≥ 8 px per r1; margin for the sampled-support NA and rim-weighted pupils
SUPPORT_REL_AMPLITUDE = 1e-4  # |u| above this fraction of max|u| counts as pupil support
REF_R_ISOTROPY_TOL = 1e-9  # relative |Rx − Ry| accepted as one sphere
NA_SCALAR_LIMIT = 0.5
ROUTE_DEBYE = float(get_args(OutRoute).index("debye"))


def reference_sphere_phase(
    x: NDArray[np.float64], y: NDArray[np.float64], R: float, k0_per_mm: float, n: float
) -> NDArray[np.float64]:
    """D18 rev2 exact sphere ``φ_ref = −k0·n·sgn(R)·(√(r² + R²) − |R|)``, zero on axis.

    Written as ``r²/(√(r² + R²) + |R|)`` to avoid cancellation. R < 0 converges.
    """
    r2 = np.asarray(x, np.float64) ** 2 + np.asarray(y, np.float64) ** 2
    sag = r2 / (np.sqrt(r2 + R * R) + abs(R))
    return -k0_per_mm * n * math.copysign(1.0, R) * sag


def _plane_coords(field: Field) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ny, nx = field.u.shape
    return (np.arange(ny) - ny // 2) * field.dy, (np.arange(nx) - nx // 2) * field.dx


def _sphere_radius(field: Field) -> float:
    if field.ref_R is None:
        raise ValueError(f"{field.representation} field has no ref_R")
    rx, ry = (float(v) for v in field.ref_R)
    if not (math.isfinite(rx) and rx != 0.0):
        raise ValueError(f"Debye needs a finite non-zero reference radius, got {field.ref_R}")
    if abs(rx - ry) > REF_R_ISOTROPY_TOL * max(abs(rx), abs(ry)):
        raise ValueError(f"Debye needs one reference sphere (Rx == Ry), got {field.ref_R}")
    return rx


def subtract_reference_sphere(field: Field, R: float) -> Field:
    """``plane`` envelope → ``sphere_exact`` residual ``u·exp(−i·φ_ref)`` about signed radius R."""
    if field.representation != "plane":
        raise ValueError(f"expected a 'plane' field, got {field.representation!r}")
    yc, xc = _plane_coords(field)
    phi = reference_sphere_phase(xc[None, :], yc[:, None], R, field.k0_per_mm, field.n)
    u = (field.u.astype(np.complex128) * np.exp(-1j * phi)).astype(FIELD_DTYPE)
    return dataclasses.replace(field, u=u, representation="sphere_exact", ref_R=(R, R))


def energy_jacobian(alpha: NDArray[np.float64], beta: NDArray[np.float64], R: float) -> NDArray[np.float64]:
    """``|∂(x, y)/∂(α, β)| = R²/γ⁴`` for ``(x, y) = sgn(R)·|R|·(α, β)/γ``; 0 where γ² ≤ 0."""
    g2 = 1.0 - np.asarray(alpha, np.float64) ** 2 - np.asarray(beta, np.float64) ** 2
    out = np.zeros_like(g2)
    ok = g2 > 0.0
    out[ok] = R * R / g2[ok] ** 2
    return out


def _support_radius(u: NDArray[np.complex64], yc: NDArray[np.float64], xc: NDArray[np.float64]) -> float:
    """Largest radius (grid units of ``xc``/``yc``) where |u| exceeds the support threshold."""
    amp = np.abs(u)
    peak = float(amp.max()) if amp.size else 0.0
    if peak <= 0.0:
        return float(math.hypot(xc[-1], yc[-1]))
    iy, ix = np.nonzero(amp > SUPPORT_REL_AMPLITUDE * peak)
    return float(np.sqrt(xc[ix] ** 2 + yc[iy] ** 2).max())


def pupil_na(field: Field) -> float:
    """Largest direction cosine sin θ carried by a ``sphere_exact`` or ``pupil_dc`` field."""
    yc, xc = _plane_coords(field)
    r = _support_radius(field.u, yc, xc)
    if field.representation == "pupil_dc":
        return min(r, 1.0)
    R = _sphere_radius(field)
    return r / math.hypot(r, R)


def to_pupil_dc(field: Field, d_alpha: float, d_beta: float, *, method: str = "linear") -> Field:
    """Resample a ``sphere_exact`` residual onto the (α, β) grid of the same shape, times
    the energy-Jacobian strength factor ``|R|/γ²`` (D9 ``pupil_dc``)."""
    if field.representation != "sphere_exact":
        raise ValueError(f"expected a 'sphere_exact' field, got {field.representation!r}")
    R = _sphere_radius(field)
    if method != "linear":
        geometry = _pupil_geometry(field, d_alpha, d_beta, R)
        yc, xc = _plane_coords(field)
        interp = RegularGridInterpolator(
            (yc, xc), np.asarray(field.u), method=method, bounds_error=False, fill_value=0.0
        )
        p = interp(geometry.pts) * geometry.sqrt_jacobian
        p[geometry.outside] = 0.0
    else:
        p = _linear_pupil(field, d_alpha, d_beta, R)
    return dataclasses.replace(field, u=p.astype(FIELD_DTYPE), dx=d_alpha, dy=d_beta, representation="pupil_dc")


class _PupilGeometry(NamedTuple):
    pts: NDArray[np.float64]  # (ny, nx, 2) plane points (y, x) of the (α, β) samples
    sqrt_jacobian: NDArray[np.float64]  # √|∂(x, y)/∂(α, β)| = |R|/γ², 0 where γ² ≤ 0
    outside: NDArray[np.bool_]  # γ² ≤ 0


def _pupil_geometry(field: Field, d_alpha: float, d_beta: float, R: float) -> _PupilGeometry:
    ny, nx = field.u.shape
    beta = (np.arange(ny) - ny // 2) * d_beta
    alpha = (np.arange(nx) - nx // 2) * d_alpha
    a2, b2 = np.meshgrid(alpha, beta)
    g2 = 1.0 - a2**2 - b2**2
    inside = g2 > 0.0
    gamma = np.sqrt(np.where(inside, g2, 1.0))
    scale = math.copysign(abs(R), R) / gamma  # x = sgn(R)·|R|·α/γ
    pts = np.stack((b2 * scale, a2 * scale), axis=-1)
    return _PupilGeometry(pts, np.sqrt(energy_jacobian(a2, b2, R)), ~inside)


def _linear_pupil(field: Field, d_alpha: float, d_beta: float, R: float) -> NDArray[np.complex128]:
    """``RegularGridInterpolator(method="linear", fill_value=0)`` at the pupil points, times √J, bit for bit.

    The cell indices, the four corner weights and the masks depend on the grids and R only, so they are built
    once (with the interpolator's own index search) and cached in ``wave.fft.kernel_cache``; a call gathers the
    four corners and sums them in the interpolator's order: ``0 + Σ_c u[c]·(w_y·w_x)`` in complex128. Only the
    samples inside the plane window with γ² > 0 are evaluated; the others are 0 in the interpolator path too. The
    build searches, weighs and takes √J of those samples only (every step is per sample, so the bits are those of
    the whole-grid build; W6 drain #3: 45-089 preview map 9.3 → ~4 ms).
    """
    ny, nx = field.u.shape

    def build():  # _pupil_geometry's points, then the index search and weights on the kept samples only
        beta = (np.arange(ny) - ny // 2) * d_beta
        alpha = (np.arange(nx) - nx // 2) * d_alpha
        a2, b2 = np.meshgrid(alpha, beta)
        g2 = 1.0 - a2**2 - b2**2
        inside = g2 > 0.0
        scale = math.copysign(abs(R), R) / np.sqrt(np.where(inside, g2, 1.0))
        pts = np.stack(((b2 * scale).ravel(), (a2 * scale).ravel()))  # (y, x) rows, as _prepare_xi(...).T
        yc, xc = _plane_coords(field)
        rgi = RegularGridInterpolator((yc, xc), np.zeros((ny, nx)), bounds_error=False, fill_value=0.0)
        keep = np.flatnonzero(~rgi._find_out_of_bounds(pts) & inside.ravel())
        (iy, ix), (ty, tx) = rgi._find_indices(pts[:, keep])  # per sample: the same as a search over all
        corners = np.empty((4, keep.size), iy.dtype)
        weights = np.empty((4, keep.size))
        wys, wxs = (1 - ty, ty), (1 - tx, tx)
        for c, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):  # scipy's hypercube order
            np.add((iy + dy) * nx, ix + dx, out=corners[c])
            np.multiply(wys[dy], wxs[dx], out=weights[c])  # = scipy's 1.0·w_y·w_x (×1.0 is exact)
        sqrt_jacobian = np.sqrt(energy_jacobian(a2.ravel()[keep], b2.ravel()[keep], R))
        return keep, corners, weights, sqrt_jacobian

    key = ("debye_pupil_map", (ny, nx), float(field.dx), float(field.dy), float(d_alpha), float(d_beta), float(R))
    keep, corners, weights, sqrt_jacobian = wfft.kernel_cache.get(key, build)
    u = np.asarray(field.u).ravel()
    value = np.array([0.0])
    for c, w in zip(corners, weights, strict=True):
        value = value + u[c] * w
    p = np.zeros(ny * nx, np.complex128)
    p[keep] = value * sqrt_jacobian
    return p.reshape(ny, nx)


def _defocus_factor(pupil: Field, dz_mm: float) -> NDArray[np.complex128]:
    """``exp(−i·k·(γ − 1)·Δz)`` on the pupil grid, cached in ``wave.fft.kernel_cache``."""

    def build():
        k = 2.0 * math.pi * pupil.n / pupil.wl0_mm
        beta, alpha = _plane_coords(pupil)
        rho2 = alpha[None, :] ** 2 + beta[:, None] ** 2
        gamma = np.sqrt(np.clip(1.0 - rho2, 0.0, None))
        return np.exp(1j * k * dz_mm * rho2 / (1.0 + gamma))

    key = wfft.kernel_key("debye_defocus", pupil.u.shape, pupil.dx, pupil.dy, pupil.wl0_mm, dz_mm, pupil.n)
    return wfft.kernel_cache.get(key, build)


def _defocused(pupil: Field, dz_mm: float) -> NDArray[np.complex128]:
    """``P·exp(−i·k·(γ − 1)·Δz)`` with ``γ − 1 = −(α² + β²)/(1 + γ)`` (cancellation-free)."""
    return pupil.u * _defocus_factor(pupil, dz_mm)


def focal_field(
    pupil: Field, dz_mm: float, *, pad: int = 2, workers: int | None = None
) -> tuple[NDArray[np.complex64], float, float]:
    """Envelope at ``Δz = dz_mm`` from the centre of curvature of a ``pupil_dc`` field.

    Returns ``(u, dx_out, dy_out)`` on a grid of the pupil's shape, axis at (ny//2, nx//2).
    """
    return _focal_field(pupil, dz_mm, pad, workers, None)


def _focal_field(
    pupil: Field, dz_mm: float, pad: int, workers: int | None, defocused: NDArray[np.complex128] | None
) -> tuple[NDArray[np.complex64], float, float]:
    """``focal_field`` that takes ``_defocused(pupil, dz_mm)`` when the caller already has it."""
    if pupil.representation != "pupil_dc":
        raise ValueError(f"expected a 'pupil_dc' field, got {pupil.representation!r}")
    if pad < 1:
        raise ValueError(f"pad must be >= 1, got {pad}")
    R = _sphere_radius(pupil)
    ny, nx = pupil.u.shape
    nyp, nxp = pad * ny, pad * nx
    wl_m = pupil.wl0_mm / pupil.n
    k = 2.0 * math.pi / wl_m
    if defocused is None:
        defocused = _defocused(pupil, dz_mm)
    buf = wfft.to_wrapped(defocused, (nyp, nxp))  # = ifftshift of the centred zero padding
    spec = wfft.from_wrapped(sfft.fft2(buf, overwrite_x=True, workers=wfft.workers(workers)), (ny, nx))
    dxo, dyo = wl_m / (nxp * pupil.dx), wl_m / (nyp * pupil.dy)

    def build_lateral():  # prefactor times the lateral phase, cached as one array
        yo, xo = (np.arange(ny) - ny // 2) * dyo, (np.arange(nx) - nx // 2) * dxo
        lateral = np.exp(1j * k * (xo[None, :] ** 2 + yo[:, None] ** 2) / (2.0 * R))
        return -1j * math.copysign(1.0, R) * pupil.dx * pupil.dy / wl_m * lateral

    key = wfft.kernel_key(
        "debye_lateral", (ny, nx), dxo, dyo, pupil.wl0_mm, R, pupil.n, float(pupil.dx), float(pupil.dy)
    )
    u = (wfft.kernel_cache.get(key, build_lateral) * spec).astype(FIELD_DTYPE)
    return u, dxo, dyo


def _nyquist_ratio(p: NDArray[np.complex128]) -> float:
    """max |Δ arg P| per sample over the support, divided by ``NYQUIST_GRADIENT_LIMIT``."""
    amp = np.abs(p)
    peak = float(amp.max()) if amp.size else 0.0
    if peak <= 0.0:
        return 0.0
    live = amp > SUPPORT_REL_AMPLITUDE * peak
    worst = 0.0
    for axis in (0, 1):
        a, b = np.swapaxes(p, 0, axis), np.swapaxes(live, 0, axis)
        both = b[1:] & b[:-1]
        if both.any():
            worst = max(worst, float(np.abs(np.angle(a[1:][both] * np.conj(a[:-1][both]))).max()))
    return worst / NYQUIST_GRADIENT_LIMIT


@dataclass(frozen=True)
class DebyeFocus:
    """``Propagator`` for the Debye step: ``sphere_exact`` or ``pupil_dc`` in, ``plane`` out.

    - ``dx_out_mm`` fixes the focal grid (both axes); ``None`` picks ``r1/px_per_r1`` from the
      pupil NA (``r1 = AIRY_R1_COEF·λ_m/NA``). A ``pupil_dc`` input keeps its own grid.
    - ``pad`` is the FFT zero padding of the pupil; ``method`` the interpolator order.
    - ``extras["pupil"]`` holds P(α, β) for the field cache (one FFT per later z query).
    """

    pad: int = 2
    px_per_r1: float = PX_PER_R1_DEFAULT
    dx_out_mm: float | None = None
    method: str = "linear"
    workers: int | None = None

    def pupil(self, field: Field) -> Field:
        """``sphere_exact`` → ``pupil_dc`` on the grid this instance would focus onto."""
        ny, nx = field.u.shape
        wl_m = field.wl0_mm / field.n
        na = pupil_na(field)
        if self.dx_out_mm is not None:
            dxo = float(self.dx_out_mm)
        else:
            if na <= 0.0:
                raise ValueError("field has no pupil support")
            dxo = AIRY_R1_COEF * wl_m / (na * self.px_per_r1)
        d_alpha, d_beta = wl_m / (self.pad * nx * dxo), wl_m / (self.pad * ny * dxo)
        if na > min(nx // 2 * d_alpha, ny // 2 * d_beta):
            raise ValueError(
                f"pupil NA {na:.4g} exceeds the direction-cosine grid "
                f"(±{nx // 2 * d_alpha:.4g}); reduce dx_out_mm or pad"
            )
        return to_pupil_dc(field, d_alpha, d_beta, method=self.method)

    def __call__(self, field: Field, pilot: PilotState, ds: float, medium: Medium) -> PropResult:
        check_inputs(field, pilot, ds, medium)
        if field.representation == "sphere_exact":
            pupil = self.pupil(field)
            u_in = np.asarray(field.u, np.complex128)
            p_in = float(np.vdot(u_in, u_in).real) * field.dx * field.dy
        elif field.representation == "pupil_dc":
            pupil = field
            p_in = None
        else:
            raise ValueError(f"Debye needs 'sphere_exact' or 'pupil_dc', got {field.representation!r}")
        R = _sphere_radius(pupil)
        dz = ds + R  # distance from the centre of curvature (s_mm − R)
        wcancel.poll()  # between the pupil and the focal FFT (I6 R2; reads the token only)
        defocused = _defocused(pupil, dz)
        u, dxo, dyo = _focal_field(pupil, dz, self.pad, self.workers, defocused)
        wcancel.poll()

        if p_in is None:
            pu = np.asarray(pupil.u, np.complex128)
            p_in = float(np.vdot(pu, pu).real) * pupil.dx * pupil.dy
        uo = u.astype(np.complex128)
        p_out = float(np.vdot(uo, uo).real) * dxo * dyo
        na = pupil_na(pupil)
        nyq = _nyquist_ratio(defocused)

        warnings: list[WaveWarning] = []
        if na > NA_SCALAR_LIMIT:
            warnings.append(("na_gt_0p5", f"NA {na:.3f} > 0.5: 스칼라 Debye는 편광을 무시한다"))
        if nyq > 1.0:
            warnings.append(("nyquist", f"Debye 동공 위상 샘플링 부족 (Nyquist 비 {nyq:.2f})"))

        new_field = Field(
            u=u,
            dx=dxo,
            dy=dyo,
            wl0_um=field.wl0_um,
            n=medium.n,
            s_mm=field.s_mm + ds,
            representation="plane",
            ref_Q=None,
            ref_R=None,
            frame=field.frame.translated_along_z(ds),
        )
        new_pilot = dataclasses.replace(
            pilot,
            Q=np.asarray(pilot.Q, np.complex128) + (ds / medium.n) * np.eye(2),
            s_mm=pilot.s_mm + ds,
            n=medium.n,
            frame=pilot.frame.translated_along_z(ds),
        )
        a_plane = abs(R) * na / math.sqrt(max(1.0 - na * na, 1e-300))
        diagnostics = {
            "energy_ratio": p_out / p_in if p_in > 0.0 else 1.0,
            "theta_max_rad": math.asin(min(na, 1.0)),
            "debye_criterion_rad": debye_criterion_rad(medium.n, field.wl0_um, a_plane, R),
            "nyquist_ratio": nyq,
            "route": ROUTE_DEBYE,
        }
        return make_result(new_field, new_pilot, pilot, ds, diagnostics, warnings, extras={"pupil": pupil})


debye = DebyeFocus()
"""Default Debye step (2× padding, 8 px per Airy r1, linear resampling, ambient FFT workers)."""
