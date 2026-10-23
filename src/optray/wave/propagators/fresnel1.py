"""Single-step Fresnel transform propagator, plan §2.3(b) ``in→out`` / ``out→in`` steps.

One FFT maps the field at ``s`` to the field at ``s + ds`` on a rescaled grid
(Goodman §4.2, Siegman §16.1):

    U₂(r′) = (i / (λ_m·ds)) · exp(−i·k_m·r′²/(2·ds)) · ∬ U₁(r)·exp(−i·k_m·r²/(2·ds))·exp(+i·k_m·r·r′/ds) d²r

with ``λ_m = λ0/n``, ``k_m = k0·n``. The on-axis carrier ``exp(−i·k_m·ds)`` is dropped (envelope,
F-asm-2), so the envelope transfer function is the paraxial ``exp(+i·π·λ_m·ds·f²)``, the same
sign as the ASM kernel ``H_env`` (D18 revision 2). ``ds`` may be negative (inverse transform).

Grid. The input is zero-padded by ``pad`` per axis (M = pad·N), the transform output spacing is
``dx_out = λ_m·|ds| / (M·dx_in)`` and the centre N×N samples are kept, so ``pad = 1`` gives the
plan's ``dx_out = λ_m·Δs/L_in`` with the whole alias period ``λ_m·|ds|/dx_in``, and ``pad = 2``
halves ``dx_out`` (finer output, half the window; power outside it is reported through
``energy_ratio``). The axis stays at ``(ny//2, nx//2)``.

Energy. The FFT is orthonormal and the amplitude is multiplied by ``√(dx·dy/(dx_out·dy_out))``,
the 2-D form of the plan's ``dx_in/dx_out`` rule, so ``Σ|u|²·dx·dy`` is conserved (AC-10).

Representations. The input is ``plane`` or ``sphere_quad``: a ``sphere_quad`` reference
``φ_ref = −(k0/2)·rᵀ Re(ref_Q⁻¹) r`` is folded into the input chirp, so a sphere whose centre
lies at ``s + ds`` (``Re(ref_Q⁻¹) = −(n/ds)·I``) needs no chirp at all. The output quadratic
phase ``exp(−i·k_m·r′²/(2·ds))`` is either kept as the reference, ``sphere_quad`` with
``ref_Q = (ds/n)·I``, or multiplied in for a ``plane`` field. ``output="auto"`` picks ``plane``
when the output plane is inside the pilot Rayleigh range on both axes (POP ``in``, D8) and
``sphere_quad`` otherwise, which gives the waist→sphere and sphere→waist steps of the POP table.
``sphere_exact`` and ``pupil_dc`` inputs are rejected (concentric / Debye routes).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.fft as sfft

from optray.contracts.wave_types import (
    FIELD_DTYPE,
    FRESNEL_VALIDITY_MAX_RAD,
    NYQUIST_GRADIENT_LIMIT,
    Field,
    Medium,
    PilotState,
    PropResult,
    WaveWarning,
)
from optray.wave import fft as wfft
from optray.wave.pilot import fresnel_eps_rad, is_in
from optray.wave.propagators._common import check_inputs, make_result
from optray.wave.propagators.fresnel2 import scaled_dft

SUPPORT_REL = 1e-6  # pixels with |u|² below this fraction of the peak are ignored by the Nyquist watch
EDGE_RAY_W = 1.5  # θ_max uses the ray at 1.5·w (all but exp(−4.5) of the intensity)


def output_spacing(n_pad: int, d_mm: float, wl_m_mm: float, ds_mm: float) -> float:
    """Output sample spacing (mm) along one axis of a padded transform of size ``n_pad``."""
    return wl_m_mm * abs(ds_mm) / (n_pad * d_mm)


def _coords(n: int, d: float) -> np.ndarray:
    return (np.arange(n) - n // 2) * d


def _support_box(u: np.ndarray, dx: float, dy: float) -> tuple[float, float]:
    """Half-widths (mm) of the bounding box of the pixels carrying |u|² ≥ SUPPORT_REL·peak."""
    i = np.abs(u) ** 2
    peak = float(i.max())
    if peak <= 0.0:
        return 0.0, 0.0
    mask = i >= SUPPORT_REL * peak
    ny, nx = u.shape
    cols = np.flatnonzero(mask.any(axis=0)) - nx // 2
    rows = np.flatnonzero(mask.any(axis=1)) - ny // 2
    return float(np.abs(cols).max()) * dx, float(np.abs(rows).max()) * dy


def _chirp_ratio(a: np.ndarray, k0: float, box: tuple[float, float], dx: float, dy: float) -> float:
    """max |∇φ|·d / NYQUIST_GRADIENT_LIMIT for ``φ = −(k0/2)·rᵀ a r`` over the support box."""
    x, y = box
    gx = k0 * (abs(a[0, 0]) * x + abs(a[0, 1]) * y)
    gy = k0 * (abs(a[1, 0]) * x + abs(a[1, 1]) * y)
    return float(max(gx * dx, gy * dy)) / NYQUIST_GRADIENT_LIMIT


def _quad_phase(a: np.ndarray, k0: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``exp(−i·(k0/2)·rᵀ a r)`` on the (y, x) grid, phase evaluated in float64."""
    xx, yy = x[None, :], y[:, None]
    phase = -0.5 * k0 * (a[0, 0] * xx * xx + (a[0, 1] + a[1, 0]) * xx * yy + a[1, 1] * yy * yy)
    return np.exp(1j * phase).astype(FIELD_DTYPE)


def _chirp(
    a: np.ndarray, field: Field, ds: float, n: float, shape: tuple[int, int], dx: float, dy: float
) -> np.ndarray:
    """``_quad_phase`` on the centred ``shape`` grid of pitch (dx, dy), cached in ``wave.fft.kernel_cache``."""
    ny, nx = shape
    key = wfft.kernel_key("fresnel1_chirp", shape, dx, dy, field.wl0_mm, ds, n, tuple(np.asarray(a).ravel().tolist()))
    return wfft.kernel_cache.get(key, lambda: _quad_phase(a, field.k0_per_mm, _coords(nx, dx), _coords(ny, dy)))


def _max_w(pilot_q: np.ndarray, wl0_mm: float) -> float:
    """Largest 1/e² radius of the pilot: ``w² = λ0/(π·μ)`` with μ the eigenvalues of −Im(Q⁻¹)."""
    mu = np.linalg.eigvalsh(-np.linalg.inv(pilot_q).imag)
    mu_min = float(mu.min())
    return math.sqrt(wl0_mm / (math.pi * mu_min)) if mu_min > 0.0 else math.inf


@dataclass(frozen=True)
class Fresnel1:
    """``Propagator`` for one single-step Fresnel transform.

    ``pad`` is the zero-padding factor per axis (``GridSpec.pad``); ``output`` selects the output
    representation (``auto`` = by the pilot POP case at the output plane).
    ``workers=None`` defers to the caller's ``scipy.fft.set_workers`` context (F-asm-8); either is capped by
    ``wave.fft.workers``. The input and output chirps are cached in ``wave.fft.kernel_cache``.

    ``out_grid = ((ny, nx), dx_out, dy_out)`` (W6 perf-fft, zoom Fresnel) evaluates the same Fresnel integral onto
    that grid with two scaled DFTs (``fresnel2.scaled_dft``, Bluestein, complex128) instead of the padded FFT, whose
    output pitch is fixed at ``λ_m·|ds|/(N_pad·dx)`` and whose window then has to be cropped: per axis
    ``u_out[q] = i·dx·dy/(λ_m·ds) · Σ_p g[p]·exp(2πi·α·p·q)`` with ``α = dx·dx_out/(λ_m·ds)``. On the pad path's own
    grid it equals that path to round-off. ``pad`` is then unused; an output window longer than the DFT period
    (``N_out·|α| > 1``) aliases and enters ``nyquist_ratio`` (a shorter one leaves it as the pad path has it).
    """

    pad: Literal[1, 2] = 2
    output: Literal["auto", "plane", "sphere_quad"] = "auto"
    workers: int | None = None
    out_grid: tuple[tuple[int, int], float, float] | None = None

    def __post_init__(self) -> None:
        if self.pad not in (1, 2):
            raise ValueError(f"pad must be 1 or 2, got {self.pad!r}")
        if self.output not in ("auto", "plane", "sphere_quad"):
            raise ValueError(f"unknown output representation {self.output!r}")
        if self.out_grid is not None:
            (my, mx), dxo, dyo = self.out_grid
            if not (int(my) > 0 and int(mx) > 0 and all(math.isfinite(v) and v > 0.0 for v in (dxo, dyo))):
                raise ValueError(f"out_grid needs a positive shape and finite pitches > 0, got {self.out_grid!r}")

    def __call__(self, field: Field, pilot: PilotState, ds: float, medium: Medium) -> PropResult:
        if field.representation not in ("plane", "sphere_quad"):
            raise ValueError(f"Fresnel needs a 'plane' or 'sphere_quad' field, got {field.representation!r}")
        check_inputs(field, pilot, ds, medium)

        n = medium.n
        new_pilot = dataclasses.replace(
            pilot,
            Q=np.asarray(pilot.Q, np.complex128) + (ds / n) * np.eye(2),
            s_mm=pilot.s_mm + ds,
            n=n,
            frame=pilot.frame.translated_along_z(ds),
        )
        if ds == 0.0:
            same = dataclasses.replace(field, n=n)
            return make_result(same, new_pilot, pilot, ds, {"energy_ratio": 1.0, "pad": float(self.pad)})

        k0 = field.k0_per_mm
        wl_m_mm = field.wl0_mm / n
        u = np.asarray(field.u, dtype=FIELD_DTYPE)
        ny, nx = u.shape
        nyp, nxp = ny * self.pad, nx * self.pad
        if self.out_grid is None:
            dx_out = output_spacing(nxp, field.dx, wl_m_mm, ds)
            dy_out = output_spacing(nyp, field.dy, wl_m_mm, ds)
            out_shape = (ny, nx)
        else:
            out_shape, dx_out, dy_out = (int(self.out_grid[0][0]), int(self.out_grid[0][1])), *self.out_grid[1:]

        # Input chirp: the sphere_quad reference plus the Fresnel kernel's exp(−i·k_m·r²/(2·ds)).
        a_in = (n / ds) * np.eye(2)
        if field.representation == "sphere_quad":
            q_inv = np.linalg.inv(np.asarray(field.ref_Q, np.complex128)).real
            a_in = a_in + 0.5 * (q_inv + q_inv.T)
            a_nyq = a_in
        else:
            # A plane field carries its own wavefront, estimated by the pilot's Re(Q⁻¹) (D10), on top
            # of the kernel chirp; the transformed product must be sampled.
            p_inv = np.linalg.inv(np.asarray(pilot.Q, np.complex128)).real
            a_nyq = a_in + 0.5 * (p_inv + p_inv.T)
        nyquist = _chirp_ratio(a_nyq, k0, _support_box(u, field.dx, field.dy), field.dx, field.dy)
        g = u * _chirp(a_in, field, ds, n, (ny, nx), field.dx, field.dy)

        if self.out_grid is None:
            # Axis (ny//2, nx//2) lands on the padded centre and back (as in the ASM lane); ``to_wrapped`` and
            # ``from_wrapped`` are the ifftshift of the centred zero padding and the centred crop of the fftshift.
            buf = wfft.to_wrapped(g, (nyp, nxp))
            # exp(+i·k_m·r·r′/ds) = exp(±2πi·j·m/M): inverse DFT for ds > 0, forward for ds < 0.
            transform = sfft.ifft2 if ds > 0.0 else sfft.fft2
            spec = transform(buf, norm="ortho", overwrite_x=True, workers=wfft.workers(self.workers))
            spec = wfft.from_wrapped(spec, (ny, nx))
            scale = math.copysign(1.0, ds) * math.sqrt(field.dx * field.dy / (dx_out * dy_out))
            out = (spec * np.complex64(1j * scale)).astype(FIELD_DTYPE)
        else:  # zoom Fresnel: exp(+i·k_m·x·x′/ds) = exp(2πi·α·p·q), α = dx·dx_out/(λ_m·ds), per axis
            alpha_x = field.dx * dx_out / (wl_m_mm * ds)
            alpha_y = field.dy * dy_out / (wl_m_mm * ds)
            spec = scaled_dft(g, alpha_x, out_shape[1], axis=1, workers=self.workers)
            spec = scaled_dft(spec, alpha_y, out_shape[0], axis=0, workers=self.workers)
            out = (spec * (1j * field.dx * field.dy / (wl_m_mm * ds))).astype(FIELD_DTYPE)
            alias = max(out_shape[1] * abs(alpha_x), out_shape[0] * abs(alpha_y))
            if alias > 1.0:  # beyond the DFT period; on a pad path's own grid it is 1/pad and adds nothing
                nyquist = max(nyquist, alias)

        rep = self.output
        if rep == "auto":
            rep = "plane" if is_in(new_pilot) else "sphere_quad"
        a_out = (n / ds) * np.eye(2)
        if rep == "plane":
            box = _support_box(out, dx_out, dy_out)
            nyquist = max(nyquist, _chirp_ratio(a_out, k0, box, dx_out, dy_out))
            out = out * _chirp(a_out, field, ds, n, out_shape, dx_out, dy_out)
            ref_q = None
        else:
            ref_q = (ds / n) * np.eye(2, dtype=np.complex128)

        p_in = float(np.sum(np.abs(u) ** 2, dtype=np.float64)) * field.dx * field.dy
        p_out = float(np.sum(np.abs(out) ** 2, dtype=np.float64)) * dx_out * dy_out
        energy_ratio = p_out / p_in if p_in > 0.0 else 1.0

        w_edge = _max_w(np.asarray(pilot.Q), field.wl0_mm) + _max_w(np.asarray(new_pilot.Q), field.wl0_mm)
        theta_max = math.atan(EDGE_RAY_W * w_edge / abs(ds))
        eps_f = fresnel_eps_rad(n, field.wl0_um, ds, theta_max)

        warnings: list[WaveWarning] = []
        if nyquist > 1.0:
            grad = nyquist * NYQUIST_GRADIENT_LIMIT
            warnings.append(("nyquist", f"Fresnel 위상 샘플링 부족: 위상 기울기 x dx = {grad:.2f} rad (한계 pi/2)"))
        if eps_f > FRESNEL_VALIDITY_MAX_RAD:
            warnings.append(
                ("fresnel_invalid", f"Fresnel 근사 부적합: eps_F = {eps_f:.2f} rad > {FRESNEL_VALIDITY_MAX_RAD} rad")
            )

        new_field = Field(
            u=out,
            dx=dx_out,
            dy=dy_out,
            wl0_um=field.wl0_um,
            n=n,
            s_mm=field.s_mm + ds,
            representation=rep,
            ref_Q=ref_q,
            ref_R=None,
            frame=field.frame.translated_along_z(ds),
        )
        diagnostics = {
            "energy_ratio": energy_ratio,
            "nyquist_ratio": nyquist,
            "theta_max_rad": theta_max,
            "eps_F_rad": eps_f,
            "pad": float(self.pad),
        }
        return make_result(new_field, new_pilot, pilot, ds, diagnostics, warnings)


fresnel1 = Fresnel1()
"""Default single-step Fresnel propagator (2× padding, output chosen by the pilot, ambient FFT workers)."""
