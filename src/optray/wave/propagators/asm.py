"""Band-limited angular spectrum propagator (BL-ASM), plan §2.3(b) ``in→in`` case.

Plane → plane on a fixed grid (``dx``, ``dy`` kept) in a homogeneous medium of index
``n`` (λ_m = λ0/n). Band limit per Matsushima & Shimobaba, Opt. Express 17, 19662
(2009): ``|f_x| ≤ 1/(λ_m·√((2·Δf_x·ds)² + 1))`` with ``Δf_x = 1/(N_pad·dx)``.

Conventions (from ``contracts.wave_types``):

- The pilot phase ``exp(−i k0/2 · rᵀQ⁻¹r)`` with ``Im Q > 0`` fixes the e^{−ikz}
  (engineering) sign convention, so a plane wave travelling +z is ``exp(−i k_m z)``.
- ``Field.u`` is the envelope: the on-axis carrier ``exp(−i k_m s)`` is not stored.
  The transfer function is therefore
  ``H = exp(+i·2π·ds·(n/λ0 − √((n/λ0)² − f²)))``, written as
  ``2π·ds·f²/(n/λ0 + √(…))`` to avoid cancellation.
- Evanescent components (``f > n/λ0``) decay as ``exp(−2π·|ds|·√(f² − (n/λ0)²))`` in
  both directions, so back-propagation stays bounded.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft

from optray.contracts.wave_types import (
    FIELD_DTYPE,
    Field,
    Medium,
    PilotState,
    PropResult,
)

ENERGY_TOL_REL = 0.01  # AC-10 |ΔP/P|; larger losses are reported as a warning
INDEX_TOL = 1e-9  # Field.n and Medium.n must agree


def band_limit(n_pad: int, d_mm: float, wl_m_mm: float, ds_mm: float) -> float:
    """Matsushima band limit (cycles/mm) along one axis of a padded grid."""
    df = 1.0 / (n_pad * d_mm)
    return 1.0 / (wl_m_mm * math.sqrt((2.0 * df * ds_mm) ** 2 + 1.0))


@functools.lru_cache(maxsize=8)
def _kernel(shape: tuple[int, int], dx: float, dy: float, wl_m_mm: float):
    """ds-independent parts of H: phase per mm (rad/mm), evanescent mask and decay rate."""
    ny, nx = shape
    a = 1.0 / wl_m_mm
    fx = sfft.fftfreq(nx, dx)
    fy = sfft.fftfreq(ny, dy)
    f2 = fy[:, None] ** 2 + fx[None, :] ** 2
    root = np.sqrt(np.abs(a * a - f2))
    phase_per_mm = 2.0 * math.pi * f2 / (a + root)
    evan = f2 >= a * a
    evan_rate = 2.0 * math.pi * root[evan] if evan.any() else None
    for arr in (fx, fy, phase_per_mm, evan):
        arr.flags.writeable = False
    return fx, fy, phase_per_mm, evan, evan_rate


def transfer_function(
    shape: tuple[int, int],
    dx: float,
    dy: float,
    wl_m_mm: float,
    ds: float,
    *,
    limit: bool = True,
) -> tuple[np.ndarray, float, float]:
    """Envelope transfer function on an FFT-ordered ``shape`` grid, and the (fx, fy) band limits."""
    fx, fy, phase_per_mm, evan, evan_rate = _kernel(shape, dx, dy, wl_m_mm)
    phase = (phase_per_mm * ds).astype(np.float32)
    h = np.empty(shape, FIELD_DTYPE)
    np.cos(phase, out=h.real)
    np.sin(phase, out=h.imag)
    if evan_rate is not None:
        carrier = np.exp(1j * (2.0 * math.pi * ds / wl_m_mm))
        h[evan] = (np.exp(-abs(ds) * evan_rate) * carrier).astype(FIELD_DTYPE)
    if limit:
        ux = band_limit(shape[1], dx, wl_m_mm, ds)
        uy = band_limit(shape[0], dy, wl_m_mm, ds)
        h[np.abs(fy) > uy, :] = 0
        h[:, np.abs(fx) > ux] = 0
    else:
        ux = uy = math.inf
    return h, ux, uy


def _outside_rayleigh(pilot: PilotState, s_mm: float) -> bool:
    return any(abs(s_mm - pilot.s_waist_mm) > zr for zr in pilot.zR_mm)


@dataclass(frozen=True)
class AngularSpectrum:
    """``Propagator`` for one plane → plane segment.

    ``pad`` is the zero-padding factor per axis (2 = linear convolution, 1 = circular, faster).
    ``workers=None`` defers to the caller's ``scipy.fft.set_workers`` context (scheduler lane).
    """

    pad: int = 2
    limit: bool = True
    workers: int | None = None

    def __call__(self, field: Field, pilot: PilotState, ds: float, medium: Medium) -> PropResult:
        if field.representation != "plane":
            raise ValueError(f"ASM needs a 'plane' field, got {field.representation!r}")
        if abs(field.n - medium.n) > INDEX_TOL:
            raise ValueError(f"field index {field.n} does not match medium index {medium.n}")
        if self.pad < 1:
            raise ValueError(f"pad must be >= 1, got {self.pad}")

        u = np.asarray(field.u, dtype=FIELD_DTYPE)
        ny, nx = u.shape
        nyp, nxp = ny * self.pad, nx * self.pad
        wl_m_mm = field.wl0_um * 1e-3 / medium.n

        # The optical axis (ny//2, nx//2) lands on the padded centre (nyp//2, nxp//2).
        y0, x0 = nyp // 2 - ny // 2, nxp // 2 - nx // 2
        if self.pad == 1:
            spec = sfft.fft2(u, workers=self.workers)
        else:
            buf = np.zeros((nyp, nxp), FIELD_DTYPE)
            buf[y0 : y0 + ny, x0 : x0 + nx] = u
            spec = sfft.fft2(buf, overwrite_x=True, workers=self.workers)
        h, ux, uy = transfer_function((nyp, nxp), field.dx, field.dy, wl_m_mm, ds, limit=self.limit)
        spec *= h
        out = sfft.ifft2(spec, overwrite_x=True, workers=self.workers)
        if self.pad != 1:
            out = out[y0 : y0 + ny, x0 : x0 + nx].copy()

        p_in = float(np.vdot(u, u).real)
        p_out = float(np.vdot(out, out).real)
        energy_ratio = p_out / p_in if p_in > 0.0 else 1.0

        warnings: list[str] = []
        if abs(energy_ratio - 1.0) > ENERGY_TOL_REL:
            warnings.append(f"asm_energy_loss: P_out/P_in = {energy_ratio:.4f}")
        if _outside_rayleigh(pilot, field.s_mm) or _outside_rayleigh(pilot, field.s_mm + ds):
            warnings.append("asm_out_of_rayleigh: segment end outside |s - s_waist| <= z_R (POP case not in->in)")

        new_field = dataclasses.replace(field, u=out, s_mm=field.s_mm + ds)
        new_pilot = dataclasses.replace(pilot, Q=np.asarray(pilot.Q, np.complex128) + (ds / medium.n) * np.eye(2))
        diagnostics = {
            "energy_ratio": energy_ratio,
            "band_limit_fx_per_mm": ux,
            "band_limit_fy_per_mm": uy,
            "nyquist_fx_per_mm": 0.5 / field.dx,
            "nyquist_fy_per_mm": 0.5 / field.dy,
            "pad": float(self.pad),
        }
        return PropResult(new_field, new_pilot, diagnostics=diagnostics, warnings=tuple(warnings))


asm = AngularSpectrum()
"""Default BL-ASM propagator (2× padding, band limit on, ambient FFT workers)."""
