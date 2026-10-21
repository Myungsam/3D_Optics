"""Band-limited angular spectrum propagator (BL-ASM), plan §2.3(b) ``in→in`` case.

Plane → plane on a fixed grid (``dx``, ``dy`` kept) in a homogeneous medium of index
``n`` (λ_m = λ0/n). Band limit per Matsushima & Shimobaba, Opt. Express 17, 19662
(2009): ``|f_x| ≤ 1/(λ_m·√((2·Δf_x·ds)² + 1))`` with ``Δf_x = 1/(N_pad·dx)``.

Sign and carrier follow ``contracts.wave_types`` (D18 Siegman, F-asm-2): ``Field.u`` is the
envelope, so the kernel is ``H_env = exp(+i·2π·ds·(n/λ0 − √((n/λ0)² − f²)))``, written as
``2π·ds·f²/(n/λ0 + √(…))`` to avoid cancellation. Evanescent components (``f ≥ n/λ0``) are
removed.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass
from typing import get_args

import numpy as np
import scipy.fft as sfft

from optray.contracts.optics_types import Frame
from optray.contracts.wave_types import (
    FIELD_DTYPE,
    INDEX_MATCH_TOL,
    Field,
    GridSpec,
    Medium,
    PilotState,
    PopCase,
    PropResult,
)

PLANE_MATCH_TOL_MM = 1e-9  # field and pilot must sit on the same plane


def band_limit(n_pad: int, d_mm: float, wl_m_mm: float, ds_mm: float) -> float:
    """Matsushima band limit (cycles/mm) along one axis of a padded grid."""
    df = 1.0 / (n_pad * d_mm)
    return 1.0 / (wl_m_mm * math.sqrt((2.0 * df * ds_mm) ** 2 + 1.0))


@functools.lru_cache(maxsize=8)
def _kernel(shape: tuple[int, int], dx: float, dy: float, wl_m_mm: float):
    """ds-independent parts of H: frequencies, phase per mm (rad/mm) and the evanescent mask."""
    ny, nx = shape
    a = 1.0 / wl_m_mm
    fx = sfft.fftfreq(nx, dx)
    fy = sfft.fftfreq(ny, dy)
    f2 = fy[:, None] ** 2 + fx[None, :] ** 2
    phase_per_mm = 2.0 * math.pi * f2 / (a + np.sqrt(np.abs(a * a - f2)))
    evan = f2 >= a * a
    for arr in (fx, fy, phase_per_mm, evan):
        arr.flags.writeable = False
    return fx, fy, phase_per_mm, evan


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
    fx, fy, phase_per_mm, evan = _kernel(shape, dx, dy, wl_m_mm)
    phase = (phase_per_mm * ds).astype(np.float32)
    h = np.empty(shape, FIELD_DTYPE)
    np.cos(phase, out=h.real)
    np.sin(phase, out=h.imag)
    h[evan] = 0
    if limit:
        ux = band_limit(shape[1], dx, wl_m_mm, ds)
        uy = band_limit(shape[0], dy, wl_m_mm, ds)
        h[np.abs(fy) > uy, :] = 0
        h[:, np.abs(fx) > ux] = 0
    else:
        ux = uy = math.inf
    return h, ux, uy


def _translate(frame: Frame, ds: float) -> Frame:
    """Move the frame origin (column 3) by ``ds`` along its local z axis (column 2)."""
    return Frame(tuple((*row[:3], row[3] + ds * row[2]) for row in frame.matrix))


def _pop_case(pilot: PilotState, s_start: float, s_end: float) -> float:
    """Index into ``PopCase``; a plane is ``in`` only if both axes are within zR (D8)."""

    def side(s: float) -> str:
        inside = all(abs(s - sw) <= zr for sw, zr in zip(pilot.s_waist_mm, pilot.zR_mm, strict=True))
        return "in" if inside else "out"

    return float(get_args(PopCase).index(f"{side(s_start)}_{side(s_end)}"))


@dataclass(frozen=True)
class AngularSpectrum:
    """``Propagator`` for one plane → plane segment.

    The zero padding comes from ``grid.pad`` (2 = linear convolution, 1 = circular). FFTs use
    ``workers=None``; the scheduler sets ``scipy.fft.set_workers`` (F-asm-8). ``limit=False``
    disables the Matsushima band limit (tests only).
    """

    grid: GridSpec = dataclasses.field(default_factory=GridSpec)
    limit: bool = True

    def __call__(self, field: Field, pilot: PilotState, ds: float, medium: Medium) -> PropResult:
        if field.representation != "plane":
            raise ValueError(f"ASM needs a 'plane' field, got {field.representation!r}")
        if abs(field.n - medium.n) > INDEX_MATCH_TOL:
            raise ValueError(f"field index {field.n} does not match medium index {medium.n}")
        if abs(pilot.n - medium.n) > INDEX_MATCH_TOL:
            raise ValueError(f"pilot index {pilot.n} does not match medium index {medium.n}")
        if abs(pilot.s_mm - field.s_mm) > PLANE_MATCH_TOL_MM:
            raise ValueError(f"pilot plane s = {pilot.s_mm} differs from field plane s = {field.s_mm}")

        u = field.u
        pad = self.grid.pad
        ny, nx = u.shape
        nyp, nxp = ny * pad, nx * pad
        wl_m_mm = field.wl0_mm / medium.n
        if self.limit:
            ux, uy = band_limit(nxp, field.dx, wl_m_mm, ds), band_limit(nyp, field.dy, wl_m_mm, ds)
        else:
            ux = uy = math.inf
        if ds == 0.0:
            out = u
        else:
            # The chief ray (ny//2, nx//2) lands on the padded centre (nyp//2, nxp//2).
            y0, x0 = nyp // 2 - ny // 2, nxp // 2 - nx // 2
            if pad == 1:
                spec = sfft.fft2(u)
            else:
                buf = np.zeros((nyp, nxp), FIELD_DTYPE)
                buf[y0 : y0 + ny, x0 : x0 + nx] = u
                spec = sfft.fft2(buf, overwrite_x=True)
            h, _, _ = transfer_function((nyp, nxp), field.dx, field.dy, wl_m_mm, ds, limit=self.limit)
            spec *= h
            out = sfft.ifft2(spec, overwrite_x=True)
            if pad != 1:
                out = out[y0 : y0 + ny, x0 : x0 + nx].copy()

        p_in = float(np.vdot(u, u).real)
        p_out = float(np.vdot(out, out).real)
        s_end = field.s_mm + ds
        new_field = dataclasses.replace(field, u=out, n=medium.n, s_mm=s_end, frame=_translate(field.frame, ds))
        new_pilot = PilotState(
            Q=pilot.Q + (ds / medium.n) * np.eye(2),
            s_mm=pilot.s_mm + ds,
            n=medium.n,
            wl0_um=pilot.wl0_um,
            frame=_translate(pilot.frame, ds),
        )
        diagnostics = {
            "energy_ratio": p_out / p_in if p_in > 0.0 else 1.0,
            "pop_case": _pop_case(pilot, field.s_mm, s_end),
            "band_limit_fx_per_mm": ux,
            "band_limit_fy_per_mm": uy,
            "nyquist_fx_per_mm": 0.5 / field.dx,
            "nyquist_fy_per_mm": 0.5 / field.dy,
            "pad": float(pad),
        }
        return PropResult(new_field, new_pilot, diagnostics=diagnostics)


asm = AngularSpectrum()
"""Default BL-ASM propagator (``GridSpec().pad`` = 2, band limit on)."""
