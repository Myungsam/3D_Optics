"""Band-limited angular spectrum propagator (BL-ASM), plan §2.3(b) ``in→in`` case.

Plane → plane on a fixed grid (``dx``, ``dy`` kept) in a homogeneous medium of index
``n`` (λ_m = λ0/n). Band limit per Matsushima & Shimobaba, Opt. Express 17, 19662
(2009): ``|f_x| ≤ 1/(λ_m·√((2·Δf_x·ds)² + 1))`` with ``Δf_x = 1/(N_pad·dx)``.

Sign and carrier follow ``contracts.wave_types`` (D18 Siegman, F-asm-2): ``Field.u`` is the
envelope, so the kernel is ``H_env = exp(+i·2π·ds·(n/λ0 − √((n/λ0)² − f²)))``, written as
``2π·ds·f²/(n/λ0 + √(…))`` to avoid cancellation. Evanescent components (``f ≥ n/λ0``) are
removed.

ASM covers only the POP ``in→in`` case; any other case gets a ``pop_case_mismatch`` warning
(``_common.make_result``), as does a power change beyond ``ENERGY_LOSS_WARN_REL`` (``energy_loss``).

FFTs, padding and kernel reuse go through ``wave.fft`` (W6 perf-fft): workers capped at ``fft.MAX_WORKERS``,
the padded grid rounded up to ``next_fast_len`` and ``H`` cached in ``fft.kernel_cache`` keyed
(padded shape, dx, dy, λ0, ds, medium index, limit).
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
    GridSpec,
    Medium,
    PilotState,
    PropResult,
)
from optray.wave.fft import fft2, ifft2, kernel_cache, kernel_key, padded_shape
from optray.wave.propagators._common import check_inputs, make_result


def band_limit(n_pad: int, d_mm: float, wl_m_mm: float, ds_mm: float) -> float:
    """Matsushima band limit (cycles/mm) along one axis of a padded grid."""
    df = 1.0 / (n_pad * d_mm)
    return 1.0 / (wl_m_mm * math.sqrt((2.0 * df * ds_mm) ** 2 + 1.0))


@functools.lru_cache(maxsize=8)
def _kernel(shape: tuple[int, int], dx: float, dy: float, wl_m_mm: float):
    """ds-independent parts of H on the quadrant of FFT bins 0..n//2 per axis: |f|, phase per mm (rad/mm) and
    the evanescent mask. H depends on f² only and bin k has the same f² as bin n − k, so ``_unfold`` mirrors
    the quadrant onto the full grid exactly."""
    ny, nx = shape
    a = 1.0 / wl_m_mm
    fx = np.abs(sfft.fftfreq(nx, dx)[: nx // 2 + 1])
    fy = np.abs(sfft.fftfreq(ny, dy)[: ny // 2 + 1])
    f2 = fy[:, None] ** 2 + fx[None, :] ** 2
    phase_per_mm = 2.0 * math.pi * f2 / (a + np.sqrt(np.abs(a * a - f2)))
    evan = f2 >= a * a
    for arr in (fx, fy, phase_per_mm, evan):
        arr.flags.writeable = False
    return fx, fy, phase_per_mm, evan


def _mirrored(quadrant: np.ndarray, shape: tuple[int, int]):
    """(target slices, quadrant view) pairs covering the full FFT-ordered ``shape`` grid: bin k ≥ n//2 + 1
    takes the value of bin n − k."""
    ny, nx = shape
    hy, hx = quadrant.shape
    rows = ((slice(0, hy), slice(None)), (slice(hy, ny), slice(ny - hy, 0, -1)))
    cols = ((slice(0, hx), slice(None)), (slice(hx, nx), slice(nx - hx, 0, -1)))
    for ty, qy in rows:
        for tx, qx in cols:
            yield (ty, tx), quadrant[qy, qx]


def _unfold(quadrant: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    out = np.empty(shape, quadrant.dtype)
    for target, view in _mirrored(quadrant, shape):
        out[target] = view
    return out


def apply_quadrant(spec: np.ndarray, quadrant: np.ndarray) -> None:
    """``spec *= H`` in place, with ``H`` given by its quadrant (``transfer_quadrant``); no full-grid copy."""
    for target, view in _mirrored(quadrant, spec.shape):
        spec[target] *= view


def transfer_quadrant(
    shape: tuple[int, int],
    dx: float,
    dy: float,
    wl_m_mm: float,
    ds: float,
    *,
    limit: bool = True,
) -> tuple[np.ndarray, float, float]:
    """``H`` on FFT bins 0..n//2 per axis of an FFT-ordered ``shape`` grid, and the (fx, fy) band limits."""
    fx, fy, phase_per_mm, evan = _kernel(shape, dx, dy, wl_m_mm)
    phase = (phase_per_mm * ds).astype(np.float32)
    h = np.empty(phase.shape, FIELD_DTYPE)
    np.cos(phase, out=h.real)
    np.sin(phase, out=h.imag)
    h[evan] = 0
    if limit:
        ux = band_limit(shape[1], dx, wl_m_mm, ds)
        uy = band_limit(shape[0], dy, wl_m_mm, ds)
        h[fy > uy, :] = 0
        h[:, fx > ux] = 0
    else:
        ux = uy = math.inf
    return h, ux, uy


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
    h, ux, uy = transfer_quadrant(shape, dx, dy, wl_m_mm, ds, limit=limit)
    return _unfold(h, shape), ux, uy


def cached_transfer_quadrant(
    shape: tuple[int, int],
    dx: float,
    dy: float,
    wl0_mm: float,
    ds: float,
    medium: Medium,
    *,
    limit: bool = True,
) -> tuple[np.ndarray, float, float]:
    """``transfer_quadrant`` for vacuum λ0 in ``medium`` through ``fft.kernel_cache`` (read-only quadrant)."""
    key = kernel_key("asm", shape, dx, dy, wl0_mm, ds, medium, bool(limit))
    return kernel_cache.get(key, lambda: transfer_quadrant(shape, dx, dy, wl0_mm / medium.n, ds, limit=limit))


@dataclass(frozen=True)
class AngularSpectrum:
    """``Propagator`` for one plane → plane segment.

    The zero padding comes from ``grid.pad`` (2 = linear convolution on ``fft.padded_shape``, 1 = circular).
    FFT workers follow the scheduler's ``scipy.fft.set_workers`` (F-asm-8), capped by ``fft.workers``.
    ``limit=False`` disables the Matsushima band limit (tests only).
    """

    grid: GridSpec = dataclasses.field(default_factory=GridSpec)
    limit: bool = True

    def __call__(self, field: Field, pilot: PilotState, ds: float, medium: Medium) -> PropResult:
        if field.representation != "plane":
            raise ValueError(f"ASM needs a 'plane' field, got {field.representation!r}")
        check_inputs(field, pilot, ds, medium)

        u = field.u
        pad = self.grid.pad
        ny, nx = u.shape
        nyp, nxp = padded_shape((ny, nx), pad)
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
                spec = fft2(u)
            else:
                buf = np.zeros((nyp, nxp), FIELD_DTYPE)
                buf[y0 : y0 + ny, x0 : x0 + nx] = u
                spec = fft2(buf, overwrite_x=True)
            h, _, _ = cached_transfer_quadrant(
                (nyp, nxp), field.dx, field.dy, field.wl0_mm, ds, medium, limit=self.limit
            )
            apply_quadrant(spec, h)
            out = ifft2(spec, overwrite_x=True)
            if pad != 1:
                out = out[y0 : y0 + ny, x0 : x0 + nx].copy()

        p_in = float(np.vdot(u, u).real)
        p_out = float(np.vdot(out, out).real)
        s_end = field.s_mm + ds
        new_field = dataclasses.replace(field, u=out, n=medium.n, s_mm=s_end, frame=field.frame.translated_along_z(ds))
        new_pilot = PilotState(
            Q=pilot.Q + (ds / medium.n) * np.eye(2),
            s_mm=pilot.s_mm + ds,
            n=medium.n,
            wl0_um=pilot.wl0_um,
            frame=pilot.frame.translated_along_z(ds),
        )
        diagnostics = {
            "energy_ratio": p_out / p_in if p_in > 0.0 else 1.0,
            "band_limit_fx_per_mm": ux,
            "band_limit_fy_per_mm": uy,
            "nyquist_fx_per_mm": 0.5 / field.dx,
            "nyquist_fy_per_mm": 0.5 / field.dy,
            "pad": float(pad),
        }
        return make_result(new_field, new_pilot, pilot, ds, diagnostics, covers=("in_in",))


asm = AngularSpectrum()
"""Default BL-ASM propagator (``GridSpec().pad`` = 2, band limit on)."""
