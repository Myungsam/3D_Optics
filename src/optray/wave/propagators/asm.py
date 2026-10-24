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

FFTs and kernel reuse go through ``wave.fft`` (W6 perf-fft): workers capped at ``fft.MAX_WORKERS`` and ``H``
cached in ``fft.kernel_cache`` keyed (padded shape, dx, dy, λ0, ds, medium index, limit). The padded grid stays
exactly ``pad·n``: its size sets the band limit, so rounding it up to ``next_fast_len`` would change results.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from optray.contracts.wave_types import (
    FIELD_DTYPE,
    Field,
    GridSpec,
    Medium,
    PilotState,
    PropResult,
)
from optray.wave.fft import (
    apply_quadrant,
    fft2,
    freq_quadrant,
    ifft2,
    kernel_cache,
    kernel_key,
    map_rows,
    unfold_quadrant,
)
from optray.wave.propagators._common import check_inputs, make_result


def band_limit(n_pad: int, d_mm: float, wl_m_mm: float, ds_mm: float) -> float:
    """Matsushima band limit (cycles/mm) along one axis of a padded grid."""
    df = 1.0 / (n_pad * d_mm)
    return 1.0 / (wl_m_mm * math.sqrt((2.0 * df * ds_mm) ** 2 + 1.0))


def _kernel(shape: tuple[int, int], dx: float, dy: float, wl_m_mm: float):
    """ds-independent parts of H on the quadrant of FFT bins 0..n//2 per axis: |f|, phase per mm (rad/mm) and
    the evanescent mask (``fft`` quadrant kernels: H depends on f² only), kept in the byte-bounded
    ``fft.kernel_cache`` (W7 wave L4: 37.8 MB per grid at 2048², pad 2; the lru_cache had no byte cap)."""
    key = ("asm_parts", tuple(shape), float(dx), float(dy), float(wl_m_mm))
    return kernel_cache.get(key, lambda: _kernel_parts(shape, dx, dy, wl_m_mm))


def _kernel_parts(shape: tuple[int, int], dx: float, dy: float, wl_m_mm: float):
    ny, nx = shape
    a = 1.0 / wl_m_mm
    fx, fy = freq_quadrant(nx, dx), freq_quadrant(ny, dy)
    phase_per_mm = np.empty((fy.size, fx.size))
    evan = np.empty((fy.size, fx.size), bool)

    def fill(r: slice) -> None:  # row blocks on wave.fft.map_rows (elementwise: the same bits)
        f2 = fy[r, None] ** 2 + fx[None, :] ** 2
        phase_per_mm[r] = 2.0 * math.pi * f2 / (a + np.sqrt(np.abs(a * a - f2)))
        evan[r] = f2 >= a * a

    map_rows(fy.size, fill)
    return fx, fy, phase_per_mm, evan  # kernel_cache makes them read-only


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
    h = np.empty(phase_per_mm.shape, FIELD_DTYPE)

    def fill(r: slice) -> None:  # row blocks on wave.fft.map_rows (elementwise: the same bits)
        phase = (phase_per_mm[r] * ds).astype(np.float32)
        np.cos(phase, out=h.real[r])
        np.sin(phase, out=h.imag[r])

    map_rows(h.shape[0], fill)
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
    return unfold_quadrant(h, shape), ux, uy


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

    The zero padding comes from ``grid.pad`` (2 = linear convolution, 1 = circular).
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

        p_in = float(np.sum(np.abs(u) ** 2, dtype=np.float64))  # float64 sums (W7 wave L5; complex64 drifted)
        p_out = float(np.sum(np.abs(out) ** 2, dtype=np.float64))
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
