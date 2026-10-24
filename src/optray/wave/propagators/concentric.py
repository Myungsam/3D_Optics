"""Concentric exact-sphere transfer, plan §2.3(b) RC-1 alternative 1 (M4 l.508–509).

Used on ``out`` segments where the Fresnel validity check fails, i.e.
``ε_F = k_m·|Δs|·sin⁴θ_max/8 > FRESNEL_VALIDITY_MAX_RAD`` (:func:`optray.wave.pilot.fresnel_eps_rad`):
short, steep segments such as the converging beam inside AL100200G (ε_F ≈ 17 rad). The route
(``pilot.segment_route``) never hands it a segment that crosses a reference centre; the POP case it
reports is the segment's actual one.

Method
------
The field is held as a residual ``u`` against an exact reference wave whose centre (the pilot
focus) stays fixed, so the signed radii change as ``R₂ = R₁ + Δs`` on each principal axis.

1. Geometric part (exact for the reference): a ray through the centre maps
   ``u₂ = u₁·R_u2/R_u1``, ``v₂ = v₁·R_v2/R_v1`` and the amplitude is multiplied by
   ``√(R_u1/R_u2 · R_v1/R_v2)`` (R₁/R₂ for a sphere), which conserves power.
2. Residual diffraction: the slowly varying residual is propagated by BL-ASM in the scaled
   frame over ``z_eff = Δs·R₁/R₂`` per axis (Fresnel scaling / Talanov theorem), then
   relabelled onto the output grid ``d₂ = d₁·R₂/R₁``.

Anamorphic pilots (R_u ≠ R_v; cylinders, OAPs) are scaled along the principal axes of Q
(final consensus #5). For a ``plane`` input whose principal axes are rotated by θ, the residual
is resampled onto a (u, v) grid and the output Field's frame is rotated by θ about local z, so
its x/y axes are the principal axes. ``ref_R`` holds radii along frame x/y only, which cannot
express a rotated anamorphic reference (CCR ``wave-concentric`` item 2).

Reference phase (``sphere_exact``)
----------------------------------
With ``t = (u/R_u, v/R_v)`` constant along each ray and ``G(t) = √(1 + |t|²) − 1``:
``φ_ref = −k0·n·F`` with
``F = ½·R_u·(G(t) − G(t_v) + G(t_u)) + ½·R_v·(G(t) + G(t_v) − G(t_u))``.

- R_u = R_v = R gives ``F = R·G`` = D18's ``sgn(R)·(√(r² + R²) − |R|)``.
- The quadratic term is ``(u²/R_u + v²/R_v)/2``, the astigmatic pilot wavefront.
- ``F(R + Δs) − F(R) = Δs·G(t)`` is exactly the ray-path excess, so step 1 is exact.

Sign convention D18 (Siegman): phase = −k0·OPL, R > 0 diverges, R < 0 converges (focus at
``s_mm − R``). Crossing the centre (R₁·R₂ ≤ 0) is rejected; near focus the Debye route applies.

Input cache
-----------
Only the kernel depends on Δs; the input side of a call (the zero-padded forward spectrum of the residual, its
lit-pixel step and sinθ_max) depends on the residual alone. A replay that sends the same input to many planes (a GSM
mode's memoised anchor, W6 P1) reuses it from ``input_cache``, a byte-budget LRU (``CONCENTRIC_INPUT_CACHE_MAX_BYTES``)
whose stored arrays are read-only. The key holds the grid, the radii, the padding and a strided sample of the
residual; a hit counts only when the stored input equals the residual exactly, so it returns the bits a fresh build
would. A ``plane`` input is keyed by the plane field itself (its grid, plane, wavelength, the pilot and the medium
index, the same strided sample, confirmed in full against a stored copy of ``u``), so a hit also skips building its
residual against the pilot sphere (``_plane_residual``; drain #6: past a focus every plane of a GSM mode's replay
starts from the same ASM-leg output). The kernel product is written to a separate buffer, never into the cached
spectrum. That buffer comes from a lock-protected free list (at most ``SCRATCH_MAX_PER_SHAPE`` per padded shape,
W6 P2a): a fresh 16 MB array per call page-faults in the product and the inverse FFT. A call holds its buffer alone
and returns it after the cropped result is copied out; the product overwrites every element, so a reused buffer gives
the bits a new one would.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import get_args

import numpy as np
import scipy.fft as sfft
from scipy import ndimage

from optray.contracts.optics_types import Frame
from optray.contracts.wave_types import (
    FIELD_DTYPE,
    Field,
    Medium,
    OutRoute,
    PilotState,
    PropResult,
    WaveWarning,
)
from optray.wave import cancel as wcancel
from optray.wave import fft as wfft
from optray.wave.pilot import fresnel_eps_rad
from optray.wave.propagators._common import check_inputs, make_result

SUPPORT_REL_INTENSITY = 1e-4  # θ_max ignores pixels below this × peak (the Nyquist watch reads lit pixels, N15)
RADIUS_ISOTROPY_REL = 1e-12  # |R_u − R_v| below this × |R| skips the principal-axis rotation
RESAMPLE_ORDER = 3  # spline order for the principal-axis resampling of a rotated plane input
CONCENTRIC_INPUT_CACHE_MAX_BYTES = 384 * 2**20
"""Budget of ``input_cache`` (W6 P1/P2b, lead decisions): 18 entries of a 512² input at pad 2 (4 MB input copy +
16 MB complex128 spectrum each), two concentric inputs per mode of a 9-mode GSM cache (AL100200G: the image-side
anchor and the glass-gap entry plane; at 192 MB the two evicted each other on every glass↔image switch)."""
INPUT_KEY_SAMPLES = 4096  # strided input samples hashed into the ``input_cache`` key (a hit is confirmed in full)
SCRATCH_MAX_PER_SHAPE = 4  # kernel-product buffers kept per padded shape for reuse (W6 P2a, lead decision)
CONCENTRIC_SCRATCH_MAX_BYTES = 256 * 2**20
"""Bytes of free kernel-product buffers kept over all padded shapes (I6 R1 M3): past it the least recently used
shape gives its buffers up first (4 buffers of a 1024² grid are 64 MB)."""

_ROUTE = float(get_args(OutRoute).index("concentric"))

input_cache = wfft.KernelCache(CONCENTRIC_INPUT_CACHE_MAX_BYTES)
"""Input side of the residual BL-ASM per residual input (module docstring, "Input cache"); stored arrays read-only."""

_scratch_lock = threading.Lock()
_scratch: OrderedDict[tuple[int, int], list[np.ndarray]] = OrderedDict()  # free product buffers per shape, LRU first


def _g(t2):
    """``√(1 + t²) − 1`` without cancellation."""
    return t2 / (np.sqrt(1.0 + t2) + 1.0)


def reference_opl(u, v, ref_R: tuple[float, float]):
    """Reference OPL ``F`` (mm) on the plane, so that ``φ_ref = −k0·n·F`` (see module docstring)."""
    ru, rv = ref_R
    tu2 = (np.asarray(u) / ru) ** 2
    tv2 = (np.asarray(v) / rv) ** 2
    g, gu, gv = _g(tu2 + tv2), _g(tu2), _g(tv2)
    return 0.5 * ru * (g - gv + gu) + 0.5 * rv * (g + gv - gu)


def reference_phase(u, v, ref_R: tuple[float, float], k0_per_mm: float, n: float):
    """``sphere_exact`` reference phase (rad) at plane points (u, v) along the reference axes."""
    return -k0_per_mm * n * reference_opl(u, v, ref_R)


def _coords(shape: tuple[int, int], du: float, dv: float):
    ny, nx = shape
    u = (np.arange(nx) - nx // 2) * du
    v = (np.arange(ny) - ny // 2) * dv
    return u[None, :], v[:, None]


def _band_limit(n_pad: int, d_mm: float, wl_m_mm: float, z_mm: float) -> float:
    """Matsushima band limit (cycles/mm) for one axis of a padded grid."""
    df = 1.0 / (n_pad * d_mm)
    return 1.0 / (wl_m_mm * math.sqrt((2.0 * df * z_mm) ** 2 + 1.0))


def residual_kernel(shape, du, dv, wl_m_mm, zu, zv, limit):
    """Quadrant (``wave.fft`` bins 0..n//2) of the residual BL-ASM kernel on the padded ``shape`` grid, and
    the (u, v) band limits. The kernel depends on f_u², f_v² only (see ``_residual_asm``)."""
    nyp, nxp = shape
    a = 1.0 / wl_m_mm
    fu = wfft.freq_quadrant(nxp, du)[None, :]
    fv = wfft.freq_quadrant(nyp, dv)[:, None]
    f2 = fu**2 + fv**2
    prop = f2 < a * a
    root = np.sqrt(np.where(prop, a * a - f2, 0.0))
    phase = 2.0 * math.pi * (zu * fu**2 + zv * fv**2) / (a + root)
    h = np.where(prop, np.exp(1j * phase), 0.0)
    if limit:
        lu = _band_limit(nxp, du, wl_m_mm, zu)
        lv = _band_limit(nyp, dv, wl_m_mm, zv)
        h = h * ((np.abs(fu) <= lu) & (np.abs(fv) <= lv))
    else:
        lu = lv = math.inf
    return h, lu, lv


def _input_entry(res, du, dv, ref_R, pad, workers):
    """(input copy, forward spectrum of ``res`` zero padded ×``pad``, lit-pixel step of ``res``, sinθ_max)."""
    from optray.wave.propagators.pop4 import lit_phase_step  # pop4 imports this module

    ny, nx = res.shape
    nyp, nxp = ny * pad, nx * pad
    y0, x0 = nyp // 2 - ny // 2, nxp // 2 - nx // 2
    buf = np.zeros((nyp, nxp), np.complex128)
    buf[y0 : y0 + ny, x0 : x0 + nx] = res
    spec = sfft.fft2(buf, overwrite_x=True, workers=wfft.workers(workers))
    return res.copy(), spec, lit_phase_step(res), _sin_theta_max(res, du, dv, ref_R)


def _input_side(res, du, dv, ref_R, pad, workers):
    """``(spectrum, lit step, sinθ_max)`` of the residual input from ``input_cache`` (module docstring, "Input
    cache"): keyed by grid, radii, pad and a strided sample of ``res``; a key hit is used only when its stored input
    equals ``res`` exactly, otherwise the entry is built afresh (and not stored)."""
    flat = res.reshape(-1)
    sample = flat[:: max(1, flat.size // INPUT_KEY_SAMPLES)]
    key = ("concentric-input", res.shape, float(du), float(dv), *map(float, ref_R), pad, hash(sample.tobytes()))
    built = []

    def build():
        built.append(_input_entry(res, du, dv, ref_R, pad, workers))
        return built[0]

    entry = input_cache.get(key, build)
    if not (built and entry is built[0]) and not np.array_equal(entry[0], res):
        entry = _input_entry(res, du, dv, ref_R, pad, workers)
    return entry[1:]


def _plane_input_side(field: Field, pilot: PilotState, n: float, pad: int, workers):
    """``(shape, radii, θ, du, dv, spectrum, lit step, sinθ_max)`` of a ``plane`` input from ``input_cache``, keyed by
    the plane field (module docstring, "Input cache"); a key hit counts only when its stored ``u`` equals the field's
    exactly, otherwise the entry is built afresh (and not stored)."""
    u = np.asarray(field.u)
    flat = u.reshape(-1)
    sample = flat[:: max(1, flat.size // INPUT_KEY_SAMPLES)]
    key = (
        "concentric-plane-input", u.shape, str(u.dtype), float(field.dx), float(field.dy), float(field.s_mm),
        float(field.wl0_um), float(n), np.asarray(pilot.Q, np.complex128).tobytes(), float(pilot.s_mm),
        float(pilot.wl0_um), pad, hash(sample.tobytes()),
    )  # fmt: skip
    built = []

    def build():
        res, r1, theta, du, dv = _plane_residual(field, pilot, n)
        _, spec, lit, sin_theta = _input_entry(res, du, dv, r1, pad, workers)
        built.append((u.copy(), spec, lit, sin_theta, res.shape, r1, theta, du, dv))
        return built[0]

    entry = input_cache.get(key, build)
    if not (built and entry is built[0]) and not np.array_equal(entry[0], u):
        entry = (None, *build()[1:])
    _, spec, lit, sin_theta, shape, r1, theta, du, dv = entry
    return shape, r1, theta, du, dv, spec, lit, sin_theta


def _residual_asm(spec, shape, du, dv, wl0_mm, n, zu, zv, limit, workers):
    """BL-ASM of the residual envelope with per-axis distances (zu, zv) on a fixed grid, from the padded input
    spectrum ``spec`` (``_input_side``; left unchanged) of a residual of ``shape``.

    The envelope kernel ``exp(+i·2π·(z_u·f_u² + z_v·f_v²)/(a + √(a² − f²)))``, ``a = 1/λ_m``,
    is the D18 ASM kernel when z_u = z_v; evanescent components are removed. The kernel is cached in
    ``wave.fft.kernel_cache`` keyed (padded shape, du, dv, λ0, z_u, n, z_v, limit).
    """
    ny, nx = shape
    nyp, nxp = spec.shape
    y0, x0 = nyp // 2 - ny // 2, nxp // 2 - nx // 2
    key = wfft.kernel_key("concentric", (nyp, nxp), du, dv, wl0_mm, zu, n, float(zv), bool(limit))
    h, lu, lv = wfft.kernel_cache.get(key, lambda: residual_kernel((nyp, nxp), du, dv, wl0_mm / n, zu, zv, limit))
    prod = _take_scratch(spec.shape)
    try:
        wfft.apply_quadrant(spec, h, out=prod)  # writes every element of ``prod``
        out = sfft.ifft2(prod, overwrite_x=True, workers=wfft.workers(workers))
        crop = out[y0 : y0 + ny, x0 : x0 + nx].copy()  # out of the buffer before it goes back
    finally:
        _give_scratch(prod)
    return crop, lu, lv


def _take_scratch(shape: tuple[int, int]) -> np.ndarray:
    """A complex128 product buffer of ``shape`` for one call: a kept one, else a new one (module docstring)."""
    with _scratch_lock:
        free = _scratch.get(shape)
        if free:
            _scratch.move_to_end(shape)
            return free.pop()
    return np.empty(shape, np.complex128)


def _give_scratch(buf: np.ndarray) -> None:
    """Return a buffer its call no longer reads; at most ``SCRATCH_MAX_PER_SHAPE`` are kept per shape and
    ``CONCENTRIC_SCRATCH_MAX_BYTES`` in all (the least recently used shape is dropped first)."""
    with _scratch_lock:
        free = _scratch.setdefault(buf.shape, [])
        _scratch.move_to_end(buf.shape)
        if len(free) < SCRATCH_MAX_PER_SHAPE:
            free.append(buf)
        total = sum(b.nbytes for bufs in _scratch.values() for b in bufs)
        while total > CONCENTRIC_SCRATCH_MAX_BYTES:
            shape, bufs = next(iter(_scratch.items()))
            if bufs:
                total -= bufs.pop().nbytes
            if not bufs:
                del _scratch[shape]


@wfft.on_clear_caches
def clear_caches() -> None:
    """Empty ``input_cache`` and the free product buffers (run by ``wave.fft.clear_caches``)."""
    input_cache.clear()
    with _scratch_lock:
        _scratch.clear()


def _sin_theta_max(res, du, dv, ref_R) -> float:
    """Largest ray angle sinθ = |t|/√(1 + |t|²), t = (u/R_u, v/R_v), over the residual support."""
    inten = np.abs(res) ** 2
    peak = float(inten.max())
    if peak <= 0.0:
        return 0.0
    u, v = _coords(res.shape, du, dv)
    t2 = np.broadcast_to((u / ref_R[0]) ** 2 + (v / ref_R[1]) ** 2, res.shape)
    t2max = float(t2[inten > SUPPORT_REL_INTENSITY * peak].max())
    return math.sqrt(t2max / (1.0 + t2max))


def _rotation(theta: float) -> np.ndarray:
    """Columns are the principal axes e_u = (c, s), e_v = (−s, c) in frame x/y (D8)."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def _plane_residual(field: Field, pilot: PilotState, n: float):
    """Residual of a ``plane`` field against the pilot-centred exact reference.

    Returns ``(residual, (R_u, R_v), θ, du, dv)``; when θ ≠ 0 the residual is resampled onto a
    grid along the principal axes with spacing ``d = min(dx, dy)`` that covers the ellipse inscribed in
    the input window (half-axes ``a = nx·dx/2``, ``b = ny·dy/2``): ``n_u = 2⌈h_u/d⌉``, ``n_v = 2⌈h_v/d⌉``
    with ``h_u = √((a·cosθ)² + (b·sinθ)²)``, ``h_v = √((a·sinθ)² + (b·cosθ)²)`` (W5 P3b, arch-caustic D2:
    the input's pixel counts at the finer pitch dropped half of one axis when dy = 2·dx). A square input
    with dx = dy keeps its shape.
    """
    q = np.asarray(pilot.Q) + ((field.s_mm - pilot.s_mm) / n) * np.eye(2)
    here = PilotState(q, field.s_mm, n, pilot.wl0_um, pilot.frame)
    sw = here.s_waist_mm
    radii = (field.s_mm - sw[0], field.s_mm - sw[1])
    theta = here.axes_angle_rad
    if abs(radii[0] - radii[1]) <= RADIUS_ISOTROPY_REL * max(abs(radii[0]), abs(radii[1])):
        theta = 0.0
    c, s = math.cos(theta), math.sin(theta)
    x, y = _coords(field.u.shape, field.dx, field.dy)
    if theta == 0.0:  # (c·x + s·y, −s·x + c·y) is exactly (x, y): keep the 1-D broadcast coordinates
        phi = reference_phase(x, y, radii, field.k0_per_mm, n)
    else:
        phi = reference_phase(c * x + s * y, -s * x + c * y, radii, field.k0_per_mm, n)
    res = np.asarray(field.u, np.complex128) * np.exp(-1j * phi)
    if theta == 0.0:
        return res, radii, 0.0, field.dx, field.dy
    d = min(field.dx, field.dy)
    ny, nx = res.shape
    a, b = 0.5 * nx * field.dx, 0.5 * ny * field.dy
    h_u, h_v = math.hypot(c * a, s * b), math.hypot(s * a, c * b)
    shape = (2 * math.ceil(h_v / d - 1e-9), 2 * math.ceil(h_u / d - 1e-9))  # a square input keeps its shape
    uu, vv = _coords(shape, d, d)
    xs = c * uu - s * vv
    ys = s * uu + c * vv
    idx = [ys / field.dy + ny // 2, xs / field.dx + nx // 2]
    sample = {"order": RESAMPLE_ORDER, "mode": "constant", "cval": 0.0}
    rot = ndimage.map_coordinates(res.real, idx, **sample) + 1j * ndimage.map_coordinates(res.imag, idx, **sample)
    return rot, radii, theta, d, d


def _advance_frame(frame: Frame, ds: float, theta: float) -> Frame:
    """``frame.translated_along_z(ds)`` (F-asm-4), then local x/y rotated by θ about local z."""
    moved = frame.translated_along_z(ds)
    if theta == 0.0:
        return moved
    m = np.array(moved.matrix, dtype=float)
    x, y = m[:3, 0].copy(), m[:3, 1].copy()
    c, s = math.cos(theta), math.sin(theta)
    m[:3, 0] = c * x + s * y
    m[:3, 1] = -s * x + c * y
    return Frame(tuple(tuple(float(e) for e in row) for row in m))


@dataclass(frozen=True)
class ConcentricTransfer:
    """``Propagator`` for an ``out`` segment by concentric exact-sphere transfer.

    Accepts ``sphere_exact`` fields (radii ``ref_R`` along the field frame's x/y axes) and
    ``plane`` fields (radii ``R_i = s − s_waist_i`` and axes from the pilot). The output is
    ``sphere_exact`` with ``ref_R = R₁ + Δs`` on the scaled grid ``d·R₂/R₁``.

    ``pad`` is the residual-ASM zero padding (2 = linear convolution, 1 = circular); ``limit``
    applies the Matsushima band limit; ``workers=None`` defers to the scheduler (F-asm-8). Workers are
    capped by ``wave.fft.workers``, the residual kernel is cached in ``wave.fft.kernel_cache`` and the input side in
    ``input_cache`` (module docstring).
    """

    pad: int = 2
    limit: bool = True
    workers: int | None = None

    def __call__(self, field: Field, pilot: PilotState, ds: float, medium: Medium) -> PropResult:
        check_inputs(field, pilot, ds, medium)
        if self.pad not in (1, 2):
            raise ValueError(f"pad must be 1 or 2, got {self.pad}")
        n = medium.n
        cached = None  # a plane input's input side, residual included (module docstring, "Input cache")
        if field.representation == "sphere_exact":
            r1 = (float(field.ref_R[0]), float(field.ref_R[1]))
            res = np.asarray(field.u, np.complex128)
            theta, du, dv = 0.0, field.dx, field.dy
        elif field.representation == "plane" and ds != 0.0:
            shape, r1, theta, du, dv, *cached = _plane_input_side(field, pilot, n, self.pad, self.workers)
        elif field.representation == "plane":
            res, r1, theta, du, dv = _plane_residual(field, pilot, n)
        else:
            raise ValueError(f"concentric transfer needs 'sphere_exact' or 'plane', got {field.representation!r}")
        r2 = (r1[0] + ds, r1[1] + ds)
        for a, b in zip(r1, r2, strict=True):
            if not (math.isfinite(a) and a != 0.0 and a * b > 0.0):
                raise ValueError(
                    f"reference radius {a!r} -> {b!r}: must be finite and keep its sign "
                    "(the transfer cannot reach or cross the reference centre; use the Debye route)"
                )
        mu, mv = r2[0] / r1[0], r2[1] / r1[1]

        # I5 R3d N15: the shared lit-pixel step (|u| ≥ 0.1·max) against 3π/4; over |u|² > 1e-4·peak a sign-flipping
        # rim read π (LA1131 w 5 past the focus: 3.00 rad, lit 1.10). pop4 imports this module, so import here.
        from optray.wave.propagators.pop4 import MEASURED_STEP_LIMIT, lit_phase_step

        if ds == 0.0:
            out, lu, lv = res.copy(), math.inf, math.inf
            lit_in, sin_theta = lit_phase_step(res), _sin_theta_max(res, du, dv, r1)
        else:
            if cached is None:
                spec, lit_in, sin_theta = _input_side(res, du, dv, r1, self.pad, self.workers)
                shape = res.shape
            else:
                spec, lit_in, sin_theta = cached
            wcancel.poll()  # between the input FFT and the residual ASM (I6 R2; reads the token only)
            out, lu, lv = _residual_asm(
                spec, shape, du, dv, field.wl0_mm, n, ds / mu, ds / mv, self.limit, self.workers
            )
        out /= math.sqrt(mu * mv)
        dx2, dy2 = du * mu, dv * mv

        u_in = res if field.representation == "sphere_exact" else np.asarray(field.u, np.complex128)
        p_in = float(np.vdot(u_in, u_in).real) * field.dx * field.dy
        p_out = float(np.vdot(out, out).real) * dx2 * dy2
        energy_ratio = p_out / p_in if p_in > 0.0 else 1.0
        nyquist_ratio = max(lit_in, lit_phase_step(out)) / MEASURED_STEP_LIMIT

        warnings: list[WaveWarning] = []
        if nyquist_ratio > 1.0:
            warnings.append(
                (
                    "nyquist",
                    f"동심 전달 잔여 위상 Nyquist 위반: 화소당 최대 {nyquist_ratio * MEASURED_STEP_LIMIT:.2f} rad "
                    "> 3π/4 (소자 단위 a2 대체 필요)",
                )
            )

        frame = _advance_frame(field.frame, ds, theta)
        new_field = Field(
            u=out.astype(FIELD_DTYPE),
            dx=dx2,
            dy=dy2,
            wl0_um=field.wl0_um,
            n=n,
            s_mm=field.s_mm + ds,
            representation="sphere_exact",
            ref_Q=None,
            ref_R=r2,
            frame=frame,
        )
        q = np.asarray(pilot.Q) + (ds / n) * np.eye(2)
        if theta != 0.0:
            rot = _rotation(theta)
            q = rot.T @ q @ rot
        pilot_frame = _advance_frame(pilot.frame, ds, theta)
        new_pilot = PilotState(q, pilot.s_mm + ds, n, pilot.wl0_um, pilot_frame)
        diagnostics = {
            "route": _ROUTE,
            "energy_ratio": energy_ratio,
            "theta_max_rad": math.asin(sin_theta),
            "eps_F_rad": fresnel_eps_rad(n, field.wl0_um, ds, math.asin(sin_theta)),
            "nyquist_ratio": nyquist_ratio,
            "band_limit_fx_per_mm": lu,
            "band_limit_fy_per_mm": lv,
            "nyquist_fx_per_mm": 0.5 / dx2,
            "nyquist_fy_per_mm": 0.5 / dy2,
            "pad": float(self.pad),
        }
        return make_result(new_field, new_pilot, pilot, ds, diagnostics, warnings)


concentric = ConcentricTransfer()
"""Default concentric transfer (2× padding, band limit on, ambient FFT workers)."""
