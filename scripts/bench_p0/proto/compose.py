"""Detector-point sum of the arms: plan §3.3 lines 205-235, 266-272, L2 and L3 at 283-284 (lane sheet p0-compose).

Arms are never added as ``Field``s (contract rule, ``wave_types.py:39-41``). Each arm is evaluated at the detector's
points and the complex128 arrays are added:

    ``U_a(P; σ) = c_a(σ) · √cos θ_a · û_a(ξ′, η′) · exp(−i·2πσ·[n·G_a(ξ, η, ζ) + OPL_a(σ)])``

Lengths are mm in ``Field``, ``Detector`` and ``opl_mm``. The LUT works in µm, like ``sampling``. Interface toward the
bridge: a contract ``Field`` plus one f64 ``opl_mm``, the chief OPL from the common reference to the origin of
``Field.frame``. Nothing else from the bridge is needed.

Building blocks
    ``Detector(frame, nx, ny, dx, dy)``: pixel ``(j, i)`` sits at ``((i − nx//2)·dx, (j − ny//2)·dy, 0)`` in ``frame``.
    ``Arm(field, opl_mm, coeff=1)``: ``coeff`` is ``c_a`` (split and Fresnel product; an ideal splitter is ``r = i√R``,
    ``t = √T``). ``pupil_dc`` fields are refused (the pipeline never gives them, ``pipeline.py:184``).

    ``evaluate_arm(arm, det, order=3, cache=None, ...)`` returns ``ArmAtDetector``: ``amp`` (``√cos θ · ray scale · û``,
    no ``coeff``), ``g_mm``, ``opl_mm``, ``n``, ``coeff``, ``warnings``, and the methods ``.u(sigma_per_um=None,
    opl_mm=None)`` (the complex128 ``U_a``; ``.u(sigma, opl)`` is how L1 runs a dense σ on a coarse envelope; for a
    σ-dependent ``c_a`` use ``dataclasses.replace(at, coeff=...)``, which copies no array), ``.intensity()``,
    ``.path_mm()`` (``n·G + OPL``). ``opd_map(a, b)`` is the pixel map ``Δ_ab = n_a·G_a − n_b·G_b`` in mm, without
    ``OPL_ab``, and ``pair_mutual(a, b)`` is ``U_a·U_b*``.

    ``compose(arms, det, ...)`` is the one-wavelength, one-emitter sum: ``Composition`` with ``intensity``,
    ``arm_intensity``, ``mutual[(a, b)]`` (a < b), ``opd_mm[(a, b)]`` (with ``OPL_ab``), ``warnings``.
    ``MutualSum(n_arms, shape)`` accumulates ``Σ_c w_c Σ_σ w_σ`` from ``.add(arms_at, weight, windows=None)``.
    ``windows`` maps a pair to its keep mask (``sampling.window_mask``). ``.add_terms`` takes arm intensities and mutual
    maps made elsewhere (L3). Its ``.intensity`` is ``Σ I_a + 2 Re Σ M_ab``.

Representations of ``û`` and ``G_a`` (``reference_path``; ``r = (ξ, η)``, ``z = ζ/n``)
    - ``plane``: ``G = ζ``, ``ξ′ = ξ``.
    - ``sphere_quad``: ``G = ½·rᵀ Re[(ref_Q + z·I)⁻¹] r / n + ζ``. ``quad_ray_map=True`` (default) also follows the rays
      of the reference: ``r′ = (I + z·C)⁻¹ r``, amplitude ``1/√|det(I + z·C)|``, ``C = Re(ref_Q⁻¹)``.
    - ``sphere_exact``: ``G = F(R_x + ζ, R_y + ζ) + ζ`` with ``F`` of ``sphere_exact_phase``, ``ξ′ = ξ·R/(R + ζ)`` per
      axis and amplitude ``√|R_x R_y / ((R_x + ζ)(R_y + ζ))|``.

    **Difference from plan line 218** (it says ``ξ′ = ξ`` for ``sphere_quad`` and gives no amplitude factor): without
    them a tilted detector has a beam-size and amplitude error of first order in ``ζ/R``, measured in ``test_compose``.
    The pipeline's own concentric step carries the same factor (``concentric.py:14-16``). ``quad_ray_map=False`` and
    ``ray_amplitude=False`` restore the plan's text for that comparison.

    Pixels with ``R + ζ = 0`` go down the ``plane`` path with warning ``near_caustic`` (``sphere_exact_phase`` would
    raise, ``wave_types.py:346``). A pixel past the reference centre also warns ``near_caustic``: geometry continues
    there but the Gouy jump is not included.

Residual over ζ (plan line 231)
    ``eps_zeta(field, zeta_max)`` is ``k0·n·ζ_max·θ_res²/2``, with ``θ_res`` from ``residual_theta``: the largest
    spectral frequency above ``1e-4`` of the peak power (phase gradients alone would call a waist 0). Above ``0.05`` rad
    ``evaluate_arm`` propagates the residual by BL-ASM (Talanov distance ``ζ·R/(R + ζ)`` for the sphere references) to ζ
    planes spaced by that criterion, and each pixel blends its two planes linearly: picking the nearest plane, as the
    plan could be read, is no better than no ASM at all at the bright centre (``test_compose``). More than 8 segments
    warn ``fringe_tilt_steep``. ``theta_res=`` skips the FFT when the caller knows the value; a ζ too small to matter
    for any residual the grid can hold skips it as well.

Interpolation of the residual
    ``û`` holds up to the plan's limit of 4 px per cycle (``k·α_max·dx ≤ π/2``), where a plain cubic convolution loses
    about 9 % rel L2. So ``evaluate_arm`` removes the intensity-weighted mean slope first (``residual_tilt``, per field,
    ``tilt_per_mm=`` skips the estimate) and restores it exactly at the detector point, and the kernel is the cubic
    B-spline with prefilter. ``test_compose`` pins rel L2 on the lit pixels: a pure tilt at 4 px per cycle under 1e-6
    (no removal 1.9 %, bilinear 21 %), a curved residual at 8 px per cycle at r = w under 1.5e-3. A curved residual near
    the limit stays the kernel's real limit: 2.3 % at 4 px per cycle.

L2
    ``InterpMap(shape, dx, dy, xi, eta, order=3)``, ``.apply(u)``: 0 outside the field's window. ``InterpCache`` holds
    them per (grid, frame, reference, detector, order), with ``.hits`` and ``.misses``: a frame that moves with the
    wavelength gets a new map by construction. Pass one ``cache=`` to ``evaluate_arm`` across replays.

L3
    ``CarrierFreeLUT(sigma, weight, sigma0, step_um, delta_min_um, delta_max_um, opl_ab_um=, coeff_ab=, order=1)``.
    ``lut(delta_um)`` is ``Γ(Δ) = Σ_σ w c_a c_b* exp(−i2πσ(OPL_ab(σ) + Δ))``, the carrier ``exp(−i2πσ₀Δ)`` exact and the
    envelope ``Γ̃`` (``lut.envelope``) interpolated. 0 outside the table. Make one per ``N_env`` node with the node's
    share of the weights (``hat_weights``), and ``lut_mutual(a, b, lut)`` per node. ``opd_excursion_rad`` feeds
    ``sampling.lut_nodes_decision``.

Nyquist
    ``nyquist_check(emitters, det, sigma_max_per_um=None)`` with ``emitters`` a list of arm lists (centre and the four
    corners, plan line 271) returns ``NyquistReport``. ``promote_detector(det, report)`` doubles the grid up to
    ``GRID_N_MAX``; a report that cannot be met there warns ``fringe_aliased``. The reference slope is a central
    difference of the unfolded f64 ``n·G`` (no folding, analytic slopes are matched in ``test_compose``).

Warning codes
    ``near_caustic``, ``fringe_tilt_steep``, ``fringe_aliased``, ``zeta_asm_astigmatic`` (a twisted ``ref_Q`` over the
    ASM route uses the mean curvature; not verified).

Threads
    Row-wise work goes through ``wave.fft.map_rows``, so ``common.cpu_slots(n)`` and the job's budget of 4 + 4 limit it.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage
from scipy.interpolate import CubicSpline

from optray.contracts.optics_types import Frame
from optray.contracts.wave_types import FIELD_DTYPE, GRID_N_MAX, NYQUIST_GRADIENT_LIMIT, Field
from optray.wave import fft as wfft
from optray.wave.propagators.concentric import residual_kernel

EPS_ZETA_RAD = 0.05  # plan line 231
MAX_ZETA_SEGMENTS = 8  # above this: fringe_tilt_steep
ZETA_SEGMENT_CAP = 32  # each plane is an FFT pair; past this the error grows, and fringe_tilt_steep is already on
TILT_MIN_RAD_PER_PX = 0.1  # a smaller mean slope stays in the interpolated residual (cubic error below 3e-7)
SPECTRUM_SUPPORT_REL = 1e-4  # residual_theta ignores spectral power below this × peak
CAUSTIC_TOL_MM = 1e-9  # |R + ζ| at or below this takes the plane path
LIT_REL = 1e-3  # plan line 268
NYQUIST_EVAL = 33  # plan line 271
LUT_MAX_POINTS = 2**24  # 256 MB of complex128
INTERP_CACHE_MAX_BYTES = 512 * 2**20


@dataclass(frozen=True)
class Detector:
    frame: Frame
    nx: int
    ny: int
    dx: float
    dy: float

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    def axes_xy(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return (np.arange(self.nx) - self.nx // 2) * self.dx, (np.arange(self.ny) - self.ny // 2) * self.dy


@dataclass(frozen=True, eq=False)
class Arm:
    field: Field
    opl_mm: float
    coeff: complex = 1.0


def _rotation_origin(frame: Frame) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    matrix = np.asarray(frame.matrix, dtype=np.float64)
    return matrix[:3, :3], matrix[:3, 3]


def frame_coordinates(
    frame: Frame, det: Detector, xs: NDArray[np.float64] | None = None, ys: NDArray[np.float64] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """``(ξ, η, ζ)`` of the detector points in ``frame`` (f64, ``ny × nx`` by default) and ``cos θ``, θ between the
    frame's z axis (the chief ray) and the detector normal."""
    rot, origin = _rotation_origin(frame)
    d_rot, d_origin = _rotation_origin(det.frame)
    x_axis, y_axis = det.axes_xy() if xs is None and ys is None else (xs, ys)
    offset = rot.T @ (d_origin - origin)
    along_x = rot.T @ d_rot[:, 0]
    along_y = rot.T @ d_rot[:, 1]
    gx, gy = x_axis[None, :], y_axis[:, None]
    xi = offset[0] + along_x[0] * gx + along_y[0] * gy
    eta = offset[1] + along_x[1] * gx + along_y[1] * gy
    zeta = offset[2] + along_x[2] * gx + along_y[2] * gy
    return xi, eta, zeta, abs(float(rot[:, 2] @ d_rot[:, 2]))


def _g(t2: NDArray[np.float64]) -> NDArray[np.float64]:
    return t2 / (np.sqrt(1.0 + t2) + 1.0)


def _sphere_f(x, y, rx, ry) -> NDArray[np.float64]:
    """``F`` of ``sphere_exact_phase`` with array radii; infinite radii give their limit, 0."""
    tx2 = np.where(np.isinf(rx), 0.0, (x / np.where(np.isinf(rx), 1.0, rx)) ** 2)
    ty2 = np.where(np.isinf(ry), 0.0, (y / np.where(np.isinf(ry), 1.0, ry)) ** 2)
    gt, gx, gy = _g(tx2 + ty2), _g(tx2), _g(ty2)
    fx = np.where(np.isinf(rx), 0.0, 0.5 * np.where(np.isinf(rx), 0.0, rx) * (gt - gy + gx))
    fy = np.where(np.isinf(ry), 0.0, 0.5 * np.where(np.isinf(ry), 0.0, ry) * (gt + gy - gx))
    return fx + fy


@dataclass(frozen=True, eq=False)
class RefPath:
    """``G`` and the residual sample positions of one representation; ``scale`` is the ray map's amplitude factor."""

    g_mm: NDArray[np.float64]
    xi: NDArray[np.float64]
    eta: NDArray[np.float64]
    scale: NDArray[np.float64] | float
    warnings: tuple[str, ...] = ()


def _quad_c(field_in: Field) -> NDArray[np.float64]:
    c = np.linalg.inv(np.asarray(field_in.ref_Q)).real
    return 0.5 * (c + c.T)


def reference_path(
    field_in: Field,
    xi: NDArray[np.float64],
    eta: NDArray[np.float64],
    zeta: NDArray[np.float64],
    *,
    quad_ray_map: bool = True,
    ray_amplitude: bool = True,
    real_reference: bool = False,
) -> RefPath:
    """See the module docstring. ``real_reference`` is the ASM route's ``sphere_quad`` reference: the real curvature
    ``C`` carried by rays, because there the propagated residual holds the diffraction that ``Im(ref_Q)`` adds to G."""
    rep = field_in.representation
    n = field_in.n
    if rep == "plane":
        return RefPath(zeta, xi, eta, 1.0)
    if rep == "sphere_quad":
        z = zeta / n
        c = _quad_c(field_in)
        one_c00, one_c11 = 1.0 + z * c[0, 0], 1.0 + z * c[1, 1]
        det_m = one_c00 * one_c11 - (z * c[0, 1]) ** 2
        if real_reference:
            caustic = np.abs(det_m) <= CAUSTIC_TOL_MM
            safe = np.where(caustic, 1.0, det_m)
            xp = (one_c11 * xi - z * c[0, 1] * eta) / safe
            yp = (one_c00 * eta - z * c[0, 1] * xi) / safe
            g = 0.5 * (xp * (c[0, 0] * xi + c[0, 1] * eta) + yp * (c[0, 1] * xi + c[1, 1] * eta)) / n + zeta
        else:
            q = np.asarray(field_in.ref_Q)
            a, b, c10, d = q[0, 0], q[0, 1], q[1, 0], q[1, 1]
            det_q = (a + z) * (d + z) - b * c10
            caustic = np.abs(det_q) <= CAUSTIC_TOL_MM
            safe = np.where(caustic, 1.0, det_q)
            quad = ((d + z) * xi * xi - (b + c10) * xi * eta + (a + z) * eta * eta) / safe
            g = 0.5 * quad.real / n + zeta
        g = np.where(caustic, zeta, g)
        warn = ("near_caustic",) if np.any(caustic) else ()
        if not quad_ray_map:
            return RefPath(g, xi, eta, 1.0, warn)
        near = np.abs(det_m) <= CAUSTIC_TOL_MM
        safe_m = np.where(near, 1.0, det_m)
        xi_p = np.where(near, xi, (one_c11 * xi - z * c[0, 1] * eta) / safe_m)
        eta_p = np.where(near, eta, (one_c00 * eta - z * c[0, 1] * xi) / safe_m)
        scale = 1.0 if not ray_amplitude else np.where(near, 1.0, 1.0 / np.sqrt(np.abs(safe_m)))
        c_low, c_high = np.linalg.eigvalsh(c)
        if np.any(near) or np.any(1.0 + np.minimum(z * c_low, z * c_high) < 0.0):  # one axis is past its real centre
            warn = ("near_caustic",)
        return RefPath(g, xi_p, eta_p, scale, warn)
    if rep == "sphere_exact":
        rx, ry = field_in.ref_R
        rho_x = rx + zeta
        rho_y = ry + zeta
        caustic = (np.abs(rho_x) <= CAUSTIC_TOL_MM) | (np.abs(rho_y) <= CAUSTIC_TOL_MM)
        safe_x = np.where(caustic, np.inf, rho_x)
        safe_y = np.where(caustic, np.inf, rho_y)
        g = np.where(caustic, zeta, _sphere_f(xi, eta, safe_x, safe_y) + zeta)
        ratio_x = 1.0 if math.isinf(rx) else rx / np.where(caustic, rx, rho_x)
        ratio_y = 1.0 if math.isinf(ry) else ry / np.where(caustic, ry, rho_y)
        warn = (
            ("near_caustic",)
            if np.any(caustic) or np.any(np.asarray(ratio_x) < 0.0) or np.any(np.asarray(ratio_y) < 0.0)
            else ()
        )
        scale = 1.0 if not ray_amplitude else np.sqrt(np.abs(ratio_x * ratio_y))
        return RefPath(g, xi * ratio_x, eta * ratio_y, scale, warn)
    raise ValueError(f"compose does not take {rep!r} fields (pipeline.py:184 never gives them)")


class InterpMap:
    """L2: per-pixel weights from a field grid to arbitrary points, reusable for any ``u`` on that grid.

    ``order=3`` is the cubic B-spline with its prefilter in ``apply``, ``order=1`` bilinear. A point outside the sample
    range is 0 (plan line 218: 창 밖 0)."""

    def __init__(
        self,
        shape: tuple[int, int],
        dx: float,
        dy: float,
        xi: NDArray[np.float64],
        eta: NDArray[np.float64],
        order: int = 3,
    ) -> None:
        if order not in (1, 3):
            raise ValueError(f"InterpMap order must be 1 or 3, got {order}")
        self.shape = shape
        self.order = order
        ny, nx = shape
        xi, eta = np.broadcast_arrays(xi, eta)
        fx = xi / dx + nx // 2
        fy = eta / dy + ny // 2
        self.inside = (fx >= 0.0) & (fx <= nx - 1) & (fy >= 0.0) & (fy <= ny - 1)
        ix = np.floor(np.where(self.inside, fx, 0.0))
        iy = np.floor(np.where(self.inside, fy, 0.0))
        self.wx = _weights(np.where(self.inside, fx - ix, 0.0), order)
        self.wy = _weights(np.where(self.inside, fy - iy, 0.0), order)
        self.taps = 4 if order == 3 else 2
        first = 1 if order == 3 else 0  # tap 0 sits this many samples before the floor
        self.pad = first + 1
        self.stride = nx + 2 * self.pad
        self.base = ((iy.astype(np.int64) + self.pad - first) * self.stride + ix.astype(np.int64)
                     + self.pad - first).astype(np.int32)  # fmt: skip

    @property
    def nbytes(self) -> int:
        return self.wx.nbytes + self.wy.nbytes + self.base.nbytes + self.inside.nbytes

    def apply(self, u: ArrayLike) -> NDArray[np.complex64]:
        """The field ``u`` (shape ``self.shape``) at the map's points."""
        src = np.asarray(u, dtype=FIELD_DTYPE)
        if src.shape != self.shape:
            raise ValueError(f"InterpMap for shape {self.shape} got {src.shape}")
        if self.order == 3:
            coeff = np.empty(src.shape, FIELD_DTYPE)
            coeff.real = ndimage.spline_filter(src.real, order=3, mode="mirror", output=np.float32)
            coeff.imag = ndimage.spline_filter(src.imag, order=3, mode="mirror", output=np.float32)
        else:
            coeff = src
        flat = np.pad(coeff, self.pad, mode="reflect").ravel()  # the mirror the prefilter assumes
        out = np.zeros(self.base.shape, FIELD_DTYPE)

        def fill(r: slice) -> None:  # elementwise, so a block's thread does not change a bit (wave.fft.map_rows)
            base, wx, wy = self.base[r], self.wx[:, r], self.wy[:, r]
            for q in range(self.taps):
                row = wx[0] * flat.take(base + q * self.stride)
                for tap in range(1, self.taps):
                    row += wx[tap] * flat.take(base + q * self.stride + tap)
                out[r] += wy[q] * row

        wfft.map_rows(out.shape[0], fill)
        out[~self.inside] = 0.0
        return out


def _weights(t: NDArray[np.float64], order: int) -> NDArray[np.float32]:
    if order == 1:
        return np.stack([1.0 - t, t]).astype(np.float32)
    t2, t3 = t * t, t * t * t
    return np.stack(
        [
            (1.0 - t) ** 3 / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0,
        ]
    ).astype(np.float32)


class InterpCache:
    """L2's reuse: same grid, frame, reference, detector and order means the same weights (plan line 283)."""

    def __init__(self, max_bytes: int = INTERP_CACHE_MAX_BYTES) -> None:
        self.max_bytes = max_bytes
        self.hits = 0
        self.misses = 0
        self._maps: OrderedDict[tuple, InterpMap] = OrderedDict()

    def get(self, key: tuple, make) -> InterpMap:
        found = self._maps.get(key)
        if found is not None:
            self.hits += 1
            self._maps.move_to_end(key)
            return found
        self.misses += 1
        built = make()
        self._maps[key] = built
        while sum(m.nbytes for m in self._maps.values()) > self.max_bytes and len(self._maps) > 1:
            self._maps.popitem(last=False)
        return built


def _map_key(field_in: Field, det: Detector, order: int, quad_ray_map: bool) -> tuple:
    ref = field_in.ref_R if field_in.representation == "sphere_exact" else None
    q = None
    if field_in.representation == "sphere_quad" and quad_ray_map:
        q = _quad_c(field_in).tobytes()
    return (
        field_in.u.shape, field_in.dx, field_in.dy, field_in.frame, field_in.representation, ref, q,
        field_in.n if q is not None else None, det, order,
    )  # fmt: skip


def residual_theta(field_in: Field, *, support_rel: float = SPECTRUM_SUPPORT_REL) -> float:
    """Largest residual ray angle (rad, ``λ_m·f_max``) where the angular power exceeds ``support_rel`` × its peak."""
    spec = wfft.fft2(np.asarray(field_in.u))
    power = spec.real * spec.real + spec.imag * spec.imag
    peak = float(power.max())
    if peak <= 0.0:
        return 0.0
    ny, nx = field_in.u.shape
    fx = np.fft.fftfreq(nx, field_in.dx)[None, :]
    fy = np.fft.fftfreq(ny, field_in.dy)[:, None]
    f2 = (fx * fx + fy * fy)[power >= support_rel * peak]
    return float(field_in.wl0_mm / field_in.n * math.sqrt(float(f2.max())))


def eps_zeta(field_in: Field, zeta_max_mm: float, theta_res: float | None = None) -> float:
    """``k0·n·ζ_max·θ_res²/2`` (rad, plan line 231)."""
    theta = residual_theta(field_in) if theta_res is None else theta_res
    return field_in.k0_per_mm * field_in.n * abs(zeta_max_mm) * theta * theta / 2.0


def zeta_nodes(
    zeta_min: float, zeta_max: float, k0_n: float, theta: float, eps_rad: float = EPS_ZETA_RAD
) -> NDArray[np.float64]:
    """ζ planes of the ASM route: spaced ``2h`` with ``ε_ζ(h) = eps_rad``; the pixels between two planes blend
    linearly."""
    half = math.inf if theta <= 0.0 else eps_rad / (k0_n * theta * theta / 2.0)
    if zeta_max - zeta_min <= 0.02 * half:  # one plane: a parallel detector, up to rounding in its frame
        return np.array([0.5 * (zeta_min + zeta_max)])
    segments = max(1, math.ceil((zeta_max - zeta_min) / (2.0 * half)))
    return np.linspace(zeta_min, zeta_max, min(segments, ZETA_SEGMENT_CAP) + 1)


def _residual_asm(u: NDArray[np.complex64], dx: float, dy: float, wl_m_mm: float, zx: float, zy: float) -> NDArray:
    """BL-ASM of the residual over per-axis distances on the same grid, padded ×2 (``concentric.residual_kernel``)."""
    ny, nx = u.shape
    nyp, nxp = 2 * ny, 2 * nx
    y0, x0 = nyp // 2 - ny // 2, nxp // 2 - nx // 2
    buf = np.zeros((nyp, nxp), FIELD_DTYPE)
    buf[y0 : y0 + ny, x0 : x0 + nx] = u
    spec = wfft.fft2(buf, overwrite_x=True)
    kernel, _, _ = residual_kernel((nyp, nxp), dx, dy, wl_m_mm, zx, zy, True)
    wfft.apply_quadrant(spec, kernel)
    out = wfft.ifft2(spec, overwrite_x=True)
    return out[y0 : y0 + ny, x0 : x0 + nx].astype(FIELD_DTYPE)


def _talanov_distances(field_in: Field, zeta_k: float) -> tuple[float, float, tuple[str, ...]]:
    """``ζ/M`` per axis with ``M = 1 + ζ/R``; on the reference's centre itself (M = 0) the plain ζ, as the plane path
    does."""

    def scaled(magnification: float) -> float:
        return zeta_k if abs(magnification) <= CAUSTIC_TOL_MM else zeta_k / magnification

    rep = field_in.representation
    if rep == "plane":
        return zeta_k, zeta_k, ()
    if rep == "sphere_exact":
        rx, ry = field_in.ref_R
        return scaled(1.0 + zeta_k / rx), scaled(1.0 + zeta_k / ry), ()  # an infinite radius gives ζ
    z = zeta_k / field_in.n
    c = _quad_c(field_in)
    if c[0, 1] != 0.0:
        mean = scaled(1.0 + z * 0.5 * (c[0, 0] + c[1, 1]))
        return mean, mean, ("zeta_asm_astigmatic",)
    return scaled(1.0 + z * c[0, 0]), scaled(1.0 + z * c[1, 1]), ()


@dataclass(frozen=True, eq=False)
class ArmAtDetector:
    amp: NDArray[np.complex64]  # √cos θ · ray scale · û, without coeff
    g_mm: NDArray[np.float64]
    n: float
    wl0_um: float
    opl_mm: float
    coeff: complex = 1.0
    warnings: tuple[str, ...] = ()
    n_segments: int = 0  # ζ segments of the ASM route; 0 = none needed

    def path_mm(self, opl_mm: float | None = None) -> NDArray[np.float64]:
        return self.n * self.g_mm + (self.opl_mm if opl_mm is None else opl_mm)

    def u(self, sigma_per_um: float | None = None, opl_mm: float | None = None) -> NDArray[np.complex128]:
        """``U_a`` at this wavelength, or at ``sigma_per_um`` over this envelope (L1)."""
        k = 2.0 * math.pi * (1e3 / self.wl0_um if sigma_per_um is None else 1e3 * sigma_per_um)
        path = self.path_mm(opl_mm)
        out = np.empty(path.shape, np.complex128)

        def fill(r: slice) -> None:
            out[r] = self.coeff * self.amp[r] * np.exp(-1j * k * path[r])

        wfft.map_rows(path.shape[0], fill)
        return out

    def intensity(self) -> NDArray[np.float64]:
        c2 = abs(self.coeff) ** 2
        return c2 * (self.amp.real.astype(np.float64) ** 2 + self.amp.imag.astype(np.float64) ** 2)


def residual_tilt(field_in: Field) -> tuple[float, float]:
    """Intensity-weighted mean phase slope of the residual in cycles per mm, from products of neighbours (no folding
    below π per pixel)."""
    u = np.asarray(field_in.u)
    fx = float(np.angle(np.sum(u[:, 1:] * np.conj(u[:, :-1])))) / (2.0 * math.pi * field_in.dx)
    fy = float(np.angle(np.sum(u[1:, :] * np.conj(u[:-1, :])))) / (2.0 * math.pi * field_in.dy)
    return fx, fy


def _interpolate(
    interp: InterpMap, u: NDArray[np.complex64], f: Field, path: RefPath, tilt: tuple[float, float]
) -> NDArray[np.complex64]:
    """``û`` at the path's points, carrying the mean slope analytically when it is worth the two products."""
    fx, fy = tilt
    if 2.0 * math.pi * max(abs(fx) * f.dx, abs(fy) * f.dy) <= TILT_MIN_RAD_PER_PX:
        return interp.apply(u)
    ny, nx = u.shape
    ex = np.exp(-2j * np.pi * fx * f.dx * (np.arange(nx) - nx // 2))
    ey = np.exp(-2j * np.pi * fy * f.dy * (np.arange(ny) - ny // 2))
    flat = u * (ey[:, None] * ex[None, :]).astype(FIELD_DTYPE)
    back = np.exp(2j * np.pi * (fx * path.xi + fy * path.eta)).astype(FIELD_DTYPE)
    return interp.apply(flat) * back


def evaluate_arm(
    arm: Arm,
    det: Detector,
    *,
    order: int = 3,
    cache: InterpCache | None = None,
    theta_res: float | None = None,
    tilt_per_mm: tuple[float, float] | None = None,
    eps_rad: float = EPS_ZETA_RAD,
    quad_ray_map: bool = True,
    ray_amplitude: bool = True,
    use_cos: bool = True,
) -> ArmAtDetector:
    """One arm at the detector's points (see the module docstring). ``use_cos=False``, ``tilt_per_mm=(0, 0)`` and a huge
    ``eps_rad`` switch parts off for the planted-defect tests; ``theta_res`` and ``tilt_per_mm`` skip their
    estimates."""
    f = arm.field
    xi, eta, zeta, cos_theta = frame_coordinates(f.frame, det)
    zeta_low, zeta_high = float(zeta.min()), float(zeta.max())
    zeta_abs = max(abs(zeta_low), abs(zeta_high))
    theta = theta_res
    route_asm = False
    # A small ζ passes for any residual the grid can hold, without the FFT of residual_theta.
    theta_grid = f.wl0_mm / f.n * math.hypot(0.5 / f.dx, 0.5 / f.dy)
    if zeta_abs > 0.0 and eps_zeta(f, zeta_abs, theta_grid if theta is None else theta) > eps_rad:
        theta = residual_theta(f) if theta is None else theta
        route_asm = eps_zeta(f, zeta_abs, theta) > eps_rad
    path = reference_path(
        f, xi, eta, zeta, quad_ray_map=quad_ray_map, ray_amplitude=ray_amplitude, real_reference=route_asm
    )
    warnings = list(path.warnings)

    def make_map() -> InterpMap:
        return InterpMap(f.u.shape, f.dx, f.dy, path.xi, path.eta, order)

    interp = make_map() if cache is None else cache.get(_map_key(f, det, order, quad_ray_map), make_map)
    tilt = residual_tilt(f) if tilt_per_mm is None else tilt_per_mm
    n_segments = 0
    if not route_asm:
        residual = _interpolate(interp, f.u, f, path, tilt)
    else:
        nodes = zeta_nodes(zeta_low, zeta_high, f.k0_per_mm * f.n, theta, eps_rad)
        n_segments = max(1, nodes.size - 1)
        if n_segments > MAX_ZETA_SEGMENTS:
            warnings.append("fringe_tilt_steep")

        def part_at(node: float) -> NDArray[np.complex64]:
            zx, zy, note = _talanov_distances(f, node)
            warnings.extend(note)
            return _interpolate(interp, _residual_asm(f.u, f.dx, f.dy, f.wl0_mm / f.n, zx, zy), f, path, tilt)

        residual = part_at(float(nodes[0]))
        if nodes.size > 1:
            position = (zeta - nodes[0]) / (nodes[1] - nodes[0])
            segment = np.clip(np.floor(position), 0, nodes.size - 2)
            t = (position - segment).astype(np.float32)
            left = residual
            blended = np.zeros(zeta.shape, FIELD_DTYPE)
            for k in range(nodes.size - 1):
                right = part_at(float(nodes[k + 1]))
                mask = segment == k
                blended[mask] = ((1.0 - t) * left + t * right)[mask]
                left = right
            residual = blended
    obliquity = math.sqrt(cos_theta) if use_cos else 1.0
    amp = (obliquity * np.asarray(path.scale, dtype=np.float32) * residual).astype(FIELD_DTYPE)
    unique = tuple(dict.fromkeys(warnings))
    return ArmAtDetector(amp, path.g_mm, f.n, f.wl0_um, float(arm.opl_mm), arm.coeff, unique, n_segments)


def opd_map(a: ArmAtDetector, b: ArmAtDetector) -> NDArray[np.float64]:
    """Pixel map of the geometric OPD ``Δ_ab = n_a·G_a − n_b·G_b`` in mm, without ``OPL_ab`` (plan line 235)."""
    return a.n * a.g_mm - b.n * b.g_mm


def pair_mutual(
    a: ArmAtDetector,
    b: ArmAtDetector,
    *,
    sigma_per_um: float | None = None,
    opl_a_mm: float | None = None,
    opl_b_mm: float | None = None,
) -> NDArray[np.complex128]:
    """``U_a·U_b*``, from the path difference (fewer rounding steps than two products)."""
    k = 2.0 * math.pi * (1e3 / a.wl0_um if sigma_per_um is None else 1e3 * sigma_per_um)
    opl_ab = (a.opl_mm if opl_a_mm is None else opl_a_mm) - (b.opl_mm if opl_b_mm is None else opl_b_mm)
    delta = opd_map(a, b) + opl_ab
    product = a.coeff * np.conj(b.coeff)
    out = np.empty(delta.shape, np.complex128)

    def fill(r: slice) -> None:
        out[r] = product * a.amp[r].astype(np.complex128) * np.conj(b.amp[r].astype(np.complex128))
        out[r] *= np.exp(-1j * k * delta[r])

    wfft.map_rows(delta.shape[0], fill)
    return out


@dataclass(frozen=True, eq=False)
class Composition:
    intensity: NDArray[np.float64]
    arm_intensity: tuple[NDArray[np.float64], ...]
    mutual: Mapping[tuple[int, int], NDArray[np.complex128]]
    opd_mm: Mapping[tuple[int, int], NDArray[np.float64]]
    warnings: tuple[str, ...]


def compose(
    arms: Sequence[Arm],
    det: Detector,
    *,
    order: int = 3,
    cache: InterpCache | None = None,
    quad_ray_map: bool = True,
    ray_amplitude: bool = True,
) -> Composition:
    """One wavelength, one emitter: ``I = Σ|U_a|² + 2 Re Σ_{a<b} U_a U_b*`` and everything it is made of."""
    at = [
        evaluate_arm(arm, det, order=order, cache=cache, quad_ray_map=quad_ray_map, ray_amplitude=ray_amplitude)
        for arm in arms
    ]
    if len({arm.wl0_um for arm in at}) != 1:
        raise ValueError(f"compose sums one wavelength at a time, got {[arm.wl0_um for arm in at]}")
    intensity_parts = tuple(arm.intensity() for arm in at)
    total = np.sum(intensity_parts, axis=0)
    mutual, opd = {}, {}
    for a in range(len(at)):
        for b in range(a + 1, len(at)):
            mutual[(a, b)] = pair_mutual(at[a], at[b])
            opd[(a, b)] = opd_map(at[a], at[b]) + (at[a].opl_mm - at[b].opl_mm)
            total = total + 2.0 * mutual[(a, b)].real
    warnings = tuple(dict.fromkeys(w for arm in at for w in arm.warnings))
    return Composition(total, intensity_parts, mutual, opd, warnings)


@dataclass(eq=False)
class MutualSum:
    """``Σ_c w_c Σ_σ w_σ`` of the arm intensities and pair terms. The interference term of a windowed-out pixel is 0."""

    n_arms: int
    shape: tuple[int, int]
    arm_intensity: list[NDArray[np.float64]] = field(init=False)
    mutual: dict[tuple[int, int], NDArray[np.complex128]] = field(init=False)
    total_weight: float = 0.0

    def __post_init__(self) -> None:
        self.arm_intensity = [np.zeros(self.shape) for _ in range(self.n_arms)]
        self.mutual = {
            (a, b): np.zeros(self.shape, np.complex128) for a in range(self.n_arms) for b in range(a + 1, self.n_arms)
        }

    def add(
        self,
        arms_at: Sequence[ArmAtDetector],
        weight: float = 1.0,
        *,
        sigma_per_um: float | None = None,
        opl_mm: Sequence[float] | None = None,
        windows: Mapping[tuple[int, int], NDArray[np.bool_]] | None = None,
    ) -> None:
        for a, arm in enumerate(arms_at):
            self.arm_intensity[a] += weight * arm.intensity()
        for (a, b), term in self.mutual.items():
            opl_a, opl_b = (None, None) if opl_mm is None else (opl_mm[a], opl_mm[b])
            piece = pair_mutual(arms_at[a], arms_at[b], sigma_per_um=sigma_per_um, opl_a_mm=opl_a, opl_b_mm=opl_b)
            if windows is not None and (a, b) in windows:
                piece = np.where(windows[(a, b)], piece, 0.0)
            term += weight * piece
        self.total_weight += weight

    def add_terms(
        self,
        arm_intensity: Sequence[NDArray[np.float64]],
        mutual: Mapping[tuple[int, int], NDArray[np.complex128]],
        weight: float = 1.0,
    ) -> None:
        """Terms made elsewhere, such as ``lut_mutual``."""
        for a, part in enumerate(arm_intensity):
            self.arm_intensity[a] += weight * part
        for pair, part in mutual.items():
            self.mutual[pair] += weight * part
        self.total_weight += weight

    @property
    def intensity(self) -> NDArray[np.float64]:
        total = np.sum(self.arm_intensity, axis=0)
        for term in self.mutual.values():
            total = total + 2.0 * term.real
        return total


class CarrierFreeLUT:
    """L3 (plan line 284): ``Γ(Δ)`` per pixel in one interpolation; see the module docstring. ``Δ`` in µm."""

    def __init__(
        self,
        sigma: ArrayLike,
        weight: ArrayLike,
        sigma0: float,
        step_um: float,
        delta_min_um: float,
        delta_max_um: float,
        *,
        opl_ab_um: ArrayLike | float = 0.0,
        coeff_ab: ArrayLike | complex = 1.0,
        order: int = 1,
    ) -> None:
        if order not in (1, 3):
            raise ValueError(f"CarrierFreeLUT order must be 1 or 3, got {order}")
        if not delta_max_um >= delta_min_um:
            raise ValueError(f"empty Δ range: {delta_min_um} .. {delta_max_um}")
        self.sigma0 = sigma0
        self.step_um = step_um
        self.order = order
        sigma = np.asarray(sigma, dtype=np.float64)
        spectral = (
            np.asarray(weight, dtype=np.float64)
            * np.asarray(coeff_ab)
            * np.exp(-2j * np.pi * sigma * np.asarray(opl_ab_um))
        )
        count = int(math.ceil((delta_max_um - delta_min_um) / step_um)) + 2
        if count > LUT_MAX_POINTS:
            raise ValueError(f"a LUT of {count} points is more than the coherence window can need; check the Δ range")
        self.delta0_um = delta_min_um
        self.grid_um = delta_min_um + step_um * np.arange(count)
        table = np.empty(count, np.complex128)
        offset = sigma - sigma0
        for start in range(0, count, 4096):
            chunk = self.grid_um[start : start + 4096]
            table[start : start + 4096] = np.exp(-2j * np.pi * np.outer(chunk, offset)) @ spectral
        self.table = table
        self._spline = CubicSpline(self.grid_um, table) if order == 3 and count >= 4 else None

    def envelope(self, delta_um: ArrayLike) -> NDArray[np.complex128]:
        """``Γ̃(Δ)`` by interpolation; 0 outside the table."""
        d = np.asarray(delta_um, dtype=np.float64)
        pos = (d - self.delta0_um) / self.step_um
        inside = (pos >= 0.0) & (pos <= self.table.size - 1)
        if self._spline is not None:
            return np.where(inside, self._spline(np.clip(d, self.grid_um[0], self.grid_um[-1])), 0.0)
        low = np.clip(np.floor(pos), 0, self.table.size - 2).astype(np.int64)
        t = pos - low
        return np.where(inside, (1.0 - t) * self.table[low] + t * self.table[low + 1], 0.0)

    def __call__(self, delta_um: ArrayLike) -> NDArray[np.complex128]:
        d = np.asarray(delta_um, dtype=np.float64)
        return self.envelope(d) * np.exp(-2j * np.pi * self.sigma0 * d)


def hat_weights(sigma: ArrayLike, weight: ArrayLike, sigma_nodes: ArrayLike) -> NDArray[np.float64]:
    """Each row is the part of ``weight`` belonging to one envelope node: linear hats that sum to 1 at every σ."""
    s = np.asarray(sigma, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    nodes = np.asarray(sigma_nodes, dtype=np.float64)
    if nodes.size == 1:
        return w[None, :].copy()
    out = np.empty((nodes.size, s.size))
    for k in range(nodes.size):
        unit = np.zeros(nodes.size)
        unit[k] = 1.0
        out[k] = w * np.interp(s, nodes, unit)
    return out


def lut_mutual(a: ArmAtDetector, b: ArmAtDetector, lut: CarrierFreeLUT) -> NDArray[np.complex128]:
    """``amp_a·amp_b*·Γ(Δ_ab(P))`` for one envelope node. ``c_a c_b*`` and ``OPL_ab`` are inside the LUT."""
    delta_um = 1e3 * opd_map(a, b)
    out = np.empty(delta_um.shape, np.complex128)

    def fill(r: slice) -> None:
        out[r] = a.amp[r].astype(np.complex128) * np.conj(b.amp[r].astype(np.complex128)) * lut(delta_um[r])

    wfft.map_rows(delta_um.shape[0], fill)
    return out


def opd_excursion_rad(sigma_max_per_um: float, delta_um_by_sigma: ArrayLike, delta_um_node: ArrayLike) -> float:
    """``2πσ_max·max|Δ_ab(P; σ) − Δ_ab(P; σ_K)|`` on lit pixels (the caller's arrays), the L3 test of plan line 284."""
    return float(
        2.0 * math.pi * sigma_max_per_um * np.max(np.abs(np.asarray(delta_um_by_sigma) - np.asarray(delta_um_node)))
    )


@dataclass(frozen=True)
class NyquistReport:
    max_slope_rad_per_mm: float
    px_per_fringe: float
    ok: bool
    n_needed: int
    promoted_n: int | None
    worst_emitter: int
    worst_pair: tuple[int, int]
    worst_xy_mm: tuple[float, float]
    n_lit_points: int
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class _Probe:
    n_g_dx: NDArray[np.float64]
    n_g_dy: NDArray[np.float64]
    res_dx: NDArray[np.float64]
    res_dy: NDArray[np.float64]
    lit: NDArray[np.bool_]


def _probe(arm: Arm, det: Detector, xs: NDArray[np.float64], ys: NDArray[np.float64], h: float) -> _Probe:
    f = arm.field
    u = np.asarray(f.u)

    def path_at(px, py) -> RefPath:
        xi, eta, zeta, _ = frame_coordinates(f.frame, det, px, py)
        return reference_path(f, xi, eta, zeta)

    centre = path_at(xs, ys)
    x_plus, x_minus = path_at(xs + h, ys), path_at(xs - h, ys)
    y_plus, y_minus = path_at(xs, ys + h), path_at(xs, ys - h)
    n_g_dx = f.n * (x_plus.g_mm - x_minus.g_mm) / (2.0 * h)
    n_g_dy = f.n * (y_plus.g_mm - y_minus.g_mm) / (2.0 * h)

    ny, nx = u.shape
    col = np.rint(centre.xi / f.dx + nx // 2).astype(np.int64)
    row = np.rint(centre.eta / f.dy + ny // 2).astype(np.int64)
    inside = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
    c = np.clip(col, 0, nx - 1)
    r = np.clip(row, 0, ny - 1)
    c1, c0 = np.minimum(c + 1, nx - 1), np.where(c + 1 < nx, c, c - 1)
    r1, r0 = np.minimum(r + 1, ny - 1), np.where(r + 1 < ny, r, r - 1)
    dphi_xi = np.angle(u[r, c1] * np.conj(u[r, c0])) / f.dx
    dphi_eta = np.angle(u[r1, c] * np.conj(u[r0, c])) / f.dy
    dxi_dx = (x_plus.xi - x_minus.xi) / (2.0 * h)
    deta_dx = (x_plus.eta - x_minus.eta) / (2.0 * h)
    dxi_dy = (y_plus.xi - y_minus.xi) / (2.0 * h)
    deta_dy = (y_plus.eta - y_minus.eta) / (2.0 * h)
    res_dx = dphi_xi * dxi_dx + dphi_eta * deta_dx
    res_dy = dphi_xi * dxi_dy + dphi_eta * deta_dy
    intensity = np.abs(u[r, c]) ** 2 * np.asarray(centre.scale) ** 2
    peak = float(np.max(np.abs(u) ** 2))
    lit = inside & (intensity >= LIT_REL * peak) if peak > 0.0 else np.zeros_like(inside)
    return _Probe(n_g_dx, n_g_dy, res_dx, res_dy, lit)


def nyquist_check(
    emitters: Iterable[Sequence[Arm]],
    det: Detector,
    *,
    sigma_max_per_um: float | None = None,
    n_eval: int = NYQUIST_EVAL,
    n_max: int = GRID_N_MAX,
) -> NyquistReport:
    """``max s_ab·max(dx, dy) ≤ π/2`` over the evaluation points of every emitter (plan lines 268-272)."""
    x_axis, y_axis = det.axes_xy()
    xs = np.linspace(x_axis[0], x_axis[-1], n_eval)
    ys = np.linspace(y_axis[0], y_axis[-1], n_eval)
    h = min(1e-3, 0.25 * min(det.dx, det.dy))
    worst = 0.0
    worst_e, worst_pair, worst_xy = 0, (0, 1), (0.0, 0.0)
    lit_points = 0
    for e, arms in enumerate(emitters):
        probes = [_probe(arm, det, xs, ys, h) for arm in arms]
        wl = [arm.field.wl0_um for arm in arms]
        k = 2.0 * math.pi * 1e3 * (1.0 / min(wl) if sigma_max_per_um is None else sigma_max_per_um)
        for a in range(len(probes)):
            for b in range(a + 1, len(probes)):
                pa, pb = probes[a], probes[b]
                lit = pa.lit & pb.lit
                lit_points += int(lit.sum())
                if not lit.any():
                    continue
                sx = -k * (pa.n_g_dx - pb.n_g_dx) + pa.res_dx - pb.res_dx
                sy = -k * (pa.n_g_dy - pb.n_g_dy) + pa.res_dy - pb.res_dy
                slope = np.where(lit, np.hypot(sx, sy), 0.0)
                index = np.unravel_index(int(np.argmax(slope)), slope.shape)
                if slope[index] > worst:
                    worst = float(slope[index])
                    worst_e, worst_pair, worst_xy = e, (a, b), (float(xs[index[1]]), float(ys[index[0]]))
    pitch = max(det.dx, det.dy)
    ok = worst * pitch <= NYQUIST_GRADIENT_LIMIT
    n = max(det.nx, det.ny)
    needed = max(n, math.ceil(n * worst * pitch / NYQUIST_GRADIENT_LIMIT))
    promoted, warnings = None, ()
    if not ok:
        if needed <= n_max:
            promoted = n
            while promoted < needed:
                promoted *= 2
            promoted = min(promoted, n_max)
        else:
            warnings = ("fringe_aliased",)
    px = 2.0 * math.pi / (worst * pitch) if worst > 0.0 else math.inf
    return NyquistReport(worst, px, ok, needed, promoted, worst_e, worst_pair, worst_xy, lit_points, warnings)


def promote_detector(det: Detector, report: NyquistReport) -> Detector:
    """The same window on the report's finer grid (plan line 272: 자동 격자); unchanged if there is nothing to do."""
    if report.promoted_n is None:
        return det
    ratio = report.promoted_n / max(det.nx, det.ny)
    nx, ny = round(det.nx * ratio), round(det.ny * ratio)
    return Detector(det.frame, nx, ny, det.dx * det.nx / nx, det.dy * det.ny / ny)
