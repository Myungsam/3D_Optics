"""Acceleration levels of the fringe job: plan §3.3 lines 274-287; lane sheet row p0-samples.

``fringe_job`` drives these. Each level is held against brute force: ``|I|`` rel L2 ≤ 5e-3 and the §6 reference ±2 %
(plan line 276). What is measured belongs to ``e2_samples.py``.

L0  everything replayed and summed: the job with no level on. Nothing here.
L1  ``envelope_nodes``: ``û`` and ``G_a`` at N_env nodes, ``OPL_a(σ)`` dense (``opl_fit``, Chebyshev).
L1′ ``EmitterRays``: the emitter tilt taken out before the sum,
    ``û_{a,e}(σ) = û_{a,e}(σ_K)·exp(−i2π(σ − σ_K)τ_{a,e})``, with ``τ_{a,e}(ξ, η)`` the f64 ray path of emitter e
    against the reference, fitted linear + quadratic.
L2  ``compose.InterpCache``: ``LockedInterpCache`` here for a thread pool, keeping a product map as a ``SeparableMap``.
L3  ``pair_luts`` + ``lut_term``: one carrier-free LUT per N_env node and pair. ``lut_decision`` is the F26 test: more
    nodes, or L3 off once they reach N_σ/2 (a job with a glass or lens arm, ``JobConfig.l3_rule``).
L4  ``axis_counts``: the per-axis M of ``sampling.m_rule``, floors 3 and 5 included.
L5  ``l5_arm``, ``ShiftedEnvelope``: the isoplanatic approximation ``û_{a,e}(x) ≈ û_{a,0}(x − J·x_e)`` with an analytic
    tilt, no replay per emitter, for a path of flat mirrors and ideal lenses whose field is ``plane`` at the detector. J
    is measured as ``led_section.measure_j_eff`` does it, from the ``|U|²`` centroids of two replays. The tilt is the
    plane wave of the emitter's beam ray (f64 ``trace``). On such a path it is exact to ``k·L·α⁴/8``: a sphere about a
    point behind an ideal lens is the on-axis one shifted, times a linear phase, and free space keeps that. What breaks
    it is a fixed edge: the field window or an iris (``l5_validity`` in ``fringe_job`` maps this over the emitter
    range). Taken only after measurement, ``e2_samples.py --l5``.
L6  ``l6_coarse_detector``: a stub that raises. A scene lane asks the lead when it is needed (lane sheet T3: the
    recovery order is L1′, L5, L6).

Not in the plan's list; no physics changes in any of them, and each is measured on its own, because together they set
the budget of every mirror path:

- ``surface_model_for(path)``: a flat mirror needs no ray map. ``surface_op.thin`` on a flat mirror is the identity plus
  the frame's flip, exact at any incidence.
- ``straight_path``, ``straight_arm``: a path of flat mirrors and ideal lenses without an iris in reach, built straight:
  the mirrors go, the free segments between two lenses become one, and the field is mapped back to the folded path's
  frame at the end (the array flips along y once per reflection). ``StraightArm`` reads like ``bridge.ArmField``.
- ``EmitterFields``: ``point_field`` for many emitters on one plane, keeping what depends only on the plane.
- ``SeparableMap``: an interpolation map that is a product, applied in two passes.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from optray.contracts.optics_types import Frame, RayBundle
from optray.contracts.source_imaging_types import LedSource
from optray.contracts.wave_types import FIELD_DTYPE, Field, InputPlane
from optray.contracts.zmx_types import PARAXIAL_FOCAL_PARM
from optray.paraxial.parabasal import tangent_bases
from optray.sources.led_section import CONE_TAPER, DELTA_PER_PATCH, centroid
from optray.trace.tracer import trace
from proto import compose as cmp
from proto.bridge import (
    BenchOptions,
    BenchSource,
    BridgeRejected,
    Detector,
    IdealLens,
    PathSystem,
    _free,
    build_path_system,
    chief_opl_mm,
    chief_ray,
    frame_at,
    source_plane_s,
)
from proto.sampling import AxisRule, Band, ChebyshevOPL, emitter_grid, fit_chebyshev_opl, lut_nodes_decision, m_rule

F64 = NDArray[np.float64]

FAN_ANGLES = 7  # rays per axis of an emitter's fan (L1′, the rule's slopes)
FAN_REACH_THETA = 2.5  # the fan reaches this many 1/e² half angles of the emission
LUT_STEP_OF_FWHM = 64  # plan line 284 has 16, F27's linear error ≤ 0.0027, which alone costs ¼ of the V tolerance
MIRROR_ONLY_ROLES = frozenset({"object", "anchor", "ideal", "mirror", "detector", "pass"})
NO_L4_FLOOR = 15  # without L4 no axis drops below M_quad's 15 (plan line 285)
IRIS_CLEAR_W = 4.0  # an iris this many w off the beam changes nothing that counts (F36: ≤ 3e-8 at r/w = 4)
SEPARABLE_TOL = 1e-6  # a weight this far from the product form: not a product
EMITTER_T2_MAX = 0.05  # (r/r0)² up to which the four terms of arctan(√t)² hold to float32
TAU_FIT_RCOND = 1e-6  # relative singular value below which the fit of τ leaves a term out
L5_J_TOL = 1e-3  # |J − J_rays|, each entry: at most 1.03e-5 over S-S, S-TS, S-EV′, S-W′, S-LI; J × 1.1 reads 1.3e-2


class LevelNotAvailable(NotImplementedError):
    """L6 until a scene lane needs it; L5 on a path it does not model."""


def l6_coarse_detector(*_args: object, **_kwargs: object) -> None:
    """L6: coarse detector grid + envelope up only, fringes at full resolution through the LUT."""
    raise LevelNotAvailable("L6 is a stub: ask the lead (lane sheet T3, recovery order L1′, L5, L6)")


class SeparableMap:
    """``compose.InterpMap`` when it is a product: ``ξ′`` follows the column alone and ``η′`` the row alone, which holds
    for a detector along the field's axes, tilted arms included. The same weights in two passes instead of one
    (``taps²``): equal to ``InterpMap.apply`` up to the order of the float32 sums, ×3 to ×10 cheaper at 1024²."""

    def __init__(self, full: cmp.InterpMap, cols: F64, rows: F64, wx: F64, wy: F64, x_in: F64, y_in: F64) -> None:
        self.shape, self.order, self.taps, self.pad = full.shape, full.order, full.taps, full.pad
        self.cols, self.rows, self.wx, self.wy, self.x_in, self.y_in = cols, rows, wx, wy, x_in, y_in

    @classmethod
    def of(cls, full: cmp.InterpMap) -> SeparableMap | None:
        """The product form of ``full``, or ``None`` when it is not one (to a weight of ``SEPARABLE_TOL``)."""
        inside = full.inside
        x_in, y_in = inside.any(axis=0), inside.any(axis=1)
        if not x_in.any() or not np.array_equal(inside, y_in[:, None] & x_in[None, :]):
            return None
        row0, col0 = int(np.argmax(y_in)), int(np.argmax(x_in))
        cols = full.base[row0] % full.stride
        rows = full.base[:, col0] // full.stride
        wx, wy = full.wx[:, row0, :], full.wy[:, :, col0]
        base = rows[:, None].astype(np.int64) * full.stride + cols[None, :].astype(np.int64)
        same = np.array_equal(base[inside], full.base[inside])
        if not same or np.max(np.abs(full.wx[:, inside] - wx[:, inside.nonzero()[1]])) > SEPARABLE_TOL:
            return None
        if np.max(np.abs(full.wy[:, inside] - wy[:, inside.nonzero()[0]])) > SEPARABLE_TOL:
            return None
        return cls(full, cols, rows, wx, wy, x_in, y_in)

    @property
    def nbytes(self) -> int:
        return self.cols.nbytes + self.rows.nbytes + self.wx.nbytes + self.wy.nbytes

    def apply(self, u) -> NDArray[np.complex64]:
        src = np.asarray(u, dtype=FIELD_DTYPE)
        if src.shape != self.shape:
            raise ValueError(f"SeparableMap for shape {self.shape} got {src.shape}")
        if self.order == 3:
            coeff = np.empty(src.shape, FIELD_DTYPE)
            coeff.real = ndimage.spline_filter(src.real, order=3, mode="mirror", output=np.float32)
            coeff.imag = ndimage.spline_filter(src.imag, order=3, mode="mirror", output=np.float32)
        else:
            coeff = src
        padded = np.pad(coeff, self.pad, mode="reflect")
        low = int(self.rows.min())
        high = min(int(self.rows.max()) + self.taps, padded.shape[0])
        band = padded[low:high]
        along_x = self.wx[0][None, :] * band.take(self.cols, axis=1)
        for tap in range(1, self.taps):
            along_x += self.wx[tap][None, :] * band.take(self.cols + tap, axis=1)
        out = self.wy[0][:, None] * along_x.take(self.rows - low, axis=0, mode="clip")
        for tap in range(1, self.taps):
            out += self.wy[tap][:, None] * along_x.take(self.rows - low + tap, axis=0, mode="clip")
        out[~self.y_in, :] = 0.0
        out[:, ~self.x_in] = 0.0
        return out


class LockedInterpCache(cmp.InterpCache):
    """L2 under a thread pool: one map per key; the first caller builds, the others wait for it. A map that is a product
    is kept as a ``SeparableMap``."""

    def __init__(self, max_bytes: int = cmp.INTERP_CACHE_MAX_BYTES, *, separable: bool = True) -> None:
        super().__init__(max_bytes)
        self._lock = threading.Lock()
        self.separable = separable

    def get(self, key: tuple, make) -> cmp.InterpMap | SeparableMap:
        def build():
            full = make()
            return (SeparableMap.of(full) or full) if self.separable else full

        with self._lock:
            return super().get(key, build)


def surface_model_for(path: PathSystem) -> str:
    """``"thin"`` when every operator of the path is a bench mirror (flat by construction) or an ideal lens, else
    ``"ray"``."""
    return "thin" if all(o.role in MIRROR_ONLY_ROLES for o in path.origin) else "ray"


# --- many emitters on one input plane -------------------------------------------------------------------------------


class EmitterFields:
    """``led_section.point_field`` for many emitters of a Gaussian LED on one plane normal to the axis (the first lens):
    what depends only on the plane is kept, the phase stays f64 up to its fraction of a turn. Equal to ``point_field``
    to float32 rounding; ×5 cheaper. ``supported(plane, led)`` says when it applies; the job falls back to
    ``point_field``."""

    def __init__(self, plane: InputPlane, led: LedSource, na: float) -> None:
        ny, nx = plane.shape
        self.plane = plane
        self.x = (np.arange(nx) - nx // 2) * plane.dx_mm
        self.y = (np.arange(ny) - ny // 2) * plane.dy_mm
        origin = np.asarray(plane.frame.matrix, dtype=np.float64)[:3, 3]
        self.r0 = float(origin[2]) + float(led.distance_mm)
        self.rho_c = np.sqrt(self.x[None, :] ** 2 + self.y[:, None] ** 2 + self.r0 * self.r0)
        self.theta0_sq = float(led.pattern_param) ** 2
        a = self.r0 * math.tan(math.asin(min(na, 1.0 - 1e-12)))
        t = (np.hypot(self.x[None, :], self.y[:, None]) - a) / (CONE_TAPER * a)
        self.mask = np.where(t <= 0.0, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(t, 0.0, 1.0)))).astype(np.float32)

    @staticmethod
    def supported(plane: InputPlane, led: LedSource) -> bool:
        m = np.asarray(plane.frame.matrix, dtype=np.float64)
        axial = bool(np.allclose(m[:3, :3], np.eye(3), atol=1e-12) and np.allclose(m[:2, 3], 0.0, atol=1e-12))
        if not axial or led.pattern != "gaussian":
            return False
        ny, nx = plane.shape
        half = math.hypot(0.5 * nx * plane.dx_mm, 0.5 * ny * plane.dy_mm) + math.hypot(*led.emitter_mm)
        return (half / (float(m[2, 3]) + float(led.distance_mm))) ** 2 <= EMITTER_T2_MAX

    def field(self, wl_um: float, xy_mm: tuple[float, float]) -> Field:
        plane = self.plane
        xe, ye = xy_mm
        dx, dy = self.x - xe, self.y - ye
        t2 = (dx[None, :] * dx[None, :] + dy[:, None] * dy[:, None]) / (self.r0 * self.r0)
        rho = self.r0 * np.sqrt(1.0 + t2)
        numerator = -2.0 * (xe * dx[None, :] + ye * dy[:, None]) - (xe * xe + ye * ye)
        turns = (numerator / (rho + self.rho_c)) * plane.n / (wl_um * 1e-3)  # D18: exp(−i·k0·n·(ρ − ρ_C))
        phase = (2.0 * math.pi * (turns - np.rint(turns))).astype(np.float32)
        t = t2.astype(np.float32)
        theta2 = t * (1.0 + t * (-2.0 / 3.0 + t * (23.0 / 45.0 + t * (-44.0 / 105.0))))  # arctan(√t)², t ≪ 1
        root = np.sqrt(1.0 + t)
        amp = np.exp(-theta2 / self.theta0_sq) / (root * np.sqrt(root)) * self.mask
        u = np.empty(plane.shape, FIELD_DTYPE)
        u.real = amp * np.cos(phase)
        u.imag = -amp * np.sin(phase)
        return Field(
            u,
            plane.dx_mm,
            plane.dy_mm,
            wl_um,
            plane.n,
            plane.s_mm,
            "sphere_exact",
            None,
            (self.r0, self.r0),
            plane.frame,
        )


# --- the straightened path ------------------------------------------------------------------------------------------


def _as_frame(m: F64) -> Frame:
    return Frame(tuple(tuple(float(v) for v in row) for row in m))


def _folded_frame(path: PathSystem) -> tuple[F64, int]:
    """The frame of the folded path's end plane (path coordinates) as the pipeline makes it, and the reflections."""
    free = _free(path.system)
    chief = chief_ray(path)
    last = chief.pos.shape[0] - 1
    basis = tangent_bases(free, chief)[-1][1]
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = basis[0], basis[1], chief.dir[last, 0], chief.pos[last, 0]
    return m, sum(1 for o in path.origin if o.role == "mirror")


@dataclass(frozen=True, eq=False)
class StraightPath:
    """A folded path and its straight twin: ``straight`` builds and replays, the end field goes back to ``frame``."""

    folded: PathSystem
    straight: PathSystem
    frame_path: F64  # the folded end plane, path coordinates
    frame_bench: F64
    flips: int


def straight_path(path: PathSystem, walk_mm: float = 0.0) -> StraightPath | None:
    """The twin of ``path``, or ``None``: glass, a ZMX surface or an iris the beam can reach keeps a path as it is. An
    iris from bridge rule 6 at ``(R − |h| − walk)·cos θ ≥ IRIS_CLEAR_W·w`` goes with its mirror: rel L2 ≤ 3e-8 (F36, r/w
    = 4, every plane). ``walk_mm`` is how far the emitters' beams stray from the chief, ``S/2`` of the scene."""
    if not all(o.role in MIRROR_ONLY_ROLES and o.role != "pass" for o in path.origin):
        return None
    if not any(o.role == "mirror" for o in path.origin):
        return None
    for row in path.extents:
        if row.added:
            clear = (row.r_mm - row.h_mm - walk_mm) * math.cos(math.radians(row.theta_deg))
            if clear < IRIS_CLEAR_W * row.w_mm:
                return None
    chief = chief_ray(path)
    s0 = source_plane_s(path.system, path.source)
    elements = []
    for k, origin in enumerate(path.origin):
        z = s0 + float(chief.opl[k, 0])
        if origin.role == "ideal":
            f = dict(path.system.surfaces[k].parm)[PARAXIAL_FOCAL_PARM]
            elements.append(IdealLens((0.0, 0.0, z), (0.0, 0.0, 1.0), f, None, origin.part))
    elements.append(Detector((0.0, 0.0, s0 + float(chief.opl[-1, 0])), (0.0, 0.0, -1.0), path.origin[-1].part))
    straight = build_path_system(
        elements,
        BenchSource(path.source, frame_at((0.0, 0.0, s0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))),
        BenchOptions(extent_apertures=False),
    )
    if isinstance(straight, BridgeRejected):
        return None
    frame, flips = _folded_frame(path)
    return StraightPath(path, straight, frame, np.asarray(path.T_path, dtype=np.float64) @ frame, flips)


def _flip_y(u: NDArray) -> NDArray:
    n = u.shape[0]
    return u[(2 * (n // 2) - np.arange(n)) % n]


@dataclass(frozen=True, eq=False)
class StraightArm:
    """What ``fringe_job`` reads of an ``ArmField``, for a straightened build. ``path`` is the straight path at this
    wavelength; ``field`` is in bench coordinates, ``field_path`` in the folded path's."""

    twin: StraightPath
    path: PathSystem
    field: Field
    field_path: Field
    opl_mm: float
    s_mm: float
    cache: object
    input: tuple[Field, object] | None
    warnings: tuple

    def replay(self, field_in: Field) -> Field:
        return self._back(self.cache.replay(field_in, self.s_mm), self.twin.frame_bench)

    def _back(self, out: Field, frame: F64) -> Field:
        u = np.asarray(out.u)
        return replace(out, u=_flip_y(u) if self.twin.flips % 2 else u, frame=_as_frame(frame))


def straight_arm(twin: StraightPath, path: PathSystem, cache, input_field, warnings) -> StraightArm:
    """Wrap a finished straight build at the wavelength of ``path`` (the straight path there)."""
    s_end = cache.s_range()[1]
    here = cache.at(s_end)
    u = np.asarray(here.u)
    flipped = _flip_y(u) if twin.flips % 2 else u
    bench = replace(here, u=flipped, frame=_as_frame(twin.frame_bench))
    in_path = replace(here, u=flipped, frame=_as_frame(twin.frame_path))
    return StraightArm(twin, path, bench, in_path, chief_opl_mm(path), s_end, cache, input_field, warnings)


def envelope_nodes(band: Band, n_env: int) -> F64:
    """L1's σ nodes: σ₀ for one; otherwise uniform over ``σ₀ ± min(4.5, 1.5·(n − 1))·s_σ``, so few nodes sit where the
    spectrum has weight. The hats of ``compose.hat_weights`` go flat past the last node."""
    if band.monochromatic or n_env <= 1:
        return np.array([band.sigma0])
    reach = min(4.5, 1.5 * (n_env - 1)) * band.s_sigma
    return np.linspace(band.sigma0 - reach, band.sigma0 + reach, n_env)


def opl_fit(path_opl_um: Callable[[float], float], band: Band) -> ChebyshevOPL:
    """``OPL_a(σ)`` by Chebyshev nodes (plan line 242)."""
    return fit_chebyshev_opl(path_opl_um, band.sigma_lo, band.sigma_hi)


# --- rays of each emitter ------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TauFit:
    """``τ_{a,e}(ξ′, η′) = c[0] + c[1]ξ′ + c[2]η′ + c[3]ξ′² + c[4]ξ′η′ + c[5]η′²`` in µm, one row per emitter, relative
    to the on-axis emitter so that what is common to all of them stays in the build's own residual. ``residual_um`` is
    the largest weighted rms of the fit over the emitters. ``beam_hit_mm``: where the ray that left along the source
    axis lands on the arm's frame plane (the rule's S)."""

    coeffs: F64  # (n_emitters, 6)
    residual_um: float
    beam_hit_mm: F64  # (n_emitters, 2): the ray that left along the source axis, on the frame plane
    wl_um: float


class EmitterRays:
    """Fans of f64 rays from emitter points through one arm (plan L1′: "발광점 주광선의 f64 추적과 선형·2차 맞춤").

    ``theta_rad`` is the emission's 1/e² half angle; ``field`` gives the plane (normal to the chief through its hit) and
    the reference ``n·G`` the residual is measured against."""

    def __init__(self, path: PathSystem, field: Field, opl_mm: float, theta_rad: float) -> None:
        self.path = path
        self.free = _free(path.system)
        self.field = field
        self.opl_mm = float(opl_mm)
        self.s0 = -float(path.source.distance_mm)
        self.n0 = float(path.glass.indices(path.system, field.wl0_um)[0])
        t = np.linspace(-FAN_REACH_THETA, FAN_REACH_THETA, FAN_ANGLES) * theta_rad
        tx, ty = np.meshgrid(t, t)
        self.tx, self.ty = tx.ravel(), ty.ravel()
        self.weight = np.exp(-(self.tx**2 + self.ty**2) / (theta_rad * theta_rad))
        rot = np.asarray(field.frame.matrix, dtype=np.float64)
        self.rot, self.origin = rot[:3, :3], rot[:3, 3]

    def _to_plane(self, pos: F64, direction: F64, opl: F64) -> tuple[F64, F64]:
        """Rays at the last surface carried to the frame plane: local ``(ξ, η)`` and the OPL there."""
        z = self.rot[:, 2]
        t = (self.origin - pos) @ z / (direction @ z)
        hit = pos + t[..., None] * direction
        n = self.field.n
        return (hit - self.origin) @ self.rot[:, :2], opl + n * t

    def _reference_um(self, local: F64) -> F64:
        """``OPL_a + n·G`` at the plane points, µm. The reference of a sphere field is not flat."""
        zeta = np.zeros(local.shape[:-1])
        path = cmp.reference_path(self.field, local[..., 0], local[..., 1], zeta, quad_ray_map=False)
        return 1e3 * (self.opl_mm + self.field.n * np.asarray(path.g_mm))

    def beam(self, xy_mm: F64, wl_um: float | None = None) -> tuple[F64, F64, F64]:
        """L5: the ray that leaves each emitter along the source axis, on the frame plane: ``(hit, slopes, opl_mm)``,
        ``slopes = dx/dz, dy/dz`` of the ray in the frame. Behind an ideal lens that is the wave's direction cosine: the
        wave's screen is ``exp(+ik·r²/2f)``, so its plane wave has ``sin α = x_e/f`` where the tracer's ray has
        ``tan α = x_e/f`` (the difference, ``k·α³·ξ/2``, is 7e-4 rel L2 at the S-S far edge)."""
        wl = self.field.wl0_um if wl_um is None else wl_um
        points = np.asarray(xy_mm, dtype=np.float64)
        pos = np.empty((points.shape[0], 3))
        pos[:, :2] = points
        pos[:, 2] = self.s0
        direction = np.zeros_like(pos)
        direction[:, 2] = 1.0
        result = trace(self.free, RayBundle(pos, direction, wl), self.path.glass)
        if not bool(np.all(result.valid)):
            first = int(np.flatnonzero(~result.valid)[0])
            raise ValueError(f"emitter beam ray failed at surface {int(result.fail_surface[first])}")
        local, opl = self._to_plane(result.pos[-1], result.dir[-1], result.opl[-1])
        return local, (result.dir[-1] @ self.rot[:, :2]) / (result.dir[-1] @ self.rot[:, 2])[:, None], opl

    def fit(self, xy_mm: F64, wl_um: float | None = None) -> TauFit:
        """τ per emitter. ``xy_mm`` is ``(n, 2)`` in the source frame; all fans go through one ``trace`` call."""
        wl = self.field.wl0_um if wl_um is None else wl_um
        points = np.vstack([np.zeros((1, 2)), np.asarray(xy_mm, dtype=np.float64)])
        n_e, n_f = points.shape[0], self.tx.size
        pos = np.empty((n_e * (n_f + 1), 3))
        pos[:, 0] = np.repeat(points[:, 0], n_f + 1)
        pos[:, 1] = np.repeat(points[:, 1], n_f + 1)
        pos[:, 2] = self.s0
        slopes = np.zeros((n_f + 1, 2))
        slopes[:-1, 0], slopes[:-1, 1] = self.tx, self.ty  # the last ray of a fan leaves along the source axis
        direction = np.empty((pos.shape[0], 3))
        direction[:, 0] = np.tile(slopes[:, 0], n_e)
        direction[:, 1] = np.tile(slopes[:, 1], n_e)
        direction[:, 2] = 1.0
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        result = trace(self.free, RayBundle(pos, direction, wl), self.path.glass)
        if not bool(np.all(result.valid)):
            first = int(np.flatnonzero(~result.valid)[0])
            raise ValueError(f"emitter fan ray failed at surface {int(result.fail_surface[first])}")
        local, opl = self._to_plane(result.pos[-1], result.dir[-1], result.opl[-1])
        tau = 1e3 * opl - self._reference_um(local)
        coeffs = np.empty((n_e, 6))
        worst = 0.0
        design_w = np.sqrt(self.weight)
        # In units of the field's window: rays that land on one point (a focus, an image) leave the slopes undetermined,
        # and the truncation then keeps the piston instead of a slope of rounding noise over nothing.
        reach = 0.5 * self.field.u.shape[1] * self.field.dx
        unscale = np.array([1.0, 1.0 / reach, 1.0 / reach, 1.0 / reach**2, 1.0 / reach**2, 1.0 / reach**2])
        for e in range(n_e):
            rows = slice(e * (n_f + 1), e * (n_f + 1) + n_f)
            xi, eta = local[rows, 0] / reach, local[rows, 1] / reach
            design = np.stack([np.ones(n_f), xi, eta, xi * xi, xi * eta, eta * eta], axis=1)
            c, *_ = np.linalg.lstsq(design * design_w[:, None], tau[rows] * design_w, rcond=TAU_FIT_RCOND)
            coeffs[e] = c * unscale
            error = design @ c - tau[rows]
            worst = max(worst, math.sqrt(float(np.sum(self.weight * error * error) / np.sum(self.weight))))
        beam = local[n_f :: n_f + 1]
        return TauFit(coeffs[1:] - coeffs[0], worst, beam[1:], wl)


def tau_values(coeffs: F64, xi: F64, eta: F64) -> F64:
    """One emitter's ``τ`` (µm) at the points ``(ξ′, η′)``, by Horner in η′ per row."""
    c = coeffs
    return c[0] + xi * (c[1] + c[3] * xi + c[4] * eta) + eta * (c[2] + c[5] * eta)


# --- L5 -------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class L5Arm:
    """One arm's isoplanatic data. ``tilt_um``: per emitter ``(t0, tx, ty)``, ``τ(ξ′, η′) = t0 + tx·ξ′ + ty·η′`` in µm,
    the emitter's plane wave against the reference, through the beam ray's hit and direction. ``shift_mm`` is ``J·x_e``
    times the planted ``j_scale``, per emitter, in the arm's frame."""

    j: F64  # (2, 2): ∂(ξ, η)/∂(x_e, y_e), from the |U|² centroids
    j_rays: F64  # the same from the beam rays, the cross-check
    shift_mm: F64
    tilt_um: F64


def l5_arm(
    built,
    rays: EmitterRays,
    emitters: F64,
    extent_mm: tuple[float, float],
    make_input: Callable[[tuple[float, float]], Field],
    j_scale: float = 1.0,
) -> L5Arm:
    """``built`` is the arm's on-axis build (``ArmField`` or ``StraightArm``), ``make_input(xy)`` an emitter's input
    field. ``LevelNotAvailable`` for a field that is not ``plane`` at the detector: the on-axis reference would not stay
    with the shifted beam; and for a J the beam rays contradict by more than ``L5_J_TOL``, say a beam the window clips
    on one side. ``j_scale`` plants a wrong J after that check."""
    if built.field.representation != "plane":
        raise LevelNotAvailable(f"L5: the field is {built.field.representation} at the detector, not plane")
    c0 = centroid(built.field)
    j = np.zeros((2, 2))
    j_rays = np.zeros((2, 2))
    for axis in (0, 1):
        delta = DELTA_PER_PATCH * extent_mm[axis]
        if delta <= 0.0 or c0 is None:
            continue
        xy = (delta, 0.0) if axis == 0 else (0.0, delta)
        c1 = centroid(built.replay(make_input(xy)))
        if c1 is not None:
            j[:, axis] = ((c1[0] - c0[0]) / delta, (c1[1] - c0[1]) / delta)
        hits = rays.beam(np.array([[-xy[0], -xy[1]], [xy[0], xy[1]]]))[0]
        j_rays[:, axis] = (hits[1] - hits[0]) / (2.0 * delta)
    if float(np.max(np.abs(j - j_rays))) > L5_J_TOL:
        raise LevelNotAvailable(f"L5: J from the centroids {j.tolist()} against the beam rays {j_rays.tolist()}")
    hit, slopes, opl = rays.beam(emitters)
    n = built.field.n
    t0 = 1e3 * (opl - rays.opl_mm - n * np.sum(slopes * hit, axis=1))
    tilt = np.column_stack([t0, 1e3 * n * slopes[:, 0], 1e3 * n * slopes[:, 1]])
    return L5Arm(j, j_rays, j_scale * (emitters @ j.T), tilt)


def tilt_values(tilt: F64, xi: F64, eta: F64) -> F64:
    """One emitter's L5 ``τ`` (µm) at the points ``(ξ′, η′)``."""
    return tilt[0] + tilt[1] * xi + tilt[2] * eta


def _cubic_weights(t: F64) -> NDArray[np.float32]:
    t2, t3 = t * t, t * t * t
    return np.stack(
        [
            (1.0 - t) ** 3 / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0,
        ]
    ).astype(np.float32)


class ShiftedEnvelope:
    """One arm's on-axis ``û`` at one node, prefiltered once, sampled at the detector's points minus an emitter's shift:
    the cubic B-spline of ``compose.InterpMap`` in two passes. ``xi``, ``eta`` are the detector's ``(ξ′, η′)``. Refuses
    (``LevelNotAvailable``) a detector not along the field's axes."""

    PAD = 2

    def __init__(self, field: Field, xi: F64, eta: F64, scale: float = 1.0) -> None:
        tol = SEPARABLE_TOL * field.dx
        if float(np.max(np.ptp(xi, axis=0))) > tol or float(np.max(np.ptp(eta, axis=1))) > tol:
            raise LevelNotAvailable("L5: the detector is not along the field's axes")
        u = np.asarray(field.u)
        coeff = np.empty(u.shape, FIELD_DTYPE)
        coeff.real = ndimage.spline_filter(u.real, order=3, mode="mirror", output=np.float32)
        coeff.imag = ndimage.spline_filter(u.imag, order=3, mode="mirror", output=np.float32)
        self.padded = np.pad(coeff, self.PAD, mode="reflect")
        self.dx, self.dy = field.dx, field.dy
        self.ny, self.nx = u.shape
        self.xi1, self.eta1 = np.asarray(xi[0, :]), np.asarray(eta[:, 0])
        self.scale = np.float32(scale)

    def at(self, cx: float, cy: float) -> NDArray[np.complex64]:
        """``û_{a,0}(ξ′ − cx, η′ − cy)`` on the detector's grid, 0 outside the field's window."""
        fx = (self.xi1 - cx) / self.dx + self.nx // 2
        fy = (self.eta1 - cy) / self.dy + self.ny // 2
        x_in = (fx >= 0.0) & (fx <= self.nx - 1)
        y_in = (fy >= 0.0) & (fy <= self.ny - 1)
        ix = np.floor(np.where(x_in, fx, 0.0)).astype(np.int64)
        iy = np.floor(np.where(y_in, fy, 0.0)).astype(np.int64)
        wx = _cubic_weights(np.where(x_in, fx - ix, 0.0))
        wy = _cubic_weights(np.where(y_in, fy - iy, 0.0))
        cols = ix + self.PAD - 1
        rows = iy + self.PAD - 1
        low, high = int(rows.min()), int(rows.max()) + 4
        band = self.padded[low:high]
        along_x = wx[0][None, :] * band.take(cols, axis=1)
        for tap in range(1, 4):
            along_x += wx[tap][None, :] * band.take(cols + tap, axis=1)
        out = wy[0][:, None] * along_x.take(rows - low, axis=0)
        for tap in range(1, 4):
            out += wy[tap][:, None] * along_x.take(rows - low + tap, axis=0)
        out[~y_in, :] = 0.0
        out[:, ~x_in] = 0.0
        return self.scale * out


# --- L3 ------------------------------------------------------------------------------------------------------------


def pair_luts(
    sigma: F64,
    hats: F64,
    sigma0: float,
    fwhm_um: float,
    delta_min_um: float,
    delta_max_um: float,
    opl_ab_um: F64,
    coeff_ab: complex,
    *,
    per_fwhm: int = LUT_STEP_OF_FWHM,
    order: int = 1,
) -> tuple[cmp.CarrierFreeLUT, ...]:
    """One LUT per envelope node for one pair, on the frame's window ``[delta_min, delta_max]``; 0 outside it."""
    step = fwhm_um / per_fwhm
    return tuple(
        cmp.CarrierFreeLUT(
            sigma, row, sigma0, step, delta_min_um, delta_max_um, opl_ab_um=opl_ab_um, coeff_ab=coeff_ab, order=order
        )
        for row in hats
    )


def lut_term(
    a: cmp.ArmAtDetector,
    b: cmp.ArmAtDetector,
    lut: cmp.CarrierFreeLUT,
    sigma_k: float,
    tau_ab_um: F64 | None,
    *,
    residual_holds_tau: bool = True,
) -> NDArray[np.complex128]:
    """``amp_a·amp_b*·e^{+i2πσ_K τ_ab}·Γ_K(Δ_ab + τ_ab)``: the residuals hold ``−2πσ_K τ``, ``Γ`` puts it back per σ.
    With ``tau_ab_um = None`` this is plain L1, ``amp_a·amp_b*·Γ_K(Δ_ab)``; L5's envelopes hold no τ at all
    (``residual_holds_tau=False``). ``c_a c_b*`` and ``OPL_ab`` are inside the LUT."""
    delta_um = 1e3 * cmp.opd_map(a, b)
    if tau_ab_um is not None:
        delta_um = delta_um + tau_ab_um
    out = np.empty(delta_um.shape, np.complex128)
    two_pi_sigma = 2.0 * math.pi * sigma_k

    def fill(r: slice) -> None:
        out[r] = a.amp[r].astype(np.complex128) * np.conj(b.amp[r].astype(np.complex128)) * lut(delta_um[r])
        if tau_ab_um is not None and residual_holds_tau:
            out[r] *= np.exp(1j * two_pi_sigma * tau_ab_um[r])

    cmp.wfft.map_rows(delta_um.shape[0], fill)
    return out


def nodes_reach(band: Band, n_env: int) -> float:
    """How far from its nearest node a σ of the band can lie, for the nodes of ``envelope_nodes``."""
    nodes = envelope_nodes(band, n_env)
    half_spacing = 0.5 * float(np.max(np.diff(nodes))) if nodes.size > 1 else 0.0
    return max(half_spacing, band.sigma_hi - float(nodes[-1]), float(nodes[0]) - band.sigma_lo)


def lut_decision(
    band: Band, delta_lo_um: F64, delta_hi_um: F64, lit: NDArray[np.bool_], n_env: int, n_sigma_points: int
) -> dict[str, float | int | str]:
    """L3's test of plan line 284 on one pair: ``Δ_ab(P; σ)`` taken linear in σ from the band's edges, how far it moves
    between a σ and its node on the lit pixels. Returns the nodes the test asks for at ``n_env`` or more, and
    ``"direct"`` (L3 off) once they reach N_σ/2. The excursion at one node, F26's 1.8 rad, is what the first node has to
    answer."""
    span = band.sigma_hi - band.sigma_lo
    slope = float(np.max(np.abs(delta_hi_um - delta_lo_um)[lit])) / span if lit.any() else 0.0

    def excursion(count: int) -> float:
        return 2.0 * math.pi * band.sigma_hi * slope * nodes_reach(band, count)

    count = max(1, n_env)
    while lut_nodes_decision(excursion(count), count, n_sigma_points) == "more_nodes":
        count = count + 1 if count < 3 else 2 * count - 1
    return {
        "decision": lut_nodes_decision(excursion(count), count, n_sigma_points),
        "n_env": count,
        "excursion_rad": excursion(count),
        "excursion_given_rad": excursion(max(1, n_env)),
    }


# --- L4 ------------------------------------------------------------------------------------------------------------


def axis_counts(
    rule_x: AxisRule | None, rule_y: AxisRule | None, *, l4: bool, emitter_cap: int | None = None
) -> tuple[int, int, bool, bool]:
    """``(mx, my, zero_mutual, intensity_untrusted)``. An axis of zero extent has ``None`` and takes one point. Without
    L4 no axis falls below ``NO_L4_FLOOR``."""
    point = m_rule(0.0)

    def floored(rule: AxisRule) -> AxisRule:
        if l4 or rule.m >= NO_L4_FLOOR:
            return rule
        return AxisRule(NO_L4_FLOOR, max(rule.m_required, NO_L4_FLOOR), NO_L4_FLOOR, rule.m_coherence, rule.m_shift,
                        rule.m_local, rule.u, rule.s_over_w, rule.zero_mutual, rule.intensity_untrusted)  # fmt: skip

    grid = emitter_grid(
        floored(rule_x or point),
        floored(rule_y or point),
        **({} if emitter_cap is None else {"emitter_cap": emitter_cap}),
    )
    mx = 1 if rule_x is None else grid.mx
    my = 1 if rule_y is None else grid.my
    return mx, my, grid.zero_mutual, grid.intensity_untrusted
