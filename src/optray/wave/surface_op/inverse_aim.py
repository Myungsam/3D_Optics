"""a2 inverse-aimed ray-OPD surface operator (plan §2.3(a) a2 l.81-101, RC-1 alternative 2, RC-3; D14, D18-D20).

``build_operator`` is the ``SurfaceOperatorFactory`` behind ``ENTRYPOINTS["surface_op.ray"]``.

Planes (D14)
------------
- Input: the field's own plane, ``field.frame`` (origin on the chief ray at the first surface's
  intersection, local z along the incoming chief ray).
- Output: through the chief-ray intersection of the end surface (``end_surface_index``, element mode,
  inclusive; ``None`` = single surface), normal to the outgoing chief ray. With ``out_s_mm`` it is the
  plane normal to the chief ray at unfolded ``s = out_s_mm`` inside the traversed span (an interior
  section of an element). At call time the chief ray is re-traced from the input origin along
  ``field.frame`` z.
- Output x/y axes: the input axes carried along the chief ray by the shared transverse-basis rule
  (``geometry/basis.py``: Rodrigues at a refraction, ``x′ = reflect(x)``, ``y′ = z′ × x′`` at a mirror).
- ``s_out = field.s_mm + Σ`` signed chief-ray segment lengths (D19), or ``out_s_mm``.

s rule for ``out_s_mm`` (I3 R2 M3)
----------------------------------
The input plane is at ``field.s_mm`` and the chief hits follow at ``field.s_mm + Σ`` signed segment
lengths of the re-traced chief ray. At call time this one list checks the span (``ValueError``) and
picks the last surface crossed, the last hit at or before ``out_s_mm``; the plane lies in the medium
after it. The factory has no field yet: it puts the first hit at its vertex s plus its local z
(:func:`chief_hit_s`, exact for a chief through the vertex) and widens the span check by that local z,
because an off-vertex first hit has no pinned D19 label (the field's own ``s_mm`` decides).

Rays
----
Rays start on the input plane along the normals of the input reference wavefront (``plane``: local z;
``sphere_quad``: ``(α, β) = Re(ref_Q⁻¹)·r/n``; ``sphere_exact``: ``∇F`` of :func:`sphere_exact_phase`).
They are traced through a copy of the system cut after the last traversed surface, with the explicit
apertures removed so the maps stay smooth; the apertures come back as anti-aliased masks (D20, A3-ii).

Inverse aiming: on an ``n_rays`` × ``n_rays`` regular grid of landing points ``x_out`` covering the output
window (the input grid's extent and pitch), solve ``F(x_in) = x_land(x_in) − x_out = 0`` by vectorised
Newton, at most ``A2_NEWTON_MAX_ITER`` updates to ``A2_NEWTON_TOL_MM``. The start is ``L⁻¹·x_out`` with
``L = A + B·N_ref``, from the span 4×4 (``jacobian_seed`` blocks and chief gaps when given, else the
self-seeded central-difference 4×4 of 8 traced rays, RC-3) and the slope ``N_ref`` of the reference
directions. Every iteration refreshes the per-ray Jacobian by forward differences (``A2_FD_STEP_MM``) in
the same trace call (the first one traces the difference rays only where the base ray lands: unreachable
landing points fail there, and a failed node's Jacobian is never read); the converged one gives the
amplitude. A step that leaves the traceable domain is
halved back toward the last good point. Nodes still unconverged are restarted from their nearest
converged node (continuation, ``CONTINUATION_PASSES``), which reaches the strongly stretched rim of a
steep surface that a linear start misses.

Field (D18: phase = −k0·OPL; the chief carrier is not stored)
-------------------------------------------------------------
``u_out(x_out) = u_in(x_in) · |det J|^(−1/2) · exp(i·D)`` with
``D = φ_ref,in(x_in) − k0·(OPL(x_in) − OPL_chief) − φ_ref,out(x_out)`` and ``J = ∂x_out/∂x_in``, so
Σ|u|²·dx·dy is conserved. ``u_in`` is read with a cubic regular-grid spline (``map_coordinates``,
``A2_SPLINE_ORDER``) at full resolution; the smooth node maps (x_in, y_in, D, |det J|^(−1/2) and the hit
points on aperture surfaces) are raised from the ray grid to the output pixels by a bicubic
``RectBivariateSpline``. With ``n_rays`` ≥ the grid size the rays are traced at the pixels directly.

The output pilot is ``Q′ = (A·Q + B)(C·Q + D)⁻¹`` with the self-seeded 4×4 (the field's frames). The
output reference is the exact sphere of that pilot, ``R_i = s_out − s_waist_i`` (``sphere_exact``), or
``plane`` when the output pilot is POP ``in``. Any reference is exact here (the residual absorbs the
difference), so radii equal within ``ISOTROPY_SNAP_REL`` are made equal.

Holes: ray-grid nodes that miss, TIR, fail Newton or turn back get amplitude 0. Their node values are
copied from the nearest valid node (finite spline) and the node validity, interpolated bilinearly, is a
soft mask on the pixels.

The amplitude has no extra obliquity factor ``cos θ_in / cos θ_out``: the Jacobian is taken between the
actual (tilted) input and output planes, so it already holds the projection of the ray tube onto them,
and Σ|u|²·dx·dy (AC-10, ASM-unitary) is the conserved quantity. The physical flux n·cos θ·|u|² would
need ``n_in·cos θ_in / (n_out·cos θ_out)``; measured on AL100200G S1 and 45-089 S1 (θ_out ≤ 14.6°, on
and off axis) the cos part alone moves Σ|u|² by +0.29 to +0.54 % (growing as 1/cos θ − 1) and the full
factor by −34 to −40 %, so neither keeps the AC-10 energy (I3 fix lane report).

Diagnostics and warnings
------------------------
- ``energy_ratio`` = Σ|u_out|²/Σ|u_in|² (apertures included). The map alone (holes, power landing
  outside the output window) may change it by at most ``ENERGY_LOSS_WARN_REL``, else ``energy_loss``.
- ``map_energy_ratio`` (contract v1.12) = that map-alone ratio, Σ|u_in(x_in)|²·|det J|^(−1)·soft²/Σ|u_in|²:
  the output power the call would have without its apertures (D20 clipping excluded), for the build's
  loss ledger. It is the call's own (it depends on ``u``), computed from the cached map weight.
- A chief ray blocked by an aperture of the span is accepted (central obscurations need it): the
  factory re-traces it without apertures and every call warns ``energy_loss``; so does a beam whose
  power through the apertures is below ``BLOCKED_POWER_REL`` of the input.
- ``nyquist_ratio`` = max|∇φ|·d / ``NYQUIST_GRADIENT_LIMIT`` (vector norm) of the whole stored phase
  ``φ = arg u_in(x_in) + D`` over pixels above ``LIT_REL`` of the peak amplitude: D by finite differences,
  the input envelope by its wrap-safe per-pixel phase step on the input grid carried through the map
  (chain rule with ∂x_in/∂x_out). Above 1 -> ``nyquist``.
- ``theta_max_rad``: the steepest output ray over nodes lit above ``LIT_REL``.

Ray grid by tier (lead decision, I3 R2 M2): without ``n_rays`` each call uses
:func:`n_rays_for_grid` of the field grid, ``PREVIEW_N_RAYS`` = 64 up to the 256² preview and
``FULL_N_RAYS`` = ``A2_GRID`` = 128 above it (512² full). An explicit ``n_rays`` overrides the tier.

Map reuse (W6 row 4a; replay, contract v1.9 C2)
-----------------------------------------------
The rays, their landings, OPL, Jacobian, holes, aperture masks and the output plane, pilot and reference
depend on the input's plane, grid, medium, reference and pilot (``map_cache.plane_key``), never on the
envelope ``u``. A call keeps them as an :class:`_A2Map` (per output pixel: the input-grid coordinates it
samples and the multiplier ``|det J|^(−1/2)·soft·apertures·exp(i·D)`` in complex64, plus the u-free parts
of the diagnostics) in a thread-safe LRU (``map_cache.MapCache``) of ``MAP_CACHE_SIZE``; a later call with
the same key samples its own ``u`` there and multiplies, without tracing. For large grids the sampling
splits over ``wave.fft.thread_map``, within the caller's ``fft_threads()`` budget (plan R8; serial at 1).
Everything that depends on ``u`` is the call's own: the field, ``energy_ratio`` and its warnings,
``nyquist_ratio`` (the envelope's phase step through the map) and ``theta_max_rad``. So a cached call equals
a fresh trace of the same input to round-off, whatever the envelope's tilt (the rays follow the input
reference, not the envelope), and a tilt the map cannot carry warns ``nyquist`` as on a fresh trace. Any
other key (pitch, grid, plane or its tilt, medium, reference, pilot) traces afresh, and that map is kept
too. The build's own input reproduces its output bit for bit.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import distance_transform_edt, map_coordinates, spline_filter

from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import PARABASAL_EPS, Frame, RayBundle, RayFailure, TraceResult
from optray.contracts.wave_types import (
    A2_FD_STEP_MM,
    A2_GRID,
    A2_NEWTON_MAX_ITER,
    A2_NEWTON_TOL_MM,
    A2_SPLINE_ORDER,
    APERTURE_SUPERSAMPLE,
    ENERGY_LOSS_WARN_REL,
    FIELD_DTYPE,
    GRID_N_PREVIEW,
    NYQUIST_GRADIENT_LIMIT,
    DiagnosticKey,
    Field,
    JacobianSeed,
    Medium,
    PilotState,
    PropResult,
    Representation,
    WaveWarning,
    sphere_exact_phase,
)
from optray.contracts.zmx_types import LensSystem
from optray.geometry.apertures import aperture_mask
from optray.geometry.basis import transport_basis
from optray.geometry.frames import surface_frames
from optray.trace.tracer import trace
from optray.wave import cancel as wcancel
from optray.wave import fft as wfft
from optray.wave.pilot import apply_abcd, is_in
from optray.wave.propagators._common import check_inputs
from optray.wave.surface_op.map_cache import MapCache, plane_key
from optray.wave.surface_op.s_rule import SPAN_TOL_MM, check_out_s, chief_hit_s

F64 = NDArray[np.float64]
B1 = NDArray[np.bool_]

ISOTROPY_SNAP_REL = 1e-6
"""Output reference radii closer than this (relative) are made equal (rotationally symmetric case)."""
MIN_RAYS = 4
"""Smallest ray grid per axis (the bicubic spline needs 4 nodes)."""
LIT_REL = 1e-3
"""Nodes whose sampled input amplitude is below this fraction of the maximum do not count for θ_max."""
UNIT_TOL = 1e-9
"""A reference direction with α² + β² ≥ 1 (no forward ray) leaves a hole."""
CONTINUATION_PASSES = 3
"""Newton restarts (each ≤ ``A2_NEWTON_MAX_ITER`` updates) of unconverged nodes from their nearest converged node."""
PREVIEW_N_RAYS = 64
"""Ray grid per axis of the preview tier (fields up to ``GRID_N_PREVIEW``²): ≤ 6e-6 waves vs an independent
oracle on LA1131, 45-089 and AL100200G S1 at about a third of the 128-ray time (I3 R2 M2)."""
FULL_N_RAYS = A2_GRID
"""Ray grid per axis of the full tier (``GRID_N_DEFAULT``² and above): ≤ 3e-7 waves, 0.4-0.75 s per element at 512²."""
BLOCKED_POWER_REL = 1e-6
"""Output power below this fraction of the input (apertures included) warns that the beam is blocked."""
EDGE_SNAP_PX = 1e-6
"""Input sample points this far (pixels) past the grid edge read the edge sample (Newton and spline round-off)."""
SINGULAR_LIN_DET = 1e-12
"""A linear start map with |det| below this (mm²/mm²) falls back to the identity start."""
MAP_CACHE_SIZE = 2
"""Maps kept per operator (least recently used dropped): the build's own and one other input plane."""
SAMPLE_CHUNK_MIN = 1 << 16
"""Points per thread below which the sampling runs on the calling thread."""


@dataclass(frozen=True)
class _Plane:
    origin: F64  # (3,) global
    ex: F64
    ey: F64
    ez: F64

    @classmethod
    def from_frame(cls, frame: Frame) -> _Plane:
        m = np.asarray(frame.matrix, dtype=np.float64)
        return cls(m[:3, 3].copy(), m[:3, 0].copy(), m[:3, 1].copy(), m[:3, 2].copy())

    def frame(self) -> Frame:
        cols = (self.ex, self.ey, self.ez, self.origin)
        rows = tuple(tuple(float(c[i]) for c in cols) for i in range(3))
        return Frame((*rows, (0.0, 0.0, 0.0, 1.0)))  # type: ignore[arg-type]


@dataclass(frozen=True)
class _Landing:
    xy: F64  # (M, 2) landing point in output-plane coordinates
    cos: F64  # (M, 2) direction cosines along the output x/y axes
    opl: F64  # (M,) optical path from the start point to the output plane
    ok: B1  # (M,)
    ap_hits: tuple[F64, ...]  # (M, 2) local hit points, one per aperture surface


@dataclass(frozen=True, eq=False)
class _A2Map:
    """The u-free part of one call (module docstring, "Map reuse"); arrays are read-only."""

    coords: F64  # (2, ny, nx) input-grid pixel coordinates (row, col) sampled by each output pixel
    mult: NDArray[np.complex64]  # |det J|^(−1/2)·soft·apertures·exp(i·D)
    weight2: NDArray[np.float32]  # (|det J|^(−1/2)·soft)²: the map without the apertures (map loss)
    nyquist: NDArray[np.float32] | None  # (6, ny, nx) scaled chain-rule terms of the stored phase (_nyquist_ratio)
    node_coords: F64  # (2, M) input-grid pixel coordinates of the ray nodes (0 for holes)
    node_valid: B1  # (M,)
    node_sin2: F64  # (M,) squared transverse direction cosines of the output rays
    diagnostics: dict[DiagnosticKey, float]  # u-free: Newton residual, holes
    s_out: float
    representation: Representation
    ref_r: tuple[float, float] | None
    frame: Frame
    pilot: PilotState

    def _arrays(self) -> tuple[NDArray, ...]:
        arrays = (self.coords, self.mult, self.weight2, self.nyquist, self.node_coords, self.node_valid, self.node_sin2)
        return tuple(a for a in arrays if a is not None)

    def __post_init__(self) -> None:
        for a in self._arrays():
            a.setflags(write=False)

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self._arrays())


def _ref_cosines(field: Field, x: F64, y: F64) -> tuple[F64, F64]:
    """Direction cosines (α, β) of the input reference-wavefront normals at plane points (x, y)."""
    rep = field.representation
    if rep == "plane":
        return np.zeros_like(x), np.zeros_like(y)
    if rep == "sphere_quad":
        assert field.ref_Q is not None
        q = np.linalg.inv(field.ref_Q).real / field.n
        return q[0, 0] * x + q[0, 1] * y, q[1, 0] * x + q[1, 1] * y
    assert field.ref_R is not None
    rx, ry = field.ref_R
    ix = 0.0 if math.isinf(rx) else 1.0 / rx
    iy = 0.0 if math.isinf(ry) else 1.0 / ry
    tx2, ty2 = (x * ix) ** 2, (y * iy) ** 2
    st, sx, sy = np.sqrt(1.0 + tx2 + ty2), np.sqrt(1.0 + tx2), np.sqrt(1.0 + ty2)
    # OPL = n·F, so (α, β) = ∇F of the anamorphic F (wave_types docstring); an infinite radius adds 0
    a = np.zeros_like(x) if math.isinf(rx) else 0.5 * x * ix * (1.0 / st + 1.0 / sx)
    b = np.zeros_like(y) if math.isinf(ry) else 0.5 * y * iy * (1.0 / st + 1.0 / sy)
    if not math.isinf(ry):
        a = a + 0.5 * ry * x * ix * ix * (1.0 / st - 1.0 / sx)
    if not math.isinf(rx):
        b = b + 0.5 * rx * y * iy * iy * (1.0 / st - 1.0 / sy)
    return a, b


def _ref_phase(field: Field, x: F64, y: F64) -> F64:
    """``φ_ref`` (rad) of the field's representation at plane points (x, y)."""
    rep = field.representation
    if rep == "plane":
        return np.zeros_like(x)
    if rep == "sphere_quad":
        assert field.ref_Q is not None
        q = np.linalg.inv(field.ref_Q).real
        return -0.5 * field.k0_per_mm * (q[0, 0] * x * x + (q[0, 1] + q[1, 0]) * x * y + q[1, 1] * y * y)
    assert field.ref_R is not None
    return sphere_exact_phase(x, y, field.ref_R, field.k0_per_mm, field.n)


def _out_reference(pilot: PilotState) -> tuple[Representation, tuple[float, float] | None]:
    """``plane`` for a POP ``in`` pilot, else the exact sphere centred on the pilot focus."""
    if is_in(pilot):
        return "plane", None
    rx, ry = (pilot.s_mm - sw for sw in pilot.s_waist_mm)
    if not (math.isfinite(rx) and math.isfinite(ry)) or rx == 0.0 or ry == 0.0:
        return "plane", None
    if abs(rx - ry) <= ISOTROPY_SNAP_REL * max(abs(rx), abs(ry)):
        rx = ry = 0.5 * (rx + ry)
    return "sphere_exact", (rx, ry)


def _gap(length: float, n: float) -> F64:
    m = np.eye(4)
    m[0, 2] = m[1, 3] = length / n
    return m


def _solve2(j: F64, r: F64) -> tuple[F64, F64]:
    """Per-ray 2×2 solve ``J·s = r``; returns (s, det J). ``j`` is (M, 2, 2), ``r`` (M, 2)."""
    a, b, c, d = j[:, 0, 0], j[:, 0, 1], j[:, 1, 0], j[:, 1, 1]
    det = a * d - b * c
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.stack([(d * r[:, 0] - b * r[:, 1]) / det, (a * r[:, 1] - c * r[:, 0]) / det], axis=1)
    return s, det


def _fill_nearest(values: F64, valid: B1) -> F64:
    """Copy each invalid node from its nearest valid node (keeps the bicubic spline finite)."""
    if valid.all() or not valid.any():
        return np.where(valid, values, 0.0)
    idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return values[tuple(idx)]


def _pick_last(first: int, s: list[float], out_s_mm: float) -> int:
    """The last surface crossed before the plane at ``out_s_mm``: the last hit at or before it."""
    return first + max(i for i, si in enumerate(s) if si <= out_s_mm + SPAN_TOL_MM or i == 0)


class InverseAimOperator:
    """``SurfaceOperator`` of the a2 map (see the module docstring); built by :func:`build_operator`."""

    model = "ray"

    def __init__(
        self,
        system: LensSystem,
        glass: GlassProvider,
        surface_index: int,
        last_surface_index: int,
        wl_um: float,
        *,
        end_surface_index: int,
        out_s_mm: float | None,
        n_rays: int | None,
        jacobian_seed: JacobianSeed | None,
        chief_blocked_at: int | None = None,
        pinned: bool = False,
    ) -> None:
        self.surface_index = surface_index
        self.end_surface_index = end_surface_index
        self.out_s_mm = out_s_mm
        self._last = last_surface_index  # last surface the rays cross before the output plane
        self._wl_um = wl_um
        self._n_rays = n_rays  # None: by the field's grid tier at call time
        self._seed = jacobian_seed
        self._chief_blocked_at = chief_blocked_at  # surface whose aperture blocks the factory's chief ray
        self._pinned = pinned  # ``_last`` was picked by the call-time s rule of a parent operator
        self._source = system
        self._glass = glass
        self._siblings: dict[int, InverseAimOperator] = {}
        self._siblings_lock = threading.Lock()
        self._maps = MapCache(MAP_CACHE_SIZE)
        surfaces = system.surfaces[: last_surface_index + 1]
        self._system = replace(
            system,
            surfaces=tuple(replace(s, apertures=()) for s in surfaces),
            stop_index=min(system.stop_index, last_surface_index),
        )
        self._media = glass.indices(self._system, wl_um)
        self._span = range(surface_index, last_surface_index + 1)
        self._ap_surfaces = tuple(surfaces[k] for k in self._span if surfaces[k].apertures)
        frames = surface_frames(self._system)
        self._ap_frames = tuple(np.asarray(frames[s.index].matrix, dtype=np.float64) for s in self._ap_surfaces)

    @property
    def n_in(self) -> float:
        return self._media[self.surface_index - 1]

    @property
    def n_out(self) -> float:
        return self._media[self._last]

    @property
    def map_nbytes(self) -> int:
        """Bytes held by the cached maps of this operator and its siblings (module docstring, "Map reuse")."""
        with self._siblings_lock:
            siblings = list(self._siblings.values())
        return self._maps.nbytes + sum(s.map_nbytes for s in siblings)

    # --- tracing -----------------------------------------------------------------------------------

    def _trace(self, pos: F64, dirs: F64) -> TraceResult:
        bundle = RayBundle(pos=pos, dir=dirs, wl_um=self._wl_um, surface_index=self.surface_index)
        return trace(self._system, bundle, self._glass, start_surface=self.surface_index)

    def _land(self, res: TraceResult, plane: _Plane) -> _Landing:
        p, d, o = res.pos[-1], res.dir[-1], res.opl[-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            dz = d @ plane.ez
            t = ((plane.origin - p) @ plane.ez) / dz
            q = p + t[:, None] * d - plane.origin
        hits = []
        for surface, m in zip(self._ap_surfaces, self._ap_frames, strict=True):
            local = (res.pos[surface.index - self.surface_index + 1] - m[:3, 3]) @ m[:3, :3]
            hits.append(local[:, :2])
        return _Landing(
            xy=np.stack([q @ plane.ex, q @ plane.ey], axis=1),
            cos=np.stack([d @ plane.ex, d @ plane.ey], axis=1),
            opl=o + self.n_out * t,
            ok=res.valid & (dz > 0.0) & np.isfinite(t),
            ap_hits=tuple(hits),
        )

    def _planes(self, field: Field) -> tuple[_Plane, _Plane, float, list[float], float, list[float]]:
        """Input plane, output plane, output s, chief segment lengths per step (last = to the output
        plane), the chief OPL from the input origin to the output origin and the call-time s of each
        chief hit (module docstring, s rule)."""
        inp = _Plane.from_frame(field.frame)
        res = self._trace(inp.origin[None, :], inp.ez[None, :])
        if not res.valid[0]:
            raise ValueError(f"surface operator {self.surface_index}: the chief ray from the field origin failed")
        pos, dirs = res.pos[:, 0], res.dir[:, 0]
        basis = np.stack([inp.ex, inp.ey])
        s = field.s_mm
        seg, hits = [], []
        for row, k in enumerate(self._span, start=1):
            seg.append(float((pos[row] - pos[row - 1]) @ dirs[row - 1]))
            s += seg[-1]
            hits.append(s)
            basis = transport_basis(basis, dirs[row - 1], dirs[row], self._system.surfaces[k].is_mirror)
        length = 0.0 if self.out_s_mm is None else self.out_s_mm - s
        ez = dirs[-1]
        out = _Plane(pos[-1] + length * ez, basis[0], basis[1], ez)
        return inp, out, s + length, [*seg, length], float(res.opl[-1, 0]) + self.n_out * length, hits

    def _shoot(self, field: Field, inp: _Plane, xy: F64) -> tuple[F64, F64, B1]:
        """Start points and reference directions (global) of rays at input-plane points ``xy``."""
        a, b = _ref_cosines(field, xy[:, 0], xy[:, 1])
        g2 = 1.0 - a * a - b * b
        ok = g2 > UNIT_TOL
        g = np.sqrt(np.where(ok, g2, 1.0))
        a, b = np.where(ok, a, 0.0), np.where(ok, b, 0.0)
        dirs = a[:, None] * inp.ex + b[:, None] * inp.ey + g[:, None] * inp.ez
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        pos = inp.origin + xy[:, :1] * inp.ex + xy[:, 1:] * inp.ey
        return pos, dirs, ok

    def _evaluate(self, field: Field, inp: _Plane, out: _Plane, xy: F64, split: bool = False) -> tuple[_Landing, F64]:
        """Landing at ``xy`` and its forward-difference Jacobian ``∂x_out/∂x_in`` (M, 2, 2), one trace call.
        With ``split`` the base rays are traced first and the difference rays only where the base ray lands (a
        node whose base ray fails is not ok either way and its Jacobian is never read): fewer rays when many fail,
        the same values per ray."""
        m = xy.shape[0]
        h = A2_FD_STEP_MM
        if not split:
            pos, dirs, fwd = self._shoot(field, inp, np.concatenate([xy, xy + [h, 0.0], xy + [0.0, h]]))
            land = self._land(self._trace(pos, dirs), out)
            ok = (land.ok & fwd).reshape(3, m).all(axis=0)
            jac = np.stack([land.xy[m : 2 * m] - land.xy[:m], land.xy[2 * m :] - land.xy[:m]], axis=2) / h
            base = _Landing(land.xy[:m], land.cos[:m], land.opl[:m], ok, tuple(a[:m] for a in land.ap_hits))
            return base, jac
        pos, dirs, fwd = self._shoot(field, inp, xy)
        land = self._land(self._trace(pos, dirs), out)
        ok = land.ok & fwd
        jac = np.full((m, 2, 2), np.nan)
        lit = np.flatnonzero(ok)
        if lit.size:
            sub, k = xy[lit], lit.size
            pos, dirs, fwd = self._shoot(field, inp, np.concatenate([sub + [h, 0.0], sub + [0.0, h]]))
            fd = self._land(self._trace(pos, dirs), out)
            ok[lit] = (fd.ok & fwd).reshape(2, k).all(axis=0)
            jac[lit] = np.stack([fd.xy[:k] - land.xy[lit], fd.xy[k:] - land.xy[lit]], axis=2) / h
        return _Landing(land.xy, land.cos, land.opl, ok, land.ap_hits), jac

    def _abcd(self, inp: _Plane, out: _Plane) -> F64:
        """Self-seeded reduced 4×4 ``[x, y, n·α, n·β]`` of the span by central differences (PARABASAL_EPS)."""
        ep, ed = PARABASAL_EPS
        pert = np.zeros((8, 4))
        for j, e in enumerate((ep, ep, ed, ed)):
            pert[2 * j, j], pert[2 * j + 1, j] = e, -e
        a, b = pert[:, 2], pert[:, 3]
        dirs = a[:, None] * inp.ex + b[:, None] * inp.ey + np.sqrt(1.0 - a * a - b * b)[:, None] * inp.ez
        pos = inp.origin + pert[:, :1] * inp.ex + pert[:, 1:2] * inp.ey
        land = self._land(self._trace(pos, dirs), out)
        if not land.ok.all():
            raise ValueError(f"surface operator {self.surface_index}: parabasal rays around the chief ray failed")
        v = np.concatenate([land.xy, self.n_out * land.cos], axis=1)
        m = np.empty((4, 4))
        for j, e in enumerate((ep, ep, self.n_in * ed, self.n_in * ed)):
            m[:, j] = (v[2 * j] - v[2 * j + 1]) / (2.0 * e)
        return m

    def _start_matrix(self, field: Field, m_self: F64, seg: list[float]) -> F64:
        """``L = A + B·N_ref``, the linear landing map of the reference rays (seed blocks when given)."""
        m = m_self
        if self._seed is not None:
            m = np.eye(4)
            for i, k in enumerate(self._span):
                if i > 0:
                    m = _gap(seg[i], self._media[k - 1]) @ m
                m = np.asarray(self._seed(k), dtype=np.float64) @ m
            m = _gap(seg[-1], self.n_out) @ m
        e = PARABASAL_EPS[0]
        ax, bx = _ref_cosines(field, np.array([e, -e]), np.zeros(2))
        ay, by = _ref_cosines(field, np.zeros(2), np.array([e, -e]))
        n_ref = self.n_in * np.array([[ax[0] - ax[1], ay[0] - ay[1]], [bx[0] - bx[1], by[0] - by[1]]]) / (2.0 * e)
        lin = m[:2, :2] + m[:2, 2:] @ n_ref
        if not np.all(np.isfinite(lin)) or abs(np.linalg.det(lin)) < SINGULAR_LIN_DET:
            return np.eye(2)
        return lin

    def _invert(self, field: Field, inp: _Plane, out: _Plane, target: F64, shape: tuple[int, int], lin: F64):
        """Newton from ``L⁻¹·x_out``, then up to ``CONTINUATION_PASSES`` restarts of the unconverged nodes
        from their nearest converged node (``x_in + J⁻¹·Δx_out``), for strongly non-linear rims."""
        sol = self._newton(field, inp, out, target, np.linalg.solve(lin, target.T).T)
        done = sol[5]
        for _ in range(CONTINUATION_PASSES):
            if done.all() or not done.any():
                break
            wcancel.poll()  # a cancelled build stops between passes (I6 R2; reads the token only)
            grid = ~done.reshape(shape)
            idx = distance_transform_edt(grid, return_distances=False, return_indices=True)
            near = np.ravel_multi_index(tuple(idx), shape)
            redo = np.flatnonzero(~done)
            src = near.ravel()[redo]
            step, _ = _solve2(sol[1][src], target[redo] - target[src])
            again = self._newton(field, inp, out, target[redo], sol[0][src] + step)
            if not again[5].any():
                break
            for whole, part in zip(sol, again, strict=True):
                if isinstance(whole, tuple):
                    for w, p in zip(whole, part, strict=True):
                        w[redo] = np.where(again[5][:, None], p, w[redo])
                else:
                    keep = again[5].reshape((-1,) + (1,) * (whole.ndim - 1))
                    whole[redo] = np.where(keep, part, whole[redo])
        return sol

    def _newton(self, field: Field, inp: _Plane, out: _Plane, target: F64, x: F64):
        """Vectorised Newton from starts ``x``; returns (x_in, J, OPL, cos_out, aperture hits, converged, residual)."""
        m = target.shape[0]
        x = x.copy()
        xs, js = np.full((m, 2), np.nan), np.full((m, 2, 2), np.nan)
        opl, cos, resid = np.full(m, np.nan), np.full((m, 2), np.nan), np.full(m, np.nan)
        hits = tuple(np.full((m, 2), np.nan) for _ in self._ap_surfaces)
        done = np.zeros(m, dtype=bool)
        prev, last_step = x.copy(), np.zeros((m, 2))
        active = np.arange(m)
        for it in range(A2_NEWTON_MAX_ITER + 1):
            if active.size == 0:
                break
            wcancel.poll()  # each Newton iteration (I6 R2)
            # the first update starts from the linear or continuation guess, where the rays of landing points
            # outside the span's reach fail: trace their difference rays only where the base ray lands
            land, jac = self._evaluate(field, inp, out, x[active], split=it == 0)
            r = land.xy - target[active]
            err = np.max(np.abs(r), axis=1)
            conv = land.ok & (err <= A2_NEWTON_TOL_MM)
            idx = active[conv]
            done[idx], xs[idx], js[idx], resid[idx] = True, x[idx], jac[conv], err[conv]
            opl[idx], cos[idx] = land.opl[conv], land.cos[conv]
            for h, a in zip(hits, land.ap_hits, strict=True):
                h[idx] = a[conv]
            if it == A2_NEWTON_MAX_ITER:
                break
            step, _ = _solve2(jac, r)
            good = ~conv & land.ok & np.all(np.isfinite(step), axis=1)
            # a step that left the traceable domain is halved back toward the last good point
            retry = ~conv & ~land.ok & np.any(last_step[active] != 0.0, axis=1)
            ia, ir = active[good], active[retry]
            prev[ia], last_step[ia] = x[ia], step[good]
            x[ia] = x[ia] - step[good]
            last_step[ir] *= 0.5
            x[ir] = prev[ir] - last_step[ir]
            active = active[good | retry]
        return xs, js, opl, cos, hits, done, resid

    # --- operator ----------------------------------------------------------------------------------

    def __call__(self, field: Field, pilot: PilotState) -> PropResult:
        if field.representation == "pupil_dc":
            raise ValueError("a2 surface operator needs a spatial field, not pupil_dc")
        check_inputs(field, pilot, 0.0, Medium(self.n_in, None))
        key = plane_key(field, pilot)
        cached = self._maps.get(key)
        if isinstance(cached, _A2Map):
            return self._apply(cached, field)
        inp, out, s_out, seg, opl_chief, hits = self._planes(field)
        if self.out_s_mm is not None and not self._pinned:
            check_out_s(hits, self.out_s_mm)
            last = _pick_last(self.surface_index, hits, self.out_s_mm)
            if last != self._last:
                return self._sibling(last)(field, pilot)
        built = self._map(field, pilot, inp, out, s_out, seg, opl_chief)
        self._maps.put(key, built)
        return self._apply(built, field)

    def _map(
        self,
        field: Field,
        pilot: PilotState,
        inp: _Plane,
        out: _Plane,
        s_out: float,
        seg: list[float],
        opl_chief: float,
    ) -> _A2Map:
        """Trace the map of this input plane, grid, reference and pilot (module docstring)."""
        out_frame = out.frame()
        m_self = self._abcd(inp, out)
        pilot_out = replace(apply_abcd(pilot, m_self, self.n_out, frame=out_frame), s_mm=s_out)
        rep, ref_r = _out_reference(pilot_out)

        ny, nx = field.u.shape
        px = (np.arange(nx) - nx // 2) * field.dx
        py = (np.arange(ny) - ny // 2) * field.dy
        n_rays = n_rays_for_grid(max(nx, ny)) if self._n_rays is None else self._n_rays
        direct = n_rays >= max(nx, ny)
        gx = px if direct else np.linspace(px[0], px[-1], n_rays)
        gy = py if direct else np.linspace(py[0], py[-1], n_rays)
        tx, ty = np.meshgrid(gx, gy)
        target = np.stack([tx.ravel(), ty.ravel()], axis=1)

        shape = (gy.size, gx.size)
        lin = self._start_matrix(field, m_self, seg)
        xs, js, opl, cos, hits, done, resid = self._invert(field, inp, out, target, shape, lin)
        _, det = _solve2(np.nan_to_num(js), np.zeros((target.shape[0], 2)))
        valid = done & np.isfinite(det) & (det != 0.0)
        k0 = field.k0_per_mm
        out_ref = (
            np.zeros(target.shape[0])
            if ref_r is None
            else sphere_exact_phase(target[:, 0], target[:, 1], ref_r, k0, self.n_out)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            amp = np.abs(det) ** -0.5
            phase = _ref_phase(field, xs[:, 0], xs[:, 1]) - k0 * (opl - opl_chief) - out_ref

        wcancel.poll()
        vmask = valid.reshape(shape)
        node_maps = [xs[:, 0], xs[:, 1], phase, amp, *(h[:, i] for h in hits for i in (0, 1))]
        nodes = [_fill_nearest(v.reshape(shape), vmask) for v in node_maps]
        if direct:
            pix, soft = nodes, vmask.astype(np.float64)
        else:
            pix = [RectBivariateSpline(gy, gx, v, kx=3, ky=3)(py, px) for v in nodes]
            soft = RectBivariateSpline(gy, gx, vmask.astype(np.float64), kx=1, ky=1)(py, px)
            soft = np.clip(soft, 0.0, 1.0)

        apertures = np.ones_like(soft)
        for i, surface in enumerate(self._ap_surfaces):
            wcancel.poll()  # each aperture surface's mask
            scale = _footprint_scale(nodes[4 + 2 * i], nodes[5 + 2 * i], gx, gy, vmask)
            apertures = apertures * aperture_mask(
                surface, pix[4 + 2 * i], pix[5 + 2 * i], scale * field.dx, scale * field.dy, APERTURE_SUPERSAMPLE
            )

        wcancel.poll()
        x_in, y_in, d_pix, a_pix = pix[:4]
        weight = a_pix * soft
        nyquist = None
        if ny >= 2 and nx >= 2:
            dx, dy = field.dx, field.dy
            d_y, d_x = np.gradient(d_pix, dy, dx)
            xin_y, xin_x = np.gradient(x_in, dy, dx)
            yin_y, yin_x = np.gradient(y_in, dy, dx)
            terms = (d_x * dx, d_y * dy, xin_x * dx, yin_x * dx, xin_y * dy, yin_y * dy)
            nyquist = np.stack(terms).astype(np.float32)
        diagnostics: dict[DiagnosticKey, float] = {
            "newton_max_residual_mm": float(np.max(resid[valid])) if valid.any() else math.nan,
            "n_holes": float(np.count_nonzero(~valid)),
        }
        return _A2Map(
            coords=_pixel_coords(field, x_in, y_in),
            mult=(weight * apertures * np.exp(1j * d_pix)).astype(np.complex64),
            weight2=(weight * weight).astype(np.float32),
            nyquist=nyquist,
            node_coords=_pixel_coords(field, np.where(valid, xs[:, 0], 0.0), np.where(valid, xs[:, 1], 0.0)),
            node_valid=valid,
            node_sin2=np.sum(np.nan_to_num(cos) ** 2, axis=1),
            diagnostics=diagnostics,
            s_out=s_out,
            representation=rep,
            ref_r=ref_r,
            frame=out_frame,
            pilot=pilot_out,
        )

    def _apply(self, m: _A2Map, field: Field) -> PropResult:
        """The call's own envelope through the map ``m`` (module docstring, "Map reuse")."""
        wcancel.poll()
        sample = _Sampler(field)
        u_samp = sample.at(m.coords)
        u_out = u_samp * m.mult

        diagnostics = dict(m.diagnostics)
        valid = m.node_valid
        lit = np.abs(sample.at(m.node_coords))
        lit = valid & (lit > LIT_REL * lit.max(initial=0.0))
        if lit.any():
            diagnostics["theta_max_rad"] = float(np.arcsin(np.sqrt(np.clip(m.node_sin2[lit].max(), 0.0, 1.0))))
        warnings: list[WaveWarning] = []
        span = f"{self.surface_index}..{self._last}"
        p_in = float(np.sum(np.abs(field.u) ** 2, dtype=np.float64))
        amp_out = np.abs(u_out)
        if p_in > 0.0:
            ratio = float(np.sum(amp_out**2)) / p_in
            diagnostics["energy_ratio"] = ratio
            map_ratio = float(np.sum(np.abs(u_samp) ** 2 * m.weight2)) / p_in
            diagnostics["map_energy_ratio"] = map_ratio
            if abs(map_ratio - 1.0) > ENERGY_LOSS_WARN_REL:
                text = f"면 {span} a2 사상 손실 (구멍, 창 밖): P = {map_ratio:.4f} (허용 ±{ENERGY_LOSS_WARN_REL:g})"
                warnings.append(("energy_loss", text))
            if self._chief_blocked_at is not None:
                warnings.append(
                    ("energy_loss", f"면 {self._chief_blocked_at} 구경이 chief ray를 가림: P_out/P_in = {ratio:.4f}")
                )
            elif ratio < BLOCKED_POWER_REL:
                warnings.append(("energy_loss", f"면 {span} 구경이 빔을 모두 가림: P_out/P_in = {ratio:.2e}"))
        ratio = _nyquist_ratio(field, m.coords, m.nyquist, amp_out > LIT_REL * amp_out.max(initial=0.0))
        diagnostics["nyquist_ratio"] = ratio
        if ratio > 1.0:
            warnings.append(("nyquist", f"면 {self.surface_index} a2 잔여 위상이 Nyquist 한계를 넘음 (비 {ratio:.2f})"))

        new_field = Field(
            u=u_out.astype(FIELD_DTYPE),
            dx=field.dx,
            dy=field.dy,
            wl0_um=field.wl0_um,
            n=self.n_out,
            s_mm=m.s_out,
            representation=m.representation,
            ref_Q=None,
            ref_R=m.ref_r,
            frame=m.frame,
        )
        return PropResult(field=new_field, pilot=m.pilot, diagnostics=diagnostics, warnings=tuple(warnings))

    def _sibling(self, last: int) -> InverseAimOperator:
        """The operator whose rays stop after surface ``last`` (picked by the call-time s rule)."""
        blocked = self._chief_blocked_at  # a block behind the sibling's last surface never reaches it
        with self._siblings_lock:
            if last not in self._siblings:
                self._siblings[last] = InverseAimOperator(
                    self._source,
                    self._glass,
                    self.surface_index,
                    last,
                    self._wl_um,
                    end_surface_index=self.end_surface_index,
                    out_s_mm=self.out_s_mm,
                    n_rays=self._n_rays,
                    jacobian_seed=self._seed,
                    chief_blocked_at=blocked if blocked is not None and blocked <= last else None,
                    pinned=True,
                )
            return self._siblings[last]


def _run(calls: list[tuple], big: bool) -> list[NDArray]:
    """``fn(*args, **kw)`` for each ``(fn, args, kw)``, in order: on ``wave.fft.thread_map`` (at most the caller's
    ``fft_threads()`` at once, serial at 1) when the work is ``big``, else on the calling thread."""
    if not big or len(calls) < 2 or wfft.fft_threads() < 2:
        return [fn(*args, **kw) for fn, args, kw in calls]
    return wfft.thread_map(lambda call: call[0](*call[1], **call[2]), calls)


class _Sampler:
    """Cubic regular-grid spline of a field's envelope at input-grid pixel coordinates (zero outside the grid).
    Large grids run the real and imaginary parts, and chunks of the points, within the caller's ``fft_threads()``
    budget (``scipy.ndimage`` releases the GIL; every point is evaluated alone, so the result is the same)."""

    def __init__(self, field: Field) -> None:
        u = field.u.astype(np.complex128)
        filt = [(spline_filter, (part,), {"order": A2_SPLINE_ORDER}) for part in (u.real, u.imag)]
        self._re, self._im = _run(filt, u.size >= SAMPLE_CHUNK_MIN)

    def at(self, coords: F64) -> NDArray[np.complex128]:
        """Samples at ``coords`` (row, col) from :func:`_pixel_coords`."""
        kw = {"order": A2_SPLINE_ORDER, "mode": "constant", "cval": 0.0, "prefilter": False}
        flat = coords.reshape(2, -1)
        k = max(1, min(wfft.fft_threads() // 2, flat.shape[1] // SAMPLE_CHUNK_MIN))
        parts = np.array_split(flat, k, axis=1)
        calls = [(map_coordinates, (a, p), kw) for a in (self._re, self._im) for p in parts]
        out = _run(calls, flat.shape[1] >= SAMPLE_CHUNK_MIN)
        re, im = np.concatenate(out[:k]), np.concatenate(out[k:])
        return (re + 1j * im).reshape(coords.shape[1:])


def _pixel_coords(field: Field, x: F64, y: F64) -> F64:
    """(row, col) input-grid pixel coordinates of frame-plane points, edge-snapped (:func:`_snap_edges`)."""
    ny, nx = field.u.shape
    rows = _snap_edges(np.asarray(y) / field.dy + ny // 2, ny)
    return np.stack([rows, _snap_edges(np.asarray(x) / field.dx + nx // 2, nx)])


def n_rays_for_grid(n_grid: int) -> int:
    """Ray grid per axis for a field of ``n_grid`` pixels per axis: ``PREVIEW_N_RAYS`` up to
    ``GRID_N_PREVIEW``, else ``FULL_N_RAYS``."""
    return PREVIEW_N_RAYS if n_grid <= GRID_N_PREVIEW else FULL_N_RAYS


def _snap_edges(c: F64, n: int) -> F64:
    """Pixel coordinates within ``EDGE_SNAP_PX`` outside ``[0, n − 1]`` moved onto the edge sample
    (``map_coordinates`` with ``mode="constant"`` returns 0 just past the last sample)."""
    c = np.where((c < 0.0) & (c > -EDGE_SNAP_PX), 0.0, c)
    return np.where((c > n - 1) & (c < n - 1 + EDGE_SNAP_PX), n - 1, c)


def _footprint_scale(hx: F64, hy: F64, gx: F64, gy: F64, valid: B1) -> float:
    """Median linear scale of the output-pixel footprint on an aperture surface (anti-aliasing pitch)."""
    if gx.size < 2 or gy.size < 2 or not valid.any():
        return 1.0
    jxx, jxy = np.gradient(hx, gy, gx)[::-1]
    jyx, jyy = np.gradient(hy, gy, gx)[::-1]
    return float(np.median(np.sqrt(np.abs(jxx * jyy - jxy * jyx))[valid]))


def _envelope_gradient(field: Field) -> tuple[F64, F64]:
    """Phase gradient (rad/mm) of the field envelope on its own grid: wrap-safe forward differences
    ``arg(u[i+1]·conj(u[i]))`` (exact up to π per pixel), the last row/column repeated; in the envelope's
    own precision (complex64: float32 steps, ample for a ratio against the Nyquist limit)."""
    u = np.asarray(field.u)
    real = np.finfo(u.dtype).dtype
    gx, gy = np.zeros(u.shape, real), np.zeros(u.shape, real)
    if u.shape[1] > 1:
        gx[:, :-1] = np.angle(u[:, 1:] * np.conj(u[:, :-1])) / field.dx
        gx[:, -1] = gx[:, -2]
    if u.shape[0] > 1:
        gy[:-1, :] = np.angle(u[1:, :] * np.conj(u[:-1, :])) / field.dy
        gy[-1, :] = gy[-2, :]
    return gx, gy


def _nyquist_ratio(field: Field, coords: F64, terms: NDArray[np.float32] | None, lit: B1) -> float:
    """``max|∇φ|·d / NYQUIST_GRADIENT_LIMIT`` over lit pixels, φ = arg u_in(x_in) + D (module docstring):
    ``terms`` = (∂D/∂x·dx, ∂D/∂y·dy, ∂x_in/∂x·dx, ∂y_in/∂x·dx, ∂x_in/∂y·dy, ∂y_in/∂y·dy) of the map, the input
    envelope's gradient sampled at ``coords`` and carried through it (chain rule)."""
    if terms is None or not lit.any():
        return 0.0
    at = coords[:, lit]
    kw = {"order": 1, "mode": "nearest"}
    calls = [(map_coordinates, (g, at), kw) for g in _envelope_gradient(field)]
    ex, ey = _run(calls, at.shape[1] >= SAMPLE_CHUNK_MIN)
    t = terms[:, lit]
    tx = t[0] + ex * t[2] + ey * t[3]
    ty = t[1] + ex * t[4] + ey * t[5]
    return float(np.hypot(tx, ty).max()) / NYQUIST_GRADIENT_LIMIT


def build_operator(
    system: LensSystem,
    glass: GlassProvider,
    chief: TraceResult,
    surface_index: int,
    wl_um: float,
    *,
    end_surface_index: int | None = None,
    out_s_mm: float | None = None,
    n_rays: int | None = None,
    jacobian_seed: JacobianSeed | None = None,
) -> InverseAimOperator:
    """``SurfaceOperatorFactory`` (D14) for the a2 inverse-aimed ray-OPD map (module docstring).

    Raises ``ValueError`` for surface indices outside ``1..len(surfaces) − 1`` or reversed,
    ``n_rays < MIN_RAYS``, a ``chief`` that does not cover the traversed surfaces, or an ``out_s_mm``
    outside the traversed span (factory-time s rule, :func:`chief_hit_s`; the call re-checks it with the
    field's own s). A chief blocked by an aperture of the span is re-traced without apertures and
    accepted; the calls warn ``energy_loss``. ``n_rays=None`` picks the ray grid per call by the field's
    grid tier (:func:`n_rays_for_grid`)."""
    count = len(system.surfaces)
    end = surface_index if end_surface_index is None else end_surface_index
    if not 1 <= surface_index <= end < count:
        raise ValueError(f"surface span {surface_index}..{end} outside 1..{count - 1}")
    if n_rays is not None and n_rays < MIN_RAYS:
        raise ValueError(f"n_rays must be >= {MIN_RAYS}, got {n_rays}")
    first_row, end_row = surface_index - chief.start_surface + 1, end - chief.start_surface + 1
    blocked = None
    fail_at = int(chief.fail_surface[0])
    if first_row >= 1 and int(chief.fail_reason[0]) == RayFailure.VIGNETTED and surface_index <= fail_at <= end:
        blocked = fail_at
        free = replace(system, surfaces=tuple(replace(s, apertures=()) for s in system.surfaces))
        row = first_row - 1
        start = RayBundle(chief.pos[row, :1], chief.dir[row, :1], wl_um, surface_index=surface_index)
        chief = trace(free, start, glass, start_surface=surface_index)
        first_row, end_row = 1, end - surface_index + 1
    if first_row < 1 or end_row >= chief.pos.shape[0] or not np.all(np.isfinite(chief.pos[first_row : end_row + 1, 0])):
        raise ValueError(f"chief ray does not cover surfaces {surface_index}..{end}")
    if out_s_mm is not None:
        s, slack = chief_hit_s(system, chief, surface_index, end)
        check_out_s(s, out_s_mm, slack)
    return InverseAimOperator(
        system,
        glass,
        surface_index,
        end,
        wl_um,
        end_surface_index=end,
        out_s_mm=out_s_mm,
        n_rays=n_rays,
        jacobian_seed=jacobian_seed,
        chief_blocked_at=blocked,
    )
