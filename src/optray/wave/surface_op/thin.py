"""a1 thin-element surface operator (plan §2.3(a) a1; ``ENTRYPOINTS["surface_op.thin"]``).

The surface is a zero-thickness phase screen on the input tangent plane. A ray leaving the input
plane point P along the incoming chief direction meets the surface at S (t = |PS|, exact
intersection with the kind's sag) and is carried back (virtually if t_out < 0) along the outgoing
chief direction to the output plane through the chief hit point:

    OPL(P) = n·t + n′·t_out (+ ``-ρ²/(2f)`` for PARAXIAL),    t_out = −(S − O)·d_out,
    field *= exp(−i·k0·OPL(P))                                      (D18).

For a normal-incidence refracting surface this is ``exp(+i·k0·(n′ − n)·sag)``. There is no landing
remap and no amplitude change (the Jacobian of the a2 operator), so the result is a pure phase
screen times the explicit apertures (D20; DIAM never clips). It is the a2 negative control and a
fast path for weak surfaces, and is only a model near normal incidence.

Output field (single surface, zero thickness):

- ``s_mm`` unchanged, ``n`` = index after the surface, same grid, ``wl0_um``;
- frame: origin unchanged, local z = outgoing chief direction; the transverse axes follow the input
  axes by the shared rule of ``geometry/basis.py`` (Rodrigues rotation; reflection mirrors x and
  flips y so the frame stays right-handed, the array is flipped along y accordingly);
- the center-pixel gradient of the OPL is removed (the chief carrier is carried by the frame);
- ``plane`` stays ``plane``; ``sphere_quad`` keeps its reference with the OPL Hessian folded into
  ``ref_Q`` (Q′⁻¹ = Q⁻¹ + B); ``sphere_exact`` is baked into a ``plane`` field (its reference
  phase depends on ``n``); ``pupil_dc`` is rejected;
- pilot: Q′⁻¹ = Q⁻¹ + B with B the real Hessian of the OPL, same ``s_mm``.

Inputs (I3 R2 L1-L3): the ``Propagator`` invariants hold (``check_inputs`` with the medium before the
surface); the field's local z must be the incoming chief direction within ``FRAME_DIR_TOL`` (the rays
leave along it, the output follows the chief); ``out_s_mm`` follows the a2 s rule (factory span with
the off-vertex slack of ``s_rule.chief_hit_s``, at call time the field plane s).

Map reuse (W6 row 4a): the OPL, the aperture mask, the output frame and the pilot depend on the input's
plane, grid, reference and pilot (``map_cache.plane_key``), not on ``u``. A call keeps them as one
complex64 multiplier ``exp(i·(φ_ref + φ))·mask`` plus the output metadata in a thread-safe LRU of
``MAP_CACHE_SIZE``; a later call with the same key multiplies its own ``u`` (and flips it for a mirror)
without recomputing them, so it equals a fresh call; any other key computes afresh.

``map_energy_ratio`` (contract v1.12): the map alone is a pure phase screen, so its only numeric loss is the
input points whose ray misses the surface (zero there); the ratio is the input power on the points that
hit, the aperture clipping (D20) excluded. Computed per call from the cached hit mask (1 when all hit).
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import Frame, TraceResult
from optray.contracts.wave_types import (
    DiagnosticKey,
    Field,
    JacobianSeed,
    Medium,
    PilotState,
    PropResult,
    Representation,
    SurfaceOperator,
    sphere_exact_phase,
)
from optray.contracts.zmx_types import PARAXIAL_FOCAL_PARM, LensSystem, Surface
from optray.geometry.apertures import aperture_mask
from optray.geometry.basis import transport_basis
from optray.geometry.frames import surface_frames
from optray.wave.propagators._common import check_inputs
from optray.wave.surface_op.map_cache import MapCache, plane_key
from optray.wave.surface_op.s_rule import check_out_s, chief_hit_s

__all__ = ["build_operator"]

NEWTON_MAX_ITER = 30
NEWTON_TOL_MM = 1e-13
STENCIL_MM = 0.02  # outer step of the Richardson derivative stencil (inner is half)
FRAME_DIR_TOL = 1e-9  # |field z − incoming chief direction| allowed (round-off of the frame and the trace)
FLIP_Y = np.diag([1.0, -1.0])
MAP_CACHE_SIZE = 2  # maps kept per operator (the build's own and one other input plane)

F64 = NDArray[np.float64]


def _sag_fn(kind: str):
    key = f"sag.{kind}"
    if key not in ENTRYPOINTS:
        raise ValueError(f"thin operator: no sag function for surface kind {kind}")
    module, _, name = ENTRYPOINTS[key].partition(":")
    return getattr(importlib.import_module(module), name)


def _frame_axes(frame: Frame) -> tuple[F64, F64, F64, F64]:
    m = np.asarray(frame.matrix, dtype=np.float64)
    return m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3]


def _frame_from_axes(x: F64, y: F64, z: F64, origin: F64) -> Frame:
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, origin
    return Frame(tuple(tuple(float(v) for v in row) for row in m))  # type: ignore[arg-type]


def _flip_y(a: NDArray) -> NDArray:
    n = a.shape[0]
    return a[(2 * (n // 2) - np.arange(n)) % n]


@dataclass(frozen=True, eq=False)
class _ThinMap:
    """The u-free part of one call (module docstring, "Map reuse")."""

    mult: NDArray[np.complex64]  # exp(i·(φ_ref + φ))·mask on the input grid (before a mirror flip)
    hit: NDArray[np.bool_] | None  # input points whose ray meets the surface (None: all of them)
    representation: Representation
    ref_q: NDArray[np.complex128] | None
    frame: Frame
    pilot: PilotState

    def __post_init__(self) -> None:
        self.mult.setflags(write=False)
        if self.hit is not None:
            self.hit.setflags(write=False)

    @property
    def nbytes(self) -> int:
        return self.mult.nbytes + (0 if self.hit is None else self.hit.nbytes)


class _ThinOperator:
    model = "thin"

    def __init__(
        self,
        surface: Surface,
        local_frame: Frame,
        d_in: F64,
        d_out: F64,
        n_in: float,
        n_out: float,
        out_s_mm: float | None,
    ) -> None:
        self.surface_index = surface.index
        self._surface = surface
        self._sag = _sag_fn(surface.kind)
        m = np.asarray(local_frame.matrix, dtype=np.float64)
        self._rot, self._origin = m[:3, :3], m[:3, 3]
        self._d_in = d_in
        self._d_out = d_out
        self._n_in = n_in
        self._n_out = n_out
        self._out_s_mm = out_s_mm
        self._maps = MapCache(MAP_CACHE_SIZE)
        self._inv_f = 0.0
        if surface.kind == "PARAXIAL":
            f = dict(surface.parm).get(PARAXIAL_FOCAL_PARM, math.inf)
            if f == 0.0 or math.isnan(f):
                raise ValueError(f"PARAXIAL surface {surface.index} has invalid focal length {f}")
            self._inv_f = 1.0 / f

    def _opl(self, xs: F64, ys: F64, n: float, ex: F64, ey: F64, ez: F64, o: F64):
        """(OPL, local hit x, local hit y) at input-plane coordinates ``xs``, ``ys`` (NaN on a miss)."""
        p = o + xs[..., None] * ex + ys[..., None] * ey
        pl = (p - self._origin) @ self._rot
        dl = ez @ self._rot
        if dl[2] == 0.0:
            raise ValueError("thin operator: incoming chief ray is parallel to the surface vertex plane")
        t = -pl[..., 2] / dl[2]
        for _ in range(NEWTON_MAX_ITER):
            z, zx, zy = self._sag(self._surface, pl[..., 0] + t * dl[0], pl[..., 1] + t * dl[1])
            dt = (pl[..., 2] + t * dl[2] - z) / (dl[2] - zx * dl[0] - zy * dl[1])
            t = t - dt
            if not np.nanmax(np.abs(dt), initial=0.0) > NEWTON_TOL_MM:
                break
        xl, yl = pl[..., 0] + t * dl[0], pl[..., 1] + t * dl[1]
        s = p + t[..., None] * ez
        t_out = -((s - o) @ self._d_out)
        opl = n * t + self._n_out * t_out - 0.5 * self._inv_f * (xl * xl + yl * yl)
        return opl, xl, yl

    def _derivatives(self, step: float, n: float, axes: tuple[F64, F64, F64, F64]):
        """(gradient (2,), Hessian (2, 2)) of the OPL at the plane origin by Richardson central differences."""

        def stencil(h: float):
            xs = np.array([0.0, h, -h, 0.0, 0.0, h, h, -h, -h])
            ys = np.array([0.0, 0.0, 0.0, h, -h, h, -h, h, -h])
            f = self._opl(xs, ys, n, *axes)[0]
            grad = np.array([f[1] - f[2], f[3] - f[4]]) / (2.0 * h)
            bxx, byy = (f[1] - 2.0 * f[0] + f[2]) / h**2, (f[3] - 2.0 * f[0] + f[4]) / h**2
            bxy = (f[5] - f[6] - f[7] + f[8]) / (4.0 * h**2)
            return grad, np.array([[bxx, bxy], [bxy, byy]])

        g1, b1 = stencil(step)
        g2, b2 = stencil(0.5 * step)
        return (4.0 * g2 - g1) / 3.0, (4.0 * b2 - b1) / 3.0

    @property
    def map_nbytes(self) -> int:
        """Bytes held by the cached maps (module docstring, "Map reuse")."""
        return self._maps.nbytes

    def __call__(self, field: Field, pilot: PilotState) -> PropResult:
        if field.representation == "pupil_dc":
            raise ValueError("thin operator needs a spatial field, not pupil_dc")
        check_inputs(field, pilot, 0.0, Medium(self._n_in, None))
        key = plane_key(field, pilot)
        m = self._maps.get(key)
        if m is None:
            m = self._map(field, pilot)
            self._maps.put(key, m)
        assert isinstance(m, _ThinMap)
        u = field.u.astype(np.complex128) * m.mult
        if self._surface.is_mirror:
            u = _flip_y(u)
        out_field = Field(
            u=u.astype(np.complex64),
            dx=field.dx,
            dy=field.dy,
            wl0_um=field.wl0_um,
            n=self._n_out,
            s_mm=field.s_mm,
            representation=m.representation,
            ref_Q=m.ref_q,
            ref_R=None,
            frame=m.frame,
        )
        diagnostics: dict[DiagnosticKey, float] = {}
        p_in = float(np.sum(np.abs(field.u) ** 2, dtype=np.float64))
        if p_in > 0.0:
            p_hit = p_in if m.hit is None else float(np.sum(np.abs(field.u[m.hit]) ** 2, dtype=np.float64))
            diagnostics["map_energy_ratio"] = p_hit / p_in
        return PropResult(field=out_field, pilot=m.pilot, diagnostics=diagnostics)

    def _map(self, field: Field, pilot: PilotState) -> _ThinMap:
        """OPL, mask, output frame and pilot of this input plane, grid, reference and pilot (module docstring)."""
        if self._out_s_mm is not None:
            check_out_s([field.s_mm], self._out_s_mm)
        ex, ey, ez, o = _frame_axes(field.frame)
        if np.max(np.abs(ez - self._d_in)) > FRAME_DIR_TOL:
            raise ValueError(f"thin operator {self.surface_index}: field z {ez} is not the chief ray {self._d_in}")
        axes = (ex, ey, ez, o)
        mirror = self._surface.is_mirror
        n_in = field.n
        grad, hess = self._derivatives(STENCIL_MM, n_in, axes)

        ny, nx = field.u.shape
        x = ((np.arange(nx) - nx // 2) * field.dx)[None, :] * np.ones((ny, 1))
        y = ((np.arange(ny) - ny // 2) * field.dy)[:, None] * np.ones((1, nx))
        opl, xl, yl = self._opl(x, y, n_in, *axes)
        hit = np.isfinite(opl)
        opl = np.where(hit, opl - grad[0] * x - grad[1] * y, 0.0)
        mask = aperture_mask(self._surface, np.where(hit, xl, 0.0), np.where(hit, yl, 0.0), field.dx, field.dy)
        mask = np.where(hit, mask, 0.0)

        k0 = field.k0_per_mm
        ref_q = field.ref_Q
        phase = -k0 * opl
        if field.representation == "sphere_exact":
            assert field.ref_R is not None
            phase = phase + sphere_exact_phase(x, y, field.ref_R, k0, field.n)
        if field.representation == "sphere_quad":
            assert ref_q is not None
            ref_q = np.linalg.inv(np.linalg.inv(ref_q) + hess)
            phase = phase + 0.5 * k0 * (hess[0, 0] * x * x + 2.0 * hess[0, 1] * x * y + hess[1, 1] * y * y)

        q_out = np.linalg.inv(np.linalg.inv(pilot.Q) + hess)
        x_out, y_out = transport_basis(np.stack([ex, ey]), ez, self._d_out, mirror)
        frame_out = _frame_from_axes(x_out, y_out, self._d_out, o)
        if mirror:
            q_out = FLIP_Y @ q_out @ FLIP_Y
            if ref_q is not None:
                ref_q = FLIP_Y @ ref_q @ FLIP_Y
        quad = field.representation == "sphere_quad"
        return _ThinMap(
            mult=(np.exp(1j * phase) * mask).astype(np.complex64),
            hit=None if hit.all() else hit,
            representation="sphere_quad" if quad else "plane",
            ref_q=ref_q if quad else None,
            frame=frame_out,
            pilot=PilotState(q_out, pilot.s_mm, self._n_out, pilot.wl0_um, frame_out),
        )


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
) -> SurfaceOperator:
    """``SurfaceOperatorFactory`` of the a1 thin element (single surface only).

    ``n_rays`` and ``jacobian_seed`` belong to the ray operator and are ignored. ``out_s_mm`` must
    be the surface's own unfolded s (the span of a zero-thickness element; the a2 s rule, module
    docstring), else ``ValueError`` here or at call time.
    """
    if end_surface_index is not None and end_surface_index != surface_index:
        raise ValueError("thin operator is single-surface; element mode needs the ray operator")
    if not 0 <= surface_index < len(system.surfaces):
        raise ValueError(f"surface_index {surface_index} outside 0..{len(system.surfaces) - 1}")
    row = surface_index - chief.start_surface + 1
    if not 1 <= row < chief.dir.shape[0]:
        raise ValueError(f"chief ray does not cover surface {surface_index}")
    if not bool(chief.valid[0]):
        raise ValueError(f"chief ray failed before surface {surface_index}")
    if out_s_mm is not None:
        s, slack = chief_hit_s(system, chief, surface_index, surface_index)
        check_out_s(s, out_s_mm, slack)
    d_in, d_out = (np.asarray(chief.dir[r, 0], dtype=np.float64) for r in (row - 1, row))
    media = glass.indices(system, wl_um)
    return _ThinOperator(
        system.surfaces[surface_index],
        surface_frames(system)[surface_index],
        d_in / np.linalg.norm(d_in),
        d_out / np.linalg.norm(d_out),
        float(media[max(surface_index - 1, 0)]),
        float(media[surface_index]),
        out_s_mm,
    )

