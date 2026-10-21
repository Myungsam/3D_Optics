"""Real 3D sequential ray trace (plan §3.1 ``trace/tracer.py``, M2; TraceFn, D11, D19, D20, F-geom-5/6).

Per surface k (``start_surface`` .. last):

1. global → surface-local coordinates with ``geometry.frames.surface_frames`` (default SCBD rule);
2. intersection: seed with the exact root of the base quadric
   ``cx·x² + cy·y² + c(1+k)·z² − 2z = 0`` (sphere/conic; TOROIDAL: y curve with x curvature
   1/PARM 1, 0 = cylinder; COORDBRK/PARAXIAL: the plane z = 0), then Newton on the full sag
   (``ENTRYPOINTS["sag.<kind>"]``) until ``|z − sag(x, y)| ≤ INTERSECT_TOL_MM``. The point is
   re-based every step, so a far ray start does not limit the residual. The seed root is the one
   on the sag branch ``c(1+k)·z ≤ 1``; when both roots are, the one continuous with the plane
   root (Spencer–Murty). When the quadric is the whole surface (STANDARD, planes, aspheres with
   all PARM 0), no real or no on-branch root is ``MISSED`` without Newton. Rays are lines: the
   root may lie behind the ray start (virtual segment, negative OPL contribution), as in Zemax
   sequential tracing;
3. apertures: only ``Surface.apertures`` clip (D20) → ``VIGNETTED``;
4. COORDBRK: no deflection; PARAXIAL: ``optics.paraxial_element.deflect`` plus the element OPL
   ``−r²/(2f)``; mirror: ``d − 2(d·N)N``; otherwise vector Snell with ``glass.indices`` media
   (TIR → ``TIR``). Equal indices pass the direction through unchanged.

OPL accumulates ``n·t`` with t the signed path along the unit direction (the medium index is
positive after a mirror, D4; the direction carries the fold). Failure rows: ``MISSED`` and
``NO_CONVERGENCE`` rows are NaN from the failing surface on; ``VIGNETTED`` and ``TIR`` keep the
hit position and OPL in the failing row (direction NaN), later rows NaN.
"""

from __future__ import annotations

import importlib
import math
from functools import cache

import numpy as np
from numpy.typing import NDArray

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import (
    INTERSECT_MAX_ITER,
    INTERSECT_TOL_MM,
    RayBundle,
    RayFailure,
    SagFn,
    TraceResult,
)
from optray.contracts.zmx_types import PARAXIAL_FOCAL_PARM, LensSystem, Surface
from optray.geometry.apertures import aperture_pass
from optray.geometry.frames import surface_frames
from optray.optics.paraxial_element import deflect

F64 = NDArray[np.float64]

UNIT_DIR_TOL = 1e-9
"""Input directions must be unit vectors within this."""
ROUNDOFF_FLOOR_ULPS = 8.0
"""Newton stop floor: ``max(INTERSECT_TOL_MM, ulps·eps·|z|)``, so a large sag cannot stall on rounding."""
NAN_STEP_HALVINGS = 30
"""A Newton step that lands outside the sag domain (NaN) is halved up to this many times."""

_EPS = float(np.finfo(np.float64).eps)
_PLANE_KINDS = ("COORDBRK", "PARAXIAL")


@cache
def _sag_fn(kind: str) -> SagFn:
    module, attr = ENTRYPOINTS[f"sag.{kind}"].split(":")
    return getattr(importlib.import_module(module), attr)


def _quadric(surface: Surface) -> tuple[float, float, float]:
    """Base quadric coefficients ``(cx, cy, cz)`` of ``cx·x² + cy·y² + cz·z² − 2z = 0``."""
    if surface.kind in _PLANE_KINDS:
        return 0.0, 0.0, 0.0
    c, k = surface.curv, surface.conic
    if surface.kind == "TOROIDAL":
        r = dict(surface.parm).get(1, 0.0)
        return (0.0 if r == 0.0 else 1.0 / r), c, c * (1.0 + k)
    return c, c, c * (1.0 + k)


def _is_exact_quadric(surface: Surface) -> bool:
    """True when the base quadric is the whole surface (no polynomial terms, no torus)."""
    if surface.kind in (*_PLANE_KINDS, "STANDARD"):
        return True
    return not any(surface.parm_dense(8))


def _seed(surface: Surface, p: F64, d: F64) -> tuple[F64, NDArray[np.bool_], NDArray[np.bool_]]:
    """Seed ray parameter t per ray from the base quadric (see module doc).

    Returns ``(t, no_root, off_branch)``: ``no_root`` where the quadric has no real root (t is then
    the vertex-plane root, NaN if none), ``off_branch`` where no root lies on the sag branch."""
    cx, cy, cz = _quadric(surface)
    px, py, pz = p[:, 0], p[:, 1], p[:, 2]
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        t_plane = np.where(np.isfinite(-pz / dz), -pz / dz, np.nan)
        if cx == cy == cz == 0.0:
            return t_plane, np.isnan(t_plane), np.zeros(p.shape[0], dtype=bool)
        a = cx * dx * dx + cy * dy * dy + cz * dz * dz
        b = cx * px * dx + cy * py * dy + cz * pz * dz - dz
        c = cx * px * px + cy * py * py + cz * pz * pz - 2.0 * pz
        disc = b * b - a * c
        q = -(b + np.where(b >= 0.0, 1.0, -1.0) * np.sqrt(np.maximum(disc, 0.0)))
        t1 = c / q  # the root that tends to the plane root as the curvature -> 0
        t2 = q / a
        on1 = np.isfinite(t1) & (cz * (pz + t1 * dz) <= 1.0)
        on2 = np.isfinite(t2) & (cz * (pz + t2 * dz) <= 1.0)
        t = np.where(on1 | ~on2, t1, t2)
        no_root = ~(disc >= 0.0) | ~np.isfinite(t)
        # no real quadric root: let Newton on the full sag start from the vertex plane
        t = np.where(no_root, t_plane, t)
    return t, no_root, ~no_root & ~on1 & ~on2


def _intersect(surface: Surface, p: F64, d: F64) -> tuple[F64, F64, F64, NDArray[np.int8]]:
    """Local hit point (N, 3), signed path t (N,), sag gradient (N, 2) and RayFailure per ray.

    A converged ray takes one more (free) Newton step from the last evaluation, so the hit error
    is far below the stop tolerance. When Newton gives up, the ray is MISSED if the base quadric
    has no root or the last step had to be shortened at the sag-domain edge, else NO_CONVERGENCE.
    """
    sag = _sag_fn(surface.kind)
    n = p.shape[0]
    fail = np.zeros(n, dtype=np.int8)
    t, no_root, off_branch = _seed(surface, p, d)
    fail[np.isnan(t)] = RayFailure.MISSED
    if _is_exact_quadric(surface):
        fail[no_root | off_branch] = RayFailure.MISSED
    hit = np.full((n, 3), np.nan)
    grad = np.full((n, 2), np.nan)
    tt = np.where(fail == 0, t, 0.0)
    q = p + tt[:, None] * d
    at_edge = np.zeros(n, dtype=bool)  # last Newton step had to be shortened to stay in the sag domain
    active = np.flatnonzero(fail == 0)
    for it in range(INTERSECT_MAX_ITER + 1):
        if active.size == 0:
            break
        qa, da = q[active], d[active]
        z, gx, gy = sag(surface, qa[:, 0], qa[:, 1])
        g = qa[:, 2] - z
        nan = ~np.isfinite(g)
        fail[active[nan]] = RayFailure.MISSED
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            dt = -g / (da[:, 2] - gx * da[:, 0] - gy * da[:, 1])
        tol = np.maximum(INTERSECT_TOL_MM, ROUNDOFF_FLOOR_ULPS * _EPS * np.abs(z))
        done = ~nan & (np.abs(g) <= tol)
        polish = np.where(done & np.isfinite(dt), dt, 0.0)
        idx = active[done]
        hit[idx] = qa[done] + polish[done, None] * da[done]
        tt[idx] += polish[done]
        grad[idx, 0], grad[idx, 1] = gx[done], gy[done]
        step = ~nan & ~done
        active, dt = active[step], dt[step]
        if active.size == 0 or it == INTERSECT_MAX_ITER:
            break
        bad = ~np.isfinite(dt)
        fail[active[bad]] = RayFailure.NO_CONVERGENCE
        active, dt = active[~bad], dt[~bad]
        dt, at_edge[active] = _halve_out_of_domain(sag, surface, q[active], d[active], dt)
        q[active] += dt[:, None] * d[active]
        tt[active] += dt
    gave_up = np.zeros(n, dtype=bool)
    gave_up[active] = True
    gave_up |= fail == RayFailure.NO_CONVERGENCE
    fail[gave_up] = np.where(at_edge[gave_up] | no_root[gave_up], RayFailure.MISSED, RayFailure.NO_CONVERGENCE)
    tt[fail != 0] = np.nan
    return hit, tt, grad, fail


def _halve_out_of_domain(sag: SagFn, surface: Surface, q: F64, d: F64, dt: F64) -> tuple[F64, NDArray[np.bool_]]:
    """Halve Newton steps whose target lies outside the sag domain (NaN), e.g. past a rim.

    Returns (steps, shortened flags). A step still outside after ``NAN_STEP_HALVINGS`` is kept
    whole, so the ray leaves the domain and is MISSED at the next evaluation."""
    full = dt
    dt = dt.copy()
    shortened = np.zeros(dt.shape, dtype=bool)
    out = np.ones(dt.shape, dtype=bool)
    for _ in range(NAN_STEP_HALVINGS):
        nxt = q[out] + dt[out, None] * d[out]
        bad = np.isnan(sag(surface, nxt[:, 0], nxt[:, 1])[0])
        if not bad.any():
            break
        idx = np.flatnonzero(out)[bad]
        out[:] = False
        out[idx] = True
        dt[idx] *= 0.5
        shortened[idx] = True
    else:
        dt[out] = full[out]
    return dt, shortened


def _normals(grad: F64) -> F64:
    """Unit normals (N, 3) toward local +z from the sag gradient; overflow-safe for steep slopes."""
    gx, gy = grad[:, 0], grad[:, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.maximum(1.0, np.maximum(np.abs(gx), np.abs(gy)))
        nv = np.stack([-gx / scale, -gy / scale, 1.0 / scale], axis=1)
        return nv / np.linalg.norm(nv, axis=1, keepdims=True)


def _refract(d: F64, nrm: F64, n1: float, n2: float) -> tuple[F64, NDArray[np.bool_]]:
    """Vector Snell; returns (new unit directions, TIR flags). ``nrm`` may point either way."""
    cos_i = np.sum(d * nrm, axis=1)
    nrm = nrm * np.where(cos_i < 0.0, -1.0, 1.0)[:, None]  # orient along the propagation
    cos_i = np.abs(cos_i)
    mu = n1 / n2
    k = 1.0 - mu * mu * (1.0 - cos_i * cos_i)
    tir = k < 0.0
    out = mu * d + (np.sqrt(np.maximum(k, 0.0)) - mu * cos_i)[:, None] * nrm
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out, tir


def _reflect(d: F64, nrm: F64) -> F64:
    out = d - 2.0 * np.sum(d * nrm, axis=1)[:, None] * nrm
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def _medium_before(media: tuple[float, ...], k: int) -> float:
    return media[k - 1] if k >= 1 else media[0]


def trace(system: LensSystem, rays: RayBundle, glass: GlassProvider, *, start_surface: int = 1) -> TraceResult:
    """TraceFn: trace ``rays`` (global, in the medium before ``start_surface``) to the last surface."""
    surfaces = system.surfaces
    if not 0 <= start_surface < len(surfaces):
        raise ValueError(f"start_surface {start_surface} outside 0..{len(surfaces) - 1}")
    pos0 = np.asarray(rays.pos, dtype=np.float64)
    dir0 = np.asarray(rays.dir, dtype=np.float64)
    if pos0.ndim != 2 or pos0.shape[1] != 3 or dir0.shape != pos0.shape:
        raise ValueError(f"rays.pos and rays.dir must both be (N, 3), got {pos0.shape} and {dir0.shape}")
    if np.any(np.abs(np.linalg.norm(dir0, axis=1) - 1.0) > UNIT_DIR_TOL):
        raise ValueError("rays.dir must be unit vectors")
    n_rays = pos0.shape[0]
    opl0 = np.zeros(n_rays) if rays.opl is None else np.asarray(rays.opl, dtype=np.float64).reshape(n_rays)

    media = glass.indices(system, rays.wl_um)
    frames = surface_frames(system)
    traced = surfaces[start_surface:]
    rows = len(traced) + 1
    pos = np.full((rows, n_rays, 3), np.nan)
    dirs = np.full((rows, n_rays, 3), np.nan)
    opl = np.full((rows, n_rays), np.nan)
    pos[0], dirs[0], opl[0] = pos0, dir0, opl0
    fail_reason = np.zeros(n_rays, dtype=np.int8)
    fail_surface = np.full(n_rays, -1, dtype=np.int64)

    alive = np.arange(n_rays)
    p_g, d_g, o = pos0.copy(), dir0.copy(), opl0.copy()
    for row, surface in enumerate(traced, start=1):
        if alive.size == 0:
            break
        m = np.array(frames[surface.index].matrix)
        rot, origin = m[:3, :3], m[:3, 3]
        n1 = _medium_before(media, surface.index)
        n2 = media[surface.index]
        if np.all(np.isfinite(m)):
            p_l = (p_g[alive] - origin) @ rot
            d_l = d_g[alive] @ rot
            hit, t, grad, fail = _intersect(surface, p_l, d_l)
        else:  # frame after an infinite gap
            hit, t = np.full((alive.size, 3), np.nan), np.full(alive.size, np.nan)
            grad, fail = np.full((alive.size, 2), np.nan), np.full(alive.size, RayFailure.MISSED, np.int8)
            d_l = np.full((alive.size, 3), np.nan)
        ok = fail == 0
        if surface.apertures:
            blocked = ok & ~aperture_pass(surface, hit[:, 0], hit[:, 1])
            fail[blocked] = RayFailure.VIGNETTED
        o_new = o[alive] + n1 * t
        new_d = np.full((alive.size, 3), np.nan)
        go = fail == 0
        # unchanged direction: copied in global coordinates below (no rotation round-off)
        through = surface.kind == "COORDBRK" or (surface.kind != "PARAXIAL" and not surface.is_mirror and n1 == n2)
        if surface.kind == "PARAXIAL":
            new_d[go] = deflect(surface, hit[go], d_l[go], n1)
            f = dict(surface.parm).get(PARAXIAL_FOCAL_PARM, math.inf)
            o_new[go] -= (hit[go, 0] ** 2 + hit[go, 1] ** 2) / (2.0 * f)
        elif not through:
            nrm = _normals(grad[go])
            if surface.is_mirror:
                new_d[go] = _reflect(d_l[go], nrm)
            else:
                refr, tir = _refract(d_l[go], nrm, n1, n2)
                idx = np.flatnonzero(go)
                fail[idx[tir]] = RayFailure.TIR
                new_d[idx[~tir]] = refr[~tir]
        lost = (fail == RayFailure.MISSED) | (fail == RayFailure.NO_CONVERGENCE)
        hit_g = hit @ rot.T + origin
        hit_g[lost] = np.nan
        o_new[lost] = np.nan
        pos[row, alive] = hit_g
        dirs[row, alive] = np.where(go[:, None], d_g[alive], np.nan) if through else new_d @ rot.T
        opl[row, alive] = o_new
        failed = fail != 0
        fail_reason[alive[failed]] = fail[failed]
        fail_surface[alive[failed]] = surface.index
        p_g[alive], d_g[alive], o[alive] = hit_g, dirs[row, alive], o_new
        alive = alive[~failed]

    return TraceResult(
        pos=pos,
        dir=dirs,
        opl=opl,
        valid=fail_reason == RayFailure.OK,
        fail_reason=fail_reason,
        fail_surface=fail_surface,
        wl_um=rays.wl_um,
        start_surface=start_surface,
    )
