"""``forward_roots``: the forward ray-surface roots of the non-sequential prototype (plan §3.1 line 168, E6).

``tracer._intersect`` cannot serve a non-sequential tracer: it returns the one root of smallest |t|, behind the ray too,
and from a start on the surface it returns t = 0 and never the second root. This module starts from the same quadric
seeds and the same Newton, in local coordinates:

1. Seeds: the two quadric roots. A root off the sag branch (``cz·z > 1``) is dropped first; otherwise an ordinary LA1131
   ray would always fall through to the bracket search (F39).
2. A surface whose quadric is the whole surface (``tracer._is_exact_quadric``) has no other root: no bracket search.
3. Otherwise Newton runs from the seed ``tracer._seed`` would pick (same start, same iterates, so the first root is
   bit-identical to ``tracer._intersect``). The bracket search (16 equal parts of the chord inside the range, 64 for
   ODDASPHE) runs only when the plan allows it: two on-branch seeds collapsed to one root, or only the vertex-plane seed
   exists (aspheres with c = 0, cones, no real quadric root).
4. **Refinement of step 3 beyond the plan** (no result changes, only work): ``mono`` is true when
   ``|dz| > G·|(dx, dy)|`` with G a bound of the sag slope inside the range. Then ``z − sag`` is strictly monotonic
   along the chord, so the range holds at most one root and neither the second seed nor the bracket search can add
   anything once a root in range is found.
5. **Second refinement beyond the plan**, on by default: the plan's sign changes miss a pair of roots that fits inside
   one part, and on a cone the vertex-plane seed finds only one of them. So where both ends of a part have one sign and
   ``z − sag`` moves toward zero at the first and away at the second, the extremum between them is found by bisection on
   the slope (the sag call already returns the slope), and if it has crossed zero the part splits in two.
   ``extremum=False`` is the plan's rule; E6 reports the missed-root rate of both.
6. Only ``t > t_min`` counts (``T_EPS`` by default), and a root outside the range is skipped, so the next root takes its
   place (plan: first root out of range → second root).

The Newton loop is a copy of ``tracer.py:151-216`` because P0 may not touch ``src/`` (M1 moves it into one shared helper
with ``tracer.py`` bit-identical); ``_normals``, ``_refract``, ``_reflect``, ``_quadric``, ``_is_exact_quadric`` and
``_sag_fn`` are imported from the tracer. ``tests/test_nonseq.py`` proves the copy equals ``_intersect`` bit for bit.

API (``p``, ``d`` are (N, 3) local start points and unit directions):

    forward_roots(surface, p, d, extent, bounds)  -> (t1, t2), NaN where absent, t1 < t2
    forward_hits(surface, p, d, extent, bounds, t_min=T_EPS, t_max=None, bins=None, extremum=True, stats=None) -> Hits
    brute_roots(surface, p, d, extent, bounds, n_nodes, t_min)  -> list of root arrays, the dense reference of E6
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from optray.contracts.optics_types import INTERSECT_MAX_ITER, INTERSECT_TOL_MM
from optray.contracts.zmx_types import Surface
from optray.trace import tracer as T

F64 = NDArray[np.float64]
Bools = NDArray[np.bool_]

T_EPS = 1e-7
"""Plan line 164: a root counts only beyond this, on the surface just hit."""
ROOT_DISTINCT_MM = 1e-9
"""Two Newton results closer than this along the ray are one root."""
BINS = 16
BINS_ODDASPHE = 64
"""Plan line 168: equal parts of the chord in the bracket search (ODDASPHE: AX2510-A's 0.116 mm chord, F39)."""
SEED_MARGIN_MM = 1e-6
"""An exact-quadric seed this far beyond ``t_min``, ``t_max`` or the range cannot become a valid root."""
BISECT_STEPS = 8
"""Bisections of a bracket before Newton, so Newton stays near the root the bracket holds (the axicon apex is a kink).
"""
EXTREMUM_STEPS = 24
"""Bisections of a part's extremum: a 0.4 mm part shrinks to 24 nm, far below any chord that matters."""
GRADIENT_MARGIN = 1.05
SAG_GRID = (129, 64)
"""Sag sampling of ``sag_bounds``: radial nodes, azimuths (and 129 × 129 for a rectangle)."""


@dataclass(frozen=True)
class Extent:
    """The physical range of a surface in its local (x, y). Same arithmetic as ``geometry/apertures.py:_inside``."""

    kind: Literal["circ", "rect", "ellip"]
    a: float
    b: float
    cx: float = 0.0
    cy: float = 0.0

    @property
    def bound_radius(self) -> float:
        """Radius of the circle about (cx, cy) that holds the range."""
        if self.kind == "circ":
            return self.a
        return math.hypot(self.a, self.b) if self.kind == "rect" else max(self.a, self.b)

    def contains(self, x: F64, y: F64, margin: float = 0.0) -> Bools:
        u, v = x - self.cx, y - self.cy
        if self.kind == "circ":
            a = self.a + margin
            return u * u + v * v <= a * a
        if self.kind == "rect":
            return (np.abs(u) <= self.a + margin) & (np.abs(v) <= self.b + margin)
        return (u / (self.a + margin)) ** 2 + (v / (self.b + margin)) ** 2 <= 1.0

    def chord(self, p: F64, d: F64) -> tuple[F64, F64]:
        """Ray parameters (lo, hi) inside the range's prism along local z; empty when hi < lo, ±inf if parallel to z."""
        u, v = p[:, 0] - self.cx, p[:, 1] - self.cy
        if self.kind == "rect":
            lo1, hi1 = _slab(u, d[:, 0], self.a)
            lo2, hi2 = _slab(v, d[:, 1], self.b)
            return np.maximum(lo1, lo2), np.minimum(hi1, hi2)
        sx, sy = (self.a, self.a) if self.kind == "circ" else (self.a, self.b)
        u, v, du, dv = u / sx, v / sy, d[:, 0] / sx, d[:, 1] / sy
        a = du * du + dv * dv
        b = u * du + v * dv
        c = u * u + v * v - 1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            root = np.sqrt(b * b - a * c)
            lo, hi = (-b - root) / a, (-b + root) / a
        parallel = a < 1e-24
        lo = np.where(parallel, np.where(c <= 0.0, -np.inf, np.inf), np.where(np.isnan(lo), np.inf, lo))
        hi = np.where(parallel, np.where(c <= 0.0, np.inf, -np.inf), np.where(np.isnan(hi), -np.inf, hi))
        return lo, hi


def _slab(q: F64, dq: F64, half: float) -> tuple[F64, F64]:
    """Ray parameters where ``|q + t·dq| ≤ half``; ±inf for ``dq = 0`` inside, empty outside."""
    with np.errstate(invalid="ignore", divide="ignore"):
        t1, t2 = (-half - q) / dq, (half - q) / dq
    inside = np.abs(q) <= half
    lo = np.where(dq == 0.0, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
    hi = np.where(dq == 0.0, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2))
    return lo, hi


@dataclass(frozen=True)
class SagBounds:
    """z range (padded) and slope bound of a surface inside its range; ``gmax`` is inf when the slope is unbounded."""

    zmin: float
    zmax: float
    gmax: float


def sag_bounds(surface: Surface, extent: Extent) -> SagBounds:
    """Sample the sag inside ``extent``. The pads (1 % of the span, 5 % of the slope) cover what falls between nodes."""
    if extent.kind == "rect":
        x, y = np.meshgrid(np.linspace(-extent.a, extent.a, 129), np.linspace(-extent.b, extent.b, 129))
    else:
        radii, azimuths = SAG_GRID
        r, phi = np.meshgrid(np.linspace(0.0, 1.0, radii), np.linspace(0.0, 2.0 * np.pi, azimuths, endpoint=False))
        x, y = extent.a * r * np.cos(phi), extent.b * r * np.sin(phi)
    z, gx, gy = T._sag_fn(surface.kind)(surface, x + extent.cx, y + extent.cy)
    z = np.broadcast_to(z, x.shape)
    finite = np.isfinite(z)
    if not finite.any():
        return SagBounds(-math.inf, math.inf, math.inf)
    zmin, zmax = float(z[finite].min()), float(z[finite].max())
    pad = 0.01 * (zmax - zmin) + 1e-6
    slope = np.hypot(np.broadcast_to(gx, x.shape), np.broadcast_to(gy, x.shape))
    gmax = float(slope.max()) * GRADIENT_MARGIN if finite.all() and np.isfinite(slope).all() else math.inf
    return SagBounds(zmin - pad, zmax + pad, gmax)


@dataclass
class RootStats:
    """Work counters. ``bracket_rays / rays`` is the fraction F39 is about."""

    rays: int = 0
    newton_rays: int = 0
    bracket_rays: int = 0
    bracket_roots: int = 0


@dataclass
class Hits:
    """Up to two forward roots per ray, nearest first; NaN where absent. ``t`` is measured from the caller's start."""

    t: F64  # (N, 2)
    hit: F64  # (N, 2, 3) local points
    grad: F64  # (N, 2, 2) sag gradient at the last Newton point, as tracer._intersect returns it


def _seeds(surface: Surface, p: F64, d: F64, t0: F64) -> tuple[F64, F64, Bools, Bools, F64, bool]:
    """``tracer._seed`` with both roots kept: ``(t1, t2, on1, on2, t_plane, plane_only)``.

    ``p`` is the re-based start, ``t0`` its offset from the caller's start, and ``t1`` the root nearer that start.
    ``on`` means real and on the sag branch. ``plane_only``: the quadric is the vertex plane, so ``t1 = t_plane``."""
    cx, cy, cz = T._quadric(surface)
    px, py, pz = p[:, 0], p[:, 1], p[:, 2]
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        t_plane = np.where(np.isfinite(-pz / dz), -pz / dz, np.nan)
        if cx == cy == cz == 0.0:
            return (
                t_plane,
                np.full(t_plane.shape, np.nan),
                np.isfinite(t_plane),
                np.zeros(t_plane.shape, bool),
                t_plane,
                True,
            )
        a = cx * dx * dx + cy * dy * dy + cz * dz * dz
        b = cx * px * dx + cy * py * dy + cz * pz * dz - dz
        c = cx * px * px + cy * py * py + cz * pz * pz - 2.0 * pz
        disc = b * b - a * c
        q = -(b + np.where(b >= 0.0, 1.0, -1.0) * np.sqrt(np.maximum(disc, 0.0)))
        ta, tb = c / q, q / a
        swap = np.isfinite(tb) & (np.abs(tb + t0) < np.abs(ta + t0))
        t1, t2 = np.where(swap, tb, ta), np.where(swap, ta, tb)
        real = disc >= 0.0
        on1 = real & np.isfinite(t1) & (cz * (pz + t1 * dz) <= 1.0)
        on2 = real & np.isfinite(t2) & (cz * (pz + t2 * dz) <= 1.0)
    return t1, t2, on1, on2, t_plane, False


def _newton(surface: Surface, p: F64, d: F64, t: F64) -> tuple[F64, F64, F64, Bools]:
    """Newton on the full sag from the seed ``t`` of the re-based start ``p``: the loop of ``tracer.py:151-216``.

    Returns ``(t, hit, grad, ok)``; ``ok`` false (t NaN) for a seed that does not converge."""
    sag = T._sag_fn(surface.kind)
    n = p.shape[0]
    hit = np.full((n, 3), np.nan)
    grad = np.full((n, 2), np.nan)
    ok = np.zeros(n, dtype=bool)
    tt = t.copy()
    q = p + tt[:, None] * d
    last = np.zeros(n)
    active = np.arange(n)
    for it in range(INTERSECT_MAX_ITER + 1):
        if active.size == 0:
            break
        da = d[active]
        z, gx, gy = sag(surface, q[active, 0], q[active, 1])
        retry = ~np.isfinite(z) & (last[active] != 0.0)
        if retry.any():
            z, gx, gy = (np.array(np.broadcast_to(v, z.shape), dtype=np.float64) for v in (z, gx, gy))
        for _ in range(T.NAN_STEP_HALVINGS):
            if not retry.any():
                break
            idx = active[retry]
            last[idx] *= 0.5
            q[idx] -= last[idx, None] * d[idx]
            tt[idx] -= last[idx]
            zr, gxr, gyr = sag(surface, q[idx, 0], q[idx, 1])
            z[retry], gx[retry], gy[retry] = zr, gxr, gyr
            retry[retry] = ~np.isfinite(zr)
        qa = q[active]
        g = qa[:, 2] - z
        nan = ~np.isfinite(g)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            den = da[:, 2] - gx * da[:, 0] - gy * da[:, 1]
            dt = np.where(g == 0.0, 0.0, -g / den)
            sag_roundoff = np.abs(z) + np.abs(gx * qa[:, 0]) + np.abs(gy * qa[:, 1])
            floor = T.ROUNDOFF_FLOOR_ULPS * T._EPS * sag_roundoff / np.abs(den)
            done = ~nan & np.isfinite(dt) & (np.abs(dt) <= np.fmax(INTERSECT_TOL_MM, floor))
        idx = active[done]
        hit[idx] = qa[done] + dt[done, None] * da[done]
        tt[idx] += dt[done]
        grad[idx, 0], grad[idx, 1] = gx[done], gy[done]
        ok[idx] = True
        step = ~nan & ~done
        active, dt = active[step], dt[step]
        if active.size == 0 or it == INTERSECT_MAX_ITER:
            break
        bad = ~np.isfinite(dt)
        active, dt = active[~bad], dt[~bad]
        q[active] += dt[:, None] * d[active]
        tt[active] += dt
        last[active] = dt
    tt[~ok] = np.nan
    return tt, hit, grad, ok


def _bracket(
    surface: Surface, p: F64, d: F64, lo: F64, hi: F64, bins: int, extremum: bool, stats: RootStats | None
) -> tuple[NDArray[np.int64], F64, F64, F64]:
    """Sign changes of ``z − sag`` on ``bins`` equal parts of [lo, hi], each refined by bisection and Newton.

    Returns ``(ray, t, hit, grad)``, one row per bracket whose Newton converged."""
    sag = T._sag_fn(surface.kind)
    fractions = np.linspace(0.0, 1.0, bins + 1)
    nodes = lo[:, None] + (hi - lo)[:, None] * fractions
    xs = p[:, 0, None] + nodes * d[:, 0, None]
    ys = p[:, 1, None] + nodes * d[:, 1, None]
    zs = p[:, 2, None] + nodes * d[:, 2, None]
    z, gx, gy = sag(surface, xs, ys)
    g = zs - np.broadcast_to(z, nodes.shape)
    with np.errstate(invalid="ignore"):
        rows, cols = np.nonzero(g[:, :-1] * g[:, 1:] <= 0.0)
    a, b = nodes[rows, cols], nodes[rows, cols + 1]
    ga = g[rows, cols]
    if extremum:
        slope = d[:, 2, None] - gx * d[:, 0, None] - gy * d[:, 1, None]
        with np.errstate(invalid="ignore"):
            hidden = (g[:, :-1] * g[:, 1:] > 0.0) & (g[:, :-1] * slope[:, :-1] < 0.0) & (g[:, 1:] * slope[:, 1:] > 0.0)
        r2, c2 = np.nonzero(hidden)
        if r2.size:
            mid, g_mid = _extremum(sag, surface, p[r2], d[r2], nodes[r2, c2], nodes[r2, c2 + 1], slope[r2, c2])
            with np.errstate(invalid="ignore"):
                crossed = g_mid * g[r2, c2] <= 0.0
            r2, c2, mid, g_mid = r2[crossed], c2[crossed], mid[crossed], g_mid[crossed]
            rows = np.concatenate([rows, r2, r2])
            a = np.concatenate([a, nodes[r2, c2], mid])
            b = np.concatenate([b, mid, nodes[r2, c2 + 1]])
            ga = np.concatenate([ga, g[r2, c2], g_mid])
    if stats is not None:
        stats.bracket_roots += rows.size
    if rows.size == 0:
        return rows, np.empty(0), np.empty((0, 3)), np.empty((0, 2))
    pb, db = p[rows], d[rows]
    for _ in range(BISECT_STEPS):
        mid = 0.5 * (a + b)
        q = pb + mid[:, None] * db
        gm = q[:, 2] - np.broadcast_to(sag(surface, q[:, 0], q[:, 1])[0], mid.shape)
        same = gm * ga > 0.0  # NaN (the sag domain edge) moves the upper end
        a, b, ga = np.where(same, mid, a), np.where(same, b, mid), np.where(same, gm, ga)
    t, hit, grad, ok = _newton(surface, pb, db, 0.5 * (a + b))
    return rows[ok], t[ok], hit[ok], grad[ok]


def _extremum(sag, surface: Surface, p: F64, d: F64, left: F64, right: F64, slope_left: F64) -> tuple[F64, F64]:
    """Where the slope of ``z − sag`` changes sign in [left, right], by bisection, with ``z − sag`` there. A kink, the
    apex of a cone, counts: the slope jumps across it."""
    for _ in range(EXTREMUM_STEPS):
        mid = 0.5 * (left + right)
        q = p + mid[:, None] * d
        _, gx, gy = sag(surface, q[:, 0], q[:, 1])
        slope = d[:, 2] - gx * d[:, 0] - gy * d[:, 1]
        with np.errstate(invalid="ignore"):
            same = slope * slope_left > 0.0
        left, right = np.where(same, mid, left), np.where(same, right, mid)
    mid = 0.5 * (left + right)
    q = p + mid[:, None] * d
    return mid, q[:, 2] - np.broadcast_to(sag(surface, q[:, 0], q[:, 1])[0], mid.shape)


def forward_hits(
    surface: Surface,
    p: F64,
    d: F64,
    extent: Extent | None = None,
    bounds: SagBounds | None = None,
    *,
    t_min: float | F64 = T_EPS,
    t_max: F64 | None = None,
    bins: int | None = None,
    extremum: bool = True,
    stats: RootStats | None = None,
) -> Hits:
    """The nearest two roots with ``t > t_min`` inside ``extent`` (module docstring). ``extent = None`` has no bracket
    search: it serves E6's comparison planes. ``t_max`` only skips exact-quadric seeds beyond it, so with ``t_max`` the
    second column may be missing a root."""
    n = p.shape[0]
    tmin = np.broadcast_to(np.asarray(t_min, dtype=np.float64), (n,))
    t0 = -np.sum(p * d, axis=1)
    pr = p + t0[:, None] * d
    t1, t2, on1, on2, plane, plane_only = _seeds(surface, pr, d, t0)

    def in_range(hit: F64) -> Bools:
        return np.ones(hit.shape[0], dtype=bool) if extent is None else extent.contains(hit[:, 0], hit[:, 1])

    def run(mask: Bools, seed: F64) -> tuple[F64, F64, F64, Bools]:
        t, hit, grad = np.full(n, np.nan), np.full((n, 3), np.nan), np.full((n, 2), np.nan)
        ok = np.zeros(n, dtype=bool)
        idx = np.flatnonzero(mask)
        if idx.size:
            t[idx], hit[idx], grad[idx], ok[idx] = _newton(surface, pr[idx], d[idx], seed[idx])
        return t, hit, grad, ok

    need = np.zeros(n, dtype=bool)
    if T._is_exact_quadric(surface):

        def plausible(seed: F64) -> Bools:
            with np.errstate(invalid="ignore"):
                keep = t0 + seed > tmin - SEED_MARGIN_MM
                if t_max is not None:
                    keep &= t0 + seed < t_max + SEED_MARGIN_MM
                if extent is not None:
                    x, y = pr[:, 0] + seed * d[:, 0], pr[:, 1] + seed * d[:, 1]
                    keep &= extent.contains(x, y, SEED_MARGIN_MM)
            return keep

        first, second = on1 & plausible(t1), on2 & plausible(t2)
        ta, hit_a, grad_a, ok_a = run(first, t1)
        tb, hit_b, grad_b, ok_b = run(second, t2)
    else:
        plane_like = plane_only | ~(on1 | on2)
        two = on1 & on2
        gmax = math.inf if bounds is None else bounds.gmax
        mono = np.abs(d[:, 2]) > gmax * np.hypot(d[:, 0], d[:, 1])
        primary = np.where(on1, t1, np.where(on2, t2, plane))
        ta, hit_a, grad_a, ok_a = run(np.isfinite(primary), primary)
        tb, hit_b, grad_b, ok_b = run(two & ~mono, t2)
        distinct = ok_a & ok_b & (np.abs(ta - tb) > ROOT_DISTINCT_MM)
        if extent is not None:
            need = (plane_like | two) & np.where(mono, ~(ok_a & in_range(hit_a)), ~distinct)
    ok_b &= ~(ok_a & (np.abs(ta - tb) <= ROOT_DISTINCT_MM))

    good_a = ok_a & in_range(hit_a)
    good_b = ok_b & in_range(hit_b)
    with np.errstate(invalid="ignore"):
        good_a &= t0 + ta > tmin
        good_b &= t0 + tb > tmin
    if stats is not None:
        stats.rays += n
        stats.newton_rays += int(np.count_nonzero(~np.isnan(ta)) + np.count_nonzero(~np.isnan(tb)))

    # columns, nearest first (the common path, no sorting)
    second_first = good_b & (~good_a | (tb < ta))
    tn = np.stack([np.where(good_a, t0 + ta, np.nan), np.where(good_b, t0 + tb, np.nan)], axis=1)
    hn = np.stack([hit_a, hit_b], axis=1)
    gn = np.stack([grad_a, grad_b], axis=1)
    swap = np.flatnonzero(second_first)
    tn[swap] = tn[swap][:, ::-1]
    hn[swap] = hn[swap][:, ::-1]
    gn[swap] = gn[swap][:, ::-1]

    idx = np.flatnonzero(need)
    if idx.size:
        _merge_bracket_roots(surface, idx, pr, d, t0, tmin, extent, bounds, bins, extremum, tn, hn, gn, in_range, stats)
    return Hits(tn, hn, gn)


def _merge_bracket_roots(
    surface: Surface,
    idx: NDArray[np.int64],
    pr: F64,
    d: F64,
    t0: F64,
    tmin: NDArray[np.float64],
    extent: Extent | None,
    bounds: SagBounds | None,
    bins: int | None,
    extremum: bool,
    tn: F64,
    hn: F64,
    gn: F64,
    in_range,
    stats: RootStats | None,
) -> None:
    """Run the bracket search for rays ``idx`` and merge its roots into the (sorted) columns ``tn, hn, gn`` in place."""
    bins = bins or (BINS_ODDASPHE if surface.kind == "ODDASPHE" else BINS)
    p, dd = pr[idx], d[idx]
    lo, hi = extent.chord(p, dd)  # type: ignore[union-attr]
    if bounds is not None and math.isfinite(bounds.zmin):
        zc, half = 0.5 * (bounds.zmin + bounds.zmax), 0.5 * (bounds.zmax - bounds.zmin)
        lo_z, hi_z = _slab(p[:, 2] - zc, dd[:, 2], half)
        lo, hi = np.maximum(lo, lo_z), np.minimum(hi, hi_z)
    lo = np.maximum(lo, tmin[idx] - t0[idx])
    live = np.flatnonzero((hi > lo) & np.isfinite(lo) & np.isfinite(hi))
    if stats is not None:
        stats.bracket_rays += live.size
    if live.size == 0:
        return
    rows, t, hit, grad = _bracket(surface, p[live], dd[live], lo[live], hi[live], bins, extremum, stats)
    if rows.size == 0:
        return
    target = idx[live[rows]]
    t_abs = t0[target] + t
    keep = in_range(hit) & (t_abs > tmin[target])
    target, t_abs, hit, grad = target[keep], t_abs[keep], hit[keep], grad[keep]
    if target.size == 0:
        return
    rays = np.unique(target)
    old_ok = ~np.isnan(tn[rays])
    r_old, c_old = np.nonzero(old_ok)
    all_ray = np.concatenate([rays[r_old], target])
    all_t = np.concatenate([tn[rays][r_old, c_old], t_abs])
    all_hit = np.concatenate([hn[rays][r_old, c_old], hit])
    all_grad = np.concatenate([gn[rays][r_old, c_old], grad])
    order = np.lexsort((all_t, all_ray))
    all_ray, all_t, all_hit, all_grad = all_ray[order], all_t[order], all_hit[order], all_grad[order]
    tn[rays] = np.nan
    hn[rays] = np.nan
    gn[rays] = np.nan
    fresh = np.ones(all_ray.size, dtype=bool)
    fresh[1:] = (all_ray[1:] != all_ray[:-1]) | (all_t[1:] - all_t[:-1] > ROOT_DISTINCT_MM)
    all_ray, all_t, all_hit, all_grad = all_ray[fresh], all_t[fresh], all_hit[fresh], all_grad[fresh]
    starts = np.ones(all_ray.size, dtype=bool)
    starts[1:] = all_ray[1:] != all_ray[:-1]
    column = np.arange(all_ray.size) - np.maximum.accumulate(np.where(starts, np.arange(all_ray.size), 0))
    first_two = column < 2
    tn[all_ray[first_two], column[first_two]] = all_t[first_two]
    hn[all_ray[first_two], column[first_two]] = all_hit[first_two]
    gn[all_ray[first_two], column[first_two]] = all_grad[first_two]


def forward_roots(
    surface: Surface,
    p: F64,
    d: F64,
    extent: Extent | None = None,
    bounds: SagBounds | None = None,
    *,
    t_min: float | F64 = T_EPS,
    bins: int | None = None,
    extremum: bool = True,
    stats: RootStats | None = None,
) -> tuple[F64, F64]:
    """``(t1, t2)``: the nearest two forward roots inside the range; NaN where absent (plan line 168)."""
    hits = forward_hits(surface, p, d, extent, bounds, t_min=t_min, bins=bins, extremum=extremum, stats=stats)
    return hits.t[:, 0], hits.t[:, 1]


def brute_roots(
    surface: Surface,
    p: F64,
    d: F64,
    extent: Extent,
    bounds: SagBounds,
    *,
    n_nodes: int = 20001,
    t_min: float = T_EPS,
    chunk: int = 64,
) -> list[F64]:
    """Every sign change of ``z − sag`` on ``n_nodes`` nodes of the chord inside the range, by bisection alone.

    The dense reference of E6's missed-root rate: no seed, no Newton, no branch filter. Two roots closer than one node
    spacing are invisible to it. Each entry holds that ray's roots with ``t > t_min``, ascending."""
    sag = T._sag_fn(surface.kind)
    out: list[F64] = []
    zc, half = 0.5 * (bounds.zmin + bounds.zmax), 0.5 * (bounds.zmax - bounds.zmin)
    fractions = np.linspace(0.0, 1.0, n_nodes)
    for start in range(0, p.shape[0], chunk):
        pc, dc = p[start : start + chunk], d[start : start + chunk]
        lo, hi = extent.chord(pc, dc)
        if math.isfinite(half):
            lo_z, hi_z = _slab(pc[:, 2] - zc, dc[:, 2], half)
            lo, hi = np.maximum(lo, lo_z), np.minimum(hi, hi_z)
        lo = np.maximum(lo, t_min)
        roots: list[list[float]] = [[] for _ in range(pc.shape[0])]
        live = np.flatnonzero((hi > lo) & np.isfinite(lo) & np.isfinite(hi))
        if live.size:
            nodes = lo[live, None] + (hi - lo)[live, None] * fractions
            xs = pc[live, 0, None] + nodes * dc[live, 0, None]
            ys = pc[live, 1, None] + nodes * dc[live, 1, None]
            g = pc[live, 2, None] + nodes * dc[live, 2, None] - np.broadcast_to(sag(surface, xs, ys)[0], nodes.shape)
            with np.errstate(invalid="ignore"):
                rows, cols = np.nonzero(g[:, :-1] * g[:, 1:] <= 0.0)
            if rows.size:
                a, b, ga = nodes[rows, cols], nodes[rows, cols + 1], g[rows, cols]
                pb, db = pc[live[rows]], dc[live[rows]]
                for _ in range(60):
                    mid = 0.5 * (a + b)
                    q = pb + mid[:, None] * db
                    gm = q[:, 2] - np.broadcast_to(sag(surface, q[:, 0], q[:, 1])[0], mid.shape)
                    same = gm * ga > 0.0
                    a, b, ga = np.where(same, mid, a), np.where(same, b, mid), np.where(same, gm, ga)
                mid = 0.5 * (a + b)
                q = pb + mid[:, None] * db
                inside = extent.contains(q[:, 0], q[:, 1])
                for ray, t, keep in zip(live[rows], mid, inside, strict=True):
                    if keep:
                        roots[ray].append(float(t))
        out.extend(_distinct(r) for r in roots)
    return out


def _distinct(roots: list[float]) -> F64:
    """Ascending, one value per root: a node that falls on a root gives a sign change on both sides of it."""
    values = np.array(sorted(roots), dtype=np.float64)
    if values.size < 2:
        return values
    return values[np.concatenate([[True], np.diff(values) > ROOT_DISTINCT_MM])]
