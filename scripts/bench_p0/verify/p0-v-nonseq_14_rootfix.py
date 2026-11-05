"""E6 verifier p0-v-nonseq, check 14: the change proposed for ``forward_roots``, as running code beside the prototype.

Not a fix of ``proto/roots.py`` (a verifier does not fix): a separate function with the same call and result, built
from the
prototype's own pieces, so the claim "this closes the misses" can be measured. Exact quadrics go to the prototype
unchanged.
On any other surface:

1. **Every non-monotonic ray goes to the bracket search.** The two shortcuts go: two seeds that reach distinct roots may
   have stepped over one (gull wing), and one on-branch seed tells nothing (strong ripple). The monotonic skip stays:
   it is a
   theorem while the slope bound holds, and it keeps sequential rays bit-identical to ``trace``.
2. **Bins that could hide roots are split.** Where a straight line from a bin end reaches zero inside the bin, the
bin goes
   into 8 parts, up to ``REFINE_LEVELS`` times. This reaches a pair sitting in a bin that also has a sign change.
3. **A pair is told from a repeat by its slopes.** Two simple neighbouring roots have opposite slopes, a root found
twice
   has one. Results within ``SAME_ROOT_MM`` with the same slope are one root and the Newton seed's value is kept, so
   a Newton
   stop near a double root (its floor grows as the slope falls) can no longer crowd out the true second root.
4. **Newton is held to its bracket.** A result outside it falls back to bisection.
5. **A Newton result off the surface is dropped.** At an exact double root the slope is rounding: ``dt = -g/den`` can be
   1.5 mm while the round-off floor, which divides by the same ``den``, calls it converged, and the free last step takes
   it (``tracer.py:193-196``, copied in ``proto/roots.py``; repro in check 12). The tracer has to stay bit-identical, so
   the helper checks the result instead. Exact quadrics get only this check.

Run: uv run python scripts/bench_p0/verify/p0-v-nonseq_14_rootfix.py
Numbers on rays: ``p0-v-nonseq_04_roots.py`` (fix columns), whole path: ``p0-v-nonseq_06_fullpath.py --fixed``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("nonseq_ref", Path(__file__).with_name("p0-v-nonseq_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("nonseq_ref", ref)
_spec.loader.exec_module(ref)

from proto import roots as R  # noqa: E402

REFINE_LEVELS = 3
REFINE_PARTS = 8
SAME_ROOT_MM = 1e-3
FALLBACK_BISECTIONS = 52
OFF_SURFACE_MM = 1e-6


def _nodes(surface, p, d, lo, hi, parts: int):
    """(t, g, slope) on ``parts`` equal bins of each [lo, hi]; slope of ``z − sag`` from the sag gradient."""
    sag = R.T._sag_fn(surface.kind)
    t = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, parts + 1)
    x, y = p[:, 0, None] + t * d[:, 0, None], p[:, 1, None] + t * d[:, 1, None]
    z, gx, gy = sag(surface, x, y)
    g = p[:, 2, None] + t * d[:, 2, None] - np.broadcast_to(z, t.shape)
    with np.errstate(invalid="ignore"):
        slope = d[:, 2, None] - gx * d[:, 0, None] - gy * d[:, 1, None]
    return t, g, slope


def _suspect(ga, gb, sa, sb, w):
    """A bin a root could hide in: a line from an end reaches zero inside it, or an end is outside the sag domain."""
    with np.errstate(invalid="ignore"):
        near = (np.abs(ga) <= w * np.abs(sa)) | (np.abs(gb) <= w * np.abs(sb))
    one_nan = np.isfinite(ga) != np.isfinite(gb)
    return near | one_nan


def _intervals(surface, p, d, lo, hi, parts: int):
    """Bins after refinement: arrays (ray, a, b, ga, gb, sa, sb)."""
    t, g, s = _nodes(surface, p, d, lo, hi, parts)
    rows = np.repeat(np.arange(p.shape[0]), parts)
    a, b = t[:, :-1].ravel(), t[:, 1:].ravel()
    ga, gb, sa, sb = g[:, :-1].ravel(), g[:, 1:].ravel(), s[:, :-1].ravel(), s[:, 1:].ravel()
    final = []
    for level in range(REFINE_LEVELS + 1):
        split = _suspect(ga, gb, sa, sb, b - a) if level < REFINE_LEVELS else np.zeros(a.size, bool)
        final.append((rows[~split], a[~split], b[~split], ga[~split], gb[~split], sa[~split], sb[~split]))
        if not split.any():
            break
        r, la, hb = rows[split], a[split], b[split]
        t, g, s = _nodes(surface, p[r], d[r], la, hb, REFINE_PARTS)
        rows = np.repeat(r, REFINE_PARTS)
        a, b = t[:, :-1].ravel(), t[:, 1:].ravel()
        ga, gb, sa, sb = g[:, :-1].ravel(), g[:, 1:].ravel(), s[:, :-1].ravel(), s[:, 1:].ravel()
    return tuple(np.concatenate([f[i] for f in final]) for i in range(7))


def _solve(surface, p, d, rows, a, b, ga):
    """Root in each bracket: bisection, then Newton held to the bracket, then bisection again if it left."""
    if rows.size == 0:
        return rows, np.empty(0), np.empty((0, 3)), np.empty((0, 2))
    sag = R.T._sag_fn(surface.kind)
    pb, db = p[rows], d[rows]

    def bisect(a, b, ga, steps):
        for _ in range(steps):
            mid = 0.5 * (a + b)
            q = pb + mid[:, None] * db
            gm = q[:, 2] - np.broadcast_to(sag(surface, q[:, 0], q[:, 1])[0], mid.shape)
            with np.errstate(invalid="ignore"):
                same = gm * ga > 0.0
            a, b, ga = np.where(same, mid, a), np.where(same, b, mid), np.where(same, gm, ga)
        return a, b, ga

    a, b, ga = bisect(a, b, ga, R.BISECT_STEPS)
    t, hit, grad, ok = R._newton(surface, pb, db, 0.5 * (a + b))
    slack = 1e-9 + 1e-3 * (b - a)
    with np.errstate(invalid="ignore"):
        left = ~ok | (t < a - slack) | (t > b + slack)
    if left.any():
        a2, b2, _ = bisect(a, b, ga, FALLBACK_BISECTIONS)
        mid = 0.5 * (a2 + b2)
        q = pb + mid[:, None] * db
        z, gx, gy = sag(surface, q[:, 0], q[:, 1])
        z, gx, gy = (np.broadcast_to(v, mid.shape) for v in (z, gx, gy))
        t = np.where(left, mid, t)
        hit = np.where(left[:, None], np.stack([q[:, 0], q[:, 1], z], axis=1), hit)
        grad = np.where(left[:, None], np.stack([gx, gy], axis=1), grad)
        ok = ok | left
    keep = ok & np.isfinite(t)
    return rows[keep], t[keep], hit[keep], grad[keep]


def _bracket(surface, p, d, lo, hi, bins: int):
    """All brackets of the refined bins: sign changes, and pairs behind an extremum in a same-sign bin or a
    sign-change bin."""
    sag = R.T._sag_fn(surface.kind)
    rows, a, b, ga, gb, sa, sb = _intervals(surface, p, d, lo, hi, bins)
    with np.errstate(invalid="ignore"):
        same = ga * gb > 0.0
        change = ga * gb <= 0.0
        # toward zero at the left, away at the right: one extremum between; a sign-change bin whose slope turns too
        hidden = same & (ga * sa < 0.0) & (gb * sb > 0.0)
        turning = change & (sa * sb < 0.0)
    out_rows, out_a, out_b, out_ga = (
        [rows[change & ~turning]],
        [a[change & ~turning]],
        [b[change & ~turning]],
        [ga[change & ~turning]],
    )
    for mask in (hidden, turning):
        if not mask.any():
            continue
        r = rows[mask]
        mid, gm = R._extremum(sag, surface, p[r], d[r], a[mask], b[mask], sa[mask])
        with np.errstate(invalid="ignore"):
            left = ga[mask] * gm <= 0.0
            right = gm * gb[mask] <= 0.0
        out_rows += [r[left], r[right]]
        out_a += [a[mask][left], mid[right]]
        out_b += [mid[left], b[mask][right]]
        out_ga += [ga[mask][left], gm[right]]
    return _solve(
        surface,
        p,
        d,
        np.concatenate(out_rows),
        np.concatenate(out_a),
        np.concatenate(out_b),
        np.concatenate(out_ga),
    )


def _on_surface(surface, hit: np.ndarray) -> np.ndarray:
    """False where a Newton result is not on the surface (see point 5 of the module docstring)."""
    z = np.broadcast_to(R.T._sag_fn(surface.kind)(surface, hit[:, 0], hit[:, 1])[0], hit[:, 0].shape)
    with np.errstate(invalid="ignore"):
        return np.abs(hit[:, 2] - z) <= OFF_SURFACE_MM


def _exact_quadric(surface, p, d, extent, bounds, t_min, t_max, bins, stats):
    """The prototype, with an off-surface result removed and the columns closed up."""
    hits = R.forward_hits(surface, p, d, extent, bounds, t_min=t_min, t_max=t_max, bins=bins, stats=stats)
    for col in (0, 1):
        live = np.flatnonzero(np.isfinite(hits.t[:, col]))
        if live.size:
            off = live[~_on_surface(surface, hits.hit[live, col])]
            hits.t[off, col] = np.nan
    swap = np.flatnonzero(np.isnan(hits.t[:, 0]) & np.isfinite(hits.t[:, 1]))
    for arr in (hits.t, hits.hit, hits.grad):
        arr[swap] = arr[swap][:, ::-1]
    return hits


def forward_hits_fixed(
    surface, p, d, extent=None, bounds=None, *, t_min=R.T_EPS, t_max=None, bins=None, stats=None, **_
):
    """``proto.roots.forward_hits`` with the changes of the module docstring. Same call, same ``Hits``."""
    if extent is None or R.T._is_exact_quadric(surface):
        return _exact_quadric(surface, p, d, extent, bounds, t_min, t_max, bins, stats)
    n = p.shape[0]
    tmin = np.broadcast_to(np.asarray(t_min, dtype=np.float64), (n,))
    t0 = -np.sum(p * d, axis=1)
    pr = p + t0[:, None] * d
    t1, t2, on1, on2, plane, _ = R._seeds(surface, pr, d, t0)
    gmax = math.inf if bounds is None else bounds.gmax
    mono = np.abs(d[:, 2]) > gmax * np.hypot(d[:, 0], d[:, 1])
    primary = np.where(on1, t1, np.where(on2, t2, plane))

    def newton(mask, seed):
        t, hit, grad = np.full(n, np.nan), np.full((n, 3), np.nan), np.full((n, 2), np.nan)
        ok = np.zeros(n, dtype=bool)
        idx = np.flatnonzero(mask)
        if idx.size:
            t[idx], hit[idx], grad[idx], ok[idx] = R._newton(surface, pr[idx], d[idx], seed[idx])
            ok[idx] &= _on_surface(surface, hit[idx])
        return t, hit, grad, ok

    ta, hit_a, grad_a, ok_a = newton(np.isfinite(primary), primary)
    tb, hit_b, grad_b, ok_b = newton(on1 & on2 & ~mono, t2)
    in_a = ok_a & extent.contains(hit_a[:, 0], hit_a[:, 1])
    in_b = ok_b & extent.contains(hit_b[:, 0], hit_b[:, 1])
    with np.errstate(invalid="ignore"):
        good_a = in_a & (t0 + ta > tmin)
        good_b = in_b & (t0 + tb > tmin)
    need = ~mono | ~in_a
    tn = np.full((n, 2), np.nan)
    hn = np.full((n, 2, 3), np.nan)
    gn = np.full((n, 2, 2), np.nan)
    settled = good_a & ~need
    tn[settled, 0], hn[settled, 0], gn[settled, 0] = (t0 + ta)[settled], hit_a[settled], grad_a[settled]
    if stats is not None:
        stats.rays += n
        stats.newton_rays += int(np.count_nonzero(np.isfinite(primary)) + np.count_nonzero(on1 & on2 & ~mono))
    idx = np.flatnonzero(need)
    if idx.size == 0:
        return R.Hits(tn, hn, gn)
    pb, db = pr[idx], d[idx]
    lo, hi = extent.chord(pb, db)
    if bounds is not None and math.isfinite(bounds.zmin):
        zc, half = 0.5 * (bounds.zmin + bounds.zmax), 0.5 * (bounds.zmax - bounds.zmin)
        lo_z, hi_z = R._slab(pb[:, 2] - zc, db[:, 2], half)
        lo, hi = np.maximum(lo, lo_z), np.minimum(hi, hi_z)
    lo = np.maximum(lo, tmin[idx] - t0[idx])
    live = np.flatnonzero((hi > lo) & np.isfinite(lo) & np.isfinite(hi))
    if stats is not None:
        stats.bracket_rays += live.size
    parts = bins or (R.BINS_ODDASPHE if surface.kind == "ODDASPHE" else R.BINS)
    t_br, hit_br, grad_br, ray_br = np.empty(0), np.empty((0, 3)), np.empty((0, 2)), np.empty(0, dtype=np.int64)
    if live.size:
        rows, t, hit, grad = _bracket(surface, pb[live], db[live], lo[live], hi[live], parts)
        target = idx[live[rows]]
        t_abs = t0[target] + t
        keep = extent.contains(hit[:, 0], hit[:, 1]) & (t_abs > tmin[target])
        ray_br, t_br, hit_br, grad_br = target[keep], t_abs[keep], hit[keep], grad[keep]
    sel_a, sel_b = np.flatnonzero(good_a & need), np.flatnonzero(good_b & need)
    all_ray = np.concatenate([sel_a, sel_b, ray_br])
    if all_ray.size == 0:
        return R.Hits(tn, hn, gn)
    all_t = np.concatenate([(t0 + ta)[sel_a], (t0 + tb)[sel_b], t_br])
    all_hit = np.concatenate([hit_a[sel_a], hit_b[sel_b], hit_br])
    all_grad = np.concatenate([grad_a[sel_a], grad_b[sel_b], grad_br])
    is_seed = np.concatenate([np.ones(sel_a.size + sel_b.size, bool), np.zeros(t_br.size, bool)])
    dd = d[all_ray]
    with np.errstate(invalid="ignore"):
        slope = dd[:, 2] - all_grad[:, 0] * dd[:, 0] - all_grad[:, 1] * dd[:, 1]
    order = np.lexsort((all_t, all_ray))
    all_ray, all_t, all_hit, all_grad, is_seed, slope = (
        all_ray[order],
        all_t[order],
        all_hit[order],
        all_grad[order],
        is_seed[order],
        slope[order],
    )
    # walk the sorted roots: a neighbour within SAME_ROOT_MM with the same slope sign is the same root
    i = 0
    m = all_ray.size
    while i < m:
        ray = all_ray[i]
        best = i
        j = i + 1
        while (
            j < m
            and all_ray[j] == ray
            and all_t[j] - all_t[i] <= SAME_ROOT_MM
            and (slope[j] * slope[i] > 0.0 or all_t[j] - all_t[i] <= 1e-12)
        ):
            if is_seed[j] and not is_seed[best]:
                best = j
            j += 1
        if not np.isfinite(tn[ray, 1]):
            column = 0 if not np.isfinite(tn[ray, 0]) else 1
            tn[ray, column], hn[ray, column], gn[ray, column] = all_t[best], all_hit[best], all_grad[best]
        i = j
    return R.Hits(tn, hn, gn)


def main() -> None:
    """Sequential rays must not move: E6's own comparison with the change in place, and what the change costs."""
    import e6_nonseq as e6
    import proto.nonseq as nonseq

    from optray.glass.catalog import default_glass_provider

    glass = default_glass_provider()
    res = {}
    with ref.slot():
        for name in ("AL100200G.zmx", "AL75150G.zmx", "AX2510-A.zmx", "LA1131.zmx"):
            system = e6.load_system(name)
            wl = system.wavelengths_um[system.primary_wl_index]
            table = nonseq.build_table(system, wl, glass)
            pos, dirs, _ = e6.launch_rays(system, table, np.random.default_rng(e6.seed_of(name)), scale=1.0)
            base = e6.compare(system, table, pos, dirs, glass)
            real = nonseq.forward_hits
            nonseq.forward_hits = forward_hits_fixed
            try:
                fixed = e6.compare(system, table, pos, dirs, glass)
            finally:
                nonseq.forward_hits = real
            times = {"prototype": math.inf, "fixed": math.inf}
            for _ in range(4):
                start = time.perf_counter()
                nonseq.trace_nonseq(table, pos, dirs)
                times["prototype"] = min(times["prototype"], time.perf_counter() - start)
                nonseq.forward_hits = forward_hits_fixed
                try:
                    start = time.perf_counter()
                    nonseq.trace_nonseq(table, pos, dirs)
                    times["fixed"] = min(times["fixed"], time.perf_counter() - start)
                finally:
                    nonseq.forward_hits = real
            keys = ("eligible", "pos_max", "dir_max", "opl_max", "order_diverged", "rim_absorbed", "medium_mismatch")
            res[name] = {
                "rays": int(pos.shape[0]),
                "same_as_prototype": {k: base[k] == fixed[k] for k in keys},
                "prototype": {k: base[k] for k in keys},
                "fixed": {k: fixed[k] for k in keys},
                "seconds": times,
                "cost_ratio": times["fixed"] / times["prototype"],
            }
            print(name, json.dumps(res[name]), flush=True)


if __name__ == "__main__":
    main()
