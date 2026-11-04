"""E6 verifier p0-v-nonseq, check 04: ``forward_roots`` (the thing under test) against the own brute-force roots.

M1 adopts this rule, so a miss here is the point. Families (own construction, not the lane's ``_survey_rays``):
``tangent`` chord log-uniform from 1e-5 mm to the range, ``grazing`` crossing at 1e-8 to 0.3 rad, ``inside`` from points
just under or over the surface in any direction, ``on_surface`` from a point on the surface, ``multi`` sideways over the
surface, ``apex`` through the axis. Surfaces: the copies with a range, conics, and synthetic non-exact surfaces the
copies lack (gull wing, ripple, flat top, hyperbola + r⁴, cone + sphere, toroidal + y⁴, sag-domain edge in range).

A ray counts as missed when a true root among its first two inside the range and past T_EPS has no found root within
1e-6 mm. ``extra`` counts found roots with no true root near them whose residual is above 1e-9 mm. The planted defect
(``extremum=False``, the plan's rule) has to show misses on the same rays.

Run: uv run python scripts/bench_p0/verify/p0-v-nonseq_04_roots.py [--part real|conic|synthetic|all] [--n 600]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("nonseq_ref", Path(__file__).with_name("p0-v-nonseq_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["nonseq_ref"] = ref
_spec.loader.exec_module(ref)

_f_spec = importlib.util.spec_from_file_location("nonseq_fix", Path(__file__).with_name("p0-v-nonseq_14_rootfix.py"))
rootfix = importlib.util.module_from_spec(_f_spec)
sys.modules["nonseq_fix"] = rootfix
_f_spec.loader.exec_module(rootfix)

from proto import roots as R  # noqa: E402
from proto.roots import T_EPS, Extent, forward_roots, sag_bounds  # noqa: E402

from optray.contracts.zmx_types import make_surface  # noqa: E402

OUT = Path(tempfile.gettempdir()) / "p0-v-nonseq_04_roots.out.json"
CHORD_EDGES = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e9)


def rays_tangent(surface, ext: Extent, n: int, rng) -> list:
    out = []
    r = ext.bound_radius
    for _ in range(n):
        rho, phi = 0.97 * r * math.sqrt(rng.uniform()), rng.uniform(0.0, 2.0 * math.pi)
        x, y = ext.cx + rho * math.cos(phi), ext.cy + rho * math.sin(phi)
        if not bool(ext.contains(np.array([x]), np.array([y]))[0]):
            continue
        ray = ref.near_tangent(
            surface,
            x,
            y,
            rng.uniform(0.0, 2.0 * math.pi),
            10.0 ** rng.uniform(-5.0, math.log10(r)),
            rng.uniform(0.2, 3.0) * r,
        )
        if ray is not None:
            out.append((ray.p, ray.d, ray.t_c))
    return out


def _surface_point(surface, ext: Extent, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    r = ext.bound_radius
    for _ in range(20):
        rho, phi = r * math.sqrt(rng.uniform()), rng.uniform(0.0, 2.0 * math.pi)
        x, y = ext.cx + rho * math.cos(phi), ext.cy + rho * math.sin(phi)
        if bool(ext.contains(np.array([x]), np.array([y]))[0]):
            z = float(ref.own_sag(surface, np.asarray(x), np.asarray(y)))
            if math.isfinite(z):
                gx, gy = ref.own_grad(surface, x, y)
                if math.isfinite(gx) and math.isfinite(gy):
                    nrm = np.array([-gx, -gy, 1.0])
                    nrm /= np.linalg.norm(nrm)
                    return np.array([x, y, z]), nrm, np.array([gx, gy])
    return None


def rays_grazing(surface, ext: Extent, n: int, rng) -> list:
    out = []
    for _ in range(n):
        got = _surface_point(surface, ext, rng)
        if got is None:
            continue
        point, nrm, _ = got
        a = rng.normal(size=3)
        tau = a - np.dot(a, nrm) * nrm
        tau /= np.linalg.norm(tau)
        alpha = 10.0 ** rng.uniform(-8.0, math.log10(0.3))
        d = math.cos(alpha) * tau + math.copysign(math.sin(alpha), rng.uniform(-1.0, 1.0)) * nrm
        lead = rng.uniform(0.2, 3.0) * ext.bound_radius
        out.append((point - lead * d, d, lead))
    return out


def rays_inside(surface, ext: Extent, n: int, rng) -> list:
    out = []
    for _ in range(n):
        got = _surface_point(surface, ext, rng)
        if got is None:
            continue
        point, nrm, _ = got
        h = 10.0 ** rng.uniform(-6.0, math.log10(0.5 * ext.bound_radius))
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        out.append((point + math.copysign(h, rng.uniform(-1.0, 1.0)) * nrm, d, 0.0))
    return out


def rays_on_surface(surface, ext: Extent, n: int, rng) -> list:
    out = []
    for _ in range(n):
        got = _surface_point(surface, ext, rng)
        if got is None:
            continue
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        out.append((got[0], d, 0.0))
    return out


def rays_multi(surface, ext: Extent, n: int, rng) -> list:
    """Sideways across the range, at a height within the sag span, a small tilt: chords with many roots if any."""
    out = []
    r = ext.bound_radius
    bounds = sag_bounds(surface, ext)
    lo, hi = bounds.zmin, bounds.zmax
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return out
    for _ in range(n):
        az = rng.uniform(0.0, 2.0 * math.pi)
        off = rng.uniform(-0.9, 0.9) * r
        d = np.array([math.cos(az), math.sin(az), rng.normal(0.0, 0.03)])
        d /= np.linalg.norm(d)
        start = np.array(
            [ext.cx - 1.5 * r * d[0] - off * d[1], ext.cy - 1.5 * r * d[1] + off * d[0], rng.uniform(lo, hi)]
        )
        out.append((start, d, 1.5 * r))
    return out


def rays_apex(surface, ext: Extent, n: int, rng) -> list:
    """Through a point near the axis at a height near the vertex: the cone kink and steep aim."""
    out = []
    r = ext.bound_radius
    for _ in range(n):
        target = np.array([10.0 ** rng.uniform(-9.0, 0.0), 10.0 ** rng.uniform(-9.0, 0.0), 0.0]) * rng.choice(
            (-1.0, 1.0), 3
        )
        target[2] = float(ref.own_sag(surface, np.asarray(target[0]), np.asarray(target[1]))) + rng.normal(0.0, 1e-3)
        th, az = math.radians(rng.uniform(0.0, 90.0)), rng.uniform(0.0, 2.0 * math.pi)
        d = np.array([math.sin(th) * math.cos(az), math.sin(th) * math.sin(az), math.cos(th)])
        out.append((target - 2.0 * r * d, d, 2.0 * r))
    return out


FAMILIES = {
    "tangent": rays_tangent,
    "grazing": rays_grazing,
    "inside": rays_inside,
    "on_surface": rays_on_surface,
    "multi": rays_multi,
    "apex": rays_apex,
}


def truth(surface, ext: Extent, p: np.ndarray, d: np.ndarray, t_hint: float) -> list[float]:
    w = ref.chord_window(p, d, ext.bound_radius * (1.0 + 1e-9) + math.hypot(ext.cx, ext.cy))
    if w is None:
        return []
    span = ref.sag_span(surface, ext.kind, ext.a, ext.b, ext.cx, ext.cy)
    lo, hi = ref.clip_to_slab(p, d, max(w[0], T_EPS), w[1], span[0], span[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return []
    near = np.logspace(-9.0, math.log10(2.0 * ext.bound_radius), 80)
    extra = np.concatenate([t_hint + near, t_hint - near, [t_hint], lo + near])
    roots = ref.brute_roots(surface, p, d, lo, hi, n=1201, extra=extra)
    out = [
        t
        for t in roots
        if t > T_EPS and bool(ext.contains(np.array([p[0] + t * d[0]]), np.array([p[1] + t * d[1]]))[0])
    ]
    return merge_noise(surface, p, d, out)


def merge_noise(surface, p: np.ndarray, d: np.ndarray, roots: list[float]) -> list[float]:
    """Sign flips of ``g`` inside its rounding noise are one root: neighbours whose midpoint has |g| below the noise."""
    if len(roots) < 2:
        return roots
    kept = [roots[0]]
    for t in roots[1:]:
        mid = 0.5 * (kept[-1] + t)
        z = p[2] + mid * d[2]
        noise = 64.0 * np.finfo(float).eps * (abs(z) + abs(p[0] + mid * d[0]) + abs(p[1] + mid * d[1]) + 1.0)
        if t - kept[-1] < 1e-4 and abs(float(ref.own_g(surface, p, d, np.asarray(mid)))) <= noise:
            continue
        kept.append(t)
    return kept


def diagnose(surface, ext: Extent, bounds, p: np.ndarray, d: np.ndarray, missed_t: float) -> str:
    """Which branch of ``forward_hits`` let the root go, from its own private pieces (the code under test)."""
    pp, dd = p[None], d[None]
    t0 = -np.sum(pp * dd, axis=1)
    pr = pp + t0[:, None] * dd
    t1, t2, on1, on2, plane, plane_only = R._seeds(surface, pr, dd, t0)
    if R.T._is_exact_quadric(surface):
        return "exact_quadric"
    two = bool((on1 & on2)[0])
    plane_like = bool(plane_only) or not bool((on1 | on2)[0])
    mono = abs(d[2]) > bounds.gmax * math.hypot(d[0], d[1])
    primary = np.atleast_1d(t1 if bool(on1[0]) else (t2 if bool(on2[0]) else plane)).copy()
    ok_a = np.array([False])
    hit_a = None
    ta = primary
    if np.isfinite(primary[0]):
        ta, hit_a, _, ok_a = R._newton(surface, pr, dd, primary)
    in_a = bool(ok_a[0]) and bool(ext.contains(hit_a[:, 0], hit_a[:, 1])[0])
    ok_b = np.array([False])
    tb = None
    if two and not mono:
        tb, _, _, ok_b = R._newton(surface, pr, dd, np.atleast_1d(t2).copy())
    distinct = bool(ok_a[0]) and bool(ok_b[0]) and abs(float(ta[0]) - float(tb[0])) > R.ROOT_DISTINCT_MM
    if not (plane_like or two):
        return "no_bracket_one_seed"
    if mono:
        if in_a:
            return "no_bracket_mono"
    elif distinct:
        return "no_bracket_two_distinct_seeds"
    lo, hi = ext.chord(pr, dd)
    if math.isfinite(bounds.zmin):
        zc, half = 0.5 * (bounds.zmin + bounds.zmax), 0.5 * (bounds.zmax - bounds.zmin)
        lo_z, hi_z = R._slab(pr[:, 2] - zc, dd[:, 2], half)
        lo, hi = np.maximum(lo, lo_z), np.minimum(hi, hi_z)
    lo = np.maximum(lo, T_EPS - t0)
    t_local = missed_t - float(t0[0])
    if not (float(lo[0]) <= t_local <= float(hi[0])):
        return "bracket_window_excludes_root"
    bins = R.BINS_ODDASPHE if surface.kind == "ODDASPHE" else R.BINS
    nodes = np.linspace(float(lo[0]), float(hi[0]), bins + 1)
    g = ref.own_g(surface, pr[0], d, nodes)
    j = max(min(int(np.searchsorted(nodes, t_local)) - 1, bins - 1), 0)
    if not (np.isfinite(g[j]) and np.isfinite(g[j + 1])):
        return "bracket_bin_end_outside_sag_domain"
    if g[j] * g[j + 1] <= 0.0:
        return "bracket_bin_has_a_sign_change_and_more_roots"
    return "bracket_hidden_pair_not_flagged_or_newton_lost"


def score(
    surface,
    ext: Extent,
    bounds,
    rays: list,
    *,
    extremum: bool = True,
    bins: int | None = None,
    plane_seeds: bool = False,
) -> dict:
    """``forward_roots`` on the rays. ``plane_seeds`` runs a variant, not the rule: with the quadric reported as a plane
    every
    non-monotonic ray goes to the bracket search, which shows what the two-distinct-seeds shortcut costs."""
    if not rays:
        return {"rays": 0}
    p = np.array([r[0] for r in rays])
    d = np.array([r[1] for r in rays])
    real_quadric = R.T._quadric
    if plane_seeds:
        R.T._quadric = lambda _s: (0.0, 0.0, 0.0)
    try:
        t1, t2 = forward_roots(surface, p, d, ext, bounds, extremum=extremum, bins=bins)
    finally:
        R.T._quadric = real_quadric
    return {"t1": t1, "t2": t2, "p": p, "d": d}


def evaluate(name: str, surface, ext: Extent, n: int, rng) -> dict:
    bounds = sag_bounds(surface, ext)
    result = {"surface": name, "families": {}}
    for family, builder in FAMILIES.items():
        rays = builder(surface, ext, n, rng)
        if not rays:
            result["families"][family] = {"rays": 0}
            continue
        found = score(surface, ext, bounds, rays)
        plan = score(surface, ext, bounds, rays, extremum=False)
        exact_quadric = R.T._is_exact_quadric(surface)
        always = score(surface, ext, bounds, rays, plane_seeds=True) if not exact_quadric else None
        fine = score(surface, ext, bounds, rays, plane_seeds=True, bins=256) if not exact_quadric else None
        ray_p = np.array([r[0] for r in rays])
        ray_d = np.array([r[1] for r in rays])
        fix_hits = rootfix.forward_hits_fixed(surface, ray_p, ray_d, ext, bounds)
        chord_bins = [[0, 0] for _ in range(len(CHORD_EDGES) - 1)]
        with_roots = missed = missed_first = plan_missed = extra = n_multi = 0
        mechanisms: dict[str, int] = {}
        first_miss_big_chord = 0
        first_miss_always = first_miss_fine = first_miss_plan = 0
        fix_missed = fix_first = fix_extra = fix_below = 0
        fix_examples = []
        second_duplicate = 0
        examples = []
        for i, (pp, dd, hint) in enumerate(rays):
            tr = truth(surface, ext, pp, dd, hint)
            got = [t for t in (found["t1"][i], found["t2"][i]) if np.isfinite(t)]
            got_plan = [t for t in (plan["t1"][i], plan["t2"][i]) if np.isfinite(t)]
            if len(tr) > 2:
                n_multi += 1
            for t in got:
                if not tr or min(abs(t - v) for v in tr) > 1e-6:
                    res = float(ref.own_g(surface, pp, dd, np.asarray(t)))
                    if abs(res) > 1e-9:
                        extra += 1
                        examples.append(
                            {
                                "kind": "extra",
                                "family": family,
                                "p": pp.tolist(),
                                "d": dd.tolist(),
                                "t": t,
                                "residual": res,
                            }
                        )
                    else:
                        tr = sorted([*tr, t])
            if not tr:
                continue
            with_roots += 1
            want = tr[:2]
            miss = [t for t in want if not got or min(abs(t - v) for v in got) > 1e-6]
            miss_plan = [t for t in want if not got_plan or min(abs(t - v) for v in got_plan) > 1e-6]
            plan_missed += int(bool(miss_plan))
            got_fix = [t for t in fix_hits.t[i] if np.isfinite(t)]
            miss_fix = [t for t in want if not got_fix or min(abs(t - v) for v in got_fix) > 1e-6]
            below = (
                bool(miss_fix)
                and len(got_fix) == 2
                and got_fix[1] - got_fix[0] < 1e-5
                and abs(want[0] - got_fix[0]) <= 1e-6
                and abs(want[0] - got_fix[1]) <= 1e-5
            )
            fix_below += int(below)
            fix_missed += int(bool(miss_fix) and not below)
            fix_first += int(not got_fix or min(abs(want[0] - v) for v in got_fix) > 1e-6)
            for t in got_fix:
                if min(abs(t - v) for v in tr) > 1e-6 and abs(float(ref.own_g(surface, pp, dd, np.asarray(t)))) > 1e-9:
                    fix_extra += 1
            if miss_fix and not below and len(fix_examples) < 6:
                fix_examples.append(
                    {
                        "p": pp.tolist(),
                        "d": dd.tolist(),
                        "truth": tr[:4],
                        "found": got_fix,
                        "chord": tr[1] - tr[0] if len(tr) > 1 else None,
                    }
                )
            first_miss_plan += int(not got_plan or min(abs(want[0] - v) for v in got_plan) > 1e-6)
            if always is not None:
                got_a = [t for t in (always["t1"][i], always["t2"][i]) if np.isfinite(t)]
                got_f = [t for t in (fine["t1"][i], fine["t2"][i]) if np.isfinite(t)]
                first_miss_always += int(not got_a or min(abs(want[0] - v) for v in got_a) > 1e-6)
                first_miss_fine += int(not got_f or min(abs(want[0] - v) for v in got_f) > 1e-6)
            chord = tr[1] - tr[0] if len(tr) >= 2 else None
            if chord is not None:
                for j in range(len(chord_bins)):
                    if CHORD_EDGES[j] <= chord < CHORD_EDGES[j + 1]:
                        chord_bins[j][0] += 1
                        chord_bins[j][1] += int(bool(miss))
            if miss:
                missed += 1
                is_first = abs(miss[0] - want[0]) < 1e-9
                missed_first += int(is_first)
                label = diagnose(surface, ext, bounds, pp, dd, miss[0])
                # the same root twice: a second column within 1e-6 mm of the first crowds out a true root
                if len(got) == 2 and abs(got[1] - got[0]) <= 1e-6 and not is_first:
                    label = "second_column_repeats_first_root"
                    second_duplicate += 1
                mechanisms[label] = mechanisms.get(label, 0) + 1
                first_miss_big_chord += int(is_first and (chord is None or chord > 1e-3))
                keep = len(examples) < 12 or (
                    label != "second_column_repeats_first_root"
                    and sum(e.get("mechanism") != "second_column_repeats_first_root" for e in examples) < 12
                )
                if keep:
                    examples.append(
                        {
                            "kind": "miss",
                            "family": family,
                            "p": pp.tolist(),
                            "d": dd.tolist(),
                            "truth": tr[:4],
                            "found": got,
                            "chord": chord,
                            "mechanism": label,
                        }
                    )
        result["families"][family] = {
            "rays": len(rays),
            "rays_with_roots": with_roots,
            "rays_gt2_roots": n_multi,
            "missed": missed,
            "missed_first_root": missed_first,
            "missed_first_root_chord_gt_1e-3": first_miss_big_chord,
            "mechanisms": mechanisms,
            "first_missed_plan_rule": first_miss_plan,
            "fix_missed": fix_missed,
            "fix_first_missed": fix_first,
            "fix_extra": fix_extra,
            "fix_pair_below_resolution": fix_below,
            "fix_examples": fix_examples,
            "first_missed_variant_always_bracket_16_64": first_miss_always,
            "first_missed_variant_always_bracket_256": first_miss_fine,
            "plan_rule_missed": plan_missed,
            "extra": extra,
            "by_chord": {
                f"{CHORD_EDGES[j]:g}-{CHORD_EDGES[j + 1]:g}": chord_bins[j]
                for j in range(len(chord_bins))
                if chord_bins[j][0]
            },
            "examples": examples[:24],
        }
    return result


def real_cases(systems) -> list:
    return [
        ("AX2510-A/S2", systems["AX2510-A"].surfaces[2], Extent("circ", 12.7, 12.7)),
        ("AL100200G/S1", systems["AL100200G"].surfaces[1], Extent("circ", 50.0, 50.0)),
        ("AL75150G/S1", systems["AL75150G"].surfaces[1], Extent("circ", 37.5, 37.5)),
        ("MPD124-M01/S2", systems["MPD124-M01"].surfaces[2], Extent("circ", 12.7, 12.7, 0.0, 35.92102448428)),
        ("LA1131/S1", systems["LA1131"].surfaces[1], Extent("circ", 12.7, 12.7)),
        ("45-089/S1", systems["45-089"].surfaces[1], Extent("circ", 1.25, 1.25)),
        ("45-089/S2", systems["45-089"].surfaces[2], Extent("circ", 1.25, 1.25)),
        ("45-089/S3", systems["45-089"].surfaces[3], Extent("circ", 1.25, 1.25)),
        ("22-155/S1", systems["22-155"].surfaces[1], Extent("circ", 2.7, 2.7)),
        ("22-155/S2", systems["22-155"].surfaces[2], Extent("circ", 2.7, 2.7)),
        ("LA1116-AB/S1", systems["LA1116-AB"].surfaces[1], Extent("circ", 3.0, 3.0)),
        ("45-940/S1", systems["45-940"].surfaces[1], Extent("rect", 5.0, 1.5)),
        ("45-940/S2", systems["45-940"].surfaces[2], Extent("rect", 5.0, 1.5)),
        ("cyl45/S2", systems["cyl45"].surfaces[2], Extent("circ", 6.0, 6.0)),
    ]


def conic_cases() -> list:
    out = []
    for c in (0.2, -0.2, 0.05, -0.05, 0.01):
        for k in (-5.0, -2.0, -1.0, -0.5, 0.0, 0.5, 2.0):
            lim = 1.0 / abs(c) / math.sqrt(1.0 + k) if k > -1.0 else 8.0 / abs(c)
            r = 0.92 * lim if k > -1.0 else min(lim, 50.0)
            out.append(
                (f"conic c={c} k={k} R={r:.3g}", make_surface(1, "STANDARD", curv=c, conic=k), Extent("circ", r, r))
            )
    return out


def synthetic_cases() -> list:
    def ev(c=0.0, k=0.0, **p):
        parm = tuple((int(key[1:]), v) for key, v in p.items())
        return make_surface(1, "EVENASPH", curv=c, conic=k, parm=parm)

    def odd(c=0.0, k=0.0, **p):
        parm = tuple((int(key[1:]), v) for key, v in p.items())
        return make_surface(1, "ODDASPHE", curv=c, conic=k, parm=parm)

    def tor(c=0.0, k=0.0, **p):
        parm = tuple((int(key[1:]), v) for key, v in p.items())
        return make_surface(1, "TOROIDAL", curv=c, conic=k, parm=parm)

    return [
        ("parabola by r^2, c=0", ev(p1=0.05), Extent("circ", 5.0, 5.0)),
        ("flat top r^4, c=0", ev(p2=1e-3), Extent("circ", 5.0, 5.0)),
        ("gull wing c=.1 r^4", ev(c=0.1, p2=-1.5e-3), Extent("circ", 6.0, 6.0)),
        ("high order c=.02 r^16", ev(c=0.02, p8=1e-12), Extent("circ", 5.0, 5.0)),
        ("ripple c=0 r^2..r^8", ev(p1=0.1, p2=-0.02, p3=1.5e-3, p4=-4e-5), Extent("circ", 4.5, 4.5)),
        ("strong ripple c=.05 r^4..r^12", ev(c=0.05, p2=-0.01, p3=1.5e-3, p4=-8e-5, p6=1e-8), Extent("circ", 5.0, 5.0)),
        ("hyperbola k=-3 r^4", ev(c=0.05, k=-3.0, p2=1e-5), Extent("circ", 15.0, 15.0)),
        ("steep z=r^2", ev(p1=1.0), Extent("circ", 3.0, 3.0)),
        ("domain edge in range c=.2 r^4", ev(c=0.2, p2=1e-5), Extent("circ", 5.0, 5.0)),
        ("near edge c=.2 R=4.9 r^4", ev(c=0.2, p2=1e-5), Extent("circ", 4.9, 4.9)),
        ("cone + sphere c=.02 r^1", odd(c=0.02, p1=-0.2), Extent("circ", 10.0, 10.0)),
        ("cone + r^3", odd(p1=-0.176, p3=1e-3), Extent("circ", 12.7, 12.7)),
        ("r^2 by odd", odd(p2=0.05), Extent("circ", 5.0, 5.0)),
        ("steep cone r^1=1", odd(p1=1.0), Extent("circ", 5.0, 5.0)),
        ("toroidal c=.1 y^4", tor(c=0.1, p2=1e-3), Extent("rect", 8.0, 4.0)),
        ("toroidal c=0 y^2 by parm", tor(p2=0.05), Extent("rect", 8.0, 4.0)),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--only", default=None, help="substring of the surface name")
    args = ap.parse_args()
    systems = ref.loadable()
    cases = []
    if args.part in ("real", "all"):
        cases += real_cases(systems)
    if args.part in ("conic", "all"):
        cases += conic_cases()
    if args.part in ("synthetic", "all"):
        cases += synthetic_cases()
    if args.only:
        cases = [c for c in cases if args.only in c[0]]
    rng = np.random.default_rng(404)
    out = []
    with ref.slot():
        for name, surface, ext in cases:
            res = evaluate(name, surface, ext, args.n, rng)
            out.append(res)
            line = []
            for fam, f in res["families"].items():
                if f["rays"]:
                    line.append(
                        f"{fam} {f['rays_with_roots']}/{f['rays']} miss {f['missed']}"
                        f"(first {f['missed_first_root']}, big {f['missed_first_root_chord_gt_1e-3']})"
                        f" plan {f['plan_rule_missed']}(first {f['first_missed_plan_rule']})"
                        f" always-bracket first {f['first_missed_variant_always_bracket_16_64']}"
                        f"/{f['first_missed_variant_always_bracket_256']}"
                        f" fix {f['fix_missed']}(first {f['fix_first_missed']}, xtr {f['fix_extra']},"
                        f" below {f['fix_pair_below_resolution']})"
                        f" xtr {f['extra']} >2:{f['rays_gt2_roots']} {f['mechanisms'] or ''}"
                    )
            print(name, "|", " | ".join(line), flush=True)
            OUT.with_suffix(f".{args.part}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
