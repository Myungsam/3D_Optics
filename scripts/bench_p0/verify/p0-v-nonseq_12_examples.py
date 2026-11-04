"""E6 verifier p0-v-nonseq, check 12: the minimal repro of the root rule's failures, proved in 60-digit arithmetic.

Each case is one surface and one ray in the surface's local frame, with short inputs where the failure allows it. The
roots
come from the own brute-force search and are then proved exactly: ``g(t) = z(t) - sag`` is evaluated at 60 digits
between
neighbouring roots, so the sign pattern itself shows they exist, and each root is polished by exact bisection. Beside
them:
``forward_roots`` (the rule M1 would adopt), the branch that let the root go, and the rule proposed in check 14.

The last case runs the first ray through a lens with ``trace_nonseq``: the tree passes the first crossing with no node.

Run: uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_12_examples.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("nonseq_ref", Path(__file__).with_name("p0-v-nonseq_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["nonseq_ref"] = ref
_spec.loader.exec_module(ref)

_r_spec = importlib.util.spec_from_file_location("nonseq_roots", Path(__file__).with_name("p0-v-nonseq_04_roots.py"))
roots_check = importlib.util.module_from_spec(_r_spec)
sys.modules["nonseq_roots"] = roots_check
_r_spec.loader.exec_module(roots_check)
rootfix = roots_check.rootfix

import mpmath as mp  # noqa: E402
from proto.nonseq import Interaction, build_table, trace_nonseq  # noqa: E402
from proto.roots import Extent, forward_roots, sag_bounds  # noqa: E402

from optray.contracts.zmx_types import build_system, make_surface  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402

GLASS = default_glass_provider()
mp.mp.dps = 60


def even(c=0.0, k=0.0, **p):
    return make_surface(1, "EVENASPH", curv=c, conic=k, parm=tuple((int(a[1:]), v) for a, v in p.items()))


def odd(c=0.0, k=0.0, **p):
    return make_surface(1, "ODDASPHE", curv=c, conic=k, parm=tuple((int(a[1:]), v) for a, v in p.items()))


GULL = even(c=0.1, p2=-1.5e-3)
GULL_EXT = Extent("circ", 6.0, 6.0)
STRONG = even(c=0.05, p2=-0.01, p3=1.5e-3, p4=-8e-5, p6=1e-8)
STRONG_EXT = Extent("circ", 5.0, 5.0)
RIPPLE = even(p1=0.1, p2=-0.02, p3=1.5e-3, p4=-4e-5)
RIPPLE_EXT = Extent("circ", 4.5, 4.5)
CONE_SPHERE = odd(c=0.02, p1=-0.2)
CONE_SPHERE_EXT = Extent("circ", 10.0, 10.0)


def unit(*v) -> np.ndarray:
    a = np.array(v, dtype=np.float64)
    return a / np.linalg.norm(a)


CASES = [
    ("gull wing: two seeds reach roots 2 and 3, root 1 lost", GULL, GULL_EXT, (12.0, 0.0, 0.2), unit(-1.0, 0.0, 0.0)),
    ("strong ripple: one on-branch seed, root 1 lost", STRONG, STRONG_EXT, (10.0, 0.0, 0.0), unit(-1.0, 0.0, 0.0)),
    (
        "strong ripple: two seeds collapse nowhere, root 1 lost",
        STRONG,
        STRONG_EXT,
        (10.0, 0.0, -5.0),
        unit(-1.0, 0.0, 0.5),
    ),
    ("cone on a sphere: the only root lost", CONE_SPHERE, CONE_SPHERE_EXT, (0.0, 0.0, 0.0), unit(-0.5, 0.1, -0.1)),
    (
        "ripple: a pair shares a bin with a sign change, root 1 lost",
        RIPPLE,
        RIPPLE_EXT,
        (-11.637528243822057, 0.06492409590763198, 1.440839468162356),
        np.array([0.9919138217772843, -0.00638544227756116, -0.12675250014931436]),
    ),
    (
        "ripple: three roots in a bin, roots 2 and 3 lost",
        RIPPLE,
        RIPPLE_EXT,
        (-7.756007648380401, -5.188915709447534, 0.013442034844080186),
        np.array([0.7167258173808805, 0.6971933436335402, 0.015018132133949466]),
    ),
]


def exact_g(surface, p, d, t) -> mp.mpf:
    """``g(t)`` at 60 digits for STANDARD, EVENASPH and ODDASPHE, written out here."""
    x = mp.mpf(float(p[0])) + mp.mpf(t) * mp.mpf(float(d[0]))
    y = mp.mpf(float(p[1])) + mp.mpf(t) * mp.mpf(float(d[1]))
    z = mp.mpf(float(p[2])) + mp.mpf(t) * mp.mpf(float(d[2]))
    s = x * x + y * y
    c, k = mp.mpf(surface.curv), mp.mpf(surface.conic)
    sag = c * s / (1 + mp.sqrt(1 - (1 + k) * c * c * s))
    for i, v in surface.parm:
        if surface.kind == "EVENASPH":
            sag += mp.mpf(v) * s**i
        elif surface.kind == "ODDASPHE":
            sag += mp.mpf(v) * mp.sqrt(s) ** i
    return z - sag


def exact_roots(surface, p, d, claimed: list[float], end: float) -> tuple[list[float], str]:
    """Sign of the exact ``g`` before, between and after the claimed roots, and each root by exact bisection."""
    marks = [0.0 if not claimed else max(claimed[0] - 1.0, 1e-9)]
    marks += [0.5 * (a + b) for a, b in zip(claimed[:-1], claimed[1:], strict=True)]
    marks += [end]
    signs = ["+" if exact_g(surface, p, d, t) > 0 else "-" for t in marks]
    roots = []
    for lo, hi in zip(marks[:-1], marks[1:], strict=True):
        a, b = mp.mpf(lo), mp.mpf(hi)
        ga = exact_g(surface, p, d, a)
        if ga * exact_g(surface, p, d, b) > 0:
            roots.append(math.nan)
            continue
        for _ in range(190):
            m = (a + b) / 2
            gm = exact_g(surface, p, d, m)
            if (gm > 0) == (ga > 0):
                a, ga = m, gm
            else:
                b = m
        roots.append(float((a + b) / 2))
    return roots, "".join(signs)


def case_row(label: str, surface, ext: Extent, p, d) -> dict:
    p = np.array(p, dtype=np.float64)
    bounds = sag_bounds(surface, ext)
    tr = roots_check.truth(surface, ext, p, d, 0.0)
    w = ref.chord_window(p, d, ext.bound_radius)
    roots, signs = exact_roots(surface, p, d, tr, w[1])
    t1, t2 = forward_roots(surface, p[None], d[None], ext, bounds)
    fixed = rootfix.forward_hits_fixed(surface, p[None], d[None], ext, bounds)
    got = [float(t) for t in (t1[0], t2[0]) if np.isfinite(t)]
    miss = [t for t in tr[:2] if not got or min(abs(t - v) for v in got) > 1e-6]
    return {
        "case": label,
        "surface": {
            "kind": surface.kind,
            "c": surface.curv,
            "k": surface.conic,
            "parm": surface.parm,
            "range_mm": ext.a,
        },
        "p": p.tolist(),
        "d": d.tolist(),
        "exact_roots": roots,
        "g_signs": signs,
        "forward_roots": [float(t1[0]), float(t2[0])],
        "branch": roots_check.diagnose(surface, ext, bounds, p, d, miss[0]) if miss else None,
        "proposed_rule": fixed.t[0].tolist(),
    }


def example_ax2510() -> dict:
    """The copy's own axicon, first ray of a fixed near-tangent search where column 2 repeats column 1."""
    s = ref.loadable()["AX2510-A"].surfaces[2]
    ext = Extent("circ", 12.7, 12.7)
    bounds = sag_bounds(s, ext)
    rng = np.random.default_rng(1212)
    for _ in range(4000):
        rho, phi = 12.0 * math.sqrt(rng.uniform()), rng.uniform(0.0, 2.0 * math.pi)
        ray = ref.near_tangent(
            s, rho * math.cos(phi), rho * math.sin(phi), rng.uniform(0.0, 6.28), 10.0 ** rng.uniform(-4.8, -3.0), 10.0
        )
        if ray is None:
            continue
        t1, t2 = forward_roots(s, ray.p[None], ray.d[None], ext, bounds)
        a, b = float(t1[0]), float(t2[0])
        if math.isfinite(a) and math.isfinite(b) and abs(b - a) < 1e-6:
            tr = roots_check.truth(s, ext, ray.p, ray.d, ray.t_c)
            if len(tr) == 2:
                roots, signs = exact_roots(s, ray.p, ray.d, tr, ray.t_c + 5.0)
                fixed = rootfix.forward_hits_fixed(s, ray.p[None], ray.d[None], ext, bounds)
                return {
                    "case": "AX2510-A S2: near-tangent pair, column 2 repeats root 1, root 2 lost",
                    "p": ray.p.tolist(),
                    "d": ray.d.tolist(),
                    "exact_roots": roots,
                    "g_signs": signs,
                    "forward_roots": [a, b],
                    "columns_differ_by_mm": b - a,
                    "proposed_rule": fixed.t[0].tolist(),
                }
    return {"found": False}


def example_free_step() -> dict:
    """v1.1 ``_intersect`` and the prototype's copy: a ray within rounding of tangent on 45-940 S1 returns ``fail =
    0`` with a
    hit 0.35 mm off the surface and t off by exactly 1.5 mm. Exact: a double root at 4.378."""
    from optray.trace import tracer as T

    s = ref.loadable()["45-940"].surfaces[1]
    p = np.array([[1.1300103608584102, -1.5250416962863698, -1.639540476824879]])
    d = np.array([[0.6941151794970548, 0.5622786121435276, 0.4494962512832779]])
    hit, t, grad, fail = T._intersect(s, p, d)
    c = mp.mpf(s.curv)
    pm, dm = [mp.mpf(float(v)) for v in p[0]], [mp.mpf(float(v)) for v in d[0]]
    a = c * (dm[1] ** 2 + dm[2] ** 2)
    b = c * (pm[1] * dm[1] + pm[2] * dm[2]) - dm[2]
    e = c * (pm[1] ** 2 + pm[2] ** 2) - 2 * pm[2]
    root = mp.sqrt(b * b - a * e)
    fixed = rootfix.forward_hits_fixed(s, p, d, Extent("rect", 5.0, 1.5), None)
    return {
        "case": "45-940 S1, v1.1 trace: free Newton step at an exact double root",
        "p": p[0].tolist(),
        "d": d[0].tolist(),
        "exact_roots": [float((-b - root) / a), float((-b + root) / a)],
        "intersect_t": float(t[0]),
        "intersect_fail": int(fail[0]),
        "intersect_hit": hit[0].tolist(),
        "residual_mm": float(hit[0, 2] - ref.own_sag(s, np.asarray(hit[0, 0]), np.asarray(hit[0, 1]))),
        "proposed_rule": fixed.t[0].tolist(),
    }


def example_tree() -> dict:
    """A lens on the gull wing: glass above the surface, flat back. First case's ray, whole tree, rule and proposal."""
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(
                1,
                "EVENASPH",
                curv=0.1,
                parm=((2, -1.5e-3),),
                thickness=4.0,
                glass_name="N-BK7",
                semi_diameter=6.0,
                semi_diameter_auto=False,
            ),
            make_surface(2, thickness=30.0, semi_diameter=6.0, semi_diameter_auto=False),
            make_surface(3),
        ],
        gcat=("SCHOTT",),
    )
    table = build_table(system, 0.5876, GLASS)
    p, d = np.array([[12.0, 0.0, 0.2]]), unit(-1.0, 0.0, 0.0)[None]

    def nodes(tree) -> list[dict]:
        order = np.argsort(tree.depth)
        return [
            {
                "surface": int(tree.surface[i]),
                "kind": Interaction(int(tree.interaction[i])).name,
                "t_mm": float(np.linalg.norm(tree.pos[i] - p[0])),
            }
            for i in order
        ]

    import proto.nonseq as nonseq

    rule = nodes(trace_nonseq(table, p, d))
    real = nonseq.forward_hits
    nonseq.forward_hits = rootfix.forward_hits_fixed
    try:
        fixed = nodes(trace_nonseq(table, p, d))
    finally:
        nonseq.forward_hits = real
    return {"rule": rule, "proposed": fixed}


def main() -> None:
    rows = [case_row(*case) for case in CASES]
    rows.append(example_ax2510())
    rows.append(example_free_step())
    print(json.dumps({"cases": rows, "tree": example_tree()}, indent=1, default=str))


if __name__ == "__main__":
    main()
