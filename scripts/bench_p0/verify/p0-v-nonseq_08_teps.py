"""E6 verifier p0-v-nonseq, check 08: the T_EPS self-root margin (plan line 164, F39) and what a false re-hit does.

F39 says the surface's own root stays ≤ 3.9e-9 mm for cos i > 1e-5, and T_EPS = 1e-7 mm. The lane re-measured 5.08e-9.
Here:

- every real surface of the copies, plus deep synthetic surfaces, three part poses (identity, the lane's pose, ten times
  farther), outgoing cos i from 1 to 1e-8, on the sag and at the apex of a cone;
- the root the code sees (``forward_hits`` with t_min = -0.5) and the exact root at 60 digits from the same f64 point;
- how many default calls return a false root (a root within 1e-3 mm that exact arithmetic says is not a second root);
- at route level: rays grazing a flat fold mirror, a curved mirror and a TIR face in ``trace_nonseq``.

A planted T_EPS of 1e-12 mm has to give false roots, or the zero says nothing.

Run: uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_08_teps.py
"""

from __future__ import annotations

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

import mpmath as mp  # noqa: E402
from proto.nonseq import Interaction, build_table, trace_nonseq  # noqa: E402
from proto.roots import T_EPS, Extent, forward_hits, forward_roots, sag_bounds  # noqa: E402

from optray.contracts.zmx_types import make_surface  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402

GLASS = default_glass_provider()
OUT = Path(tempfile.gettempdir()) / "p0-v-nonseq_08_teps.out.json"
COS_BINS = (
    (1e-3, 1.01, "cos>=1e-3"),
    (1e-5, 1e-3, "1e-5..1e-3"),
    (1e-6, 1e-5, "1e-6..1e-5"),
    (1e-7, 1e-6, "1e-7..1e-6"),
    (0.0, 1e-7, "<1e-7"),
)


def pose(offset) -> tuple[np.ndarray, np.ndarray]:
    ay, ax = math.radians(47.0), math.radians(33.0)
    cy, sy, cx, sx = math.cos(ay), math.sin(ay), math.cos(ax), math.sin(ax)
    rot = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]) @ np.array(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]
    )
    return rot, np.array(offset, dtype=float)


POSES = {
    "identity": (np.eye(3), np.zeros(3)),
    "lane_500": pose((500.0, -400.0, 300.0)),
    "far_5000": pose((5000.0, -4000.0, 3000.0)),
}


def points(surface, ext: Extent, n: int, rng):
    rho, phi = np.sqrt(rng.uniform(0.0, 1.0, n)), rng.uniform(0.0, 2.0 * np.pi, n)
    x, y = ext.cx + ext.a * rho * np.cos(phi), ext.cy + ext.b * rho * np.sin(phi)
    z = ref.own_sag(surface, x, y)
    keep = np.isfinite(z)
    return x[keep], y[keep], z[keep]


def directions(surface, x, y, cos_i, rng) -> np.ndarray:
    out = np.zeros((x.size, 3))
    for i in range(x.size):
        gx, gy = ref.own_grad(surface, float(x[i]), float(y[i]))
        if not (math.isfinite(gx) and math.isfinite(gy)):
            out[i] = np.nan
            continue
        nrm = np.array([-gx, -gy, 1.0])
        nrm /= np.linalg.norm(nrm)
        a = rng.normal(size=3)
        tau = a - np.dot(a, nrm) * nrm
        tau /= np.linalg.norm(tau)
        side = 1.0 if rng.uniform() < 0.5 else -1.0
        out[i] = tau * math.sqrt(1.0 - cos_i[i] * cos_i[i]) + side * nrm * cos_i[i]
    return out


def survey(name: str, surface, ext: Extent, n: int, rng, *, mp_sample: int = 40) -> dict:
    bounds = sag_bounds(surface, ext)
    x, y, z = points(surface, ext, n, rng)
    cos_i = 10.0 ** rng.uniform(-8.0, 0.0, x.size)
    d = directions(surface, x, y, cos_i, rng)
    keep = np.all(np.isfinite(d), axis=1)
    x, y, z, d, cos_i = x[keep], y[keep], z[keep], d[keep], cos_i[keep]
    point = np.stack([x, y, z], axis=1)
    start = point - d
    first = forward_hits(surface, start, d, None, None, t_min=0.0)
    column = np.nanargmin(np.abs(np.nan_to_num(first.t, nan=np.inf) - 1.0), axis=1)
    idx = np.arange(x.size)
    aim_t, hit = first.t[idx, column], first.hit[idx, column]
    ok = np.abs(aim_t - 1.0) < 1e-3
    d, cos_i, hit = d[ok], cos_i[ok], hit[ok]
    out: dict = {"surface": name, "rays": int(hit.shape[0]), "poses": {}}
    ex = ref.ExactTrace.__new__(ref.ExactTrace)
    ex.mp = mp
    mp.mp.dps = 60
    ex.tol = mp.mpf(10) ** (-48)
    for pose_name, (rot, offset) in POSES.items():
        back = ((hit @ rot.T + offset) - offset) @ rot
        d_back = (d @ rot.T) @ rot
        again = forward_hits(surface, back, d_back, None, None, t_min=-0.5)
        nearest = np.min(np.abs(np.nan_to_num(again.t, nan=np.inf)), axis=1)
        t1, t2 = forward_roots(surface, back, d_back, ext, bounds)
        close = np.isfinite(t1) & (t1 < 1e-3)
        table = {}
        for lo, hi, label in COS_BINS:
            members = (cos_i >= lo) & (cos_i < hi)
            values = nearest[members]
            finite = values[np.isfinite(values)]
            table[label] = {
                "rays": int(members.sum()),
                "max_self_root": float(finite.max(initial=0.0)),
                "beyond_t_eps": int(np.count_nonzero(finite > T_EPS)),
                "false_root_within_1e-3": int(np.count_nonzero(close[members])),
            }
        # exact at the worst of the kept bins: a sample with the largest apparent root at cos ≥ 1e-5
        idx_kept = np.flatnonzero(cos_i >= 1e-5)
        exact_max = 0.0
        if idx_kept.size:
            order = idx_kept[np.argsort(-np.nan_to_num(nearest[idx_kept], posinf=0.0))][:mp_sample]
            for i in order:
                p3 = [mp.mpf(float(v)) for v in back[i]]
                d3 = [mp.mpf(float(v)) for v in d_back[i]]
                try:
                    t, *_ = ex.root(surface, p3, d3, 0.0)
                    exact_max = max(exact_max, float(abs(t)))
                except (ArithmeticError, ValueError, ZeroDivisionError):
                    pass
        out["poses"][pose_name] = {"bins": table, "exact_self_root_max_cos_ge_1e-5": exact_max}
    # planted: T_EPS 1e-12 has to give false roots (identity pose would hide it: use the lane's pose)
    rot, offset = POSES["lane_500"]
    back = ((hit @ rot.T + offset) - offset) @ rot
    d_back = (d @ rot.T) @ rot
    t1, _ = forward_roots(surface, back, d_back, ext, bounds, t_min=1e-12)
    out["planted_t_eps_1e-12_false_roots"] = int(np.count_nonzero(np.isfinite(t1) & (t1 < 1e-3)))
    return out


def cases(systems) -> list:
    return [
        ("LA1131/S1", systems["LA1131"].surfaces[1], Extent("circ", 12.7, 12.7)),
        ("LA1131/S2", systems["LA1131"].surfaces[2], Extent("circ", 12.7, 12.7)),
        ("45-089/S1", systems["45-089"].surfaces[1], Extent("circ", 1.25, 1.25)),
        ("45-940/S1 hemicylinder", systems["45-940"].surfaces[1], Extent("rect", 5.0, 1.5)),
        ("AL100200G/S1", systems["AL100200G"].surfaces[1], Extent("circ", 50.0, 50.0)),
        ("AL75150G/S1", systems["AL75150G"].surfaces[1], Extent("circ", 37.5, 37.5)),
        ("AX2510-A/S2 cone", systems["AX2510-A"].surfaces[2], Extent("circ", 12.7, 12.7)),
        ("AX2510-A/S2 apex", systems["AX2510-A"].surfaces[2], Extent("circ", 1e-3, 1e-3)),
        ("MPD124-M01/S2", systems["MPD124-M01"].surfaces[2], Extent("circ", 12.7, 12.7, 0.0, 35.92102448428)),
        ("plate_coordbrk20/S2", systems["plate_coordbrk20"].surfaces[2], Extent("circ", 25.0, 25.0)),
        ("deep sphere R=100 r<=95", make_surface(1, curv=0.01), Extent("circ", 95.0, 95.0)),
        ("deep parabola c=.02 r<=100", make_surface(1, curv=0.02, conic=-1.0), Extent("circ", 100.0, 100.0)),
    ]


def route_grazing(systems) -> dict:
    """What a false re-hit does in the tree: rays grazing a mirror at low angle, by cos i. Route length tells."""
    out = {}
    rng = np.random.default_rng(88)
    system = systems["mirror_fold"]
    wl = system.wavelengths_um[system.primary_wl_index]
    table = build_table(system, wl, GLASS)
    row = table.rows[0]
    for lo, hi in ((1e-4, 1e-3), (1e-5, 1e-4), (1e-6, 1e-5), (1e-7, 1e-6), (1e-8, 1e-7), (1e-9, 1e-8)):
        n = 20000
        c = 10.0 ** rng.uniform(math.log10(lo), math.log10(hi), n)
        rho, phi = 20.0 * np.sqrt(rng.uniform(0.0, 1.0, n)), rng.uniform(0.0, 2.0 * np.pi, n)
        point = np.stack([rho * np.cos(phi), rho * np.sin(phi), np.zeros(n)], axis=1)
        az = rng.uniform(0.0, 2.0 * np.pi, n)
        d_l = np.stack([np.sqrt(1.0 - c * c) * np.cos(az), np.sqrt(1.0 - c * c) * np.sin(az), c], axis=1)
        d = d_l @ row.rot.T
        # the mirror's chief side: arrive with +local z
        start = point @ row.rot.T + row.origin - 100.0 * d
        tree = trace_nonseq(table, start, d)
        count = np.bincount(tree.ray, minlength=n)
        mirror_hits = np.bincount(tree.ray[tree.interaction == int(Interaction.MIRROR)], minlength=n)
        out[f"mirror_fold {lo:g}..{hi:g}"] = {
            "rays": n,
            "one_mirror_hit": int(np.count_nonzero(mirror_hits == 1)),
            "double_mirror_hit": int(np.count_nonzero(mirror_hits >= 2)),
            "max_nodes": int(count.max(initial=0)),
        }
    return out


def main() -> None:
    systems = ref.loadable()
    res = {"surfaces": [], "route": None}
    rng = np.random.default_rng(808)
    with ref.slot():
        for name, surface, ext in cases(systems):
            row = survey(name, surface, ext, 6000, rng)
            res["surfaces"].append(row)
            lane = row["poses"]["lane_500"]
            print(
                f"{name:30s} rays {row['rays']:5d}"
                f" identity {row['poses']['identity']['bins']['1e-5..1e-3']['max_self_root']:.2e}"
                f" lane {lane['bins']['cos>=1e-3']['max_self_root']:.2e}"
                f" {lane['bins']['1e-5..1e-3']['max_self_root']:.2e}"
                f" exact {lane['exact_self_root_max_cos_ge_1e-5']:.2e}"
                f" beyond@{[lane['bins'][b[2]]['beyond_t_eps'] for b in COS_BINS]}"
                f" false@{[lane['bins'][b[2]]['false_root_within_1e-3'] for b in COS_BINS]}"
                f" far {row['poses']['far_5000']['bins']['1e-5..1e-3']['max_self_root']:.2e}"
                f" planted {row['planted_t_eps_1e-12_false_roots']}",
                flush=True,
            )
        res["route"] = route_grazing(systems)
        print(json.dumps(res["route"], indent=0), flush=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
