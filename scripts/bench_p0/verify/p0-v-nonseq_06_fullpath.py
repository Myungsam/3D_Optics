"""E6 verifier p0-v-nonseq, check 06: an own non-sequential path from the plan's words, on rays the E6 filter removes.

E6 only compares the sequential route, so rim, mismatch, TIR, range skips and the nearest-surface rule run on no ray in
its comparison. Here each ray is followed one by one with ``ref.brute_roots`` (no seed, no Newton), the plan's table
rules (lines 158-166) written out, own Snell. No ``proto`` in the reference: only ``trace`` for the chief-ray signs. The
tree from ``trace_nonseq`` is then compared node by node, on every ray: same route, same terminal, position within
1e-6 mm.

Ray sets: ``front`` (``ref.own_rays``), ``around`` (from anywhere on a sphere around the part, aimed into it), ``rim``
(aimed at 0.98 to 1.02 of a surface's range), ``tangent`` (chord log-uniform), ``sideways`` (along a surface from beyond
its range). A planted defect (the tree run with a range 1 % smaller on one surface) has to raise the count, so an empty
count means the comparison looked. ``--synthetic`` runs lenses outside the copies.

Run: uv run python scripts/bench_p0/verify/p0-v-nonseq_06_fullpath.py [--n 300] [--file NAME]
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("nonseq_ref", Path(__file__).with_name("p0-v-nonseq_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["nonseq_ref"] = ref
_spec.loader.exec_module(ref)

import proto.nonseq as nonseq  # noqa: E402
from proto.nonseq import Interaction, build_table, trace_nonseq  # noqa: E402
from proto.roots import T_EPS  # noqa: E402

from optray.contracts.optics_types import RayBundle  # noqa: E402
from optray.contracts.zmx_types import build_system, make_surface  # noqa: E402
from optray.geometry.frames import surface_frames  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.trace import tracer as T  # noqa: E402

GLASS = default_glass_provider()
OUT = Path(tempfile.gettempdir()) / "p0-v-nonseq_06_fullpath.out.json"
MATCH_MM = 1e-6
NOISE_COS = 1e-6
NOISE_K = 1e-8
"""A ray that meets a surface below this cos i, or this close to the critical angle, is rounding-limited in any f64
tracer
(T_EPS false re-hits, TIR or refraction decided by the last bit). Differences there are counted apart, not dropped."""


@dataclass
class OwnRow:
    order: int
    surface: object
    rot: np.ndarray
    origin: np.ndarray
    ext: tuple
    radius: float
    n_before: float
    n_after: float
    sign: float
    section: int
    hole: tuple | None
    zspan: tuple[float, float] = (-math.inf, math.inf)


def own_table(system, wl) -> list[OwnRow]:
    media = GLASS.indices(system, wl)
    frames = surface_frames(system)
    last = system.surfaces[-1].index
    no_stops = dataclasses.replace(
        system, surfaces=tuple(dataclasses.replace(s, apertures=()) for s in system.surfaces)
    )
    chief = T.trace(no_stops, RayBundle(np.array([[0.0, 0.0, -1.0]]), np.array([[0.0, 0.0, 1.0]]), wl), GLASS)
    rows: list[OwnRow] = []
    section, count = -1, 0
    pending = []
    for s in system.surfaces[1:]:
        if s.kind == "COORDBRK":
            continue
        before, after = media[s.index - 1], media[s.index]
        is_probe = s.index == last or (not s.apertures and not s.is_mirror and before == 1.0 and after == 1.0)
        if (before != 1.0 or after != 1.0) and section < 0 and not is_probe:
            section, count = count, count + 1
        sec = section
        if after == 1.0:
            section = -1
        if is_probe:
            continue
        m = np.array(frames[s.index].matrix)
        rot, origin = m[:3, :3], m[:3, 3]
        # arrival sign of the chief ray at this surface
        hit = (chief.pos[s.index, 0] - origin) @ rot
        gx, gy = ref.own_grad(s, float(hit[0]), float(hit[1]))
        d_l = chief.dir[s.index - 1, 0] @ rot
        sign = 1.0 if d_l[2] - gx * d_l[0] - gy * d_l[1] >= 0.0 else -1.0
        stop_like = before == 1.0 and after == 1.0 and not s.is_mirror
        pending.append((s, rot, origin, before, after, sign, sec, stop_like))
    disc = 0.0
    for s, _, _, _, _, _, _, stop_like in pending:
        if not stop_like:
            e = ref.own_extent(system, s.index)
            if e is None:
                raise ValueError(f"surface {s.index} has no range")
            disc = max(disc, (math.hypot(e[1], e[2]) if e[0] == "rect" else e[1]) + math.hypot(e[3], e[4]))
    for order, (s, rot, origin, before, after, sign, sec, stop_like) in enumerate(pending):
        e = ref.own_extent(system, s.index)
        if stop_like:
            hole = e
            radius = max(disc, 0.0 if e is None else e[1] + math.hypot(e[3], e[4]))
            e = ("circ", radius, radius, 0.0, 0.0)
        else:
            hole = None
        r = math.hypot(e[1], e[2]) if e[0] == "rect" else e[1]
        zspan = ref.sag_span(s, e[0], e[1], e[2], e[3], e[4])
        rows.append(OwnRow(order, s, rot, origin, e, r, before, after, sign, sec, hole, zspan))
    return rows


def nearest(rows: list[OwnRow], p, d, last: int, travel: int):
    best = None
    for row in rows:
        pl = (p - row.origin) @ row.rot
        dl = d @ row.rot
        cx, cy = row.ext[3], row.ext[4]
        w = ref.chord_window(pl - np.array([cx, cy, 0.0]), dl, row.radius * (1.0 + 1e-12))
        if w is None:
            continue
        tmin = T_EPS
        if last < 0 or last + travel == row.order:
            tmin = -T_EPS
        lo, hi = ref.clip_to_slab(pl, dl, max(w[0], tmin), w[1], row.zspan[0], row.zspan[1])
        if not (hi > lo) or not math.isfinite(lo) or not math.isfinite(hi):
            continue
        near = np.logspace(-9.0, math.log10(max(hi - lo, 1e-6)), 40)
        roots = ref.brute_roots(row.surface, pl, dl, lo, hi, n=601, extra=np.concatenate([lo + near, hi - near]))
        for t in roots:
            x, y = pl[0] + t * dl[0], pl[1] + t * dl[1]
            if t > tmin and bool(ref.inside_extent(row.ext, np.asarray(x), np.asarray(y))):
                if best is None or t < best[0] - T_EPS:
                    best = (t, row, np.array([x, y, pl[2] + t * dl[2]]), dl)
                break
    return best


def own_path(rows: list[OwnRow], p0, d0, max_depth: int = 32) -> tuple[list, str, tuple[float, float]]:
    """Nodes [(row order, kind, position)], the terminal (exited, rim, mismatch, blocked, depth) and the worst
    conditioning
    met on the way: (smallest cos i, smallest |1 − μ²(1 − cos²)|, which is 0 at the critical angle)."""
    p, d = np.array(p0, dtype=np.float64), np.array(d0, dtype=np.float64)
    n, section, last, travel = 1.0, -1, -1, 1
    nodes = []
    cos_min, k_min = 1.0, 1.0
    for _ in range(max_depth):
        hit = nearest(rows, p, d, last, travel)
        if hit is None:
            return nodes, "rim" if section >= 0 else "exited", (cos_min, k_min)
        t, row, local, dl = hit
        if section >= 0 and row.section != section:
            return nodes, "rim", (cos_min, k_min)
        gx, gy = ref.own_grad(row.surface, float(local[0]), float(local[1]))
        if not (math.isfinite(gx) and math.isfinite(gy)):
            return nodes, "grazed", (cos_min, k_min)
        nv = np.array([-gx, -gy, 1.0])
        nv /= np.linalg.norm(nv)
        cross = float(np.dot(dl, nv))
        cos_min = min(cos_min, abs(cross))
        seq = cross * row.sign > 0.0
        n1, n2 = (row.n_before, row.n_after) if seq else (row.n_after, row.n_before)
        position = local @ row.rot.T + row.origin
        if n != n1:
            nodes.append((row.order, "MISMATCH", position))
            return nodes, "mismatch", (cos_min, k_min)
        if row.hole is not None and not bool(ref.inside_extent(row.hole, np.asarray(local[0]), np.asarray(local[1]))):
            nodes.append((row.order, "BLOCKED", position))
            return nodes, "blocked", (cos_min, k_min)
        step = 1 if seq else -1
        if row.surface.is_mirror:
            dn = dl - 2.0 * cross * nv
            kind, next_n, next_step = "MIRROR", n1, step
        elif n1 == n2:
            dn, kind, next_n, next_step = dl, "THROUGH", n2, step
        else:
            c = abs(cross)
            orient = nv if cross >= 0.0 else -nv
            mu = n1 / n2
            k = 1.0 - mu * mu * (1.0 - c * c)
            k_min = min(k_min, abs(k))
            if k < 0.0:
                dn, kind, next_n, next_step = dl - 2.0 * cross * nv, "TIR", n1, -step
            else:
                dn, kind, next_n, next_step = mu * dl + (math.sqrt(k) - mu * c) * orient, "REFRACT", n2, step
        dn = dn / np.linalg.norm(dn)
        nodes.append((row.order, kind, position))
        p, d = position, dn @ row.rot.T
        n, last, travel = next_n, row.order, next_step
        section = row.section if next_n != 1.0 else -1
    return nodes, "depth", (cos_min, k_min)


def tree_paths(tree, n_rays: int) -> list[tuple[list, str]]:
    per_ray: list[list] = [[] for _ in range(n_rays)]
    for i in np.argsort(tree.depth, kind="stable"):
        per_ray[int(tree.ray[i])].append(i)
    out = []
    for ray in range(n_rays):
        nodes = []
        terminal = "exited"
        for i in per_ray[ray]:
            kind = Interaction(int(tree.interaction[i])).name
            if kind == "RIM":
                terminal = "rim"
                continue
            nodes.append((int(tree.surface[i]), kind, tree.pos[i]))
            if kind == "MISMATCH":
                terminal = "mismatch"
            elif kind == "BLOCKED":
                terminal = "blocked"
            elif kind == "GRAZED":
                terminal = "grazed"
        if tree.depth_cut[ray]:
            terminal = "depth"
        out.append((nodes, terminal))
    return out


def rays_around(system, rows, n, rng) -> tuple[np.ndarray, np.ndarray]:
    """From a sphere around the part, aimed at a random point of it: every side of it."""
    centers = np.array([r.origin for r in rows])
    center = centers.mean(axis=0)
    radius = max(r.radius for r in rows) + float(np.max(np.linalg.norm(centers - center, axis=1))) + 5.0
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    start = center + 3.0 * radius * u
    aim = center + rng.normal(size=(n, 3)) * 0.5 * radius
    d = aim - start
    return start, d / np.linalg.norm(d, axis=1, keepdims=True)


def rays_rim(system, rows, n, rng) -> tuple[np.ndarray, np.ndarray]:
    """Aimed at 0.98..1.02 of a surface's range from in front, field to 60°."""
    pos, dirs = [], []
    for _ in range(n):
        row = rows[int(rng.integers(len(rows)))]
        phi = rng.uniform(0.0, 2.0 * math.pi)
        f = rng.uniform(0.98, 1.02)
        if row.ext[0] == "rect":
            x, y = row.ext[3] + f * row.ext[1] * math.cos(phi), row.ext[4] + f * row.ext[2] * math.sin(phi)
        else:
            x, y = row.ext[3] + f * row.ext[1] * math.cos(phi), row.ext[4] + f * row.ext[2] * math.sin(phi)
        z = float(ref.own_sag(row.surface, np.asarray(x), np.asarray(y)))
        if not math.isfinite(z):
            z = 0.0
        target = np.array([x, y, z]) @ row.rot.T + row.origin
        th, az = math.radians(rng.uniform(0.0, 60.0)), rng.uniform(0.0, 2.0 * math.pi)
        d = np.array([math.sin(th) * math.cos(az), math.sin(th) * math.sin(az), math.cos(th)])
        pos.append(target - (5.0 + 3.0 * row.radius) * d)
        dirs.append(d)
    return np.array(pos), np.array(dirs)


def compare(rows, table, pos, dirs, tree) -> dict:
    theirs = tree_paths(tree, pos.shape[0])
    counts = {
        "rays": int(pos.shape[0]),
        "route_diff": 0,
        "terminal_diff": 0,
        "pos_diff": 0,
        "route_diff_well_conditioned": 0,
        "pos_diff_well_conditioned": 0,
        "worst_pos": 0.0,
    }
    terminals: dict[str, int] = {}
    kinds: dict[str, int] = {}
    examples = []
    for i in range(pos.shape[0]):
        mine, term, (cos_min, k_min) = own_path(rows, pos[i], dirs[i])
        noisy = cos_min < NOISE_COS or k_min < NOISE_K
        terminals[term] = terminals.get(term, 0) + 1
        for _, kind, _ in mine:
            kinds[kind] = kinds.get(kind, 0) + 1
        nodes, their_term = theirs[i]
        route_mine = [(a, b) for a, b, _ in mine]
        route_theirs = [(a, b) for a, b, _ in nodes]
        if route_mine != route_theirs or term != their_term:
            counts["route_diff"] += int(route_mine != route_theirs)
            counts["terminal_diff"] += int(term != their_term)
            counts["route_diff_well_conditioned"] += int(not noisy)
            if len(examples) < 10:
                examples.append(
                    {
                        "ray": i,
                        "pos": pos[i].tolist(),
                        "dir": dirs[i].tolist(),
                        "own": route_mine,
                        "own_terminal": term,
                        "tree": route_theirs,
                        "tree_terminal": their_term,
                        "cos_min": cos_min,
                        "k_min": k_min,
                    }
                )
            continue
        for (_, _, a), (_, _, b) in zip(mine, nodes, strict=True):
            e = float(np.linalg.norm(a - b))
            counts["worst_pos"] = max(counts["worst_pos"], e)
            if e > MATCH_MM:
                counts["pos_diff"] += 1
                counts["pos_diff_well_conditioned"] += int(not noisy)
                if len(examples) < 10:
                    examples.append(
                        {"ray": i, "pos": pos[i].tolist(), "dir": dirs[i].tolist(), "err": e, "route": route_mine}
                    )
                break
    counts["terminals"] = terminals
    counts["interactions"] = kinds
    counts["examples"] = examples
    return counts


def rays_tangent_global(rows, n, rng) -> tuple[np.ndarray, np.ndarray]:
    """Near-tangent rays on a random surface of the table (``ref.near_tangent``, chord log-uniform), in global frame."""
    pos, dirs = [], []
    for _ in range(4 * n):
        if len(pos) >= n:
            break
        row = rows[int(rng.integers(len(rows)))]
        rho, phi = row.radius * 0.97 * math.sqrt(rng.uniform()), rng.uniform(0.0, 2.0 * math.pi)
        x, y = row.ext[3] + rho * math.cos(phi), row.ext[4] + rho * math.sin(phi)
        if not bool(ref.inside_extent(row.ext, np.asarray(x), np.asarray(y))):
            continue
        ray = ref.near_tangent(
            row.surface,
            x,
            y,
            rng.uniform(0.0, 2.0 * math.pi),
            10.0 ** rng.uniform(-5.0, math.log10(row.radius)),
            rng.uniform(0.2, 3.0) * row.radius,
        )
        if ray is None:
            continue
        pos.append(ray.p @ row.rot.T + row.origin)
        dirs.append(ray.d @ row.rot.T)
    return np.array(pos), np.array(dirs)


def rays_sideways(rows, n, rng) -> tuple[np.ndarray, np.ndarray]:
    """Nearly along a surface from beyond its range, at a height inside its sag span: stray light across a lens face."""
    pos, dirs = [], []
    for _ in range(n):
        row = rows[int(rng.integers(len(rows)))]
        az, off = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(-0.9, 0.9) * row.radius
        d = np.array([math.cos(az), math.sin(az), rng.normal(0.0, 0.03)])
        d /= np.linalg.norm(d)
        lo, hi = row.zspan
        start = np.array(
            [
                row.ext[3] - 1.5 * row.radius * d[0] - off * d[1],
                row.ext[4] - 1.5 * row.radius * d[1] + off * d[0],
                rng.uniform(lo, hi),
            ]
        )
        pos.append(start @ row.rot.T + row.origin)
        dirs.append(d @ row.rot.T)
    return np.array(pos), np.array(dirs)


def synthetic_lenses() -> dict:
    """Lenses with an asphere the copies lack. The first surface is non-exact, the back is flat or a sphere."""

    def lens(front, back_curv: float = 0.0, thickness: float = 4.0, r: float = 6.0):
        return build_system(
            [
                make_surface(0, thickness=math.inf),
                front,
                make_surface(2, curv=back_curv, thickness=30.0, semi_diameter=r, semi_diameter_auto=False),
                make_surface(3),
            ],
            gcat=("SCHOTT",),
        )

    common_fields = {"thickness": 4.0, "glass_name": "N-BK7", "semi_diameter": 6.0, "semi_diameter_auto": False}
    sphere_fields = {"glass_name": "N-BK7", "semi_diameter": 10.0, "semi_diameter_auto": False}
    return {
        # exact quadrics where the filter keeps rays that re-enter: is the tree right about them?
        "biconcave": lens(make_surface(1, curv=-0.05, thickness=3.0, **sphere_fields), back_curv=0.05, r=10.0),
        "strong meniscus": lens(make_surface(1, curv=0.08, thickness=2.0, **sphere_fields), back_curv=0.08, r=10.0),
        "gull wing lens": lens(make_surface(1, "EVENASPH", curv=0.1, parm=((2, -1.5e-3),), **common_fields)),
        "mild gull wing lens": lens(make_surface(1, "EVENASPH", curv=0.05, parm=((2, -3e-4),), **common_fields)),
        "ripple lens": lens(
            make_surface(1, "EVENASPH", parm=((1, 0.1), (2, -0.02), (3, 1.5e-3), (4, -4e-5)), **common_fields)
        ),
        "strong ripple lens": lens(
            make_surface(
                1, "EVENASPH", curv=0.05, parm=((2, -0.01), (3, 1.5e-3), (4, -8e-5), (6, 1e-8)), **common_fields
            )
        ),
        "plain asphere lens c=.05 r^4": lens(
            make_surface(1, "EVENASPH", curv=0.05, parm=((2, 1e-5),), **common_fields)
        ),
        "axicon on a sphere": lens(make_surface(1, "ODDASPHE", curv=0.02, parm=((1, -0.2),), **common_fields)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--file", default=None)
    ap.add_argument("--synthetic", action="store_true", help="asphere lenses outside the copies instead of the copies")
    ap.add_argument("--fixed", action="store_true", help="run the tree on the rule proposed in check 14")
    args = ap.parse_args()
    if args.fixed:
        spec = importlib.util.spec_from_file_location(
            "nonseq_fix", Path(__file__).with_name("p0-v-nonseq_14_rootfix.py")
        )
        rootfix = importlib.util.module_from_spec(spec)
        sys.modules["nonseq_fix"] = rootfix
        spec.loader.exec_module(rootfix)
        nonseq.forward_hits = rootfix.forward_hits_fixed
    systems = synthetic_lenses() if args.synthetic else ref.loadable()
    if args.file:
        names = [args.file]
    elif args.synthetic:
        names = list(systems)
    else:
        names = [n for n in systems if not n.startswith("enc_utf") and n != "enc_ascii_lf"]
    out = {}
    with ref.slot():
        for name in names:
            system = systems[name]
            wl = 0.5876 if args.synthetic else system.wavelengths_um[system.primary_wl_index]
            table = build_table(system, wl, GLASS)
            rows = own_table(system, wl)
            assert [r.surface.index for r in rows] == [r.surface.index for r in table.rows], name
            assert all(a.section == b.section for a, b in zip(rows, table.rows, strict=True)), name
            assert all(a.sign == b.chief_sign for a, b in zip(rows, table.rows, strict=True)), name
            rng = np.random.default_rng(606)
            front = ref.own_rays(system, args.n // 3, 607)[:2]
            around = rays_around(system, rows, args.n, rng)
            rim = rays_rim(system, rows, args.n, rng)
            tangent = rays_tangent_global(rows, args.n, rng)
            entry = {}
            sideways = rays_sideways(rows, args.n, rng)
            ray_sets = {"front": front, "around": around, "rim": rim, "tangent": tangent, "sideways": sideways}
            for label, (pos, dirs) in ray_sets.items():
                entry[label] = compare(rows, table, pos, dirs, trace_nonseq(table, pos, dirs))
                c = entry[label]
                print(
                    f"{name:20s} {label:7s} rays {c['rays']:5d} route {c['route_diff']:4d}"
                    f" (clean {c['route_diff_well_conditioned']}) term {c['terminal_diff']:4d}"
                    f" pos {c['pos_diff']:4d} (clean {c['pos_diff_well_conditioned']}) worst {c['worst_pos']:.1e}"
                    f" {c['terminals']} {c['interactions']}",
                    flush=True,
                )
            # planted: the tree with the first glass surface's range 1 % smaller must disagree on the rim rays
            planted_rows = list(table.rows)
            planted_rows[0] = dataclasses.replace(
                planted_rows[0],
                extent=dataclasses.replace(
                    planted_rows[0].extent, a=0.99 * planted_rows[0].extent.a, b=0.99 * planted_rows[0].extent.b
                ),
            )
            planted_table = dataclasses.replace(table, rows=tuple(planted_rows))
            pos, dirs = rim
            planted = compare(rows, planted_table, pos, dirs, trace_nonseq(planted_table, pos, dirs))
            entry["planted_range_99pct"] = {k: planted[k] for k in ("rays", "route_diff", "terminal_diff", "pos_diff")}
            print(f"{name:20s} planted {entry['planted_range_99pct']}", flush=True)
            out[name] = entry
            OUT.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
