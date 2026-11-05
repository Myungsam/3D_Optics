"""E6 verifier p0-v-nonseq, check 05: the ray filter and the zero counters (plan line 410, line 162-163).

(a) own ray sets (``ref.own_rays``, wider than the lane's launch: any field up to 90° from a start in front) on all 21
    files, own filter from ``trace`` alone: position, direction, OPL on every row, rim, mismatch, order. Table
    ranges are compared with the own reading of plan line 158.
(b) what the filter removes: per exclusion reason, what the non-sequential tracer does with those rays. A reason where
    the tracers would agree is not needed; a reason hiding a tracer's wrong answer has to be named.
(c) planted defects with a predicted count, not "> 0": range shrink, a medium off by 1e-12 on one surface, a root
    dropped on a known subset of rays, a wrong arrival side on a known subset.
(d) rays that pass the plan's three words but are not sequential physically: biconcave side entry with t > 0.
(e) synthetic systems outside the copies: two lenses with an air gap, lens-mirror-lens, meniscus, biconcave, cemented
    triplet.
(f) grazing launches onto ``cyl45`` (COORDBRK ahead of a real surface): the real-surface comparison at low elevation.

Run: uv run python scripts/bench_p0/verify/p0-v-nonseq_05_filter.py [--part a|b|c|d|e|f|all] [--n 20000]
"""

from __future__ import annotations

import argparse
import dataclasses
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

import proto.nonseq as nonseq  # noqa: E402
from proto.nonseq import Interaction, build_table, chains, probe_crossing, trace_nonseq  # noqa: E402
from proto.roots import Extent  # noqa: E402

from optray.contracts.optics_types import RayBundle, RayFailure  # noqa: E402
from optray.contracts.zmx_types import Decenter, build_system, make_surface  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.trace import tracer as T  # noqa: E402

GLASS = default_glass_provider()
OUT = Path(tempfile.gettempdir()) / "p0-v-nonseq_05_filter.out.json"
CAP = 1000.0


def order_ok_mask(tree, n: int, n_rows: int) -> tuple[np.ndarray, object]:
    chain = chains(tree, n) if tree.ray.size else None
    ok = np.ones(n, dtype=bool)
    depth = 0 if chain is None else chain.surface.shape[0]
    if depth < n_rows:
        ok[:] = False
    for level in range(depth):
        ok &= chain.surface[level] == (level if level < n_rows else -2)
    return ok & (tree.exited == 1), chain


def compare_rows(system, table, seq, chain, live, pos, dirs) -> dict:
    """Worst errors over ``live`` rays on real rows and on probes (uncapped, and with the cap as the lane reads it)."""
    out = {
        "real_pos": 0.0,
        "real_dir": 0.0,
        "real_opl": 0.0,
        "probe_pos": 0.0,
        "probe_opl": 0.0,
        "probe_pos_capped": 0.0,
    }
    out["worst_real_ray"] = -1
    if live.size == 0:
        return out
    level = 0
    prev_pos, prev_dir, prev_opl = pos[live], dirs[live], np.zeros(live.size)
    seq_start, seq_along = pos[live], dirs[live]
    for k, kind, position in table.sequence:
        if kind == "row":
            here_p, here_d, here_o = chain.pos[level, live], chain.dir[level, live], chain.opl[level, live]
            err = np.linalg.norm(here_p - seq.pos[k, live], axis=1)
            if err.max() > out["real_pos"]:
                out["real_pos"] = float(err.max())
                out["worst_real_ray"] = int(live[np.argmax(err)])
            out["real_dir"] = max(out["real_dir"], float(np.linalg.norm(here_d - seq.dir[k, live], axis=1).max()))
            out["real_opl"] = max(out["real_opl"], float(np.abs(here_o - seq.opl[k, live]).max()))
            prev_pos, prev_dir, prev_opl = here_p, here_d, here_o
            seq_start, seq_along = seq.pos[k, live], seq.dir[k, live]
            level += 1
        else:
            probe = table.probes[position]
            hp, ho, _ = probe_crossing(probe, prev_pos, prev_dir, prev_opl, probe.n_before)
            err = np.nan_to_num(np.linalg.norm(hp - seq.pos[k, live], axis=1), nan=np.inf)
            crossing = np.abs(np.sum((seq.pos[k, live] - seq_start) * seq_along, axis=1))
            out["probe_pos"] = max(out["probe_pos"], float(err.max()))
            out["probe_opl"] = max(
                out["probe_opl"], float(np.nan_to_num(np.abs(ho - seq.opl[k, live]), nan=np.inf).max())
            )
            near = crossing <= CAP
            if near.any():
                out["probe_pos_capped"] = max(out["probe_pos_capped"], float(err[near].max()))
    return out


def part_a(n: int) -> dict:
    """Own rays, own filter, all files. Also own extents vs the table's."""
    systems = ref.loadable()
    rows = {}
    for name, system in systems.items():
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        ext_diff = []
        for row in table.rows:
            mine = ref.own_extent(system, row.surface.index)
            theirs = row.extent
            if row.extent_rule == "part_disc":
                continue
            same = mine is not None and mine[0] == theirs.kind and mine[1] == theirs.a and mine[2] == theirs.b
            same = same and mine[3] == theirs.cx and mine[4] == theirs.cy
            if not same:
                ext_diff.append({"surface": row.surface.index, "mine": mine, "theirs": dataclasses.asdict(theirs)})
        pos, dirs, fam = ref.own_rays(system, n, 101)
        run = ref.seq_run(system, wl, pos, dirs)
        eligible = run.equivalent
        tree = trace_nonseq(table, pos, dirs)
        ok, chain = order_ok_mask(tree, pos.shape[0], len(table.rows))
        live = np.flatnonzero(eligible & ok)
        seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
        cmp = compare_rows(system, table, seq, chain, live, pos, dirs)
        rows[name] = {
            "rays": int(pos.shape[0]),
            "eligible": int(eligible.sum()),
            "order_diverged": int((eligible & ~ok).sum()),
            "rim": int(tree.rim_absorbed[eligible].sum()),
            "mismatch": int(tree.medium_mismatch[eligible].sum()),
            "ext_diff": ext_diff,
            **cmp,
        }
        r = rows[name]
        print(
            f"{name:20s} elig {r['eligible']:6d} order {r['order_diverged']:5d} rim {r['rim']:5d} mm {r['mismatch']:5d}"
            f" real pos {r['real_pos']:.2e} dir {r['real_dir']:.2e} opl {r['real_opl']:.2e}"
            f" probe {r['probe_pos']:.2e} capped {r['probe_pos_capped']:.2e} extdiff {len(ext_diff)}",
            flush=True,
        )
    return rows


def part_b(n: int) -> dict:
    """Excluded rays by reason, and what the tree does with them."""
    systems = ref.loadable()
    rows = {}
    for name, system in systems.items():
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        pos, dirs, _ = ref.own_rays(system, n, 202)
        run = ref.seq_run(system, wl, pos, dirs)
        seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
        tree = trace_nonseq(table, pos, dirs)
        ok, chain = order_ok_mask(tree, pos.shape[0], len(table.rows))
        reasons = {
            "missed": seq.fail_reason == RayFailure.MISSED,
            "tir": seq.fail_reason == RayFailure.TIR,
            "vignetted": seq.fail_reason == RayFailure.VIGNETTED,
            "no_convergence": seq.fail_reason == RayFailure.NO_CONVERGENCE,
            "virtual": run.valid & ~run.forward,
            "out_of_range": run.valid & run.forward & ~run.in_range,
        }
        entry = {}
        for reason, mask in reasons.items():
            count = int(mask.sum())
            if not count:
                continue
            agree = mask & ok
            live = np.flatnonzero(agree)
            cmp = (
                compare_rows(system, table, seq, chain, live, pos, dirs)
                if reason in ("virtual", "out_of_range")
                else {}
            )
            entry[reason] = {
                "rays": count,
                "same_route_as_all_rows": int(agree.sum()),
                "rim": int(tree.rim_absorbed[mask].sum()),
                "mismatch": int(tree.medium_mismatch[mask].sum()),
                "exited": int(tree.exited[mask].sum()),
                "no_interaction": int(np.count_nonzero(~np.isin(np.flatnonzero(mask), tree.ray))),
                "real_pos_when_same_route": cmp.get("real_pos"),
            }
        rows[name] = entry
        print(name, json.dumps(entry), flush=True)
    return rows


def part_c() -> list[dict]:
    """Planted defects with a predicted count. Each runs the real ``trace_nonseq``."""
    out = []
    systems = ref.loadable()

    def setup(name: str):
        system = systems[name]
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        pos, dirs, _ = ref.own_rays(system, 20000, 303)
        run = ref.seq_run(system, wl, pos, dirs)
        keep = np.flatnonzero(run.equivalent)
        return system, wl, table, pos[keep], dirs[keep], run

    # 1. rim: 45-089 S3 range shrunk by 5 %. Predicted: every ray whose S3 hit in trace lies outside the smaller range.
    system, wl, table, pos, dirs, _ = setup("45-089")
    seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
    clean = trace_nonseq(table, pos, dirs)
    row = table.rows[2]
    local = (seq.pos[3] - row.origin) @ row.rot
    predicted = np.hypot(local[:, 0], local[:, 1]) > 0.95 * row.extent.a
    rows = list(table.rows)
    rows[2] = dataclasses.replace(row, extent=Extent("circ", 0.95 * row.extent.a, 0.95 * row.extent.a))
    tree = trace_nonseq(dataclasses.replace(table, rows=tuple(rows)), pos, dirs)
    out.append(
        {
            "name": "rim: 45-089 S3 range 5 % smaller",
            "rays": int(pos.shape[0]),
            "clean_rim": int(clean.rim_absorbed.sum()),
            "predicted": int(predicted.sum()),
            "observed": int(tree.rim_absorbed.sum()),
            "same_set": bool(np.array_equal(tree.rim_absorbed > 0, predicted)),
        }
    )

    # 2. mismatch: 45-089 S2 n_before off by 1e-12. Every eligible ray reaches S2 with the medium of S1.
    rows = list(table.rows)
    rows[1] = dataclasses.replace(table.rows[1], n_before=table.rows[1].n_before + 1e-12)
    tree = trace_nonseq(dataclasses.replace(table, rows=tuple(rows)), pos, dirs)
    out.append(
        {
            "name": "mismatch: 45-089 S2 n_before + 1e-12",
            "rays": int(pos.shape[0]),
            "clean_mismatch": int(clean.medium_mismatch.sum()),
            "predicted": int(pos.shape[0]),
            "observed": int(tree.medium_mismatch.sum()),
            "same_set": bool(np.all(tree.medium_mismatch == 1)),
        }
    )

    # 3. rim from a missed root: drop the S2 root on an arbitrary half of the rays. A missed root on a filtered ray must
    # come out as rim_absorbed, or rim = 0 says nothing about missed roots. Half = an even hash of the local x
    # direction.
    def even(d_local: np.ndarray) -> np.ndarray:
        return np.round(d_local[:, 0] * 1e12).astype(np.int64) % 2 == 0

    system, wl, table, pos, dirs, _ = setup("LA1131")
    seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
    s2 = table.rows[1]
    predicted = even(seq.dir[1] @ s2.rot)
    real = nonseq.forward_hits

    def dropping(surface, p, d, extent, bounds, **kw):
        hits = real(surface, p, d, extent, bounds, **kw)
        if surface.index == s2.surface.index:
            t = hits.t.copy()
            t[even(d)] = np.nan
            return dataclasses.replace(hits, t=t)
        return hits

    nonseq.forward_hits = dropping
    try:
        tree = trace_nonseq(table, pos, dirs)
    finally:
        nonseq.forward_hits = real
    out.append(
        {
            "name": "rim: S2 root dropped on an even-hash half of the rays, LA1131",
            "rays": int(pos.shape[0]),
            "predicted": int(predicted.sum()),
            "observed": int(tree.rim_absorbed.sum()),
            "same_set": bool(np.array_equal(tree.rim_absorbed > 0, predicted)),
        }
    )

    # 4. mismatch from a wrong arrival side: flip _crossing_side on the same kind of half. At S1 an even hash of the air
    # direction mismatches, at S2 an even hash of the glass direction does.
    s1 = table.rows[0]
    predicted = even(seq.dir[0] @ s1.rot) | even(seq.dir[1] @ s2.rot)
    real_side = nonseq._crossing_side

    def flipped(d_l, gx, gy):
        v = real_side(d_l, gx, gy)
        return np.where(even(d_l), -v, v)

    nonseq._crossing_side = flipped
    try:
        tree = trace_nonseq(table, pos, dirs)
    finally:
        nonseq._crossing_side = real_side
    out.append(
        {
            "name": "mismatch: arrival side flipped on an even-hash half of the hits, LA1131",
            "rays": int(pos.shape[0]),
            "predicted": int(predicted.sum()),
            "observed": int(tree.medium_mismatch.sum()),
            "same_set": bool(np.array_equal(tree.medium_mismatch > 0, predicted)),
        }
    )

    # sensitivity near the limits: small defects on the tree alone must read about their own size, not zero
    def small_defect(defect_table) -> dict:
        tree = trace_nonseq(defect_table, pos, dirs)
        ok, chain = order_ok_mask(tree, pos.shape[0], len(table.rows))
        return compare_rows(system, defect_table, seq, chain, np.flatnonzero(ok), pos, dirs)

    dn = 1e-11
    media_shift = dataclasses.replace(
        table,
        rows=(
            dataclasses.replace(table.rows[0], n_after=table.rows[0].n_after + dn),
            dataclasses.replace(table.rows[1], n_before=table.rows[1].n_before + dn),
        ),
    )
    case = small_defect(media_shift)
    out.append(
        {
            "name": "reading: glass index + 1e-11 on the tree, LA1131",
            "real_dir": case["real_dir"],
            "real_pos": case["real_pos"],
            "real_opl": case["real_opl"],
            "clean_all_read": 0.0,
        }
    )
    shift = 1e-10
    moved = dataclasses.replace(
        table,
        rows=(
            table.rows[0],
            dataclasses.replace(table.rows[1], origin=table.rows[1].origin + np.array([0.0, 0.0, shift])),
        ),
    )
    case = small_defect(moved)
    out.append(
        {
            "name": "reading: S2 vertex + 1e-10 mm on the tree, LA1131",
            "real_pos": case["real_pos"],
            "real_opl": case["real_opl"],
            "probe_pos_capped": case["probe_pos_capped"],
        }
    )

    # 5. rim end point (plan line 163: on the section's bounding sphere, OPL = n·t from the last node)
    tree = trace_nonseq(table, pos, dirs)
    rng = np.random.default_rng(55)
    n_side = 4000
    y = rng.uniform(11.0, 12.69, n_side)
    th = np.radians(rng.uniform(30.0, 70.0, n_side))
    s1_surface = table.rows[0].surface
    z = np.broadcast_to(T._sag_fn(s1_surface.kind)(s1_surface, np.zeros(n_side), y)[0], y.shape)
    d_side = np.stack([np.zeros(n_side), np.sin(th), np.cos(th)], axis=1)
    p_side = np.stack([np.zeros(n_side), y, z], axis=1) - 20.0 * d_side
    side = trace_nonseq(table, p_side, d_side)
    rim_nodes = np.flatnonzero(side.interaction == int(Interaction.RIM))
    center, radius = table.sections[table.rows[0].section]
    radial = np.linalg.norm(side.pos[rim_nodes] - center, axis=1) - radius
    parents = side.parent[rim_nodes]
    hop = np.linalg.norm(side.pos[rim_nodes] - side.pos[parents], axis=1)
    n_glass = table.rows[0].n_after
    out.append(
        {
            "name": "rim end point: LA1131 side exits",
            "rays": n_side,
            "rim_nodes": int(rim_nodes.size),
            "max_abs_distance_from_section_sphere_mm": float(np.abs(radial).max(initial=0.0)),
            "max_opl_minus_n_t_mm": float(
                np.abs(side.opl[rim_nodes] - side.opl[parents] - n_glass * hop).max(initial=0.0)
            ),
        }
    )
    return out


def biconcave():
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(
                1, curv=-0.05, thickness=3.0, glass_name="N-BK7", semi_diameter=10.0, semi_diameter_auto=False
            ),
            make_surface(2, curv=0.05, thickness=50.0, semi_diameter=10.0, semi_diameter_auto=False),
            make_surface(3),
        ],
        gcat=("SCHOTT",),
    )


def part_d() -> dict:
    """A ray in range, TIR-free, t > 0 on all hops, that nevertheless enters through the side."""
    system = biconcave()
    wl = 0.5876
    table = build_table(system, wl, GLASS)
    # start beside the lens (r > 10), above the concave S1 graph, moving inward and slightly up
    rng = np.random.default_rng(1)
    n = 40000
    y0 = rng.uniform(10.5, 16.0, n)
    z0 = rng.uniform(-4.0, -0.2, n)
    az = rng.uniform(-0.3, 0.3, n)
    el = rng.uniform(0.0, 0.6, n)
    d = np.stack([np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az), np.sin(el)], axis=1)
    pos = np.stack([rng.uniform(-3.0, 3.0, n), y0, z0], axis=1)
    run = ref.seq_run(system, wl, pos, d)
    eligible = run.equivalent
    tree = trace_nonseq(table, pos, d)
    example = None
    idx = np.flatnonzero(eligible & (tree.medium_mismatch > 0))
    if idx.size:
        example = {"pos": pos[idx[0]].tolist(), "dir": d[idx[0]].tolist()}
    return {
        "rays": n,
        "eligible_by_the_plans_three_words": int(eligible.sum()),
        "medium_mismatch_on_eligible": int(tree.medium_mismatch[eligible].sum()),
        "rim_on_eligible": int(tree.rim_absorbed[eligible].sum()),
        "example": example,
    }


def synthetic_systems() -> dict:
    g = "N-BK7"

    def sd(r):
        return {"semi_diameter": r, "semi_diameter_auto": False}

    systems = {
        "two lenses, air gap": [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=0.02, thickness=4.0, glass_name=g, **sd(10.0)),
            make_surface(2, curv=-0.02, thickness=5.0, **sd(10.0)),
            make_surface(3, curv=0.03, thickness=4.0, glass_name=g, **sd(10.0)),
            make_surface(4, curv=-0.01, thickness=30.0, **sd(10.0)),
            make_surface(5),
        ],
        "meniscus, concave front": [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=-0.05, thickness=3.0, glass_name=g, **sd(10.0)),
            make_surface(2, curv=-0.03, thickness=30.0, **sd(10.0)),
            make_surface(3),
        ],
        "biconcave": [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=-0.05, thickness=3.0, glass_name=g, **sd(10.0)),
            make_surface(2, curv=0.05, thickness=30.0, **sd(10.0)),
            make_surface(3),
        ],
        "strong meniscus, sag beyond thickness": [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=0.08, thickness=2.0, glass_name=g, **sd(10.0)),
            make_surface(2, curv=0.08, thickness=30.0, **sd(10.0)),
            make_surface(3),
        ],
        "zero gap between two glasses, then glass to air": [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=0.03, thickness=0.0, glass_name=g, **sd(8.0)),
            make_surface(2, curv=0.03, thickness=4.0, glass_name="N-SF10", **sd(8.0)),
            make_surface(3, curv=-0.03, thickness=30.0, **sd(8.0)),
            make_surface(4),
        ],
        "cemented triplet": [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=0.03, thickness=3.0, glass_name=g, **sd(8.0)),
            make_surface(2, curv=-0.05, thickness=1.0, glass_name="N-SF10", **sd(8.0)),
            make_surface(3, curv=0.05, thickness=3.0, glass_name=g, **sd(8.0)),
            make_surface(4, curv=-0.03, thickness=30.0, **sd(8.0)),
            make_surface(5),
        ],
        "lens, flat mirror at 45, lens after it": [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=0.02, thickness=4.0, glass_name=g, **sd(10.0)),
            make_surface(2, curv=-0.02, thickness=20.0, **sd(10.0)),
            make_surface(3, "COORDBRK", parm=((3, 45.0),)),
            make_surface(4, is_mirror=True, **sd(30.0)),
            make_surface(5, "COORDBRK", parm=((3, 45.0),), thickness=-20.0),
            make_surface(6, curv=-0.02, thickness=-4.0, glass_name=g, **sd(10.0)),
            make_surface(7, curv=0.02, thickness=-30.0, **sd(10.0)),
            make_surface(8),
        ],
        "plano-convex, flat mirror behind, nothing listed twice": [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=0.02, thickness=4.0, glass_name=g, **sd(10.0)),
            make_surface(2, thickness=20.0, **sd(10.0)),
            make_surface(3, is_mirror=True, **sd(30.0), thickness=-30.0),
            make_surface(4),
        ],
        "double pass, surfaces listed twice": [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=0.02, thickness=4.0, glass_name=g, **sd(10.0)),
            make_surface(2, thickness=20.0, **sd(10.0)),
            make_surface(3, is_mirror=True, **sd(30.0), thickness=-20.0),
            make_surface(4, thickness=-4.0, glass_name=g, **sd(10.0)),
            make_surface(5, curv=0.02, thickness=-30.0, **sd(10.0)),
            make_surface(6),
        ],
        "wedge by SCBD then tilted lens": [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=4.0, glass_name=g, **sd(10.0)),
            make_surface(2, thickness=10.0, before=Decenter(0.0, 0.0, 5.0, 0.0, 0.0, 0), **sd(10.0)),
            make_surface(
                3, curv=0.02, thickness=4.0, glass_name=g, before=Decenter(0.0, 1.0, -5.0, 0.0, 0.0, 0), **sd(10.0)
            ),
            make_surface(4, curv=-0.02, thickness=30.0, **sd(10.0)),
            make_surface(5),
        ],
    }
    return {name: build_system(surfaces, gcat=("SCHOTT",)) for name, surfaces in systems.items()}


def part_e(n: int) -> dict:
    rows = {}
    wl = 0.5876
    for name, system in synthetic_systems().items():
        try:
            table = build_table(system, wl, GLASS)
        except ValueError as exc:
            rows[name] = {"build_table": str(exc)}
            print(name, rows[name], flush=True)
            continue
        pos, dirs, _ = ref.own_rays(system, n, 505)
        run = ref.seq_run(system, wl, pos, dirs)
        eligible = run.equivalent
        tree = trace_nonseq(table, pos, dirs)
        ok, chain = order_ok_mask(tree, pos.shape[0], len(table.rows))
        live = np.flatnonzero(eligible & ok)
        seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
        cmp = compare_rows(system, table, seq, chain, live, pos, dirs)
        bad = np.flatnonzero(eligible & ~ok)
        example = None
        if bad.size:
            i = int(bad[0])
            mine = tree.ray == i
            example = {
                "pos": pos[i].tolist(),
                "dir": dirs[i].tolist(),
                "route": [
                    (int(s), Interaction(int(x)).name)
                    for s, x in zip(tree.surface[mine], tree.interaction[mine], strict=True)
                ],
            }
        rows[name] = {
            "eligible": int(eligible.sum()),
            "order_diverged": int(bad.size),
            "rim": int(tree.rim_absorbed[eligible].sum()),
            "mismatch": int(tree.medium_mismatch[eligible].sum()),
            "tir_in_tree": int(tree.tir[eligible].sum()),
            "real_pos": cmp["real_pos"],
            "real_dir": cmp["real_dir"],
            "real_opl": cmp["real_opl"],
            "probe_pos_capped": cmp["probe_pos_capped"],
            "example": example,
        }
        r = rows[name]
        print(
            f"{name:50s} elig {r['eligible']:6d} order {r['order_diverged']:5d} rim {r['rim']:5d} mm {r['mismatch']:5d}"
            f" real pos {r['real_pos']:.2e} dir {r['real_dir']:.2e} opl {r['real_opl']:.2e}"
            f" capped {r['probe_pos_capped']:.2e}",
            flush=True,
        )
    return rows


def part_f() -> dict:
    """cyl45 starts with a COORDBRK plane on the vertex plane of the first real surface: ``trace`` re-bases there. Rays
    at low elevation cross that plane far from where they hit the toroid, on a real surface, with no cap."""
    systems = ref.loadable()
    out = {}
    for name in ("cyl45", "mirror_fold", "plate_coordbrk20", "MPD124-M01", "PS810-A"):
        system = systems[name]
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        first = table.rows[0]
        rng = np.random.default_rng(66)
        n = 40000
        ext = first.extent
        rho, phi = np.sqrt(rng.uniform(0.0, 1.0, n)), rng.uniform(0.0, 2.0 * np.pi, n)
        x = ext.cx + ext.a * rho * np.cos(phi)
        y = ext.cy + ext.b * rho * np.sin(phi)
        z = np.broadcast_to(T._sag_fn(first.surface.kind)(first.surface, x, y)[0], x.shape)
        # direction: low elevation over the first real surface's local plane, both ways round
        el = 10.0 ** rng.uniform(-7.0, -1.0, n)
        az = rng.uniform(0.0, 2.0 * np.pi, n)
        d_l = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
        hit_g = np.stack([x, y, z], axis=1) @ first.rot.T + first.origin
        d_g = d_l @ first.rot.T
        pos = hit_g - rng.uniform(1.0, 500.0, n)[:, None] * d_g
        run = ref.seq_run(system, wl, pos, d_g)
        eligible = run.equivalent
        tree = trace_nonseq(table, pos, d_g)
        ok, chain = order_ok_mask(tree, n, len(table.rows))
        live = np.flatnonzero(eligible & ok)
        seq = T.trace(system, RayBundle(pos, d_g, wl), GLASS)
        cmp = compare_rows(system, table, seq, chain, live, pos, d_g)
        by_elevation = {}
        for lo, hi in ((1e-2, 1e-1), (1e-3, 1e-2), (1e-4, 1e-3), (1e-5, 1e-4), (1e-6, 1e-5), (1e-7, 1e-6)):
            members = live[(el[live] >= lo) & (el[live] < hi)]
            if members.size:
                row_cmp = compare_rows(system, table, seq, chain, members, pos, d_g)
                by_elevation[f"{lo:g}-{hi:g}"] = {
                    "rays": int(members.size),
                    "real_pos": row_cmp["real_pos"],
                    "real_dir": row_cmp["real_dir"],
                    "real_opl": row_cmp["real_opl"],
                    "probe_pos_capped": row_cmp["probe_pos_capped"],
                }
        out[name] = {
            "rays": n,
            "eligible": int(eligible.sum()),
            "order_diverged": int((eligible & ~ok).sum()),
            "rim": int(tree.rim_absorbed[eligible].sum()),
            "mismatch": int(tree.medium_mismatch[eligible].sum()),
            "by_elevation_rad": by_elevation,
            **cmp,
        }
        print(name, json.dumps(out[name]), flush=True)
    return out


def part_g(n: int) -> dict:
    """Launches from anywhere around the part, in front, beside and behind. The filter alone decides what is
    compared: any
    rim or mismatch on an eligible ray means the plan's three words let through a ray that is not sequential."""
    out = {}
    for name, system in ref.loadable().items():
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        rng = np.random.default_rng(707)
        origins = np.array([r.origin for r in table.rows])
        center = origins.mean(axis=0)
        radius = (
            max(r.sphere_radius for r in table.rows) + float(np.max(np.linalg.norm(origins - center, axis=1))) + 5.0
        )
        u = rng.normal(size=(n, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        pos = center + rng.uniform(1.05, 3.0, n)[:, None] * radius * u
        d = center + rng.normal(size=(n, 3)) * 0.5 * radius - pos
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        run = ref.seq_run(system, wl, pos, d)
        eligible = run.equivalent
        tree = trace_nonseq(table, pos, d)
        ok, chain = order_ok_mask(tree, n, len(table.rows))
        live = np.flatnonzero(eligible & ok)
        seq = T.trace(system, RayBundle(pos, d, wl), GLASS)
        cmp = compare_rows(system, table, seq, chain, live, pos, d)
        bad = np.flatnonzero(eligible & ~ok)
        routes = []
        for i in bad[:5]:
            mine = tree.ray == i
            order = np.argsort(tree.depth[mine])
            routes.append(
                {
                    "pos": pos[i].tolist(),
                    "dir": d[i].tolist(),
                    "route": [
                        (int(s), Interaction(int(x)).name)
                        for s, x in zip(tree.surface[mine][order], tree.interaction[mine][order], strict=True)
                    ],
                }
            )
        out[name] = {
            "rays": n,
            "eligible": int(eligible.sum()),
            "order_diverged": int(bad.size),
            "rim": int(tree.rim_absorbed[eligible].sum()),
            "mismatch": int(tree.medium_mismatch[eligible].sum()),
            "real_pos": cmp["real_pos"],
            "real_dir": cmp["real_dir"],
            "probe_pos_capped": cmp["probe_pos_capped"],
            "routes": routes,
        }
        r = out[name]
        print(
            f"{name:20s} elig {r['eligible']:6d} order {r['order_diverged']:4d} rim {r['rim']:4d} mm {r['mismatch']:4d}"
            f" real {r['real_pos']:.1e} dir {r['real_dir']:.1e} capped {r['probe_pos_capped']:.1e}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all")
    ap.add_argument("--n", type=int, default=20000)
    args = ap.parse_args()
    res = {}
    parts = "abcdefg" if args.part == "all" else args.part
    with ref.slot():
        for part in parts:
            print(f"--- part {part}", flush=True)
            if part == "a":
                res["a"] = part_a(args.n)
            elif part == "b":
                res["b"] = part_b(args.n // 2)
            elif part == "c":
                res["c"] = part_c()
                print(json.dumps(res["c"], indent=1), flush=True)
            elif part == "d":
                res["d"] = part_d()
                print(json.dumps(res["d"], indent=1), flush=True)
            elif part == "e":
                res["e"] = part_e(args.n)
            elif part == "f":
                res["f"] = part_f()
            elif part == "g":
                res["g"] = part_g(args.n)
            OUT.with_suffix(f".{args.part}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
