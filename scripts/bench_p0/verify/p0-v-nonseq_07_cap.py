"""E6 verifier p0-v-nonseq, check 07: what the 1000 mm crossing cap takes out, and what stays in, on all 21 files.

(a) ``trend``: the lane's near-parallel rays on ``plate_coordbrk20``, both tracers against the full exact trace from the
    launch, not against the exact crossing of the tree's own last segment (``e6_nonseq._exact_crossing``).
(b) ``boundary``: on every file, rays selected from a dense launch so that a plane without extent is crossed in fixed
    bins around the cap (500 to 1e5 mm). Per bin: |trace − tree| in f64, and both against exact on a sample. A jump at some
    distance, or a difference that exact arithmetic cannot put down to rounding, is what the cap would hide.
(c) ``planted``: a real defect on the far plane only (the probe moved 1e-8 mm along its normal). Rays within the cap must
    catch it, rays beyond are blind to it by construction. Says what the cap costs.
(d) ``e6_exact``: the lane's own eligible rays, a sample biased to the extremes, tree and trace against exact, on real
    surfaces and within the cap. What "≤ 1e-9" means once the two tracers cannot share their rounding.

Run: uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_07_cap.py [--part abcd]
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

import e6_nonseq as e6  # noqa: E402
import mpmath as mp  # noqa: E402
from proto.nonseq import build_table, chains, probe_crossing, trace_nonseq  # noqa: E402

from optray.contracts.optics_types import RayBundle  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.trace import tracer as T  # noqa: E402

GLASS = default_glass_provider()
OUT = Path(tempfile.gettempdir()) / "p0-v-nonseq_07_cap.out.json"
BINS = (500.0, 900.0, 1000.0, 1100.0, 2000.0, 1e4, 1e5, 1e6)


def hops(seq, ray: int, system) -> dict[int, float]:
    return {
        s.index: float(np.dot(seq.pos[row, ray] - seq.pos[row - 1, ray], seq.dir[row - 1, ray]))
        for row, s in enumerate(system.surfaces[1:], start=1)
    }


def dist(exact, approx) -> float:
    return float(mp.sqrt(sum((exact[i] - mp.mpf(float(approx[i]))) ** 2 for i in range(3))))


def tree_rows(table, chain, pos, dirs, ray: int) -> dict[int, tuple]:
    """Tree's value at each sequence entry of one ray: (position, direction, opl)."""
    out = {}
    level = 0
    prev_pos, prev_dir, prev_opl = pos[[ray]], dirs[[ray]], np.zeros(1)
    for k, kind, position in table.sequence:
        if kind == "row":
            prev_pos, prev_dir, prev_opl = chain.pos[level, [ray]], chain.dir[level, [ray]], chain.opl[level, [ray]]
            level += 1
            out[k] = (prev_pos[0], prev_dir[0], prev_opl[0])
        else:
            probe = table.probes[position]
            hp, ho, _ = probe_crossing(probe, prev_pos, prev_dir, prev_opl, probe.n_before)
            out[k] = (hp[0], prev_dir[0], ho[0])
    return out


def part_trend() -> list[dict]:
    system = e6.load_system("plate_coordbrk20.zmx")
    wl = system.wavelengths_um[system.primary_wl_index]
    table = build_table(system, wl, GLASS)
    ex = ref.ExactTrace(system, GLASS.indices(system, wl))
    out = []
    for elevation in (1e-1, 0.023, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        d = np.array([[0.0, -math.cos(elevation), math.sin(elevation)]])
        p = -e6.LAUNCH_MM * d
        seq = T.trace(system, RayBundle(p, d, wl), GLASS)
        chain = chains(trace_nonseq(table, p, d), 1)
        tree = tree_rows(table, chain, p, d, 0)
        exact = ex.trace(p[0], d[0], hops(seq, 0, system))
        k = table.sequence[-1][0]
        e_pos, _, e_opl, _ = exact[k]
        entry = {
            "elevation_rad": elevation,
            "t_image_mm": float(exact[k][3]),
            "trace_pos_err": dist(e_pos, seq.pos[k, 0]),
            "tree_pos_err": dist(e_pos, tree[k][0]),
            "trace_opl_err": float(abs(e_opl - mp.mpf(float(seq.opl[k, 0])))),
            "tree_opl_err": float(abs(e_opl - mp.mpf(float(tree[k][2])))),
            "trace_vs_tree": float(np.linalg.norm(seq.pos[k, 0] - tree[k][0])),
        }
        out.append(entry)
        print(entry, flush=True)
    return out


def dense_launch(system, table, rng, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Rays that reach low elevation behind the part: fields from 50 to 89.99° at the first real surface, and fine scans
    up to the critical angle of the glass, the way a far crossing arises behind a lens."""
    row = table.rows[0]
    e = row.extent
    rho, phi = 0.98 * np.sqrt(rng.uniform(0.0, 1.0, n)), rng.uniform(0.0, 2.0 * np.pi, n)
    x, y = e.cx + e.a * rho * np.cos(phi), e.cy + e.b * rho * np.sin(phi)
    z = np.broadcast_to(T._sag_fn(row.surface.kind)(row.surface, x, y)[0], x.shape)
    z = np.where(np.isfinite(z), z, 0.0)
    target = np.stack([x, y, z], axis=1) @ row.rot.T + row.origin
    # angle from the local axis of that surface: 0..90° uniform, then a tail close to 90°
    th = np.where(rng.uniform(size=n) < 0.5, rng.uniform(0.0, 90.0, n), 90.0 - 10.0 ** rng.uniform(-6.0, 1.0, n))
    th = np.radians(th)
    az = rng.uniform(0.0, 2.0 * np.pi, n)
    d_l = np.stack([np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), np.cos(th)], axis=1)
    d_g = d_l @ row.rot.T
    return target - e6.LAUNCH_MM * d_g, d_g


def part_boundary(n: int, sample: int) -> dict:
    out = {}
    for name in e6.loadable_files()[0]:
        system = e6.load_system(name)
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        rng = np.random.default_rng(e6.seed_of(name) + 7)
        pos, dirs = dense_launch(system, table, rng, n)
        seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
        eligible = e6.sequential_equivalent(table, seq)[0]
        tree = trace_nonseq(table, pos, dirs)
        n_rows = len(table.rows)
        chain = chains(tree, n) if tree.ray.size else None
        ok = np.ones(n, dtype=bool)
        for level in range(chain.surface.shape[0]):
            ok &= chain.surface[level] == (level if level < n_rows else -2)
        ok &= tree.exited == 1
        live = np.flatnonzero(eligible & ok)
        entry = {"eligible": int(eligible.sum()), "order_diverged": int((eligible & ~ok).sum()), "planes": {}}
        ex = None
        prev_pos, prev_dir, prev_opl = pos[live], dirs[live], np.zeros(live.size)
        seq_start, seq_along = pos[live], dirs[live]
        level = 0
        for k, kind, position in table.sequence:
            if kind == "row":
                prev_pos, prev_dir, prev_opl = chain.pos[level, live], chain.dir[level, live], chain.opl[level, live]
                seq_start, seq_along = seq.pos[k, live], seq.dir[k, live]
                level += 1
                continue
            probe = table.probes[position]
            hp, ho, _ = probe_crossing(probe, prev_pos, prev_dir, prev_opl, probe.n_before)
            err = np.nan_to_num(np.linalg.norm(hp - seq.pos[k, live], axis=1), nan=np.inf)
            err_opl = np.nan_to_num(np.abs(ho - seq.opl[k, live]), nan=np.inf)
            crossing = np.abs(np.sum((seq.pos[k, live] - seq_start) * seq_along, axis=1))
            rows = []
            for lo, hi in zip((0.0, *BINS), (*BINS, np.inf), strict=True):
                members = np.flatnonzero((crossing > lo) & (crossing <= hi))
                if members.size == 0:
                    continue
                row = {
                    "bin": [lo, hi if math.isfinite(hi) else None],
                    "rays": int(members.size),
                    "diff_pos_max": float(err[members].max()),
                    "diff_opl_max": float(err_opl[members].max()),
                }
                if sample and lo >= 500.0:
                    worst = members[np.argsort(-err[members])][: sample // 2]
                    rest = members[:: max(1, members.size // max(1, sample // 2))][: sample // 2]
                    ex = ex or ref.ExactTrace(system, GLASS.indices(system, wl))
                    t_pos, n_pos = 0.0, 0.0
                    for i in np.unique(np.concatenate([worst, rest])):
                        ray = int(live[i])
                        one = T.trace(system, RayBundle(pos[[ray]], dirs[[ray]], wl), GLASS)
                        try:
                            exact = ex.trace(pos[ray], dirs[ray], hops(one, 0, system))
                        except ArithmeticError:
                            continue
                        t_pos = max(t_pos, dist(exact[k][0], seq.pos[k, ray]))
                        n_pos = max(n_pos, dist(exact[k][0], hp[i]))
                    row["exact_trace_pos_max"] = t_pos
                    row["exact_tree_pos_max"] = n_pos
                rows.append(row)
            entry["planes"][f"S{k}"] = rows
        out[name] = entry
        print(name, json.dumps(entry), flush=True)
    return out


def part_planted(n: int) -> dict:
    """A 1e-8 mm shift of a far plane: how far it shows, by crossing bin. Beyond the cap the lane does not look."""
    name = "plate_coordbrk20.zmx"
    system = e6.load_system(name)
    wl = system.wavelengths_um[system.primary_wl_index]
    table = build_table(system, wl, GLASS)
    rng = np.random.default_rng(77)
    pos, dirs = dense_launch(system, table, rng, n)
    seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
    eligible = e6.sequential_equivalent(table, seq)[0]
    image = table.probes[-1]
    moved = dataclasses.replace(image, origin=image.origin + image.rot[:, 2] * 1e-8)
    planted = dataclasses.replace(table, probes=(*table.probes[:-1], moved))
    case = e6.compare(system, planted, pos, dirs, GLASS, filter_table=table)
    clean = e6.compare(system, table, pos, dirs, GLASS)
    return {
        "eligible": int(eligible.sum()),
        "clean": {
            "pos_max": clean["pos_max"],
            "capped": clean["capped"]["pos_max"],
            "removed": clean["capped"]["rays_removed"],
        },
        "planted_1e-8_on_image": {
            "pos_max": case["pos_max"],
            "capped": case["capped"]["pos_max"],
            "removed": case["capped"]["rays_removed"],
        },
    }


def part_e6_exact(per_file: int) -> dict:
    """The lane's rays, a sample biased to the extremes of each file, against exact on every compared row within the cap."""
    out = {}
    for name in e6.loadable_files()[0]:
        system = e6.load_system(name)
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        pos, dirs, _ = e6.launch_rays(system, table, np.random.default_rng(e6.seed_of(name)), scale=1.0)
        seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
        eligible, _, _, longest = e6.sequential_equivalent(table, seq)
        tree = trace_nonseq(table, pos, dirs)
        chain = chains(tree, pos.shape[0])
        idx = np.flatnonzero(eligible)
        far = idx[np.argsort(-longest[idx])][: per_file // 2]
        rng = np.random.default_rng(3)
        rest = rng.choice(idx, size=min(per_file // 2, idx.size), replace=False)
        ex = ref.ExactTrace(system, GLASS.indices(system, wl))
        w = {
            "real_pos": 0.0,
            "real_dir": 0.0,
            "real_opl": 0.0,
            "plane_pos_capped": 0.0,
            "plane_opl_capped": 0.0,
            "plane_crossing_at_worst": 0.0,
        }
        for ray in np.unique(np.concatenate([far, rest])):
            ray = int(ray)
            one = T.trace(system, RayBundle(pos[[ray]], dirs[[ray]], wl), GLASS)
            try:
                exact = ex.trace(pos[ray], dirs[ray], hops(one, 0, system))
            except ArithmeticError:
                continue
            rows = tree_rows(table, chain, pos, dirs, ray)
            start, along = pos[ray], dirs[ray]
            for k, kind, _ in table.sequence:
                e_pos, e_dir, e_opl, _ = exact[k]
                here_pos, here_dir, here_opl = rows[k]
                ep = dist(e_pos, here_pos)
                ed = float(mp.sqrt(sum((e_dir[i] - mp.mpf(float(here_dir[i]))) ** 2 for i in range(3))))
                eo = float(abs(e_opl - mp.mpf(float(here_opl))))
                if kind == "row":
                    w["real_pos"] = max(w["real_pos"], ep)
                    w["real_dir"] = max(w["real_dir"], ed)
                    w["real_opl"] = max(w["real_opl"], eo)
                    start, along = seq.pos[k, ray], seq.dir[k, ray]
                else:
                    crossing = abs(float(np.dot(seq.pos[k, ray] - start, along)))
                    if crossing <= e6.CROSSING_CAP_MM and ep > w["plane_pos_capped"]:
                        w["plane_pos_capped"] = ep
                        w["plane_crossing_at_worst"] = crossing
                    if crossing <= e6.CROSSING_CAP_MM:
                        w["plane_opl_capped"] = max(w["plane_opl_capped"], eo)
        out[name] = w
        print(name, json.dumps(w), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="abcd")
    ap.add_argument("--n", type=int, default=400000)
    ap.add_argument("--sample", type=int, default=40)
    ap.add_argument("--per-file", type=int, default=120)
    args = ap.parse_args()
    res = {}
    with ref.slot():
        if "a" in args.part:
            res["trend"] = part_trend()
        if "b" in args.part:
            res["boundary"] = part_boundary(args.n, args.sample)
        if "c" in args.part:
            res["planted"] = part_planted(args.n)
            print(json.dumps(res["planted"]), flush=True)
        if "d" in args.part:
            res["e6_exact"] = part_e6_exact(args.per_file)
    OUT.with_suffix(f".{args.part}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
