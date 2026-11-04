"""E6 verifier p0-v-nonseq, check 11: the lane's own numbers on the lane's own rays, with the own reference beside them.

(a) ``reproduce``: re-run ``e6_nonseq.compare`` on all files and wavelengths and compare with ``results/E6.json``.
(b) ``survey``: the lane's survey families on the non-exact surfaces (same seeds, so the same rays), scored twice: by
    the lane's sign scan (``brute_roots``, 20004 nodes, blind to a pair closer than one node) and by ``ref.brute_roots``
    (dense scan plus golden-section on every extremum). Reproduces "plan rule 7.8 %, prototype 0" and shows what the
    scan could not see.
(c) ``mono``: the monotonic-chord skip. Reproduces the bracket fractions; on every ray where the skip fires, the own
    truth must have at most one root in range, or the skip is wrong. Also the slope bound against a dense own slope
    scan.

(d) ``seeds``: the lane's launch with other seeds, on the files where the two tracers can differ.
(e) ``cos``: the smallest cos i the lane's eligible rays reach per file, with own normals.

Run: uv run python scripts/bench_p0/verify/p0-v-nonseq_11_lane_rays.py [--part abcde] [--n-truth 10000]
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

_r_spec = importlib.util.spec_from_file_location("nonseq_roots", Path(__file__).with_name("p0-v-nonseq_04_roots.py"))
roots_check = importlib.util.module_from_spec(_r_spec)
sys.modules["nonseq_roots"] = roots_check
_r_spec.loader.exec_module(roots_check)

import common  # noqa: E402
import e6_nonseq as e6  # noqa: E402
from proto.nonseq import build_table  # noqa: E402
from proto.roots import T_EPS, RootStats, brute_roots, forward_roots  # noqa: E402

from optray.contracts.optics_types import RayBundle  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.trace import tracer as T  # noqa: E402

GLASS = default_glass_provider()
OUT = Path(tempfile.gettempdir()) / "p0-v-nonseq_11_lane_rays.out.json"


def reproduce() -> dict:
    stored = {row["file"]: row for row in common.read_result("E6")["params"]["files"]}
    out = {}
    for name in e6.loadable_files()[0]:
        system = e6.load_system(name)
        rows = []
        for wl in system.wavelengths_um:
            table = build_table(system, wl, GLASS)
            pos, dirs, _ = e6.launch_rays(system, table, np.random.default_rng(e6.seed_of(name)), scale=1.0)
            rows.append(e6.compare(system, table, pos, dirs, GLASS))
        mine = {
            "eligible": sum(c["eligible"] for c in rows),
            "pos_max_mm": max(c["pos_max"] for c in rows),
            "dir_max": max(c["dir_max"] for c in rows),
            "opl_max_mm": max(c["opl_max"] for c in rows),
            "capped_pos_max_mm": max(c["capped"]["pos_max"] for c in rows),
            "capped_opl_max_mm": max(c["capped"]["opl_max"] for c in rows),
            "surfaces_pos_max_mm": max(c["surfaces"]["pos_max"] for c in rows),
            "rim_absorbed": sum(c["rim_absorbed"] for c in rows),
            "medium_mismatch": sum(c["medium_mismatch"] for c in rows),
            "order_diverged": sum(c["order_diverged"] for c in rows),
            "cap_rays_removed": sum(c["capped"]["rays_removed"] for c in rows),
        }
        out[name] = {"mine": mine, "same_as_json": {k: mine[k] == stored[name][k] for k in mine}}
        diffs = {k: (mine[k], stored[name][k]) for k in mine if mine[k] != stored[name][k]}
        print(name, "identical" if not diffs else diffs, flush=True)
    return out


def survey_cases() -> list[tuple[str, int]]:
    return [("AX2510-A.zmx", 2), ("AL100200G.zmx", 1), ("AL75150G.zmx", 1)]


def survey(n_truth: int) -> dict:
    out = {}
    for name, k in survey_cases():
        system = e6.load_system(name)
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        row = next(r for r in table.rows if r.surface.index == k)
        rng = np.random.default_rng(e6.seed_of(name) + k)
        families = {}
        bins = 64 if row.surface.kind == "ODDASPHE" else 16
        for mode in e6.SURVEY_FAMILIES:
            p, d = e6._survey_rays(row, mode, rng, 10000)
            t1, t2 = forward_roots(row.surface, p, d, row.extent, row.bounds)
            a, b = forward_roots(row.surface, p, d, row.extent, row.bounds, bins=bins, extremum=False)
            reference = brute_roots(row.surface, p, d, row.extent, row.bounds, n_nodes=20004)
            lane_proto = e6._score(reference, t1, t2)
            lane_plan = e6._score(reference, a, b)
            # own truth on the first n_truth rays
            miss_proto, miss_plan, first_proto, first_plan, with_roots = 0, 0, 0, 0, 0
            blind_pairs, pairs = 0, 0
            chord_miss = {}
            for i in range(min(n_truth, p.shape[0])):
                tr = roots_check.truth(row.surface, row.extent, p[i], d[i], float(np.sum((0.0 - p[i][:2]) * d[i][:2])))
                if not tr:
                    continue
                with_roots += 1
                if len(tr) >= 2:
                    pairs += 1
                    blind_pairs += int(reference[i].size < 2)
                got = [t for t in (t1[i], t2[i]) if np.isfinite(t)]
                gp = [t for t in (a[i], b[i]) if np.isfinite(t)]
                want = tr[:2]
                m = any(not got or min(abs(t - v) for v in got) > 1e-6 for t in want)
                mp_ = any(not gp or min(abs(t - v) for v in gp) > 1e-6 for t in want)
                miss_proto += int(m)
                miss_plan += int(mp_)
                first_proto += int(not got or min(abs(want[0] - v) for v in got) > 1e-6)
                first_plan += int(not gp or min(abs(want[0] - v) for v in gp) > 1e-6)
                if m and len(tr) >= 2:
                    key = f"{10.0 ** math.floor(math.log10(max(tr[1] - tr[0], 1e-12))):g}"
                    chord_miss[key] = chord_miss.get(key, 0) + 1
            families[mode] = {
                "lane_scan_prototype_rate": lane_proto["missed_rate"],
                "lane_scan_plan_rate": lane_plan["missed_rate"],
                "lane_scan_rays_with_roots": lane_proto["rays_with_roots"],
                "lane_scan_smallest_pair": lane_proto["smallest_reference_pair_mm"],
                "own_truth_rays": min(n_truth, p.shape[0]),
                "own_rays_with_roots": with_roots,
                "own_pairs": pairs,
                "own_pairs_invisible_to_lane_scan": blind_pairs,
                "own_prototype_missed": miss_proto,
                "own_prototype_first_root_missed": first_proto,
                "own_plan_missed": miss_plan,
                "own_plan_first_root_missed": first_plan,
                "own_prototype_missed_by_chord_decade": chord_miss,
            }
            print(name, mode, json.dumps(families[mode]), flush=True)
        out[f"{name} S{k}"] = families
    return out


def mono_check(n: int) -> dict:
    out = {}
    cases = [(n1, k) for n1, k in survey_cases()]
    for name, k in cases:
        system = e6.load_system(name)
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        row = next(r for r in table.rows if r.surface.index == k)
        ext = row.extent
        # slope bound against a dense own scan
        rs, phis = np.meshgrid(np.linspace(0.0, 1.0, 1025), np.linspace(0.0, 2.0 * np.pi, 361))
        x, y = ext.cx + ext.a * rs * np.cos(phis), ext.cy + ext.b * rs * np.sin(phis)
        h = 1e-6
        zx = (ref.own_sag(row.surface, x + h, y) - ref.own_sag(row.surface, x - h, y)) / (2.0 * h)
        zy = (ref.own_sag(row.surface, x, y + h) - ref.own_sag(row.surface, x, y - h)) / (2.0 * h)
        slope = np.hypot(zx, zy)
        dense = float(np.nanmax(slope))
        rng = np.random.default_rng(e6.seed_of(name) + k)
        fractions = {}
        for mode in e6.SURVEY_FAMILIES:
            p, d = e6._survey_rays(row, mode, rng, 10000)
            s1, s2 = RootStats(), RootStats()
            import dataclasses

            a1, a2 = forward_roots(row.surface, p, d, row.extent, row.bounds, stats=s1)
            b1, b2 = forward_roots(
                row.surface, p, d, row.extent, dataclasses.replace(row.bounds, gmax=math.inf), stats=s2
            )
            differ = 0
            for x1, x2 in ((a1, b1), (a2, b2)):
                same = (np.isnan(x1) & np.isnan(x2)) | (np.abs(x1 - x2) <= 1e-6)
                differ += int(np.count_nonzero(~same))
            fractions[mode] = {
                "with_skip": s1.bracket_rays / s1.rays,
                "without_skip": s2.bracket_rays / s2.rays,
                "root_values_differ": differ,
            }
        # where the skip fires, at most one root: own truth on steep-ish rays just inside the bound
        wrong, tested = 0, 0
        g = row.bounds.gmax
        limit = math.atan(1.0 / g)
        for _ in range(n):
            th = limit * rng.uniform(0.5, 0.999)
            az = rng.uniform(0.0, 2.0 * math.pi)
            dd = np.array([math.sin(th) * math.cos(az), math.sin(th) * math.sin(az), math.cos(th)])
            rho, phi = ext.a * math.sqrt(rng.uniform()), rng.uniform(0.0, 2.0 * math.pi)
            target = np.array([ext.cx + rho * math.cos(phi), ext.cy + rho * math.sin(phi), 0.0])
            target[2] = float(ref.own_sag(row.surface, np.asarray(target[0]), np.asarray(target[1])))
            start = target - rng.uniform(0.5, 3.0) * ext.bound_radius * dd
            tr = roots_check.truth(row.surface, ext, start, dd, float(np.dot(target - start, dd)))
            tested += 1
            wrong += int(len(tr) > 1)
        out[f"{name} S{k}"] = {
            "gmax_lane": g,
            "max_slope_dense_own": dense,
            "fractions": fractions,
            "rays_tested_below_bound": tested,
            "rays_with_gt1_root_below_bound": wrong,
            "t_eps": T_EPS,
        }
        print(name, json.dumps(out[f"{name} S{k}"]), flush=True)
    return out


def seed_sensitivity(n_seeds: int) -> dict:
    """The lane's launch with other seeds and four times the random rays, on the files where the tracers differ at all.
    AC-25 freezes one ray set: is its value typical, or one lucky draw?"""
    out = {}
    for name in ("plate_coordbrk20.zmx", "mirror_fold.zmx", "MPD124-M01.zmx", "PS810-A.zmx", "cyl45.zmx"):
        system = e6.load_system(name)
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        rows = []
        for seed in range(n_seeds):
            pos, dirs, _ = e6.launch_rays(system, table, np.random.default_rng(1000 + seed), scale=4.0)
            c = e6.compare(system, table, pos, dirs, GLASS)
            rows.append(
                {
                    "seed": 1000 + seed,
                    "eligible": c["eligible"],
                    "pos_max": c["pos_max"],
                    "capped_pos": c["capped"]["pos_max"],
                    "capped_dir": c["capped"]["dir_max"],
                    "capped_opl": c["capped"]["opl_max"],
                    "real_pos": c["surfaces"]["pos_max"],
                    "cos_i_min": c["cos_i_min"],
                    "order_diverged": c["order_diverged"],
                    "rim": c["rim_absorbed"],
                    "mismatch": c["medium_mismatch"],
                }
            )
        out[name] = rows
        print(name, json.dumps(rows), flush=True)
    return out


def cos_table() -> dict:
    """Smallest cos i, incoming and outgoing, on the real surfaces, over the lane's eligible rays, with own normals: how
    near grazing E6 went on each file. On a file with no COORDBRK or dummy ahead of a surface the tracers share every
    bit,
    so only the other files test arithmetic at all."""
    out = {}
    for name in e6.loadable_files()[0]:
        system = e6.load_system(name)
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        pos, dirs, _ = e6.launch_rays(system, table, np.random.default_rng(e6.seed_of(name)), scale=1.0)
        seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
        eligible = e6.sequential_equivalent(table, seq)[0]
        idx = np.flatnonzero(eligible)
        worst_in, worst_out = 1.0, 1.0
        for k, kind, position in table.sequence:
            if kind != "row":
                continue
            row = table.rows[position]
            hit = (seq.pos[k, idx] - row.origin) @ row.rot
            grad = np.array(
                [ref.own_grad(row.surface, float(a), float(b)) for a, b in zip(hit[:, 0], hit[:, 1], strict=True)]
            )
            nrm = np.stack([-grad[:, 0], -grad[:, 1], np.ones(idx.size)], axis=1)
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
            worst_in = min(worst_in, float(np.min(np.abs(np.sum((seq.dir[k - 1, idx] @ row.rot) * nrm, axis=1)))))
            worst_out = min(worst_out, float(np.min(np.abs(np.sum((seq.dir[k, idx] @ row.rot) * nrm, axis=1)))))
        out[name] = {"eligible": int(idx.size), "cos_in_min": worst_in, "cos_out_min": worst_out}
        print(name, json.dumps(out[name]), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="abc")
    ap.add_argument("--n-truth", type=int, default=10000)
    ap.add_argument("--n-mono", type=int, default=1000)
    ap.add_argument("--n-seeds", type=int, default=4)
    args = ap.parse_args()
    res = {}
    with ref.slot():
        if "a" in args.part:
            res["reproduce"] = reproduce()
        if "b" in args.part:
            res["survey"] = survey(args.n_truth)
        if "c" in args.part:
            res["mono"] = mono_check(args.n_mono)
        if "d" in args.part:
            res["seeds"] = seed_sensitivity(args.n_seeds)
        if "e" in args.part:
            res["cos"] = cos_table()
    OUT.with_suffix(f".{args.part}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
