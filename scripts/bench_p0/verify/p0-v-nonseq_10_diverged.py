"""E6 verifier p0-v-nonseq, check 10: sequentially-equivalent rays where the route differs, or the difference passes 1e-9 mm
inside the cap, on a launch denser in low elevations than the lane's. Each case is held to 60-digit arithmetic.

For each such ray: the route of the tree, the smallest cos i on real surfaces, the crossing distance, and for a plane the
elevation over it. Answers "is the crossing distance the right thing to cap?" and "what does a false re-hit look like?".

Run: uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_10_diverged.py [--n 60000] [--file NAME ...]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("nonseq_ref", Path(__file__).with_name("p0-v-nonseq_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["nonseq_ref"] = ref
_spec.loader.exec_module(ref)

_cap_spec = importlib.util.spec_from_file_location("nonseq_cap", Path(__file__).with_name("p0-v-nonseq_07_cap.py"))
cap = importlib.util.module_from_spec(_cap_spec)
sys.modules["nonseq_cap"] = cap
_cap_spec.loader.exec_module(cap)

import e6_nonseq as e6  # noqa: E402
from proto.nonseq import Interaction, build_table, chains, probe_crossing, trace_nonseq  # noqa: E402

from optray.contracts.optics_types import RayBundle  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.trace import tracer as T  # noqa: E402

GLASS = default_glass_provider()
OUT = Path(tempfile.gettempdir()) / "p0-v-nonseq_10_diverged.out.json"


def smallest_cos(table, seq, ray: int) -> dict[str, float]:
    """cos of the angle to the normal, incoming and outgoing, smallest over the real surfaces of ``trace``'s rows."""
    c_in, c_out = 1.0, 1.0
    for k, kind, position in table.sequence:
        if kind != "row":
            continue
        row = table.rows[position]
        hit = (seq.pos[k, ray] - row.origin) @ row.rot
        _, gx, gy = T._sag_fn(row.surface.kind)(row.surface, hit[None, 0], hit[None, 1])
        nrm = T._normals(np.stack([np.atleast_1d(gx), np.atleast_1d(gy)], axis=1))[0]
        c_in = min(c_in, abs(float((seq.dir[k - 1, ray] @ row.rot) @ nrm)))
        c_out = min(c_out, abs(float((seq.dir[k, ray] @ row.rot) @ nrm)))
    return {"cos_in_min": c_in, "cos_out_min": c_out}


def run_file(name: str, n: int, limit: float) -> dict:
    system = e6.load_system(name)
    wl = system.wavelengths_um[system.primary_wl_index]
    table = build_table(system, wl, GLASS)
    pos, dirs = cap.dense_launch(system, table, np.random.default_rng(e6.seed_of(name) + 7), n)
    seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
    eligible = e6.sequential_equivalent(table, seq)[0]
    tree = trace_nonseq(table, pos, dirs)
    n_rows = len(table.rows)
    chain = chains(tree, n)
    ok = np.ones(n, dtype=bool)
    for level in range(chain.surface.shape[0]):
        ok &= chain.surface[level] == (level if level < n_rows else -2)
    ok &= tree.exited == 1
    out: dict = {"eligible": int(eligible.sum()), "diverged": [], "over_limit_inside_cap": [], "over_limit_real": []}
    for ray in np.flatnonzero(eligible & ~ok)[:30]:
        ray = int(ray)
        mine = tree.ray == ray
        order = np.argsort(tree.depth[mine])
        route = [
            (int(s), Interaction(int(x)).name)
            for s, x in zip(tree.surface[mine][order], tree.interaction[mine][order], strict=True)
        ]
        out["diverged"].append(
            {
                "ray": ray,
                "route": route,
                **smallest_cos(table, seq, ray),
                "rim": int(tree.rim_absorbed[ray]),
                "mismatch": int(tree.medium_mismatch[ray]),
            }
        )
    live = np.flatnonzero(eligible & ok)
    ex = ref.ExactTrace(system, GLASS.indices(system, wl))
    level = 0
    prev_pos, prev_dir, prev_opl = pos[live], dirs[live], np.zeros(live.size)
    seq_start, seq_along = pos[live], dirs[live]
    for k, kind, position in table.sequence:
        if kind == "row":
            here_pos = chain.pos[level, live]
            err = np.linalg.norm(here_pos - seq.pos[k, live], axis=1)
            prev_pos, prev_dir, prev_opl = here_pos, chain.dir[level, live], chain.opl[level, live]
            seq_start, seq_along = seq.pos[k, live], seq.dir[k, live]
            level += 1
            bucket, far = "over_limit_real", np.zeros(live.size, dtype=bool)
            crossing = np.zeros(live.size)
            here = here_pos
        else:
            probe = table.probes[position]
            here, _, _ = probe_crossing(probe, prev_pos, prev_dir, prev_opl, probe.n_before)
            err = np.nan_to_num(np.linalg.norm(here - seq.pos[k, live], axis=1), nan=np.inf)
            crossing = np.abs(np.sum((seq.pos[k, live] - seq_start) * seq_along, axis=1))
            far = crossing > e6.CROSSING_CAP_MM
            bucket = "over_limit_inside_cap"
        idx = np.flatnonzero((err > limit) & ~far)
        out.setdefault("counts", {})[f"S{k}"] = int(idx.size)
        for i in idx[np.argsort(-err[idx])][:6]:
            ray = int(live[i])
            one = T.trace(system, RayBundle(pos[[ray]], dirs[[ray]], wl), GLASS)
            entry = {
                "surface": k,
                "ray": ray,
                "kind": kind,
                "diff_mm": float(err[i]),
                "crossing_mm": float(crossing[i]),
                **smallest_cos(table, seq, ray),
            }
            rot = table.rows[position].rot if kind == "row" else table.probes[position].rot
            entry["elevation_over_plane"] = abs(float(seq.dir[k - 1, ray] @ rot[:, 2]))
            try:
                exact = ex.trace(pos[ray], dirs[ray], cap.hops(one, 0, system))
                entry["exact_trace_err"] = cap.dist(exact[k][0], seq.pos[k, ray])
                entry["exact_tree_err"] = cap.dist(exact[k][0], here[i])
            except (ArithmeticError, ZeroDivisionError, ValueError) as exc:
                entry["exact_error"] = str(exc)
            out[bucket].append(entry)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--limit", type=float, default=1e-9)
    ap.add_argument(
        "--file",
        nargs="*",
        default=["MPD124-M01.zmx", "mirror_fold.zmx", "plate_scbd20.zmx", "plate_coordbrk20.zmx", "cyl45.zmx"],
    )
    args = ap.parse_args()
    res = {}
    with ref.slot():
        for name in args.file:
            res[name] = run_file(name, args.n, args.limit)
            print(name, json.dumps(res[name], default=str)[:3500], flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
