"""E6 verifier p0-v-nonseq, check 03: the claim "exact arithmetic gives trace 1.67e-9 and non-sequential 8e-12".

The lane's reference (``e6_nonseq._exact_crossing``) starts from the non-sequential tracer's own f64 position and
direction at the last real surface and works out only the last crossing in decimals. So it holds the code under test to
its own line. Here the whole ray is traced in 60 digits from the launch (``ref.ExactTrace``), both tracers are held to
that, and the lane's anchored number is recomputed in mpmath so the two can be told apart.

Rays: the worst ray of E6 (ray 45395 of the lane's own launch), every ray the cap took out, and a sweep by elevation.

Run: uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_03_cause.py
"""

from __future__ import annotations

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

import e6_nonseq as e6  # noqa: E402  (the thing under test: its ray set and its tracer)
import mpmath as mp  # noqa: E402
from proto.nonseq import build_table, chains, probe_crossing, trace_nonseq  # noqa: E402

from optray.contracts.optics_types import RayBundle  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.trace import tracer as T  # noqa: E402

GLASS = default_glass_provider()
OUT = Path(tempfile.gettempdir()) / "p0-v-nonseq_03_cause.out.json"


def hops_of_trace(seq, ray: int, system) -> dict[int, float]:
    """Hop per surface as ``trace`` reports it; only names the root for curved surfaces."""
    out = {}
    for row, s in enumerate(system.surfaces[1:], start=1):
        out[s.index] = float(np.dot(seq.pos[row, ray] - seq.pos[row - 1, ray], seq.dir[row - 1, ray]))
    return out


def dist(exact, approx) -> float:
    return float(mp.sqrt(sum((exact[i] - mp.mpf(float(approx[i]))) ** 2 for i in range(3))))


def lane_anchored(table, position, chain_pos, chain_dir, chain_opl) -> tuple:
    """The lane's reference, in mpmath: exact crossing of the non-sequential tracer's own f64 line with the probe."""
    probe = table.probes[position]
    normal = [mp.mpf(float(v)) for v in probe.rot[:, 2]]
    origin = [mp.mpf(float(v)) for v in probe.origin]
    start = [mp.mpf(float(v)) for v in chain_pos]
    along = [mp.mpf(float(v)) for v in chain_dir]
    t = sum((o - s) * z for o, s, z in zip(origin, start, normal, strict=True)) / sum(
        v * z for v, z in zip(along, normal, strict=True)
    )
    crossing = [s + t * v for s, v in zip(start, along, strict=True)]
    return crossing, mp.mpf(float(chain_opl)) + mp.mpf(float(probe.n_before)) * t, t


def one_ray(system, table, ex, pos, dirs, ray: int, surface_index: int) -> dict[str, float]:
    """Errors at ``surface_index``: ``trace`` and non-sequential against the full exact trace."""
    wl = table.wl_um
    p, d = pos[[ray]], dirs[[ray]]
    seq = T.trace(system, RayBundle(p, d, wl), GLASS)
    guesses = hops_of_trace(seq, 0, system)
    exact = ex.trace(p[0], d[0], guesses)
    tree = trace_nonseq(table, p, d)
    chain = chains(tree, 1)
    index = next(i for i, entry in enumerate(table.sequence) if entry[0] == surface_index)
    _, kind, position = table.sequence[index]
    if kind == "probe":
        rows_before = [entry[2] for entry in table.sequence[:index] if entry[1] == "row"]
        if rows_before:
            start, along, opl = (getattr(chain, n)[rows_before[-1]] for n in ("pos", "dir", "opl"))
        else:
            start, along, opl = p, d, np.zeros(1)
        here_pos, here_opl, _ = probe_crossing(
            table.probes[position], start, along, opl, table.probes[position].n_before
        )
        here_dir = along
    else:
        level = position
        here_pos, here_opl, here_dir = chain.pos[level], chain.opl[level], chain.dir[level]
        start, along, opl = None, None, None
    e_pos, e_dir, e_opl, e_t = exact[surface_index]
    row = surface_index  # start_surface = 1: row k is surface k
    out = {
        "t_mm": float(e_t),
        "trace_pos_err": dist(e_pos, seq.pos[row, 0]),
        "nonseq_pos_err": dist(e_pos, here_pos[0]),
        "trace_opl_err": float(abs(e_opl - mp.mpf(float(seq.opl[row, 0])))),
        "nonseq_opl_err": float(abs(e_opl - mp.mpf(float(here_opl[0])))),
        "trace_dir_err": float(mp.sqrt(sum((e_dir[i] - mp.mpf(float(seq.dir[row, 0, i]))) ** 2 for i in range(3)))),
        "nonseq_dir_err": float(mp.sqrt(sum((e_dir[i] - mp.mpf(float(here_dir[0, i]))) ** 2 for i in range(3)))),
        "trace_vs_nonseq_pos": float(np.linalg.norm(seq.pos[row, 0] - here_pos[0])),
        "trace_vs_nonseq_opl": float(abs(seq.opl[row, 0] - here_opl[0])),
    }
    if kind == "probe":
        crossing, a_opl, _ = lane_anchored(table, position, start[0], along[0], opl[0])
        out["anchored_trace_pos_err"] = dist(crossing, seq.pos[row, 0])
        out["anchored_nonseq_pos_err"] = dist(crossing, here_pos[0])
        out["anchored_trace_opl_err"] = float(abs(a_opl - mp.mpf(float(seq.opl[row, 0]))))
        out["anchored_nonseq_opl_err"] = float(abs(a_opl - mp.mpf(float(here_opl[0]))))
    return out


def worst_ray() -> dict:
    name = "plate_coordbrk20.zmx"
    system = e6.load_system(name)
    wl = 0.5876
    table = build_table(system, wl, GLASS)
    pos, dirs, _ = e6.launch_rays(system, table, np.random.default_rng(e6.seed_of(name)), scale=1.0)
    ex = ref.ExactTrace(system, GLASS.indices(system, wl))
    out = one_ray(system, table, ex, pos, dirs, 45395, 5)
    # with the f64 frames taken as exact (the planes both tracers actually use)
    float_frames = {}
    from optray.geometry.frames import surface_frames

    frames = surface_frames(system)
    for s in system.surfaces[1:]:
        m = np.array(frames[s.index].matrix)
        float_frames[s.index] = (
            [[mp.mpf(float(m[i, j])) for j in range(3)] for i in range(3)],
            [mp.mpf(float(m[i, 3])) for i in range(3)],
        )
    ex_float = ref.ExactTrace(system, GLASS.indices(system, wl))
    ex_float.frames = float_frames
    out_float = one_ray(system, table, ex_float, pos, dirs, 45395, 5)
    return {"exact_frames": out, "f64_frames_as_exact": out_float, "input_dir": dirs[45395].tolist()}


def removed_rays() -> dict:
    """Every comparison the cap dropped, on every file and wavelength: both tracers against the full exact trace."""
    rows = []
    totals = {"rays": 0}
    for name in e6.loadable_files()[0]:
        system = e6.load_system(name)
        for wl in system.wavelengths_um:
            table = build_table(system, wl, GLASS)
            pos, dirs, _ = e6.launch_rays(system, table, np.random.default_rng(e6.seed_of(name)), scale=1.0)
            seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
            eligible = e6.sequential_equivalent(table, seq)[0]
            live = np.flatnonzero(eligible)
            seq_start, seq_along = pos[live], dirs[live]
            ex = None
            for k, kind, _ in table.sequence:
                if kind == "row":
                    seq_start, seq_along = seq.pos[k, live], seq.dir[k, live]
                    continue
                crossing = np.abs(np.sum((seq.pos[k, live] - seq_start) * seq_along, axis=1))
                far = np.flatnonzero(crossing > e6.CROSSING_CAP_MM)
                totals["rays"] += far.size
                if far.size == 0:
                    continue
                ex = ex or ref.ExactTrace(system, GLASS.indices(system, wl))
                # the farthest ones and a sample of the rest
                order = far[np.argsort(-crossing[far])]
                picks = list(order[:6]) + list(order[6:][:: max(1, order[6:].size // 8)])
                for i in picks:
                    entry = one_ray(system, table, ex, pos, dirs, int(live[i]), k)
                    rows.append(
                        {
                            "file": name,
                            "wl": wl,
                            "surface": k,
                            "ray": int(live[i]),
                            "crossing": float(crossing[i]),
                            **entry,
                        }
                    )
    return {"total_comparisons_dropped": totals["rays"], "sampled": rows}


def main() -> None:
    with ref.slot():
        res = {"worst_ray": worst_ray()}
        print(json.dumps(res["worst_ray"], indent=1))
        res["removed"] = removed_rays()
    rows = res["removed"]["sampled"]
    print("dropped", res["removed"]["total_comparisons_dropped"], "sampled", len(rows))
    for r in sorted(rows, key=lambda v: -v["crossing"])[:40]:
        print(
            f"{r['file']:22s} S{r['surface']} L={r['crossing']:9.1f}"
            f" trace {r['trace_pos_err']:.2e} ns {r['nonseq_pos_err']:.2e}"
            f" diff {r['trace_vs_nonseq_pos']:.2e} dirT {r['trace_dir_err']:.1e} dirN {r['nonseq_dir_err']:.1e}"
        )
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
