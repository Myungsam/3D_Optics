"""E6 verifier p0-v-nonseq, check 13: what bounds the gap between ``trace`` and the tree, and what an AC-25 gate admits.

``table``: per file, position and OPL gap in bins of cos i and crossing distance. cos i is the smallest |d·N| over
every row
up to the compared one, COORDBRK and planes included. The crossing distance is the lane's: from the last real surface or
the launch to that row. Rays: the lane's fixed launch (all wavelengths) and a dense launch reaching low elevations.

``jitter``: the same table with the tree's arithmetic moved by one ulp at each interaction, hit and direction.
``trace`` and the
tree now share every bit, so most gaps read exactly 0. This shows what a correct tree reads the moment it stops sharing
bits with ``trace``, which is the floor an AC-25 limit has to clear in M1.

``batch``: the tree run in chunks against ``trace`` run whole. Does bit sharing survive another batch shape?

``gates``: each candidate gate on the fixed launch: the clean reading, the reading with jitter, what it drops, and the
smallest planted defect that trips it (vertex shift, tilt, glass index, curvature, comparison plane shift).

Run: uv run python scripts/bench_p0/verify/p0-v-nonseq_13_gap_table.py [--part tjbgs] [--n 400000] [--file NAME ...]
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
import proto.nonseq as nonseq  # noqa: E402
from proto.nonseq import build_table, chains, probe_crossing, trace_nonseq  # noqa: E402

from optray.contracts.optics_types import RayBundle  # noqa: E402
from optray.geometry.frames import surface_frames  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.trace import tracer as T  # noqa: E402

GLASS = default_glass_provider()
OUT = Path(tempfile.gettempdir()) / "p0-v-nonseq_13_gap_table.out"
COS_EDGES = (1.01, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 0.0)
L_EDGES = (0.0, 1e2, 1e3, 1e4, math.inf)
EPS = float(np.finfo(float).eps)
LIMIT = 1e-9
RECOVERY = 2.0 * 1.678376554774791e-09
COS_GATES = (1e-1, 3e-2, 1e-2, 1e-3, 1e-4)
Q_GATES = (1e-9, 1e-10, 1e-11)


def dense_launch(table, rng, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Half uniform in angle from the first real surface's axis, half close to 90°, onto that surface."""
    row = table.rows[0]
    e = row.extent
    rho, phi = 0.98 * np.sqrt(rng.uniform(0.0, 1.0, n)), rng.uniform(0.0, 2.0 * np.pi, n)
    x, y = e.cx + e.a * rho * np.cos(phi), e.cy + e.b * rho * np.sin(phi)
    z = np.broadcast_to(T._sag_fn(row.surface.kind)(row.surface, x, y)[0], x.shape)
    target = np.stack([x, y, np.where(np.isfinite(z), z, 0.0)], axis=1) @ row.rot.T + row.origin
    th = np.where(rng.uniform(size=n) < 0.5, rng.uniform(0.0, 90.0, n), 90.0 - 10.0 ** rng.uniform(-6.0, 1.0, n))
    th = np.radians(th)
    az = rng.uniform(0.0, 2.0 * np.pi, n)
    d = np.stack([np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), np.cos(th)], axis=1) @ row.rot.T
    return target - e6.LAUNCH_MM * d, d


def row_cos(system, seq) -> dict[int, np.ndarray]:
    """|d·N| of ``trace``'s incoming ray at every row, real or not (N: the surface normal there, planes included)."""
    frames = surface_frames(system)
    out = {}
    for row, s in enumerate(system.surfaces[1:], start=1):
        m = np.array(frames[s.index].matrix)
        rot, origin = m[:3, :3], m[:3, 3]
        local = (seq.pos[row] - origin) @ rot
        d_l = seq.dir[row - 1] @ rot
        _, gx, gy = T._sag_fn(s.kind)(s, local[:, 0], local[:, 1])
        gx, gy = np.broadcast_to(gx, local[:, 0].shape), np.broadcast_to(gy, local[:, 0].shape)
        with np.errstate(invalid="ignore", divide="ignore"):
            nrm = T._normals(np.stack([gx, gy], axis=1))
            out[s.index] = np.abs(np.sum(d_l * nrm, axis=1))
    return out


@dataclasses.dataclass
class Compared:
    """One comparison per (ray, compared row)."""

    pos: np.ndarray
    dir: np.ndarray
    opl: np.ndarray
    cos_min: np.ndarray
    crossing: np.ndarray
    real: np.ndarray
    ray: np.ndarray
    surface: np.ndarray
    reach: np.ndarray  # distance of the compared point from the global origin


def compared_rows(system, table, seq, tree, pos, dirs, eligible) -> tuple[Compared, int]:
    """All comparisons of the eligible rays that kept the sequential route, and how many eligible rays did not."""
    n = pos.shape[0]
    n_rows = len(table.rows)
    chain = chains(tree, n) if tree.ray.size else None
    ok = np.ones(n, dtype=bool)
    depth = 0 if chain is None else chain.surface.shape[0]
    if depth < n_rows:
        ok[:] = False
    for level in range(depth):
        ok &= chain.surface[level] == (level if level < n_rows else -2)
    ok &= tree.exited == 1
    live = np.flatnonzero(eligible & ok)
    diverged = int(np.count_nonzero(eligible & ~ok))
    cos = row_cos(system, seq)
    fields = ("pos", "dir", "opl", "cos", "cross", "real", "ray", "surf", "reach")
    parts: dict[str, list[np.ndarray]] = {k: [] for k in fields}
    running = np.full(live.size, 1.0)
    seen = 0
    level = 0
    prev_pos, prev_dir, prev_opl = pos[live], dirs[live], np.zeros(live.size)
    seq_start, seq_along = pos[live], dirs[live]
    indices = {k: (kind, position) for k, kind, position in table.sequence}
    for s in system.surfaces[1:]:
        k = s.index
        with np.errstate(invalid="ignore"):
            running = np.fmin(running, cos[k][live])
        if k not in indices:
            continue  # a COORDBRK row: it counts for cos i, nothing to compare there
        kind, position = indices[k]
        crossing = np.abs(np.sum((seq.pos[k, live] - seq_start) * seq_along, axis=1))
        if kind == "row":
            here_p, here_d, here_o = chain.pos[level, live], chain.dir[level, live], chain.opl[level, live]
            prev_pos, prev_dir, prev_opl = here_p, here_d, here_o
            seq_start, seq_along = seq.pos[k, live], seq.dir[k, live]
            level += 1
        else:
            probe = table.probes[position]
            here_p, here_o, _ = probe_crossing(probe, prev_pos, prev_dir, prev_opl, probe.n_before)
            here_d = prev_dir
        parts["pos"].append(np.nan_to_num(np.linalg.norm(here_p - seq.pos[k, live], axis=1), nan=np.inf))
        parts["dir"].append(np.nan_to_num(np.linalg.norm(here_d - seq.dir[k, live], axis=1), nan=np.inf))
        parts["opl"].append(np.nan_to_num(np.abs(here_o - seq.opl[k, live]), nan=np.inf))
        parts["cos"].append(running.copy())
        parts["cross"].append(crossing)
        parts["real"].append(np.full(live.size, kind == "row"))
        parts["ray"].append(live)
        parts["surf"].append(np.full(live.size, k))
        parts["reach"].append(np.linalg.norm(seq.pos[k, live], axis=1))
        seen += 1
    if not seen or live.size == 0:
        empty = np.empty(0)
        none = (empty, empty, empty, empty, empty, np.empty(0, bool), np.empty(0, int), np.empty(0, int), empty)
        return Compared(*none), diverged
    return Compared(*(np.concatenate(parts[k]) for k in fields)), diverged


def bound_q(c: Compared) -> np.ndarray:
    """The rounding scale that bounds the gap: eps × (crossing + distance from the origin) / cos², cos as in the
    table."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return EPS * (c.crossing + c.reach) / (c.cos_min * c.cos_min)


def bound_ratio(c: Compared) -> dict[str, float]:
    """Largest gap / Q and gap / (the same with a single cos), over all compared rows with a gap."""
    gap = np.maximum(c.pos, c.opl)
    with np.errstate(divide="ignore", invalid="ignore"):
        k2 = gap / bound_q(c)
        k1 = gap / (EPS * (c.crossing + c.reach) / c.cos_min)
    finite2, finite1 = k2[np.isfinite(k2)], k1[np.isfinite(k1)]
    return {"K_cos2": float(finite2.max(initial=0.0)), "K_cos1": float(finite1.max(initial=0.0))}


class Jitter:
    """The tree's hit, path and direction moved by up to one ulp at each interaction (``trace`` untouched)."""

    def __init__(self, seed: int, ulps: float = 1.0) -> None:
        self.rng = np.random.default_rng(seed)
        self.scale = ulps * EPS

    def _noisy(self, a: np.ndarray) -> np.ndarray:
        return a * (1.0 + self.scale * self.rng.integers(-1, 2, a.shape))

    def __enter__(self):
        self.real = (nonseq.forward_hits, T._refract, T._reflect)
        real_hits, real_refract, real_reflect = self.real

        def hits(*args, **kw):
            h = real_hits(*args, **kw)
            return dataclasses.replace(h, t=self._noisy(h.t), hit=self._noisy(h.hit))

        def refract(d, nrm, n1, n2):
            out, tir = real_refract(d, nrm, n1, n2)
            return self._noisy(out), tir

        def reflect(d, nrm):
            return self._noisy(real_reflect(d, nrm))

        nonseq.forward_hits, T._refract, T._reflect = hits, refract, reflect
        return self

    def __exit__(self, *exc):
        nonseq.forward_hits, T._refract, T._reflect = self.real
        return False


def cells(c: Compared) -> list[dict]:
    """The non-empty (cos, crossing) cells with worst gaps."""
    rows = []
    for ci in range(len(COS_EDGES) - 1):
        hi_c, lo_c = COS_EDGES[ci], COS_EDGES[ci + 1]
        for li in range(len(L_EDGES) - 1):
            lo_l, hi_l = L_EDGES[li], L_EDGES[li + 1]
            mask = (c.cos_min < hi_c) & (c.cos_min >= lo_c) & (c.crossing >= lo_l) & (c.crossing < hi_l)
            count = int(np.count_nonzero(mask))
            if count:
                rows.append(
                    {
                        "cos": [lo_c, hi_c],
                        "L": [lo_l, hi_l if math.isfinite(hi_l) else None],
                        "n": count,
                        "pos": float(c.pos[mask].max()),
                        "opl": float(c.opl[mask].max()),
                        "dir": float(c.dir[mask].max()),
                    }
                )
    return rows


def concat(items: list[Compared]) -> Compared:
    return Compared(*(np.concatenate([getattr(i, f.name) for i in items]) for f in dataclasses.fields(Compared)))


def measure(name: str, *, jitter: bool, dense_n: int) -> dict:
    """Gap cells on the fixed launch (all wavelengths) and the dense launch (primary wavelength)."""
    system = e6.load_system(name)
    fixed: list[Compared] = []
    diverged_fixed = 0
    for wl in system.wavelengths_um:
        table = build_table(system, wl, GLASS)
        pos, dirs, _ = e6.launch_rays(system, table, np.random.default_rng(e6.seed_of(name)), scale=1.0)
        seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
        eligible = e6.sequential_equivalent(table, seq)[0]
        if jitter:
            with Jitter(1234):
                tree = trace_nonseq(table, pos, dirs)
        else:
            tree = trace_nonseq(table, pos, dirs)
        c, div = compared_rows(system, table, seq, tree, pos, dirs, eligible)
        fixed.append(c)
        diverged_fixed += div
    all_fixed = concat(fixed)
    out = {"fixed": {"diverged": diverged_fixed, "cells": cells(all_fixed), "bound": bound_ratio(all_fixed)}}
    if dense_n:
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        pos, dirs = dense_launch(table, np.random.default_rng(e6.seed_of(name) + 13), dense_n)
        seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
        eligible = e6.sequential_equivalent(table, seq)[0]
        if jitter:
            with Jitter(4321):
                tree = trace_nonseq(table, pos, dirs)
        else:
            tree = trace_nonseq(table, pos, dirs)
        c, div = compared_rows(system, table, seq, tree, pos, dirs, eligible)
        out["dense"] = {"eligible": int(eligible.sum()), "diverged": div, "cells": cells(c), "bound": bound_ratio(c)}
    return out


def fmt_cells(rows: list[dict]) -> list[str]:
    lines = []
    for r in rows:
        hi = "inf" if r["L"][1] is None else f"{r['L'][1]:g}"
        lines.append(
            f"    cos {r['cos'][0]:g}..{r['cos'][1]:g} L {r['L'][0]:g}..{hi} n {r['n']}"
            f" pos {r['pos']:.2e} opl {r['opl']:.2e} dir {r['dir']:.2e}"
        )
    return lines


def part_table(jitter: bool, n: int, only: list[str] | None = None) -> dict:
    out = {}
    for name in only or e6.loadable_files()[0]:
        out[name] = measure(name, jitter=jitter, dense_n=n)
        print(name, "jitter" if jitter else "plain", flush=True)
        print("  fixed diverged", out[name]["fixed"]["diverged"], "bound", out[name]["fixed"]["bound"], flush=True)
        print("\n".join(fmt_cells(out[name]["fixed"]["cells"])), flush=True)
        if n:
            d = out[name]["dense"]
            print("  dense eligible", d["eligible"], "diverged", d["diverged"], "bound", d["bound"], flush=True)
            print("\n".join(fmt_cells(d["cells"])), flush=True)
    return out


def part_batch() -> dict:
    """The tree in chunks of 1, 3, 7 and 1000 rays against ``trace`` run whole, on the fixed launch."""
    out = {}
    for name in ("LA1131.zmx", "AL100200G.zmx", "AX2510-A.zmx", "plate_coordbrk20.zmx", "MPD124-M01.zmx", "cyl45.zmx"):
        system = e6.load_system(name)
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, GLASS)
        pos, dirs, _ = e6.launch_rays(system, table, np.random.default_rng(e6.seed_of(name)), scale=1.0)
        seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
        eligible = e6.sequential_equivalent(table, seq)[0]
        idx = np.flatnonzero(eligible)
        # a sample keeps chunk = 1 affordable: every ray in the far tail plus a stride through the rest
        far = idx[np.argsort(-np.max(np.abs(pos[idx] - seq.pos[-1, idx]), axis=1))][:200]
        pick = np.unique(np.concatenate([far, idx[:: max(1, idx.size // 800)]]))
        entry = {"rays": int(pick.size)}
        for chunk in (pick.size, 1000, 7, 3, 1):
            worst_real, worst_probe, worst_dir, changed = 0.0, 0.0, 0.0, 0
            for start in range(0, pick.size, chunk):
                sel = pick[start : start + chunk]
                tree = trace_nonseq(table, pos[sel], dirs[sel])
                c = chains(tree, sel.size)
                level = 0
                prev = (pos[sel], dirs[sel], np.zeros(sel.size))
                for k, kind, position in table.sequence:
                    if kind == "row":
                        here_p, here_d, here_o = c.pos[level], c.dir[level], c.opl[level]
                        prev = (here_p, here_d, here_o)
                        level += 1
                        e = np.nan_to_num(np.linalg.norm(here_p - seq.pos[k, sel], axis=1), nan=np.inf)
                        worst_real = max(worst_real, float(e.max()))
                        worst_dir = max(
                            worst_dir, float(np.nan_to_num(np.linalg.norm(here_d - seq.dir[k, sel], axis=1)).max())
                        )
                        changed += int(np.count_nonzero(e > 0.0))
                    else:
                        probe = table.probes[position]
                        here_p, _, _ = probe_crossing(probe, prev[0], prev[1], prev[2], probe.n_before)
                        e = np.nan_to_num(np.linalg.norm(here_p - seq.pos[k, sel], axis=1), nan=np.inf)
                        worst_probe = max(worst_probe, float(e.max()))
            entry[str(chunk)] = {
                "real_pos": worst_real,
                "probe_pos": worst_probe,
                "dir": worst_dir,
                "real_rows_not_bit_equal": changed,
            }
        out[name] = entry
        print(name, json.dumps(entry), flush=True)
    return out


def gate_reading(c: Compared) -> dict:
    """Each gate's reading on one set of comparisons."""
    out = {
        "plan_uncapped": {
            "pos": float(c.pos.max(initial=0.0)),
            "opl": float(c.opl.max(initial=0.0)),
            "dir": float(c.dir.max(initial=0.0)),
            "dropped": 0,
        }
    }
    keep = c.real | (c.crossing <= e6.CROSSING_CAP_MM)
    out["distance_cap_1000"] = {
        "pos": float(c.pos[keep].max(initial=0.0)),
        "opl": float(c.opl[keep].max(initial=0.0)),
        "dir": float(c.dir[keep].max(initial=0.0)),
        "dropped": int(np.count_nonzero(~keep)),
    }
    for c0 in COS_GATES:
        keep = c.cos_min >= c0
        out[f"cos_ge_{c0:g}"] = {
            "pos": float(c.pos[keep].max(initial=0.0)),
            "opl": float(c.opl[keep].max(initial=0.0)),
            "dir": float(c.dir[keep].max(initial=0.0)),
            "dropped": int(np.count_nonzero(~keep)),
        }
    q = bound_q(c)
    for q0 in Q_GATES:
        keep = q <= q0
        out[f"q_le_{q0:g}"] = {
            "pos": float(c.pos[keep].max(initial=0.0)),
            "opl": float(c.opl[keep].max(initial=0.0)),
            "dir": float(c.dir[keep].max(initial=0.0)),
            "dropped": int(np.count_nonzero(~keep)),
        }
    return out


def fixed_compared(table_fn, *, jitter: bool, files=None) -> tuple[Compared, int]:
    items: list[Compared] = []
    diverged = 0
    for name in files or e6.loadable_files()[0]:
        system = e6.load_system(name)
        for wl in system.wavelengths_um:
            table = build_table(system, wl, GLASS)
            pos, dirs, _ = e6.launch_rays(system, table, np.random.default_rng(e6.seed_of(name)), scale=1.0)
            seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
            eligible = e6.sequential_equivalent(table, seq)[0]
            defect = table_fn(name, table) if table_fn else table
            if jitter:
                with Jitter(99):
                    tree = trace_nonseq(defect, pos, dirs)
            else:
                tree = trace_nonseq(defect, pos, dirs)
            c, div = compared_rows(system, defect, seq, tree, pos, dirs, eligible)
            items.append(c)
            diverged += div
    return concat(items), diverged


def rotated(rot: np.ndarray, angle: float) -> np.ndarray:
    ca, sa = math.cos(angle), math.sin(angle)
    return rot @ np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]])


def part_gates() -> dict:
    """Clean and jitter readings, what each gate drops, and the smallest planted defect each gate catches."""
    res = {}
    clean, div = fixed_compared(None, jitter=False)
    res["clean"] = {"comparisons": int(clean.pos.size), "diverged": div, **gate_reading(clean)}
    print("clean", json.dumps(res["clean"]), flush=True)
    jit, div = fixed_compared(None, jitter=True)
    res["jitter"] = {"diverged": div, **gate_reading(jit)}
    print("jitter", json.dumps(res["jitter"]), flush=True)

    def vertex(s_mm: float, order: int):
        def fn(_name, table):
            rows = list(table.rows)
            r = rows[min(order, len(rows) - 1)]
            rows[min(order, len(rows) - 1)] = dataclasses.replace(r, origin=r.origin + r.rot[:, 2] * s_mm)
            return dataclasses.replace(table, rows=tuple(rows))

        return fn

    def tilt(angle: float, order: int):
        def fn(_name, table):
            rows = list(table.rows)
            r = rows[min(order, len(rows) - 1)]
            rows[min(order, len(rows) - 1)] = dataclasses.replace(r, rot=rotated(r.rot, angle))
            return dataclasses.replace(table, rows=tuple(rows))

        return fn

    def index(dn: float):
        def fn(_name, table):
            rows = [
                dataclasses.replace(
                    r,
                    n_before=r.n_before + dn if r.n_before != 1.0 else 1.0,
                    n_after=r.n_after + dn if r.n_after != 1.0 else 1.0,
                )
                for r in table.rows
            ]
            return dataclasses.replace(table, rows=tuple(rows))

        return fn

    def curvature(rel: float, order: int):
        def fn(_name, table):
            rows = list(table.rows)
            r = rows[min(order, len(rows) - 1)]
            rows[min(order, len(rows) - 1)] = dataclasses.replace(
                r, surface=dataclasses.replace(r.surface, curv=r.surface.curv * (1.0 + rel))
            )
            return dataclasses.replace(table, rows=tuple(rows))

        return fn

    def plane(s_mm: float):
        def fn(_name, table):
            probes = list(table.probes)
            p = probes[-1]
            probes[-1] = dataclasses.replace(p, origin=p.origin + p.rot[:, 2] * s_mm)
            return dataclasses.replace(table, probes=tuple(probes))

        return fn

    defects = {
        "vertex shift mm, first surface": (vertex, (1e-8, 0)),
        "vertex shift mm, second surface": (vertex, (1e-8, 1)),
        "tilt rad, first surface": (tilt, (1e-9, 0)),
        "glass index": (index, (1e-9,)),
        "curvature, relative, first surface": (curvature, (1e-9, 0)),
        "comparison plane shift mm": (plane, (1e-8,)),
    }
    files = ["LA1131.zmx", "AL100200G.zmx", "45-089.zmx", "plate_coordbrk20.zmx", "MPD124-M01.zmx", "cyl45.zmx"]
    res["defects"] = {}
    for label, (factory, args) in defects.items():
        size = args[0]
        rows = {}
        for name in files:
            c, div = fixed_compared(factory(*args), jitter=False, files=[name])
            reading = gate_reading(c)
            rows[name] = {"diverged": div, **reading}
        res["defects"][label] = {"size": size, "files": rows}
        print(label, json.dumps(rows), flush=True)
    return res


def part_seeds() -> dict:
    """The jitter floor is one draw: the gates' readings over other seeds and at two ulps, on the fixed launch."""
    out = {}
    real = Jitter.__init__

    for seed, ulps in ((11, 1.0), (22, 1.0), (33, 1.0), (11, 2.0), (22, 2.0)):

        def init(self, _seed, _ulps=1.0, seed=seed, ulps=ulps):
            real(self, seed, ulps)

        Jitter.__init__ = init
        try:
            c, div = fixed_compared(None, jitter=True)
        finally:
            Jitter.__init__ = real
        reading = gate_reading(c)
        out[f"seed {seed} ulps {ulps:g}"] = {"diverged": div, **reading}
        short = {k: (float(f"{v['pos']:.2e}"), float(f"{v['dir']:.2e}")) for k, v in reading.items()}
        print(f"seed {seed} ulps {ulps:g} diverged {div}", short, flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="tjbg")
    ap.add_argument("--n", type=int, default=400000)
    ap.add_argument("--file", nargs="*", default=None)
    args = ap.parse_args()
    res = {}
    with ref.slot():
        if "t" in args.part:
            res["table"] = part_table(False, args.n, args.file)
        if "j" in args.part:
            res["jitter"] = part_table(True, args.n, args.file)
        if "b" in args.part:
            res["batch"] = part_batch()
        if "g" in args.part:
            res["gates"] = part_gates()
        if "s" in args.part:
            res["seeds"] = part_seeds()
    OUT.with_suffix(f".{args.part}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
