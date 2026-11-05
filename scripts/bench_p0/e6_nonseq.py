"""E6: the non-sequential tracer equals ``trace`` on sequentially-equivalent rays (plan line 410, lane row p0-nonseq).

Re-run from a clean checkout, with no other input:

    uv run python scripts/bench_p0/e6_nonseq.py                       # result scripts/bench_p0/results/E6.json
    OPTRAY_BENCH_QUICK=1 uv run python scripts/bench_p0/e6_nonseq.py  # smoke test, result outside the repo

**Files**: every line of ``tests/data/zmx/MANIFEST.csv`` that ``load_zmx`` accepts (the plan says 21).

**Sequentially equivalent** (plan: in range, no TIR, t > 0): decided from ``trace`` alone, before the non-sequential
trace runs. A ray is out if ``trace`` fails on it (missed, TIR, vignetted, no convergence), if any segment between
non-COORDBRK rows has ``t ≤ −T_EPS`` (a virtual segment), or if a row's hit lies outside that surface's range. A segment
with ``|t| ≤ T_EPS`` stays in: it is the zero-thickness case the nearest-surface rule exists for (22-155 and AX2510-A
have their image plane on the last vertex, so the axis ray has t = 0 there). Such rays are counted in ``zero_gap``.

**Compared**: at every non-COORDBRK row of ``trace``, position and OPL (and the direction after the surface), worst
value over all rays and wavelengths. Rows in the table compare the tree's nodes; image and dummy surfaces compare the
crossing of the segment that leads to them. The whole order of surfaces must match too: ``order_diverged`` counts rays
that took any other route. ``surfaces`` holds the same errors for the real surfaces alone.

**Gates**, each read over every comparison, one comparison being one ray at one compared row. ``trace``'s own rows
decide which comparisons a gate judges, so a defect in the tree cannot move one out.

- A: where cos i ≥ ``MIN_COS_I``, position and OPL ≤ 1e-9 mm and direction ≤ 1e-12. cos i is the smallest ``|d·N|`` over
  every row of ``trace`` up to the compared one, COORDBRK and planes included (p0-v-nonseq §2: the gap scales as
  ``eps·(L + |p|)/cos²``, so this is what bounds it, and distance is not).
- The row's ceiling: everything ≤ 1e-6 mm. A with this ceiling is the verifier's option C, the proposal for AC-25.
- B: the row's own recovery, limit = measured × 2, within 1e-6 mm.

The verdict follows the row, B. C is not literally in the row, so the lead takes C vs B to the user at G0.

``capped`` is the retired distance cap: planes outside the table compared only within ``CROSSING_CAP_MM``. It stays as a
record and because p0-v-nonseq's checks read it; nothing is decided on it.

**Ray families** (``launch_rays``): ``fan`` on a polar grid from the axis to 1 − 1e-12 of the range at field angles 0 to
45°; ``random`` to 60° and to 1.02 of the range; ``point`` sources at 5 to 1000 mm, which reach almost 90° off the axis.
All wavelengths of the file. The result gives counts and errors per angle bin, so the checked range is on record.

**Also measured**: the missed-root rate of ``forward_roots`` against a dense sign scan with no seeds and no Newton
(``root_survey``), the T_EPS margin (``self_root_survey``), planted defects (``planted_defects``), the positive tests of
plan line 163, what caused any value above a limit (``cause_of``, ``near_parallel_trend``), and non-sequential rays/s
(provisional outside the lead's drain). E6 measures agreement only: how far both tracers are from the truth takes a
trace from the launch at 60 digits, which the verifier's checks do with mpmath, so ``VERIFIED_*`` quotes them.

Under ``OPTRAY_BENCH_OFFICIAL=1`` only the timing runs, and the rest comes from the previous result.
"""

from __future__ import annotations

import csv
import dataclasses
import decimal
import math
import time

import common
import numpy as np
import proto.nonseq as nonseq
from proto.nonseq import Probe, RayTree, SurfaceTable, build_table, chains, probe_crossing, trace_nonseq
from proto.roots import BINS, BINS_ODDASPHE, T_EPS, Extent, RootStats, brute_roots, forward_hits, forward_roots

from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import RayBundle, RayFailure
from optray.contracts.zmx_types import LensSystem, build_system, make_surface
from optray.geometry.frames import surface_frames
from optray.glass.catalog import default_glass_provider
from optray.trace import tracer as T
from optray.zmx.load import load_zmx

EXP = "E6"
REV_COMPARE = 10  # raise when the code behind a checkpointed value changes
REV_ROOTS = 8  # apart: proto/ and the survey have not changed, and that survey takes most of the run
EXPECTED_FILES = 21
LIMIT_POS_MM = 1e-9
LIMIT_DIR = 1e-12
LIMIT_OPL_MM = 1e-9
RECOVERY_MAX_MM = 1e-6
ANGLE_BINS_DEG = ((0.0, 1.0, "le_1deg"), (1.0, 20.0, "le_20deg"), (20.0, 180.0, "gt_20deg"))
LAUNCH_MM = 200.0
CROSSING_CAP_MM = 1000.0
CAP_LABEL = f"교차 거리 ≤ {CROSSING_CAP_MM:g} mm"
MIN_ELIGIBLE = 1000
MIN_COS_I = 0.1
GATE_A = f"A: cos i ≥ {MIN_COS_I:g}"
CEILING_DIR = 2e-10
"""Direction limit below ``MIN_COS_I`` in option C: twice the 2-ulp floor of 9.0e-11 (p0-v-nonseq §3, check 13)."""
VERIFIED_FAR_RAY = {
    "source": "p0-v-nonseq check 03",
    "file": "plate_coordbrk20.zmx",
    "ray": 45395,
    "trace_pos_err_mm": 2.335e-7,
    "nonseq_pos_err_mm": 2.319e-7,
    "gap_mm": 1.66e-9,
}
VERIFIED_TREND = tuple(
    {"elevation_rad": e, "crossing_mm": c, "trace_pos_err_mm": a, "nonseq_pos_err_mm": b, "gap_mm": g}
    for e, c, a, b, g in (
        (0.1, 200.0, 9.53e-13, 9.53e-13, 0.0),
        (0.023, 870.0, 2.36e-12, 2.82e-12, 4.5e-13),
        (0.01, 2.0e3, 2.55e-11, 2.45e-11, 9.1e-13),
        (1e-3, 2.0e4, 1.06e-8, 1.07e-8, 1.2e-10),
        (1e-4, 2.0e5, 9.13e-8, 7.93e-8, 1.2e-8),
        (1e-5, 2.0e6, 7.84e-5, 7.72e-5, 1.2e-6),
        (1e-6, 2.0e7, 3.94e-5, 1.59e-4, 1.2e-4),
    )
)
"""Both tracers against a full trace from the launch at 60 digits: scripts/bench_p0/verify/p0-v-nonseq_03_cause.py and
``_07_cap.py --part a``. They need mpmath, which is not a project dependency, so E6 quotes them."""
SURVEY_FAMILIES = ("axial", "on_surface", "grazing", "chord", "tangent")
SURVEY_BINS = (16, 64, 256)
"""Parts of the bracket search compared on non-exact surfaces, beside the plan's own."""


# ---- rays ---------------------------------------------------------------------


def _target(table: SurfaceTable) -> tuple[Extent, np.ndarray, np.ndarray, object]:
    """Where rays aim: the range of the first surface in sequence, in its frame. A stop aims at its hole, a dummy at its
    non-auto semi-diameter."""
    _, kind, position = table.sequence[0]
    if kind == "probe":
        probe = table.probes[position]
        if probe.surface.semi_diameter > 0.0 and not probe.surface.semi_diameter_auto:
            r = probe.surface.semi_diameter
            return Extent("circ", r, r), probe.rot, probe.origin, probe.surface
        row = table.rows[0]
        return row.extent, row.rot, row.origin, row.surface
    row = table.rows[position]
    if row.extent_rule == "part_disc":
        hole = next(a for a in row.surface.apertures if not a.obscuration)
        return Extent(hole.kind, hole.a, hole.b, hole.dx, hole.dy), row.rot, row.origin, row.surface
    return row.extent, row.rot, row.origin, row.surface


def launch_rays(
    system: LensSystem, table: SurfaceTable, rng: np.random.Generator, *, scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(pos, dir, family)``: global start points and directions around +z, in front of the first surface."""
    extent, rot, origin, surface = _target(table)

    def on_target(rho: np.ndarray, phi: np.ndarray) -> np.ndarray:
        x, y = extent.cx + extent.a * rho * np.cos(phi), extent.cy + extent.b * rho * np.sin(phi)
        z = np.broadcast_to(T._sag_fn(surface.kind)(surface, x, y)[0], x.shape)
        return np.stack([x, y, np.where(np.isfinite(z), z, 0.0)], axis=1) @ rot.T + origin

    def directions(theta_deg: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
        th = np.radians(theta_deg)
        return np.stack([np.sin(th) * np.cos(azimuth), np.sin(th) * np.sin(azimuth), np.cos(th)], axis=1)

    n_az = max(4, round(16 * math.sqrt(scale)))
    fractions = (1e-12, 1e-9, 1e-6, 1e-3, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 0.99999, 1.0 - 1e-12)
    phi_t = np.linspace(0.0, 2.0 * np.pi, n_az, endpoint=False) + 0.1
    rho_grid = np.concatenate([[0.0], np.repeat(fractions, n_az)])
    phi_grid = np.concatenate([[0.0], np.tile(phi_t, len(fractions))])
    pos, dirs, family = [], [], []
    for theta in (0.0, 1e-4, 0.1, 1.0, 5.0, 10.0, 20.0, 30.0, 45.0):
        for azimuth in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
            d = directions(np.full(rho_grid.shape, theta), np.full(rho_grid.shape, azimuth))
            pos.append(on_target(rho_grid, phi_grid) - LAUNCH_MM * d)
            dirs.append(d)
            family.append(np.full(rho_grid.size, 0))

    n = max(200, int(30000 * scale))
    rho, phi = 1.02 * np.sqrt(rng.uniform(0.0, 1.0, n)), rng.uniform(0.0, 2.0 * np.pi, n)
    d = directions(rng.uniform(0.0, 60.0, n), rng.uniform(0.0, 2.0 * np.pi, n))
    pos.append(on_target(rho, phi) - LAUNCH_MM * d)
    dirs.append(d)
    family.append(np.full(n, 1))

    rho_ends = np.linspace(0.05, 1.0, 10)
    rho_ends[-1] = 1.0 - 1e-9  # exactly on the range's edge a ray's route hangs on the last bit (p0-v-nonseq check 15)
    rho_p = np.repeat(rho_ends, n_az)
    phi_p = np.tile(phi_t, 10)
    targets = on_target(rho_p, phi_p)
    for distance in (5.0, 20.0, 100.0, 1000.0):
        for x0, y0 in ((0.0, 0.0), (1.0, 0.0), (0.0, 10.0), (7.0, -7.0)):
            source = rot @ np.array([x0, y0, -distance]) + origin
            d = targets - source
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            pos.append(np.tile(source, (targets.shape[0], 1)))
            dirs.append(d)
            family.append(np.full(targets.shape[0], 2))
    return np.concatenate(pos), np.concatenate(dirs), np.concatenate(family)


# ---- sequential equivalence and comparison ------------------------------------


def sequential_equivalent(table: SurfaceTable, seq) -> tuple[np.ndarray, dict[str, int], np.ndarray, np.ndarray]:
    """``(mask, excluded counts, zero_gap, longest segment)``. Uses ``trace``'s result and the ranges only."""
    n = seq.valid.size
    forward = np.ones(n, dtype=bool)
    in_range = np.ones(n, dtype=bool)
    zero_gap = np.zeros(n, dtype=bool)
    longest = np.zeros(n)
    prev_pos, prev_dir = seq.pos[0], seq.dir[0]
    with np.errstate(invalid="ignore"):
        for k, kind, position in table.sequence:
            t = np.sum((seq.pos[k] - prev_pos) * prev_dir, axis=1)
            forward &= ~(t <= -T_EPS)
            zero_gap |= np.abs(t) <= T_EPS
            longest = np.fmax(longest, np.abs(t))
            if kind == "row":
                row = table.rows[position]
                local = (seq.pos[k] - row.origin) @ row.rot
                in_range &= row.extent.contains(local[:, 0], local[:, 1])
            prev_pos, prev_dir = seq.pos[k], seq.dir[k]
    excluded = {
        reason.name.lower(): int(np.count_nonzero(seq.fail_reason == reason)) for reason in RayFailure if reason
    }
    excluded["virtual_segment"] = int(np.count_nonzero(seq.valid & ~forward))
    excluded["out_of_range"] = int(np.count_nonzero(seq.valid & forward & ~in_range))
    return seq.valid & forward & in_range, excluded, zero_gap, longest


def compare(
    system: LensSystem,
    table: SurfaceTable,
    pos: np.ndarray,
    dirs: np.ndarray,
    glass: GlassProvider,
    *,
    filter_table: SurfaceTable | None = None,
) -> dict:
    """One file at one wavelength. ``filter_table`` decides equivalence when ``table`` carries a planted defect."""
    seq = T.trace(system, RayBundle(pos, dirs, table.wl_um), glass)
    eligible, excluded, zero_gap, longest = sequential_equivalent(filter_table or table, seq)
    tree = trace_nonseq(table, pos, dirs)
    n = eligible.size
    chain = chains(tree, n) if tree.ray.size else None
    n_rows = len(table.rows)
    order_ok = np.ones(n, dtype=bool)
    depth = 0 if chain is None else chain.surface.shape[0]
    if depth < n_rows:
        order_ok[:] = False
    for level in range(depth):
        order_ok &= chain.surface[level] == (level if level < n_rows else -2)
    order_ok &= tree.exited == 1

    live = np.flatnonzero(eligible & order_ok)
    quantities = ("pos", "dir", "opl")
    errors = {
        stat: {name: np.zeros(n) for name in quantities} for stat in ("all", "surfaces", "capped", "a", "below_a")
    }
    worst = {
        stat: {name: {"value": 0.0, "surface": -1, "ray": -1} for name in quantities} for stat in ("all", "capped", "a")
    }

    def record(stat: str, name: str, k: int, value: np.ndarray) -> None:
        errors[stat][name][live] = np.maximum(errors[stat][name][live], value)
        if stat in worst and value.size and value.max() > worst[stat][name]["value"]:
            worst[stat][name] = {"value": float(value.max()), "surface": k, "ray": int(live[np.argmax(value)])}

    removed = np.zeros(n, dtype=bool)
    removed_by_surface = {}
    cos_rows = _row_cos(system, seq)
    running = np.ones(live.size)
    next_row = 1
    comparisons = dropped = 0
    prev_pos, prev_dir, prev_opl = pos[live], dirs[live], np.zeros(live.size)
    seq_start, seq_along = pos[live], dirs[live]  # the segment that leads to a plane, as trace has it
    level = 0
    for k, kind, position in table.sequence if live.size else ():
        for row_k in range(next_row, k + 1):  # a COORDBRK row counts too: trace re-bases there
            running = np.fmin(running, cos_rows[row_k][live])
        next_row = k + 1
        judged = running >= MIN_COS_I
        comparisons += live.size
        dropped += int(np.count_nonzero(~judged))
        far = np.zeros(live.size, dtype=bool)
        if kind == "row":
            here_pos, here_dir, here_opl = chain.pos[level, live], chain.dir[level, live], chain.opl[level, live]
            prev_pos, prev_dir, prev_opl = here_pos, here_dir, here_opl
            seq_start, seq_along = seq.pos[k, live], seq.dir[k, live]
            level += 1
        else:
            probe = table.probes[position]
            here_pos, here_opl, _ = probe_crossing(probe, prev_pos, prev_dir, prev_opl, probe.n_before)
            here_dir = prev_dir
            crossing = np.abs(np.sum((seq.pos[k, live] - seq_start) * seq_along, axis=1))
            far = crossing > CROSSING_CAP_MM
        raw = {
            "pos": np.linalg.norm(here_pos - seq.pos[k, live], axis=1),
            "dir": np.linalg.norm(here_dir - seq.dir[k, live], axis=1),
            "opl": np.abs(here_opl - seq.opl[k, live]),
        }
        new = {
            name: np.where(np.isnan(value), np.inf, value) for name, value in raw.items()
        }  # a crossing the tree lacks
        for name, value in new.items():
            record("all", name, k, value)
            record("capped", name, k, np.where(far, 0.0, value))
            record("a", name, k, np.where(judged, value, 0.0))
            record("below_a", name, k, np.where(judged, 0.0, value))
            if kind == "row":
                record("surfaces", name, k, value)
        if far.any():
            removed[live[far]] = True
            removed_by_surface[f"S{k}"] = {
                "rays": int(np.count_nonzero(far)),
                "crossing_max_mm": float(crossing[far].max()),
                "pos_max_mm": float(new["pos"][far].max()),
                "dir_max": float(new["dir"][far].max()),
                "opl_max_mm": float(new["opl"][far].max()),
            }

    theta = np.degrees(np.arccos(np.clip(dirs[:, 2], -1.0, 1.0)))
    by_angle = {}
    for lo, hi, label in ANGLE_BINS_DEG:
        members = eligible & (theta >= lo) & (theta <= hi) if lo == 0.0 else eligible & (theta > lo) & (theta <= hi)
        counted = members & order_ok
        by_angle[label] = {
            "eligible": int(np.count_nonzero(members)),
            "pos_max": float(errors["all"]["pos"][counted].max(initial=0.0)),
            "dir_max": float(errors["all"]["dir"][counted].max(initial=0.0)),
            "opl_max": float(errors["all"]["opl"][counted].max(initial=0.0)),
        }
    other = ~eligible
    return {
        "wl_um": table.wl_um,
        "rays": n,
        "eligible": int(np.count_nonzero(eligible)),
        "excluded": excluded,
        "zero_gap": int(np.count_nonzero(eligible & zero_gap)),
        "pos_max": float(errors["all"]["pos"].max(initial=0.0)),
        "dir_max": float(errors["all"]["dir"].max(initial=0.0)),
        "opl_max": float(errors["all"]["opl"].max(initial=0.0)),
        "worst": worst["all"],
        "surfaces": {
            "pos_max": float(errors["surfaces"]["pos"].max(initial=0.0)),
            "dir_max": float(errors["surfaces"]["dir"].max(initial=0.0)),
            "opl_max": float(errors["surfaces"]["opl"].max(initial=0.0)),
        },
        "comparisons": comparisons,
        "a": {
            "pos_max": float(errors["a"]["pos"].max(initial=0.0)),
            "dir_max": float(errors["a"]["dir"].max(initial=0.0)),
            "opl_max": float(errors["a"]["opl"].max(initial=0.0)),
            "worst": worst["a"],
            "dropped": dropped,
            "dropped_pos_max": float(errors["below_a"]["pos"].max(initial=0.0)),
            "dropped_dir_max": float(errors["below_a"]["dir"].max(initial=0.0)),
            "dropped_opl_max": float(errors["below_a"]["opl"].max(initial=0.0)),
        },
        "capped": {
            "pos_max": float(errors["capped"]["pos"].max(initial=0.0)),
            "dir_max": float(errors["capped"]["dir"].max(initial=0.0)),
            "opl_max": float(errors["capped"]["opl"].max(initial=0.0)),
            "worst": worst["capped"],
            "rays_removed": int(np.count_nonzero(removed)),
            "removed_by_surface": removed_by_surface,
        },
        "theta_max_deg": float(theta[eligible].max(initial=0.0)),
        "cos_i_min": float(running.min(initial=1.0)),
        "longest_segment_mm": float(longest[eligible].max(initial=0.0)),
        "order_diverged": int(np.count_nonzero(eligible & ~order_ok)),
        "rim_absorbed": int(tree.rim_absorbed[eligible].sum()),
        "medium_mismatch": int(tree.medium_mismatch[eligible].sum()),
        "other_rays": {
            "rays": int(np.count_nonzero(other)),
            "rim_absorbed": int(tree.rim_absorbed[other].sum()),
            "medium_mismatch": int(tree.medium_mismatch[other].sum()),
            "blocked": int(tree.blocked[other].sum()),
            "tir": int(tree.tir[other].sum()),
            "exited": int(tree.exited[other].sum()),
        },
        "by_angle": by_angle,
        "root_stats": dataclasses.asdict(tree.stats),
    }


def _row_cos(system: LensSystem, seq) -> dict[int, np.ndarray]:
    """``|d·N|`` of ``trace``'s incoming ray at each of its rows, COORDBRK and planes included."""
    frames = surface_frames(system)
    out = {}
    for s in system.surfaces[1:]:
        m = np.array(frames[s.index].matrix)
        rot, origin = m[:3, :3], m[:3, 3]
        hit = (seq.pos[s.index] - origin) @ rot
        _, gx, gy = T._sag_fn(s.kind)(s, hit[:, 0], hit[:, 1])
        grad = np.stack([np.broadcast_to(gx, hit[:, 0].shape), np.broadcast_to(gy, hit[:, 0].shape)], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[s.index] = np.abs(np.sum((seq.dir[s.index - 1] @ rot) * T._normals(grad), axis=1))
    return out


# ---- what caused a value above a limit -------------------------------------------


def _exact_crossing(
    probe: Probe, p: np.ndarray, d: np.ndarray, opl: float
) -> tuple[list[decimal.Decimal], decimal.Decimal, decimal.Decimal]:
    """Where the f64 line (p, d) crosses a flat probe, in 60-digit decimals. ``cause_of`` gives it the tree's own last
    segment, so it sees only the last step's rounding: which tracer a gap comes from, not how far either is from the
    truth."""
    with decimal.localcontext(prec=60):
        dec = decimal.Decimal
        normal = [dec(float(v)) for v in probe.rot[:, 2]]
        origin = [dec(float(v)) for v in probe.origin]
        start = [dec(float(v)) for v in p]
        along = [dec(float(v)) for v in d]
        t = sum((o - s) * z for o, s, z in zip(origin, start, normal, strict=True)) / sum(
            v * z for v, z in zip(along, normal, strict=True)
        )
        crossing = [s + t * v for s, v in zip(start, along, strict=True)]
        return crossing, dec(float(opl)) + dec(float(probe.n_before)) * t, t


def _distance(exact: list[decimal.Decimal], approx: np.ndarray) -> float:
    with decimal.localcontext(prec=60):
        return float(max(abs(e - decimal.Decimal(float(a))) for e, a in zip(exact, approx, strict=True)))


def cause_of(system: LensSystem, table: SurfaceTable, pos: np.ndarray, dirs: np.ndarray, glass, worst: dict) -> dict:
    """The facts behind a worst position: the ray, its rows, and both tracers from the same last segment."""
    ray = worst["ray"]
    surface = worst["surface"]
    p, d = pos[[ray]], dirs[[ray]]
    seq = T.trace(system, RayBundle(p, d, table.wl_um), glass)
    frames = surface_frames(system)
    rows = []
    for k in range(1, seq.pos.shape[0]):
        rot = np.array(frames[k].matrix)[:3, :3]
        rows.append(
            {
                "surface": k,
                "kind": system.surfaces[k].kind,
                "t_mm": float(np.dot(seq.pos[k, 0] - seq.pos[k - 1, 0], seq.dir[k - 1, 0])),
                "dz_local": float(seq.dir[k - 1, 0] @ rot[:, 2]),
                "pos": seq.pos[k, 0],
            }
        )
    out = {
        "wl_um": table.wl_um,
        "ray": ray,
        "surface": surface,
        "pos_err_mm": worst["value"],
        "input_theta_deg": float(np.degrees(np.arccos(d[0, 2]))),
        "rows": rows,
    }
    index = next(i for i, entry in enumerate(table.sequence) if entry[0] == surface)
    _, kind, position = table.sequence[index]
    if kind == "probe" and table.probes[position].surface.curv == 0.0:
        chain = chains(trace_nonseq(table, p, d), 1)
        rows_before = [entry[2] for entry in table.sequence[:index] if entry[1] == "row"]
        if rows_before:  # the segment that leads to the probe starts at the last real surface before it
            start, along, opl = (getattr(chain, name)[rows_before[-1]] for name in ("pos", "dir", "opl"))
        else:
            start, along, opl = p, d, np.zeros(1)
        probe = table.probes[position]
        exact, exact_opl, t = _exact_crossing(probe, start[0], along[0], opl[0])
        here_pos, here_opl, _ = probe_crossing(probe, start, along, opl, probe.n_before)
        with decimal.localcontext(prec=60):
            out["same_last_segment"] = {
                "t_mm": float(t),
                "trace_pos_err_mm": _distance(exact, seq.pos[surface, 0]),
                "nonseq_pos_err_mm": _distance(exact, here_pos[0]),
                "trace_opl_err_mm": float(abs(exact_opl - decimal.Decimal(float(seq.opl[surface, 0])))),
                "nonseq_opl_err_mm": float(abs(exact_opl - decimal.Decimal(float(here_opl[0])))),
            }
    return out


def near_parallel_trend(
    glass: GlassProvider, elevations: tuple[float, ...] = tuple(row["elevation_rad"] for row in VERIFIED_TREND)
) -> list:
    """plate_coordbrk20, rays almost parallel to the image plane: how far ``trace`` and the tree part, by elevation.

    Agreement only, in no criterion. How far both are from the truth is in ``VERIFIED_TREND``."""
    system = load_system("plate_coordbrk20.zmx")
    wl = system.wavelengths_um[system.primary_wl_index]
    table = build_table(system, wl, glass)
    out = []
    for elevation in elevations:
        d = np.array([[0.0, -math.cos(elevation), math.sin(elevation)]])
        p = -LAUNCH_MM * d
        seq = T.trace(system, RayBundle(p, d, wl), glass)
        chain = chains(trace_nonseq(table, p, d), 1)
        level = len(table.rows) - 1
        k, _, position = table.sequence[-1]
        probe = table.probes[position]
        here_pos, here_opl, t = probe_crossing(
            probe, chain.pos[level], chain.dir[level], chain.opl[level], probe.n_before
        )
        out.append(
            {
                "elevation_rad": elevation,
                "t_image_mm": float(t[0]),
                "valid": bool(seq.valid[0]),
                "gap_pos_mm": float(np.linalg.norm(here_pos[0] - seq.pos[k, 0])),
                "gap_opl_mm": float(abs(here_opl[0] - seq.opl[k, 0])),
            }
        )
    return out


# ---- missed roots -------------------------------------------------------------


def _survey_rays(row, mode: str, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Local rays of one family. ``chord`` crosses the range sideways; ``tangent`` runs along the surface, lifted by
    1e-5 to 1e-1 mm off it, the family most likely to hold two roots close together."""
    e, s = row.extent, row.surface
    rho, phi = np.sqrt(rng.uniform(0.0, 1.0, n)), rng.uniform(0.0, 2.0 * np.pi, n)
    x, y = e.cx + e.a * rho * np.cos(phi), e.cy + e.b * rho * np.sin(phi)
    z, gx, gy = T._sag_fn(s.kind)(s, x, y)
    z, gx, gy = np.broadcast_to(z, x.shape), np.broadcast_to(gx, x.shape), np.broadcast_to(gy, x.shape)
    z = np.where(np.isfinite(z), z, 0.0)
    if mode == "axial":
        d = np.stack([rng.normal(0.0, 0.05, n), rng.normal(0.0, 0.05, n), np.ones(n)], axis=1)
        p = np.stack([x, y, z - 20.0], axis=1)
    elif mode == "on_surface":
        d = rng.normal(size=(n, 3))
        p = np.stack([x, y, z], axis=1)
    elif mode == "grazing":
        azimuth = rng.uniform(0.0, 2.0 * np.pi, n)
        d = np.stack([np.cos(azimuth), np.sin(azimuth), rng.normal(0.0, 0.02, n)], axis=1)
        span = row.bounds.zmax - row.bounds.zmin
        p = np.stack([x, y, z + rng.uniform(-0.2, 0.2, n) * span + rng.uniform(-0.1, 0.1, n)], axis=1)
    elif mode == "chord":
        azimuth = rng.uniform(0.0, 2.0 * np.pi, n)
        reach = 1.5 * e.bound_radius
        start = np.stack([e.cx + reach * np.cos(azimuth), e.cy + reach * np.sin(azimuth)], axis=1)
        aim = np.stack([x, y, z + rng.normal(0.0, 0.02, n) * e.bound_radius], axis=1)
        p = np.stack([start[:, 0], start[:, 1], z + rng.uniform(-0.1, 0.1, n) * e.bound_radius], axis=1)
        d = aim - p
    elif mode == "tangent":
        finite = np.isfinite(gx) & np.isfinite(gy)
        grad = np.stack([np.where(finite, gx, 0.0), np.where(finite, gy, 0.0)], axis=1)
        normal = T._normals(grad)
        a = rng.normal(size=(n, 3))
        d = a - np.sum(a * normal, axis=1, keepdims=True) * normal
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        lift = 10.0 ** rng.uniform(-5.0, -1.0, n) * rng.choice((-1.0, 1.0), n)
        p = np.stack([x, y, z], axis=1) + lift[:, None] * normal - (1.5 * e.bound_radius) * d
    else:
        raise ValueError(mode)
    return p, d / np.linalg.norm(d, axis=1, keepdims=True)


def _score(reference: list[np.ndarray], t1: np.ndarray, t2: np.ndarray, match_tol: float = 1e-6) -> dict:
    """A reference root (first two of a ray) that the forward roots lack is missed. A forward root the reference lacks
    is a pair closer than the scan's node spacing: reported as ``reference_blind``."""
    rays_with_roots = rays_missing = first_wrong = blind = n_roots = 0
    missed_pairs: list[float] = []
    smallest_pair = math.inf
    for i, ref in enumerate(reference):
        found = np.array([t for t in (t1[i], t2[i]) if np.isfinite(t)])
        n_roots += ref.size
        if ref.size >= 2:
            smallest_pair = min(smallest_pair, float(np.diff(ref).min()))
        if ref.size:
            rays_with_roots += 1
            wanted = ref[:2]
            if any(not (found.size and np.min(np.abs(found - t)) <= match_tol) for t in wanted):
                rays_missing += 1
                if wanted.size == 2:
                    missed_pairs.append(float(wanted[1] - wanted[0]))
            if not found.size or abs(found[0] - ref[0]) > match_tol:
                first_wrong += 1
        blind += sum(1 for t in found if not (ref.size and np.min(np.abs(ref - t)) <= match_tol))
    return {
        "rays_with_roots": rays_with_roots,
        "roots": n_roots,
        "rays_missing_a_root": rays_missing,
        "first_root_wrong": first_wrong,
        "missed_rate": rays_missing / rays_with_roots if rays_with_roots else 0.0,
        "reference_blind": blind,
        "largest_missed_pair_mm": max(missed_pairs, default=0.0),
        "smallest_reference_pair_mm": smallest_pair if math.isfinite(smallest_pair) else None,
    }


def root_survey(
    row, rng: np.random.Generator, *, n_rays: int, n_nodes: int, bins: int | None = None, extremum: bool = True
) -> dict:
    """Each family against ``brute_roots``, by default the prototype's own rule (see ``_score``). On a non-exact surface
    ``plan_rule_missed_rate`` gives the plan's rule, sign changes alone, at each of ``SURVEY_BINS``."""
    out = {}
    exact = T._is_exact_quadric(row.surface)
    no_mono = dataclasses.replace(row.bounds, gmax=math.inf)
    for mode in SURVEY_FAMILIES:
        p, d = _survey_rays(row, mode, rng, n_rays)
        stats = RootStats()
        t1, t2 = forward_roots(row.surface, p, d, row.extent, row.bounds, bins=bins, extremum=extremum, stats=stats)
        stats_plain = RootStats()
        forward_roots(row.surface, p, d, row.extent, no_mono, bins=bins, extremum=extremum, stats=stats_plain)
        reference = brute_roots(row.surface, p, d, row.extent, row.bounds, n_nodes=n_nodes)
        entry = {
            "rays": n_rays,
            **_score(reference, t1, t2),
            "bracket_fraction": stats.bracket_rays / max(stats.rays, 1),
            "bracket_fraction_without_mono": stats_plain.bracket_rays / max(stats_plain.rays, 1),
        }
        if not exact and bins is None:
            entry["plan_rule_missed_rate"] = {}
            for parts in SURVEY_BINS:
                a, b = forward_roots(row.surface, p, d, row.extent, row.bounds, bins=parts, extremum=False)
                entry["plan_rule_missed_rate"][str(parts)] = _score(reference, a, b)["missed_rate"]
        out[mode] = entry
    return out


def self_root_survey(row, rng: np.random.Generator, n: int) -> dict:
    """T_EPS margin (plan line 164, F39): after a hit in a far, rotated pose, how far the surface's own root is."""
    s, e = row.surface, row.extent
    rho, phi = np.sqrt(rng.uniform(0.0, 1.0, n)), rng.uniform(0.0, 2.0 * np.pi, n)
    x, y = e.cx + e.a * rho * np.cos(phi), e.cy + e.b * rho * np.sin(phi)
    z, gx, gy = T._sag_fn(s.kind)(s, x, y)
    z, gx, gy = np.broadcast_to(z, x.shape), np.broadcast_to(gx, x.shape), np.broadcast_to(gy, x.shape)
    keep = np.isfinite(z) & np.isfinite(gx) & np.isfinite(gy)
    x, y, z, gx, gy = x[keep], y[keep], z[keep], gx[keep], gy[keep]
    normal = T._normals(np.stack([gx, gy], axis=1))
    a = rng.normal(size=(x.size, 3))
    tangent = a - np.sum(a * normal, axis=1, keepdims=True) * normal
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    cos_i = 10.0 ** rng.uniform(-7.0, 0.0, x.size)
    d = tangent * np.sqrt(1.0 - cos_i * cos_i)[:, None] + normal * cos_i[:, None]
    start = np.stack([x, y, z], axis=1) - d
    first = forward_hits(s, start, d, None, None, t_min=0.0)
    column = np.nanargmin(np.abs(np.nan_to_num(first.t, nan=np.inf) - 1.0), axis=1)  # the root of the point aimed at
    t_aim = first.t[np.arange(x.size), column]
    hit_aim = first.hit[np.arange(x.size), column]
    ok = np.abs(t_aim - 1.0) < 1e-3
    angle_y, angle_x = math.radians(47.0), math.radians(33.0)
    cy, sy, cx, sx = math.cos(angle_y), math.sin(angle_y), math.cos(angle_x), math.sin(angle_x)
    pose = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]) @ np.array(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]
    )
    offset = np.array([500.0, -400.0, 300.0])
    hit_back = ((hit_aim[ok] @ pose.T + offset) - offset) @ pose
    d_back = (d[ok] @ pose.T) @ pose
    again = forward_hits(s, hit_back, d_back, None, None, t_min=-0.5)
    nearest = np.min(np.abs(np.nan_to_num(again.t, nan=np.inf)), axis=1)
    cos_ok = cos_i[ok]
    bins = {}
    for lo, hi, label in ((1e-3, 1.1, "cos_ge_1e-3"), (1e-5, 1e-3, "cos_1e-5_1e-3"), (0.0, 1e-5, "cos_lt_1e-5")):
        values = nearest[(cos_ok >= lo) & (cos_ok < hi)]
        values = values[np.isfinite(values)]
        bins[label] = {
            "rays": int(values.size),
            "self_root_max_mm": float(values.max(initial=0.0)),
            "beyond_t_eps": int(np.count_nonzero(values > T_EPS)),
        }
    return bins


# ---- positive tests of plan line 163 and planted defects ---------------------------


def la1131_side_exit(table: SurfaceTable) -> RayTree:
    """Enters S1 near the rim, steeply outward: it leaves the side before it reaches the flat back in range."""
    theta = math.radians(45.0)
    s = table.rows[0].surface
    y = 12.6
    z = float(T._sag_fn(s.kind)(s, np.array([0.0]), np.array([y]))[0][0])
    d = np.array([[0.0, math.sin(theta), math.cos(theta)]])
    return trace_nonseq(table, np.array([[0.0, y, z]]) - 20.0 * d, d)


def ps810a_rays() -> tuple[np.ndarray, np.ndarray]:
    """Parallel rays from the wedge's axis to just inside the front range, in both y directions."""
    y = np.concatenate([np.linspace(-12.69, 12.69, 401), [12.699, -12.699, 12.6999, -12.6999]])
    return np.stack([np.zeros(y.size), y, np.full(y.size, -20.0)], axis=1), np.tile([0.0, 0.0, 1.0], (y.size, 1))


def biconcave_lens() -> LensSystem:
    """Synthetic: no biconcave copy exists in ``tests/data/zmx``. Rims 2.68 mm outside the vertices."""
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(
                1, curv=-0.05, thickness=2.0, glass_name="N-BK7", semi_diameter=10.0, semi_diameter_auto=False
            ),
            make_surface(2, curv=0.05, thickness=50.0, semi_diameter=10.0, semi_diameter_auto=False),
            make_surface(3),
        ],
        gcat=("SCHOTT",),
    )


def biconcave_side_entry(table: SurfaceTable) -> RayTree:
    """A ray in air crosses the side, which has no wall, and meets S1 from its glass side (plan line 163: re-entry)."""
    d = np.array([[0.0, -0.995, -0.1]])
    d /= np.linalg.norm(d)
    return trace_nonseq(table, np.array([[0.0, 25.0, 0.5]]), d)


def wide_beam_22_155(table: SurfaceTable) -> RayTree:
    """Plan line 158: a collimated beam out to 3.5 mm, past the 2.7 mm range."""
    rng = np.random.default_rng(11)
    n = 2000
    rho, phi = 3.5 * np.sqrt(rng.uniform(0.0, 1.0, n)), rng.uniform(0.0, 2.0 * np.pi, n)
    p = np.stack([rho * np.cos(phi), rho * np.sin(phi), np.full(n, -10.0)], axis=1)
    return trace_nonseq(table, p, np.tile([0.0, 0.0, 1.0], (n, 1)))


def positive_tests(glass: GlassProvider) -> list[dict]:
    """The counters must fire where the plan says, with the same code E6 measures."""
    out = []
    la = load_system("LA1131.zmx")
    table = build_table(la, la.wavelengths_um[la.primary_wl_index], glass)
    tree = la1131_side_exit(table)
    out.append(
        {
            "name": "양성: LA1131 옆으로 나가는 광선",
            "expected": "rim_absorbed = 1, medium_mismatch = 0",
            "observed": f"rim_absorbed = {int(tree.rim_absorbed[0])}, medium_mismatch = {int(tree.medium_mismatch[0])}",
            "ok": int(tree.rim_absorbed[0]) == 1 and int(tree.medium_mismatch[0]) == 0,
        }
    )
    ps = load_system("PS810-A.zmx")
    table = build_table(ps, ps.wavelengths_um[ps.primary_wl_index], glass)
    pos, dirs = ps810a_rays()
    tree = trace_nonseq(table, pos, dirs)
    seq = T.trace(ps, RayBundle(pos, dirs, table.wl_um), glass)
    back = (seq.fail_reason == RayFailure.VIGNETTED) & (seq.fail_surface == 3)
    out.append(
        {
            "name": "양성: PS810-A 뒷면 범위 밖",
            "expected": "rim_absorbed > 0, trace가 S3에서 막는 광선과 같은 집합",
            "observed": f"rim_absorbed = {int(tree.rim_absorbed.sum())}, trace S3 VIGNETTED = {int(back.sum())}",
            "ok": int(back.sum()) > 0 and bool(np.array_equal(tree.rim_absorbed > 0, back)),
        }
    )
    table = build_table(biconcave_lens(), 0.5876, glass)
    tree = biconcave_side_entry(table)
    out.append(
        {
            "name": "양성: 양오목 렌즈 재진입",
            "expected": "medium_mismatch = 1, rim_absorbed = 0",
            "observed": f"medium_mismatch = {int(tree.medium_mismatch[0])}, rim_absorbed = {int(tree.rim_absorbed[0])}",
            "ok": int(tree.medium_mismatch[0]) == 1 and int(tree.rim_absorbed[0]) == 0,
        }
    )
    lens = load_system("22-155.zmx")
    table = build_table(lens, lens.wavelengths_um[lens.primary_wl_index], glass)
    tree = wide_beam_22_155(table)
    lost = tree.rim_absorbed.sum() + tree.medium_mismatch.sum() + tree.blocked.sum()
    power = float(tree.exit_power.sum())
    beside = int(np.count_nonzero(~np.isin(np.arange(tree.exit_power.size), tree.ray)))
    out.append(
        {
            "name": "규칙: 22-155에 2.7 mm보다 넓은 빔",
            "expected": "전력 손실 0, 범위 밖 광선은 렌즈 옆으로 통과",
            "observed": f"흡수 {int(lost)}, 나간 전력 {power:.6g}/{tree.exit_power.size}, 렌즈 옆 통과 {beside}",
            "ok": int(lost) == 0 and power == tree.exit_power.size and beside > 0,
        }
    )
    return out


def planted_defects(glass: GlassProvider, *, scale: float = 0.1) -> list[dict]:
    """Each defect is planted in a table; the estimator that should catch it must pass its limit."""
    system = load_system("LA1131.zmx")
    wl = system.wavelengths_um[system.primary_wl_index]
    table = build_table(system, wl, glass)
    pos, dirs, _ = launch_rays(system, table, np.random.default_rng(21), scale=scale)

    def planted(row_index: int, **changes) -> SurfaceTable:
        rows = list(table.rows)
        rows[row_index] = dataclasses.replace(rows[row_index], **changes)
        return dataclasses.replace(table, rows=tuple(rows))

    def check(defect: SurfaceTable) -> dict:
        return compare(system, defect, pos, dirs, glass, filter_table=table)

    out = []
    case = check(planted(1, origin=table.rows[1].origin + np.array([0.0, 0.0, 1e-8])))
    out.append(
        {
            "name": "심은 결함: LA1131 S2 꼭짓점 1e-8 mm 이동",
            "expected": f"A에서 위치 오차 > {LIMIT_POS_MM:g} mm",
            "observed": f"위치 {case['a']['pos_max']:.3g} mm, OPL {case['a']['opl_max']:.3g} mm",
            "ok": case["a"]["pos_max"] > LIMIT_POS_MM,
        }
    )
    case = check(planted(1, origin=table.rows[1].origin + np.array([0.0, 0.0, 2e-6])))
    out.append(
        {
            "name": "심은 결함: LA1131 S2 꼭짓점 2e-6 mm 이동",
            "expected": f"전체 비교에서 위치 오차 > {RECOVERY_MAX_MM:g} mm",
            "observed": f"위치 {case['pos_max']:.3g} mm",
            "ok": case["pos_max"] > RECOVERY_MAX_MM,
        }
    )
    image = table.probes[-1]
    moved_image = dataclasses.replace(image, origin=image.origin + np.array([0.0, 0.0, 1e-8]))
    case = check(dataclasses.replace(table, probes=(*table.probes[:-1], moved_image)))
    out.append(
        {
            "name": "심은 결함: LA1131 이미지 면 1e-8 mm 이동",
            "expected": f"A에서 위치 오차 > {LIMIT_POS_MM:g} mm, 실제 면은 0",
            "observed": f"위치 {case['a']['pos_max']:.3g} mm, 실제 면 {case['surfaces']['pos_max']:.3g} mm",
            "ok": case["a"]["pos_max"] > LIMIT_POS_MM and case["surfaces"]["pos_max"] <= LIMIT_POS_MM,
        }
    )
    dn = 1e-9
    both = dataclasses.replace(
        table,
        rows=(
            dataclasses.replace(table.rows[0], n_after=table.rows[0].n_after + dn),
            dataclasses.replace(table.rows[1], n_before=table.rows[1].n_before + dn),
        ),
    )
    case = check(both)
    out.append(
        {
            "name": "심은 결함: LA1131 유리 굴절률 1e-9 변경",
            "expected": f"방향 오차 > {LIMIT_DIR:g}, OPL 오차 > {LIMIT_OPL_MM:g} mm",
            "observed": f"방향 {case['dir_max']:.3g}, OPL {case['opl_max']:.3g} mm",
            "ok": case["dir_max"] > LIMIT_DIR and case["opl_max"] > LIMIT_OPL_MM,
        }
    )
    case = check(planted(0, n_after=table.rows[0].n_after + dn))
    out.append(
        {
            "name": "심은 결함: 유리 구간의 한쪽 면만 굴절률 변경",
            "expected": "medium_mismatch > 0",
            "observed": f"medium_mismatch = {case['medium_mismatch']}",
            "ok": case["medium_mismatch"] > 0,
        }
    )
    case = check(planted(1, extent=Extent("circ", 5.0, 5.0)))
    out.append(
        {
            "name": "심은 결함: LA1131 S2 범위를 5 mm로 축소",
            "expected": "rim_absorbed > 0, 순서 불일치 > 0",
            "observed": f"rim_absorbed = {case['rim_absorbed']}, 순서 불일치 = {case['order_diverged']}",
            "ok": case["rim_absorbed"] > 0 and case["order_diverged"] > 0,
        }
    )
    row = table.rows[1]
    case = check(planted(1, n_before=row.n_after, n_after=row.n_before))
    out.append(
        {
            "name": "심은 결함: LA1131 S2의 앞뒤 매질 뒤바꿈",
            "expected": "medium_mismatch > 0",
            "observed": f"medium_mismatch = {case['medium_mismatch']}",
            "ok": case["medium_mismatch"] > 0,
        }
    )
    kept = nonseq.T_EPS
    nonseq.T_EPS = 0.0
    try:
        case = check(table)
    finally:
        nonseq.T_EPS = kept
    out.append(
        {
            "name": "심은 결함: T_EPS = 0 (방금 맞힌 면을 빼지 않음)",
            "expected": "순서 불일치 > 0",
            "observed": f"순서 불일치 = {case['order_diverged']}, medium_mismatch = {case['medium_mismatch']}",
            "ok": case["order_diverged"] > 0,
        }
    )
    ax = load_system("AX2510-A.zmx")
    ax_table = build_table(ax, ax.wavelengths_um[ax.primary_wl_index], glass)
    n_rays = max(200, int(20000 * scale))
    with_bins = root_survey(ax_table.rows[1], np.random.default_rng(22), n_rays=n_rays, n_nodes=4001)["chord"]
    one_bin = root_survey(
        ax_table.rows[1], np.random.default_rng(22), n_rays=n_rays, n_nodes=4001, bins=1, extremum=False
    )["chord"]
    out.append(
        {
            "name": "심은 결함: AX2510-A 보조 탐색 1등분, 극값 탐색 없음",
            "expected": "놓친 비율이 늘어남",
            "observed": f"시제품 규칙 {with_bins['missed_rate']:.4g}, 심은 결함 {one_bin['missed_rate']:.4g}",
            "ok": one_bin["missed_rate"] > with_bins["missed_rate"],
        }
    )
    return out


# ---- the experiment -------------------------------------------------------------


def load_system(name: str) -> LensSystem:
    result = load_zmx(common.zmx_path(name))
    if not result.ok:
        raise ValueError(f"{name}: {result.message}")
    return result.system


def loadable_files() -> tuple[list[str], dict[str, str]]:
    """The manifest's lines that ``load_zmx`` accepts, and the rejected ones with their reason."""
    with open(common.ZMX_DIR / "MANIFEST.csv", encoding="utf-8", newline="") as fh:
        names = [row["file"] for row in csv.DictReader(fh)]
    ok, rejected = [], {}
    for name in names:
        result = load_zmx(common.zmx_path(name))
        if result.ok:
            ok.append(name)
        else:
            rejected[name] = result.message
    return ok, rejected


def seed_of(name: str) -> int:
    """A stable seed per file (``hash`` differs per process)."""
    return int(common.param_hash(name)[:8], 16)


def measure_file(name: str, glass: GlassProvider, ckpt, *, scale: float, n_survey: int, n_nodes: int) -> dict:
    system = load_system(name)
    cases = []
    causes = []
    for wl in system.wavelengths_um:
        key = {"rev": REV_COMPARE, "kind": "compare", "file": name, "wl": wl, "scale": scale}
        entry = ckpt.get(key)
        if entry is None:
            table = build_table(system, wl, glass)
            pos, dirs, _ = launch_rays(system, table, np.random.default_rng(seed_of(name)), scale=scale)
            case = compare(system, table, pos, dirs, glass)
            found = [
                cause_of(system, table, pos, dirs, glass, stat["worst"]["pos"])
                for stat in (case, case["a"])
                if stat["pos_max"] > LIMIT_POS_MM or stat["opl_max"] > LIMIT_OPL_MM or stat["dir_max"] > LIMIT_DIR
            ]
            entry = ckpt.put(key, {"case": case, "causes": found})
        cases.append(entry["case"])
        causes.extend(entry["causes"])

    table = build_table(system, system.wavelengths_um[system.primary_wl_index], glass)
    roots = {}
    self_roots = {}
    for row in table.rows:
        k = row.surface.index
        exact = T._is_exact_quadric(row.surface)
        n_rays, nodes = (n_survey, n_nodes) if exact else (10 * n_survey, 4 * n_nodes)
        key = {"rev": REV_ROOTS, "kind": "roots", "file": name, "surface": k, "n": n_rays, "nodes": nodes}
        survey = ckpt.get(key)
        if survey is None:
            rng = np.random.default_rng(seed_of(name) + k)
            survey = ckpt.put(
                key,
                {
                    "kind": row.surface.kind,
                    "exact_quadric": exact,
                    "bins": 0 if exact else (BINS_ODDASPHE if row.surface.kind == "ODDASPHE" else BINS),
                    "nodes": nodes,
                    "families": root_survey(row, rng, n_rays=n_rays, n_nodes=nodes),
                    "self_root": self_root_survey(row, rng, 5 * n_survey),
                },
            )
        roots[f"S{k}"] = {key: survey[key] for key in ("kind", "exact_quadric", "bins", "nodes")} | survey["families"]
        self_roots[f"S{k}"] = survey["self_root"]
    return {
        "file": name,
        "cases": cases,
        "causes": causes,
        "table": [
            {
                "surface": r.surface.index,
                "kind": r.surface.kind,
                "rule": r.extent_rule,
                "extent": dataclasses.asdict(r.extent),
                "section": r.section,
                "chief_sign": r.chief_sign,
            }
            for r in table.rows
        ],
        "probes": [p.surface.index for p in table.probes],
        "roots": roots,
        "self_root": self_roots,
    }


def speed_of_file(name: str, glass: GlassProvider, rec, *, n: int, repeats: int) -> dict:
    """Rays per second on sequentially-equivalent rays and on the whole family, ``trace`` beside it. Provisional."""
    system = load_system(name)
    wl = system.wavelengths_um[system.primary_wl_index]
    table = build_table(system, wl, glass)
    pos, dirs, _ = launch_rays(system, table, np.random.default_rng(seed_of(name)), scale=max(1.0, n / 30000.0))
    seq = T.trace(system, RayBundle(pos, dirs, wl), glass)
    eligible = sequential_equivalent(table, seq)[0]
    picks = {"equivalent": np.resize(np.flatnonzero(eligible), n), "all": np.resize(np.arange(pos.shape[0]), n)}
    out = {}
    for label, pick in picks.items():
        p, d = pos[pick], dirs[pick]
        ns_ms, seq_ms = [], []
        stats = RootStats()
        for _ in range(repeats):
            before = len(rec.samples_ms)
            with rec.sample():
                tree = trace_nonseq(table, p, d)
            ns_ms.append(rec.samples_ms[before])
            stats = tree.stats
            start = time.perf_counter()
            T.trace(system, RayBundle(p, d, wl), glass)
            seq_ms.append((time.perf_counter() - start) * 1e3)
        out[label] = {
            "rays": n,
            "nonseq_ms": ns_ms,
            "seq_ms": seq_ms,
            "nonseq_rays_per_s": n / (min(ns_ms) * 1e-3),
            "seq_rays_per_s": n / (min(seq_ms) * 1e-3),
            "bracket_fraction": stats.bracket_rays / max(stats.rays, 1),
        }
    return out


def summarize(file_result: dict) -> dict:
    """One row of the per-file report."""
    cases = file_result["cases"]
    missed = {
        f"{s} {mode}": survey[mode]["missed_rate"]
        for s, survey in file_result["roots"].items()
        for mode in SURVEY_FAMILIES
    }
    excluded: dict[str, int] = {}
    for case in cases:
        for key, value in case["excluded"].items():
            excluded[key] = excluded.get(key, 0) + value
    worst_missed = max(missed, key=missed.get)
    return {
        "file": file_result["file"],
        "wavelengths": [c["wl_um"] for c in cases],
        "rays": sum(c["rays"] for c in cases),
        "eligible": sum(c["eligible"] for c in cases),
        "eligible_by_angle": {
            label: sum(c["by_angle"][label]["eligible"] for c in cases) for _, _, label in ANGLE_BINS_DEG
        },
        "theta_max_deg": max(c["theta_max_deg"] for c in cases),
        "cos_i_min": min(c["cos_i_min"] for c in cases),
        "longest_segment_mm": max(c["longest_segment_mm"] for c in cases),
        "zero_gap": sum(c["zero_gap"] for c in cases),
        "excluded": excluded,
        "pos_max_mm": max(c["pos_max"] for c in cases),
        "dir_max": max(c["dir_max"] for c in cases),
        "opl_max_mm": max(c["opl_max"] for c in cases),
        "surfaces_pos_max_mm": max(c["surfaces"]["pos_max"] for c in cases),
        "surfaces_opl_max_mm": max(c["surfaces"]["opl_max"] for c in cases),
        "comparisons": sum(c["comparisons"] for c in cases),
        "a_pos_max_mm": max(c["a"]["pos_max"] for c in cases),
        "a_dir_max": max(c["a"]["dir_max"] for c in cases),
        "a_opl_max_mm": max(c["a"]["opl_max"] for c in cases),
        "a_dropped": sum(c["a"]["dropped"] for c in cases),
        "a_dropped_pos_max_mm": max(c["a"]["dropped_pos_max"] for c in cases),
        "a_dropped_dir_max": max(c["a"]["dropped_dir_max"] for c in cases),
        "a_dropped_opl_max_mm": max(c["a"]["dropped_opl_max"] for c in cases),
        "capped_pos_max_mm": max(c["capped"]["pos_max"] for c in cases),
        "capped_dir_max": max(c["capped"]["dir_max"] for c in cases),
        "capped_opl_max_mm": max(c["capped"]["opl_max"] for c in cases),
        "cap_rays_removed": sum(c["capped"]["rays_removed"] for c in cases),
        "cap_removed_by_surface": _merged_removals(cases),
        "rim_absorbed": sum(c["rim_absorbed"] for c in cases),
        "medium_mismatch": sum(c["medium_mismatch"] for c in cases),
        "order_diverged": sum(c["order_diverged"] for c in cases),
        "missed_root_rate_worst": missed[worst_missed],
        "missed_root_worst_case": worst_missed,
        "missed_root_plan_rule_worst": max(
            (
                survey[mode]["plan_rule_missed_rate"][str(survey["bins"])]
                for survey in file_result["roots"].values()
                for mode in SURVEY_FAMILIES
                if "plan_rule_missed_rate" in survey[mode]
            ),
            default=0.0,
        ),
        "missed_root_sequential": max(rate for key, rate in missed.items() if key.endswith(" axial")),
        "missed_root_plan_rule_sequential": max(
            (
                survey["axial"]["plan_rule_missed_rate"][str(survey["bins"])]
                for survey in file_result["roots"].values()
                if "plan_rule_missed_rate" in survey["axial"]
            ),
            default=0.0,
        ),
    }


def _merged_removals(cases: list[dict]) -> dict:
    """What the cap removed per surface over a file's wavelengths: rays added up, the worst values kept."""
    out: dict[str, dict] = {}
    for case in cases:
        for surface, entry in case["capped"]["removed_by_surface"].items():
            slot = out.setdefault(surface, {key: 0 if key == "rays" else 0.0 for key in entry})
            slot["rays"] += entry["rays"]
            for key in entry.keys() - {"rays"}:
                slot[key] = max(slot[key], entry[key])
    return out


def verdict_of(
    criteria: list[common.Criterion], b_pos: float, b_opl: float, counters_clean: bool
) -> tuple[str, list[str]]:
    """Plan line 410: pass, or B (limit = measured × 2, within 1e-6 mm) with both counters at 0; else the user."""
    if all(c.passed for c in criteria):
        return "합격", []
    if counters_clean and b_pos <= RECOVERY_MAX_MM and b_opl <= RECOVERY_MAX_MM:
        recovery = [
            f"plan 410 복구(B): 파일별 원인 기록(notes_ko), 상한 = 측정 × 2: 위치 {b_pos:.3g} mm, OPL {b_opl:.3g} mm. "
            "보고서에 항상 표시",
            "AC-25 gate는 G0에서 사용자 결정: C(제안, ac25.min_cos_i + 상한) 또는 B(ac25.option_b_*). "
            "C는 row 문구에 그대로 있지 않다",
        ]
        over = [c.name for c in criteria if c.name.endswith(GATE_A) and not c.passed]
        if over:
            recovery.append(f"A의 상한을 넘는 값: {', '.join(over)}")
        return "복구", recovery
    return "사용자 보고", []


def cause_notes(causes: dict[str, list[dict]], trend: list[dict]) -> list[str]:
    """Plan line 410 asks for the cause per file. The difference between the tracers is measured here; how far both are
    from the truth comes from ``VERIFIED_*``."""
    notes = []
    for file, entries in causes.items():
        for cause in entries:
            segment = cause.get("same_last_segment")
            head = f"{file} ({cause['wl_um']} µm) S{cause['surface']}, 광선 {cause['ray']}"
            if segment is None:
                notes.append(f"{head}: 두 추적기 차이 {cause['pos_err_mm']:.3g} mm, 원인 미규명")
                continue
            text = (
                f"{head} 원인: 광축에서 {cause['input_theta_deg']:.2f}°, S{cause['surface']}까지 "
                f"{segment['t_mm']:.3g} mm, 두 추적기 차이 {cause['pos_err_mm']:.3g} mm. 같은 마지막 구간에서 출발하면 "
                f"trace {segment['trace_pos_err_mm']:.3g} mm, 비순차 {segment['nonseq_pos_err_mm']:.3g} mm이므로 "
                "차이는 trace의 먼 COORDBRK 재기준에서 온다."
            )
            verified = VERIFIED_FAR_RAY
            if file == verified["file"] and cause["ray"] == verified["ray"]:
                text += (
                    f" 이 값들은 절대 오차가 아니다. 발사점부터 60자리로 추적하면({verified['source']}) "
                    f"trace {verified['trace_pos_err_mm']:g} mm, 비순차 {verified['nonseq_pos_err_mm']:g} mm이고 "
                    f"둘의 차이는 {verified['gap_mm']:g} mm다. 공통 2.3e-7 mm는 두 추적기가 bit까지 공유해 "
                    "E6에 보이지 않는다."
                )
            notes.append(text)
    rows = " / ".join(
        f"{row['elevation_rad']:g} rad: trace {row['trace_pos_err_mm']:g}, 비순차 {row['nonseq_pos_err_mm']:g}, "
        f"차이 {row['gap_mm']:g} (이 실행 {own['gap_pos_mm']:.2g})"
        for row, own in zip(VERIFIED_TREND, trend, strict=True)
    )
    notes.append(
        f"이미지 면과 거의 나란한 광선(plate_coordbrk20, 판정 미반영), 발사점부터 60자리 대비 mm(p0-v-nonseq check 07 "
        f"--part a): {rows}. 비순차도 정확값에서 멀어진다. 1e-5 rad부터 두 추적기 차이가 복구 한도 "
        f"{RECOVERY_MAX_MM:g} mm를 넘으므로 이런 광선이 표본에 들어오면 B는 판정이 바뀐다."
    )
    return notes


def _timing_only() -> bool:
    """The lead's drain times; the accuracy runs are not repeated there (plan line 416)."""
    return common.official()


def main() -> None:
    glass = default_glass_provider()
    names, rejected = loadable_files()
    if common.quick():
        scale, n_survey, n_nodes, n_speed, repeats = 0.05, 60, 1001, 5000, 2
    else:
        scale, n_survey, n_nodes, n_speed, repeats = 1.0, 1000, 5001, 50000, 3
    ckpt = common.checkpoint(EXP)

    previous = common.read_result(EXP) if _timing_only() else None
    if previous is None:
        with common.cpu_slots(1):
            results = []
            for name in names:
                started = time.perf_counter()
                results.append(measure_file(name, glass, ckpt, scale=scale, n_survey=n_survey, n_nodes=n_nodes))
                print(f"{name}: {time.perf_counter() - started:.1f} s", flush=True)
            controls = positive_tests(glass) + planted_defects(glass, scale=0.02 if common.quick() else 0.1)
            trend = near_parallel_trend(glass)

    with common.timed_section() as rec:
        with common.cpu_slots(1):
            speeds = {name: speed_of_file(name, glass, rec, n=n_speed, repeats=repeats) for name in names}
    speed_rows = {
        name: {
            "nonseq_rays_per_s_equivalent": s["equivalent"]["nonseq_rays_per_s"],
            "seq_rays_per_s_equivalent": s["equivalent"]["seq_rays_per_s"],
            "nonseq_rays_per_s_all": s["all"]["nonseq_rays_per_s"],
            "seq_rays_per_s_all": s["all"]["seq_rays_per_s"],
            "bracket_fraction_all": s["all"]["bracket_fraction"],
        }
        for name, s in speeds.items()
    }
    timing = rec.timing(
        samples_ms=speeds[names[0]]["equivalent"]["nonseq_ms"],
        sample_file=names[0],
        rays_per_sample=n_speed,
        per_file=speed_rows,
    )

    if previous is not None:
        common.write_result(
            EXP,
            previous["verdict"],
            previous["summary_ko"],
            [
                common.Criterion(c["name"], c["value"], c["limit"], c["op"], c["case"], c["unit"], c["note"])
                for c in previous["criteria"]
            ],
            recovery=previous["recovery"],
            proposals=previous["proposals"],
            negative_controls=previous["negative_controls"],
            checked_range=previous["checked_range"],
            timing=timing,
            params=previous["params"],
            notes_ko=previous["notes_ko"],
        )
        return

    rows = [summarize(r) for r in results]
    for row in rows:
        row["speed"] = speed_rows[row["file"]]
    common.write_detail(EXP, {"files": results, "speed": speeds, "rejected": rejected})

    worst = {
        key: max(rows, key=lambda r: r[key])
        for key in (
            "pos_max_mm",
            "dir_max",
            "opl_max_mm",
            "a_pos_max_mm",
            "a_dir_max",
            "a_opl_max_mm",
            "capped_pos_max_mm",
            "rim_absorbed",
            "medium_mismatch",
            "order_diverged",
        )
    }
    fewest = min(rows, key=lambda r: r["eligible"])
    worst_pos = worst["pos_max_mm"]["pos_max_mm"]
    worst_dir = worst["dir_max"]["dir_max"]
    worst_opl = worst["opl_max_mm"]["opl_max_mm"]
    a_pos = worst["a_pos_max_mm"]["a_pos_max_mm"]
    a_dir = worst["a_dir_max"]["a_dir_max"]
    a_opl = worst["a_opl_max_mm"]["a_opl_max_mm"]

    def proposal(measured: float, limit: float) -> float:
        return limit if measured <= limit else 2.0 * measured

    b_pos = proposal(worst_pos, LIMIT_POS_MM)
    b_dir = proposal(worst_dir, LIMIT_DIR)
    b_opl = proposal(worst_opl, LIMIT_OPL_MM)
    row_note = "전체 비교, plan 410 표 그대로"
    a_note = "제안(C의 앞 단): 그 행까지 모든 행의 cos i가 문턱 이상인 비교만. row 문구에는 없다"
    ceiling_note = "전체 비교, plan 410의 1e-6 mm(C의 뒤 단)"
    criteria = [
        common.Criterion("로드 가능한 사본 수", len(names), EXPECTED_FILES, "==", note="plan 410"),
        common.Criterion(
            "위치 오차", worst_pos, LIMIT_POS_MM, "<=", case=worst["pos_max_mm"]["file"], unit="mm", note=row_note
        ),
        common.Criterion("방향 오차", worst_dir, LIMIT_DIR, "<=", case=worst["dir_max"]["file"], note=row_note),
        common.Criterion(
            "OPL 오차", worst_opl, LIMIT_OPL_MM, "<=", case=worst["opl_max_mm"]["file"], unit="mm", note=row_note
        ),
        common.Criterion(
            f"위치 오차, {GATE_A}",
            a_pos,
            LIMIT_POS_MM,
            "<=",
            case=worst["a_pos_max_mm"]["file"],
            unit="mm",
            note=a_note,
        ),
        common.Criterion(f"방향 오차, {GATE_A}", a_dir, LIMIT_DIR, "<=", case=worst["a_dir_max"]["file"], note=a_note),
        common.Criterion(
            f"OPL 오차, {GATE_A}",
            a_opl,
            LIMIT_OPL_MM,
            "<=",
            case=worst["a_opl_max_mm"]["file"],
            unit="mm",
            note=a_note,
        ),
        common.Criterion(
            "위치 오차, 상한",
            worst_pos,
            RECOVERY_MAX_MM,
            "<=",
            case=worst["pos_max_mm"]["file"],
            unit="mm",
            note=ceiling_note,
        ),
        common.Criterion(
            "OPL 오차, 상한",
            worst_opl,
            RECOVERY_MAX_MM,
            "<=",
            case=worst["opl_max_mm"]["file"],
            unit="mm",
            note=ceiling_note,
        ),
        common.Criterion(
            "방향 오차, C의 상한",
            worst_dir,
            CEILING_DIR,
            "<=",
            case=worst["dir_max"]["file"],
            note="전체 비교. p0-v-nonseq §3의 2 ulp 바닥 9.0e-11 × 2. row에는 없다",
        ),
        common.Criterion(
            "B 상한(측정 × 2), 위치", b_pos, RECOVERY_MAX_MM, "<=", unit="mm", note="plan 410 복구: 1e-6 mm 이내"
        ),
        common.Criterion(
            "B 상한(측정 × 2), OPL", b_opl, RECOVERY_MAX_MM, "<=", unit="mm", note="plan 410 복구: 1e-6 mm 이내"
        ),
        common.Criterion(
            "rim_absorbed", worst["rim_absorbed"]["rim_absorbed"], 0, "==", case=worst["rim_absorbed"]["file"]
        ),
        common.Criterion(
            "medium_mismatch",
            worst["medium_mismatch"]["medium_mismatch"],
            0,
            "==",
            case=worst["medium_mismatch"]["file"],
        ),
        common.Criterion(
            "경로 순서 불일치",
            worst["order_diverged"]["order_diverged"],
            0,
            "==",
            case=worst["order_diverged"]["file"],
            note="plan 410의 표에는 없다. 등가 광선이 다른 면을 지나면 위치 비교가 뜻을 잃으므로 함께 건다",
        ),
        common.Criterion(
            "파일별 최소 등가 광선 수",
            fewest["eligible"],
            MIN_ELIGIBLE,
            ">=",
            case=fewest["file"],
            note="빈 비교 방지. plan에 없는 하한",
        ),
    ]
    clean = all(worst[key][key] == 0 for key in ("rim_absorbed", "medium_mismatch", "order_diverged"))
    clean = clean and len(names) == EXPECTED_FILES and fewest["eligible"] >= MIN_ELIGIBLE  # only an error can recover
    verdict, recovery = verdict_of(criteria, b_pos, b_opl, clean)

    missed_rows = {}
    for r in results:
        for surface, survey in r["roots"].items():
            for mode in SURVEY_FAMILIES:
                entry = survey[mode]
                missed_rows[f"{r['file']} {surface} {mode}"] = {
                    "kind": survey["kind"],
                    "exact_quadric": survey["exact_quadric"],
                    "bins": survey["bins"],
                    "nodes": survey["nodes"],
                    "rays": entry["rays"],
                    "rate": entry["missed_rate"],
                    "first_root_wrong": entry["first_root_wrong"],
                    "rays_with_roots": entry["rays_with_roots"],
                    "largest_missed_pair_mm": entry["largest_missed_pair_mm"],
                    "smallest_reference_pair_mm": entry["smallest_reference_pair_mm"],
                    "bracket_fraction": entry["bracket_fraction"],
                    "bracket_fraction_without_mono": entry["bracket_fraction_without_mono"],
                    "reference_blind": entry["reference_blind"],
                    "plan_rule_rate_by_bins": entry.get("plan_rule_missed_rate"),
                }
    worst_missed = max(missed_rows.items(), key=lambda kv: kv[1]["rate"])
    self_root = {}
    for r in results:
        for table in r["self_root"].values():
            for label, entry in table.items():
                slot = self_root.setdefault(label, {"rays": 0, "self_root_max_mm": 0.0, "beyond_t_eps": 0})
                slot["rays"] += entry["rays"]
                slot["self_root_max_mm"] = max(slot["self_root_max_mm"], entry["self_root_max_mm"])
                slot["beyond_t_eps"] += entry["beyond_t_eps"]

    proposals = {
        "ac25.min_cos_i": MIN_COS_I,
        "ac25.max_pos_mm": proposal(a_pos, LIMIT_POS_MM),
        "ac25.max_dir": proposal(a_dir, LIMIT_DIR),
        "ac25.max_opl_mm": proposal(a_opl, LIMIT_OPL_MM),
        "ac25.ceiling_pos_mm": RECOVERY_MAX_MM,
        "ac25.ceiling_opl_mm": RECOVERY_MAX_MM,
        "ac25.ceiling_dir": CEILING_DIR,
        "ac25.option_b_max_pos_mm": b_pos,
        "ac25.option_b_max_dir": b_dir,
        "ac25.option_b_max_opl_mm": b_opl,
        "ac25.max_rim_absorbed": 0,
        "ac25.max_medium_mismatch": 0,
        "ac25.n_files": len(names),
        "ac25.t_eps_mm": T_EPS,
        "ac25.bracket_bins": BINS,
        "ac25.bracket_bins_oddasphe": BINS_ODDASPHE,
        "ac25.max_depth": nonseq.MAX_DEPTH,
        "ac25.min_power": nonseq.MIN_POWER,
    }
    self_margin = max(self_root[label]["self_root_max_mm"] for label in ("cos_ge_1e-3", "cos_1e-5_1e-3"))
    plan_rule_case, plan_rule_row = max(
        ((case, row) for case, row in missed_rows.items() if row["plan_rule_rate_by_bins"]),
        key=lambda item: item[1]["plan_rule_rate_by_bins"][str(item[1]["bins"])],
    )
    plan_rule_rate = plan_rule_row["plan_rule_rate_by_bins"][str(plan_rule_row["bins"])]
    skip_case, skip_row = max(
        missed_rows.items(), key=lambda item: item[1]["bracket_fraction_without_mono"] - item[1]["bracket_fraction"]
    )
    surfaces_pos = max(r["surfaces_pos_max_mm"] for r in rows)
    surfaces_opl = max(r["surfaces_opl_max_mm"] for r in rows)
    cap_removed = sum(r["cap_rays_removed"] for r in rows)
    cap_farthest = max(
        (entry["crossing_max_mm"] for r in rows for entry in r["cap_removed_by_surface"].values()), default=0.0
    )
    causes = {r["file"]: r["causes"] for r in results if r["causes"]}
    comparisons = sum(r["comparisons"] for r in rows)
    a_dropped = sum(r["a_dropped"] for r in rows)
    capped_pos = worst["capped_pos_max_mm"]["capped_pos_max_mm"]
    summary = (
        f"사본 {len(names)}개, 비교 {comparisons}개. 표 상한 1e-9 mm: 위치 {worst_pos:.3g} mm, OPL {worst_opl:.3g} mm, "
        f"방향 {worst_dir:.3g}. {GATE_A}: 위치 {a_pos:.3g} mm, 방향 {a_dir:.3g}, OPL {a_opl:.3g} mm, "
        f"제외 {a_dropped}개. "
        f"B 상한: 위치 {b_pos:.3g} mm, OPL {b_opl:.3g} mm. "
        f"rim {worst['rim_absorbed']['rim_absorbed']}, mismatch {worst['medium_mismatch']['medium_mismatch']}"
    )
    notes = [
        "등가 광선 판정은 trace 결과와 면 범위만 쓴다. 비순차 결과는 쓰지 않는다.",
        "E6은 두 추적기의 일치만 잰다. 16개 파일은 trace와 bit를 공유해 차이가 0이므로 산술이 아니라 경로와 근 선택의 "
        "시험이다. 산술이 갈리는 파일은 MPD124-M01, PS810-A, plate_coordbrk20, mirror_fold, cyl45다(p0-v-nonseq §2).",
        f"실제 면(표의 면)만의 최악: 위치 {surfaces_pos:.3g} mm, OPL {surfaces_opl:.3g} mm.",
        f"gate, 비교 {comparisons}개 전부에 대해. {GATE_A}(그 행까지 COORDBRK·평면을 포함한 모든 행의 최솟값): "
        f"위치 {a_pos:.3g} mm, 방향 {a_dir:.3g}, OPL {a_opl:.3g} mm, 제외 {a_dropped}개. "
        f"row 상한 {RECOVERY_MAX_MM:g} mm: 위치 {worst_pos:.3g} mm, OPL {worst_opl:.3g} mm. "
        f"B(측정 × 2): 위치 {b_pos:.3g} mm, OPL {b_opl:.3g} mm.",
        "제안은 p0-v-nonseq의 C(A + 상한, 나머지 방향 2e-10). B는 trace와 bit 공유를 전제한다"
        "(1-2 ulp에서 2.8e-7 ~ 1.0e-6 mm, check 13). C는 row 문구에 그대로 있지 않아 lead가 G0에서 사용자에게 묻는다.",
        f"거리 cap {CROSSING_CAP_MM:g} mm는 폐기하고 ac25.crossing_cap_mm 제안을 철회한다. 거리는 오차를 묶지 못한다: "
        f"1000 mm 안쪽에서 mirror_fold 1.4e-6 mm(p0-v-nonseq R5, check 13). 기록: 위치 {capped_pos:.3g} mm, "
        f"뺀 비교 {cap_removed}개(광선이 아니라 비교), 가장 먼 교차 {cap_farthest:.3g} mm. 값은 params.gates.",
        "AC-25는 이 광선 집합을 그대로 쓴다(launch_rays, 파일 이름에서 만든 시드). plan에는 광선 집합이 없고 이 lane이 "
        "정했다. point 족의 끝은 1 − 1e-9로 고쳤다: 범위 가장자리에 정확히 놓이면 경로가 마지막 bit에 달린다"
        "(check 15).",
        *cause_notes(causes, trend),
        f"T_EPS 여유(판정 미반영): F39의 3.9e-9는 낮고 5.04e-9 mm다(p0-v-nonseq check 08, 이 실행 {self_margin:.3g}). "
        f"cos i < 1e-5에서는 {self_root['cos_lt_1e-5']['self_root_max_mm']:.3g} mm이고 "
        f"{self_root['cos_lt_1e-5']['beyond_t_eps']}개가 T_EPS를 넘는다. "
        f"등가 광선의 최소 cos i는 {min(r['cos_i_min'] for r in rows):.3g}.",
        f"면 근 놓침(판정 미반영): plan 168 규칙은 {plan_rule_case}에서 근을 {plan_rule_rate:.1%} 놓친다"
        f"({plan_rule_row['bins']}등분, 값은 광선족에 달렸다). 시제품 규칙(극값 탐색 + 단조 현 건너뛰기)은 "
        "이 lane의 광선족에서 "
        f"{worst_missed[1]['rate']:.3g}, 단조 현 건너뛰기는 {skip_case}의 보조 탐색 비율을 "
        f"{skip_row['bracket_fraction_without_mono']:.3g}에서 {skip_row['bracket_fraction']:.3g}로 줄인다. "
        f"축 근처 광선족 놓침: 시제품 규칙 {max(r['missed_root_sequential'] for r in rows):.3g}, "
        f"plan 규칙 {max(r['missed_root_plan_rule_sequential'] for r in rows):.3g}.",
        "시제품 규칙은 측정한 그대로 둔다. 0은 이 광선족에서만 맞다: 다른 광선에서 AX2510-A 3240개 중 94개, "
        "사본 밖 합성 비정확면 55008개 중 2221개가 근을 잃고 그중 첫 근이 1개, 1351개다"
        "(p0-v-nonseq check 04, 12). 그래서 M1의 "
        "forward_roots는 plan 168 본문에 없는 forward_hits_fixed를 따른다(check 14, 같은 광선에서 3개, 10개).",
        "v1.1 결함 보고(수정 안 함, 결정은 lead·사용자): tracer.py:193-196 Newton의 자유 마지막 단계. 정확한 중근에서 "
        "g = 3.3e-16, den = 2.2e-16이라 dt = −1.5 mm인데 같은 den으로 나눈 floor가 8.6 mm라 수렴으로 판정한다. "
        "45-940 S1 재현(p0-v-nonseq check 12): _intersect가 fail = 0, t = 2.8780(정확한 중근 4.3780), 표면에서 "
        "0.349 mm 벗어난 hit를 돌려준다. proto/roots.py 사본도 같다. E6 광선은 여기 닿지 않고, 두 추적기가 같은 단계를 "
        "공유해 E6로는 보이지 않는다.",
        "plan 158의 22-155 시험은 S1에 명시 구경(CLAP 2.7)이 있어 빔이 렌즈를 비켜 가는 경우로 읽었다: "
        "렌즈 옆 통과, 흡수 0.",
    ]
    common.write_result(
        EXP,
        verdict,
        summary,
        criteria,
        recovery=recovery,
        proposals=proposals if verdict in ("합격", "복구") else {},
        negative_controls=controls,
        checked_range={
            "rays": sum(r["rays"] for r in rows),
            "eligible": sum(r["eligible"] for r in rows),
            "eligible_theta_max_deg": max(r["theta_max_deg"] for r in rows),
            "longest_segment_mm": max(r["longest_segment_mm"] for r in rows),
            "range_fraction": [0.0, 1.02],
            "point_source_mm": [5.0, 1000.0],
            "eligible_by_angle": {
                label: sum(r["eligible_by_angle"][label] for r in rows) for _, _, label in ANGLE_BINS_DEG
            },
            "zero_gap_rays": sum(r["zero_gap"] for r in rows),
            "cos_i_min": min(r["cos_i_min"] for r in rows),
            "self_root": self_root,
            "not_checked": "역방향 추적의 순차 비교(trace에는 역방향이 없다, 시험은 빛의 가역성으로 대신), "
            "한 면이 두 번 나오는 ZMX(사본에 없음), 부품 여러 개, Fresnel 분기, Jones. "
            "표의 면 사이 두께 0은 합성 계로만 시험했다(사본에는 이미지 면 쪽 두께 0뿐이다).",
        },
        timing=timing,
        params={
            "files": rows,
            "rejected": rejected,
            "causes": causes,
            "gates": {
                "comparisons": comparisons,
                "A": {
                    "min_cos_i": MIN_COS_I,
                    "pos_max_mm": a_pos,
                    "dir_max": a_dir,
                    "opl_max_mm": a_opl,
                    "dropped": a_dropped,
                    "dropped_pos_max_mm": max(r["a_dropped_pos_max_mm"] for r in rows),
                    "dropped_dir_max": max(r["a_dropped_dir_max"] for r in rows),
                    "dropped_opl_max_mm": max(r["a_dropped_opl_max_mm"] for r in rows),
                },
                "ceiling": {
                    "limit_mm": RECOVERY_MAX_MM,
                    "dir_limit": CEILING_DIR,
                    "pos_max_mm": worst_pos,
                    "dir_max": worst_dir,
                    "opl_max_mm": worst_opl,
                },
                "B": {"pos_limit_mm": b_pos, "dir_limit": b_dir, "opl_limit_mm": b_opl},
                "C": "A + 상한(p0-v-nonseq §3). row 문구에 그대로 있지 않아 lead가 G0에서 B와 함께 사용자에게 묻는다",
                "retired_crossing_cap": {
                    "cap_mm": CROSSING_CAP_MM,
                    "pos_max_mm": capped_pos,
                    "dir_max": max(r["capped_dir_max"] for r in rows),
                    "opl_max_mm": max(r["capped_opl_max_mm"] for r in rows),
                    "comparisons_removed": cap_removed,
                    "farthest_mm": cap_farthest,
                    "why": "거리는 오차를 묶지 못한다: 1000 mm 안쪽에서 mirror_fold 1.4e-6 mm "
                    "(p0-v-nonseq R5, check 13)",
                },
            },
            "verified_far_ray": VERIFIED_FAR_RAY,
            "verified_trend": VERIFIED_TREND,
            "near_parallel_trend": trend,
            "root_survey": {
                "reference": "brute_roots: 시드·Newton 없는 조밀한 부호 변화 탐색",
                "rule": "rate는 시제품 규칙(plan 168 + 극값 탐색), plan_rule_rate_by_bins는 plan 168 그대로",
                "worst": {"case": worst_missed[0], **worst_missed[1]},
                "rays_per_family_exact": n_survey,
                "rays_per_family_non_exact": 10 * n_survey,
                "by_case": missed_rows,
            },
        },
        notes_ko=notes,
    )


if __name__ == "__main__":
    main()
