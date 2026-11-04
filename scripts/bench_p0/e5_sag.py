"""E5: WGSL sag, f32 Newton and the branching GPU tracer against CPU f64 (plan row 409, AC-26, AC-27; lane p0-wgsl).

Re-run from a clean checkout, nothing else needed (a few minutes)::

    uv run python scripts/bench_p0/e5_sag.py
    OPTRAY_BENCH_QUICK=1 uv run python scripts/bench_p0/e5_sag.py   # smoke test, results outside the repo

Parts of the experiment, all against ``proto/fast_gpu.py``:

1. **Sag.** LA1131 S1 (STANDARD), AL100200G S1 (EVENASPH), AX2510-A S2 (ODDASPHE), 45-940 S1 and S2 (TOROIDAL), each
   with 100k points uniform over the whole aperture at every placement of ``PLACEMENTS`` (±500 mm, tilted or not): the
   plan's gate. Same input on both sides: the point is rounded to f32 in global coordinates, then WGSL evaluates it
   through its f32 frame while ``optray``'s Python sag evaluates it through the exact frame. Also reported: the
   end-to-end z error against the unrounded point (position rounding × slope), stress strata at the rim and the vertex,
   gradient and radius bands, the unit normal's angle, and synthetic surfaces that exercise every WGSL term the four
   lenses leave at zero.
2. **Newton.** Rays aimed at the same points from both sides, up to 30° off the local axis, 1 to 1000 mm away. Sag
   evaluations per root taken, hits lost to the limit of 8 (against a limit of 32), and hit errors against CPU f64.
3. **Tracer (AC-26).** The §7 reference scenes and copies moved out to ±500 mm: same f64 rays on both sides, events
   matched by (root, signature). ``demo_scene`` reports separately: it is not a reference scene, and it adds the cone
   apex and the rod rim. Proposes ``ac26.*`` as measured × 1.5 (the plan's recovery).
4. **E4 budget.** Provisional GPU time of a trace: 200k roots, 10 parts, 2 splitters, 20k drawn. E4 owns the frame.
5. **Other adapters.** D3D12 and the software adapter on the same probes and one small trace, non-gating.

A negative control per estimator plants a defect, in the table or in the shader text. With ``OPTRAY_BENCH_OFFICIAL=1``
only part 4 runs and the accuracy criteria come from the result already on disk.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import replace
from typing import Any

import common
import numpy as np
from proto import fast_gpu as fg

from optray.contracts.zmx_types import Surface, make_surface
from optray.trace.tracer import _normals
from tests.data import bench_scenes as bs

EXP = "E5"

Z_LIMIT_MM = 1e-4
GRAD_LIMIT = 1e-4
NEWTON_LIMIT = fg.NEWTON_LIMIT
FRAME_BUDGET_MS = 16.7
SIGNATURE_MIN = 0.999
SEED_OPL_RMS_WAVES = 0.005
SEED_OPL_MAX_WAVES = 0.019
RECOVERY_FACTOR = 1.5
"""Plan 409: the AC-26 limits may be set to measured × 1.5."""
WINDOW_SHORT_PX = 1080
"""Short side of a 1920 × 1080 view: what "1 px" means below. The plan does not state a window."""

WL_LENS_UM = 0.5876

KIND_CASES = (
    ("STANDARD LA1131 S1", "LA1131.zmx", "S1"),
    ("EVENASPH AL100200G S1", "AL100200G.zmx", "S1"),
    ("ODDASPHE AX2510-A S2", "AX2510-A.zmx", "S2"),
    ("TOROIDAL 45-940 S1", "45-940.zmx", "S1"),
    ("TOROIDAL 45-940 S2", "45-940.zmx", "S2"),
)

AXIS_Z = (0.0, 0.0, 1.0)
PLACEMENTS = {
    "origin": ((0.0, 0.0, 0.0), AXIS_Z),
    "origin tilted": ((0.0, 0.0, 0.0), (1.0, 2.0, 3.0)),
    "z +500": ((0.0, 0.0, 499.93), AXIS_Z),
    "z -500": ((0.0, 0.0, -499.93), AXIS_Z),
    "xyz +500": ((499.93, 499.87, 499.81), AXIS_Z),
    "xyz -500": ((-499.93, -499.87, -499.81), AXIS_Z),
    "+500 tilted": ((499.93, -499.87, 499.81), (1.0, 2.0, 3.0)),
    "-500 tilted": ((-499.93, 499.87, -499.81), (-2.0, 1.0, 2.0)),
}
"""Not round numbers: 500.0 is exactly representable in f32 and would hide the rounding of the origin."""
QUICK_PLACEMENTS = ("origin", "+500 tilted")

GRAD_BANDS = ((0.0, 1.0), (1.0, 10.0), (10.0, 100.0), (100.0, math.inf))
RADIUS_BANDS = ((0.0, 1e-5), (1e-5, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1.0))


def rev_key() -> str:
    """Changes with any code behind a checkpointed value."""
    digest = hashlib.sha256()
    files = [common.BENCH_P0 / "e5_sag.py", common.BENCH_P0 / "proto" / "fast_gpu.py"]
    files += [fg.SHADER_DIR / f"{name}.wgsl" for name in ("types", "sag", "intersect", "probe", "control", "trace")]
    for path in files:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between unit vectors, accurate when small."""
    return 2.0 * np.arcsin(np.minimum(0.5 * np.linalg.norm(a - b, axis=1), 1.0))


def _cpu_normal(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Unit normal toward +z from the CPU gradient, in-plane where the gradient is infinite."""
    grad = np.column_stack([gx, gy])
    with np.errstate(invalid="ignore"):
        normal = _normals(grad)
    inf = np.isinf(gx) | np.isinf(gy)
    if inf.any():
        edge = np.column_stack(
            [-np.sign(gx[inf]) * np.isinf(gx[inf]), -np.sign(gy[inf]) * np.isinf(gy[inf]), np.zeros(int(inf.sum()))]
        )
        normal[inf] = edge / np.linalg.norm(edge, axis=1, keepdims=True)
    return normal


def _max(values: np.ndarray, mask: np.ndarray | None = None) -> float:
    picked = values if mask is None else values[mask]
    return float(np.max(picked)) if picked.size else 0.0


def gradient_floor(surface: Surface, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How far the true gradient moves within half an f32 ulp of (x, y): an f32 position cannot resolve it better."""
    half_x = 0.5 * np.spacing(np.abs(x).astype(np.float32)).astype(np.float64)
    half_y = 0.5 * np.spacing(np.abs(y).astype(np.float32)).astype(np.float64)
    _, gx0, gy0 = fg.cpu_sag(surface, x, y)
    moved = []
    for dx, dy in ((half_x, 0.0), (0.0, half_y)):
        _, gx, gy = fg.cpu_sag(surface, x + np.where(x >= 0.0, -dx, dx), y + np.where(y >= 0.0, -dy, dy))
        with np.errstate(invalid="ignore"):  # inf - inf exactly on a hemisphere rim
            moved.append(np.maximum(np.abs(gx - gx0), np.abs(gy - gy0)))
    return np.maximum(moved[0], moved[1])


def sag_stats(probe: fg.SagProbe, index: int, row: fg.TableSurface, xy: np.ndarray) -> dict[str, Any]:
    """Errors of the WGSL sag at local points ``xy``, fed through the f32 global position and the f32 frame."""
    x0, y0 = xy[:, 0], xy[:, 1]
    z0, _, _ = fg.cpu_sag(row.surface, x0, y0)
    inside0 = np.isfinite(z0)
    local = np.column_stack([x0, y0, np.where(inside0, z0, 0.0)])
    global_f32 = (row.origin + local @ row.rotation.T).astype(np.float32)
    # the same input on the CPU: the f32 global point through the exact frame
    exact_local = (global_f32.astype(np.float64) - row.origin) @ row.rotation
    z1, gx1, gy1 = fg.cpu_sag(row.surface, exact_local[:, 0], exact_local[:, 1])
    out = probe.sag(index, global_f32).astype(np.float64)
    flag = out[:, 7]
    in_cpu = np.isfinite(z1)
    in_gpu = flag > 0.0
    both = in_cpu & in_gpu
    z_err = np.abs(out[:, 0] - z1)
    z_e2e = np.abs(out[:, 0] - z0)
    finite_grad = both & (flag == 1.0) & np.isfinite(gx1) & np.isfinite(gy1)
    with np.errstate(invalid="ignore"):
        grad_err = np.maximum(np.abs(out[:, 1] - gx1), np.abs(out[:, 2] - gy1))
    normal_err = _angle(out[:, 4:7], _cpu_normal(gx1, gy1))
    resid_err = np.abs(out[:, 3] - (exact_local[:, 2] - z1))
    magnitude = np.hypot(gx1, gy1)
    stats: dict[str, Any] = {
        "n": int(len(xy)),
        "z_max": _max(z_err, both),
        "z_e2e_max": _max(z_e2e, both & inside0),
        "grad_max": _max(grad_err, finite_grad),
        "normal_max_rad": _max(normal_err, both),
        "residual_max": _max(resid_err, both),
        "n_z_fail": int(np.count_nonzero(both & (z_err > Z_LIMIT_MM))),
        "n_z_e2e_fail": int(np.count_nonzero(both & inside0 & (z_e2e > Z_LIMIT_MM))),
        "n_grad_fail": int(np.count_nonzero(finite_grad & (grad_err > GRAD_LIMIT))),
        "n_domain_mismatch": int(np.count_nonzero(in_cpu != in_gpu)),
        "n_no_gradient": int(np.count_nonzero(both & ~finite_grad)),
        "nonzero_z_fraction": float(np.mean(z_err[both] > 0.0)) if both.any() else 0.0,
        "grad_magnitude_max": _max(magnitude, finite_grad),
    }
    bands = []
    for low, high in GRAD_BANDS:
        pick = finite_grad & (magnitude > low) & (magnitude <= high)
        if pick.any():
            bands.append(
                {
                    "abs_g": [low, high],
                    "n": int(pick.sum()),
                    "z_max": _max(z_err, pick),
                    "z_e2e_max": _max(z_e2e, pick & inside0),
                    "grad_max": _max(grad_err, pick),
                    "normal_max_rad": _max(normal_err, pick),
                }
            )
    stats["bands"] = bands
    floor = gradient_floor(row.surface, exact_local[:, 0], exact_local[:, 1])
    grad_fail = finite_grad & (grad_err > GRAD_LIMIT)
    above = finite_grad & (floor > GRAD_LIMIT)
    stats["grad_input_floor_max"] = _max(floor, finite_grad)
    stats["n_input_floor_above_limit"] = int(np.count_nonzero(above))
    stats["n_grad_fail_floor_below_limit"] = int(np.count_nonzero(grad_fail & ~above))
    stats["g_min_grad_fail"] = float(magnitude[grad_fail].min()) if grad_fail.any() else None
    stats["g_min_input_floor_above_limit"] = float(magnitude[above].min()) if above.any() else None
    radius = np.hypot(exact_local[:, 0], exact_local[:, 1])
    rows = []
    for low, high in RADIUS_BANDS:
        pick = finite_grad & (radius >= low) & (radius < high)
        if pick.any():
            rows.append(
                {
                    "r_mm": [low, high],
                    "n": int(pick.sum()),
                    "grad_max": _max(grad_err, pick),
                    "normal_max_rad": _max(normal_err, pick),
                }
            )
    stats["radius_bands"] = rows
    return stats


def _lens_table(position: tuple[float, ...], axis: tuple[float, ...]) -> fg.FastTable:
    builder = fg.TableBuilder()
    for file_name in sorted({case[1] for case in KIND_CASES}):
        builder.zmx(file_name, file_name, position, axis, wl_um=WL_LENS_UM)
    return builder.build()


def _row_of(table: fg.FastTable, file_name: str, surface: str) -> tuple[int, fg.TableSurface]:
    index = table.index(f"{file_name}:{surface}")
    return index, table.rows[index]


def run_sag(ckpt: Any, rev: str, sizes: dict[str, int], placements: tuple[str, ...]) -> dict[str, Any]:
    """Part 1 for the four kinds: {case: {placement: {stratum: stats}}}."""
    out: dict[str, Any] = {case[0]: {} for case in KIND_CASES}
    for place in placements:
        position, axis = PLACEMENTS[place]
        pending = [c for c in KIND_CASES if {"rev": rev, "part": "sag", "case": c[0], "place": place} not in ckpt]
        if pending:
            table = _lens_table(position, axis)
            with common.gpu_exclusive():
                device = fg.acquire_device()
                probe = fg.SagProbe(device, table)
                for name, file_name, surface in pending:
                    index, row = _row_of(table, file_name, surface)
                    strata = {}
                    for stratum, n in sizes.items():
                        xy = fg.surface_points(row.extent, n, stratum=stratum, seed=11)
                        strata[stratum] = sag_stats(probe, index, row, xy)
                    ckpt.put({"rev": rev, "part": "sag", "case": name, "place": place}, strata)
        for name, _, _ in KIND_CASES:
            out[name][place] = ckpt.get({"rev": rev, "part": "sag", "case": name, "place": place})
    return out


def synthetic_surfaces() -> list[tuple[str, Surface, tuple[int, float, float, float, float]]]:
    """One surface per WGSL code path the four lenses leave unused, small to large coefficients. Non-gating coverage."""
    circ = fg.EXT_CIRC
    rect = fg.EXT_RECT
    even = tuple(
        zip(range(1, 9), (1e-3, -1e-5, 2e-8, -3e-11, 4e-14, -5e-17, 6e-20, -7e-23), strict=True)  # r² .. r¹⁶
    )
    odd = tuple(zip(range(1, 9), (0.05, 1e-3, -1e-4, 2e-6, -3e-8, 4e-10, -5e-12, 6e-14), strict=True))  # r¹ .. r⁸
    tor = ((1, 0.0), *zip(range(2, 9), (1e-3, -1e-5, 2e-8, -3e-11, 4e-14, -5e-17, 6e-20), strict=True))
    return [
        ("STANDARD hyperboloid k=-3", make_surface(0, "STANDARD", curv=0.05, conic=-3.0), (circ, 20.0, 20.0, 0.0, 0.0)),
        ("STANDARD oblate k=0.5", make_surface(0, "STANDARD", curv=0.02, conic=0.5), (circ, 25.0, 25.0, 0.0, 0.0)),
        ("STANDARD c<0", make_surface(0, "STANDARD", curv=-0.1), (circ, 8.0, 8.0, 0.0, 0.0)),
        (
            "EVENASPH all terms",
            make_surface(0, "EVENASPH", curv=0.02, conic=-0.5, parm=even),
            (circ, 20.0, 20.0, 0.0, 0.0),
        ),
        ("ODDASPHE all terms", make_surface(0, "ODDASPHE", curv=0.01, parm=odd), (circ, 20.0, 20.0, 0.0, 0.0)),
        (
            "TOROIDAL y polynomial",
            make_surface(0, "TOROIDAL", curv=0.05, conic=-0.5, parm=tor),
            (rect, 10.0, 15.0, 0.0, 0.0),
        ),
        ("TOROIDAL R=30", make_surface(0, "TOROIDAL", curv=0.05, parm=((1, 30.0),)), (rect, 10.0, 10.0, 0.0, 0.0)),
        (
            "TOROIDAL R=-40 c<0",
            make_surface(0, "TOROIDAL", curv=-0.02, parm=((1, -40.0),)),
            (rect, 10.0, 10.0, 0.0, 0.0),
        ),
    ]


def run_synthetic(ckpt: Any, rev: str, n: int) -> dict[str, Any]:
    """Part 1 for the synthetic surfaces, at the origin and far out and tilted."""
    out: dict[str, Any] = {}
    for place in ("origin", "+500 tilted"):
        position, axis = PLACEMENTS[place]
        key = {"rev": rev, "part": "synthetic", "place": place}
        value = ckpt.get(key)
        if value is None:
            builder = fg.TableBuilder()
            surfaces = synthetic_surfaces()
            for name, surface, extent in surfaces:
                builder.shape(name, surface, position, axis, extent)
            table = builder.build()
            value = {}
            with common.gpu_exclusive():
                probe = fg.SagProbe(fg.acquire_device(), table)
                for i, (name, _, extent) in enumerate(surfaces):
                    xy = fg.surface_points(extent, n, seed=12)
                    value[name] = sag_stats(probe, i, table.rows[i], xy)
            value = ckpt.put(key, value)
        out[place] = value
    return out


def aimed_rays(row: fg.TableSurface, n: int, theta_max: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Global rays through surface points, from either side, up to ``theta_max`` off axis, 1 to 1000 mm away."""
    rng = np.random.default_rng(seed)
    xy = fg.surface_points(row.extent, n, seed=seed)
    z, _, _ = fg.cpu_sag(row.surface, xy[:, 0], xy[:, 1])
    z = np.where(np.isfinite(z), z, 0.0)
    tilt = theta_max * np.sqrt(rng.uniform(0.0, 1.0, n))
    psi = rng.uniform(0.0, 2.0 * math.pi, n)
    side = rng.choice((-1.0, 1.0), n)
    d_local = np.column_stack([np.sin(tilt) * np.cos(psi), np.sin(tilt) * np.sin(psi), side * np.cos(tilt)])
    distance = 10.0 ** rng.uniform(0.0, 3.0, n)
    p_local = np.column_stack([xy, z]) - distance[:, None] * d_local
    return row.origin + p_local @ row.rotation.T, d_local @ row.rotation.T


def newton_stats(
    probe: fg.SagProbe, index: int, row: fg.TableSurface, quad: np.ndarray, pos: np.ndarray, direction: np.ndarray
) -> dict[str, Any]:
    """Hit errors, evaluation counts and hits lost to the limit, against CPU f64 on the same rays."""
    n = len(pos)
    p_l = (pos - row.origin) @ row.rotation
    d_l = direction @ row.rotation
    no_last = np.zeros(n, dtype=bool)
    cpu = fg.cpu_first_forward(row.surface, quad, row.extent, p_l, d_l, np.full(n, -fg.T_EPS_F64), no_last)
    pos32, dir32 = pos.astype(np.float32), direction.astype(np.float32)
    capped = probe.hit(index, pos32, dir32, newton_limit=NEWTON_LIMIT).astype(np.float64)
    wide = probe.hit(index, pos32, dir32, newton_limit=32).astype(np.float64)
    hit8, hit32 = capped[:, 7] > 0.0, wide[:, 7] > 0.0
    both = hit8 & cpu["ok"]
    pos_err = np.linalg.norm(capped[:, :3] - cpu["hit"], axis=1)
    t_err = np.abs(capped[:, 3] - cpu["t"])
    normal_err = _angle(capped[:, 4:7], _cpu_normal(cpu["gx"], cpu["gy"]))
    evals = capped[hit8, 9].astype(np.int64)
    counts = np.bincount(evals, minlength=NEWTON_LIMIT + 1)
    return {
        "n": n,
        "n_cpu_hit": int(cpu["ok"].sum()),
        "n_gpu_hit": int(hit8.sum()),
        "n_only_cpu": int(np.count_nonzero(cpu["ok"] & ~hit8)),
        "n_only_gpu": int(np.count_nonzero(hit8 & ~cpu["ok"])),
        "n_lost_to_limit": int(np.count_nonzero(hit32 & ~hit8)),
        "newton_max": int(evals.max(initial=0)),
        "newton_32_max": int(wide[hit32, 9].max(initial=0)),
        "cpu_newton_max": int(cpu["iters"].max(initial=0)),
        "eval_counts": counts.tolist(),
        "pos_max_mm": _max(pos_err, both),
        "pos_p99_mm": float(np.percentile(pos_err[both], 99)) if both.any() else 0.0,
        "t_max_mm": _max(t_err, both),
        "normal_max_rad": _max(normal_err, both),
    }


def run_newton(ckpt: Any, rev: str, n: int, placements: tuple[str, ...]) -> dict[str, Any]:
    """Part 2: {case: {placement: {theta: stats}}}. 30° gates, 60° is the stress range."""
    out: dict[str, Any] = {case[0]: {} for case in KIND_CASES}
    for place in placements:
        position, axis = PLACEMENTS[place]
        keys = {c[0]: {"rev": rev, "part": "newton", "case": c[0], "place": place} for c in KIND_CASES}
        if any(keys[c[0]] not in ckpt for c in KIND_CASES):
            table = _lens_table(position, axis)
            quads = table.arrays()["quad"]
            with common.gpu_exclusive():
                probe = fg.SagProbe(fg.acquire_device(), table)
                for name, file_name, surface in KIND_CASES:
                    if keys[name] in ckpt:
                        continue
                    index, row = _row_of(table, file_name, surface)
                    value = {}
                    for label, degrees in (("30deg", 30.0), ("60deg", 60.0)):
                        pos, direction = aimed_rays(row, n, math.radians(degrees), seed=21)
                        value[label] = newton_stats(probe, index, row, quads[index], pos, direction)
                    ckpt.put(keys[name], value)
        for name, _, _ in KIND_CASES:
            out[name][place] = ckpt.get(keys[name])
    return out


def trace_pair(
    device: Any, table: fg.FastTable, cpu: fg.CpuTrace, pos: np.ndarray, direction: np.ndarray, **kw: Any
) -> Any:
    """The GPU's events for rays and table, sized from the CPU's run."""
    max_events = int(cpu.counters["event_count"] * 1.2) + 1024
    max_rays = max(int(cpu.counters["max_generation"] * 1.2), len(pos)) + 1024
    tracer = fg.FastTracer(
        device, max_rays=max_rays, max_segments=0, max_events=max_events, max_depth=fg.MAX_DEPTH, **kw
    )
    tracer.set_table(table)
    tracer.set_rays(pos, direction)
    tracer.run()
    return tracer.read_events(), tracer.read_counters()


def scene_stats(ckpt: Any, rev: str, label: str, scene: Any, offset: tuple[float, ...], n: int) -> dict[str, Any]:
    """Part 3 for one scene."""
    key = {"rev": rev, "part": "scene", "label": label, "n": n}
    value = ckpt.get(key)
    if value is not None:
        return value
    table = fg.table_from_scene(scene, offset=offset)
    pos, direction = fg.source_rays(scene.source, n, seed=31)
    pos = pos + np.asarray(offset)
    cpu = fg.cpu_trace(table, pos, direction, max_depth=fg.MAX_DEPTH)
    with common.gpu_exclusive():
        events, counters = trace_pair(fg.acquire_device(), table, cpu, pos, direction)
    result = fg.compare_events(events, cpu, scene.source.wl_um)
    del result["by_code"]
    span = np.ptp(np.concatenate([r.origin[None] for r in table.rows]), axis=0)
    result.update(
        {
            "wl_um": scene.source.wl_um,
            "offset_mm": list(offset),
            "n_roots": n,
            "n_surfaces": len(table.rows),
            "span_mm": float(span.max() + 2.0 * max(float(table.bound[:, 3].max()), 1.0)),
            "coord_max_mm": float(np.abs(cpu.pos[cpu.code < fg.CODE_ESCAPE]).max()),
            "counters_cpu": {k: v for k, v in cpu.counters.items() if v},
            "counters_gpu": {k: v for k, v in counters.items() if v},
        }
    )
    return ckpt.put(key, result)


def demo_stats(ckpt: Any, rev: str, n: int) -> dict[str, Any]:
    """Part 3 for ``demo_scene``: the four kinds, the rod rim and the cone apex; rim and mismatch counters too."""
    key = {"rev": rev, "part": "demo", "n": n}
    value = ckpt.get(key)
    if value is not None:
        return value
    table = fg.demo_scene()
    pos, direction = fg.demo_rays(n, seed=32)
    cpu = fg.cpu_trace(table, pos, direction, max_depth=fg.MAX_DEPTH)
    with common.gpu_exclusive():
        events, counters = trace_pair(fg.acquire_device(), table, cpu, pos, direction)
    result = fg.compare_events(events, cpu, WL_LENS_UM)
    result["counters_cpu"] = {k: v for k, v in cpu.counters.items() if v}
    result["counters_gpu"] = {k: v for k, v in counters.items() if v}
    labels = {}
    for code, stats in result.pop("by_code").items():
        at_surface = code < fg.CODE_ESCAPE
        name = table.rows[code >> 2].label if at_surface else "(leaves the scene)"
        labels[f"{name}/{code & 3}"] = stats
    result["by_event"] = labels
    return ckpt.put(key, result)


def seed_stats(ckpt: Any, rev: str, n: int) -> dict[str, Any]:
    """The scene behind the seed values of AC-26 (``bench3d/bench_gpu_trace.py``), re-measured with this tracer.

    LA1131 at the origin, 0.5876 µm, collimated rays of radius 10 mm from z = -5, image plane 46.3 mm behind the flat.
    Non-gating: it says whether the seeds were this tracer's numbers on a short path with no tilted surface.
    """
    key = {"rev": rev, "part": "seed", "n": n}
    value = ckpt.get(key)
    if value is not None:
        return value
    builder = fg.TableBuilder()
    builder.zmx("L", "LA1131.zmx", (0.0, 0.0, 0.0), AXIS_Z, wl_um=WL_LENS_UM)
    builder.detector("IMG", (0.0, 0.0, 5.34 + 46.3), (0.0, 0.0, -1.0), 40.0)
    table = builder.build()
    pos, direction = fg.fan_rays((0.0, 0.0, 0.0), AXIS_Z, n, radius=10.0, theta=0.0, back_mm=5.0, seed=35)
    cpu = fg.cpu_trace(table, pos, direction, max_depth=fg.MAX_DEPTH)
    with common.gpu_exclusive():
        events, _ = trace_pair(fg.acquire_device(), table, cpu, pos, direction)
    result = fg.compare_events(events, cpu, WL_LENS_UM)
    del result["by_code"]
    return ckpt.put(key, result)


def negative_controls(sizes: dict[str, int], n_rays: int, limits: dict[str, float]) -> list[dict[str, Any]]:
    """A planted defect for each estimator. Each must be caught by the same number the real run reports."""
    controls: list[dict[str, Any]] = []
    n = min(sizes["uniform"], 20_000)

    def surface_with(row: fg.TableSurface, **changes: Any) -> fg.TableSurface:
        return replace(row, surface=replace(row.surface, **changes))

    with common.gpu_exclusive():
        device = fg.acquire_device()
        table = _lens_table(*PLACEMENTS["+500 tilted"])
        probe = fg.SagProbe(device, table)

        def run_defect(label: str, file_name: str, surface: str, changes: dict[str, Any], limit_name: str) -> None:
            index, row = _row_of(table, file_name, surface)
            xy = fg.surface_points(row.extent, n, seed=13)
            planted = replace(table, rows=list(table.rows))
            planted.rows[index] = surface_with(row, **changes)
            stats = sag_stats(fg.SagProbe(device, planted), index, row, xy)
            value = stats["z_max"] if limit_name == "z" else stats["grad_max"]
            limit = Z_LIMIT_MM if limit_name == "z" else GRAD_LIMIT
            controls.append(
                {
                    "name": label,
                    "expected": f"{limit_name} > {limit:g}",
                    "observed": f"{limit_name} = {value:.3e}",
                    "ok": bool(value > limit),
                }
            )

        la_row = _row_of(table, "LA1131.zmx", "S1")[1]
        run_defect("LA1131 곡률 +0.1 %", "LA1131.zmx", "S1", {"curv": la_row.surface.curv * 1.001}, "z")
        al_row = _row_of(table, "AL100200G.zmx", "S1")[1]
        run_defect(
            "AL100200G PARM 3 누락",
            "AL100200G.zmx",
            "S1",
            {"parm": tuple((i, 0.0 if i == 3 else v) for i, v in al_row.surface.parm)},
            "z",
        )
        ax_row = _row_of(table, "AX2510-A.zmx", "S2")[1]
        run_defect(
            "AX2510-A 원뿔 계수 +0.1 %",
            "AX2510-A.zmx",
            "S2",
            {"parm": tuple((i, v * 1.001 if i == 1 else v) for i, v in ax_row.surface.parm)},
            "z",
        )
        to_row = _row_of(table, "45-940.zmx", "S1")[1]
        run_defect("45-940 곡률 +0.1 %", "45-940.zmx", "S1", {"curv": to_row.surface.curv * 1.001}, "z")

        def shader_defect(label: str, old: str, new: str, file_name: str, surface: str) -> None:
            source = (fg.SHADER_DIR / "sag.wgsl").read_text(encoding="utf-8")
            if old not in source:
                raise ValueError(f"control {label!r}: the shader no longer has {old!r}")
            index, row = _row_of(table, file_name, surface)
            xy = fg.surface_points(row.extent, n, seed=13)
            stats = sag_stats(fg.SagProbe(device, table, sources={"sag": source.replace(old, new)}), index, row, xy)
            controls.append(
                {
                    "name": label,
                    "expected": f"기울기 > {GRAD_LIMIT:g}, z는 그대로",
                    "observed": f"기울기 = {stats['grad_max']:.3e}, z = {stats['z_max']:.3e}",
                    "ok": bool(stats["grad_max"] > GRAD_LIMIT and stats["z_max"] <= Z_LIMIT_MM),
                }
            )

        shader_defect(
            "WGSL EVENASPH 기울기 2배 인자 누락",
            "let f = shape.x + 2.0 * q * dpoly_s(a0, a1, s);\n    return SagOut(shape.x * s / (1.0 + q) + poly_s",
            "let f = shape.x + q * dpoly_s(a0, a1, s);\n    return SagOut(shape.x * s / (1.0 + q) + poly_s",
            "AL100200G.zmx",
            "S1",
        )
        shader_defect(
            "WGSL STANDARD 기울기 부호 없는 x 대신 y",
            "shape.x * x, shape.x * y, q, true",
            "shape.x * y, shape.x * x, q, true",
            "LA1131.zmx",
            "S1",
        )

        # Newton: a limit of 1 must lose hits on the asphere, and the count must say so
        index, row = _row_of(table, "AL100200G.zmx", "S1")
        pos, direction = aimed_rays(row, n, math.radians(30.0), seed=22)
        pos32, dir32 = pos.astype(np.float32), direction.astype(np.float32)
        lost = np.count_nonzero(
            (probe.hit(index, pos32, dir32, newton_limit=32)[:, 7] > 0.0)
            & ~(probe.hit(index, pos32, dir32, newton_limit=1)[:, 7] > 0.0)
        )
        controls.append(
            {
                "name": "Newton 한도 1회(AL100200G)",
                "expected": "한도 때문에 잃은 교점 > 0",
                "observed": f"{int(lost)}개",
                "ok": bool(lost > 0),
            }
        )

        # a part moved sideways by 1 µm: the frame is wrong, and z, which only sees (x, y), must show it
        index, row = _row_of(table, "LA1131.zmx", "S1")
        shift = row.rotation[:, 0] * 1e-3
        planted = replace(table, rows=list(table.rows))
        planted.rows[index] = replace(row, origin=row.origin + shift)
        stats = sag_stats(fg.SagProbe(device, planted), index, row, fg.surface_points(row.extent, n, seed=13))
        controls.append(
            {
                "name": "±500 mm 부품을 옆으로 1 µm 이동(LA1131)",
                "expected": f"z > {Z_LIMIT_MM:g}",
                "observed": f"z = {stats['z_max']:.3e}",
                "ok": bool(stats["z_max"] > Z_LIMIT_MM),
            }
        )

        # origin_lo: rounding a far part's origin to f32 must cost accuracy, or (p - hi) - lo has been optimised away
        index, row = _row_of(table, "45-940.zmx", "S1")
        plain = table.arrays()
        plain["origin"] = plain["origin"].astype(np.float32).astype(np.float64)
        points = fg.surface_points(row.extent, n, seed=13)
        without_lo = sag_stats(fg.SagProbe(device, plain), index, row, points)
        with_lo = sag_stats(probe, index, row, points)
        controls.append(
            {
                "name": "origin_lo를 뺌(45-940, ±500 mm, 기울임)",
                "expected": "z 오차가 3배 이상 커짐",
                "observed": f"z = {without_lo['z_max']:.3e} (origin_lo 있으면 {with_lo['z_max']:.3e})",
                "ok": bool(without_lo["z_max"] > 3.0 * with_lo["z_max"]),
            }
        )

        # the f32 result must really differ from f64, or the whole comparison proves nothing
        index, row = _row_of(table, "LA1131.zmx", "S1")
        stats = sag_stats(probe, index, row, fg.surface_points(row.extent, n, seed=13))
        controls.append(
            {
                "name": "f32과 f64가 비트까지 같지 않음(자기 비교 방지)",
                "expected": "오차 > 0인 점의 비율 > 0.5",
                "observed": f"{stats['nonzero_z_fraction']:.3f}",
                "ok": bool(stats["nonzero_z_fraction"] > 0.5),
            }
        )

        # the tracer: a moved mirror, a wrong glass index, a splitter that only reflects, a Snell defect
        scene = bs.s_mz_l(1.0)
        base = fg.table_from_scene(scene)
        pos_r, dir_r = fg.source_rays(scene.source, min(n_rays, 20_000), seed=33)
        cpu = fg.cpu_trace(base, pos_r, dir_r, max_depth=fg.MAX_DEPTH)
        wl = scene.source.wl_um

        moved = replace(base, rows=list(base.rows))
        mirror = moved.index("M_A")
        moved.rows[mirror] = replace(
            moved.rows[mirror], origin=moved.rows[mirror].origin + 1e-3 * moved.rows[mirror].rotation[:, 2]
        )
        result = fg.compare_events(trace_pair(device, moved, cpu, pos_r, dir_r)[0], cpu, wl)
        controls.append(
            {
                "name": "M_A를 법선으로 1 µm 이동",
                "expected": f"위치 > 제안 상한 {limits['pos']:.2e} mm",
                "observed": f"위치 = {result['pos_max_mm']:.3e} mm",
                "ok": bool(result["pos_max_mm"] > limits["pos"]),
            }
        )
        mirrored = replace(base, rows=list(base.rows))
        splitter = mirrored.index("BS2")
        mirrored.rows[splitter] = replace(mirrored.rows[splitter], interaction=fg.INT_MIRROR, split_r=0.0)
        result = fg.compare_events(trace_pair(device, mirrored, cpu, pos_r, dir_r)[0], cpu, wl)
        controls.append(
            {
                "name": "BS2를 거울로 바꿈",
                "expected": f"서명 일치 < {SIGNATURE_MIN}",
                "observed": f"{result['terminal_agreement']:.4f}",
                "ok": bool(result["terminal_agreement"] < SIGNATURE_MIN),
            }
        )

        lens_scene = fg.resolve_scene(bs.s_ml())
        lens_table = fg.table_from_scene(lens_scene)
        pos_l, dir_l = fg.source_rays(lens_scene.source, min(n_rays, 20_000), seed=34)
        cpu_l = fg.cpu_trace(lens_table, pos_l, dir_l, max_depth=fg.MAX_DEPTH)
        wl_l = lens_scene.source.wl_um
        wrong_n = replace(lens_table, rows=list(lens_table.rows))
        k = wrong_n.index("LA:S1")
        wrong_n.rows[k] = replace(wrong_n.rows[k], n_plus=wrong_n.rows[k].n_plus * (1.0 + 1e-3))
        result = fg.compare_events(trace_pair(device, wrong_n, cpu_l, pos_l, dir_l)[0], cpu_l, wl_l)
        controls.append(
            {
                "name": "LA1131 굴절률 +0.1 %",
                "expected": f"OPL 최대 > 제안 상한 {limits['opl_max']:.3f} 파장",
                "observed": f"{result['opl_max_waves']:.3f} 파장",
                "ok": bool(result["opl_max_waves"] > limits["opl_max"]),
            }
        )
        source = (fg.SHADER_DIR / "trace.wgsl").read_text(encoding="utf-8")
        old = "let mu = n1 / n2;"
        if old not in source:
            raise ValueError("the Snell control lost its anchor in trace.wgsl")
        events, _ = trace_pair(
            device, lens_table, cpu_l, pos_l, dir_l, sources={"trace": source.replace(old, "let mu = n1 / n2 * 1.001;")}
        )
        result = fg.compare_events(events, cpu_l, wl_l)
        controls.append(
            {
                "name": "WGSL Snell 비율 +0.1 %",
                "expected": f"위치 > 제안 상한 {limits['pos']:.2e} mm",
                "observed": f"위치 = {result['pos_max_mm']:.3e} mm",
                "ok": bool(result["pos_max_mm"] > limits["pos"]),
            }
        )
    return controls


def run_timing(samples: int, n_roots: int) -> dict[str, Any]:
    """Part 4: GPU time of one drag frame of the tracer alone, depth limit 16; depth 32 and the cold frame apart."""
    table = fg.demo_scene()
    arrays = table.arrays()
    pos, direction = fg.demo_rays(n_roots, seed=41)
    moved_part = int(arrays["ids"][table.index("M_A"), 7])

    def clocked(run: Any) -> float:
        start = time.perf_counter()
        run()
        return (time.perf_counter() - start) * 1e3

    def frame(tracer: fg.FastTracer) -> None:
        tracer.run()
        tracer.wait()

    with common.timed_section(gpu=True) as record, common.cpu_slots(1), common.gpu_exclusive():
        device = fg.acquire_device()
        info = device.adapter.info
        tracer = fg.FastTracer(device, max_rays=1_200_000, max_segments=400_000, max_depth=16)
        tracer.set_table(arrays)
        tracer.set_rays(pos, direction, n_display=n_roots // 10)
        tracer.wait()
        first_ms = clocked(lambda: frame(tracer))
        for i in range(samples):
            fg.move_part(arrays, moved_part, (1e-3 * (-1.0) ** i, 0.0, 0.0))
            with record.sample():
                tracer.set_table(arrays)
                frame(tracer)
        counters = tracer.read_counters()
        fence_ms = [clocked(tracer.wait) for _ in range(8)]
        deep = fg.FastTracer(device, max_rays=1_200_000, max_segments=400_000, max_depth=fg.MAX_DEPTH)
        deep.set_table(arrays)
        deep.set_rays(pos, direction, n_display=n_roots // 10)
        deep.wait()
        deep_ms = [clocked(lambda: frame(deep)) for _ in range(max(samples // 4, 3))]
    return record.timing(
        adapter=f"{info['device']} | {info['backend_type']}",
        first_frame_ms=first_ms,
        fence_median_ms=float(np.median(fence_ms)),
        depth_32_median_ms=float(np.median(deep_ms)),
        counters=counters,
        n_roots=n_roots,
        n_display=n_roots // 10,
    )


def run_other_adapters(n: int, n_rays: int) -> dict[str, Any]:
    """Part 5: the probes and a small trace on the other adapters of this PC. Non-gating: it shows portability."""
    out: dict[str, Any] = {}
    for label, kwargs in (("D3D12", {"backend": "D3D12"}), ("software", {"backend": "D3D12", "software": True})):
        try:
            with common.gpu_exclusive():
                device = fg.acquire_device(**kwargs)
                entry: dict[str, Any] = {"adapter": device.adapter.info["device"]}
                for place in ("origin", "+500 tilted"):
                    table = _lens_table(*PLACEMENTS[place])
                    probe = fg.SagProbe(device, table)
                    for name, file_name, surface in KIND_CASES:
                        index, row = _row_of(table, file_name, surface)
                        stats = sag_stats(probe, index, row, fg.surface_points(row.extent, n, seed=14))
                        entry[f"{name} @ {place}"] = {k: stats[k] for k in ("z_max", "grad_max", "n_grad_fail")}
                table = fg.demo_scene()
                pos, direction = fg.demo_rays(n_rays, seed=42)
                cpu = fg.cpu_trace(table, pos, direction, max_depth=fg.MAX_DEPTH)
                events, _ = trace_pair(device, table, cpu, pos, direction)
                result = fg.compare_events(events, cpu, WL_LENS_UM)
                entry["demo"] = {k: result[k] for k in ("terminal_agreement", "pos_max_mm", "opl_max_waves")}
        except Exception as exc:  # noqa: BLE001 - another adapter failing is a result, not a crash of the experiment
            entry = {"error": f"{type(exc).__name__}: {exc}"[:500]}
        out[label] = entry
    return out


def _worst(results: dict[str, Any], stratum: str, field: str) -> tuple[float, str]:
    best, where = -math.inf, ""
    for place, strata in results.items():
        value = strata[stratum][field]
        if value > best:
            best, where = value, place
    return best, where


def _round_up(value: float, digits: int = 2) -> float:
    if value <= 0.0:
        return 0.0
    magnitude = 10.0 ** (math.floor(math.log10(value)) - digits + 1)
    return math.ceil(value / magnitude) * magnitude


def _timing_criterion(timing: dict[str, Any]) -> common.Criterion:
    return common.Criterion(
        "E4 기준 유지: 추적 시간 p95 (20만 광선, 부품 10, 분할기 2, 표시 2만)",
        timing["p95_ms"],
        FRAME_BUDGET_MS,
        "<=",
        unit="ms",
        note="공식 측정 전까지 잠정, 렌더링 제외; 프레임 전체는 E4가 판정",
    )


def sag_facts(sag: dict[str, Any]) -> dict[str, Any]:
    """What the plan's gate, the stress strata and the input floor say, per kind: for the notes and proposals."""
    every = [s for places in sag.values() for strata in places.values() for s in strata.values()]
    uniform = [strata["uniform"] for places in sag.values() for strata in places.values()]
    rods = [
        strata[stratum]
        for name, places in sag.items()
        if "45-940" in name
        for strata in places.values()
        for stratum in ("uniform", "rim")
    ]
    fails = [s["g_min_grad_fail"] for s in every if s["g_min_grad_fail"] is not None]
    floors = [s["g_min_input_floor_above_limit"] for s in rods if s["g_min_input_floor_above_limit"] is not None]
    worst = {name: places for name, places in sag.items()}
    return {
        "g_min_grad_fail": min(fails) if fails else None,
        "rod_g_min_input_floor_above_limit": min(floors) if floors else None,
        "normal_max_uniform_rad": max(s["normal_max_rad"] for s in uniform),
        "normal_max_any_rad": max(s["normal_max_rad"] for s in every),
        "z_max_any_stratum_mm": max(s["z_max"] for s in every),
        "z_e2e_max_mm": {n: max(p["uniform"]["z_e2e_max"] for p in v.values()) for n, v in worst.items()},
        "n_z_e2e_fail": {n: max(p["uniform"]["n_z_e2e_fail"] for p in v.values()) for n, v in worst.items()},
        "n_grad_fail": {n: [p["uniform"]["n_grad_fail"] for p in v.values()] for n, v in worst.items()},
        "grad_max_vertex": {n: max(p["vertex"]["grad_max"] for p in v.values()) for n, v in worst.items()},
    }


def build_criteria(
    sag: dict[str, Any], newton: dict[str, Any], scenes: dict[str, Any], timing: dict[str, Any], limit_pos: float
) -> list[common.Criterion]:
    """The plan's gate, per kind; every number from this run."""
    criteria: list[common.Criterion] = []
    for name, _, _ in KIND_CASES:
        value, place = _worst(sag[name], "uniform", "z_max")
        where = f"{name} @ {place}"
        criteria.append(common.Criterion("WGSL sag z (같은 입력, 균일 10만 점)", value, Z_LIMIT_MM, "<=", where, "mm"))
        value, place = _worst(sag[name], "uniform", "grad_max")
        where = f"{name} @ {place}"
        criteria.append(common.Criterion("WGSL sag 기울기 (같은 입력, 균일 10만 점)", value, GRAD_LIMIT, "<=", where))
        rays = [v["30deg"] for v in newton[name].values()]
        evaluations = max(v["newton_max"] for v in rays)
        criteria.append(
            common.Criterion("Newton sag 평가 횟수 최대 (30° 이내)", evaluations, NEWTON_LIMIT, "<=", name, "회")
        )
        lost = sum(v["n_lost_to_limit"] for v in rays)
        criteria.append(common.Criterion("한도 8회로 잃은 교점 (한도 32회 대비)", lost, 0, "==", name, "개"))
    signature_min = min(s["terminal_agreement"] for s in scenes.values())
    criteria.append(
        common.Criterion("서명 일치 (기준 장면 최소)", signature_min, SIGNATURE_MIN, ">=", "말단 경로 기준")
    )
    seed_note = "시드는 원점 근처 LA1131 시제품 값. 넘으면 계획의 복구(측정 × 1.5)"
    for title, key, seed in (
        ("OPL RMS, 시드 대비", "opl_rms_waves", SEED_OPL_RMS_WAVES),
        ("OPL 최대, 시드 대비", "opl_max_waves", SEED_OPL_MAX_WAVES),
    ):
        label = max(scenes, key=lambda s: scenes[s][key])
        criteria.append(common.Criterion(title, scenes[label][key], seed, "<=", label, "파장", seed_note))
    view_px = min(s["span_mm"] for s in scenes.values()) / WINDOW_SHORT_PX
    criteria.append(
        common.Criterion(
            "제안 위치 상한 ≤ 표시 1 px (가장 작은 기준 장면을 창에 맞춘 보기)",
            limit_pos,
            view_px,
            "<=",
            unit="mm",
            note=f"창 짧은 변 {WINDOW_SHORT_PX} px 가정(계획에 없음)",
        )
    )
    criteria.append(_timing_criterion(timing))
    return criteria


def build_notes(
    facts: dict[str, Any], scenes: dict[str, Any], demo: dict[str, Any], seed: dict[str, Any], limit_pos: float
) -> list[str]:
    """The Korean notes: every number comes from this run's results."""
    px_part = 3.0 / WINDOW_SHORT_PX
    px_detector = 0.3 / WINDOW_SHORT_PX
    rod, rod2 = "TOROIDAL 45-940 S1", "TOROIDAL 45-940 S2"
    cone = "ODDASPHE AX2510-A S2"
    z_e2e = facts["z_e2e_max_mm"]
    notes = []
    if facts["g_min_grad_fail"] is not None:
        floor = facts["rod_g_min_input_floor_above_limit"]
        floor_text = f"|g| ≈ {floor:.1f}" if floor is not None else "없음"
        counts = facts["n_grad_fail"][rod] + facts["n_grad_fail"][rod2]
        notes.append(
            "45-940은 막대 렌즈(R = 1.5 mm = 반구경)라 림에서 기울기가 무한대로 간다. "
            f"기울기 오차가 1e-4를 넘는 점은 균일 10만 점 중 {min(counts)}~{max(counts)}점이고, "
            f"실패가 시작되는 가장 작은 |g|는 {facts['g_min_grad_fail']:.1f}이다. "
            f"f32 위치의 반 ulp 안에서 참 기울기가 이미 1e-4 넘게 변하는 경계가 {floor_text}이므로, "
            "그 위에서는 위치가 f32인 한 기울기를 이 상한까지 정할 수 없다."
        )
        notes.append(
            f"같은 점의 단위 법선 각도 오차는 균일 표본 최대 {facts['normal_max_uniform_rad']:.2e} rad, "
            f"림 표본까지 최대 {facts['normal_max_any_rad']:.2e} rad이다. "
            "추적은 법선을 쓰므로 기울기가 발산해도 안정하다. "
            "결정 필요: AC-27의 기울기를 |g| 제한 구간에만 적용하고 그 밖은 법선 각도로 판정할지"
            "(proposals의 ac27.slope_gate_max_abs_g, ac27.max_normal_rad)."
        )
    notes.append(
        "입력 반올림까지 포함한 z(반올림 전 점과 비교)는 45-940 최대 "
        f"{z_e2e[rod]:.2e} mm, 초과 {facts['n_z_e2e_fail'][rod]}점(±500 mm, 위치 반올림 × 기울기). "
        f"나머지 종은 LA1131 {z_e2e['STANDARD LA1131 S1']:.2e}, "
        f"AL100200G {z_e2e['EVENASPH AL100200G S1']:.2e}, AX2510-A {z_e2e[cone]:.2e} mm."
    )
    notes.append(
        f"원뿔 꼭짓점(AX2510-A): 꼭짓점 표본(r ≥ 1e-6 mm)의 기울기 오차 최대 {facts['grad_max_vertex'][cone]:.2e}. "
        "r = 0에서 기울기는 정의상 0이고 방향은 불연속이다."
    )
    notes.append(
        f"위치 상한 제안 {limit_pos:.2e} mm: 작은 부품 확대(45-940 높이 3 mm가 창 높이, 1 px = {px_part:.2e} mm)에서 "
        f"{limit_pos / px_part:.2f} px, S-LI 검출면 ±0.15 mm 확대(1 px = {px_detector:.2e} mm)에서 "
        f"{limit_pos / px_detector:.2f} px."
    )
    worst = max(scenes, key=lambda s: scenes[s]["opl_max_waves"])
    notes.append(
        f"OPL 비교는 경로(서명, 면)마다 평균을 뺀 값이고 최대는 {worst}이다. "
        "OPL이 1024 mm를 넘으면 f32의 1 ulp는 1.2e-4 mm(0.6328 µm에서 0.19 파장)이고, "
        "45° 면에서는 횡 오차가 그대로 OPL 차이가 된다. "
        f"시드 장면(LA1131, r = 10 mm, 상면까지 약 50 mm, 면이 모두 광축에 수직)을 이 추적기로 다시 재면 "
        f"RMS {seed['opl_rms_waves']:.4f}, 최대 {seed['opl_max_waves']:.4f} 파장이다(시드 0.005, 0.019). "
        "f32 OPL은 표시 전용이다(spec L62)."
    )
    notes.append(
        "demo_scene(기준 장면 아님, 원뿔 꼭짓점과 막대 림 포함): "
        f"위치 최대 {demo['pos_max_mm']:.2e} mm(99 % {demo['pos_p99_mm']:.2e}), 방향 최대 {demo['dir_max']:.2e}, "
        f"OPL 최대 {demo['opl_max_waves']:.2f} 파장, 서명 일치 {demo['terminal_agreement']:.6f}. "
        f"방향 오차는 AX2510-A S2에서 {demo['by_event']['AX:S2/0']['dir_max']:.2e}, "
        f"45-940 S2에서 {demo['by_event']['TO:S2/0']['dir_max']:.2e}로 생기고(원뿔 꼭짓점, 막대 림), "
        f"LA1131 S2에서는 {demo['by_event']['LA:S2/0']['dir_max']:.2e}이다."
    )
    notes.append(
        "Intel Vulkan 드라이버는 (p - hi) - lo를 p - (hi + lo)로 재결합한다: "
        "GPU 지역 좌표가 재결합한 식의 f32 재현과 1 ulp로 일치하고 원래 식과는 1e-5 mm 달랐다. "
        "그래서 잔차를 회전 뒤 지역 좌표에서 뺀다(intersect.wgsl to_local, 대조 origin_lo). 다른 GPU는 미검증이다."
    )
    notes.append(
        "wgpu 0.32.0의 queue.on_submitted_work_done은 TypeError를 낸다"
        "(_api.py:4083 콜백 인자 3개, webgpu.h:1468은 4개). "
        "시간은 4바이트 복사·매핑 펜스로 끝낸다(fence_median_ms). 계획 408의 측정법이므로 E4가 알아야 한다."
    )
    return notes


def main() -> None:
    ckpt = common.checkpoint(EXP)
    rev = rev_key()
    quick = common.quick()
    sizes = (
        {"uniform": 2_000, "rim": 500, "vertex": 500}
        if quick
        else {"uniform": 100_000, "rim": 20_000, "vertex": 20_000}
    )
    n_rays = 1_000 if quick else 100_000
    n_newton = 2_000 if quick else 100_000
    timing_samples, timing_roots = (5, 20_000) if quick else (40, 200_000)
    placements = QUICK_PLACEMENTS if quick else tuple(PLACEMENTS)

    if common.official():
        previous = common.read_result(EXP)
        if previous is None:
            raise RuntimeError("the official run re-times E5 only; run the accuracy part first")
        timing = run_timing(timing_samples, timing_roots)
        kept = [c for c in previous["criteria"] if not c["name"].startswith("E4 기준 유지")]
        criteria = [
            common.Criterion(c["name"], c["value"], c["limit"], c["op"], c["case"], c["unit"], c["note"]) for c in kept
        ]
        criteria.append(_timing_criterion(timing))
        common.write_result(
            EXP,
            previous["verdict"],
            previous["summary_ko"],
            criteria,
            recovery=previous["recovery"],
            proposals=previous["proposals"],
            negative_controls=previous["negative_controls"],
            checked_range=previous["checked_range"],
            timing=timing,
            params=previous["params"],
            notes_ko=previous["notes_ko"],
        )
        return

    with common.cpu_slots(1):
        sag = run_sag(ckpt, rev, sizes, placements)
        synthetic = run_synthetic(ckpt, rev, sizes["uniform"])
        newton = run_newton(ckpt, rev, n_newton, placements)
        scenes = {}
        for label, scene, offset in fg.reference_scenes():
            scenes[label] = scene_stats(ckpt, rev, label, scene, offset, n_rays)
        demo = demo_stats(ckpt, rev, n_rays)
        seed = seed_stats(ckpt, rev, n_rays)
        adapters = ckpt.get({"rev": rev, "part": "adapters", "quick": quick})
        if adapters is None:
            adapters = ckpt.put(
                {"rev": rev, "part": "adapters", "quick": quick},
                run_other_adapters(min(sizes["uniform"], 20_000), min(n_rays, 20_000)),
            )

    worst_scene = {
        key: max(s[key] for s in scenes.values()) for key in ("pos_max_mm", "opl_rms_waves", "opl_max_waves", "dir_max")
    }
    limits = {
        "pos": _round_up(worst_scene["pos_max_mm"] * RECOVERY_FACTOR),
        "opl_rms": _round_up(worst_scene["opl_rms_waves"] * RECOVERY_FACTOR),
        "opl_max": _round_up(worst_scene["opl_max_waves"] * RECOVERY_FACTOR),
    }

    with common.cpu_slots(1):
        controls = negative_controls(sizes, n_rays, limits)

    timing = run_timing(timing_samples, timing_roots)

    criteria = build_criteria(sag, newton, scenes, timing, limits["pos"])
    facts = sag_facts(sag)
    failed = [c for c in criteria if not c.passed]
    outside_recovery = [c for c in failed if "시드 대비" not in c.name]
    recovery = []
    if any("시드 대비" in c.name for c in failed):
        recovery.append(f"AC-26 상한 = 측정 × {RECOVERY_FACTOR} (계획 409): 기준 장면의 경로가 시드 장면보다 길다")
    verdict = "사용자 보고" if outside_recovery else ("복구" if recovery else "합격")
    grad_failed = [c.case for c in failed if "기울기" in c.name]
    z_worst = max(c.value for c in criteria if "sag z" in c.name)
    newton_worst = max(c.value for c in criteria if c.name.startswith("Newton"))
    summary = (
        f"z 최대 {z_worst:.1e} mm; 기울기 초과 {len(grad_failed)}건({', '.join(grad_failed) or '없음'}); "
        f"Newton 최대 {newton_worst}회; f32 위치 최대 {worst_scene['pos_max_mm']:.2e} mm, "
        f"OPL RMS {worst_scene['opl_rms_waves']:.3f}, 최대 {worst_scene['opl_max_waves']:.3f} 파장; "
        f"서명 일치 {min(s['terminal_agreement'] for s in scenes.values()):.5f}; "
        f"추적 p95 {timing['p95_ms']:.1f} ms(잠정)"
    )
    proposals = {
        "ac26.max_pos_mm": limits["pos"],
        "ac26.max_opl_rms_waves": limits["opl_rms"],
        "ac26.max_opl_waves": limits["opl_max"],
        "ac26.min_signature_agreement": SIGNATURE_MIN,
        "ac27.max_z_mm": Z_LIMIT_MM,
        "ac27.max_slope": GRAD_LIMIT,
    }
    if facts["g_min_grad_fail"] is not None:
        proposals["ac27.slope_gate_max_abs_g"] = math.floor(facts["g_min_grad_fail"] / RECOVERY_FACTOR)
        proposals["ac27.max_normal_rad"] = _round_up(facts["normal_max_uniform_rad"] * RECOVERY_FACTOR)
    common.write_detail(
        EXP,
        {
            "sag": sag,
            "synthetic": synthetic,
            "newton": newton,
            "scenes": scenes,
            "demo_scene": demo,
            "seed_scene": seed,
            "other_adapters": adapters,
        },
    )
    common.write_result(
        EXP,
        verdict,
        summary,
        criteria,
        recovery=recovery,
        proposals=proposals,
        negative_controls=controls,
        checked_range={
            "kinds": [c[0] for c in KIND_CASES],
            "placements_mm": {k: {"position": v[0], "axis": v[1]} for k, v in PLACEMENTS.items() if k in placements},
            "points_per_case": sizes,
            "newton_rays": {"n": n_newton, "theta_deg": [30, 60], "distance_mm": [1, 1000]},
            "scenes": list(scenes),
            "rays_per_scene": n_rays,
            "not_checked": [
                "구면·비구면을 두 번 지나는 현의 둘째 근 탐색(FastRays에 없음, plan 168은 PreciseRays 전용)",
                "두께 0 면 순서 규칙(plan 164): t > -T_EPS 허용만, 부품 내 순서는 미구현",
                "ODDASPHE r < 1e-6 mm, 정확한 꼭짓점 1점 외",
                "광축에서 60°를 넘는 Newton 광선",
                "NVIDIA·AMD (이 PC에 없음)",
            ],
        },
        timing=timing,
        params={
            "sizes": sizes,
            "n_rays": n_rays,
            "t_eps_f32_mm": fg.T_EPS_F32,
            "newton_tol_f32_mm": fg.NEWTON_TOL_F32,
            "worst_scene": worst_scene,
            "limits": limits,
            "facts": facts,
            "demo_scene": {
                k: demo[k]
                for k in ("pos_max_mm", "pos_p99_mm", "dir_max", "opl_rms_waves", "opl_max_waves", "terminal_agreement")
            },
            "seed_scene": {k: seed[k] for k in ("pos_max_mm", "opl_rms_waves", "opl_max_waves")},
        },
        notes_ko=build_notes(facts, scenes, demo, seed, limits["pos"]),
    )
    print(summary)
    for criterion in criteria:
        mark = "OK " if criterion.passed else "NG "
        print(mark, criterion.name, criterion.case, criterion.value, criterion.op, criterion.limit)
    for control in controls:
        print("CTRL", control["ok"], control["name"], control["observed"])


if __name__ == "__main__":
    main()
