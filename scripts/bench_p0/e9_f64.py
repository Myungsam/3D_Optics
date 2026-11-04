"""E9: GPU f64 with aspheres and branching against CPU f64, adapter pre-check, shared device (plan 174-176, row 413).

Re-run from a clean checkout, nothing else needed (about 20 minutes, checkpointed, one CPU slot)::

    uv run python scripts/bench_p0/e9_f64.py
    OPTRAY_BENCH_QUICK=1 uv run python scripts/bench_p0/e9_f64.py   # smoke test, results outside the repo

With ``OPTRAY_BENCH_OFFICIAL=1`` (the lead's drain) only part 8 runs and everything else comes from the result on disk.

Parts, all against ``proto/fast_gpu.py`` with ``real="f64"`` (the f64 tracer is the f32 shader source through its one
alias, so the two cannot drift; the only f64 shader file here is the arithmetic probe):

1. **Adapter pre-check.** Each adapter of this PC in a fresh process: what ``adapter.features`` promises against what a
   device then really does, and the cold cost. The ways it goes wrong: ``required_features``, which refuses this native
   feature, ``preferred_features`` on an adapter without it, and ``preconfigure_default_device`` too late.
2. **Arithmetic.** ``shaders/arith_f64.wgsl`` against strict IEEE (numpy): are add, subtract, multiply, divide, square
   root correctly rounded in f64, does the driver reassociate, contract to FMA or erase TwoSum, are denormals kept.
3. **Sag and intersection.** Four kinds and the synthetic surfaces that use every WGSL term, ±500 mm placements, 53-bit
   inputs (``fg.surface_points`` rounds to f32, whose squares are exact in f64 and would hide rounding).
4. **Tracer.** Same f64 rays on both sides, events matched by (root, signature): the §7 reference scenes, ``demo_scene``
   at 1 M roots (four kinds, two splitters), every loadable lens copy, and branching stress: a cavity, a splitter grid
   with R = 0.3, repeated hits on one surface, total internal reflection, rim, mismatch, aperture, an ideal lens both
   ways. All counters must agree too. The sign test (f = 100 mm focuses at +100 mm) is here, with its OPL.
5. **Conditioning.** Where the limit cannot mean what it says: near a tangent, at a cone apex, at a critical angle. Each
   number stands next to CPU f64 against itself in a rigidly moved bench (``rigid_motion``): the same rays, the same
   code, only other rounding. Rays closer than ``TANGENT_COS`` to a tangent are reported apart, with their counts.
6. **Self-check** (plan 176, 1,000 rays). Cost, false alarms over many seeds, and mutation coverage: small planted
   defects in every piece of the shaders must be caught by those 1,000 rays. ``choose_bulk_backend`` is the prototype of
   the decision, tried on the real D3D12 adapter, which has no ``shader-f64``.
7. **Shared device.** Fresh processes with a real ``pygfx`` renderer (offscreen): default device with and without the
   feature (do f32 results and frames change?), f64 on the render device, a separate f64 device (what breaks, what it
   buys), and frames while a bulk job runs in another thread on each of them.
8. **Speed.** GPU f64 against CPU f64 at the plan's thread budget, warm and cold, through ``timed_section``; provisional
   until the lead's drain. A size sweep shows where the GPU's lead goes; the software adapter is the speed control.

Negative controls plant defects in the table and in the shader text.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import common
import numpy as np
from e5_sag import KIND_CASES, PLACEMENTS, synthetic_surfaces
from proto import fast_gpu as fg

from optray.contracts.optics_types import RayBundle
from optray.contracts.zmx_types import make_surface
from optray.glass.catalog import default_glass_provider
from optray.trace.tracer import trace
from optray.zmx.load import load_zmx
from tests.data import bench_scenes as bs

EXP = "E9"

LIMIT_MM = 1e-9
"""Plan row 413 and plan 176."""
SPEED_MIN = 3.0
"""Plan row 413: GPU f64 against CPU f64."""
NEWTON_LIMIT = fg.NEWTON_LIMIT
SELF_CHECK_RAYS = 1000
"""Plan 176."""
SELF_CHECK_SEED = 1729
SELF_CHECK_POWER_REL = 1e-6
"""The prototype's own limit on the ray power, which stays f32 in the shader (types.wgsl): one f32 ulp is 1.2e-7."""
TANGENT_COS = 1e-3
"""Rays within 0.06° of the tangent plane are reported apart from the gate: the root moves by (round-off) / cos i."""
WL_MM = 1000.0
"""``compare_events`` divides OPL by the wavelength: "waves" of 1000 µm come out in mm."""
WL_LENS_UM = 0.5876
CPU_BUDGET_THREADS = 4
"""``engine/scheduler.py``: LANE_THREAD_BUDGET, what a CPU f64 job may use."""
CHILD_MARK = "E9CHILD "
QUICK_PLACEMENTS = ("origin", "+500 tilted")
FLOAT = {"f32": np.float32, "f64": np.float64}

STATUS_NO_F64 = "이 GPU에는 shader-f64가 없어 대량 광선을 CPU f64로 계산합니다"
STATUS_SELF_CHECK_FAILED = "GPU f64 자기 검사가 실패해 대량 광선을 CPU f64로 계산합니다"
STATUS_GPU_F64 = "대량 광선을 GPU f64로 계산합니다"


def sizes() -> dict[str, int]:
    if common.quick():
        return {
            "arith": 4096,
            "scene_rays": 1000,
            "demo_chunk": 2000,
            "demo_chunks": 1,
            "sag_uniform": 2000,
            "sag_stress": 500,
            "hit_rays": 2000,
            "zmx_rays": 500,
            "branch_rays": 200,
            "stress_rays": 2000,
            "false_alarm_seeds": 5,
            "view_roots": 2000,
            "view_frames": 5,
            "speed_roots": 2000,
            "speed_single": 5000,
            "speed_samples": 2,
            "cold_samples": 1,
        }
    return {
        "arith": 1 << 20,
        "scene_rays": 100_000,
        "demo_chunk": 200_000,
        "demo_chunks": 5,
        "sag_uniform": 1_000_000,
        "sag_stress": 200_000,
        "hit_rays": 1_000_000,
        "zmx_rays": 100_000,
        "branch_rays": 2000,
        "stress_rays": 200_000,
        "false_alarm_seeds": 300,
        "view_roots": 200_000,
        "view_frames": 40,
        "speed_roots": 200_000,
        "speed_single": 1_000_000,
        "speed_samples": 5,
        "cold_samples": 3,
    }


def measuring_source() -> str:
    """This file down to the line that says nothing below it changes what was measured."""
    this_file = (common.BENCH_P0 / "e9_f64.py").read_text(encoding="utf-8")
    return this_file.rsplit("# ---- the result: rev_key stops here", 1)[0]


def rev_key() -> str:
    """Changes with any code behind a checkpointed value; the notes and the criteria at the end of this file are not."""
    digest = hashlib.sha256()
    digest.update(measuring_source().encode("utf-8"))
    files = [common.BENCH_P0 / "e5_sag.py", common.BENCH_P0 / "proto" / "fast_gpu.py"]
    names = ("types", "sag", "intersect", "probe", "control", "trace", "arith_f64")
    files += [fg.SHADER_DIR / f"{name}.wgsl" for name in names]
    for path in files:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def device_limits(adapter: Any) -> dict[str, int]:
    """The buffer limits the tracer wants, as ``fg.acquire_device`` asks them."""
    return {
        "max_storage_buffer_binding_size": min(2**31 - 4, adapter.limits["max-storage-buffer-binding-size"]),
        "max_buffer_size": min(2**32 - 4, adapter.limits["max-buffer-size"]),
    }


# ---- part 2: arithmetic ---------------------------------------------------------


def run_arith(device: Any, real: str, entry: str, inputs: np.ndarray) -> np.ndarray:
    """(N, 4) results of one entry point of ``arith_f64.wgsl``."""
    import wgpu

    float_type = FLOAT[real]
    code = fg.load_wgsl("types", "arith_f64", real=real)
    pipeline = device.create_compute_pipeline(
        layout="auto", compute={"module": device.create_shader_module(code=code), "entry_point": entry}
    )
    data = np.asarray(inputs, dtype=float_type)
    source = device.create_buffer_with_data(data=data.tobytes(), usage=wgpu.BufferUsage.STORAGE)
    output = device.create_buffer(size=source.size, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    bind = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[
            {"binding": 0, "resource": {"buffer": source, "offset": 0, "size": source.size}},
            {"binding": 1, "resource": {"buffer": output, "offset": 0, "size": output.size}},
        ],
    )
    encoder = device.create_command_encoder()
    compute = encoder.begin_compute_pass()
    compute.set_pipeline(pipeline)
    compute.set_bind_group(0, bind)
    compute.dispatch_workgroups((len(data) + 255) // 256)
    compute.end()
    device.queue.submit([encoder.finish()])
    return np.frombuffer(device.queue.read_buffer(output), dtype=float_type).reshape(-1, 4).copy()


def _ulps(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """|got - want| in units of the spacing at ``want``; f64 holds any f32 difference exactly."""
    return np.abs(got.astype(np.float64) - want.astype(np.float64)) / np.spacing(np.abs(want)).astype(np.float64)


def _agreement(got: np.ndarray, want: np.ndarray) -> dict[str, float]:
    return {"exact_fraction": float(np.mean(got == want)), "ulp_max": float(np.max(_ulps(got, want)))}


def classify_reassociation(got: np.ndarray, strict: np.ndarray, moved: np.ndarray) -> str:
    """What the compiler did with (a - b) - c, on inputs where that and a - (b + c) differ."""
    differ = strict != moved
    if not differ.any():
        raise ValueError("these inputs cannot tell the two forms apart")
    if np.mean(got[differ] == strict[differ]) >= 0.99:
        return "strict"
    if np.mean(got[differ] == moved[differ]) >= 0.99:
        return "reassociated"
    return "mixed"


def two_prod_error(a: np.ndarray, b: np.ndarray, product: np.ndarray) -> np.ndarray:
    """Exact a * b - round(a * b) in strict IEEE: through f64 for f32, by Veltkamp and Dekker for f64."""
    if a.dtype == np.float32:
        return (a.astype(np.float64) * b.astype(np.float64) - product.astype(np.float64)).astype(np.float32)
    split = 134217729.0  # 2^27 + 1

    def halves(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scaled = split * x
        high = scaled - (scaled - x)
        return high, x - high

    a_hi, a_lo = halves(a)
    b_hi, b_lo = halves(b)
    return a_lo * b_lo - (((product - a_hi * b_hi) - a_lo * b_hi) - a_hi * b_lo)


def arith_report(device: Any, real: str, n: int, seed: int = 90) -> dict[str, Any]:
    """Bit comparison of the GPU's arithmetic with strict IEEE evaluated by numpy, in ``real``."""
    float_type = FLOAT[real]
    rng = np.random.default_rng(seed)
    eps = float(np.finfo(float_type).eps)

    def wide(size: int, low: int = -6, high: int = 11) -> np.ndarray:
        magnitude = rng.uniform(1.0, 2.0, size) * 2.0 ** rng.integers(low, high, size)
        return (magnitude * rng.choice((-1.0, 1.0), size)).astype(float_type)

    zeros = np.zeros(n, dtype=float_type)
    report: dict[str, Any] = {"n": n, "real": real}
    v = np.column_stack([wide(n), wide(n), wide(n), wide(n)])
    a, b, c, d = v.T
    out = run_arith(device, real, "basic", v)
    report["add"] = _agreement(out[:, 0], a + b)
    report["sub"] = _agreement(out[:, 1], a - b)
    report["mul"] = _agreement(out[:, 2], a * b)
    report["div"] = _agreement(out[:, 3], a / b)

    out = run_arith(device, real, "functions", v)
    norm = np.sqrt(a * a + b * b + c * c)
    report["sqrt"] = _agreement(out[:, 0], np.sqrt(np.abs(a)))
    report["length"] = _agreement(out[:, 2], norm)
    report["normalize"] = _agreement(out[:, 3], a / norm)
    terms = np.abs(a * d) + np.abs(b * a) + np.abs(c * b)
    report["dot_error_in_eps_of_terms_max"] = float(np.max(np.abs(out[:, 1] - (a * d + b * a + c * b)) / terms) / eps)

    # (a - b) - c near a = b, |c| below half an ulp of b: the two forms differ by c (E5's origin_lo)
    hi = rng.uniform(256.0, 512.0, n).astype(float_type)
    ulp = np.spacing(hi)
    near = (hi + rng.integers(-8, 9, n).astype(float_type) * ulp).astype(float_type)
    low = (rng.uniform(-0.49, 0.49, n) * ulp).astype(float_type)
    v = np.column_stack([near, hi, low, zeros])
    strict = (near - hi) - low
    moved = near - (hi + low)
    got = run_arith(device, real, "reassociate", v)[:, 0]
    written = run_arith(device, real, "reassociated", v)[:, 0]
    report["reassociation"] = {
        "differ_fraction": float(np.mean(strict != moved)),
        "equal_strict_fraction": float(np.mean(got == strict)),
        "equal_moved_fraction": float(np.mean(got == moved)),
        "written_form_equal_moved_fraction": float(np.mean(written == moved)),
        "behaviour": classify_reassociation(got, strict, moved),
    }

    # TwoSum and Fast2Sum: a large, b much smaller, so the error of a + b is rarely zero
    big = rng.uniform(256.0, 512.0, n).astype(float_type)
    small = (rng.uniform(-1.0, 1.0, n) * 1e-3).astype(float_type)
    out = run_arith(device, real, "two_sum", np.column_stack([big, small, zeros, zeros]))
    s = big + small
    bb = s - big
    true_error = (big - (s - bb)) + (small - bb)
    fast_error = small - (s - big)
    report["two_sum"] = {
        "true_error_nonzero_fraction": float(np.mean(true_error != 0.0)),
        "sum_exact_fraction": float(np.mean(out[:, 0] == s)),
        "error_exact_fraction": float(np.mean(out[:, 1] == true_error)),
        "error_zero_fraction": float(np.mean(out[:, 1] == 0.0)),
        "fast_exact_fraction": float(np.mean(out[:, 2] == fast_error)),
        "fast_zero_fraction": float(np.mean(out[:, 2] == 0.0)),
    }

    # a * b - round(a * b): 0 if the product is rounded first, its exact error if contracted to FMA
    a = rng.uniform(1.0, 2.0, n).astype(float_type)
    b = rng.uniform(1.0, 2.0, n).astype(float_type)
    p = a * b
    exact = two_prod_error(a, b, p)
    got = run_arith(device, real, "contraction", np.column_stack([a, b, p, zeros]))[:, 0]
    report["contraction"] = {
        "true_error_nonzero_fraction": float(np.mean(exact != 0.0)),
        "zero_fraction": float(np.mean(got == 0.0)),
        "equal_exact_error_fraction": float(np.mean(got[exact != 0.0] == exact[exact != 0.0])),
    }

    tiny = (rng.integers(1, 1 << 16, 256) * float(np.finfo(float_type).smallest_subnormal)).astype(float_type)
    one = np.ones(256, dtype=float_type)
    report["denormal"] = {
        "add_kept_fraction": float(
            np.mean(run_arith(device, real, "basic", np.column_stack([tiny, tiny, tiny, one]))[:, 0] == tiny + tiny)
        ),
        "mul_kept_fraction": float(
            np.mean(run_arith(device, real, "basic", np.column_stack([tiny, one, tiny, one]))[:, 2] == tiny)
        ),
    }
    return report


# ---- rigid motion: CPU f64 against itself ----------------------------------------


def rigid_motion(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A random rotation and a shift of tens of mm: the same geometry, all the rounding different."""
    rng = np.random.default_rng(seed)
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    if np.linalg.det(rotation) < 0.0:
        rotation[:, 0] = -rotation[:, 0]
    return rotation, rng.uniform(-40.0, 40.0, 3)


def moved_table(table: fg.FastTable, motion: tuple[np.ndarray, np.ndarray]) -> fg.FastTable:
    """The table in the moved bench. Local frames and shapes are untouched: only the placements change."""
    rotation, shift = motion
    rows = [replace(r, rotation=rotation @ r.rotation, origin=rotation @ r.origin + shift) for r in table.rows]

    def moved(spheres: np.ndarray) -> np.ndarray:
        out = spheres.copy()
        out[:, :3] = spheres[:, :3] @ rotation.T + shift
        return out

    return fg.FastTable(rows, moved(table.bound), moved(table.part_bound))


def moved_rays(
    pos: np.ndarray, direction: np.ndarray, motion: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    rotation, shift = motion
    return pos @ rotation.T + shift, direction @ rotation.T


def events_of_cpu(cpu: fg.CpuTrace, motion: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """A CPU trace as a GPU event array, carried back from the moved bench: for ``compare_events``."""
    pos, direction = cpu.pos, cpu.dir
    if motion is not None:
        rotation, shift = motion
        pos, direction = (pos - shift) @ rotation, direction @ rotation
    out = np.zeros(len(cpu.root), dtype=fg.event_dtype("f64"))
    out["pos_opl"][:, :3] = pos
    out["pos_opl"][:, 3] = cpu.opl
    out["dir_power"][:, :3] = direction
    out["dir_power"][:, 3] = cpu.power
    out["tag"] = np.column_stack([cpu.root, cpu.sig, cpu.code, cpu.depth])
    return out


# ---- comparing events ------------------------------------------------------------


def _event_keys(root: np.ndarray, sig: np.ndarray) -> np.ndarray:
    return (np.asarray(root, np.uint64) << np.uint64(32)) | np.asarray(sig, np.uint64)


def matched_errors(events: np.ndarray, cpu: fg.CpuTrace) -> dict[str, np.ndarray]:
    """Per matched event: root, code, position, direction, OPL and relative power errors against the CPU."""
    key_gpu = _event_keys(events["tag"][:, 0], events["tag"][:, 1])
    key_cpu = _event_keys(cpu.root, cpu.sig)
    order_g, order_c = np.argsort(key_gpu), np.argsort(key_cpu)
    _, ig, ic = np.intersect1d(key_gpu[order_g], key_cpu[order_c], return_indices=True)
    ig, ic = order_g[ig], order_c[ic]
    return {
        "root": cpu.root[ic],
        "code": cpu.code[ic],
        "pos": np.linalg.norm(np.asarray(events["pos_opl"][ig, :3], np.float64) - cpu.pos[ic], axis=1),
        "dir": np.linalg.norm(np.asarray(events["dir_power"][ig, :3], np.float64) - cpu.dir[ic], axis=1),
        "opl": np.abs(np.asarray(events["pos_opl"][ig, 3], np.float64) - cpu.opl[ic]),
        "power_rel": np.abs(np.asarray(events["dir_power"][ig, 3], np.float64) - cpu.power[ic]) / cpu.power[ic],
    }


def compare(events: np.ndarray, cpu: fg.CpuTrace, table: fg.FastTable | None = None) -> dict[str, Any]:
    """``fg.compare_events`` in mm with what the f64 limit needs on top. All plain numbers, ready for a checkpoint."""
    base = fg.compare_events(events, cpu, WL_MM)
    errors = matched_errors(events, cpu)
    physical = errors["code"] != fg.CODE_ESCAPE
    stats: dict[str, Any] = {
        "n_events": base["n_cpu_events"],
        "n_unmatched": base["n_gpu_events"] + base["n_cpu_events"] - 2 * base["n_matched"],
        "terminal_agreement": base["terminal_agreement"],
        "pos_max_mm": base["pos_max_mm"],
        "pos_p99_mm": base["pos_p99_mm"],
        "opl_max_mm": base["opl_raw_max_waves"],
        "dir_max": base["dir_max"],
        "escape_pos_max_mm": base["escape_pos_max_mm"],
        "power_rel_max": float(errors["power_rel"].max(initial=0.0)),
        "n_pos_over": int(np.count_nonzero(errors["pos"][physical] > LIMIT_MM)),
        "n_opl_over": int(np.count_nonzero(errors["opl"][physical] > LIMIT_MM)),
        "n_escape_over": int(np.count_nonzero(errors["pos"][~physical] > LIMIT_MM)),
        "nonzero_pos_fraction": base["nonzero_pos_fraction"],
    }
    if table is not None and physical.any():
        at = int(errors["code"][physical][np.argmax(errors["pos"][physical])])
        stats["worst_surface"] = table.rows[at >> 2].label if at < fg.CODE_ESCAPE else "(rim)"
    return stats


_MERGE_MAX = (
    "pos_max_mm",
    "pos_p99_mm",
    "opl_max_mm",
    "dir_max",
    "escape_pos_max_mm",
    "power_rel_max",
    "noise_pos_max_mm",
    "noise_opl_max_mm",
    "noise_dir_max",
    "noise_escape_pos_max_mm",
)
_MERGE_SUM = ("n_roots", "n_events", "n_unmatched", "n_pos_over", "n_opl_over", "n_escape_over", "noise_n_pos_over")


def merge_stats(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Chunks of one case as one row: maxima and sums, and the worst surface of the worst chunk."""
    merged = dict(parts[0])
    for key in _MERGE_MAX:
        if key in parts[0]:
            merged[key] = max(part[key] for part in parts)
    for key in _MERGE_SUM:
        if key in parts[0]:
            merged[key] = sum(part[key] for part in parts)
    merged["terminal_agreement"] = min(part["terminal_agreement"] for part in parts)
    merged["worst_surface"] = max(parts, key=lambda part: part["pos_max_mm"]).get("worst_surface")
    merged["counters_diff"] = {key: value for part in parts for key, value in part["counters_diff"].items()}
    return merged


# ---- part 4: the tracer ----------------------------------------------------------


def make_tracer(device: Any, cpu: fg.CpuTrace, n_roots: int, real: str = "f64", **kw: Any) -> fg.FastTracer:
    """A tracer sized from the CPU's run of the same rays."""
    return fg.FastTracer(
        device,
        real=real,
        max_rays=max(int(cpu.counters["max_generation"] * 1.2), n_roots) + 1024,
        max_segments=0,
        max_events=int(cpu.counters["event_count"] * 1.2) + 1024,
        **kw,
    )


def noise_of(
    table: fg.FastTable, pos: np.ndarray, direction: np.ndarray, cpu: fg.CpuTrace, seed: int, **cpu_kw: Any
) -> dict[str, Any]:
    """CPU f64 against CPU f64 in a rigidly moved bench, as the same statistics."""
    motion = rigid_motion(seed)
    p2, d2 = moved_rays(pos, direction, motion)
    other = fg.cpu_trace(moved_table(table, motion), p2, d2, **cpu_kw)
    stats = compare(events_of_cpu(other, motion), cpu)
    return {
        "noise_pos_max_mm": stats["pos_max_mm"],
        "noise_opl_max_mm": stats["opl_max_mm"],
        "noise_dir_max": stats["dir_max"],
        "noise_escape_pos_max_mm": stats["escape_pos_max_mm"],
        "noise_n_pos_over": stats["n_pos_over"],
        "noise_n_unmatched": stats["n_unmatched"],
    }


COUNTERS_COMPARED = (
    "escaped",
    "absorbed",
    "vignetted",
    "rim_absorbed",
    "medium_mismatch",
    "depth_limited",
    "low_power",
    "tir",
    "newton_failed",
    "rays_traced",
    "event_count",
    "max_generation",
    "ray_overflow",
)


def counters_diff(cpu: fg.CpuTrace, counters: dict[str, int]) -> dict[str, list[int]]:
    """The counters on which the two tracers disagree."""
    return {
        key: [cpu.counters[key], counters[key]]
        for key in COUNTERS_COMPARED
        if cpu.counters.get(key) != counters.get(key)
    }


def trace_case(
    device: Any,
    table: fg.FastTable,
    pos: np.ndarray,
    direction: np.ndarray,
    *,
    noise_seed: int | None = 5,
    tracer: fg.FastTracer | None = None,
    **options: Any,
) -> dict[str, Any]:
    """One table and one ray set, GPU f64 against CPU f64. ``options``: n0, section0, max_depth, min_power."""
    gpu_kw = {key: options[key] for key in ("max_depth", "min_power") if key in options}
    ray_kw = {key: options[key] for key in ("n0", "section0") if key in options}
    gpu_kw.setdefault("max_depth", fg.MAX_DEPTH)
    cpu_kw = {**gpu_kw, **ray_kw}
    cpu = fg.cpu_trace(table, pos, direction, **cpu_kw)
    with common.gpu_exclusive():
        if tracer is None:
            tracer = make_tracer(device, cpu, len(pos), **gpu_kw)
        tracer.set_table(table)
        tracer.set_rays(pos, direction, **ray_kw)
        tracer.run()
        events = tracer.read_events()
        counters = tracer.read_counters()
    stats = compare(events, cpu, table)
    stats["n_roots"] = len(pos)
    stats["counters_diff"] = counters_diff(cpu, counters)
    stats["counters"] = {key: counters[key] for key in COUNTERS_COMPARED if counters.get(key)}
    if noise_seed is not None:
        stats.update(noise_of(table, pos, direction, cpu, noise_seed, **cpu_kw))
    return stats


def manifest_files() -> list[str]:
    with open(common.ZMX_DIR / "MANIFEST.csv", encoding="utf-8", newline="") as handle:
        return [row["file"] for row in csv.DictReader(handle)]


def sequential_stats(
    events: np.ndarray, table: fg.FastTable, seq: Any, motion: tuple[np.ndarray, np.ndarray] | None = None
) -> dict[str, Any]:
    """GPU events against ``optray``'s own sequential tracer, which shares no code with the shader or ``cpu_trace``.

    ``cpu_trace`` was written in step with the shader, so a defect common to both would pass every other comparison
    here. Only rays that took the sequential path count: row d at generation d for every row of a single-lens table,
    and valid in the sequential tracer, which knows nothing of surface extents.
    """
    n_rays = len(seq.valid)
    code, depth, root = events["tag"][:, 2], events["tag"][:, 3], events["tag"][:, 0]
    variant = code & 3
    in_order = (code < fg.CODE_ESCAPE) & (code >> 2 == depth) & ((variant == fg.V_THROUGH) | (variant == fg.V_REFLECT))
    sequential = seq.valid & (np.bincount(root[in_order], minlength=n_rays) == len(table.rows))
    pos = np.asarray(events["pos_opl"][:, :3], np.float64)
    direction = np.asarray(events["dir_power"][:, :3], np.float64)
    if motion is not None:
        pos, direction = (pos - motion[1]) @ motion[0], direction @ motion[0]
    worst = {"pos": 0.0, "opl": 0.0, "dir": 0.0}
    for i, row in enumerate(table.rows):
        at = in_order & (code >> 2 == i) & sequential[root]
        k = int(row.label.split(":S")[1]) - seq.start_surface + 1
        worst["pos"] = max(worst["pos"], float(np.linalg.norm(pos[at] - seq.pos[k, root[at]], axis=1).max(initial=0.0)))
        worst["dir"] = max(
            worst["dir"], float(np.linalg.norm(direction[at] - seq.dir[k, root[at]], axis=1).max(initial=0.0))
        )
        opl = np.asarray(events["pos_opl"][at, 3], np.float64)
        worst["opl"] = max(worst["opl"], float(np.abs(opl - seq.opl[k, root[at]]).max(initial=0.0)))
    return {
        "n_valid": int(seq.valid.sum()),
        "n_compared": int(sequential.sum()),
        "pos_max_mm": worst["pos"],
        "opl_max_mm": worst["opl"],
        "dir_max": worst["dir"],
    }


def sequential_run(
    device: Any,
    table: fg.FastTable,
    pos: np.ndarray,
    direction: np.ndarray,
    seq: Any,
    motion: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """``sequential_stats`` of a fresh GPU f64 run of ``table``; ``motion`` says how table and rays were moved."""
    if motion is not None:
        table = moved_table(table, motion)
        pos, direction = moved_rays(pos, direction, motion)
    room = capacity(table, pos, direction)
    with common.gpu_exclusive():
        tracer = fg.FastTracer(device, real="f64", max_segments=0, max_depth=fg.MAX_DEPTH, **room)
        tracer.set_table(table)
        tracer.set_rays(pos, direction)
        tracer.run()
        events = tracer.read_events()
    return sequential_stats(events, table, seq, motion)


def zmx_cases(device: Any, ckpt: Any, rev: str, n: int) -> dict[str, Any]:
    """Every loadable lens copy, GPU f64 against CPU f64: a fan of 10 mrad through 90 % of the first surface.

    Against ``cpu_trace``, and against the project's sequential tracer as built and in a general position.
    """
    glass = default_glass_provider()
    out: dict[str, Any] = {}
    for file_name in manifest_files():
        key = {"rev": rev, "part": "zmx", "file": file_name, "n": n}
        value = ckpt.get(key)
        if value is None:
            result = load_zmx(common.zmx_path(file_name), glass=glass)
            if not result.ok or result.system is None:
                value = {"loadable": False, "reason": str(result.message)[:200]}
            else:
                system = result.system
                builder = fg.TableBuilder(glass)
                wl = system.wavelengths_um[system.primary_wl_index]
                builder.zmx("L", file_name, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=wl, pilot_w_mm=5.0)
                table = builder.build()
                if not table.rows:
                    value = {"loadable": True, "reason": "no surface left in the table"}
                else:
                    radius = 0.9 * min(abs(table.rows[0].extent[1]), abs(table.rows[0].extent[2]))
                    pos, direction = fg.fan_rays(
                        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), n, radius=radius, theta=1e-2, back_mm=30.0, seed=51
                    )
                    value = {"loadable": True, **trace_case(device, table, pos, direction)}
                    seq = trace(system, RayBundle(pos, direction, wl), glass, start_surface=1)
                    value["sequential"] = sequential_run(device, table, pos, direction, seq)
                    value["sequential_moved"] = sequential_run(device, table, pos, direction, seq, rigid_motion(3))
            value = ckpt.put(key, value)
        out[file_name] = value
    return out


def cavity_table() -> fg.FastTable:
    """Two mirrors facing a splitter: every generation doubles until min_power or max_depth stops it."""
    b = fg.TableBuilder()
    b.mirror("A", (0.0, 0.0, 30.0), (0.0, 0.0, 1.0), 20.0)
    b.mirror("B", (0.0, 0.0, -30.0), (0.0, 0.0, 1.0), 20.0)
    b.splitter("S", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 20.0, r=0.5)
    return b.build()


def splitter_grid(size: int = 4, pitch: float = 40.0, r: float = 0.3) -> fg.FastTable:
    """A grid of 45° splitters with R = 0.3: +x reflects to +y and back, so paths multiply along the grid."""
    b = fg.TableBuilder()
    normal = (1.0, -1.0, 0.0)
    for i in range(size):
        for j in range(size):
            b.splitter(f"S{i}{j}", (pitch * i, pitch * j, 0.0), normal, 12.0, r=r)
    end = pitch * size
    for j in range(size):
        b.detector(f"DX{j}", (end, pitch * j, 0.0), (-1.0, 0.0, 0.0), 14.0)
    for i in range(size):
        b.detector(f"DY{i}", (pitch * i, end, 0.0), (0.0, -1.0, 0.0), 14.0)
    return b.build()


def bowl_table() -> fg.FastTable:
    """A concave mirror: repeated bounces on one surface need the second root, with the root just left dropped."""
    b = fg.TableBuilder()
    b.shape(
        "M",
        make_surface(0, "STANDARD", curv=0.1),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (fg.EXT_CIRC, 9.9, 9.9, 0.0, 0.0),
        interaction=fg.INT_MIRROR,
    )
    return b.build()


def branching_cases(n: int) -> list[dict[str, Any]]:
    """The branching and stopping rules on purpose. ``n`` scales the roots; the cavity is sized by its tree."""
    rng = np.random.default_rng(61)
    cases: list[dict[str, Any]] = []

    def add(
        label: str, table: fg.FastTable, pos: Any, direction: Any, must_fire: tuple[str, ...], **options: Any
    ) -> None:
        cases.append(
            {
                "label": label,
                "table": table,
                "pos": pos,
                "direction": direction,
                "options": options,
                "must_fire": must_fire,
            }
        )

    table = cavity_table()
    start = (0.0, 0.0, -10.0)
    axis = (0.0, 0.0, 1.0)
    rays = fg.fan_rays(start, axis, max(n // 64, 2), radius=5.0, theta=2e-3, back_mm=0.0, seed=62)
    add("공진기 R=0.5, min_power 1e-4", table, *rays, ("low_power",), min_power=1e-4)
    rays = fg.fan_rays(start, axis, n, radius=5.0, theta=2e-3, back_mm=0.0, seed=63)
    add("공진기 R=0.5, 깊이 한도 12", table, *rays, ("depth_limited",), max_depth=12)

    rays = fg.fan_rays((-30.0, 0.0, 0.0), (1.0, 0.0, 0.0), n, radius=3.0, theta=1e-3, back_mm=0.0, seed=64)
    add("분할기 격자 4×4 R=0.3", splitter_grid(), *rays, ("absorbed",))

    # just above the bowl, nearly along its wall: a path of many bounces on one surface (test_fast_gpu)
    begin = np.array([0.0, -3.0, 0.5]) + rng.uniform(-0.05, 0.05, (n, 3))
    way = np.array([0.0, 1.0, -0.30]) + rng.uniform(-0.02, 0.02, (n, 3))
    add("오목 거울 반복 반사", bowl_table(), begin, way / np.linalg.norm(way, axis=1, keepdims=True), (), max_depth=16)

    # LA1131 from inside the glass: total internal reflection on the flat, rim absorption sideways
    glass = default_glass_provider()
    builder = fg.TableBuilder(glass)
    builder.zmx("L", "LA1131.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=WL_LENS_UM)
    table = builder.build()
    section, n_glass = table.rows[0].sec_plus, table.rows[0].n_plus
    begin = np.column_stack([rng.uniform(-3.0, 3.0, (n, 2)), np.full(n, 3.0)])
    theta = rng.uniform(0.0, math.radians(89.0), n)
    psi = rng.uniform(0.0, 2.0 * math.pi, n)
    way = np.column_stack([np.sin(theta) * np.cos(psi), np.sin(theta) * np.sin(psi), np.cos(theta)])
    add(
        "LA1131 유리 안: 전반사, 림",
        table,
        begin,
        way,
        ("tir", "rim_absorbed"),
        n0=n_glass,
        section0=section,
        max_depth=16,
    )
    begin = np.column_stack([rng.uniform(-3.0, 3.0, (n, 2)), np.full(n, 2.0)])
    way = np.column_stack([rng.uniform(-0.1, 0.1, (n, 2)), -np.ones(n)])
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    add("LA1131 유리 쪽 공기 광선: 매질 불일치", table, begin, way, ("medium_mismatch",))

    builder = fg.TableBuilder(glass)
    builder.zmx("L", "landscape.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=WL_LENS_UM)
    rays = fg.fan_rays((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), n, radius=8.0, theta=1e-2, back_mm=10.0, seed=65)
    add("landscape: 공기 조리개", builder.build(), *rays, ("vignetted",))

    b = fg.TableBuilder()
    b.lens_ideal("L", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 20.0, f_mm=100.0)
    b.detector("D+", (0.0, 0.0, 100.0), (0.0, 0.0, -1.0), 40.0)
    b.detector("D-", (0.0, 0.0, -100.0), (0.0, 0.0, 1.0), 40.0)
    forward = fg.fan_rays((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), n // 2, radius=5.0, theta=2e-2, back_mm=50.0, seed=66)
    backward = fg.fan_rays((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), n - n // 2, radius=5.0, theta=2e-2, back_mm=50.0, seed=67)
    pos = np.concatenate([forward[0], backward[0]])
    add("이상 렌즈 f=100 양방향", b.build(), pos, np.concatenate([forward[1], backward[1]]), ("absorbed",))
    return cases


def run_branching(device: Any, ckpt: Any, rev: str, n: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for case in branching_cases(n):
        key = {"rev": rev, "part": "branching", "label": case["label"], "n": n}
        value = ckpt.get(key)
        if value is None:
            value = trace_case(device, case["table"], case["pos"], case["direction"], **case["options"])
            value["fired"] = {name: int(value["counters"].get(name, 0)) for name in case["must_fire"]}
            value = ckpt.put(key, value)
        out[case["label"]] = value
    return out


def run_scenes(device: Any, ckpt: Any, rev: str, n: int) -> dict[str, Any]:
    """The §7 reference scenes and their copies out to ±500 mm (``fg.reference_scenes``)."""
    out: dict[str, Any] = {}
    for label, scene, offset in fg.reference_scenes():
        key = {"rev": rev, "part": "scene", "label": label, "n": n}
        value = ckpt.get(key)
        if value is None:
            table = fg.table_from_scene(scene, offset=offset)
            pos, direction = fg.source_rays(scene.source, n, seed=31)
            value = ckpt.put(key, trace_case(device, table, pos + np.asarray(offset), direction))
        out[label] = value
    return out


def capacity(table: fg.FastTable, pos: np.ndarray, direction: np.ndarray, sample: int = 1000) -> dict[str, int]:
    """``max_rays`` and ``max_events`` for these rays, from a CPU run of the first ones, with 20 % to spare."""
    n = min(sample, len(pos))
    cpu = fg.cpu_trace(table, pos[:n], direction[:n], max_depth=fg.MAX_DEPTH)
    scale = len(pos) / n
    return {
        "max_rays": int(max(cpu.counters["max_generation"], n) * scale * 1.2) + 1024,
        "max_events": int(cpu.counters["event_count"] * scale * 1.2) + 1024,
    }


def wide_rays(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Rays for ``demo_scene`` wider than its parts (radius 22 mm against 12.7 and 19): every rim in the beam."""
    return fg.fan_rays((-60.0, 0.0, 0.0), (1.0, 0.0, 0.0), n, radius=22.0, theta=2e-3, back_mm=100.0, seed=seed)


def run_demo(device: Any, ckpt: Any, rev: str, chunk: int, chunks: int) -> dict[str, dict[str, Any]]:
    """``demo_scene`` in chunks of ``chunk`` roots, whose buffers in one go would pass the binding limit.

    Three ways: as built (lens axes along x and y, where many products are exact), the same in a general position
    (``rigid_motion``, where nothing is), and in a general position with a beam wider than the parts.
    """
    base = fg.demo_scene()
    motion = rigid_motion(1)
    moved = moved_table(base, motion)
    out: dict[str, dict[str, Any]] = {}

    def as_built(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        return fg.demo_rays(n, seed=seed)

    def general(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        return moved_rays(*fg.demo_rays(n, seed=seed), motion)

    def wide(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        return moved_rays(*wide_rays(n, seed), motion)

    for label, table, rays, count in (
        ("축 정렬", base, as_built, chunks),
        ("일반 자세", moved, general, chunks),
        ("일반 자세, 넓은 빔", moved, wide, max(chunks // 2, 1)),
    ):
        parts = []
        tracer = None
        for index in range(count):
            key = {"rev": rev, "part": "demo", "variant": label, "chunk": index, "n": chunk}
            value = ckpt.get(key)
            if value is None:
                pos, direction = rays(chunk, 100 + index)
                if tracer is None:
                    with common.gpu_exclusive():
                        tracer = fg.FastTracer(
                            device,
                            real="f64",
                            max_segments=0,
                            max_depth=fg.MAX_DEPTH,
                            **capacity(table, pos, direction),
                        )
                value = ckpt.put(key, trace_case(device, table, pos, direction, tracer=tracer, noise_seed=5 + index))
            parts.append(value)
        out[label] = merge_stats(parts)
    return out


def sign_test(device: Any) -> dict[str, Any]:
    """The preamble's rule for anything computing a phase: f = 100 mm focuses at +100 mm along the propagation.

    The element's OPL is -r²/2f in the D18 convention: from a plane wave, the path to the focus minus the axial one is
    sqrt(f² + h²) - f - h²/(2f) = -h⁴/(8f³) + ... A wrong sign would give +h²/f.
    """
    f = 100.0
    worst_focus, worst_opl = 0.0, 0.0
    h = np.array([0.0, 0.1, 0.5, 2.0, 5.0, 10.0])
    for way in (1.0, -1.0):
        b = fg.TableBuilder()
        b.lens_ideal("L", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 20.0, f_mm=f)
        b.detector("D", (0.0, 0.0, way * f), (0.0, 0.0, -way), 20.0)
        pos = np.column_stack([h, np.zeros(len(h)), np.full(len(h), -way * 50.0)])
        direction = np.tile((0.0, 0.0, way), (len(h), 1))
        with common.gpu_exclusive():
            tracer = fg.FastTracer(device, real="f64", max_rays=64, max_segments=0, max_events=64, max_depth=8)
            tracer.set_table(b.build())
            tracer.set_rays(pos, direction)
            tracer.run()
            events = tracer.read_events()
        at_d = events[events["tag"][:, 2] >> 2 == 1]
        at_d = at_d[np.argsort(at_d["tag"][:, 0])]
        worst_focus = max(worst_focus, float(np.max(np.abs(at_d["pos_opl"][:, :2]))))
        expected = np.sqrt(f * f + h * h) - f - h * h / (2.0 * f)
        worst_opl = max(worst_opl, float(np.max(np.abs(at_d["pos_opl"][:, 3] - at_d["pos_opl"][0, 3] - expected))))
    return {"focus_max_mm": worst_focus, "opl_max_mm": worst_opl, "h_mm": h, "f_mm": f}


# ---- part 3: sag and intersection -------------------------------------------------


def full_points(extent: tuple[int, float, float, float, float], n: int, stratum: str, seed: int) -> np.ndarray:
    """(N, 2) local points with all 53 bits, unlike ``fg.surface_points``; the same strata."""
    rng = np.random.default_rng(seed)
    ext_kind, a, b, cx, cy = extent
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    if stratum == "vertex":
        r = 10.0 ** rng.uniform(-6.0, math.log10(min(1.0, 0.5 * min(a, b))), n)
        points = np.column_stack([r * np.cos(phi), r * np.sin(phi)])
    elif ext_kind == fg.EXT_RECT:
        points = np.column_stack([rng.uniform(-a, a, n), rng.uniform(-b, b, n)])
        if stratum == "rim":
            on_x = rng.uniform(size=n) < 0.5
            side = rng.choice((-1.0, 1.0), n)
            points[on_x, 0] = side[on_x] * a * rng.uniform(0.99, 1.0, int(on_x.sum()))
            points[~on_x, 1] = side[~on_x] * b * rng.uniform(0.99, 1.0, int((~on_x).sum()))
    else:
        r = a * (rng.uniform(0.99, 1.0, n) if stratum == "rim" else np.sqrt(rng.uniform(0.0, 1.0, n)))
        points = np.column_stack([r * np.cos(phi), r * np.sin(phi)])
    return points + (cx, cy)


def sag_stats(probe: fg.SagProbe, index: int, row: fg.TableSurface, xy: np.ndarray) -> dict[str, Any]:
    """The WGSL sag in f64 at the f64 global point, against the CPU through the exact frame."""
    z0 = fg.cpu_sag(row.surface, xy[:, 0], xy[:, 1])[0]
    local = np.column_stack([xy, np.where(np.isfinite(z0), z0, 0.0)])
    point = row.origin + local @ row.rotation.T
    exact = (point - row.origin) @ row.rotation
    z1, gx1, gy1 = fg.cpu_sag(row.surface, exact[:, 0], exact[:, 1])
    with common.gpu_exclusive():
        out = probe.sag(index, point)
    flag = out[:, 7]
    in_cpu, in_gpu = np.isfinite(z1), flag > 0.0
    both = in_cpu & in_gpu
    z_err = np.abs(out[:, 0] - z1)
    finite = both & (flag == 1.0) & np.isfinite(gx1) & np.isfinite(gy1)
    with np.errstate(invalid="ignore"):
        grad_err = np.maximum(np.abs(out[:, 1] - gx1), np.abs(out[:, 2] - gy1))
    magnitude = np.hypot(gx1, gy1)
    return {
        "n": len(xy),
        "z_max_mm": float(z_err[both].max(initial=0.0)),
        "n_z_over": int(np.count_nonzero(z_err[both] > LIMIT_MM)),
        "grad_max": float(grad_err[finite].max(initial=0.0)),
        "abs_g_at_grad_max": float(magnitude[finite][np.argmax(grad_err[finite])]) if finite.any() else 0.0,
        "n_domain_mismatch": int(np.count_nonzero(in_cpu != in_gpu)),
        "nonzero_z_fraction": float(np.mean(z_err[both] > 0.0)) if both.any() else 0.0,
    }


def aimed(row: fg.TableSurface, xy: np.ndarray, theta_max: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Global rays through the surface points, from either side, up to ``theta_max`` off axis, 1 to 1000 mm away."""
    n = len(xy)
    rng = np.random.default_rng(seed)
    z = fg.cpu_sag(row.surface, xy[:, 0], xy[:, 1])[0]
    tilt = theta_max * np.sqrt(rng.uniform(0.0, 1.0, n))
    psi = rng.uniform(0.0, 2.0 * math.pi, n)
    side = rng.choice((-1.0, 1.0), n)
    d_local = np.column_stack([np.sin(tilt) * np.cos(psi), np.sin(tilt) * np.sin(psi), side * np.cos(tilt)])
    distance = 10.0 ** rng.uniform(0.0, 3.0, n)
    p_local = np.column_stack([xy, np.where(np.isfinite(z), z, 0.0)]) - distance[:, None] * d_local
    return row.origin + p_local @ row.rotation.T, d_local @ row.rotation.T


def hit_stats(
    probe: fg.SagProbe, index: int, row: fg.TableSurface, quad: np.ndarray, pos: np.ndarray, direction: np.ndarray
) -> dict[str, Any]:
    """The WGSL root against the CPU's, split at ``TANGENT_COS``, with CPU f64 in a moved bench beside each number."""
    n = len(pos)
    never_left = np.zeros(n, dtype=bool)
    t_min = np.full(n, -fg.T_EPS_F64)
    p_l, d_l = (pos - row.origin) @ row.rotation, direction @ row.rotation
    cpu = fg.cpu_first_forward(row.surface, quad, row.extent, p_l, d_l, t_min, never_left)
    motion = rigid_motion(71)
    p2, d2 = moved_rays(pos, direction, motion)
    rotation2, origin2 = motion[0] @ row.rotation, motion[0] @ row.origin + motion[1]
    p2_l, d2_l = (p2 - origin2) @ rotation2, d2 @ rotation2
    other = fg.cpu_first_forward(row.surface, quad, row.extent, p2_l, d2_l, t_min, never_left)
    with common.gpu_exclusive():
        out = probe.hit(index, pos, direction)
    got = out[:, 7] > 0.0
    both = got & cpu["ok"]
    pos_err = np.linalg.norm(out[:, :3] - cpu["hit"], axis=1)
    noise = np.linalg.norm(other["hit"] - cpu["hit"], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        normal = np.column_stack([-cpu["gx"], -cpu["gy"], np.ones(n)])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        cos_i = np.abs(np.sum(d_l * normal, axis=1))
    near_tangent = ~(cos_i >= TANGENT_COS)  # a NaN cosine, at an infinite gradient, is on the tangent side
    clear = both & ~near_tangent
    tangent = both & near_tangent
    noise_ok = cpu["ok"] & other["ok"]
    only_cpu, only_gpu = cpu["ok"] & ~got, got & ~cpu["ok"]
    gpu_clear = np.abs(np.sum(d_l * out[:, 4:7], axis=1)) >= TANGENT_COS
    return {
        "n": n,
        "n_hit_cpu": int(cpu["ok"].sum()),
        "n_only_cpu": int(np.count_nonzero(only_cpu)),
        "n_only_gpu": int(np.count_nonzero(only_gpu)),
        "n_only_clear": int(np.count_nonzero((only_cpu & ~near_tangent) | (only_gpu & gpu_clear))),
        "newton_max": int(out[got, 9].max(initial=0)),
        "pos_max_mm": float(pos_err[clear].max(initial=0.0)),
        "n_pos_over": int(np.count_nonzero(pos_err[clear] > LIMIT_MM)),
        "n_tangent": int(np.count_nonzero(tangent)),
        "tangent_pos_max_mm": float(pos_err[tangent].max(initial=0.0)),
        "n_tangent_over": int(np.count_nonzero(pos_err[tangent] > LIMIT_MM)),
        "noise_pos_max_mm": float(noise[noise_ok & ~near_tangent].max(initial=0.0)),
        "noise_n_pos_over": int(np.count_nonzero(noise[noise_ok & ~near_tangent] > LIMIT_MM)),
        "noise_tangent_pos_max_mm": float(noise[noise_ok & near_tangent].max(initial=0.0)),
        "noise_n_tangent_over": int(np.count_nonzero(noise[noise_ok & near_tangent] > LIMIT_MM)),
        "noise_only_one": int(np.count_nonzero(cpu["ok"] != other["ok"])),
    }


def lens_table(position: tuple[float, ...], axis: tuple[float, ...]) -> fg.FastTable:
    builder = fg.TableBuilder()
    for file_name in sorted({case[1] for case in KIND_CASES}):
        builder.zmx(file_name, file_name, position, axis, wl_um=WL_LENS_UM)
    return builder.build()


def run_kinds(device: Any, ckpt: Any, rev: str, size: dict[str, int], places: tuple[str, ...]) -> dict[str, Any]:
    """Part 3 for the four kinds: {case: {place: {stratum: {"sag", "30deg", "60deg"}}}}."""
    out: dict[str, Any] = {case[0]: {} for case in KIND_CASES}
    strata = {"uniform": size["sag_uniform"], "rim": size["sag_stress"], "vertex": size["sag_stress"]}
    for place in places:
        position, axis = PLACEMENTS[place]
        keys = {c[0]: {"rev": rev, "part": "kinds", "case": c[0], "place": place, "strata": strata} for c in KIND_CASES}
        if any(keys[c[0]] not in ckpt for c in KIND_CASES):
            table = lens_table(position, axis)
            quads = table.arrays()["quad"]
            for name, file_name, surface in KIND_CASES:
                if keys[name] in ckpt:
                    continue
                index = table.index(f"{file_name}:{surface}")
                row = table.rows[index]
                value: dict[str, Any] = {}
                with common.gpu_exclusive():
                    probe = fg.SagProbe(device, table, real="f64")
                for stratum, n in strata.items():
                    xy = full_points(row.extent, n, stratum, seed=73)
                    entry = {"sag": sag_stats(probe, index, row, xy)}
                    for label, degrees in (("30deg", 30.0), ("60deg", 60.0)):
                        pos, direction = aimed(row, xy, math.radians(degrees), seed=74)
                        entry[label] = hit_stats(probe, index, row, quads[index], pos, direction)
                    value[stratum] = entry
                ckpt.put(keys[name], value)
        for name, _, _ in KIND_CASES:
            out[name][place] = ckpt.get(keys[name])
    return out


def run_synthetic(device: Any, ckpt: Any, rev: str, n: int) -> dict[str, Any]:
    """Part 3 for the synthetic surfaces (every WGSL term), at the origin and far out and tilted."""
    out: dict[str, Any] = {}
    for place in QUICK_PLACEMENTS:
        position, axis = PLACEMENTS[place]
        key = {"rev": rev, "part": "synthetic", "place": place, "n": n}
        value = ckpt.get(key)
        if value is None:
            builder = fg.TableBuilder()
            surfaces = synthetic_surfaces()
            for name, surface, extent in surfaces:
                builder.shape(name, surface, position, axis, extent)
            table = builder.build()
            quads = table.arrays()["quad"]
            value = {}
            with common.gpu_exclusive():
                probe = fg.SagProbe(device, table, real="f64")
            for i, (name, _, extent) in enumerate(surfaces):
                xy = full_points(extent, n, "uniform", seed=75)
                pos, direction = aimed(table.rows[i], xy, math.radians(30.0), seed=76)
                value[name] = {
                    "sag": sag_stats(probe, i, table.rows[i], xy),
                    "30deg": hit_stats(probe, i, table.rows[i], quads[i], pos, direction),
                }
            value = ckpt.put(key, value)
        out[place] = value
    return out


# ---- part 5: conditioning ----------------------------------------------------------


def per_root(n_roots: int, errors: dict[str, np.ndarray], field: str) -> np.ndarray:
    """The largest error of each root's physical events."""
    out = np.zeros(n_roots)
    physical = errors["code"] != fg.CODE_ESCAPE
    np.maximum.at(out, errors["root"][physical], errors[field][physical])
    return out


def bands(key: np.ndarray, edges: np.ndarray, columns: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Per decade of ``key``: how many roots, the largest value of each column, how many over the limit."""
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        pick = (key >= low) & (key < high)
        row: dict[str, Any] = {"from": float(low), "to": float(high), "n": int(pick.sum())}
        for name, values in columns.items():
            row[f"{name}_max"] = float(values[pick].max(initial=0.0))
            row[f"{name}_over"] = int(np.count_nonzero(values[pick] > LIMIT_MM))
        rows.append(row)
    return rows


def _stress_pair(
    device: Any, table: fg.FastTable, pos: np.ndarray, direction: np.ndarray, **cpu_kw: Any
) -> tuple[fg.CpuTrace, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Errors of GPU f64 and of CPU f64 in a moved bench against the same CPU run, event by event."""
    ray_kw = {key: cpu_kw[key] for key in ("n0", "section0") if key in cpu_kw}
    cpu = fg.cpu_trace(table, pos, direction, max_depth=fg.MAX_DEPTH, **cpu_kw)
    with common.gpu_exclusive():
        tracer = make_tracer(device, cpu, len(pos), max_depth=fg.MAX_DEPTH)
        tracer.set_table(table)
        tracer.set_rays(pos, direction, **ray_kw)
        tracer.run()
        events = tracer.read_events()
        counters = tracer.read_counters()
    motion = rigid_motion(77)
    p2, d2 = moved_rays(pos, direction, motion)
    other = fg.cpu_trace(moved_table(table, motion), p2, d2, max_depth=fg.MAX_DEPTH, **cpu_kw)
    stats = {
        "gpu": {key: value for key, value in compare(events, cpu).items()},
        "noise": {key: value for key, value in compare(events_of_cpu(other, motion), cpu).items()},
        "counters_diff": counters_diff(cpu, counters),
    }
    return cpu, matched_errors(events, cpu), matched_errors(events_of_cpu(other, motion), cpu), stats


STRESS_PLACE = PLACEMENTS["+500 tilted"]
"""Far out and tilted: in an axis-aligned part at the origin the local coordinates are exact and nothing can round."""


def stress_rays(local_pos: np.ndarray, local_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rays given in the frame of a part at ``STRESS_PLACE``, in bench coordinates."""
    rotation = fg.frame_from_normal(STRESS_PLACE[1])
    return np.asarray(STRESS_PLACE[0]) + local_pos @ rotation.T, local_dir @ rotation.T


def apex_stress(device: Any, n: int) -> dict[str, Any]:
    """AX2510-A: rays closer and closer to the cone's apex, 300 mm to a detector. The normal jumps across the apex, so a
    round-off ε in the hit turns the normal by about ε / r: an effect of the surface, not of a tracer."""
    position, axis = np.asarray(STRESS_PLACE[0]), fg.frame_from_normal(STRESS_PLACE[1])[:, 2]
    builder = fg.TableBuilder()
    builder.zmx("AX", "AX2510-A.zmx", position, axis, wl_um=0.55)
    builder.detector("D", position + 300.0 * axis, -axis, 200.0)
    table = builder.build()
    index = table.index("AX:S2")
    rng = np.random.default_rng(78)
    r = 10.0 ** rng.uniform(-6.0, 0.0, n)
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    pos, direction = stress_rays(
        np.column_stack([r * np.cos(phi), r * np.sin(phi), np.full(n, -5.0)]), np.tile((0.0, 0.0, 1.0), (n, 1))
    )
    cpu, gpu_err, noise_err, stats = _stress_pair(device, table, pos, direction)
    at_s2 = (cpu.code >> 2) == index
    local = (cpu.pos[at_s2] - table.rows[index].origin) @ table.rows[index].rotation
    radius = np.full(n, np.inf)
    radius[cpu.root[at_s2]] = np.hypot(local[:, 0], local[:, 1])
    stats["bands_by_r_mm"] = bands(
        radius,
        10.0 ** np.arange(-6.0, 0.5),
        {"gpu": per_root(n, gpu_err, "pos"), "noise": per_root(n, noise_err, "pos")},
    )
    return stats


def rim_stress(device: Any, n: int) -> dict[str, Any]:
    """45-940 (rod, R = 1.5 mm, half height of its rectangle): rays aimed δ from the rim, up to 1 mrad off axis."""
    position, axis = np.asarray(STRESS_PLACE[0]), fg.frame_from_normal(STRESS_PLACE[1])[:, 2]
    builder = fg.TableBuilder()
    builder.zmx("TO", "45-940.zmx", position, axis, wl_um=WL_LENS_UM)
    builder.detector("D", position + 50.0 * axis, -axis, 200.0)
    table = builder.build()
    index = table.index("TO:S1")
    row = table.rows[index]
    half_x, half_y = abs(row.extent[1]), abs(row.extent[2])
    rng = np.random.default_rng(79)
    delta = 10.0 ** rng.uniform(-9.0, -2.0, n)
    y = rng.choice((-1.0, 1.0), n) * (half_y - delta)
    x = rng.uniform(-0.9, 0.9, n) * half_x
    z = fg.cpu_sag(row.surface, x, y)[0]
    way = np.column_stack([rng.uniform(-1e-3, 1e-3, (n, 2)), np.ones(n)])
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    pos, direction = stress_rays(np.column_stack([x, y, np.where(np.isfinite(z), z, 0.0)]) - 5.0 * way, way)
    cpu, gpu_err, noise_err, stats = _stress_pair(device, table, pos, direction)
    at_s1 = (cpu.code >> 2) == index
    local = (cpu.pos[at_s1] - row.origin) @ row.rotation
    rim = np.full(n, np.inf)
    rim[cpu.root[at_s1]] = half_y - np.abs(local[:, 1])
    stats["bands_by_rim_distance_mm"] = bands(
        rim,
        10.0 ** np.arange(-9.0, -1.5),
        {"gpu": per_root(n, gpu_err, "pos"), "noise": per_root(n, noise_err, "pos")},
    )
    return stats


def critical_stress(device: Any, n: int) -> dict[str, Any]:
    """A plate from inside the glass, δ below the critical angle: the exit is nearly tangent, and sqrt(k) amplifies."""
    position, axis = np.asarray(STRESS_PLACE[0]), fg.frame_from_normal(STRESS_PLACE[1])[:, 2]
    builder = fg.TableBuilder()
    builder.plate("P", position, axis, 1000.0, thickness_mm=5.0, glass_name="N-BK7", wl_um=WL_LENS_UM)
    table = builder.build()
    n_glass, section = table.rows[0].n_plus, table.rows[0].sec_plus
    critical = math.asin(1.0 / n_glass)
    rng = np.random.default_rng(80)
    delta = 10.0 ** rng.uniform(-10.0, -2.0, n)
    psi = rng.uniform(0.0, 2.0 * math.pi, n)
    theta = critical - delta
    pos, direction = stress_rays(
        np.column_stack([rng.uniform(-1.0, 1.0, (n, 2)), np.full(n, 2.5)]),
        np.column_stack([np.sin(theta) * np.cos(psi), np.sin(theta) * np.sin(psi), np.cos(theta)]),
    )
    _, gpu_err, noise_err, stats = _stress_pair(device, table, pos, direction, n0=n_glass, section0=section)
    gpu_dir, noise_dir = np.zeros(n), np.zeros(n)
    np.maximum.at(gpu_dir, gpu_err["root"], gpu_err["dir"])
    np.maximum.at(noise_dir, noise_err["root"], noise_err["dir"])
    stats["bands_by_delta_rad"] = bands(delta, 10.0 ** np.arange(-10.0, -1.5), {"gpu": gpu_dir, "noise": noise_dir})
    return stats


# ---- part 6: self-check ------------------------------------------------------------


def self_check_table() -> fg.FastTable:
    """``demo_scene`` in a general position: an axis-aligned table would leave many products exact."""
    return moved_table(fg.demo_scene(), rigid_motion(SELF_CHECK_SEED))


def self_check_rays(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Half through the narrow beam, which reaches the rod and the cone, half through the wide one, for the rims."""
    narrow = fg.demo_rays(n // 2, seed=seed)
    wide = wide_rays(n - n // 2, seed + 1)
    rays = np.concatenate([narrow[0], wide[0]]), np.concatenate([narrow[1], wide[1]])
    return moved_rays(*rays, rigid_motion(SELF_CHECK_SEED))


def self_check(
    device: Any,
    *,
    table: fg.FastTable | None = None,
    sources: dict[str, str] | None = None,
    seed: int = SELF_CHECK_SEED,
    n: int = SELF_CHECK_RAYS,
    tracer: fg.FastTracer | None = None,
) -> dict[str, Any]:
    """Plan 176: ``n`` rays on ``demo_scene`` (four kinds, splitters, mirrors, an ideal lens), GPU f64 against CPU f64.

    ``ok`` means every event of the CPU's tree exists on the GPU and the other way round, all counters agree, position
    and OPL are within ``LIMIT_MM``, the f32 power within ``SELF_CHECK_POWER_REL``. A shader the device refuses is a
    failed check, not an exception: the caller then falls back to CPU f64.
    """
    table = self_check_table() if table is None else table
    pos, direction = self_check_rays(n, seed)
    cpu = fg.cpu_trace(table, pos, direction, max_depth=fg.MAX_DEPTH)
    try:
        with common.gpu_exclusive():
            if tracer is None:
                tracer = make_tracer(device, cpu, n, max_depth=fg.MAX_DEPTH, sources=sources)
            tracer.set_table(table)
            tracer.set_rays(pos, direction)
            tracer.run()
            events = tracer.read_events()
            counters = tracer.read_counters()
    except Exception as exc:  # noqa: BLE001 - whatever the device refuses, the answer is the same: no GPU f64
        return {"ok": False, "reason": f"장치 오류: {type(exc).__name__}: {exc}"[:300]}
    stats = compare(events, cpu)
    stats["counters_diff"] = counters_diff(cpu, counters)
    reasons = []
    if stats["n_unmatched"]:
        reasons.append(f"경로 불일치 {stats['n_unmatched']}개")
    if stats["counters_diff"]:
        reasons.append(f"계수기 불일치 {sorted(stats['counters_diff'])}")
    if stats["pos_max_mm"] > LIMIT_MM:
        reasons.append(f"위치 {stats['pos_max_mm']:.2e} mm")
    if stats["opl_max_mm"] > LIMIT_MM:
        reasons.append(f"OPL {stats['opl_max_mm']:.2e} mm")
    if stats["power_rel_max"] > SELF_CHECK_POWER_REL:
        reasons.append(f"세기 {stats['power_rel_max']:.2e}")
    return {"ok": not reasons, "reason": "; ".join(reasons), **stats}


def choose_bulk_backend(adapter: Any, *, sources: dict[str, str] | None = None) -> dict[str, Any]:
    """Prototype of the decision of plan 176 and AC-29: adapter pre-check, then the self-check, else CPU f64."""
    if "shader-f64" not in adapter.features:
        return {"backend": "cpu", "status": STATUS_NO_F64, "self_check": None}
    device = adapter.request_device_sync(required_features=["shader-f64"], required_limits=device_limits(adapter))
    check = self_check(device, sources=sources)
    if not check["ok"]:
        return {"backend": "cpu", "status": STATUS_SELF_CHECK_FAILED, "self_check": check}
    return {"backend": "gpu-f64", "status": STATUS_GPU_F64, "self_check": check}


MUTANTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "STANDARD z × (1 + 1e-8)",
        "sag",
        "return SagOut(shape.x * s / (1.0 + q), shape.x * x, shape.x * y, q, true);",
        "return SagOut((1.0 + 1e-8) * shape.x * s / (1.0 + q), shape.x * x, shape.x * y, q, true);",
    ),
    (
        "STANDARD 기울기 × (1 + 1e-9)",
        "sag",
        "return SagOut(shape.x * s / (1.0 + q), shape.x * x, shape.x * y, q, true);",
        "return SagOut(shape.x * s / (1.0 + q), (1.0 + 1e-9) * shape.x * x, (1.0 + 1e-9) * shape.x * y, q, true);",
    ),
    (
        "EVENASPH 다항식 × (1 + 1e-5)",
        "sag",
        "return SagOut(shape.x * s / (1.0 + q) + poly_s(a0, a1, s), x * f, y * f, q, true);",
        "return SagOut(shape.x * s / (1.0 + q) + (1.0 + 1e-5) * poly_s(a0, a1, s), x * f, y * f, q, true);",
    ),
    (
        "EVENASPH 기울기 × (1 + 1e-9)",
        "sag",
        "return SagOut(shape.x * s / (1.0 + q) + poly_s(a0, a1, s), x * f, y * f, q, true);",
        "return SagOut(shape.x * s / (1.0 + q) + poly_s(a0, a1, s), (1.0 + 1e-9) * x * f, (1.0 + 1e-9) * y * f, q, "
        "true);",
    ),
    (
        "ODDASPHE 다항식 × (1 + 1e-8)",
        "sag",
        "return SagOut(shape.x * s / (1.0 + q) + poly, x * f, y * f, q, true);",
        "return SagOut(shape.x * s / (1.0 + q) + (1.0 + 1e-8) * poly, x * f, y * f, q, true);",
    ),
    ("ODDASPHE 기울기 × (1 + 1e-9)", "sag", "let f = shape.x + q * g;", "let f = (1.0 + 1e-9) * (shape.x + q * g);"),
    (
        "TOROIDAL z × (1 + 1e-8)",
        "sag",
        "let zy = shape.x * s / (1.0 + q) + poly_s(a0, a1, s);",
        "let zy = (1.0 + 1e-8) * (shape.x * s / (1.0 + q) + poly_s(a0, a1, s));",
    ),
    (
        "TOROIDAL 기울기 × (1 + 1e-9)",
        "sag",
        "return SagOut(zy, 0.0, y * f, q, true);",
        "return SagOut(zy, 0.0, (1.0 + 1e-9) * y * f, q, true);",
    ),
    (
        "반사 계수 2 × (1 + 1e-9)",
        "trace",
        "return normalize(d - 2.0 * dot(d, n) * n);",
        "return normalize(d - 2.000000002 * dot(d, n) * n);",
    ),
    ("Snell 비 × (1 + 1e-9)", "trace", "let mu = n1 / n2;", "let mu = (1.0 + 1e-9) * n1 / n2;"),
    (
        "이상 렌즈 기울기 × (1 + 1e-8)",
        "trace",
        "let slope = local.xy / local.z - best.pos.xy * (way * inv_f / n);",
        "let slope = local.xy / local.z - (1.0 + 1e-8) * best.pos.xy * (way * inv_f / n);",
    ),
    (
        "이상 렌즈 OPL × (1 + 1e-6)",
        "trace",
        "let lens_opl = -0.5 * inv_f * (best.pos.x * best.pos.x + best.pos.y * best.pos.y);",
        "let lens_opl = -0.5000005 * inv_f * (best.pos.x * best.pos.x + best.pos.y * best.pos.y);",
    ),
    (
        "OPL 누적 × (1 + 1e-10)",
        "trace",
        "let opl_hit = opl + n * t;",
        "let opl_hit = opl + (1.0 + 1e-10) * n * t;",
    ),
    (
        "교점을 f32로 반올림",
        "trace",
        "let hit = to_global(s, best.pos);",
        "let hit = vec3r(vec3<f32>(to_global(s, best.pos)));",
    ),
    (
        "법선을 f32로 반올림",
        "trace",
        "let normal = normalize(dir_to_global(s, normal_local));",
        "let normal = normalize(vec3r(vec3<f32>(dir_to_global(s, normal_local))));",
    ),
    (
        "회전 행 × (1 + 1e-10)",
        "intersect",
        "return s.rot0.xyz * v.x + s.rot1.xyz * v.y + s.rot2.xyz * v.z;",
        "return (1.0 + 1e-10) * s.rot0.xyz * v.x + s.rot1.xyz * v.y + s.rot2.xyz * v.z;",
    ),
    (
        "Newton 한도 1회",
        "intersect",
        "let nw = newton(s.ids0.x, s.shape, s.coef0, s.coef1, q, d, seed, limit, tol, ulps_eps);",
        "let nw = newton(s.ids0.x, s.shape, s.coef0, s.coef1, q, d, seed, 1u, tol, ulps_eps);",
    ),
    (
        "Newton 허용치 1e-2",
        "intersect",
        "if (abs(dt) <= max(tol, noise)) {",
        "if (abs(dt) <= max(1e-2, noise)) {",
    ),
    (
        "면 범위 반지름 약 0.99배",
        "intersect",
        "return dx * dx + dy * dy <= extent.x * extent.x;",
        "return dx * dx + dy * dy <= 0.98 * extent.x * extent.x;",
    ),
    (
        "경계구 반지름 1/2",
        "trace",
        "if (dot(side, side) > bound.w * bound.w) {",
        "if (dot(side, side) > 0.25 * bound.w * bound.w) {",
    ),
    (
        "분할기 투과 세기 × (1 + 1e-3)",
        "trace",
        "let power_t = power * (1.0 - split);",
        "let power_t = 1.001 * power * (1.0 - split);",
    ),
    (
        "서명 곱수 변경",
        "trace",
        "return (sig ^ code) * SIG_PRIME;",
        "return (sig ^ code) * (SIG_PRIME + 2u);",
    ),
    (
        "굴절 뒤 매질을 그대로 둠",
        "trace",
        "spawn(hit, opl_hit, out, n2, root, child, best_index, sec_leave, child_depth, power);",
        "spawn(hit, opl_hit, out, n1, root, child, best_index, sec_leave, child_depth, power);",
    ),
)


def mutate(file_name: str, old: str, new: str) -> dict[str, str]:
    """``sources`` for a tracer with one text change; a change that no longer applies must stop the run."""
    source = (fg.SHADER_DIR / f"{file_name}.wgsl").read_text(encoding="utf-8")
    if old not in source:
        raise ValueError(f"control anchor gone from {file_name}.wgsl: {old!r}")
    return {file_name: source.replace(old, new)}


def run_mutants(device: Any, table: fg.FastTable) -> list[dict[str, Any]]:
    """Each planted defect against the 1,000-ray self-check. A shader that does not compile is a broken control."""
    rows = []
    for label, file_name, old, new in MUTANTS:
        check = self_check(device, table=table, sources=mutate(file_name, old, new))
        rows.append(
            {
                "label": label,
                "caught": not check["ok"],
                "compile_error": check["reason"].startswith("장치 오류"),
                "reason": check["reason"],
                "pos_max_mm": check.get("pos_max_mm"),
                "opl_max_mm": check.get("opl_max_mm"),
            }
        )
    return rows


def run_self_check(device: Any, ckpt: Any, rev: str, seeds: int) -> dict[str, Any]:
    """The chosen seed, false alarms over other seeds, how near the fixed rays come to the two ill-conditioned spots."""
    key = {"rev": rev, "part": "self_check", "seeds": seeds}
    value = ckpt.get(key)
    if value is not None:
        return value
    table = self_check_table()
    chosen = self_check(device, table=table)
    with common.gpu_exclusive():
        pos, direction = self_check_rays(SELF_CHECK_RAYS, SELF_CHECK_SEED)
        cpu = fg.cpu_trace(table, pos, direction, max_depth=fg.MAX_DEPTH)
        tracer = make_tracer(device, cpu, SELF_CHECK_RAYS, max_depth=fg.MAX_DEPTH)
    worst, alarms = 0.0, []
    worst_opl = 0.0
    for seed in range(seeds):
        check = self_check(device, table=table, seed=seed, tracer=tracer)
        worst = max(worst, check.get("pos_max_mm", math.inf))
        worst_opl = max(worst_opl, check.get("opl_max_mm", math.inf))
        if not check["ok"]:
            alarms.append({"seed": seed, "reason": check["reason"]})
    apex = table.index("AX:S2")
    at_apex = (cpu.code >> 2) == apex
    row = table.rows[apex]
    local = (cpu.pos[at_apex] - row.origin) @ row.rotation
    rod_rows = [table.index("TO:S1"), table.index("TO:S2")]
    at_rod = np.isin(cpu.code >> 2, rod_rows)
    value = {
        "chosen": chosen,
        "seeds": seeds,
        "worst_pos_mm": worst,
        "worst_opl_mm": worst_opl,
        "false_alarms": alarms,
        "chosen_min_apex_r_mm": float(np.hypot(local[:, 0], local[:, 1]).min(initial=math.inf)),
        "chosen_n_apex_events": int(at_apex.sum()),
        "chosen_n_rod_events": int(at_rod.sum()),
        "chosen_counters": {key: cpu.counters[key] for key in COUNTERS_COMPARED if cpu.counters.get(key)},
        "mutants": run_mutants(device, table),
    }
    return ckpt.put(key, value)


# ---- part 7 and cold clocks: fresh processes ---------------------------------------


def _error_text(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= 400 else f"{text[:200]} ... {text[-200:]}"


def child_adapter(index: int) -> dict[str, Any]:
    """One adapter by its index in ``enumerate_adapters_sync``: what it promises against what a device does."""
    import wgpu

    adapter = wgpu.gpu.enumerate_adapters_sync()[index]
    info = adapter.info
    row: dict[str, Any] = {
        "index": index,
        "device": info["device"],
        "backend": info["backend_type"],
        "type": info["adapter_type"],
        "version": info.get("description") or info.get("vendor"),
        "promises_f64": "shader-f64" in adapter.features,
        "float32_filterable": "float32-filterable" in adapter.features,
        "max_binding_mib": adapter.limits["max-storage-buffer-binding-size"] / 2**20,
    }
    try:
        device = adapter.request_device_sync(required_features=["shader-f64"])
    except Exception as exc:  # noqa: BLE001 - the refusal is the measurement
        row["f64_device"] = False
        row["f64_device_error"] = _error_text(exc)
    else:
        row["f64_device"] = True
        values = np.array([[1.0 + 2.0**-40, 2.0, 0.0, 0.0], [3.0, 1.0 + 2.0**-50, 0.0, 0.0]])
        out = run_arith(device, "f64", "basic", values)
        row["f64_computes"] = bool(np.array_equal(out[:, 0], values[:, 0] + values[:, 1]))
    try:
        plain = adapter.request_device_sync()
        row["plain_device"] = True
    except Exception as exc:  # noqa: BLE001 - some backends have no device here at all
        row["plain_device"] = False
        row["plain_device_error"] = _error_text(exc)
        return row
    try:
        fg.FastTracer(plain, real="f64", max_rays=16, max_segments=0, max_events=16)
        row["plain_refuses_f64"] = False
    except Exception as exc:  # noqa: BLE001 - the refusal is the measurement
        row["plain_refuses_f64"] = True
        row["plain_error"] = _error_text(exc)
    return row


def child_enumerate() -> dict[str, Any]:
    """The cold cost of the pre-check, in a fresh process, and the adapters seen."""
    start = time.perf_counter()
    import wgpu

    imported = time.perf_counter()
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    requested = time.perf_counter()
    promised = "shader-f64" in adapter.features
    checked = time.perf_counter()
    adapters = wgpu.gpu.enumerate_adapters_sync()
    enumerated = time.perf_counter()
    return {
        "import_wgpu_ms": (imported - start) * 1e3,
        "request_adapter_ms": (requested - imported) * 1e3,
        "features_ms": (checked - requested) * 1e3,
        "enumerate_ms": (enumerated - checked) * 1e3,
        "chosen": adapter.summary,
        "chosen_promises_f64": promised,
        "n_adapters": len(adapters),
    }


def child_order(mode: str) -> dict[str, Any]:
    """What the default device's configuration does at the wrong time, on the wrong adapter, in the plan's spelling.

    defaults: nobody configures anything: which adapter and limits does the renderer get? too_late: after a renderer
    exists. required: ``required_features`` as plan 174 spells it, on the adapter that has the feature; ``shader-f64``
    is a native feature, which that argument refuses. preferred_on_d3d12: an adapter without the feature: nothing fails
    until the first f64 shader, which is what the pre-check is for.
    """
    import pygfx as gfx
    import wgpu
    from rendercanvas.offscreen import RenderCanvas

    row: dict[str, Any] = {"mode": mode}
    if mode == "defaults":
        gfx.renderers.WgpuRenderer(RenderCanvas(size=(64, 64)))
        device = gfx.renderers.wgpu.get_shared().device
        row["adapter"] = device.adapter.summary
        row["device_has_f64"] = "shader-f64" in device.features
        row["binding_limit_mib"] = device.limits["max-storage-buffer-binding-size"] / 2**20
        row["adapter_binding_limit_mib"] = device.adapter.limits["max-storage-buffer-binding-size"] / 2**20
        return row
    if mode == "too_late":
        renderer = gfx.renderers.WgpuRenderer(RenderCanvas(size=(64, 64)))
        row["renderer"] = type(renderer).__name__
        try:
            wgpu.preconfigure_default_device("E9", preferred_features={"shader-f64"})
            row["raised"] = False
        except RuntimeError as exc:
            row["raised"] = True
            row["error"] = _error_text(exc)
        return row
    if mode == "required":
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        row["adapter_promises_f64"] = "shader-f64" in adapter.features
        row["in_feature_enum"] = "shader-f64" in wgpu.FeatureName
        for name, call in (
            ("wgpu", lambda: wgpu.preconfigure_default_device("E9", adapter=adapter, required_features={"shader-f64"})),
            ("pygfx", lambda: gfx.renderers.wgpu.enable_wgpu_features("shader-f64")),
        ):
            try:
                call()
                row[f"{name}_raised"] = False
            except ValueError as exc:
                row[f"{name}_raised"] = True
                row[f"{name}_error"] = _error_text(exc)
        return row
    adapters = wgpu.gpu.enumerate_adapters_sync()
    d3d12 = next(a for a in adapters if a.info["backend_type"] == "D3D12" and a.info["adapter_type"] != "CPU")
    row["adapter"] = d3d12.summary
    wgpu.preconfigure_default_device("E9", adapter=d3d12, preferred_features={"shader-f64"})
    try:
        gfx.renderers.WgpuRenderer(RenderCanvas(size=(64, 64)))
    except Exception as exc:  # noqa: BLE001 - the failure at the first renderer is the measurement
        row["renderer_raised"] = True
        row["error"] = _error_text(exc)
        return row
    device = gfx.renderers.wgpu.get_shared().device
    row["renderer_raised"] = False
    row["device_has_f64"] = "shader-f64" in device.features
    try:
        fg.FastTracer(device, real="f64", max_rays=16, max_segments=0, max_events=16)
        row["f64_shader_accepted"] = True
    except Exception as exc:  # noqa: BLE001 - the refusal is the measurement
        row["f64_shader_accepted"] = False
        row["f64_error"] = _error_text(exc)
    return row


def sorted_event_hash(events: np.ndarray) -> str:
    """sha256 of the events in (root, signature) order: the append order is not deterministic, the values are."""
    order = np.lexsort((events["tag"][:, 1], events["tag"][:, 0]))
    return hashlib.sha256(events[order].tobytes()).hexdigest()[:16]


def child_view(mode: str) -> dict[str, Any]:
    """A real ``pygfx`` renderer on the default device, offscreen. ``mode``: plain, shared, separate, and *_bulk.

    plain: no ``shader-f64``. shared: the feature on the render device, f64 on it too. separate: a second device for
    f64. The *_bulk modes also draw while another thread traces f64 on the same or the second device: their failure
    must not cost the other measurements, so they are processes of their own.
    """
    import wgpu

    size = sizes()
    start = time.perf_counter()
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    out: dict[str, Any] = {"mode": mode, "adapter": adapter.summary}
    out["has_f64"] = "shader-f64" in adapter.features
    out["precheck_ms"] = (time.perf_counter() - start) * 1e3
    start = time.perf_counter()
    import pygfx as gfx
    from rendercanvas.offscreen import RenderCanvas

    out["import_pygfx_ms"] = (time.perf_counter() - start) * 1e3
    shared_f64 = mode.startswith("shared")
    configure: dict[str, Any] = {"preferred_features": {"shader-f64"}} if shared_f64 else {}
    wgpu.preconfigure_default_device("E9", adapter=adapter, required_limits=device_limits(adapter), **configure)
    start = time.perf_counter()
    canvas = RenderCanvas(size=(640, 360))
    renderer = gfx.renderers.WgpuRenderer(canvas)
    device = gfx.renderers.wgpu.get_shared().device
    out["renderer_device_ms"] = (time.perf_counter() - start) * 1e3
    out["device_has_f64"] = "shader-f64" in device.features

    table = fg.demo_scene()
    n_roots = size["view_roots"]
    pos, direction = fg.demo_rays(n_roots, seed=41)
    tracer = fg.FastTracer(device, max_rays=6 * n_roots + 1024, max_segments=2 * n_roots + 1024, max_depth=16)
    tracer.set_table(table)
    tracer.set_rays(pos, direction, n_display=n_roots // 10)
    buffer = gfx.Buffer(nbytes=tracer.segment_bytes, nitems=tracer.segment_vertices, format="3xf4")
    buffer._wgpu_object = tracer.segment_buffer
    buffer._wgpu_usage = int(wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.VERTEX | wgpu.BufferUsage.COPY_SRC)
    scene = gfx.Scene()
    scene.add(gfx.Background.from_color("#000"))
    scene.add(gfx.Line(gfx.Geometry(positions=buffer), gfx.LineMaterial(thickness=1.0, color="#fff")))
    camera = gfx.OrthographicCamera(900, 500)
    camera.local.position = (300, 100, 500)
    camera.look_at((300, 100, 0))

    def frame() -> None:
        encoder = device.create_command_encoder()
        tracer.encode(encoder)
        device.queue.submit([encoder.finish()])
        renderer.render(scene, camera)

    canvas.request_draw(frame)

    def draw_once() -> tuple[float, int]:
        begin = time.perf_counter()
        image = np.asarray(canvas.draw())
        tracer.wait()
        return (time.perf_counter() - begin) * 1e3, int(np.count_nonzero(image[..., :3].sum(axis=2)))

    draw_once()  # the first frame compiles the render pipeline
    clocks, lit = [], 0
    for _ in range(size["view_frames"]):
        clock, lit = draw_once()
        clocks.append(clock)
    out["frame_ms"] = clocks
    out["frame_median_ms"] = float(np.median(clocks))
    out["frame_p95_ms"] = float(np.percentile(clocks, 95))
    out["lit_pixels"] = lit

    n_check = min(n_roots, 20_000)
    pos_check, dir_check = fg.demo_rays(n_check, seed=42)
    cpu = fg.cpu_trace(table, pos_check, dir_check, max_depth=16)
    fixed = make_tracer(device, cpu, n_check, real="f32", max_depth=16)

    def f32_hash() -> str:
        fixed.set_table(table)
        fixed.set_rays(pos_check, dir_check)
        fixed.run()
        return sorted_event_hash(fixed.read_events())

    out["f32_hash"] = f32_hash()
    out["f32_hash_repeat"] = f32_hash()

    if mode != "plain":
        start = time.perf_counter()
        device64 = device if shared_f64 else fg.acquire_device(required_features=["shader-f64"])
        out["f64_device_ms"] = (time.perf_counter() - start) * 1e3
        start = time.perf_counter()
        tracer64 = make_tracer(device64, cpu, n_check, max_depth=fg.MAX_DEPTH)
        out["f64_pipeline_ms"] = (time.perf_counter() - start) * 1e3
        out["f64"] = trace_case(device64, table, pos_check, dir_check, noise_seed=None, tracer=tracer64)
        out["f32_hash_after_f64"] = f32_hash()
        _, out["lit_pixels_after_f64"] = draw_once()
    if mode.endswith("_bulk"):
        bulk: dict[str, Any] = {}
        for chunk in (n_roots // 10, n_roots):
            pos_b, dir_b = fg.demo_rays(chunk, seed=43)
            worker = fg.FastTracer(
                device64, real="f64", max_segments=0, max_depth=fg.MAX_DEPTH, **capacity(table, pos_b, dir_b)
            )
            worker.set_table(table)
            bulk[str(chunk)] = frames_during_bulk(worker, pos_b, dir_b, draw_once, size["view_frames"])
        out["bulk"] = bulk
    return out


def frames_during_bulk(
    worker: fg.FastTracer, pos: np.ndarray, direction: np.ndarray, draw_once: Any, frames: int
) -> dict[str, Any]:
    """Frames on this thread while ``worker`` traces and reads back in a loop on another."""
    stop = threading.Event()
    bulk_ms: list[float] = []
    errors: list[str] = []

    def loop() -> None:
        try:
            while not stop.is_set():
                begin = time.perf_counter()
                worker.set_rays(pos, direction)
                worker.run()
                worker.read_events()
                worker.read_counters()
                bulk_ms.append((time.perf_counter() - begin) * 1e3)
        except Exception as exc:  # noqa: BLE001 - reported, and the frames still say what happened
            errors.append(_error_text(exc))

    thread = threading.Thread(target=loop)
    thread.start()
    clocks = [draw_once()[0] for _ in range(frames)]
    stop.set()
    thread.join()
    return {
        "frame_median_ms": float(np.median(clocks)),
        "frame_p95_ms": float(np.percentile(clocks, 95)),
        "frame_max_ms": float(np.max(clocks)),
        "bulk_median_ms": float(np.median(bulk_ms)) if bulk_ms else None,
        "bulk_max_ms": float(np.max(bulk_ms)) if bulk_ms else None,
        "bulk_runs": len(bulk_ms),
        "errors": errors,
    }


def child_cross_device() -> dict[str, Any]:
    """A separate f64 device cannot touch the render device's buffers: the plan's reason to share."""
    import pygfx as gfx
    from rendercanvas.offscreen import RenderCanvas

    gfx.renderers.WgpuRenderer(RenderCanvas(size=(64, 64)))
    render_device = gfx.renderers.wgpu.get_shared().device
    render_tracer = fg.FastTracer(render_device, max_rays=64, max_segments=64, max_depth=4)
    other = fg.acquire_device(required_features=["shader-f64"])
    try:
        fg.FastTracer(other, max_rays=64, max_segments=64, max_depth=4, segment_buffer=render_tracer.segment_buffer)
    except Exception as exc:  # noqa: BLE001 - the refusal is the measurement
        return {"refused": True, "error": _error_text(exc)}
    return {"refused": False}


def speed_case(label: str, n_roots: int, n_single: int) -> tuple[fg.FastTable, np.ndarray, np.ndarray, Any]:
    """(table, pos, direction, sequential system) of a speed case; the system only for the single lens."""
    if label == "demo_scene":
        pos, direction = fg.demo_rays(n_roots, seed=81)
        return fg.demo_scene(), pos, direction, None
    if label == "S-L-AL":
        scene = fg.resolve_scene(bs.s_l_al())
        pos, direction = fg.source_rays(scene.source, n_roots, seed=82)
        return fg.table_from_scene(scene), pos, direction, None
    if label == "S-Mich-L a=1":
        scene = bs.s_mich_l(1.0)
        pos, direction = fg.source_rays(scene.source, n_roots, seed=83)
        return fg.table_from_scene(scene), pos, direction, None
    if label == "AL100200G":
        glass = default_glass_provider()
        builder = fg.TableBuilder(glass)
        builder.zmx("L", "AL100200G.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=WL_LENS_UM)
        pos, direction = fg.fan_rays(
            (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), n_single, radius=45.0, theta=1e-3, back_mm=5.0, seed=84
        )
        return builder.build(), pos, direction, load_zmx(common.zmx_path("AL100200G.zmx"), glass=glass).system
    raise ValueError(label)


def cpu_job(table: fg.FastTable, pos: np.ndarray, direction: np.ndarray, threads: int) -> int:
    """CPU f64 on one ray set: its rays split among ``threads``. Returns the events, so nothing is optimised away."""
    if threads == 1:
        return fg.cpu_trace(table, pos, direction, max_depth=fg.MAX_DEPTH).counters["event_count"]
    parts = np.array_split(np.arange(len(pos)), threads)
    with ThreadPoolExecutor(threads) as pool:
        traces = list(pool.map(lambda ix: fg.cpu_trace(table, pos[ix], direction[ix], max_depth=fg.MAX_DEPTH), parts))
    return sum(t.counters["event_count"] for t in traces)


def gpu_job(tracer: fg.FastTracer, pos: np.ndarray, direction: np.ndarray) -> int:
    """GPU f64 on one ray set, the results read back: what a bulk job needs. Returns the events, as ``cpu_job``."""
    tracer.set_rays(pos, direction)
    tracer.run()
    events = tracer.read_events()
    counters = tracer.read_counters()
    if counters["event_count"] != len(events) or counters["ray_overflow"]:
        raise ValueError(f"tracer too small for this job: {counters}")
    return len(events)


def uncached_sources() -> dict[str, str]:
    """A shader no driver cache has seen: a seed constant moved by 1e-15 of itself per run, far below any effect."""
    source = (fg.SHADER_DIR / "intersect.wgsl").read_text(encoding="utf-8")
    old = "const SEED_BRANCH_SLACK: real = 1e-6;"
    if old not in source:
        raise ValueError("the uncached shader lost its anchor in intersect.wgsl")
    nonce = time.time_ns() % 1_000_003
    return {"intersect": source.replace(old, f"const SEED_BRANCH_SLACK: real = {1e-6 * (1.0 + nonce * 1e-15):.17e};")}


def child_cold(which: str, label: str) -> dict[str, Any]:
    """The first job in a fresh process. The table is built outside the clock (both sides need it); numpy is imported.

    gpu: import wgpu, adapter, device, a shader no cache has seen and its pipeline, the upload, the trace, the readback.
    cpu: the thread pool and the numpy tracer's first run.
    """
    size = sizes()
    table, pos, direction, _ = speed_case(label, size["speed_roots"], size["speed_single"])
    room = capacity(table, pos, direction)
    sources = uncached_sources()
    start = time.perf_counter()
    if which == "gpu":
        import wgpu

        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        device = adapter.request_device_sync(required_features=["shader-f64"], required_limits=device_limits(adapter))
        tracer = fg.FastTracer(device, real="f64", max_segments=0, max_depth=fg.MAX_DEPTH, sources=sources, **room)
        tracer.set_table(table)
        built = time.perf_counter()
        events = gpu_job(tracer, pos, direction)
        return {"ms": (time.perf_counter() - start) * 1e3, "build_ms": (built - start) * 1e3, "events": events}
    with common._thread_limits(1):  # one OpenBLAS thread per pool thread: the CPU's best case at this budget
        events = cpu_job(table, pos, direction, CPU_BUDGET_THREADS)
    return {"ms": (time.perf_counter() - start) * 1e3, "events": events}


def child_self_check() -> dict[str, Any]:
    """The cold cost of plan 176's check in a fresh process: pre-check, device, table, shader, 1,000 rays each way."""
    start = time.perf_counter()
    import wgpu

    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    device = adapter.request_device_sync(required_features=["shader-f64"], required_limits=device_limits(adapter))
    ready = time.perf_counter()
    table = self_check_table()
    built = time.perf_counter()
    check = self_check(device, table=table, sources=uncached_sources())
    done = time.perf_counter()
    return {
        "device_ms": (ready - start) * 1e3,
        "table_ms": (built - ready) * 1e3,
        "check_ms": (done - built) * 1e3,
        "total_ms": (done - start) * 1e3,
        "ok": check["ok"],
        "reason": check["reason"],
        "pos_max_mm": check.get("pos_max_mm"),
    }


def child_main(mode: str) -> None:
    head, _, rest = mode.partition(":")
    if head == "adapter":
        result = child_adapter(int(rest))
    elif head == "enumerate":
        result = child_enumerate()
    elif head == "order":
        result = child_order(rest)
    elif head == "view":
        result = child_view(rest)
    elif head == "cross_device":
        result = child_cross_device()
    elif head == "cold":
        which, _, label = rest.partition(":")
        result = child_cold(which, label)
    elif head == "self_check":
        result = child_self_check()
    else:
        raise ValueError(f"unknown child mode {mode!r}")
    print(CHILD_MARK + json.dumps(common._plain(result, strict=True), ensure_ascii=True), flush=True)


def run_child(mode: str, timeout_s: float = 900.0) -> dict[str, Any]:
    """Run ``e9_f64.py --child <mode>``. A crash is a result: the exit code and the end of stderr come back."""
    try:
        done = subprocess.run(
            [sys.executable, str(common.BENCH_P0 / "e9_f64.py"), "--child", mode],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except subprocess.TimeoutExpired:
        return {"crashed": True, "timed_out_s": timeout_s, "mode": mode}
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(CHILD_MARK):
            return json.loads(line[len(CHILD_MARK) :])
    return {"crashed": True, "exit_code": done.returncode, "stderr": done.stderr[-1500:], "mode": mode}


def run_adapters(ckpt: Any, rev: str) -> dict[str, Any]:
    """Part 1. Each probe is a fresh process; ``gpu_exclusive`` here covers them through the environment."""
    key = {"rev": rev, "part": "adapters"}
    value = ckpt.get(key)
    if value is not None:
        return value
    with common.gpu_exclusive():
        enumerate_runs = [run_child("enumerate") for _ in range(3)]
        n_adapters = enumerate_runs[0].get("n_adapters", 0)
        rows = [run_child(f"adapter:{index}") for index in range(n_adapters)]
        modes = ("defaults", "required", "preferred_on_d3d12", "too_late")
        orders = {mode: run_child(f"order:{mode}") for mode in modes}
    return ckpt.put(key, {"enumerate": enumerate_runs, "rows": rows, "orders": orders})


def run_view(ckpt: Any, rev: str) -> dict[str, Any]:
    """Part 7, each configuration a fresh process: the default device exists once per process."""
    key = {"rev": rev, "part": "view", "quick": common.quick()}
    value = ckpt.get(key)
    if value is not None:
        return value
    out: dict[str, Any] = {}
    with common.gpu_exclusive():
        for mode in ("plain", "shared", "separate", "shared_bulk", "separate_bulk"):
            out[mode] = run_child(f"view:{mode}")
        out["cross_device"] = run_child("cross_device")
    return ckpt.put(key, out)


def run_software_control(n: int, table: fg.FastTable, pos: np.ndarray, direction: np.ndarray) -> dict[str, Any]:
    """The speed gate must be able to fail: f32 on the software adapter, which has no f64 and much less to give."""
    room = capacity(table, pos[:n], direction[:n])
    with common.gpu_exclusive():
        device = fg.acquire_device(backend="D3D12", software=True)
        tracer = fg.FastTracer(device, max_segments=0, max_depth=fg.MAX_DEPTH, **room)
        tracer.set_table(table)
        tracer.set_rays(pos[:n], direction[:n])
        begin = time.perf_counter()
        tracer.run()
        tracer.read_events()
        gpu_ms = (time.perf_counter() - begin) * 1e3
    begin = time.perf_counter()
    with common._thread_limits(1):
        cpu_job(table, pos[:n], direction[:n], CPU_BUDGET_THREADS)
    cpu_ms = (time.perf_counter() - begin) * 1e3
    return {
        "adapter": device.adapter.info["device"],
        "n": n,
        "gpu_ms": gpu_ms,
        "cpu_ms": cpu_ms,
        "ratio": cpu_ms / gpu_ms,
    }


def run_speed(size: dict[str, int]) -> tuple[dict[str, Any], Any]:
    """Part 8, all inside one ``timed_section``. GPU clocks include the upload and the readback; CPU clocks are the
    numpy tracer on the same rays, one thread and the plan's budget. No checkpoint: a clock is only good for its run."""
    cases: dict[str, Any] = {}
    samples = size["speed_samples"]
    with common.timed_section(gpu=True) as record, common.cpu_slots(1):
        with common.gpu_exclusive():
            device = fg.acquire_device(required_features=["shader-f64"])
        for label in ("demo_scene", "S-L-AL", "S-Mich-L a=1", "AL100200G"):
            table, pos, direction, system = speed_case(label, size["speed_roots"], size["speed_single"])
            n = len(pos)
            room = capacity(table, pos, direction)
            with common.gpu_exclusive():
                begin = time.perf_counter()
                tracer = fg.FastTracer(device, real="f64", max_segments=0, max_depth=fg.MAX_DEPTH, **room)
                tracer.set_table(table)
                build_ms = (time.perf_counter() - begin) * 1e3
                gpu_ms, events = [], 0
                for _ in range(2 * samples + 1):
                    begin = time.perf_counter()
                    events = gpu_job(tracer, pos, direction)
                    gpu_ms.append((time.perf_counter() - begin) * 1e3)
                f32_tracer = fg.FastTracer(device, max_segments=0, max_depth=fg.MAX_DEPTH, **room)
                f32_tracer.set_table(table)
                f32_ms = []
                for _ in range(samples):
                    begin = time.perf_counter()
                    gpu_job(f32_tracer, pos, direction)
                    f32_ms.append((time.perf_counter() - begin) * 1e3)
                del tracer, f32_tracer
                new_job_ms = []
                for _ in range(samples):
                    begin = time.perf_counter()
                    fresh = fg.FastTracer(device, real="f64", max_segments=0, max_depth=fg.MAX_DEPTH, **room)
                    fresh.set_table(table)
                    gpu_job(fresh, pos, direction)
                    new_job_ms.append((time.perf_counter() - begin) * 1e3)
                    del fresh
            cold_gpu, cold_cpu = [], []
            for _ in range(size["cold_samples"]):
                with common.gpu_exclusive():
                    cold_gpu.append(run_child(f"cold:gpu:{label}"))
                cold_cpu.append(run_child(f"cold:cpu:{label}"))
            cpu_one, cpu_budget = [], []
            with common._thread_limits(1):  # one OpenBLAS thread per pool thread: the CPU's best case at this budget
                for _ in range(samples):
                    begin = time.perf_counter()
                    cpu_job(table, pos, direction, CPU_BUDGET_THREADS)
                    cpu_budget.append((time.perf_counter() - begin) * 1e3)
                for _ in range(max(samples // 2, 1)):
                    begin = time.perf_counter()
                    cpu_job(table, pos, direction, 1)
                    cpu_one.append((time.perf_counter() - begin) * 1e3)
                sequential_ms = []
                if system is not None:
                    bundle = RayBundle(pos, direction, WL_LENS_UM)
                    glass = default_glass_provider()
                    for _ in range(max(samples // 2, 1)):
                        begin = time.perf_counter()
                        trace(system, bundle, glass, start_surface=1)
                        sequential_ms.append((time.perf_counter() - begin) * 1e3)
            warm = gpu_ms[1:]  # the first run after the pipeline is the new-job clock's, reported there
            cpu_best = min(*cpu_budget, *cpu_one)
            cases[label] = {
                "n_roots": n,
                "n_events": events,
                "gpu_f64_ms": gpu_ms,
                "gpu_f64_build_ms": build_ms,
                "gpu_f64_median_ms": float(np.median(warm)),
                "gpu_f64_p95_ms": float(np.percentile(warm, 95)),
                "gpu_new_job_ms": new_job_ms,
                "gpu_f32_ms": f32_ms,
                "f64_over_f32": float(np.median(warm) / np.median(f32_ms)),
                "cpu_budget_ms": cpu_budget,
                "cpu_one_ms": cpu_one,
                "sequential_one_ms": sequential_ms,
                "cold_gpu": cold_gpu,
                "cold_cpu": cold_cpu,
                # the slowest GPU clock against the fastest CPU clock: a loaded PC cannot flatter the ratio
                "ratio_warm": float(cpu_best / np.percentile(warm, 95)),
                "ratio_new_job": float(cpu_best / max(new_job_ms)),
                "ratio_warm_median": float(np.median(cpu_budget) / np.median(warm)),
                "ratio_one": float(min(cpu_one) / np.percentile(warm, 95)),
                "ratio_process": float(
                    min(c["ms"] for c in cold_cpu) / max(c["ms"] for c in cold_gpu)
                    if all("ms" in c for c in cold_cpu + cold_gpu)
                    else 0.0
                ),
            }
            if sequential_ms:
                cases[label]["ratio_sequential"] = float(min(sequential_ms) / np.percentile(warm, 95))
        table, pos, direction, _ = speed_case("demo_scene", size["speed_roots"], size["speed_single"])
        sweep = []
        for n in (100, 1000, 10_000, 100_000):
            if n > len(pos):
                break
            part_p, part_d = pos[:n], direction[:n]
            room = capacity(table, part_p, part_d)
            with common.gpu_exclusive():
                tracer = fg.FastTracer(device, real="f64", max_segments=0, max_depth=fg.MAX_DEPTH, **room)
                tracer.set_table(table)
                gpu_job(tracer, part_p, part_d)
                gpu_clock = []
                for _ in range(2 * samples):
                    begin = time.perf_counter()
                    gpu_job(tracer, part_p, part_d)
                    gpu_clock.append((time.perf_counter() - begin) * 1e3)
            cpu_clock = []
            with common._thread_limits(1):
                for _ in range(samples):
                    begin = time.perf_counter()
                    cpu_job(table, part_p, part_d, 1)
                    cpu_clock.append((time.perf_counter() - begin) * 1e3)
            sweep.append(
                {
                    "n_roots": n,
                    "gpu_median_ms": float(np.median(gpu_clock)),
                    "cpu_one_median_ms": float(np.median(cpu_clock)),
                    "ratio_one": float(np.median(cpu_clock) / np.median(gpu_clock)),
                }
            )
        software = run_software_control(min(size["speed_roots"] // 10, 20_000), table, pos, direction)
        cases["sweep"] = sweep
        cases["software_control"] = software
    return cases, record


# ---- summaries and planted defects -------------------------------------------------


def kind_summary(kinds: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per kind, over all placements and strata: the gate numbers and the numbers that stand beside them."""
    out = {}
    for name, places in kinds.items():
        strata = [(place, label, s) for place, value in places.items() for label, s in value.items()]
        hits = [(place, label, deg, s[deg]) for place, label, s in strata for deg in ("30deg", "60deg")]
        worst_hit = max(hits, key=lambda row: row[3]["pos_max_mm"])
        worst_tangent = max(hits, key=lambda row: row[3]["tangent_pos_max_mm"])
        worst_noise = max(hits, key=lambda row: row[3]["noise_pos_max_mm"])
        out[name] = {
            "sag_z_uniform_max_mm": max(s["sag"]["z_max_mm"] for _, label, s in strata if label == "uniform"),
            "sag_z_any_stratum_max_mm": max(s["sag"]["z_max_mm"] for _, _, s in strata),
            "sag_grad_max": max(s["sag"]["grad_max"] for _, _, s in strata),
            "sag_domain_mismatch": sum(s["sag"]["n_domain_mismatch"] for _, _, s in strata),
            "hit_pos_max_mm": worst_hit[3]["pos_max_mm"],
            "hit_worst_case": f"{worst_hit[0]} {worst_hit[1]} {worst_hit[2]}",
            "hit_noise_pos_max_mm": worst_noise[3]["noise_pos_max_mm"],
            "hit_n_rays": sum(row[3]["n"] for row in hits),
            "hit_n_over": sum(row[3]["n_pos_over"] for row in hits),
            "hit_only_one_side": sum(row[3]["n_only_cpu"] + row[3]["n_only_gpu"] for row in hits),
            "hit_only_one_side_clear": sum(row[3]["n_only_clear"] for row in hits),
            "noise_only_one_side": sum(row[3]["noise_only_one"] for row in hits),
            "newton_max": max(row[3]["newton_max"] for row in hits),
            "tangent_n": sum(row[3]["n_tangent"] for row in hits),
            "tangent_pos_max_mm": worst_tangent[3]["tangent_pos_max_mm"],
            "tangent_case": f"{worst_tangent[0]} {worst_tangent[1]} {worst_tangent[2]}",
            "tangent_n_over": sum(row[3]["n_tangent_over"] for row in hits),
            "tangent_noise_pos_max_mm": max(row[3]["noise_tangent_pos_max_mm"] for row in hits),
            "tangent_noise_n_over": sum(row[3]["noise_n_tangent_over"] for row in hits),
        }
    return out


def scene_group_criteria(name: str, rows: dict[str, dict[str, Any]]) -> list[common.Criterion]:
    """Position, OPL, paths and counters of a group of trace cases, each with its worst case named."""
    real = {label: row for label, row in rows.items() if "pos_max_mm" in row}
    worst_pos = max(real, key=lambda label: real[label]["pos_max_mm"])
    worst_opl = max(real, key=lambda label: real[label]["opl_max_mm"])
    total_roots = sum(row["n_roots"] for row in real.values())
    noise = real[worst_pos].get("noise_pos_max_mm")
    beside = "" if noise is None else f", 같은 경우 CPU 자신과의 차 {noise:.1e} mm"
    return [
        common.Criterion(
            f"{name}: 위치 (물리 사건 전부)",
            real[worst_pos]["pos_max_mm"],
            LIMIT_MM,
            "<=",
            worst_pos,
            "mm",
            f"{len(real)}경우, 광선 {total_roots}개{beside}",
        ),
        common.Criterion(f"{name}: OPL 절대값", real[worst_opl]["opl_max_mm"], LIMIT_MM, "<=", worst_opl, "mm"),
        common.Criterion(
            f"{name}: 한쪽에만 있는 사건", sum(row["n_unmatched"] for row in real.values()), 0, "==", "", "개"
        ),
        common.Criterion(
            f"{name}: 다른 계수기", sum(len(row["counters_diff"]) for row in real.values()), 0, "==", "", "개"
        ),
    ]


def build_controls(device: Any, ckpt: Any, rev: str, n: int) -> list[dict[str, Any]]:
    """Planted defects. Each must be caught by the number the real run reports."""
    key = {"rev": rev, "part": "controls", "n": n}
    value = ckpt.get(key)
    if value is not None:
        return value
    controls: list[dict[str, Any]] = []

    def add(name: str, expected: str, observed: str, ok: bool) -> None:
        controls.append({"name": name, "expected": expected, "observed": observed, "ok": bool(ok)})

    scene = bs.s_mz_l(1.0)
    base = fg.table_from_scene(scene)
    pos, direction = fg.source_rays(scene.source, n, seed=91)
    cpu = fg.cpu_trace(base, pos, direction, max_depth=fg.MAX_DEPTH)

    def gpu_run(table: fg.FastTable, real: str = "f64", sources: dict[str, str] | None = None) -> np.ndarray:
        with common.gpu_exclusive():
            tracer = make_tracer(device, cpu, n, real=real, max_depth=fg.MAX_DEPTH, sources=sources)
            tracer.set_table(table)
            tracer.set_rays(pos, direction)
            tracer.run()
            return tracer.read_events()

    # just above the limit: the estimator's resolution, not only its existence
    moved = replace(base, rows=list(base.rows))
    mirror = moved.index("M_A")
    moved.rows[mirror] = replace(
        moved.rows[mirror], origin=moved.rows[mirror].origin + 2e-9 * moved.rows[mirror].rotation[:, 2]
    )
    stats = compare(gpu_run(moved), cpu)
    add(
        "M_A를 법선으로 2e-9 mm 이동",
        f"위치 > {LIMIT_MM:g} mm",
        f"위치 = {stats['pos_max_mm']:.3e} mm",
        stats["pos_max_mm"] > LIMIT_MM,
    )

    stats = compare(gpu_run(base, real="f32"), cpu)
    add(
        "f32 추적기를 f64 기준과 비교",
        f"위치 > {LIMIT_MM:g} mm",
        f"위치 = {stats['pos_max_mm']:.3e} mm",
        stats["pos_max_mm"] > LIMIT_MM,
    )

    stats = compare(gpu_run(base), cpu)
    add(
        "GPU f64가 CPU의 복사본이 아님(자기 비교 방지)",
        "오차 > 0인 사건 비율 > 0.1, 위치 <= 상한",
        f"{stats['nonzero_pos_fraction']:.3f}, 위치 {stats['pos_max_mm']:.3e} mm",
        stats["nonzero_pos_fraction"] > 0.1 and stats["pos_max_mm"] <= LIMIT_MM,
    )

    again = fg.cpu_trace(base, pos, direction, max_depth=fg.MAX_DEPTH)
    same = (again.pos.tobytes(), again.opl.tobytes(), again.dir.tobytes()) == (
        cpu.pos.tobytes(),
        cpu.opl.tobytes(),
        cpu.dir.tobytes(),
    )
    add("CPU f64 재실행 비트 동일(AC-29의 전제)", "같은 비트", str(same), same)

    # the sag probe, on a coefficient: 1e-9 of the curvature is about the limit on LA1131's 3.9 mm sag
    table = lens_table((499.93, -499.87, 499.81), (1.0, 2.0, 3.0))
    for label, file_name, surface, change in (
        ("LA1131 곡률 × (1 + 1e-8)", "LA1131.zmx", "S1", {"curv": 1.0 + 1e-8}),
        ("AX2510-A 원뿔 계수 × (1 + 1e-7)", "AX2510-A.zmx", "S2", {"parm1": 1.0 + 1e-7}),
        ("AL100200G PARM 3 × (1 + 1e-5)", "AL100200G.zmx", "S1", {"parm3": 1.0 + 1e-5}),
        ("45-940 곡률 × (1 + 1e-8)", "45-940.zmx", "S1", {"curv": 1.0 + 1e-8}),
    ):
        index = table.index(f"{file_name}:{surface}")
        row = table.rows[index]
        surface_obj = row.surface
        if "curv" in change:
            surface_obj = replace(surface_obj, curv=surface_obj.curv * change["curv"])
        else:
            which, factor = next((int(k[4:]), v) for k, v in change.items())
            surface_obj = replace(
                surface_obj, parm=tuple((i, v * factor if i == which else v) for i, v in surface_obj.parm)
            )
        planted = replace(table, rows=list(table.rows))
        planted.rows[index] = replace(row, surface=surface_obj)
        with common.gpu_exclusive():
            stats = sag_stats(
                fg.SagProbe(device, planted, real="f64"), index, row, full_points(row.extent, 20_000, "uniform", 92)
            )
        add(label, f"z > {LIMIT_MM:g} mm", f"z = {stats['z_max_mm']:.3e} mm", stats["z_max_mm"] > LIMIT_MM)

    # the intersection probe, in f32 clothes: the f32 Newton against the f64 reference must show
    index = table.index("AL100200G.zmx:S1")
    row = table.rows[index]
    xy = full_points(row.extent, 20_000, "uniform", 93)
    aim_p, aim_d = aimed(row, xy, math.radians(30.0), 94)
    with common.gpu_exclusive():
        stats = hit_stats(fg.SagProbe(device, table), index, row, table.arrays()["quad"][index], aim_p, aim_d)
    add(
        "f32 교점 탐색을 f64 기준과 비교",
        f"교점 > {LIMIT_MM:g} mm",
        f"교점 = {stats['pos_max_mm']:.3e} mm",
        stats["pos_max_mm"] > LIMIT_MM,
    )

    # the sequential comparison: the lens index off by 1e-8, against the project's own tracer
    glass = default_glass_provider()
    system = load_zmx(common.zmx_path("LA1131.zmx"), glass=glass).system
    builder = fg.TableBuilder(glass)
    builder.zmx("L", "LA1131.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=WL_LENS_UM)
    lens = builder.build()
    fan_p, fan_d = fg.fan_rays((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2000, radius=10.0, theta=1e-2, back_mm=30.0, seed=96)
    seq = trace(system, RayBundle(fan_p, fan_d, WL_LENS_UM), glass, start_surface=1)
    good = sequential_run(device, lens, fan_p, fan_d, seq)
    lens.rows[0] = replace(lens.rows[0], n_plus=lens.rows[0].n_plus * (1.0 + 1e-8))
    bad = sequential_run(device, lens, fan_p, fan_d, seq)
    add(
        "LA1131 굴절률 × (1 + 1e-8), 순차 trace와 비교",
        f"OPL > {LIMIT_MM:g} mm, 고치기 전 ≤ 상한, 비교 광선 > 0",
        f"OPL {bad['opl_max_mm']:.3e} mm, 고치기 전 {good['opl_max_mm']:.3e} mm, 광선 {good['n_compared']}개",
        bad["opl_max_mm"] > LIMIT_MM and good["opl_max_mm"] <= LIMIT_MM and good["n_compared"] > 0,
    )

    # the arithmetic classifier, on values made by numpy
    rng = np.random.default_rng(95)
    hi = rng.uniform(256.0, 512.0, 1000)
    low = rng.uniform(-0.49, 0.49, 1000) * np.spacing(hi)
    strict = (hi - hi) - low
    moved_form = hi - (hi + low)
    seen = classify_reassociation(strict, strict, moved_form), classify_reassociation(moved_form, strict, moved_form)
    add(
        "재결합 판별기 (numpy로 만든 두 식)",
        "strict, reassociated",
        ", ".join(seen),
        seen == ("strict", "reassociated"),
    )
    return ckpt.put(key, controls)


# ---- the result: rev_key stops here, nothing below this line changes what was measured


def verdict_of(criteria: list[common.Criterion]) -> tuple[str, list[str]]:
    """The row's only recovery is the fallback: any failed criterion means CPU f64 and the indicator."""
    if all(c.passed for c in criteria):
        return "합격", []
    return "복구", ["대량 광선은 CPU f64 + 표시 (계획 413, AC-29)"]


def speed_criteria(speed: dict[str, Any]) -> list[common.Criterion]:
    kind = "공식" if common.official() else "잠정"
    rows = []
    for label, case in speed.items():
        if label in ("sweep", "software_control"):
            continue
        where = f"{label}, 광선 {case['n_roots']}"
        rows.append(
            common.Criterion(
                f"속도: GPU f64 / CPU f64 ({kind})",
                case["ratio_warm"],
                SPEED_MIN,
                ">=",
                where,
                "배",
                "CPU 최소(1·4스레드 중 빠른 쪽) / GPU p95, 올리기와 읽어오기 포함",
            )
        )
        rows.append(
            common.Criterion(
                f"속도: 새 작업, 버퍼와 파이프라인부터 ({kind})",
                case["ratio_new_job"],
                SPEED_MIN,
                ">=",
                where,
                "배",
                "장치와 자기 검사가 끝난 앱의 첫 대량 작업에 해당",
            )
        )
    return rows


def speed_summary(rows: list[common.Criterion]) -> str:
    kind = "공식" if common.official() else "잠정"
    return f"속도 최소 {min(row.value for row in rows):.1f}배({kind}, ≥ 3)"


def main() -> None:
    ckpt = common.checkpoint(EXP)
    rev = rev_key()
    size = sizes()
    quick = common.quick()
    places = QUICK_PLACEMENTS if quick else tuple(PLACEMENTS)

    if common.official():
        previous = common.read_result(EXP)
        if previous is None:
            raise RuntimeError("the official run re-times E9 only; run the accuracy part first")
        speed, record = run_speed(size)
        kept = [c for c in previous["criteria"] if not c["name"].startswith("속도")]
        criteria = [
            common.Criterion(c["name"], c["value"], c["limit"], c["op"], c["case"], c["unit"], c["note"]) for c in kept
        ]
        rows = speed_criteria(speed)
        criteria += rows
        verdict, recovery = verdict_of(criteria)
        head, tail = previous["params"]["summary_head"], previous["params"]["summary_tail"]
        detail_path = common.results_dir() / f"{EXP}.detail.json"
        if detail_path.exists():
            common.write_detail(EXP, {**json.loads(detail_path.read_text(encoding="utf-8")), "speed": speed})
        common.write_result(
            EXP,
            verdict,
            f"{head}; {speed_summary(rows)}; {tail}",
            criteria,
            recovery=recovery,
            proposals=previous["proposals"],
            negative_controls=previous["negative_controls"],
            checked_range=previous["checked_range"],
            timing=record.timing(samples_ms=speed["demo_scene"]["gpu_f64_ms"][1:], cases=speed),
            params=previous["params"],
            notes_ko=[n for n in previous["notes_ko"] if not n.startswith("속도(")] + [speed_note(speed)],
        )
        return

    with common.cpu_slots(1):
        with common.gpu_exclusive():
            device = fg.acquire_device(required_features=["shader-f64"])
            arith = ckpt.get({"rev": rev, "part": "arith", "n": size["arith"]})
            if arith is None:
                arith = {
                    "vulkan_f64": arith_report(device, "f64", size["arith"]),
                    "vulkan_f32": arith_report(device, "f32", size["arith"]),
                }
                other = fg.acquire_device(backend="D3D12")
                arith["d3d12_f32"] = arith_report(other, "f32", size["arith"])
                other = fg.acquire_device(backend="D3D12", software=True)
                arith["software_f32"] = arith_report(other, "f32", min(size["arith"], 1 << 16))
                arith = ckpt.put({"rev": rev, "part": "arith", "n": size["arith"]}, arith)
        adapters = run_adapters(ckpt, rev)
        kinds = run_kinds(device, ckpt, rev, size, places)
        synthetic = run_synthetic(device, ckpt, rev, size["sag_stress"])
        scenes = run_scenes(device, ckpt, rev, size["scene_rays"])
        demo = run_demo(device, ckpt, rev, size["demo_chunk"], size["demo_chunks"])
        zmx = zmx_cases(device, ckpt, rev, size["zmx_rays"])
        branching = run_branching(device, ckpt, rev, size["branch_rays"])
        sign = sign_test(device)
        stress = ckpt.get({"rev": rev, "part": "stress", "n": size["stress_rays"]})
        if stress is None:
            n = size["stress_rays"]
            stress = {
                "apex": apex_stress(device, n),
                "rim": rim_stress(device, n),
                "critical": critical_stress(device, n),
            }
            stress = ckpt.put({"rev": rev, "part": "stress", "n": n}, stress)
        check = run_self_check(device, ckpt, rev, size["false_alarm_seeds"])
        backends = ckpt.get({"rev": rev, "part": "backends"})
        if backends is None:
            import wgpu

            with common.gpu_exclusive():
                adapters_now = wgpu.gpu.enumerate_adapters_sync()
                vulkan = next(a for a in adapters_now if "shader-f64" in a.features)
                d3d12 = next(
                    a for a in adapters_now if a.info["backend_type"] == "D3D12" and a.info["adapter_type"] != "CPU"
                )
                label, file_name, old, new = next(m for m in MUTANTS if m[0] == "교점을 f32로 반올림")
                backends = {
                    "vulkan": choose_bulk_backend(vulkan),
                    "d3d12": choose_bulk_backend(d3d12),
                    "vulkan_defect": choose_bulk_backend(vulkan, sources=mutate(file_name, old, new)),
                    "defect": label,
                }
                cold_check = [run_child("self_check") for _ in range(size["cold_samples"])]
            backends["cold_self_check"] = cold_check
            backends = ckpt.put({"rev": rev, "part": "backends"}, backends)
        view = run_view(ckpt, rev)
        controls = build_controls(device, ckpt, rev, min(size["scene_rays"], 20_000))
    speed, record = run_speed(size)
    finish(
        arith,
        adapters,
        kinds,
        synthetic,
        scenes,
        demo,
        zmx,
        branching,
        sign,
        stress,
        check,
        backends,
        view,
        controls,
        speed,
        record,
        size,
        places,
    )


def finish(
    arith: dict[str, Any],
    adapters: dict[str, Any],
    kinds: dict[str, Any],
    synthetic: dict[str, Any],
    scenes: dict[str, Any],
    demo: dict[str, Any],
    zmx: dict[str, Any],
    branching: dict[str, Any],
    sign: dict[str, Any],
    stress: dict[str, Any],
    check: dict[str, Any],
    backends: dict[str, Any],
    view: dict[str, Any],
    controls: list[dict[str, Any]],
    speed: dict[str, Any],
    record: Any,
    size: dict[str, int],
    places: tuple[str, ...],
) -> None:
    """Criteria, controls, notes, the result file. Every number comes from this run or its checkpoints."""
    summary_kinds = kind_summary(kinds)
    loadable = {name: row for name, row in zmx.items() if "pos_max_mm" in row}
    rejected = sorted(name for name, row in zmx.items() if not row.get("loadable"))
    criteria: list[common.Criterion] = []

    # part 1
    wrong = [
        row["backend"]
        for row in adapters["rows"]
        if row.get("crashed")
        or row.get("promises_f64") != row.get("f64_device")
        or (row.get("f64_device") and not row.get("f64_computes"))
    ]
    criteria.append(
        common.Criterion(
            "사전 검사: adapter 약속 ≠ 실제 f64 장치인 adapter",
            len(wrong),
            0,
            "==",
            ", ".join(wrong) or f"{len(adapters['rows'])}개 전부 일치",
            "개",
        )
    )

    # part 7
    plain, shared, separate = view["plain"], view["shared"], view["separate"]
    same_bits = plain.get("f32_hash") == plain.get("f32_hash_repeat") == shared.get("f32_hash") == shared.get(
        "f32_hash_after_f64"
    ) and plain.get("f32_hash") == separate.get("f32_hash")
    criteria.append(
        common.Criterion("장치 공유: f32 결과 비트 동일 (shader-f64 켬/끔, f64 실행 후)", bool(same_bits), True, "==")
    )
    shared_f64 = shared.get("f64", {})
    criteria.append(
        common.Criterion(
            "장치 공유: 렌더 장치에서 f64 위치",
            shared_f64.get("pos_max_mm", math.inf) if shared_f64 else "실행 못 함",
            LIMIT_MM,
            "<=",
            f"광선 {shared_f64.get('n_roots', 0)}",
            "mm",
        )
    )
    criteria.append(
        common.Criterion(
            "장치 공유: f64 실행 후에도 그려짐", bool(shared.get("lit_pixels_after_f64", 0) > 0), True, "=="
        )
    )

    # part 3
    for name, row in summary_kinds.items():
        criteria.append(common.Criterion("sag z (균일 표본)", row["sag_z_uniform_max_mm"], LIMIT_MM, "<=", name, "mm"))
        criteria.append(
            common.Criterion(
                f"교점 위치 (접선 {TANGENT_COS:g} 밖, 30°·60°, 전 층)",
                row["hit_pos_max_mm"],
                LIMIT_MM,
                "<=",
                f"{name} {row['hit_worst_case']}",
                "mm",
                f"광선 {row['hit_n_rays']}개, CPU 자신과의 차 최대 {row['hit_noise_pos_max_mm']:.1e} mm",
            )
        )
        criteria.append(
            common.Criterion(
                f"한쪽만 맞힌 광선 (접선 {TANGENT_COS:g} 밖)",
                row["hit_only_one_side_clear"],
                0,
                "==",
                name,
                "개",
                f"접선 근처 포함 {row['hit_only_one_side']}개, CPU 자신 {row['noise_only_one_side']}개",
            )
        )
        criteria.append(common.Criterion("Newton sag 평가 최대", row["newton_max"], NEWTON_LIMIT, "<=", name, "회"))
    worst_synth = max(
        ((place, name, row) for place, rows in synthetic.items() for name, row in rows.items()),
        key=lambda item: item[2]["sag"]["z_max_mm"],
    )
    criteria.append(
        common.Criterion(
            "sag z (합성 면, WGSL 항 전부)",
            worst_synth[2]["sag"]["z_max_mm"],
            LIMIT_MM,
            "<=",
            f"{worst_synth[1]} @ {worst_synth[0]}",
            "mm",
        )
    )
    worst_synth = max(
        ((place, name, row) for place, rows in synthetic.items() for name, row in rows.items()),
        key=lambda item: item[2]["30deg"]["pos_max_mm"],
    )
    criteria.append(
        common.Criterion(
            f"교점 위치 (합성 면, 접선 {TANGENT_COS:g} 밖)",
            worst_synth[2]["30deg"]["pos_max_mm"],
            LIMIT_MM,
            "<=",
            f"{worst_synth[1]} @ {worst_synth[0]}",
            "mm",
        )
    )

    # part 4
    criteria += scene_group_criteria("기준 장면", scenes)
    criteria += scene_group_criteria("demo_scene", demo)
    criteria += scene_group_criteria("렌즈 사본", loadable)
    sequential = {
        f"{name} {variant}": row[key]
        for name, row in loadable.items()
        for variant, key in (("그대로", "sequential"), ("일반 자세", "sequential_moved"))
    }
    worst_pos = max(sequential, key=lambda label: sequential[label]["pos_max_mm"])
    worst_opl = max(sequential, key=lambda label: sequential[label]["opl_max_mm"])
    n_compared = sum(row["n_compared"] for row in sequential.values())
    empty = [label for label, row in sequential.items() if row["n_compared"] == 0]
    criteria.append(
        common.Criterion(
            "렌즈 사본, 순차 trace 대비: 위치",
            sequential[worst_pos]["pos_max_mm"],
            LIMIT_MM,
            "<=",
            worst_pos,
            "mm",
            f"광선 {n_compared}개",
        )
    )
    criteria.append(
        common.Criterion(
            "렌즈 사본, 순차 trace 대비: OPL", sequential[worst_opl]["opl_max_mm"], LIMIT_MM, "<=", worst_opl, "mm"
        )
    )
    criteria.append(
        common.Criterion("렌즈 사본, 순차 경로 광선이 없는 경우", len(empty), 0, "==", "; ".join(empty), "개")
    )
    criteria += scene_group_criteria("분기", branching)
    silent = [
        f"{label}: {name}" for label, row in branching.items() for name, count in row["fired"].items() if count == 0
    ]
    criteria.append(common.Criterion("분기: 시험한 규칙이 실제로 발동", len(silent), 0, "==", "; ".join(silent), "개"))
    criteria.append(
        common.Criterion("부호 시험: f = 100 mm 초점 +100 mm", sign["focus_max_mm"], LIMIT_MM, "<=", "양방향", "mm")
    )
    criteria.append(
        common.Criterion("부호 시험: OPL = √(f²+h²) − f − h²/2f", sign["opl_max_mm"], LIMIT_MM, "<=", "양방향", "mm")
    )

    # part 6
    criteria.append(
        common.Criterion(
            "자기 검사 통과 (1,000광선)", bool(check["chosen"]["ok"]), True, "==", f"seed {SELF_CHECK_SEED}"
        )
    )
    criteria.append(
        common.Criterion("자기 검사 오경보", len(check["false_alarms"]), 0, "==", f"시드 {check['seeds']}개", "개")
    )
    missed = [row["label"] for row in check["mutants"] if not row["caught"]]
    broken = [row["label"] for row in check["mutants"] if row["compile_error"]]
    criteria.append(
        common.Criterion(
            "자기 검사가 놓친 심은 결함",
            len(missed),
            0,
            "==",
            "; ".join(missed) or f"{len(check['mutants'])}개 전부 검출",
            "개",
        )
    )
    criteria.append(common.Criterion("컴파일 안 되는 대조군", len(broken), 0, "==", "; ".join(broken), "개"))
    criteria.append(common.Criterion("장치 선택: D3D12 → CPU f64", backends["d3d12"]["backend"], "cpu", "=="))
    criteria.append(
        common.Criterion("장치 선택: 결함 심은 셰이더 → CPU f64", backends["vulkan_defect"]["backend"], "cpu", "==")
    )
    criteria.append(
        common.Criterion("장치 선택: 이 PC Vulkan → GPU f64", backends["vulkan"]["backend"], "gpu-f64", "==")
    )

    # part 8
    criteria += speed_criteria(speed)
    verdict, recovery = verdict_of(criteria)

    # negative controls measured with the run's own numbers
    controls = list(controls)
    software = speed["software_control"]
    controls.append(
        {
            "name": "소프트웨어 adapter f32 / CPU f64 4스레드",
            "expected": f"< {SPEED_MIN:g}배 (속도 기준이 실패할 수 있음)",
            "observed": f"{software['ratio']:.2f}배, 광선 {software['n']}",
            "ok": bool(software["ratio"] < SPEED_MIN),
        }
    )
    d3d12_row = next(
        (row for row in adapters["rows"] if row.get("backend") == "D3D12" and row.get("type") != "CPU"), {}
    )
    controls.append(
        {
            "name": "shader-f64 없는 장치의 f64 셰이더",
            "expected": "거부",
            "observed": str(d3d12_row.get("plain_error", "오류 없음"))[:200],
            "ok": bool(d3d12_row.get("plain_refuses_f64")),
        }
    )
    vulkan_row = next((row for row in adapters["rows"] if row.get("promises_f64")), {})
    controls.append(
        {
            "name": "같은 Vulkan adapter, 기능 없이 만든 장치의 f64 셰이더",
            "expected": "거부",
            "observed": str(vulkan_row.get("plain_error", "오류 없음"))[:200],
            "ok": bool(vulkan_row.get("plain_refuses_f64")),
        }
    )
    late = adapters["orders"].get("too_late", {})
    controls.append(
        {
            "name": "장치가 생긴 뒤 preconfigure_default_device",
            "expected": "RuntimeError",
            "observed": str(late.get("error", "오류 없음"))[:200],
            "ok": bool(late.get("raised")),
        }
    )
    cross = view.get("cross_device", {})
    controls.append(
        {
            "name": "다른 장치의 선분 버퍼로 추적기 생성",
            "expected": "거부",
            "observed": str(cross.get("error", cross.get("stderr", "오류 없음")))[:200],
            "ok": bool(cross.get("refused") or cross.get("crashed")),
        }
    )
    caught = [row for row in check["mutants"] if row["caught"] and not row["compile_error"]]
    controls.append(
        {
            "name": "자기 검사 1,000광선 대 심은 결함",
            "expected": f"{len(check['mutants'])}개 전부 검출",
            "observed": f"{len(caught)}개 검출",
            "ok": len(caught) == len(check["mutants"]),
        }
    )

    groups = [*scenes.values(), *demo.values(), *loadable.values(), *branching.values()]
    tangent_over = sum(row["tangent_n_over"] for row in summary_kinds.values())
    tangent_noise_over = sum(row["tangent_noise_n_over"] for row in summary_kinds.values())
    demo_case = speed["demo_scene"]
    summary_head = (
        f"f64 위치 최대 {max(row['pos_max_mm'] for row in groups):.2e} mm, "
        f"OPL 최대 {max(row['opl_max_mm'] for row in groups):.2e} mm(≤ 1e-9)"
    )
    summary_tail = (
        f"장치 공유 {'가능' if same_bits else '미결'}, 단 required_features는 거부되어 preferred_features; "
        f"접선 근처 {tangent_over}개는 1e-9 초과(게이트 밖), CPU 자기 자신도 {tangent_noise_over}개 초과"
    )
    summary = f"{summary_head}; {speed_summary(speed_criteria(speed))}; {summary_tail}"

    decision = {
        "shared_device": "공유" if same_bits and shared_f64.get("pos_max_mm", math.inf) <= LIMIT_MM else "미결",
        "request": "wgpu.preconfigure_default_device(caller, adapter=adapter, preferred_features={'shader-f64'}, "
        "required_limits=...)",
        "required_features_refused_by_wgpu": bool(adapters["orders"].get("required", {}).get("wgpu_raised")),
        "adapter_passed_explicitly": True,
    }
    notes = build_notes(
        arith, adapters, summary_kinds, scenes, demo, zmx, branching, rejected, stress, check, backends, view, speed
    )
    detail = {
        "arith": arith,
        "adapters": adapters,
        "kinds": kinds,
        "synthetic": synthetic,
        "scenes": scenes,
        "demo": demo,
        "zmx": zmx,
        "branching": branching,
        "sign": sign,
        "stress": stress,
        "self_check": check,
        "backends": backends,
        "view": view,
        "speed": speed,
    }
    common.write_detail(EXP, detail)
    common.write_result(
        EXP,
        verdict,
        summary,
        criteria,
        recovery=recovery,
        proposals={
            "ac29.self_check_rays": SELF_CHECK_RAYS,
            "ac29.self_check_seed": SELF_CHECK_SEED,
            "ac29.self_check_max_pos_mm": LIMIT_MM,
            "ac29.self_check_max_opl_mm": LIMIT_MM,
            "ac29.self_check_max_power_rel": SELF_CHECK_POWER_REL,
        },
        negative_controls=controls,
        checked_range={
            "kinds": [c[0] for c in KIND_CASES],
            "placements": list(places),
            "sag_points": {"uniform": size["sag_uniform"], "rim": size["sag_stress"], "vertex": size["sag_stress"]},
            "aimed_rays_deg": [30, 60],
            "aimed_distance_mm": [1, 1000],
            "scene_rays": size["scene_rays"],
            "demo_rays": size["demo_chunk"] * size["demo_chunks"],
            "zmx_loaded": sorted(loadable),
            "zmx_rejected": rejected,
            "branching": list(branching),
            "depth_limit": fg.MAX_DEPTH,
            "not_checked": [
                "NVIDIA·AMD (이 PC에 없음, 검증 스크립트로 확인할 항목)",
                "장치 소실(TDR): 일부러 일으키지 않았다. 사용자 화면까지 깜빡인다",
                "실제 창: 장치 공유는 오프스크린으로만 쟀다. 프레임 기준은 E4가 판정한다",
                "double-root 현과 부품 내 두께 0 면 순서: FastRays에 없음(fast_gpu 문서)",
            ],
        },
        timing=record.timing(samples_ms=demo_case["gpu_f64_ms"][1:], cases=speed),
        params={
            "sizes": size,
            "limit_mm": LIMIT_MM,
            "speed_min": SPEED_MIN,
            "summary_head": summary_head,
            "summary_tail": summary_tail,
            "decision": decision,
            "kinds": summary_kinds,
            "demo": {
                label: {key: value for key, value in row.items() if key != "counters"} for label, row in demo.items()
            },
            "worst_scene": max(scenes, key=lambda label: scenes[label]["pos_max_mm"]),
            "arith_f64": {
                key: arith["vulkan_f64"][key]
                for key in ("add", "sub", "mul", "div", "sqrt", "reassociation", "two_sum", "contraction", "denormal")
            },
            "self_check": {
                key: check[key]
                for key in ("seeds", "worst_pos_mm", "worst_opl_mm", "chosen_min_apex_r_mm", "chosen_n_rod_events")
            },
            "speed": {
                label: {
                    key: case[key]
                    for key in (
                        "n_roots",
                        "gpu_f64_median_ms",
                        "gpu_f64_build_ms",
                        "f64_over_f32",
                        "ratio_warm",
                        "ratio_new_job",
                        "ratio_warm_median",
                        "ratio_one",
                        "ratio_process",
                    )
                    if key in case
                }
                for label, case in speed.items()
                if label not in ("sweep", "software_control")
            },
            "sweep": speed["sweep"],
        },
        notes_ko=notes,
    )
    print(summary)
    for criterion in criteria:
        mark = "OK " if criterion.passed else "NG "
        print(mark, criterion.name, "|", criterion.case, "|", criterion.value, criterion.op, criterion.limit)
    for control in controls:
        print("CTRL", control["ok"], control["name"], "|", control["observed"])


def speed_note(speed: dict[str, Any]) -> str:
    """The note on the clocks. Its first word tells the official run which note to replace."""
    rows = {label: case for label, case in speed.items() if label not in ("sweep", "software_control")}
    lines = []
    for label, case in rows.items():
        line = (
            f"{label} 광선 {case['n_roots']}: GPU f64 {case['gpu_f64_median_ms']:.0f} ms, "
            f"CPU 4스레드 {min(case['cpu_budget_ms']):.0f} ms, 1스레드 {min(case['cpu_one_ms']):.0f} ms, "
            f"f64/f32 {case['f64_over_f32']:.1f}배, 새 프로세스 첫 작업 비 {case['ratio_process']:.1f}배(게이트 밖)"
        )
        if "ratio_sequential" in case:
            line += f", 순차 trace 대비 {case['ratio_sequential']:.1f}배"
        lines.append(line)
    kind = "공식" if common.official() else "잠정, 공식은 drain"
    return (
        f"속도({kind}): {'; '.join(lines)}. 크기별(demo, 1스레드 대비): "
        + ", ".join(f"{row['n_roots']}광선 {row['ratio_one']:.1f}배" for row in speed["sweep"])
        + ". 비교 대상은 numpy 추적기 cpu_trace(같은 알고리즘, 사건 전부 기록)와 단일 렌즈의 순차 trace다. "
        "PreciseRays(p0-nonseq)는 포함하지 않았다. "
        "새 프로세스 첫 작업에는 어댑터, 장치, 캐시에 없는 셰이더 컴파일이 들어간다. "
        "앱에서는 뷰와 자기 검사가 먼저 치르는 비용이라 게이트는 그 뒤의 첫 작업(새 버퍼, 새 파이프라인)으로 잡았고, "
        "이것도 이 lane의 판단이다."
    )


def build_notes(
    arith: dict[str, Any],
    adapters: dict[str, Any],
    kinds: dict[str, Any],
    scenes: dict[str, Any],
    demo: dict[str, dict[str, Any]],
    zmx: dict[str, Any],
    branching: dict[str, Any],
    rejected: list[str],
    stress: dict[str, Any],
    check: dict[str, Any],
    backends: dict[str, Any],
    view: dict[str, Any],
    speed: dict[str, Any],
) -> list[str]:
    """The Korean notes; every number comes from this run's results."""
    notes: list[str] = []
    f64, f32, d3d12, soft = (arith[key] for key in ("vulkan_f64", "vulkan_f32", "d3d12_f32", "software_f32"))

    def arith_line(report: dict[str, Any]) -> str:
        two_sum, contraction = report["two_sum"], report["contraction"]
        return (
            f"(a−b)−c: {report['reassociation']['behaviour']}"
            f"(재결합 식과 일치 {report['reassociation']['equal_moved_fraction']:.3f}), "
            f"TwoSum 오차항이 0인 비율 {two_sum['error_zero_fraction']:.3f}"
            f"(참값이 0이 아닌 비율 {two_sum['true_error_nonzero_fraction']:.3f}), "
            f"a·b−c가 FMA 값인 비율 {contraction['equal_exact_error_fraction']:.3f}, "
            f"비정규수 유지 {report['denormal']['mul_kept_fraction']:.3f}"
        )

    notes.append(
        f"산술(입력 {f64['n']}개, numpy 엄격 IEEE와 비트 비교). "
        f"Vulkan f64: 덧셈 {f64['add']['exact_fraction']:.6f}, 뺄셈 {f64['sub']['exact_fraction']:.6f}, "
        f"곱셈 {f64['mul']['exact_fraction']:.6f}, 나눗셈 {f64['div']['exact_fraction']:.6f} 일치, "
        f"sqrt 최대 {f64['sqrt']['ulp_max']:.0f} ulp, normalize 최대 {f64['normalize']['ulp_max']:.0f} ulp. "
        f"{arith_line(f64)}. Vulkan f32: 나눗셈 최대 {f32['div']['ulp_max']:.0f} ulp, {arith_line(f32)}. "
        f"D3D12 f32: {arith_line(d3d12)}. 소프트웨어 f32: {arith_line(soft)}."
    )
    notes.append(
        "p0-wgsl의 발견을 f64에서 다시 쟀다: 드라이버가 뺄셈을 재결합하고 곱셈-뺄셈을 FMA로 합친다. "
        "TwoSum, Dekker 같은 오차 없는 변환은 살아남지 못하므로 쓰지 않는다. "
        "재결합과 FMA는 CPU와 비트 차이를 만들지만 연산 하나당 ulp 수준이라 1e-9 mm 판정에는 드러나지 않는다."
    )

    orders = adapters["orders"]
    required, preferred = orders.get("required", {}), orders.get("preferred_on_d3d12", {})
    rows = adapters["rows"]
    with_f64 = [f"{r['backend']}({r['type']})" for r in rows if r.get("promises_f64")]
    without = [f"{r['backend']}({r['type']})" for r in rows if not r.get("promises_f64")]
    cold = adapters["enumerate"]
    notes.append(
        f"adapter 사전 검사: shader-f64 있음 {with_f64}, 없음 {without}. "
        "adapter.features의 약속과 실제 장치가 모두 일치했다. 새 프로세스에서 "
        f"request_adapter {min(c['request_adapter_ms'] for c in cold):.0f}~"
        f"{max(c['request_adapter_ms'] for c in cold):.0f} ms, "
        f"features 확인 {max(c['features_ms'] for c in cold):.3f} ms, "
        f"enumerate {min(c['enumerate_ms'] for c in cold):.0f}~{max(c['enumerate_ms'] for c in cold):.0f} ms."
    )
    notes.append(
        "계획 174의 표기는 그대로 쓸 수 없다: wgpu.preconfigure_default_device(required_features={'shader-f64'})는 "
        f"ValueError다(발생 {required.get('wgpu_raised')}, "
        f"pygfx enable_wgpu_features도 {required.get('pygfx_raised')}). "
        f"shader-f64는 wgpu.FeatureName에 없는 네이티브 기능이고(enum 포함 {required.get('in_feature_enum')}) "
        "이 인자는 enum만 받는다. 기본 장치에는 preferred_features={'shader-f64'}와 adapter=를 함께 넘긴다. "
        f"preferred는 없는 기능을 조용히 버리므로(D3D12: 렌더러 생성 예외 {preferred.get('renderer_raised')}, "
        f"장치 f64 {preferred.get('device_has_f64')}, f64 셰이더 수락 {preferred.get('f64_shader_accepted')}) "
        "사전 검사 결과나 device.features로 분기해야 한다. "
        "adapter.request_device_sync(required_features=[...])는 동작한다."
    )

    plain, shared, separate = view["plain"], view["shared"], view["separate"]
    shared_bulk, separate_bulk = view["shared_bulk"], view["separate_bulk"]
    defaults = orders.get("defaults", {})

    def bulk_line(row: dict[str, Any]) -> str:
        if row.get("crashed"):
            return f"비정상 종료(코드 {row.get('exit_code')})"
        parts = []
        for chunk, entry in row["bulk"].items():
            parts.append(
                f"{int(chunk)}광선: 프레임 중앙 {entry['frame_median_ms']:.1f}, p95 {entry['frame_p95_ms']:.1f}, "
                f"최대 {entry['frame_max_ms']:.1f} ms, 대량 작업 1회 {entry['bulk_median_ms'] or 0.0:.0f} ms"
            )
        return "; ".join(parts)

    notes.append(
        "장치 공유(오프스크린, 잠정): f32 추적 + 렌더 프레임 중앙값 "
        f"기능 끔 {plain.get('frame_median_ms', 0.0):.2f} ms, 켬 {shared.get('frame_median_ms', 0.0):.2f} ms, "
        f"f32 결과 해시 {plain.get('f32_hash')} / {shared.get('f32_hash')} / "
        f"f64 실행 후 {shared.get('f32_hash_after_f64')}. "
        f"대량 f64를 다른 스레드에서 돌리는 동안, 같은 장치: {bulk_line(shared_bulk)}. "
        f"별도 장치: {bulk_line(separate_bulk)}. 별도 장치 생성 {separate.get('f64_device_ms', 0.0):.0f} ms. "
        "별도 장치는 렌더 장치의 버퍼를 쓸 수 없다(대조군). "
        f"아무 설정 없는 기본 장치: {defaults.get('adapter')}, f64 {defaults.get('device_has_f64')}, "
        f"바인딩 한도 {defaults.get('binding_limit_mib', 0):.0f} MiB(adapter 최대 "
        f"{defaults.get('adapter_binding_limit_mib', 0):.0f} MiB)."
    )

    worst = max(scenes, key=lambda label: scenes[label]["pos_max_mm"])
    notes.append(
        f"기준 장면 최악 {worst}: 위치 {scenes[worst]['pos_max_mm']:.2e} mm"
        f"(CPU 자신과의 차 {scenes[worst]['noise_pos_max_mm']:.2e}). demo_scene: "
        + "; ".join(
            f"{label} 광선 {row['n_roots']}개 위치 {row['pos_max_mm']:.2e}, OPL {row['opl_max_mm']:.2e} mm, "
            f"최악 면 {row.get('worst_surface')}, CPU 자신 {row['noise_pos_max_mm']:.2e}"
            for label, row in demo.items()
        )
        + f". 로드 안 되어 빠진 사본: {rejected}."
    )
    seq_rows = [row[key] for row in zmx.values() if "sequential" in row for key in ("sequential", "sequential_moved")]
    notes.append(
        "렌즈 사본은 shader와 함께 쓰인 cpu_trace뿐 아니라 프로젝트의 순차 trace와도 직접 비교했다"
        "(같은 코드를 나누지 않는 기준): "
        f"광선 {sum(row['n_compared'] for row in seq_rows)}개, "
        f"위치 최대 {max(row['pos_max_mm'] for row in seq_rows):.2e} mm, "
        f"OPL 최대 {max(row['opl_max_mm'] for row in seq_rows):.2e} mm, "
        f"방향 최대 {max(row['dir_max'] for row in seq_rows):.2e}."
    )
    escape = max(demo.values(), key=lambda row: row["escape_pos_max_mm"])
    notes.append(
        "장면을 떠나는 광선의 끝점(그리기용 1000 mm 뒤, 물리 사건 아님, 게이트 밖)은 "
        f"최대 {escape['escape_pos_max_mm']:.2e} mm, 1e-9 초과 {escape['n_escape_over']}개, "
        f"방향 최대 {escape['dir_max']:.2e}. CPU 자신과의 차는 끝점 {escape['noise_escape_pos_max_mm']:.2e} mm, "
        f"방향 {escape['noise_dir_max']:.2e}. 물리 면이 그만큼 멀면 같은 초과가 게이트에 나타난다."
    )

    tangent = {name: row for name, row in kinds.items() if row["tangent_n"]}
    lines = [
        f"{name} {row['tangent_n']}개 중 초과 {row['tangent_n_over']}개, 최대 {row['tangent_pos_max_mm']:.2e} mm"
        f"(CPU 자신 초과 {row['tangent_noise_n_over']}개, 최대 {row['tangent_noise_pos_max_mm']:.2e} mm)"
        for name, row in tangent.items()
    ]
    notes.append(
        f"접선 근처(|cos i| < {TANGENT_COS:g}, 게이트 밖으로 뺐다): 근은 (반올림)/cos i만큼 움직이고 "
        f"Newton의 반올림 하한도 같은 크기다. {'; '.join(lines) or '해당 광선 없음'}. "
        "같은 CPU 코드도 강체 이동한 벤치에서 같은 크기로 어긋나므로 "
        "어떤 f64 구현도 이 근을 1e-9 mm로 재현하지 못한다. "
        "다만 게이트에서 뺀 것은 이 lane의 판단이므로 lead가 확인해야 한다."
    )

    def band_line(rows_: list[dict[str, Any]], unit: str) -> str:
        return ", ".join(
            f"{row['from']:.0e}~{row['to']:.0e}{unit}: GPU {row['gpu_max']:.1e}, CPU {row['noise_max']:.1e}"
            for row in rows_
        )

    notes.append(
        "조건수 스트레스(+500 mm 기울임, 게이트 밖, GPU 대 CPU와 CPU 자신 대 CPU). "
        f"원뿔 꼭짓점 거리별 300 mm 뒤 위치: {band_line(stress['apex']['bands_by_r_mm'], ' mm')}. "
        f"막대 렌즈 림 거리별 위치: {band_line(stress['rim']['bands_by_rim_distance_mm'], ' mm')}. "
        f"임계각 차이별 방향: {band_line(stress['critical']['bands_by_delta_rad'], ' rad')}."
    )

    power = max(row["power_rel_max"] for row in [*scenes.values(), *demo.values(), *branching.values()])
    notes.append(
        f"세기는 f64 경로에서도 f32다(types.wgsl). 상대 오차 최대 {power:.2e}. "
        "조도 합산에는 충분하지만 f64 정밀도는 아니다. f64가 필요하면 광선 구조체에 넣어야 한다."
    )

    chosen = check["chosen"]
    cold_check = [row for row in backends["cold_self_check"] if "total_ms" in row]
    caught = sum(row["caught"] for row in check["mutants"])
    cost = "측정 실패"
    if cold_check:
        cost = f"{min(r['total_ms'] for r in cold_check):.0f}~{max(r['total_ms'] for r in cold_check):.0f} ms"
    notes.append(
        f"자기 검사(광선 {SELF_CHECK_RAYS}, 일반 자세 demo_scene, seed {SELF_CHECK_SEED}): "
        f"위치 {chosen.get('pos_max_mm', 0.0):.2e}, OPL {chosen.get('opl_max_mm', 0.0):.2e} mm. "
        f"시드 {check['seeds']}개 최악 위치 {check['worst_pos_mm']:.2e}, OPL {check['worst_opl_mm']:.2e} mm, "
        f"오경보 {len(check['false_alarms'])}회. 고른 광선의 꼭짓점 최소 거리 {check['chosen_min_apex_r_mm']:.3f} mm, "
        f"막대 렌즈 사건 {check['chosen_n_rod_events']}개. 심은 결함 {caught}/{len(check['mutants'])} 검출. "
        f"새 프로세스 비용(캐시에 없는 셰이더 포함) {cost}."
    )

    notes.append(speed_note(speed))
    return notes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--child", help="internal: one measurement in a fresh process")
    arguments = parser.parse_args()
    if arguments.child:
        child_main(arguments.child)
    else:
        main()
