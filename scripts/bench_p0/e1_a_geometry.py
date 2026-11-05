"""E1a: bridge geometry against the original lens files (plan row at line 397; lane sheet row p0-bridge).

Re-run from a clean checkout, no other input: ``uv run python scripts/bench_p0/e1_a_geometry.py`` (checkpointed per case
and commit). ``OPTRAY_BENCH_QUICK=1`` is a smoke test: two files, one pose, one grid.

Gating (the plan's row): ``mirror_fold``, ``MPD124-M01``, ``PS810-A``, ``plate_coordbrk20``, ``45-089``, ``AL100200G``
rebuilt through the bridge with ``extent_apertures=False``, laser 0.6328 µm, w0 = 1 mm (MPD124 2 mm, AL100200G 5 mm),
waist at s = −20 mm. Original and bridge are compared at the **same s**, in front of and behind every surface, at the
surface and at the end plane: frame ≤ 1e-11 mm, chief OPL ≤ 1e-9 mm, complex ``u`` rel L2 ≤ 1e-6. Each file runs in four
rigid poses (the part and the source moved together, plan line 313), on 256² (cap 512²) and on the default 512² (cap
2048²), through the analysis segment and through ``input_field``. The row names no pose or grid; these are this
script's choice.

Not gating, same limits: rule 3 copies a forward span, which makes the row above nearly a copy test, so the recomposed
placements are measured too. ``split``: every real surface its own element (``after`` and |ΔV| recomposed; labels
differ, so compared at the same physical plane). ``entry``: the part moved against the source, against the same SCBD in
the file. ``reverse``: the file walked backwards against the flipped prescription (rules 3, 4). ``builtin``:
``mirror_fold`` from ``Mirror`` and ``Detector``.

Also measured: F35 and F36 again (rule 6), the ``[ac50].max_rel_l2_bridge`` candidates (``input_field`` against the
analysis segment, plan line 310), the negative controls, and every arm of every scene of ``tests/data/bench_scenes.py``
against that scene test's own ray kernel, with one scan point per scene run through ``run_arm``. A failure of a
recomposed placement or a scene is a note, not this row's verdict.

AC-50b compares the two routes on one grid pitch (``ac50_case``). ``--ac50-only`` reruns that section alone and rewrites
it into the existing ``results/E1a.json``; the rest keeps the numbers of ``params.gating_from_commit``.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import replace
from typing import Any

import common
import numpy as np
from proto.bridge import (
    BenchOptions,
    BenchSource,
    BridgeRejected,
    Detector,
    IdealLens,
    Mirror,
    Pass,
    PathSystem,
    ZmxSpan,
    build_path_system,
    chief_opl_mm,
    chief_ray,
    default_glass,
    frame_at,
    gouy_phase,
    laser_input,
    pipeline,
    rigid,
    run_arm,
    whole_file,
)
from proto.scene_path import arm_path, resolved
from scipy.ndimage import map_coordinates

import optray.wave.pipeline as pl
from optray.contracts.optics_types import RayBundle
from optray.contracts.source_imaging_types import LaserSource, PointSource
from optray.contracts.wave_types import Field, GridSpec, pilot_from_waist
from optray.contracts.zmx_types import Aperture, Decenter, LensSystem, build_system, make_surface
from optray.geometry.frames import decenter_transform, surface_frames
from optray.gui.adapters.side_view_real import build_side_view
from optray.sources.gsm_pipeline import _gauss_mode
from optray.trace.tracer import trace
from optray.wave.pilot import is_in
from optray.zmx.load import load_zmx
from tests.data.bench_scenes import all_cases
from tests.unit.infra.test_bench_scenes import chief_leaf

WL = 0.6328
WAIST_S = -20.0
LIMIT_FRAME_MM, LIMIT_OPL_MM, LIMIT_U = 1e-11, 1e-9, 1e-6  # plan line 397
LIMIT_CHIEF_GAP_MM = 1e-9  # plan §3.2-7
FILES = (
    ("mirror_fold", 1.0),
    ("MPD124-M01", 2.0),
    ("PS810-A", 1.0),
    ("plate_coordbrk20", 1.0),
    ("45-089", 1.0),
    ("AL100200G", 5.0),
)
POSES = {
    "identity": rigid(),
    "general": rigid(33.0, 47.0, -112.0, (500.0, -400.0, 300.0)),
    "ry90": rigid(0.0, 90.0, 0.0),
    "rx180": rigid(180.0, 0.0, 0.0, (120.0, 0.0, 0.0)),
}
GRIDS = {"256": GridSpec(n=256, preview_n=256, n_max=512), "512": GridSpec()}
OFF = BenchOptions(extent_apertures=False)
RULE7_DECISION = "계획 문구와 다르며 lead가 받아들였다(G0 보고에 포함)."
ENTRY = Decenter(0.3, -0.2, 1.0, -0.5, 17.0, 0)
AC50_LA1131 = (
    (1.0, -10.0),
    (1.0, -100.0),
    (2.0, 0.0),
    (1.0, -20.0),
    (5.0, -20.0),
)  # the review's three, then E1a's and wide


def load(name: str) -> LensSystem:
    return load_zmx(common.zmx_path(f"{name}.zmx"), glass=default_glass()).system


def laser(w0: float, waist: float = WAIST_S) -> LaserSource:
    return LaserSource(WL, (w0, w0), waist, (1.0, 1.0))


def waist_frame(pose: np.ndarray, waist: float = WAIST_S) -> np.ndarray:
    return pose @ rigid(t=(0.0, 0.0, waist))


def build(pipe: pl.WavePipeline) -> tuple[pl._Build, pl.PipelineCache, float]:
    start = time.perf_counter()
    b = pl._Build(pipe, None, False)
    cache = b.run()
    return b, cache, time.perf_counter() - start


def direct_pipeline(system: LensSystem, source: LaserSource, grid: GridSpec, with_input: bool) -> pl.WavePipeline:
    """The original's pipeline: the analysis segment, or the TEM00 + Gouy input built here, not by the bridge."""
    glass = default_glass()
    if not with_input:
        return pl.WavePipeline(system, glass, source, grid)
    plane = pl.WavePipeline(system, glass, source, grid).input_plane()
    pilot = pilot_from_waist(source.w0_mm, (source.waist_s_mm,) * 2, plane.s_mm, plane.n, source.wl_um, plane.frame)
    mode = _gauss_mode(plane, pilot)
    psi = gouy_phase(source, plane.s_mm, plane.n)
    if psi != 0.0:
        mode = replace(mode, u=(mode.u.astype(np.complex128) * np.exp(1j * psi)).astype(np.complex64))
    return pl.WavePipeline(system, glass, source, grid, input_field=(mode, pilot))


def bridge_pipeline(path: PathSystem, grid: GridSpec, with_input: bool) -> pl.WavePipeline:
    if not with_input:
        return pipeline(path, grid)
    return pipeline(path, grid, input_field=laser_input(path, pipeline(path, grid).input_plane()))


def planes_of(b: pl._Build) -> list[float]:
    """In front of and behind every surface label, the label itself, mid gaps, the source plane and the end plane."""
    labels = sorted({float(x) for x in b.labels[1:]})
    stops = [float(b.labels[0]), *labels]
    out = set(stops)
    for a, c in zip(stops[:-1], stops[1:], strict=True):
        d = min(0.1 * (c - a), 1.0)
        out |= {a + d, c - d, 0.5 * (a + c)}
    return sorted(out)


def stations(b: pl._Build) -> list[int]:
    """Surfaces where the chief path and the labels are tied in the pipeline: operators' surfaces and the last one."""
    out: list[int] = []
    for op in b.ops:
        out += list(range(op.first, op.end + 1))
    return sorted({*out, b.last})


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.complex128), b.astype(np.complex128)
    norm = float(np.linalg.norm(a))
    return float(np.linalg.norm(a - b)) / norm if norm > 0.0 else float(np.linalg.norm(b))


def same_grid(a: Field, b: Field) -> bool:
    return a.u.shape == b.u.shape and math.isclose(a.dx, b.dx, rel_tol=1e-9) and math.isclose(a.dy, b.dy, rel_tol=1e-9)


def reference_phase_error(a: Field, b: Field) -> float:
    """Phase by which the two reference surfaces differ at the window corner, rad (full field = u·exp(iφ_ref))."""
    corner2 = (0.5 * a.u.shape[1] * a.dx) ** 2 + (0.5 * a.u.shape[0] * a.dy) ** 2
    if a.representation != b.representation:
        return math.inf
    if a.representation == "sphere_quad":
        delta = np.linalg.inv(np.asarray(a.ref_Q)).real - np.linalg.inv(np.asarray(b.ref_Q)).real
        return 0.5 * a.k0_per_mm * corner2 * float(np.max(np.abs(delta)))
    if a.representation == "sphere_exact":
        ca, cb = (np.array([0.0 if math.isinf(r) else 1.0 / r for r in f.ref_R]) for f in (a, b))
        return 0.5 * a.k0_per_mm * a.n * corner2 * float(np.max(np.abs(ca - cb)))
    return 0.0


def compare_plane(a: Field, b: Field, pose: np.ndarray, t_path: np.ndarray) -> dict[str, Any]:
    ma, mb = np.asarray(a.frame.matrix, dtype=np.float64), np.asarray(b.frame.matrix, dtype=np.float64)
    bench = np.abs(pose @ ma - t_path @ mb)
    row: dict[str, Any] = {
        "frame_path_mm": float(np.abs(ma - mb).max()),
        "frame_bench_origin_mm": float(bench[:3, 3].max()),
        "frame_bench_axes": float(bench[:3, :3].max()),
        "grid_same": same_grid(a, b),
        "rep_same": a.representation == b.representation,
        "ref_phase_rad": reference_phase_error(a, b),
    }
    if row["grid_same"]:
        row["u_rel_l2"] = rel_l2(a.u, b.u)
        row["i_rel_l2"] = rel_l2(np.abs(a.u.astype(np.complex128)) ** 2, np.abs(b.u.astype(np.complex128)) ** 2)
    return row


def aggregate(rows: list[dict[str, Any]], planes: list[float]) -> dict[str, Any]:
    with_u = [(r["u_rel_l2"], s) for r, s in zip(rows, planes, strict=True) if "u_rel_l2" in r]
    worst_u, worst_s = max(with_u, key=lambda x: x[0], default=(math.nan, None))
    return {
        "planes": len(rows),
        "u_rel_l2": worst_u,
        "u_at_s": worst_s,
        "i_rel_l2": max((r["i_rel_l2"] for r in rows if "i_rel_l2" in r), default=math.nan),
        "frame_path_mm": max(r["frame_path_mm"] for r in rows),
        "frame_bench_origin_mm": max(r["frame_bench_origin_mm"] for r in rows),
        "frame_bench_axes": max(r["frame_bench_axes"] for r in rows),
        "ref_phase_rad": max(r["ref_phase_rad"] for r in rows),
        "grid_mismatch": sum(not r["grid_same"] for r in rows),
        "rep_mismatch": sum(not r["rep_same"] for r in rows),
    }


def warning_codes(cache: pl.PipelineCache) -> set[str]:
    return {code for code, _ in cache.warnings}


# ---- the gating comparison -----------------------------------------------------------------------------------------


def measure_copy(
    original: LensSystem, path: PathSystem, source: LaserSource, pose: np.ndarray, grid: GridSpec, with_input: bool
) -> dict[str, Any]:
    """Original against bridge at the same s (surface numbers are the same: every file here keeps its own stop)."""
    bo, co, t_o = build(direct_pipeline(original, source, grid, with_input))
    bb, cb, t_b = build(bridge_pipeline(path, grid, with_input))
    planes = planes_of(bo)
    rows = [compare_plane(co.at(s), cb.at(s), pose, path.T_path) for s in planes]
    out = aggregate(rows, planes)
    frames_o, frames_b = surface_frames(original), surface_frames(path.system)
    out["frame_surface_mm"] = max(
        float(np.abs(np.asarray(frames_o[k].matrix)[:3, :] - np.asarray(frames_b[k].matrix)[:3, :]).max())
        for k in range(1, len(frames_o))
    )
    out["chief_pos_mm"] = float(np.nanmax(np.abs(bb.chief.pos[1:] - bo.chief.pos[1:])))
    out["chief_dir"] = float(np.nanmax(np.abs(bb.chief.dir[1:] - bo.chief.dir[1:])))
    out["chief_opl_mm"] = float(np.nanmax(np.abs(bb.chief.opl[1:] - bo.chief.opl[1:])))
    out["label_mm"] = max(abs(float(a) - float(b)) for a, b in zip(bo.labels, bb.labels, strict=True))
    ours = chief_ray(path)
    out["chief_is_pipelines"] = bool(
        np.array_equal(ours.pos, bb.chief.pos, equal_nan=True)
        and np.array_equal(ours.opl, bb.chief.opl, equal_nan=True)
    )
    out["warn_added"] = sorted(warning_codes(cb) - warning_codes(co))
    out["warn_missing"] = sorted(warning_codes(co) - warning_codes(cb))
    out["build_s"] = [t_o, t_b]
    return out


def copy_cases() -> list[dict[str, Any]]:
    files = FILES[:1] + FILES[2:3] if common.quick() else FILES
    poses = ["general"] if common.quick() else list(POSES)
    grids = ["256"] if common.quick() else list(GRIDS)
    return [
        {"file": name, "w0": w0, "pose": p, "grid": g, "input": mode}
        for name, w0 in files
        for p in poses
        for g in grids
        for mode in (False, True)
    ]


def run_copy(case: dict[str, Any]) -> dict[str, Any]:
    original = load(case["file"])
    source = laser(case["w0"])
    pose = POSES[case["pose"]]
    path = build_path_system([whole_file(original, pose)], BenchSource(source, waist_frame(pose)), OFF)
    if isinstance(path, BridgeRejected):
        return {"rejected": path.code, "reason": path.reason}
    out = measure_copy(original, path, source, pose, GRIDS[case["grid"]], case["input"])
    if case["input"]:
        arm = run_arm(path, GRIDS[case["grid"]])
        out["chief_gap_mm"] = math.inf if isinstance(arm, BridgeRejected) else arm.chief_gap_mm
    return out


# ---- recomposed placements (not gating) ----------------------------------------------------------------------------


def measure_split(name: str, w0: float, pose_name: str, grid_name: str) -> dict[str, Any]:
    """Every real surface its own element: same physical planes, tied at the pipeline's stations (labels may differ)."""
    original, pose, grid = load(name), POSES[pose_name], GRIDS[grid_name]
    source = laser(w0)
    real = [k for k in range(1, len(original.surfaces)) if original.surfaces[k].kind != "COORDBRK"]
    spans = [ZmxSpan(original, pose, f"S{k}", k, k) for k in real]
    path = build_path_system(spans, BenchSource(source, waist_frame(pose)), OFF)
    if isinstance(path, BridgeRejected):
        return {"rejected": path.code, "reason": path.reason}
    bo, co, _ = build(direct_pipeline(original, source, grid, False))
    bb, cb, _ = build(pipeline(path, grid))
    index = {k: path.surface_index(f"S{k}", k) for k in real}
    tied = stations(bo)
    pairs = [(float(bo.labels[0]), float(bb.labels[0]))] + [
        (float(bo.labels[k]), float(bb.labels[index[k]])) for k in tied
    ]
    rows, planes = [], []
    for (oa, ba), (oc, bc) in zip(pairs[:-1], pairs[1:], strict=True):
        if oc - oa <= 1e-9 or bc - ba <= 1e-9:
            continue
        for fraction in (0.0, 0.1, 0.5, 0.9, 1.0):
            s_o, s_b = oa + fraction * (oc - oa), ba + fraction * (bc - ba)
            rows.append(compare_plane(co.at(s_o), cb.at(s_b), pose, path.T_path))
            planes.append(s_o)
    out = aggregate(rows, planes)
    out["chief_opl_mm"] = max(abs(float(bb.chief.opl[index[k], 0] - bo.chief.opl[k, 0])) for k in real)
    out["end_label_mm"] = [float(bo.labels[-1]), float(bb.labels[-1])]
    return out


def measure_entry(name: str, w0: float, pose_name: str, grid_name: str) -> dict[str, Any]:
    """The part moved against the source (a real ``before``) against the same SCBD written into the file."""
    original, pose, grid = load(name), POSES[pose_name], GRIDS[grid_name]
    source = laser(w0)
    move = np.eye(4)
    move[:3, :3], move[:3, 3] = decenter_transform(ENTRY)
    s1 = replace(original.surfaces[1], before=ENTRY)
    direct = replace(original, surfaces=(original.surfaces[0], s1, *original.surfaces[2:]))
    path = build_path_system([whole_file(original, pose @ move)], BenchSource(source, waist_frame(pose)), OFF)
    if isinstance(path, BridgeRejected):
        return {"rejected": path.code, "reason": path.reason}
    return measure_copy(direct, path, source, pose, grid, False)


def flipped_file(o: LensSystem) -> LensSystem:
    """A coaxial file written the other way round: reversed surfaces, negated sag, the medium on the other side."""
    m = len(o.surfaces) - 2
    gaps = [o.surfaces[k].thickness for k in range(1, m + 1)]
    surfaces = [make_surface(0, thickness=math.inf)]
    media = [None, *[o.surfaces[k].glass_name for k in range(1, m)]]
    for j, k in enumerate(range(m, 0, -1), start=1):
        s = o.surfaces[k]
        thickness = gaps[k - 2] if k > 1 else gaps[m - 1]
        surfaces.append(
            replace(
                s,
                index=j,
                curv=-s.curv,
                parm=tuple((i, -v) for i, v in s.parm),
                thickness=thickness,
                glass_name=media[k - 1],
                is_stop=j == 1,
            )
        )
    surfaces.append(make_surface(m + 1))
    return build_system(surfaces, wavelengths_um=o.wavelengths_um, primary_wl_index=o.primary_wl_index, gcat=o.gcat)


def reverse_path(o: LensSystem, source: LaserSource, pose: np.ndarray, options: BenchOptions = OFF) -> Any:
    m = len(o.surfaces) - 2
    glass_length = sum(o.surfaces[k].thickness for k in range(1, m))
    end = glass_length + o.surfaces[m].thickness
    placed = pose @ rigid(180.0, 0.0, 0.0, (0.0, 0.0, glass_length))
    detector = Detector((pose @ np.array([0.0, 0.0, end, 1.0]))[:3], pose[:3, 2])
    return build_path_system(
        [ZmxSpan(o, placed, "L", 1, m, reverse=True), detector], BenchSource(source, waist_frame(pose)), options
    )


def measure_reverse(name: str, w0: float, pose_name: str, grid_name: str) -> dict[str, Any]:
    o, pose, grid = load(name), POSES[pose_name], GRIDS[grid_name]
    source = laser(w0)
    direct = flipped_file(o)
    path = reverse_path(o, source, pose)
    if isinstance(path, BridgeRejected):
        return {"rejected": path.code, "reason": path.reason}
    bo, co, _ = build(direct_pipeline(direct, source, grid, False))
    bb, cb, _ = build(pipeline(path, grid))
    planes = planes_of(bo)
    rows = [compare_plane(co.at(s), cb.at(s), pose, path.T_path) for s in planes]
    out = aggregate(rows, planes)
    out["chief_opl_mm"] = abs(float(bb.chief.opl[-1, 0] - bo.chief.opl[-1, 0]))
    out["label_mm"] = max(abs(float(a) - float(b)) for a, b in zip(bo.labels, bb.labels, strict=True))
    return out


def measure_builtin(pose_name: str, grid_name: str) -> dict[str, Any]:
    original, pose, grid = load("mirror_fold"), POSES[pose_name], GRIDS[grid_name]
    source = laser(1.0)
    r = pose[:3, :3]
    at = lambda v: (pose @ np.array([*v, 1.0]))[:3]  # noqa: E731
    elements = [
        Mirror(at((0.0, 0.0, 50.0)), r @ np.array([0.0, -1.0, 1.0]), 25.0, "M"),
        Detector(at((0.0, 40.0, 50.0)), r @ np.array([0.0, -1.0, 0.0])),
    ]
    path = build_path_system(elements, BenchSource(source, waist_frame(pose)), OFF)
    if isinstance(path, BridgeRejected):
        return {"rejected": path.code, "reason": path.reason}
    bo, co, _ = build(direct_pipeline(original, source, grid, False))
    bb, cb, _ = build(pipeline(path, grid))
    planes = planes_of(bo)
    rows = [compare_plane(co.at(s), cb.at(s - 50.0), pose, path.T_path) for s in planes]  # s = 0 on the mirror here
    out = aggregate(rows, planes)
    out["chief_opl_mm"] = abs(float(bb.chief.opl[-1, 0] - bo.chief.opl[-1, 0]))
    return out


# ---- rule 6: F35 and F36 again -------------------------------------------------------------------------------------


def gauss_fraction(w: float, radius: float, cos_t: float, h: float) -> float:
    """Power fraction of a TEM00 inside the hit ellipse of a tilted circular part: an independent numeric integral."""
    g = np.linspace(-4.5 * w, 4.5 * w, 3001)
    x, y = np.meshgrid(g, g)
    density = np.exp(-2.0 * (x * x + y * y) / (w * w))
    return float(density[(x / radius) ** 2 + ((y - h * cos_t) / (radius * cos_t)) ** 2 <= 1.0].sum() / density.sum())


def f35_case(offset: float, tilt_deg: float, radius: float, w: float) -> dict[str, Any]:
    t = math.radians(tilt_deg)
    normal = np.array([0.0, math.sin(t), -math.cos(t)])
    along = np.array([0.0, math.cos(t), math.sin(t)])
    d_out = np.array([0.0, math.sin(2.0 * t), -math.cos(2.0 * t)])
    elements = [Mirror(-offset * along, normal, radius, "M"), Detector(50.0 * d_out, -d_out)]
    source = BenchSource(laser(w, 0.0), frame_at((0, 0, -50.0), x=(1, 0, 0)))
    grid = GRIDS["256"]
    out: dict[str, Any] = {"offset_mm": offset, "tilt_deg": tilt_deg, "radius_mm": radius, "w_mm": w}
    out["r_over_w"] = radius / w
    for label, options in (("with_rule6", BenchOptions()), ("without", OFF)):
        path = build_path_system(elements, source, options)
        arm = run_arm(path, grid) if not isinstance(path, BridgeRejected) else path
        if isinstance(arm, BridgeRejected):
            out[label] = {"rejected": arm.code}
            continue
        p = float(np.sum(np.abs(arm.field.u.astype(np.complex128)) ** 2)) * arm.field.dx * arm.field.dy
        out[label] = {"power_rel": p / (math.pi * w * w / 2.0), "added": any(r.added for r in path.extents)}
    out["expected_integral"] = gauss_fraction(w, radius, math.cos(t), offset)
    return out


def f36_case(r_over_w: float, grid_name: str) -> dict[str, Any]:
    """LA1131, w0 = 1 mm: intensity rel L2 of an aperture r = (r/w)·w on both faces against no aperture at all."""
    o = load("LA1131")
    grid = GRIDS[grid_name]
    source = laser(1.0)
    r = r_over_w * 1.0
    ap = Aperture("circ", 0.0, r, r, 0.0, 0.0, False)
    faces = {1, 2}

    def with_apertures(apertures: tuple) -> LensSystem:
        return replace(
            o, surfaces=tuple(replace(s, apertures=apertures) if s.index in faces else s for s in o.surfaces)
        )

    _, c0, _ = build(direct_pipeline(with_apertures(()), source, grid, False))
    _, c1, _ = build(direct_pipeline(with_apertures((ap,)), source, grid, False))
    out = {"r_over_w": r_over_w, "grid": grid_name}
    for s in (10.0, 30.0, 46.3):
        a, b = c0.at(s), c1.at(s)
        if same_grid(a, b):
            out[f"s={s}"] = rel_l2(np.abs(a.u.astype(np.complex128)) ** 2, np.abs(b.u.astype(np.complex128)) ** 2)
        else:
            out[f"s={s}"] = f"grid differs {a.u.shape} {a.dx} vs {b.u.shape} {b.dx}"
    return out


# ---- [ac50].max_rel_l2_bridge candidates ---------------------------------------------------------------------------


def resampled(data: np.ndarray, shape: tuple[int, int], ratio_y: float, ratio_x: float) -> np.ndarray:
    """``data`` read at output pixels ``(i − n//2)·ratio + m//2`` by an order-3 spline, zero outside its window.

    An index less than half a pixel outside is taken on the edge: with ``mode="constant"`` alone a pitch ratio of
    1 + 1e-8 drops the outermost ring of pixels (2.6 % of the L2 norm on a field that fills its window)."""

    def indices(n_out: int, n_in: int, ratio: float) -> np.ndarray:
        c = (np.arange(n_out) - n_out // 2) * ratio + n_in // 2
        edge = np.clip(c, 0.0, n_in - 1.0)
        return np.where(np.abs(c - edge) < 0.5, edge, c)

    ny, nx = shape
    yy = indices(ny, data.shape[0], ratio_y)[:, None] * np.ones((1, nx))
    xx = indices(nx, data.shape[1], ratio_x)[None, :] * np.ones((ny, 1))
    return map_coordinates(data, [yy, xx], order=3, mode="constant", cval=0.0)


def intensity_rel_l2_any_grid(a: Field, b: Field) -> float:
    """Intensity rel L2 of ``b`` against ``a`` on ``a``'s grid; ``b`` is interpolated (order 3) if its grid differs."""
    ia = np.abs(a.u.astype(np.complex128)) ** 2
    ib = np.abs(b.u.astype(np.complex128)) ** 2
    if not same_grid(a, b):
        ib = resampled(ib, a.u.shape, a.dy / b.dy, a.dx / b.dx)
    return float(np.linalg.norm(ia - ib) / np.linalg.norm(ia))


def one_pitch(original: LensSystem, source: LaserSource, grid: GridSpec, cache: pl.PipelineCache) -> GridSpec:
    """``grid`` with the pitch both routes share: the analysis route's own on the first operator's input, or the source
    plane's if that is coarser, so the window holds both."""
    plane = pl.WavePipeline(original, default_glass(), source, grid).input_plane()
    pitch = max(plane.dx_mm, cache._pieces[0].end[0].dx)
    return replace(grid, dx_mm=pitch, dy_mm=pitch)


def one_pitch_row(
    original: LensSystem, source: LaserSource, grid: GridSpec, path: PathSystem, ba: pl._Build, ca: pl.PipelineCache
) -> dict[str, Any]:
    """The two routes of AC-50b on one pitch (p0-v-bridge R1). On their default pitches they sample a hard clip
    differently, which is discontinuous in w0 and waist. ``dx_mm`` holds only while B's first gap keeps its pitch, an
    ASM leg with the first operator inside the source's Rayleigh range: a Fresnel leg past it sets its own
    (``b_first_op_pitch_rel``)."""
    same = one_pitch(original, source, grid, ca)
    ba1, ca1, _ = build(pl.WavePipeline(original, default_glass(), source, same))
    _, cb1, _ = build(bridge_pipeline(path, same, True))
    first_s = float(ba.labels[ba.ops[0].first if ba.ops else ba.last])
    values, against_v11, analysis_moved, other = [], [], [0.0], 0
    for s in (float(s) for s in (*planes_of(ba1), *ca1.waist_s_mm)):
        v11, a, b = ca.at(s), ca1.at(s), cb1.at(s)
        other += not same_grid(a, b)
        values.append((intensity_rel_l2_any_grid(a, b), s))
        against_v11.append(intensity_rel_l2_any_grid(v11, b))
        if s >= first_s:
            analysis_moved.append(intensity_rel_l2_any_grid(v11, a))
    value, at = max(values, key=lambda x: x[0])
    return {
        "pitch_mm": same.dx_mm,
        "first_op_s": first_s,
        "first_op_inside_rayleigh": bool(is_in(cb1._pieces[0].start[1], first_s)),
        "b_first_op_pitch_rel": abs(cb1._pieces[0].end[0].dx / same.dx_mm - 1.0),
        "one_pitch_i_rel_l2": value,
        "one_pitch_at_s": at,
        "one_pitch_other_grid_planes": other,
        "one_pitch_vs_v11": max(against_v11),
        "analysis_moved_from_first_op": max(analysis_moved),
    }


def ac50_planted() -> tuple[float, float]:
    """Planted on B, on one pitch: (amplitude × (1 + 1e-3) at LA1131's end plane, 45-089's apertures 0.1 % wider)."""
    grid = GRIDS["256"]

    def routes(name: str, w0: float, waist: float) -> tuple[PathSystem, GridSpec, pl._Build, pl.PipelineCache]:
        original, source = load(name), laser(w0, waist)
        path = build_path_system([whole_file(original)], BenchSource(source, waist_frame(np.eye(4), waist)), OFF)
        _, ca, _ = build(pl.WavePipeline(original, default_glass(), source, grid))
        same = one_pitch(original, source, grid, ca)
        ba1, ca1, _ = build(pl.WavePipeline(original, default_glass(), source, same))
        return path, same, ba1, ca1

    path, same, _, ca1 = routes("LA1131", 1.0, -100.0)
    _, cb1, _ = build(bridge_pipeline(path, same, True))
    end = ca1.s_range()[1]
    b = cb1.at(end)
    amplitude = intensity_rel_l2_any_grid(ca1.at(end), replace(b, u=b.u * (1.0 + 1e-3)))

    path, same, ba1, ca1 = routes("45-089", 1.0, WAIST_S)
    wider = tuple(
        replace(s, apertures=tuple(replace(ap, a=ap.a * 1.001, b=ap.b * 1.001) for ap in s.apertures))
        for s in path.system.surfaces
    )
    _, cb1, _ = build(bridge_pipeline(replace(path, system=replace(path.system, surfaces=wider)), same, True))
    aperture = max(intensity_rel_l2_any_grid(ca1.at(float(s)), cb1.at(float(s))) for s in planes_of(ba1))
    return amplitude, aperture


def ac50_case(name: str, w0: float, waist: float, grid_name: str) -> dict[str, Any]:
    """State B (bridge, ``input_field``, Gouy) against state A (the file, analysis segment), at the same s. AC-50b is
    the ``one_pitch_*`` fields; ``worst_i_rel_l2`` and its neighbours are the same comparison on the default pitches."""
    original, grid = load(name), GRIDS[grid_name]
    source = laser(w0, waist)
    pose = np.eye(4)
    out: dict[str, Any] = {"file": name, "w0": w0, "waist": waist, "grid": grid_name}
    path = build_path_system([whole_file(original)], BenchSource(source, waist_frame(pose, waist)), OFF)
    if isinstance(path, BridgeRejected):
        return {**out, "rejected": path.code}
    bench = build_path_system([whole_file(original)], BenchSource(source, waist_frame(pose, waist)), BenchOptions())
    out["rule6_added"] = (
        [] if isinstance(bench, BridgeRejected) else [r.part or r.file_index for r in bench.extents if r.added]
    )
    ba, ca, _ = build(pl.WavePipeline(original, default_glass(), source, grid))
    _, cb, _ = build(bridge_pipeline(path, grid, True))
    out.update(one_pitch_row(original, source, grid, path, ba, ca))
    planes = planes_of(ba)
    values = []
    other_grid = 0
    for s in (*planes, *ca.waist_s_mm):
        a, b = ca.at(float(s)), cb.at(float(s))
        other_grid += not same_grid(a, b)
        values.append((intensity_rel_l2_any_grid(a, b), float(s)))
    worst, at = max(values, key=lambda x: x[0])
    a, b = ca.at(at), cb.at(at)
    out.update(
        worst_i_rel_l2=worst,
        at_s=at,
        median_i_rel_l2=float(np.median([v for v, _ in values])),
        planes=len(values),
        other_grid_planes=other_grid,
        pitch_rel=abs(a.dx / b.dx - 1.0),
        interpolation_floor=interpolation_floor(a, b),
        edge_over_peak=edge_over_peak(a),
    )
    return out


def interpolation_floor(a: Field, b: Field) -> float:
    """What the spline alone costs: ``a``'s own intensity taken to ``b``'s pitch and back, rel L2 against itself."""
    ia = np.abs(a.u.astype(np.complex128)) ** 2
    ry, rx = a.dy / b.dy, a.dx / b.dx
    back = resampled(resampled(ia, ia.shape, 1.0 / ry, 1.0 / rx), ia.shape, ry, rx)
    return float(np.linalg.norm(ia - back) / np.linalg.norm(ia))


def edge_over_peak(f: Field) -> float:
    """Largest intensity on the outermost pixel ring over the peak: how much of the window the field fills."""
    i = np.abs(f.u.astype(np.complex128)) ** 2
    ring = max(float(i[0].max()), float(i[-1].max()), float(i[:, 0].max()), float(i[:, -1].max()))
    return ring / float(i.max())


def ac50_review_formula() -> list[dict[str, Any]]:
    """The plan's AC-50b number against its source (``.omc/research/optical-bench/arch/g.py``): that script multiplies
    the resampled intensity by ``ratio**-2``, although ``|u|²`` is already a density on either grid."""
    glass = default_glass()
    system = load("LA1131")
    grid = GridSpec(n=256, preview_n=256)
    out = []
    for w0, waist in ((1.0, -10.0), (1.0, -100.0), (2.0, 0.0)):
        source = laser(w0, waist)
        pipe = pl.WavePipeline(system, glass, source, grid)
        c0 = pipe.build_cache()
        c1 = direct_pipeline(system, source, grid, True).build_cache()
        for s in (25.0, c0.s_range()[1]):
            a, b = c0.at(s), c1.at(s)
            ia, ib = (np.abs(f.u.astype(np.complex128)) ** 2 for f in (a, b))
            ratio = a.dx / b.dx
            moved = resampled(ib, ia.shape, ratio, ratio)
            out.append(
                {
                    "w0": w0,
                    "waist": waist,
                    "s": float(s),
                    "pitch_rel": abs(ratio - 1.0),
                    "with_ratio_factor": float(np.linalg.norm(ia - moved * ratio**-2) / np.linalg.norm(ia)),
                    "without_factor": float(np.linalg.norm(ia - moved) / np.linalg.norm(ia)),
                    "power_rel_diff": abs(float(ia.sum()) * a.dx * a.dy / (float(ib.sum()) * b.dx * b.dy) - 1.0),
                }
            )
    return out


def ac50_cases() -> list[dict[str, Any]]:
    grids = ["256"] if common.quick() else list(GRIDS)
    cases = [("LA1131", w, sw) for w, sw in AC50_LA1131] + [(name, w0, WAIST_S) for name, w0 in FILES]
    if common.quick():
        cases = cases[:2]
    return [{"file": n, "w0": w, "waist": sw, "grid": g} for n, w, sw in cases for g in grids]


# ---- every arm of every scene against the scene test's ray kernel ------------------------------------------------


def scenes_against_kernel() -> dict[str, Any]:
    """Chief ray of the bridge against the scene test's own kernel, in the bench; one scan point per scene also runs."""
    worst_q, worst_d, worst_opl, arms = 0.0, 0.0, 0.0, 0
    worst_gap = 0.0
    rejected, runs = [], []
    seen: set[str] = set()
    for label, raw in all_cases():
        scene = resolved(raw)
        oblique = label.startswith("E1g-pair")
        for arm in scene.arms:
            arms += 1
            path = arm_path(scene, arm, BenchOptions(allow_oblique_paraxial=oblique))
            if isinstance(path, BridgeRejected):
                rejected.append({"scene": label, "arm": list(arm.path), "code": path.code, "reason": path.reason})
                continue
            chief = chief_ray(path)
            leaf = chief_leaf(scene, arm)
            hit = (path.T_path @ np.array([*chief.pos[-1, 0], 1.0]))[:3]
            worst_q = max(worst_q, float(np.abs(hit - np.asarray(leaf.q)).max()))
            worst_d = max(worst_d, float(np.abs(path.T_path[:3, :3] @ chief.dir[-1, 0] - np.asarray(leaf.d)).max()))
            if not oblique:
                worst_opl = max(worst_opl, abs(chief_opl_mm(path) - leaf.opl))
            if scene.name in seen:
                continue
            run = run_arm(path, GridSpec(n=128, preview_n=128, n_max=256))
            if isinstance(run, BridgeRejected):
                rejected.append({"scene": label, "arm": list(arm.path), "code": run.code, "reason": run.reason})
            else:
                if not oblique:
                    worst_gap = max(worst_gap, run.chief_gap_mm)
                runs.append(
                    {"scene": label, "n": run.field.u.shape[0], "warnings": sorted({c for c, _ in run.warnings})}
                )
        seen.add(scene.name)
    return {
        "arms": arms,
        "q_mm": worst_q,
        "d": worst_d,
        "opl_mm": worst_opl,
        "chief_gap_mm": worst_gap,
        "rejected": rejected,
        "runs": len(runs),
    }


def ac50_range_cases() -> list[dict[str, Any]]:
    """Past the table: the verifier's refuting cases and matrix (``verify/p0-v-bridge_ac50.py``). Not gating."""
    cases = [("45-089", w, WAIST_S, "256") for w in (1.1, 0.2, 0.5, 0.6, 0.8, 0.9, 0.95, 1.05, 1.2, 1.5, 2.0)]
    cases += [("45-089", 1.0, sw, "256") for sw in (-10.0, -30.0, -50.0, -100.0, -200.0, -500.0, -1000.0)]
    cases += [("45-089", 1.0, -200.0, "512"), ("45-089", 1.1, WAIST_S, "512"), ("45-089", 0.5, -500.0, "256")]
    cases += [("45-089", 0.2, -500.0, "256"), ("LA1131", 0.3, -1000.0, "256"), ("LA1131", 0.5, -500.0, "256")]
    cases += [("LA1131", 3.0, WAIST_S, "256"), ("22-155", 1.0, WAIST_S, "256"), ("22-155", 2.0, -100.0, "256")]
    cases += [("landscape", 1.0, WAIST_S, "256"), ("landscape", 2.5, WAIST_S, "256"), ("45-940", 1.0, WAIST_S, "256")]
    cases += [("AL75150G", 5.0, WAIST_S, "256"), ("AL100200G", 20.0, WAIST_S, "256")]
    cases += [("MPD124-M01", 5.0, WAIST_S, "256"), ("PS810-A", 3.0, WAIST_S, "256")]
    if common.quick():
        cases = [cases[0], ("LA1131", 0.3, -1000.0, "256")]
    return [{"file": n, "w0": w, "waist": sw, "grid": g} for n, w, sw, g in cases]


def ac50_section(cached) -> dict[str, Any]:
    """Everything the result says about AC-50b: rows, proposals, notes, controls and the checked range."""

    def run(group: str, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for c in cases:
            rows.append(cached(group, c, lambda c=c: ac50_case(c["file"], c["w0"], c["waist"], c["grid"])))
            print(group, *c.values(), rows[-1].get("one_pitch_i_rel_l2", rows[-1].get("rejected")), flush=True)
        return rows

    def tag(r: dict[str, Any], key: str = "one_pitch_i_rel_l2") -> str:
        return f"{r['file']} w0 {r['w0']:g}, waist {r['waist']:g}, n {r['grid']}: {r[key]:.2e}"

    rows, range_rows = run("ac50", ac50_cases()), run("ac50_range", ac50_range_cases())
    review = cached("ac50_review", {}, lambda: {"rows": ac50_review_formula()})["rows"]
    planted = cached("ac50_planted", {}, lambda: dict(zip(("amplitude", "aperture"), ac50_planted(), strict=True)))
    table = [r for r in rows if r["first_op_inside_rayleigh"] and not r["one_pitch_other_grid_planes"]]
    off_pitch = [tag(r) for r in rows if r not in table]
    measured_range = [r for r in range_rows if "one_pitch_i_rel_l2" in r]
    rejected = [f"{r['file']} ({r['rejected']})" for r in range_rows if "rejected" in r]
    measured = max(r["one_pitch_i_rel_l2"] for r in table)
    proposed = round_up(1.5 * measured)
    default_table = max(rows, key=lambda r: r["worst_i_rel_l2"])
    default_all = max((*rows, *measured_range), key=lambda r: r["worst_i_rel_l2"])
    inside = [r for r in measured_range if r["first_op_inside_rayleigh"]]
    outside = [r for r in measured_range if not r["first_op_inside_rayleigh"]]
    over = [r for r in inside if r["one_pitch_i_rel_l2"] > proposed]
    refuted = next(
        r for r in measured_range if (r["file"], r["w0"], r["waist"], r["grid"]) == ("45-089", 1.1, WAIST_S, "256")
    )
    review_100 = [r for r in review if r["waist"] == -100.0]
    controls = [
        {
            "name": "AC-50 추정기: 세기에 격자 간격 비의 −2승을 곱함 (리뷰 스크립트의 인자, LA1131 w0 1, waist −100)",
            "expected": "간격 차 2.03e-4의 두 배만큼 값이 커짐",
            "observed": ", ".join(
                f"s={r['s']:.2f}: {r['with_ratio_factor']:.3e} (없으면 {r['without_factor']:.3e})" for r in review_100
            ),
            "ok": all(r["with_ratio_factor"] > 3.0 * r["without_factor"] for r in review_100),
        },
        {
            "name": "AC-50 한 간격 추정기: B의 진폭을 1e-3 키움 (LA1131 w0 1, waist −100, 끝면)",
            "expected": "2.0e-3 ± 5 %",
            "observed": f"{planted['amplitude']:.3e}",
            "ok": abs(planted["amplitude"] - 2e-3) <= 1e-4,
        },
        {
            "name": "AC-50 한 간격 상수: B의 구경을 0.1 % 넓힘 (45-089 w0 1, waist −20)",
            "expected": f"제안 상수 {proposed:.2e}를 넘음",
            "observed": f"{planted['aperture']:.3e}",
            "ok": planted["aperture"] > proposed,
        },
        {
            "name": "AC-50 원인: 같은 경우를 기본 간격과 한 간격에서 비교 (45-089 w0 1.1, waist −20)",
            "expected": "기본 간격 값이 한 간격 값의 10배 이상",
            "observed": f"기본 {refuted['worst_i_rel_l2']:.3e}, 한 간격 {refuted['one_pitch_i_rel_l2']:.3e}",
            "ok": refuted["worst_i_rel_l2"] >= 10.0 * refuted["one_pitch_i_rel_l2"],
        },
    ]
    notes = [
        "계획 310의 AC-50b 수치 4.06e-4(LA1131 w0 1, waist −100)는 재현되지만 리뷰 스크립트의 ratio**-2 인자 때문이다"
        f"(params.ac50_review). 그 인자 없이는 {max(r['without_factor'] for r in review):.2e}이고, "
        "|u|²는 이미 밀도라 인자가 필요 없다(전력 차 ≤ 3e-7). 계획 수치를 측정값으로 고쳐야 한다.",
        "AC-50b는 두 경로를 한 격자 간격(GridSpec dx_mm, params.ac50의 pitch_mm: A의 첫 연산자 입력 간격, "
        "광원면 간격이 더 거칠면 그것)에 두고 잰다. p0-v-bridge R1이 이전 제안 5.8e-4(기본 간격 3.85e-4 × 1.5)를 "
        f"반박했다. 표 {len(table)}행의 최악은 {tag(max(table, key=lambda r: r['one_pitch_i_rel_l2']))}, "
        f"제안 {proposed:.2e}(측정 × 1.5). 상수는 표의 경우(proposals.ac50.max_rel_l2_bridge_table: 파일, w0, "
        "waist, n)와 렌즈가 광원 zR 안인 조건에 묶인다. "
        "한 간격은 v1.1을 바꾸지 않는다: 표에서 상태 A는 첫 연산자부터 기본 격자의 v1.1과 최대 "
        f"{max(r['analysis_moved_from_first_op'] for r in table):.1e} 다르고, 상태 B와 기본 격자 v1.1의 차이는 최대 "
        f"{max(r['one_pitch_vs_v11'] for r in table):.2e}이다."
        + (f" 한 간격이 되지 않아 표에서 뺀 행: {'; '.join(off_pitch)}." if off_pitch else ""),
        "AC-50b 기본 간격(두 경로가 각자 간격) 값은 기록으로만 남긴다(worst_i_rel_l2): "
        f"표 최악 {tag(default_table, 'worst_i_rel_l2')}, 범위까지 최악 {tag(default_all, 'worst_i_rel_l2')}. "
        "값이 w0와 waist에 불연속이어서 상한이 되지 못한다"
        f"(예: 45-089 waist −20, n 256에서 w0 1.1은 {refuted['worst_i_rel_l2']:.2e}). "
        "hard clip의 경계를 격자마다 다르게 표본화해서 생기는 차이로, 물리가 아니다. "
        "M2 참고: 단일 부품 벤치가 기본 간격으로 돌면 v1.1과 이만큼 다를 수 있고, "
        "v1.1 격자에 맞추려면 GridSpec(dx_mm)을 넘겨야 한다.",
        f"AC-50b 표 밖 범위 {len(measured_range)}경우(params.ac50_range, 판정 밖). 렌즈가 zR 안인 {len(inside)}경우 중 "
        f"{len(over)}경우가 상수를 넘는다{': ' + '; '.join(tag(r) for r in over) if over else ''}. "
        f"렌즈가 zR 밖인 {len(outside)}경우는 한 간격이 되지 않아 상수의 범위 밖이다"
        f"{': ' + '; '.join(tag(r) for r in outside) if outside else ''}. "
        "B의 첫 구간에 Fresnel 구간이 생겨 그 출력 간격을 dx_mm이 정하지 못하기 때문이다(b_first_op_pitch_rel). "
        "검증자가 원인 미추적으로 남긴 LA1131 w0 0.3, waist −1000이 이 경우다."
        + (f" 브리지가 거부한 경우: {', '.join(rejected)}." if rejected else ""),
        "AC-50b 후보는 extent_apertures=False 기준이다. "
        "이 파일들과 빔 크기에서 규칙 6이 넣은 구경은 params.ac50의 rule6_added 열에 있다.",
        "AC-50b 기본 간격 값과 한 간격이 되지 않는 범위 행의 값은 3차 스플라인 보간을 거친다"
        "(other_grid_planes, one_pitch_other_grid_planes). 보간만의 오차는 각 행의 interpolation_floor에 있다. "
        "표의 한 간격 값은 보간이 없다.",
        "params.ac50의 edge_over_peak가 큰 행은 필드가 창을 채운 저표본 평면이다"
        "(LA1131 w0 5, 상한 512², nyquist 경고). "
        "상태 A와 B가 같은 v1.1 경로를 지나므로 이 비교는 유효하지만 그 평면의 세기 자체는 수렴값이 아니다.",
    ]
    return {
        "params": {"ac50": rows, "ac50_range": range_rows, "ac50_review": review},
        "proposals": {
            "ac50.max_rel_l2_bridge": proposed,
            "ac50.max_rel_l2_bridge_measured": measured,
            "ac50.max_rel_l2_bridge_scope": "두 경로 한 격자 간격(GridSpec dx_mm), 렌즈가 광원 zR 안, 표의 경우만",
            "ac50.max_rel_l2_bridge_table": [[r["file"], r["w0"], r["waist"], int(r["grid"])] for r in table],
        },
        "notes": notes,
        "controls": controls,
        "checked": {
            "w0_mm": sorted({r["w0"] for r in (*rows, *range_rows)}),
            "waist_mm": sorted({r["waist"] for r in (*rows, *range_rows)}),
            "n": [256, 512],
            "files": sorted({r["file"] for r in (*rows, *range_rows)}),
            "not_checked": "n > 512, 632.8 nm 밖의 파장, LED, 규칙 6의 구경이 있는 상태 B",
        },
        "summary": f"AC-50b 한 간격 측정 {measured:.2e}, 제안 {proposed:.2e}",
        "log": f"ac50 one pitch {measured} proposal {proposed}, default pitch worst {default_all['worst_i_rel_l2']}",
    }


def ac50_only(cached, rev: str) -> None:
    """Rerun the AC-50 section and rewrite it into the existing result; the rest keeps its commit's numbers."""
    previous = common.read_result("E1a")
    if previous is None:
        raise SystemExit("--ac50-only needs an existing result: run the whole script first")
    with common.cpu_slots(1):
        section = ac50_section(cached)
    gating = previous["params"].get("gating_from_commit") or previous["env"]["git_commit"]
    kept = [
        n.replace("계획 문구와 다르므로 lead 확인 필요.", RULE7_DECISION)
        for n in previous["notes_ko"]
        if not any(mark in n for mark in ("AC-50b", "params.ac50", "격자가 다른 평면"))
    ]
    fields = ("name", "value", "limit", "op", "case", "unit", "note")
    common.write_result(
        "E1a",
        previous["verdict"],
        previous["summary_ko"].split(", AC-50b")[0] + ", " + section["summary"],
        [common.Criterion(**{f: c[f] for f in fields}) for c in previous["criteria"]],
        recovery=previous["recovery"],
        proposals=section["proposals"],
        negative_controls=[c for c in previous["negative_controls"] if not c["name"].startswith("AC-50")]
        + section["controls"],
        checked_range={
            **{k: v for k, v in previous["checked_range"].items() if k != "ac50_waist_mm"},
            "ac50": section["checked"],
        },
        timing=previous["timing"],
        params={**previous["params"], **section["params"], "gating_from_commit": gating},
        notes_ko=[
            *kept,
            f"AC-50b 절만 {rev[:7]}에서 다시 쟀다. 나머지 수치는 {gating[:7]}의 측정값이다.",
            *section["notes"],
        ],
    )
    for c in section["controls"]:
        print("ok  " if c["ok"] else "FAIL", c["name"], "|", c["observed"])
    print(section["log"])


# ---- the three bridge findings of E1h, measured again -------------------------------------------------------------


def e1h_findings() -> dict[str, Any]:
    """Against a direct pipeline on the same file, with the fix and with what the fix replaced."""
    glass = default_glass()

    def direct_chief(system: LensSystem, source: PointSource) -> Any:
        built = pl._Build(pl.WavePipeline(system, glass, source, GRIDS["256"]), None, False)
        built._prepare()
        return built.chief

    # rule 6 on a stop with no aperture, a decentred aperture on the other face of its glass
    la = load("LA1131")
    decentred = Aperture("circ", 0.0, 5.0, 5.0, 0.5, 0.0, False)
    surfaces = list(la.surfaces)
    surfaces[1] = replace(surfaces[1], apertures=(), semi_diameter_auto=True)
    surfaces[2] = replace(surfaces[2], apertures=(decentred,), semi_diameter_auto=True)
    system = replace(la, surfaces=tuple(surfaces))
    source = PointSource(WL, (0.0, 1.0), 100.0, 0.05)
    bench = BenchSource(replace(source, distance_mm=1.0), frame_at((0, 0, -100.0), x=(1, 0, 0)))
    direct = direct_chief(system, source)
    path = build_path_system([whole_file(system)], bench, BenchOptions())
    stop = path.system.surfaces[path.system.stop_index]
    wrong = tuple(replace(s, apertures=(decentred,)) if s.index == stop.index else s for s in path.system.surfaces)
    aim_target_mm = float(np.nanmax(np.abs(chief_ray(path).pos[1:] - direct.pos[1:])))
    aperture_first = chief_ray(replace(path, system=replace(path.system, surfaces=wrong)))
    aperture_first_mm = float(np.nanmax(np.abs(aperture_first.pos[1:] - direct.pos[1:])))

    # an anchor stop and a point source: the side view's fan
    point = BenchSource(PointSource(WL, (0.0, 1.0), 1.0, 0.05), frame_at((0, 0, -50.0), x=(1, 0, 0)))
    folded = build_path_system(
        [Mirror((0.0, 0.0, 0.0), (0.0, 1.0, -1.0), None, "M"), Detector((0.0, 50.0, 0.0), (0.0, -1.0, 0.0))], point, OFF
    )
    fan = build_side_view(folded.system, folded.glass, WL, 3, source=folded.source).ray_paths
    bare = replace(folded, system=replace(folded.system, enpd_mm=None))
    bare_fan = build_side_view(bare.system, bare.glass, WL, 3, source=bare.source).ray_paths

    # no STOP keyword, SURF 1 decentres: its stop_index is 1
    lens = load("landscape").surfaces[2]
    decentre = ((1, 1.5), (2, -0.7), (3, 0.0), (4, 0.0), (5, 0.0), (6, 0.0))
    no_stop = build_system(
        [
            make_surface(0, thickness=80.0),
            make_surface(1, "COORDBRK", parm=decentre, thickness=5.0),
            make_surface(2, curv=lens.curv, thickness=lens.thickness, glass_name=lens.glass_name),
            make_surface(3, thickness=90.0),
            make_surface(4),
        ],
        enpd_mm=6.0,
        wavelengths_um=(WL,),
    )
    source = PointSource(WL, (0.0, 10.0), 80.0, 0.02)
    bench = BenchSource(replace(source, distance_mm=1.0), frame_at((0, 0, -80.0), x=(1, 0, 0)))
    direct = direct_chief(no_stop, source)
    kept = build_path_system([whole_file(no_stop)], bench, OFF)
    anchored = build_path_system([Pass((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None, "P"), whole_file(no_stop)], bench, OFF)
    anchored_chief = chief_ray(anchored)
    return {
        "rule6_aim_target_mm": aim_target_mm,
        "rule6_aperture_first_mm": aperture_first_mm,
        "anchor_enpd_mm": folded.system.enpd_mm,
        "anchor_fan_spread_mm": float(np.max(np.ptp(fan[:, -1], axis=0))),
        "anchor_fan_spread_without_enpd_mm": float(np.max(np.ptp(bare_fan[:, -1], axis=0))),
        "no_stop_file_mm": float(np.nanmax(np.abs(chief_ray(kept).pos[1:] - direct.pos[1:]))),
        "no_stop_file_stop": kept.origin[kept.system.stop_index].role,
        "no_stop_file_with_anchor_mm": max(
            float(np.linalg.norm(anchored_chief.pos[anchored.surface_index("", k), 0] - direct.pos[k, 0]))
            for k in range(1, 5)
        ),
    }


# ---- negative controls ---------------------------------------------------------------------------------------------


def _with_surface(path: PathSystem, index: int, **changes: Any) -> PathSystem:
    surfaces = tuple(replace(s, **changes) if s.index == index else s for s in path.system.surfaces)
    return replace(path, system=replace(path.system, surfaces=surfaces))


def control_copy(name: str, w0: float, plant) -> dict[str, Any]:
    """The gating estimator on a planted defect, general pose, 256², analysis segment."""
    original = load(name)
    source = laser(w0)
    pose = POSES["general"]
    path = build_path_system([whole_file(original, pose)], BenchSource(source, waist_frame(pose)), OFF)
    return measure_copy(original, plant(path), source, pose, GRIDS["256"], False)


def controls() -> list[dict[str, Any]]:
    out = []

    def plant_dx(path: PathSystem) -> PathSystem:
        d = path.system.surfaces[1].before
        return _with_surface(path, 1, before=replace(d, dx=d.dx + 1e-9))

    m = control_copy("PS810-A", 1.0, plant_dx)
    frame = max(m["frame_surface_mm"], m["frame_path_mm"], m["frame_bench_origin_mm"])
    out.append(
        {
            "name": "frame: 진입 면 before.dx에 1e-9 mm를 심음 (PS810-A)",
            "expected": f"frame > {LIMIT_FRAME_MM} mm",
            "observed": f"frame {frame:.3e} mm",
            "ok": frame > LIMIT_FRAME_MM,
        }
    )

    def plant_gap(path: PathSystem) -> PathSystem:
        return _with_surface(path, 2, thickness=path.system.surfaces[2].thickness + 2e-9)

    m = control_copy("PS810-A", 1.0, plant_gap)
    out.append(
        {
            "name": "chief OPL: 유리 간격에 2e-9 mm를 심음 (PS810-A)",
            "expected": f"OPL > {LIMIT_OPL_MM} mm",
            "observed": f"OPL {m['chief_opl_mm']:.3e} mm",
            "ok": m["chief_opl_mm"] > LIMIT_OPL_MM,
        }
    )

    ladder = {}
    for rel in (1e-8, 1e-7, 1e-6, 1e-5):

        def plant_curv(path: PathSystem, rel: float = rel) -> PathSystem:
            return _with_surface(path, 1, curv=path.system.surfaces[1].curv * (1.0 + rel))

        ladder[rel] = control_copy("45-089", 0.5, plant_curv)["u_rel_l2"]
    out.append(
        {
            "name": "복소 u: S1 곡률에 상대 오차 1e-8 ~ 1e-5를 심음 (45-089, w0 0.5 mm)",
            "expected": f"1e-6부터 u > {LIMIT_U}, 오차에 따라 증가",
            "observed": ", ".join(f"{k:.0e}: {v:.3e}" for k, v in ladder.items()),
            "ok": ladder[1e-6] > LIMIT_U and ladder[1e-5] > ladder[1e-6] > ladder[1e-7] > ladder[1e-8],
        }
    )

    def plant_glass(path: PathSystem) -> PathSystem:
        return _with_surface(path, 2, glass_name="F_SILICA")

    m = control_copy("PS810-A", 1.0, plant_glass)
    out.append(
        {
            "name": "매질: N-BK7 면을 F_SILICA로 바꿈 (PS810-A)",
            "expected": "OPL과 u가 모두 한도 초과",
            "observed": f"OPL {m['chief_opl_mm']:.3e} mm, u {m['u_rel_l2']:.3e}, grid_mismatch {m['grid_mismatch']}",
            "ok": m["chief_opl_mm"] > LIMIT_OPL_MM and (m["u_rel_l2"] > LIMIT_U or m["grid_mismatch"] > 0),
        }
    )

    # rule 4: a reversed span that keeps the file's glass names must be caught by the flipped-prescription comparison
    o = load("LA1131")
    source = laser(1.0)
    pose = POSES["identity"]
    path = reverse_path(o, source, pose)
    wrong = replace(
        path,
        system=replace(
            path.system,
            surfaces=tuple(
                replace(s, glass_name=None if s.glass_name else o.surfaces[1].glass_name) if s.index in (1, 2) else s
                for s in path.system.surfaces
            ),
        ),
    )
    _, co, _ = build(direct_pipeline(flipped_file(o), source, GRIDS["256"], False))
    _, cb, _ = build(pipeline(wrong, GRIDS["256"]))
    w_right, w_wrong = second_moment_w(co.at(30.0)), second_moment_w(cb.at(30.0))
    opl_error = abs(float(chief_ray(wrong).opl[-1, 0]) - float(chief_ray(path).opl[-1, 0]))
    out.append(
        {
            "name": "규칙 4: 역방향 구간이 파일의 유리 이름을 그대로 쓰게 함 (LA1131)",
            "expected": "주광선 OPL이 한도 초과, s = 30에서 빔 폭이 달라짐",
            "observed": f"OPL {opl_error:.3e} mm, w {w_right:.4f}/{w_wrong:.4f} mm",
            "ok": opl_error > LIMIT_OPL_MM and abs(w_right - w_wrong) > 0.01 * w_right,
        }
    )

    # F10
    laser_at = BenchSource(laser(1.0, 0.0), frame_at((0, 0, -50.0), x=(1, 0, 0)))
    bad = build_path_system(
        [Mirror((0, 0, 0.0), (0, 1.0, -1.0), 15.0, "BS"), Detector((0, -100.0, 0), (0, -1.0, 0))], laser_at, OFF
    )
    good = build_path_system(
        [Mirror((0, 0, 0.0), (0, 1.0, -1.0), 15.0, "BS"), Detector((0, 50.0, 0), (0, -1.0, 0))], laser_at, OFF
    )
    surfaces = tuple(replace(s, thickness=-100.0) if s.index == 2 else s for s in good.system.surfaces)
    rays = RayBundle(np.array([[0.0, 0.0, -50.0]]), np.array([[0.0, 0.0, 1.0]]), WL)
    silent = trace(replace(good.system, surfaces=surfaces), rays, default_glass())
    out.append(
        {
            "name": "F10: 축 부호 오류 (검출면이 뒤쪽)",
            "expected": "브리지는 negative_path, 순차 trace는 음의 OPL을 조용히 돌려줌",
            "observed": (
                f"{getattr(bad, 'code', 'accepted')}; trace valid={bool(silent.valid[0])}, "
                f"OPL {silent.opl[-1, 0]:.3f} mm"
            ),
            "ok": getattr(bad, "code", "") == "negative_path" and bool(silent.valid[0]) and silent.opl[-1, 0] < 0.0,
        }
    )

    # F37: the same-s comparison sees what the old |dV| placement does to MPD124's labels
    original = load("MPD124-M01")
    source = laser(2.0)
    real = [k for k in range(1, len(original.surfaces)) if original.surfaces[k].kind != "COORDBRK"]
    split = build_path_system(
        [ZmxSpan(original, np.eye(4), f"S{k}", k, k) for k in real], BenchSource(source, waist_frame(np.eye(4))), OFF
    )
    _, co, _ = build(pl.WavePipeline(original, default_glass(), source, GRIDS["256"]))
    _, cb, _ = build(pipeline(split, GRIDS["256"]))
    w_o, w_b = second_moment_w(co.at(119.5)), second_moment_w(cb.at(119.5))
    out.append(
        {
            "name": "F37: MPD124-M01을 |ΔV| 배치로 만들고 같은 s = 119.5에서 비교",
            "expected": "끝 s가 달라 같은 s에서 빔 폭이 크게 다름 (복사 규칙이 필요한 이유)",
            "observed": f"끝 s {co.s_range()[1]:.3f}/{cb.s_range()[1]:.3f}, w {w_o:.4f}/{w_b:.4f} mm",
            "ok": abs(cb.s_range()[1] - co.s_range()[1]) > 1.0 and max(w_o, w_b) > 5.0 * min(w_o, w_b),
        }
    )

    # Gouy, F5: dropping the phase on an input plane off the waist is seen at the waist
    w = 0.1
    z_r = math.pi * w * w / (WL * 1e-3)
    src = BenchSource(LaserSource(WL, (w, w), 0.0, (1.0, 1.0)), frame_at((0, 0, -5.0), x=(1, 0, 0)))
    path = build_path_system([Detector((0, 0, 0.0), (0, 0, 1.0))], src, OFF)
    grid = GRIDS["256"]
    plane = pipeline(path, grid).input_plane()
    kept = pipeline(path, grid, input_field=laser_input(path, plane)).build_cache()
    dropped = pipeline(path, grid, input_field=laser_input(path, plane, gouy=False)).build_cache()

    def waist_phase(cache: pl.PipelineCache) -> float:
        u = cache.at(-5.0).u
        return float(np.angle(u[u.shape[0] // 2, u.shape[1] // 2]))

    out.append(
        {
            "name": "Gouy(F5): 입력면이 waist에서 5 mm 떨어질 때 Gouy 위상을 뺌",
            "expected": f"waist 위상 0 ± 0.002 rad, 빼면 {math.atan(5.0 / z_r):.3f} rad 어긋남",
            "observed": f"유지 {waist_phase(kept):+.5f} rad, 제거 {waist_phase(dropped):+.5f} rad",
            "ok": abs(waist_phase(kept)) <= 2e-3 and abs(waist_phase(dropped)) > 0.5 * math.atan(5.0 / z_r),
        }
    )

    # rule 7: the stop flag on the wrong surface moves an aimed chief, and the end point shows it
    land = load("landscape")
    src = BenchSource(PointSource(WL, (0.0, 10.0), 1.0, 0.02), frame_at((0, 0, -80.0), x=(1, 0, 0)))
    kept_stop = build_path_system([whole_file(land)], src, OFF)
    other = replace(land, surfaces=tuple(replace(s, is_stop=s.index == 2) for s in land.surfaces), stop_index=2)
    wrong_stop = build_path_system([whole_file(other)], src, OFF)
    moved = float(np.abs(chief_ray(kept_stop).pos[-1, 0] - chief_ray(wrong_stop).pos[-1, 0]).max())
    out.append(
        {
            "name": "규칙 7: stop을 파일의 면 1 대신 면 2로 둠 (landscape, 점광원 (0, 10))",
            "expected": "주광선 끝점이 달라짐",
            "observed": f"끝점 차이 {moved:.3f} mm",
            "ok": moved > 1e-3,
        }
    )

    # F18: what the threshold protects against. Past it the v1.1 operator keeps the frame; compose's check sees it
    tilted = build_path_system(
        [IdealLens((1.0, 0.0, 0.0), (0, 0, 1.0), 100.0, 20.0, "L"), Detector((0, 0, 50.0), (0, 0, 1.0))],
        laser_at,
        BenchOptions(extent_apertures=False, allow_oblique_paraxial=True),
    )
    tilted_arm = run_arm(tilted, GRIDS["256"])
    out.append(
        {
            "name": "F18: 1 mm 편심 이상 렌즈를 패치 없이 통과시켜 필드 frame과 주광선을 비교",
            "expected": f"차이 > {LIMIT_CHIEF_GAP_MM} mm (compose가 잡는다, 패치 전에는 브리지가 거부)",
            "observed": f"차이 {tilted_arm.chief_gap_mm:.3e} mm",
            "ok": tilted_arm.chief_gap_mm > LIMIT_CHIEF_GAP_MM,
        }
    )

    # the ideal lens threshold and the extent rule
    oblique = build_path_system(
        [IdealLens((1e-6, 0.0, 0.0), (0, 0, 1.0), 100.0, 20.0, "L"), Detector((0, 0, 100.0), (0, 0, 1.0))],
        laser_at,
        OFF,
    )
    out.append(
        {
            "name": "이상 렌즈 문턱: h = 1e-6 mm",
            "expected": "paraxial_oblique",
            "observed": getattr(oblique, "code", "accepted"),
            "ok": getattr(oblique, "code", "") == "paraxial_oblique",
        }
    )
    off_part = build_path_system(
        [
            Mirror((0.0, 20.0 / math.sqrt(2.0), 20.0 / math.sqrt(2.0)), (0, 1.0, -1.0), 15.0, "M"),
            Detector((0, 50.0, 0), (0, -1.0, 0)),
        ],
        laser_at,
        BenchOptions(),
    )
    out.append(
        {
            "name": "규칙 8: 주광선이 부품 범위 밖 (h = 20 > R = 15)",
            "expected": "path_no_chief",
            "observed": getattr(off_part, "code", "accepted"),
            "ok": getattr(off_part, "code", "") == "path_no_chief",
        }
    )
    return out


def second_moment_w(f: Field) -> float:
    inten = np.abs(f.u.astype(np.complex128)) ** 2
    x = (np.arange(inten.shape[1]) - inten.shape[1] // 2) * f.dx
    total = inten.sum()
    centre = (inten.sum(axis=0) * x).sum() / total
    return 2.0 * math.sqrt((inten.sum(axis=0) * (x - centre) ** 2).sum() / total)


# ---- main ----------------------------------------------------------------------------------------------------------


def round_up(x: float, digits: int = 2) -> float:
    """``x`` rounded up to ``digits`` significant digits."""
    scale = 10.0 ** (digits - 1 - math.floor(math.log10(x)))
    return float(f"{math.ceil(x * scale) / scale:.{digits + 1}g}")


def worst(rows: list[dict[str, Any]], key: str) -> float:
    values = [r[key] for r in rows if key in r and isinstance(r[key], int | float) and not math.isnan(r[key])]
    return max(values, default=math.nan)


def main() -> None:
    ckpt = common.checkpoint("E1a")
    rev = common._git("rev-parse", "HEAD")

    def cached(group: str, params: dict[str, Any], fn) -> dict[str, Any]:
        key = {"group": group, "rev": rev, **params}
        value = ckpt.get(key)
        return ckpt.put(key, fn()) if value is None else value

    if "--ac50-only" in sys.argv:
        ac50_only(cached, rev)
        return

    with common.cpu_slots(1):
        copy_rows = [{**c, **cached("copy", c, lambda c=c: run_copy(c))} for c in copy_cases()]
        print("copy done", flush=True)
        extra_files = FILES[:1] + FILES[2:3] if common.quick() else FILES
        extra_poses = ("general",) if common.quick() else ("identity", "general")
        split_rows, entry_rows = [], []
        for name, w0 in extra_files:
            for p in extra_poses:
                c = {"file": name, "w0": w0, "pose": p, "grid": "256"}
                split_rows.append({**c, **cached("split", c, lambda n=name, w=w0, p=p: measure_split(n, w, p, "256"))})
                entry_rows.append({**c, **cached("entry", c, lambda n=name, w=w0, p=p: measure_entry(n, w, p, "256"))})
        reverse_rows = []
        for name, w0 in (
            () if common.quick() else (("LA1131", 1.0), ("LA1131", 3.0), ("45-089", 1.0), ("AL100200G", 5.0))
        ):
            for p in extra_poses:
                c = {"file": name, "w0": w0, "pose": p, "grid": "256"}
                reverse_rows.append(
                    {**c, **cached("reverse", c, lambda n=name, w=w0, p=p: measure_reverse(n, w, p, "256"))}
                )
        builtin_rows = [
            {"pose": p, **cached("builtin", {"pose": p}, lambda p=p: measure_builtin(p, "256"))} for p in extra_poses
        ]
        print("recomposed done", flush=True)
        f35_rows = [
            cached("f35", {"case": list(c)}, lambda c=c: f35_case(*c))
            for c in ((0.0, 45.0, 15.0, 1.0), (9.0, 45.0, 10.0, 1.5), (0.0, 80.0, 10.0, 2.0), (0.0, 0.0, 2.5, 1.0))
        ]
        f36_rows = []
        for r_over_w in (2.5, 3.0, 4.0, 5.0):
            for g in ("256",) if common.quick() else ("256", "512"):
                c = {"r_over_w": r_over_w, "grid": g}
                f36_rows.append(cached("f36", c, lambda r=r_over_w, g=g: f36_case(r, g)))
        print("rule 6 done", flush=True)
        ac50 = ac50_section(cached)
        print("ac50 done", flush=True)
        scene_rows = cached("scenes", {}, scenes_against_kernel)
        print("scenes done", flush=True)
        e1h_rows = cached("e1h", {}, e1h_findings)
        negative = controls()

    rejected = [r for r in copy_rows if "rejected" in r]
    criteria: list[common.Criterion] = []
    files = sorted({r["file"] for r in copy_rows})
    for name in files:
        rows = [r for r in copy_rows if r["file"] == name and "rejected" not in r]
        frame = max(
            worst(rows, k) for k in ("frame_surface_mm", "frame_path_mm", "frame_bench_origin_mm", "frame_bench_axes")
        )
        criteria += [
            common.Criterion(
                "frame", frame, LIMIT_FRAME_MM, "<=", case=name, unit="mm", note="면·필드, 경로·벤치 좌표"
            ),
            common.Criterion("주광선 OPL", worst(rows, "chief_opl_mm"), LIMIT_OPL_MM, "<=", case=name, unit="mm"),
            common.Criterion("복소 u rel L2", worst(rows, "u_rel_l2"), LIMIT_U, "<=", case=name),
        ]
    good = [r for r in copy_rows if "rejected" not in r]
    criteria += [
        common.Criterion(
            "거부된 경우", len(rejected), 0, "<=", case="전체", note="주광선 없는 경로로 거부되면 안 된다"
        ),
        common.Criterion("같은 s의 라벨 차", worst(good, "label_mm"), LIMIT_FRAME_MM, "<=", case="전체", unit="mm"),
        common.Criterion("격자 다른 평면", sum(r["grid_mismatch"] for r in good), 0, "<=", case="전체"),
        common.Criterion("표현 다른 평면", sum(r["rep_mismatch"] for r in good), 0, "<=", case="전체"),
        common.Criterion(
            "기준면 위상 차(창 모서리)", worst(good, "ref_phase_rad"), 1e-6, "<=", case="전체", unit="rad"
        ),
        common.Criterion(
            "chief_ray = 파이프라인 주광선(bit)", all(r["chief_is_pipelines"] for r in good), True, "==", case="전체"
        ),
        common.Criterion(
            "필드 frame 원점 vs chief_ray",
            worst(good, "chief_gap_mm"),
            LIMIT_CHIEF_GAP_MM,
            "<=",
            case="전체",
            unit="mm",
        ),
    ]
    gating_ok = all(c.passed for c in criteria)
    # not this row's limit, plan line 311: B′ against A, intensity at the same s
    criteria.append(
        common.Criterion("B′ 세기 rel L2", worst(good, "i_rel_l2"), 1e-6, "<=", case="전체", note="plan 311")
    )
    negative += ac50["controls"]
    controls_ok = all(c["ok"] for c in negative)
    proposals = ac50["proposals"]

    recomposed = {"split": split_rows, "entry": entry_rows, "reverse": reverse_rows, "builtin": builtin_rows}
    recomposed_worst = {
        group: {
            "u_rel_l2": worst(rows, "u_rel_l2"),
            "chief_opl_mm": worst(rows, "chief_opl_mm"),
            "frame_bench_origin_mm": worst(rows, "frame_bench_origin_mm"),
            "frame_bench_axes": worst(rows, "frame_bench_axes"),
            "grid_mismatch": sum(r.get("grid_mismatch", 0) for r in rows),
            "rejected": [r for r in rows if "rejected" in r],
        }
        for group, rows in recomposed.items()
    }
    recomposed_ok = all(
        g["u_rel_l2"] <= LIMIT_U
        and g["chief_opl_mm"] <= LIMIT_OPL_MM
        and g["frame_bench_origin_mm"] <= LIMIT_FRAME_MM
        and g["grid_mismatch"] == 0
        and not g["rejected"]
        for g in recomposed_worst.values()
        if not math.isnan(g["u_rel_l2"])
    )

    if common.quick():
        verdict = "미완료"
    else:
        verdict = "합격" if gating_ok and controls_ok else "사용자 보고"
    summary = (
        f"브리지 재구성: frame {max(c.value for c in criteria if c.name == 'frame'):.1e} mm, "
        f"주광선 OPL {max(c.value for c in criteria if c.name == '주광선 OPL'):.1e} mm, "
        f"복소 u {max(c.value for c in criteria if c.name == '복소 u rel L2'):.1e} (한도 1e-11, 1e-9, 1e-6), "
        f"{ac50['summary']}"
    )
    notes = [
        "규칙 3이 정방향 구간을 복사하므로 판정 행은 거의 복사 시험이다. "
        "재구성 배치(split, entry, reverse, builtin)를 같은 한도로 따로 쟀다"
        f"(판정 밖): {'모두 한도 안' if recomposed_ok else '한도 초과 있음, params.recomposed_worst 참조'}.",
        "행이 자세와 격자를 정하지 않아 강체 자세 4개, 격자 256²(상한 512²)와 512²(상한 2048²), "
        "분석 구간과 input_field를 모두 돌렸다.",
        "규칙 6: 알려진 범위가 없는 면(§3.1의 3w 대체값)에는 구경을 넣지 않는다. "
        "3w는 실제 가장자리가 아니기 때문이다(lead 결정, 2026-11-04).",
        *ac50["notes"],
        "규칙 7 추가: 축 위 발광점의 축 광선이 접힌 경로의 stop 중심을 지나면 앵커를 stop으로 쓴다. "
        "같은 광선인데 조준 잔차가 없다(S-L-B에서 조준은 콜리메이터에 h = 9.6e-10 mm를 남겨 문턱 1e-12에 걸렸다). "
        + RULE7_DECISION,
        "규칙 6 해석: LED의 w는 파이프라인 pilot(원뿔 전체, 3θ·r)이 아니라 1/e² 반경 r·tan θ다. "
        "그래야 5w로 만든 부품에 구경이 안 붙는다(lead 결정, 2026-11-04).",
        "E1h가 찾은 브리지 결함 3건을 고쳤다(params.e1h_findings, 고치기 전 값을 함께 잰다): "
        f"규칙 6이 옮기던 조준점 {e1h_rows['rule6_aperture_first_mm']:.3f} → {e1h_rows['rule6_aim_target_mm']:.1e} mm, "
        f"앵커 stop의 팬 폭 {e1h_rows['anchor_fan_spread_without_enpd_mm']:g} → "
        f"{e1h_rows['anchor_fan_spread_mm']:.2f} mm, "
        f"STOP 없는 파일 {e1h_rows['no_stop_file_with_anchor_mm']:.3f} → {e1h_rows['no_stop_file_mm']:.1e} mm. "
        "E1h 스크립트의 'stop 플래그 제거' 대조 3개는 이 규칙에서 앵커를 만들지 않으므로 다시 심어야 한다.",
        f"장면 {scene_rows['arms']}개 팔의 주광선은 장면 시험의 독립 광선 코드와 일치한다: "
        f"위치 {scene_rows['q_mm']:.1e} mm, 방향 {scene_rows['d']:.1e}, OPL {scene_rows['opl_mm']:.1e} mm. "
        f"장면당 한 점은 run_arm까지 돌렸다({scene_rows['runs']}개 팔).",
    ]
    checked = {
        "rigid_pose": {
            "small": "identity",
            "mid": "ry90, rx180 + 120 mm",
            "large": "rx 33°, ry 47°, rz −112°, |t| = 707 mm",
        },
        "grid": ["256² (상한 512²)", "512² (상한 2048²)"],
        "w0_mm": [1.0, 2.0, 5.0],
        "ac50": ac50["checked"],
        "recomposed": {
            "split": "면마다 별도 요소, 256²",
            "entry": {"dx": 0.3, "dy": -0.2, "tx": 1.0, "ty": -0.5, "tz": 17.0},
            "reverse": "LA1131 w0 1, 3; 45-089 w0 1; AL100200G w0 5",
        },
        "rule6": {
            "r_over_w": [2.5, 3.0, 4.0, 5.0, 6.67, 7.5, 15.0],
            "theta_deg": [0.0, 45.0, 80.0],
            "h_mm": [0.0, 9.0],
        },
        "not_checked": [
            "기울거나 축외인 PARAXIAL (E1g, 패치 전까지 거부)",
            "cyl45 (E1i)",
            "축외 발광점의 주광선 조준이 접힌 경로 깊은 곳의 stop을 지나는 경우 "
            "(축 위 발광점은 S-L-B로 확인, 접히지 않은 경로는 E1h)",
            "거울을 포함한 왕복 경로의 파동 대조 (E1f)",
            "0.6328 µm 밖의 파장",
            "M² ≠ 1",
            "LED·replay (E2)",
        ],
    }
    params = {
        "wl_um": WL,
        "waist_s_mm": WAIST_S,
        "rev": rev,
        "copy_cases": len(copy_rows),
        "copy_warning_differences": [
            {k: r[k] for k in ("file", "pose", "grid", "input", "warn_added", "warn_missing")}
            for r in good
            if r["warn_added"] or r["warn_missing"]
        ],
        "recomposed_worst": recomposed_worst,
        "f35": f35_rows,
        "f36": f36_rows,
        **ac50["params"],
        "scenes_vs_kernel": scene_rows,
        "e1h_findings": e1h_rows,
    }
    common.write_result(
        "E1a",
        verdict,
        summary,
        criteria,
        proposals=proposals,
        negative_controls=negative,
        checked_range=checked,
        params=params,
        notes_ko=notes,
    )
    common.write_detail("E1a", {"copy": copy_rows, "recomposed": recomposed})
    print(summary)
    for c in criteria:
        print(("ok  " if c.passed else "FAIL"), c.name, c.case, c.value, c.op, c.limit)
    for n in negative:
        print(("ok  " if n["ok"] else "FAIL"), n["name"], "|", n["observed"])
    print("recomposed", recomposed_worst)
    print("f35", f35_rows)
    print("f36", f36_rows)
    print(ac50["log"])
    print("scenes", scene_rows)
    print("e1h findings", e1h_rows)


if __name__ == "__main__":
    main()
