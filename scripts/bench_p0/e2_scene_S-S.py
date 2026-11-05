"""E2.S-S.nyquist: what the ``nyquist`` warnings of far S-S are, and whether the grid rule holds there (plan 667, 406).

Lane sheet T3 (p0-e2-ss), the rule after the scene rows: ``k·α_max·dx ≤ π/2``, a violation is a defect in the run. E3's
far S-S replays warned 48-223 times per case with V unaffected. ``e2_samples.py`` is the scene's driver; this script
only answers that question and reads the driver's results for the table. Re-run from a clean checkpoint::

    uv run python scripts/bench_p0/e2_scene_S-S.py --messages  # every emitter at u = 2.5, the rule's M, a2 path
    uv run python scripts/bench_p0/e2_scene_S-S.py --grids     # u = 41.5, three emitters, field n at a fixed window
    uv run python scripts/bench_p0/e2_scene_S-S.py --fields    # one emitter at a time, against the 1024² field
    uv run python scripts/bench_p0/e2_scene_S-S.py --jobs      # the whole job at u = 2.5, against the 1024² field
    uv run python scripts/bench_p0/e2_scene_S-S.py --report    # writes results/E2.S-S.nyquist.json
    uv run python scripts/bench_p0/e2_scene_S-S.py --table noL5  # every case: results/E2.S-S.table-noL5.detail.json
    uv run python scripts/bench_p0/e2_scene_S-S.py --threads   # each final combination once on 4 threads, provisional

``--table`` keeps a protocol's table under a name: ``noL5`` before ``e2_samples.py --adopt-l5`` overwrites a case's
final row, ``withL5`` after it, so that the report can show what L5 bought. Each row also holds that case's ``--l5``
numbers when it has them, with the wrong-J sensitivity.

Each part checkpoints and takes ``common.cpu_slots(1)``; ``--report`` runs whatever part has no checkpoint yet.
``OPTRAY_BENCH_QUICK=1`` is a smoke test of the parts on few emitters and grids, its files elsewhere, and writes no
report. Run ``--report`` after the driver's last step: the warnings the driver's ``surface_op.ray`` runs counted are
what this script's rule must reproduce, and it adds its answer to the driver's ``results/E2.S-S.json``.

What each part can get wrong, so the answer can fail
    ``--messages`` splits the warnings by text. The rule under test: an arm's a2 surface warns when
    ``k·|α_e|·dx + δ > π/2``, ``|α_e|`` the emitter's vector tilt and ``δ`` one small constant of that arm and surface.
    ``--report`` fits ``δ`` here at one frame and predicts the counts of the others, E3's and the driver's: a wrong rule
    misses. ``--grids`` predicts the field size at which they stop, on the same window. ``--fields`` and ``--jobs``
    measure what the flagged replays do to the field, ``U_aU_b*``, ``V`` and ``I``, with grids that break the per-axis
    rule as planted defects: at 512² the error must be below the limits, and the broken grids must be caught.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import sys
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import common
import e2_samples as e2
import numpy as np
from proto import compose as cmp
from proto import fringe_job as fj
from proto import metrics as mt
from proto.bridge import emitter_input
from proto.fringe_job import GridRuleViolation, JobConfig, JobPlan, plan_job, run_scene
from proto.sampling import emitter_points

from optray.contracts.wave_types import NYQUIST_GRADIENT_LIMIT, GridSpec
from optray.wave.propagators.pop4 import lit_phase_step
from tests.data import bench_scenes as bs

EXP = "E2.S-S.nyquist"
REV = "ss-nyq-1"
BRUTE = frozenset({"L2", "L4"})
DET_N = 256  # the far frames' detector (plan line 755); checked again in the driver's det_n ladder
REF_N = 1024
A2_WARNING = re.compile(r"면 (\d+) a2 잔여 위상이 Nyquist 한계를 넘음 \(비 ([0-9.]+)\)")
TILT_NOTE = "replay 입력 기울기"
COUNT_TOL = 0.1  # the rule's counts against the measured ones
V_FLOOR_TOL = mt.V_TOL_REL * mt.V_TOL_FLOOR  # §6.4 at its floor, 0.004: the smallest V error that fails anywhere
LIMIT_I = e2.LIMIT_I
THREADS = 4  # engine/scheduler.py: LANE_THREAD_BUDGET, a timed job's budget
NOTE_MARK = "nyquist 경고:"  # the lines this script adds to the driver's result, replaced on a re-run
L5_MARK = "L5 J 민감도"
DIRECT_MARK = "직접 측정:"


def far_scene(u: float) -> bs.Scene:
    return bs.s_s(bs.d_for_u_um(u, 1.0), far=True)


def steps(scene: bs.Scene, xy: tuple[float, float], dx_mm: float) -> tuple[float, float]:
    """``k·max(|α_x|, |α_y|)·dx``, what the grid sees along one axis; ``k·|α|·dx``, what ``_nyquist_ratio`` reads."""
    k = 2.0 * math.pi / (scene.source.wl_um * 1e-3)
    ax, ay = abs(xy[0]) / bs.COLLIMATOR_F_MM, abs(xy[1]) / bs.COLLIMATOR_F_MM
    return k * max(ax, ay) * dx_mm, k * math.hypot(ax, ay) * dx_mm


@contextlib.contextmanager
def fixed_window(half_mm: float) -> Iterator[None]:
    """``field_grid`` at this half window for every ``n``. The job itself picks its window by the rule, so the same
    window at several ``n`` needs this; the rule is not asked, which is what the planted grids are for."""
    keep = fj.field_grid

    def grid(scene: bs.Scene, na: float, distance_mm: float, n: int, *, allow: bool = False) -> tuple[GridSpec, float]:
        pitch = 2.0 * half_mm / n
        return GridSpec(n=n, preview_n=n, n_max=n, dx_mm=pitch, dy_mm=pitch), bs.input_tilt_phase(scene, pitch)

    fj.field_grid = grid
    try:
        yield
    finally:
        fj.field_grid = keep


def plan_of(scene: bs.Scene, field_n: int, model: str, m: tuple[int, int] | None = (1, 1)) -> JobPlan:
    return plan_job(scene, JobConfig(field_n=field_n, det_n=DET_N, m=m, surface_model=model, promote=False))


def input_of(plan: JobPlan, arm: int, xy: tuple[float, float]):
    a, b = plan.arms[arm], plan.centre_arms[arm]
    return emitter_input(b.path, a.plane, plan.led, plan.scene.source.wl_um, xy, plan.na)[0]


def notes_of(plan: JobPlan, xy: tuple[float, float]) -> list[list[tuple[str, str]]]:
    """Each arm's replay warnings for this emitter, the job's replay and nothing else."""
    out = []
    for k, b in enumerate(plan.centre_arms):
        b.replay(input_of(plan, k, xy))
        out.append(list(b.cache.replay_warnings()))
    return out


def at_detector(plan: JobPlan, xy: tuple[float, float]) -> tuple[list[cmp.ArmAtDetector], list[list[tuple[str, str]]]]:
    arms, notes = [], []
    for k, (a, b) in enumerate(zip(plan.arms, plan.centre_arms, strict=True)):
        out = b.replay(input_of(plan, k, xy))
        notes.append(list(b.cache.replay_warnings()))
        arms.append(cmp.evaluate_arm(cmp.Arm(out, b.opl_mm, a.coeff), plan.det, order=plan.config.order))
    return arms, notes


def parsed(notes: list[tuple[str, str]]) -> dict[str, Any]:
    """One arm's warnings by kind: a2 ratio per surface, the input's tilt note, anything else in full."""
    ratio: dict[str, float] = {}
    tilt, other = 0, []
    for code, text in notes:
        found = A2_WARNING.search(text)
        if found:
            ratio[found.group(1)] = float(found.group(2))
        elif TILT_NOTE in text:
            tilt += 1
        else:
            other.append([code, text])
    return {"a2_ratio": ratio, "tilt_notes": tilt, "other": other}


# --- the parts ---------------------------------------------------------------------------------------------------


def part_messages(ckpt: common.Checkpoint) -> dict[str, Any]:
    """Every emitter of the rule's grid at u = 2.5 through the a2 path at 512²: its warnings, its steps."""
    u = 2.5
    scene = far_scene(u)
    quick = common.quick()
    key = {"rev": REV, "part": "messages", "u": u, "quick": quick}
    found = ckpt.get(key)
    if found is not None:
        return found
    plan = plan_job(scene, JobConfig(field_n=512, det_n=DET_N, surface_model="ray", promote=False))
    mx, my = (3, 3) if quick else plan.m
    dx = float(plan.centre_arms[0].input[0].dx)
    rows = []
    for y_e in emitter_points(scene.source.emitter_mm[1], my):
        for x_e in emitter_points(scene.source.emitter_mm[0], mx):
            xy = (float(x_e), float(y_e))
            if xy == (0.0, 0.0):
                continue
            axis, vector = steps(scene, xy, dx)
            rows.append(
                {"xy": xy, "axis_step": axis, "vector_step": vector, "arms": [parsed(n) for n in notes_of(plan, xy)]}
            )
        print(f"  messages: row y = {y_e:.3f}, {len(rows)} emitters", flush=True)
    corner = (0.5 * scene.source.emitter_mm[0], 0.5 * scene.source.emitter_mm[1])
    measured = {
        "corner_step_lit": lit_phase_step(input_of(plan, 0, corner).u),
        "edge_step_lit": lit_phase_step(input_of(plan, 0, (corner[0], 0.0)).u),
    }
    return ckpt.put(
        key,
        {
            "u": u,
            "m": [mx, my],
            "field_n": 512,
            "dx_mm": dx,
            "field_tilt_rad": plan.field_tilt_rad,
            "origins": [[o.part, o.role] for o in plan.arms[0].path.origin],
            "measured_input": measured,
            "rows": rows,
        },
    )


def part_grids(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    """u = 41.5, the worst frame: three emitters on the a2 path at field n. Prediction: on the job's 512² window the
    corner's warnings stop where its ratio at 512² scaled by 512/n falls to 1, about 656². The job itself keeps that
    window only while its default window breaks the per-axis rule, below about 580²; above it ``field_grid`` widens the
    window, which moves the same stop to about 840²: the ``job`` rows, on the job's own ``field_grid``."""
    scene = far_scene(41.5)
    half = bs.field_half_window_mm(scene)
    edge = 0.5 * scene.source.emitter_mm[0]
    emitters = {"corner": (edge, edge), "edge_x": (edge, 0.0), "edge_y": (0.0, edge)}
    rows = []
    fixed = (512, 640) if common.quick() else (512, 640, 660, 720, 1024)
    job = () if common.quick() else (600, 800, 864)
    for window, n in [*(("fixed", n) for n in fixed), *(("job", n) for n in job)]:
        key = {"rev": REV, "part": "grids", "n": n, "window": window, "half_mm": half}
        found = ckpt.get(key)
        if found is None:
            with fixed_window(half) if window == "fixed" else contextlib.nullcontext():
                plan = plan_of(scene, n, "ray")
            dx = float(plan.centre_arms[0].input[0].dx)
            per = {}
            for name, xy in emitters.items():
                axis, vector = steps(scene, xy, dx)
                per[name] = {"axis_step": axis, "vector_step": vector, "arms": [parsed(w) for w in notes_of(plan, xy)]}
            found = ckpt.put(key, {"n": n, "window": window, "half_mm": 0.5 * n * dx, "dx_mm": dx, "emitters": per})
        rows.append(found)
        corner = json.dumps(found["emitters"]["corner"]["arms"], ensure_ascii=False)
        print(f"  grids {window} n = {n}, half {found['half_mm']:.3f} mm: {corner}", flush=True)
    return rows


def _error_row(at: list[cmp.ArmAtDetector], ref: list[cmp.ArmAtDetector]) -> dict[str, float]:
    total = ref[0].intensity() + ref[1].intensity()
    m, m_ref = cmp.pair_mutual(*at), cmp.pair_mutual(*ref)
    lit = total >= 1e-2 * float(total.max())
    return {
        "i_a": mt.rel_l2(at[0].intensity(), ref[0].intensity()),
        "i_b": mt.rel_l2(at[1].intensity(), ref[1].intensity()),
        "mutual": mt.rel_l2(m, m_ref),
        "v_bound": float(np.max(2.0 * np.abs(m - m_ref)[lit] / total[lit])),
    }


def part_fields(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    """One emitter at a time on the detector, against the 1024² field at the same window: ``U_a``, ``U_b``, ``U_aU_b*``.
    A job's ``Σ_e w_e`` cannot leave more than the worst of these, whatever the phases of the emitters do. Grids below
    512² break the per-axis rule: 384² at 1.86, 256² at 2.78 and 192² at 3.71 rad per pixel, past π."""
    scene = far_scene(41.5)
    half = bs.field_half_window_mm(scene)
    edge = 0.5 * scene.source.emitter_mm[0]
    emitters = {
        "corner": (edge, edge),
        "corner2": (-edge, edge),
        "inner": (0.8 * edge, 0.8 * edge),
        "edge_x": (edge, 0.0),
        "edge_y": (0.0, edge),
        "low": (0.2 * edge, 0.2 * edge),
    }
    quick = common.quick()
    rows: list[dict[str, Any]] = []
    for model in ("straight",) if quick else ("straight", "ray"):
        ref_n = 512 if quick else REF_N
        grids = (256,) if quick else (512, 384, 256, 192)
        key = {"rev": REV, "part": "fields", "model": model, "ref_n": ref_n, "grids": list(grids), "half_mm": half}
        found = ckpt.get(key)
        if found is None:
            with fixed_window(half):
                ref_plan = plan_of(scene, ref_n, model)
            refs = {name: at_detector(ref_plan, xy)[0] for name, xy in emitters.items()}
            out = []
            for n in grids:
                with fixed_window(half):
                    plan = plan_of(scene, n, model)
                dx = float(plan.centre_arms[0].input[0].dx)
                for name, xy in emitters.items():
                    at, notes = at_detector(plan, xy)
                    axis, vector = steps(scene, xy, dx)
                    out.append(
                        {
                            "model": model,
                            "n": n,
                            "emitter": name,
                            "xy": xy,
                            "axis_step": axis,
                            "vector_step": vector,
                            "warnings": [parsed(w) for w in notes],
                            **_error_row(at, refs[name]),
                        }
                    )
                print(f"  fields {model} n = {n}: {json.dumps(out[-1], ensure_ascii=False)[:200]}", flush=True)
            found = ckpt.put(key, {"rows": out})
        rows.extend(found["rows"])
    return rows


def _job_maps(ckpt: common.Checkpoint, scene: bs.Scene, config: JobConfig, tag: str, reference) -> tuple[dict, e2.Maps]:
    key = {"rev": REV, "part": "jobs", "tag": tag, "config": config.key(), "scan": scene.scan}
    path = e2.map_dir("S-S") / f"nyq_{common.param_hash(key)}.npz"
    found = ckpt.get(key)
    if found is not None and path.is_file():
        return found, e2.Maps.load(path)
    result = run_scene(scene, config)
    maps = e2.Maps.of(result)
    maps.save(path)
    row = result.record()
    row["score"] = e2.score(result, scene, reference)
    row["wall_s"] = result.seconds["total"]
    print(f"  jobs {tag}: warnings {row['warnings']} defects {row['defects']} wall {row['wall_s']:.1f}", flush=True)
    return ckpt.put(key, row), maps


def part_jobs(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    """The whole job at u = 2.5, M = the rule's, against the same path at field 1024²: the grid that does not warn.
    Below 512² it runs what the rule refuses, as planted defects, through the job's own ``allow_tilt_violation``."""
    scene = far_scene(2.5)
    reference = e2.reference_maps(scene)
    quick = common.quick()
    config = JobConfig(det_n=DET_N, levels=BRUTE, promote=False, m=(3, 3) if quick else None)
    rows: list[dict[str, Any]] = []
    for model in ("straight",) if quick else ("straight", "ray"):
        base = replace(config, surface_model=model)
        ref_n = 512 if quick else REF_N
        ref_row, ref_maps = _job_maps(ckpt, scene, replace(base, field_n=ref_n), f"{model}_{ref_n}", reference)
        rows.append({"model": model, "n": ref_n, "role": "reference", **_job_summary(ref_row)})
        grids = (256,) if quick else ((512, 384, 256, 192) if model == "straight" else (512,))
        for n in grids:
            planted = n < 512
            run = replace(base, field_n=n, allow_tilt_violation=planted)
            row, maps = _job_maps(ckpt, scene, run, f"{model}_{n}", reference)
            rows.append(
                {
                    "model": model,
                    "n": n,
                    "role": "planted" if planted else "final",
                    "change": e2.change_from(maps, ref_maps),
                    **_job_summary(row),
                }
            )
    refused = None
    try:
        plan_job(scene, JobConfig(field_n=256, det_n=DET_N, m=(1, 1), surface_model="straight"))
    except GridRuleViolation as ex:
        refused = str(ex)
    rows.append({"model": "straight", "n": 256, "role": "rule", "refused": refused})
    return rows


def _job_summary(row: dict[str, Any]) -> dict[str, Any]:
    keep = ("m", "field_tilt_rad", "field_dx_mm", "n_replays", "warnings", "defects", "wall_s", "score")
    return {k: row[k] for k in keep}


# --- the 4-thread pass and the table -------------------------------------------------------------------------------


def part_threads(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    """Each case's final combination once, cold, on a timed job's budget of 4 threads. Provisional: the machine is
    shared and only the lead's drain times anything (``e2_samples.py --timed``)."""
    detail = e2.load_detail("S-S")
    cases = {c.label: c for c in e2.scene_cases("S-S")}
    rows = []
    with common.timed_section() as rec, common.cpu_slots(1):
        for entry in detail["cases"]:
            config = replace(e2.config_from(entry["final"]), workers=THREADS)
            key = {"rev": REV, "part": "threads", "case": entry["label"], "config": config.key(), "workers": THREADS}
            found = ckpt.get(key)
            if found is None:
                with rec.sample():
                    result = run_scene(cases[entry["label"]].scene, config)
                found = ckpt.put(
                    key,
                    {
                        "case": entry["label"],
                        "workers": THREADS,
                        "wall_s": rec.samples_ms[-1] * 1e-3,
                        "seconds": result.seconds,
                        "n_replays": result.n_replays,
                        "m": list(result.m),
                    },
                )
            rows.append(found)
            print(f"  threads {entry['label']}: {found['wall_s']:.1f} s, {found['n_replays']} replays", flush=True)
    return rows


def l5_block(entry: dict[str, Any] | None) -> dict[str, Any] | None:
    """What ``e2_samples.py --l5`` measured on one case: against brute force, against the §6 reference, the wrong J."""
    if entry is None or "refused" in entry:
        return entry
    score = entry["l5_row"]["score"]
    return {
        "passed": entry["passed"],
        "field_n": entry["config"]["field_n"],
        "det_n": entry["config"]["det_n"],
        "i_rel_l2_vs_brute": entry["i_rel_l2"],
        "v_usage_vs_brute": entry["v_usage"],
        "v_pixel_usage_vs_reference": score["v_pixel_usage"],
        "v_area_usage_vs_reference": score["v_area_usage"],
        "i_rel_l2_vs_reference": score["i_rel_l2_ref"],
        "per_emitter_worst_rel_l2": entry["per_emitter_worst_rel_l2"],
        "wall_s_1_thread": entry["l5_row"]["wall_s"],
        "brute_wall_s_1_thread": entry["brute_row"]["wall_s"],
        "seconds_1_thread": entry["l5_row"]["seconds"],
        "j": entry["j"],
        "j_rays": entry["j_rays"],
        "wrong_j": [{k: r[k] for k in ("j_scale", "i_rel_l2", "v_usage", "caught")} for r in entry["wrong_j"]],
        "validity": entry["validity"],
        "validity_outside": entry["validity_outside"],
    }


def _ladder_row(row: dict[str, Any]) -> dict[str, Any]:
    """One rung of the protocol: refused by the tilt rule, a detector judged from the base map, or a job."""
    head = {"factor": row["factor"], "value": row["value"]}
    if "refused" in row:
        return {**head, "refused": row["refused"]}
    if row.get("no_job"):
        return {**head, **{k: row[k] for k in ("det_n", "no_job", "kernel", "change", "other_kernels")}}
    score = row["score"]
    return {
        **head,
        "m": row["m"],
        "det_n": row["det_n"],
        "change": row["change"],
        "v_pixel_usage": score["v_pixel_usage"],
        "v_area_usage": score["v_area_usage"],
        "i_rel_l2_ref": score["i_rel_l2_ref"],
        "wall_s": row["wall_s"],
    }


def case_row(
    case: dict[str, Any], brute: dict[str, Any] | None, timed: dict[str, Any] | None, l5: dict[str, Any] | None
) -> dict[str, Any]:
    """One case of the table: what the protocol chose, how far it is from each §6 limit, what it costs. ``brute_a2`` is
    what ``inverse_aim._nyquist_ratio``'s vector reading counted on the ray path: the straight path has no a2 surface
    and cannot see it, so ``--brute`` is the only run that can."""
    row, score = case["final_row"], case["final_row"]["score"]
    scan = case["scan"]
    a_mm = 1.0 if scan["far"] else 0.2
    u = a_mm * scan["d_um"] * 1e-3 / (bs.LED_UM * 1e-3 * bs.COLLIMATOR_F_MM)
    usage = {"v_area": score["v_area_usage"], "v_pixel": score["v_pixel_usage"], "i": score["i_rel_l2_ref"] / LIMIT_I}
    worst = max(usage.values())
    ladder = [_ladder_row(t) for t in case["table"]]
    return {
        "case": case["label"],
        "u": u,
        "a_mm": a_mm,
        "abs_sinc": abs(math.sin(math.pi * u) / (math.pi * u)) if u > 0.0 else 1.0,
        "field_n": case["final"]["field_n"],
        "det_n": row["det_n"],
        "m": row["m"],
        "levels": case["final"]["levels"],
        "n_replays": row["n_replays"],
        "axis_step": row["field_tilt_rad"],
        "v_area": score["v_area"],
        "v_area_ref": score["v_area_ref"],
        "v_area_ref_1d": score["v_area_ref_1d"],
        "usage": usage,
        "v_pixel_usage_dim": score["v_pixel_usage_dim"],
        "safety_factor": 1.0 / worst if worst > 0.0 else None,
        "wall_s_1_thread": row["wall_s"],
        "seconds_1_thread": row["seconds"],
        "wall_s_4_threads": None if timed is None else timed["wall_s"],
        "brute": None if brute is None else {k: brute[k] for k in ("i_rel_l2", "v_usage", "v_max_err")},
        "brute_a2": None if brute is None else brute["brute_row"]["warnings"],
        "brute_wall_s": None if brute is None else brute["brute_row"]["wall_s"],
        "chosen": case["chosen"],
        "ladder": ladder,
        "det_controls": case.get("det_controls"),
        "l5": l5_block(l5),
    }


def write_table(tag: str, ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    """``results/E2.S-S.table-<tag>.detail.json``: every case, so that a table survives the next run of the protocol
    (the lead wants the one without L5 kept beside the one with it)."""
    detail = e2.load_detail("S-S")
    brute = {b["label"]: b for b in detail["brute"]}
    timed = {t["case"]: t for t in part_threads(ckpt)}
    rows = [
        case_row(c, brute.get(c["label"]), timed.get(c["label"]), detail["l5"].get(c["label"])) for c in detail["cases"]
    ]
    common.write_detail(
        f"E2.S-S.table-{tag}",
        {
            "tag": tag,
            "rows": rows,
            "negatives": detail["negatives"],
            "scans": detail["scans"],
            "direct": detail["direct"],
        },
    )
    return rows


# --- the report ----------------------------------------------------------------------------------------------------


def thresholds(messages: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Per arm and surface, at the map's pitch: the largest ``k|α|dx`` that stayed clean and the smallest that warned.
    ``delta`` is what the a2 ratio adds to the emitter's tilt, the rest of ``π/2`` below their midpoint: the residual
    phase of the paraxial collimator on an exact sphere, ``k·r³/(2f³)·dx``, about 0.03 rad at the window's edge."""
    rows = messages["rows"]
    surfaces = sorted({s for row in rows for arm in row["arms"] for s in arm["a2_ratio"]})
    out: dict[str, dict[str, float]] = {}
    for arm in range(2):
        for surface in surfaces:
            warned = [r["vector_step"] for r in rows if surface in r["arms"][arm]["a2_ratio"]]
            clean = [r["vector_step"] for r in rows if surface not in r["arms"][arm]["a2_ratio"]]
            middle = 0.5 * (max(clean) + min(warned))
            out[f"{arm}:{surface}"] = {
                "clean_max": max(clean),
                "warned_min": min(warned),
                "delta": NYQUIST_GRADIENT_LIMIT - middle,
                "n_warned": len(warned),
            }
    return out


def predicted_warnings(
    a_mm: float, mx: int, my: int, dx_mm: float, table: dict[str, dict[str, float]], dx0: float
) -> int:
    """How many a2 warnings a job's replays give under the rule: one per arm, surface and emitter past the limit. ``δ``
    goes with the pitch, like every phase step; ``dx0`` is the pitch it was fitted at."""
    k = 2.0 * math.pi / (bs.LED_UM * 1e-3)
    xs, ys = emitter_points(a_mm, mx), emitter_points(a_mm, my)
    vector = k * np.hypot(xs[None, :], ys[:, None]) / bs.COLLIMATOR_F_MM * dx_mm
    scale = dx_mm / dx0
    return sum(int(np.count_nonzero(vector + scale * d["delta"] > NYQUIST_GRADIENT_LIMIT)) for d in table.values())


def counts_against_rule(detail: dict[str, Any], table: dict[str, dict[str, float]], dx0: float) -> list[dict[str, Any]]:
    """The rule fitted at u = 2.5, M = 29 × 15 against what other runs counted: E3's replays, in a loop of its own, and
    the driver's brute force. ``fit`` marks the frame the rule came from, which proves nothing."""
    out = []
    seen = set()
    for row in _find_rows(common.read_result("E3") or {}, "replay_warnings"):
        dense = row["dense"]
        label = (row.get("u"), dense["mx"], dense["my"])
        if not row.get("far") or "nyquist" not in dense["replay_warnings"] or label in seen:
            continue
        seen.add(label)
        dx = dense["tilt_rad_per_px"] / (2.0 * math.pi / (bs.LED_UM * 1e-3) * 0.005)
        pred = predicted_warnings(1.0, dense["mx"], dense["my"], dx, table, dx0)
        real = dense["replay_warnings"]["nyquist"]
        out.append(
            {"run": "E3", "case": f"u={row['u']:g}", "m": [dense["mx"], dense["my"]], "measured": real, "rule": pred}
        )
    for row in detail.get("brute", []):
        brute = row["brute_row"]
        a_mm = 1.0 if "far" in row["label"] else 0.2
        pred = predicted_warnings(a_mm, brute["m"][0], brute["m"][1], brute["field_dx_mm"], table, dx0)
        real = brute["warnings"].get("nyquist", 0)
        fit = row["label"] == "d_um=132.5,far=1"
        out.append({"run": "brute", "case": row["label"], "m": brute["m"], "measured": real, "rule": pred, "fit": fit})
    return out


def _find_rows(data: Any, wanted: str) -> list[dict[str, Any]]:
    """Every dictionary below ``data`` that holds ``dense`` with ``wanted``: E3 keeps them deep in its checks."""
    found: list[dict[str, Any]] = []
    if isinstance(data, dict):
        if isinstance(data.get("dense"), dict) and wanted in data["dense"]:
            found.append(data)
        for value in data.values():
            found.extend(_find_rows(value, wanted))
    elif isinstance(data, list):
        for value in data:
            found.extend(_find_rows(value, wanted))
    return found


def _corner_ratio(grid: dict[str, Any]) -> float | None:
    """The corner emitter's largest a2 ratio on this grid; ``None`` when it does not warn."""
    values = [r for arm in grid["emitters"]["corner"]["arms"] for r in arm["a2_ratio"].values()]
    return max(values) if values else None


def _negatives(grids: list[dict], fields: list[dict], jobs: list[dict]) -> list[dict[str, Any]]:
    out = []
    planted = [r for r in jobs if r.get("role") == "planted"]
    caught = [r for r in planted if r["change"]["i_rel_l2"] > LIMIT_I or r["change"]["v_usage"] > 1.0]
    out.append(
        {
            "name": "축별 규칙을 깬 격자로 작업 전체 실행 (u = 2.5)",
            "expected": "π를 넘는 192²에서 |I| 또는 픽셀 V 한도를 넘는다",
            "observed": [
                {"n": r["n"], "axis_step": r["field_tilt_rad"], **r["change"], "warnings": r["warnings"]}
                for r in planted
            ],
            "ok": any(r["n"] == 192 for r in caught),
        }
    )
    at_192 = [r for r in fields if r["n"] == 192]
    past = [r for r in at_192 if r["axis_step"] > math.pi]
    below = [r for r in at_192 if r["axis_step"] <= math.pi]
    out.append(
        {
            "name": "192²에서 벡터 기울기와 축별 기울기가 갈리는 발광점",
            "expected": "축별 > π(벡터 3.71)는 깨지고, 축별 2.97 < π(벡터 4.20)는 깨지지 않는다: 접힘은 축별 기울기를 "
            "따른다",
            "observed": {
                "past_pi": [
                    {k: r[k] for k in ("model", "emitter", "axis_step", "vector_step", "mutual")} for r in past
                ],
                "below_pi": [
                    {k: r[k] for k in ("model", "emitter", "axis_step", "vector_step", "mutual")}
                    for r in below
                    if r["emitter"] == "inner"
                ],
            },
            "ok": bool(past)
            and all(r["mutual"] > LIMIT_I for r in past)
            and all(r["mutual"] <= LIMIT_I for r in below),
        }
    )
    refused = next(r for r in jobs if r.get("role") == "rule")
    out.append(
        {
            "name": "작업이 규칙을 깬 256²를 거부",
            "expected": "GridRuleViolation",
            "observed": refused["refused"],
            "ok": bool(refused["refused"]),
        }
    )
    fixed = {g["n"]: g for g in grids if g["window"] == "fixed"}
    ratio_512, ratio_640 = _corner_ratio(fixed[512]), _corner_ratio(fixed[640])
    out.append(
        {
            "name": "같은 창의 640²: 축별로는 더 여유 있어도 벡터 기울기가 넘으면 경고가 남는다",
            "expected": f"512²의 비 {ratio_512} × 512/640 = {ratio_512 * 512.0 / 640.0:.3f}: 경고가 남는다",
            "observed": ratio_640,
            "ok": ratio_640 is not None and abs(ratio_640 - ratio_512 * 512.0 / 640.0) <= 0.02,
        }
    )
    return out


def _notes(
    messages: dict, grids: list[dict], fields: list[dict], jobs: list[dict], axis: float, corner: float, good: bool
) -> list[str]:
    rows = messages["rows"]
    warned = sum(1 for row in rows for arm in row["arms"] if arm["a2_ratio"])
    total = sum(len(arm["a2_ratio"]) for row in rows for arm in row["arms"])
    other = sum(len(arm["other"]) for row in rows for arm in row["arms"])
    tilt = sum(arm["tilt_notes"] for row in rows for arm in row["arms"])
    table = [f"{g['window']} n = {g['n']}, ±{g['half_mm']:.2f} mm: {_corner_ratio(g)}" for g in grids]
    at = {(r["model"], r["emitter"]): r for r in fields if r["n"] == 512}
    ray_1024 = next(r for r in jobs if r["model"] == "ray" and r["n"] == REF_N)
    straight = {r["n"]: r for r in jobs if r["model"] == "straight" and "wall_s" in r}
    cost = straight[REF_N]["wall_s"] / straight[512]["wall_s"]
    return [
        f"경고의 정체: '면 3', '면 4 a2 잔여 위상이 Nyquist 한계를 넘음'. u = 2.5에서 팔 replay {2 * len(rows)}회 중 "
        f"{warned}회, 경고 {total}개(거울과 BS2, 팔 replay당 2개), 입력 기울기 경고 {tilt}개, 그 밖의 경고 {other}개. "
        "fringe_job의 'nyquist: N replay(s)'는 replay 수가 아니라 경고 수다.",
        "조건은 inverse_aim._nyquist_ratio의 np.hypot(tx, ty) > π/2, 곧 벡터 노름이다. 계획 §6.4와 "
        "bench_scenes.input_tilt_phase의 α_max는 한 축의 a/(2f)다. 그래서 격자 규칙은 이 replay에서 정의대로 "
        f"지켜지고(최대 {axis:.3f} rad), 벡터로 읽으면 모서리에서 넘는다(최대 {corner:.3f} rad).",
        "경고가 난 replay와 나지 않은 replay의 오차: u = 41.5, a2 경로, 512² vs 1024²에서 모서리(경고) U_aU_b* "
        f"{at[('ray', 'corner')]['mutual']:.2e}, 가장자리(경고 없음, 같은 축별 기울기) "
        f"{at[('ray', 'edge_x')]['mutual']:.2e}.",
        "모서리 경고 비, 격자별: "
        + "; ".join(table)
        + f". job 창의 1024²는 경고 {ray_1024['warnings']}, 펼친 경로의 시간은 512²의 {cost:.1f}배(u = 2.5). "
        "같은 창의 720²는 깨끗하지만 job의 field_grid는 창을 넓힌다.",
        "펼친 경로(surface_model=straight)에는 a2 면이 없어 이 경고가 나지 않는다. 경고가 없다는 사실이 벡터 기준을 "
        "지켰다는 뜻은 아니다. --brute의 a2 경로만 이 경고를 볼 수 있고, M1의 a2 경로에서는 사용자가 본다.",
        (
            "lead 결정(2026-11-05): 축별 규칙과 512²를 유지하고 이 경고는 여유 표시로 본다. 표본 격자는 축별로 접힌다. "
            "M1로 넘김: _nyquist_ratio는 벡터 노름으로 경고하고 규칙은 축별이다; a2 경로의 사용자는 대각 발광점에서 이 "
            "표시를 본다. P0에서 src는 그대로다."
            if good
            else "측정이 한도를 넘었다: criteria를 보라. lead의 축별 유지 결정(2026-11-05)은 이 측정을 전제로 했다."
        ),
    ]


def warning_note(per_case: list[dict[str, Any]]) -> str:
    """The per-case line for the driver's result: what only the ray path can count."""
    counts = [
        f"{row['case']}: {'미실행' if row['ray_a2_warnings'] is None else row['ray_a2_warnings'].get('nyquist', 0)}"
        for row in per_case
    ]
    return (
        f"{NOTE_MARK} 사례별 수, inverse_aim._nyquist_ratio의 벡터 읽기, ray 경로 --brute만 볼 수 있다"
        f"(straight 경로에는 a2 면이 없어 0): {'; '.join(counts)}"
    )


def l5_notes(detail: dict[str, Any]) -> list[str]:
    """L5's wrong-J sensitivity, case by case, next to the result: what the comparison catches and what it does not."""
    out = []
    for label, entry in detail["l5"].items():
        if "wrong_j" not in entry:
            continue
        rows = ", ".join(
            f"J×{r['j_scale']:g} |I| {r['i_rel_l2']:.1e} V {r['v_usage']:.2f} {'잡음' if r['caught'] else '못 잡음'}"
            for r in entry["wrong_j"]
        )
        out.append(f"{L5_MARK}, {label}: {rows}; 한 발광점 최악 {entry['per_emitter_worst_rel_l2']:.1e}")
    return out


def direct_notes(detail: dict[str, Any]) -> list[str]:
    """The labels of the driver's direct rows name wavelengths; S-S has one, and its ``n_replays`` shows it."""
    if not detail["direct"]:
        return []
    rows = ", ".join(
        f"{r['label']} {r['field_n']}→{r['det_n']} {r['model']} {r['wall_s']:.1f} s, replay {r['n_replays']}"
        for r in detail["direct"]
    )
    return [f"{DIRECT_MARK} S-S는 단색이라 파장 축이 없다. 두 표시 모두 한 파장으로 돈다(사례 u = 0.5): {rows}"]


def annotate_main(summary: str, notes: list[str], extra: list[str]) -> None:
    """Put this answer in the scene's own result, which is what the report reads. Run after the driver's last step."""
    exp = e2.exp_name("S-S")
    prior = common.read_result(exp)
    if prior is None:
        return
    fields = ("name", "value", "limit", "op", "case", "unit", "note")
    kept = [n for n in prior["notes_ko"] if not n.startswith((NOTE_MARK, L5_MARK, DIRECT_MARK))]
    common.write_result(
        exp,
        prior["verdict"],
        prior["summary_ko"],
        [common.Criterion(**{k: c[k] for k in fields}) for c in prior["criteria"]],
        recovery=prior["recovery"],
        proposals=prior["proposals"],
        negative_controls=prior["negative_controls"],
        checked_range=prior["checked_range"],
        timing=prior["timing"],
        params=prior["params"],
        notes_ko=[*kept, f"{NOTE_MARK} {summary}. 자세한 내용은 {EXP}.json", f"{NOTE_MARK} {notes[1]}", *extra],
    )


def _field_row(row: dict[str, Any]) -> dict[str, Any]:
    """One emitter of ``--fields``, what the claim rests on: corner, edge and planted grids side by side."""
    keep = ("model", "n", "emitter", "axis_step", "vector_step", "i_a", "i_b", "mutual", "v_bound")
    return {**{k: row[k] for k in keep}, "a2_warned": any(arm["a2_ratio"] for arm in row["warnings"])}


def write_report(ckpt: common.Checkpoint) -> None:
    with common.cpu_slots(1):
        messages = part_messages(ckpt)
        grids = part_grids(ckpt)
        fields = part_fields(ckpt)
        jobs = part_jobs(ckpt)
    if common.quick():
        print("quick: the parts ran, no report", flush=True)
        return
    detail = e2.load_detail("S-S")
    table = thresholds(messages)
    counts = counts_against_rule(detail, table, messages["dx_mm"])
    per_case = []
    for case in detail["cases"]:
        final = case["final_row"]
        brute = next((b for b in detail["brute"] if b["label"] == case["label"]), None)
        per_case.append(
            {
                "case": case["label"],
                "field_n": final["config"]["field_n"],
                "field_dx_mm": final["field_dx_mm"],
                "axis_step": final["field_tilt_rad"],
                "corner_step": math.sqrt(2.0) * final["field_tilt_rad"],
                "straight_warnings": final["warnings"],
                "ray_a2_warnings": None if brute is None else brute["brute_row"]["warnings"],
            }
        )
    limit = NYQUIST_GRADIENT_LIMIT
    axis = max(row["axis_step"] for row in per_case)
    corner = max(row["corner_step"] for row in per_case)
    at_512 = [r for r in fields if r["n"] == 512]
    finals = [r for r in jobs if r.get("role") == "final"]
    misses = [abs(c["rule"] - c["measured"]) / max(c["measured"], 1) for c in counts if not c.get("fit")]
    measured_step = messages["measured_input"]["corner_step_lit"]
    criteria = [
        common.Criterion("격자 규칙, 축별 k·α_max·dx", axis, limit, "<=", case="모든 사례의 최종 격자", unit="rad"),
        common.Criterion(
            "모서리 입력의 축별 위상 계단 측정", measured_step, limit, "<=", case="u = 2.5, 512²", unit="rad"
        ),
        common.Criterion(
            "한 발광점 U_aU_b* rel L2, 512² vs 1024²", max(r["mutual"] for r in at_512), LIMIT_I, "<=", case="u = 41.5"
        ),
        common.Criterion(
            "한 발광점 V 오차 상한, 512² vs 1024²",
            max(r["v_bound"] for r in at_512),
            V_FLOOR_TOL,
            "<=",
            case="u = 41.5",
        ),
        common.Criterion(
            "작업 |I| rel L2, 512² vs 1024²",
            max(r["change"]["i_rel_l2"] for r in finals),
            LIMIT_I,
            "<=",
            case="u = 2.5",
        ),
        common.Criterion(
            "작업 픽셀 V 사용률, 512² vs 1024²", max(r["change"]["v_usage"] for r in finals), 1.0, "<=", case="u = 2.5"
        ),
        common.Criterion("경고 수: 규칙 vs 측정", max(misses), COUNT_TOL, "<=", case=f"{len(misses)}개 실행"),
    ]
    negatives = _negatives(grids, fields, jobs)
    holds = axis <= limit
    summary = (
        f"원거리 S-S의 nyquist는 a2 면의 벡터 기울기 경고다. 격자 규칙은 축별로 {axis:.3f} rad ≤ π/2로 "
        f"{'지켜지고' if holds else '깨지고'}, 벡터로 읽으면 모서리에서 {corner:.3f} rad로 넘는다"
    )
    good = all(c.passed for c in criteria) and all(n["ok"] for n in negatives)
    notes = _notes(messages, grids, fields, jobs, axis, corner, good)
    common.write_detail(
        EXP,
        {
            "messages": messages,
            "thresholds": table,
            "grids": grids,
            "fields": fields,
            "jobs": jobs,
            "counts": counts,
            "per_case": per_case,
        },
    )
    common.write_result(
        EXP,
        "합격" if good else "사용자 보고",
        summary,
        criteria,
        negative_controls=negatives,
        checked_range={
            "u": [2.5, 41.5],
            "field_n": [192, 384, 512, 600, 640, 660, 720, 800, 864, 1024],
            "emitter_mm": [1.0, 1.0],
            "models": ["straight", "ray"],
            "not_checked": "작업 전체 비교는 u = 2.5뿐이다. u = 41.5는 한 발광점씩 비교했다. 근거리 128²는 --brute의 "
            "경고 수만 본다",
        },
        params={
            "rev": REV,
            "warning_counts": "ray_a2_warnings: inverse_aim._nyquist_ratio의 벡터 읽기. straight 경로에는 a2 면이 없다",
            "per_case": per_case,
            "thresholds": table,
            "counts": counts,
            "emitters_u_41_5": [_field_row(r) for r in fields],
            "jobs_u_2_5": [{k: v for k, v in r.items() if k != "score"} for r in jobs],
        },
        notes_ko=notes,
    )
    annotate_main(summary, notes, [warning_note(per_case), *l5_notes(detail), *direct_notes(detail)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("messages", "grids", "fields", "jobs", "threads", "report"):
        parser.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--table", metavar="TAG", help="write results/E2.S-S.table-TAG.detail.json")
    args = parser.parse_args(argv)
    ckpt = common.checkpoint(EXP)
    parts = {"messages": part_messages, "grids": part_grids, "fields": part_fields, "jobs": part_jobs}
    for name, part in parts.items():
        if getattr(args, name):
            with common.cpu_slots(1):
                part(ckpt)
    if args.threads:
        part_threads(ckpt)
    if args.table:
        write_table(args.table, ckpt)
    if args.report:
        write_report(ckpt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
