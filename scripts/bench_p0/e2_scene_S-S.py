"""E2.S-S.nyquist: what the ``nyquist`` warnings of far S-S are, and whether the grid rule holds there (plan 667, 406).

Lane sheet T3 (p0-e2-ss), the rule after the scene rows: ``k·α_max·dx ≤ π/2``, a violation is a defect in the run. E3's
far S-S replays warned 48-223 times per case with V unaffected. ``e2_samples.py`` is the scene's driver; this script
only answers that question and reads the driver's results for the table. Re-run from a clean checkpoint::

    uv run python scripts/bench_p0/e2_scene_S-S.py --messages  # every emitter at u = 2.5, the rule's M, a2 path
    uv run python scripts/bench_p0/e2_scene_S-S.py --grids     # u = 41.5, three emitters, field n at a fixed window
    uv run python scripts/bench_p0/e2_scene_S-S.py --fields    # one emitter at a time, against the 1024² field
    uv run python scripts/bench_p0/e2_scene_S-S.py --jobs      # the whole job at u = 2.5, against the 1024² field
    uv run python scripts/bench_p0/e2_scene_S-S.py --report    # writes results/E2.S-S.nyquist.json

Each part checkpoints and takes ``common.cpu_slots(1)``; ``--report`` runs whatever part has no checkpoint yet.
``OPTRAY_BENCH_QUICK=1`` is a smoke test of the parts on few emitters and grids, its files elsewhere, and writes no
report. Run ``--report`` after the driver's ``--brute``: the warnings the driver's ``surface_op.ray`` runs counted are
what this script's rule must reproduce.

What each part can get wrong, so the answer can fail
    ``--messages`` splits the warnings by text. The rule under test: an arm's a2 surface warns when
    ``k·|α_e|·dx + δ > π/2``, ``|α_e|`` the emitter's vector tilt and ``δ`` one small constant of that arm and surface.
    ``--report`` fits ``δ`` here and predicts the counts of the other frames, E3's and the driver's: a wrong rule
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


# --- the report ----------------------------------------------------------------------------------------------------


def _delta_table(messages: dict[str, Any]) -> dict[str, dict[str, float]]:
    """``δ = ratio·π/2 − k|α|dx`` per arm and surface, from the warned replays: what the a2 ratio adds to the emitter's
    tilt (the residual phase of the paraxial collimator on an exact sphere, ``k·r³/(2f³)·dx``)."""
    samples: dict[str, list[float]] = {}
    for row in messages["rows"]:
        for arm, data in enumerate(row["arms"]):
            for surface, ratio in data["a2_ratio"].items():
                samples.setdefault(f"{arm}:{surface}", []).append(ratio * NYQUIST_GRADIENT_LIMIT - row["vector_step"])
    return {
        key: {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}
        for key, v in samples.items()
    }


def predicted_warnings(
    a_mm: float, mx: int, my: int, dx_mm: float, deltas: dict[str, dict[str, float]], dx0: float
) -> int:
    """How many a2 warnings a job's replays give under the rule: one per arm, surface and emitter past the limit. ``δ``
    goes with the pitch, like every phase step; ``dx0`` is the pitch it was fitted at."""
    k = 2.0 * math.pi / (bs.LED_UM * 1e-3)
    xs, ys = emitter_points(a_mm, mx), emitter_points(a_mm, my)
    vector = k * np.hypot(xs[None, :], ys[:, None]) / bs.COLLIMATOR_F_MM * dx_mm
    scale = dx_mm / dx0
    return sum(int(np.count_nonzero(vector + scale * d["median"] > NYQUIST_GRADIENT_LIMIT)) for d in deltas.values())


def counts_against_rule(
    detail: dict[str, Any], deltas: dict[str, dict[str, float]], dx0: float
) -> list[dict[str, Any]]:
    """The rule fitted at u = 2.5 against what other runs counted: E3's replays (its own loop), the driver's brute."""
    out = []
    seen = set()
    for row in _find_rows(common.read_result("E3") or {}, "replay_warnings"):
        dense = row["dense"]
        label = (row.get("u"), dense["mx"], dense["my"])
        if not row.get("far") or "nyquist" not in dense["replay_warnings"] or label in seen:
            continue
        seen.add(label)
        dx = dense["tilt_rad_per_px"] / (2.0 * math.pi / (bs.LED_UM * 1e-3) * 0.005)
        pred = predicted_warnings(1.0, dense["mx"], dense["my"], dx, deltas, dx0)
        real = dense["replay_warnings"]["nyquist"]
        out.append({"run": "E3", "u": row["u"], "m": [dense["mx"], dense["my"]], "measured": real, "rule": pred})
    for row in detail.get("brute", []):
        brute = row["brute_row"]
        a_mm = 1.0 if "far" in row["label"] else 0.2
        pred = predicted_warnings(a_mm, brute["m"][0], brute["m"][1], brute["field_dx_mm"], deltas, dx0)
        real = brute["warnings"].get("nyquist", 0)
        out.append({"run": "brute", "case": row["label"], "m": brute["m"], "measured": real, "rule": pred})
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


def write_report() -> None:
    ckpt = common.checkpoint(EXP)
    with common.cpu_slots(1):
        messages = part_messages(ckpt)
        grids = part_grids(ckpt)
        fields = part_fields(ckpt)
        jobs = part_jobs(ckpt)
    if common.quick():
        print("quick: the parts ran, no report", flush=True)
        return
    detail = e2.load_detail("S-S")
    deltas = _delta_table(messages)
    counts = counts_against_rule(detail, deltas, messages["dx_mm"])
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
                "final_warnings": final["warnings"],
                "brute_warnings": None if brute is None else brute["brute_row"]["warnings"],
            }
        )
    limit = NYQUIST_GRADIENT_LIMIT
    worst_axis = max((row["axis_step"] for row in per_case), default=float("nan"))
    worst_corner = max((row["corner_step"] for row in per_case), default=float("nan"))
    at_512 = [r for r in fields if r["n"] == 512]
    worst_field = max(r["mutual"] for r in at_512)
    worst_bound = max(r["v_bound"] for r in at_512)
    finals = [r for r in jobs if r.get("role") == "final"]
    worst_job_i = max(r["change"]["i_rel_l2"] for r in finals)
    worst_job_v = max(r["change"]["v_usage"] for r in finals)
    criteria = [
        common.Criterion(
            "격자 규칙, 축별 k·α_max·dx (bench_scenes)", worst_axis, limit, "<=", case="모든 사례", unit="rad"
        ),
        common.Criterion(
            "한 발광점 U_aU_b* rel L2, 512² vs 1024²", worst_field, LIMIT_I, "<=", case="u = 41.5, 두 경로"
        ),
        common.Criterion(
            "한 발광점 V 오차 상한, 512² vs 1024²", worst_bound, V_FLOOR_TOL, "<=", case="u = 41.5, 두 경로"
        ),
        common.Criterion("작업 전체 |I| rel L2, 512² vs 1024²", worst_job_i, LIMIT_I, "<=", case="u = 2.5"),
        common.Criterion("작업 전체 픽셀 V 사용률, 512² vs 1024²", worst_job_v, 1.0, "<=", case="u = 2.5"),
    ]
    misses = [abs(c["rule"] - c["measured"]) / max(c["measured"], 1) for c in counts]
    if misses:
        criteria.append(
            common.Criterion(
                "경고 수: 규칙 vs 측정 (E3, 브루트)", max(misses), COUNT_TOL, "<=", case=f"{len(misses)}개 실행"
            )
        )
    negatives = _negatives(grids, fields, jobs)
    summary = (
        f"원거리 S-S의 nyquist는 a2 면의 벡터 기울기 경고: 축별 {worst_axis:.3f} rad ≤ π/2로 격자 규칙은 지켜지고, "
        f"모서리 발광점 {worst_corner:.3f} rad만 넘는다"
    )
    common.write_detail(
        EXP,
        {
            "messages": messages,
            "deltas": deltas,
            "grids": grids,
            "fields": fields,
            "jobs": jobs,
            "counts": counts,
            "per_case": per_case,
        },
    )
    common.write_result(
        EXP,
        "사용자 보고",
        summary,
        criteria,
        negative_controls=negatives,
        checked_range={
            "u": [2.5, 41.5],
            "field_n": [192, 384, 512, 640, 660, 720, 1024],
            "emitter_mm": [1.0, 1.0],
            "models": ["straight", "ray"],
            "not_checked": "직접 작업 비교는 u = 2.5뿐이다. u = 41.5는 한 발광점씩 비교했고, 합은 그 최악값으로 묶인다",
        },
        params={"rev": REV, "per_case": per_case, "deltas": deltas, "counts": counts, "finals": finals},
        notes_ko=_notes(messages, grids, worst_axis, worst_corner),
    )


def _negatives(grids: list[dict], fields: list[dict], jobs: list[dict]) -> list[dict[str, Any]]:
    out = []
    planted = [r for r in jobs if r.get("role") == "planted"]
    worst = max(planted, key=lambda r: r["change"]["i_rel_l2"])
    caught = worst["change"]["i_rel_l2"] > LIMIT_I or worst["change"]["v_usage"] > 1.0
    out.append(
        {
            "name": "축별 규칙을 깬 격자로 작업 전체 실행",
            "expected": "|I| 또는 픽셀 V 한도를 넘는다",
            "observed": [
                {"n": r["n"], "axis_step": r["field_tilt_rad"], **r["change"], "warnings": r["warnings"]}
                for r in planted
            ],
            "ok": bool(caught),
        }
    )
    planted_fields = [r for r in fields if r["n"] < 512]
    worst_field = max(planted_fields, key=lambda r: r["mutual"])
    out.append(
        {
            "name": "축별 규칙을 깬 격자로 한 발광점 비교",
            "expected": f"U_aU_b* rel L2 > {LIMIT_I} 또는 V 오차 상한 > {V_FLOOR_TOL}",
            "observed": {k: worst_field[k] for k in ("model", "n", "emitter", "axis_step", "mutual", "v_bound")},
            "ok": bool(worst_field["mutual"] > LIMIT_I or worst_field["v_bound"] > V_FLOOR_TOL),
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
    corner = {g["n"]: g["emitters"]["corner"]["arms"] for g in grids}
    scale = 512.0 / 640.0
    ratio_512 = max(r for arm in corner[512] for r in arm["a2_ratio"].values())
    fires_640 = any(arm["a2_ratio"] for arm in corner.get(640, []))
    out.append(
        {
            "name": "같은 창의 640²: 축별 규칙은 더 여유 있지만 벡터 기울기로는 아직 넘는다",
            "expected": f"512²의 비 {ratio_512:.2f} × 512/640 = {ratio_512 * scale:.2f} > 1이므로 경고가 남는다",
            "observed": corner.get(640),
            "ok": bool(fires_640),
        }
    )
    return out


def _notes(messages: dict, grids: list[dict], worst_axis: float, worst_corner: float) -> list[str]:
    n_replays = 2 * len(messages["rows"])
    warned = sum(1 for row in messages["rows"] for arm in row["arms"] if arm["a2_ratio"])
    total = sum(len(arm["a2_ratio"]) for row in messages["rows"] for arm in row["arms"])
    other = [o for row in messages["rows"] for arm in row["arms"] for o in arm["other"]]
    tilt = sum(arm["tilt_notes"] for row in messages["rows"] for arm in row["arms"])
    clean = [g["n"] for g in grids if not any(a["a2_ratio"] for a in g["emitters"]["corner"]["arms"])]
    return [
        f"u = 2.5: 팔 replay {n_replays}회 중 {warned}회가 a2 경고, 경고 {total}개(거울과 BS2, 팔 replay당 2개), "
        f"입력 기울기 경고 {tilt}개, 그 밖의 경고 {len(other)}개. fringe_job의 'nyquist: N replay(s)'는 replay 수가 "
        "아니라 경고 수다.",
        "경고 조건은 inverse_aim._nyquist_ratio의 np.hypot(tx, ty) > π/2, 곧 벡터 노름이다. 계획 §6.4와 "
        "bench_scenes.input_tilt_phase의 α_max는 한 축의 a/(2f)다. 두 정의가 다르므로 격자 규칙은 이 replay에서 "
        f"정의대로 지켜지고(최대 {worst_axis:.3f} rad), 벡터로 읽으면 모서리에서 어긋난다(최대 {worst_corner:.3f} rad)",
        f"같은 창에서 모서리 경고가 없는 필드 n: {clean}. job의 field_grid는 n ≥ 580에서 더 넓은 기본 창을 고르므로 "
        "벡터 기준을 작업에서 지키려면 약 840² 이상이 필요하다(해당 n은 이 스크립트가 재지 않았고 식으로 계산).",
        "펼친 경로(surface_model=straight)에는 a2 면이 없어 이 경고가 나지 않는다. 경고가 없다는 사실이 벡터 기준을 "
        "지켰다는 뜻은 아니다.",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("messages", "grids", "fields", "jobs", "report"):
        parser.add_argument(f"--{name}", action="store_true")
    args = parser.parse_args(argv)
    ckpt = common.checkpoint(EXP)
    parts = {"messages": part_messages, "grids": part_grids, "fields": part_fields, "jobs": part_jobs}
    for name, part in parts.items():
        if getattr(args, name):
            with common.cpu_slots(1):
                part(ckpt)
    if args.report:
        write_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
