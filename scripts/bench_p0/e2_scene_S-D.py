"""E2 S-D: what only this scene has, beyond the driver; plan lines 687-698, 756, 779; lane sheet T3 (p0-e2-sd).

Run it after the driver, whose ``results/E2.S-D.json`` it adds to::

    uv run python scripts/bench_p0/e2_samples.py --scene S-D --accuracy --negatives --scans --brute --direct
    uv run python scripts/bench_p0/e2_scene_S-D.py                  # every stage; each resumes from checkpoints
    uv run python scripts/bench_p0/e2_scene_S-D.py --stage table    # one stage; the result takes what is there

A re-run of a driver stage rewrites the result without these rows: run this script again after it. ``--timed`` keeps
them. Per-frame tables go to ``results/E2.S-D.extra.detail.json``. ``OPTRAY_BENCH_QUICK=1``: a smoke test, fewer frames.

Stages
    ``table``    The plan's §6.5 table and constants against the dense FT (``references.dispersion_reference``), every
                 value and how far it is. The reference is what the limits judge; the table is reported, not used.
    ``frames``   Plan line 698 "유리 포함 창 걸침 프레임": α = 2 mrad, so ±24 µm over the detector, centred on the job's
                 own window edge (the edge falls on the lit pixels) and on edge + 16.4 µm (S-T's 66 ± 24 µm frame, where
                 it falls on dim ones), both signs, every L, at that L's final combination. V ≤ 0.02 on the lit pixels
                 and per pixel against the reference. The same frames with the cap defect ``spread + 6Δ_FWHM``: F32 and
                 plan line 698 say it shows at L = 10 and not at L = 1, 2. Plus every L at the peak with α = 2 (the
                 driver has α = 2 only at L = 10), and the demodulated V's gate with a planted N_σ.
    ``minus213`` The −213 µm frame of plan lines 698 and 779. It lies outside the window (|−213| > 150.2), so the job's
                 V there is exactly 0 with any sampling: a pass says nothing about N_σ (preamble rule 5). What can fail
                 is the sum with the window off, in the same frame, at the rule's N_σ and at the cap's, and with the
                 window on the frame at −145 µm, just inside it.
    ``wide``     "가짜 봉우리 없음" (F15, F17): V per frame against the dense FT over the whole window and past it, N_σ
                 per frame. The control: N_σ of the peak frame kept over the scan, at its alias.
    ``plant``    The scan estimators of ``--scans``, on planted plates. +1.5 % in (n_g − 1)L at L = 2 (plan line 698:
                 ±2 % lets it pass, the 1 µm limit must not). Fused silica at L = 10: W and V_peak must fail.
    ``lut``      What the job's L3 rule (plan line 284) decides on the glass arm at one envelope node. A flat plate in a
                 collimated beam gives about 0, so the control is S-L-B's lens arm (F26: LA1131 1.8 rad).

Limits are the driver's and plan §6, unchanged. Nothing here is timed: ``--timed`` runs the driver's final combinations,
and the −213 frame among them carries this scene's largest N_σ.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import common
import e2_samples as e2
import numpy as np
from proto import metrics as mt
from proto import references as rf
from proto.fringe_job import JobConfig, plan_job, run_scene
from proto.sampling import Band

from tests.data import bench_scenes as bs
from tests.data.bench_scenes import Scene

REV = "sd-1"  # goes in every checkpoint key, with the driver's
SCORE_REV = "demod2"  # e2_samples.score's v_demod_usage is job vs reference through one estimator: frames scored again
EXP = "E2.S-D"
EXTRA = "E2.S-D.extra"
PREFIX = "S-D: "  # this script's criteria and controls, replaced on a re-run
NOTE_TABLE = "계획 §6.5 표 vs 조밀 FT,"  # and these two, its lines in ``notes_ko``
NOTE_CASE = "S-D 프레임"
LENGTHS = (1.0, 2.0, 5.0, 10.0)
CENTER_UM = bs.LED_UM
FWHM_UM = bs.LED_FWHM_UM
BAND = Band(CENTER_UM, FWHM_UM)
ALPHA_MRAD = 2.0
EDGE_EXTRA_UM = 66.0 - 6.0 * rf.closed_form_fwhm(CENTER_UM, FWHM_UM)  # S-T's frame centre past its own window edge
V_FAR_LIMIT = 0.02  # plan lines 653, 698
FAR_OF_WIDTH = 2.5  # past this many envelope widths from the peak the true V is below 1e-6 of V_peak
PLANT_PEAK = 0.015  # plan line 698: n_g − 1 wrong by +1.5 %
LUT_LIMIT_RAD = 0.05  # plan line 284
PAST_WINDOW_UM = -240.0  # L = 10: past the window, where the rule's own N_σ gives a false V without it
INSIDE_WINDOW_UM = -145.0  # L = 10: inside the window edge, where the cap's alias shows with the window on
DEMOD_PLANT_N = 14  # L = 10, α = 2: its alias at 31.8 µm lands on the lit pixels, the demodulated gate must catch it
L_WIDE_REACH_UM = 40.0  # how far the wide scan goes past the window
L_DIRECT = frozenset({"L1", "L2", "L4"})  # L1 without L3: the window is a mask there, ``no_window`` can lift it

# Plan §6.5, for the report only: Δ_peak (µm), βs², W/W₀, V_peak, full group-delay width (µm, ±4.5 s).
TABLE: dict[float, tuple[float, float, float, float, float]] = {
    1.0: (549.3, 0.592, 1.162, 0.928, 18.0),
    2.0: (1098.5, 1.183, 1.549, 0.803, 36.5),
    5.0: (2746.3, 2.958, 3.123, 0.566, 91.0),
    10.0: (5492.6, 5.917, 6.000, 0.408, 182.4),
}
TABLE_ONE_SIDE_UM = {2.0: 20.1, 10.0: 100.3}  # F32, §6.5
TABLE_N, TABLE_NG, TABLE_D2N = 1.519584, 1.54926, 0.3075


def lengths() -> tuple[float, ...]:
    return (2.0, 10.0) if common.quick() else LENGTHS


def table_peak_um(length: float) -> float:
    """Where ``bench_scenes.s_d`` puts the frame's centre: the plan's n_g, which the reference does not use."""
    return (bs.NG_BK7_530 - 1.0) * length * 1e3


def final_of(label: str, length: float) -> JobConfig:
    """The final combination the driver found for this case."""
    detail = e2.load_detail("S-D")
    entry = next((c for c in detail["cases"] if c["label"] == label), None)
    if entry is None or "final" not in entry:
        if common.quick():
            return e2.quick_config(bs.s_d(length))
        raise SystemExit(f"no final combination for {label}: run e2_samples.py --scene S-D --accuracy first")
    return e2.config_from(entry["final"])


def case_config(length: float) -> JobConfig:
    return final_of(f"L_mm={length:g}", length)


def planned(scene: Scene, config: JobConfig) -> dict[str, float]:
    """What the rules chose for this frame, from a plan on the smallest grids; no sum."""
    plan = plan_job(scene, replace(config, field_n=128, det_n=128))
    frame = plan.frames[(0, 1)]
    return {
        "window_um": frame.window_um,
        "d_spread_um": frame.d_spread_um,
        "d_max_um": frame.d_max_um,
        "raw_um": frame.raw_um,
        "n_sigma_rule": plan.n_sigma_rule,
    }


# --- table ----------------------------------------------------------------------------------------------------------


def group_opd_um(length: float, sigma: np.ndarray) -> np.ndarray:
    """``d/dσ[σ(n − 1)L]`` of the reference's own Sellmeier copy, by a central difference."""
    path = rf.GlassPath(length)
    h = 1e-4
    return ((sigma + h) * path.opl_um(sigma + h) - (sigma - h) * path.opl_um(sigma - h)) / (2.0 * h)


def table_rows() -> list[dict[str, Any]]:
    rows = []
    sigma = np.linspace(BAND.sigma_lo, BAND.sigma_hi, 2001)
    width0 = rf.coherence_fwhm(CENTER_UM, FWHM_UM)
    for length in lengths():
        ref = rf.dispersion_reference(length, CENTER_UM, FWHM_UM)
        peak, bs2, ratio, v_peak, full = TABLE[length]
        group = group_opd_um(length, sigma)
        centre = float(group_opd_um(length, np.array([BAND.sigma0]))[0])
        bs2_closed = math.sqrt(ref.width_ratio_closed**2 - 1.0)
        rows.append(
            {
                "L_mm": length,
                "peak_ref_um": ref.delta_peak_um,
                "peak_table_um": peak,
                "peak_table_minus_ref_um": peak - ref.delta_peak_um,
                "peak_closed_um": ref.delta_peak_closed_um,
                "width_ref_um": ref.width_um,
                "width_table_um": ratio * width0,
                "ratio_ref": ref.width_ratio,
                "ratio_table": ratio,
                "ratio_table_dev": abs(ratio - ref.width_ratio) / ref.width_ratio,
                "ratio_closed": ref.width_ratio_closed,
                "v_ref": ref.v_peak,
                "v_table": v_peak,
                "v_table_dev": abs(v_peak - ref.v_peak) / ref.v_peak,
                "v_closed": ref.v_peak_closed,
                "bs2_closed": bs2_closed,
                "bs2_table": bs2,
                "full_width_ref_um": float(group.max() - group.min()),
                "full_width_table_um": full,
                "one_side_ref_um": float(np.max(np.abs(group - centre))),
                "one_side_table_um": TABLE_ONE_SIDE_UM.get(length),
            }
        )
    return rows


def table_constants() -> dict[str, float]:
    ref = rf.dispersion_reference(1.0, CENTER_UM, FWHM_UM)
    h = 1e-3
    d2n = float((rf.nbk7(CENTER_UM + h) - 2.0 * rf.nbk7(CENTER_UM) + rf.nbk7(CENTER_UM - h)) / (h * h))
    return {
        "n_ref": float(rf.nbk7(CENTER_UM)),
        "n_table": TABLE_N,
        "n_g_ref": ref.group_index,
        "n_g_table": TABLE_NG,
        "d2n_ref_per_um2": d2n,
        "d2n_table_per_um2": TABLE_D2N,
        "fwhm_dense_um": rf.coherence_fwhm(CENTER_UM, FWHM_UM),
        "fwhm_closed_um": rf.closed_form_fwhm(CENTER_UM, FWHM_UM),
    }


# --- frames on the job ----------------------------------------------------------------------------------------------


def frame_row(ckpt: common.Checkpoint, label: str, scene: Scene, config: JobConfig, tag: str) -> dict[str, Any]:
    key = {"rev": [e2.REV, REV], "score": SCORE_REV, "frame": label, "tag": tag, "config": config.key()}
    found = ckpt.get(key)
    if found is None:
        run = e2.run_case(e2.Case(0, label, scene), config, e2.reference_maps(scene))
        found = ckpt.put(key, {"label": label, "tag": tag, **run.row})
    score = found["score"]
    print(
        f"  {label} [{tag}]: N={found['n_sigma']} lit V={score['v_pixel_lit_max']:.2e} "
        f"(ref {score['v_pixel_lit_max_ref']:.2e}) usage={score['v_pixel_usage']:.3f} "
        f"dim={score['v_pixel_usage_dim']:.3f} wall={found['wall_s']:.1f}s",
        flush=True,
    )
    return found


def frames_stage(ckpt: common.Checkpoint) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    for length in lengths():
        config = case_config(length)
        window = planned(bs.s_d(length), config)["window_um"]
        for extra in (0.0, EDGE_EXTRA_UM):
            for sign in (-1.0, 1.0):
                x = sign * (window + extra)
                scene = bs.s_d(length, ALPHA_MRAD, x)
                label = f"L={length:g},x={x:.1f},alpha={ALPHA_MRAD:g}"
                row = frame_row(ckpt, label, scene, config, "rule")
                planted = frame_row(ckpt, label, scene, replace(config, defect="d_max_spread_cap"), "cap")
                rows.append({**row, "kind": "straddle", "L_mm": length, "x_um": x, "edge_extra_um": extra})
                rows.append({**planted, "kind": "straddle_cap", "L_mm": length, "x_um": x, "edge_extra_um": extra})
        label = f"L={length:g},x=0,alpha={ALPHA_MRAD:g}"
        row = frame_row(ckpt, label, bs.s_d(length, ALPHA_MRAD), config, "rule")
        rows.append({**row, "kind": "peak_fringes", "L_mm": length, "x_um": 0.0})
    length = max(lengths())
    fixed = replace(final_of(f"L_mm={length:g},alpha_mrad={ALPHA_MRAD:g}", length), n_sigma=DEMOD_PLANT_N)
    planted = frame_row(ckpt, f"L={length:g},x=0,alpha={ALPHA_MRAD:g}", bs.s_d(length, ALPHA_MRAD), fixed, "fixed N")
    good = next(r for r in rows if r["kind"] == "peak_fringes" and r["L_mm"] == length)
    rows.append({**planted, "kind": "peak_fringes_planted", "L_mm": length, "x_um": 0.0})
    controls.append(
        {
            "name": f"{PREFIX}복조 V, L = {length:g}, α = {ALPHA_MRAD:g} mrad, N = {DEMOD_PLANT_N} 고정",
            "expected": "작업 vs 기준 사용률 > 1",
            "observed": f"N = {DEMOD_PLANT_N}: {planted['score'].get('v_demod_usage', float('nan')):.1f}; 규칙 N = "
            f"{good['n_sigma']}: {good['score']['v_demod_usage']:.3f}, 추정기 자체 편향 "
            f"{good['score']['v_demod_bias_usage']:.2f}",
            "ok": planted["score"].get("v_demod_usage", 0.0) > 1.0,
        }
    )
    for length in lengths():
        at_edge = [r for r in rows if r["kind"] == "straddle_cap" and r["L_mm"] == length and r["edge_extra_um"] == 0.0]
        worst = max(at_edge, key=lambda r: r["score"]["v_pixel_lit_max"])
        v = worst["score"]["v_pixel_lit_max"]
        caught = v > V_FAR_LIMIT or worst["score"]["v_pixel_usage"] > 1.0
        expected_caught = length >= 5.0
        controls.append(
            {
                "name": f"{PREFIX}D_max 상한 spread + 6Δ, L = {length:g}, 창 가장자리",
                "expected": "잡힌다 (F32)" if expected_caught else "안 보인다 (계획 698: L = 1, 2로는 안 보임)",
                "observed": f"밝은 픽셀 V 최대 {v:.4f}, N = {worst['n_sigma']} (규칙 대신), 사용률 "
                f"{worst['score']['v_pixel_usage']:.2f}",
                "ok": bool(caught) if expected_caught else not caught,
            }
        )
    return {"rows": rows, "controls": controls}


def no_window_v(ckpt: common.Checkpoint, scene: Scene, n_sigma: int | None, tag: str) -> dict[str, Any]:
    """The frame's ``mutual`` V with the coherence window lifted: L1 without L3, one build, the sum per σ."""
    config = JobConfig(
        field_n=128,
        det_n=128,
        levels=L_DIRECT,
        n_env=1,
        n_sigma=n_sigma,
        surface_model="straight",
        defect="no_window",
    )
    key = {"rev": [e2.REV, REV], "no_window": tag, "scan": scene.scan, "config": config.key()}
    found = ckpt.get(key)
    if found is None:
        result = run_scene(scene, config)
        maps = e2.Maps.of(result)
        found = ckpt.put(
            key,
            {
                "tag": tag,
                "scan": scene.scan,
                "n_sigma": result.n_sigma,
                "v": mt.v_mutual(maps.mutual, maps.ia, maps.ib),
                "wall_s": result.seconds["total"],
            },
        )
    print(f"  no window [{tag}] {scene.scan}: N={found['n_sigma']} V={found['v']:.5f}", flush=True)
    return found


def minus213_stage(ckpt: common.Checkpoint) -> dict[str, Any]:
    scene = bs.s_d(10.0, opd_offset_um=-213.0)
    plain = JobConfig(surface_model="straight")
    rule = planned(scene, plain)
    cap = planned(scene, replace(plain, defect="d_max_spread_cap"))
    config = case_config(10.0)
    on_rule = frame_row(ckpt, "L=10,x=-213", scene, config, "window on, rule")
    on_cap = frame_row(ckpt, "L=10,x=-213", scene, replace(config, defect="d_max_spread_cap"), "window on, cap")
    inside = bs.s_d(10.0, opd_offset_um=INSIDE_WINDOW_UM)
    inside_label = f"L=10,x={INSIDE_WINDOW_UM:g}"
    inside_rule = frame_row(ckpt, inside_label, inside, config, "window on, rule")
    inside_cap = frame_row(ckpt, inside_label, inside, replace(config, defect="d_max_spread_cap"), "window on, cap")
    off_rule = no_window_v(ckpt, scene, None, "window off, rule")
    off_cap = no_window_v(ckpt, scene, int(cap["n_sigma_rule"]), "window off, cap's N")
    past = no_window_v(ckpt, bs.s_d(10.0, opd_offset_um=PAST_WINDOW_UM), None, "window off, rule")
    true_v = abs(complex(rf.gamma(table_peak_um(10.0) - 213.0, CENTER_UM, FWHM_UM, rf.GlassPath(-10.0))))
    return {
        "rule": rule,
        "cap": cap,
        "window_on_rule": on_rule,
        "window_on_cap": on_cap,
        "inside_rule": inside_rule,
        "inside_cap": inside_cap,
        "window_off_rule": off_rule,
        "window_off_cap": off_cap,
        "window_off_past": past,
        "v_true": true_v,
        "controls": [
            {
                "name": f"{PREFIX}L = 10, {INSIDE_WINDOW_UM:g} µm, 창 켬, 상한의 N_σ",
                "expected": f"V > {V_FAR_LIMIT}: 창 안이라 alias가 그대로 보인다",
                "observed": f"N = {inside_cap['n_sigma']}: V = {inside_cap['score']['v_pixel_lit_max']:.4f}; 규칙 N = "
                f"{inside_rule['n_sigma']}: V = {inside_rule['score']['v_pixel_lit_max']:.2e}",
                "ok": inside_cap["score"]["v_pixel_lit_max"] > V_FAR_LIMIT,
            },
            {
                "name": f"{PREFIX}L = 10, {PAST_WINDOW_UM:g} µm, 창 끔",
                "expected": f"규칙의 N_σ에서도 V > {V_FAR_LIMIT}: 창이 하는 일 (계획 244, F32)",
                "observed": f"N = {past['n_sigma']}: V = {past['v']:.4f}",
                "ok": past["v"] > V_FAR_LIMIT,
            },
            {
                "name": f"{PREFIX}L = 10, −213 µm, 창 켬: 상한 결함은 여기서 안 보인다",
                "expected": f"|−213| > 창 {rule['window_um']:.1f} µm: 표본과 무관하게 V = 0",
                "observed": f"규칙 V {on_rule['score']['v_pixel_lit_max']:.2e}, 상한 결함 V "
                f"{on_cap['score']['v_pixel_lit_max']:.2e}",
                "ok": on_rule["score"]["v_pixel_lit_max"] == 0.0 and on_cap["score"]["v_pixel_lit_max"] == 0.0,
            },
            {
                "name": f"{PREFIX}L = 10, −213 µm, 창 끔, 상한의 N_σ",
                "expected": f"V > {V_FAR_LIMIT}: alias가 군지연 퍼짐 안에 떨어진다",
                "observed": f"N = {off_cap['n_sigma']}: V = {off_cap['v']:.4f}; 규칙 N = {off_rule['n_sigma']}: V = "
                f"{off_rule['v']:.4f}; 참값 {true_v:.1e}",
                "ok": off_cap["v"] > V_FAR_LIMIT,
            },
        ],
    }


def wide_stage(ckpt: common.Checkpoint) -> dict[str, Any]:
    scans: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    for length in lengths():
        ref = rf.dispersion_reference(length, CENTER_UM, FWHM_UM)
        config = e2.scan_config(bs.s_d(length))
        info = planned(bs.s_d(length), config)
        window = info["window_um"]
        table = table_peak_um(length)
        peak_x = ref.delta_peak_um - table
        step = ref.width_um / (2.0 if common.quick() else 4.0)
        count = math.ceil((window + L_WIDE_REACH_UM) / step)
        offsets = np.arange(-count, count + 1) * step
        glass = rf.GlassPath(-length)
        rows = []
        for x in offsets:
            scene = bs.s_d(length, opd_offset_um=float(x))
            key = {"rev": [e2.REV, REV], "wide": length, "x": float(x), "config": config.key()}
            found = ckpt.get(key)
            if found is None:
                result = run_scene(scene, config)
                maps = e2.Maps.of(result)
                found = ckpt.put(
                    key,
                    {
                        "x_um": float(x),
                        "v": mt.v_mutual(maps.mutual, maps.ia, maps.ib),
                        "n_sigma": result.n_sigma,
                        "v_ref": abs(complex(rf.gamma(table + float(x), CENTER_UM, FWHM_UM, glass))),
                        "wall_s": result.seconds["total"],
                    },
                )
            rows.append(found)
        v = np.array([r["v"] for r in rows])
        v_ref = np.array([r["v_ref"] for r in rows])
        xs = np.array([r["x_um"] for r in rows])
        usage = np.abs(v - v_ref) / (0.02 * np.maximum(v_ref, 0.2))
        far = np.abs(xs - peak_x) > FAR_OF_WIDTH * ref.width_um
        top = int(np.argmax(v))
        scan = {
            "L_mm": length,
            "window_um": window,
            "step_um": step,
            "n_frames": int(xs.size),
            "x_um": xs.tolist(),
            "v": v.tolist(),
            "v_ref": v_ref.tolist(),
            "n_sigma": [r["n_sigma"] for r in rows],
            "usage_max": float(usage.max()),
            "usage_at_um": float(xs[int(np.argmax(usage))]),
            "v_far_max": float(v[far].max()),
            "v_far_at_um": float(xs[far][int(np.argmax(v[far]))]),
            "top_at_um": float(xs[top]),
            "peak_x_um": peak_x,
            "top_miss_um": abs(float(xs[top]) - peak_x),
        }
        scans.append(scan)
        print(
            f"  wide L={length:g}: {xs.size} frames, usage {scan['usage_max']:.3f} at {scan['usage_at_um']:.1f}, far V "
            f"{scan['v_far_max']:.2e} at {scan['v_far_at_um']:.1f}, top at {scan['top_at_um']:.2f} (peak "
            f"{peak_x:.2f}), N {min(scan['n_sigma'])}..{max(scan['n_sigma'])}",
            flush=True,
        )

        # N_σ of the peak frame kept over the scan: its alias stands where the rule's own N_σ has grown.
        n_peak = int(info["n_sigma_rule"])
        alias = (n_peak - 1) / (BAND.sigma_hi - BAND.sigma_lo)
        fixed = replace(config, n_sigma=n_peak)
        values = {}
        for sign in (-1.0, 1.0):
            x = peak_x + sign * alias
            scene = bs.s_d(length, opd_offset_um=float(x))
            key = {"rev": [e2.REV, REV], "fixed_n": length, "x": float(x), "config": fixed.key()}
            found = ckpt.get(key)
            if found is None:
                maps = e2.Maps.of(run_scene(scene, fixed))
                found = ckpt.put(key, {"x_um": float(x), "v": mt.v_mutual(maps.mutual, maps.ia, maps.ib)})
            values[sign] = found
        fake = max(values.values(), key=lambda r: r["v"])
        inside = alias + abs(peak_x) <= window
        controls.append(
            {
                "name": f"{PREFIX}L = {length:g}, 봉우리 프레임의 N = {n_peak} 고정",
                "expected": f"alias {alias:.1f} µm에 가짜 봉우리 (F15, F17). 창 {window:.1f} µm",
                "observed": f"x = {fake['x_um']:.1f} µm: V = {fake['v']:.3f}, 참 V_peak {ref.v_peak:.3f}; 다른 쪽 "
                f"{min(r['v'] for r in values.values()):.3f}",
                "ok": bool(fake["v"] >= 0.5 * ref.v_peak) if inside else bool(fake["v"] <= V_FAR_LIMIT),
            }
        )
    return {"scans": scans, "controls": controls}


def plate_scene(length: float, x_um: float, *, factor: float = 1.0, glass: str = "N-BK7") -> Scene:
    """``bs.s_d`` with the plate changed and nothing else: a defect the frame does not know about."""
    scene = bs.s_d(length, opd_offset_um=x_um)
    parts = tuple(
        replace(p, params={**p.params, "thickness_mm": p.params["thickness_mm"] * factor, "glass": glass})
        if p.id == "P"
        else p
        for p in scene.parts
    )
    return replace(scene, parts=parts)


def estimators(
    ckpt: common.Checkpoint, tag: str, length: float, make: Callable[[float], Scene], centre: float, half: float
) -> dict[str, Any]:
    """The driver's S-D scan estimators on a planted plate, against the N-BK7 reference."""
    ref = rf.dispersion_reference(length, CENTER_UM, FWHM_UM)
    points = 11 if common.quick() else 41
    config = e2.scan_config(bs.s_d(length))
    key = {"rev": [e2.REV, REV], "plant": tag, "L": length, "points": points, "config": config.key()}
    found = ckpt.get(key)
    if found is None:
        offsets = centre + np.linspace(-half, half, points)
        values = []
        for x in offsets:
            maps = e2.Maps.of(run_scene(make(float(x)), config))
            values.append(mt.v_mutual(maps.mutual, maps.ia, maps.ib))
        values = np.array(values)
        k = int(np.argmax(values))
        a, b, c = values[max(k - 1, 0)], values[k], values[min(k + 1, values.size - 1)]
        top = float(offsets[k])
        if 0 < k < values.size - 1:
            top += 0.5 * float(a - c) / float(a - 2.0 * b + c) * float(offsets[1] - offsets[0])
        peak = table_peak_um(length) + top
        width = mt.fwhm(offsets, values)
        v_peak = float(values.max())
        found = ckpt.put(
            key,
            {
                "tag": tag,
                "L_mm": length,
                "delta_peak_um": peak,
                "delta_peak_ref_um": ref.delta_peak_um,
                "peak_abs_um": abs(peak - ref.delta_peak_um),
                "peak_rel": abs(peak - ref.delta_peak_um) / ref.delta_peak_um,
                "width_um": width,
                "width_ref_um": ref.width_um,
                "width_dev": abs(width - ref.width_um) / ref.width_um,
                "v_peak": v_peak,
                "v_peak_ref": ref.v_peak,
                "v_peak_dev": abs(v_peak - ref.v_peak) / ref.v_peak,
            },
        )
    return found


def plant_stage(ckpt: common.Checkpoint) -> dict[str, Any]:
    ref2 = rf.dispersion_reference(2.0, CENTER_UM, FWHM_UM)
    thick = estimators(
        ckpt,
        "plate +1.5 %",
        2.0,
        lambda x: plate_scene(2.0, x, factor=1.0 + PLANT_PEAK),
        PLANT_PEAK * table_peak_um(2.0),
        3.0 * ref2.width_um,
    )
    ref10 = rf.dispersion_reference(10.0, CENTER_UM, FWHM_UM)
    probe = plate_scene(10.0, 0.0, glass="F_SILICA")
    balance = -plan_job(probe, JobConfig(field_n=128, det_n=128, surface_model="straight")).frames[(0, 1)].d_g_um
    silica = estimators(
        ckpt,
        "plate F_SILICA",
        10.0,
        lambda x: plate_scene(10.0, x, glass="F_SILICA"),
        balance,
        1.5 * ref10.width_um,
    )
    return {
        "thick": thick,
        "silica": silica,
        "silica_balance_um": balance,
        "controls": [
            {
                "name": f"{PREFIX}판 +1.5 %, L = 2: (n_g − 1)L이 1.5 % 틀림",
                "expected": "±2 %는 통과, 봉우리 ≤ 1 µm에서 탈락 (계획 698)",
                "observed": f"봉우리 {thick['peak_abs_um']:.2f} µm ({100.0 * thick['peak_rel']:.2f} %), 폭 편차 "
                f"{100.0 * thick['width_dev']:.2f} %, V_peak 편차 {100.0 * thick['v_peak_dev']:.2f} %",
                "ok": thick["peak_abs_um"] > e2.PEAK_ABS_UM and thick["peak_rel"] <= 0.02,
            },
            {
                "name": f"{PREFIX}판 유리 F_SILICA, L = 10",
                "expected": "W, V_peak ±2 %에서 탈락",
                "observed": f"폭 {silica['width_um']:.2f} µm vs {silica['width_ref_um']:.2f}, V_peak "
                f"{silica['v_peak']:.3f} vs {silica['v_peak_ref']:.3f}",
                "ok": silica["width_dev"] > 0.02 and silica["v_peak_dev"] > 0.02,
            },
        ],
    }


def lut_row(ckpt: common.Checkpoint, label: str, scene: Scene, field_n: int) -> dict[str, Any]:
    """What the job's L3 rule (plan line 284, ``JobConfig.l3_rule``) decides for this frame at one envelope node."""
    config = JobConfig(
        field_n=field_n, det_n=field_n, levels=e2.LEVELS_POINT, n_env=1, l3_rule=True, surface_model="straight"
    )
    key = {"rev": [e2.REV, REV], "lut": label, "config": config.key()}
    found = ckpt.get(key)
    if found is None:
        found = ckpt.put(key, {"label": label, **plan_job(scene, config).lut_rule})
    print(f"  L3 rule {label}: {found}", flush=True)
    return found


def lut_stage(ckpt: common.Checkpoint) -> dict[str, Any]:
    rows = []
    for length in lengths():
        rows.append(lut_row(ckpt, f"L={length:g}", bs.s_d(length), 128))
        rows.append(lut_row(ckpt, f"L={length:g},alpha=2", bs.s_d(length, ALPHA_MRAD), 128))
    control = lut_row(ckpt, "S-L-B", e2.scene_cases("S-L-B")[0].scene, 256)
    return {
        "rows": rows,
        "control": control,
        "controls": [
            {
                "name": f"{PREFIX}L3 규칙, 렌즈 팔 S-L-B",
                "expected": "노드 1개에서 0.05 rad를 넘는다 (F26)",
                "observed": f"노드 1개 {control['excursion_given_rad']:.3f} rad, 규칙의 답 {control['decision']}, "
                f"N_env {control['n_env']}",
                "ok": control["excursion_given_rad"] > LUT_LIMIT_RAD,
            }
        ],
    }


# --- the result -----------------------------------------------------------------------------------------------------


def rows_of(rows: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [r for r in rows if r["kind"] == kind]


def criteria_of(extra: dict[str, Any]) -> list[common.Criterion]:
    out: list[common.Criterion] = []
    if extra.get("frames"):
        straddle = rows_of(extra["frames"]["rows"], "straddle")
        worst = max(straddle, key=lambda r: r["score"]["v_pixel_lit_max"])
        out.append(
            common.Criterion(
                f"{PREFIX}유리 창 걸침, 밝은 픽셀 V",
                worst["score"]["v_pixel_lit_max"],
                V_FAR_LIMIT,
                "<=",
                case=worst["label"],
            )
        )
        worst = max(straddle, key=lambda r: r["score"]["v_pixel_usage"])
        out.append(
            common.Criterion(
                f"{PREFIX}유리 창 걸침, 픽셀 V 사용률", worst["score"]["v_pixel_usage"], 1.0, "<=", case=worst["label"]
            )
        )
        fringes = rows_of(extra["frames"]["rows"], "peak_fringes")
        if fringes:
            worst = max(fringes, key=lambda r: r["score"]["v_pixel_usage"])
            out.append(
                common.Criterion(
                    f"{PREFIX}무늬 프레임, 픽셀 V 사용률",
                    worst["score"]["v_pixel_usage"],
                    1.0,
                    "<=",
                    case=worst["label"],
                )
            )
            for key, limit, title in (("fringe_period_dev", 0.01, "간격 편차"), ("v_demod_usage", 1.0, "복조 V")):
                worst = max(fringes, key=lambda r: r["score"][key])
                value = worst["score"][key]
                out.append(common.Criterion(f"{PREFIX}무늬 프레임 {title}", value, limit, "<=", case=worst["label"]))
    if extra.get("lut"):
        worst = max(extra["lut"]["rows"], key=lambda r: r["excursion_given_rad"])
        out.append(
            common.Criterion(
                f"{PREFIX}L3 규칙, 노드 1개 (계획 284)",
                worst["excursion_given_rad"],
                LUT_LIMIT_RAD,
                "<=",
                case=worst["label"],
                unit="rad",
            )
        )
    if extra.get("wide"):
        for scan in extra["wide"]["scans"]:
            case = f"L={scan['L_mm']:g}"
            out.append(common.Criterion(f"{PREFIX}넓은 스캔 V 사용률", scan["usage_max"], 1.0, "<=", case=case))
            out.append(common.Criterion(f"{PREFIX}봉우리 밖 V", scan["v_far_max"], V_FAR_LIMIT, "<=", case=case))
            out.append(
                common.Criterion(
                    f"{PREFIX}스캔 최대의 위치",
                    scan["top_miss_um"],
                    scan["step_um"],
                    "<=",
                    case=case,
                    unit="µm",
                    note="한계는 스캔 간격",
                )
            )
    return out


def controls_of(extra: dict[str, Any]) -> list[dict[str, Any]]:
    parts = ("frames", "minus213", "wide", "plant", "lut")
    return [c for part in parts for c in (extra.get(part) or {}).get("controls", [])]


def case_notes() -> list[str]:
    """Every case in one line: the minimum the protocol found, what it used of the §6 limits, the first rung it lost."""
    notes = []
    detail = e2.load_detail("S-D")
    for case in detail["cases"]:
        row, score = case["final_row"], case["final_row"]["score"]
        lost = [
            f"{r['factor']} = {r['value']:g}: |I| {r['change']['i_rel_l2']:.1e}, V 사용률 {r['change']['v_usage']:.2f}"
            for r in case["table"]
            if "change" in r and not e2.passes_quarter(r["change"])
        ]
        grids = f"필드 {case['final']['field_n']}, 검출 {row['det_n']}, N_env {row['n_nodes']}, N_σ {row['n_sigma']}"
        rule = row.get("lut_rule") or {}
        grids += f", L3 규칙 {rule.get('decision')} ({rule.get('excursion_given_rad', float('nan')):.1e} rad)"
        margin = f"V 사용률 {score['v_pixel_usage']:.4f}, 세기 rel L2 {score['i_rel_l2_ref']:.2e}"
        ladder = "; ".join(lost) or "없음 (바닥까지 통과)"
        detector = "; ".join(
            f"{r['value']}²: |I| {r['change']['i_rel_l2']:.1e}, V {r['change']['v_usage']:.3f}, "
            f"면적 {r['change']['area_usage']:.3f}"
            for r in case["table"]
            if r["factor"] == "det_n"
        )
        notes.append(
            f"{NOTE_CASE} {case['label']}: {grids}. 조밀 기준 대비 {margin}; 잠정 {row['wall_s']:.2f} s. "
            f"검출 행 {detector}. 탈락한 사다리: {ladder}"
        )
    if detail["direct"]:
        notes.append(
            f"{NOTE_CASE} --direct: S-D는 점 발광이라 225×3×2, 45×21×2가 실제로는 1×3×2, 1×21×2다 (replay 0회). "
            "발광점 합의 직접 측정은 S-TS lane의 몫이다."
        )
    return notes


def minus213_note(minus: dict[str, Any]) -> str:
    on_n = f"규칙 N = {minus['window_on_rule']['n_sigma']}, 상한 N = {minus['window_on_cap']['n_sigma']}"
    off = f"규칙 V {minus['window_off_rule']['v']:.4f}, 상한의 N V {minus['window_off_cap']['v']:.4f}"
    rule_v = minus["inside_rule"]["score"]["v_pixel_lit_max"]
    cap_v = minus["inside_cap"]["score"]["v_pixel_lit_max"]
    usage_off = minus["window_off_rule"]["v"] / float(mt.v_tolerance(0.0))
    return (
        f"{NOTE_CASE} 계획 698, 779의 −213 µm: 창 {minus['rule']['window_um']:.2f} µm 밖이라 창을 켜면 어떤 표본에서도 "
        f"V = 0 ({on_n} 모두). 표본을 시험하는 프레임이 아니다. 창을 끄면 {off}, 참값 {minus['v_true']:.1e}. "
        f"창을 켜고 상한이 보이는 프레임은 {INSIDE_WINDOW_UM:g} µm: 규칙 V {rule_v:.1e}, 상한 V {cap_v:.3f}. "
        f"창을 끈 규칙의 픽셀 허용치 사용률 {usage_off:.2f}가 1을 넘는 뜻: 규칙의 N_σ는 D_max 상한 2·spread + 6Δ로 창 "
        f"안만 보장하고(F32), 그 밖은 창이 0으로 둔다는 전제다. 작업에는 창이 항상 있어 결함은 아니고, 창이 없으면 안 "
        f"된다는 증거다. {PAST_WINDOW_UM:g} µm에서 창을 끄면 V {minus['window_off_past']['v']:.3f}."
    )


def notes_of(extra: dict[str, Any]) -> list[str]:
    notes = case_notes()
    if extra.get("minus213"):
        notes.append(minus213_note(extra["minus213"]))
    for row in extra.get("table") or []:
        notes.append(
            f"{NOTE_TABLE} L = {row['L_mm']:g}: Δ_peak {row['peak_table_um']} − "
            f"{row['peak_ref_um']:.3f} = {row['peak_table_minus_ref_um']:+.3f} µm, W/W₀ {row['ratio_table']} vs "
            f"{row['ratio_ref']:.3f}, V_peak {row['v_table']} vs {row['v_ref']:.4f}, 군지연 전체 폭 "
            f"{row['full_width_table_um']} vs {row['full_width_ref_um']:.1f} µm"
        )
    return notes


def write(extra: dict[str, Any]) -> None:
    common.write_detail(EXTRA, extra)
    prior = common.read_result(EXP)
    if prior is None:
        raise SystemExit("no results/E2.S-D.json: run e2_samples.py --scene S-D first")
    fields = ("name", "value", "limit", "op", "case", "unit", "note")
    criteria = [
        common.Criterion(**{k: c[k] for k in fields}) for c in prior["criteria"] if not c["name"].startswith(PREFIX)
    ]
    controls = [c for c in prior["negative_controls"] if not c["name"].startswith(PREFIX)]
    notes = [n for n in prior.get("notes_ko", []) if not n.startswith((NOTE_TABLE, NOTE_CASE))]
    checked = {k: v for k, v in prior.get("checked_range", {}).items() if k != "extra"}
    checked["extra"] = {
        "L_mm": list(lengths()),
        "window_frames": "x = ±창, ±(창 + 16.4) µm, α = 2 mrad",
        "wide_scan": f"α = 0, |x| ≤ 창 + {L_WIDE_REACH_UM:g} µm, 간격 W/4",
        "not_checked": "L > 10 mm, N-BK7 말고 다른 판 유리의 기준(F_SILICA는 음성 대조만), 비수직 입사",
    }
    timing = prior["timing"]
    if not timing.get("official") and not timing.get(
        "samples_ms"
    ):  # a first --negatives leaves the driver's list empty
        walls = [c["wall_s"] for c in prior["params"]["cases"] if c.get("wall_s") is not None]
        timing = {"official": False, "samples_ms": [1e3 * w for w in walls], "note": "단일 스레드, 잠정"}
    common.write_result(
        EXP,
        prior["verdict"],
        prior["summary_ko"],
        criteria + criteria_of(extra),
        recovery=prior.get("recovery", []),
        proposals=prior.get("proposals", {}),
        negative_controls=controls + controls_of(extra),
        checked_range=checked,
        timing=timing,
        params=prior.get("params", {}),
        notes_ko=notes + notes_of(extra),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("table", "frames", "minus213", "wide", "plant", "lut"))
    args = parser.parse_args(argv)
    path = common.results_dir() / f"{EXTRA}.detail.json"
    extra: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    ckpt = common.checkpoint(EXTRA)
    if args.stage in (None, "table"):
        extra["table"] = table_rows()
        extra["constants"] = table_constants()
    stages = {
        "frames": frames_stage,
        "minus213": minus213_stage,
        "wide": wide_stage,
        "plant": plant_stage,
        "lut": lut_stage,
    }
    if args.stage != "table":
        with common.cpu_slots(1):
            for name, stage in stages.items():
                if args.stage in (None, name):
                    print(f"[{name}]", flush=True)
                    extra[name] = stage(ckpt)
                    common.write_detail(EXTRA, extra)
    write(extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
