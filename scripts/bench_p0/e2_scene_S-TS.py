"""E2 S-TS: what only this scene has, beyond the driver; plan lines 669-685, 761, 778; lane sheet T3 (p0-e2-sts).

Run it after the driver, whose ``results/E2.S-TS.json`` it adds to::

    uv run python scripts/bench_p0/e2_samples.py --scene S-TS --accuracy --negatives --scans --brute --direct
    uv run python scripts/bench_p0/e2_scene_S-TS.py                  # every stage; each resumes from checkpoints
    uv run python scripts/bench_p0/e2_scene_S-TS.py --stage table    # one stage; the result takes what is there

A re-run of a driver stage rewrites the result without these rows: run this script again after it. ``--timed`` keeps
them. Per-frame tables go to ``results/E2.S-TS.extra.detail.json``. ``OPTRAY_BENCH_QUICK=1``: a smoke test, one frame
per stage.

Stages
    ``rule``    Plan line 685 prints M from ``max(15, ⌈13√u⌉)``; line 257 and the code have ``⌈18√u⌉``. Those samples of
                the §6.4b integral, 1-D and no job: what the plan's M and the code's M miss by against the dense
                integral, and the smallest M that holds, so the rule's margin along the emitter is a number.
    ``table``   The whole §6.4b table at one setting, the largest final combination any driver case took, M and N_σ
                from the rules at each frame. The driver's five frames chose the grids; these 35 only have to hold
                them. Area V against both the 2-D dense reference and the plan's 1-D integral, V per pixel, intensity.
                The plan's printed table is reported beside the integral, not used.
    ``window``  S-TS's own window frames: the emitters' τ_ab (±1.39 µm at d = 1391 µm) puts the edge of the coherence
                window across the emitters. True V is 0 there, so what can fail is an alias: planted N = 21 at the OPD
                where its alias lands, against the rule's N_σ on the same frame.
    ``plant``   Plan line 666's defects on this scene, with fixed M at u = M, M = 3, no beam shift; and a job whose
                frame differs from its reference's by a shear or an OPD the tolerance must not pass.
    ``l1``      Plain L1 (τ left out) on each driver case at its final combination: whether L1′, the recovery the
                verdict names, was needed there. The driver's own control has it only at d = 3000 µm.
    ``four``    The 4-step of plan line 645 two ways. The driver's first frames, Δ − kλ/4 (usage 1.87, 1.35 against
                ``mutual`` at Δ), sit on the envelope's slope with their mean at Δ − 3λ/8, so the report can show that
                bias; the dense integral gets the same number with no job. Centred frames, Δ ∓ λ/8, ∓ 3λ/8, are what is
                judged. The control: a phase step of π/4 instead of π/2.
    ``det``     What a coarser detector really loses. The driver's ``det_n`` rows read 0 by construction: they compare
                only the coarse grid's pixels, and a pixel is computed the same on any grid. Here the base map is
                sampled at n², brought back to the base grid by a cubic spline and compared there (I, V per pixel), with
                area V from the coarse sum: no job. The control: n = 16 must fail.
    ``bits``    sha256 of the three maps at each driver case's final combination, under the code of this commit. Run it
                on two commits and the note says whether a bit moved (``--label`` names a checkout with no git). The
                control: one more emitter along x must change the hash.

Limits are the driver's and plan §6, unchanged. Nothing here is timed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import replace
from typing import Any

import common
import e2_samples as e2
import numpy as np
from proto import metrics as mt
from proto import references as rf
from proto.fringe_job import JobConfig, run_scene
from proto.sampling import Band, emitter_points, spectrum_nodes, window_half_width
from scipy import ndimage

from tests.data import bench_scenes as bs
from tests.data.bench_scenes import Scene, delta_t_for_opd_mm

REV = "sts-1"  # goes in every checkpoint key, with the driver's
SCENE = "S-TS"
EXP = "E2.S-TS"
EXTRA = "E2.S-TS.extra"
PREFIX = "S-TS: "  # this script's criteria and controls, replaced on a re-run
NOTE_PREFIX = "S-TS 추가: "
A_MM = 0.2
F_MM = 100.0
CENTER_UM = bs.LED_UM
FWHM_UM = bs.LED_FWHM_UM
BAND = Band(CENTER_UM, FWHM_UM)
QUICK_REF_N = 32  # a smoke test's reference grid
FIXED_N = 21  # F17a's fixed N_σ
U_EQUALS_M = 5.0
FOUR_FRAMES = ((133.0, 4.0), (400.0, 4.0))  # the driver's two 4-step frames
FOUR_N = 256  # the driver's 4-step grids
QUICK_FOUR_N = 128
DRIVER_STEPS = (0.0, 1.0, 2.0, 3.0)
CENTRED_STEPS = (-1.5, -0.5, 0.5, 1.5)
DENSE_EMITTERS = 2001
DET_CONTROL = 16  # far too coarse for a beam of w = 2 mm on ±8 mm
DET_GRIDS = (512, 256, 128, DET_CONTROL)

# Plan §6.4b, for the report only: V(Δ, d), Δ = 0, 2, 4, 8, 16 µm.
TABLE_OPD_UM = (0.0, 2.0, 4.0, 8.0, 16.0)
TABLE: dict[float, tuple[float, float, float, float, float]] = {
    0.0: (1.0000, 0.8496, 0.5222, 0.0769, 0.0001),
    66.0: (0.9009, 0.7655, 0.4707, 0.0694, 0.0001),
    133.0: (0.6338, 0.5388, 0.3319, 0.0493, 0.0000),
    265.0: (0.0000, 0.0116, 0.0143, 0.0042, 0.0000),
    400.0: (0.2094, 0.1784, 0.1105, 0.0168, 0.0000),
    663.0: (0.1250, 0.1069, 0.0669, 0.0105, 0.0000),
    1391.0: (0.0395, 0.0350, 0.0241, 0.0051, 0.0000),
}
# Plan line 685: (d, Δ, M, N, error); line 685 prints no M or N for what it takes from the sample before it.
PLAN_685 = (
    (0.0, 4.0, 15, 13, 0.00000),
    (133.0, 4.0, 15, 13, 0.00061),
    (400.0, 4.0, 17, 13, 0.00144),
    (1391.0, 0.0, 32, 13, 0.00184),
)


def frame(d_um: float, opd_um: float) -> Scene:
    return bs.s_ts(d_um, delta_t_for_opd_mm(opd_um, d_um))


def reference_of(scene: Scene) -> rf.ReferenceMaps:
    return e2.reference_maps(scene, n=QUICK_REF_N if common.quick() else e2.REF_N)


def sweep_config() -> JobConfig:
    """One setting for every frame: the largest grids and N_env any driver case's final took."""
    finals = [e2.config_from(c["final"]) for c in e2.load_detail(SCENE)["cases"] if "final" in c]
    if not finals:
        if common.quick():
            return e2.quick_config(bs.s_ts())
        raise SystemExit("no final combination: run e2_samples.py --scene S-TS --accuracy first")
    built = any(c.n_env is None for c in finals)
    largest = max(finals, key=lambda c: (c.n_env is None, c.n_env or 0))
    return replace(
        largest,
        field_n=max(c.field_n for c in finals),
        det_n=max(c.det_n for c in finals),
        n_env=None if built else max(c.n_env for c in finals),
    )


def measure(job: Scene, config: JobConfig, ref_scene: Scene | None = None) -> dict[str, Any]:
    """One job and every §6 quantity, against the reference of ``ref_scene`` (the job's own frame by default)."""
    against = ref_scene or job
    result = run_scene(job, config)
    s = e2.score(result, against, reference_of(against))
    return {
        "m": list(result.m),
        "n_sigma": result.n_sigma,
        "n_nodes": result.n_nodes,
        "wall_s": result.seconds["total"],
        "defects": list(result.defects),
        "warnings": result.warnings,
        "v_area_usage_1d": abs(s["v_area"] - s["v_area_ref_1d"]) / float(mt.v_tolerance(s["v_area_ref_1d"])),
        **s,
    }


def _ckpt_row(ckpt: common.Checkpoint, stage: str, label: dict[str, Any], config: JobConfig, make) -> dict[str, Any]:
    key = {"rev": REV, "driver": e2.REV, "stage": stage, **label, "config": config.key()}
    found = ckpt.get(key)
    if found is not None:
        return found
    row = ckpt.put(key, {**label, **make()})
    print(f"  {stage} {label}: {_line(row)}", flush=True)
    return row


def _line(row: dict[str, Any]) -> str:
    return (
        f"m={row.get('m')} N={row.get('n_sigma')} V={row.get('v_area', float('nan')):.4f} "
        f"ref={row.get('v_area_ref', float('nan')):.4f} use={row.get('v_area_usage', float('nan')):.3f} "
        f"pix={row.get('v_pixel_usage', float('nan')):.3f} I={row.get('i_rel_l2_ref', float('nan')):.2e} "
        f"wall={row.get('wall_s', float('nan')):.1f}s"
    )


def sampled_v(d_um: float, opd_um: float, m: int, n: int) -> float:
    """The §6.4b integral on ``m`` emitter midpoints and the job's ``n`` σ nodes."""
    alpha = emitter_points(A_MM / F_MM, m)
    nodes = spectrum_nodes(BAND, n=n)
    path = opd_um * np.cos(alpha) + d_um * np.sin(alpha)
    return abs(complex(np.mean(np.exp(2j * np.pi * np.outer(path, nodes.sigma)) @ nodes.weight)))


def rule_stage(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    rows = []
    for d_um, opd_um, plan_m, plan_n, plan_err in PLAN_685[: 1 if common.quick() else None]:
        key = {"rev": REV, "driver": e2.REV, "stage": "rule", "d": d_um, "opd": opd_um}
        found = ckpt.get(key)
        if found is None:
            (m_code, _), info = e2.rule_of(frame(d_um, opd_um))
            n_code = info["n_sigma_rule"]
            u = info["rule"]["x"]["u"]
            dense = rf.v_shear(d_um, opd_um, A_MM, F_MM, CENTER_UM, FWHM_UM)
            tolerance = float(mt.v_tolerance(dense))
            m_min = m_code
            while m_min > 1 and abs(sampled_v(d_um, opd_um, m_min - 1, n_code) - dense) <= tolerance:
                m_min -= 1
            found = ckpt.put(
                key,
                {
                    "d_um": d_um,
                    "opd_um": opd_um,
                    "u_lam0": A_MM * d_um / (CENTER_UM * F_MM),
                    "u_lam_min": u,
                    "m_plan": plan_m,
                    "m_13_sqrt_u": max(15, math.ceil(13.0 * math.sqrt(u))),
                    "m_code": m_code,
                    "n_plan": plan_n,
                    "n_code": n_code,
                    "err_plan": plan_err,
                    "err_at_plan_m": abs(sampled_v(d_um, opd_um, plan_m, plan_n) - dense),
                    "err_at_code_m": abs(sampled_v(d_um, opd_um, m_code, n_code) - dense),
                    "tolerance": tolerance,
                    "dense": dense,
                    "m_min_1d": m_min,
                },
            )
        print(f"  rule {found}", flush=True)
        rows.append(found)
    return rows


def table_stage(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    config = sweep_config()
    rows = []
    cells = [(d, k) for d in TABLE for k in range(len(TABLE_OPD_UM))]
    for d_um, k in cells[: 1 if common.quick() else None]:
        opd_um = TABLE_OPD_UM[k]
        row = _ckpt_row(
            ckpt,
            "table",
            {"d_um": d_um, "opd_um": opd_um},
            config,
            lambda d=d_um, o=opd_um: measure(frame(d, o), config),
        )
        rows.append({**row, "table": TABLE[d_um][k], "table_minus_dense": TABLE[d_um][k] - row["v_area_ref_1d"]})
    return rows


def window_stage(ckpt: common.Checkpoint) -> dict[str, Any]:
    config = sweep_config()
    edge = window_half_width(BAND)
    alias = (FIXED_N - 1) / (BAND.sigma_hi - BAND.sigma_lo)
    frames = [(1391.0, edge), (1391.0, edge - 1.0), (1391.0, edge + 1.0), (1391.0, alias), (133.0, alias)]
    rows = []
    for d_um, opd_um in frames[: 1 if common.quick() else None]:
        rows.append(
            _ckpt_row(
                ckpt,
                "window",
                {"d_um": d_um, "opd_um": opd_um},
                config,
                lambda d=d_um, o=opd_um: measure(frame(d, o), config),
            )
        )
    planted = replace(config, n_sigma=FIXED_N)
    control = _ckpt_row(
        ckpt,
        "window-alias",
        {"d_um": 133.0, "opd_um": alias},
        planted,
        lambda: measure(frame(133.0, alias), planted),
    )
    return {"edge_um": edge, "alias_um": alias, "rows": rows, "alias_control": control}


def plant_stage(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    config = sweep_config()
    u5_um = bs.d_for_u_um(U_EQUALS_M, A_MM)
    m5, m3 = replace(config, m=(5, 3)), replace(config, m=(3, 3))
    still = replace(config, defect="no_beam_shift")
    runs: list[tuple[str, str, Scene, JobConfig, Scene | None]] = [
        (f"고정 M = 5, u = {U_EQUALS_M:g}", "V ≈ 1, 참값 ≈ 0 (plan 666)", frame(u5_um, 0.0), m5, None),
        ("M = 3, d = 400, Δ = 4", "V 또는 세기에서 탈락", frame(400.0, 4.0), m3, None),
        ("M = 3, d = 1391, Δ = 0", "V 또는 세기에서 탈락", frame(1391.0, 0.0), m3, None),
        ("빔 이동 끔, d = 1391, Δ = 0", "픽셀 V 또는 세기에서 탈락 (F41)", frame(1391.0, 0.0), still, None),
        ("OPD +0.5 µm, d = 133, Δ = 4", "면적 V에서 탈락", frame(133.0, 4.5), config, frame(133.0, 4.0)),
        ("전단 +5 µm, d = 133, Δ = 4", "면적 V에서 탈락", frame(138.0, 4.0), config, frame(133.0, 4.0)),
    ]
    rows = []
    for name, expected, job, planted, ref_scene in runs[: 1 if common.quick() else None]:
        row = _ckpt_row(
            ckpt,
            "plant",
            {"name": name, "expected": expected},
            planted,
            lambda j=job, p=planted, r=ref_scene: measure(j, p, r),
        )
        rows.append(row)
    return rows


def l1_stage(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    detail = {c["label"]: c for c in e2.load_detail(SCENE)["cases"] if "final" in c}
    rows = []
    for case in e2.scene_cases(SCENE)[: 1 if common.quick() else None]:
        entry = detail.get(case.label)
        final = e2.config_from(entry["final"]) if entry else e2.quick_config(case.scene)
        if final.n_env is None:
            continue
        plain = replace(final, levels=e2.LEVELS_POINT)
        row = _ckpt_row(
            ckpt, "l1", {"label": case.label, "n_env": final.n_env}, plain, lambda s=case.scene, p=plain: measure(s, p)
        )
        rows.append(row)
    return rows


def _dense_gamma(d_um: float, opd_um: float) -> complex:
    """§6.4b's integral before its magnitude, on the plan's own quadrature density (``references.v_shear``)."""
    alpha = emitter_points(A_MM / F_MM, DENSE_EMITTERS)
    path = opd_um * np.cos(alpha) + d_um * np.sin(alpha)
    sigma, weight = rf.dense_spectrum(CENTER_UM, FWHM_UM)
    total = 0.0 + 0.0j
    for start in range(0, DENSE_EMITTERS, 512):
        total += complex(np.sum(np.exp(2j * np.pi * np.outer(path[start : start + 512], sigma)) @ weight))
    return total / DENSE_EMITTERS


def four_row(d_um: float, opd_um: float, title: str, steps: tuple[float, ...], step_um: float) -> dict[str, Any]:
    """Four frames at ``Δ_t + k·step_um`` over the whole map, as ``e2_samples.scans_of`` sums them, and the same four by
    the dense integral: the OPD moves by ``−2·k·step_um``, the map holds the beams' overlap."""
    size = QUICK_FOUR_N if common.quick() else FOUR_N
    config = replace(e2.scan_config(bs.s_ts(d_um)), field_n=size, det_n=size)
    base = delta_t_for_opd_mm(opd_um, d_um)
    centre = e2.Maps.of(run_scene(frame(d_um, opd_um), config))
    value = mt.v_mutual(centre.mutual, centre.ia, centre.ib)
    images = [
        float(np.sum(e2.Maps.of(run_scene(bs.s_ts(d_um, base + k * step_um * 1e-3), config)).intensity)) for k in steps
    ]
    four = float(mt.four_step(*images).v)
    w_mm = bs.s_ts(d_um).source.w_mm
    overlap = math.exp(-((d_um * 1e-3) ** 2) / (2.0 * w_mm * w_mm))
    dense = [1.0 + overlap * _dense_gamma(d_um, opd_um - 2.0 * k * step_um).real for k in steps]
    return {
        "frames": title,
        "d_um": d_um,
        "opd_um": opd_um,
        "steps": list(steps),
        "step_um": step_um,
        "v_four_step": four,
        "v_mutual": value,
        "usage": abs(four - value) / float(mt.v_tolerance(value)),
        "v_four_dense": float(mt.four_step(*dense).v),
        "v_mutual_dense": overlap * abs(_dense_gamma(d_um, opd_um)),
    }


def four_stage(ckpt: common.Checkpoint) -> dict[str, Any]:
    step = CENTER_UM / 8.0  # Δ_t moves λ/8: OPD and arm phase step π/2
    rows = []
    for d_um, opd_um in FOUR_FRAMES[: 1 if common.quick() else None]:
        for title, steps in (("driver", DRIVER_STEPS), ("centred", CENTRED_STEPS)):
            key = {"rev": REV, "driver": e2.REV, "stage": "four", "d": d_um, "opd": opd_um, "frames": title}
            found = ckpt.get(key)
            if found is None:
                found = ckpt.put(key, four_row(d_um, opd_um, title, steps, step))
            print(f"  four {found}", flush=True)
            rows.append(found)
    d_um, opd_um = FOUR_FRAMES[0]
    key = {"rev": REV, "driver": e2.REV, "stage": "four-control", "d": d_um, "opd": opd_um}
    control = ckpt.get(key)
    if control is None:
        control = ckpt.put(key, four_row(d_um, opd_um, "control", CENTRED_STEPS, step / 2.0))
    print(f"  four control {control}", flush=True)
    return {"rows": rows, "control": control}


def _upsampled(maps: e2.Maps, n: int) -> e2.Maps:
    """``maps`` on a grid of ``n``, by a cubic spline through its pixels (coarse pixel ``i`` is ``i·s`` here). The last
    ``s − 1`` rows and columns have no coarse pixel past them: the map is dark there, the spline holds its edge."""
    s = n // maps.n
    axis = np.arange(n) / s
    grid = np.meshgrid(axis, axis, indexing="ij")

    def up(values: np.ndarray) -> np.ndarray:
        return ndimage.map_coordinates(values, grid, order=3, mode="nearest")

    return e2.Maps(up(maps.ia), up(maps.ib), up(maps.mutual.real) + 1j * up(maps.mutual.imag), n)


def det_stage(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    rows = []
    for case in e2.scene_cases(SCENE)[: 1 if common.quick() else None]:
        rule_m, info = e2.rule_of(case.scene)
        base = e2.base_config(case.scene, rule_m)
        path = e2.map_dir(SCENE) / f"{common.param_hash(e2._key(case.scene, case.label, base, 'base'))}.npz"
        if not path.is_file():
            print(f"  det {case.label}: no base map at {path.name}", flush=True)
            continue
        fine = e2.Maps.load(path)
        model = rf.UnfoldedScene(case.scene)
        d_mm = model.shear_opd_um()[0] * 1e-3
        w_mm = case.scene.source.w_mm
        v_fine = mt.v_area(fine.mutual, fine.ia, fine.ib, shear_mm=d_mm, w_mm=w_mm)
        for n in DET_GRIDS:
            key = {"rev": REV, "driver": e2.REV, "stage": "det", "label": case.label, "n": n, "base": fine.n}
            found = ckpt.get(key)
            if found is None:
                coarse = fine.at(n)
                back = _upsampled(coarse, fine.n)
                compare = mt.compare_v_pixels(back.v_map, fine.v_map, fine.intensity)
                v_coarse = mt.v_area(coarse.mutual, coarse.ia, coarse.ib, shear_mm=d_mm, w_mm=w_mm)
                found = ckpt.put(
                    key,
                    {
                        "label": case.label,
                        "n": n,
                        "i_rel_l2": mt.rel_l2(back.intensity, fine.intensity),
                        "v_usage": compare.max_usage,
                        "v_area": v_coarse,
                        "v_area_base": v_fine,
                        "v_area_usage": abs(v_coarse - v_fine) / float(mt.v_tolerance(v_fine)),
                        "px_per_fringe_256": info["nyquist_px_per_fringe"],
                    },
                )
            print(f"  det {found}", flush=True)
            rows.append(found)
    return rows


def _map_hash(config: JobConfig, scene: Scene) -> str:
    maps = e2.Maps.of(run_scene(scene, config))
    digest = hashlib.sha256()
    for part in (maps.ia, maps.ib, maps.mutual):
        digest.update(np.asarray(part).tobytes())
    return digest.hexdigest()


def bits_stage(previous: dict[str, Any], label: str | None) -> dict[str, Any]:
    if label is None:
        label = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=common.REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    detail = {c["label"]: c for c in e2.load_detail(SCENE)["cases"] if "final" in c}
    hashes: dict[str, str] = {}
    for case in e2.scene_cases(SCENE)[: 1 if common.quick() else None]:
        entry = detail.get(case.label)
        final = e2.config_from(entry["final"]) if entry else e2.quick_config(case.scene)
        hashes[case.label] = _map_hash(final, case.scene)
        print(f"  bits {label} {case.label}: {hashes[case.label][:16]}", flush=True)
        if "control" not in previous:
            m = run_scene(case.scene, final).m
            moved = _map_hash(replace(final, m=(m[0] + 1, m[1])), case.scene)
            previous = {**previous, "control": {"case": case.label, "differs": moved != hashes[case.label]}}
    return {**previous, label: hashes}


def _caught(row: dict[str, Any]) -> bool:
    return (
        row["v_area_usage"] > 1.0
        or row["v_pixel_usage"] > 1.0
        or row["v_pixel_usage_dim"] > 1.0
        or row["i_rel_l2_ref"] > e2.LIMIT_I
    )


def _observed(row: dict[str, Any]) -> str:
    return (
        f"면적 V {row['v_area']:.4f} (기준 {row['v_area_ref']:.4f}, 사용률 {row['v_area_usage']:.2f}), "
        f"픽셀 V 사용률 {row['v_pixel_usage']:.2f}, 세기 rel L2 {row['i_rel_l2_ref']:.2e}"
    )


def criteria_of(extra: dict[str, Any]) -> list[common.Criterion]:
    out: list[common.Criterion] = []

    def worst(rows: list[dict[str, Any]], key: str, limit: float, title: str) -> None:
        row = max(rows, key=lambda r: r[key])
        case = f"d={row['d_um']:g},opd={row['opd_um']:g}"
        out.append(common.Criterion(PREFIX + title, row[key], limit, "<=", case=case))

    for rows, title in ((extra.get("table"), "§6.4b 표 전 칸"), ((extra.get("window") or {}).get("rows"), "창 걸침")):
        if rows:
            worst(rows, "v_area_usage", 1.0, f"{title} 면적 V 사용률 (2-D 조밀 기준)")
            worst(rows, "v_area_usage_1d", 1.0, f"{title} 면적 V 사용률 (§6.4b 1-D 적분)")
            worst(rows, "v_pixel_usage", 1.0, f"{title} 픽셀 V 사용률")
            worst(rows, "i_rel_l2_ref", e2.LIMIT_I, f"{title} 세기 rel L2")
    det = [r for r in extra.get("det", []) if r["n"] != DET_CONTROL]
    for key, limit, title in (
        ("i_rel_l2", e2.QUARTER["i_rel_l2"], "검출 격자 보간 세기 rel L2 (¼ 규칙)"),
        ("v_usage", e2.QUARTER["v_usage"], "검출 격자 보간 픽셀 V 사용률 (¼ 규칙)"),
        ("v_area_usage", e2.QUARTER["v_usage"], "검출 격자 면적 V 사용률 (¼ 규칙)"),
    ):
        if det:
            row = max(det, key=lambda r: r[key])
            out.append(common.Criterion(PREFIX + title, row[key], limit, "<=", case=f"{row['label']}, n={row['n']}"))
    four = extra.get("four")
    if four:
        centred = [r for r in four["rows"] if r["frames"] == "centred"]
        row = max(centred, key=lambda r: r["usage"])
        case = f"d={row['d_um']:g},opd={row['opd_um']:g}"
        out.append(common.Criterion(PREFIX + "4-step V 사용률 (중심 프레임)", row["usage"], 1.0, "<=", case=case))
    differ = _bits_differ(extra)
    if differ is not None:
        out.append(common.Criterion(PREFIX + "커밋 간 최종 조합 지도 비트 차이 (사례 수)", differ, 0, "=="))
    return out


def _bits_differ(extra: dict[str, Any]) -> int | None:
    """Driver cases whose maps differ between the commits measured; None until two commits are there."""
    runs = {k: v for k, v in (extra.get("bits") or {}).items() if k != "control"}
    if len(runs) < 2:
        return None
    labels = {case for hashes in runs.values() for case in hashes}
    return sum(1 for case in labels if len({hashes.get(case) for hashes in runs.values()}) > 1)


def controls_of(extra: dict[str, Any]) -> list[dict[str, Any]]:
    out = [
        {"name": PREFIX + row["name"], "expected": row["expected"], "observed": _observed(row), "ok": _caught(row)}
        for row in extra.get("plant", [])
    ]
    window = extra.get("window")
    if window:
        row = window["alias_control"]
        out.append(
            {
                "name": f"{PREFIX}고정 N = {FIXED_N}, Δ = {window['alias_um']:.2f} µm",
                "expected": "별칭이 밝은 픽셀에 온다 (F17a). 같은 프레임의 규칙 N은 통과",
                "observed": _observed(row),
                "ok": _caught(row),
            }
        )
    planted = [r for r in extra.get("det", []) if r["n"] == DET_CONTROL]
    if planted:
        row = min(planted, key=lambda r: r["i_rel_l2"])
        out.append(
            {
                "name": f"{PREFIX}검출 {DET_CONTROL}² (모든 사례)",
                "expected": "보간 세기 또는 픽셀 V가 ¼ 규칙을 넘는다: 이 측정은 실패할 수 있다",
                "observed": f"최소 {row['label']}: 세기 rel L2 {row['i_rel_l2']:.2e}, V 사용률 {row['v_usage']:.2f}",
                "ok": all(
                    r["i_rel_l2"] > e2.QUARTER["i_rel_l2"] or r["v_usage"] > e2.QUARTER["v_usage"] for r in planted
                ),
            }
        )
    four = extra.get("four")
    if four:
        row = four["control"]
        out.append(
            {
                "name": f"{PREFIX}4-step 위상 단계 π/4",
                "expected": "π/2 공식이 V를 틀리게 읽어 허용치를 넘는다",
                "observed": f"V {row['v_four_step']:.4f} vs mutual {row['v_mutual']:.4f}, 사용률 {row['usage']:.2f}",
                "ok": row["usage"] > 1.0,
            }
        )
    control = (extra.get("bits") or {}).get("control")
    if control:
        out.append(
            {
                "name": f"{PREFIX}지도 해시, M_x + 1",
                "expected": "해시가 달라진다",
                "observed": f"{control['case']}: {'달라짐' if control['differs'] else '같음'}",
                "ok": bool(control["differs"]),
            }
        )
    return out


def notes_of(extra: dict[str, Any]) -> list[str]:
    notes = []
    four = extra.get("four")
    for row in four["rows"] if four else []:
        name = "드라이버 첫 프레임 Δ − kλ/4" if row["frames"] == "driver" else "중심 프레임 Δ ∓ λ/8, ∓ 3λ/8"
        notes.append(
            f"{NOTE_PREFIX}4-step (d, Δ) = ({row['d_um']:g}, {row['opd_um']:g}), {name}: V {row['v_four_step']:.5f}, "
            f"mutual {row['v_mutual']:.5f}, 사용률 {row['usage']:.2f}; 잡 없이 조밀 적분만으로 V "
            f"{row['v_four_dense']:.5f}, mutual {row['v_mutual_dense']:.5f}."
        )
    if four:
        notes.append(
            f"{NOTE_PREFIX}4-step 원인: 드라이버 첫 프레임은 평균 OPD가 Δ − 3λ/8이라 포락선 기울기만큼 V가 치우친다. "
            "조밀 적분이 같은 값을 내므로 잡의 결함이 아니라 프레임 위치의 문제다."
        )
    if extra.get("det"):
        notes.append(
            f"{NOTE_PREFIX}드라이버의 det_n 사다리는 기준 맵으로 판정한다(391fc95, 그 전에는 같은 픽셀끼리 비교해 "
            "구조상 0이었다). det 단계의 보간 비교와 Nyquist 시험은 이 장면의 추가 확인이다."
        )
    runs = {k: v for k, v in (extra.get("bits") or {}).items() if k != "control"}
    if runs:
        differ = _bits_differ(extra)
        state = "비교할 커밋이 아직 하나" if differ is None else f"차이 나는 사례 {differ}개"
        notes.append(f"{NOTE_PREFIX}최종 조합 지도 비트 비교, 커밋 {sorted(runs)}: {state}.")
    for row in extra.get("rule", []):
        notes.append(
            f"{NOTE_PREFIX}plan 685 (d, Δ) = ({row['d_um']:g}, {row['opd_um']:g}): M 계획 {row['m_plan']}, "
            f"⌈13√u⌉ 하한 15 {row['m_13_sqrt_u']}, 코드 ⌈18√u⌉ {row['m_code']}; N 계획 {row['n_plan']}, 코드 "
            f"{row['n_code']}; 오차 계획 {row['err_plan']:.5f}, 계획 M에서 {row['err_at_plan_m']:.5f}, 코드 M에서 "
            f"{row['err_at_code_m']:.5f}, 허용 {row['tolerance']:.4f}; 1-D 적분이 허용 안인 최소 M {row['m_min_1d']}"
        )
    table = extra.get("table")
    if table:
        row = max(table, key=lambda r: abs(r["table_minus_dense"]))
        notes.append(
            f"{NOTE_PREFIX}계획 §6.4b 표 vs 1-D 조밀 적분: 최대 차 {abs(row['table_minus_dense']):.5f} "
            f"(d = {row['d_um']:g}, Δ = {row['opd_um']:g}). 표는 보고만 하고 기준은 적분이다."
        )
    for row in extra.get("l1", []):
        notes.append(
            f"{NOTE_PREFIX}L1 그대로(τ 없음), {row['label']}, N_env {row['n_env']}: {_observed(row)}, "
            f"{'L1′ 필요' if _caught(row) else '이 프레임은 L1′ 없이도 허용 안'}"
        )
    return notes


def write(extra: dict[str, Any]) -> None:
    common.write_detail(EXTRA, extra)
    prior = common.read_result(EXP)
    if prior is None:
        if common.quick():
            for criterion in criteria_of(extra):
                print(criterion.to_dict(), flush=True)
            for control in controls_of(extra):
                print(control, flush=True)
            for note in notes_of(extra):
                print(note, flush=True)
            return
        raise SystemExit("no results/E2.S-TS.json: run e2_samples.py --scene S-TS first")
    fields = ("name", "value", "limit", "op", "case", "unit", "note")
    criteria = [
        common.Criterion(**{k: c[k] for k in fields}) for c in prior["criteria"] if not c["name"].startswith(PREFIX)
    ]
    controls = [c for c in prior["negative_controls"] if not c["name"].startswith(PREFIX)]
    notes = [n for n in prior.get("notes_ko", []) if not n.startswith(NOTE_PREFIX)]
    checked = {k: v for k, v in prior.get("checked_range", {}).items() if k != "extra"}
    checked["extra"] = {
        "table": {"d_um": list(TABLE), "opd_um": list(TABLE_OPD_UM)},
        "window_frames": "d = 1391, 133 µm에서 창 가장자리와 N = 21의 별칭",
        "not_checked": "d > 1391 µm: §6.4b 표 밖, 검출면 덮개(±8 mm) 계산도 d = 1391 µm까지. 음의 OPD",
    }
    common.write_result(
        EXP,
        prior["verdict"],
        prior["summary_ko"],
        criteria + criteria_of(extra),
        recovery=prior.get("recovery", []),
        proposals=prior.get("proposals", {}),
        negative_controls=controls + controls_of(extra),
        checked_range=checked,
        timing=prior["timing"],
        params=prior.get("params", {}),
        notes_ko=notes + notes_of(extra),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("rule", "table", "window", "plant", "l1", "four", "det", "bits"))
    parser.add_argument("--label", help="--stage bits: the name of this code, when the checkout has no git")
    args = parser.parse_args(argv)
    path = common.results_dir() / f"{EXTRA}.detail.json"
    extra: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    ckpt = common.checkpoint(EXTRA)
    stages = {
        "rule": rule_stage,
        "table": table_stage,
        "window": window_stage,
        "plant": plant_stage,
        "l1": l1_stage,
        "four": four_stage,
        "det": det_stage,
    }
    with common.cpu_slots(1):
        for name, stage in stages.items():
            if args.stage in (None, name):
                print(f"[{name}]", flush=True)
                extra[name] = stage(ckpt)
                common.write_detail(EXTRA, extra)
        if args.stage in (None, "bits"):
            print("[bits]", flush=True)
            extra["bits"] = bits_stage(extra.get("bits") or {}, args.label)
    write(extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
