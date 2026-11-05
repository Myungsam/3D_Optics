"""Verifier p0-v-space: the fringe job (`proto/fringe_job.py`, `proto/accel.py`) against this verifier's own direct sum.

The references come from `p0-v-space_ref.py` (closed-form per-emitter Gaussian, itself checked against a plain ASM);
nothing in a reference goes through `proto/*`, `references.py` or `e2_samples.py`. The job is what is under test.
Scoring
is here too, not `proto.metrics`: absolute scale, full-resolution pixels and the complex mutual term, which the lanes'
best-scale |I| on a 64² subsample does not see.

    uv run python scripts/bench_p0/verify/p0-v-space_driver.py near          # S-S a = 0.2: u = 0 to 5.25, rule's M
    uv run python scripts/bench_p0/verify/p0-v-space_driver.py far           # S-S 1 x 1 half-integer u, 1 x 0.01
    emitter
    uv run python scripts/bench_p0/verify/p0-v-space_driver.py pixelrule     # the rule's pixel V at S/w = 5, large u
    uv run python scripts/bench_p0/verify/p0-v-space_driver.py l5            # L5 with an offset emitter grid, wrong J
    uv run python scripts/bench_p0/verify/p0-v-space_driver.py rule          # plan_job's M against the plan's formula
    uv run python scripts/bench_p0/verify/p0-v-space_driver.py defects       # planted defects this estimator must catch

Each prints JSON. Every case with more than a few replays takes `common.cpu_slots(1)`.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import os
import sys
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import numpy as np  # noqa: E402
from proto import fringe_job as fj  # noqa: E402
from proto.fringe_job import JobConfig, plan_job, run_scene  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

ref = importlib.import_module("p0-v-space_ref")

if os.environ.get("P0VS_SHORT"):  # a chunk under 20 s on a loaded PC needs no slot (bench-p0-verifiers.md)
    common.cpu_slots = lambda _n: contextlib.nullcontext()

BRUTE = frozenset({"L2", "L4"})
L5 = frozenset({"L2", "L4", "L5"})
COEFF = 0.25  # |c_a c_b*| of two 50 % splitters, D1: (i/2) (i/2)* ; D2: (1/2) (-1/2)* = -1/4


def far_scene(u: float, emitter: tuple[float, float] = (1.0, 1.0)) -> bs.Scene:
    scene = bs.s_s(bs.d_for_u_um(u, emitter[0]), far=True)
    return replace(scene, source=replace(scene.source, emitter_mm=emitter))


def low_tilt_ss(
    u: float, a: float = 1.0, ay: float = 0.01, w: float = 0.4, field_n: int = 256, det_n: int = 256
) -> bs.Scene:
    """S-S with w = 0.4 mm: S/w about 5 at a = 1 mm, field 256 holds the tilt rule (0.93 rad on ±2 mm). Not a plan
    scene:
    the plan's S-S has S/w <= 1, so this is where u and S/w are large together."""
    d_um = bs.d_for_u_um(u, a)
    scene = bs.s_s(d_um, far=True)
    half = a + 3.0 * 1.05 * w + d_um * 1e-3 + 0.2
    dets = tuple(replace(det, half_width_mm=half, n_px=det_n) for det in scene.detectors)
    return replace(
        scene,
        source=replace(scene.source, w_mm=w, theta_rad=w / 100.0, emitter_mm=(a, ay)),
        detectors=dets,
        field_n=field_n,
    )


@contextlib.contextmanager
def offset_grid(dx: float, dy: float) -> Iterator[None]:
    """Move the job's emitter grid by (dx, dy): an asymmetric emitter. The rule still sees the scene's extent."""
    original = fj.emitter_points
    calls = {"n": 0}

    def shifted(a: float, m: int) -> np.ndarray:
        calls["n"] += 1
        return original(a, m) + (dx if calls["n"] % 2 == 1 else dy)

    fj.emitter_points = shifted
    try:
        yield
    finally:
        fj.emitter_points = original


def reference_ss(
    scene: bs.Scene,
    det_n: int,
    *,
    mx: int | None = None,
    my: int | None = None,
    centre: tuple[float, float] = (0.0, 0.0),
    detector: int = 0,
    dense_mult: int = 16,
) -> dict[str, np.ndarray]:
    """The direct sum on the job's detector grid, in the job's (ny, nx) orientation with the arm coefficients."""
    src = scene.source
    d = float(scene.scan["d_um"]) * 1e-3
    ax, ay = src.emitter_mm
    u = ax * d / (src.wl_um * 1e-3 * 100.0)
    mx = mx or max(201, int(dense_mult * u) + 1)
    my = my or (max(9, 15 if ay > 0.05 else 3))
    det = scene.detectors[detector]
    axis = ref.det_axis(det_n, det.half_width_mm)
    # D1: v = -Z (normal -X, u = Y), D2: v = +Z (normal -Y, u = X). z_unf = bench Z in both, source local y = +Z.
    sign_v = -1.0 if detector == 0 else 1.0
    dense = ref.dense_two_arm(ref.mz_arms(d), ax, ay, mx, my, 100.0, src.w_mm, axis, sign_v * axis, centre=centre)
    coeff = COEFF if detector == 0 else -COEFF
    return {
        "ia": 0.25 * dense["ia"].T,
        "ib": 0.25 * dense["ib"].T,
        "mutual": coeff * dense["mutual"].T,
        "mx": mx,
        "my": my,
    }


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def scores(
    result: fj.FringeResult, reference: dict[str, np.ndarray], *, shear_mm: float, w_mm: float
) -> dict[str, object]:
    """Absolute scale, full pixels. Usage = error / 0.02 max(V_ref, 0.2) on I_ref >= 10 % of its peak (plan 664)."""
    ia, ib = result.arm_intensity
    mutual = result.mutual[(0, 1)] if (0, 1) in result.mutual else np.zeros_like(ia, dtype=complex)
    i_job = ia + ib + 2.0 * mutual.real
    i_ref = reference["ia"] + reference["ib"] + 2.0 * reference["mutual"].real
    v_job = 2.0 * np.abs(mutual) / np.maximum(ia + ib, 1e-300)
    v_ref = 2.0 * np.abs(reference["mutual"]) / np.maximum(reference["ia"] + reference["ib"], 1e-300)
    lit = i_ref >= 0.1 * float(i_ref.max())
    usage = np.abs(v_job - v_ref) / (0.02 * np.maximum(v_ref, 0.2))
    worst = np.unravel_index(int(np.argmax(np.where(lit, usage, -1.0))), usage.shape)
    overlap = math.exp(-(shear_mm**2) / (2.0 * w_mm**2))
    v_area = float(abs(mutual.sum()) / (0.5 * (ia + ib).sum()) / overlap)
    v_area_ref = float(abs(reference["mutual"].sum()) / (0.5 * (reference["ia"] + reference["ib"]).sum()) / overlap)
    return {
        "m": list(result.m),
        "u": None if result.rule.rule_x is None else result.rule.rule_x.u,
        "s_over_w": None if result.rule.rule_x is None else result.rule.rule_x.s_over_w,
        "power_ratio_arm_a": float(ia.sum() / reference["ia"].sum()),
        "power_ratio_arm_b": float(ib.sum() / reference["ib"].sum()),
        "i_rel_l2_abs": rel_l2(i_job, i_ref),
        "i_rel_l2_best_scale": rel_l2(i_job * float((i_job * i_ref).sum() / (i_job * i_job).sum()), i_ref),
        "mutual_rel_l2_abs": rel_l2(mutual, reference["mutual"]) if np.abs(reference["mutual"]).sum() else None,
        "v_area": v_area,
        "v_area_ref": v_area_ref,
        "v_area_usage": abs(v_area - v_area_ref) / (0.02 * max(v_area_ref, 0.2)),
        "v_pixel_usage_full": float(usage[lit].max()),
        "v_pixel_usage_subsampled_every_4th": float(usage[::4, ::4][lit[::4, ::4]].max()),
        "v_pixel_worst_at_(iy,ix)": [int(worst[0]), int(worst[1])],
        "v_job_there": float(v_job[worst]),
        "v_ref_there": float(v_ref[worst]),
        "lit_pixels": int(lit.sum()),
        "warnings": dict(result.warnings),
        "defects": list(result.defects),
        "wall_s": float(result.seconds.get("total", 0.0)),
    }


def run_near() -> dict[str, object]:
    out: dict[str, object] = {}
    with common.cpu_slots(1):
        for field_n in (128, 256):
            for u in (0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 5.25):
                scene = bs.s_s(bs.d_for_u_um(u, 0.2))
                res = run_scene(scene, JobConfig(field_n=field_n, det_n=256, surface_model="straight"))
                reference = reference_ss(scene, 256)
                same_m = reference_ss(scene, 256, mx=res.m[0], my=res.m[1])
                row = scores(res, reference, shear_mm=float(scene.scan["d_um"]) * 1e-3, w_mm=2.0)
                row["vs_closed_at_same_M"] = {
                    "i_rel_l2_abs": rel_l2(res.intensity, same_m["ia"] + same_m["ib"] + 2.0 * same_m["mutual"].real),
                    "mutual_rel_l2": rel_l2(res.mutual[(0, 1)], same_m["mutual"]),
                }
                out[f"field{field_n}_u{u}"] = row
                print(f"near field {field_n} u {u}: {json.dumps(row)}", flush=True)
    return out


def run_far(us: tuple[float, ...] = (2.5, 5.5, 10.5, 30.5, 41.5)) -> dict[str, object]:
    """The S-S far half-integer points on a line emitter 1 mm x 0 (the 1 x 1 mm job is 15 times longer, same long axis,
    and the lane ran it at u = 2.5, 41.5). The y axis changes V by under 1e-4 here (`half_integer_phase_only`)."""
    out: dict[str, object] = {}
    with common.cpu_slots(1):
        for u in us:
            scene = far_scene(u, (1.0, 0.0))
            res = run_scene(scene, JobConfig(field_n=512, det_n=256, surface_model="straight", promote=False))
            reference = reference_ss(scene, 256, my=1, dense_mult=20)
            row = scores(res, reference, shear_mm=float(scene.scan["d_um"]) * 1e-3, w_mm=2.0)
            row["abs_sinc"] = float(abs(np.sinc(u)))
            row["v_ref_1d"] = ref.v_ref_1d(float(scene.scan["d_um"]) * 1e-3, 1.0, 100.0)
            out[f"u{u}"] = row
            print(f"far u {u}: {json.dumps(row)}", flush=True)
    return out


def run_pixelrule() -> dict[str, object]:
    """u and S/w large together: the rule's M against the direct sum at the job's detector. Plan scenes have S/w <= 1 at
    large u, S-EV' has u = 1.8 at S/w = 5. This scene has both."""
    out: dict[str, object] = {}
    with common.cpu_slots(1):
        for u, a in ((2.5, 1.0), (5.5, 1.0), (10.5, 1.0), (30.5, 1.0)):
            scene = low_tilt_ss(u, a)
            res = run_scene(scene, JobConfig(field_n=256, det_n=256, surface_model="straight"))
            reference = reference_ss(scene, 256, dense_mult=40)
            same_m = reference_ss(scene, 256, mx=res.m[0], my=res.m[1])
            row = scores(res, reference, shear_mm=float(scene.scan["d_um"]) * 1e-3, w_mm=0.4)
            row["same_m_mutual_rel_l2"] = rel_l2(res.mutual[(0, 1)], same_m["mutual"])
            row["dense_mx"] = int(reference["mx"])
            # What the reference itself says at the rule's M and at larger M: the error belongs to the quadrature.
            row["closed_at_rule_M_usage"] = closed_usage(reference, same_m)
            for factor in (2, 4):
                finer = reference_ss(scene, 256, mx=res.m[0] * factor, my=res.m[1])
                row[f"closed_at_{factor}x_M_usage"] = closed_usage(reference, finer)
            out[f"u{u}_a{a}"] = row
            print(f"pixelrule u {u} a {a}: {json.dumps(row)}", flush=True)
    return out


def long_mz(u: float, big_l: float, a: float = 1.0, ay: float = 0.01, w: float = 2.0, field_n: int = 768) -> bs.Scene:
    """S-MZ with arms of length big_l: S/w grows with the path while the shear stays small against w. Field: the rule's
    k alpha dx <= pi/2 on S/2 + 2.5 w. Not a plan scene, the plan's S-S stops at S/w = 1."""
    d_um = bs.d_for_u_um(u, a)
    path = 100.0 + 2.0 * big_l
    s = a * abs(1.0 - path / 100.0)
    half = s / 2.0 + 3.0 * w + d_um * 1e-3 + 0.5
    radius = 3.0 * half
    return bs.Scene(
        "S-S-long",
        {"d_um": d_um, "big_l": big_l},
        (bs._mz_collimator(radius), *bs._mz_parts(big_l, radius, radius, d_mm=d_um * 1e-3)),
        bs._mz_led((a, ay), 0.0, w),
        bs._mz_detectors(big_l, half, 256),
        field_n,
        bs._mz_arms(head=("COL:P",)),
        ("area", "pixel", "intensity"),
    )


def run_pixelrule2() -> dict[str, object]:
    """u and S/w large, shear small against w: the case the rule's M has no term for, in the real pipeline."""
    out: dict[str, object] = {}
    with common.cpu_slots(1):
        for u, big_l, field_n in (
            (5.5, 200.0, 540),
            (10.5, 200.0, 540),
            (5.5, 500.0, 768),
            (10.5, 500.0, 768),
            (41.5, 500.0, 768),
        ):
            scene = long_mz(u, big_l, field_n=field_n)
            job = run_scene(scene, JobConfig(field_n=field_n, det_n=256, surface_model="straight", promote=False))
            d = float(scene.scan["d_um"]) * 1e-3
            axis = ref.det_axis(256, scene.detectors[0].half_width_mm)
            arms = ref.mz_arms(d, big_l=big_l)
            mx = max(801, int(40 * u))
            dense = ref.dense_two_arm(arms, 1.0, 0.01, mx, 3, 100.0, 2.0, axis, -axis)
            reference = {"ia": 0.25 * dense["ia"].T, "ib": 0.25 * dense["ib"].T, "mutual": 0.25 * dense["mutual"].T}
            row = scores(job, reference, shear_mm=d, w_mm=2.0)
            at_m = ref.dense_two_arm(arms, 1.0, 0.01, job.m[0], job.m[1], 100.0, 2.0, axis, -axis)
            row["closed_at_job_M_usage"] = closed_usage(
                reference, {"ia": 0.25 * at_m["ia"].T, "ib": 0.25 * at_m["ib"].T, "mutual": 0.25 * at_m["mutual"].T}
            )
            row["field_tilt_rad"] = job.field_tilt_rad
            row["u_case"] = u
            row["big_l"] = big_l
            out[f"u{u}_L{big_l}"] = row
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "u_case",
                            "big_l",
                            "m",
                            "u",
                            "s_over_w",
                            "v_pixel_usage_full",
                            "closed_at_job_M_usage",
                            "v_job_there",
                            "v_ref_there",
                            "v_area_usage",
                            "i_rel_l2_best_scale",
                            "field_tilt_rad",
                            "warnings",
                            "wall_s",
                        )
                    }
                ),
                flush=True,
            )
    return out


def closed_usage(reference: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> float:
    i_ref = reference["ia"] + reference["ib"] + 2.0 * reference["mutual"].real
    lit = i_ref >= 0.1 * float(i_ref.max())
    v_ref = 2.0 * np.abs(reference["mutual"]) / np.maximum(reference["ia"] + reference["ib"], 1e-300)
    v_o = 2.0 * np.abs(other["mutual"]) / np.maximum(other["ia"] + other["ib"], 1e-300)
    return float((np.abs(v_o - v_ref) / (0.02 * np.maximum(v_ref, 0.2)))[lit].max())


def run_l5() -> dict[str, object]:
    out: dict[str, object] = {}
    cases = (
        ("near_u1.5_sym", bs.s_s(bs.d_for_u_um(1.5, 0.2)), 128, (0.0, 0.0), 2.0),
        ("near_u1.5_offset", bs.s_s(bs.d_for_u_um(1.5, 0.2)), 128, (0.05, 0.02), 2.0),
        ("lowtilt_u1.5_sym", low_tilt_ss(1.5), 256, (0.0, 0.0), 0.4),
        ("lowtilt_u1.5_offset", low_tilt_ss(1.5), 256, (0.1, 0.0), 0.4),
        ("lowtilt_u10.5_sym", low_tilt_ss(10.5), 256, (0.0, 0.0), 0.4),
        ("lowtilt_u10.5_offset", low_tilt_ss(10.5), 256, (0.1, 0.0), 0.4),
    )
    with common.cpu_slots(1):
        for name, scene, field_n, offset, w in cases:
            reference = reference_ss(scene, 256, centre=offset, dense_mult=40)
            with offset_grid(*offset):
                brute = run_scene(scene, JobConfig(field_n=field_n, det_n=256, surface_model="straight"))
                row = {"L0": scores(brute, reference, shear_mm=float(scene.scan["d_um"]) * 1e-3, w_mm=w)}
                for scale in (1.0, -1.0, 1.1, 0.9, 0.5, 0.0):
                    config = JobConfig(
                        field_n=field_n, det_n=256, surface_model="straight", levels=L5, l5_j_scale=scale
                    )
                    job = run_scene(scene, config)
                    item = scores(job, reference, shear_mm=float(scene.scan["d_um"]) * 1e-3, w_mm=w)
                    item["vs_L0_i_rel_l2"] = rel_l2(job.intensity, brute.intensity)
                    item["vs_L0_mutual_rel_l2"] = rel_l2(job.mutual[(0, 1)], brute.mutual[(0, 1)])
                    vb = (
                        2.0
                        * np.abs(brute.mutual[(0, 1)])
                        / np.maximum(brute.arm_intensity[0] + brute.arm_intensity[1], 1e-300)
                    )
                    vj = (
                        2.0
                        * np.abs(job.mutual[(0, 1)])
                        / np.maximum(job.arm_intensity[0] + job.arm_intensity[1], 1e-300)
                    )
                    lit = brute.intensity >= 0.1 * float(brute.intensity.max())
                    item["vs_L0_v_usage"] = float((np.abs(vj - vb) / (0.02 * np.maximum(vb, 0.2)))[lit].max())
                    row[f"J{scale}"] = item
            out[name] = row
            print(
                name,
                json.dumps(
                    {
                        k: {x: v[x] for x in ("i_rel_l2_abs", "v_pixel_usage_full", "v_area_usage")}
                        for k, v in row.items()
                    }
                ),
                flush=True,
            )
    return out


def formula_m(u: float, s_w: float, local: float = 0.0) -> int:
    """The plan's formula, typed from plan 252-258, not from sampling.py."""
    if u <= 0.05 and s_w <= 0.2:
        quad = 3
    elif u <= 0.2 and s_w <= 0.5:
        quad = 5
    else:
        quad = 15
    m = max(quad, math.ceil(local))
    if u > 0.2:
        m = max(m, math.ceil(18.0 * math.sqrt(u)), math.ceil(2.0 * u) + 1)
    if s_w > 0.5:
        m = max(m, math.ceil(3.0 * s_w))
    return m


def run_rule() -> dict[str, object]:
    """plan_job's M against the plan's formula with this verifier's closed-form u and S/w."""
    rows = []
    lam = 0.53e-3
    cases: list[tuple[str, bs.Scene, float, float, float]] = []
    for u in (0.0, 0.05, 0.19, 0.21, 0.5, 1.5, 2.5, 5.25):
        cases.append((f"S-S a=0.2 u={u}", bs.s_s(bs.d_for_u_um(u, 0.2)), 0.2, 2.0, 100.0))
    for u in (2.5, 41.5, 79.0, 80.5, 81.0, 100.5, 200.5):
        cases.append((f"S-S far u={u}", far_scene(u, (1.0, 0.01)), 1.0, 2.0, 100.0))
    for u in (1.5,):
        cases.append((f"low tilt u={u}", low_tilt_ss(u), 1.0, 0.4, 100.0))
    for name, scene, a, w, f in cases:
        d = float(scene.scan["d_um"]) * 1e-3
        # Slope of Delta = d (cos alpha + sin alpha), alpha = x_e/f, at the edge: d (cos + sin of the edge angle) / f.
        alpha = a / 2.0 / f
        u_closed = a * d * (math.cos(alpha) + math.sin(alpha)) / (f * lam)
        length = 300.0
        zr = 0.5 * (2.0 * math.pi / lam) * w**2
        w_det = w * math.sqrt(1.0 + (length / zr) ** 2)
        s_closed = a * abs(1.0 - (length + d) / f)
        plan = plan_job(
            scene, JobConfig(field_n=256 if a < 1.0 or w < 1.0 else 512, det_n=128, surface_model="straight")
        )
        rx = plan.rule.rule_x
        rows.append(
            {
                "case": name,
                "job_m": list(plan.m),
                "formula_m": formula_m(u_closed, s_closed / w_det),
                "u_job": rx.u,
                "u_closed": u_closed,
                "s_w_job": rx.s_over_w,
                "s_w_closed": s_closed / w_det,
                "zero_mutual": plan.zero_mutual,
                "untrusted": plan.intensity_untrusted,
                "warnings": dict(plan.warnings),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    return {"rows": rows}


def run_defects() -> dict[str, object]:
    """This estimator on known-wrong jobs. Each must trip what `scores` reports, on a case that passes without it."""
    out: dict[str, object] = {}
    scene = bs.s_s(bs.d_for_u_um(1.5, 0.2))
    reference = reference_ss(scene, 256)
    config = JobConfig(field_n=128, det_n=256, surface_model="straight")
    d = float(scene.scan["d_um"]) * 1e-3
    good = run_scene(scene, config)
    out["clean"] = scores(good, reference, shear_mm=d, w_mm=2.0)
    out["no_beam_shift"] = scores(
        run_scene(scene, replace(config, defect="no_beam_shift")), reference, shear_mm=d, w_mm=2.0
    )
    out["m_3x3"] = scores(run_scene(scene, replace(config, m=(3, 3))), reference, shear_mm=d, w_mm=2.0)
    wrong_side = reference_ss(scene, 256, centre=(0.05, 0.0))
    out["offset_reference_control"] = scores(good, wrong_side, shear_mm=d, w_mm=2.0)
    out["other_detector_coeff_control"] = scores(good, reference_ss(scene, 256, detector=1), shear_mm=d, w_mm=2.0)
    return out


def run_refcheck() -> dict[str, object]:
    """`proto/references.py` under test: its maps against this verifier's at the same emitter points, absolute scale."""
    from proto import references as rf

    out: dict[str, object] = {}
    cases = (
        ("S-S a=0.2 u=1.5", bs.s_s(bs.d_for_u_um(1.5, 0.2)), 101, 9),
        ("S-S far u=2.5", far_scene(2.5), 101, 9),
        ("S-S far u=41.5", far_scene(41.5), 401, 9),
    )
    n = 64
    for name, scene, mx, my in cases:
        d = float(scene.scan["d_um"]) * 1e-3
        theirs = rf.UnfoldedScene(scene).pixel_maps(n, mx=mx, my=my)
        mine = reference_ss(scene, n, mx=mx, my=my)
        out[name] = {
            "ia": rel_l2(theirs.arm_intensity[0], mine["ia"]),
            "ib": rel_l2(theirs.arm_intensity[1], mine["ib"]),
            "mutual": rel_l2(theirs.mutual, mine["mutual"]),
            "v_area_theirs": theirs.v_area,
            "v_area_mine": float(abs(mine["mutual"].sum()) / (0.5 * (mine["ia"] + mine["ib"]).sum())),
            "overlap_exp": math.exp(-(d**2) / (2.0 * scene.source.w_mm**2)),
        }
        print(name, json.dumps(out[name]), flush=True)
    return out


def reference_mich(
    scene: bs.Scene, opd_mm: float, mx: int = 801, my: int = 3, centre: tuple[float, float] = (0.0, 0.0)
) -> dict[str, np.ndarray]:
    """S-EV′, S-W′ by the hand-unfolded Michelson: no shear; the detector's v is minus the source's local y."""
    src = scene.source
    f = float(scene.part("COL").params["f_mm"])
    det = scene.detectors[0]
    axis = ref.det_axis(det.n_px, det.half_width_mm)
    dense = ref.dense_two_arm(
        ref.mich_arms(opd_mm / 2.0),
        src.emitter_mm[0],
        src.emitter_mm[1],
        mx,
        my,
        f,
        src.w_mm,
        axis,
        -axis,
        centre=centre,
    )
    return {"ia": 0.25 * dense["ia"].T, "ib": 0.25 * dense["ib"].T, "mutual": 0.25 * dense["mutual"].T}


def run_ev() -> dict[str, object]:
    """S-EV′ and S-W′ through the real job against the direct sum: the plan's targets, the controls, L5 on them."""
    out: dict[str, object] = {}
    with common.cpu_slots(1):
        for name, scene, opd in (("S-EV'", bs.s_ev_lowtilt(), 19.2), ("S-W'", bs.s_w_lowtilt(), 0.0)):
            reference = reference_mich(scene, opd)
            config = JobConfig(field_n=256, det_n=256, surface_model="straight")
            job = run_scene(scene, config)
            row = {"job": scores(job, reference, shear_mm=0.0, w_mm=scene.source.w_mm)}
            i_ref = reference["ia"] + reference["ib"]
            n = scene.detectors[0].n_px
            v_ref = 2.0 * np.abs(reference["mutual"]) / i_ref
            ia, ib = job.arm_intensity
            v_job = 2.0 * np.abs(job.mutual[(0, 1)]) / (ia + ib)
            row["targets"] = dict(scene.targets)
            row["v_centre"] = {"job": float(v_job[n // 2, n // 2]), "direct_sum": float(v_ref[n // 2, n // 2])}
            row["v_weighted"] = {
                "job": float(np.nansum(v_job * (ia + ib)) / (ia + ib).sum()),
                "direct_sum": float((v_ref * i_ref).sum() / i_ref.sum()),
            }
            for tag, change in (("M3", {"m": (3, 3)}), ("no_beam_shift", {"defect": "no_beam_shift"})):
                row[tag] = scores(
                    run_scene(scene, replace(config, **change)), reference, shear_mm=0.0, w_mm=scene.source.w_mm
                )
            row["L5"] = scores(
                run_scene(scene, replace(config, levels=L5)), reference, shear_mm=0.0, w_mm=scene.source.w_mm
            )
            for scale in (-1.0, 1.1, 0.9):
                row[f"L5_J{scale}"] = scores(
                    run_scene(scene, replace(config, levels=L5, l5_j_scale=scale)),
                    reference,
                    shear_mm=0.0,
                    w_mm=scene.source.w_mm,
                )
            out[name] = row
            print(
                name,
                json.dumps(
                    {
                        k: {
                            x: row[k][x]
                            for x in (
                                "m",
                                "v_area",
                                "v_area_ref",
                                "v_area_usage",
                                "v_pixel_usage_full",
                                "i_rel_l2_best_scale",
                                "i_rel_l2_abs",
                                "warnings",
                            )
                        }
                        for k in row
                        if isinstance(row[k], dict) and "i_rel_l2_abs" in row[k]
                    }
                ),
                row["v_centre"],
                row["v_weighted"],
                flush=True,
            )
    return out


def run_capz() -> dict[str, object]:
    """Plan line 262: only the coherence conditions zero the interference term; a beam-shift or imaging condition over a
    cap keeps it and badges the intensity. `sampling.emitter_grid` zeroes on any product over 4096. S-LI with a
    larger LED
    has u = 0 and V = 1 by construction (arms equal, on one image): the job drops the term."""
    from proto.sampling import emitter_grid, m_rule

    out: dict[str, object] = {}
    for a in (0.1, 0.3, 0.42, 0.43, 0.5, 1.0):
        scene = bs.s_li()
        half = a / 2.0 + 3.0 * 0.0169 + 0.01
        scene = replace(
            scene,
            source=replace(scene.source, emitter_mm=(a, a)),
            detectors=tuple(replace(det, half_width_mm=half, n_px=128) for det in scene.detectors),
        )
        plan = plan_job(scene, JobConfig(field_n=256, det_n=128, surface_model="straight", promote=False))
        rows = {
            "a_mm": a,
            "S_over_w": plan.rule.rule_x.s_over_w,
            "u": plan.rule.rule_x.u,
            "m": list(plan.m),
            "rule_m_each_axis": plan.rule.rule_x.m,
            "zero_mutual": plan.zero_mutual,
            "untrusted": plan.intensity_untrusted,
            "warnings": dict(plan.warnings),
        }
        # The job on a thinned emitter list: the term is absent however many emitters run.
        if plan.emitters.shape[0] > 64:
            take = plan.emitters.shape[0] // 64
            plan.emitters = plan.emitters[::take]
            plan.center_index = None
        job = fj.run_job(plan)
        ia, ib = job.arm_intensity
        rows["mutual_present"] = (0, 1) in job.mutual
        rows["i_total_over_ia_plus_ib"] = float(job.intensity.sum() / (ia + ib).sum())
        rows["truth_i_total_over_ia_plus_ib"] = 2.0  # V = 1, in phase: |U_a + U_b|^2 = 4 |U_a|^2 = 2 (I_a + I_b)
        out[f"a={a}"] = rows
        print(json.dumps(rows), flush=True)
    # The rule functions alone, the plan's three kinds of cap.
    cases = {
        "u=0, S/w=25 both": (m_rule(0.0, 25.0, 50.0), m_rule(0.0, 25.0, 50.0)),
        "u=2.5, S_y/w=50": (m_rule(2.5), m_rule(0.0, 50.0, 100.0)),
        "u=41.5, S_y/w=14": (m_rule(41.5), m_rule(0.0, 14.0, 28.0)),
        "u_x=u_y=30.5 (coherence only)": (m_rule(30.5), m_rule(30.5)),
    }
    grids = {}
    for name, (rx, ry) in cases.items():
        grid = emitter_grid(rx, ry)
        grids[name] = {
            "mx": grid.mx,
            "my": grid.my,
            "zero_mutual": grid.zero_mutual,
            "untrusted": grid.intensity_untrusted,
            "true_V": abs(float(np.sinc(rx.u) * np.sinc(ry.u))),
        }
    out["emitter_grid"] = grids
    print(json.dumps(grids), flush=True)
    # The rule's w is D4 sigma / 2 of the detector map. On a detector that does not resolve the spot it collapses.
    widths = {}
    for half, n in ((0.15, 256), (1.0, 256), (2.0, 256), (5.0, 256), (2.0, 64), (5.0, 64)):
        scene = bs.s_li()
        scene = replace(scene, detectors=tuple(replace(det, half_width_mm=half, n_px=n) for det in scene.detectors))
        plan = plan_job(scene, JobConfig(field_n=128, det_n=n, surface_model="straight", promote=False))
        widths[f"half={half},n={n}"] = {
            "pitch_um": 2e3 * half / n,
            "w_rule_um": 1e3 * plan.rule.w_detector_mm,
            "S_over_w": plan.rule.rule_x.s_over_w,
            "m": list(plan.m),
            "zero_mutual": plan.zero_mutual,
            "untrusted": plan.intensity_untrusted,
        }
    out["rule_width_on_a_coarse_detector"] = widths
    print(json.dumps(widths), flush=True)
    # A wide detector is safe: the lit test is relative to the probes' own peak. Tried here because it looked like a hole.  # noqa: E501
    wide = {}
    for half, n in ((8.0, 256), (100.0, 256), (400.0, 1024)):
        scene = bs.s_s(397.5)
        scene = replace(scene, detectors=tuple(replace(det, half_width_mm=half, n_px=n) for det in scene.detectors))
        plan = plan_job(scene, JobConfig(field_n=128, det_n=n, surface_model="straight", promote=False))
        wide[f"half={half},n={n}"] = {"u_rule": plan.rule.rule_x.u, "m": list(plan.m)}
    out["rule_u_on_a_wide_detector"] = wide
    print(json.dumps(wide), flush=True)
    return out


def run_overlap() -> dict[str, object]:
    """The rule takes u on pixels where both arms of the on-axis emitter are lit (>= 1e-3 of their peak). Past a
    shear of
    about 3.7 w no such pixel exists, and the job takes u = 0. S-S's own geometry, a = 0.2 mm, w = 2 mm, wider
    detector."""
    out: dict[str, object] = {}
    for d_um in (6000.0, 7000.0, 7200.0, 7400.0, 7600.0, 8000.0, 10000.0):
        scene = bs.s_s(d_um)
        half = 0.2 + 6.0 + d_um * 1e-3 + 0.5
        scene = replace(scene, detectors=tuple(replace(det, half_width_mm=half) for det in scene.detectors))
        u_true = 0.2 * d_um * 1e-3 / (0.53e-3 * 100.0)
        job = run_scene(scene, JobConfig(field_n=128, det_n=256, surface_model="straight"))
        reference = reference_ss(scene, 256, mx=max(201, int(12 * u_true)), my=9)
        row = scores(job, reference, shear_mm=d_um * 1e-3, w_mm=2.0)
        row.update({"d_over_w": d_um * 1e-3 / 2.0, "u_true": u_true, "zero_mutual": job.zero_mutual})
        i_total = job.arm_intensity[0] + job.arm_intensity[1]
        v_map = 2.0 * np.abs(job.mutual[(0, 1)]) / np.maximum(i_total, 1e-300)
        v_ref = 2.0 * np.abs(reference["mutual"]) / np.maximum(reference["ia"] + reference["ib"], 1e-300)
        dim = i_total >= 1e-6 * float(i_total.max())
        row["max_v_job_dim_pixels"] = float(v_map[dim].max())
        row["max_v_ref_dim_pixels"] = float(v_ref[dim].max())
        out[f"d={d_um}"] = row
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in (
                        "d_over_w",
                        "u_true",
                        "u",
                        "m",
                        "v_area",
                        "v_area_ref",
                        "v_area_usage",
                        "max_v_job_dim_pixels",
                        "max_v_ref_dim_pixels",
                        "v_pixel_usage_full",
                        "warnings",
                        "wall_s",
                    )
                }
            ),
            flush=True,
        )
    return out


def run_sphere() -> dict[str, object]:
    """Why S-W's rule gives 16: the emitter's sphere is exact and the ideal lens quadratic, so the beam is not the
    plan's
    Gaussian at f = 50, w = 2. ASM of both spheres, D4 sigma / 2 on the job's window."""
    out: dict[str, object] = {}
    lam = 0.53e-3
    for name, f, w, half in (("S-W", 50.0, 2.0, 16.0), ("S-W'", 100.0, 0.4, 3.2), ("S-S", 100.0, 2.0, 16.0)):
        row = {}
        for tag, exact in (("exact_sphere", True), ("paraxial_sphere", False)):
            field, axis = ref.asm_field(0.0, 0.0, f, w, 300.0, half, 1024, lam, spherical_exact=exact)
            i = np.abs(field) ** 2
            p = i.sum(axis=0) / i.sum()
            row[tag + "_w_mm"] = 2.0 * math.sqrt(float(p @ axis**2))
        s = {"S-W": 10.0, "S-W'": 2.0, "S-S": 2.0}[name]
        row["S_over_w_exact"] = s / row["exact_sphere_w_mm"]
        row["3S/w_exact"] = 3.0 * row["S_over_w_exact"]
        row["ceil"] = math.ceil(row["3S/w_exact"])
        out[name] = row
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "what",
        choices=(
            "near",
            "far",
            "pixelrule",
            "pixelrule2",
            "l5",
            "rule",
            "defects",
            "refcheck",
            "sphere",
            "overlap",
            "ev",
            "capz",
        ),
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--u", type=float, nargs="*", default=None, help="far: only these u (a short chunk)")
    args = parser.parse_args()
    start = time.perf_counter()
    if args.what == "far" and args.u:
        result = run_far(tuple(args.u))
        print(json.dumps(result, indent=1, default=float), flush=True)
        return 0
    result = {
        "capz": run_capz,
        "ev": run_ev,
        "near": run_near,
        "far": run_far,
        "pixelrule": run_pixelrule,
        "pixelrule2": run_pixelrule2,
        "l5": run_l5,
        "rule": run_rule,
        "defects": run_defects,
        "refcheck": run_refcheck,
        "sphere": run_sphere,
        "overlap": run_overlap,
    }[args.what]()
    result["wall_s"] = time.perf_counter() - start
    text = json.dumps(result, indent=1, default=float)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text if not args.out else f"written {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
