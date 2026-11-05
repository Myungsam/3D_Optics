"""Verifier p0-v-space: S-LI's two late defects (emitter distance, per-arm scale) against closed-form imaging, not
replay.

Reference: thin-lens imaging with a Gaussian q. An emitter at (x_e, y_e) with emission radius w_L = theta * s_o at the
lens (peak 1 at its own axis on the plane s_o before it is the job's scale, times the arm coefficient and the 1/r0
scale)
has at the detector a Gaussian of radius w_D from 1/q_in = 1/s_o - i lam/(pi w_L^2) (the wave diverges from the emitter,
R = s_o), 1/q_out = 1/q_in - 1/f, q_D = q_out + s_i, centred on the ray that left along the source axis:
c = x_e (1 - s_i / f). Power is conserved: P = pi w_L^2 / 2 at any plane, times |c_a|^2 and the arm's 1/r0 scale.

    uv run python scripts/bench_p0/verify/p0-v-space_sli.py table     # the plan's scene: spot, image, power, both
    models
    uv run python scripts/bench_p0/verify/p0-v-space_sli.py offset    # M1 moved: arms defocused differently, unequal r0
    uv run python scripts/bench_p0/verify/p0-v-space_sli.py others    # every LED scene: does the fix touch its plan?

Each case's estimator can fail: `table` also scores a 150 mm sphere and a per-arm-normalised run (the two defects).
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
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import numpy as np  # noqa: E402
from proto import fringe_job as fj  # noqa: E402
from proto.fringe_job import JobConfig, plan_job, run_scene  # noqa: E402
from proto.scene_path import resolved  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

ref = importlib.import_module("p0-v-space_ref")

if os.environ.get("P0VS_SHORT"):  # a chunk under 20 s on a loaded PC needs no slot (bench-p0-verifiers.md)
    common.cpu_slots = lambda _n: contextlib.nullcontext()

THETA = 0.01
LAM = 0.53e-3
K = 2.0 * math.pi / LAM
F = 200.0


def imaged_beam(s_o: float, s_i: float, theta: float = THETA, f: float = F, lam: float = LAM) -> tuple[float, float]:
    """(w_D, power at peak 1 on the plane s_o before the lens): the Gaussian q through the thin lens."""
    w_l = theta * s_o
    inv_q = 1.0 / s_o - 1j * lam / (math.pi * w_l**2)
    q_out = 1.0 / (inv_q - 1.0 / f)
    q_d = q_out + s_i
    w_d = math.sqrt(-lam / (math.pi * (1.0 / q_d).imag))
    return w_d, math.pi * w_l**2 / 2.0


def arm_image(u: np.ndarray, v: np.ndarray, a: float, s_o: float, s_i: float, n_e: int = 2001) -> np.ndarray:
    """|U|^2 of one arm, summed over the emitter and normalised by its count, indexed [iv, iu]: a separable Gaussian
    over the emitter's image. Peak 1 per emitter on the plane s_o before the lens, no arm coefficient."""
    w_d, power = imaged_beam(s_o, s_i)
    t = ref.midpoints(a, n_e)
    # The centre of the beam of emitter x_e: it left along the axis, c = x_e (1 - s_i/f). The axis is the same for
    # bench u and v up to the mapping's sign; a centred square emitter is even in both.
    cen = t * (1.0 - s_i / F)
    gu = np.exp(-2.0 * (u[None, :] - cen[:, None]) ** 2 / w_d**2).mean(axis=0)
    gv = np.exp(-2.0 * (v[None, :] - cen[:, None]) ** 2 / w_d**2).mean(axis=0)
    return power * (2.0 / (math.pi * w_d**2)) * gv[:, None] * gu[None, :]


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def d4s(i: np.ndarray, dx: float) -> dict[str, float]:
    n = i.shape[0]
    axis = (np.arange(n) - n // 2) * dx
    pu, pv = i.sum(axis=0) / i.sum(), i.sum(axis=1) / i.sum()
    mu, mv = float(pu @ axis), float(pv @ axis)
    return {
        "centre_u_mm": mu,
        "centre_v_mm": mv,
        "w_u_mm": 2.0 * math.sqrt(float(pu @ (axis - mu) ** 2)),
        "w_v_mm": 2.0 * math.sqrt(float(pv @ (axis - mv) ** 2)),
    }


def score_table(job: fj.FringeResult, scene: bs.Scene, s_a: tuple[float, float], s_b: tuple[float, float]) -> dict:
    """Against the closed form, absolute scale. Scale factor applied: |c_a|^2 = 1/4 and the job's (150/r0)^2 per arm."""
    det = scene.detectors[0]
    axis = ref.det_axis(det.n_px, det.half_width_mm)
    a_e = scene.source.emitter_mm[0]
    # 1/r0 between the emitter and the plane: the field on the lens is (150 / s_o) of the peak-1 field on 150 mm.
    ia = 0.25 * (150.0 / s_a[0]) ** 2 * arm_image(axis, axis, a_e, *s_a)
    ib = 0.25 * (150.0 / s_b[0]) ** 2 * arm_image(axis, axis, a_e, *s_b)
    dA = (2.0 * det.half_width_mm / det.n_px) ** 2
    mutual = job.mutual[(0, 1)]
    return {
        "m": list(job.m),
        "power_a_abs": float(job.arm_intensity[0].sum() * dA),
        "power_a_closed": float(ia.sum() * dA),
        "power_b_abs": float(job.arm_intensity[1].sum() * dA),
        "power_b_closed": float(ib.sum() * dA),
        "power_b_over_a": float(job.arm_intensity[1].sum() / job.arm_intensity[0].sum()),
        "rel_l2_a": rel_l2(job.arm_intensity[0], ia),
        "rel_l2_b": rel_l2(job.arm_intensity[1], ib),
        "max_abs_err_a_rel_peak": float(np.max(np.abs(job.arm_intensity[0] - ia)) / ia.max()),
        "v_centre": float(
            2.0
            * abs(mutual[det.n_px // 2, det.n_px // 2])
            / (job.arm_intensity[0] + job.arm_intensity[1])[det.n_px // 2, det.n_px // 2]
        ),
        "v_area": float(2.0 * abs(mutual.sum()) / (job.arm_intensity[0].sum() + job.arm_intensity[1].sum())),
        "mutual_phase_centre_rad": float(np.angle(mutual[det.n_px // 2, det.n_px // 2])),
        "warnings": dict(job.warnings),
        "defects": list(job.defects),
        "wall_s": float(job.seconds.get("total", 0.0)),
    }


def run_table() -> dict[str, object]:
    out: dict[str, object] = {}
    scene = bs.s_li()
    w_d, _ = imaged_beam(400.0, 400.0)
    out["closed"] = {"w_local_um": 1e3 * w_d, "S_over_w": 0.1 / w_d, "M_rule": math.ceil(3.0 * 0.1 / w_d)}
    with common.cpu_slots(1):
        # A single emitter off axis, no sum: where the image lands, the spot, the sign. Detector ±0.15 mm, 256².
        for xy in ((0.04, 0.0), (0.0, 0.03), (0.04, 0.03)):
            with offset_grid(*xy):
                small = replace(scene, source=replace(scene.source, emitter_mm=(1e-6, 1e-6)))
                job = run_scene(
                    small, JobConfig(field_n=128, det_n=256, m=(1, 1), surface_model="straight", promote=False)
                )
            det = scene.detectors[0]
            found = d4s(job.arm_intensity[0], 2.0 * det.half_width_mm / det.n_px)
            found2 = d4s(job.arm_intensity[1], 2.0 * det.half_width_mm / det.n_px)
            out[f"spot_{xy}"] = {"arm_a": found, "arm_b": found2, "w_closed_mm": w_d}
            print("spot", xy, json.dumps(out[f"spot_{xy}"]), flush=True)
        for model in ("straight", "ray"):
            m = None if model == "straight" else (5, 5)
            job = run_scene(scene, JobConfig(field_n=128, det_n=256, surface_model=model, m=m, promote=False))
            out[f"table_{model}"] = (
                score_table(job, scene, (400.0, 400.0), (400.0, 400.0)) if m is None else closed_vs(job, scene)
            )
            out[f"table_{model}_same_points"] = closed_vs(job, scene)
            print(model, json.dumps(out[f"table_{model}"]), json.dumps(out[f"table_{model}_same_points"]), flush=True)
    # The rule's quadrature in the closed form alone: M = 18 x 18 against M = 36 x 36 and against the analytic image.
    det = scene.detectors[0]
    axis = ref.det_axis(det.n_px, det.half_width_mm)

    def image(count: int) -> np.ndarray:
        t = ref.midpoints(0.1, count)
        g = np.exp(-2.0 * (axis[None, :] + t[:, None]) ** 2 / w_d**2).mean(axis=0)
        return g[:, None] * g[None, :]

    analytic = ref.rect_conv_gauss(axis, 0.1, w_d) / 0.1
    analytic = analytic[:, None] * analytic[None, :]
    out["closed_form_quadrature"] = {
        "rel_l2_M18_vs_M36": rel_l2(image(18), image(36)),
        "rel_l2_M18_vs_analytic": rel_l2(image(18), analytic),
        "max_abs_M18_vs_analytic_rel_peak": float(np.max(np.abs(image(18) - analytic)) / analytic.max()),
        "rel_l2_M36_vs_analytic": rel_l2(image(36), analytic),
        "rel_l2_M3_vs_analytic_control": rel_l2(image(3), analytic),
    }
    print(json.dumps(out["closed_form_quadrature"]), flush=True)
    return out


def closed_vs(job: fj.FringeResult, scene: bs.Scene) -> dict:
    """The job's M against the closed form at the same emitter points: what replay adds, without the quadrature."""
    det = scene.detectors[0]
    axis = ref.det_axis(det.n_px, det.half_width_mm)
    w_d, power = imaged_beam(400.0, 400.0)
    a = scene.source.emitter_mm[0]
    points = ref.midpoints(a, job.m[0])
    points_y = ref.midpoints(scene.source.emitter_mm[1], job.m[1])
    gu = np.exp(-2.0 * (axis[None, :] + points[:, None]) ** 2 / w_d**2).mean(axis=0)
    gv = np.exp(-2.0 * (axis[None, :] + points_y[:, None]) ** 2 / w_d**2).mean(axis=0)
    i = 0.25 * (150.0 / 400.0) ** 2 * power * (2.0 / (math.pi * w_d**2)) * gv[:, None] * gu[None, :]
    return {
        "m": list(job.m),
        "rel_l2_a_same_points": rel_l2(job.arm_intensity[0], i),
        "rel_l2_b_same_points": rel_l2(job.arm_intensity[1], i),
        "power_b_over_a": float(job.arm_intensity[1].sum() / job.arm_intensity[0].sum()),
        "v_area": float(
            2.0 * abs(job.mutual[(0, 1)].sum()) / (job.arm_intensity[0].sum() + job.arm_intensity[1].sum())
        ),
        "warnings": dict(job.warnings),
    }


def offset_grid(dx: float, dy: float):
    @contextlib.contextmanager
    def ctx():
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

    return ctx()


def moved_m1(offset_mm: float, half: float, n_det: int = 256) -> bs.Scene:
    scene = bs.s_li()
    parts = tuple(replace(p, position=(0.0, 100.0 + offset_mm, 0.0)) if p.id == "M1" else p for p in scene.parts)
    dets = tuple(replace(d, half_width_mm=half, n_px=n_det) for d in scene.detectors)
    return replace(scene, parts=parts, detectors=dets)


def run_offset() -> dict[str, object]:
    """M1 +y by t: arm A's object distance is 400 + 2 t, its image at 400 before the same lens is out of focus; arm B
    stays in focus. The arms' powers keep 1/r0. Not a plan scene: the plan's has both arms equal, and on that a scale
    or a defocus common to both is invisible to V."""
    out: dict[str, object] = {}
    with common.cpu_slots(1):
        for t, half in ((2.0, 0.25), (5.0, 0.40)):
            scene = moved_m1(t, half)
            s_a, s_b = (400.0 + 2.0 * t, 400.0), (400.0, 400.0)
            for model in ("straight", "ray"):
                m = (9, 9) if model == "ray" else None
                job = run_scene(scene, JobConfig(field_n=128, det_n=256, surface_model=model, m=m, promote=False))
                row = score_table(job, scene, s_a, s_b)
                row["w_a_closed_um"] = 1e3 * imaged_beam(*s_a)[0]
                row["w_b_closed_um"] = 1e3 * imaged_beam(*s_b)[0]
                out[f"t={t},{model}"] = row
                print(t, model, json.dumps(row), flush=True)
    return out


def imaged_axis(
    axis: np.ndarray, xe: np.ndarray, s_o: float, s_i: float, theta: float = THETA, f: float = F, lam: float = LAM
) -> np.ndarray:
    """One transverse axis of an emitter's complex field at the detector, emitters x pixels: the Fresnel integral of a
    Gaussian on a sphere from x_e through the lens, in the source's straight coordinate (no axial phase). Peak 1 at the
    lens per emitter when the two axes multiply."""
    k = 2.0 * math.pi / lam
    w_l = theta * s_o
    p = 1.0 / w_l**2 + 0.5j * k / s_o
    a = p - 0.5j * k / f + 0.5j * k / s_i
    b = 2.0 * p * xe[:, None] + 1j * k * axis[None, :] / s_i
    return (
        np.sqrt(1j / (lam * s_i))
        * np.sqrt(np.pi / a)
        * np.exp(b * b / (4.0 * a))
        * np.exp(-p * xe[:, None] ** 2)
        * np.exp(-0.5j * k * axis[None, :] ** 2 / s_i)
    )


def imaged_direct(
    scene: bs.Scene, s_a: tuple[float, float], s_b: tuple[float, float], mx: int, my: int
) -> dict[str, np.ndarray]:
    """The two arms' direct sum with the job's scale: 150/s_o on each, 1/2 from the splitters, relative axial phase."""
    det = scene.detectors[0]
    axis = ref.det_axis(det.n_px, det.half_width_mm)
    k = 2.0 * math.pi / LAM
    ax, ay = scene.source.emitter_mm
    xs, ys = ref.midpoints(ax, mx), ref.midpoints(ay, my)
    # Source coordinates at the image: x = u, y = -v (the spot test: an emitter at +y_e lands at v = +y_e, inverted).
    ua_x, ua_y = imaged_axis(axis, xs, *s_a), imaged_axis(-axis, ys, *s_a)
    ub_x, ub_y = imaged_axis(axis, xs, *s_b), imaged_axis(-axis, ys, *s_b)
    relative = np.exp(-1j * k * (s_a[0] + s_a[1] - s_b[0] - s_b[1]))
    scale_a, scale_b = 0.5 * 150.0 / s_a[0], 0.5 * 150.0 / s_b[0]
    ia = scale_a**2 * ((np.abs(ua_y) ** 2).mean(axis=0)[:, None] * (np.abs(ua_x) ** 2).mean(axis=0)[None, :])
    ib = scale_b**2 * ((np.abs(ub_y) ** 2).mean(axis=0)[:, None] * (np.abs(ub_x) ** 2).mean(axis=0)[None, :])
    mx_term = (ua_x * np.conj(ub_x)).mean(axis=0)
    my_term = (ua_y * np.conj(ub_y)).mean(axis=0)
    return {"ia": ia, "ib": ib, "mutual": scale_a * scale_b * relative * my_term[:, None] * mx_term[None, :]}


def run_offset_v() -> dict[str, object]:
    """Unequal arms: V(P) of the job at the rule's M against the direct sum of the closed-form complex fields. u
    depends on
    the pixel here (the arms' spheres differ), so this also tests where the rule takes u: on probe pixels."""
    out: dict[str, object] = {}
    with common.cpu_slots(1):
        for t, half, field_n in ((5.0, 0.40, 128), (2.0, 0.25, 128)):
            scene = moved_m1(t, half)
            s_a, s_b = (400.0 + 2.0 * t, 400.0), (400.0, 400.0)
            job = run_scene(scene, JobConfig(field_n=field_n, det_n=256, surface_model="straight", promote=False))
            dense = imaged_direct(scene, s_a, s_b, 301, 301)
            same = imaged_direct(scene, s_a, s_b, job.m[0], job.m[1])
            total = dense["ia"] + dense["ib"]
            i_ref = total + 2.0 * dense["mutual"].real
            lit = i_ref >= 0.1 * float(i_ref.max())
            v_ref = 2.0 * np.abs(dense["mutual"]) / total
            ia, ib = job.arm_intensity
            v_job = 2.0 * np.abs(job.mutual[(0, 1)]) / (ia + ib)
            usage = np.abs(v_job - v_ref) / (0.02 * np.maximum(v_ref, 0.2))
            row = {
                "m": list(job.m),
                "u_x": job.rule.rule_x.u,
                "u_y": job.rule.rule_y.u,
                "s_over_w": job.rule.rule_x.s_over_w,
                "mutual_vs_same_points": rel_l2(job.mutual[(0, 1)], same["mutual"]),
                "ia_vs_same_points": rel_l2(ia, same["ia"]),
                "i_rel_l2_vs_dense": rel_l2(job.intensity, i_ref),
                "pixel_v_usage_vs_dense": float(usage[lit].max()),
                "v_area_job": float(2.0 * abs(job.mutual[(0, 1)].sum()) / (ia + ib).sum()),
                "v_area_dense": float(2.0 * abs(dense["mutual"].sum()) / total.sum()),
                "control_no_axial_phase_mutual": rel_l2(job.mutual[(0, 1)], same["mutual"] * np.exp(0.5j)),
                "wall_s": float(job.seconds["total"]),
            }
            # u per pixel in the closed form: the slope of the mutual phase's emitter part, at the edge emitter.
            det = scene.detectors[0]
            axis = ref.det_axis(det.n_px, det.half_width_mm)
            step = 1e-4
            k = 2.0 * math.pi / LAM
            pair = imaged_axis(axis, np.array([0.05 - step, 0.05 + step]), *s_a) * np.conj(
                imaged_axis(axis, np.array([0.05 - step, 0.05 + step]), *s_b)
            )
            slope = np.abs(np.angle(pair[1] * np.conj(pair[0]))) / (2.0 * step) / k
            weight = (
                np.abs(imaged_axis(axis, np.array([0.05]), *s_a)) * np.abs(imaged_axis(axis, np.array([0.05]), *s_b))
            )[0]
            bright = weight >= 1e-3 * weight.max()
            row["u_closed_max_over_bright_pixels"] = float(0.1 * slope[bright].max() / LAM)
            out[f"t={t}"] = row
            print(t, json.dumps(row), flush=True)
    return out


def run_others() -> dict[str, object]:
    """Every LED scene: the arm's coefficient against the splitters alone, the fields' r0 against the plane's
    distance."""
    scenes = {
        "S-S": bs.s_s(132.5),
        "S-S far": bs.s_s(2199.5, far=True),
        "S-T": bs.s_t(2.0),
        "S-D": bs.s_d(2.0),
        "S-TS": bs.s_ts(133.0),
        "S-L-B": bs.s_l_b() if hasattr(bs, "s_l_b") else None,
        "S-EV-lowtilt": bs.s_ev_lowtilt(),
        "S-W-lowtilt": bs.s_w_lowtilt(),
        "S-LI": bs.s_li(),
    }
    rows: dict[str, object] = {}
    for name, scene in scenes.items():
        if scene is None:
            rows[name] = "no scene function"
            continue
        for model in ("straight", "ray"):
            scene_r = resolved(scene)
            config = JobConfig(
                field_n=128, det_n=64, m=(1, 1), surface_model=model, allow_tilt_violation=True, promote=False
            )
            plan = plan_job(scene_r, config)
            arms = []
            for arm_plan, arm in zip(plan.arms, scene_r.arms_at(scene_r.detectors[0].id), strict=False):
                plain = fj.arm_coefficient(scene_r, arm.path)
                build = arm_plan.path if arm_plan.twin is None else arm_plan.twin.straight
                arms.append(
                    {
                        "coeff_over_splitters": complex(arm_plan.coeff / plain).real,
                        "source_distance": float(build.source.distance_mm),
                        "fields_r0": None if arm_plan.fields is None else float(arm_plan.fields.r0),
                        "plane_z": None
                        if arm_plan.plane is None
                        else float(np.asarray(arm_plan.plane.frame.matrix)[2, 3]),
                    }
                )
            rows[f"{name}|{model}"] = arms
            print(name, model, json.dumps(arms), flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("table", "offset", "offsetv", "others"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    start = time.perf_counter()
    result = {"table": run_table, "offset": run_offset, "offsetv": run_offset_v, "others": run_others}[args.what]()
    result["wall_s"] = time.perf_counter() - start
    text = json.dumps(result, indent=1, default=float)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text if not args.out else f"written {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
