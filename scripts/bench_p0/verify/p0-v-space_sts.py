"""Verifier p0-v-space: S-TS (plan 6.4b) on this verifier's own direct sum, per emitter, per pixel, complex.

Reference: each detector point goes back through the arm's mirrors (`Unfolded` in `p0-v-space_straight.py`); each
emitter
is the closed-form Gaussian beam there; the pair term is g_a g_b* gamma(D), with D the emitter's direction dotted with
the two arms' unfolded points and gamma the dense spectral sum of the wavelength Gaussian. No `references.py`.

    uv run python scripts/bench_p0/verify/p0-v-space_sts.py table   # plan table cells: area V and pixel V, job vs
    direct
    uv run python scripts/bench_p0/verify/p0-v-space_sts.py table --frame 0 1  # those frames only, L1' + L3 only
    uv run python scripts/bench_p0/verify/p0-v-space_sts.py rule    # plan line 685's M, the plan's formula, the job's M
    uv run python scripts/bench_p0/verify/p0-v-space_sts.py plant   # defects V alone cannot see: signs of d and Delta

Levels are L1' + L3 + straight (the driver's final combination for this scene) and L0 + straight (its brute force's
mirrors). `--brute` on the lane's side closes straight vs surface_op.ray.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import numpy as np  # noqa: E402
from proto import accel  # noqa: E402
from proto.fringe_job import JobConfig, plan_job, run_scene  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

ref = importlib.import_module("p0-v-space_ref")
straight = importlib.import_module("p0-v-space_straight")

L1P_L3 = frozenset({"L1", "L1p", "L2", "L3", "L4"})
L0 = frozenset({"L2", "L4"})
LAM0_UM = 0.53
FWHM_UM = 0.03
SIG_UM = FWHM_UM / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def gamma(d_um: np.ndarray, n: int = 4001) -> np.ndarray:
    """The spectral sum for path differences d_um, wavelength Gaussian, uniform in wavelength over 7 sigma each way."""
    lam = LAM0_UM + SIG_UM * np.linspace(-7.0, 7.0, n)
    weight = np.exp(-0.5 * ((lam - LAM0_UM) / SIG_UM) ** 2)
    weight /= weight.sum()
    flat = np.atleast_1d(d_um)
    return np.exp(-2j * np.pi * flat[:, None] / lam[None, :]) @ weight


def direct(scene: bs.Scene, n: int, mx: int, my: int) -> dict[str, np.ndarray]:
    """The direct sum on an n-pixel detector, arm coefficients included, (ny, nx)."""
    det = scene.detectors[0]
    points = straight.detector_points(det, n)
    arms = [straight.Unfolded(scene, a) for a in scene.arms_at(det.id)]
    src = scene.source
    lens = scene.part("COL")
    f = float(lens.params["f_mm"])
    ex, ey, ez = straight.source_frame(src)
    lens_at = np.asarray(lens.position, dtype=np.float64)
    pa, pb = arms[0].to_source(points), arms[1].to_source(points)
    k = ref.k0(LAM0_UM * 1e-3)
    zr = 0.5 * k * src.w_mm**2
    xs = ref.midpoints(src.emitter_mm[0], mx)
    ys = ref.midpoints(src.emitter_mm[1], my)
    ia = np.zeros((n, n))
    ib = np.zeros((n, n))
    mutual = np.zeros((n, n), dtype=complex)
    da = pa - lens_at
    db = pb - lens_at
    ax, ay, az = da @ ex, da @ ey, da @ ez
    bx, by, bz = db @ ex, db @ ey, db @ ez
    diff = pa - pb
    # Parallel arms: one path difference per emitter, taken at the centre pixel, and checked to stay constant.
    diff0 = diff[n // 2, n // 2]
    if float(np.max(np.abs(diff - diff0))) > 1e-9:
        raise ValueError("the arms are not parallel: this reference takes one D per emitter")
    qa, qb = az + 1j * zr, bz + 1j * zr
    coeff = arms[0].coeff * np.conj(arms[1].coeff)
    pts = np.array([(x, y) for x in xs for y in ys])
    sx, sy = -pts[:, 0] / f, -pts[:, 1] / f
    c = np.sqrt(1.0 - sx**2 - sy**2)
    d_um = 1e3 * (sx * float(diff0 @ ex) + sy * float(diff0 @ ey) + c * float(diff0 @ ez))
    g = gamma(d_um)
    for index in range(pts.shape[0]):
        xe, ye = pts[index]
        ua = (1j * zr / qa) * np.exp(
            -0.5j * k * ((ax - xe - sx[index] * az / c[index]) ** 2 + (ay - ye - sy[index] * az / c[index]) ** 2) / qa
        )
        ub = (1j * zr / qb) * np.exp(
            -0.5j * k * ((bx - xe - sx[index] * bz / c[index]) ** 2 + (by - ye - sy[index] * bz / c[index]) ** 2) / qb
        )
        ia += np.abs(ua) ** 2
        ib += np.abs(ub) ** 2
        mutual += ua * np.conj(ub) * g[index]
    count = pts.shape[0]
    return {
        "ia": abs(arms[0].coeff) ** 2 * ia / count,
        "ib": abs(arms[1].coeff) ** 2 * ib / count,
        "mutual": coeff * mutual / count,
    }


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def v_table(d_um: float, delta_um: float, m: int | None = None, a: float = 0.2, f: float = 100.0) -> float:
    """Plan 6.4b's 1-D integral, or its midpoint sum over m emitters."""
    count = 4001 if m is None else m
    alpha = ref.midpoints(a, count) / f
    return float(np.abs(np.mean(gamma(delta_um * np.cos(alpha) + d_um * np.sin(alpha)))))


def score(job, reference: dict[str, np.ndarray], d_um: float, stride: int) -> dict[str, float]:
    ia, ib = job.arm_intensity[0][::stride, ::stride], job.arm_intensity[1][::stride, ::stride]
    m = job.mutual[(0, 1)][::stride, ::stride]
    i_job = ia + ib + 2.0 * m.real
    i_ref = reference["ia"] + reference["ib"] + 2.0 * reference["mutual"].real
    v_job = 2.0 * np.abs(m) / (ia + ib)
    v_ref = 2.0 * np.abs(reference["mutual"]) / (reference["ia"] + reference["ib"])
    lit = i_ref >= 0.1 * float(i_ref.max())
    usage = np.abs(v_job - v_ref) / (0.02 * np.maximum(v_ref, 0.2))
    overlap = math.exp(-((d_um * 1e-3) ** 2) / (2.0 * 2.0**2))
    v_area = float(abs(m.sum()) / (0.5 * (ia + ib).sum()) / overlap)
    v_area_ref = float(abs(reference["mutual"].sum()) / (0.5 * (reference["ia"] + reference["ib"]).sum()) / overlap)
    return {
        "power_a": float(ia.sum() / reference["ia"].sum()),
        "i_rel_l2": rel_l2(i_job, i_ref),
        "mutual_rel_l2": rel_l2(m, reference["mutual"]) if np.abs(reference["mutual"]).sum() else float("nan"),
        "v_area": v_area,
        "v_area_ref": v_area_ref,
        "v_area_usage": abs(v_area - v_area_ref) / (0.02 * max(v_area_ref, 0.2)),
        "v_pixel_usage": float(usage[lit].max()),
        "v_pixel_max_abs": float(np.abs(v_job - v_ref)[lit].max()),
    }


FRAMES = (
    (0.0, 4.0),
    (66.0, 2.0),
    (133.0, 4.0),
    (265.0, 4.0),
    (400.0, 8.0),
    (663.0, 2.0),
    (1391.0, 0.0),
    (1391.0, 4.0),
    (1391.0, 16.0),
)


def frame_scene(d_um: float, delta_um: float) -> bs.Scene:
    return bs.s_ts(d_um, bs.delta_t_for_opd_mm(delta_um, d_um))


def run_table(frames: tuple[int, ...] | None = None, brute: bool = True) -> dict[str, object]:
    out: dict[str, object] = {}
    with common.cpu_slots(1):
        for d_um, delta_um in FRAMES if frames is None else tuple(FRAMES[i] for i in frames):
            scene = frame_scene(d_um, delta_um)
            u = 0.2 * d_um * 1e-3 / (LAM0_UM * 1e-3 * 100.0)
            reference = direct(scene, 128, max(121, int(16 * u) + 1), 9)
            rows: dict[str, object] = {
                "v_table_1d": v_table(d_um, delta_um),
                "v_direct_2d": float(
                    abs(reference["mutual"].sum())
                    / (0.5 * (reference["ia"] + reference["ib"]).sum())
                    / math.exp(-((d_um * 1e-3) ** 2) / (2.0 * 2.0**2))
                ),
            }
            configs = [
                ("L1p_L3_nenv3", JobConfig(field_n=128, det_n=256, surface_model="straight", levels=L1P_L3, n_env=3)),
            ]
            if brute:
                configs.append(("L0", JobConfig(field_n=128, det_n=256, surface_model="straight", levels=L0)))
            for name, config in configs:
                job = run_scene(scene, config)
                row = score(job, reference, d_um, 2)
                row.update(
                    {
                        "m": list(job.m),
                        "n_sigma": job.n_sigma,
                        "n_sigma_rule": job.n_sigma_rule,
                        "n_nodes": job.n_nodes,
                        "u_job": job.rule.rule_x.u,
                        "d_max": job.d_max,
                        "wall_s": job.seconds["total"],
                        "warnings": dict(job.warnings),
                        "defects": list(job.defects),
                    }
                )
                rows[name] = row
            out[f"d={d_um},delta={delta_um}"] = rows
            brief = {
                k: {
                    x: v[x]
                    for x in (
                        "v_area",
                        "v_area_ref",
                        "v_area_usage",
                        "v_pixel_usage",
                        "i_rel_l2",
                        "mutual_rel_l2",
                        "m",
                        "n_sigma",
                        "wall_s",
                    )
                }
                for k, v in rows.items()
                if isinstance(v, dict)
            }
            print(
                f"d={d_um} delta={delta_um} table {rows['v_table_1d']:.5f} direct {rows['v_direct_2d']:.5f} {json.dumps(brief)}",  # noqa: E501
                flush=True,
            )
    return out


def run_rule() -> dict[str, object]:
    """Plan line 685 prints M 15, 17, 32 and errors from them. This job's rule, and what that M does to the 1-D
    integral."""
    out: dict[str, object] = {}
    lam_min = 1.0 / (
        1.0 / LAM0_UM
        + 4.5
        * (1.0 / (LAM0_UM - 0.5 * FWHM_UM) - 1.0 / (LAM0_UM + 0.5 * FWHM_UM))
        / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    )
    plan_rows = {
        (0.0, 4.0): (15, 0.0),
        (133.0, 4.0): (None, 0.00061),
        (400.0, 4.0): (17, 0.00144),
        (1391.0, 0.0): (32, 0.00184),
    }
    for (d_um, delta_um), (plan_m, plan_err) in plan_rows.items():
        scene = frame_scene(d_um, delta_um)
        plan = plan_job(scene, JobConfig(field_n=128, det_n=128, surface_model="straight", levels=L1P_L3, n_env=3))
        alpha = 0.1 / 100.0
        u_closed = 0.2 / 100.0 * (d_um * math.cos(alpha) + abs(delta_um) * math.sin(alpha)) / lam_min
        floor = (
            15
            if u_closed > 0.2 or plan.rule.rule_x.s_over_w > 0.5
            else (3 if u_closed <= 0.05 and plan.rule.rule_x.s_over_w <= 0.2 else 5)
        )
        formula = floor
        if u_closed > 0.2:
            formula = max(floor, math.ceil(18.0 * math.sqrt(u_closed)), math.ceil(2.0 * u_closed) + 1)
        truth = v_table(d_um, delta_um)
        row = {
            "plan_line_685_M": plan_m,
            "plan_line_685_err": plan_err,
            "job_m": list(plan.m),
            "n_sigma": plan.spectrum.n,
            "n_sigma_rule": plan.n_sigma_rule,
            "u_job": plan.rule.rule_x.u,
            "u_closed": u_closed,
            "s_over_w": plan.rule.rule_x.s_over_w,
            "formula_m": formula,
            "v_integral": truth,
            "err_at_job_m": abs(v_table(d_um, delta_um, plan.m[0]) - truth),
            "err_at_plan_m": None if plan_m is None else abs(v_table(d_um, delta_um, plan_m) - truth),
            "tol": 0.02 * max(truth, 0.2),
        }
        out[f"d={d_um},delta={delta_um}"] = row
        print(json.dumps(row), flush=True)
    return out


def run_plant() -> dict[str, object]:
    """Defects the job's own V controls do not see: the sign of Delta and of d in the mutual term, tau's sign. V
    cannot see
    a sign on a symmetric emitter; the complex mutual term and the fringe do."""
    out: dict[str, object] = {}
    d_um, delta_um = 400.0, 4.0
    scene = frame_scene(d_um, delta_um)
    u = 0.2 * d_um * 1e-3 / (LAM0_UM * 1e-3 * 100.0)
    reference = direct(scene, 128, max(121, int(16 * u) + 1), 9)
    config = JobConfig(field_n=128, det_n=256, surface_model="straight", levels=L1P_L3, n_env=3)
    with common.cpu_slots(1):
        good = run_scene(scene, config)
        out["clean"] = score(good, reference, d_um, 2)
        flipped = frame_scene(d_um, -delta_um)
        out["reference_with_delta_flipped"] = score(good, direct(flipped, 128, max(121, int(16 * u) + 1), 9), d_um, 2)
        out["v_if_delta_flipped_table"] = v_table(d_um, -delta_um)
        original = accel.tau_values
        accel.tau_values = lambda coeffs, xi, eta: -original(coeffs, xi, eta)  # the tilt taken out with the wrong sign
        try:
            bad = run_scene(frame_scene(1391.0, 0.0), config)
        finally:
            accel.tau_values = original
        far = frame_scene(1391.0, 0.0)
        far_u = 0.2 * 1.391 / (LAM0_UM * 1e-3 * 100.0)
        far_ref = direct(far, 128, max(121, int(16 * far_u) + 1), 9)
        out["tau_sign_flipped_d1391"] = score(bad, far_ref, 1391.0, 2)
        out["clean_d1391"] = score(run_scene(far, config), far_ref, 1391.0, 2)
    print(json.dumps(out, indent=0, default=float), flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("table", "rule", "plant"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--frame", type=int, nargs="*", default=None, help="table: only these frames, no L0 (a chunk)")
    args = parser.parse_args()
    start = time.perf_counter()
    if args.what == "table" and args.frame is not None:
        result = run_table(tuple(args.frame), brute=False)
    else:
        result = {"table": run_table, "rule": run_rule, "plant": run_plant}[args.what]()
    result["wall_s"] = time.perf_counter() - start
    text = json.dumps(result, indent=1, default=float)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text if not args.out else f"written {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
