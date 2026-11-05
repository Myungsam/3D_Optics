"""Verifier p0-v-space: is the tilt limit of a replayed field per axis or vector (p0-e2-ss), and what does the job lose?

Reference: this script's own plain ASM of one emitter with the exact sphere (`p0-v-space_ref.asm_field` plus a Fourier
shift for the shear) at a pitch four times finer than the detector, all pixels on ASM samples. No replay, no compose.
The
job is one emitter at a time on the far S-S path: `plan_job` once per field n, then `run_job` per emitter.

    uv run python scripts/bench_p0/verify/p0-v-space_nyquist.py fields   # per-axis vs vector, n down past pi per axis
    uv run python scripts/bench_p0/verify/p0-v-space_nyquist.py detector # detector pitch against field pitch
    uv run python scripts/bench_p0/verify/p0-v-space_nyquist.py job      # whole job on a broken grid vs the direct sum

Planted: the same comparison against a reference whose emitter has the opposite sign must fail.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import numpy as np  # noqa: E402
from proto.fringe_job import JobConfig, plan_job, run_job, run_scene  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

ref = importlib.import_module("p0-v-space_ref")
driver = importlib.import_module("p0-v-space_driver")

LAM = 0.53e-3
K = 2.0 * math.pi / LAM
F = 100.0
W = 2.0


def asm_arm(ye: float, ze: float, length: float, shift: float, half: float, n: int) -> np.ndarray:
    """One emitter, one arm, exact sphere, indexed [i_y, i_z] on the ASM's grid, with the arm's shear as a Fourier
    shift."""
    dx = 2.0 * half / n
    xs = ref.det_axis(n, half)
    yy, zz = xs[:, None], xs[None, :]
    rho2 = (yy - ye) ** 2 + (zz - ze) ** 2
    field = np.exp(-rho2 / W**2) * np.exp(-1j * K * (np.sqrt(F**2 + rho2) - F)) * np.exp(0.5j * K * (yy**2 + zz**2) / F)
    fx = np.fft.fftfreq(n, dx) * 2.0 * np.pi
    kz = np.sqrt((K**2 - fx[:, None] ** 2 - fx[None, :] ** 2).astype(complex))
    # The arm's detector coordinate is y + shift, the wave's phase carries the unfolded y: a pure translation of the map.  # noqa: E501
    h = np.exp(-1j * kz * length) * np.exp(-1j * fx[:, None] * shift)
    return np.fft.fftshift(np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(field)) * h))


def reference_emitter(scene: bs.Scene, xy: tuple[float, float], det_n: int) -> dict[str, np.ndarray]:
    """Arm fields at the job's detector, with arm coefficients, in the job's (ny, nx) orientation (D1: v = -z)."""
    cache = os.environ.get("P0VS_CACHE")
    path = None
    if cache:
        path = Path(cache) / f"ref_{float(scene.scan['d_um']):.3f}_{xy[0]:+.3f}_{xy[1]:+.3f}_{det_n}.npz"
        if path.is_file():
            with np.load(path) as saved:
                return {k: saved[k] for k in ("ia", "ib", "mutual")}
    det = scene.detectors[0]
    d = float(scene.scan["d_um"]) * 1e-3
    arms = ref.mz_arms(d)
    mult = 4
    half = 2.0 * det.half_width_mm
    n = 2 * mult * det_n
    index = np.arange(det_n) - det_n // 2
    pick_y = n // 2 + mult * index
    pick_z = n // 2 - mult * index  # z_unf = -v
    ua = asm_arm(xy[0], xy[1], arms[0].length, d, half, n)[np.ix_(pick_y, pick_z)]
    ub = asm_arm(xy[0], xy[1], arms[1].length, 0.0, half, n)[np.ix_(pick_y, pick_z)]
    out = {"ia": 0.25 * np.abs(ua.T) ** 2, "ib": 0.25 * np.abs(ub.T) ** 2, "mutual": 0.25 * (ua * np.conj(ub)).T}
    if path is not None:
        np.savez(path, **out)
    return out


def errors(job, reference: dict[str, np.ndarray]) -> dict[str, float]:
    ia, ib = job.arm_intensity
    m = job.mutual[(0, 1)]
    lit = (reference["ia"] + reference["ib"]) >= 1e-3 * float((reference["ia"] + reference["ib"]).max())
    return {
        "i_a": driver.rel_l2(ia, reference["ia"]),
        "i_b": driver.rel_l2(ib, reference["ib"]),
        "mutual": driver.rel_l2(m, reference["mutual"]),
        "v_bound": float(np.max(2.0 * np.abs(m - reference["mutual"])[lit] / (reference["ia"] + reference["ib"])[lit])),
    }


def steps(xy: tuple[float, float], dx: float) -> tuple[float, float]:
    ax, ay = abs(xy[0]) / F, abs(xy[1]) / F
    return K * max(ax, ay) * dx, K * math.hypot(ax, ay) * dx


def run_fields(field_ns=(1024, 512, 384, 256, 192, 160, 128), det_n: int = 256) -> dict[str, object]:
    scene = driver.far_scene(41.5)
    emitters = {
        "corner": (0.5, 0.5),
        "corner2": (-0.5, 0.5),
        "inner": (0.4, 0.4),
        "edge_x": (0.5, 0.0),
        "edge_y": (0.0, 0.5),
        "mid": (0.25, 0.25),
    }
    refs = {name: reference_emitter(scene, xy, det_n) for name, xy in emitters.items()}
    out: dict[str, object] = {}
    # The control: the corner against the reference of the opposite emitter.
    control = reference_emitter(scene, (-0.5, -0.5), det_n)
    for n in field_ns:
        config = JobConfig(
            field_n=n, det_n=det_n, m=(1, 1), surface_model="straight", promote=False, allow_tilt_violation=True
        )
        plan = plan_job(scene, config)
        plan.center_index = None
        dx = float(plan.centre_arms[0].input[0].dx) if plan.centre_arms[0].input else float(plan.grid.dx_mm)
        rows: dict[str, object] = {"dx_mm": dx, "half_mm": 0.5 * n * dx}
        for name, xy in emitters.items():
            plan.emitters = np.array([xy])
            job = run_job(plan)
            axis, vector = steps(xy, dx)
            row = {"axis_step": axis, "vector_step": vector, **errors(job, refs[name])}
            if name == "corner":
                row["control_wrong_sign_mutual"] = driver.rel_l2(job.mutual[(0, 1)], control["mutual"])
            rows[name] = row
            print(f"n {n} {name}: {json.dumps(row)}", flush=True)
        out[str(n)] = rows
    return out


def run_detector() -> dict[str, object]:
    """Interpolation: the same field grids on a coarser and a finer detector. A pitch tied to the field's hides it."""
    scene = driver.far_scene(41.5)
    out: dict[str, object] = {}
    for n in (512, 384):
        for det_n in (128, 256, 512):
            config = JobConfig(
                field_n=n, det_n=det_n, m=(1, 1), surface_model="straight", promote=False, allow_tilt_violation=True
            )
            plan = plan_job(scene, config)
            plan.center_index = None
            plan.emitters = np.array([(0.5, 0.5)])
            job = run_job(plan)
            reference = reference_emitter(scene, (0.5, 0.5), det_n)
            out[f"field{n}_det{det_n}"] = errors(job, reference)
            print(n, det_n, json.dumps(out[f"field{n}_det{det_n}"]), flush=True)
    return out


def run_job_level() -> dict[str, object]:
    """The whole job at u = 2.5, rule's M, full 1 x 1 emitter, on the grids the rule refuses, against the direct sum."""
    out: dict[str, object] = {}
    scene = driver.far_scene(2.5)
    reference = driver.reference_ss(scene, 256, dense_mult=40)
    for n in (512, 384, 256, 192):
        config = JobConfig(field_n=n, det_n=256, surface_model="straight", promote=False, allow_tilt_violation=n < 512)
        job = run_scene(scene, config)
        row = driver.scores(job, reference, shear_mm=float(scene.scan["d_um"]) * 1e-3, w_mm=2.0)
        row["field_tilt_rad"] = job.field_tilt_rad
        out[str(n)] = row
        print(n, json.dumps(row), flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("fields", "detector", "job"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--n", type=int, nargs="*", default=None, help="fields: only these field grids (a short chunk)")
    args = parser.parse_args()
    start = time.perf_counter()
    with common.cpu_slots(1):
        if args.what == "fields" and args.n:
            result = run_fields(tuple(args.n))
        else:
            result = {"fields": run_fields, "detector": run_detector, "job": run_job_level}[args.what]()
    result["wall_s"] = time.perf_counter() - start
    text = json.dumps(result, indent=1, default=float)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text if not args.out else f"written {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
