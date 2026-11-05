"""Verifier p0-v-space: L5 (isoplanatic) with wrong J, on an asymmetric emitter grid, against the direct sum.

    uv run python scripts/bench_p0/verify/p0-v-space_l5.py CASE [CASE ...] [--out PATH] [--no-slot]

CASE: near15, near15off, low15, low15off, low25, low25off, low105, low105off, mixed, mixedoff, sw, swoff. `--no-slot` is
for a single short case on a loaded PC (under 20 s). Each case runs L0 (every emitter replayed), L5 with J, -J, 1.1 J,
0.9 J, 0.5 J, 0 and scores them against the direct sum of `p0-v-space_ref.py` at the same emitter offset: |I|, complex
mutual, pixel V, area V.

The job's symmetric grid hides the sign of J: U_e(P) = u(P - J x_e) and the grid is even, so only the pairing of a beam
with its tilt can show it. The offset cases move the grid off the axis (an asymmetric emitter), where a wrong sign moves
the beam. `mixed` adds a large OPD to the shear: phases that are neither odd nor even in x_e, where the pairing shows in
pixel V even on the symmetric grid.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import numpy as np  # noqa: E402
from proto.fringe_job import JobConfig, run_scene  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

ref = importlib.import_module("p0-v-space_ref")
driver = importlib.import_module("p0-v-space_driver")

L5 = frozenset({"L2", "L4", "L5"})
SCALES = (1.0, -1.0, 1.1, 0.9, 0.5, 0.0)


def mixed_scene(u: float = 2.5, opd_mm: float = 19.2) -> bs.Scene:
    """Low-tilt shear scene with a trombone-free OPD: M_A moved by d (shear d, OPD d), the M_B arm shortened by moving
    M_B and BS... is not available, so the OPD comes from S-TS's trombone on the B arm: Delta = d - 2 Delta_t."""
    d_um = bs.d_for_u_um(u, 1.0)
    delta_t = bs.delta_t_for_opd_mm(opd_mm * 1e3, d_um)
    scene = bs.s_ts(d_um, delta_t)
    half = 1.0 + 0.2 + 3.0 * 1.1 * 0.4 + d_um * 1e-3 + 0.5
    return replace(
        scene,
        source=replace(scene.source, w_mm=0.4, theta_rad=0.004, emitter_mm=(1.0, 0.01), fwhm_um=0.0),
        detectors=tuple(replace(det, half_width_mm=half, n_px=128) for det in scene.detectors),
        field_n=256,
    )


def reference_general(scene: bs.Scene, offset: tuple[float, float], mx: int, my: int) -> dict[str, np.ndarray]:
    """The fast hand-unfolded sums where the scene is S-S or a plain Michelson, the mirror-by-mirror one otherwise."""
    if scene.name.startswith("S-S"):
        return driver.reference_ss(scene, scene.detectors[0].n_px, mx=mx, my=my, centre=offset)
    if scene.name.startswith(("S-W", "S-EV")):
        return driver.reference_mich(scene, 2.0 * float(scene.scan["m1_offset_mm"]), mx, my, centre=offset)
    straight = importlib.import_module("p0-v-space_straight")
    xs = ref.midpoints(scene.source.emitter_mm[0], mx, offset[0])
    ys = ref.midpoints(scene.source.emitter_mm[1], my, offset[1])
    xx, yy = np.meshgrid(xs, ys)
    return straight.led_reference(scene, scene.detectors[0].n_px, np.stack([xx.ravel(), yy.ravel()], axis=1))


QUARTER_UM = 0.53 / 4.0  # S-S's half-integer frames have d = an integer number of wavelengths: Re(mutual) at its peak


def far_line(u: float, extra_um: float = 0.0) -> bs.Scene:
    """Far S-S on a 1 x 0.01 mm emitter (M_y = 3), for speed; its long axis is the plan's."""
    scene = bs.s_s(bs.d_for_u_um(u, 1.0) + extra_um, far=True)
    return replace(scene, source=replace(scene.source, emitter_mm=(1.0, 0.01)))


CASES = {
    "near15q": (lambda: bs.s_s(bs.d_for_u_um(1.5, 0.2) + QUARTER_UM), 128, (0.0, 0.0), 2.0),
    "low15q": (lambda: driver.low_tilt_ss(1.5 + QUARTER_UM / (0.53 * 100.0)), 256, (0.0, 0.0), 0.4),
    "far25": (lambda: far_line(2.5), 512, (0.0, 0.0), 2.0),
    "far25q": (lambda: far_line(2.5, QUARTER_UM), 512, (0.0, 0.0), 2.0),
    "far415": (lambda: far_line(41.5), 512, (0.0, 0.0), 2.0),
    "far415q": (lambda: far_line(41.5, QUARTER_UM), 512, (0.0, 0.0), 2.0),
    "far415off": (lambda: far_line(41.5), 512, (0.25, 0.0), 2.0),
    "near15": (lambda: bs.s_s(bs.d_for_u_um(1.5, 0.2)), 128, (0.0, 0.0), 2.0),
    "near15off": (lambda: bs.s_s(bs.d_for_u_um(1.5, 0.2)), 128, (0.05, 0.02), 2.0),
    "low15": (lambda: driver.low_tilt_ss(1.5), 256, (0.0, 0.0), 0.4),
    "low15off": (lambda: driver.low_tilt_ss(1.5), 256, (0.1, 0.0), 0.4),
    "low25": (lambda: driver.low_tilt_ss(2.5), 256, (0.0, 0.0), 0.4),
    "low25off": (lambda: driver.low_tilt_ss(2.5), 256, (0.1, 0.0), 0.4),
    "low105": (lambda: driver.low_tilt_ss(10.5), 256, (0.0, 0.0), 0.4),
    "low105off": (lambda: driver.low_tilt_ss(10.5), 256, (0.1, 0.0), 0.4),
    "mixed": (mixed_scene, 256, (0.0, 0.0), 0.4),
    "mixedoff": (mixed_scene, 256, (0.1, 0.0), 0.4),
    "sw": (bs.s_w_lowtilt, 256, (0.0, 0.0), 0.4),
    "swoff": (bs.s_w_lowtilt, 256, (0.1, 0.0), 0.4),
}


def run_case(name: str) -> dict[str, object]:
    make, field_n, offset, w = CASES[name]
    scene = make()
    shear = float(scene.scan.get("d_um", 0.0)) * 1e-3
    with driver.offset_grid(*offset):
        config = JobConfig(field_n=field_n, det_n=scene.detectors[0].n_px, surface_model="straight", promote=False)
        brute = run_scene(scene, config)
        u = brute.rule.rule_x.u
        mx_dense = max(201, int(30 * u) + 1) if not name.startswith("mixed") else max(121, int(15 * u) + 1)
        reference = reference_general(scene, offset, mx_dense, 3 if scene.source.emitter_mm[1] < 0.05 else 9)
        same_points = reference_general(scene, offset, brute.m[0], brute.m[1])
        row: dict[str, object] = {
            "m": list(brute.m),
            "u": u,
            "s_over_w": brute.rule.rule_x.s_over_w,
            "L0_vs_direct": driver.scores(brute, reference, shear_mm=shear, w_mm=w),
            "L0_vs_same_points": {
                "i_rel_l2": driver.rel_l2(
                    brute.intensity, same_points["ia"] + same_points["ib"] + 2.0 * same_points["mutual"].real
                ),
                "mutual_rel_l2": driver.rel_l2(brute.mutual[(0, 1)], same_points["mutual"])
                if np.abs(same_points["mutual"]).sum() > 0
                else None,
            },
        }
        lit = brute.intensity >= 0.1 * float(brute.intensity.max())
        vb = 2.0 * np.abs(brute.mutual[(0, 1)]) / (brute.arm_intensity[0] + brute.arm_intensity[1])
        for scale in SCALES:
            job = run_scene(scene, replace(config, levels=L5, l5_j_scale=scale))
            vj = 2.0 * np.abs(job.mutual[(0, 1)]) / np.maximum(job.arm_intensity[0] + job.arm_intensity[1], 1e-300)
            row[f"J{scale}"] = {
                "vs_L0_i_rel_l2": driver.rel_l2(job.intensity, brute.intensity),
                "vs_L0_arm_a_rel_l2": driver.rel_l2(job.arm_intensity[0], brute.arm_intensity[0]),
                "vs_L0_mutual_rel_l2": driver.rel_l2(job.mutual[(0, 1)], brute.mutual[(0, 1)]),
                "vs_L0_v_usage_lit": float((np.abs(vj - vb) / (0.02 * np.maximum(vb, 0.2)))[lit].max()),
                "vs_direct_v_area_usage": driver.scores(job, reference, shear_mm=shear, w_mm=w)["v_area_usage"],
                "wall_s": job.seconds["total"],
            }
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+", choices=sorted(CASES))
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-slot", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    out: dict[str, object] = {}
    with contextlib.nullcontext() if args.no_slot else common.cpu_slots(1):
        for name in args.cases:
            out[name] = run_case(name)
            row = out[name]
            print(
                name,
                "m",
                row["m"],
                "u {:.3f} S/w {:.3f}".format(row["u"], row["s_over_w"]),
                "L0 usage {:.3f} area {:.3f} I {:.2e} power {:.6f}".format(
                    row["L0_vs_direct"]["v_pixel_usage_full"],
                    row["L0_vs_direct"]["v_area_usage"],
                    row["L0_vs_direct"]["i_rel_l2_best_scale"],
                    row["L0_vs_direct"]["power_ratio_arm_a"],
                ),
                row["L0_vs_same_points"],
                flush=True,
            )
            for scale in SCALES:
                r = row[f"J{scale}"]
                print(
                    "   J×{:g} dI {:.2e} dArm {:.2e} dMutual {:.2e} dV {:.3f} area {:.3f} {:.1f}s".format(
                        scale,
                        r["vs_L0_i_rel_l2"],
                        r["vs_L0_arm_a_rel_l2"],
                        r["vs_L0_mutual_rel_l2"],
                        r["vs_L0_v_usage_lit"],
                        r["vs_direct_v_area_usage"],
                        r["wall_s"],
                    ),
                    flush=True,
                )
    out["wall_s"] = time.perf_counter() - start
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
