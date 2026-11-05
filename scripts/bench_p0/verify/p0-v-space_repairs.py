"""Verifier p0-v-space: the driver's repairs as claims (int/bench 391fc95 and later): detector ladder, centred 4-step.

    uv run python scripts/bench_p0/verify/p0-v-space_repairs.py det    # e2.detector_row on this verifier's own base
    maps
    uv run python scripts/bench_p0/verify/p0-v-space_repairs.py four   # 4-step: closed-form area integrals, and one job

`det`: the base map is the direct sum of `p0-v-space_ref.py`, no job. `e2.detector_row` is what is under test; beside it
an independent cubic spline (`RectBivariateSpline`, not `ndimage`) reconstructs the same coarse samples. A row must be
able to fail: 16², and analytic fringes under 2 px per fringe.
`four`: S_k = S (1 + O Re gamma(Delta + (k + offset) lam/4, d)) from the 1-D integral of plan 6.4b, the plan's 4-step
formula typed here, not `metrics.four_step`.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import common  # noqa: E402
import e2_samples as e2  # noqa: E402
import numpy as np  # noqa: E402
from proto.fringe_job import JobConfig, run_scene  # noqa: E402
from scipy.interpolate import RectBivariateSpline  # noqa: E402

ref = importlib.import_module("p0-v-space_ref")
sts = importlib.import_module("p0-v-space_sts")

if os.environ.get("P0VS_SHORT"):  # a chunk under 20 s on a loaded PC needs no slot (bench-p0-verifiers.md)
    common.cpu_slots = lambda _n: contextlib.nullcontext()

LADDER = (512, 256, 128, 64, 32, 16)


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def base_maps(kind: str) -> tuple[e2.Maps, float]:
    """A 1024² base map from the direct sum, and its half width."""
    n = 1024
    if kind == "S-S a=0.2 u=1.5":
        half, d = 8.0, ref.d_for_u(1.5, 0.2, 100.0)
        axis = ref.det_axis(n, half)
        dense = ref.dense_two_arm(ref.mz_arms(d), 0.2, 0.2, 201, 9, 100.0, 2.0, axis, -axis)
    elif kind == "S-S far u=2.5":
        half, d = 9.5, ref.d_for_u(2.5, 1.0, 100.0)
        axis = ref.det_axis(n, half)
        dense = ref.dense_two_arm(ref.mz_arms(d), 1.0, 0.01, 301, 3, 100.0, 2.0, axis, -axis)
    elif kind == "S-TS-like far u=41.5":
        half, d = 9.5, ref.d_for_u(41.5, 1.0, 100.0)
        axis = ref.det_axis(n, half)
        dense = ref.dense_two_arm(ref.mz_arms(d), 1.0, 0.01, 1201, 3, 100.0, 2.0, axis, -axis)
    elif kind == "S-EV' (old ladder chose 256)":
        half = 2.5
        axis = ref.det_axis(n, half)
        dense = ref.dense_two_arm(ref.mich_arms(9.6), 1.0, 0.01, 401, 3, 100.0, 0.4, axis, -axis)
    elif kind == "S-W' (old ladder chose 256)":
        half = 2.5
        axis = ref.det_axis(n, half)
        dense = ref.dense_two_arm(ref.mich_arms(0.0), 1.0, 0.01, 401, 3, 100.0, 0.4, axis, -axis)
    else:
        raise ValueError(kind)
    return e2.Maps(0.25 * dense["ia"].T, 0.25 * dense["ib"].T, 0.25 * dense["mutual"].T, n), half


def spline_back(coarse: np.ndarray, n_base: int, half: float) -> np.ndarray:
    axis_c = ref.det_axis(coarse.shape[0], half)
    axis_b = ref.det_axis(n_base, half)
    inside = np.clip(axis_b, axis_c[0], axis_c[-1])
    return RectBivariateSpline(axis_c, axis_c, coarse, kx=3, ky=3)(inside, inside)


def run_det() -> dict[str, object]:
    out: dict[str, object] = {}
    with common.cpu_slots(1):
        for kind in (
            "S-S a=0.2 u=1.5",
            "S-S far u=2.5",
            "S-TS-like far u=41.5",
            "S-EV' (old ladder chose 256)",
            "S-W' (old ladder chose 256)",
        ):
            base, half = base_maps(kind)
            rows = {}
            for n in LADDER:
                row = e2.detector_row(base, n)
                coarse = base.at(n)
                rows[str(n)] = {
                    "i_rel_l2": row["change"]["i_rel_l2"],
                    "v_usage": row["change"]["v_usage"],
                    "area_usage": row["change"]["area_usage"],
                    "passes": e2.passes_quarter(row["change"]),
                    "mine_independent_spline_i": rel_l2(spline_back(coarse.intensity, base.n, half), base.intensity),
                    "old_ladder_change_from": e2.change_from(coarse, base)["i_rel_l2"],
                }
            out[kind] = rows
            print(
                kind,
                json.dumps(
                    {
                        k: [
                            f"{v['i_rel_l2']:.1e}",
                            round(v["v_usage"], 3),
                            v["passes"],
                            f"{v['mine_independent_spline_i']:.1e}",
                        ]
                        for k, v in rows.items()
                    }
                ),
                flush=True,
            )
        # Analytic fringes: I_a = I_b, a carrier in the mutual term, period 132 um on +-6 mm (S-T at alpha = 2 mrad).
        n = 1024
        half = 6.0
        axis = ref.det_axis(n, half)
        g = np.exp(-2.0 * (axis[:, None] ** 2 + axis[None, :] ** 2) / 4.0)
        carrier = np.exp(2j * np.pi * axis[None, :] / 0.1325)
        base = e2.Maps(0.25 * g, 0.25 * g, 0.25 * g * carrier, n)
        rows = {}
        for m in LADDER:
            row = e2.detector_row(base, m)
            px = 0.1325 / (2.0 * half / m)
            rows[str(m)] = {
                "px_per_fringe": px,
                "i_rel_l2": row["change"]["i_rel_l2"],
                "v_usage": row["change"]["v_usage"],
                "passes": e2.passes_quarter(row["change"]),
            }
        out["analytic fringes"] = rows
        print(
            "fringes",
            json.dumps(
                {k: [round(v["px_per_fringe"], 2), f"{v['i_rel_l2']:.1e}", v["passes"]] for k, v in rows.items()}
            ),
            flush=True,
        )
    return out


def four_v(s: list[float]) -> float:
    """Plan's 4-step on area sums: V = sqrt((S0 - S2)^2 + (S3 - S1)^2) / (2 mean)."""
    mean = 0.25 * sum(s)
    return 0.5 * math.hypot(s[0] - s[2], s[3] - s[1]) / mean


def closed_complex(d_um: float, delta_um: float) -> complex:
    alpha = ref.midpoints(0.2, 4001) / 100.0
    return complex(np.mean(sts.gamma(delta_um * np.cos(alpha) + d_um * np.sin(alpha))))


def run_four() -> dict[str, object]:
    out: dict[str, object] = {}
    lam = 0.53
    with common.cpu_slots(1):
        for d_um, delta_um in ((133.0, 4.0), (400.0, 4.0), (663.0, 4.0), (1391.0, 0.0), (66.0, 8.0)):
            overlap = math.exp(-((d_um * 1e-3) ** 2) / (2.0 * 2.0**2))
            value = overlap * abs(closed_complex(d_um, delta_um))
            tol = 0.02 * max(value, 0.2)
            row: dict[str, float] = {"v": value}
            for name, offset, step in (
                ("centred", -1.5, lam / 4.0),
                ("off_centre", 0.0, lam / 4.0),
                ("planted_pi_over_4", -1.5, lam / 8.0),
            ):
                frames = [1.0 + overlap * closed_complex(d_um, delta_um + (k + offset) * step).real for k in range(4)]
                row[name] = four_v(frames)
                row[f"{name}_usage"] = abs(row[name] - value) / tol
            out[f"closed d={d_um},delta={delta_um}"] = row
            print(f"closed d={d_um} delta={delta_um}", json.dumps({k: round(v, 5) for k, v in row.items()}), flush=True)
        # One frame through the job: the repair's own frames, this file's formula.
        d_um, delta_um = 133.0, 4.0
        config = JobConfig(field_n=128, det_n=256, surface_model="straight", levels=sts.L1P_L3, n_env=3)
        base = run_scene(sts.frame_scene(d_um, delta_um), config)
        ia, ib = base.arm_intensity
        value = float(2.0 * abs(base.mutual[(0, 1)].sum()) / (ia + ib).sum())
        row = {"v_mutual_job": value}
        for name, offset in (("centred", -1.5), ("off_centre", 0.0)):
            frames = [float(run_scene(f, config).intensity.sum()) for f in e2.four_step_frames(d_um, delta_um, offset)]
            row[name] = four_v(frames)
            row[f"{name}_usage"] = abs(row[name] - value) / (0.02 * max(value, 0.2))
        out[f"job d={d_um},delta={delta_um}"] = row
        print("job", json.dumps({k: round(v, 5) for k, v in row.items()}), flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("det", "four"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = {"det": run_det, "four": run_four}[args.what]()
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
