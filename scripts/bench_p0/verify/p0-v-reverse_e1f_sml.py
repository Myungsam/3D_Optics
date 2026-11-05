"""S-ML against an independent wave and ray estimate (verifier p0-v-reverse; plan lines 402, 759).

S-Mich with LA1131 in the M1 arm: waist 100 mm before the lens vertex, M1 at the 0.6328 um BFL + offset, the way back
100 mm from the vertex to the detector. M2 arm: closed-form Gaussian over 300 mm. No ``optray`` and no ``proto``:

  V_wave  own Snell through the lens twice, own Hankel ASM in the gaps,
  V_ray   own Snell end to end, ray-tube amplitude, parallel rays from the waist plane, flat reference (the plan's
  estimator).

Cat's-eye closed forms: a shift d between two equal Gaussians gives V = exp(-d^2 / (2 w^2)).

Run: ``uv run python scripts/bench_p0/verify/p0-v-reverse_e1f_sml.py`` (about 40 s, wrapped in one slot).
"""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import numpy as np  # noqa: E402

K = importlib.import_module("p0-v-reverse_refkit")

WL = 0.6328
WL_MM = WL * 1e-3
K0 = 2.0 * math.pi / WL_MM


def v_of(h, ua, ub) -> float:
    w = h.weight
    return float(2.0 * abs(np.sum(ua * np.conj(ub) * w)) / (np.sum(np.abs(ua) ** 2 * w) + np.sum(np.abs(ub) ** 2 * w)))


def v_ray_flat(w0: float, offset: float, h: K.Hankel) -> tuple[float, float]:
    """Parallel rays from the waist plane, Gaussian weight, double pass; the M2 arm is the same Gaussian, flat. Returns
    V and the |u|^2-weighted phase RMS: the plan's ray estimate (no diffraction at all)."""
    r_in = np.linspace(1e-7, min(3.6 * w0, 12.7), 400001)
    n = K.n_bk7(WL)
    d = K.la1131_bfl(WL) + offset
    surfs = (
        K.Surf(0.0, K.LA1131_CURV, n),
        K.Surf(K.LA1131_CT, 0.0, 1.0),
        K.Surf(K.LA1131_CT + 2.0 * d, 0.0, n),
        K.Surf(K.LA1131_CT + 2.0 * d + K.LA1131_CT, -K.LA1131_CURV, 1.0),
    )
    r_out, _, opl = K.trace_meridional(r_in, np.zeros_like(r_in), 0.0, 1.0, surfs, surfs[-1].z + 100.0)
    rr = np.abs(r_out)
    if np.any(np.diff(rr) <= 0.0):
        raise ValueError("double-pass ray map folds at the detector")
    amp2_in = (2.0 / math.pi) / (w0 * w0) * np.exp(-2.0 * r_in * r_in / (w0 * w0))
    tube = r_in / np.maximum(rr, 1e-12) / np.maximum(np.gradient(rr, r_in), 1e-12)
    ua2 = amp2_in * tube
    ub2 = (2.0 / math.pi) / (w0 * w0) * np.exp(-2.0 * rr * rr / (w0 * w0))
    phi = -K0 * (opl - opl[0])
    dr = np.gradient(rr)
    w_r = 2.0 * math.pi * rr * dr
    ov = np.sum(np.sqrt(ua2 * ub2) * np.exp(1j * phi) * w_r)
    den = np.sum(ua2 * w_r) + np.sum(ub2 * w_r)
    wgt = np.sqrt(ua2 * ub2) * w_r
    mean = np.angle(np.sum(wgt * np.exp(1j * phi)))
    ph = np.angle(np.exp(1j * (phi - mean)))
    return float(2.0 * abs(ov) / den), float(math.sqrt(np.sum(wgt * ph * ph) / np.sum(wgt)))


def sml(w0: float, offset: float = 0.0) -> dict:
    r_max = max(3.6 * w0, 3.0)
    n_h = 9000 if w0 > 3.0 else 6000
    rt = K.round_trip(w0, 100.0, offset, 100.0, WL, r_max, n_h)
    ub = K.gaussian(rt.h.r, w0, 300.0, WL_MM)
    v_wave = v_of(rt.h, rt.u_out, ub)
    v_ray, rms_ray = v_ray_flat(w0, offset, rt.h)
    # The row's phase statistic: wave against the ray OPD with parallel rays, piston free, |M| weight, both arms lit.
    r_in = np.linspace(1e-7, min(3.6 * w0, 12.7), 400001)
    n = K.n_bk7(WL)
    d = K.la1131_bfl(WL) + offset
    surfs = (
        K.Surf(0.0, K.LA1131_CURV, n),
        K.Surf(K.LA1131_CT, 0.0, 1.0),
        K.Surf(K.LA1131_CT + 2.0 * d, 0.0, n),
        K.Surf(K.LA1131_CT + 2.0 * d + K.LA1131_CT, -K.LA1131_CURV, 1.0),
    )
    r_out, _, opl = K.trace_meridional(r_in, np.zeros_like(r_in), 0.0, 1.0, surfs, surfs[-1].z + 100.0)
    phi_map = np.interp(rt.h.r, np.abs(r_out), -K0 * (opl - opl[0]))
    zm = rt.u_out * np.conj(ub) * np.exp(-1j * phi_map)
    ia, ib = np.abs(rt.u_out) ** 2, np.abs(ub) ** 2
    lit = (ia >= 1e-3 * ia.max()) & (ib >= 1e-3 * ib.max())
    wm = np.abs(rt.u_out * ub) * rt.h.weight * lit
    mean_m = np.angle(np.sum(wm * zm / np.maximum(np.abs(zm), 1e-300)))
    ph_m = np.angle(zm * np.exp(-1j * mean_m))
    rms_vs_ray = float(math.sqrt(np.sum(wm * ph_m * ph_m) / np.sum(wm)))
    z = rt.u_out * np.conj(ub)
    wgt = np.abs(z) * rt.h.weight
    mean = np.angle(np.sum(z * rt.h.weight))
    ph = np.angle(z * np.exp(-1j * mean))
    return {
        "w0": w0,
        "offset": offset,
        "V_wave": v_wave,
        "V_ray": v_ray,
        "rms_wave_rad": float(math.sqrt(np.sum(wgt * ph * ph) / np.sum(wgt))),
        "rms_ray_rad": rms_ray,
        "rms_wave_vs_ray_rad": rms_vs_ray,
        "power_a": rt.h.power(rt.u_out),
    }


def main() -> None:
    lane = {
        (0.5, 0.0): (0.9964, 1.0000, 0.9964),
        (1.0, 0.0): (0.9984, 0.9988, 0.9977),
        (1.5, 0.0): (0.9833, 0.9770, 0.9754),
        (2.0, 0.0): (0.8973, 0.8903, 0.8911),
        (2.5, 0.0): (0.0000, 0.7571, 0.7589),
        (1.0, -0.5): (0.7225, 0.7170, None),
        (1.0, -0.167): (0.9630, 0.9597, None),
        (1.0, -0.05): (0.9989, 0.9982, None),
        (1.0, 0.05): (0.9883, 0.9899, None),
        (1.0, 0.167): (0.9338, 0.9378, None),
        (1.0, 0.5): (0.6956, 0.7016, None),
    }
    with common.cpu_slots(1):
        for (w0, off), (v_fold, v_ray_l, v_unf) in lane.items():
            row = sml(w0, off)
            row.update(lane_V_folded=v_fold, lane_V_ray=v_ray_l, lane_V_unfolded=v_unf)
            print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        # Planted: a 0.5-wave defocus in the A arm must follow the closed form 1/sqrt(1 + (pi/2)^2) x V.
        rt = K.round_trip(1.0, 100.0, 0.0, 100.0, WL, 3.6, 6000)
        ub = K.gaussian(rt.h.r, 1.0, 300.0, WL_MM)
        w = K.gaussian_w(1.0, 300.0, WL_MM)
        defocus = np.exp(1j * math.pi * (rt.h.r / w) ** 2)  # pi rad at r = w, half a wave
        print(
            json.dumps(
                {
                    "planted_half_wave_defocus_V": v_of(rt.h, rt.u_out * defocus, ub),
                    "closed_form": v_of(rt.h, rt.u_out, ub) / math.sqrt(1.0 + (math.pi / 2.0) ** 2),
                }
            )
        )
        # Cat's eye closed forms the lane uses.
        print(
            json.dumps(
                {
                    "cats_eye_decentred": math.exp(-((2.0 * math.hypot(0.5, 0.3)) ** 2) / 2.0),
                    "cats_eye_5mrad": math.exp(
                        -((2.0 * 5e-3 * 1.0 / ((K.n_bk7(WL) - 1.0) * K.LA1131_CURV)) ** 2) / 2.0
                    ),
                }
            )
        )


if __name__ == "__main__":
    main()
