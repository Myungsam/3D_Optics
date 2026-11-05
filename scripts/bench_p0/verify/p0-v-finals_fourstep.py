"""p0-v-finals: S-TS 4-step as an estimator, on frames other than the two the lane reads (plan §6.2, §6.4b, AC-34).

No job: the area-integrated frames from the reference's own emitter and wavelength integrals. The row in
``e2_samples.four_step_row`` compares the centred 4-step V with the ``mutual`` V of the same frame at the §6.4
tolerance. First order, with the frames centred on the frame's own OPD (step δ = λ/4 of OPD):

    V_4step ≈ V + ½·δ·V′(Δ)·sin(4πΔ/λ)

so the reading depends on the phase of the fringe at that OPD, not only on V. Here: the reading against Δ over one
half wave, at the lane's frames and at others, with the 4-step run on exact integrals, so the error is the estimator's.

Run: ``uv run python scripts/bench_p0/verify/p0-v-finals_fourstep.py``
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("finals_ref", _here / "p0-v-finals_ref.py")
ref = importlib.util.module_from_spec(_spec)
sys.modules["finals_ref"] = ref
_spec.loader.exec_module(ref)

LAM = ref.LAM0_UM


def gamma(a: float, d_um: float, delta_um: float, lam: np.ndarray, wl: np.ndarray, n: int = 96) -> complex:
    """Complex ``∫S (1/a)∫exp(−i k (Δ cos α + d sin α))`` in the job's sign. With the overlap removed, the area mean."""
    xe, we = ref.gl_nodes(a, n)
    ze, wz = ref.gl_nodes(a, 16)
    d, dl = d_um * 1e-3, delta_um * 1e-3
    total = 0.0j
    for ll, w in zip(lam, wl, strict=True):
        k = 2.0 * math.pi / (float(ll) * 1e-3)
        phase = 0.0j
        for z, wi in zip(ze, wz, strict=True):
            dxh = np.sqrt(1.0 - (xe * xe + z * z) / ref.F_MM**2)
            phase += wi * np.sum(we * np.exp(-1j * k * (dl * dxh + xe * d / ref.F_MM)))
        total += w * phase
    return complex(total)


def four_step_v(a: float, d_um: float, delta_um: float, lam, wl) -> tuple[float, float]:
    """(V from the four centred frames, |γ| at the frame itself), both without the overlap. δ = λ/4 of OPD per frame,
    as ``e2_samples.four_step_frames``: Δ_t grows by λ/8, Δ falls by λ/4, first frame at Δ + 1.5 δ."""
    delta_step = LAM / 4.0
    frames = [delta_um + 1.5 * delta_step - k * delta_step for k in range(4)]
    i = [1.0 + gamma(a, d_um, x, lam, wl).real for x in frames]
    mean = 0.25 * sum(i)
    v4 = 0.5 * math.hypot(i[0] - i[2], i[3] - i[1]) / mean
    return v4, abs(gamma(a, d_um, delta_um, lam, wl))


def main() -> None:
    lam, wl = ref.spectrum_nodes(n=48)
    print("Estimator alone, exact integrals. usage = |V4 − V| / (0.02 max(V, 0.2)).")
    print("d_um delta_um V V4 usage sin(4 pi delta/lam) first-order-usage")
    for d_um, delta_um in ((133.0, 4.0), (400.0, 4.0)):
        v4, v = four_step_v(0.2, d_um, delta_um, lam, wl)
        print(f"{d_um:6.0f} {delta_um:8.4f} {v:.5f} {v4:.5f} {abs(v4 - v) / (0.02 * max(v, 0.2)):.3f}   (lane's frame)")
    print("worst over one half wave of OPD around the same frame, and at other frames:")
    worst_all = []
    for d_um in (0.0, 66.0, 133.0, 400.0, 663.0):
        for center in (0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0):
            best = (0.0, 0.0, 0.0, 0.0)
            for t in np.linspace(0.0, LAM / 2.0, 17, endpoint=False):
                dl = center + float(t)
                v4, v = four_step_v(0.2, d_um, dl, lam, wl)
                use = abs(v4 - v) / (0.02 * max(v, 0.2))
                if use > best[0]:
                    best = (use, dl, v, v4)
            worst_all.append((d_um, center, *best))
            s = math.sin(4.0 * math.pi * best[1] / LAM)
            print(
                f"{d_um:6.0f} {center:5.1f}: worst usage {best[0]:6.3f} at Δ = {best[1]:7.4f}, "
                f"V {best[2]:.5f}, V4 {best[3]:.5f}, sin {s:+.2f}"
            )
    print("frames with usage > 1:", sum(1 for row in worst_all if row[2] > 1.0), "of", len(worst_all))


if __name__ == "__main__":
    main()
