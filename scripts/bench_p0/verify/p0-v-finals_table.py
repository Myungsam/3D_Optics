"""p0-v-finals: reference numbers for S-S frames, written before opening the lane's results (plan §6.4, E2).

For each frame prints the plan's phase-only V, the dense area V with the exact sphere and without its quartic term,
pixel V statistics at the 10 % gate, and how far the reference is from its own convergence (nodes + 40).

Run: ``uv run python scripts/bench_p0/verify/p0-v-finals_table.py``
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here.parent))
import common  # noqa: E402

_spec = importlib.util.spec_from_file_location("finals_ref", _here / "p0-v-finals_ref.py")
ref = importlib.util.module_from_spec(_spec)
sys.modules["finals_ref"] = ref
_spec.loader.exec_module(ref)


def pixels(half: float, n: int, a: float, d: float) -> tuple[np.ndarray, np.ndarray]:
    """Pixel list on the frame's grid inside a disc that holds everything above about 1e-6 of the peak."""
    c, _, _ = ref.field_grid(n, half)
    eta, zeta = np.meshgrid(c, c, indexing="ij")
    rmax = 2.6 * 2.0 + a * 1.3 + abs(d) / 2.0
    mask = np.hypot(eta - d / 2.0, zeta) <= rmax
    return eta[mask], zeta[mask]


def row(beam, a: float, u: float, half: float, n: int) -> dict:
    d = u * ref.LAM0_UM * 1e-3 * ref.F_MM / a
    fr = ref.Frame(a, a, d)
    eta, zeta = pixels(half, n, a, d)
    j, ia, ib = ref.cross_terms(fr, eta, zeta, beam)
    va = ref.v_area(j, ia, ib, d)
    j2, ia2, ib2 = ref.cross_terms(fr, eta, zeta, beam, nodes=ref.emitter_nodes_for(fr, extra=40))
    va2 = ref.v_area(j2, ia2, ib2, d)
    jp, iap, ibp = ref.cross_terms(fr, eta, zeta, beam, aberration=False)
    vpar = ref.v_area(jp, iap, ibp, d)
    i0 = 0.5 * (ia + ib)
    gate = i0 >= 0.1 * i0.max()
    pv = np.abs(j) / i0
    pv2 = np.abs(j2) / (0.5 * (ia2 + ib2))
    phase_only = ref.phase_only_v(a, d, d, np.array([ref.LAM0_UM]), np.array([1.0]))
    return {
        "a": a,
        "u": u,
        "d_um": d * 1e3,
        "phase_only": phase_only,
        "v_area": va,
        "v_area_no_quartic": vpar,
        "v_area_conv": abs(va2 - va),
        "pix_max": float(pv[gate].max()),
        "pix_mean": float(pv[gate].mean()),
        "pix_conv": float(np.abs(pv2 - pv)[gate].max()),
        "npix": int(eta.size),
    }


def main() -> None:
    beam = ref.Beam()
    # area V and pixel statistics only here: a 128-square subset is enough (each emitter term is a smooth Gaussian)
    frames = [(0.2, u, 8.0, 128) for u in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.5, 3.5, 5.5)]
    frames += [(1.0, u, 9.5, 128) for u in (2.5, 5.5, 10.5, 30.5, 41.5)]
    print("a u d_um phase_only v_area v_area_noquartic |conv| pix_max pix_mean pix_conv npix")
    with common.cpu_slots(1):
        for a, u, half, n in frames:
            r = row(beam, a, u, half, n)
            print(
                f"{r['a']:.1f} {r['u']:5.2f} {r['d_um']:8.2f} {r['phase_only']:.5f} {r['v_area']:.5f} "
                f"{r['v_area_no_quartic']:.5f} {r['v_area_conv']:.1e} {r['pix_max']:.5f} {r['pix_mean']:.5f} "
                f"{r['pix_conv']:.1e} {r['npix']}",
                flush=True,
            )
    print("tolerance floor |V - Vref| <= 0.02 max(Vref, 0.2) =", 0.02 * 0.2, "; quartic term k d r^3 / 2 f^3:", end=" ")
    print(2 * math.pi / 0.53e-3 * 2.2 * 8.0 / (2 * 100.0**3), "rad at r = 2 mm, d = 2.2 mm")


if __name__ == "__main__":
    main()
