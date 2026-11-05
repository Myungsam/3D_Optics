"""p0-v-finals: reference numbers for S-TS, written before opening the lane's results (plan §6.4b).

Dense wavelength and emitter sums on a 128-square subset of the detector. Prints the plan's phase-only V, the dense
area V, its distance from convergence (nodes + 24, 96 wavelengths), the band cut of the plan's +-4.5 s_sigma, and the
pixel V range at the 10 % gate and just below it.

Run: ``uv run python scripts/bench_p0/verify/p0-v-finals_table_sts.py``
"""

from __future__ import annotations

import importlib.util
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

DS_UM = (0, 66, 133, 265, 400, 663, 1391)
DELTAS_UM = (0, 2, 4, 8, 16)


def main() -> None:
    beam = ref.Beam()
    lam, wl = ref.spectrum_nodes()
    lam2, wl2 = ref.spectrum_nodes(n=96)
    lam3, wl3 = ref.spectrum_nodes(half_sigmas=4.5)
    c, _, _ = ref.field_grid(128, 8.0)
    eta, zeta = np.meshgrid(c, c, indexing="ij")
    keep = np.hypot(eta, zeta) <= 7.0
    eta, zeta = eta[keep], zeta[keep]
    print("d_um delta_um phase_only v_area |v_area-phase| conv band45 pix_max_10 pix_min_10 pix_max_5to10")
    with common.cpu_slots(1):
        for d_um in DS_UM:
            for dl_um in DELTAS_UM:
                d, dl = d_um * 1e-3, dl_um * 1e-3
                fr = ref.Frame(0.2, 0.2, d, dt=(d - dl) / 2.0, trombone=True)
                nodes = (
                    ref.gl_nodes(0.2, 12 + int(3.2 * 0.2 * d / (ref.LAM0_UM * 1e-3 * ref.F_MM))),
                    ref.gl_nodes(0.2, 8),
                )
                j, ia, ib = ref.cross_terms(fr, eta, zeta, beam, lam, wl, nodes=nodes)
                va = ref.v_area(j, ia, ib, d)
                nodes2 = (ref.gl_nodes(0.2, len(nodes[0][0]) + 24), ref.gl_nodes(0.2, 16))
                j2, ia2, ib2 = ref.cross_terms(fr, eta, zeta, beam, lam2, wl2, nodes=nodes2)
                va2 = ref.v_area(j2, ia2, ib2, d)
                j3, ia3, ib3 = ref.cross_terms(fr, eta, zeta, beam, lam3, wl3, nodes=nodes)
                va3 = ref.v_area(j3, ia3, ib3, d)
                po = ref.phase_only_v(0.2, d, dl, lam, wl, n=256)
                i0 = 0.5 * (ia + ib)
                gate = i0 >= 0.1 * i0.max()
                low = (i0 >= 0.05 * i0.max()) & ~gate
                pv = np.abs(j) / i0
                print(
                    f"{d_um:5d} {dl_um:3d} {po:.5f} {va:.5f} {abs(va - po):.1e} {abs(va2 - va):.1e} "
                    f"{abs(va3 - va):.1e} {pv[gate].max():.5f} {pv[gate].min():.5f} {pv[low].max():.5f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
