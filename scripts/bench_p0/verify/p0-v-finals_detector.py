"""p0-v-finals: trying to fail the detector ladder's rows (``e2_samples.detector_row``, plan E2 protocol line 415).

The row reads a base map. Here the base map is the independent reference's own, at 1024² (no job, no proto), so the
rows' readings are checked against a map the lane did not make, then defects are planted in that map:

  * the ladder continued below its last rung: which n really fails on this scene;
  * a ripple on an arm, on the mutual term, at chosen periods in pixels of the 256² grid, near Nyquist and at exactly
    the coarse pitch, where the coarse samples cannot see it at all and the coarse sum takes all of it as DC;
  * a ripple only below the 10 % gate.

A row that stays quiet on a planted defect larger than its limit is a row that cannot fail.

Run: ``uv run python scripts/bench_p0/verify/p0-v-finals_detector.py``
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

import e2_samples as e2  # noqa: E402  the row under test

LAM = 0.53
N = 1024


def base_maps(beam: ref.Beam, a: float, d_um: float, half: float) -> tuple[e2.Maps, float]:
    d = d_um * 1e-3
    fr = ref.Frame(a, a, d)
    dx = 2.0 * half / N
    c = (np.arange(N) - N // 2) * dx
    rows, cols = np.meshgrid(c, c, indexing="ij")
    s = a * abs(1.0 - fr.s_a / ref.F_MM)
    keep = np.hypot(np.abs(cols - d / 2.0) - d / 2.0, np.abs(rows)) <= 0.5 * s + 2.5 * 2.0
    j, ia, ib = ref.cross_terms(fr, cols[keep], rows[keep], beam)

    def full(values: np.ndarray, dtype) -> np.ndarray:
        out = np.zeros(cols.shape, dtype)
        out[keep] = values
        return out

    return e2.Maps(0.25 * full(ia, float), 0.25 * full(ib, float), 0.25 * full(j, complex), N), dx


def show(tag: str, row: dict) -> None:
    ch = row["change"]
    verdict = "passes ¼" if e2.passes_quarter(ch) else "FAILS ¼"
    print(
        f"  {tag:44s} dI {ch['i_rel_l2']:.2e} (¼ {e2.QUARTER['i_rel_l2']:.2e}), dV {ch['v_usage']:.3f}, "
        f"area {ch['area_usage']:.3f} (¼ {e2.QUARTER['v_usage']}) {verdict}",
        flush=True,
    )


def main() -> None:
    beam = ref.Beam()
    frames = [
        ("near u=1.5 + λ/4", 0.2, 397.5 + LAM / 4.0, 8.0),
        ("far u=2.5 + λ/4", 1.0, 132.5 + LAM / 4.0, 9.5),
        ("far u=5.5", 1.0, 291.5, 9.5),
    ]
    with common.cpu_slots(1):
        for name, a, d_um, half in frames:
            print(name, flush=True)
            base, dx = base_maps(beam, a, d_um, half)
            for n in (512, 256, 128, 64, 32, 16):
                show(f"ladder n = {n}", e2.detector_row(base, n))
            rows, cols = np.meshgrid((np.arange(N) - N // 2) * dx, (np.arange(N) - N // 2) * dx, indexing="ij")
            dx256 = 2.0 * half / 256
            for period_px, eps in ((5.0, 1e-2), (3.0, 1e-2), (2.2, 1e-2), (3.0, 1e-3), (5.0, 1e-3)):
                ripple = 1.0 + eps * np.cos(2.0 * np.pi * cols / (period_px * dx256))
                planted = e2.Maps(base.ia * ripple, base.ib * ripple, base.mutual * ripple, N)
                show(f"I ripple ε={eps:g}, {period_px:g} px of 256²", e2.detector_row(planted, 256))
            for period_px, eps in ((3.0, 0.2), (2.2, 0.2), (3.0, 0.02)):
                ripple = 1.0 + eps * np.cos(2.0 * np.pi * cols / (period_px * dx256))
                planted = e2.Maps(base.ia, base.ib, base.mutual * ripple, N)
                show(f"mutual ripple ε={eps:g}, {period_px:g} px of 256²", e2.detector_row(planted, 256))
            # period exactly the coarse pitch: every coarse sample lands on the same phase
            for eps in (0.5, 0.05):
                ripple = 1.0 + eps * np.cos(2.0 * np.pi * cols / dx256)
                planted = e2.Maps(base.ia, base.ib, base.mutual * ripple, N)
                show(f"mutual, period = coarse pitch, ε={eps:g}", e2.detector_row(planted, 256))
            # below the gate: the same ripple only where the arms are under 10 %
            total = base.ia + base.ib
            dim = total < 0.1 * total.max()
            ripple = 1.0 + np.where(dim, 0.5 * np.cos(2.0 * np.pi * cols / (3.0 * dx256)), 0.0)
            planted = e2.Maps(base.ia, base.ib, base.mutual * ripple, N)
            show("mutual ripple ε=0.5, under the 10 % gate only", e2.detector_row(planted, 256))
            planted = e2.Maps(base.ia * ripple, base.ib * ripple, base.mutual * ripple, N)
            show("I ripple ε=0.5, under the 10 % gate only", e2.detector_row(planted, 256))


if __name__ == "__main__":
    main()
