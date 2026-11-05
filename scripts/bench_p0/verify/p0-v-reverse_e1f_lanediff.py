"""Why this verifier's map and E1f's differ on some failing cases (verifier p0-v-reverse; plan line 402).

Three cases where the two rel L2 differ by more than a factor 3, while the power agrees: w0 = 2 gap 45; w0 = 2.5 gap
44.467 and
gap 45.467. Runs E1f's own ``run_pair`` (the thing under test) and reads the same two fields with E1f's
``compare_fields``
and with this verifier's ``compare_fields``; then builds this verifier's scene with and without an ``input_field``.
So the difference lands in the estimator, the build path or the scene.

Run: ``uv run python scripts/bench_p0/verify/p0-v-reverse_e1f_lanediff.py``.
"""

from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import e1_f_reverse as L  # noqa: E402

S = importlib.import_module("p0-v-reverse_scene")


def main() -> None:
    grid = L._grid()
    with common.cpu_slots(1):
        for w0, gap in ((2.0, 45.0), (2.5, 44.4667965), (2.5, 45.4667965)):
            layout = L.Layout(L.LA1131, w0, gap)
            arm, ref = L.run_pair(layout, grid, "ray", None)
            f, r = arm.field_path, ref.field_path
            lane = L.compare_fields(f, r)
            mine = S.compare_fields(f, r)
            own = S.build(S.folded_la1131(gap, 100.0), w0, n=512, waist_s=-100.0)
            own_u = S.build(S.unfolded_la1131(gap, 100.0), w0, n=512, waist_s=-100.0)
            f2, r2 = own.at(own.s_range()[1]), own_u.at(own_u.s_range()[1])
            print(
                f"w0={w0} gap={gap:.3f}: lane fields, lane compare {lane['rel_i']:.3e}, my compare "
                f"{mine['rel_l2']:.3e}, "
                f"P {lane['power_folded'] / lane['power_reference']:.5f}, n {f.u.shape[1]} dx {f.dx:.4f} | my "
                f"fields, my "
                f"compare {S.compare_fields(f2, r2)['rel_l2']:.3e}, P {S.power(f2) / S.power(r2):.5f}, n "
                f"{f2.u.shape[1]} "
                f"dx {f2.dx:.4f} | lane reference vs my reference {S.compare_fields(r, r2)['rel_l2']:.3e} "
                f"| end s {arm.s_mm if hasattr(arm, 's_mm') else math.nan}, warn {[c for c, _ in arm.warnings]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
