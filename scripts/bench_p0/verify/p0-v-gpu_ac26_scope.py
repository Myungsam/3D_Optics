"""Verifier p0-v-gpu, AC-26: which surface kinds do the reference scenes hold, and what does "one displayed pixel" mean?

No GPU. Lists the kinds in ``fast_gpu.reference_scenes()``, the scenes the proposed ``ac26.*`` come from, against the
four kinds of the row (409), and prints the pixel size of each view the lane names, with the zoom at which 2.3e-4 mm
reaches 1 px. The plan states neither a window nor a zoom; 1080 px is the lane's assumption.

Re-run: ``uv run python scripts/bench_p0/verify/p0-v-gpu_ac26_scope.py``.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402,F401
from proto import fast_gpu as fg  # noqa: E402


def main() -> None:
    total: Counter = Counter()
    for label, scene, offset in fg.reference_scenes():
        table = fg.table_from_scene(scene, offset=offset)
        kinds = Counter(row.surface.kind for row in table.rows)
        files = sorted({row.label.split(":")[0] for row in table.rows if ":" in row.label})
        total.update(kinds)
        print(f"{label:18s} {dict(kinds)} lens parts {files}")
    print("all reference scenes:", dict(total))
    print("TOROIDAL and ODDASPHE in the reference scenes:", total["TOROIDAL"], total["ODDASPHE"])

    limit = 2.3e-4
    window_px = 1080
    print(f"\nthe proposed position limit {limit} mm, window height {window_px} px (the lane's assumption):")
    for name, height_mm in (
        ("smallest reference scene fitted (S-ML, 177.4 mm)", 177.4),
        ("demo_scene fitted (740 mm)", 740.0),
        ("the 3 mm rod filling the window", 3.0),
        ("S-LI detector, 0.3 mm", 0.3),
    ):
        pixel = height_mm / window_px
        print(f"  {name:50s} 1 px = {pixel:.3e} mm, limit = {limit / pixel:.3g} px")
    print(f"  the limit reaches 1 px when the window shows {limit * window_px:.3f} mm")


if __name__ == "__main__":
    main()
