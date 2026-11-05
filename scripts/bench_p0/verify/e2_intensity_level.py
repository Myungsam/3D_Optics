"""Does ``세기 rel L2 (조밀 기준)`` pass with no free scale? ``e2_samples.score`` fits one; the plan's limit has none.

p0-v-finals found this on S-S (R2) and measured S-S and S-TS with its own reference. This reads the driver's reference
for the scenes that have one, each final combination, both ways. Read only. Run from ``scripts/bench_p0``, short queue:

    uv run --no-sync python verify/e2_intensity_level.py

Run and results: ``e2_intensity_level.md``.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import e2_samples as e2
from proto import metrics as mt

LIMIT = 5e-3
SCENES = ("S-T", "S-D", "S-L", "S-L-B", "S-TS", "S-EV-lowtilt", "S-W-lowtilt", "S-LI")


def main() -> int:
    over = 0
    with common.cpu_slots(1):
        for name in SCENES:
            detail = json.loads((common.results_dir() / f"{e2.exp_name(name)}.detail.json").read_text(encoding="utf-8"))
            scenes = {case.label: case for case in e2.scene_cases(name)}
            for entry in detail["cases"]:
                case = scenes[entry["label"]]
                reference = e2.reference_maps(case.scene)
                if reference is None:
                    print(f"{name} {entry['label']}: no reference", flush=True)
                    continue
                run = e2.run_case(case, e2.config_from(entry["final"]), reference, keep_maps=True)
                sub = run.maps.at(reference.mutual.shape[0])
                scale = float(np.sum(sub.intensity * reference.intensity) / np.sum(reference.intensity**2))
                fitted = mt.rel_l2(sub.intensity / scale, reference.intensity)
                plain = mt.rel_l2(sub.intensity, reference.intensity)
                over += plain > LIMIT
                print(f"{name} {entry['label']}: fitted {fitted:.3e}, none {plain:.3e}, scale {scale:.6f}", flush=True)
    print(f"frames over {LIMIT:g} with no scale: {over}", flush=True)
    return 1 if over else 0


if __name__ == "__main__":
    raise SystemExit(main())
