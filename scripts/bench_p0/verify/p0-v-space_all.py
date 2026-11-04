"""Verifier p0-v-space: run the checks one after the other under one `common.cpu_slots(1)`.

    uv run python scripts/bench_p0/verify/p0-v-space_all.py OUT_DIR [STEP ...]

Without steps, every step of `STEPS`. A step is `name:script:args`; its output goes to OUT_DIR/name.json and name.log.
Children of a process holding slots take none of their own (`common.cpu_slots`), so the queue waits for a slot once.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402

STEPS = {
    "sts_table": ("p0-v-space_sts.py", ["table"]),
    "sts_plant": ("p0-v-space_sts.py", ["plant"]),
    "far": ("p0-v-space_driver.py", ["far"]),
    "l5_near": (
        "p0-v-space_l5.py",
        ["near15", "near15q", "near15off", "low25", "low25off", "low105", "low105off", "sw", "swoff"],
    ),
    "l5_far": ("p0-v-space_l5.py", ["far25", "far25q", "far415", "far415q", "far415off", "mixed", "mixedoff"]),
    "nyquist_fields": ("p0-v-space_nyquist.py", ["fields"]),
    "nyquist_detector": ("p0-v-space_nyquist.py", ["detector"]),
    "nyquist_job": ("p0-v-space_nyquist.py", ["job"]),
    "parity": ("p0-v-space_straight.py", ["parity"]),
    "tilt": ("p0-v-space_straight.py", ["tilt"]),
    "lens": ("p0-v-space_straight.py", ["lens"]),
    "mirrors": ("p0-v-space_straight.py", ["mirrors"]),
    "folding": ("p0-v-space_straight.py", ["folding"]),
    "refuse": ("p0-v-space_straight.py", ["refuse"]),
    "sli_table": ("p0-v-space_sli.py", ["table"]),
    "sli_offset": ("p0-v-space_sli.py", ["offset"]),
    "sli_offsetv": ("p0-v-space_sli.py", ["offsetv"]),
    "sli_others": ("p0-v-space_sli.py", ["others"]),
    "det": ("p0-v-space_repairs.py", ["det"]),
    "four": ("p0-v-space_repairs.py", ["four"]),
    "near": ("p0-v-space_driver.py", ["near"]),
    "defects": ("p0-v-space_driver.py", ["defects"]),
    "refcheck": ("p0-v-space_driver.py", ["refcheck"]),
    "sphere": ("p0-v-space_driver.py", ["sphere"]),
    "overlap": ("p0-v-space_driver.py", ["overlap"]),
    "capz": ("p0-v-space_driver.py", ["capz"]),
    "pixelrule": ("p0-v-space_driver.py", ["pixelrule"]),
    "ev": ("p0-v-space_driver.py", ["ev"]),
    "rule": ("p0-v-space_driver.py", ["rule"]),
    "pixelrule2": ("p0-v-space_driver.py", ["pixelrule2"]),
    "mrule": ("p0-v-space_mrule.py", []),
    "ref": ("p0-v-space_ref.py", []),
}


def main() -> int:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    names = sys.argv[2:] or list(STEPS)
    with common.cpu_slots(1):
        for name in names:
            script, args = STEPS[name]
            out = out_dir / f"{name}.json"
            log = out_dir / f"{name}.log"
            start = time.perf_counter()
            command = [sys.executable, "-W", "ignore", str(HERE / script), *args]
            if script != "p0-v-space_ref.py":
                command += ["--out", str(out)]
            with log.open("w", encoding="utf-8") as handle:
                done = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False)
            print(f"{name}: exit {done.returncode}, {time.perf_counter() - start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
