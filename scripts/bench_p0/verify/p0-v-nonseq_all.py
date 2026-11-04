"""E6 verifier p0-v-nonseq: every check in one process tree under one CPU slot (preamble rule 8a, one run per lane).

Children inherit the slot through ``common``'s environment variable, so they do not queue again. Each child writes its table
to the system temp folder and its console lines to ``<temp>/p0-v-nonseq_all.<check>.log``.

Run: uv run python scripts/bench_p0/verify/p0-v-nonseq_all.py [check ...]
Checks: 11a 05 04real 04syn 04con 06 07 08 09 10 03 01 02
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402

NO_MP = ["uv", "run", "python"]
MP = ["uv", "run", "--with", "mpmath", "python"]
CHECKS = {
    "11a": (NO_MP, "p0-v-nonseq_11_lane_rays.py", ["--part", "a"]),
    "05": (NO_MP, "p0-v-nonseq_05_filter.py", ["--n", "100000"]),
    "11bc": (NO_MP, "p0-v-nonseq_11_lane_rays.py", ["--part", "bc", "--n-truth", "3000"]),
    "04real": (NO_MP, "p0-v-nonseq_04_roots.py", ["--part", "real", "--n", "800"]),
    "04syn": (NO_MP, "p0-v-nonseq_04_roots.py", ["--part", "synthetic", "--n", "800"]),
    "04con": (NO_MP, "p0-v-nonseq_04_roots.py", ["--part", "conic", "--n", "150"]),
    "06": (NO_MP, "p0-v-nonseq_06_fullpath.py", ["--n", "600"]),
    "07": (MP, "p0-v-nonseq_07_cap.py", ["--part", "abcd"]),
    "08": (MP, "p0-v-nonseq_08_teps.py", []),
    "09": (NO_MP, "p0-v-nonseq_09_speed.py", []),
    "10": (MP, "p0-v-nonseq_10_diverged.py", ["--n", "200000"]),
}


def main() -> None:
    wanted = sys.argv[1:] or list(CHECKS)
    with common.cpu_slots(1):
        for name in wanted:
            runner, script, args = CHECKS[name]
            log = Path(tempfile.gettempdir()) / f"p0-v-nonseq_all.{name}.log"
            started = time.perf_counter()
            with open(log, "w", encoding="utf-8") as fh:
                code = subprocess.call(
                    [*runner, str(HERE / script), *args],
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
            print(f"{name} exit {code} in {time.perf_counter() - started:.0f} s, log {log}", flush=True)


if __name__ == "__main__":
    main()
