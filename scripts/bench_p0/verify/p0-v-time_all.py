"""Verifier p0-v-time: run this lane's check sections one after the other under one CPU slot, each writing its own log.

    uv run python scripts/bench_p0/verify/p0-v-time_all.py <log folder> ts:frames jobs:sd levels:direct gates:plants

`<script>:<section>[,<section>]` names `p0-v-time_<script>.py` and its arguments. The children see the parent's slot, so
they take none of their own (common.cpu_slots). A section that fails is reported and the next one runs.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402


def main() -> None:
    logs = Path(sys.argv[1])
    logs.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    with common.cpu_slots(1):
        print("slot taken", flush=True)
        for item in sys.argv[2:]:
            script, _, sections = item.partition(":")
            path = logs / f"{item.replace(':', '_').replace(',', '_')}.txt"
            command = [sys.executable, "-u", str(here / f"p0-v-time_{script}.py"), *sections.split(",")]
            with path.open("w", encoding="utf-8") as out:
                code = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=False).returncode
            print(f"{item}: exit {code}, log {path}", flush=True)


if __name__ == "__main__":
    main()
