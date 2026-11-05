"""Runs this verifier's long checks one after another inside one CPU slot (preamble 8a; verifier p0-v-reverse).

Each line of the queue file is a command line of arguments to ``python``; the children run in the slot this process
holds.

Run: ``uv run python scripts/bench_p0/verify/p0-v-reverse_driver.py <queue file> <log file>``. The queue file is read
again
after each command, so lines appended while it runs are picked up; a line beginning with ``#`` is skipped, and a
finished
line is remembered by its text in ``<log file>.done``.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402


def main() -> None:
    queue, log = Path(sys.argv[1]), Path(sys.argv[2])
    done_file = Path(str(log) + ".done")
    done = set(done_file.read_text(encoding="utf-8").splitlines()) if done_file.exists() else set()
    with common.cpu_slots(1), log.open("a", encoding="utf-8") as out:
        while True:
            lines = [ln.strip() for ln in queue.read_text(encoding="utf-8").splitlines()]
            todo = [ln for ln in lines if ln and not ln.startswith("#") and ln not in done]
            if not todo:
                return
            line = todo[0]
            out.write(f"=== {time.strftime('%H:%M:%S')} {line}\n")
            out.flush()
            subprocess.run([sys.executable, *shlex.split(line)], stdout=out, stderr=subprocess.STDOUT, check=False)
            done.add(line)
            with done_file.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            out.write(f"=== {time.strftime('%H:%M:%S')} finished\n")
            out.flush()


if __name__ == "__main__":
    main()
