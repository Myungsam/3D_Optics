"""Runs the optical-bench P0 experiments and writes the report (plan lines 387-434, lane sheet row p0-harness).

    uv run python scripts/bench_p0/run_all.py                    # the whole registry
    uv run python scripts/bench_p0/run_all.py --only E1a E2.S-T  # by ID; E2 means every E2.*, E2x every E2x.*
    uv run python scripts/bench_p0/run_all.py --quick            # OPTRAY_BENCH_QUICK=1: smoke test, results outside
                                                                 # the repo (see common.results_dir)
    uv run python scripts/bench_p0/run_all.py --timed            # lead's drain only: OPTRAY_BENCH_OFFICIAL=1 per child

``REGISTRY`` is the explicit list of the fixed names in the lane sheet; there is no folder discovery. Each entry runs as
its own subprocess, one after the other, and takes its own locks; this parent holds none. A missing script is marked
``미실행`` and the run goes on. A child that crashes is reported and the run goes on; the exit code is then 1.
``--timed`` also passes ``--timed`` to ``e2_samples.py``, which runs only the final combination in that mode (lane row
p0-samples). A verdict is proposed by the experiment; this table only shows it, and a result file the child did not
rewrite shows as ``결과 없음`` instead of an old verdict. A lane runs its own script directly: ``report_tables.md`` in
``results/`` belongs to the lead's report step.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import common


@dataclass(frozen=True)
class Entry:
    exp: str
    script: str
    args: tuple[str, ...] = ()
    timed_args: tuple[str, ...] = ()
    gating: bool = True


E2_SCENES = ("S-T", "S-S", "S-D", "S-L", "S-L-B", "S-TS")
# results E2x.*, not in the plan's E2 row, non-gating (lane row p0-e2-extra); the low-tilt pair is what serves AC-34
E2X_SCENES = ("S-EV", "S-W", "S-LI", "S-EV-lowtilt", "S-W-lowtilt")

REGISTRY: tuple[Entry, ...] = (
    Entry("E1a", "e1_a_geometry.py"),
    Entry("E1b", "e1_b_parity.py"),
    Entry("E1c", "e1_c_phase_closure.py"),
    Entry("E1d", "e1_d_two_arm.py"),
    Entry("E1e", "e1_e_lens_arm.py"),
    Entry("E1f", "e1_f_reverse.py"),
    Entry("E1g", "e1_g_ideal_lens.py"),
    Entry("E1h", "e1_h_stop.py"),
    Entry("E1i", "e1_i_cyl45.py"),
    *(Entry(f"E2.{s}", "e2_samples.py", ("--scene", s), ("--timed",)) for s in E2_SCENES),
    *(Entry(f"E2x.{s}", "e2_samples.py", ("--scene", s), ("--timed",), gating=False) for s in E2X_SCENES),
    Entry("E3", "e3_preview.py"),
    Entry("E4", "e4_view.py"),
    Entry("E5", "e5_sag.py"),
    Entry("E6", "e6_nonseq.py"),
    Entry("E7", "e7_vector.py"),
    Entry("E8", "e8_step.py"),
    Entry("E9", "e9_f64.py"),
)


@dataclass(frozen=True)
class Row:
    exp: str
    status: str
    verdict: str
    seconds: float | None = None


def select(registry: Sequence[Entry], only: Sequence[str] | None) -> list[Entry]:
    """The entries named by ``only`` (IDs or the groups E2, E2x), in registry order; all of them for ``None``."""
    if only is None:
        return list(registry)
    tokens = [token for item in only for token in item.split(",") if token]
    unknown = [t for t in tokens if not any(e.exp == t or e.exp.startswith(f"{t}.") for e in registry)]
    if unknown:
        raise ValueError(f"unknown experiment IDs {unknown}; known: {[e.exp for e in registry]}")
    return [e for e in registry if any(e.exp == t or e.exp.startswith(f"{t}.") for t in tokens)]


def _mtime(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


def _verdict_of(entry: Entry, before: int | None) -> str:
    if _mtime(common.result_path(entry.exp)) in (None, before):
        return "결과 없음"
    try:
        return str((common.read_result(entry.exp) or {}).get("verdict", "결과 손상"))
    except ValueError:
        return "결과 손상"


def run_entry(entry: Entry, scripts_dir: Path, env: dict[str, str], timed: bool) -> Row:
    script = scripts_dir / entry.script
    if not script.is_file():
        return Row(entry.exp, common.NOT_RUN, common.NOT_RUN)
    args = [*entry.args, *(entry.timed_args if timed else ())]
    print(f"--- {entry.exp}: {' '.join([entry.script, *args])}", flush=True)
    before = _mtime(common.result_path(entry.exp))
    start = time.perf_counter()
    code = subprocess.run([sys.executable, str(script), *args], cwd=common.REPO, env=env, check=False).returncode
    seconds = time.perf_counter() - start
    return Row(entry.exp, "완료" if code == 0 else f"실패 (rc={code})", _verdict_of(entry, before), seconds)


def print_table(rows: Sequence[Row]) -> None:
    print(f"{'실험':<12} {'상태':<14} {'판정':<10} 시간")
    for row in rows:
        seconds = "-" if row.seconds is None else f"{row.seconds:.1f} s"
        print(f"{row.exp:<12} {row.status:<14} {row.verdict:<10} {seconds}")


def main(argv: Sequence[str] | None = None, *, scripts_dir: Path = common.BENCH_P0) -> int:
    from make_report import write_report

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="ID", help="experiment IDs, or the groups E2 and E2x")
    parser.add_argument("--quick", action="store_true", help="OPTRAY_BENCH_QUICK=1: smallest useful grids")
    parser.add_argument("--timed", action="store_true", help="OPTRAY_BENCH_OFFICIAL=1 for each child (lead only)")
    args = parser.parse_args(argv)
    try:
        entries = select(REGISTRY, args.only)
    except ValueError as exc:
        parser.error(str(exc))

    if args.quick:
        os.environ["OPTRAY_BENCH_QUICK"] = "1"  # this process reads results from the same quick folder
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("OPTRAY_BENCH_OFFICIAL", None)
    if args.timed:
        env["OPTRAY_BENCH_OFFICIAL"] = "1"

    rows = [run_entry(entry, scripts_dir, env, args.timed) for entry in entries]
    print_table(rows)
    report = write_report(REGISTRY)
    print(f"보고서: {report}")
    return 1 if any(row.status.startswith("실패") for row in rows) else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
