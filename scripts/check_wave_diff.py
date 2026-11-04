"""Gate check: every file under src/optray/wave or src/optray/optics that differs from tag v1.1 needs a rationale.

python scripts/check_wave_diff.py [--gate N|auto] [--base v1.1] [--handoffs DIR] [--repo DIR]

Plan 374 (optical-bench P0, lane p0-lock). The files are the tracked changes of the working tree against ``--base``
(added, modified, deleted) plus untracked files, limited to the two folders. With no difference the check passes
without a rationale file. Otherwise ``wave-diff-gN.md`` in ``--handoffs`` must hold, for every changed file and in
the same words, an entry of this form (other lines are ignored; one line per field):

    ## `src/optray/optics/paraxial_element.py`
    - reason: why the file changed
    - proof: tests/unit/optics/test_paraxial_oblique.py::test_h0_theta0_is_bit_identical

``proof`` names the test that shows the v1.1 behaviour is kept bit for bit (``path::name`` or ``path::Class::name``,
a ``[param]`` suffix is allowed); the test file must exist in ``--repo`` and define that function. Give one ``proof``
line per test. The file lists every difference from v1.1 up to that gate, not only the newest ones.

``--gate auto`` (default) is the number after the newest ``bench-gK`` tag, 0 while none exists. ``--handoffs`` defaults
to ``.omc/handoffs`` of the main checkout, found from ``git rev-parse --git-common-dir`` so that a lane worktree
reads the same folder as the lead. Exit status 1 when anything is unexplained.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = "v1.1"
WATCHED = ("src/optray/wave", "src/optray/optics")
HEADING = re.compile(r"#{1,6}\s+`?([^`\s]*[/\\][^`\s]+)`?\s*")
FIELD = re.compile(r"\s*[-*]?\s*(reason|proof)\s*:\s*(.*?)\s*", re.IGNORECASE)


def git(repo: Path, *args: str) -> bytes:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout


def changed_files(repo: Path, base: str = DEFAULT_BASE) -> dict[str, str]:
    """Repo-relative path -> A, M, D or T for the watched folders; a rename counts as a delete plus an add."""
    tracked = git(repo, "diff", "--name-status", "--no-renames", "-z", base, "--", *WATCHED).decode("utf-8")
    fields = tracked.split("\0")
    changed = {path: status[0] for status, path in zip(fields[0::2], fields[1::2], strict=False)}
    untracked = git(repo, "ls-files", "--others", "--exclude-standard", "-z", "--", *WATCHED).decode("utf-8")
    changed.update({path: "A" for path in untracked.split("\0") if path})
    return dict(sorted(changed.items()))


def default_handoffs(repo: Path) -> Path:
    common = git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir").decode("utf-8").strip()
    return Path(common).parent / ".omc" / "handoffs"


def next_gate(repo: Path) -> int:
    tags = git(repo, "tag", "--list", "bench-g*").decode("utf-8").split()
    done = [int(m.group(1)) for t in tags if (m := re.fullmatch(r"bench-g(\d+)", t))]
    return max(done, default=-1) + 1


def parse_rationale(text: str) -> tuple[dict[str, dict[str, Any]], list[str]]:
    entries: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    current: dict[str, Any] | None = None
    for line in text.splitlines():
        head = HEADING.fullmatch(line)
        if head:
            path = head.group(1).replace("\\", "/").removeprefix("./")
            if path in entries:
                problems.append(f"{path}: two entries in the rationale file")
            current = entries.setdefault(path, {"reason": "", "proofs": []})
            continue
        field = FIELD.fullmatch(line)
        if current is None or field is None:
            continue
        value = field.group(2).strip("`").strip()
        if field.group(1).lower() == "reason":
            current["reason"] = current["reason"] or value
        elif value:
            current["proofs"].append(value)
    return entries, problems


def proof_problems(repo: Path, path: str, proof: str) -> list[str]:
    file, _, name = proof.partition("::")
    test = re.sub(r"\[.*\]$", "", name.rsplit("::", 1)[-1])
    if not (file.startswith("tests/") and file.endswith(".py") and ".." not in file.split("/") and test):
        return [f"{path}: proof {proof!r} must look like tests/<dir>/test_x.py::test_name"]
    if not (repo / file).is_file():
        return [f"{path}: proof {proof!r}: no such test file"]
    source = (repo / file).read_text(encoding="utf-8")
    if not re.search(rf"^\s*(?:async\s+)?def\s+{re.escape(test)}\s*\(", source, re.M):
        return [f"{path}: proof {proof!r}: {file} defines no function {test}"]
    return []


def check(repo: Path, base: str, gate: int, handoffs: Path) -> tuple[dict[str, str], list[str], list[str]]:
    """(changed files, problems, changed files that have no entry at all)."""
    changed = changed_files(repo, base)
    if not changed:
        return changed, [], []
    rationale = handoffs / f"wave-diff-g{gate}.md"
    if not rationale.is_file():
        return changed, [f"{rationale}: missing, and {len(changed)} file(s) differ from {base}"], list(changed)
    entries, problems = parse_rationale(rationale.read_text(encoding="utf-8-sig"))
    missing: list[str] = []
    for path in changed:
        entry = entries.get(path)
        if entry is None:
            problems.append(f"{path}: no entry in {rationale.name}")
            missing.append(path)
            continue
        if not entry["reason"]:
            problems.append(f"{path}: entry has no 'reason:'")
        if not entry["proofs"]:
            problems.append(f"{path}: entry has no 'proof:' (the bit-identical test)")
        for proof in entry["proofs"]:
            problems += proof_problems(repo, path, proof)
    return changed, problems, missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", default="auto", help="N of wave-diff-gN.md, or auto (default)")
    ap.add_argument("--base", default=DEFAULT_BASE, help="tag or commit to diff against (default %(default)s)")
    ap.add_argument("--handoffs", type=Path, default=None, help="folder with wave-diff-gN.md (default: main checkout)")
    ap.add_argument("--repo", type=Path, default=ROOT, help="checkout to check (default: this one)")
    args = ap.parse_args(argv)
    try:
        gate = next_gate(args.repo) if args.gate == "auto" else int(args.gate)
        handoffs = args.handoffs or default_handoffs(args.repo)
        changed, problems, missing = check(args.repo, args.base, gate, handoffs)
    except (RuntimeError, ValueError) as err:
        print(f"check_wave_diff: {err}", file=sys.stderr)
        return 2
    print(f"{len(changed)} file(s) under {', '.join(WATCHED)} differ from {args.base} (gate {gate})")
    for path, status in changed.items():
        print(f"  {status} {path}")
    for line in problems:
        print(line, file=sys.stderr)
    if missing:
        print(f"\nadd to {handoffs / f'wave-diff-g{gate}.md'}:", file=sys.stderr)
        for path in missing:
            print(f"\n## `{path}`\n- reason: ...\n- proof: tests/unit/<area>/test_<x>.py::test_<name>", file=sys.stderr)
    print("wave diff explained" if not problems else f"wave diff NOT explained: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
