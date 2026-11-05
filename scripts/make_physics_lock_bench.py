"""Freeze and check the bench physics lock: the AC-24..63 tolerances of the optical-bench plan, pinned at G0.

python scripts/make_physics_lock_bench.py --write [--allow-rewrite]  # regenerate tests/data/physics_lock_bench.json
python scripts/make_physics_lock_bench.py --check                    # verify the tree against the lock (exit 1: drift)

Plan 372 and 432 (optical-bench P0, gate G0; lane p0-lock-bench). The v1.1 lock (make_physics_lock.py) is the model.
This one is built from the working tree: the committed plan copy docs/plans/optical-bench-plan.md and the P0 results,
never ``.omc/``. What it holds:

rows        for AC-24..AC-63 the plan's table row (the line that starts ``| AC-NN |``): the text, verbatim, and its
            sha256 (CRLF/CR folded to LF, nothing else normalized: a changed digit counts). The text stays in the
            lock so that it reads on its own and no tolerance is ever transcribed by hand.
sections    the same for plan §6.1..§6.12 and §6.4b, which the rows defer to: the ``### 6.x`` heading up to the next
            heading of level 1-3 (so a ``##`` ends §6.12), without trailing blank lines and ``---`` rules; a code
            fence hides its lines from the heading rule.
constants   every ``acNN.*`` proposal (NN = 24..63) of scripts/bench_p0/results/*.json (``*.detail.json`` skipped,
            other proposal keys not locked): ``{"value", "from", "status"}``, ``from`` being the result file's name
            without ``.json``. Status is ``proposed``, or ``not_adopted`` plus a ``reason`` for what NOT_ADOPTED
            below names (a key ending in "." is a prefix, any other key must match exactly). A key in two result
            files is an error.
decisions   the only way to let a change through, edited by hand in the lock file and kept by ``--write``. Each
            entry is ``{"date", "who", "text", "target"}``: an ISO date, ``who`` exactly ``"user"``, a non-empty
            text and a target ``row:AC-NN``, ``section:6.x`` or ``constant:acNN.key`` (NN = 24..63). A decision lets
            its own target differ from the lock (changed, removed or added) and no other, in ``--check`` and in
            ``--write``, for as long as it stays in the list. Anything malformed is a lock problem, waives nothing.
            {"date": "2026-11-06", "who": "user", "target": "row:AC-33", "text": "FWHM limit widened to 3 %: ..."}

``--check`` fails (exit 1) on a row, section or constant that differs from the lock and that no decision names, and
on a malformed lock. When tests/data/ac_constants.toml has tables ``[ac24]``..``[ac63]`` (M1 adds them), it also
compares each of their keys that is a ``proposed`` constant, numbers as numbers (``10`` equals ``10.0``); a mismatch
fails unless a decision names ``constant:<key>``. A ``not_adopted`` constant is not compared.

``--write`` builds the lock from the tree and keeps the existing lock's decisions. While an existing lock differs
from the tree in anything no decision names, it refuses (exit 1) unless ``--allow-rewrite`` is given: otherwise a
regeneration would launder a tolerance change. Without a lock it just writes. Exit 2 is an error (unreadable input,
a malformed lock file).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = ROOT / "tests" / "data" / "physics_lock_bench.json"
PLAN_PATH = "docs/plans/optical-bench-plan.md"
RESULTS_PATH = "scripts/bench_p0/results"
TOML_PATH = "tests/data/ac_constants.toml"
SCHEMA = 1
AC_FIRST, AC_LAST = 24, 63
ROW_KEYS = tuple(f"AC-{n}" for n in range(AC_FIRST, AC_LAST + 1))
SECTION_KEYS = ("6.1", "6.2", "6.3", "6.4", "6.4b", "6.5", "6.6", "6.7", "6.8", "6.9", "6.10", "6.11", "6.12")
ROW = re.compile(r"\| AC-(\d\d) \|")
HEADING = re.compile(r"#{1,3} ")
SECTION = re.compile(r"### (6\.\d+[a-z]?)(?:\s|$)")
SECTION_ID = re.compile(r"6\.\d+[a-z]?")
CONSTANT = re.compile(r"ac(\d\d)\..+")
STATUSES = ("proposed", "not_adopted")
DECISION_KEYS = {"date", "who", "text", "target"}
# proposal key prefix (ends with ".") or exact key -> why it is not adopted; kept by hand
NOT_ADOPTED = {
    "ac27.": "p0-v-gpu: z fails too on 45-940 and max_normal_rad isn't a bound (7 of 36 seeds over); "
    "user decides at G0",
    "ac38.t0_geometric_limit": "p0-v-preview: doesn't stand",
}
RECIPE = {
    "rows": "the plan line that starts '| AC-NN |' (AC-24..63), verbatim; "
    "sha256 of its UTF-8 text after folding CRLF and CR to LF",
    "sections": "plan lines from a '### 6.x' heading to the next heading of level 1-3 (fences respected), without "
    "trailing blank lines and '---' rules, joined with LF; sha256 as for rows",
    "constants": "proposals acNN.* (NN = 24..63) of scripts/bench_p0/results/*.json without *.detail.json: value as "
    "stored, from = file name without .json, status proposed or not_adopted (with a reason)",
}


def fold_newlines(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=repr)


def in_scope(key: str) -> bool:
    found = CONSTANT.fullmatch(key)
    return found is not None and AC_FIRST <= int(found[1]) <= AC_LAST


def not_adopted_reason(key: str) -> str | None:
    for pattern, reason in NOT_ADOPTED.items():
        if key == pattern or (pattern.endswith(".") and key.startswith(pattern)):
            return reason
    return None


# --------------------------------------------------------------------------- build


def scan_plan(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """The AC-24..63 rows and the §6 sections of the plan text, keyed ``AC-NN`` and ``6.x``."""
    rows: dict[str, str] = {}
    sections: dict[str, list[str]] = {}
    first_line: dict[str, int] = {}
    current: list[str] | None = None
    fenced = False
    for number, line in enumerate(text.split("\n"), 1):
        fenced ^= line.startswith("```")
        if not fenced and HEADING.match(line):
            found = SECTION.match(line)
            current = None
            if found:
                key = found[1]
                if key in sections:
                    raise ValueError(
                        f"{PLAN_PATH}: section {key} has two headings (lines {first_line[key]} and {number})"
                    )
                first_line[key] = number
                current = sections[key] = [line]
        elif current is not None:
            current.append(line)
        found = None if fenced else ROW.match(line)
        if found and AC_FIRST <= int(found[1]) <= AC_LAST:
            key = f"AC-{found[1]}"
            if key in rows:
                raise ValueError(f"{PLAN_PATH}: {key} has two rows (lines {first_line[key]} and {number})")
            first_line[key] = number
            rows[key] = line
    return rows, {key: _trimmed(lines) for key, lines in sections.items()}


def _trimmed(lines: list[str]) -> str:
    end = len(lines)
    while lines[end - 1].strip() in ("", "---"):
        end -= 1
    return "\n".join(lines[:end])


def read_constants(results: Path) -> dict[str, dict[str, Any]]:
    if not results.is_dir():
        raise ValueError(f"{RESULTS_PATH}: missing")
    constants: dict[str, dict[str, Any]] = {}
    for path in sorted(results.glob("*.json")):
        if path.name.endswith(".detail.json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as err:
            raise ValueError(f"{RESULTS_PATH}/{path.name}: {err}") from err
        if not isinstance(data, dict):
            raise ValueError(f"{RESULTS_PATH}/{path.name}: not a JSON object")
        proposals = data.get("proposals") or {}
        if not isinstance(proposals, dict):
            raise ValueError(f"{RESULTS_PATH}/{path.name}: 'proposals' is not a mapping")
        for key, value in proposals.items():
            if not in_scope(key):
                continue
            if key in constants:
                raise ValueError(f"proposal {key} is in two results: {constants[key]['from']} and {path.stem}")
            constants[key] = {"value": value, "from": path.stem, "status": "proposed"}
            reason = not_adopted_reason(key)
            if reason:
                constants[key].update(status="not_adopted", reason=reason)
    return constants


def build_lock(root: Path = ROOT) -> dict[str, Any]:
    plan = root / PLAN_PATH
    if not plan.is_file():
        raise ValueError(f"{PLAN_PATH}: missing")
    rows, sections = scan_plan(fold_newlines(plan.read_bytes()).decode("utf-8-sig"))
    return {
        "schema": SCHEMA,
        "recipe": RECIPE,
        "rows": {key: {"sha256": text_hash(text), "text": text} for key, text in rows.items()},
        "sections": {key: {"sha256": text_hash(text), "text": text} for key, text in sections.items()},
        "constants": read_constants(root / RESULTS_PATH),
        "decisions": [],
    }


def require_complete(lock: dict[str, Any]) -> None:
    missing = [f"row {k}" for k in ROW_KEYS if k not in lock["rows"]]
    missing += [f"section {k}" for k in SECTION_KEYS if k not in lock["sections"]]
    if not lock["constants"]:
        missing.append(f"any {RESULTS_PATH} proposal acNN.* with NN in {AC_FIRST}..{AC_LAST}")
    if missing:
        raise ValueError(f"the tree has no {', '.join(missing)}")


def render(lock: dict[str, Any]) -> str:
    return json.dumps(lock, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------- check


def valid_target(target: Any) -> bool:
    if not isinstance(target, str):
        return False
    kind, _, key = target.partition(":")
    if kind == "row":
        return key in ROW_KEYS
    if kind == "section":
        return SECTION_ID.fullmatch(key) is not None
    return kind == "constant" and in_scope(key)


def valid_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def decision_problems(decisions: Any) -> list[str]:
    if not isinstance(decisions, list):
        return ["lock: 'decisions' must be a list"]
    problems = []
    for i, decision in enumerate(decisions):
        who = f"lock: decision #{i}"
        if not isinstance(decision, dict) or set(decision) != DECISION_KEYS:
            problems.append(f"{who}: needs exactly the keys date, target, text, who")
            continue
        if decision["who"] != "user":
            problems.append(f"{who}: who {decision['who']!r}; only a decision of the user changes a locked tolerance")
        if not isinstance(decision["text"], str) or not decision["text"].strip():
            problems.append(f"{who}: empty text")
        if not valid_date(decision["date"]):
            problems.append(f"{who}: date {decision['date']!r} is not an ISO date")
        if not valid_target(decision["target"]):
            problems.append(
                f"{who}: target {decision['target']!r} must be row:AC-NN, section:6.x or constant:acNN.key "
                f"with NN in {AC_FIRST}..{AC_LAST}"
            )
    return problems


def validate_lock(lock: Any) -> list[str]:
    if not isinstance(lock, dict):
        return ["lock: not a JSON object"]
    problems = [f"lock: no '{k}' section" for k in ("rows", "sections", "constants", "decisions") if k not in lock]
    if lock.get("schema") != SCHEMA:
        problems.append(f"lock: schema {lock.get('schema')!r}, expected {SCHEMA}")
    if problems:
        return problems
    for kind, required in (("rows", ROW_KEYS), ("sections", SECTION_KEYS)):
        entries, name = lock[kind], kind[:-1]
        if not isinstance(entries, dict):
            problems.append(f"lock: '{kind}' must be a mapping")
            continue
        problems += [f"lock: no {name} {key}" for key in required if key not in entries]
        for key, entry in entries.items():
            if not isinstance(entry, dict) or set(entry) != {"sha256", "text"} or not isinstance(entry["text"], str):
                problems.append(f"lock: {name} {key}: needs exactly the keys sha256, text")
            elif entry["sha256"] != text_hash(entry["text"]):
                problems.append(f"lock: {name} {key}: sha256 is not the hash of its text")
    constants = lock["constants"]
    if not isinstance(constants, dict) or not constants:
        problems.append("lock: no constant is locked")
    else:
        for key, entry in constants.items():
            keys = {"value", "from", "status"}
            if isinstance(entry, dict) and entry.get("status") == "not_adopted":
                keys.add("reason")
            if not in_scope(key):
                problems.append(f"lock: constant {key}: not an ac{AC_FIRST}..ac{AC_LAST} key")
            elif not isinstance(entry, dict) or set(entry) != keys or entry["status"] not in STATUSES:
                problems.append(f"lock: constant {key}: needs the keys value, from, status (+ reason when not_adopted)")
            elif not all(isinstance(entry[k], str) and entry[k].strip() for k in keys - {"value", "status"}):
                problems.append(f"lock: constant {key}: empty from or reason")
    return problems + decision_problems(lock["decisions"])


def _entries(lock: Any, kind: str) -> dict[str, Any]:
    entries = lock.get(kind) if isinstance(lock, dict) else None
    return entries if isinstance(entries, dict) else {}


def lock_changes(locked: Any, built: dict[str, Any]) -> dict[str, str]:
    """``target -> removed | added | changed`` for each row, section and constant where ``built`` differs."""
    changes = {}
    for kind, name in (("rows", "row"), ("sections", "section"), ("constants", "constant")):
        old, new = _entries(locked, kind), _entries(built, kind)
        for key in sorted(old.keys() | new.keys()):
            if key not in new:
                changes[f"{name}:{key}"] = "removed"
            elif key not in old:
                changes[f"{name}:{key}"] = "added"
            elif canon(old[key]) != canon(new[key]):
                changes[f"{name}:{key}"] = "changed"
    return changes


def compare(lock: dict[str, Any], built: dict[str, Any]) -> list[str]:
    """One line per row, section or constant that differs and that no decision of the lock names."""
    waived = {d["target"] for d in lock["decisions"]}
    return [
        f"{target.replace(':', ' ', 1)}: {how}"
        for target, how in lock_changes(lock, built).items()
        if target not in waived
    ]


def _toml_leaves(node: Any, path: str = "") -> dict[str, Any]:
    if not isinstance(node, dict):
        return {path: node}
    out: dict[str, Any] = {}
    for key, value in node.items():
        out.update(_toml_leaves(value, f"{path}.{key}" if path else key))
    return out


def _number(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer() and abs(value) < 2**53:
        return int(value)
    return [_number(v) for v in value] if isinstance(value, list) else value


def toml_problems(lock: dict[str, Any], root: Path) -> list[str]:
    path = root / TOML_PATH
    if not path.is_file():
        return []
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        return [f"{TOML_PATH}: does not parse ({err})"]
    leaves = {key: value for key, value in _toml_leaves(data).items() if in_scope(key)}
    waived = {d["target"] for d in lock["decisions"]}
    return [
        f"toml {key}: {leaves[key]!r} in {TOML_PATH}, {entry['value']!r} in the lock"
        for key, entry in lock["constants"].items()
        if entry["status"] == "proposed"
        and key in leaves
        and f"constant:{key}" not in waived
        and canon(_number(leaves[key])) != canon(_number(entry["value"]))
    ]


def check_lock(lock: Any, root: Path = ROOT) -> list[str]:
    problems = validate_lock(lock)
    if problems:
        return problems
    try:
        built = build_lock(root)
    except ValueError as err:
        return [str(err)]
    return compare(lock, built) + toml_problems(lock, root)


# --------------------------------------------------------------------------- write


def write_lock(root: Path, path: Path, allow_rewrite: bool) -> int:
    lock = build_lock(root)
    require_complete(lock)
    note = ""
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(old, dict):
            raise ValueError(f"{path}: not a JSON object")
        decisions = old.get("decisions", [])
        problems = decision_problems(decisions)
        if problems:
            raise ValueError(f"{path} has malformed decisions, fix them first: {'; '.join(problems)}")
        lock["decisions"] = decisions
        waived = {d["target"] for d in decisions}
        changes = lock_changes(old, lock)
        unnamed = [f"{target}: {how}" for target, how in changes.items() if target not in waived]
        if unnamed and not allow_rewrite:
            print(
                f"refusing to rewrite {path}: {len(unnamed)} locked value(s) differ, no user decision names them",
                file=sys.stderr,
            )
            for line in unnamed[:20]:
                print(f"  {line}", file=sys.stderr)
            if len(unnamed) > 20:
                print(f"  ... and {len(unnamed) - 20} more", file=sys.stderr)
            print(
                "record a user decision for each target in the lock's 'decisions', or pass --allow-rewrite",
                file=sys.stderr,
            )
            return 1
        note = f"; {len(changes)} differed from the old lock, {len(changes) - len(unnamed)} of them named by a decision"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(lock), encoding="utf-8", newline="\n")
    held = sum(e["status"] == "not_adopted" for e in lock["constants"].values())
    print(
        f"wrote {path}: {len(lock['rows'])} rows, {len(lock['sections'])} sections, {len(lock['constants'])} constants "
        f"({held} not adopted), {len(lock['decisions'])} decisions kept{note}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    ap.add_argument("--allow-rewrite", action="store_true", help="with --write: also replace what no decision names")
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    ap.add_argument("--root", type=Path, default=ROOT, help="checkout to build from / check")
    args = ap.parse_args(argv)
    if args.allow_rewrite and not args.write:
        ap.error("--allow-rewrite goes with --write")

    try:
        if args.write:
            return write_lock(args.root, args.lock, args.allow_rewrite)
        if not args.lock.is_file():
            print(f"no lock at {args.lock} - run scripts/make_physics_lock_bench.py --write", file=sys.stderr)
            return 1
        problems = check_lock(json.loads(args.lock.read_text(encoding="utf-8-sig")), args.root)
    except (OSError, ValueError) as err:
        print(f"make_physics_lock_bench: {err}", file=sys.stderr)
        return 2
    for line in problems:
        print(line, file=sys.stderr)
    print("bench physics lock holds" if not problems else f"bench physics lock BROKEN: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
