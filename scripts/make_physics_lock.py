"""Freeze and check the physics lock: the AC-2..17 tests and constants exactly as tag v1.1 has them.

python scripts/make_physics_lock.py --write   # regenerate tests/data/physics_lock_v11.json from tag v1.1
python scripts/make_physics_lock.py --check   # verify the working tree against the lock (exit 1 on drift)

Plan 370-375 (optical-bench P0, lane p0-lock). The lock is built from the tag, never from the working tree, and
``--write`` keeps the hand-maintained ``exceptions`` list of the existing lock. What it holds:

files       sha256 of each ``tests/ac/test_acNN_*.py`` for NN = 2..17 (CRLF/CR folded to LF, nothing else
            normalized: a comment edit counts as a change).
nodes       the AC files that have a GUI part (AC-7, 11, 12, 17): sha256 per top-level node (def, class, assignment,
            import, ``with``, ...) of the source lines, decorators included. The module docstring is not a node. A
            node is GUI when its body imports a GUI module, requests a GUI fixture or carries ``pytest.mark.gui``
            (the AC-21 rule): GUI nodes are listed in ``gui_excluded`` without a hash and may change freely, also new
            GUI nodes. Every other node is enforced, and a new non-GUI node fails too (a later assignment would
            shadow a locked constant).
toml        sha256 per leaf key of tests/data/ac_constants.toml for the tables ``ac02``..``ac17``, ``ac22.tol_rel``,
            ``operator.*`` and ``decisions.*`` (every sub-table, ``source`` strings included). The hash is taken of the
            parsed value, so comments, whitespace, key order, number spelling (``1e-5`` / ``0.00001``) and
            ``10`` versus ``10.0`` do not matter; a changed, removed or added key does.
data        sha256 (line endings folded) of the data behind the physics ACs: tests/data/nominal_values.csv,
            glass_fixture.json and zmx/MANIFEST.csv (which carries the sha256 of every ZMX fixture).
exceptions  the only way to let a GUI-reason change through, edited by hand in the lock file. Each entry is
            ``{"kind": "gui", "target": ..., "reason": ...}`` with a non-empty reason and a target of the form
            ``file:<path>`` (a ``files`` entry), ``node:<path>::<label>`` (a node of a ``nodes`` file) or
            ``toml:<key path>``. A node exception cannot name a locked physics test (a non-GUI ``test_*`` function):
            those are never waived. Anything else is rejected, and so is any other kind.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REV = "v1.1"
DEFAULT_LOCK = ROOT / "tests" / "data" / "physics_lock_v11.json"
TOML_PATH = "tests/data/ac_constants.toml"
SCHEMA = 1
AC_FIRST, AC_LAST = 2, 17
AC_FILE = re.compile(r"tests/ac/test_ac(\d\d)_[^/]+\.py")
NODE_HASHED = (
    "tests/ac/test_ac07_sideview.py",
    "tests/ac/test_ac11_wave_vs_abcd.py",
    "tests/ac/test_ac12_sources.py",
    "tests/ac/test_ac17_mask_io.py",
)
DATA_FILES = ("tests/data/nominal_values.csv", "tests/data/glass_fixture.json", "tests/data/zmx/MANIFEST.csv")
TOML_SCOPE = (*(f"ac{n:02d}" for n in range(AC_FIRST, AC_LAST + 1)), "ac22.tol_rel", "operator", "decisions")
# AC-21's GUI rule (tests/ac/test_ac21_coverage.py) plus the view libraries the plan adds to it
GUI_MODULES = ("PySide6", "pyqtgraph", "pytestqt", "optray.gui", "pygfx", "rendercanvas")
GUI_FIXTURES = {"qtbot", "qapp", "qt_app", "qapplication"}
EXCEPTION_PREFIXES = ("file:", "node:", "toml:")
RECIPE = {
    "files": "sha256 of the file with CRLF and CR folded to LF",
    "nodes": "sha256 of the node's source lines (decorators included) after the same line-ending fold",
    "toml": "sha256 of the canonical JSON of the parsed value (sorted keys; integral floats below 2**53 as ints)",
    "data": "sha256 of the file with CRLF and CR folded to LF",
}


class Node(NamedTuple):
    label: str
    start: int  # 1-based, first decorator line included
    end: int
    sha256: str
    gui: bool


def git(repo: Path, *args: str) -> bytes:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout


def fold_newlines(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def text_hash(data: bytes) -> str:
    return hashlib.sha256(fold_newlines(data)).hexdigest()


# --------------------------------------------------------------------------- constants (TOML)


def _normal(value: Any) -> Any:
    if isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() and abs(value) < 2**53 else value
    if isinstance(value, list):
        return [_normal(v) for v in value]
    if isinstance(value, dict):
        return {k: _normal(v) for k, v in value.items()}
    raise TypeError(f"cannot hash a {type(value).__name__} value")


def value_hash(value: Any) -> str:
    text = json.dumps(_normal(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def in_scope(key: str, scope: list[str] | tuple[str, ...]) -> bool:
    return any(key == s or key.startswith(s + ".") for s in scope)


def _leaves(node: Any, path: str = "") -> dict[str, Any]:
    if not isinstance(node, dict):
        return {path: node}
    out: dict[str, Any] = {}
    for key, value in node.items():
        if "." in key:
            raise ValueError(f"key {key!r} under {path or '<root>'} contains a dot")
        out.update(_leaves(value, f"{path}.{key}" if path else key))
    return out


def toml_hashes(data: dict[str, Any], scope: list[str] | tuple[str, ...] = TOML_SCOPE) -> dict[str, str]:
    return {k: value_hash(v) for k, v in sorted(_leaves(data).items()) if in_scope(k, scope)}


# --------------------------------------------------------------------------- AC-7 nodes


def _chain(node: ast.AST) -> list[str]:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return parts[::-1]


def is_gui(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Import):
            names = [a.name for a in sub.names]
        elif isinstance(sub, ast.ImportFrom) and sub.module and sub.level == 0:
            names = [sub.module]
        elif isinstance(sub, ast.FunctionDef | ast.AsyncFunctionDef):
            args = sub.args.posonlyargs + sub.args.args + sub.args.kwonlyargs
            marks = [_chain(d.func if isinstance(d, ast.Call) else d)[-2:] for d in sub.decorator_list]
            if {a.arg for a in args} & GUI_FIXTURES or ["mark", "gui"] in marks:
                return True
            continue
        else:
            continue
        if any(n == g or n.startswith(g + ".") for n in names for g in GUI_MODULES):
            return True
    return False


def _label(node: ast.stmt, seen: dict[str, int]) -> str:
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        base = node.name
    elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        base = "assign:" + ",".join(ast.unparse(t) for t in targets)
    elif isinstance(node, ast.Import | ast.ImportFrom):
        base = "import:" + ast.unparse(node)
    else:
        base = f"stmt:{type(node).__name__}"
    seen[base] = seen.get(base, 0) + 1
    return base if seen[base] == 1 else f"{base}#{seen[base]}"


def top_level_nodes(source: str) -> list[Node]:
    text = fold_newlines(source.encode("utf-8")).decode("utf-8")
    lines = text.split("\n")
    body = ast.parse(text).body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        if isinstance(body[0].value.value, str):
            body = body[1:]
    seen: dict[str, int] = {}
    nodes = []
    for node in body:
        start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
        segment = "\n".join(lines[start - 1 : node.end_lineno])
        digest = hashlib.sha256(segment.encode("utf-8")).hexdigest()
        nodes.append(Node(_label(node, seen), start, node.end_lineno, digest, is_gui(node)))
    return nodes


def node_entry(source: str) -> dict[str, Any]:
    nodes = top_level_nodes(source)
    return {
        "hashes": {n.label: n.sha256 for n in nodes if not n.gui},
        "gui_excluded": [n.label for n in nodes if n.gui],
    }


# --------------------------------------------------------------------------- build


def build_lock(repo: Path = ROOT, rev: str = DEFAULT_REV) -> dict[str, Any]:
    commit = git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}").decode().strip()
    listing = git(repo, "ls-tree", "-r", "-z", "--name-only", rev, "--", "tests/ac").decode("utf-8").split("\0")
    paths: dict[int, str] = {}
    for path in sorted(listing):
        found = AC_FILE.fullmatch(path)
        n = int(found.group(1)) if found else 0
        if AC_FIRST <= n <= AC_LAST:
            if n in paths:
                raise ValueError(f"AC-{n} has two test files at {rev}: {paths[n]}, {path}")
            paths[n] = path
    missing = [n for n in range(AC_FIRST, AC_LAST + 1) if n not in paths]
    if missing:
        raise ValueError(f"no tests/ac/test_acNN_*.py at {rev} for AC-{missing}")
    files: dict[str, str] = {}
    nodes: dict[str, Any] = {}
    for path in paths.values():
        blob = git(repo, "show", f"{rev}:{path}")
        if path in NODE_HASHED:
            nodes[path] = node_entry(blob.decode("utf-8-sig"))
        else:
            files[path] = text_hash(blob)
    data = tomllib.loads(git(repo, "show", f"{rev}:{TOML_PATH}").decode("utf-8"))
    return {
        "schema": SCHEMA,
        "base": {"tag": rev, "commit": commit},
        "recipe": RECIPE,
        "files": files,
        "nodes": nodes,
        "toml": {"file": TOML_PATH, "scope": list(TOML_SCOPE), "values": toml_hashes(data)},
        "data": {path: text_hash(git(repo, "show", f"{rev}:{path}")) for path in DATA_FILES},
        "exceptions": [],
    }


def render(lock: dict[str, Any]) -> str:
    return json.dumps(lock, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------- check


def validate_lock(lock: dict[str, Any]) -> list[str]:
    problems = [f"lock: no '{k}' section" for k in ("base", "files", "nodes", "toml", "data") if k not in lock]
    if lock.get("schema") != SCHEMA:
        problems.append(f"lock: schema {lock.get('schema')!r}, expected {SCHEMA}")
    if problems:
        return problems
    if not lock["files"] and not lock["nodes"]:
        problems.append("lock: no AC test is locked")
    if not lock["toml"].get("values"):
        problems.append("lock: no constant is locked")
    if not lock["data"]:
        problems.append("lock: no data file is locked")
    if problems:
        return problems
    for i, exc in enumerate(lock.get("exceptions", [])):
        who = f"lock: exception #{i}"
        if not isinstance(exc, dict) or set(exc) != {"kind", "target", "reason"}:
            problems.append(f"{who}: needs exactly the keys kind, target, reason")
            continue
        if exc["kind"] != "gui":
            problems.append(f"{who}: kind {exc['kind']!r}; only 'gui' exceptions exist")
        if not isinstance(exc["reason"], str) or not exc["reason"].strip():
            problems.append(f"{who}: empty reason")
        target = exc["target"]
        prefix = next((p for p in EXCEPTION_PREFIXES if isinstance(target, str) and target.startswith(p)), None)
        body = target[len(prefix) :] if prefix else ""
        path, _, label = body.partition("::")
        if prefix == "file:" and body not in lock["files"]:
            problems.append(f"{who}: {target!r} is not a locked file")
        elif prefix == "node:" and path not in lock["nodes"]:
            problems.append(f"{who}: {target!r} is not in a node-hashed file")
        elif prefix == "node:" and label in lock["nodes"][path]["hashes"] and label.startswith(("test_", "Test")):
            problems.append(f"{who}: {target!r} is a physics test, which no exception can waive")
        elif prefix == "toml:" and not in_scope(body, lock["toml"]["scope"]):
            problems.append(f"{who}: {target!r} is outside the locked tables")
        elif prefix is None:
            problems.append(f"{who}: target {target!r} must start with one of {EXCEPTION_PREFIXES}")
    return problems


def node_problems(path: str, entry: dict[str, Any], source: str, waived: set[str]) -> list[str]:
    current = {n.label: n for n in top_level_nodes(source)}
    problems = []
    for label, locked in entry["hashes"].items():
        if f"node:{path}::{label}" in waived:
            continue
        if label not in current:
            problems.append(f"{path}::{label}: removed")
        elif current[label].sha256 != locked:
            problems.append(f"{path}::{label}: changed")
    known = set(entry["hashes"]) | set(entry["gui_excluded"])
    for label, node in current.items():
        if label not in known and not node.gui and f"node:{path}::{label}" not in waived:
            problems.append(f"{path}::{label}: new non-GUI node that the lock does not have")
    return problems


def toml_problems(
    lock: dict[str, Any], data: dict[str, Any], waived: set[str] | frozenset[str] = frozenset()
) -> list[str]:
    locked = lock["toml"]["values"]
    current = toml_hashes(data, lock["toml"]["scope"])
    problems = []
    for key in sorted(locked.keys() | current.keys()):
        if f"toml:{key}" in waived:
            continue
        if key not in current:
            problems.append(f"toml {key}: removed")
        elif key not in locked:
            problems.append(f"toml {key}: added to a locked table")
        elif current[key] != locked[key]:
            problems.append(f"toml {key}: changed")
    return problems


def check_lock(lock: dict[str, Any], root: Path = ROOT) -> list[str]:
    problems = validate_lock(lock)
    if problems:
        return problems
    waived = {e["target"] for e in lock.get("exceptions", [])}
    for path, locked in lock["files"].items():
        if f"file:{path}" in waived:
            continue
        if not (root / path).is_file():
            problems.append(f"{path}: missing")
        elif text_hash((root / path).read_bytes()) != locked:
            problems.append(f"{path}: changed")
    for path, entry in lock["nodes"].items():
        if not (root / path).is_file():
            problems.append(f"{path}: missing")
            continue
        try:
            source = (root / path).read_text(encoding="utf-8-sig")
            problems += node_problems(path, entry, source, waived)
        except SyntaxError as err:
            problems.append(f"{path}: does not parse ({err.msg}, line {err.lineno})")
    for path, locked in lock["data"].items():
        if not (root / path).is_file():
            problems.append(f"{path}: missing")
        elif text_hash((root / path).read_bytes()) != locked:
            problems.append(f"{path}: changed")
    toml_file = root / lock["toml"]["file"]
    if not toml_file.is_file():
        problems.append(f"{lock['toml']['file']}: missing")
    else:
        try:
            problems += toml_problems(lock, tomllib.loads(toml_file.read_text(encoding="utf-8")), waived)
        except tomllib.TOMLDecodeError as err:
            problems.append(f"{lock['toml']['file']}: does not parse ({err})")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    ap.add_argument("--rev", default=DEFAULT_REV, help="tag or commit the lock is built from (default %(default)s)")
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    ap.add_argument("--root", type=Path, default=ROOT, help="checkout to build from / check")
    args = ap.parse_args(argv)

    try:
        if args.write:
            lock = build_lock(args.root, args.rev)
            if args.lock.is_file():
                lock["exceptions"] = json.loads(args.lock.read_text(encoding="utf-8")).get("exceptions", [])
            args.lock.parent.mkdir(parents=True, exist_ok=True)
            args.lock.write_text(render(lock), encoding="utf-8", newline="\n")
            print(f"wrote {args.lock} from {args.rev} ({lock['base']['commit']})")
            return 0
        if not args.lock.is_file():
            print(f"no lock at {args.lock} - run scripts/make_physics_lock.py --write", file=sys.stderr)
            return 1
        problems = check_lock(json.loads(args.lock.read_text(encoding="utf-8")), args.root)
    except (RuntimeError, ValueError) as err:
        print(f"make_physics_lock: {err}", file=sys.stderr)
        return 2
    for line in problems:
        print(line, file=sys.stderr)
    print("physics lock holds" if not problems else f"physics lock BROKEN: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
