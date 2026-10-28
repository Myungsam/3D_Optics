"""AC-21: coverage gate over the test suite itself (plan L807, ac_constants [ac21]).

Static AST/marker scan of ``tests/``; imports no implementation code.
  - every AC in [ac_first, ac_last] has >= 1 test carrying ``@pytest.mark.ac("AC-n")``
  - every AC in [ac_first, headless_ac_last] has >= 1 test that needs no GUI
  - an AC is exempt from both only when it is explicitly retired: its ``[acNN]`` table carries a
    ``retired`` record and ``[ac21].retired_acs`` lists it (AC-1, vendor archive removed 2026-10-28)
  - no ``wip`` marker, no skip/skipif/xfail anywhere under tests/, except the conftest
    ``--perf`` opt-in gate
  - ac_constants.toml hash equals the contract snapshot hash

This file carries no ``wip`` marker itself, so it runs in the default gate.

The static scanner (``scan_source``) detects: ``pytest.mark.wip/skip/skipif/xfail`` in decorators,
``pytestmark`` (bare, list or tuple) and ``pytest.param(marks=...)``; ``pytest.skip/xfail/importorskip``
calls; ``unittest`` skip decorators; ``self.skipTest``; aliases (``import pytest as pt``,
``from pytest import mark as m``, ``m = pytest.mark``); ``getattr(pytest.mark, "wip")``; and string
arguments to ``add_marker("wip"/"skip"/"xfail")``. Not detected statically (caught by the
collection-time tests below instead): markers built from other variables, dynamic ``getattr`` names
and ``add_marker(<variable>)``. ``pytest.skip()`` that runs at test time is not visible to either check.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
CONSTANTS = TESTS / "data" / "ac_constants.toml"
SNAPSHOT = TESTS / "contracts" / "api_snapshot.json"
CONFTEST = TESTS / "conftest.py"

SKIP_NAMES = {"skip", "skipif", "xfail", "importorskip", "skipIf", "skipUnless", "expectedFailure"}
GUI_MODULES = ("PySide6", "pyqtgraph", "pytestqt", "optray.gui")
# fixtures that create a QApplication; a test requesting one needs a GUI stack
GUI_FIXTURES = {"qtbot", "qapp", "qt_app", "qapplication"}
# The one sanctioned gate: conftest.pytest_collection_modifyitems adds mark.skip(reason="needs --<flag>")
GATE_FUNC = "pytest_collection_modifyitems"
GATE_FLAGS = {"perf"}

pytestmark = [pytest.mark.ac("AC-21")]


def _constants() -> dict:
    return tomllib.loads(CONSTANTS.read_text(encoding="utf-8"))


def _ac21() -> dict:
    # [ac21] in ac_constants.toml
    return _constants()["ac21"]


def _retired() -> set[int]:
    """[ac21].retired_acs: the ACs exempt from the coverage checks (each also has an [acNN].retired record)."""
    return set(_ac21()["retired_acs"])


def _test_files() -> list[Path]:
    return sorted(p for p in TESTS.rglob("*.py") if "__pycache__" not in p.parts)


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))


# --------------------------------------------------------------------------- marker scan


def _chain(node: ast.AST) -> list[str]:
    """Dotted attribute chain, e.g. pytest.mark.ac -> ['pytest', 'mark', 'ac']."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return parts[::-1]


def _mark_of(expr: ast.AST) -> tuple[str, list[ast.expr]] | None:
    """('ac', args) for ``pytest.mark.ac(...)`` / ``pytest.mark.wip`` style expressions."""
    call_args: list[ast.expr] = []
    if isinstance(expr, ast.Call):
        call_args = list(expr.args)
        expr = expr.func
    chain = _chain(expr)
    if len(chain) >= 2 and chain[-2] == "mark":
        return chain[-1], call_args
    return None


def _marks(exprs: list[ast.expr]) -> list[tuple[str, list[ast.expr]]]:
    out = []
    for e in exprs:
        found = _mark_of(e)
        if found:
            out.append(found)
    return out


def _flatten(value: ast.expr) -> list[ast.expr]:
    return list(value.elts) if isinstance(value, (ast.List, ast.Tuple)) else [value]


def _module_marks(tree: ast.Module) -> list[tuple[str, list[ast.expr]]]:
    marks = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets):
            marks += _marks(_flatten(node.value))
    return marks


@dataclass
class _TInfo:
    path: Path
    name: str
    ac_numbers: set[int] = field(default_factory=set)
    mark_names: set[str] = field(default_factory=set)
    uses_gui_fixture: bool = False
    module_gui: bool = False
    local_gui: bool = False  # the test body itself imports a GUI module

    @property
    def headless(self) -> bool:
        return not (self.module_gui or self.uses_gui_fixture or self.local_gui or "gui" in self.mark_names)


def _ac_numbers(marks: list[tuple[str, list[ast.expr]]]) -> set[int]:
    nums = set()
    for name, args in marks:
        if name != "ac":
            continue
        for a in args:
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                m = re.fullmatch(r"AC-(\d+)", a.value)
                if m:
                    nums.add(int(m.group(1)))
    return nums


def _gui_import_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        names = [a.name for a in node.names]
    elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
        names = [node.module]
    else:
        return []
    return [n for n in names if any(n == g or n.startswith(g + ".") for g in GUI_MODULES)]


def _module_level_nodes(tree: ast.Module):
    """Nodes executed at import time: skips function bodies (lazy imports are fine)."""
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(node))


def _imports_gui_at_module_level(tree: ast.Module) -> bool:
    for node in _module_level_nodes(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        for n in names:
            if any(n == g or n.startswith(g + ".") for g in GUI_MODULES):
                return True
    return False


def _is_fixture(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for d in fn.decorator_list:
        chain = _chain(d.func if isinstance(d, ast.Call) else d)
        if chain and chain[-1] == "fixture":
            return True
    return False


def _fixture_defs(tree: ast.Module) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_fixture(n)}


def _gui_fixture_names(fixtures: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]) -> set[str]:
    """Fixture names that need a GUI stack: GUI_FIXTURES plus fixtures that request one or import GUI code."""
    gui = set(GUI_FIXTURES)
    changed = True
    while changed:
        changed = False
        for name, fn in fixtures.items():
            if name in gui:
                continue
            args = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
            if args & gui or any(_gui_import_names(n) for n in ast.walk(fn)):
                gui.add(name)
                changed = True
    return gui


def _collect_tests(path: Path, tree: ast.Module) -> list[_TInfo]:
    mod_marks = _module_marks(tree)
    mod_gui = _imports_gui_at_module_level(tree)
    fixtures = _fixture_defs(tree)
    if CONFTEST.exists() and path != CONFTEST:
        fixtures = {**_fixture_defs(_parse(CONFTEST)), **fixtures}
    gui_names = _gui_fixture_names(fixtures)
    infos: list[_TInfo] = []

    def add(fn: ast.FunctionDef | ast.AsyncFunctionDef, inherited: list[tuple[str, list[ast.expr]]], label: str):
        marks = inherited + _marks(fn.decorator_list)
        args = [a.arg for a in fn.args.args + fn.args.kwonlyargs]
        infos.append(
            _TInfo(
                path=path,
                name=label,
                ac_numbers=_ac_numbers(marks),
                mark_names={n for n, _ in marks},
                uses_gui_fixture=bool(gui_names & set(args)),
                module_gui=mod_gui,
                local_gui=any(_gui_import_names(n) for n in ast.walk(fn)),
            )
        )

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            add(node, mod_marks, node.name)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            cls_marks = mod_marks + _marks(node.decorator_list)
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name.startswith("test"):
                    add(sub, cls_marks, f"{node.name}.{sub.name}")
    return infos


def _all_tests() -> list[_TInfo]:
    out: list[_TInfo] = []
    for p in _test_files():
        out += _collect_tests(p, _parse(p))
    return out


# --------------------------------------------------------------------------- violation scan


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    kind: str  # "wip" | "skip"
    detail: str


def _is_gate_skip(call: ast.Call, enclosing: str | None, rel: str) -> bool:
    """True only for conftest's ``pytest.mark.skip(reason=f"needs --{flag}")`` inside the gate function."""
    if rel != "tests/conftest.py" or enclosing != GATE_FUNC:
        return False
    if _chain(call.func) != ["pytest", "mark", "skip"]:
        return False
    reasons = [k.value for k in call.keywords if k.arg == "reason"]
    if len(reasons) != 1 or not isinstance(reasons[0], ast.JoinedStr):
        return False
    first = reasons[0].values[0] if reasons[0].values else None
    return isinstance(first, ast.Constant) and first.value == "needs --"


def scan_source(source: str, rel: str) -> list[Violation]:
    """Find wip markers and skip/skipif/xfail/importorskip usages in one module's source."""
    tree = ast.parse(source)
    found: list[Violation] = []
    roots = {"pytest", "unittest"}  # names that stand for the pytest / unittest modules
    mark_roots = {"mark"}  # names that stand for pytest.mark
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            roots |= {a.asname for a in n.names if a.name in {"pytest", "unittest"} and a.asname}
        elif isinstance(n, ast.ImportFrom) and n.module == "pytest":
            mark_roots |= {a.asname for a in n.names if a.name == "mark" and a.asname}
    for n in ast.walk(tree):  # ``m = pytest.mark`` aliases (after the import aliases are known)
        if isinstance(n, ast.Assign):
            value = _chain(n.value)
            if len(value) == 2 and value[0] in roots and value[1] == "mark":
                mark_roots |= {t.id for t in n.targets if isinstance(t, ast.Name)}

    def classify(name: str) -> str | None:
        return "wip" if name == "wip" else "skip" if name in SKIP_NAMES else None

    class V(ast.NodeVisitor):
        def __init__(self):
            self.func: list[str] = []

        def visit_FunctionDef(self, node):
            self.func.append(node.name)
            self.generic_visit(node)
            self.func.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Attribute(self, node):
            chain = _chain(node)
            is_mark = (len(chain) >= 2 and chain[-2] == "mark") or (len(chain) == 2 and chain[0] in mark_roots)
            if node.attr == "wip" and is_mark:
                found.append(Violation(rel, node.lineno, "wip", ".".join(chain)))
            if node.attr in SKIP_NAMES and chain and chain[0] in roots | mark_roots:
                found.append(Violation(rel, node.lineno, "skip", ".".join(chain)))
            elif node.attr == "skipTest":
                found.append(Violation(rel, node.lineno, "skip", ".".join(chain)))
            self.generic_visit(node)

        def visit_Call(self, node):
            if _is_gate_skip(node, self.func[-1] if self.func else None, rel):
                # exempt the gate call itself, but still walk its arguments
                for child in node.args + [k.value for k in node.keywords]:
                    self.visit(child)
                return
            self._dynamic_forms(node)
            self.generic_visit(node)

        def _dynamic_forms(self, node: ast.Call):
            """``getattr(pytest.mark, "wip")`` and ``add_marker("wip"/"skip"/"xfail")``."""
            if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
                target, name = node.args[0], node.args[1]
                chain = _chain(target)
                if isinstance(name, ast.Constant) and isinstance(name.value, str) and chain:
                    is_mark = chain[-1] == "mark" or (len(chain) == 1 and chain[0] in mark_roots)
                    kind = classify(name.value)
                    if kind == "wip" and is_mark:
                        found.append(Violation(rel, node.lineno, "wip", f"getattr({'.'.join(chain)}, 'wip')"))
                    elif kind == "skip" and (is_mark or (len(chain) == 1 and chain[0] in roots)):
                        found.append(Violation(rel, node.lineno, "skip", f"getattr({'.'.join(chain)}, {name.value!r})"))
            if isinstance(node.func, ast.Attribute) and node.func.attr == "add_marker":
                for a in node.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str) and classify(a.value):
                        found.append(Violation(rel, node.lineno, classify(a.value), f"add_marker({a.value!r})"))

        def visit_ImportFrom(self, node):
            if node.module in {"pytest", "unittest"}:
                for a in node.names:
                    if a.name in SKIP_NAMES:
                        found.append(Violation(rel, node.lineno, "skip", f"from {node.module} import {a.name}"))

    V().visit(tree)
    return found


def _scan_tree() -> list[Violation]:
    out: list[Violation] = []
    for p in _test_files():
        rel = p.relative_to(ROOT).as_posix()
        src = p.read_text(encoding="utf-8-sig")
        out += scan_source(src, rel)
    return out


def _snapshot_style_hash(path: Path) -> str:
    # Same normalization as scripts/contracts_snapshot.py::toml_hash (CRLF/CR -> LF).
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- tests: the gate


def test_every_ac_from_first_to_last_has_a_marked_test():
    c = _ac21()
    covered: set[int] = set()
    for t in _all_tests():
        covered |= t.ac_numbers
    missing = [n for n in range(c["ac_first"], c["ac_last"] + 1) if n not in covered | _retired()]
    assert missing == [], f"ACs without any @pytest.mark.ac test: {[f'AC-{n}' for n in missing]}"


def test_ac_1_through_17_each_have_a_headless_test():
    c = _ac21()
    headless: set[int] = set()
    for t in _all_tests():
        if t.headless:
            headless |= t.ac_numbers
    missing = [n for n in range(c["ac_first"], c["headless_ac_last"] + 1) if n not in headless | _retired()]
    assert missing == [], f"ACs lacking a GUI-free test: {[f'AC-{n}' for n in missing]}"


def test_retired_acs_are_exactly_the_tables_with_a_retired_record():
    c = _constants()
    first, last = c["ac21"]["ac_first"], c["ac21"]["ac_last"]
    recorded = {n for n in range(first, last + 1) if "retired" in c[f"ac{n:02d}"]}
    assert recorded == _retired()
    for n in recorded:
        table = c[f"ac{n:02d}"]
        assert isinstance(table["retired"], str) and table["retired"].strip(), f"[ac{n:02d}].retired is empty"


def test_no_test_is_marked_with_a_retired_ac():
    marked = sorted({f"{t.path.name}::{t.name}" for t in _all_tests() if t.ac_numbers & _retired()})
    assert marked == [], f"tests still marked with a retired AC: {marked}"


def test_no_wip_markers_remain_in_tests():
    c = _ac21()
    wip = [v for v in _scan_tree() if v.kind == "wip"]
    assert len(wip) <= c["max_wip_markers"], f"{len(wip)} wip markers: {wip}"


def test_no_skip_skipif_or_xfail_outside_the_conftest_gate():
    c = _ac21()
    skips = [v for v in _scan_tree() if v.kind == "skip"]
    assert len(skips) <= c["max_skip_xfail"], f"{len(skips)} skip/xfail usages: {skips}"


def test_ac_constants_hash_matches_contract_snapshot():
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["ac_constants_sha256"]
    assert _snapshot_style_hash(CONSTANTS) == expected


# --------------------------------------------------------------------------- tests: the scanner itself


def test_conftest_gate_is_exactly_the_perf_opt_in():
    tree = _parse(CONFTEST)
    gate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == GATE_FUNC)
    loops = [n for n in ast.walk(gate) if isinstance(n, ast.For)]
    flags = {
        e.value
        for loop in loops
        if isinstance(loop.iter, (ast.Tuple, ast.List))
        for e in loop.iter.elts
        if isinstance(e, ast.Constant)
    }
    assert flags == GATE_FLAGS
    assert [v for v in scan_source(CONFTEST.read_text(encoding="utf-8"), "tests/conftest.py") if v.kind == "skip"] == []


def test_scanner_flags_skip_in_conftest_outside_the_gate_function():
    src = "import pytest\ndef helper(item):\n    item.add_marker(pytest.mark.skip(reason='needs --perf'))\n"
    assert [v.kind for v in scan_source(src, "tests/conftest.py")] == ["skip"]


def test_scanner_flags_gate_style_skip_in_a_non_conftest_file():
    src = 'import pytest\ndef pytest_collection_modifyitems(items):\n    pytest.mark.skip(reason=f"needs --{x}")\n'
    assert [v.kind for v in scan_source(src, "tests/unit/test_x.py")] == ["skip"]


def test_scanner_flags_skip_in_conftest_gate_with_other_reason():
    src = 'import pytest\ndef pytest_collection_modifyitems(items):\n    pytest.mark.skip(reason="flaky")\n'
    assert [v.kind for v in scan_source(src, "tests/conftest.py")] == ["skip"]


@pytest.mark.parametrize(
    "snippet",
    [
        "import pytest\n@pytest.mark.skip\ndef test_a(): pass\n",
        "import pytest\n@pytest.mark.skipif(True, reason='x')\ndef test_a(): pass\n",
        "import pytest\n@pytest.mark.xfail\ndef test_a(): pass\n",
        "import pytest\ndef test_a():\n    pytest.skip('x')\n",
        "import pytest\ndef test_a():\n    pytest.xfail('x')\n",
        "import pytest\nnp = pytest.importorskip('numpy')\n",
        "from pytest import skip\n",
        "import pytest\npytestmark = pytest.mark.skip\n",
        "import pytest\np = pytest.param(1, marks=pytest.mark.xfail)\n",
        "import pytest as pt\n@pt.mark.skip\ndef test_a(): pass\n",
        "import pytest as pt\ndef test_a():\n    pt.skip('x')\n",
        "from pytest import mark as m\n@m.xfail\ndef test_a(): pass\n",
        "import unittest as ut\n@ut.skipIf(True, 'x')\ndef test_a(): pass\n",
        "from unittest import skipUnless\n",
    ],
)
def test_scanner_detects_every_skip_xfail_form(snippet):
    assert any(v.kind == "skip" for v in scan_source(snippet, "tests/unit/test_x.py"))


def test_scanner_detects_wip_on_function_and_module_marks():
    src = "import pytest\npytestmark = pytest.mark.wip\n@pytest.mark.wip\ndef test_a(): pass\n"
    assert [v.kind for v in scan_source(src, "tests/ac/test_x.py")] == ["wip", "wip"]


def test_scanner_detects_wip_through_a_mark_alias():
    src = "from pytest import mark as m\n@m.wip\ndef test_a(): pass\n"
    assert [v.kind for v in scan_source(src, "tests/ac/test_x.py")] == ["wip"]


def test_scanner_ignores_skip_words_in_strings_and_unrelated_attributes():
    src = "def test_a(parser):\n    x = 'pytest.mark.skip'\n    parser.add_argument('--skip')\n    assert x\n"
    assert scan_source(src, "tests/unit/test_x.py") == []


def test_collector_reads_function_class_and_module_level_ac_marks():
    src = (
        "import pytest\n"
        "pytestmark = [pytest.mark.ac('AC-3')]\n"
        "@pytest.mark.ac('AC-1')\n"
        "def test_a(): pass\n"
        "@pytest.mark.ac('AC-2')\n"
        "class TestB:\n"
        "    def test_b(self): pass\n"
    )
    infos = _collect_tests(Path("t.py"), ast.parse(src))
    assert {i.name: i.ac_numbers for i in infos} == {"test_a": {1, 3}, "TestB.test_b": {2, 3}}


@pytest.mark.parametrize(
    "src",
    [
        "from PySide6 import QtWidgets\ndef test_a(): pass\n",
        "import pyqtgraph\ndef test_a(): pass\n",
        "from optray.gui.main import App\ndef test_a(): pass\n",
        "try:\n    import PySide6\nexcept ImportError:\n    PySide6 = None\ndef test_a(): pass\n",
        "def test_a(qtbot): pass\n",
        "def test_a(qapp): pass\n",
        "def test_a():\n    from PySide6 import QtWidgets\n    assert QtWidgets\n",
        "def test_a():\n    import pyqtgraph\n    assert pyqtgraph\n",
        "import pytest\n@pytest.mark.gui\ndef test_a(): pass\n",
    ],
)
def test_collector_treats_gui_imports_qtbot_and_gui_marker_as_not_headless(src):
    (info,) = _collect_tests(Path("t.py"), ast.parse(src))
    assert info.headless is False


def test_collector_treats_test_without_gui_use_as_headless():
    src = "import numpy\ndef test_a(): assert numpy\n"
    (info,) = _collect_tests(Path("t.py"), ast.parse(src))
    assert info.headless is True


@pytest.mark.parametrize("name", ["wip", "skip", "xfail"])
@pytest.mark.parametrize("container", ["[{}]", "({},)", "[pytest.mark.ac('AC-1'), {}]", "(pytest.mark.ac('AC-1'), {})"])
def test_scanner_detects_marks_in_list_and_tuple_pytestmark(name, container):
    src = f"import pytest\npytestmark = {container.format(f'pytest.mark.{name}')}\n"
    kind = "wip" if name == "wip" else "skip"
    assert [v.kind for v in scan_source(src, "tests/ac/test_x.py")] == [kind]


@pytest.mark.parametrize("name", ["wip", "skip", "xfail"])
@pytest.mark.parametrize("marks", ["{}", "[{}]", "({},)"])
def test_scanner_detects_marks_inside_parametrize_param(name, marks):
    mark = marks.format(f"pytest.mark.{name}")
    src = f"import pytest\n@pytest.mark.parametrize('x', [pytest.param(1, marks={mark})])\ndef test_a(x): pass\n"
    kind = "wip" if name == "wip" else "skip"
    assert [v.kind for v in scan_source(src, "tests/ac/test_x.py")] == [kind]


@pytest.mark.parametrize(
    ("snippet", "kind"),
    [
        ("import pytest\nm = pytest.mark\n@m.wip\ndef test_a(): pass\n", "wip"),
        ("import pytest\nm = pytest.mark\n@m.skip\ndef test_a(): pass\n", "skip"),
        ("import pytest as pt\nm = pt.mark\npytestmark = [m.xfail]\n", "skip"),
        ("import pytest\n@getattr(pytest.mark, 'wip')\ndef test_a(): pass\n", "wip"),
        ("import pytest\n@getattr(pytest.mark, 'skip')\ndef test_a(): pass\n", "skip"),
        ("import pytest\ndef test_a():\n    getattr(pytest, 'skip')('x')\n", "skip"),
        ("def test_a(request):\n    request.node.add_marker('wip')\n", "wip"),
        ("def test_a(request):\n    request.node.add_marker('xfail')\n", "skip"),
        ("import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.skipTest('x')\n", "skip"),
        ("import pytest\ndef test_a():\n    pytest.skip('runtime')\n", "skip"),
    ],
)
def test_scanner_detects_alias_getattr_add_marker_and_skiptest_forms(snippet, kind):
    assert [v.kind for v in scan_source(snippet, "tests/unit/test_x.py")] == [kind]


# --------------------------------------------------------------------------- fixture-aware headless classification


def _tests_of(src: str) -> dict[str, _TInfo]:
    return {t.name: t for t in _collect_tests(Path("tests/ac/test_x.py"), ast.parse(src))}


def test_headless_resolves_fixtures_transitively_to_a_gui_fixture():
    src = (
        "import pytest\n"
        "@pytest.fixture\ndef rig(qapp):\n    return qapp\n"
        "@pytest.fixture\ndef dragged(rig):\n    return rig\n"
        "@pytest.fixture\ndef plain():\n    return 1\n"
        "@pytest.fixture\ndef lazy():\n    from optray.gui import x\n    return x\n"
        "def test_direct(qtbot): pass\n"
        "def test_one_hop(rig): pass\n"
        "def test_two_hops(dragged): pass\n"
        "def test_lazy_import_fixture(lazy): pass\n"
        "def test_plain(plain): pass\n"
    )
    got = {n: t.headless for n, t in _tests_of(src).items()}
    assert got == {
        "test_direct": False,
        "test_one_hop": False,
        "test_two_hops": False,
        "test_lazy_import_fixture": False,
        "test_plain": True,
    }


def test_ac23_rig_tests_are_classified_non_headless():
    ac23 = [t for t in _all_tests() if t.path.name.startswith("test_ac23") and 23 in t.ac_numbers]
    uses_rig = []
    for node in ast.walk(_parse(next(t.path for t in ac23))):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test"):
            if {"rig", "dragged"} & {a.arg for a in node.args.args}:
                uses_rig.append(node.name)
    assert len(uses_rig) >= 9
    by_name = {t.name: t for t in ac23}
    assert [n for n in uses_rig if by_name[n].headless] == []


# --------------------------------------------------------------------------- collection-time safeguards

_COLLECT_SCRIPT = """
import json, sys, pytest

class P:
    def __init__(self):
        self.items = []
    def pytest_collection_finish(self, session):
        self.items = list(session.items)

p = P()
pytest.main(sys.argv[1:], plugins=[p])
bad = []
for it in p.items:
    for m in it.iter_markers():
        if m.name in ("skip", "skipif", "xfail"):
            bad.append(f"{it.nodeid} [{m.name}]")
print("RESULT" + json.dumps({"n": len(p.items), "bad": bad}))
"""


def _collect(*args: str) -> dict:
    env = {**os.environ, "OPTRAY_NO_SLOTS": "1"}
    env.pop("PYTEST_XDIST_WORKER", None)
    out = subprocess.run(
        [sys.executable, "-c", _COLLECT_SCRIPT, "--collect-only", "-q", "-p", "no:cacheprovider", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
    )
    line = next((ln for ln in out.stdout.splitlines() if ln.startswith("RESULT")), None)
    assert line is not None, f"collection run failed (rc={out.returncode}):\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}"
    return json.loads(line[len("RESULT") :])


def test_collect_only_wip_selects_nothing():
    """Whatever spelling a wip marker takes (alias, add_marker, ...), `-m wip` must collect 0 items."""
    assert _collect("-m", "wip", "tests")["n"] == 0


def test_no_collected_item_has_skip_or_xfail_when_the_opt_in_flags_are_given():
    """With --perf the conftest gate adds no skip marker, so any left comes from a test file."""
    res = _collect("--perf", "-m", "", "tests")
    assert res["n"] > 0
    assert res["bad"] == []
