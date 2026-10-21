"""AC-21: coverage gate over the test suite itself (plan L807, ac_constants [ac21]).

Static AST/marker scan of ``tests/``; imports no implementation code.
  - every AC in [ac_first, ac_last] has >= 1 test carrying ``@pytest.mark.ac("AC-n")``
  - every AC in [ac_first, headless_ac_last] has >= 1 test that needs no GUI
  - no ``wip`` marker, no skip/skipif/xfail anywhere under tests/, except the conftest
    ``--archive`` / ``--perf`` opt-in gate
  - ac_constants.toml hash equals the contract snapshot hash

This file itself stays ``wip`` until I6; the integration lane removes it there. Its own
``wip`` markers are therefore the only ones exempted from the wip count.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
CONSTANTS = TESTS / "data" / "ac_constants.toml"
SNAPSHOT = TESTS / "contracts" / "api_snapshot.json"
CONFTEST = TESTS / "conftest.py"
SELF = Path(__file__).resolve()

SKIP_NAMES = {"skip", "skipif", "xfail", "importorskip", "skipIf", "skipUnless", "expectedFailure"}
GUI_MODULES = ("PySide6", "pyqtgraph", "pytestqt", "optray.gui")
# fixtures that create a QApplication; a test requesting one needs a GUI stack
GUI_FIXTURES = {"qtbot", "qapp", "qt_app", "qapplication"}
# The one sanctioned gate: conftest.pytest_collection_modifyitems adds mark.skip(reason="needs --<flag>")
GATE_FUNC = "pytest_collection_modifyitems"
GATE_FLAGS = {"archive", "perf"}

pytestmark = [pytest.mark.ac("AC-21"), pytest.mark.wip]


def _ac21() -> dict:
    # [ac21] in ac_constants.toml
    return tomllib.loads(CONSTANTS.read_text(encoding="utf-8"))["ac21"]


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


def _collect_tests(path: Path, tree: ast.Module) -> list[_TInfo]:
    mod_marks = _module_marks(tree)
    mod_gui = _imports_gui_at_module_level(tree)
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
                uses_gui_fixture=bool(GUI_FIXTURES & set(args)),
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


def scan_source(source: str, rel: str, *, exempt_wip: bool = False) -> list[Violation]:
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
            if node.attr == "wip" and is_mark and not exempt_wip:
                found.append(Violation(rel, node.lineno, "wip", ".".join(chain)))
            if node.attr in SKIP_NAMES and chain and chain[0] in roots | mark_roots:
                found.append(Violation(rel, node.lineno, "skip", ".".join(chain)))
            self.generic_visit(node)

        def visit_Call(self, node):
            if _is_gate_skip(node, self.func[-1] if self.func else None, rel):
                # exempt the gate call itself, but still walk its arguments
                for child in node.args + [k.value for k in node.keywords]:
                    self.visit(child)
                return
            self.generic_visit(node)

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
        # Only this very file may keep its own wip until I6 removes it.
        out += scan_source(src, rel, exempt_wip=(p.resolve() == SELF))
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
    missing = [n for n in range(c["ac_first"], c["ac_last"] + 1) if n not in covered]
    assert missing == [], f"ACs without any @pytest.mark.ac test: {[f'AC-{n}' for n in missing]}"


def test_ac_1_through_17_each_have_a_headless_test():
    c = _ac21()
    headless: set[int] = set()
    for t in _all_tests():
        if t.headless:
            headless |= t.ac_numbers
    missing = [n for n in range(c["ac_first"], c["headless_ac_last"] + 1) if n not in headless]
    assert missing == [], f"ACs lacking a GUI-free test: {[f'AC-{n}' for n in missing]}"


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


def test_conftest_gate_is_exactly_the_archive_and_perf_opt_in():
    tree = _parse(CONFTEST)
    gate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == GATE_FUNC)
    loops = [n for n in ast.walk(gate) if isinstance(n, ast.For)]
    flags = {
        e.value for loop in loops if isinstance(loop.iter, (ast.Tuple, ast.List)) for e in loop.iter.elts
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
