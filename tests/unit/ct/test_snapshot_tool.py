"""Self-tests of scripts/contracts_snapshot.py on a synthetic package."""

from __future__ import annotations

import importlib.util
import itertools
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("contracts_snapshot", ROOT / "scripts" / "contracts_snapshot.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

BASE = """\
from __future__ import annotations
import enum
from dataclasses import dataclass, field
from typing import Protocol

LIMIT = 3

@dataclass(frozen=True)
class Pt:
    x: float
    n: int = 1
    tags: tuple[str, ...] = field(default_factory=tuple)

class Color(enum.Enum):
    RED = 1
    BLUE = 2

class Solver(Protocol):
    def solve(self, a: float, b: float) -> float: ...

def f(a: int, b: str = "x") -> bool:
    return True

ORIGIN = Pt(0.0)
"""

_counter = itertools.count()


def norm(text: str) -> str:
    """Hide the (unique per call) synthetic package name."""
    return re.sub(r"synth\d+", "P", text)


def _write_pkg(root: Path, body: str) -> str:
    name = f"synth{next(_counter)}"
    pkg = root / name
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(body, encoding="utf-8")
    return name


def _purge(name: str) -> None:
    for k in [k for k in sys.modules if k.split(".")[0] == name]:
        del sys.modules[k]


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    names: list[str] = []

    def _make(body: str = BASE, toml: str = "a = 1\n") -> str:
        name = _write_pkg(tmp_path, body)
        names.append(name)
        t = tmp_path / f"{name}.toml"
        t.write_text(toml, encoding="utf-8")
        return tool.render(tool.build_snapshot(name, t))

    yield _make
    for n in names:
        _purge(n)


def test_stable_and_covers_kinds(make):
    a, b = make(), make()
    for kind in ("dataclass", "enum", "protocol"):
        assert f'"kind": "{kind}"' in a
    assert '"LIMIT": "3"' in a and '"solve"' in a and '"f": ' in a
    assert norm(a) == norm(b)


@pytest.mark.parametrize(
    "old,new",
    [
        ("x: float", "x: int"),
        ("n: int = 1", "n: int = 2"),
        ("BLUE = 2", "BLUE = 3"),
        ("BLUE = 2", "BLUE = 2\n    GREEN = 4"),
        ("a: float, b: float", "a: float, b: int"),
        ('b: str = "x"', 'b: str = "y"'),
        ("frozen=True", "frozen=False"),
        ("LIMIT = 3", "LIMIT = 4"),
        ("ORIGIN = Pt(0.0)", "ORIGIN = Pt(1.0)"),  # W7 app L10: dataclass constants
    ],
)
def test_change_detected(make, old, new):
    assert old in BASE
    assert norm(make()) != norm(make(BASE.replace(old, new)))


def test_toml_hash_change_detected(make):
    assert norm(make(toml="a = 1\n")) != norm(make(toml="a = 2\n"))


def test_toml_newline_normalized(tmp_path):
    a, b = tmp_path / "a.toml", tmp_path / "b.toml"
    a.write_bytes(b"a = 1\nb = 2\n")
    b.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert tool.toml_hash(a) == tool.toml_hash(b)


def test_cli_check_missing_and_drift(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(tmp_path))
    name = _write_pkg(tmp_path, BASE)
    try:
        toml, snap = tmp_path / "c.toml", tmp_path / "snap.json"
        toml.write_text("a = 1\n")
        argv = ["--package", name, "--toml", str(toml), "--snapshot", str(snap)]
        assert tool.main(["--check", *argv]) == 1
        assert "snapshot not frozen" in capsys.readouterr().err
        assert tool.main(["--write", *argv]) == 0
        assert tool.main(["--check", *argv]) == 0
        toml.write_text("a = 2\n")
        assert tool.main(["--check", *argv]) == 1
        assert "ac_constants_sha256" in capsys.readouterr().err
    finally:
        _purge(name)
