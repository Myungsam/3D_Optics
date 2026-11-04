"""Guard (plan 362-366): heavy optional packages stay in their own corners of ``src/`` and ``tests/``.

Uses the AST, so a lazy import inside a function counts as much as one at the top of a file, and a literal
``importlib.import_module("x")`` or ``__import__("x")`` counts too. ``scripts/verify_gpu.py`` and ``scripts/bench_p0/**``
may also import ``wgpu`` (``scripts/bench_p0/**`` also ``pygfx``, ``rendercanvas``, ``OCP``); this guard does not scan
``scripts/``, so they need no entry below.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCANNED_ROOTS = ("src", "tests")

VIEW3D = "src/optray/gui/bench/view3d/"
FAST = "src/optray/rays/fast/"
OCP_FILES = ("src/optray/integrations/step_child.py", "src/optray/integrations/step_export.py")

# Top-level module -> where it may be imported: a folder (ends in "/") or one file, relative to the repo root.
ALLOWED: dict[str, tuple[str, ...]] = {
    "pygfx": (VIEW3D,),
    "rendercanvas": (VIEW3D,),
    "wgpu": (FAST, VIEW3D),
    "OCP": OCP_FILES,
    "cadquery_ocp": OCP_FILES,  # the same library under its wheel's other name
    "mcp": ("src/optray/integrations/mcp_server.py",),
}

RAYS_FAST = "optray.rays.fast"
NO_RAYS_FAST = ("src/optray/paths/", "src/optray/coherence/", "src/optray/analysis/")
RAYS_FAST_EXCEPTION = "src/optray/analysis/bulk_f64.py"  # GPU f64 bulk rays only


def _package_of(rel: str) -> list[str]:
    """Package parts a relative import of this file starts from, without the ``src`` root."""
    parts = rel.split("/")[:-1]
    return parts[1:] if parts[:1] == ["src"] else parts


def _imported_modules(tree: ast.AST, rel: str) -> Iterator[tuple[str, int]]:
    package = _package_of(rel)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno
        elif isinstance(node, ast.ImportFrom):
            parents = package[: len(package) - (node.level - 1)] if node.level else []
            base = ".".join([*parents, *([node.module] if node.module else [])])
            yield base, node.lineno
            for alias in node.names:
                yield f"{base}.{alias.name}", node.lineno
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            first = node.args[0]
            if name in ("import_module", "__import__") and isinstance(first, ast.Constant):
                if isinstance(first.value, str):
                    yield first.value, node.lineno


def _allows(places: tuple[str, ...], rel: str) -> bool:
    return any(rel.startswith(place) if place.endswith("/") else rel == place for place in places)


def _is_module(name: str, module: str) -> bool:
    return name == module or name.startswith(f"{module}.")


def violations_in(rel: str, source: str | bytes) -> list[str]:
    """Every isolation rule ``source``, a file at repo-relative ``rel``, breaks."""
    found = []
    for name, line in _imported_modules(ast.parse(source, filename=rel), rel):
        for module, places in ALLOWED.items():
            if _is_module(name, module) and not _allows(places, rel):
                found.append(f"{rel}:{line}: {name} is allowed only in {places}")
        if _is_module(name, RAYS_FAST) and _allows(NO_RAYS_FAST, rel) and rel != RAYS_FAST_EXCEPTION:
            found.append(f"{rel}:{line}: {name} must not be imported from {NO_RAYS_FAST}")
    return found


def scan(root: Path) -> tuple[int, list[str]]:
    """(files read, violations) over ``root/src`` and ``root/tests``."""
    count, found = 0, []
    for top in SCANNED_ROOTS:
        for path in sorted((root / top).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            count += 1
            found += violations_in(path.relative_to(root).as_posix(), path.read_bytes())
    return count, found


def test_src_and_tests_keep_the_isolated_packages_in_their_corners():
    count, found = scan(REPO_ROOT)
    assert count > 100, f"only {count} files scanned from {REPO_ROOT}: the guard is looking in the wrong place"
    assert found == []


def test_a_planted_file_on_disk_fails_the_scan(tmp_path):
    planted = tmp_path / "src" / "optray" / "bench" / "planted.py"
    planted.parent.mkdir(parents=True)
    planted.write_text("def later():\n    import wgpu\n    return wgpu\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    count, found = scan(tmp_path)
    assert count == 1
    assert len(found) == 1
    assert found[0].startswith("src/optray/bench/planted.py:2:")


@pytest.mark.parametrize(
    "rel, source",
    [
        ("src/optray/bench/a.py", "import pygfx"),
        ("src/optray/bench/a.py", "import rendercanvas"),
        ("src/optray/bench/a.py", "from rendercanvas.offscreen import RenderCanvas"),
        ("src/optray/bench/a.py", "import wgpu"),
        ("src/optray/bench/a.py", "import wgpu.backends.wgpu_native as native"),
        ("src/optray/bench/a.py", "from wgpu import gpu"),
        ("src/optray/bench/a.py", "import OCP"),
        ("src/optray/bench/a.py", "from OCP.STEPControl import STEPControl_Reader"),
        ("src/optray/bench/a.py", "import cadquery_ocp"),
        ("src/optray/bench/a.py", "import mcp"),
        ("src/optray/bench/a.py", "from mcp.server import Server"),
        ("src/optray/bench/a.py", "def f():\n    import wgpu"),
        ("src/optray/bench/a.py", "class C:\n    def f(self):\n        from OCP import x"),
        ("src/optray/bench/a.py", "try:\n    import pygfx\nexcept ImportError:\n    pygfx = None"),
        ("src/optray/bench/a.py", "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import wgpu"),
        ("src/optray/bench/a.py", "import importlib\nm = importlib.import_module('wgpu')"),
        ("src/optray/bench/a.py", "from importlib import import_module\nm = import_module('mcp.server')"),
        ("src/optray/bench/a.py", "m = __import__('OCP')"),
        ("tests/unit/test_a.py", "import pygfx"),
        ("tests/unit/test_a.py", "def test():\n    import OCP"),
        ("tests/data/bench_scenes.py", "import wgpu"),
        ("src/optray/rays/fast/gpu.py", "import pygfx"),  # wgpu only there
        ("src/optray/rays/fastish/gpu.py", "import wgpu"),  # a neighbouring folder is not rays/fast
        ("src/optray/gui/bench/view3d_extra.py", "import pygfx"),
        ("src/optray/integrations/step_child2.py", "import OCP"),
        ("src/optray/integrations/step_child.py", "import mcp"),
        ("src/optray/integrations/mcp_server.py", "import OCP"),
        ("src/optray/paths/to_lens_system.py", "import optray.rays.fast"),
        ("src/optray/paths/to_lens_system.py", "from optray.rays.fast.gpu import trace"),
        ("src/optray/paths/to_lens_system.py", "from optray.rays import fast"),
        ("src/optray/paths/to_lens_system.py", "from ..rays.fast import gpu"),
        ("src/optray/paths/to_lens_system.py", "from ..rays import fast"),
        ("src/optray/paths/sub/deep.py", "from ...rays.fast.device import x"),
        ("src/optray/coherence/compose.py", "import optray.rays.fast.device"),
        ("src/optray/coherence/compose.py", "def f():\n    from optray.rays.fast import gpu"),
        ("src/optray/analysis/spot.py", "from optray.rays.fast import gpu"),
        ("src/optray/analysis/spot.py", "import importlib\nm = importlib.import_module('optray.rays.fast')"),
    ],
)
def test_planted_import_is_found(rel, source):
    assert violations_in(rel, source) != [], f"{source!r} in {rel} was not flagged"


@pytest.mark.parametrize(
    "rel, source",
    [
        ("src/optray/gui/bench/view3d/view3d.py", "import pygfx\nimport rendercanvas\nimport wgpu"),
        ("src/optray/gui/bench/view3d/sub/x.py", "from rendercanvas.offscreen import RenderCanvas"),
        ("src/optray/rays/fast/gpu.py", "import wgpu"),
        ("src/optray/rays/fast/shaders/load.py", "from wgpu import gpu"),
        ("src/optray/integrations/step_child.py", "import OCP\nimport cadquery_ocp"),
        ("src/optray/integrations/step_export.py", "from OCP.STEPControl import STEPControl_Writer"),
        ("src/optray/integrations/mcp_server.py", "from mcp.server import Server"),
        ("src/optray/analysis/bulk_f64.py", "from optray.rays.fast import gpu"),
        ("src/optray/analysis/bulk_f64.py", "from ..rays.fast import gpu"),
        ("src/optray/rays/precise.py", "from optray.rays.fast import gpu"),  # only three folders are closed
        ("src/optray/gui/bench/view3d/view3d.py", "from optray.rays.fast import gpu"),
        ("tests/unit/rays/test_fast.py", "from optray.rays.fast import gpu"),
        ("src/optray/bench/a.py", "import wgpu_tools\nimport pygfxx\nimport mcpx\nimport OCPx"),  # other names
        ("src/optray/bench/a.py", '"""import wgpu"""\nnote = "import pygfx"'),  # text, not imports
        ("src/optray/bench/a.py", "from . import wgpu"),  # a local module of that name
        ("src/optray/bench/a.py", "import importlib\nm = importlib.import_module(name)"),
    ],
)
def test_allowed_import_is_not_flagged(rel, source):
    assert violations_in(rel, source) == []
