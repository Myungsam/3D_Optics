"""플랜 §4 계층 의존 규칙을 AST로 검사한다.

L0 geometry·materials < L1 sources < L2 scene < L3 io·trace < L4 analysis
< L5 viz < L6 tools·app. 하위 계층만 import할 수 있고 같은 계층끼리는 금지한다.
패키지 루트의 공통 모듈(예: jitconfig)은 모든 계층이 쓸 수 있는 최하위 공통
계층이며, 루트 공통 모듈은 서브패키지를 import하지 않는다.
"""

import ast
from pathlib import Path

import pytest

PACKAGE = "zmx_optics3d"
LAYERS = {
    "geometry": 0,
    "materials": 0,
    "sources": 1,
    "scene": 2,
    "io": 3,
    "trace": 3,
    "analysis": 4,
    "viz": 5,
    "tools": 6,
    "app": 6,
}
EXTRA_FORBIDDEN = {("trace", "sources"), ("analysis", "io"), ("viz", "io")}
PURE_LAYERS = {"geometry", "materials"}
RENDER_LIBS = {"pyvista", "pyvistaqt", "vtk", "qtpy", "PyQt5", "matplotlib"}

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"


def _module_name(src_root: Path, path: Path) -> tuple[str, bool]:
    parts = list(path.relative_to(src_root).with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    return ".".join(parts), is_package


def _imported_names(tree: ast.AST, module_name: str, is_package: bool):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:
                anchor = module_name.split(".")
                if not is_package:
                    anchor = anchor[:-1]
                anchor = anchor[: len(anchor) - (node.level - 1)]
                base = ".".join(anchor + ([node.module] if node.module else []))
            yield base
            for alias in node.names:
                yield f"{base}.{alias.name}" if base else alias.name


def check_package(src_root: Path) -> list[tuple[str, str, str]]:
    """패키지의 계층 규칙 위반을 (모듈, import 대상, 사유) 목록으로 돌려준다."""
    pkg_dir = src_root / PACKAGE
    violations: list[tuple[str, str, str]] = []

    subpackages = {d.name for d in pkg_dir.iterdir() if (d / "__init__.py").is_file()}
    for name in sorted(subpackages - LAYERS.keys()):
        violations.append((f"{PACKAGE}.{name}", "", "계층에 등록되지 않은 서브패키지"))

    def classify(dotted: str):
        parts = dotted.split(".")
        if parts[0] != PACKAGE:
            return None
        if len(parts) == 1 or parts[1] not in subpackages:
            return "<root>"
        return parts[1]

    for path in sorted(pkg_dir.rglob("*.py")):
        module_name, is_package = _module_name(src_root, path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        importer = classify(module_name)
        for target in sorted(set(_imported_names(tree, module_name, is_package))):
            if not target:
                continue
            if importer in PURE_LAYERS and target.split(".")[0] in RENDER_LIBS:
                violations.append((module_name, target, "순수 계층이 렌더·GUI 라이브러리를 import"))
                continue
            target_group = classify(target)
            if target_group is None or target_group == importer:
                continue
            if importer == "<root>":
                violations.append((module_name, target, "루트 공통 모듈이 서브패키지를 import"))
                continue
            if target_group == "<root>":
                continue
            if (importer, target_group) in EXTRA_FORBIDDEN:
                violations.append((module_name, target, f"금지된 의존 {importer}→{target_group}"))
                continue
            if LAYERS[target_group] >= LAYERS[importer]:
                violations.append(
                    (
                        module_name,
                        target,
                        f"L{LAYERS[importer]} {importer} → L{LAYERS[target_group]} {target_group}",
                    )
                )
    return violations


@pytest.mark.analytic
def test_package_respects_layering():
    assert check_package(SRC_ROOT) == []


def _make_package(root: Path, files: dict[str, str]) -> Path:
    pkg = root / PACKAGE
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for sub in LAYERS:
        (pkg / sub).mkdir()
        (pkg / sub / "__init__.py").write_text("", encoding="utf-8")
    for rel, content in files.items():
        target = pkg / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.parent != pkg and not (target.parent / "__init__.py").exists():
            (target.parent / "__init__.py").write_text("", encoding="utf-8")
        target.write_text(content, encoding="utf-8")
    return root


VIOLATION_SAMPLES = {
    "geometry_imports_trace": ({"geometry/bad.py": "from zmx_optics3d.trace import traverse\n"}, "geometry.bad"),
    "trace_imports_sources": ({"trace/bad.py": "import zmx_optics3d.sources.laser_cw\n"}, "trace.bad"),
    "io_imports_trace_same_layer": ({"io/bad.py": "from ..trace import eventlog\n"}, "io.bad"),
    "analysis_imports_io": ({"analysis/bad.py": "from zmx_optics3d.io import scene_io\n"}, "analysis.bad"),
    "viz_imports_io": ({"viz/bad.py": "from zmx_optics3d.io import zmx_parser\n"}, "viz.bad"),
    "trace_imports_io_same_layer": ({"trace/bad.py": "import zmx_optics3d.io.scene_io\n"}, "trace.bad"),
    "materials_imports_pyvista": ({"materials/bad.py": "import pyvista as pv\n"}, "materials.bad"),
    "geometry_imports_matplotlib": ({"geometry/bad.py": "from matplotlib import pyplot\n"}, "geometry.bad"),
    "root_module_imports_subpackage": ({"jitconfig.py": "from zmx_optics3d.scene import compile\n"}, "jitconfig"),
    "unregistered_subpackage": ({"extras/__init__.py": ""}, "extras"),
}


@pytest.mark.analytic
@pytest.mark.parametrize("case", sorted(VIOLATION_SAMPLES))
def test_checker_reports_violation_samples(tmp_path, case):
    files, expected_module = VIOLATION_SAMPLES[case]
    violations = check_package(_make_package(tmp_path, files))
    assert any(module.endswith(expected_module) for module, _, _ in violations), violations


@pytest.mark.analytic
def test_checker_allows_downward_and_root_imports(tmp_path):
    files = {
        "jitconfig.py": "import numba\n",
        "trace/ok.py": "from ..geometry import faces\nfrom zmx_optics3d import jitconfig\n",
        "analysis/ok.py": "from zmx_optics3d.trace import eventlog\nfrom zmx_optics3d.sources import pulse\n",
        "app/ok.py": "from zmx_optics3d.io import scene_io\nimport qtpy\n",
    }
    assert check_package(_make_package(tmp_path, files)) == []
