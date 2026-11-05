"""Is E1e's "independent ray estimate" independent? (verifier p0-v-reverse; plan line 401, verifier brief.)

Static, on the lane's committed script: starting from ``reference`` (which makes V_R1, V_R2, r1_*, r2_*), walk the
module's
call graph and list every name it reaches that was imported from ``optray``, ``proto``, ``tests`` or anything else. A
kernel
shared with the tracer or the wave code would show up here. Then the planted check: a copy of the source where
``trace_arm`` calls ``optray.trace`` must be reported, or this test cannot fail.

Dynamic: the lens gap and placement come from the scene, not from the kernel, so they are a shared input. Print them
against own Snell.

Run: ``uv run python scripts/bench_p0/verify/p0-v-reverse_e1e_indep.py [git ref, default lane/p0-e1e]``.
"""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

ROOTS = ("reference",)


def imported_names(tree: ast.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                out[a.asname or a.name.split(".")[0]] = a.name
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                out[a.asname or a.name] = f"{node.module}.{a.name}"
    return out


def reach(source: str, roots=ROOTS) -> tuple[list[str], dict[str, set[str]]]:
    """Module-level functions and classes reachable from ``roots``, and per function the imported names it reads."""
    tree = ast.parse(source)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef)}
    imports = imported_names(tree)
    seen: list[str] = []
    used: dict[str, set[str]] = {}
    todo = list(roots)
    while todo:
        name = todo.pop()
        if name in seen or name not in funcs:
            continue
        seen.append(name)
        names = {n.id for n in ast.walk(funcs[name]) if isinstance(n, ast.Name)}
        used[name] = {imports[n] for n in names if n in imports}
        todo.extend(n for n in names if n in funcs)
    return seen, used


def main() -> None:
    ref = sys.argv[1] if len(sys.argv) > 1 else "lane/p0-e1e"
    source = subprocess.check_output(
        ["git", "show", f"{ref}:scripts/bench_p0/e1_e_lens_arm.py"], cwd=HERE, encoding="utf-8"
    )
    seen, used = reach(source)
    print("reachable from reference():", sorted(seen))
    outside = sorted({v for vals in used.values() for v in vals})
    print("imported names read on the way:", outside)
    suspects = [v for v in outside if v.startswith(("optray.", "proto.", "tests._infra"))]
    types_only = {
        "optray.contracts.optics_types.Frame",
        "tests.data.bench_scenes.Arm",
        "tests.data.bench_scenes.Detector",
    }
    print("from optray/proto:", suspects, "| type names among them:", sorted(set(suspects) & types_only))

    # Planted: trace_arm calling the tracer must be reported.
    planted = source.replace(
        "    src = scene.source\n    wl = src.wl_um if wl_um is None else wl_um\n",
        "    trace(None)\n    src = scene.source\n    wl = src.wl_um if wl_um is None else wl_um\n",
        1,
    )
    if planted == source:
        raise RuntimeError("the plant did not apply")
    _, used2 = reach(planted)
    found = sorted({v for vals in used2.values() for v in vals if v.startswith("optray.trace")})
    print("planted call to optray.trace found:", found)
    if not found:
        raise RuntimeError("this check cannot fail")

    # The shared input: where the scene puts the lenses, against own Snell.
    import common  # noqa: F401
    from proto.scene_path import resolved

    from tests.data.bench_scenes import s_l, s_l_al

    K = importlib.import_module("p0-v-reverse_refkit")
    n = K.n_bk7(0.6328)
    f = 1.0 / ((n - 1.0) * K.LA1131_CURV)
    scene = resolved(s_l())
    print(
        "S-L parts:",
        [(p.id, p.position) for p in scene.parts if p.id in ("L1", "L2")],
        "own EFL",
        f,
        "own 2 EFL",
        2.0 * f,
    )
    al = resolved(s_l_al())
    print("S-L-AL parts:", [(p.id, p.position) for p in al.parts if p.id in ("L1", "L2")])


if __name__ == "__main__":
    main()
