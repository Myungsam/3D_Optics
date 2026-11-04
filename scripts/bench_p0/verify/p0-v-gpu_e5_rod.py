"""Verifier p0-v-gpu, AC-26: where a beam overfills the rod, which paths does f32 lose, and why (plan rows 409, line
770).

The rod's f32 signature agreement came out below AC-26's 99.9 %. This names the rays: for each root where the GPU's
terminal
path differs from my f64 tracer, it prints where the ray meets the rod and what each side did. It repeats the same beam
with the rod at the origin and at -500 mm, in f32 and in f64, so a logic difference (which f64 would show too) can be
told
from f32 rounding. ``newton_failed`` is compared against the roots really lost, since the counter also takes the far
root
of a chord that is off the sag's branch.

Re-run: ``uv run --with mpmath python scripts/bench_p0/verify/p0-v-gpu_e5_rod.py``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402,F401
import numpy as np  # noqa: E402
from proto import fast_gpu as fg  # noqa: E402

spec = importlib.util.spec_from_file_location("p0_v_gpu_e9", HERE / "p0-v-gpu_e9.py")
e9 = importlib.util.module_from_spec(spec)
sys.modules["p0_v_gpu_e9"] = e9
spec.loader.exec_module(e9)
tree = e9.tree


def paths(root: np.ndarray, code: np.ndarray, depth: np.ndarray) -> dict[int, list[tuple[int, int]]]:
    out: dict[int, list[tuple[int, int]]] = {}
    for r, c, d in zip(root, code, depth, strict=True):
        out.setdefault(int(r), []).append((int(d), int(c)))
    return out


def name(table: fg.FastTable, code: int) -> str:
    if code >= tree.CODE_ESCAPE:
        return "escape" if code == tree.CODE_ESCAPE else "rim-none"
    return f"{table.rows[code >> 2].label}/{'through reflect absorb stopped'.split()[code & 3]}"


def case(label: str, position, real: str, n: int = 50_000) -> dict:
    axis = (1.0, 2.0, 3.0)
    table = e9.rod_table(position, axis)
    pos, dirs = e9.beam(np.asarray(position, float), axis, n, 2.0, 1e-3, 30.0, 85)
    bench = e9.bench_from_table(table)
    own = tree.tree_np(bench, pos, dirs)
    per_gen = np.bincount(own["depth"]).max(initial=0)
    gpu, counters = e9.gpu_events(table, pos, dirs, real, int(len(own["root"]) * 1.2) + 2048, int(per_gen * 1.5) + 2048)
    gpu_paths = paths(gpu["tag"][:, 0], gpu["tag"][:, 2], gpu["tag"][:, 3])
    own_paths = paths(own["root"], own["code"], own["depth"])
    row = table.rows[0]
    different: Counter = Counter()
    gaps = []
    examples = []
    for root in range(n):
        a, b = sorted(gpu_paths.get(root, [])), sorted(own_paths.get(root, []))
        if a == b:
            continue
        lp = (pos[root] - row.origin) @ row.rotation
        ld = dirs[root] @ row.rotation
        t = tree.tr._np_roots(bench[0].part, lp[None], ld[None])
        roots = [v for v in (float(t[0][0]), float(t[1][0])) if np.isfinite(v)]
        y = lp[1] + (min(roots) if roots else 0.0) * ld[1]
        gaps.append(1.5 - abs(y))
        text_g = " > ".join(name(table, c) for _, c in a)
        text_o = " > ".join(name(table, c) for _, c in b)
        different[(text_g, text_o)] += 1
        if len(examples) < 3:
            examples.append({"root": root, "gap_mm": float(1.5 - abs(y)), "gpu": text_g, "own": text_o})
    result = {
        "label": label,
        "real": real,
        "n_roots": n,
        "roots_with_different_path": int(sum(different.values())),
        "share_of_roots": float(sum(different.values()) / n),
        "gap_to_rim_mm_min_median_max": [float(np.min(gaps)), float(np.median(gaps)), float(np.max(gaps))]
        if gaps
        else None,
        "newton_failed_counter": counters["newton_failed"],
        "kinds": [{"n": v, "gpu": k[0], "own": k[1]} for k, v in different.most_common(6)],
        "examples": examples,
    }
    return result


def main() -> None:
    out = []
    for label, position in (("origin", (0.0, 0.0, 0.0)), ("-500 mm", (-499.93, 499.87, -499.81))):
        for real in ("f64", "f32"):
            out.append(case(label, position, real))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
