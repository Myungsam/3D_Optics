"""E6 verifier p0-v-nonseq, check 09: non-sequential rays/s against ``trace`` (provisional, never official).

Same rays for both, the lane's launch, sequentially-equivalent rays and all rays, one thread (``cpu_slots(1)``), the
clocks interleaved so load from other lanes hits both. Reports the best of ``repeats`` and the ratio. Then the same on
synthetic systems with more surfaces, because the table search grows with the rows and the copies have at most three.

Run: uv run python scripts/bench_p0/verify/p0-v-nonseq_09_speed.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("nonseq_ref", Path(__file__).with_name("p0-v-nonseq_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["nonseq_ref"] = ref
_spec.loader.exec_module(ref)

import e6_nonseq as e6  # noqa: E402
from proto.nonseq import build_table, trace_nonseq  # noqa: E402

from optray.contracts.optics_types import RayBundle  # noqa: E402
from optray.contracts.zmx_types import build_system, make_surface  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.trace import tracer as T  # noqa: E402

GLASS = default_glass_provider()
OUT = Path(tempfile.gettempdir()) / "p0-v-nonseq_09_speed.out.json"
N = 50000
REPEATS = 5


def clock(system, table, p, d, wl) -> dict[str, float]:
    t_seq, t_tree = math.inf, math.inf
    for _ in range(REPEATS):
        a = time.perf_counter()
        T.trace(system, RayBundle(p, d, wl), GLASS)
        b = time.perf_counter()
        trace_nonseq(table, p, d)
        c = time.perf_counter()
        t_seq, t_tree = min(t_seq, b - a), min(t_tree, c - b)
    n = p.shape[0]
    return {"seq_M_per_s": n / t_seq / 1e6, "tree_M_per_s": n / t_tree / 1e6, "ratio_seq_over_tree": t_tree / t_seq}


def stack(n_lenses: int):
    surfaces = [make_surface(0, thickness=math.inf)]
    k = 1
    for _ in range(n_lenses):
        surfaces.append(
            make_surface(k, curv=0.02, thickness=4.0, glass_name="N-BK7", semi_diameter=10.0, semi_diameter_auto=False)
        )
        surfaces.append(make_surface(k + 1, curv=-0.02, thickness=10.0, semi_diameter=10.0, semi_diameter_auto=False))
        k += 2
    surfaces.append(make_surface(k))
    return build_system(surfaces, gcat=("SCHOTT",))


def main() -> None:
    res = {"files": {}, "stacks": {}}
    with ref.slot():
        for name in e6.loadable_files()[0]:
            system = e6.load_system(name)
            wl = system.wavelengths_um[system.primary_wl_index]
            table = build_table(system, wl, GLASS)
            pos, dirs, _ = e6.launch_rays(
                system, table, np.random.default_rng(e6.seed_of(name)), scale=max(1.0, N / 30000.0)
            )
            seq = T.trace(system, RayBundle(pos, dirs, wl), GLASS)
            eligible = e6.sequential_equivalent(table, seq)[0]
            pick_eq = np.resize(np.flatnonzero(eligible), N)
            pick_all = np.resize(np.arange(pos.shape[0]), N)
            entry = {
                "rows": len(table.rows),
                "equivalent": clock(system, table, pos[pick_eq], dirs[pick_eq], wl),
                "all": clock(system, table, pos[pick_all], dirs[pick_all], wl),
            }
            if any(not T._is_exact_quadric(r.surface) for r in table.rows):
                # what the "bracket every non-monotonic ray" variant of check 04 costs (seeds as planes), on all rays
                real_quadric = T._quadric
                T._quadric = lambda _s: (0.0, 0.0, 0.0)
                try:
                    entry["all_variant_always_bracket"] = clock(system, table, pos[pick_all], dirs[pick_all], wl)
                finally:
                    T._quadric = real_quadric
            res["files"][name] = entry
            print(name, json.dumps(entry), flush=True)
        for lenses in (1, 2, 4, 8, 16):
            system = stack(lenses)
            wl = 0.5876
            table = build_table(system, wl, GLASS)
            rng = np.random.default_rng(9)
            rho, phi = 8.0 * np.sqrt(rng.uniform(0.0, 1.0, N)), rng.uniform(0.0, 2.0 * np.pi, N)
            p = np.stack([rho * np.cos(phi), rho * np.sin(phi), np.full(N, -20.0)], axis=1)
            d = np.tile([0.0, 0.0, 1.0], (N, 1))
            res["stacks"][lenses] = {"rows": len(table.rows), **clock(system, table, p, d, wl)}
            print("stack", lenses, json.dumps(res["stacks"][lenses]), flush=True)
    values = [e["equivalent"]["tree_M_per_s"] for e in res["files"].values()]
    seqs = [e["equivalent"]["seq_M_per_s"] for e in res["files"].values()]
    ratios = [e["equivalent"]["ratio_seq_over_tree"] for e in res["files"].values()]
    print(
        "tree M/s min max",
        min(values),
        max(values),
        "trace M/s min max",
        min(seqs),
        max(seqs),
        "ratio",
        min(ratios),
        max(ratios),
    )
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
