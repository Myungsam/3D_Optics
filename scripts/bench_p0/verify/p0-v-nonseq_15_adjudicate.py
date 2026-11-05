"""E6 verifier p0-v-nonseq, check 15: settling what checks 04 and 13 flagged, in exact arithmetic or by reading the
route.

``quadrics``: every ray check 04 flagged on an exact quadric (conics, the cylinders of 45-940 and cyl45). The
closed-form roots
at 60 digits say whether a pair exists at all and how long its chord is. Read after
``p0-v-nonseq_04_roots.py --part conic`` and ``--part real``, from the JSON they leave in the temp folder.

``jitter_routes``: which eligible rays of the lane's fixed launch change route under one ulp of jitter, and what they
share.

Run: uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_15_adjudicate.py
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("nonseq_gap", Path(__file__).with_name("p0-v-nonseq_13_gap_table.py"))
gap = importlib.util.module_from_spec(_spec)
sys.modules["nonseq_gap"] = gap
_spec.loader.exec_module(gap)

import mpmath as mp  # noqa: E402
from proto.nonseq import Interaction, build_table, chains, trace_nonseq  # noqa: E402

from optray.contracts.optics_types import RayBundle  # noqa: E402

mp.mp.dps = 60
TEMP = Path(tempfile.gettempdir())
CURVATURE = {"45-940/S1": (2.0 / 3.0, True), "45-940/S2": (-2.0 / 3.0, True), "cyl45/S2": (0.02, True)}


def exact_chord(c: mp.mpf, k: mp.mpf, cylinder: bool, p: list, d: list) -> float:
    """Length of the chord between the quadric's two exact roots, -1 if it has no real root."""
    cz = c * (1 + k)
    a = c * (d[1] ** 2 + (0 if cylinder else d[0] ** 2)) + cz * d[2] ** 2
    b = c * (p[1] * d[1] + (0 if cylinder else p[0] * d[0])) + cz * p[2] * d[2] - d[2]
    e = c * (p[1] ** 2 + (0 if cylinder else p[0] ** 2)) + cz * p[2] ** 2 - 2 * p[2]
    disc = b * b - a * e
    return float(2 * mp.sqrt(disc) / abs(a)) if disc >= 0 else -1.0


def quadrics() -> None:
    rows = []
    for part in ("conic", "real"):
        path = TEMP / f"p0-v-nonseq_04_roots.out.{part}.json"
        if not path.exists():
            print("no", path)
            continue
        for case in json.loads(path.read_text(encoding="utf-8")):
            name = case["surface"]
            match = re.match(r"conic c=(\S+) k=(\S+) R=", name)
            if match:
                c, k, cylinder = mp.mpf(match.group(1)), mp.mpf(match.group(2)), False
            elif name in CURVATURE:
                c, k, cylinder = mp.mpf(CURVATURE[name][0]), mp.mpf(0), CURVATURE[name][1]
            else:
                continue
            for family, f in case["families"].items():
                for ex in f.get("examples", []):
                    if ex["kind"] == "miss":
                        p = [mp.mpf(v) for v in ex["p"]]
                        d = [mp.mpf(v) for v in ex["d"]]
                        rows.append(
                            (name[:28], family, exact_chord(c, k, cylinder, p, d), ex["truth"][:2], ex["found"])
                        )
    print("flagged rays on exact quadrics", len(rows))
    for row in sorted(rows, key=lambda v: v[2]):
        print(f"  {row[0]:28s} {row[1]:8s} exact chord {row[2]:.3e} truth {row[3]} found {row[4]}")


def jitter_routes() -> None:
    e6 = gap.e6
    total = Counter()
    for name in e6.loadable_files()[0]:
        system = e6.load_system(name)
        wl = system.wavelengths_um[system.primary_wl_index]
        table = build_table(system, wl, gap.GLASS)
        pos, dirs, _ = e6.launch_rays(system, table, np.random.default_rng(e6.seed_of(name)), scale=1.0)
        seq = gap.T.trace(system, RayBundle(pos, dirs, wl), gap.GLASS)
        eligible = e6.sequential_equivalent(table, seq)[0]
        with gap.Jitter(1234):
            tree = trace_nonseq(table, pos, dirs)
        chain = chains(tree, pos.shape[0])
        ok = np.ones(pos.shape[0], dtype=bool)
        for level in range(chain.surface.shape[0]):
            ok &= chain.surface[level] == (level if level < len(table.rows) else -2)
        ok &= tree.exited == 1
        for i in np.flatnonzero(eligible & ~ok):
            mine = tree.ray == i
            kinds = [Interaction(int(x)).name for x in tree.interaction[mine][np.argsort(tree.depth[mine])]]
            first = table.rows[0]
            # distance of trace's hit from the edge of the first real surface's range, in the same frame
            hit = (
                seq.pos[table.sequence[[e[1] for e in table.sequence].index("row")][0], i] - first.origin
            ) @ first.rot
            edge = abs(np.hypot(hit[0] - first.extent.cx, hit[1] - first.extent.cy) - first.extent.a)
            total[(kinds[-1], "on the range edge" if edge < 1e-9 else "elsewhere")] += 1
    print("eligible rays that change route under one ulp, by last interaction:", dict(total))


def main() -> None:
    quadrics()
    with gap.ref.slot():
        jitter_routes()


if __name__ == "__main__":
    main()
