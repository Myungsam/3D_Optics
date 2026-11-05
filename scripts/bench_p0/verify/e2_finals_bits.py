"""Do the job files at HEAD reproduce the stored E2 finals bit for bit? Re-runs each final against its row. Read only.

``e2_samples.NO_NUMBER_CHANGE`` lists commits that touched the job's files and moved no number; this is its evidence.
Results and maps are read where the lanes left them. Run from ``scripts/bench_p0``, with the short test queue:

    uv run --no-sync python verify/e2_finals_bits.py merged    every scene that depends on it, and S-S's quick frames
    uv run --no-sync python verify/e2_finals_bits.py far       S-S's slow far frames
    uv run --no-sync python verify/e2_finals_bits.py sts       S-TS, computed before 5573af0 reached its lane

Run and results: ``e2_finals_bits.md``.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import e2_samples as e2

MAPS = Path(os.environ["LOCALAPPDATA"]) / "optray/bench_p0/ckpt"
QUICK_S = ("d_um=0", "d_um=132.5", "d_um=397.5", "d_um=1457.5", "d_um=132.5,far=1")
FAR_S = ("d_um=291.5,far=1", "d_um=556.5,far=1", "d_um=1616.5,far=1", "d_um=2199.5,far=1")
PLANS: dict[str, list[tuple[str, str, tuple[str, ...] | None]]] = {  # scene, lane holding its maps, frames
    "merged": [
        ("S-L", "p0-e2-sl", None),
        ("S-W-lowtilt", "p0-e2-extra", None),
        ("S-EV-lowtilt", "p0-e2-extra", None),
        ("S-S", "p0-e2-ss", QUICK_S),
        ("S-LI", "p0-e2-extra", None),
        ("S-L-B", "p0-e2-slb", None),
        ("S-W", "p0-e2-extra", None),
        ("S-EV", "p0-e2-extra", None),
    ],
    "far": [("S-S", "p0-e2-ss", FAR_S)],
    "sts": [("S-TS", "p0-e2-sts", None)],
}
KEYS = ("score", "m", "n_sigma", "n_nodes", "det_n", "n_replays", "n_builds")


def same(a: Any, b: Any, path: str = "") -> tuple[list[tuple[str, Any, Any]], int]:
    """Every number stored in ``a`` against ``b``, exact: the differences and how many values were read."""
    diffs: list[tuple[str, Any, Any]] = []
    count = 0
    if isinstance(a, dict):
        for key, value in a.items():
            if key in b:
                found, n = same(value, b[key], f"{path}.{key}")
                diffs += found
                count += n
    elif isinstance(a, list | tuple):
        for i, value in enumerate(a):
            found, n = same(value, b[i], f"{path}[{i}]")
            diffs += found
            count += n
    else:
        count = 1
        if a != b:
            diffs.append((path, a, b))
    return diffs, count


def main(plan: str) -> int:
    rows = bad = 0
    with common.cpu_slots(1):
        for name, lane, only in PLANS[plan]:
            detail = json.loads((common.results_dir() / f"{e2.exp_name(name)}.detail.json").read_text(encoding="utf-8"))
            scenes = {case.label: case for case in e2.scene_cases(name)}
            for entry in detail["cases"]:
                if only is not None and entry["label"] not in only:
                    continue
                case = scenes[entry["label"]]
                run = e2.run_case(case, e2.config_from(entry["final"]), e2.reference_maps(case.scene), keep_maps=True)
                row = entry["final_row"]
                diffs, count = same({key: row[key] for key in KEYS if key in row}, run.row)
                change = ""
                base = entry.get("base")
                if base and row.get("change") and not entry.get("chosen", {}).get("l5"):
                    key = e2._key(case.scene, case.label, e2.config_from(base), "base")
                    path = MAPS / lane / "e2_maps" / name / f"{common.param_hash(key)}.npz"
                    if path.is_file():
                        moved = e2.change_from(run.maps, e2.Maps.load(path))
                        found, n = same({k: row["change"][k] for k in moved}, moved)
                        diffs += found
                        count += n
                        change = f", change vs base read (dI {moved['i_rel_l2']:.3e})"
                    else:
                        change = ", NO BASE MAP"
                rows += 1
                bad += bool(diffs)
                state = "IDENTICAL" if not diffs else f"DIFFERS {diffs[:4]}"
                print(
                    f"{name} {entry['label']}: {state}, {count} values{change}, wall {run.row['wall_s']:.1f} s",
                    flush=True,
                )
    print(f"rows {rows}, differing {bad}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
