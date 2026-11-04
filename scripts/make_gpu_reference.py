"""Generate ``tests/data/gpu_reference.npz``: CPU f64 reference values for the FastRays shaders (plan 426, 590, AC-30).

    uv run python scripts/make_gpu_reference.py            # write the file
    uv run python scripts/make_gpu_reference.py --check    # recompute everything from the stored inputs, compare bits

No GPU and no ``wgpu`` here: the values come from ``optray``'s Python sag functions and ``fast_gpu.cpu_trace``. Readers
(``scripts/verify_gpu.py``, ``tests/unit/rays/test_fast.py``, E5's tests) only read the file and run their own shaders
on its inputs, so another PC needs neither lens files nor glass data to compare against it. Use ``load_reference``.

Contents (``schema`` 1), all numpy arrays, names are ``/``-separated:

``meta``
    JSON string: schema, numpy and scipy versions, git commit, ``sag_cases``, ``placements``, ``scenes``.
``table/<placement>/<array>``
    ``FastTable.arrays()`` of the lens table at each placement of ``fast_gpu.REFERENCE_PLACEMENTS`` (±500 mm included).
    ``table/<placement>/labels`` gives the row labels.
``sag/<case>/xy`` (100k, 2) f32 and ``sag/<case>/zg`` (100k, 3) f64
    Uniform points over the whole aperture of the four kinds and, at exactly those f32 values, z, dz/dx, dz/dy. In a
    placement, carry a point to global coordinates with that row's ``rot`` and ``origin`` and round it to f32, which is
    what the GPU sees; ``z`` then includes position rounding × slope (E5's end-to-end z).
``trace/<scene>/table/<array>``, ``.../pos0``, ``.../dir0`` (1000, 3) f64, ``.../wl_um``
    Reference scene and root rays. Round the rays to f32 to feed the tracer.
``trace/<scene>/root, sig, code, depth`` u32, ``pos, dir`` (M, 3) f64, ``opl, power`` f64
    CPU events (``CpuTrace``), to pass to ``fast_gpu.compare_events``. Depth limit 32, minimum power 1e-6.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "bench_p0"))

import common  # noqa: E402
from proto import fast_gpu as fg  # noqa: E402

SCHEMA = 1
OUT = common.REPO / "tests" / "data" / "gpu_reference.npz"
N_SAG = 100_000
N_ROOTS = 1_000
SEED_SAG = 51
SEED_TRACE = 52
WL_LENS_UM = 0.5876
SAG_CASES = (
    ("STANDARD", "LA1131.zmx", "S1"),
    ("EVENASPH", "AL100200G.zmx", "S1"),
    ("ODDASPHE", "AX2510-A.zmx", "S2"),
    ("TOROIDAL", "45-940.zmx", "S1"),
)


def lens_table(position: Any, axis: Any) -> fg.FastTable:
    """The four sag cases as parts at one placement."""
    builder = fg.TableBuilder()
    for _, file_name, _ in SAG_CASES:
        builder.zmx(file_name, file_name, position, axis, wl_um=WL_LENS_UM)
    return builder.build()


def _store_table(out: dict[str, Any], prefix: str, table: fg.FastTable) -> None:
    for key, value in table.arrays().items():
        out[f"{prefix}/{key}"] = value
    out[f"{prefix}/labels"] = np.array([row.label for row in table.rows])


def _store_events(out: dict[str, Any], prefix: str, cpu: fg.CpuTrace) -> None:
    for key in ("root", "sig", "code", "depth", "pos", "dir", "opl", "power"):
        out[f"{prefix}/{key}"] = getattr(cpu, key)


def _sag_values(table: fg.FastTable, file_name: str, surface: str, xy32: np.ndarray) -> np.ndarray:
    row = table.rows[table.index(f"{file_name}:{surface}")]
    xy = xy32.astype(np.float64)
    return np.column_stack(fg.cpu_sag(row.surface, xy[:, 0], xy[:, 1]))


def build() -> dict[str, Any]:
    """All arrays of the file, computed from scratch."""
    out: dict[str, Any] = {}
    origin = lens_table(*fg.REFERENCE_PLACEMENTS["origin"])
    for place, (position, axis) in fg.REFERENCE_PLACEMENTS.items():
        _store_table(out, f"table/{place}", lens_table(position, axis))
    for kind, file_name, surface in SAG_CASES:
        row = origin.rows[origin.index(f"{file_name}:{surface}")]
        xy32 = fg.surface_points(row.extent, N_SAG, seed=SEED_SAG).astype(np.float32)
        out[f"sag/{kind}/xy"] = xy32
        out[f"sag/{kind}/zg"] = _sag_values(origin, file_name, surface, xy32)
    scenes = []
    for label, scene, offset in fg.reference_scenes():
        scenes.append(label)
        table = fg.table_from_scene(scene, offset=offset)
        pos, direction = fg.source_rays(scene.source, N_ROOTS, seed=SEED_TRACE)
        pos = pos + np.asarray(offset)
        prefix = f"trace/{label}"
        _store_table(out, f"{prefix}/table", table)
        out[f"{prefix}/pos0"] = pos
        out[f"{prefix}/dir0"] = direction
        out[f"{prefix}/wl_um"] = np.array(scene.source.wl_um)
        _store_events(out, prefix, fg.cpu_trace(table, pos, direction, max_depth=fg.MAX_DEPTH))
    env = common.env_info()
    out["meta"] = np.array(
        json.dumps(
            {
                "schema": SCHEMA,
                "numpy": env["numpy"],
                "scipy": env["scipy"],
                "git_commit": env["git_commit"],
                "sag_cases": {kind: [file_name, surface] for kind, file_name, surface in SAG_CASES},
                "placements": {k: {"position": v[0], "axis": v[1]} for k, v in fg.REFERENCE_PLACEMENTS.items()},
                "scenes": scenes,
                "n_sag": N_SAG,
                "n_roots": N_ROOTS,
            },
            ensure_ascii=False,
        )
    )
    return out


def load_reference(path: Path = OUT) -> dict[str, np.ndarray]:
    """Every array of the file, by name."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def meta_of(ref: dict[str, np.ndarray]) -> dict[str, Any]:
    """The parsed ``meta`` entry."""
    return json.loads(str(ref["meta"]))


def table_arrays(ref: dict[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    """``FastTable.arrays()`` stored under ``prefix``, for ``SagProbe`` or ``FastTracer.set_table``."""
    keys = (
        "rot",
        "origin",
        "bound",
        "part_bound",
        "shape",
        "quad",
        "coef",
        "extent",
        "aperture",
        "aperture2",
        "optics",
        "ids",
    )
    return {key: ref[f"{prefix}/{key}"] for key in keys}


def cpu_events(ref: dict[str, np.ndarray], scene: str) -> fg.CpuTrace:
    """The stored CPU events of ``scene``, for ``fast_gpu.compare_events``."""
    prefix = f"trace/{scene}"
    return fg.CpuTrace(
        **{key: ref[f"{prefix}/{key}"] for key in ("root", "sig", "code", "depth", "pos", "dir", "opl", "power")}
    )


def check(path: Path = OUT) -> list[str]:
    """Recompute everything from the stored inputs (not from random numbers). Returns what differs, empty when fresh."""
    ref = load_reference(path)
    problems = []
    meta = meta_of(ref)
    if meta["schema"] != SCHEMA:
        problems.append(f"schema {meta['schema']} != {SCHEMA}")
    origin = lens_table(*fg.REFERENCE_PLACEMENTS["origin"])
    for kind, file_name, surface in SAG_CASES:
        values = _sag_values(origin, file_name, surface, ref[f"sag/{kind}/xy"])
        if not np.array_equal(values, ref[f"sag/{kind}/zg"], equal_nan=True):
            problems.append(f"sag/{kind}/zg")
    for place, (position, axis) in fg.REFERENCE_PLACEMENTS.items():
        stored = table_arrays(ref, f"table/{place}")
        for key, value in lens_table(position, axis).arrays().items():
            if not np.array_equal(value, stored[key], equal_nan=True):
                problems.append(f"table/{place}/{key}")
    for label, scene, offset in fg.reference_scenes():
        prefix = f"trace/{label}"
        table = fg.table_from_scene(scene, offset=offset)
        stored = table_arrays(ref, f"{prefix}/table")
        for key, value in table.arrays().items():
            if not np.array_equal(value, stored[key], equal_nan=True):
                problems.append(f"{prefix}/table/{key}")
        cpu = fg.cpu_trace(table, ref[f"{prefix}/pos0"], ref[f"{prefix}/dir0"], max_depth=fg.MAX_DEPTH)
        for key in ("root", "sig", "code", "depth", "pos", "dir", "opl", "power"):
            if not np.array_equal(getattr(cpu, key), ref[f"{prefix}/{key}"], equal_nan=True):
                problems.append(f"{prefix}/{key}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare the stored file with a fresh computation")
    args = parser.parse_args()
    if args.check:
        problems = check()
        print("gpu_reference.npz is fresh" if not problems else f"differs: {problems}")
        return 1 if problems else 0
    arrays = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(OUT)
    print(f"{OUT}: {OUT.stat().st_size / 2**20:.1f} MiB, {len(arrays)} arrays")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
