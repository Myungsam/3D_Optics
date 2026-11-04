"""Verifier p0-v-bridge, E1a complex field: bridged system against the original, with defects frames cannot see.

Rerun: ``uv run python scripts/bench_p0/verify/p0-v-bridge_u.py`` (everything, one slot), or one piece with
``--short --case i`` (0..19), ``--short --probe i`` (0..8), ``--short --source i`` (0..1). Reference: ``WavePipeline``
on the file itself, with my own comparison on the total field ``u exp(i phi_ref)`` and my own plane list. Every planted
defect leaves all surface frames and the axial chief unchanged (printed), so only the field comparison can see it.
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
from proto.bridge import (  # noqa: E402
    BenchOptions,
    BenchSource,
    build_path_system,
    frame_at,
    pipeline,
    rigid,
    whole_file,
)

from optray.contracts.source_imaging_types import LaserSource  # noqa: E402
from optray.contracts.wave_types import GridSpec  # noqa: E402
from optray.geometry.frames import surface_frames, vertex_s_mm  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.wave.pipeline import WavePipeline  # noqa: E402
from optray.zmx.load import load_zmx  # noqa: E402

GLASS = default_glass_provider()
WL = 0.6328
WAIST = -20.0
ROW = (
    ("mirror_fold", 1.0),
    ("MPD124-M01", 2.0),
    ("PS810-A", 1.0),
    ("plate_coordbrk20", 1.0),
    ("45-089", 1.0),
    ("AL100200G", 5.0),
)
BEYOND = (("LA1131", 1.0), ("landscape", 1.0), ("22-155", 1.0), ("AL75150G", 5.0))
BIG = rigid(31.7, -41.3, 171.9, (500.0, -300.0, 250.0))


def reference_phase(f, x, y) -> np.ndarray:
    """``phi_ref`` of a field's representation at coordinates (x, y), written from the ``Field`` contract."""
    if f.representation == "plane":
        return np.zeros(np.broadcast_shapes(x.shape, y.shape))
    if f.representation == "sphere_quad":
        q = np.linalg.inv(np.asarray(f.ref_Q)).real
        return -(f.k0_per_mm / 2.0) * (q[0, 0] * x * x + (q[0, 1] + q[1, 0]) * x * y + q[1, 1] * y * y)
    if f.representation == "sphere_exact":
        rx, ry = f.ref_R
        cx, cy = (0.0 if math.isinf(rx) else 1.0 / rx), (0.0 if math.isinf(ry) else 1.0 / ry)
        return -f.k0_per_mm * f.n * (cx * x * x + cy * y * y) / 2.0
    raise ValueError(f.representation)


def coords(f) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = f.u.shape
    return (np.arange(nx) - nx // 2)[None, :] * f.dx, (np.arange(ny) - ny // 2)[:, None] * f.dy


def total_on(f, grid_field) -> np.ndarray:
    """``f``'s total field at ``grid_field``'s pixels: band-limited interpolation of its smooth ``u``, then its "
    "phase."""
    x, y = coords(grid_field)
    if f.u.shape == grid_field.u.shape and math.isclose(f.dx, grid_field.dx, rel_tol=1e-9):
        u = np.asarray(f.u, dtype=np.complex128)
    else:
        spec = np.fft.fft2(np.fft.ifftshift(np.asarray(f.u, dtype=np.complex128)))
        ny, nx = f.u.shape
        ex = np.exp(2j * np.pi * np.outer(x.ravel(), np.fft.fftfreq(nx, f.dx)))
        ey = np.exp(2j * np.pi * np.outer(y.ravel(), np.fft.fftfreq(ny, f.dy)))
        u = ey @ spec @ ex.T / (nx * ny)
        u[:, np.abs(x.ravel()) > 0.5 * nx * f.dx] = 0.0
        u[np.abs(y.ravel()) > 0.5 * ny * f.dy, :] = 0.0
    return u * np.exp(1j * reference_phase(f, x, y))


def rel(a, b) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def compare_cache(c0, c1, s_list) -> list[dict]:
    rows = []
    for s in s_list:
        a, b = c0.at(s), c1.at(s)
        same = a.u.shape == b.u.shape and math.isclose(a.dx, b.dx, rel_tol=1e-9)
        ta, tb = total_on(a, a), total_on(b, a)
        rows.append(
            {
                "s": s,
                "ra": a.representation,
                "rb": b.representation,
                "nx": a.u.shape[1],
                "same_grid": same,
                "pitch": abs(a.dx / b.dx - 1.0),
                "relu": rel(ta, tb),
                "reli": rel(np.abs(ta) ** 2, np.abs(tb) ** 2),
            }
        )
    return rows


def show_grid(rows) -> str:
    other = sum(not r["same_grid"] for r in rows)
    return (
        f" grid differs on {other} planes (largest pitch ratio - 1 {max(r['pitch'] for r in rows):.1e})"
        if other
        else ""
    )


def planes(system) -> list[float]:
    """Front and back of every real surface by chief label, and the end. Labels from the file's vertex path."""
    vs = vertex_s_mm(system)
    out = []
    for k in range(1, len(system.surfaces)):
        if system.surfaces[k].kind == "COORDBRK":
            continue
        out.extend((vs[k] - 1e-3, vs[k], vs[k] + 1e-3))
    return out


def build_pair(name, w0, n, pose=None):
    system = load_zmx(common.ZMX_DIR / f"{name}.zmx", glass=GLASS).system
    pose = np.eye(4) if pose is None else pose
    src = LaserSource(WL, (w0, w0), WAIST, (1.0, 1.0))
    grid = GridSpec(n=n, preview_n=n)
    c0 = WavePipeline(system, GLASS, src, grid).build_cache()
    path = build_path_system(
        [whole_file(system, pose, "L")],
        BenchSource(LaserSource(WL, (w0, w0), 0.0, (1.0, 1.0)), pose @ frame_at((0.0, 0.0, WAIST))),
        BenchOptions(extent_apertures=False),
        glass=GLASS,
    )
    return system, path, c0, grid


def plane_list(system, c0) -> list[float]:
    lo, hi = c0.s_range()
    s = [v for v in planes(system) if lo + 1e-6 < v < hi - 1e-6]
    s.append(hi)
    return sorted(set(s))


def arg_int(flag: str) -> int | None:
    return int(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else None


def field_case(i: int, n: int) -> None:
    cases = [
        (lbl, name, w0, pose)
        for group, lbl in ((ROW, "plan row"), (BEYOND, "outside the row"))
        for name, w0 in group
        for pose in ("id", "big")
    ]
    label, name, w0, pose_name = cases[i]
    system, path, c0, grid = build_pair(name, w0, n, BIG if pose_name == "big" else None)
    c1 = pipeline(path, grid).build_cache()
    rows = compare_cache(c0, c1, plane_list(system, c0))
    worst = max(rows, key=lambda r: r["relu"])
    print(
        f"{label:16s} {name:18s} {pose_name:4s} n={n} planes {len(rows):3d} worst relu {worst['relu']:.2e} "
        f"reli {worst['reli']:.2e} at s={worst['s']:.4f} {worst['ra']}/{worst['rb']} nx={worst['nx']}{show_grid(rows)}"
    )


PROBES = (
    ("AL100200G", 5.0, "conic +1e-4", lambda s: replace(s, conic=s.conic + 1e-4) if s.kind == "EVENASPH" else s),
    (
        "AL100200G",
        5.0,
        "PARM x(1+1e-3)",
        lambda s: replace(s, parm=tuple((i, v * (1.0 + 1e-3)) for i, v in s.parm)) if s.kind == "EVENASPH" else s,
    ),
    ("45-089", 1.0, "curv x(1+1e-5)", lambda s: replace(s, curv=s.curv * (1.0 + 1e-5))),
    ("45-089", 1.0, "curv x(1+1e-7)", lambda s: replace(s, curv=s.curv * (1.0 + 1e-7))),
    ("45-089", 1.0, "aperture dropped", lambda s: replace(s, apertures=())),
    ("45-089", 1.0, "glass -> F_SILICA", lambda s: replace(s, glass_name="F_SILICA") if s.glass_name else s),
    ("PS810-A", 1.0, "glass -> F_SILICA", lambda s: replace(s, glass_name="F_SILICA") if s.glass_name else s),
    ("MPD124-M01", 2.0, "conic +1e-5", lambda s: replace(s, conic=s.conic + 1e-5)),
    ("mirror_fold", 1.0, "mirror to plain plane", lambda s: replace(s, is_mirror=False)),
)


def probe_case(i: int, n: int) -> None:
    name, w0, label, change = PROBES[i]
    system, path, c0, grid = build_pair(name, w0, n)
    surfaces = tuple(change(s) for s in path.system.surfaces)
    bad = replace(path, system=replace(path.system, surfaces=surfaces))
    f0 = [np.asarray(f.matrix) for f in surface_frames(path.system)]
    f1 = [np.asarray(f.matrix) for f in surface_frames(bad.system)]
    frame_change = max(float(np.max(np.abs(a - b))) for a, b in zip(f0[1:], f1[1:], strict=True))
    try:
        c1 = pipeline(bad, grid).build_cache()
        rows = compare_cache(c0, c1, plane_list(system, c0))
        worst = max(rows, key=lambda r: r["relu"])
        print(
            f"{name:18s} {label:22s} frame change {frame_change:.1e}  worst relu {worst['relu']:.2e} "
            f"reli {worst['reli']:.2e}  (limit relu 1e-6){show_grid(rows)}"
        )
    except ValueError as ex:
        print(f"{name:18s} {label:22s} frame change {frame_change:.1e}  build refused: {ex}")


def source_case(i: int, n: int) -> None:
    label, w0x, waist = (("w0 +1e-3", 1.001, WAIST), ("waist +1 mm", 1.0, WAIST + 1.0))[i]
    system, path, c0, grid = build_pair("45-089", 1.0, n)
    bad = replace(path, source=replace(path.source, w0_mm=(w0x, w0x), waist_s_mm=waist))
    rows = compare_cache(c0, pipeline(bad, grid).build_cache(), plane_list(system, c0))
    worst = max(rows, key=lambda r: r["relu"])
    print(f"45-089 {label:14s} worst relu {worst['relu']:.2e} reli {worst['reli']:.2e}")


def main() -> None:
    n = arg_int("--n") or 256
    table = (("--case", field_case, 20), ("--probe", probe_case, len(PROBES)), ("--source", source_case, 2))
    for flag, fn, _count in table:
        i = arg_int(flag)
        if i is not None:
            fn(i, n)
            return
    for _flag, fn, count in table:
        for i in range(count):
            fn(i, n)


def run_scope():
    """``--short``: one thread and no slot, for pieces under the brief's 20 s; it still yields to a perf drain."""
    if "--short" in sys.argv:
        from tests._infra import locks

        locks.wait_while_perf_pending()
        return common._thread_limits(1)
    return common.cpu_slots(1)


if __name__ == "__main__":
    with run_scope():
        main()
