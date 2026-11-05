"""Verifier p0-v-bridge, AC-50b: ``input_field`` against the analysis segment, on the plan's own number and beyond it.

Rerun: ``uv run python scripts/bench_p0/verify/p0-v-bridge_ac50.py [--wide]`` (one slot), or one piece with
``--short --plan i`` (0..2) or ``--short --case i`` (0..26).

Reference: ``WavePipeline`` without ``input_field`` (v1.1's analysis segment) on the original file. Against it: the same
pipeline with TEM00 passed as ``input_field``, and the bridged system with ``laser_input``. Three ways of putting two
grids on one, so a comparison artefact shows up as a disagreement between them:

- ``review``: plan 310's script (``.omc/research/optical-bench/arch/g.py:51-56``), cubic interpolation of intensity,
times
  ``ratio**-2``;
- ``cubic``: the same interpolation without that factor;
- ``dft``: band-limited interpolation of the complex field by a matrix DFT, then intensity.

A planted 1e-3 amplitude scale must read 2e-3 in each estimator, or that estimator cannot resolve the limit under test.
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402
from proto.bridge import (  # noqa: E402
    BenchOptions,
    BenchSource,
    build_path_system,
    frame_at,
    laser_input,
    pipeline,
    whole_file,
)

from optray.contracts.source_imaging_types import LaserSource  # noqa: E402
from optray.contracts.wave_types import GridSpec, pilot_from_waist  # noqa: E402
from optray.geometry.frames import vertex_s_mm  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.sources import gsm_pipeline as gp  # noqa: E402
from optray.wave.pipeline import WavePipeline  # noqa: E402
from optray.zmx.load import load_zmx  # noqa: E402

GLASS = default_glass_provider()
WL = 0.6328


def load(name):
    return load_zmx(common.ZMX_DIR / f"{name}.zmx", glass=GLASS).system


def dft_onto(field, grid_field) -> np.ndarray:
    """Band-limited value of ``field.u`` at ``grid_field``'s pixel coordinates; zero outside ``field``'s window."""
    u = np.asarray(field.u, dtype=np.complex128)
    ny, nx = u.shape
    my, mx = grid_field.u.shape
    spec = np.fft.fft2(np.fft.ifftshift(u))
    fx, fy = np.fft.fftfreq(nx, field.dx), np.fft.fftfreq(ny, field.dy)
    x = (np.arange(mx) - mx // 2) * grid_field.dx
    y = (np.arange(my) - my // 2) * grid_field.dy
    ex = np.exp(2j * np.pi * np.outer(x, fx))
    ey = np.exp(2j * np.pi * np.outer(y, fy))
    out = ey @ spec @ ex.T / (nx * ny)
    halfx, halfy = 0.5 * nx * field.dx, 0.5 * ny * field.dy
    out[:, np.abs(x) > halfx] = 0.0
    out[np.abs(y) > halfy, :] = 0.0
    return out


def rel(a, b) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def compare(a, b) -> dict:
    """``a`` (analysis) against ``b`` (input field), intensity rel L2 by the three resampling routes."""
    ia = np.abs(np.asarray(a.u, dtype=np.complex128)) ** 2
    ib = np.abs(np.asarray(b.u, dtype=np.complex128)) ** 2
    ratio = a.dx / b.dx
    ny, nx = ia.shape
    my, mx = ib.shape
    yy, xx = np.indices(ia.shape)
    coords = [(yy - ny // 2) * ratio + my // 2, (xx - nx // 2) * ratio + mx // 2]
    cubic = map_coordinates(ib, coords, order=3)
    dft = np.abs(dft_onto(b, a)) ** 2
    direct = rel(ia, ib) if ia.shape == ib.shape else math.nan
    return {
        "pitch_rel": abs(ratio - 1.0),
        "shape": (ia.shape, ib.shape),
        "rep": (a.representation, b.representation),
        "review": rel(ia, cubic * ratio**-2),
        "cubic": rel(ia, cubic),
        "dft": rel(ia, dft),
        "direct": direct,
        "peak_ratio_err": float(abs(ia.max() / ib.max() - 1.0)),
        "power_ratio_err": float(abs(ia.sum() * a.dx * a.dy / (ib.sum() * b.dx * b.dy) - 1.0)),
    }


def caches(name, w0, waist, n, *, bridged=False):
    system = load(name)
    src = LaserSource(WL, (w0, w0), waist, (1.0, 1.0))
    grid = GridSpec(n=n, preview_n=n)
    pipe = WavePipeline(system, GLASS, src, grid)
    analysis = pipe.build_cache()
    if bridged:
        path = build_path_system(
            [whole_file(system, None, "L")],
            BenchSource(replace(src, waist_s_mm=0.0), frame_at((0.0, 0.0, waist))),
            BenchOptions(extent_apertures=False),
            glass=GLASS,
        )
        p = pipeline(path, grid)
        cache = pipeline(path, grid, input_field=laser_input(path, p.input_plane())).build_cache()
    else:
        plane = pipe.input_plane()
        pilot = pilot_from_waist((w0, w0), (waist, waist), plane.s_mm, plane.n, WL, plane.frame)
        cache = WavePipeline(system, GLASS, src, grid, input_field=(gp._gauss_mode(plane, pilot), pilot)).build_cache()
    return system, analysis, cache


def plan_row(only: int | None = None) -> None:
    """Plan 310: LA1131, three beams, the two planes the review script used."""
    print("-- plan 310's three cases on the review script's planes (s = 25 and the end), both estimators")
    for i, (w0, waist) in enumerate(((1.0, -10.0), (1.0, -100.0), (2.0, 0.0))):
        if only is not None and i != only:
            continue
        system, c0, c1 = caches("LA1131", w0, waist, 256)
        for s in (25.0, c0.s_range()[1]):
            r = compare(c0.at(s), c1.at(s))
            print(
                f"w0={w0} waist={waist:7.1f} s={s:8.3f} pitch rel {r['pitch_rel']:.2e} review(ratio**-2) "
                f"{r['review']:.2e}"
                f" cubic {r['cubic']:.2e} dft {r['dft']:.2e} power err {r['power_ratio_err']:.2e} rep {r['rep']}"
            )
    if only is not None:
        return
    print("-- planted: amplitude x(1+1e-3) on the input-field side at one plane (expect 2e-3 in each estimator)")
    system, c0, c1 = caches("LA1131", 1.0, -100.0, 256)
    s = c0.s_range()[1]
    b = c1.at(s)
    r = compare(c0.at(s), replace(b, u=(np.asarray(b.u) * (1.0 + 1e-3)).astype(np.complex64)))
    print(f"review {r['review']:.2e} cubic {r['cubic']:.2e} dft {r['dft']:.2e}")


def surfaces_planes(system, lo, hi) -> list[float]:
    vs = vertex_s_mm(system)
    out = [hi]
    for k in range(1, len(system.surfaces) - 1):
        if system.surfaces[k].kind != "COORDBRK" and lo < vs[k] < hi:
            out.append(vs[k])
    return sorted(set(out))


def matrix(wide: bool, only: int | None = None) -> None:
    """Outside the lane's range: other lenses, beam sizes, clips, waists, grids. Worst plane per case."""
    cases = [
        ("LA1131", 1.0, -100.0, 256),
        ("45-089", 1.0, -20.0, 256),
        ("45-089", 0.5, -20.0, 256),
        ("45-089", 0.2, -20.0, 256),
        ("AL100200G", 5.0, -20.0, 256),
        ("MPD124-M01", 2.0, -20.0, 256),
        ("PS810-A", 1.0, -20.0, 256),
        ("mirror_fold", 1.0, -20.0, 256),
        ("plate_coordbrk20", 1.0, -20.0, 256),
    ]
    if wide:
        cases += [
            ("LA1131", 3.0, -20.0, 256),
            ("LA1131", 5.0, -20.0, 256),
            ("LA1131", 0.5, -500.0, 256),
            ("LA1131", 0.3, -1000.0, 256),
            ("LA1131", 1.0, -100.0, 512),
            ("45-089", 1.0, -20.0, 512),
            ("45-089", 2.0, -20.0, 256),
            ("45-089", 1.0, -200.0, 256),
            ("45-089", 0.5, -500.0, 256),
            ("22-155", 1.0, -20.0, 256),
            ("22-155", 2.0, -100.0, 256),
            ("landscape", 1.0, -20.0, 256),
            ("landscape", 2.5, -20.0, 256),
            ("AL75150G", 5.0, -20.0, 256),
            ("AL100200G", 20.0, -20.0, 256),
            ("MPD124-M01", 5.0, -20.0, 256),
            ("45-940", 1.0, -20.0, 256),
            ("PS810-A", 3.0, -20.0, 256),
        ]
    print(
        "-- matrix, worst over the surface planes and the end; dft is the estimator without the interpolation artefact"
    )
    for name, w0, waist, n in cases if only is None else cases[only : only + 1]:
        system, c0, c1 = caches(name, w0, waist, n)
        lo, hi = c0.s_range()
        rows = [(s, compare(c0.at(s), c1.at(s))) for s in surfaces_planes(system, lo, hi)]
        worst = max(rows, key=lambda t: t[1]["dft"])
        s, r = worst
        print(
            f"{name:18s} w0={w0:4.1f} waist={waist:8.1f} n={n:4d} worst dft {r['dft']:.2e} cubic {r['cubic']:.2e} "
            "review"
            f" {r['review']:.2e} at s={s:.3f} pitch rel {r['pitch_rel']:.2e} power err {r['power_ratio_err']:.2e}"
            f" planes {len(rows)} apertures {sum(1 for x in system.surfaces if x.apertures)}"
        )


def anatomy(name: str, w0: float, waist: float, n: int) -> None:
    """Where the difference lives on a hard clip, and whether it survives when both routes share one pitch."""
    system = load(name)
    radii = sorted({a.a for s in system.surfaces for a in s.apertures})
    src = LaserSource(WL, (w0, w0), waist, (1.0, 1.0))
    grid = GridSpec(n=n, preview_n=n)
    _, c0, c1 = caches(name, w0, waist, n)
    lo, hi = c0.s_range()
    for s in surfaces_planes(system, lo, hi):
        a, b = c0.at(s), c1.at(s)
        ia = np.abs(np.asarray(a.u, np.complex128)) ** 2
        ib = np.abs(dft_onto(b, a)) ** 2
        ny, nx = ia.shape
        x = (np.arange(nx) - nx // 2) * a.dx
        y = (np.arange(ny) - ny // 2) * a.dy
        r = np.hypot(x[None, :], y[:, None])
        diff = ia - ib
        total = float(np.linalg.norm(diff) / np.linalg.norm(ia))
        ring = np.zeros_like(r, dtype=bool)
        for radius in radii:
            ring |= np.abs(r - radius) <= 3.0 * a.dx
        inside = float(np.linalg.norm(diff[~ring]) / np.linalg.norm(ia))
        print(
            f"   s={s:8.3f} pitch rel {abs(a.dx / b.dx - 1.0):.2e} dx {a.dx:.5f} rel L2 {total:.2e}, without the 3-px "
            f"ring round r={radii}: {inside:.2e}"
        )
    # the same two routes forced onto one pitch, the coarser of the source plane's and the first surface's
    plane = WavePipeline(system, GLASS, src, grid).input_plane()
    coarse = max(plane.dx_mm, c0.at(float(surfaces_planes(system, lo, hi)[0])).dx)
    fixed = GridSpec(n=n, preview_n=n, dx_mm=coarse, dy_mm=coarse)
    pipe = WavePipeline(system, GLASS, src, fixed)
    c0 = pipe.build_cache()
    plane = pipe.input_plane()
    pilot = pilot_from_waist((w0, w0), (waist, waist), plane.s_mm, plane.n, WL, plane.frame)
    c1 = WavePipeline(system, GLASS, src, fixed, input_field=(gp._gauss_mode(plane, pilot), pilot)).build_cache()
    for s in surfaces_planes(system, lo, hi):
        a, b = c0.at(s), c1.at(s)
        same = a.u.shape == b.u.shape and a.dx == b.dx
        ia = np.abs(np.asarray(a.u, np.complex128)) ** 2
        ib = np.abs(np.asarray(b.u, np.complex128)) ** 2 if same else np.abs(dft_onto(b, a)) ** 2
        print(f"   one pitch dx {a.dx:.5f}: s={s:8.3f} same grid {same} rel L2 {rel(ia, ib):.2e}")


def run_scope():
    """``--short``: one thread and no slot, for pieces under the brief's 20 s; it still yields to a perf drain."""
    if "--short" in sys.argv:
        from tests._infra import locks

        locks.wait_while_perf_pending()
        return common._thread_limits(1)
    return common.cpu_slots(1)


if __name__ == "__main__":
    with run_scope():
        if "--lane" in sys.argv:  # name,w0,waist,grid: the lane's own estimator, as the thing tested, outside its range
            import e1_a_geometry as lane

            name, w0, waist, grid_name = sys.argv[sys.argv.index("--lane") + 1].split(",")
            row = lane.ac50_case(name, float(w0), float(waist), grid_name)
            keep = (
                "file",
                "w0",
                "waist",
                "grid",
                "worst_i_rel_l2",
                "at_s",
                "median_i_rel_l2",
                "planes",
                "other_grid_planes",
                "pitch_rel",
                "interpolation_floor",
                "edge_over_peak",
                "rule6_added",
            )
            print({k: row.get(k) for k in keep})
        elif "--anatomy" in sys.argv:  # name,w0,waist,n
            name, w0, waist, n = sys.argv[sys.argv.index("--anatomy") + 1].split(",")
            print(f"{name} w0={w0} waist={waist} n={n}")
            anatomy(name, float(w0), float(waist), int(n))
        elif "--adhoc" in sys.argv:  # name,w0,waist,n
            name, w0, waist, n = sys.argv[sys.argv.index("--adhoc") + 1].split(",")
            system, c0, c1 = caches(name, float(w0), float(waist), int(n))
            lo, hi = c0.s_range()
            rows = [(s, compare(c0.at(s), c1.at(s))) for s in surfaces_planes(system, lo, hi)]
            s, r = max(rows, key=lambda t: t[1]["dft"])
            print(
                f"{name:10s} w0={float(w0):5.2f} waist={float(waist):8.1f} n={n} worst dft {r['dft']:.2e} cubic "
                f"{r['cubic']:.2e} "
                f"at s={s:.3f} pitch rel {r['pitch_rel']:.2e} power err {r['power_ratio_err']:.2e}"
            )
        elif "--plan" in sys.argv:
            plan_row(int(sys.argv[sys.argv.index("--plan") + 1]))
        elif "--case" in sys.argv:
            matrix(True, int(sys.argv[sys.argv.index("--case") + 1]))
        else:
            plan_row()
            matrix("--wide" in sys.argv)
