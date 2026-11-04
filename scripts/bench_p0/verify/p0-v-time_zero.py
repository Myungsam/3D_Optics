"""Verifier p0-v-time: which protocol rows read 0 by construction, like the old detector ladder (e2_samples, plan 415).

Sections:
  census  every protocol row and criterion in the scene lanes' result files (read only, from their worktrees or this
          tree), grouped by factor: the rows whose V or I change is under 1e-9, exactly 0 or not. No job runs.
  plants  what such a row does with an absurd setting. Each row of the protocol takes a value far below anything its
          ladder tries, on small grids. A row that still reads about 0 cannot fail on that frame. Each kind runs on
          a frame where the same absurd value must show, so the estimator itself is seen to work.
  l2      L2 on against L2 off (every comparison in the driver has L2 on both sides), bit for bit, four scenes.
  detector the repaired detector rows on own maps, own spline: the claimed 1.9e-3 at 512^2, the other kernels, the
          px-per-fringe law, and a defect only a coarse-grid job could show.

Re-run: uv run python scripts/bench_p0/verify/p0-v-time_zero.py census plants l2 detector
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import numpy as np  # noqa: E402

SMALL = 1e-9
LANES = {
    "E2.S-T": "p0-e2-st",
    "E2.S-D": "p0-e2-sd",
    "E2.S-S": "p0-e2-ss",
    "E2.S-L": "p0-e2-sl",
    "E2.S-L-B": "p0-e2-slb",
    "E2.S-TS": "p0-e2-sts",
    "E2x.S-EV": "p0-e2-extra",
    "E2x.S-W": "p0-e2-extra",
    "E2x.S-EV-lowtilt": "p0-e2-extra",
    "E2x.S-W-lowtilt": "p0-e2-extra",
    "E2x.S-LI": "p0-e2-extra",
}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _result_file(name: str, lane: str, suffix: str) -> Path | None:
    tree = Path(__file__).resolve().parents[1] / "results" / f"{name}{suffix}"
    if tree.is_file():
        return tree
    root = Path(os.environ["LOCALAPPDATA"]) / "optray" / "worktrees" / lane / "scripts" / "bench_p0" / "results"
    other = root / f"{name}{suffix}"
    return other if other.is_file() else None


def census() -> None:
    print("rows whose change is under 1e-9; v_usage first, i_rel_l2 second; (n small of n rows) per factor")
    for name, lane in LANES.items():
        detail_path = _result_file(name, lane, ".detail.json")
        if detail_path is None:
            print(f"{name}: no file")
            continue
        detail = json.loads(detail_path.read_text(encoding="utf-8"))
        print(f"{name}: {detail_path}")
        tally: dict[str, list[int]] = {}
        small_rows: list[str] = []
        for case in detail.get("cases", ()):
            rows = [
                {"factor": "final", "value": "", "change": case.get("final_row", {}).get("change")},
                *case.get("table", ()),
            ]
            for row in rows:
                change = row.get("change")
                factor = row.get("factor", "?")
                if not change:
                    continue
                t = tally.setdefault(factor, [0, 0, 0])
                t[2] += 1
                v, i = change.get("v_usage", 1.0), change.get("i_rel_l2", 1.0)
                if v < SMALL:
                    t[0] += 1
                if i < SMALL:
                    t[1] += 1
                if v < SMALL or i < SMALL:
                    small_rows.append(f"{case['label']} {factor}={row.get('value')}: V {v:.1e} I {i:.1e}")
        print("  " + "; ".join(f"{k}: V~0 {a}, I~0 {b}, of {c}" for k, (a, b, c) in tally.items()))
        for text in small_rows[:60]:
            print(f"    {text}")
        for brute in detail.get("brute", ()):
            print(f"    brute {brute.get('label')}: V {brute.get('v_usage'):.1e} I {brute.get('i_rel_l2'):.1e}")
        result_path = _result_file(name, lane, ".json")
        if result_path is not None:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            for c in result.get("criteria", ()):
                value = c.get("value")
                if isinstance(value, (int, float)) and abs(value) < SMALL:
                    print(f"    criterion reads {value:.1e}: {c['name']} | {c['case']}")


def plants() -> None:
    from proto.fringe_job import JobConfig, run_scene

    from tests.data import bench_scenes as bs

    brute = frozenset({"L2", "L4"})
    point = frozenset({"L1", "L2", "L3", "L4"})
    ext = frozenset({"L1", "L1p", "L2", "L3", "L4"})

    def maps(result):
        ia, ib = result.arm_intensity
        m = result.mutual[(0, 1)]
        total = ia + ib
        return total + 2.0 * m.real, 2.0 * np.abs(m) / np.where(total > 0.0, total, np.inf)

    def change(run, base):
        i, v = maps(run)
        i0, v0 = maps(base)
        lit = i0 >= 0.1 * i0.max()
        use = np.abs(v - v0) / (0.02 * np.maximum(v0, 0.2))
        return float(use[lit].max()), float(np.linalg.norm(i - i0) / np.linalg.norm(i0)), float(v0[lit].max())

    grids = {"field_n": 128, "det_n": 256, "surface_model": "straight"}
    print(
        "point source: base L0 at the rule's N. The row's value, absurdly far down. 'can fail' needs usage > 1 or I >"
        " 5e-3"
    )
    frames = [
        ("S-T alpha 0", bs.s_t(0.0, 0.0)),
        ("S-T alpha 0, offset 2", bs.s_t(0.0, 2.0)),
        ("S-T alpha 2", bs.s_t(2.0, 0.0)),
        ("S-T alpha 2, offset 6", bs.s_t(2.0, 6.0)),
        ("S-T alpha 2, offset 33", bs.s_t(2.0, 33.0)),
        ("S-T alpha 0, offset 41 (5 D_FWHM)", bs.s_t(0.0, 20.6)),
        ("S-D L 10, x -213", bs.s_d(10.0, 0.0, -213.0)),
        ("S-D L 10, x 0", bs.s_d(10.0, 0.0, 0.0)),
    ]
    for name, scene in frames:
        base = run_scene(scene, JobConfig(levels=brute, **grids))
        rows = []
        for title, config in (
            ("N_sigma 3", JobConfig(levels=brute, n_sigma=3, **grids)),
            ("N_sigma 6", JobConfig(levels=brute, n_sigma=6, **grids)),
            ("N_env 1, N_sigma 3", JobConfig(levels=point, n_env=1, n_sigma=3, **grids)),
            ("field 32", JobConfig(levels=brute, **{**grids, "field_n": 32})),
        ):
            use, rel, top = change(run_scene(scene, config), base)
            rows.append(f"{title}: V {use:.2e} I {rel:.2e}")
        print(f"  {name} (N {base.n_sigma}, lit V up to {top:.2e}): " + "; ".join(rows))

    print("emitters: S-TS and S-S, base L0 at the rule's M; M far down. Small grids")
    grid_small = {"field_n": 128, "det_n": 128, "surface_model": "straight"}
    for name, scene, levels in (
        ("S-TS d 0", bs.s_ts(0.0, 0.0), ext),
        ("S-TS d 133 OPD 4", bs.s_ts(133.0, bs.delta_t_for_opd_mm(4.0, 133.0)), ext),
        ("S-S d 0", bs.s_s(0.0), brute),
        ("S-S u 1.5", bs.s_s(bs.d_for_u_um(1.5, 0.2)), brute),
    ):
        n_env = {"n_env": 1} if "L1" in levels else {}
        base = run_scene(scene, JobConfig(levels=levels, **n_env, **grid_small))
        rows = []
        for m in ((1, 1), (3, 1), (3, 3), (5, 3)):
            use, rel, top = change(run_scene(scene, JobConfig(levels=levels, m=m, **n_env, **grid_small)), base)
            rows.append(f"M {m}: V {use:.2e} I {rel:.2e}")
        print(f"  {name} (rule M {base.m}, lit V up to {top:.3f}): " + "; ".join(rows))
    _ = replace


def l2() -> None:
    from proto.fringe_job import JobConfig, run_scene

    from tests.data import bench_scenes as bs

    with_l2 = {"S": frozenset({"L2", "L4"}), "L3": frozenset({"L1", "L2", "L3", "L4"})}
    without = {"S": frozenset({"L4"}), "L3": frozenset({"L1", "L3", "L4"})}
    grids = {"field_n": 128, "det_n": 256, "surface_model": "straight"}
    print(
        "L2 on against off: largest |change| of the arm intensities and the mutual term, relative to the largest"
        " intensity"
    )
    for name, scene, kind, extra in (
        ("S-T alpha 2 offset 6", bs.s_t(2.0, 6.0), "S", {}),
        ("S-T alpha 2 offset 6, L1 + L3", bs.s_t(2.0, 6.0), "L3", {"n_env": 3}),
        ("S-D L 10 alpha 2", bs.s_d(10.0, 2.0), "S", {}),
        ("S-L-B", bs.s_l_b(), "S", {}),
    ):
        on = run_scene(scene, JobConfig(levels=with_l2[kind], **extra, **grids))
        off = run_scene(scene, JobConfig(levels=without[kind], **extra, **grids))
        top = float(np.max(on.arm_intensity[0]))
        d_a = float(np.max(np.abs(on.arm_intensity[0] - off.arm_intensity[0]))) / top
        d_m = float(np.max(np.abs(on.mutual[(0, 1)] - off.mutual[(0, 1)]))) / top
        same = np.array_equal(on.mutual[(0, 1)], off.mutual[(0, 1)])
        print(
            f"  {name}: bit identical {same}; arm {d_a:.2e}, mutual {d_m:.2e}; hits {on.interp_hits} misses"
            f" {on.interp_misses},"
            f" off hits {off.interp_hits} misses {off.interp_misses}"
        )


def detector() -> None:
    """Own maps: Gaussian beams and own dense gamma, on the base grid. Own spline: scipy's interpolating cubic per"
    " axis."""
    from scipy.interpolate import RectBivariateSpline

    wave = _load("p0-v-time_wave")
    r = wave.R
    w_mm = wave.THETA * wave.F_MM

    def own_i(frame, n):
        pa, pb, axis = wave.unfolded(frame, n)
        ia = 0.25 * np.exp(-2.0 * (pa[..., 0] ** 2 + pa[..., 1] ** 2) / w_mm**2)
        ib = 0.25 * np.exp(-2.0 * (pb[..., 0] ** 2 + pb[..., 1] ** 2) / w_mm**2)
        d_row = ((pa[..., 2] - pb[..., 2]) * 1e3)[:, n // 2]
        g = r.gamma_dense(d_row, n=2**13)[:, None]
        return ia + ib + 2.0 * np.sqrt(ia * ib) * g.real, axis

    print("I rel L2 of a coarse detector read back on the 1024 grid, own map (lane's row at this frame in brackets)")
    lane = {
        (2.0, 0.0, 512): 1.863e-3,
        (1.0, 0.0, 512): 1.059e-4,
        (1.0, 0.0, 256): 2.002e-3,
        (0.5, 0.0, 256): 1.051e-4,
        (0.25, 0.0, 256): 7.087e-6,
    }
    for alpha, off in ((0.25, 0.0), (0.5, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 3.0), (2.0, 6.0), (4.0, 0.0)):
        frame = wave.Frame(alpha, off)
        fine, axis = own_i(frame, 1024)
        rows = []
        slope = 2.0 * alpha  # um per mm of detector
        period_um = r.LAM0_UM / (2.0 * math.sin(alpha * 1e-3))
        for n in (512, 256, 128):
            s = 1024 // n
            coarse = fine[::s, ::s]
            spline = RectBivariateSpline(axis[::s], axis[::s], coarse, kx=3, ky=3, s=0)
            back = spline(axis, axis)
            rel = np.linalg.norm(back - fine) / np.linalg.norm(fine)
            ref = lane.get((alpha, off, n))
            rows.append(f"{n}: {period_um / (12e3 / n):.2f} px/fringe {rel:.3e}" + (f" [{ref:.3e}]" if ref else ""))
        print(f"  alpha {alpha} offset {off}: " + "; ".join(rows) + f" (slope {slope} um/mm)")

    print("the law: rel error of a pure fringe read back against px/fringe (own, 1-D, no beam): cubic spline, bilinear")
    from scipy.interpolate import CubicSpline

    for px in (3.0, 4.0, 4.44, 5.0, 5.65, 6.0, 7.0, 8.0, 11.3, 16.0, 22.6):
        x = np.arange(0.0, 400.0)
        fine_x = np.arange(0.0, 399.0, 1.0 / 32.0)
        tone = np.cos(2.0 * np.pi * x / px)
        exact = np.cos(2.0 * np.pi * fine_x / px)
        sel = (fine_x > 50.0) & (fine_x < 350.0)
        cubic = np.linalg.norm((CubicSpline(x, tone)(fine_x) - exact)[sel]) / np.linalg.norm(exact[sel])
        linear = np.linalg.norm((np.interp(fine_x, x, tone) - exact)[sel]) / np.linalg.norm(exact[sel])
        print(f"  {px:5.2f} px/fringe: cubic {cubic:.3e}, bilinear {linear:.3e}")

    print("Fourier read-back, own map on 1024: the docstring's '16^2 passes at 2e-5' per frame")
    from scipy import signal

    for alpha, off in ((0.0, 0.0), (0.25, 0.0), (1.0, 0.0), (2.0, 0.0)):
        fine, _ = own_i(wave.Frame(alpha, off), 1024)
        rows = []
        for n in (16, 32, 64, 128, 256, 512):
            s = 1024 // n
            back = signal.resample(signal.resample(fine[::s, ::s], 1024, axis=0), 1024, axis=1)
            rows.append(f"{n}: {np.linalg.norm(back - fine) / np.linalg.norm(fine):.1e}")
        print(f"  alpha {alpha} offset {off}: " + "; ".join(rows))


def main() -> None:
    which = sys.argv[1:] or ["census", "plants", "l2", "detector"]
    if "census" in which:
        census()
    if "detector" in which:
        detector()
    if not {"plants", "l2"} & set(which):
        return
    with common.cpu_slots(1):
        if "plants" in which:
            plants()
        if "l2" in which:
            l2()


if __name__ == "__main__":
    main()
