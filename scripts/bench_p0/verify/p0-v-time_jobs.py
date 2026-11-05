"""Verifier p0-v-time: the fringe job (thing under test) against this lane's own wave reference, S-T and S-D frames.

Sections, each printing a table; `proto.*` and `references.py` are imported only as what is tested:
  st        every S-T frame: job L0 and L1 + L3 against own `sphere` and `gauss` maps, per pixel and threshold;
            `references.UnfoldedScene` against own `gauss`
  plants    the lane's planted defects against own `sphere`, per gate: what a reference with the r^4 term would do
  floor     the dim-pixel floor: own sphere vs own gauss at f = 100, 200, 400, 800 mm (no job involved)
  sd        S-D frames against own `sphere`, with the window and cap numbers of the job
  fit       the job's chief OPL fit and group delay against own Sellmeier at L = 1, 2, 5, 10
  bands     outside 530/30 nm: S-T and S-D with other centres and bandwidths, against own dense |gamma|

Re-run: uv run python scripts/bench_p0/verify/p0-v-time_jobs.py st [bands plants floor sd fit]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import numpy as np  # noqa: E402

W = None  # set in main: the own wave module


def load_wave():
    import importlib.util

    spec = importlib.util.spec_from_file_location("vt_wave", Path(__file__).with_name("p0-v-time_wave.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def job_v(result) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ia, ib = result.arm_intensity
    m = result.mutual[(0, 1)]
    total = ia + ib
    return ia, ib, m, np.where(total > 0.0, 2.0 * np.abs(m) / np.where(total > 0.0, total, 1.0), 0.0)


def line(rows) -> str:
    return "  ".join(f"{r['frac']:.0e}:{r['usage']:.3f}" for r in rows)


def complex_err(m, ref, i_ref, frac=1e-3) -> float:
    lit = i_ref >= frac * float(i_ref.max())
    denominator = float(np.linalg.norm(np.abs(ref)[lit]))
    return float(np.linalg.norm((m - ref)[lit]) / denominator) if denominator > 0.0 else float("nan")


def s_t_frames() -> None:
    from proto import references as rf
    from proto.fringe_job import JobConfig, run_scene

    from tests.data import bench_scenes as bs

    brute = frozenset({"L2", "L4"})
    point = frozenset({"L1", "L2", "L3", "L4"})
    frames = [(0.0, 0.0), (0.25, 0.0), (0.5, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 6.0), (2.0, 23.9), (2.0, 33.0)]
    print("usage = |V - V_ref| / (0.02 max(V_ref, 0.2)) per I >= frac max I; n = 512 detector, every pixel")
    for alpha, off in frames:
        frame = W.Frame(alpha, off)
        scene = bs.s_t(alpha, off)
        sphere = W.own_maps(frame, 512, "sphere")
        gauss = W.own_maps(frame, 512, "gauss")
        print(
            f"\n[alpha {alpha}, offset {off}] OPD {sphere.opd_um.min():.3f} .. {sphere.opd_um.max():.3f} own N"
            f" {sphere.n_sigma}"
        )
        print(f"  own sphere vs gauss:  {line(W.usage_table(sphere.v_map, gauss.v_map, gauss.intensity))}")
        for name, config in (
            ("L0", JobConfig(field_n=128, det_n=512, levels=brute, surface_model="straight")),
            ("L1+L3", JobConfig(field_n=128, det_n=512, levels=point, n_env=1, surface_model="straight")),
        ):
            result = run_scene(scene, config)
            ia, ib, m, v = job_v(result)
            d = result.d_max["0,1"]
            print(
                f"  job {name:6s} N {result.n_sigma} rule {result.n_sigma_rule} d_max {d['d_max_um']:.3f} raw"
                f" {d['raw_um']:.3f}"
                f" window {d['window_um']:.3f} det {result.det.nx}"
            )
            print(f"    vs sphere: {line(W.usage_table(v, sphere.v_map, sphere.intensity))}")
            print(f"    vs gauss:  {line(W.usage_table(v, gauss.v_map, gauss.intensity))}")
            i_job = ia + ib + 2.0 * m.real
            print(
                "    I rel L2 vs sphere"
                f" {np.linalg.norm(i_job - sphere.intensity) / np.linalg.norm(sphere.intensity):.3e}"
                f" gauss {np.linalg.norm(i_job - gauss.intensity) / np.linalg.norm(gauss.intensity):.3e};"
                f" complex mutual vs sphere (I>=1e-3) {complex_err(m, sphere.mutual, sphere.intensity):.3e}"
            )
        ref = rf.UnfoldedScene(scene).pixel_maps(512)
        print(
            f"  references vs own gauss: V {line(W.usage_table(ref.v_map, gauss.v_map, gauss.intensity))};"
            f" I rel L2 {np.linalg.norm(ref.intensity - gauss.intensity) / np.linalg.norm(gauss.intensity):.3e};"
            f" complex mutual (I>=1e-3) {complex_err(ref.mutual, gauss.mutual, gauss.intensity):.3e}"
        )


def st_plants() -> None:
    """The lane's planted defects against a reference that holds the r^4 term: own sphere. Does a lower gate get its
    margin back and still catch them?"""
    from proto.fringe_job import JobConfig, run_scene

    from tests.data import bench_scenes as bs

    brute = frozenset({"L2", "L4"})
    grids = {"field_n": 128, "det_n": 512, "levels": brute, "surface_model": "straight"}
    fracs = (0.1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
    print("usage per gate against own sphere (with r^4) and own gauss (without): correct job, then the planted")
    for alpha, off, name, change in (
        (2.0, 6.0, "correct", {}),
        (2.0, 6.0, "d_max_center (N 16)", {"defect": "d_max_center"}),
        (2.0, 0.0, "correct", {}),
        (2.0, 0.0, "d_max_center (N 12)", {"defect": "d_max_center"}),
        (2.0, 33.0, "correct", {}),
        (2.0, 33.0, "fixed N 21", {"n_sigma": 21}),
        (2.0, 6.0, "fixed N 18", {"n_sigma": 18}),
        (2.0, 6.0, "fixed N 17", {"n_sigma": 17}),
        (1.0, 0.0, "fixed N 10", {"n_sigma": 10}),
    ):
        frame = W.Frame(alpha, off)
        sphere = W.own_maps(frame, 512, "sphere")
        gauss = W.own_maps(frame, 512, "gauss")
        result = run_scene(bs.s_t(alpha, off), JobConfig(**grids, **change))
        _, _, _, v = job_v(result)
        print(f"  alpha {alpha} offset {off} {name}: N {result.n_sigma}")
        print(f"    sphere: {line(W.usage_table(v, sphere.v_map, sphere.intensity, fracs))}")
        print(f"    gauss:  {line(W.usage_table(v, gauss.v_map, gauss.intensity, fracs))}")


def floor() -> None:
    print("own sphere vs own gauss: alpha 2, offset 6, V usage per threshold (no job)")
    frame = W.Frame(2.0, 6.0)
    for f_mm in (100.0, 200.0, 400.0, 800.0):
        # own_maps keeps the beam: theta f = 2 mm, as the lane's floor section does.
        sphere = W.own_maps(frame, 256, "sphere", f_mm=f_mm)
        gauss = W.own_maps(frame, 256, "gauss", f_mm=f_mm)
        rows = W.usage_table(sphere.v_map, gauss.v_map, gauss.intensity)
        rel = np.linalg.norm(sphere.intensity - gauss.intensity) / np.linalg.norm(gauss.intensity)
        print(f"  f {f_mm:5.0f}: {line(rows)}  I rel L2 {rel:.2e}")
    print("ln(I_sphere / I_gauss) of the untilted arm at r, own maps, against the lane's 'measured' column")
    plain = W.Frame(0.0, 0.0)
    sphere = W.own_maps(plain, 512, "sphere")
    gauss = W.own_maps(plain, 512, "gauss")
    pitch = 2.0 * plain.det_half_mm / 512
    scale = sphere.ib[256, 256] / gauss.ib[256, 256]
    for r_mm, lane in ((2.0, -0.0001), (3.0, -0.0055), (4.0, -0.0233), (5.0, -0.0623)):
        k = 256 + round(r_mm / pitch)
        print(
            f"  r {k * pitch - 256 * pitch:.3f} mm: own {np.log(sphere.ib[k, 256] / scale / gauss.ib[k, 256]):+.4f}"
            f" (lane {lane:+.4f})"
        )


def s_d_frames() -> None:
    from proto.fringe_job import JobConfig, run_scene

    from tests.data import bench_scenes as bs

    brute = frozenset({"L2", "L4"})
    point = frozenset({"L1", "L2", "L3", "L4"})
    print("S-D frames (plate round trip L, offset = peak offset from the plan's table)")
    for l_mm, alpha, off in (
        (10.0, 2.0, 0.0),
        (10.0, 0.0, -145.0),
        (10.0, 2.0, -145.0),
        (2.0, 2.0, 0.0),
        (50.0, 2.0, 0.0),
    ):
        scene = bs.s_d(l_mm, alpha, off)
        m1_um = (bs.NG_BK7_530 - 1.0) * l_mm * 1e3 + off
        frame = W.Frame(alpha, 0.5 * m1_um, l_mm)
        own = {}
        grids = {"field_n": 128, "det_n": 256, "surface_model": "straight"}
        for name, config in (
            ("L0 rule", JobConfig(levels=brute, **grids)),
            ("L1+L3 rule", JobConfig(levels=point, n_env=1, l3_rule=True, **grids)),
            ("L0 no window", JobConfig(levels=brute, defect="no_window", **grids)),
            ("L0 cap defect", JobConfig(levels=brute, defect="d_max_spread_cap", **grids)),
        ):
            result = run_scene(scene, config)
            ia, ib, m, v = job_v(result)
            d = result.d_max["0,1"]
            n = result.det.nx
            if n not in own:
                own[n] = W.own_maps(frame, n, "sphere")
            ref = own[n]
            print(
                f"  L {l_mm} alpha {alpha} offset {off} {name}: N {result.n_sigma} rule {result.n_sigma_rule} det {n}"
                f" d_max {d['d_max_um']:.3f} raw {d['raw_um']:.3f} d_g {d['d_g_um']:.3f} spread {d['d_spread_um']:.3f}"
                f" window {d['window_um']:.3f} lut_rule {result.lut_rule}"
            )
            i_job = ia + ib + 2.0 * m.real
            print(
                f"    V vs own sphere: {line(W.usage_table(v, ref.v_map, ref.intensity))}; I rel L2"
                f" {np.linalg.norm(i_job - ref.intensity) / np.linalg.norm(ref.intensity):.2e}; max V {v.max():.4f}"
                f" own {ref.v_map.max():.4f};"
                f" complex mutual (I>=1e-3) {complex_err(m, ref.mutual, ref.intensity):.2e}"
            )


def bands() -> None:
    """Outside the lanes' 530/30 nm: S-T and S-D with another centre or bandwidth, against own Gaussian beams and
    own dense |gamma|. Beams and the r^4 term are as in the scene, so the 10 % gate is the one that reads."""
    from dataclasses import replace

    from proto import metrics as mt
    from proto.fringe_job import JobConfig, run_scene

    from tests.data import bench_scenes as bs

    R = W.R
    brute = frozenset({"L2", "L4"})
    point = frozenset({"L1", "L2", "L3", "L4"})
    w_mm = W.THETA * W.F_MM
    print(
        "S-T, alpha 2: job V against own V on Gaussian beams, usage at I >= 10 %, 1e-3; N rule; alias of a planted N/2"
    )
    for lam0, dlam in (
        (0.53, 0.002),
        (0.53, 0.010),
        (0.53, 0.100),
        (0.40, 0.030),
        (0.80, 0.030),
        (0.80, 0.150),
        (1.06, 0.030),
    ):
        for off in (0.0, 6.0):
            frame = W.Frame(2.0, off)
            scene = bs.s_t(2.0, off)
            scene = replace(scene, source=replace(scene.source, wl_um=lam0, fwhm_um=dlam))
            row = []
            for name, config in (
                ("L0", JobConfig(field_n=128, det_n=512, levels=brute, surface_model="straight")),
                ("L1+L3", JobConfig(field_n=128, det_n=512, levels=point, n_env=1, surface_model="straight")),
            ):
                result = run_scene(scene, config)
                n = result.det.nx
                pa, pb, _ = W.unfolded(frame, n)
                ia = 0.25 * np.exp(-2.0 * (pa[..., 0] ** 2 + pa[..., 1] ** 2) / w_mm**2)
                ib = 0.25 * np.exp(-2.0 * (pb[..., 0] ** 2 + pb[..., 1] ** 2) / w_mm**2)
                d_row = ((pa[..., 2] - pb[..., 2]) * 1e3)[:, n // 2]
                g = R.gamma_dense(d_row, lam0, dlam, n=2**14)[:, None]
                amp = 2.0 * np.sqrt(ia * ib) / (ia + ib)
                ref = amp * np.abs(g)
                i_ref = ia + ib + 2.0 * np.sqrt(ia * ib) * g.real
                jia, jib = result.arm_intensity
                total = jia + jib
                v = 2.0 * np.abs(result.mutual[(0, 1)]) / np.where(total > 0.0, total, np.inf)
                use = np.abs(v - ref) / (0.02 * np.maximum(ref, 0.2))
                i_job = total + 2.0 * result.mutual[(0, 1)].real
                row.append(
                    f"{name} N {result.n_sigma} det {n}:"
                    f" {use[i_ref >= 0.1 * i_ref.max()].max():.3f}/{use[i_ref >= 1e-3 * i_ref.max()].max():.3f}"
                    f" Irel {np.linalg.norm(i_job - i_ref) / np.linalg.norm(i_ref):.1e}"
                )
            print(f"  {lam0 * 1e3:.0f}/{dlam * 1e3:.0f} nm offset {off}: " + "; ".join(row))
    print("S-D, alpha 0, L1 + L3 under the rule: job V_mutual against own |gamma|")
    config = JobConfig(field_n=64, det_n=64, levels=point, n_env=1, l3_rule=True, surface_model="straight")
    for lam0, dlam, l_mm, xs in (
        (0.53, 0.002, 10.0, (0.0, 200.0, 700.0)),
        (0.53, 0.010, 10.0, (-180.0, -60.0, 0.0, 60.0, 180.0)),
        (0.53, 0.100, 2.0, (-90.0, -40.0, 0.0, 40.0, 90.0)),
        (0.53, 0.100, 10.0, (-400.0, -200.0, -100.0, 0.0, 100.0, 200.0, 400.0)),
        (0.53, 0.030, 50.0, (-500.0, -300.0, -100.0, 0.0, 100.0, 300.0, 500.0)),
        (0.80, 0.030, 10.0, (-30.0, 0.0, 30.0)),
    ):
        h = 1e-3
        sig0 = 1.0 / lam0
        ng = float((sig0 + h) * R.n_bk7(1.0 / (sig0 + h)) - (sig0 - h) * R.n_bk7(1.0 / (sig0 - h))) / (2.0 * h)
        balance = (ng - 1.0) * l_mm * 1e3

        def opl(s, l_mm=l_mm, balance=balance):
            return (R.n_bk7(1.0 / s) - 1.0) * l_mm * 1e3 - balance

        rows = []
        for x in xs:
            scene = bs.s_d(l_mm, 0.0, x + balance - (bs.NG_BK7_530 - 1.0) * l_mm * 1e3)
            scene = replace(scene, source=replace(scene.source, wl_um=lam0, fwhm_um=dlam))
            result = run_scene(scene, config)
            ia, ib = result.arm_intensity
            v = mt.v_mutual(result.mutual[(0, 1)], ia, ib)
            ref = float(np.abs(R.gamma_dense(np.array([-float(x)]), lam0, dlam, opl_um=opl, n=2**16))[0])
            rows.append(
                f"{x:g}: N {result.n_sigma} V {v:.4f} ref {ref:.4f} use {abs(v - ref) / (0.02 * max(ref, 0.2)):.3f}"
            )
        print(f"  {lam0 * 1e3:.0f}/{dlam * 1e3:.0f} nm L {l_mm}: " + "; ".join(rows))


def fit() -> None:
    from proto.fringe_job import JobConfig, plan_job
    from proto.sampling import Band

    from tests.data import bench_scenes as bs

    R = W.R
    print("chief OPL fit and group delay against own Sellmeier (phase error at sigma, rad)")
    for l_mm in (1.0, 2.0, 5.0, 10.0):
        plan = plan_job(bs.s_d(l_mm), JobConfig(field_n=64, det_n=64, surface_model="straight"))
        band = Band(0.53, 0.03)
        sig = np.linspace(band.sigma_lo, band.sigma_hi, 201)
        a, b = plan.arms
        diff = a.opl_fit(sig) - b.opl_fit(sig)
        own = -((R.n_bk7(1.0 / sig) - 1.0) * l_mm * 1e3) + 2.0 * 0.5 * (bs.NG_BK7_530 - 1.0) * l_mm * 1e3
        err = diff - own
        err = err - err.mean()
        group = a.opl_fit.group(sig) - b.opl_fit.group(sig)
        own_group = -R.glass_group(sig, l_mm * 1e3) + (bs.NG_BK7_530 - 1.0) * l_mm * 1e3
        print(
            f"  L {l_mm}: K {a.opl_fit.k}, {b.opl_fit.k}; OPD offset {np.mean(diff - own):.6f} um;"
            f" OPL_ab error over band {2.0 * np.pi * float(np.abs(err * sig).max()):.2e} rad;"
            f" group error {float(np.abs(group - own_group - np.mean(group - own_group)).max()):.2e} um"
            f" (mean {float(np.mean(group - own_group)):.5f}); frame {plan.frames[(0, 1)]}"
        )


def main() -> None:
    global W
    W = load_wave()
    which = sys.argv[1:] or ["st"]
    with common.cpu_slots(1):
        if "st" in which:
            s_t_frames()
        if "bands" in which:
            bands()
        if "plants" in which:
            st_plants()
        if "floor" in which:
            floor()
        if "sd" in which:
            s_d_frames()
        if "fit" in which:
            fit()


if __name__ == "__main__":
    main()
