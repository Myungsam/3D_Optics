"""Verifier p0-v-time: L3 and the node rule alone, and what "the rule picks direct" leaves of a test (plan 281-285).

Sections (`proto.compose`, `proto.accel`, `proto.fringe_job` are what is tested, the direct sums here are numpy):
  lut     CarrierFreeLUT, summed over nodes, against a direct sum with own Sellmeier: small, mid and large bands and
          glass, 16 and 64 samples per coherence length, on the job's own window. Planted: a table at 4 per coherence
          length, and one with OPL_ab left out.
  hats    envelope_nodes + hat_weights: the weights sum back, the L1 node sum equals the direct sum when the amps do not
          depend on sigma. Planted: a weight row dropped.
  direct  S-L-B on a small grid: L1 + L3 with l3_rule against L0, bit for bit; the excursion the rule read, N_sigma, its
          decision, and what L1 + L3 with the rule off actually misses.
  rule    lut_decision on synthetic Delta maps: the switch points at small, mid and large excursion, against N_sigma/2.

Re-run: uv run python scripts/bench_p0/verify/p0-v-time_levels.py lut hats direct rule
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import numpy as np  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tol(v):
    return 0.02 * np.maximum(v, 0.2)


def lut() -> None:
    from proto import accel
    from proto import compose as cmp
    from proto.sampling import Band, frame_d_max, spectrum_nodes

    r = _load("p0-v-time_refs")
    print("LUT against the direct sum over the job's window; usage = ||G_lut| - |G|| / tol, complex err relative to 1")
    for fwhm_nm, l_mm in ((2, 0.0), (2, 10.0), (30, 0.0), (30, 2.0), (30, 10.0), (30, 50.0), (100, 0.0), (100, 10.0)):
        band = Band(0.53, fwhm_nm * 1e-3)
        sig_grid = np.linspace(band.sigma_lo, band.sigma_hi, 33)
        group = -r.glass_group(sig_grid, l_mm * 1e3) if l_mm else np.zeros(33)
        centre = -float(r.glass_group(np.array([band.sigma0]), l_mm * 1e3)[0]) if l_mm else 0.0
        # The pixels straddle the whole window; the frame's M1 balances the group delay at sigma0.
        frame = frame_d_max(band, group - centre, 0.0, 0.0, sigma=sig_grid)
        low, high = -frame.d_g_um - frame.window_um, -frame.d_g_um + frame.window_um
        full = frame_d_max(band, group - centre, low, high, sigma=sig_grid)
        nodes = spectrum_nodes(band, d_max_um=full.d_max_um)
        opl = -((r.n_bk7(1.0 / nodes.sigma) - 1.0) * l_mm * 1e3) - centre if l_mm else np.zeros(nodes.n)
        rng = np.random.default_rng(1)
        d = rng.uniform(low, high, 20000)
        direct = np.exp(-2j * np.pi * np.outer(d, nodes.sigma)) @ (
            nodes.weight * np.exp(-2j * np.pi * nodes.sigma * opl)
        )
        row = []
        for per in (4, 16, 64):
            for n_env in (1, 3):
                node_sigma = accel.envelope_nodes(band, n_env)
                hats = cmp.hat_weights(nodes.sigma, nodes.weight, node_sigma)
                tables = accel.pair_luts(
                    nodes.sigma, hats, band.sigma0, band.delta_fwhm_um, low, high, opl, 1.0, per_fwhm=per
                )
                total = sum(t(d) for t in tables)
                err = np.abs(total - direct)
                use = np.abs(np.abs(total) - np.abs(direct)) / _tol(np.abs(direct))
                row.append(f"per {per:2d} env {n_env}: use {use.max():.3f} err {err.max():.1e}")
        # Planted: OPL_ab left out of the table.
        wrong = accel.pair_luts(
            nodes.sigma, nodes.weight[None, :], band.sigma0, band.delta_fwhm_um, low, high, 0.0, 1.0
        )[0](d)
        planted = float((np.abs(np.abs(wrong) - np.abs(direct)) / _tol(np.abs(direct))).max())
        print(
            f"  {fwhm_nm:3d} nm L {l_mm:4.1f}: N {nodes.n:4d} window {frame.window_um:7.2f} max|G|"
            f" {np.abs(direct).max():.3f} | " + "; ".join(row) + f" | planted no OPL {planted:.1f}"
        )


def hats() -> None:
    from proto import accel
    from proto import compose as cmp
    from proto.sampling import Band, spectrum_nodes

    print("hat weights: row sum against the weights; a dropped row must break the sum")
    for fwhm_nm, n_sigma in ((2, 12), (30, 22), (30, 114), (100, 416)):
        band = Band(0.53, fwhm_nm * 1e-3)
        nodes = spectrum_nodes(band, n=n_sigma)
        out = []
        for n_env in (1, 2, 3, 5, 9):
            node_sigma = accel.envelope_nodes(band, n_env)
            hat = cmp.hat_weights(nodes.sigma, nodes.weight, node_sigma)
            gap = float(np.abs(hat.sum(axis=0) - nodes.weight).max())
            dropped = float(np.abs(hat[:-1].sum(axis=0) - nodes.weight).max()) if n_env > 1 else float("nan")
            neg = float(hat.min())
            out.append(f"env {n_env}: gap {gap:.1e} dropped {dropped:.1e} min {neg:.1e}")
        print(f"  {fwhm_nm:3d} nm N {n_sigma}: " + "; ".join(out))


def direct() -> None:
    from proto.fringe_job import JobConfig, plan_job, run_scene

    from tests.data import bench_scenes as bs

    brute = frozenset({"L2", "L4"})
    point = frozenset({"L1", "L2", "L3", "L4"})
    scene = bs.s_l_b()
    grids = {"field_n": 128, "det_n": 128, "surface_model": "straight"}
    plan = plan_job(scene, JobConfig(levels=point, n_env=1, l3_rule=True, **grids))
    print(
        f"S-L-B small grid: N_sigma {plan.spectrum.n}, rule {plan.n_sigma_rule}, l3_off {plan.l3_off}, lut_rule"
        f" {plan.lut_rule},"
        f" nodes {plan.node_sigma.size}, frame {plan.frames[(0, 1)]}"
    )
    ruled = run_scene(scene, JobConfig(levels=point, n_env=1, l3_rule=True, **grids))
    plain = run_scene(scene, JobConfig(levels=brute, **grids))
    same = (
        np.array_equal(ruled.arm_intensity[0], plain.arm_intensity[0])
        and np.array_equal(ruled.arm_intensity[1], plain.arm_intensity[1])
        and np.array_equal(ruled.mutual[(0, 1)], plain.mutual[(0, 1)])
    )
    print(f"  L1 + L3 with the rule vs L0: bit identical {same}")
    off = run_scene(scene, JobConfig(levels=point, n_env=1, **grids))
    lit = plain.intensity >= 1e-3 * float(plain.intensity.max())
    rel = float(np.linalg.norm((off.intensity - plain.intensity)[lit]) / np.linalg.norm(plain.intensity[lit]))
    total = plain.arm_intensity[0] + plain.arm_intensity[1]
    v_off = 2.0 * np.abs(off.mutual[(0, 1)]) / np.where(total > 0.0, total, np.inf)
    v_on = 2.0 * np.abs(plain.mutual[(0, 1)]) / np.where(total > 0.0, total, np.inf)
    use = np.abs(v_off - v_on) / _tol(v_on)
    print(
        f"  L1 + L3 at one node, rule off vs L0: I rel L2 {rel:.2e}, V usage at I>=10%"
        f" {use[plain.intensity >= 0.1 * plain.intensity.max()].max():.3f}"
    )
    # The envelope criterion of the driver reads only V_mutual from these two configs.
    sweep = [0.0, 2.0, 5.0]
    vals = []
    for x in sweep:
        s = bs.s_l_b(2.933 + x * 5e-4)
        a = run_scene(s, JobConfig(levels=point, n_env=1, l3_rule=True, **grids))
        b = run_scene(s, JobConfig(levels=brute, **grids))
        vals.append(
            (
                x,
                a.lut_rule["decision"] if a.lut_rule else None,
                bool(np.array_equal(a.mutual[(0, 1)], b.mutual[(0, 1)])),
            )
        )
    print(f"  envelope scan points (offset, decision, bit identical to brute): {vals}")
    chromatic(scene, grids)
    _ = replace


def chromatic(scene, grids) -> None:
    """What the node test reads against what L1 at one node really misses: E(sigma, P) = [arg u_ab(sigma) - arg
    u_ab(sigma0)] - 2 pi sigma [Delta(P; sigma) - Delta(P; sigma0)], on lit pixels. The rule bounds the second term."""
    from proto import compose as cmp
    from proto import fringe_job as fj
    from proto.fringe_job import JobConfig, plan_job

    plan = plan_job(scene, JobConfig(levels=frozenset({"L1", "L2", "L3", "L4"}), n_env=1, **grids))
    band = plan.band

    def arms_at(sigma: float):
        built = [fj._build_arm(a, plan.grid, plan.led, plan.na, 1.0 / sigma) for a in plan.arms]
        reps = []
        for b in built:
            f = b.field
            q = None if f.ref_Q is None else 1.0 / np.real(1.0 / complex(f.ref_Q[0, 0]))
            reps.append(f"{f.representation} R {q if q is not None else f.ref_R}")
        print(f"    at lam {1e3 / sigma:.1f} nm: arm reps {reps}")
        return [
            cmp.evaluate_arm(cmp.Arm(b.field, b.opl_mm, a.coeff), plan.det, order=3)
            for a, b in zip(plan.arms, built, strict=True)
        ]

    centre = arms_at(band.sigma0)
    ia, ib = centre[0].intensity(), centre[1].intensity()
    lit = (ia >= 1e-3 * ia.max()) & (ib >= 1e-3 * ib.max())
    bright = (ia >= 0.1 * ia.max()) & (ib >= 0.1 * ib.max())
    base = centre[0].amp.astype(np.complex128) * np.conj(centre[1].amp.astype(np.complex128))
    d0 = 1e3 * cmp.opd_map(centre[0], centre[1])
    weight = np.sqrt(ia * ib)
    print(
        "  chromatic phase at one node, rad, (r = reference term read by the rule, u = residual field term, e = what"
        " L1 misses)"
    )
    for name, sigma in (
        ("sigma_lo", band.sigma_lo),
        ("-2s", band.sigma0 - 2.0 * band.s_sigma),
        ("+2s", band.sigma0 + 2.0 * band.s_sigma),
        ("sigma_hi", band.sigma_hi),
    ):
        x = arms_at(sigma)
        rel = x[0].amp.astype(np.complex128) * np.conj(x[1].amp.astype(np.complex128)) * np.conj(base)
        piston_u = float(np.angle(np.sum(rel[lit] * weight[lit] / np.maximum(np.abs(rel[lit]), 1e-300))))
        u = np.angle(rel * np.exp(-1j * piston_u))
        r = 2.0 * np.pi * sigma * (1e3 * cmp.opd_map(x[0], x[1]) - d0)
        piston_r = float(np.sum(r[lit] * weight[lit]) / np.sum(weight[lit]))
        e_field = rel * np.exp(-1j * (r - piston_r))
        piston_e = float(np.angle(np.sum(e_field[lit] * weight[lit] / np.maximum(np.abs(e_field[lit]), 1e-300))))
        e = np.angle(e_field * np.exp(-1j * piston_e))
        print(
            f"    {name:8s}: piston u {piston_u:+.3f} r {piston_r:+.3f}; max|r - piston|"
            f" {np.abs(r - piston_r)[lit].max():.3f} (bright {np.abs(r - piston_r)[bright].max():.3f});"
            f" max|u| {np.abs(u)[lit].max():.3f} (bright {np.abs(u)[bright].max():.3f}); max|e|"
            f" {np.abs(e)[lit].max():.3f} (bright {np.abs(e)[bright].max():.3f})"
        )
    # The true group OPD per pixel, from the whole phase at sigma0 +- 0.5 s: against what the rule's D_max holds.
    h = 0.5 * band.s_sigma
    lo, hi = arms_at(band.sigma0 - h), arms_at(band.sigma0 + h)

    def phase(x, sigma):
        fit_ab = float(plan.arms[0].opl_fit(sigma) - plan.arms[1].opl_fit(sigma))
        return (
            x[0].amp.astype(np.complex128)
            * np.conj(x[1].amp.astype(np.complex128))
            * np.exp(-2j * np.pi * sigma * (1e3 * cmp.opd_map(x[0], x[1]) + fit_ab))
        )

    pl, ph = phase(lo, band.sigma0 - h), phase(hi, band.sigma0 + h)
    group = -np.angle(ph * np.conj(pl)) / (2.0 * np.pi * 2.0 * h)
    frame = plan.frames[(0, 1)]
    delta = d0 + float(plan.arms[0].opl_fit.group(band.sigma0) - plan.arms[1].opl_fit.group(band.sigma0))
    print(
        f"  true group OPD at sigma0 (rel unwrapped by +-1/(4h) = +-{1.0 / (4.0 * h):.1f} um): lit"
        f" {group[lit].min():.3f} .. {group[lit].max():.3f},"
        f" bright {group[bright].min():.3f} .. {group[bright].max():.3f}; the rule's Delta + G at sigma0: lit"
        f" {delta[lit].min():.3f} .. {delta[lit].max():.3f};"
        f" rule D_max {frame.d_max_um:.3f} raw {frame.raw_um:.3f}"
    )


def nodes() -> None:
    """S-L-B: L1 + L3 at every node count with the rule off, against L0 on the same grid. Does the error fall with the
    nodes, as the rule's excursion says? The protocol's ladder stops at the first failure from 9 downward."""
    from proto.fringe_job import JobConfig, run_scene

    from tests.data import bench_scenes as bs

    brute = frozenset({"L2", "L4"})
    point = frozenset({"L1", "L2", "L3", "L4"})
    for det_n, field_n in ((128, 128), (256, 256)):
        scene = bs.s_l_b()
        grids = {"field_n": field_n, "det_n": det_n, "surface_model": "straight"}
        plain = run_scene(scene, JobConfig(levels=brute, **grids))
        i0, m0 = plain.intensity, plain.mutual[(0, 1)]
        t0 = plain.arm_intensity[0] + plain.arm_intensity[1]
        v0 = 2.0 * np.abs(m0) / np.where(t0 > 0.0, t0, np.inf)
        area0 = 2.0 * abs(m0.sum()) / t0.sum()
        print(
            f"field {field_n} det {det_n}: L0 N {plain.n_sigma} wall {plain.seconds['total']:.1f} s, V_mutual"
            f" {area0:.4f}"
        )
        for n_env in (1, 2, 3, 5, 9, 17, 33):
            run = run_scene(scene, JobConfig(levels=point, n_env=n_env, **grids))
            t = run.arm_intensity[0] + run.arm_intensity[1]
            m = run.mutual[(0, 1)]
            v = 2.0 * np.abs(m) / np.where(t > 0.0, t, np.inf)
            use = np.abs(v - v0) / _tol(v0)
            lit = i0 >= 0.1 * i0.max()
            dim = i0 >= 1e-3 * i0.max()
            print(
                f"  N_env {n_env:2d} (rule off): V {use[lit].max():.3f} (1e-3 {use[dim].max():.3f}) I rel L2"
                f" {np.linalg.norm(run.intensity - i0) / np.linalg.norm(i0):.2e} V_mutual"
                f" {2.0 * abs(m.sum()) / t.sum():.4f} wall {run.seconds['total']:.1f} s"
            )


def blind() -> None:
    """Does the node test see what L1 misses? S-L-B, narrower bands: the rule's excursion and decision, and L1 +
    L3 at the nodes the rule then keeps against L0. A rule that answers ok has to mean a small error."""
    from proto.fringe_job import JobConfig, plan_job, run_scene

    from tests.data import bench_scenes as bs

    brute = frozenset({"L2", "L4"})
    point = frozenset({"L1", "L2", "L3", "L4"})
    grids = {"field_n": 128, "det_n": 128, "surface_model": "straight"}
    for fwhm in (0.030, 0.025, 0.020, 0.015, 0.010, 0.005, 0.002):
        scene = bs.s_l_b()
        scene = replace(scene, source=replace(scene.source, fwhm_um=fwhm))
        plan = plan_job(scene, JobConfig(levels=point, n_env=1, l3_rule=True, **grids))
        plain = run_scene(scene, JobConfig(levels=brute, **grids))
        i0, m0 = plain.intensity, plain.mutual[(0, 1)]
        t0 = plain.arm_intensity[0] + plain.arm_intensity[1]
        v0 = 2.0 * np.abs(m0) / np.where(t0 > 0.0, t0, np.inf)
        run = run_scene(scene, JobConfig(levels=point, n_env=1, **grids))
        t = run.arm_intensity[0] + run.arm_intensity[1]
        m = run.mutual[(0, 1)]
        v = 2.0 * np.abs(m) / np.where(t > 0.0, t, np.inf)
        use = np.abs(v - v0) / _tol(v0)
        lit, dim = i0 >= 0.1 * i0.max(), i0 >= 1e-3 * i0.max()
        rule_text = {k: (round(x, 3) if isinstance(x, float) else x) for k, x in plan.lut_rule.items()}
        print(
            f"  FWHM {fwhm * 1e3:4.0f} nm: N {plan.spectrum.n} rule {rule_text};"
            f" L1 + L3 at one node vs L0: V {use[lit].max():.3f} (1e-3 {use[dim].max():.3f}, worst abs"
            f" {np.abs(v - v0)[dim].max():.4f})"
            f" I rel L2 {np.linalg.norm(run.intensity - i0) / np.linalg.norm(i0):.2e}"
            f" V_mutual {2.0 * abs(m.sum()) / t.sum():.4f} vs {2.0 * abs(m0.sum()) / t0.sum():.4f}"
        )
        chromatic(scene, grids)


def chromatic_scenes() -> None:
    """The same split on the scenes where the rule leaves L3 on: a flat plate and the mirrors with the lens's r^4"
    " term."""
    from tests.data import bench_scenes as bs

    grids = {"field_n": 128, "det_n": 256, "surface_model": "straight"}
    for name, scene in (
        ("S-T alpha 2 offset 6", bs.s_t(2.0, 6.0)),
        ("S-D L 10 alpha 0", bs.s_d(10.0)),
        ("S-D L 10 alpha 2", bs.s_d(10.0, 2.0)),
    ):
        print(name)
        chromatic(scene, grids)


def rule() -> None:
    from proto import accel
    from proto.sampling import Band

    band = Band(0.53, 0.03)
    print("lut_decision: Delta(hi) - Delta(lo) over the band in um on lit pixels; n_env asked = 1")
    lit = np.ones((2, 2), bool)
    low = np.zeros((2, 2))
    rad_per_um = 2.0 * np.pi * band.sigma_hi
    for n_sigma in (12, 22, 32, 114, 416):
        rows = []
        for excursion_rad in (1e-3, 0.02, 0.05, 0.051, 0.1, 0.3, 1.0, 1.8, 5.0):
            # excursion(1) = 2 pi sigma_hi * |Delta_hi - Delta_lo| * reach / span; reach / span = 1/2 at one node.
            high = np.full((2, 2), 2.0 * excursion_rad / rad_per_um)
            out = accel.lut_decision(band, low, high, lit, 1, n_sigma)
            rows.append(f"{excursion_rad:g}: {out['decision']}@{out['n_env']}")
        print(f"  N_sigma {n_sigma:3d}: " + ", ".join(rows))


def main() -> None:
    which = sys.argv[1:] or ["lut", "hats", "direct", "rule"]
    with common.cpu_slots(1):
        if "lut" in which:
            lut()
        if "hats" in which:
            hats()
        if "rule" in which:
            rule()
        if "direct" in which:
            direct()
        if "chromatic" in which:
            chromatic_scenes()
        if "nodes" in which:
            nodes()
        if "blind" in which:
            blind()


if __name__ == "__main__":
    main()
