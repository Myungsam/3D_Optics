"""p0-v-finals: the emitter rule alone, per pixel on the whole detector, off the lane's frames (plan §3.3, §6.4).

No job and no proto import: the rule's M (from the plan's text) as a midpoint sum of the reference's own fields, against
the Gauss-Legendre dense sum of the same fields. So this reads the rule's error and nothing else, on every pixel of the
detector, where ``e2_samples.score`` reads a 64-square subset, at any shear, and at any phase of the arm (the
intensity's worst phase over a fraction of a wavelength, which a frame at a whole number of wavelengths cannot show).

Run: ``uv run python scripts/bench_p0/verify/p0-v-finals_rule_scan.py [--far] [--near] [--quick] [--fine] [--floors]
[--sizes] [--yaxis] [--ladder] [--dark]``
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here.parent))
import common  # noqa: E402

_spec = importlib.util.spec_from_file_location("finals_ref", _here / "p0-v-finals_ref.py")
ref = importlib.util.module_from_spec(_spec)
sys.modules["finals_ref"] = ref
_spec.loader.exec_module(ref)

U_NEAR = (
    0.02,
    0.05,
    0.1,
    0.2,
    0.21,
    0.25,
    0.3,
    0.4,
    0.5,
    0.6,
    0.69,
    0.75,
    1.0,
    1.25,
    1.5,
    2.0,
    2.5,
    3.0,
    3.5,
    4.5,
    5.5,
)
U_FAR = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.5, 5.5, 7.5, 10.5, 15.5, 20.5, 30.5, 41.5, 60.5, 79.5)
GATES = (0.1, 0.05, 0.03, 0.01, 1e-3)


def rule_m(u: float, s_over_w: float, a: float, slope: float, w: float = 2.0) -> int:
    """Plan lines 250-258, one axis. ``slope`` is max|∂ξ_det/∂x_e|, w_local = w on this collimated beam."""
    quad = 3 if (u <= 0.05 and s_over_w <= 0.2) else 5 if (u <= 0.2 and s_over_w <= 0.5) else 15
    m = max(quad, math.ceil(2.0 * a * slope / w))
    if u > 0.2:
        m = max(m, math.ceil(18.0 * math.sqrt(u)), math.ceil(2.0 * u) + 1)
    if s_over_w > 0.5:
        m = max(m, math.ceil(3.0 * s_over_w))
    return m


def rule_for(fr: ref.Frame, lam_min: float = ref.LAM0_UM, w: float = 2.0) -> tuple[int, int, float, float]:
    """(M_x, M_y, u_x, u_y). The slope of the OPD at the emitter's edge, F30's definition."""
    a = fr.a_x
    f = ref.F_MM
    alpha = 0.5 * a / f
    slope_x = abs(fr.d) / f + abs(fr.delta) * alpha / f
    slope_y = abs(fr.delta) * alpha / f
    lam = lam_min * 1e-3
    u_x, u_y = a * slope_x / lam, a * slope_y / lam
    long_arm = max(fr.s_a, fr.s_b)
    j = abs(1.0 - long_arm / f)
    sw = a * j / w
    return rule_m(u_x, sw, a, j, w), rule_m(u_y, sw, a, j, w), u_x, u_y


def scan_row(
    beam: ref.Beam, a: float, u: float, half: float, n: int, m_override: tuple[int, int] | None = None
) -> dict:
    d = u * ref.LAM0_UM * 1e-3 * ref.F_MM / a
    fr = ref.Frame(a, a, d)
    mx, my, ux, uy = rule_for(fr)
    if m_override is not None:
        mx, my = m_override
    c, _, _ = ref.field_grid(n, half)
    eta, zeta = np.meshgrid(c, c, indexing="ij")
    w = 2.0
    s = a * abs(1.0 - fr.s_a / ref.F_MM)
    keep = np.hypot(np.abs(eta - d / 2.0) - d / 2.0, np.abs(zeta)) <= 0.5 * s + 2.2 * w  # about 1e-4 of the peak and up
    eta, zeta = eta[keep], zeta[keep]
    jd, iad, ibd = ref.cross_terms(fr, eta, zeta, beam)
    nodes = (ref.midpoint_nodes(a, mx), ref.midpoint_nodes(a, my))
    jm, iam, ibm = ref.cross_terms(fr, eta, zeta, beam, nodes=nodes)
    i0 = iad + ibd
    v_d = 2.0 * np.abs(jd) / i0
    v_m = 2.0 * np.abs(jm) / (iam + ibm)
    usage = np.abs(v_m - v_d) / (0.02 * np.maximum(v_d, 0.2))
    row = {"a": a, "u": u, "d_um": d * 1e3, "m": [mx, my], "u_x": ux, "u_y": uy, "npix": int(eta.size)}
    # the gate reads the intensity with its interference term, at the arm phase the frame happens to have: worst of four
    for frac in GATES:
        worst = 0.0
        err = 0.0
        for theta in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
            total = i0 + 2.0 * (jd * complex(math.cos(theta), math.sin(theta))).real
            gate = total >= frac * total.max()
            if gate.any():
                worst = max(worst, float(usage[gate].max()))
                err = max(err, float(np.abs(v_m - v_d)[gate].max()))
        row[f"usage_{frac:g}"] = worst
        row[f"err_{frac:g}"] = err
    # intensity against the dense sum at arm phase theta, no free scale
    ii = {}
    for theta in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
        e = complex(math.cos(theta), math.sin(theta))
        dense = i0 + 2.0 * (jd * e).real
        mid = iam + ibm + 2.0 * (jm * e).real
        ii[float(theta)] = float(np.linalg.norm(mid - dense) / np.linalg.norm(dense))
    # and at the frame's darkest arm phase exactly, which 16 steps of phase can miss when V is near 1
    dark = math.pi - float(np.angle(np.sum(jd)))
    e = complex(math.cos(dark), math.sin(dark))
    dense_dark = i0 + 2.0 * (jd * e).real
    ii[dark] = float(np.linalg.norm(iam + ibm + 2.0 * (jm * e).real - dense_dark) / np.linalg.norm(dense_dark))
    row["i_rel_l2_phase0"] = ii[0.0]
    row["i_rel_l2_worst"] = max(ii.values())
    row["i_rel_l2_dark"] = ii[dark]
    row["i_worst_theta_over_pi"] = max(ii, key=ii.get) / math.pi
    area_dense = ref.v_area(jd, iad, ibd, d)
    area_mid = ref.v_area(jm, iam, ibm, d)
    row["v_area_dense"] = area_dense
    row["v_area_mid"] = area_mid
    row["area_usage"] = abs(area_mid - area_dense) / (0.02 * max(area_dense, 0.2))
    return row


def y_axis(beam: ref.Beam) -> None:
    """The second axis alone, far frames: dense along the shear, M_y of the rule across it. The lane's 2-axis row ran
    once, at a = 0.2 (S/w = 0.2)."""
    print("a u M_y V_usage@10% I_rel(no scale) I_rel_worst_phase", flush=True)
    for a, half in ((1.0, 9.5),):
        for u in (2.5, 5.5, 30.5, 41.5):
            d = u * ref.LAM0_UM * 1e-3 * ref.F_MM / a
            fr = ref.Frame(a, a, d)
            mx, my, _, _ = rule_for(fr)
            c, _, _ = ref.field_grid(256, half)
            eta, zeta = np.meshgrid(c, c, indexing="ij")
            s = a * abs(1.0 - fr.s_a / ref.F_MM)
            keep = np.hypot(np.abs(eta - d / 2.0) - d / 2.0, np.abs(zeta)) <= 0.5 * s + 2.2 * 2.0
            eta, zeta = eta[keep], zeta[keep]
            dense = ref.emitter_nodes_for(fr)
            jd, iad, ibd = ref.cross_terms(fr, eta, zeta, beam, nodes=dense)
            nodes = (dense[0], ref.midpoint_nodes(a, my))
            jm, iam, ibm = ref.cross_terms(fr, eta, zeta, beam, nodes=nodes)
            i0, t_m = iad + ibd, iam + ibm
            v_d, v_m = 2.0 * np.abs(jd) / i0, 2.0 * np.abs(jm) / t_m
            gate = i0 + 2.0 * jd.real >= 0.1 * (i0 + 2.0 * jd.real).max()
            usage = float((np.abs(v_m - v_d) / (0.02 * np.maximum(v_d, 0.2)))[gate].max())
            worst = 0.0
            for theta in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
                e = complex(math.cos(theta), math.sin(theta))
                dd, mm = i0 + 2.0 * (jd * e).real, t_m + 2.0 * (jm * e).real
                worst = max(worst, float(np.linalg.norm(mm - dd) / np.linalg.norm(dd)))
            rel0 = float(np.linalg.norm(t_m + 2.0 * jm.real - i0 - 2.0 * jd.real) / np.linalg.norm(i0 + 2.0 * jd.real))
            print(f"{a:.1f} {u:6.2f} {my:3d} {usage:.4f} {rel0:.2e} {worst:.2e}", flush=True)


def dark_width(beam: ref.Beam) -> None:
    """How much of the OPD circle fails ``|I|`` rel L2 ≤ 5e-3 under the floors. Near V = 1 the midpoint sum's second
    moment of the emitter's phase is short by 1/M²: ``V_M − V = (1 − V)/M²``, so at arm phase θ the relative error is
    ``(1 − V)|cos θ| / (M²(1 + V cos θ))``, 1/M² in the dark. ``closed`` is that formula at the frame's area V."""
    print("a u M V fraction_of_phases_over_5e-3 worst closed_worst_1/M^2", flush=True)
    for a, us in ((0.2, (0.02, 0.05, 0.1, 0.19, 0.25, 0.5)), (0.3, (0.1, 0.19)), (0.15, (0.03, 0.05))):
        for u in us:
            d = u * ref.LAM0_UM * 1e-3 * ref.F_MM / a
            fr = ref.Frame(a, a, d)
            mx, my, _, _ = rule_for(fr)
            c, _, _ = ref.field_grid(256, 8.0)
            eta, zeta = np.meshgrid(c, c, indexing="ij")
            s_w = a * abs(1.0 - fr.s_a / ref.F_MM)
            keep = np.hypot(np.abs(eta - d / 2.0) - d / 2.0, np.abs(zeta)) <= 0.5 * s_w + 2.4 * 2.0
            eta, zeta = eta[keep], zeta[keep]
            jd, iad, ibd = ref.cross_terms(fr, eta, zeta, beam)
            jm, iam, ibm = ref.cross_terms(
                fr, eta, zeta, beam, nodes=(ref.midpoint_nodes(a, mx), ref.midpoint_nodes(a, my))
            )
            base = math.pi - float(np.angle(np.sum(jd)))
            values = []
            for shift in np.linspace(-math.pi, math.pi, 720, endpoint=False):
                e = complex(math.cos(base + shift), math.sin(base + shift))
                dense = iad + ibd + 2.0 * (jd * e).real
                mid = iam + ibm + 2.0 * (jm * e).real
                values.append(float(np.linalg.norm(mid - dense) / np.linalg.norm(dense)))
            values = np.array(values)
            print(
                f"{a:.2f} {u:5.2f} {mx}x{my} {ref.v_area(jd, iad, ibd, d):.4f} {np.mean(values > 5e-3):.3f} "
                f"{values.max():.2e} {1.0 / mx**2:.2e}",
                flush=True,
            )


def _mid_maps(beam: ref.Beam, fr: ref.Frame, eta: np.ndarray, zeta: np.ndarray, a: float, m: tuple[int, int]) -> tuple:
    nodes = (ref.midpoint_nodes(a, m[0]), ref.midpoint_nodes(a, m[1]))
    j, ia, ib = ref.cross_terms(fr, eta, zeta, beam, nodes=nodes)
    return ia + ib + 2.0 * j.real, 2.0 * np.abs(j) / (ia + ib)


def ladder(beam: ref.Beam) -> None:
    """The protocol's m_scale rows and the 2-axis row of ``E2.S-S``, rebuilt from the reference's fields: midpoint
    against midpoint on the 256² pixels, no job. What the table reads as a change from its base, and what that base
    itself misses against the dense sum."""
    print("frame M vs base: dI dV_usage | base vs dense: dI dV_usage | lane's numbers", flush=True)
    rows = [
        (0.2, 0.5, 8.0, (15, 5), (31, 5), "5.479e-04 0.0682"),
        (0.2, 0.5, 8.0, (11, 4), (31, 5), "1.243e-03 0.1450"),
        (0.2, 1.5, 8.0, (23, 5), (31, 5), "8.335e-04 0.1578"),
        (0.2, 1.5, 8.0, (17, 4), (31, 5), "2.311e-03 0.4511"),
        (0.2, 1.5, 8.0, (31, 5), (31, 31), "2.224e-04 3.49e-05"),
        (1.0, 2.5, 9.5, (29, 15), (31, 15), "1.638e-04 0.0773"),
        (1.0, 2.5, 9.5, (22, 11), (31, 15), "1.410e-03 0.5357"),
        (1.0, 5.5, 9.5, (32, 11), (43, 15), "1.045e-03 0.6138"),
        (1.0, 41.5, 9.5, (88, 11), (117, 15), "8.254e-04 0.2870"),
    ]
    for a, u, half, m, base_m, lane in rows:
        d = u * ref.LAM0_UM * 1e-3 * ref.F_MM / a
        fr = ref.Frame(a, a, d)
        c, _, _ = ref.field_grid(256, half)
        eta, zeta = np.meshgrid(c, c, indexing="ij")
        s_w = a * abs(1.0 - fr.s_a / ref.F_MM)
        keep = np.hypot(np.abs(eta - d / 2.0) - d / 2.0, np.abs(zeta)) <= 0.5 * s_w + 2.6 * 2.0
        eta, zeta = eta[keep], zeta[keep]

        i_m, v_m = _mid_maps(beam, fr, eta, zeta, a, m)
        i_b, v_b = _mid_maps(beam, fr, eta, zeta, a, base_m)
        jd, iad, ibd = ref.cross_terms(fr, eta, zeta, beam)
        i_d, v_d = iad + ibd + 2.0 * jd.real, 2.0 * np.abs(jd) / (iad + ibd)

        def change(i_a, v_a, i_r, v_r) -> str:
            gate = i_r >= 0.1 * i_r.max()
            use = float((np.abs(v_a - v_r) / (0.02 * np.maximum(v_r, 0.2)))[gate].max())
            return f"{np.linalg.norm(i_a - i_r) / np.linalg.norm(i_r):.3e} {use:.4f}"

        print(
            f"a={a} u={u} M={m} vs {base_m}: {change(i_m, v_m, i_b, v_b)} | base vs dense: {change(i_b, v_b, i_d, v_d)}"
            f" | M vs dense: {change(i_m, v_m, i_d, v_d)} | lane {lane}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ladder", action="store_true", help="the table's M rows and base, no job")
    parser.add_argument("--dark", action="store_true", help="how much of the OPD circle the floors 3, 5 fail")
    parser.add_argument("--near", action="store_true")
    parser.add_argument("--far", action="store_true")
    parser.add_argument("--quick", action="store_true", help="a few frames, no slot")
    parser.add_argument("--fine", action="store_true", help="far u = 3 to 5 in steps of 0.1, where the 10 % gate peaks")
    parser.add_argument("--floors", action="store_true", help="the floors 3, 5, 15 at their edges, dark frame included")
    parser.add_argument(
        "--sizes", action="store_true", help="other emitter sizes between the listed two, and past them"
    )
    parser.add_argument("--yaxis", action="store_true", help="M_y alone on far frames")
    args = parser.parse_args()
    beam = ref.Beam()
    if args.yaxis:
        with common.cpu_slots(1):
            y_axis(beam)
        return
    if args.ladder:
        with common.cpu_slots(1):
            ladder(beam)
        return
    if args.dark:
        with common.cpu_slots(1):
            dark_width(beam)
        return
    frames = []
    if args.fine:
        frames = [(1.0, round(3.0 + 0.1 * k, 1), 9.5, 256) for k in range(21)]
    elif args.floors:
        frames = [(0.19, u, 8.0, 256) for u in (0.01, 0.03, 0.05)]
        frames += [(0.3, u, 8.0, 256) for u in (0.05, 0.1, 0.19)]
        frames += [(0.49, u, 8.0, 256) for u in (0.05, 0.1, 0.19)]
        frames += [(0.51, u, 8.0, 256) for u in (0.05, 0.1, 0.19)]
    elif args.sizes:
        for a in (0.5, 0.75, 1.25, 1.5):
            frames += [(a, u, 9.5 + a, 256) for u in (2.5, 3.5, 4.5, 5.5, 7.5, 10.5, 30.5)]
    else:
        if args.near or not args.far:
            frames += [(0.2, u, 8.0, 256) for u in U_NEAR]
        if args.far or not args.near:
            frames += [(1.0, u, 9.5, 256) for u in U_FAR]
    if args.quick:
        frames = [(0.2, 5.5, 8.0, 256), (1.0, 5.5, 9.5, 256)]
    header = "a u d_um M usage@10% @5% @3% @1% @0.1% area_use I(phase0) I(worst) theta/pi"
    print(header, flush=True)
    with common.cpu_slots(1):
        for a, u, half, n in frames:
            r = scan_row(beam, a, u, half, n)
            print(
                f"{r['a']:.2f} {r['u']:6.2f} {r['d_um']:8.2f} {r['m'][0]:3d}x{r['m'][1]:<2d} "
                f"{r['usage_0.1']:.3f} {r['usage_0.05']:.3f} {r['usage_0.03']:.3f} {r['usage_0.01']:.3f} "
                f"{r['usage_0.001']:.3f} {r['area_usage']:.3f} {r['i_rel_l2_phase0']:.2e} {r['i_rel_l2_worst']:.2e} "
                f"{r['i_worst_theta_over_pi']:.2f} dark {r['i_rel_l2_dark']:.2e}",
                flush=True,
            )
            print("#" + json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
