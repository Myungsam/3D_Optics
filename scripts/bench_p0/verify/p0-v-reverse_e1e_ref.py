"""E1e lens-arm references, rebuilt independently (verifier p0-v-reverse, plan lines 401, 757-758, 780).

S-L: S-MZ L = 250, LA1131 x 2 in the A arm after M_A (convex sides facing each other, flat side first), B arm air.
S-L-AL: L = 500, AL100200G x 2 (planes facing each other, the design direction), w0 = 5 mm.

The A arm is computed unfolded (a flat mirror and a beam-splitter pass are free space for an on-axis axisymmetric beam),
the B arm is the closed-form Gaussian over the same path. Three estimators of V and of the phase map, none through
``optray``:

  wave    own Snell for the lens passes, own exact Hankel ASM in the air gaps (``refkit``),
  ray     own Snell end to end, ray-tube amplitude: no diffraction anywhere,
  ideal   the same wave code with ideal lenses: thin parabolic (v1.1 PARAXIAL's phase) and perfect (exact sphere).

Lens position along the leg is not in the plan row; centred is the default and ``--a`` moves it.

Run: ``uv run python scripts/bench_p0/verify/p0-v-reverse_e1e_ref.py`` (about 30 s), ``--power`` adds the w0 ladder.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import numpy as np  # noqa: E402

K = importlib.import_module("p0-v-reverse_refkit")

WL_UM = 0.6328
WL_MM = WL_UM * 1e-3
K0 = 2.0 * math.pi / WL_MM
LAMBDA_31 = 2.0 * math.pi / 31.0  # plan line 401, rad
LIT_REL = 1e-3  # plan line 268

AL_C, AL_K, AL_A4, AL_A6, AL_CT = 9.625146704175739643e-03, -1.0, 4.7161598299657301e-08, 6.9611893658457779e-13, 19.0


def la_flat_first(n: float) -> tuple:
    return (K.Surf(0.0, 0.0, n), K.Surf(K.LA1131_CT, -K.LA1131_CURV, 1.0)), K.LA1131_CT


def la_curved_first(n: float) -> tuple:
    return (K.Surf(0.0, K.LA1131_CURV, n), K.Surf(K.LA1131_CT, 0.0, 1.0)), K.LA1131_CT


def al_curved_first(n: float) -> tuple:
    return (K.Surf(0.0, AL_C, n, AL_K, AL_A4, AL_A6), K.Surf(AL_CT, 0.0, 1.0)), AL_CT


def al_flat_first(n: float) -> tuple:
    return (K.Surf(0.0, 0.0, n), K.Surf(AL_CT, -AL_C, 1.0, AL_K, -AL_A4, -AL_A6)), AL_CT


def focus_from_exit(surfs: tuple, ct: float) -> float:
    """Paraxial distance from the lens's last plane (``z = ct``) to its focus, from a near-axis ray of own Snell."""
    r, a, _ = K.trace_meridional(np.array([1e-4]), np.array([0.0]), 0.0, 1.0, surfs, ct)
    return float(-r[0] / np.tan(np.arcsin(a[0])))


def _map_plane(h, r_in, amp, phase, a_in, surfs, ct) -> np.ndarray:
    r_out, _, opl = K.trace_meridional(r_in, a_in, 0.0, 1.0, surfs, ct)
    return K.map_field(r_in, amp, phase, r_out, opl, h.r, K0)


def wave_arm(w0, z_first, lens1, lens2, gap, z_after, r_max, n_h, ideal=None) -> tuple:
    """A-arm field at the detector on the Hankel nodes, unit power at the source. ``ideal``: None = real lenses,
    ``("thin"|"perfect", f)`` = ideal lenses at the two ends of the gap."""
    h = K.Hankel(r_max, n_h)
    zr = math.pi * w0 * w0 / WL_MM
    if ideal is None:
        surfs1, ct1 = lens1
        rc = z_first * (1.0 + (zr / z_first) ** 2)
        r_in = h.r[h.r <= r_max]
        u_in = K.gaussian(r_in, w0, z_first, WL_MM)
        u1 = _map_plane(h, r_in, np.abs(u_in), np.unwrap(np.angle(u_in)), r_in / rc, surfs1, ct1)
        u2 = h.prop(u1, gap, K0)
        l2 = gap - focus_from_exit(surfs1, ct1)
        rr, amp, ph, a = K.phase_and_slope(h, u2, l2, K0)
        surfs2, ct2 = lens2
        u3 = _map_plane(h, rr, amp, ph, a, surfs2, ct2)
    else:
        kind, f = ideal
        u_in = K.gaussian(h.r, w0, z_first, WL_MM)
        if kind == "thin":
            t = np.exp(0.5j * K0 * h.r * h.r / f)
        else:
            t = np.exp(1j * K0 * (np.sqrt(h.r * h.r + f * f) - f))
        u3 = h.prop(u_in * t, gap, K0) * t
    u4 = h.prop(u3, z_after, K0)
    return h, u4


def visibility(h, ua: np.ndarray, ub: np.ndarray) -> float:
    """V = 2|<Ua Ub*>| / (<|Ua|^2> + <|Ub|^2>), plan line 645, by the Hankel quadrature."""
    w = h.weight
    return float(2.0 * abs(np.sum(ua * np.conj(ub) * w)) / (np.sum(np.abs(ua) ** 2 * w) + np.sum(np.abs(ub) ** 2 * w)))


def phase_rms(h, ua: np.ndarray, ub: np.ndarray, ref: np.ndarray | None = None) -> float:
    """Weighted RMS of arg(Ua Ub*) about its mean (minus a reference map when given), weight |Ua Ub|, over the pixels
    where both arms are lit: |u|^2 at least LIT_REL of the peak, as plan line 268 and E1e's gating statistic."""
    z = ua * np.conj(ub)
    if ref is not None:
        z = z * np.exp(-1j * ref)
    ia, ib = np.abs(ua) ** 2, np.abs(ub) ** 2
    lit = (ia >= LIT_REL * ia.max()) & (ib >= LIT_REL * ib.max())
    wgt = np.abs(ua * ub) * h.weight * lit
    mean = np.angle(np.sum(wgt * z / np.maximum(np.abs(z), 1e-300)))
    ph = np.angle(z * np.exp(-1j * mean))
    return float(np.sqrt(np.sum(wgt * ph * ph) / np.sum(wgt)))


def monotonic_run(rr: np.ndarray, r_in: np.ndarray, w: float) -> tuple[int, float]:
    """Rays beyond a fold at the detector have no single ray per pixel and are left out, as E1e's kernel does: the
    length
    of the run from the axis, and the input power share beyond it. An aberration strong enough to fold where the beam
    carries power is a failure of this estimator, not a value: more than 1e-3 raises."""
    bad = np.flatnonzero(np.diff(rr) <= 0.0)
    if not bad.size:
        return len(rr), 0.0
    cut = int(bad[0]) + 1
    tail = math.exp(-2.0 * (r_in[cut] / w) ** 2)
    if tail > 1e-3:
        raise ValueError(f"the ray map folds at r_in = {r_in[cut]:.3f} mm with {tail:.1e} of the power beyond it")
    return cut, tail


def ray_arm(h, w0, z_first, lens1, lens2, gap, z_after, n_rays=200001) -> tuple:
    """Geometric A arm: own Snell end to end. Returns the field on ``h.r`` (no diffraction, the Maslov piston removed),
    plus the phase map alone as ``-k*OPD``."""
    zr = math.pi * w0 * w0 / WL_MM
    w_in = K.gaussian_w(w0, z_first, WL_MM)
    rc = z_first * (1.0 + (zr / z_first) ** 2)
    r_in = np.linspace(1e-7, min(5.0 * w_in, h.r_max), n_rays)
    surfs1, ct1 = lens1
    surfs2, ct2 = lens2
    z2 = ct1 + gap
    moved = tuple(K.Surf(s.z + z2, s.c, s.n_after, s.conic, s.a4, s.a6) for s in surfs2)
    r_out, _, opl = K.trace_meridional(r_in, r_in / rc, 0.0, 1.0, (*surfs1, *moved), z2 + ct2 + z_after)
    rr = np.abs(r_out)
    cut, _ = monotonic_run(rr, r_in, w_in)
    r_in, rr, opl = r_in[:cut], rr[:cut], opl[:cut]
    u_in = K.gaussian(r_in, w0, z_first, WL_MM)
    return K.map_field(r_in, np.abs(u_in), np.unwrap(np.angle(u_in)), rr, opl, h.r, K0)


def r1_map(h, w0, lens1, lens2, gap, z_after, n_rays=400001):
    """The plan's "ray OPD" (R1): parallel rays from the waist plane, no diffraction, a flat Gaussian reference arm.
    Returns (V_R1, phase map on ``h.r`` in rad with its axis value removed, RMS of that phase under |M|)."""
    r_in = np.linspace(1e-7, min(3.6 * w0, h.r_max), n_rays)
    surfs1, ct1 = lens1
    surfs2, ct2 = lens2
    z2 = ct1 + gap
    moved = tuple(K.Surf(s.z + z2, s.c, s.n_after, s.conic, s.a4, s.a6) for s in surfs2)
    r_out, _, opl = K.trace_meridional(r_in, np.zeros_like(r_in), 0.0, 1.0, (*surfs1, *moved), z2 + ct2 + z_after)
    rr = np.abs(r_out)
    cut, _ = monotonic_run(rr, r_in, w0)
    r_in, rr, opl = r_in[:cut], rr[:cut], opl[:cut]
    amp2_in = (2.0 / math.pi) / (w0 * w0) * np.exp(-2.0 * r_in * r_in / (w0 * w0))
    tube = r_in / rr / np.gradient(rr, r_in)
    ua2 = amp2_in * tube
    ub2 = (2.0 / math.pi) / (w0 * w0) * np.exp(-2.0 * rr * rr / (w0 * w0))
    phi = -K0 * (opl - opl[0])
    w_r = 2.0 * math.pi * rr * np.gradient(rr)
    ov = np.sum(np.sqrt(ua2 * ub2) * np.exp(1j * phi) * w_r)
    v = float(2.0 * abs(ov) / (np.sum(ua2 * w_r) + np.sum(ub2 * w_r)))
    lit = (ua2 >= LIT_REL * ua2.max()) & (ub2 >= LIT_REL * ub2.max())
    wgt = np.sqrt(ua2 * ub2) * w_r * lit
    mean = np.angle(np.sum(wgt * np.exp(1j * phi)))
    ph = np.angle(np.exp(1j * (phi - mean)))
    rms = float(math.sqrt(np.sum(wgt * ph * ph) / np.sum(wgt)))
    return v, np.interp(h.r, rr, phi), rms


def eff_distance(lens, lens1, lens2, gap, z_first, z_after, n) -> float:
    """|B| of the A arm from near-axis rays of own Snell: the air path that gives the same q (ABCD, A = D = -1)."""
    surfs1, ct1 = lens1
    surfs2, ct2 = lens2
    z2 = ct1 + gap
    moved = tuple(K.Surf(s.z + z2, s.c, s.n_after, s.conic, s.a4, s.a6) for s in surfs2)
    h_ray = 1e-4
    r, _, _ = K.trace_meridional(np.array([0.0]), np.array([h_ray]), 0.0, 1.0, (*surfs1, *moved), z2 + ct2 + z_after)
    return z_first - float(r[0]) / h_ray  # q_out = q + z_first - B with A = D = -1, B from the first lens plane


def s_l(
    w0=1.0,
    big_l=250.0,
    a=None,
    lens="LA",
    gap_err=0.0,
    r_max=None,
    n_h=6000,
    waist_before=50.0,
    after=50.0,
    orient="plan",
) -> dict:
    """V and phase of the S-L family, by all three estimators (module docstring)."""
    n = K.n_bk7(WL_UM)
    # "plan": S-L convex sides facing (flat side first), S-L-AL planes facing (curved side first, the design direction).
    # "swap": the other orientation of each.
    flat_first = (lens == "LA") == (orient == "plan")
    if lens == "LA":
        lens1, lens2 = (la_flat_first(n), la_curved_first(n)) if flat_first else (la_curved_first(n), la_flat_first(n))
    else:
        lens1, lens2 = (al_flat_first(n), al_curved_first(n)) if flat_first else (al_curved_first(n), al_flat_first(n))
    f1 = focus_from_exit(*lens1)
    gap = 2.0 * f1 + gap_err
    ct = lens1[1]
    spare = big_l - 2.0 * ct - gap
    if spare < 0.0:
        raise ValueError(f"lens pair does not fit: {spare}")
    a = 0.5 * spare if a is None else a
    b = spare - a
    z_first = waist_before + big_l + a
    z_after = b + after
    path = waist_before + big_l + big_l + after
    r_max = 3.6 * w0 if r_max is None else r_max
    h, u_wave = wave_arm(w0, z_first, lens1, lens2, gap, z_after, r_max, n_h)
    ub = K.gaussian(h.r, w0, path, WL_MM)
    u_ray = ray_arm(h, w0, z_first, lens1, lens2, gap, z_after)
    # Ideal lenses at the principal planes: same total path, separation 2f.
    f = 1.0 / ((n - 1.0) * (K.LA1131_CURV if lens == "LA" else AL_C))  # EFL: for a singlet with one flat face, R/(n-1)
    gap_i = 2.0 * f + gap_err
    z_first_i = z_first + ct + 0.5 * gap - f  # +-f about the real pair's middle: an afocal pair with the same path
    z_after_i = path - z_first_i - gap_i
    _, u_thin = wave_arm(w0, z_first_i, None, None, gap_i, z_after_i, r_max, n_h, ideal=("thin", f))
    _, u_perf = wave_arm(w0, z_first_i, None, None, gap_i, z_after_i, r_max, n_h, ideal=("perfect", f))
    phase_ray = np.angle(u_ray * np.conj(ub))
    v_r1, phi_r1, signal = r1_map(h, w0, lens1, lens2, gap, z_after)
    out = {
        "V_R1": v_r1,
        "signal_rms_R1": signal,
        "wave_vs_R1_rms": phase_rms(h, u_wave, ub, phi_r1),
        "thin_vs_R1_rms": phase_rms(h, u_thin, ub, phi_r1),
        "perfect_vs_R1_rms": phase_rms(h, u_perf, ub, phi_r1),
        "wave_V_dev_R1": abs(visibility(h, u_wave, ub) - v_r1) / v_r1,
        "thin_V_dev_R1": abs(visibility(h, u_thin, ub) - v_r1) / v_r1,
        "perfect_V_dev_R1": abs(visibility(h, u_perf, ub) - v_r1) / v_r1,
        "w0": w0,
        "L": big_l,
        "lens": lens,
        "gap": gap,
        "a": a,
        "b": b,
        "f_paraxial": f,
        "bfl_from_last_plane": f1,
        "V_wave": visibility(h, u_wave, ub),
        "V_ray": visibility(h, u_ray, ub),
        "V_thin": visibility(h, u_thin, ub),
        "V_perfect": visibility(h, u_perf, ub),
        "phase_rms_wave": phase_rms(h, u_wave, ub),
        "phase_rms_ray": phase_rms(h, u_ray, ub),
        "phase_rms_thin": phase_rms(h, u_thin, ub),
        "phase_rms_perfect": phase_rms(h, u_perf, ub),
        "wave_vs_ray_rms": phase_rms(h, u_wave, ub, phase_ray),
        "thin_vs_ray_rms": phase_rms(h, u_thin, ub, phase_ray),
        "perfect_vs_ray_rms": phase_rms(h, u_perf, ub, phase_ray),
        "V_wave_same_q_B": visibility(
            h, u_wave, K.gaussian(h.r, w0, eff_distance(lens, lens1, lens2, gap, z_first, z_after, n), WL_MM)
        ),
        "A_arm_effective_distance_mm": eff_distance(lens, lens1, lens2, gap, z_first, z_after, n),
        "power_wave": h.power(u_wave),
        "power_ray": h.power(u_ray),
        "power_b": h.power(ub),
        "w_detector_b": K.gaussian_w(w0, path, WL_MM),
    }
    return out


def self_test() -> dict:
    """Ideal 4f against the closed form, and planted defects that must trip V."""
    out = {}
    w0, f, z1, z2 = 1.0, 50.0, 300.0, 100.0
    h, u = wave_arm(w0, z1, None, None, 2.0 * f, z2, 3.6, 6000, ideal=("perfect", f))
    # Perfect-lens 4f: [[-1, 2f], [0, -1]] with the free spaces: q_out = q_in + z1 + z2 - 2f.
    q_eq = z1 + z2 - 2.0 * f
    ref = K.gaussian(h.r, w0, q_eq, WL_MM)
    out["ideal_4f_vs_abcd_V"] = visibility(h, u, ref)
    assert abs(out["ideal_4f_vs_abcd_V"] - 1.0) < 1e-5, out
    # Same-field test must be exactly 1, a planted 0.1-wave piston must not change V, a planted defocus must.
    ub = K.gaussian(h.r, w0, z1 + z2 + 2.0 * f, WL_MM)
    out["V_same"] = visibility(h, ub, ub)
    assert abs(out["V_same"] - 1.0) < 1e-12
    out["V_piston"] = visibility(h, ub * np.exp(0.2j * math.pi), ub)
    assert abs(out["V_piston"] - 1.0) < 1e-12
    bad = ub * np.exp(-0.5j * K0 * h.r * h.r / 200.0)  # planted: 200 mm defocus, 2.5 waves at r = w
    out["V_planted_defocus"] = visibility(h, bad, ub)
    assert out["V_planted_defocus"] < 0.9, out
    # Hand-checked Gaussian-weight defocus: |<exp(i b r^2)>| = 1/sqrt(1 + (b w^2/2)^2) with weight exp(-2 r^2/w^2).
    w = K.gaussian_w(w0, z1 + z2 + 2.0 * f, WL_MM)
    b = 0.5 * K0 / 200.0
    out["V_planted_defocus_closed_form"] = 1.0 / math.sqrt(1.0 + (b * w * w / 2.0) ** 2)
    assert abs(out["V_planted_defocus"] - out["V_planted_defocus_closed_form"]) < 1e-3, out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--power", action="store_true")
    ap.add_argument("--a", type=float, default=None)
    args = ap.parse_args()
    with common.cpu_slots(1):
        run(args)


def run(args) -> None:
    print("self test", json.dumps(self_test(), indent=0))
    for row in (s_l(a=args.a), s_l(w0=5.0, big_l=500.0, lens="AL", a=args.a, n_h=6000)):
        print(json.dumps(row, indent=0))
    if args.power:
        cases = [("S-L", {"w0": w}) for w in (0.5, 0.75, 1.0, 1.1, 1.25, 1.5, 2.0, 2.5)]
        cases += [("S-L planes facing", {"w0": w, "orient": "swap"}) for w in (1.0, 2.0, 3.0, 4.0)]
        cases += [("S-L-AL", {"w0": w, "big_l": 500.0, "lens": "AL"}) for w in (2.0, 5.0, 8.0, 12.0)]
        cases += [
            ("S-L-AL convex facing", {"w0": w, "big_l": 500.0, "lens": "AL", "orient": "swap"}) for w in (3.0, 5.0)
        ]
        for name, kw in cases:
            if kw["w0"] * 3.6 > 22.0:
                kw = {**kw, "n_h": 9000}
            try:
                row = s_l(a=args.a, **kw)
            except ValueError as exc:  # rays fold where the beam has power: this reference has no answer there
                print(f"{name} w0={kw['w0']}: no reference, {exc}", flush=True)
                continue
            lim_v, lim_rms = 0.02, LAMBDA_31
            for ideal in ("thin", "perfect"):
                row[f"{ideal}_trips"] = row[f"{ideal}_V_dev_R1"] > lim_v or row[f"{ideal}_vs_R1_rms"] > lim_rms
            row["real_passes"] = row["wave_V_dev_R1"] <= lim_v and row["wave_vs_R1_rms"] <= lim_rms
            print(
                f"{name} w0={row['w0']}: signal {row['signal_rms_R1']:.5f} V_R1 {row['V_R1']:.5f} wave "
                f"{row['V_wave']:.5f} "
                f"| dV wave {row['wave_V_dev_R1']:.5f} thin {row['thin_V_dev_R1']:.5f} perfect "
                f"{row['perfect_V_dev_R1']:.5f} "
                f"| rms vs R1 wave {row['wave_vs_R1_rms']:.4f} thin {row['thin_vs_R1_rms']:.4f} perfect "
                f"{row['perfect_vs_R1_rms']:.4f} | real passes {row['real_passes']} thin trips {row['thin_trips']} "
                f"perfect trips {row['perfect_trips']}",
                flush=True,
            )
        for gap_err in (0.1, 0.5, 1.0, 2.0, 5.0):
            row = s_l(gap_err=gap_err, a=args.a)
            print(
                f"S-L gap+{gap_err}: V wave {row['V_wave']:.5f} dV {row['wave_V_dev_R1']:.5f} wave-R1 "
                f"{row['wave_vs_R1_rms']:.4f}"
            )


if __name__ == "__main__":
    main()
