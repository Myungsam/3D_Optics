"""Verifier p0-v-lens: E1d against closed-form Gaussians from exact mirror images (plan lines 400, 641-645, 750-753).

Run ``uv run python scripts/bench_p0/verify/p0-v-lens_e1d.py <check>`` with <check> one of:
row, unequal, grid, window, ac32, filter, f4, beyond, controls, all.

The tested thing is the lane's ``sum_arms`` (``run_arm``, ``compose``). The reference is numpy only: the waist reflected
through each plane mirror, then ``(i zR / q) exp(-i k zeta - i k rho^2 / (2 q))``. It shares no code with the lane's
``unfold`` and ``_gaussian``. Estimators here are my own unless the claim is about the lane's estimator.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import e1_d_two_arm as lane  # noqa: E402
import numpy as np  # noqa: E402
from proto.metrics import demodulate  # noqa: E402

from tests.data.bench_scenes import s_mich_l, s_mz_l  # noqa: E402

_spec = importlib.util.spec_from_file_location("v_refs", Path(__file__).with_name("p0-v-lens_refs.py"))
refs = importlib.util.module_from_spec(_spec)
sys.modules["v_refs"] = refs
_spec.loader.exec_module(refs)

LAM = 0.6328e-3
K0 = 2.0 * math.pi / LAM


def image(waist, direction, events):
    """The waist and its direction after plane reflections ``events`` = [(point, normal)]: the virtual waist."""
    w, d = np.asarray(waist, float), np.asarray(direction, float)
    for o, n in events:
        n = np.asarray(n, float)
        n = n / np.linalg.norm(n)
        w = refs.reflect_point(w, np.asarray(o, float), n)
        d = refs.reflect_dir(d, n)
    return w, d


def plan_arms(scene_kind, alpha, *, r1=0.5, r2=0.5, det="D", m1_extra=0.0, m2_extra=0.0, tilt_sign=1.0, L=100.0):
    """Both arms from plan lines 744-745, as (virtual waist, axis, coefficient). ``m*_extra`` moves a mirror back along
    its arm by that many mm (the path grows twice that in a Michelson)."""
    if scene_kind == "mich":
        bs = ((0.0, 0.0, 0.0), (0.0, -1.0, 1.0))
        m1 = (
            (0.0, L + m1_extra, 0.0),
            refs.rot(np.array([1.0, 0.0, 0.0]), tilt_sign * alpha, np.array([0.0, -1.0, 0.0])),
        )
        m2 = ((0.0, 0.0, L + m2_extra), (0.0, 0.0, -1.0))
        waist, d = (0.0, 0.0, -50.0), (0.0, 0.0, 1.0)
        a = image(waist, d, [bs, m1])
        b = image(waist, d, [m2, bs])
        return [(*a, 0.5j), (*b, 0.5j)]  # i sqrt(R) sqrt(T) for both
    bs1 = ((0.0, 0.0, 0.0), (-1.0, 1.0, 0.0))
    ma = ((L, 0.0, 0.0), (-1.0, 1.0, 0.0))
    n_b = refs.rot(np.array([0.0, 0.0, 1.0]), tilt_sign * alpha, np.array([-1.0, 1.0, 0.0]) / math.sqrt(2.0))
    mb = ((0.0, L, 0.0), n_b)
    bs2 = ((L, L, 0.0), (-1.0, 1.0, 0.0))
    waist, d = (-50.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    t1, ri1 = math.sqrt(1.0 - r1), 1j * math.sqrt(r1)
    t2, ri2 = math.sqrt(1.0 - r2), 1j * math.sqrt(r2)
    if det == "D1":
        a = image(waist, d, [ma, bs2])  # BS1:T, M_A:R, BS2:R
        b = image(waist, d, [bs1, mb])  # BS1:R, M_B:R, BS2:T
        return [(*a, t1 * ri2), (*b, ri1 * t2)]
    a = image(waist, d, [ma])  # BS1:T, M_A:R, BS2:T
    b = image(waist, d, [bs1, mb, bs2])  # BS1:R, M_B:R, BS2:R
    return [(*a, t1 * t2), (*b, ri1 * ri2)]


def points_of(det):
    frame = np.asarray(det.frame.matrix, dtype=float)
    x, y = det.axes_xy()
    X, Y = np.meshgrid(x, y)
    return frame[:3, 3] + X[..., None] * frame[:3, 0] + Y[..., None] * frame[:3, 1], x, y


def closed(arms, pts, w0):
    out = []
    for w, d, c in arms:
        u, _ = refs.gaussian_at(pts, w, d, w0, LAM)
        out.append(c * u)
    return out


def phase_compare(measured, ref, lit):
    err = np.angle(measured * np.conj(ref))[lit]
    wt = np.abs(ref)[lit]
    piston = float(np.angle(np.sum(wt * np.exp(1j * err))))
    rest = np.angle(np.exp(1j * (err - piston)))
    return piston, math.sqrt(float((wt * rest**2).sum() / wt.sum()))


def plane_fit(mutual, x, y, lit):
    """Fringe period from a weighted plane fit to the unwrapped phase: phase differences between neighbours, so no
    unwrap path is involved."""
    dphx = np.angle(mutual[:, 1:] * np.conj(mutual[:, :-1]))
    dphy = np.angle(mutual[1:, :] * np.conj(mutual[:-1, :]))
    wx = (np.abs(mutual[:, 1:]) * np.abs(mutual[:, :-1])) * (lit[:, 1:] & lit[:, :-1])
    wy = (np.abs(mutual[1:, :]) * np.abs(mutual[:-1, :])) * (lit[1:, :] & lit[:-1, :])
    gx = (wx * dphx).sum() / wx.sum() / (x[1] - x[0])
    gy = (wy * dphy).sum() / wy.sum() / (y[1] - y[0])
    return 2.0 * math.pi / math.hypot(gx, gy), gx, gy


def fft_period(fringe, x, y, guess_vec):
    """Peak of the padded 2-D spectrum of the fringe term, refined by a log-parabola in each axis around the known f."""
    dx, dy = x[1] - x[0], y[1] - y[0]
    win = np.outer(np.hanning(y.size), np.hanning(x.size))
    pad = 4 * max(x.size, y.size)
    spec = np.abs(np.fft.fft2(fringe * win, s=(pad, pad))) ** 2
    fx = np.fft.fftfreq(pad, dx)
    fy = np.fft.fftfreq(pad, dy)
    gfx, gfy = guess_vec
    ix0, iy0 = int(round(gfx * pad * dx)) % pad, int(round(gfy * pad * dy)) % pad
    span = 12
    best, bi, bj = -1.0, 0, 0
    for i in range(-span, span + 1):
        for j in range(-span, span + 1):
            v = spec[(iy0 + j) % pad, (ix0 + i) % pad]
            if v > best:
                best, bi, bj = v, (ix0 + i) % pad, (iy0 + j) % pad

    def para(a, b, c):
        return 0.5 * (np.log(a) - np.log(c)) / (np.log(a) - 2.0 * np.log(b) + np.log(c))

    fxx = fx[bi] + para(spec[bj, (bi - 1) % pad], spec[bj, bi], spec[bj, (bi + 1) % pad]) / (pad * dx)
    fyy = fy[bj] + para(spec[(bj - 1) % pad, bi], spec[bj, bi], spec[(bj + 1) % pad, bi]) / (pad * dy)
    return 1.0 / math.hypot(fxx, fyy)


def carrier_phase(intensity, bg, x, y, gx, gy, lit):
    """Intensity-only phase: the single-frequency projection of I - bg on the lit area at the known carrier."""
    X, Y = np.meshgrid(x, y)
    return np.angle(((intensity - bg) * lit * np.exp(-1j * (gx * X + gy * Y))).sum())


def scene_tilt_sign(scene, kind):
    """The plan does not state the sign of the tilt; take it from the scene for the phase comparison only (a"
    " finding)."""
    if kind == "mich":
        n = np.asarray(scene.part("M1").normal, float)
        return 1.0 if n[2] * (-1.0) >= 0 else -1.0
    n = np.asarray(scene.part("M_B").normal, float)
    base = np.array([-1.0, 1.0, 0.0]) / math.sqrt(2.0)
    if abs(n @ base) < 0.5:
        base = -base
    return 1.0 if np.cross(base, n)[2] * (n @ base) >= 0 else -1.0


def check_row():
    print("row: lane's fields vs closed form. Spacing against lam/sin(2 alpha) and the 150/R term, V, lambda/4 step")
    cases = []
    for alpha in (0.1, 0.25, 0.5, 1.0, 2.0):
        cases.append(("mich", alpha, "D", 0.5, 0.5))
        cases.append(("mz", alpha, "D1", 0.5, 0.5))
        cases.append(("mz", alpha, "D2", 0.5, 0.5))
    for alpha in (0.5, 2.0):
        cases.append(("mz", alpha, "D1", 0.8, 0.5))
        cases.append(("mz", alpha, "D2", 0.8, 0.5))
    worst = {"sp_fft": 0.0, "sp_plane": 0.0, "v": 0.0, "phase": 0.0, "step": 0.0}
    for kind, alpha, det_id, r1, r2 in cases:
        scene = s_mich_l(alpha) if kind == "mich" else s_mz_l(alpha, r1, r2)
        s = lane.sum_arms(scene, det_id)
        pts, x, y = points_of(s.det)
        w0 = scene.source.w_mm
        sign = scene_tilt_sign(scene, kind)
        arms = plan_arms(kind, alpha * 1e-3, r1=r1, r2=r2, det=det_id, tilt_sign=sign)
        ua, ub = closed(arms, pts, w0)
        ref_mutual = ua * np.conj(ub)
        ia, ib = np.abs(ua) ** 2, np.abs(ub) ** 2
        # The detector plane's actual tilt: normal is along the untilted arm, so plane-wave period is lam/sin(2 alpha)
        pw = LAM / math.sin(2.0 * alpha * 1e-3)
        bg = ia + ib
        lit = bg >= 0.1 * bg.max()
        mutual = s.mutual
        piston, rms = phase_compare(mutual, ref_mutual, lit)
        per, gx, gy = plane_fit(mutual, x, y, lit)
        per_ref, _, _ = plane_fit(ref_mutual, x, y, lit)
        fringe = np.asarray(s.comp.intensity) - np.asarray(s.background)
        per_fft = fft_period(fringe, x, y, (gx / (2.0 * math.pi), gy / (2.0 * math.pi)))
        v = 2.0 * np.abs(mutual) / np.asarray(s.background)
        v_ref = 2.0 * np.abs(ref_mutual) / bg
        v_err = float((np.abs(v[lit] - v_ref[lit]) / v_ref[lit]).max()) * 100.0
        amp = np.linalg.norm(np.asarray(s.comp.intensity) - np.abs(ua + ub) ** 2) / np.linalg.norm(np.abs(ua + ub) ** 2)
        # lambda/4: move the mirror for real, read the step from intensity only and from the map
        arm = scene.arms_at(det_id)[0]
        moved = lane.lengthened(scene, arm, LAM / 4.0)
        s1 = lane.sum_arms(moved, det_id, keep_b=s.arms[1])
        step_map = float(np.angle((s1.mutual * np.conj(mutual) * lit).sum()))
        p0 = carrier_phase(np.asarray(s.comp.intensity), np.asarray(s.background), x, y, gx, gy, lit)
        p1 = carrier_phase(np.asarray(s1.comp.intensity), np.asarray(s1.background), x, y, gx, gy, lit)
        step_i = float(np.angle(np.exp(1j * (p1 - p0))))
        step_expected = -math.pi / 2.0
        R = 300.0 * (1.0 + (math.pi * w0**2 / LAM / 300.0) ** 2)
        print(
            f"{kind} a={alpha:g} {det_id} R={r1:g},{r2:g} w0={w0:g}: chief-level rel L2 I {amp:.1e}; phase piston"
            f" {piston:+.1e} rms"
            f" {rms:.1e}; period plane {(per / pw - 1) * 100:+.5f} % fft {(per_fft / pw - 1) * 100:+.5f} %"
            f" closed {(per_ref / pw - 1) * 100:+.5f} % (150/R {150.0 / R * 100:.5f}); V err {v_err:.1e} %;"
            f" step map {step_map - step_expected:+.1e} intensity {step_i - step_expected:+.1e} rad"
        )
        worst["sp_fft"] = max(worst["sp_fft"], abs(per_fft / pw - 1) * 100)
        worst["sp_plane"] = max(worst["sp_plane"], abs(per / pw - 1) * 100)
        worst["v"] = max(worst["v"], v_err)
        worst["phase"] = max(worst["phase"], abs(piston), rms)
        worst["step"] = max(worst["step"], abs(step_map - step_expected), abs(step_i - step_expected))
    print("worst", worst)


def check_unequal():
    print("unequal arms, lane's input_field and analysis routes vs closed form; extra path on the arm named")
    print("true Gouy a - b; analysis error expected = atan(first surface b / zR) - atan(first surface a / zR)")
    for w0, m2_extra, m1_extra, alpha in [
        (0.2, 100.0, 0.0, 0.0),  # the lane's +200 mm path
        (0.2, 100.0, 0.0, 1.0),
        (0.5, 100.0, 0.0, 1.0),
        (2.0, 100.0, 0.0, 1.0),
        (0.2, 0.0, 100.0, 1.0),  # the other arm
        (0.2, -40.0, 0.0, 1.0),  # shorter
        (0.1, 100.0, 0.0, 0.0),  # far past zR on both arms
        (0.1, 500.0, 0.0, 0.0),
        (0.2, 500.0, 0.0, 1.0),
        (0.5, 500.0, 0.0, 1.0),
        (0.2, 1.0, 0.0, 1.0),  # small
        (0.2, 10.0, 0.0, 1.0),
    ]:
        base = lane.tilted_michelson(alpha, w0)
        scene = base
        if m2_extra:
            scene = lane.lengthened(scene, scene.arms[1], 2.0 * m2_extra)
        if m1_extra:
            scene = lane.lengthened(scene, scene.arms[0], 2.0 * m1_extra)
        try:
            s = lane.sum_arms(scene, "D")
        except Exception as exc:
            print(
                f"w0={w0:g} M1+{m1_extra:g} M2+{m2_extra:g} a={alpha:g}: RAISED {type(exc).__name__}: {str(exc)[:120]}"
            )
            continue
        pts, x, y = points_of(s.det)
        arms = plan_arms(
            "mich", alpha * 1e-3, m1_extra=m1_extra, m2_extra=m2_extra, tilt_sign=scene_tilt_sign(scene, "mich")
        )
        ua, ub = closed(arms, pts, w0)
        ref = ua * np.conj(ub)
        bg = np.abs(ua) ** 2 + np.abs(ub) ** 2
        lit = bg >= 0.1 * bg.max()
        p, r = phase_compare(s.mutual, ref, lit)
        v = 2.0 * np.abs(s.mutual) / np.asarray(s.background)
        vref = 2.0 * np.abs(ref) / bg
        verr = np.abs(v[lit] - vref[lit]) / vref[lit] * 100.0
        ibad = np.unravel_index(np.argmax(np.where(lit, np.abs(v - vref) / vref, 0.0)), v.shape)
        ampa = np.asarray(s.comp.arm_intensity[0])
        ampb = np.asarray(s.comp.arm_intensity[1])
        ia_err = np.abs(ampa[lit] - (np.abs(ua) ** 2)[lit]).max() / bg.max()
        ib_err = np.abs(ampb[lit] - (np.abs(ub) ** 2)[lit]).max() / bg.max()
        zr = math.pi * w0**2 / LAM
        la, lb = 300.0 + 2.0 * m1_extra, 300.0 + 2.0 * m2_extra
        gouy = math.atan(la / zr) - math.atan(lb / zr)
        an = lane.sum_arms(scene, "D", planted=lane.Planted(route=("analysis", "analysis")))
        pa, ra = phase_compare(an.mutual, ref, lit)
        first_a, first_b = 50.0, 150.0 + m2_extra
        expected_an = math.atan(first_b / zr) - math.atan(first_a / zr)
        print(
            f"w0={w0:g} zR={zr:.1f} M1+{m1_extra:g} M2+{m2_extra:g} a={alpha:g}: Gouy {gouy:+.4f}; input_field piston"
            f" {p:+.2e} rms {r:.2e}"
            f" V err max {verr.max():.3f} % at {ibad} (V_ref {vref[ibad]:.3f}, bg/peak {bg[ibad] / bg.max():.3f});"
            " Ia,Ib err"
            f" {ia_err:.1e},{ib_err:.1e}; analysis piston {pa:+.4f} (expected {expected_an:+.4f}) rms {ra:.1e}; reps"
            f" {[b.field.representation for b in s.arms]}; dx {[round(b.field.dx * 1e3, 2) for b in s.arms]} um;"
            f" warn {sorted({c for b in s.arms for c in b.warnings})}"
        )


def check_grid():
    """The lane's 0.709 % at w0 = 0.2, alpha = 1, +200 mm: a sampling effect or a field error?"""
    print("V error at w0 = 0.2, alpha = 1, M2 +100 mm, against field grid and detector grid")
    scene = lane.lengthened(lane.tilted_michelson(1.0, 0.2), lane.tilted_michelson(1.0, 0.2).arms[1], 200.0)
    for n_field, n_det in [(256, 512), (512, 512), (512, 1024), (1024, 1024)]:
        s = lane.sum_arms(scene, "D", n_field=n_field, n_det=n_det)
        pts, x, y = points_of(s.det)
        arms = plan_arms("mich", 1e-3, m2_extra=100.0, tilt_sign=scene_tilt_sign(scene, "mich"))
        ua, ub = closed(arms, pts, 0.2)
        ref = ua * np.conj(ub)
        bg = np.abs(ua) ** 2 + np.abs(ub) ** 2
        lit = bg >= 0.1 * bg.max()
        v = 2.0 * np.abs(s.mutual) / np.asarray(s.background)
        vref = 2.0 * np.abs(ref) / bg
        verr = (np.abs(v - vref) / vref * 100.0)[lit].max()
        p, r = phase_compare(s.mutual, ref, lit)
        print(
            f"field {n_field} det {n_det}: V err {verr:.4f} %; piston {p:+.2e} rms {r:.2e}; field n"
            f" {s.arms[0].field.u.shape[0]},"
            f"{s.arms[1].field.u.shape[0]} dx {s.arms[0].field.dx * 1e3:.2f},{s.arms[1].field.dx * 1e3:.2f} um"
        )


def check_window():
    """Unequal arms, M2 -40 mm: V error 100 % at a lit pixel. Is the pixel outside that arm's field window?"""
    alpha, w0 = 1.0, 0.2
    base = lane.tilted_michelson(alpha, w0)
    scene = lane.lengthened(base, base.arms[1], -80.0)
    s = lane.sum_arms(scene, "D")
    pts, x, y = points_of(s.det)
    arms = plan_arms("mich", alpha * 1e-3, m2_extra=-40.0, tilt_sign=scene_tilt_sign(scene, "mich"))
    ua, ub = closed(arms, pts, w0)
    bg = np.abs(ua) ** 2 + np.abs(ub) ** 2
    lit = bg >= 0.1 * bg.max()
    vref = 2.0 * np.abs(ua * np.conj(ub)) / bg
    for name, built, u in (("a (M1)", s.arms[0], ua), ("b (M2)", s.arms[1], ub)):
        f = built.field
        m = np.asarray(f.frame.matrix, dtype=float)
        half = np.array([f.u.shape[1] * f.dx, f.u.shape[0] * f.dy]) / 2.0
        xi, eta = (pts - m[:3, 3]) @ m[:3, 0], (pts - m[:3, 3]) @ m[:3, 1]
        out = (np.abs(xi) > half[0]) | (np.abs(eta) > half[1])
        i = np.abs(u) ** 2
        i0 = i.max()
        rw = np.sqrt(-0.5 * np.log(np.clip(i[lit & out] / i0, 1e-300, None))) if (lit & out).any() else np.array([0.0])
        print(
            f"arm {name}: n={f.u.shape[0]} dx={f.dx * 1e3:.2f} um window +-{half[0]:.3f} mm; lit pixels outside it"
            f" {int((lit & out).sum())} of {int(lit.sum())}; there r/w >= {rw.min():.2f}, largest V_ref"
            f" {vref[lit & out].max() if (lit & out).any() else 0.0:.3f}"
        )


def check_ac32():
    print("AC-32: area V under several weightings, closed form on the row's detector; nominal 1 and 0.8")
    for kind, alpha, r1, r2, det_id, _half, n, w0 in [
        ("mich", 2.0, 0.5, 0.5, "D", 6.0, 512, 2.0),
        ("mich", 1.0, 0.5, 0.5, "D", 6.0, 512, 2.0),
        ("mich", 0.5, 0.5, 0.5, "D", 6.0, 512, 2.0),
        ("mz", 2.0, 0.8, 0.5, "D1", 6.0, 512, 2.0),
        ("mz", 1.0, 0.8, 0.5, "D1", 6.0, 512, 2.0),
        ("mz", 0.5, 0.8, 0.5, "D1", 6.0, 512, 2.0),
    ]:
        scene = s_mich_l(alpha) if kind == "mich" else s_mz_l(alpha, r1, r2)
        det = lane.compose_detector(scene, det_id)
        pts, x, y = points_of(det)
        arms = plan_arms(kind, alpha * 1e-3, r1=r1, r2=r2, det=det_id, tilt_sign=scene_tilt_sign(scene, kind))
        ua, ub = closed(arms, pts, w0)
        ia, ib = np.abs(ua) ** 2, np.abs(ub) ** 2
        bg = ia + ib
        lit = bg >= 0.1 * bg.max()
        vloc = 2.0 * np.sqrt(ia * ib) / bg
        nominal = 2.0 * abs(arms[0][2]) * abs(arms[1][2]) / (abs(arms[0][2]) ** 2 + abs(arms[1][2]) ** 2)
        v_bg2 = (vloc * bg**2).sum() / (bg**2).sum()  # the lane's area V
        v_bg = (vloc * bg).sum() / bg.sum()  # intensity weighted over the whole detector, 2<|Ua||Ub|>/<Ia+Ib>
        v_bg_lit = (vloc * bg)[lit].sum() / bg[lit].sum()
        v_flat_lit = vloc[lit].mean()
        centre = vloc[n // 2, n // 2]
        s = 2.0 * alpha * 1e-3 * 150.0
        closed_bg = nominal * math.exp(-(s**2) / (2.0 * w0**2))
        print(
            f"{kind} a={alpha:g} R={r1:g},{r2:g}: nominal {nominal:.4f}; bg^2-weighted {v_bg2:.4f}"
            f" ({(v_bg2 / nominal - 1) * 100:+.2f} %),"
            f" bg-weighted {v_bg:.4f} ({(v_bg / nominal - 1) * 100:+.2f} %, closed exp(-S^2/2w^2) {closed_bg:.4f}),"
            f" bg-weighted lit {v_bg_lit:.4f} ({(v_bg_lit / nominal - 1) * 100:+.2f} %),"
            f" flat lit {v_flat_lit:.4f} ({(v_flat_lit / nominal - 1) * 100:+.2f} %); centre {centre:.4f}, lit range"
            f" {vloc[lit].min():.3f}..{vloc[lit].max():.3f}"
        )


def check_filter():
    """The lane's estimator bias: demodulate on the closed form, no pipeline. Claim: 0.538 % at alpha = 2, row; 2.825 %
    at (0.8, 0.3), alpha = 0.5, D1; 0.827 % with sigma = 0.4 f; AC-32's own splitter (0.8, 0.5), alpha = 0.5: 2.23 %."""
    for kind, alpha, r1, r2, det_id in [
        ("mich", 2.0, 0.5, 0.5, "D"),
        ("mz", 2.0, 0.5, 0.5, "D1"),
        ("mz", 0.5, 0.8, 0.3, "D1"),
        ("mz", 0.5, 0.8, 0.5, "D1"),
        ("mz", 1.0, 0.8, 0.5, "D1"),
        ("mz", 2.0, 0.8, 0.5, "D1"),
    ]:
        scene = s_mich_l(alpha) if kind == "mich" else s_mz_l(alpha, r1, r2)
        det = lane.compose_detector(scene, det_id)
        pts, x, y = points_of(det)
        arms = plan_arms(kind, alpha * 1e-3, r1=r1, r2=r2, det=det_id, tilt_sign=scene_tilt_sign(scene, kind))
        ua, ub = closed(arms, pts, scene.source.w_mm)
        ia, ib = np.abs(ua) ** 2, np.abs(ub) ** 2
        bg = ia + ib
        lit = bg >= 0.1 * bg.max()
        inten = np.abs(ua + ub) ** 2
        vloc = 2.0 * np.sqrt(ia * ib) / bg
        per, gx, gy = plane_fit(ua * np.conj(ub), x, y, lit)
        f = (gx / (2.0 * math.pi), gy / (2.0 * math.pi))
        out = {}
        for name, width in (("0.2f", 0.2), ("0.4f", 0.4)):
            dem = demodulate(inten, det.dx, det.dy, f, bg, relative_width=width)
            err = (np.abs(dem.v_map - vloc) / vloc)[lit].max() * 100.0
            out[name] = (err, dem.area_visibility(bg))
        print(
            f"{kind} a={alpha:g} R={r1:g},{r2:g} {det_id}: pixel V bias sigma 0.2f {out['0.2f'][0]:.3f} %, 0.4f"
            f" {out['0.4f'][0]:.3f} %;"
            f" area {out['0.2f'][1]:.5f}, closed bg^2 {(vloc * bg**2).sum() / (bg**2).sum():.5f}"
        )


def check_f4():
    """Note: F4's spacing errors are FFT bin quantisation. Same closed-form 1024^2 map, x4 padding, no interpolation."""
    for alpha, w0, half in [(0.5, 2.0, 6.0), (1.0, 2.0, 6.0), (2.0, 2.0, 6.0)]:
        arms = plan_arms("mich", alpha * 1e-3)
        n = 1024
        a = -half + np.arange(n) * 2.0 * half / n
        X, Y = np.meshgrid(a, a)
        pts = np.stack([X, np.full_like(X, -50.0), Y], axis=-1)
        ua, ub = closed(arms, pts, w0)
        inten = np.abs(ua + ub) ** 2
        fringe = inten - np.abs(ua) ** 2 - np.abs(ub) ** 2
        pad = 4 * n
        spec = np.abs(np.fft.rfft2(fringe, s=(pad, pad))) ** 2
        fy = np.fft.fftfreq(pad, a[1] - a[0])
        fx = np.fft.rfftfreq(pad, a[1] - a[0])
        spec[0:3, :] = 0.0
        spec[:, 0:3] = 0.0
        j, i = np.unravel_index(np.argmax(spec), spec.shape)
        period = 1.0 / math.hypot(fx[i], fy[j])
        pw = LAM / math.sin(2.0 * alpha * 1e-3)
        prof = fringe.sum(axis=1)  # across the fringes only, the 1-D form of F4
        spec1 = np.abs(np.fft.rfft(prof, pad))
        peak = int(np.argmax(spec1[1:])) + 1
        period1 = pad * (a[1] - a[0]) / peak
        print(
            f"a={alpha:g}: nearest-bin period error, 2-D {(period / pw - 1) * 100:+.3f} %, 1-D profile"
            f" {(period1 / pw - 1) * 100:+.3f} %;"
            f" half a bin is {0.5 * (1.0 / (pad * (a[1] - a[0]))) * pw * 100:.3f} %"
        )


def check_beyond():
    """alpha past the row with detector grids kept at >= 4 px per fringe; and MZ tilted in plane against F40's 447.5"
    " um."""
    for alpha, w0, n_det, n_field in [
        (0.05, 8.0, 256, 256),
        (5.0, 2.0, 1024, 256),
        (10.0, 2.0, 2048, 256),
        (2.0, 0.5, 512, 256),
    ]:
        scene = lane.tilted_michelson(alpha, w0)
        try:
            s = lane.sum_arms(scene, "D", n_det=n_det, n_field=n_field)
        except Exception as exc:
            print(f"a={alpha:g} w0={w0:g}: RAISED {type(exc).__name__}: {str(exc)[:160]}")
            continue
        pts, x, y = points_of(s.det)
        arms = plan_arms("mich", alpha * 1e-3, tilt_sign=scene_tilt_sign(scene, "mich"))
        ua, ub = closed(arms, pts, w0)
        ref = ua * np.conj(ub)
        bg = np.abs(ua) ** 2 + np.abs(ub) ** 2
        lit = bg >= 0.1 * bg.max()
        p, r = phase_compare(s.mutual, ref, lit)
        per, _, _ = plane_fit(s.mutual, x, y, lit)
        per_ref, _, _ = plane_fit(ref, x, y, lit)
        v = 2.0 * np.abs(s.mutual) / np.asarray(s.background)
        vref = 2.0 * np.abs(ref) / bg
        pw = LAM / math.sin(2.0 * alpha * 1e-3)
        print(
            f"a={alpha:g} w0={w0:g} det {n_det} field {n_field}: period {(per / pw - 1) * 100:+.5f} % closed"
            f" {(per_ref / pw - 1) * 100:+.5f} %;"
            f" piston {p:+.1e} rms {r:.1e}; V err {(np.abs(v - vref) / vref)[lit].max() * 100:.3f} %, V range"
            f" {vref[lit].min():.3f}..;"
            f" Nyquist {per / (x[1] - x[0]):.1f} px/fringe; warn {sorted({c for b in s.arms for c in b.warnings})}"
            f" {list(s.comp.warnings)}"
        )
    # closed form only: F40
    n_in = np.array([-1.0, 1.0, 0.0]) / math.sqrt(2.0)
    axis = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    d = np.array([0.0, 1.0, 0.0])
    for name, ax in (("z axis", np.array([0.0, 0.0, 1.0])), ("in-plane axis", axis)):
        n = refs.rot(ax, 1e-3, n_in)
        dd = refs.reflect_dir(d, n)
        d0 = refs.reflect_dir(d, n_in)
        diff = dd - d0
        across = float(np.sqrt(diff @ diff - (diff @ d0) ** 2))
        print(f"MZ 45 deg mirror tilted 1 mrad about {name}: period {LAM / across * 1e3:.2f} um (plan: 316.4 / 447.5)")


def check_controls():
    """Planted defects on my estimators, on the closed form."""
    alpha = 1e-3
    w0 = 2.0
    scene = s_mich_l(1.0)
    s = lane.sum_arms(scene, "D")
    pts, x, y = points_of(s.det)
    sign = scene_tilt_sign(scene, "mich")
    arms = plan_arms("mich", alpha, tilt_sign=sign)
    ua, ub = closed(arms, pts, w0)
    ref = ua * np.conj(ub)
    bg = np.abs(ua) ** 2 + np.abs(ub) ** 2
    lit = bg >= 0.1 * bg.max()
    p, r = phase_compare(s.mutual, ref, lit)
    print(f"no defect: piston {p:+.1e}, rms {r:.1e}")
    # tilt +1 %
    bad = closed(plan_arms("mich", alpha * 1.01, tilt_sign=sign), pts, w0)
    per, _, _ = plane_fit(bad[0] * np.conj(bad[1]), x, y, lit)
    print(
        f"tilt +1 %: period {(per / (LAM / math.sin(2e-3)) - 1) * 100:+.3f} % (expect -0.98); phase rms against good"
        f" {phase_compare(bad[0] * np.conj(bad[1]), ref, lit)[1]:.3f} rad"
    )
    # wrong sign of Gouy on one arm
    zr = math.pi * w0**2 / LAM
    conj_gouy = ua * np.exp(-2j * math.atan(300.0 / zr))
    print(
        f"Gouy sign flipped on one arm: piston {phase_compare(conj_gouy * np.conj(ub), ref, lit)[0]:+.4f} rad (expect"
        f" {-2 * math.atan(300 / zr):+.4f})"
    )
    # amplitude
    v = 2.0 * np.abs(0.7 * ua) * np.abs(ub) / (np.abs(0.7 * ua) ** 2 + np.abs(ub) ** 2)
    print(f"arm a x 0.7: V at centre {v[256, 256]:.4f} (expect {2 * 0.7 / (1 + 0.49):.4f})")
    # the walk removed
    ua0, _ = refs.gaussian_at(pts, arms[1][0], arms[1][1], w0, LAM)
    vnw = 2.0 * np.abs(ua0) * np.abs(ub) / (np.abs(ua0) ** 2 * 0.25 + np.abs(ub) ** 2) * 0.5
    vref = 2.0 * np.abs(ref) / bg
    print(f"no walk: V error against local {(np.abs(vnw - vref) / vref)[lit].max() * 100:.2f} %")
    # lambda/40 OPL
    print(
        f"OPL + lambda/40: step {np.angle((ref * np.exp(-1j * 2 * math.pi / 40) * np.conj(ref) * lit).sum()):+.4f}"
        " rad (expect -0.1571)"
    )


CHECKS = {
    "row": check_row,
    "unequal": check_unequal,
    "grid": check_grid,
    "window": check_window,
    "ac32": check_ac32,
    "filter": check_filter,
    "f4": check_f4,
    "beyond": check_beyond,
    "controls": check_controls,
}


def main() -> None:
    names = sys.argv[1:] or ["all"]
    if names == ["all"]:
        names = list(CHECKS)
    if set(names) <= {"ac32", "filter", "f4"}:  # closed form only, seconds: no slot needed
        for name in names:
            print(f"\n=== {name} ===", flush=True)
            CHECKS[name]()
        return
    with common.cpu_slots(1):
        for name in names:
            print(f"\n=== {name} ===", flush=True)
            try:
                CHECKS[name]()
            except Exception:  # one check's failure is a result; the others still run
                traceback.print_exc(file=sys.stdout)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
