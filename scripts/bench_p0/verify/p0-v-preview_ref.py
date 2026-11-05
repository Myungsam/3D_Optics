# ruff: noqa: E501
"""p0-v-preview independent reference for E3 (plan 291, 407), written before reading the lane's code.

Numbers come from the plan's scene parameters only (plan 744-764, 656-668, 669-684). This file imports numpy and the
standard library, nothing from ``proto``, ``references``, ``e3_preview``, ``optray`` or ``bench_scenes``.

Model: every emitter point is a Gaussian-envelope plane wave after the collimator (chief ray through the lens at
x_e along -x_e/f, the plan's c_e = x_e(1 - L/f)). Plane mirrors keep a plane wave, so the field at a detector point P is
exact once the chief ray is traced: U(P) = env(P - P0) exp(-i 2 pi sigma (opl + t.(P - P0))). Only the arm difference
matters, because emitters add incoherently. Diffraction is ignored here (zR >= 900 mm for every scene it serves) and the
Gaussian-beam scenes have their own closed forms below.

Re-run: uv run python scripts/bench_p0/verify/p0-v-preview_ref.py
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass

import numpy as np

LAM_G = 0.53e-3  # mm
LAM_R = 0.6328e-3  # mm


# --- mirror-chain ray kernel -----------------------------------------------------------------------------------------
def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


@dataclass(frozen=True)
class Mirror:
    point: tuple[float, float, float]
    normal: tuple[float, float, float]


def rot(axis, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix."""
    a = _unit(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def trace_chain(r, t, chain, d_point, d_normal):
    """Trace one ray through a mirror chain to the detector plane. Returns (P0, t_out, opl)."""
    r = np.asarray(r, dtype=float).copy()
    t = np.asarray(t, dtype=float).copy()
    opl = 0.0
    for m in chain:
        n = _unit(m.normal)
        s = float(np.dot(np.asarray(m.point) - r, n) / np.dot(t, n))
        r = r + s * t
        opl += s
        t = t - 2.0 * np.dot(t, n) * n
    nd = _unit(d_normal)
    s = float(np.dot(np.asarray(d_point) - r, nd) / np.dot(t, nd))
    return r + s * t, t, opl + s


def detector_points(d_point, ex, ey, half_x, half_y, nx, ny):
    """Pixel centres of an N x N grid, the same pixel convention as a centred FFT grid (i - N/2)."""
    dx = 2.0 * half_x / nx
    dy = 2.0 * half_y / ny
    xs = (np.arange(nx) - nx / 2 + 0.5) * dx
    ys = (np.arange(ny) - ny / 2 + 0.5) * dy
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    p = np.asarray(d_point, dtype=float).reshape(1, 1, 3)
    return p + xx[..., None] * np.asarray(ex, dtype=float) + yy[..., None] * np.asarray(ey, dtype=float), xs, ys


def midpoints(a: float, m: int) -> np.ndarray:
    if a == 0.0 or m == 1:
        return np.zeros(1)
    return (np.arange(m) + 0.5) / m * a - a / 2.0


def spectrum_gaussian(lam0: float, fwhm: float, n: int):
    """Uniform sigma trapezoid over sigma0 +- 4.5 s_sigma with w ~ S_lambda(1/sigma) lambda^2 (plan 239)."""
    if fwhm == 0.0:
        return np.array([1.0 / lam0]), np.array([1.0])
    s_lam = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    s_sig = s_lam / lam0**2
    sig0 = 1.0 / lam0
    sig = np.linspace(sig0 - 4.5 * s_sig, sig0 + 4.5 * s_sig, n)
    lam = 1.0 / sig
    w = np.exp(-0.5 * ((lam - lam0) / s_lam) ** 2) * lam**2
    w[0] *= 0.5
    w[-1] *= 0.5
    return sig, w / w.sum()


def nbk7(lam_mm: np.ndarray) -> np.ndarray:
    """N-BK7 Sellmeier (Schott catalogue), lam in mm."""
    l2 = (np.asarray(lam_mm) * 1e3) ** 2
    return np.sqrt(
        1.0
        + 1.03961212 * l2 / (l2 - 0.00600069867)
        + 0.231792344 * l2 / (l2 - 0.0200179144)
        + 1.01046945 * l2 / (l2 - 103.560653)
    )


def collimated_maps(
    chain_a,
    chain_b,
    origin_lens,
    axis,
    e1,
    e2,
    f: float,
    a1: float,
    a2: float,
    m1: int,
    m2: int,
    w: float,
    det,
    sigma=None,
    w_sigma=None,
    extra_a=None,
    extra_b=None,
):
    """Sum over emitters and wavenumbers. Returns Ia, Ib, mutual on the detector grid.

    extra_a/extra_b: optical path added to a whole arm as a function of sigma (glass plates, double pass).
    """
    sigma = np.array([1.0 / LAM_G]) if sigma is None else np.asarray(sigma)
    w_sigma = np.ones_like(sigma) if w_sigma is None else np.asarray(w_sigma)
    P, _ex, _ey, nd = det["P"], det["ex"], det["ey"], det["nd"]
    d_point = P.reshape(-1, 3).mean(axis=0)
    ia = np.zeros(P.shape[:2])
    ib = np.zeros(P.shape[:2])
    mu = np.zeros(P.shape[:2], dtype=complex)
    x1 = midpoints(a1, m1)
    x2 = midpoints(a2, m2)
    origin = np.asarray(origin_lens, dtype=float)
    axis = np.asarray(axis, dtype=float)
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    w_e = 1.0 / (x1.size * x2.size)
    extra_a = np.zeros_like(sigma) if extra_a is None else np.asarray(extra_a)
    extra_b = np.zeros_like(sigma) if extra_b is None else np.asarray(extra_b)
    for xa in x1:
        for xb in x2:
            r0 = origin + xa * e1 + xb * e2
            t0 = _unit(axis - (xa / f) * e1 - (xb / f) * e2)
            p_a, t_a, o_a = trace_chain(r0, t0, chain_a, d_point, nd)
            p_b, t_b, o_b = trace_chain(r0, t0, chain_b, d_point, nd)
            da = P - p_a
            db = P - p_b
            ta = da @ t_a
            tb = db @ t_b
            ra2 = (da * da).sum(axis=-1) - ta * ta
            rb2 = (db * db).sum(axis=-1) - tb * tb
            env_a = np.exp(-ra2 / w**2)
            env_b = np.exp(-rb2 / w**2)
            ia += w_e * env_a**2
            ib += w_e * env_b**2
            delta = (o_a + ta) - (o_b + tb)
            if sigma.size == 1:
                mu += w_e * env_a * env_b * np.exp(-2j * np.pi * sigma[0] * (delta + extra_a[0] - extra_b[0]))
            else:
                g = np.zeros(P.shape[:2], dtype=complex)
                for s, ws, ea, eb in zip(sigma, w_sigma, extra_a, extra_b, strict=True):
                    g += ws * np.exp(-2j * np.pi * s * (delta + ea - eb))
                mu += w_e * env_a * env_b * g
    return ia, ib, mu


def v_area(ia, ib, mu, overlap: float = 1.0) -> float:
    return float(np.abs(mu.sum()) / (0.5 * (ia + ib).sum()) / overlap)


def v_pixel(ia, ib, mu) -> np.ndarray:
    return 2.0 * np.abs(mu) / np.maximum(ia + ib, 1e-300)


def intensity_from(ia, ib, mu, c: complex = 1.0) -> np.ndarray:
    """|U_a + U_b|^2 summed over emitters for equal splitter factors (c_a = c_b), scaled so that one arm's power is 1/4."""
    return 0.25 * (ia + ib + 2.0 * np.real(mu * c))


# --- scenes, parameters copied from plan 744-764 ------------------------------------------------------------------------
Q2 = 1.0 / math.sqrt(2.0)


def mz_chains(d: float = 0.0, length: float = 100.0):
    """S-MZ D1 arms. Normals 45 deg in the xy plane. M_A moved +x by d."""
    n = (Q2, -Q2, 0.0)
    a = [Mirror((length + d, 0.0, 0.0), n), Mirror((length, length, 0.0), n)]
    b = [Mirror((0.0, 0.0, 0.0), n), Mirror((0.0, length, 0.0), n)]
    return a, b


def mich_chains(m1_y: float = 100.0, m2_z: float = 100.0, tilt_rad: float = 0.0, tilt_axis=(1.0, 0.0, 0.0)):
    """S-Mich output arms to D(0,-50,0). M1 tilted by tilt_rad about tilt_axis through its vertex."""
    bs_n = (0.0, -Q2, Q2)
    n1 = rot(tilt_axis, tilt_rad) @ np.array([0.0, -1.0, 0.0])
    a = [Mirror((0.0, 0.0, 0.0), bs_n), Mirror((0.0, m1_y, 0.0), tuple(n1))]
    b = [Mirror((0.0, 0.0, m2_z), (0.0, 0.0, -1.0)), Mirror((0.0, 0.0, 0.0), bs_n)]
    return a, b


def s_s(u_or_d: float, a: float = 0.2, f: float = 100.0, w: float = 2.0, lam: float = LAM_G, half=None, n=128, m=None):
    """S-S: S-MZ with the common collimator, M_A +x by d (plan 755). u_or_d is u = a d / (lambda f)."""
    u = u_or_d
    d = u * lam * f / a if u else 0.0
    half = half if half is not None else (9.5 if a >= 1.0 else 8.0)
    m = m or max(25, int(math.ceil(18.0 * math.sqrt(max(u, 0.04)))) * 2 + 1)
    ca, cb = mz_chains(d)
    d_point = (150.0, 100.0, 0.0)
    ex = np.array([0.0, 1.0, 0.0])
    ey = np.array([0.0, 0.0, 1.0])
    P, _, _ = detector_points(d_point, ex, ey, half, half, n, n)
    det = {"P": P, "ex": ex, "ey": ey, "nd": np.array([-1.0, 0.0, 0.0])}
    ia, ib, mu = collimated_maps(
        ca, cb, (-50.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0), (0, 0, 1), f, a, a, m, 3, w, det, sigma=np.array([1.0 / lam])
    )
    o = math.exp(-(d**2) / (2 * w**2))
    return {
        "u": u,
        "d_um": d * 1e3,
        "V_area": v_area(ia, ib, mu, o),
        "V_area_no_O": v_area(ia, ib, mu),
        "V_center": float(v_pixel(ia, ib, mu)[n // 2, n // 2]),
        "O": o,
        "M": m,
        "S_over_w": a * 2.0 / w,
        "sinc": abs(float(np.sinc(u))),
    }


def s_ev_prime(opd: float = 19.2, a: float = 1.0, f: float = 100.0, w: float = 0.4, half: float = 2.6, n=128, m=121):
    """S-EV': Michelson + collimator f = 100, M1 +y by OPD/2, a x (a/200) emitter, Gaussian w. opd = 0 is S-W'."""
    lam = LAM_G
    ca, cb = mich_chains(m1_y=100.0 + opd / 2.0)
    d_point = (0.0, -50.0, 0.0)
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 0.0, 1.0])
    P, _, _ = detector_points(d_point, ex, ey, half, half, n, n)
    det = {"P": P, "ex": ex, "ey": ey, "nd": np.array([0.0, 1.0, 0.0])}
    ia, ib, mu = collimated_maps(
        ca, cb, (0.0, 0.0, -50.0), (0, 0, 1), (1, 0, 0), (0, 1, 0), f, a, a / 200.0, m, 1, w, det,
        sigma=np.array([1.0 / lam]),
    )  # fmt: skip
    i = intensity_from(ia, ib, mu)
    v = v_pixel(ia, ib, mu)
    return {
        "V_area": v_area(ia, ib, mu),
        "V_center": float(v[n // 2, n // 2]),
        "V_iweighted": float((v * i).sum() / i.sum()),
        "I_peak_over_mean": float(i.max() / i.mean()),
        "maps": (ia, ib, mu, i),
    }


def phase_only_v(opd: float, a: float, f: float, lam: float = LAM_G, m: int = 20001) -> float:
    x = midpoints(a, m)
    return float(np.abs(np.exp(1j * 2 * np.pi / lam * opd * np.cos(x / f)).mean()))


def fresnel_v(phi_edge: float, m: int = 20001) -> float:
    """|(1/2)int_-1^1 exp(i phi t^2) dt|: the even-phase visibility against the edge phase."""
    t = (np.arange(m) + 0.5) / m * 2.0 - 1.0
    return float(np.abs(np.exp(1j * phi_edge * t * t).mean()))


def gamma_temporal(delta_mm, lam0: float = LAM_G, fwhm: float = 30e-6, n: int = 2001, glass_l: float = 0.0):
    """Dense FT: gamma(Delta) of a Gaussian line with an optional N-BK7 path (n - 1) L in the other arm."""
    sig, w = spectrum_gaussian(lam0, fwhm, n)
    glass = (nbk7(1.0 / sig) - 1.0) * glass_l
    delta_mm = np.atleast_1d(delta_mm)
    out = np.empty(delta_mm.size, dtype=complex)
    for i, dd in enumerate(delta_mm):
        out[i] = (w * np.exp(-2j * np.pi * sig * (dd - glass))).sum()
    return out


def group_opd(lam0: float, glass_l: float) -> float:
    s0 = 1.0 / lam0
    h = 1e-3 * s0
    f = lambda s: s * (nbk7(1.0 / s) - 1.0) * glass_l  # noqa: E731
    return float((f(s0 + h) - f(s0 - h)) / (2 * h))


def s_ts_table():
    """Plan 673-683 table from its own integral. A check of this file against printed values (non-exclusive)."""
    a, f = 0.2, 100.0
    sig, w = spectrum_gaussian(LAM_G, 30e-6, 2001)
    x = midpoints(a, 2001)
    alpha = x / f
    rows = {}
    for d_um in (0, 66, 133, 265, 400, 663, 1391):
        row = {}
        for delta_um in (0, 2, 4, 8, 16):
            dd, de = d_um * 1e-3, delta_um * 1e-3
            val = 0j
            for s, ws in zip(sig, w, strict=True):
                val += ws * np.exp(2j * np.pi * s * (de * np.cos(alpha) + dd * np.sin(alpha))).mean()
            row[str(delta_um)] = round(abs(val), 4)
        rows[str(d_um)] = row
    return rows


def s_li_reference(n: int = 256, half: float = 0.15, m: int = 36):
    """S-LI: 1:1 imaging of 0.1 x 0.1 mm through the common lens f = 200, both arms balanced. Plan 764."""
    lam = LAM_G
    theta = 0.01
    w_local = lam / (math.pi * theta)
    xs = (np.arange(n) - n / 2 + 0.5) * (2 * half / n)
    em = midpoints(0.1, m)
    # one axis first: the image is separable
    prof = np.exp(-2.0 * (xs[None, :] - em[:, None]) ** 2 / w_local**2).mean(axis=0)
    from math import erf

    a = 0.1
    analytic = np.array(
        [erf(math.sqrt(2) * (x + a / 2) / w_local) - erf(math.sqrt(2) * (x - a / 2) / w_local) for x in xs]
    )
    analytic *= w_local * math.sqrt(math.pi / 2) / (2 * a)
    i2d = np.outer(prof, prof)
    point = np.outer(np.exp(-2 * xs**2 / w_local**2), np.exp(-2 * xs**2 / w_local**2))
    # preview as a single centre emitter, with the same total power
    point_scaled = point * i2d.sum() / point.sum()
    return {
        "w_local_um": w_local * 1e3,
        "profile_rel_max_err_vs_analytic": float(np.abs(prof - analytic).max() / prof.max()),
        "V_area": 1.0,
        "V_pixel": 1.0,
        "peak_I_rect_over_point": float(prof.max() ** 2),
        "centre_emitter_vs_rect_relL2_same_power": float(np.linalg.norm(point_scaled - i2d) / np.linalg.norm(i2d)),
        "i2d": i2d,
        "xs": xs,
    }


def walk_rel_l2(s_over_w: float, n: int = 1024, m: int = 401) -> dict:
    """Centre-emitter Gaussian against rect(S) convolved with a Gaussian of the same w, along the walk axis only.

    The rel L2 of the 2-D intensity equals this 1-D ratio when the other axis does not walk, with both images scaled to
    the same power: a preview that keeps power but has no walk.
    """
    w = 1.0
    s = s_over_w * w
    half = s / 2.0 + 4.0 * w
    x = (np.arange(n) + 0.5) / n * 2 * half - half
    c = midpoints(s, m)
    truth = np.exp(-2.0 * (x[None, :] - c[:, None]) ** 2 / w**2).mean(axis=0)
    point = np.exp(-2.0 * x**2 / w**2)
    point = point * truth.sum() / point.sum()
    return {"S_over_w": s_over_w, "rel_l2": float(np.linalg.norm(point - truth) / np.linalg.norm(truth))}


def gaussian_beam(w0: float, lam: float, z: float, r2: np.ndarray) -> np.ndarray:
    """Exact paraxial TEM00 at z from the waist with the sign exp(+i omega t - i k z). Phase kept in full."""
    zr = math.pi * w0**2 / lam
    q = z + 1j * zr
    return (1j * zr / q) * np.exp(-1j * (2 * math.pi / lam) * (z + r2 / (2.0 * q)))


def main() -> None:
    out: dict = {}
    # S-S near (a = 0.2) and far (a = 1), half-integer and small u, including outside the lane's gate if it only used a few
    out["S-S"] = {}
    for a, us in ((0.2, (0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 3.5, 5.5)), (1.0, (0.5, 2.5, 5.5, 10.5))):
        for u in us:
            r = s_s(u, a=a, n=96)
            out["S-S"][f"a={a},u={u}"] = {k: round(v, 5) for k, v in r.items()}
    # S-EV', S-W'
    ev = s_ev_prime()
    wp = s_ev_prime(opd=0.0)
    out["S-EV'"] = {k: round(v, 5) for k, v in ev.items() if k != "maps"}
    out["S-EV'"]["phase_only"] = round(phase_only_v(19.2, 1.0, 100.0), 5)
    out["S-W'"] = {k: round(v, 5) for k, v in wp.items() if k != "maps"}
    out["S-EV"] = {"phase_only": round(phase_only_v(1.2, 2.0, 50.0), 5)}
    # temporal
    d = np.array([0.0, 2e-3, 4e-3, 8e-3, 16e-3, 24e-3])
    out["S-T"] = {
        "|gamma| at Delta um": dict(
            zip((d * 1e3).round(1).astype(str).tolist(), np.abs(gamma_temporal(d)).round(4).tolist(), strict=True)
        )
    }
    # dispersion
    out["S-D"] = {}
    for gl in (1.0, 2.0, 5.0, 10.0):
        dp = group_opd(LAM_G, gl)
        scan = dp + np.linspace(-0.6, 0.6, 2401) * (1 + gl / 2)  # wide enough to contain the moved peak
        g = np.abs(gamma_temporal(scan, glass_l=gl))
        out["S-D"][f"L={gl}"] = {
            "D_peak_um": round(float(dp * 1e3), 3),
            "V_peak_at_group_opd": round(float(np.abs(gamma_temporal(dp, glass_l=gl))[0]), 4),
            "V_peak_max": round(float(g.max()), 4),
            "peak_offset_um": round(float((scan[np.argmax(g)] - dp) * 1e3), 3),
        }
    out["S-TS_table"] = s_ts_table()
    li = s_li_reference()
    out["S-LI"] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in li.items() if k not in ("i2d", "xs")}
    out["walk"] = [walk_rel_l2(x) for x in (0.2, 0.5, 1.0, 2.0, 5.0, 10.0)]
    out["fresnel_v"] = {str(p): round(fresnel_v(p), 4) for p in (0.25, 0.5, 1.0, 1.5, 2.0, 2.845, 4.0, 6.0, 10.0)}
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
