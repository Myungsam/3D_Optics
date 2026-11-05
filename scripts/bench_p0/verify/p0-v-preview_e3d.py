# ruff: noqa: E501
"""p0-v-preview E3 checks D: T0 and T1 on an oblique ideal lens against the stigmatic sphere, and absolute fringe maps.

The authoritative ray model of plan 197: a point (or a collimated beam) through an ideal lens has one image point in
the lens's local frame, 1/z_i = 1/f - 1/|z_o|, y_i = y_o z_i / z_o, so the wave behind it is the sphere about that point
(Malus). Plane mirrors reflect that point. OPD(P) = |P - I_a| - |P - I_b| or the plane-wave limit. Nothing of the lane's
goes into the reference, only its previews are read. Plan 197-203, AC-62. Also: fringe maps of S-T and S-D against the
dense FT of p0-v-preview_ref.py at every pixel, with my own M1 tilt and my own Sellmeier.

Re-run: uv run python scripts/bench_p0/verify/p0-v-preview_e3d.py --short pair|collim|st|sd|defects [first last]
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))

import common  # noqa: E402
import e3_preview as e3  # noqa: E402
import numpy as np  # noqa: E402
from proto.scene_path import resolved  # noqa: E402

from tests.data.bench_scenes import e1g_pair, s_d, s_t  # noqa: E402

_spec = importlib.util.spec_from_file_location("v_ref", Path(__file__).with_name("p0-v-preview_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["v_ref"] = ref
_spec.loader.exec_module(ref)

Q2 = math.sqrt(0.5)


def pixels(scene):
    det = e3.scene_detector(scene)
    xs, ys = det.axes_xy()
    d = scene.detector
    ex = np.asarray(d.u_axis, dtype=float)
    nd = np.asarray(d.normal, dtype=float)
    ey = np.cross(nd, ex)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    return np.asarray(d.position, dtype=float)[None, None, :] + xx[..., None] * ex + yy[..., None] * ey


def mirror_point(p, point, normal):
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    p = np.asarray(p, dtype=float)
    return p - 2.0 * ((p - np.asarray(point, dtype=float)) @ n)[..., None] * n


def compare(preview, delta_mm, lam_mm):
    """Phase of mutual against -2 pi Delta / lam, over the lit pixels, plus the piston. Waves."""
    ia, ib = preview.arm_intensity
    lit = (ia > 0.01 * ia.max()) & (ib > 0.01 * ib.max())
    ratio = preview.mutual * np.exp(2j * np.pi * delta_mm / lam_mm)
    weight = np.sqrt(ia * ib)
    mean = np.angle((weight * ratio)[lit].sum())
    res = np.angle(ratio[lit] * np.exp(-1j * mean))
    return {
        "phase_rms_waves": round(float(np.sqrt((weight[lit] * res**2).sum() / weight[lit].sum())) / (2 * np.pi), 5),
        "phase_max_waves": round(float(np.abs(res).max()) / (2 * np.pi), 4),
        "piston_waves": round(float(mean) / (2 * np.pi), 4),
    }


# --- the AC-62 pair: one arm through a weak lens, the other a plane wave ----------------------------------------------
def pair_delta(pts, f, h, theta, radius_scale=1.0, lam=ref.LAM_R, l0=200.0):
    """Arm A unfolded across BS2; F the image of the incoming parallel beam. Arm B: plane wave along +x, path x + 150."""
    unfolded = mirror_point(pts, (100.0, 100.0, 0.0), (Q2, -Q2, 0.0))
    if theta == 0.0:
        foc = np.array([100.0 + h, 50.0 + f, 0.0])
        c = f
    else:
        d = f / math.cos(theta) * radius_scale
        foc = np.array([100.0, 50.0 + d, 0.0])
        c = d
    dist = np.linalg.norm(unfolded - foc, axis=-1)
    opl_a = l0 + c - dist
    opl_b = 150.0 + pts[..., 0]
    return opl_a - opl_b


def gouy_pair(f, lam=ref.LAM_R, w0=1.0):
    """Own closed form for the piston the pilot gives: arg of (A + B/q0)^-1 per axis, two axes, waist to detector."""
    zr = math.pi * w0**2 / lam
    q0 = 1j * zr
    m_b = np.array([[1.0, 300.0], [0.0, 1.0]])
    m_a = (
        np.array([[1.0, 100.0], [0.0, 1.0]])
        @ np.array([[1.0, 0.0], [-1.0 / f, 1.0]])
        @ np.array([[1.0, 200.0], [0.0, 1.0]])
    )
    psi = [-2.0 * np.angle(m[0, 0] + m[0, 1] / q0) * 0.5 * 2.0 for m in (m_a, m_b)]
    return (psi[0] - psi[1]) / (2.0 * math.pi)


def run_pair(first=0, last=99):
    rows = []
    cases = [("h", h) for h in (0.1, 1.0, 5.0, 10.0)] + [("tilt", t) for t in (2.0, 5.0, 10.0, 20.0, 30.0)]
    for kind, val in cases[first:last]:
        h, theta = (val, 0.0) if kind == "h" else (0.0, math.radians(val))
        scene = resolved(e1g_pair(h) if kind == "h" else e3.tilted_pair(val))
        pts = pixels(scene)
        delta = pair_delta(pts, 1000.0, h, theta)
        row = {"case": f"{kind} {val}", "gouy_own_waves": round(gouy_pair(1000.0), 5)}
        for tier, fn in e3.TIERS:
            p = fn(scene)
            if isinstance(p, e3.Refused):
                row[tier] = f"refused {p.code}"
                continue
            row[tier] = compare(p, delta, ref.LAM_R)
            row[f"badges_{tier}"] = list(p.badges)
            if kind == "tilt":  # a radius of f, not f/cos theta: the estimator must see it
                row[f"{tier}_planted_R_f"] = compare(p, pair_delta(pts, 1000.0, h, theta, math.cos(theta)), ref.LAM_R)[
                    "phase_rms_waves"
                ]
        rows.append(row)
    return rows


# --- a collimator common to both arms: S-T alpha = 2 --------------------------------------------------------------------
def collimator_image(theta: float, h: float, f: float = 100.0):
    """(point I, or None and a direction when the image is at infinity). Lens at (h, 0, -50), emitter at (0, 0, -150)."""
    c = np.array([h, 0.0, -50.0])
    n = np.array([0.0, math.sin(theta), math.cos(theta)])
    ey = np.array([0.0, math.cos(theta), -math.sin(theta)])
    ex = np.array([1.0, 0.0, 0.0])
    rel = np.array([0.0, 0.0, -150.0]) - c
    z_o, x_o, y_o = rel @ n, rel @ ex, rel @ ey
    inv = 1.0 / f + 1.0 / z_o
    if abs(inv) < 1e-12:
        s = np.array([-x_o / abs(z_o), -y_o / abs(z_o), 1.0])  # local slopes after the lens
        d = s[0] * ex + s[1] * ey + s[2] * n
        return None, d / np.linalg.norm(d)
    z_i = 1.0 / inv
    return c + x_o * z_i / z_o * ex + y_o * z_i / z_o * ey + z_i * n, None


def st_chains(alpha_mrad: float, offset_um: float):
    chain_a, chain_b = ref.mich_chains(
        m1_y=100.0 + offset_um * 1e-3, tilt_rad=alpha_mrad * 1e-3, tilt_axis=(1.0, 0.0, 0.0)
    )
    return chain_a, chain_b


def st_delta(pts, theta: float, h: float, alpha_mrad: float = 2.0, offset_um: float = 0.0):
    chain_a, chain_b = st_chains(alpha_mrad, offset_um)
    image, direction = collimator_image(theta, h)
    if image is not None:
        ia, ib = image.copy(), image.copy()
        for m in chain_a:
            ia = mirror_point(ia, m.point, m.normal)
        for m in chain_b:
            ib = mirror_point(ib, m.point, m.normal)
        sign = 1.0 if (np.array([0.0, 0.0, -50.0]) - image)[2] > 0 else -1.0  # virtual image behind the lens: diverging
        return sign * (np.linalg.norm(pts - ia, axis=-1) - np.linalg.norm(pts - ib, axis=-1))
    # plane wave: a mirror chain keeps it; origin at the lens centre
    d = pts[0, 0] * 0 + 1.0
    del d
    c = np.array([h, 0.0, -50.0])
    start = c.copy()
    out = []
    for chain in (chain_a, chain_b):
        p0, t, opl = ref.trace_chain(start, direction, chain, pts.reshape(-1, 3).mean(axis=0), (0.0, 1.0, 0.0))
        out.append(opl + (pts - p0) @ t)
    return out[0] - out[1]


def gamma_map(delta_mm, lam=ref.LAM_G, fwhm=30e-6, n=321):
    sig, w = ref.spectrum_gaussian(lam, fwhm, n)
    out = np.zeros(delta_mm.shape, dtype=complex)
    for s, ws in zip(sig, w, strict=True):
        out += ws * np.exp(-2j * np.pi * s * delta_mm)
    return out


def compare_spectral(preview, delta_mm, stride=8):
    """Mutual against the dense FT of the spectrum at every (thinned) pixel, phase and |gamma|."""
    ia, ib = preview.arm_intensity
    ia, ib = ia[::stride, ::stride], ib[::stride, ::stride]
    mu = preview.mutual[::stride, ::stride]
    g = gamma_map(delta_mm[::stride, ::stride])
    lit = (ia > 0.01 * ia.max()) & (ib > 0.01 * ib.max())
    amp = np.sqrt(ia * ib)
    # both arms have the same splitter product, so c_a c_b* > 0
    scale = np.abs(preview.at[0].coeff * np.conj(preview.at[1].coeff)) / max(
        np.abs(preview.at[0].coeff * np.conj(preview.at[1].coeff)), 1e-30
    )
    v_err = np.abs(np.abs(mu) / np.maximum(amp, 1e-30) - np.abs(g))[lit]
    ratio = mu[lit] * np.conj(g[lit])
    keep = np.abs(g[lit]) > 0.05
    weight = (amp[lit] * np.abs(g[lit]))[keep]
    res = np.angle(ratio[keep])
    return {
        "v_max_err": round(float(v_err.max()), 4),
        "gamma_range": [round(float(np.abs(g[lit]).min()), 3), round(float(np.abs(g[lit]).max()), 3)],
        "phase_rms_waves": round(float(np.sqrt((weight * res**2).sum() / weight.sum())) / (2 * np.pi), 5),
        "scale": round(float(scale), 3),
        "n_px": int(lit.sum()),
    }


def run_collim(first=0, last=99):
    rows = []
    cases = [("tilt", t) for t in (2.0, 5.0, 10.0, 20.0, 30.0)] + [("h", h) for h in (0.1, 0.5, 1.0)]
    for kind, val in cases[first:last]:
        theta, h = (math.radians(val), 0.0) if kind == "tilt" else (0.0, val)
        scene = resolved(e3.tilted_collimator(val) if kind == "tilt" else e3.decentred_collimator(val))
        pts = pixels(scene)
        delta = st_delta(pts, theta, h)
        row = {"case": f"collimator {kind} {val}"}
        for tier, fn in e3.TIERS:
            p = fn(scene)
            if isinstance(p, e3.Refused):
                row[tier] = f"refused {p.code}"
                continue
            row[tier] = compare_spectral(p, delta)
            row[f"badges_{tier}"] = list(p.badges)
        rows.append(row)
    return rows


def run_st():
    rows = []
    for alpha, offset in ((0.5, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 33.0), (2.0, -10.0), (0.0, 3.0)):
        scene = resolved(s_t(alpha, offset))
        pts = pixels(scene)
        delta = st_delta(pts, 0.0, 0.0, alpha, offset)
        row = {"alpha": alpha, "offset_um": offset}
        for tier, fn in e3.TIERS:
            row[tier] = compare_spectral(fn(scene), delta)
        rows.append(row)
    return rows


def run_sd():
    """S-D frames against my own Sellmeier at the chief, with my own group OPD for the mirror's place."""
    rows = []
    for length, offset in (
        (1.0, 0.0),
        (2.0, 0.0),
        (2.0, -15.0),
        (5.0, 0.0),
        (10.0, 0.0),
        (10.0, -30.0),
        (10.0, 60.0),
        (10.0, -120.0),
        (10.0, -213.0),
    ):
        scene = resolved(s_d(length, 0.0, offset))
        m1_offset_mm = scene.part("M1").position[1] - 100.0
        own_peak = ref.group_opd(ref.LAM_G, length)
        row = {
            "L": length,
            "offset_um": offset,
            "scene_d_peak_um": round(scene.targets["delta_peak_um"], 3),
            "own_d_peak_um": round(own_peak * 1e3, 3),
        }
        # OPD M1 arm minus M2 arm: 2 m1_offset - (n - 1) L in the air-plate sense
        v_own = abs(ref.gamma_temporal(2.0 * m1_offset_mm, glass_l=length)[0])
        row["V_own"] = round(float(v_own), 5)
        for tier, fn in e3.TIERS:
            p = fn(scene)
            ia, ib = p.arm_intensity
            row[f"V_{tier}"] = round(float(2.0 * np.abs(p.mutual.sum()) / (ia.sum() + ib.sum())), 5)
        rows.append(row)
    return rows


def run_defects():
    out = []
    # a wrong sign of the path difference must show as a large phase rms
    scene = resolved(s_t(2.0))
    pts = pixels(scene)
    delta = st_delta(pts, 0.0, 0.0, 2.0, 0.0)
    p = e3.preview_t0(scene)
    good, bad = compare_spectral(p, delta), compare_spectral(p, -delta)
    out.append(
        {
            "name": "S-T a=2: my Delta with its sign flipped",
            "real_rms": good["phase_rms_waves"],
            "planted_rms": bad["phase_rms_waves"],
            "tripped": bad["phase_rms_waves"] > 0.05 > good["phase_rms_waves"],
        }
    )
    # the tilt about z instead of x must be seen
    chain_a, chain_b = ref.mich_chains(tilt_rad=2e-3, tilt_axis=(0.0, 0.0, 1.0))
    image_d = np.array([0.0, 0.0, 1.0])
    o = []
    for chain in (chain_a, chain_b):
        p0, t, opl = ref.trace_chain(
            np.array([0.0, 0.0, -50.0]), image_d, chain, pts.reshape(-1, 3).mean(axis=0), (0.0, 1.0, 0.0)
        )
        o.append(opl + (pts - p0) @ t)
    wrong = compare_spectral(p, o[0] - o[1])
    out.append(
        {
            "name": "S-T a=2: my M1 tilted about z, not x",
            "planted_rms": wrong["phase_rms_waves"],
            "tripped": wrong["phase_rms_waves"] > 0.05,
        }
    )
    return out


def main(argv):
    short = "--short" in argv
    argv = [a for a in argv if a != "--short"]
    what, extra = argv[0], [int(a) for a in argv[1:]]
    table = {"pair": run_pair, "collim": run_collim, "st": run_st, "sd": run_sd, "defects": run_defects}
    with common._thread_limits(1) if short else common.cpu_slots(1):
        out = {what: table[what](*extra)}
    json.dump(
        out, sys.stdout, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    )
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])
