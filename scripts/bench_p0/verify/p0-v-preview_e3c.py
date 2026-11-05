# ruff: noqa: E501
"""p0-v-preview E3 checks C: the badge "대략" and T0's other limits, outside the lane's ``checked_range``.

- ``tele``: a small-waist laser through a telescope. Rays leave the waist parallel, so A != 1 in the ABCD sense; the true
  ratio is |B| lambda / (pi w0^2 |A|), the lane's trigger lambda L / (pi w^2). Reference: exact Gaussian q (closed form).
- ``free``: the trigger in free space, against the same closed form.
- ``oblique``: T0 and T1 on a tilted or decentred ideal lens past 2-10 deg, 0.1-5 mm, against the stigmatic sphere of the
  authoritative ray model (plan 197): every ray through the lens passes one image point, so the wavefront is that sphere.
- ``clip``: a hard edge on one arm: T0 has no diffraction and no badge for it.
- ``alias``: tilt past the detector's Nyquist.
- ``fold``: 4f in one arm with an extended emitter: arm A is inverted, so u(P) grows across the beam, against the coarse
  129-node map of the sinc.
- ``sli``: S-LI's intensity against rect convolved with the point image.
- ``fit``: T0's OPL fit residual past FIT_RMS_WAVES: is anything shown?
- ``focus``: a detector at a real lens's focus: T0 refuses, what does T1 cost?
- ``det``: T0 at a 1024² detector.

Re-run: uv run python scripts/bench_p0/verify/p0-v-preview_e3c.py --short <name>
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))

import common  # noqa: E402
import e3_preview as e3  # noqa: E402
import numpy as np  # noqa: E402
from proto import metrics as mt  # noqa: E402
from proto.scene_path import resolved  # noqa: E402

from tests.data.bench_scenes import (  # noqa: E402
    Arm,
    Detector,
    Part,
    Scene,
    Source,
    e1g_pair,
    s_d,
    s_l,
    s_l_al,
    s_li,
    s_mich_l,
    s_ml,
    s_s,
    s_t,
)

_spec = importlib.util.spec_from_file_location("v_ref", Path(__file__).with_name("p0-v-preview_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["v_ref"] = ref
_spec.loader.exec_module(ref)

X, Y, Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


def timed(fn, scene):
    start = time.perf_counter()
    p = fn(scene)
    return p, 1e3 * (time.perf_counter() - start)


def beam_w_from_map(intensity, det) -> float:
    """1/e² radius from the second moment of one arm's map, mean of the two axes."""
    xs, ys = det.axes_xy()
    total = float(intensity.sum())
    out = []
    for axis, c in ((0, xs), (1, ys)):
        prof = intensity.sum(axis=axis)
        mean = float(prof @ c) / total
        out.append(2.0 * math.sqrt(float(prof @ (c - mean) ** 2) / total))
    return float(np.mean(out))


# --- exact Gaussian through ABCD -----------------------------------------------------------------------------------------
def abcd_w(w0: float, lam: float, elements) -> tuple[float, float, float]:
    """w at the end of [('d', L) | ('f', f)], with the rays' A and B. Laser waist at the start."""
    m = np.eye(2)
    for kind, v in elements:
        step = np.array([[1.0, v], [0.0, 1.0]]) if kind == "d" else np.array([[1.0, 0.0], [-1.0 / v, 1.0]])
        m = step @ m
    a, b = m[0, 0], m[0, 1]
    zr = math.pi * w0 * w0 / lam
    return w0 * math.sqrt(a * a + (b / zr) ** 2), float(a), float(b)


def tele_scene(w0: float, l1: float, f1: float, f2: float, l2: float, half: float, wl: float = 0.6328) -> Scene:
    """Laser waist, L1 free, two ideal lenses f1 + f2 apart on the axis, then a Michelson 50 mm later, D 50 mm after BS."""
    z_bs = 0.0
    z_l2 = z_bs - 50.0
    z_l1 = z_l2 - (f1 + f2)
    z_w = z_l1 - l1
    n_bs = (0.0, -math.sqrt(0.5), math.sqrt(0.5))
    parts = (
        Part("T1", "lens_ideal", (0.0, 0.0, z_l1), Z, 50.0, {"f_mm": f1}),
        Part("T2", "lens_ideal", (0.0, 0.0, z_l2), Z, 50.0, {"f_mm": f2}),
        Part("BS", "splitter", (0.0, 0.0, 0.0), n_bs, 60.0, {"R": 0.5}),
        Part("M1", "mirror", (0.0, 100.0, 0.0), (0.0, -1.0, 0.0), 50.0),
        Part("M2", "mirror", (0.0, 0.0, 100.0), (0.0, 0.0, -1.0), 50.0),
    )
    src = Source("laser", (0.0, 0.0, z_w), Z, X, wl, w0)
    det = Detector("D", (0.0, -l2, 0.0), Y, X, half, 256)
    head = ("T1:P", "T2:P")
    arms = (
        Arm("D", ("BS:R", "M1:R", "BS:T", "D"), (*head, "BS:R", "M1:R", "BS:T", "D")),
        Arm("D", ("BS:T", "M2:R", "BS:R", "D"), (*head, "BS:T", "M2:R", "BS:R", "D")),
    )
    return Scene("tele", {}, parts, src, (det,), 256, arms, ("mutual",))


def run_tele():
    rows = []
    wl = 0.6328
    lam = wl * 1e-3
    cases = [
        # (w0, L1 before the telescope, f1, f2)
        (0.2, 100.0, 20.0, 100.0),
        (0.2, 300.0, 20.0, 100.0),
        (0.2, 600.0, 20.0, 100.0),
        (0.1, 100.0, 20.0, 100.0),
        (0.1, 300.0, 20.0, 100.0),
        (0.5, 300.0, 20.0, 100.0),
        (0.5, 1000.0, 20.0, 100.0),
    ]
    for w0, l1, f1, f2 in cases:
        l2 = 50.0
        after = 50.0 + 200.0 + l2  # T2 -> BS -> mirror -> BS -> D
        els = [("d", l1), ("f", f1), ("d", f1 + f2), ("f", f2), ("d", after)]
        w_true, a, b = abcd_w(w0, lam, els)
        w_rays = w0 * abs(a)
        half = max(3.5 * max(w_true, w_rays), 2.0)
        scene = resolved(tele_scene(w0, l1, f1, f2, l2, half, wl))
        total_l = l1 + f1 + f2 + after
        row = {
            "w0": w0, "L1": l1, "M": f2 / f1, "w_true_mm": round(w_true, 3), "w_rays_mm": round(w_rays, 3),
            "ratio_true": round(abs(b) * lam / (math.pi * w0 * w0 * abs(a)), 3),
            "lane_trigger_expect": round(lam * total_l / (math.pi * w_rays * w_rays), 3),
        }  # fmt: skip
        det = e3.scene_detector(scene)
        for tier, fn in e3.TIERS:
            p, ms = timed(fn, scene)
            if isinstance(p, e3.Refused):
                row[tier] = f"refused {p.code}"
                continue
            ia = p.arm_intensity[0]
            row[f"w_{tier}"] = round(beam_w_from_map(ia, det), 3)
            row[f"badges_{tier}"] = list(p.badges)
            row[f"geometric_{tier}"] = round(p.geometric, 3)
            xs, ys = det.axes_xy()
            xx, yy = np.meshgrid(xs, ys)
            exact = np.exp(-2.0 * (xx**2 + yy**2) / w_true**2)
            row[f"intensity_relL2_{tier}"] = round(
                float(np.linalg.norm(ia / ia.sum() - exact / exact.sum()) / np.linalg.norm(exact / exact.sum())), 3
            )
        rows.append(row)
    return rows


def run_free():
    """The trigger in free space: S-Mich-L's arms, exact w(z) against T0's w0, past the lane's w0 grid."""
    rows = []
    for w0 in (2.0, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.2, 0.1):
        base = s_mich_l(1.0)
        half = max(3.5 * w0 * math.sqrt(1.0 + (350.0 * 0.6328e-3 / (math.pi * w0 * w0)) ** 2), 2.0)
        scene = resolved(
            replace(base, source=replace(base.source, w_mm=w0), detectors=(replace(base.detector, half_width_mm=half),))
        )
        det = e3.scene_detector(scene)
        xs, ys = det.axes_xy()
        xx, yy = np.meshgrid(xs, ys)
        # arm M1: 50 + 100 + 150 = 300 from the waist; exact closed form
        zr = math.pi * w0 * w0 / 0.6328e-3
        wz = w0 * math.sqrt(1.0 + (300.0 / zr) ** 2)
        exact = np.exp(-2.0 * (xx**2 + yy**2) / wz**2)
        t0, _ = timed(e3.preview_t0, scene)
        t1, _ = timed(e3.preview_t1, scene)
        row = {
            "w0": w0,
            "L_over_zR_300": round(300.0 / zr, 3),
            "geometric": round(t0.geometric, 3),
            "badges_T0": list(t0.badges),
        }
        for tier, p in (("T0", t0), ("T1", t1)):
            p.arm_intensity[0]
            # second arm is tilted: compare the arm that is not (M2) would change nothing; the tilted arm walks 0.3 mm
            m2 = p.arm_intensity[1]
            row[f"relL2_exact_{tier}"] = round(
                float(np.linalg.norm(m2 / m2.sum() - exact / exact.sum()) / np.linalg.norm(exact / exact.sum())), 4
            )
            row[f"w_{tier}"] = round(beam_w_from_map(m2, det), 3)
        row["w_exact"] = round(wz, 3)
        rows.append(row)
    return rows


# --- oblique ideal lens ------------------------------------------------------------------------------------------------
def oblique_cases():
    """(label, scene, h, theta): lane's own scene builders past its range. ``e1g_pair`` is its AC-62 pair, f = 1000."""
    rows = []
    for h in (0.001, 0.1, 5.0, 10.0, 20.0):
        rows.append((f"pair decentre h={h}", e1g_pair(h), h, 0.0))
    for t in (0.01, 2.0, 10.0, 20.0, 30.0):
        rows.append((f"pair tilt {t} deg", e3.tilted_pair(t), 0.0, math.radians(t)))
    for t in (0.01, 2.0, 10.0, 20.0, 30.0):
        rows.append((f"collimator tilt {t} deg", e3.tilted_collimator(t), 0.0, math.radians(t)))
    for h in (0.001, 1.0, 5.0, 10.0):
        rows.append((f"collimator decentre h={h}", e3.decentred_collimator(h), h, 0.0))
    return rows


def run_oblique(first: int = 0, last: int = 99):
    rows = []
    for label, sc, _h, _theta in oblique_cases()[first:last]:
        scene = resolved(sc)
        t0 = e3.preview_t0(scene)
        t1 = e3.preview_t1(scene)
        row = {"case": label}
        for tier, p in (("T0", t0), ("T1", t1)):
            if isinstance(p, e3.Refused):
                row[tier] = f"refused {p.code}: {p.reason}"[:120]
            else:
                ia, ib = p.arm_intensity
                row[f"badges_{tier}"] = list(p.badges)
                row[f"warn_{tier}"] = list(p.warnings)
                row[f"fringe_px_{tier}"] = None
        if not isinstance(t0, e3.Refused) and not isinstance(t1, e3.Refused):
            row.update({k: round(v, 5) for k, v in e3.phase_compare(t0, t1).items()})
            row["fit_rms"] = round(t0.fit_rms_waves, 6)
        rows.append(row)
    return rows


def plane_in_tilted_lens_reference():
    """Own check of the stigmatic claim against a direct integration of the lens rule t' = t - h/f, then Malus.

    Local frame of a lens tilted by theta about y: a parallel beam at local slope t0 = tan(theta). Each ray leaves the
    lens at height h with slope t0 - h/f and crosses local z = f at x = h + f (t0 - h/f) = f t0: one point. OPL along
    each ray to a far plane from Malus: the wavefront is the sphere about that point. Returned: the sphere's phase
    against the exact integral of the direction field over the beam, in waves.
    """
    lam = 0.53e-3
    out = []
    for f, theta_deg, half in (
        (100.0, 10.0, 2.0),
        (100.0, 20.0, 2.0),
        (100.0, 30.0, 2.0),
        (50.0, 20.0, 4.0),
        (1000.0, 30.0, 5.0),
    ):
        t0 = math.tan(math.radians(theta_deg))
        h = np.linspace(-half, half, 4001)
        slope = t0 - h / f
        # plane just behind the lens, local z = 0: a wavefront through the chief point has dW/dh = n.d = sin(angle)
        d_x = slope / np.sqrt(1.0 + slope**2)
        w_int = np.concatenate([[0.0], np.cumsum(0.5 * (d_x[1:] + d_x[:-1]) * np.diff(h))])
        w_int -= w_int[h.size // 2]
        focus = np.array([f * t0, f])
        r = np.hypot(h - focus[0], focus[1])
        w_sphere = -(r - r[h.size // 2])
        out.append(
            {
                "f": f, "theta_deg": theta_deg, "half_mm": half,
                "max_diff_waves_directions_vs_sphere": round(float(np.max(np.abs(w_int - w_sphere))) / lam, 5),
            }
        )  # fmt: skip
    return out


# --- clip ----------------------------------------------------------------------------------------------------------------
def run_clip():
    rows = []
    for w_scene, radius in ((s_t(2.0), 3.0), (s_t(2.0), 2.0), (s_t(2.0), 1.0), (s_t(2.0), 0.5)):
        scene = resolved(e3._part_changed(w_scene, "M2", radius_mm=radius))
        t0, t1 = e3.preview_t0(scene), e3.preview_t1(scene)
        row = {"M2 radius": radius, "w": 2.0}
        for tier, p in (("T0", t0), ("T1", t1)):
            if isinstance(p, e3.Refused):
                row[tier] = f"refused {p.code}"
                continue
            row[f"power_arm2_{tier}"] = round(float(p.arm_intensity[1].sum()), 1)
            row[f"badges_{tier}"] = list(p.badges)
        if not isinstance(t0, e3.Refused) and not isinstance(t1, e3.Refused):
            row["arm2_relL2_T0_vs_T1"] = round(mt.rel_l2(t0.arm_intensity[1], t1.arm_intensity[1]), 4)
            row["intensity_relL2_T0_vs_T1"] = round(mt.rel_l2(t0.intensity, t1.intensity), 4)
            row["geometric"] = round(t0.geometric, 4)
        rows.append(row)
    return rows


# --- aliasing --------------------------------------------------------------------------------------------------------------
def run_alias():
    rows = []
    for alpha in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
        base = s_mich_l(1.0)
        parts = tuple(
            replace(q, normal=(0.0, -math.cos(alpha * 1e-3), -math.sin(alpha * 1e-3))) if q.id == "M1" else q
            for q in base.parts
        )
        scene = resolved(replace(base, parts=parts))
        det = e3.scene_detector(scene)
        period = 0.6328 / (2.0 * math.sin(alpha * 1e-3))
        row = {"alpha_mrad": alpha, "period_um": round(period, 2), "px_per_fringe": round(period / (det.dx * 1e3), 2)}
        for tier, fn in e3.TIERS:
            p = fn(scene)
            if isinstance(p, e3.Refused):
                row[tier] = f"refused {p.code}: {p.reason}"[:140]
                continue
            row[f"badges_{tier}"] = list(p.badges)
            row[f"warnings_{tier}"] = list(p.warnings)
            ia, ib = p.arm_intensity
            try:
                row[f"read_period_um_{tier}"] = round(
                    mt.fringe_period(p.intensity, det.dx, det.dy, ia + ib).period_um, 2
                )
            except mt.FringeNotFound:
                row[f"read_period_um_{tier}"] = None
        rows.append(row)
    return rows


# --- fold: inverted arm with an extended emitter --------------------------------------------------------------------------
def fold_scene(a: float, f4: float = 25.0):
    """S-S (d = 0) with two ideal lenses f4 in 4f on the A arm's +y section, so arm A is inverted."""
    base = s_s(0.0, True)
    src = replace(base.source, emitter_mm=(a, a))
    a_arm = next(arm for arm in base.arms_at("D1") if "M_A:R" in arm.path)
    b_arm = next(arm for arm in base.arms_at("D1") if "M_B:R" in arm.path)
    l1 = Part("F1", "lens_ideal", (100.0, 50.0 - 2.0 * f4 + f4, 0.0), Y, 19.0, {"f_mm": f4})
    l2 = Part("F2", "lens_ideal", (100.0, 50.0 + f4, 0.0), Y, 19.0, {"f_mm": f4})
    path = (*a_arm.path[:3], "F1:P", "F2:P", *a_arm.path[3:])
    return replace(
        base,
        parts=(*base.parts, l1, l2),
        source=src,
        arms=(Arm("D1", a_arm.signature, path), b_arm),
        detectors=base.detectors[:1],
    )


def fold_truth(a: float, det_pts, w: float = 2.0, m: int = 161, f: float = 100.0, lam: float = ref.LAM_G):
    """Arm B: plane wave direction (alpha). Arm A: inverted about the axis through the relay: at the detector the phase
    difference is k (2 alpha . r) up to a constant and a term of order alpha^2 x 4 f4, the envelopes walk apart."""
    xs = det_pts["xi"]
    ys = det_pts["eta"]
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    em = ref.midpoints(a, m)
    sig = 1.0 / lam
    k = 2.0 * np.pi * sig
    # per axis factorised: exp(i k 2 alpha_x x) over the emitter in x and y; envelope walk neglected when S << w
    mu_x = np.exp(2j * k * np.outer(xs, em / f)).mean(axis=1)
    mu_y = np.exp(2j * k * np.outer(ys, em / f)).mean(axis=1)
    return np.abs(np.outer(mu_y, mu_x)), np.exp(-2.0 * (xx**2 + yy**2) / w**2)


def run_fold():
    rows = []
    for a in (0.02, 0.05, 0.2, 1.0):
        scene = resolved(fold_scene(a))
        det = e3.scene_detector(scene)
        xs, ys = det.axes_xy()
        v_true, envelope = fold_truth(a, {"xi": xs, "eta": ys})
        v_area_true = float((v_true * envelope).sum() / envelope.sum()) if False else None
        # area V is the signed sum: phase factor kept
        em = ref.midpoints(a, 161)
        k = 2.0 * np.pi / ref.LAM_G
        mu_x = np.exp(2j * k * np.outer(xs, em / 100.0)).mean(axis=1)
        mu_y = np.exp(2j * k * np.outer(ys, em / 100.0)).mean(axis=1)
        v_area_true = float(np.abs((np.outer(mu_y, mu_x) * envelope).sum()) / envelope.sum())
        row = {
            "a_mm": a,
            "det_half": det.dx * det.nx / 2,
            "coarse_node_um": round(2 * 9.5 / 128 * 1e3, 1),
            "u_per_mm": round(a * 2.0 / (ref.LAM_G * 100.0), 2),
            "V_area_ref": round(v_area_true, 4),
        }
        lit = envelope >= 0.1 * envelope.max()
        for tier, fn in e3.TIERS:
            p = fn(scene)
            if isinstance(p, e3.Refused):
                row[tier] = f"refused {p.code}: {p.reason}"[:100]
                continue
            ia, ib = p.arm_intensity
            v = mt.v_map_from_mutual(p.mutual, ia, ib)
            row[f"V_area_{tier}"] = round(mt.v_mutual(p.mutual, ia, ib), 4)
            row[f"pixel_max_err_{tier}"] = round(float(np.abs(v - v_true)[lit].max()), 3)
            row[f"pixel_mean_err_{tier}"] = round(float(np.abs(v - v_true)[lit].mean()), 4)
            row[f"V_centre_{tier}"] = round(float(v[v.shape[0] // 2, v.shape[1] // 2]), 3)
            row[f"badges_{tier}"] = list(p.badges)
        rows.append(row)
    return rows


# --- S-LI intensity -----------------------------------------------------------------------------------------------------
def run_sli():
    scene = resolved(s_li())
    det = e3.scene_detector(scene)
    xs, ys = det.axes_xy()
    lam = ref.LAM_G
    w_local = lam / (math.pi * 0.01)
    em = ref.midpoints(0.1, 72)
    px = np.exp(-2.0 * (xs[None, :] - em[:, None]) ** 2 / w_local**2).mean(axis=0)
    py = np.exp(-2.0 * (ys[None, :] - em[:, None]) ** 2 / w_local**2).mean(axis=0)
    truth = np.outer(py, px)
    p, ms = timed(e3.preview_t1, scene)
    i = p.intensity
    return {
        "T1_badges": list(p.badges),
        "T1_warnings": list(p.warnings),
        "ms_one_thread": round(ms),
        "peak_ratio_preview_over_truth_same_power": round(float((i / i.sum()).max() / (truth / truth.sum()).max()), 2),
        "intensity_relL2_same_power": round(
            float(np.linalg.norm(i / i.sum() - truth / truth.sum()) / np.linalg.norm(truth / truth.sum())), 3
        ),
        "spot_w_T1_um": round(1e3 * beam_w_from_map(i, det), 2),
        "truth_full_width_mm": 0.1,
        "t0": getattr(e3.preview_t0(scene), "code", "answered"),
    }


# --- T0's fit residual ------------------------------------------------------------------------------------------------
def run_fit():
    eb = importlib.util.spec_from_file_location("v_e3b", Path(__file__).with_name("p0-v-preview_e3b.py"))
    b = importlib.util.module_from_spec(eb)
    sys.modules["v_e3b"] = b
    eb.loader.exec_module(b)
    rows = []
    for w in (1.0, 1.5, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8):
        base = s_l()
        half = max(3.0, 3.5 * w)
        scene = resolved(
            replace(
                base,
                source=replace(base.source, w_mm=w),
                detectors=tuple(replace(d, half_width_mm=half, n_px=256) for d in base.detectors),
                parts=tuple(
                    replace(q, radius_mm=25.0) if q.id in ("BS1", "BS2", "M_A", "M_B") else q for q in base.parts
                ),
            )
        )
        row = {"w0": w, "V_own_rays": round(b.own_v_sl(w), 4)}
        t0, ms = timed(e3.preview_t0, scene)
        if isinstance(t0, e3.Refused):
            row["T0"] = f"refused {t0.code}: {t0.reason}"[:90]
        else:
            row.update(
                V_T0=round(mt.v_mutual(t0.mutual, *t0.arm_intensity), 4),
                fit_rms=round(t0.fit_rms_waves, 4),
                degree=t0.degree,
                badges=list(t0.badges),
                ms=round(ms),
            )
        rows.append(row)
    # the plan's non-gating stress and the two other lens scenes, for the record
    for label, sc, target in (
        ("S-L-AL convex facing", s_l_al(convex_facing=True), 0.8108),
        ("S-L-AL", s_l_al(), 1.0),
        ("S-ML", s_ml(), 0.9988),
    ):
        scene = resolved(sc)
        t0, ms = timed(e3.preview_t0, scene)
        row = {"case": label, "target": target}
        if isinstance(t0, e3.Refused):
            row["T0"] = f"refused {t0.code}: {t0.reason}"[:90]
        else:
            row.update(
                V_T0=round(mt.v_mutual(t0.mutual, *t0.arm_intensity), 4),
                fit_rms=round(t0.fit_rms_waves, 4),
                degree=t0.degree,
                badges=list(t0.badges),
                ms=round(ms),
            )
        rows.append(row)
    return rows


# --- detector at a real lens's focus ---------------------------------------------------------------------------------------
def focus_scene(dz: float = 0.0, half: float = 0.3):
    """S-Mich-L, w0 = 1, LA1131 after the splitter, convex toward the light, detector at the BFL (+ dz): a beam brought to
    a focus on the detector, the plainest thing a user does with a lens."""
    base = s_mich_l(1.0)
    bs = [q for q in base.parts if q.id == "BS"][0]
    n = 1.51509  # N-BK7 at 0.6328 um, for placing the detector only
    r = 1.0 / 0.0388349514563107
    efl = r / (n - 1.0)
    bfl = efl - 5.34 / n
    lens_y = -50.0
    d_y = lens_y - 5.34 - bfl - dz
    lens = Part("L", "lens_zmx", (0.0, lens_y, 0.0), (0.0, -1.0, 0.0), 12.7, {"zmx": "LA1131.zmx"})
    det = Detector("D", (0.0, d_y, 0.0), Y, X, half, 256)
    parts = tuple(replace(q, normal=(0.0, -1.0, 0.0)) if q.id == "M1" else q for q in base.parts) + (lens,)
    arms = (
        Arm("D", ("BS:R", "M1:R", "BS:T", "D"), ("BS:R", "M1:R", "BS:T", "L:P", "D")),
        Arm("D", ("BS:T", "M2:R", "BS:R", "D"), ("BS:T", "M2:R", "BS:R", "L:P", "D")),
    )
    return replace(base, parts=parts, detectors=(det,), arms=arms, source=replace(base.source, w_mm=1.0)), bs


def run_focus():
    rows = []
    for dz, half in ((0.0, 0.3), (5.0, 1.0), (-5.0, 1.0)):
        scene = resolved(focus_scene(dz, half)[0])
        row = {"dz_mm": dz}
        t0, ms0 = timed(e3.preview_t0, scene)
        row["T0"] = (
            f"refused {t0.code}" if isinstance(t0, e3.Refused) else {"badges": list(t0.badges), "ms": round(ms0)}
        )
        for _ in range(2):
            t1, ms1 = timed(e3.preview_t1, scene)
        row["T1_ms_one_thread_second_run"] = round(ms1)
        row["T1_badges"] = getattr(t1, "badges", getattr(t1, "code", None))
        row["T1_field_n"] = getattr(t1, "field_n", None)
        row["T1_warn"] = getattr(t1, "warnings", None)
        rows.append(row)
    return rows


def run_det():
    rows = []
    for n_px in (512, 1024):
        for label, sc in (("S-T a=2", s_t(2.0)), ("S-D L=10", s_d(10.0))):
            scene = resolved(replace(sc, detectors=tuple(replace(d, n_px=n_px) for d in sc.detectors)))
            samples = []
            for _ in range(4):
                _, ms = timed(e3.preview_t0, scene)
                samples.append(ms)
            rows.append({"case": label, "n_px": n_px, "T0_ms_one_thread": [round(s) for s in samples]})
    return rows


def main(argv):
    short = "--short" in argv
    argv = [a for a in argv if a != "--short"]
    what, extra = argv[0], [int(a) for a in argv[1:]]
    table = {
        "tele": run_tele,
        "free": run_free,
        "oblique": run_oblique,
        "sphere": plane_in_tilted_lens_reference,
        "clip": run_clip,
        "alias": run_alias,
        "fold": run_fold,
        "sli": run_sli,
        "fit": run_fit,
        "focus": run_focus,
        "det": run_det,
    }
    with common._thread_limits(1) if short else common.cpu_slots(1):
        out = {what: table[what](*extra)}
    json.dump(
        out, sys.stdout, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    )
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])
