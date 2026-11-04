# ruff: noqa: E501
"""p0-v-preview E3 checks A: T1 and T0 (the code under test) against p0-v-preview_ref.py on scenes the lane did not gate.

Rectangular emitters (is the sinc on the right axis?), M² ≠ 1, even OPD, beam walk and pixel V, plus planted defects of
this file's own estimators. Plan lines 291, 407, 744-764.

Re-run: uv run python scripts/bench_p0/verify/p0-v-preview_e3a.py [rect|m2|even|walk|defects|all]
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))

import common  # noqa: E402
import e3_preview as e3  # noqa: E402
import numpy as np  # noqa: E402
from proto import metrics as mt  # noqa: E402
from proto.scene_path import resolved  # noqa: E402
from scipy import special  # noqa: E402

from tests.data.bench_scenes import d_for_u_um, s_ev, s_ev_lowtilt, s_mich_l, s_mz_l, s_s  # noqa: E402

_spec = importlib.util.spec_from_file_location("v_ref", Path(__file__).with_name("p0-v-preview_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["v_ref"] = ref
_spec.loader.exec_module(ref)


def lane_grid_points(scene):
    """Bench points of the preview's pixels, from the lane's axes: reference and preview sample the same places."""
    det = e3.scene_detector(scene)
    xs, ys = det.axes_xy()
    d = scene.detector
    ex = np.asarray(d.u_axis, dtype=float)
    nd = np.asarray(d.normal, dtype=float)
    ey = np.cross(nd, ex)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    pts = np.asarray(d.position, dtype=float)[None, None, :] + xx[..., None] * ex + yy[..., None] * ey
    return {"P": pts, "ex": ex, "ey": ey, "nd": nd}, xs, ys


def thin(det, stride):
    out = dict(det)
    out["P"] = det["P"][::stride, ::stride]
    return out


def preview_numbers(p, scene, stride=1):
    ia, ib = p.arm_intensity
    v = mt.v_map_from_mutual(p.mutual, ia, ib)
    total = ia + ib
    lit = total >= 0.1 * float(total.max())
    return {
        "V_area": e3.preview_v_area(p, scene),
        "V_mean_lit": float((v * total)[lit].sum() / total[lit].sum()),
        "badges": list(p.badges),
        "v": v[::stride, ::stride],
        "total": total[::stride, ::stride],
        "intensity": p.intensity[::stride, ::stride],
    }


def strip(d):
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


# --- A: rectangular emitters on S-S -----------------------------------------------------------------------------------
def rect_scene(u, ax, ay, rot_deg=0.0, far_half=9.5):
    """S-S, emitter (ax, ay) in the source's local x, y; local x is bench +y (the shear axis at D1) when rot_deg = 0."""
    d_um = d_for_u_um(u, 1.0)
    base = s_s(d_um, True)
    r = math.radians(rot_deg)
    x_axis = (0.0, math.cos(r), math.sin(r))
    src = replace(base.source, emitter_mm=(ax, ay), x_axis=x_axis)
    return replace(base, source=src, detectors=tuple(replace(d, half_width_mm=far_half) for d in base.detectors))


def rect_truth(u, ax, ay, rot_deg, det, m=(81, 81)):
    """Own emitter sum: emitter local x along cos(rot) y + sin(rot) z of the bench."""
    d = u * ref.LAM_G * 100.0 / 1.0
    ca, cb = ref.mz_chains(d)
    r = math.radians(rot_deg)
    e1 = np.array([0.0, math.cos(r), math.sin(r)])
    e2 = np.cross(np.array([1.0, 0.0, 0.0]), e1)
    ia, ib, mu = ref.collimated_maps(
        ca,
        cb,
        (-50.0, 0.0, 0.0),
        (1, 0, 0),
        e1,
        e2,
        100.0,
        ax,
        ay,
        m[0],
        m[1],
        2.0,
        det,
        sigma=np.array([1.0 / ref.LAM_G]),
    )
    return ref.v_area(ia, ib, mu, math.exp(-(d**2) / (2 * 2.0**2))), ref.v_pixel(ia, ib, mu), ia + ib


def run_rect():
    rows = []
    cases = [
        (2.5, 1.0, 0.02, 0.0),
        (2.5, 0.02, 1.0, 0.0),
        (1.5, 1.0, 0.02, 30.0),
        (1.5, 0.02, 1.0, 30.0),
        (2.5, 1.0, 1.0, 45.0),
        (1.5, 1.0, 0.5, 60.0),
    ]
    for u, ax, ay, rot in cases:
        scene = resolved(rect_scene(u, ax, ay, rot))
        det, _, _ = lane_grid_points(scene)
        stride = 4
        v_true, vp_true, tot = rect_truth(
            u, ax, ay, rot, thin(det, stride), m=(61 if ax > 0.1 else 3, 61 if ay > 0.1 else 3)
        )
        row = {"u": u, "a": (ax, ay), "rot_deg": rot, "V_area_ref": round(v_true, 4)}
        c = math.cos(math.radians(rot))
        s = math.sin(math.radians(rot))
        row["analytic"] = round(abs(float(np.sinc(u * ax * c) * np.sinc(u * ay * s))), 4)
        row["swapped_axes_would_read"] = round(abs(float(np.sinc(u * ay * c) * np.sinc(u * ax * s))), 4)
        for tier, fn in e3.TIERS:
            p = fn(scene)
            n = preview_numbers(p, scene, stride)
            row[f"V_area_{tier}"] = round(n["V_area"], 4)
            lit = tot >= 0.1 * tot.max()
            row[f"pixel_max_err_{tier}"] = round(float(np.abs(n["v"] - vp_true)[lit].max()), 4)
        rows.append(row)
    return rows


# --- B: M² ------------------------------------------------------------------------------------------------------------
def gsm_v(d_mm: float, w_mm: float, m2: float) -> float:
    """Gaussian Schell-model shear contrast: gamma(d) = exp(-d^2 / (2 s_g^2)), s_g = w / sqrt(M^4 - 1). Area V with O(d)."""
    if m2 == 1.0:
        return 1.0
    s_g = w_mm / math.sqrt(m2**4 - 1.0)
    return math.exp(-(d_mm**2) / (2.0 * s_g**2))


def run_m2():
    """S-Mich-L has fringes, so its V is a lit-pixel mean of the demodulated map; the MZ row has no fringes (no tilt)."""
    rows = []
    for m2 in (1.0, 1.2, 1.5, 2.0):
        for alpha in (0.5, 2.0):
            base = s_mich_l(alpha)
            scene = resolved(replace(base, source=replace(base.source, m2=m2)))
            d_mm = 2.0 * alpha * 1e-3 * 150.0  # the tilted M1 sits 150 mm from D: shear 2 alpha 150 mm there
            row = {"scene": f"S-Mich-L a={alpha}", "m2": m2, "shear_mm": d_mm, "V_gsm": round(gsm_v(d_mm, 2.0, m2), 4)}
            for tier, fn in e3.TIERS:
                p = fn(scene)
                ia, ib = p.arm_intensity
                v = mt.v_map_from_mutual(p.mutual, ia, ib)
                lit = (ia + ib) >= 0.1 * float((ia + ib).max())
                row[f"V_centre_{tier}"] = round(float(v[v.shape[0] // 2, v.shape[1] // 2]), 4)
                row[f"V_lit_max_{tier}"] = round(float(v[lit].max()), 4)
                row[f"badges_{tier}"] = list(p.badges)
                row[f"warnings_{tier}"] = list(p.warnings)
            rows.append(row)
    for m2 in (1.0, 1.5, 2.0):
        for d_um in (500.0, 1000.0, 2000.0):
            base = s_mz_l(1.0)
            n = (math.sqrt(0.5), -math.sqrt(0.5), 0.0)
            parts = []
            for q in base.parts:
                if q.id == "M_A":
                    q = replace(q, position=(100.0 + d_um * 1e-3, 0.0, 0.0))
                if q.id == "M_B":
                    q = replace(q, normal=n)
                parts.append(q)
            scene = resolved(replace(base, parts=tuple(parts), source=replace(base.source, m2=m2)))
            d_mm = d_um * 1e-3
            row = {
                "scene": "S-MZ-L no tilt, M_A +x by d",
                "m2": m2,
                "shear_mm": d_mm,
                "V_gsm": round(gsm_v(d_mm, 2.0, m2), 4),
            }
            for tier, fn in e3.TIERS:
                p = fn(scene)
                row[f"V_{tier}"] = round(mt.v_area(p.mutual, *p.arm_intensity, shear_mm=d_mm, w_mm=2.0), 4)
                row[f"badges_{tier}"] = list(p.badges)
            rows.append(row)
    return rows


# --- C: even OPD ------------------------------------------------------------------------------------------------------
def _fresnel_mean(phi: np.ndarray) -> np.ndarray:
    """(1/2) int_-1^1 exp(-i phi t^2) dt in closed form, phi >= 0: the even-phase emitter integral of one axis."""
    x = np.sqrt(2.0 * np.maximum(phi, 1e-12) / np.pi)
    s, c = special.fresnel(x)
    return (c - 1j * s) / x


def even_v_true(
    opd_mm: float, ax: float, ay: float, f_mm: float, lam: float = ref.LAM_G, fwhm: float = 0.0, ns: int = 241
):
    """|sum_sigma S (1/a)int exp(i 2 pi sigma OPD cos alpha) dx dy|, small-angle in the two axes, no walk."""
    sig, w = ref.spectrum_gaussian(lam, fwhm, ns if fwhm else 1)
    phi = np.pi * sig * opd_mm * 0.25 / f_mm**2
    px = _fresnel_mean(phi * ax * ax) if ax > 0 else 1.0
    py = _fresnel_mean(phi * ay * ay) if ay > 0 else 1.0
    return abs((w * np.exp(2j * np.pi * sig * opd_mm) * px * py).sum())


def even_v_preview(opd_mm: float, lam: float = ref.LAM_G, fwhm: float = 0.0, ns: int = 241) -> float:
    """What a preview with u = 0 can show: the temporal term alone."""
    sig, w = ref.spectrum_gaussian(lam, fwhm, ns if fwhm else 1)
    return abs((w * np.exp(2j * np.pi * sig * opd_mm)).sum())


def run_even():
    out = {"edge_phase_table": [], "tiers": []}
    # lane's two tiers on the plan's own scenes
    for label, sc in (
        ("S-EV'", s_ev_lowtilt()),
        ("S-EV (T1 centre emitter only needs 256)", s_ev()),
        ("S-EV' OPD/4", s_ev_lowtilt(2.4)),
    ):
        scene = resolved(sc)
        row = {"case": label}
        for tier, fn in e3.TIERS:
            p = fn(scene)
            row[tier] = {
                "V_area": round(e3.preview_v_area(p, scene), 4),
                "badges": list(p.badges),
                "geometric": round(p.geometric, 4),
            }
        row["V_ref_phase_only"] = round(
            ref.phase_only_v(
                2 * scene.scan["m1_offset_mm"], scene.source.emitter_mm[0], 100.0 if "S-EV'" in label else 50.0
            ),
            4,
        )
        out["tiers"].append(row)
    # the map: which sources meet it. V_true vs what a u = 0 preview shows, peak of the temporal envelope kept in view.
    for a_axes, f in (
        ((1.0, 1.0), 100.0),
        ((1.0, 1.0), 50.0),
        ((2.0, 2.0), 50.0),
        ((0.2, 0.2), 100.0),
        ((5.0, 5.0), 100.0),
        ((2.0, 0.01), 50.0),
    ):
        for fwhm_nm in (0.0, 0.1, 1.0, 10.0, 30.0):
            fwhm = fwhm_nm * 1e-6
            top = 200.0 if fwhm == 0.0 else min(200.0, 5.0 * 0.8825 * ref.LAM_G**2 / fwhm)
            opds = np.geomspace(0.002, top, 57)
            best = {"err": 0.0}
            first_below_09 = None
            for opd in opds:
                vt = even_v_true(opd, a_axes[0], a_axes[1], f, fwhm=fwhm)
                vp = even_v_preview(opd, fwhm=fwhm)
                err = vp - vt
                if err > best["err"]:
                    best = {
                        "err": round(float(err), 3),
                        "opd_mm": round(float(opd), 3),
                        "V_preview": round(float(vp), 3),
                        "V_true": round(float(vt), 3),
                    }
                if first_below_09 is None and vp > 0.05 and vt / max(vp, 1e-9) < 0.9:
                    first_below_09 = round(float(opd), 3)
            out["edge_phase_table"].append(
                {
                    "a_mm": a_axes,
                    "f_mm": f,
                    "fwhm_nm": fwhm_nm,
                    "worst": best,
                    "opd_where_ratio_below_0.9_mm": first_below_09,
                }
            )
    return out


# --- D: beam walk and pixel V -----------------------------------------------------------------------------------------
def walk_scene(u, a, w):
    """S-S with a smaller Gaussian (w, so theta = w/f): S/w = 2a/w at L = 300, f = 100."""
    d_um = d_for_u_um(u, a)
    base = s_s(d_um, True)
    half = max(9.5, 0.0)
    half = a + 3.0 * w + d_um * 1e-3 + 0.5
    src = replace(base.source, emitter_mm=(a, a), w_mm=w, theta_rad=w / 100.0)
    return replace(base, source=src, detectors=tuple(replace(d, half_width_mm=half) for d in base.detectors))


def run_walk():
    rows = []
    for a, w, u in (
        (0.2, 2.0, 1.5),
        (1.0, 2.0, 1.5),
        (1.0, 1.0, 1.5),
        (1.0, 0.5, 1.5),
        (1.0, 0.4, 1.5),
        (1.0, 2.0, 0.5),
        (1.0, 0.4, 0.5),
        (1.0, 0.4, 2.5),
    ):
        scene = resolved(walk_scene(u, a, w))
        det, _, _ = lane_grid_points(scene)
        stride = 4
        d = u * ref.LAM_G * 100.0 / a
        ca, cb = ref.mz_chains(d)
        m = max(41, int(6 * 2 * a / w) * 4 + 1, int(2 * u) * 8 + 1)
        ia, ib, mu = ref.collimated_maps(
            ca,
            cb,
            (-50.0, 0.0, 0.0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            100.0,
            a,
            a,
            m,
            9,
            w,
            thin(det, stride),
            sigma=np.array([1.0 / ref.LAM_G]),
        )
        vp = ref.v_pixel(ia, ib, mu)
        tot = ia + ib
        lit = tot >= 0.1 * tot.max()
        i_true = ref.intensity_from(ia, ib, mu)
        row = {
            "a": a, "w": w, "u": u, "S_over_w": round(2 * a / w, 2),
            "V_area_ref": round(ref.v_area(ia, ib, mu, math.exp(-(d**2) / (2 * w**2))), 4),
            "V_pixel_centre_ref": round(float(vp[vp.shape[0] // 2, vp.shape[1] // 2]), 4),
            "V_pixel_range_ref": [round(float(vp[lit].min()), 4), round(float(vp[lit].max()), 4)],
        }  # fmt: skip
        for tier, fn in e3.TIERS:
            p = fn(scene)
            n = preview_numbers(p, scene, stride)
            row[f"V_area_{tier}"] = round(n["V_area"], 4)
            row[f"pixel_max_err_{tier}"] = round(float(np.abs(n["v"] - vp)[lit].max()), 4)
            im = n["intensity"]
            row[f"intensity_relL2_same_power_{tier}"] = round(
                float(np.linalg.norm(im / im.sum() - i_true / i_true.sum()) / np.linalg.norm(i_true / i_true.sum())), 4
            )
            row[f"badges_{tier}"] = list(p.badges)
        rows.append(row)
    return rows


# --- planted defects of this file's estimators --------------------------------------------------------------------------
def run_defects():
    """Each estimator above must be able to fail. Beware of checks that pass because the answer is exactly 0."""
    out = []
    # 1. rect: swapping a_x and a_y in the preview's input must disagree with my reference
    u, ax, ay, rot = 2.5, 1.0, 0.02, 0.0
    good = resolved(rect_scene(u, ax, ay, rot))
    bad = resolved(rect_scene(u, ay, ax, rot))
    det, _, _ = lane_grid_points(good)
    v_true, _, _ = rect_truth(u, ax, ay, rot, thin(det, 4), m=(61, 3))
    v_bad = e3.preview_v_area(e3.preview_t0(bad), bad)
    out.append(
        {
            "name": "emitter axes swapped against my reference",
            "V_ref": round(v_true, 4),
            "V_swapped": round(v_bad, 4),
            "tripped": abs(v_bad - v_true) > 0.05,
        }
    )
    # 2. my emitter sum at M = 3 at u = 1.5 must read far from sinc (a fixed low M is the plan's own defect)
    r = ref.s_s(1.5, a=0.2, n=48, m=3)
    out.append(
        {
            "name": "my S-S reference with M = 3, u = 1.5",
            "V": round(r["V_area"], 4),
            "sinc": round(r["sinc"], 4),
            "tripped": abs(r["V_area"] - r["sinc"]) > 0.05,
        }
    )
    # 3. walk reference: a planted no-walk truth must give a rel L2 near the plan's 1.39, and M = 3 near 0.27
    w5 = ref.walk_rel_l2(5.0)
    out.append(
        {
            "name": "walk estimator on S/w = 5 with the walk removed",
            "rel_l2": round(w5["rel_l2"], 3),
            "plan_F41": 1.39,
            "tripped": w5["rel_l2"] > 0.1,
        }
    )
    # 4. even-OPD estimator on an odd-phase planted scene: it must not read 1 either way
    vt = even_v_true(19.2, 1.0, 0.0, 100.0)
    out.append(
        {
            "name": "even-OPD estimator on S-EV' (1 x 0 mm), plan 0.6854",
            "V": round(vt, 4),
            "tripped": abs(vt - 0.6854) < 2e-3,
        }
    )
    vt0 = even_v_true(19.2, 0.0, 0.0, 100.0)
    out.append({"name": "even-OPD estimator with a = 0 reads 1", "V": round(vt0, 6), "tripped": abs(vt0 - 1.0) < 1e-9})
    return out


def main(argv):
    """``--short``: one thread, no slot, for a run under 20 s (brief: longer runs take ``cpu_slots(1)``)."""
    short = "--short" in argv
    argv = [a for a in argv if a != "--short"]
    what = argv[0] if argv else "all"
    table = {"rect": run_rect, "m2": run_m2, "even": run_even, "walk": run_walk, "defects": run_defects}
    names = list(table) if what == "all" else [what]
    out = {}
    with common._thread_limits(1) if short else common.cpu_slots(1):
        for name in names:
            out[name] = table[name]()
    json.dump(
        out, sys.stdout, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    )
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])
