# ruff: noqa: E501
"""p0-v-preview E3 checks B: lens arms against this file's own meridional ray tracer (no ``optray``, no ``proto``).

S-L at the plan's w0 = 1 and past it, S-L-B at 530/30 nm past w = 1 (the preview takes the pixel OPD at the centre
wavelength only, plan L3, F26), T0's OPL fit limit, planted defects. Plan 757, 760, 284, 291.

Re-run: uv run python scripts/bench_p0/verify/p0-v-preview_e3b.py --short sl|slb|defects
"""

from __future__ import annotations

import importlib.util
import json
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

from tests.data.bench_scenes import s_l, s_l_b  # noqa: E402

_spec = importlib.util.spec_from_file_location("v_ref", Path(__file__).with_name("p0-v-preview_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["v_ref"] = ref
_spec.loader.exec_module(ref)

# LA1131, copied from tests/data/zmx/LA1131.zmx: CURV 0.0388349514563107, DISZ 5.34, N-BK7, DIAM 12.7
R_MM = 1.0 / 0.0388349514563107
TC_MM = 5.34


def efl(n: float) -> float:
    return R_MM / (n - 1.0)


def _flat(y, z, dy, dz, zs, n1, n2, opl):
    t = (zs - z) / dz
    y2 = y + t * dy
    opl2 = opl + n1 * t
    uy = dy
    s = n1 / n2 * uy
    return y2, np.full_like(y2, zs), s, np.sqrt(1.0 - s * s), opl2


def _sphere(y, z, dy, dz, zc, r, n1, n2, opl, near_side: int):
    """Sphere centre (0, zc), radius r, on the axis. ``near_side``: +1 takes the larger root, -1 the smaller."""
    oz = z - zc
    b = y * dy + oz * dz
    c = y * y + oz * oz - r * r
    t = -b + near_side * np.sqrt(b * b - c)
    y2 = y + t * dy
    z2 = z + t * dz
    nx = y2 / r
    nz = (z2 - zc) / r
    cos_i = dy * nx + dz * nz
    sign = np.where(cos_i < 0, -1.0, 1.0)
    nx, nz, cos_i = nx * sign, nz * sign, cos_i * sign
    mu = n1 / n2
    root = np.sqrt(1.0 - mu * mu * (1.0 - cos_i * cos_i))
    dy2 = mu * dy + (root - mu * cos_i) * nx
    dz2 = mu * dz + (root - mu * cos_i) * nz
    return y2, z2, dy2, dz2, opl + n1 * t


def trace_4f(rho, n, lam_design_n, z_det=300.0, mid=125.0):
    """Arm A of S-L unfolded: z = 0 at M_A, L1 flat first, convex faces at mid +- EFL(design wavelength), detector z_det."""
    e = efl(lam_design_n)
    v1, v2 = mid - e, mid + e
    y = np.asarray(rho, dtype=float).copy()
    z, dy, dz = np.zeros_like(y), np.zeros_like(y), np.ones_like(y)
    opl = np.zeros_like(y)
    y, z, dy, dz, opl = _flat(y, z, dy, dz, v1 - TC_MM, 1.0, n, opl)
    y, z, dy, dz, opl = _sphere(y, z, dy, dz, v1 - R_MM, R_MM, n, 1.0, opl, +1)
    y, z, dy, dz, opl = _sphere(y, z, dy, dz, v2 + R_MM, R_MM, 1.0, n, opl, -1)
    y, z, dy, dz, opl = _flat(y, z, dy, dz, v2 + TC_MM, n, 1.0, opl)
    t = (z_det - z) / dz
    return y + t * dy, opl + t


def own_v_sl(
    w: float, lam: float = ref.LAM_R, n_rho: int = 20001, trim_rel: float = 1.0, wavefront_defect: float = 1.0
):
    """Ray V of S-L: arm B free, arm A through the pair. ``wavefront_defect`` scales W (a planted defect at != 1)."""
    n = float(ref.nbk7(np.array(lam)))
    rho = np.linspace(1e-6, min(3.5 * w, 12.7), n_rho)
    p, opl = trace_4f(rho, n, n)
    w_map = opl - opl[0]
    # energy per annulus: I0(rho) rho d rho; arm A at P = |p(rho)|
    i0 = np.exp(-2.0 * rho**2 / w**2)
    dens = i0 * rho
    power_a = np.trapezoid(dens, rho)
    power_b = power_a
    # amplitude of B at P, on the same annuli
    p_abs = np.abs(p)
    jac = np.abs(np.gradient(p_abs, rho))
    i_a = i0 * rho / np.maximum(p_abs * jac, 1e-30)
    i_b = np.exp(-2.0 * p_abs**2 / w**2)
    integrand = np.sqrt(i_a * i_b) * np.exp(-2j * np.pi / lam * wavefront_defect * w_map) * p_abs * jac
    return float(2.0 * abs(np.trapezoid(integrand, rho)) / (power_a + power_b))


def preview_row(scene, tiers=("T1", "T0")):
    row = {}
    for tier in tiers:
        fn = dict(e3.TIERS)[tier]
        start = time.perf_counter()
        p = fn(scene)
        ms = 1e3 * (time.perf_counter() - start)
        if isinstance(p, e3.Refused):
            row[tier] = f"refused {p.code}: {p.reason}"
            continue
        ia, ib = p.arm_intensity
        row[tier] = {
            "V": round(mt.v_mutual(p.mutual, ia, ib), 4),
            "badges": list(p.badges),
            "warnings": list(p.warnings),
            "fit_rms_waves": round(p.fit_rms_waves, 5),
            "degree": p.degree,
            "geometric": round(p.geometric, 4),
            "ms_one_thread": round(ms),
            "power_ratio": round(float(ia.sum() / ib.sum()), 4),
        }
    return row


def run_sl(ws=(1.0, 1.5, 2.0, 3.0, 4.0)):
    rows = []
    for w in ws:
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
        row = {"w0_mm": w, "V_own_rays": round(own_v_sl(w), 4)}
        row.update(preview_row(scene))
        rows.append(row)
    return rows


def own_v_slb(
    w: float, fwhm: float, delta_t_mm: float, n_sigma: int = 121, n_rho: int = 6001, centre_only: bool = False
):
    """Ray V of S-L-B over the spectrum, arm B air with 2 delta_t more path and arm A through the pair at n(sigma).

    The 4f gap is set at 0.53 um, as the plan's scene (LED_UM). ``centre_only`` keeps each pixel's OPD at the centre
    wavelength and only the chief's OPD spectral: the preview's L3 approximation, computed here.
    """
    sig, wt = ref.spectrum_gaussian(ref.LAM_G, fwhm, n_sigma)
    n_d = float(ref.nbk7(np.array(ref.LAM_G)))
    rho = np.linspace(1e-6, min(3.5 * w, 12.7), n_rho)
    # common map: pixels are radii on arm B, uniform
    r_grid = np.linspace(1e-6, min(3.5 * w, 12.7), n_rho)
    i_b = np.exp(-2.0 * r_grid**2 / w**2)
    power = np.trapezoid(i_b * r_grid, r_grid)
    total = 0j
    p0, opl0 = trace_4f(rho, n_d, n_d)
    w0_r = np.interp(r_grid, np.abs(p0), opl0 - opl0[0])
    for s, ws in zip(sig, wt, strict=True):
        n = float(ref.nbk7(np.array(1.0 / s)))
        p, opl = trace_4f(rho, n, n_d)
        pa = np.abs(p)
        order = np.argsort(pa)
        chief = opl[0]
        w_r = np.interp(r_grid, pa[order], (opl - opl[0])[order])
        rho_r = np.interp(r_grid, pa[order], rho[order])
        jac = np.gradient(rho_r, r_grid)
        i_a = np.exp(-2.0 * rho_r**2 / w**2) * rho_r * np.abs(jac) / np.maximum(r_grid, 1e-30)
        path = chief + (w0_r if centre_only else w_r) - 300.0 - 2.0 * delta_t_mm
        total += ws * np.trapezoid(np.sqrt(i_a * i_b) * np.exp(-2j * np.pi * s * path) * r_grid, r_grid)
    return float(abs(total) / power)


def run_slb(ws=(1.0, 1.5, 2.0, 3.0)):
    rows = []
    base0 = s_l_b()
    delta = base0.scan["delta_t_mm"]
    for w in ws:
        half = max(3.0, 3.5 * w)
        scene = resolved(
            replace(
                base0,
                source=replace(base0.source, w_mm=w, theta_rad=w / 100.0),
                detectors=tuple(replace(d, half_width_mm=half, n_px=256) for d in base0.detectors),
                parts=tuple(
                    replace(q, radius_mm=25.0) if q.kind == "mirror" or q.kind == "splitter" else q for q in base0.parts
                ),
            )
        )
        row = {
            "w_mm": w,
            "V_own_dense_rays": round(own_v_slb(w, 30e-6, delta), 4),
            "V_own_centre_pixel_opd": round(own_v_slb(w, 30e-6, delta, centre_only=True), 4),
        }
        row.update(preview_row(scene, ("T0",)))
        rows.append(row)
    return rows


def run_defects():
    out = []
    v = own_v_sl(1.0)
    planted = own_v_sl(1.0, wavefront_defect=3.0)
    out.append(
        {
            "name": "own S-L rays with W x 3",
            "V_real": round(v, 4),
            "V_planted": round(planted, 4),
            "pinned_v_ray": 0.9845,
            "tripped": abs(planted - v) > 0.02,
        }
    )
    # dispersion off in the arm: n fixed at the centre wavelength must lose the group OPD and read about 0
    n_d = float(ref.nbk7(np.array(ref.LAM_G)))
    delta = s_l_b().scan["delta_t_mm"]
    sig, wt = ref.spectrum_gaussian(ref.LAM_G, 30e-6, 121)
    no_gd = abs(
        sum(ws * np.exp(-2j * np.pi * s * (2 * TC_MM * (n_d - 1.0) - 2 * delta)) for s, ws in zip(sig, wt, strict=True))
    )
    out.append(
        {
            "name": "S-L-B with arm A's n frozen (no group OPD left to cancel)",
            "V": round(float(no_gd), 4),
            "tripped": no_gd < 0.05,
        }
    )
    return out


def main(argv):
    short = "--short" in argv
    argv = [a for a in argv if a != "--short"]
    what = argv[0] if argv else "sl"
    table = {"sl": run_sl, "slb": run_slb, "defects": run_defects}
    out = {}
    with common._thread_limits(1) if short else common.cpu_slots(1):
        for name in [what] if what != "all" else list(table):
            out[name] = table[name]()
    json.dump(
        out, sys.stdout, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    )
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])
