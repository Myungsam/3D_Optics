"""The plan's M rule (3.3) against closed-form phase and beam-shift families, outside its checked range.

Written from plan lines 249-262 before any code under test was read. The reference imports nothing under test. The rule
is stated in `rule_m`; it is scored by the plan's own limits: |V - V_ref| <= 0.02 max(V_ref, 0.2) for area and pixel V
(6.4), rel L2 <= 5e-3 for intensity (3.3, 6.4). `code_rule` is the one part that imports code under test: it compares
`proto.sampling.m_rule` and `emitter_grid` with `rule_m` and scores their zero-mutual decisions.

Families on t in [-1/2, 1/2] (t = x_e / a), all with u = max |d phi / dt| / 2 pi (the plan's edge-slope definition):
    linear       phi = 2 pi u t                  V_ref = |sinc u|
    quadratic    phi = 2 pi u t^2                the even OPD of S-EV
    cubic        phi = (8 pi u / 3) t^3          an aberrated arm
    mixed        phi = pi u t + pi u t^2         half slope each, S-MZ's sin + cos
    sine         phi = (u / n) sin(2 pi n t)     non-monotonic phase with n lobes, slope u at the centre

Beam shift model (F31): g_t(x) = exp(-2 (x - S t)^2 / w^2).

Run: `uv run python scripts/bench_p0/verify/p0-v-space_mrule.py [--out PATH] [--full]`. The default takes about a minute
on a loaded PC; `--full` is the fine scan quoted in the report (about 13 minutes under load). Planted defects: `13
sqrt u`
must fail at u = 41.5 (F29), M = 3 must fail at S/w = 5, and a fixed M must give V = 1 at u = M.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

M_CAP = 161


def rule_m(u: float, s_w: float, *, sqrt_factor: float = 18.0) -> int:
    """Plan 3.3, one formula, without the imaging term (w_local = w here, so it reads 2 S / w < 3 S / w)."""
    if u <= 0.05 and s_w <= 0.2:
        m_quad = 3
    elif u <= 0.2 and s_w <= 0.5:
        m_quad = 5
    else:
        m_quad = 15
    m = m_quad
    if u > 0.2:
        m = max(m, math.ceil(sqrt_factor * math.sqrt(u)), math.ceil(2.0 * u) + 1)
    if s_w > 0.5:
        m = max(m, math.ceil(3.0 * s_w))
    return m


def mids(m: int) -> np.ndarray:
    return (np.arange(m) + 0.5) / m - 0.5


def phi_linear(t: np.ndarray, u: float) -> np.ndarray:
    return 2.0 * np.pi * u * t


def phi_quad(t: np.ndarray, u: float) -> np.ndarray:
    return 2.0 * np.pi * u * t**2


def phi_cubic(t: np.ndarray, u: float) -> np.ndarray:
    return (8.0 * np.pi * u / 3.0) * t**3


def phi_mixed(t: np.ndarray, u: float) -> np.ndarray:
    return np.pi * u * t + np.pi * u * t**2


def phi_sine(n: int) -> Callable[[np.ndarray, float], np.ndarray]:
    def inner(t: np.ndarray, u: float) -> np.ndarray:
        return (u / n) * np.sin(2.0 * np.pi * n * t)

    return inner


FAMILIES: dict[str, Callable[[np.ndarray, float], np.ndarray]] = {
    "linear": phi_linear,
    "quadratic": phi_quad,
    "cubic": phi_cubic,
    "mixed": phi_mixed,
    "sine1": phi_sine(1),
    "sine3": phi_sine(3),
}


def v_sum(phi: Callable[[np.ndarray, float], np.ndarray], u: float, m: int) -> float:
    return float(abs(np.mean(np.exp(1j * phi(mids(m), u)))))


def tol(v_ref: float) -> float:
    return 0.02 * max(v_ref, 0.2)


def u_scan(full: bool) -> np.ndarray:
    steps = (0.005, 0.02, 0.05) if full else (0.02, 0.1, 0.25)
    fine = np.concatenate(
        [
            np.geomspace(1e-3, 0.2, 40),
            np.arange(0.205, 3.0, steps[0]),
            np.arange(3.0, 12.0, steps[1]),
            np.arange(12.0, 80.0, steps[2]),
            np.array([0.5, 1.5, 2.5, 5.5, 10.5, 30.5, 41.5, 79.5, 80.0]),
        ]
    )
    return np.unique(np.round(fine, 6))


def scan_phase(sqrt_factor: float = 18.0, u_values: np.ndarray | None = None, full: bool = False) -> dict[str, dict]:
    out: dict[str, dict] = {}
    us = u_scan(full) if u_values is None else u_values
    for name, phi in FAMILIES.items():
        worst_ratio = 0.0
        worst_u = 0.0
        worst_err = 0.0
        worst_m = 0
        fails = []
        for u in us:
            m = rule_m(float(u), 0.0, sqrt_factor=sqrt_factor)
            n_ref = int(max(4001, 40 * u + 1))
            ref = v_sum(phi, float(u), n_ref)
            err = abs(v_sum(phi, float(u), m) - ref)
            ratio = err / tol(ref)
            if ratio > worst_ratio:
                worst_ratio, worst_u, worst_err, worst_m = float(ratio), float(u), float(err), m
            if ratio > 1.0:
                fails.append(float(u))
        out[name] = {
            "worst_tol_ratio": worst_ratio,
            "at_u": worst_u,
            "abs_err": worst_err,
            "M": worst_m,
            "fail_count": len(fails),
            "fail_u_range": [min(fails), max(fails)] if fails else [],
        }
    return out


def shift_row(u: float, s_w: float, phi_name: str = "linear", m: int | None = None) -> dict[str, float]:
    """Intensity, pixel V and area V at one point of the (u, S/w) plane: 1-D emitters, unit w, all bright pixels."""
    m = rule_m(u, s_w) if m is None else m
    x = np.linspace(-0.5 * s_w - 2.5, 0.5 * s_w + 2.5, int(max(401, 20 * s_w)))
    n_ref = int(max(4001, 40 * u + 1, 20 * s_w + 1))
    phi = FAMILIES[phi_name]
    tr = mids(n_ref)
    g_ref = np.exp(-2.0 * (x[:, None] - s_w * tr[None, :]) ** 2)
    i_ref = g_ref.mean(axis=1)
    mut_ref = (g_ref * np.exp(1j * phi(tr, u))[None, :]).mean(axis=1)
    ts = mids(m)
    g_m = np.exp(-2.0 * (x[:, None] - s_w * ts[None, :]) ** 2)
    i_m = g_m.mean(axis=1)
    mut_m = (g_m * np.exp(1j * phi(ts, u))[None, :]).mean(axis=1)
    mask = i_ref >= 0.1 * i_ref.max()
    v_ref_p = np.abs(mut_ref[mask]) / i_ref[mask]
    v_m_p = np.abs(mut_m[mask]) / i_m[mask]
    usage = np.abs(v_m_p - v_ref_p) / (0.02 * np.maximum(v_ref_p, 0.2))
    area_ref = float(np.abs(mut_ref.sum()) / i_ref.sum())
    area_m = float(np.abs(mut_m.sum()) / i_m.sum())
    worst = int(np.argmax(usage))
    return {
        "u": u,
        "S_w": s_w,
        "phase": phi_name,
        "M": m,
        "rel_l2_I": float(np.linalg.norm(i_m - i_ref) / np.linalg.norm(i_ref)),
        "pixel_V_usage": float(usage[worst]),
        "pixel_V_ref_there": float(v_ref_p[worst]),
        "pixel_V_job_there": float(v_m_p[worst]),
        "pixel_x_over_S_there": float(x[mask][worst] / s_w) if s_w else 0.0,
        "area_V_usage": abs(area_m - area_ref) / tol(area_ref),
    }


def scan_shift(full: bool) -> dict[str, object]:
    rows = []
    u_list = (0.0, 0.05, 0.2, 0.21, 0.5, 0.69, 1.0, 1.5, 2.5, 3.5, 4.5, 5.5, 7.5, 10.5, 30.5, 41.5, 60.5, 79.5)
    sw_list = (0.0, 0.1, 0.2, 0.21, 0.5, 0.51, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0)
    for u in u_list:
        for s_w in sw_list:
            for phi_name in ("linear", "quadratic") if full else ("linear",):
                rows.append(shift_row(u, s_w, phi_name))
    worst: dict[str, tuple[float, dict]] = {}
    for key, limit in (("rel_l2_I", 5e-3), ("pixel_V_usage", 1.0), ("area_V_usage", 1.0)):
        row = max(rows, key=lambda r: r[key])
        worst[key] = (row[key] / limit, {k: row[k] for k in ("u", "S_w", "phase", "M")})
    fails = [r for r in rows if r["rel_l2_I"] > 5e-3 or r["pixel_V_usage"] > 1.0 or r["area_V_usage"] > 1.0]
    return {"worst": worst, "fails": fails, "n_points": len(rows), "u_list": u_list, "sw_list": sw_list}


def m_needed_for_pixel(u: float, s_w: float) -> int:
    """The smallest M (at this u, S/w) whose pixel V meets the limit, up to 4 caps: how far the rule is from it."""
    m = rule_m(u, s_w)
    limit = 4 * M_CAP
    while m <= limit:
        if shift_row(u, s_w, m=m)["pixel_V_usage"] <= 1.0:
            return m
        m = math.ceil(m * 1.15)
    return -1


def fine_shift_scan(full: bool) -> dict[str, object]:
    """S/w fine scan: the rule's floor 15, the step at S/w = 5, and past the plan's checked 50."""
    rows = []
    worst = (0.0, None)
    step = 0.01 if full else 0.1
    for s_w in (
        list(np.arange(0.5, 6.0, step)) + list(np.arange(6.0, 60.0, 0.25 if full else 2.0)) + [100.0, 200.0, 500.0]
    ):
        m = rule_m(0.0, float(s_w))
        x = np.linspace(-0.5 * s_w - 2.5, 0.5 * s_w + 2.5, int(max(401, 20 * s_w)))
        tr = mids(int(max(4001, 20 * s_w)))
        g_ref = np.exp(-2.0 * (x[:, None] - s_w * tr[None, :]) ** 2).mean(axis=1)
        g_m = np.exp(-2.0 * (x[:, None] - s_w * mids(m)[None, :]) ** 2).mean(axis=1)
        rel = float(np.linalg.norm(g_m - g_ref) / np.linalg.norm(g_ref))
        rows.append((round(float(s_w), 3), m, rel))
        if rel > worst[0]:
            worst = (rel, (float(s_w), m))
    return {"worst_rel_l2": worst[0], "at_(S_w, M)": worst[1], "sample": rows[:: max(1, len(rows) // 20)]}


def negative_controls() -> list[dict]:
    controls = []
    u = 41.5
    m13 = math.ceil(13.0 * math.sqrt(u))
    err = abs(v_sum(phi_linear, u, m13) - abs(np.sinc(u)))
    controls.append(
        {
            "name": "13 sqrt u at 41.5",
            "expected": "err > 0.004",
            "observed": float(err),
            "M": m13,
            "ok": bool(err > tol(abs(np.sinc(u)))),
        }
    )
    m = 15
    val = v_sum(phi_linear, float(m), m)
    controls.append(
        {"name": "fixed M, u = M gives V = 1", "expected": "1", "observed": val, "ok": abs(val - 1.0) < 1e-9}
    )
    x = np.linspace(-5.0, 5.0, 2001)
    i_ref = np.exp(-2.0 * (x[:, None] - 5.0 * mids(8001)[None, :]) ** 2).mean(axis=1)
    i_3 = np.exp(-2.0 * (x[:, None] - 5.0 * mids(3)[None, :]) ** 2).mean(axis=1)
    rel = float(np.linalg.norm(i_3 - i_ref) / np.linalg.norm(i_ref))
    controls.append(
        {"name": "M = 3 at S/w = 5", "expected": "0.27 (F31)", "observed": rel, "ok": abs(rel - 0.27) < 0.02}
    )
    row = shift_row(10.5, 5.0, m=3)
    controls.append(
        {
            "name": "M = 3 at u = 10.5, S/w = 5: pixel V",
            "expected": "usage >> 1",
            "observed": row["pixel_V_usage"],
            "ok": row["pixel_V_usage"] > 5.0,
        }
    )
    return controls


def past_cap() -> dict[str, object]:
    """Past u = 80: the rule's M exceeds the cap, the plan zeroes the term and badges. Scored by area V and pixel V."""
    out = {}
    for u in (79.5, 80.0, 80.01, 80.5, 81.0, 100.5, 161.0, 161.5, 200.5, 300.5):
        m = rule_m(u, 0.0)
        capped = min(m, M_CAP)
        ref = float(abs(np.sinc(u)))
        row = {
            "rule_M": m,
            "over_cap": m > M_CAP,
            "V_ref": ref,
            "V_capped_sum": v_sum(phi_linear, u, capped),
            "error_if_summed_at_cap": abs(v_sum(phi_linear, u, capped) - ref),
            "tol": tol(ref),
            "zero_within_tol_area_V": ref <= tol(ref),
        }
        # Pixel V with a beam shift: a pixel sees a fraction w/S of the emitter, so zero is far from the true value.
        for s_w in (1.0, 5.0, 20.0, 50.0):
            pix = shift_row(u, s_w, m=M_CAP)
            row[f"true_max_pixel_V_at_S/w={s_w}"] = pix["pixel_V_ref_there"]
        out[str(u)] = row
    return out


def code_rule() -> dict[str, object]:
    """`proto.sampling` under test: the formula over a grid, and every zero-mutual decision scored by the true V."""
    import common  # noqa: F401  sets the import path
    from proto import sampling

    mismatches = []
    points = 0
    for u in list(np.geomspace(1e-4, 400.0, 400)) + [0.05, 0.2, 80.0, 80.01, 41.5]:
        for s_w in list(np.geomspace(1e-3, 300.0, 60)) + [0.2, 0.5, 5.0]:
            points += 1
            mine = rule_m(float(u), float(s_w))
            got = sampling.m_rule(float(u), float(s_w))
            over = mine > M_CAP
            if got.m_required != mine or (not over and got.m != mine):
                mismatches.append(
                    {"u": float(u), "S_w": float(s_w), "formula": mine, "code": got.m, "required": got.m_required}
                )
    wrong_zero = []
    checked = 0
    for u_x in (2.5, 5.5, 10.5, 20.5, 30.5, 41.5, 60.5, 79.5):
        for s_y in (0.0, 2.0, 5.0, 10.0, 13.67, 14.0, 20.0, 27.0, 50.0):
            for u_y in (0.0, 0.3, 1.5, 2.5, 5.5):
                checked += 1
                grid = sampling.emitter_grid(sampling.m_rule(u_x), sampling.m_rule(u_y, s_y))
                true_v = abs(float(np.sinc(u_x) * np.sinc(u_y)))
                if grid.zero_mutual and true_v > tol(true_v):
                    wrong_zero.append(
                        {
                            "u_x": u_x,
                            "u_y": u_y,
                            "S_y/w": s_y,
                            "mx": grid.mx,
                            "my": grid.my,
                            "true_V": true_v,
                            "tol": tol(true_v),
                            "usage_when_zeroed": true_v / tol(true_v),
                            "intensity_untrusted": grid.intensity_untrusted,
                        }
                    )
    return {
        "formula_points": points,
        "formula_mismatches": mismatches[:20],
        "n_formula_mismatches": len(mismatches),
        "zero_mutual_points": checked,
        "zeroed_though_V_above_tol": wrong_zero,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    out: dict[str, object] = {}
    out["negative_controls"] = negative_controls()
    out["phase_rule_18"] = scan_phase(18.0, full=args.full)
    out["phase_rule_13_control"] = scan_phase(13.0, np.array([36.47, 38.5, 41.5, 43.5, 44.5, 60.5, 79.5]))
    out["past_cap"] = past_cap()
    out["shift"] = scan_shift(args.full)
    out["shift_fine"] = fine_shift_scan(args.full)
    out["m_needed_for_pixel_V"] = {
        f"u={u},S/w={s}": m_needed_for_pixel(u, s) for u, s in ((5.5, 2.0), (10.5, 5.0), (41.5, 20.0))
    }
    out["code_rule"] = code_rule()
    text = json.dumps(out, indent=1, default=float)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text if not args.out else f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
