"""E1e's wave number without the bridge or compose (verifier p0-v-reverse; plan lines 401, 757-758).

The A arm of S-L and S-L-AL as a plain forward ``LensSystem`` through ``WavePipeline`` (v1.1 is what's under test),
the B arm
as the closed-form Gaussian over the same path, V and phase on the field's own grid over the scene's detector window.
So a
difference from E1e's V would lie in ``proto.bridge``, ``proto.compose`` or the scene, and agreement says they add
nothing.

Also the surface models and the w0 ladder the lane's power proposals rest on: real lenses must pass and ideal lenses
must
trip for a candidate to have power, and the candidate must run through the pipeline, not only through the reference.

Run: ``uv run python scripts/bench_p0/verify/p0-v-reverse_e1e_direct.py`` (wrap in one slot, a few minutes).
"""

from __future__ import annotations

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
S = importlib.import_module("p0-v-reverse_scene")
E = importlib.import_module("p0-v-reverse_e1e_ref")

from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface  # noqa: E402

WL = S.WL
WL_MM = WL * 1e-3
K0 = 2.0 * math.pi / WL_MM
LIMIT_RMS = 2.0 * math.pi / 31.0
LIMIT_V = 0.02


def a_arm_la(gap: float, a: float, z_after: float, sd: float = 12.7):
    """Plano toward the waist, convex sides facing (S-L as the plan writes it)."""
    c, ct = K.LA1131_CURV, K.LA1131_CT
    kw = {"semi_diameter": sd, "semi_diameter_auto": False}
    s = [make_surface(0, thickness=math.inf)]
    s.append(make_surface(1, thickness=ct, glass_name="N-BK7", is_stop=True, **kw))
    s.append(make_surface(2, curv=-c, thickness=gap, **kw))
    s.append(make_surface(3, curv=c, thickness=ct, glass_name="N-BK7", **kw))
    s.append(make_surface(4, thickness=z_after, **kw))
    s.append(make_surface(5))
    return build_system(s, name="S-L A arm", wavelengths_um=(WL,), stop_index=1)


def a_arm_al(gap: float, z_after: float, sd: float = 50.0):
    """AL100200G, planes facing (S-L-AL, the design direction)."""
    parm = ((2, E.AL_A4), (3, E.AL_A6))
    kw = {"semi_diameter": sd, "semi_diameter_auto": False}
    s = [make_surface(0, thickness=math.inf)]
    s.append(
        make_surface(
            1,
            "EVENASPH",
            curv=E.AL_C,
            conic=E.AL_K,
            parm=parm,
            thickness=E.AL_CT,
            glass_name="N-BK7",
            is_stop=True,
            **kw,
        )
    )
    s.append(make_surface(2, thickness=gap, **kw))
    s.append(make_surface(3, thickness=E.AL_CT, glass_name="N-BK7", **kw))
    s.append(
        make_surface(
            4, "EVENASPH", curv=-E.AL_C, conic=E.AL_K, parm=tuple((i, -v) for i, v in parm), thickness=z_after, **kw
        )
    )
    s.append(make_surface(5))
    return build_system(s, name="S-L-AL A arm", wavelengths_um=(WL,), stop_index=1)


def a_arm_ideal(f: float, z_first: float, z_after: float):
    s = [make_surface(0, thickness=math.inf)]
    s.append(paraxial_surface(1, f, 2.0 * f, is_stop=True))
    s.append(paraxial_surface(2, f, z_after))
    s.append(make_surface(3))
    return build_system(s, name="ideal afocal pair", wavelengths_um=(WL,), stop_index=1)


def on_detector(field, half: float, u_b_of_r) -> dict[str, float]:
    """V and the lit-pixel statistics of the field against the closed-form B arm, over +-half about the chief."""
    x, y = S.coords(field)
    xx, yy = np.meshgrid(x, y)
    inside = (np.abs(xx) <= half) & (np.abs(yy) <= half)
    ua = S.full_u(field)
    rho = np.hypot(xx, yy)
    ub = u_b_of_r(rho)
    area = field.dx * field.dy
    ia, ib = np.abs(ua) ** 2, np.abs(ub) ** 2
    m = ua * np.conj(ub)
    v = float(2.0 * abs(np.sum(m[inside])) / (np.sum(ia[inside]) + np.sum(ib[inside])))
    lit = inside & (ia >= 1e-3 * ia[inside].max()) & (ib >= 1e-3 * ib[inside].max())
    return {"V": v, "lit": lit, "m": m, "rho": rho, "power_a": float(np.sum(ia) * area)}


def against_r1(rec: dict, h: K.Hankel, phi_r1: np.ndarray) -> float:
    lit, m, rho = rec["lit"], rec["m"], rec["rho"]
    phi = np.interp(rho[lit], h.r, phi_r1)
    z = m[lit] * np.exp(-1j * phi)
    w = np.abs(m[lit])
    mean = np.angle(np.sum(w * z / np.maximum(np.abs(z), 1e-300)))
    ph = np.angle(z * np.exp(-1j * mean))
    return float(math.sqrt(np.sum(w * ph * ph) / np.sum(w)))


def case_la(
    w0: float, model: str, big_l: float = 250.0, n_grid: int = 512, half: float | None = None, waist=50.0, after=50.0
):
    n = K.n_bk7(WL)
    lens1, lens2 = E.la_flat_first(n), E.la_curved_first(n)
    f = E.focus_from_exit(*lens1)
    gap = 2.0 * f
    a = 0.5 * (big_l - 2.0 * K.LA1131_CT - gap)
    z_first = waist + big_l + a
    z_after = a + after
    path = waist + 2.0 * big_l + after
    half = 3.0 * w0 if half is None else half
    cache = S.build(a_arm_la(gap, a, z_after), w0, n=n_grid, model=model, waist_s=-z_first)
    field = cache.at(cache.s_range()[1])
    amp0 = 1.0 / math.sqrt((2.0 / math.pi) / (w0 * w0))  # the pipeline's unit peak at the waist
    rec = on_detector(field, half, lambda r: amp0 * K.gaussian(r, w0, path, WL_MM))
    h = K.Hankel(max(3.6 * w0, 3.0), 6000)
    v_r1, phi_r1, signal = E.r1_map(h, w0, lens1, lens2, gap, z_after)
    rms = against_r1(rec, h, phi_r1)
    return {
        "scene": "S-L",
        "w0": w0,
        "model": model,
        "n": n_grid,
        "V": rec["V"],
        "V_R1": v_r1,
        "V_dev_R1": abs(rec["V"] - v_r1) / v_r1,
        "rms_vs_R1": rms,
        "signal": signal,
        "power": rec["power_a"] / (0.5 * math.pi * w0 * w0),
        "warn": S.warn_codes(cache, cache.s_range()[1]),
        "passes": abs(rec["V"] - v_r1) / v_r1 <= LIMIT_V and rms <= LIMIT_RMS,
    }


def case_al(w0: float, model: str, n_grid: int = 512, half: float | None = None):
    n = K.n_bk7(WL)
    lens1, lens2 = E.al_curved_first(n), E.al_flat_first(n)
    f = E.focus_from_exit(*lens1)
    gap = 2.0 * f
    big_l = 500.0
    a = 0.5 * (big_l - 2.0 * E.AL_CT - gap)
    z_first = 50.0 + big_l + a
    z_after = a + 50.0
    path = 50.0 + 2.0 * big_l + 50.0
    half = 3.0 * w0 if half is None else half
    cache = S.build(a_arm_al(gap, z_after), w0, n=n_grid, model=model, waist_s=-z_first)
    field = cache.at(cache.s_range()[1])
    amp0 = 1.0 / math.sqrt((2.0 / math.pi) / (w0 * w0))
    rec = on_detector(field, half, lambda r: amp0 * K.gaussian(r, w0, path, WL_MM))
    h = K.Hankel(max(4.0 * w0, 3.0), 6000)
    v_r1, phi_r1, signal = E.r1_map(h, w0, lens1, lens2, gap, z_after)
    rms = against_r1(rec, h, phi_r1)
    return {
        "scene": "S-L-AL",
        "w0": w0,
        "model": model,
        "n": n_grid,
        "V": rec["V"],
        "V_R1": v_r1,
        "V_dev_R1": abs(rec["V"] - v_r1) / v_r1,
        "rms_vs_R1": rms,
        "signal": signal,
        "power": rec["power_a"] / (0.5 * math.pi * w0 * w0),
        "warn": S.warn_codes(cache, cache.s_range()[1]),
        "passes": abs(rec["V"] - v_r1) / v_r1 <= LIMIT_V and rms <= LIMIT_RMS,
    }


def ideal_la(w0: float) -> dict:
    """Ideal lenses through the same pipeline against LA1131's R1, the lane's blind spot: PARAXIAL, +-EFL about the
    middle."""
    n = K.n_bk7(WL)
    lens1, lens2 = E.la_flat_first(n), E.la_curved_first(n)
    f = 1.0 / ((n - 1.0) * K.LA1131_CURV)
    gap = 2.0 * E.focus_from_exit(*lens1)
    a = 0.5 * (250.0 - 2.0 * K.LA1131_CT - gap)
    z_first = 50.0 + 250.0 + 125.0 - f
    z_after = 600.0 - z_first - 2.0 * f
    cache = S.build(a_arm_ideal(f, z_first, z_after), w0, n=512, waist_s=-z_first)
    field = cache.at(cache.s_range()[1])
    amp0 = 1.0 / math.sqrt((2.0 / math.pi) / (w0 * w0))
    rec = on_detector(field, 3.0 * w0, lambda r: amp0 * K.gaussian(r, w0, 600.0, WL_MM))
    h = K.Hankel(max(3.6 * w0, 3.0), 6000)
    v_r1, phi_r1, signal = E.r1_map(h, w0, lens1, lens2, gap, a + 50.0)
    rms = against_r1(rec, h, phi_r1)
    return {
        "scene": "S-L ideal lenses vs LA1131 R1",
        "w0": w0,
        "V": rec["V"],
        "V_R1": v_r1,
        "V_dev_R1": abs(rec["V"] - v_r1) / v_r1,
        "rms_vs_R1": rms,
        "signal": signal,
        "trips": abs(rec["V"] - v_r1) / v_r1 > LIMIT_V or rms > LIMIT_RMS,
    }


def main() -> None:
    with common.cpu_slots(1):
        rows = []
        for model in ("ray", "hybrid", "thin"):
            rows.append(case_la(1.0, model))
            rows.append(case_al(5.0, model))
        for w0 in (0.5, 1.25, 1.5, 2.0, 2.5):
            rows.append(case_la(w0, "ray"))
        for n_grid in (256, 1024):
            rows.append(case_la(1.0, "ray", n_grid=n_grid))
        for w0 in (2.0, 8.0, 12.0):
            rows.append(case_al(w0, "ray"))
        for w0 in (1.0, 1.25, 1.5, 2.0):
            rows.append(ideal_la(w0))
        for row in rows:
            print(
                json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}, default=str),
                flush=True,
            )


if __name__ == "__main__":
    main()
