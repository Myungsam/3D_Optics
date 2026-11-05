"""p0-v-vector: independent reference for E7 (plan row line 411, §3.5, §6.8, AC-42), written before any code under
``scripts/bench_p0/`` was opened. numpy and scipy only: nothing from ``proto``, the experiment scripts or ``optray``.

What it builds from the plan's stated parameters:
- Jones chains: ``E' = -reflect(E)`` and ``k' = reflect(k)`` through each arm's mirrors, in global coordinates, against
  the plan's basis rule (``x' = reflect(x)``, ``y' = z' x x'``, ``J = diag(-1, +1)`` per reflection).
- Two-arm vector sums ``I = sum_c |sum_a E_a,c U_a|^2`` and the V that follows, for orthogonal and for general
  ``dpsi``, on the S-S scene by a dense emitter integral (unfolded straight-line Gaussians, Siegman signs).
- A cost model: a toy fringe job (ASM replay + bilinear detector sampling + accumulate) timed in the three modes.
- Planted defects for each estimator: every one must trip.

Run: ``uv run python scripts/bench_p0/verify/p0-v-vector_ref.py``  (under 20 s, writes nothing, prints JSON).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft

S2 = np.sqrt(2.0)
LAM = 0.53e-3  # mm, S-S
K = 2.0 * np.pi / LAM


def unit(v) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    return a / np.linalg.norm(a)


def reflect(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    return v - 2.0 * (v @ n) * n


def start_basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimal rotation of global +z onto d applied to global x (plan: geometry/basis.py), rederived here."""
    z = np.array([0.0, 0.0, 1.0])
    x = np.array([1.0, 0.0, 0.0])
    a = np.cross(z, d)
    c = float(z @ d)
    ex = c * x + np.cross(a, x) + (x @ a) * a / (1.0 + c)
    ex = unit(ex - (ex @ d) * d)
    return ex, np.cross(d, ex)


@dataclass(frozen=True)
class Surf:
    name: str
    normal: tuple[float, float, float] | None  # None: transmits
    amp: complex = 1.0 + 0j  # split coefficient of the plan's ideal splitter: r = i sqrt(R), t = sqrt(T)


def run_chain(ez: np.ndarray, jones: np.ndarray, chain: list[Surf], metal_sign: float = -1.0) -> dict:
    """Carry E (global, complex) and the plan's transverse basis through a chain.

    ``metal_sign`` is the coefficient in ``E' = metal_sign * reflect(E)``; the planted defect flips it to +1.
    """
    ex, ey = start_basis(ez)
    k = ez.copy()
    e_global = jones[0] * ex + jones[1] * ey
    n_refl = 0
    amp = 1.0 + 0j
    for s in chain:
        amp = amp * s.amp
        if s.normal is None:
            continue
        n = unit(s.normal)
        e_global = metal_sign * (e_global - 2.0 * (e_global @ n) * n)
        k = reflect(k, n)
        ex = reflect(ex, n)
        ex = unit(ex - (ex @ k) * k)
        ey = np.cross(k, ex)
        n_refl += 1
    return {"E": e_global, "k": k, "ex": ex, "ey": ey, "n": n_refl, "amp": amp}


def plan_rule_E(res: dict, jones: np.ndarray) -> np.ndarray:
    """The plan's statement (§3.5): uniform J = diag((-1)^n, 1) in the carried basis."""
    return ((-1.0) ** res["n"]) * jones[0] * res["ex"] + jones[1] * res["ey"]


N45 = (1.0, -1.0, 0.0)  # BS1, M_A, M_B, BS2 of S-MZ (+x -> +y and +y -> +x)
R = 0.5
T = 0.5
r_bs = 1j * np.sqrt(R)
t_bs = np.sqrt(T) + 0j
BS1_R, BS1_T = Surf("BS1:R", N45, r_bs), Surf("BS1:T", None, t_bs)
BS2_R, BS2_T = Surf("BS2:R", N45, r_bs), Surf("BS2:T", None, t_bs)
M_A, M_B = Surf("M_A", N45), Surf("M_B", N45)
# trombones of §6.4b: +y -> +z -> +y -> -z -> +y and +x -> +z -> +x -> -z -> +x
TA = [Surf("Ta1", (0, 1, -1)), Surf("Ta2", (0, 1, -1)), Surf("Ta3", (0, 1, 1)), Surf("Ta4", (0, 1, 1))]
TB = [Surf("Tb1", (1, 0, -1)), Surf("Tb2", (1, 0, -1)), Surf("Tb3", (1, 0, 1)), Surf("Tb4", (1, 0, 1))]


def scene_chains() -> dict[str, tuple[np.ndarray, list[Surf], list[Surf]]]:
    x = np.array([1.0, 0.0, 0.0])
    z = np.array([0.0, 0.0, 1.0])
    bs_m = (0.0, -1.0, 1.0)  # S-Mich BS, +z -> +y: reflect(z) = y
    m1 = (0.0, 1.0, 0.0)  # M1 normal -y (retro)
    m2 = (0.0, 0.0, 1.0)  # M2 normal -z (retro)
    bs_r, bs_t = Surf("BS:R", bs_m, r_bs), Surf("BS:T", None, t_bs)
    # odd arm: BS1:R then two 45-degree folds (+y -> (1,1)/sqrt2 -> +x), BS2:T, against the 2-reflection arm
    fold1 = tuple(unit(np.array([0.0, 1.0, 0.0]) - unit([1.0, 1.0, 0.0])))
    fold2 = tuple(unit(unit([1.0, 1.0, 0.0]) - np.array([1.0, 0.0, 0.0])))
    # periscope: arm B out of plane by crossed folds, rotates the frame by 90 degrees about the ray
    per1 = tuple(unit(np.array([1.0, 0.0, 0.0]) - np.array([0.0, 0.0, 1.0])))  # +x -> +z
    per2 = tuple(unit(np.array([0.0, 0.0, 1.0]) - np.array([0.0, 1.0, 0.0])))  # +z -> +y
    return {
        "S-MZ D1 (2,2)": (x, [BS1_T, M_A, BS2_R], [BS1_R, M_B, BS2_T]),
        "S-MZ D2 (1,3)": (x, [BS1_T, M_A, BS2_T], [BS1_R, M_B, BS2_R]),
        "S-TS D1 (6,6)": (x, [BS1_T, M_A, *TA, BS2_R], [BS1_R, M_B, *TB, BS2_T]),
        "S-Mich (2,2)": (z, [bs_r, Surf("M1", m1), bs_t], [bs_t, Surf("M2", m2), bs_r]),
        "odd (2,3)": (x, [BS1_T, M_A, BS2_R], [BS1_R, Surf("F1", fold1), Surf("F2", fold2), BS2_T]),
        "periscope (2,2) non-planar": (x, [BS1_T, M_A, BS2_T], [BS1_R, Surf("P1", per1), Surf("P2", per2)]),
    }


def overlap(res_a: dict, res_b: dict) -> complex:
    """Complex <E_a, E_b> including split coefficients; V_vec/V_scal = |<E_a,E_b>| / sqrt(|E_a|^2 |E_b|^2)."""
    return complex(np.vdot(res_b["E"], res_a["E"]))


def jones_table(metal_sign: float = -1.0) -> dict:
    out: dict[str, dict] = {}
    inputs = {"x": (1.0, 0.0), "y": (0.0, 1.0), "45": (1 / S2, 1 / S2), "30": (np.cos(np.pi / 6), np.sin(np.pi / 6))}
    for name, (ez, ca, cb) in scene_chains().items():
        row: dict[str, dict] = {}
        for label, j in inputs.items():
            jv = np.array(j, dtype=complex)
            ra, rb = run_chain(ez, jv, ca, metal_sign), run_chain(ez, jv, cb, metal_sign)
            rule_a = float(np.linalg.norm(ra["E"] - plan_rule_E(ra, jv)))
            rule_b = float(np.linalg.norm(rb["E"] - plan_rule_E(rb, jv)))
            ov = overlap(ra, rb)  # real part sign: relative to scalar mode (mirror coefficient +1, E_scal ~ same)
            row[label] = {
                "n": (ra["n"], rb["n"]),
                "k_a": ra["k"].round(12).tolist(),
                "k_b": rb["k"].round(12).tolist(),
                "E_a": [round(float(v.real), 12) for v in ra["E"]],
                "E_b": [round(float(v.real), 12) for v in rb["E"]],
                "cos_dpsi": float(np.real(ov)),
                "plan_rule_err": max(rule_a, rule_b),
            }
        out[name] = {
            "k_same": bool(np.allclose(ra["k"], rb["k"], atol=1e-12)),
            "amp_a": str(np.round(ra["amp"], 6)),
            "amp_b": str(np.round(rb["amp"], 6)),
            **row,
        }
    return out


# ---------------------------------------------------------------- S-S dense emitter integral (unfolded straight lines)
@dataclass(frozen=True)
class SSScene:
    d: float = 0.066  # M_A +x, mm
    a: float = 0.2  # emitter size, mm (square)
    f: float = 100.0
    w: float = 2.0
    half: float = 8.0  # detector half-width
    L: float = 100.0
    lens_to_bs1: float = 50.0
    det_after_bs2: float = 50.0


def images(sc: SSScene, arm: str) -> np.ndarray:
    """Displacement of the unfolded image of a point (arm's total isometry minus the identity); derived in the md."""
    if arm == "b":
        return np.array([-sc.L, sc.L, 0.0])
    return np.array([-sc.L - sc.d, sc.L + sc.d, 0.0])


def emitter_field(
    sc: SSScene,
    ye: float,
    ze: float,
    arm: str,
    yy: np.ndarray,
    zz: np.ndarray,
    lam: float = LAM,
    beam_shift: bool = True,
) -> np.ndarray:
    """Field at D1 of one emitter, one arm. Exp(+iwt - ikz): phase = -k*OPL; 1/q = 1/R - i*lam/(pi*w^2)."""
    k = 2.0 * np.pi / lam
    alpha = np.array([-ye / sc.f, -ze / sc.f])
    dir_ = np.array([np.sqrt(1.0 - alpha @ alpha), alpha[0], alpha[1]])
    disp = images(sc, arm)
    # the lens plane's point the chief passes, in the unfolded detector space
    lens_c = np.array([-sc.lens_to_bs1, ye if beam_shift else 0.0, ze if beam_shift else 0.0]) + disp
    det_x = sc.L + sc.det_after_bs2
    r_x = det_x - lens_c[0]
    r_y = yy + sc.L - lens_c[1]  # D1 sits at global y = L; yy, zz are local to it
    r_z = zz - lens_c[2]
    along = r_x * dir_[0] + r_y * dir_[1] + r_z * dir_[2]
    rho2 = r_x**2 + r_y**2 + r_z**2 - along**2
    zr = np.pi * sc.w**2 / lam
    q = along + 1j * zr
    q0 = 1j * zr
    env = (q0 / q) * np.exp(-1j * k * rho2 / (2.0 * q))
    return env * np.exp(-1j * k * along)


def ss_moments(
    sc: SSScene,
    n_e: int,
    n_p: int,
    amps: tuple[complex, complex] = (1.0 + 0j, 1.0 + 0j),
    beam_shift: bool = True,
    lam: float = LAM,
) -> dict:
    """Dense emitter sums on the detector: ``sum_e |U_a|^2``, ``sum_e |U_b|^2``, ``sum_e U_a conj(U_b)``. The second
    emitter axis takes every fifth node (it enters only at second order, ``k d a^2 / 2``)."""
    ax = (np.arange(n_p) - n_p / 2 + 0.5) * (2 * sc.half / n_p)
    yy, zz = np.meshgrid(ax, ax, indexing="ij")
    es = (np.arange(n_e) - n_e / 2 + 0.5) * (sc.a / n_e)
    ia, ib, m = np.zeros_like(yy), np.zeros_like(yy), np.zeros_like(yy, dtype=complex)
    for ye in es:
        for ze in es[:: max(1, n_e // 5)]:
            ua = amps[0] * emitter_field(sc, ye, ze, "a", yy, zz, lam, beam_shift)
            ub = amps[1] * emitter_field(sc, ye, ze, "b", yy, zz, lam, beam_shift)
            ia += np.abs(ua) ** 2
            ib += np.abs(ub) ** 2
            m += ua * np.conj(ub)
    return {"ia": ia, "ib": ib, "m": m, "axis": ax}


def ss_maps_on(
    sc: SSScene,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    n_ex: int,
    n_ey: int,
    lam: float = LAM,
) -> dict:
    """The moments of ``ss_moments`` on a detector's pixels: D1 has u = +Y, v = normal x u = -Z, maps (ny, nx). Emitter
    local x is bench Y, local y is bench Z, both midpoint grids with equal weights, so the sums are means."""
    yy, zz = np.meshgrid(u_axis, -v_axis, indexing="xy")
    ex = (np.arange(n_ex) - n_ex / 2 + 0.5) * (sc.a / n_ex)
    ey = (np.arange(n_ey) - n_ey / 2 + 0.5) * (sc.a / n_ey)
    ia, ib, m = np.zeros_like(yy), np.zeros_like(yy), np.zeros_like(yy, dtype=complex)
    for ye in ex:
        for ze in ey:
            ua = emitter_field(sc, ye, ze, "a", yy, zz, lam)
            ub = emitter_field(sc, ye, ze, "b", yy, zz, lam)
            ia += np.abs(ua) ** 2
            ib += np.abs(ub) ** 2
            m += ua * np.conj(ub)
    n = n_ex * n_ey
    return {"ia": ia / n, "ib": ib / n, "m": m / n}


def vector_sum(mom: dict, ea: np.ndarray, eb: np.ndarray) -> dict:
    """``I = sum_c |E_a,c U_a + E_b,c U_b|^2`` expanded; ea, eb are the arms' global Jones vectors (3-vectors)."""
    ia, ib, m = mom["ia"], mom["ib"], mom["m"]
    ov = complex(np.vdot(eb, ea))
    aa, bb = float(np.vdot(ea, ea).real), float(np.vdot(eb, eb).real)
    return {
        "I_vec": aa * ia + bb * ib + 2.0 * np.real(ov * m),
        "I_scal": ia + ib + 2.0 * np.real(m),
        "V_area_scal": float(2.0 * np.abs(m.sum()) / (ia.sum() + ib.sum())),
        "V_area_vec": float(2.0 * np.abs(ov * m.sum()) / (aa * ia.sum() + bb * ib.sum())),
    }


def v_ref_integral(sc: SSScene, lam: float = LAM) -> float:
    """Plan §6.4: |(1/a) int exp(i k d (cos a + sin a)) dx_e|, a = x_e / f (the other axis contributes 1)."""
    x = (np.arange(4000) - 2000 + 0.5) * (sc.a / 4000)
    al = x / sc.f
    return float(np.abs(np.mean(np.exp(1j * 2 * np.pi / lam * sc.d * (np.cos(al) + np.sin(al))))))


def s_s_table() -> dict:
    out = {}
    x_jones = np.array([1.0, 0.0, 0.0], dtype=complex)
    for d in (0.0, 0.066, 0.133, 0.265, 0.400, 0.663, 1.391):
        sc = SSScene(d=d)
        o_d = float(np.exp(-(d**2) / (2 * sc.w**2)))
        row = {"u": sc.a * d / (LAM * sc.f), "V_ref_plan": v_ref_integral(sc), "O": o_d}
        mom = ss_moments(sc, 200, 96)
        for dpsi in (0.0, 30.0, 45.0, 60.0, 89.0, 90.0):
            c, s = np.cos(np.radians(dpsi)), np.sin(np.radians(dpsi))
            eb = np.array([c, s, 0.0], dtype=complex)
            res = vector_sum(mom, x_jones, eb)
            row[f"V_area/O @dpsi={dpsi:g}"] = res["V_area_vec"] / o_d
            row[f"ratio @dpsi={dpsi:g}"] = res["V_area_vec"] / max(res["V_area_scal"], 1e-300)
        out[f"d={d}"] = row
    return out


# ---------------------------------------------------------------- planted defects: each estimator above must trip
def planted() -> list[dict]:
    res = []
    # D1: metal sign dropped (E' = +reflect(E)): the basis rule must fail on any odd chain
    j = np.array([0.6, 0.8], dtype=complex)
    ez, ca, _ = scene_chains()["S-MZ D2 (1,3)"]
    bad = run_chain(ez, j, ca, metal_sign=+1.0)
    err = float(np.linalg.norm(bad["E"] - plan_rule_E(bad, j)))
    res.append({"name": "metal sign dropped trips the basis rule", "err": err, "ok": err > 0.5})
    # D2: s-pol, odd difference: scalar and vector must be complementary: a V estimator only comparing V would pass
    sc = SSScene(d=0.0)
    ex = np.array([1.0, 0.0, 0.0], dtype=complex)
    mom = ss_moments(sc, 20, 64)
    good = vector_sum(mom, ex, ex)
    odd = vector_sum(mom, ex, -ex)
    rel = float(np.linalg.norm(odd["I_vec"] - good["I_scal"]) / np.linalg.norm(good["I_scal"]))
    res.append(
        {
            "name": "odd parity: same V, intensity opposite",
            "V_good": good["V_area_vec"],
            "V_odd": odd["V_area_vec"],
            "rel_L2": rel,
            "ok": rel > 0.9 and abs(good["V_area_vec"] - odd["V_area_vec"]) < 1e-12,
        }
    )
    # D3: M = 3 emitter sum against dense at u = 1.509 trips the V_area estimator
    sc = SSScene(d=0.400)
    v_dense = vector_sum(ss_moments(sc, 200, 96), ex, ex)["V_area_vec"]
    v_m3 = vector_sum(ss_moments(sc, 3, 96), ex, ex)["V_area_vec"]
    res.append({"name": "M = 3 sum trips V_area", "dense": v_dense, "M3": v_m3, "ok": abs(v_m3 - v_dense) > 0.02})
    # D4: no beam shift: pixel-level intensity differs on a sheared far-field case
    sc = SSScene(d=0.2, a=1.0)
    with_s = vector_sum(ss_moments(sc, 200, 96), ex, ex)["I_scal"]
    no_s = vector_sum(ss_moments(sc, 200, 96, beam_shift=False), ex, ex)["I_scal"]
    rel = float(np.linalg.norm(no_s - with_s) / np.linalg.norm(with_s))
    res.append({"name": "beam shift off trips the intensity", "rel_L2": rel, "ok": rel > 5e-3})
    # D5: dropped component: Z of a tilted arm, an in-plane polarization: orthogonal V from (X, Y) only is not the 3D V
    th = np.radians(10.0)
    ea = np.array([np.cos(th), 0.0, np.sin(th)], dtype=complex)  # tilted arm in xz, polarized in the plane
    eb = np.array([np.cos(th), 0.0, -np.sin(th)], dtype=complex)
    full = abs(np.vdot(eb, ea))
    xy = abs(np.vdot(eb[:2], ea[:2]))
    res.append(
        {"name": "dropping Z changes the overlap", "full": float(full), "xy": float(xy), "ok": abs(full - xy) > 0.01}
    )
    return res


# ---------------------------------------------------------------- the preamble's sign test for anything with phase
def lens_sign_test() -> dict:
    """Converging f = 100 mm PARAXIAL lens exp(+i k r^2 / 2f) with H = exp(-i k_z ds) must focus at +100 mm."""
    lam, f, w, n, dx = 0.53e-3, 100.0, 0.3, 256, 0.02
    k = 2 * np.pi / lam
    x = (np.arange(n) - n / 2) * dx
    xx, yy = np.meshgrid(x, x, indexing="ij")
    r2 = xx**2 + yy**2
    u0 = np.exp(-r2 / w**2) * np.exp(+1j * k * r2 / (2 * f))
    fx = sfft.fftfreq(n, dx)
    fxx, fyy = np.meshgrid(fx, fx, indexing="ij")
    kz = np.sqrt((k**2 - (2 * np.pi * fxx) ** 2 - (2 * np.pi * fyy) ** 2).astype(complex))
    peaks = {}
    a0 = sfft.fft2(sfft.ifftshift(u0))
    for z in (70.0, 85.0, 100.0, 115.0, 130.0):
        u = sfft.fftshift(sfft.ifft2(a0 * np.exp(-1j * kz * z)))
        peaks[z] = float(np.max(np.abs(u) ** 2))
    bad = sfft.fftshift(sfft.ifft2(a0 * np.exp(+1j * kz * 100.0)))
    return {
        "peak_by_z": peaks,
        "best_z": max(peaks, key=peaks.get),
        "wrong_sign_peak_at_100": float(np.max(np.abs(bad) ** 2)),
        "ok": max(peaks, key=peaks.get) == 100.0 and float(np.max(np.abs(bad) ** 2)) < 0.1 * peaks[100.0],
    }


# ---------------------------------------------------------------- cost model: toy job, same structure in three modes
def toy_job(mode: str, n_f: int, n_d: int, m_e: int, n_sig: int, seed: int = 0) -> float:
    """Scalar: per emitter x wavelength x arm, one ASM replay, bilinear sampling on the detector, accumulate.
    ``jones``: the same with E_a,c for c in X, Y, Z accumulated (literal three-component sum).
    ``two``: x and y replayed separately (different input amplitudes), then the literal sum.
    Returns seconds. A model of the ratio only: pocketfft's plan cache stays warm between calls."""
    rng = np.random.default_rng(seed)
    dx = 0.0625
    x = (np.arange(n_f) - n_f / 2) * dx
    xx, yy = np.meshgrid(x, x, indexing="ij")
    u0 = np.exp(-(xx**2 + yy**2) / 4.0).astype(np.complex64)
    fx = sfft.fftfreq(n_f, dx)
    fxx, fyy = np.meshgrid(fx, fx, indexing="ij")
    px = (rng.random((n_d, n_d)) * 0.9 + 0.05) * (n_f - 2)
    py = (rng.random((n_d, n_d)) * 0.9 + 0.05) * (n_f - 2)
    ix, iy = px.astype(np.int32), py.astype(np.int32)
    tx, ty = (px - ix).astype(np.float32), (py - iy).astype(np.float32)
    ez = np.exp(-1j * rng.random((n_d, n_d))).astype(np.complex64)
    ea = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.complex64)
    eb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.complex64)
    acc = np.zeros((n_d, n_d), dtype=np.float64)
    t0 = time.perf_counter()
    for i_e in range(m_e):
        for i_s in range(n_sig):
            lam = 0.53e-3 * (1.0 + 1e-3 * i_s)
            k = 2 * np.pi / lam
            h = np.exp(-1j * (250.0 + i_e) * (lam / 2) * (2 * np.pi) * (fxx**2 + fyy**2) / 1.0).astype(np.complex64)

            def replay(u: np.ndarray, h: np.ndarray = h) -> np.ndarray:
                return sfft.ifft2(sfft.fft2(u) * h)

            def sample(u: np.ndarray, k: float = k) -> np.ndarray:
                v = (
                    u[ix, iy] * (1 - tx) * (1 - ty)
                    + u[ix + 1, iy] * tx * (1 - ty)
                    + u[ix, iy + 1] * (1 - tx) * ty
                    + u[ix + 1, iy + 1] * tx * ty
                )
                return v * np.exp(-1j * k * 1e-3).astype(np.complex64) * ez

            if mode == "scalar":
                ua, ub = sample(replay(u0)), sample(replay(u0))
                acc += np.abs(ua + ub).astype(np.float64) ** 2
            elif mode == "jones":
                ua, ub = sample(replay(u0)), sample(replay(u0))
                for c in range(3):
                    acc += np.abs(ea[0, c] * ua + eb[0, c] * ub).astype(np.float64) ** 2
            elif mode == "two":
                uax, uay = sample(replay(u0)), sample(replay(u0))
                ubx, uby = sample(replay(u0)), sample(replay(u0))
                for c in range(3):
                    acc += (
                        np.abs(ea[0, c] * uax + ea[1, c] * uay + eb[0, c] * ubx + eb[1, c] * uby).astype(np.float64)
                        ** 2
                    )
            else:
                raise ValueError(mode)
    return time.perf_counter() - t0


def cost_model() -> dict:
    out = {}
    for n_f, n_d in ((256, 256), (128, 256), (256, 512)):
        ts: dict[str, list[float]] = {"scalar": [], "jones": [], "two": []}
        for _ in range(3):
            for mode in ts:
                ts[mode].append(toy_job(mode, n_f, n_d, 8, 2))
        med = {m: float(np.median(v)) for m, v in ts.items()}
        out[f"{n_f}/{n_d}"] = {
            "ms_median": {m: round(1e3 * v, 1) for m, v in med.items()},
            "ratio_jones_median": med["jones"] / med["scalar"],
            "ratio_two_median": med["two"] / med["scalar"],
            "ratio_jones_max": max(ts["jones"]) / max(ts["scalar"]),
            "ratio_two_max": max(ts["two"]) / max(ts["scalar"]),
        }
    return out


def main() -> int:
    t0 = time.perf_counter()
    report = {
        "lens_sign": lens_sign_test(),
        "jones": jones_table(),
        "planted": planted(),
        "s_s": s_s_table(),
        "cost": cost_model(),
    }
    report["seconds"] = time.perf_counter() - t0
    print(json.dumps(report, indent=1, default=str))
    bad = [p["name"] for p in report["planted"] if not p["ok"]]
    if bad or not report["lens_sign"]["ok"]:
        print("PLANTED DEFECT NOT CAUGHT:", bad, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
