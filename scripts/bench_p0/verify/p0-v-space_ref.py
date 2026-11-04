"""Independent references for the spatial-coherence scenes (verifier p0-v-space, plan 6.4, 6.4b, S-LI).

Written from the plan's stated geometry before any code under test was read. Imports only numpy. Nothing here goes
through `scripts/bench_p0/proto/*`, an experiment script, or `references.py`.

Physics (D18 rev2): fields go as exp(+iwt - ikz), phase = -k*OPL, ASM uses H = exp(-i kz dz), the ideal lens transmits
exp(+i k r^2 / 2f).

One emitter behind an ideal collimator of focal length f, emission axis parallel to the optical axis, emission radius
w = theta*f at the lens. After the lens the field is a tilted Gaussian beam with its waist at the lens:

    U(y, z; Z) = (q0 / q) exp(-ik r^2 / 2q) exp(-ik (c Z + s_y y + s_z z)),  q = Z + i zR, q0 = i zR, zR = k w^2 / 2
    s_y = -y_e / f, s_z = -z_e / f, c = sqrt(1 - s_y^2 - s_z^2)
    r^2 = (y - y_e - s_y Z / c)^2 + (z - z_e - s_z Z / c)^2

Arms are unfolded by hand from the mirror coordinates, see `mz_arms` and `mich_arms`. `asm_field` is the plain ASM of
the
same emitter, used to check the closed form. `self_checks` holds the preamble's sign test and this module's controls.

Run: `uv run python scripts/bench_p0/verify/p0-v-space_ref.py` prints every reference number this verifier quotes.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import numpy as np

LAM_UM = 0.53
LAM = LAM_UM * 1e-3


def k0(lam: float = LAM) -> float:
    return 2.0 * np.pi / lam


def midpoints(a: float, m: int, center: float = 0.0) -> np.ndarray:
    """Uniform midpoint nodes on a full width a."""
    return center + a * ((np.arange(m) + 0.5) / m - 0.5)


def det_axis(n: int, half: float) -> np.ndarray:
    """Pixel i at (i - n//2) d, d = 2 half / n: the job's detector convention (compose.Detector)."""
    return (np.arange(n) - n // 2) * (2.0 * half / n)


@dataclass(frozen=True)
class Arm:
    """One unfolded arm: straight path length from the lens to the detector and detector-plane offset of the axis."""

    length: float
    shift_y: float = 0.0
    shift_z: float = 0.0


def mz_arms(d: float = 0.0, big_l: float = 100.0, lens_to_bs: float = 50.0, bs_to_det: float = 50.0) -> tuple[Arm, Arm]:
    """S-MZ, M_A moved +x by d: reflections BS1:T, M_A:R, BS2:R and BS1:R, M_B:R, BS2:T unfolded by hand.

    M_A: plane x - y = L + d maps (x, y) -> (y + L + d, x - L - d). BS2: plane x = y maps (x, y) -> (y, x). Their
    composition is the translation (-(L + d), +(L + d)), so on D1 (x = L + 50) the A axis sits at y = L + d, a shear of
    +d, after an extra path d. Arm B composes to (-L, +L): no shear. D2 gives the same two arms in its own coordinate
    (u = bench x): arm A has one reflection, (x, y) -> (y + L + d, x - L - d), arm B three.
    """
    base = lens_to_bs + 2.0 * big_l + bs_to_det
    return Arm(base + d, shift_y=d), Arm(base)


def mich_arms(offset: float = 0.0, lens_to_bs: float = 50.0, arm: float = 100.0, bs_to_det: float = 50.0):
    """S-Mich, M1 moved +y by offset. No shear on either arm, the OPD is 2*offset along the axis."""
    base = lens_to_bs + 2.0 * arm + bs_to_det
    return Arm(base + 2.0 * offset), Arm(base)


def dense_two_arm(
    arms: tuple[Arm, Arm],
    ax: float,
    ay: float,
    mx: int,
    my: int,
    f: float,
    w: float,
    grid_y: np.ndarray,
    grid_z: np.ndarray,
    lam: float = LAM,
    centre: tuple[float, float] = (0.0, 0.0),
    beam_shift: bool = True,
    pts_y: np.ndarray | None = None,
    pts_z: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Direct sum over an emitter grid, arrays indexed [i_y, i_z]. Axis y carries the shear (emitter local x in the
    S-MZ frame), axis z the other. Scale: an on-axis emitter's beam is 1 at the lens; arm coefficients are not applied.

    With beam_shift=False the planted defect keeps every emitter's beam on the axis (phase-only).
    `pts_y`, `pts_z` replace the midpoint grids: an asymmetric emitter set.
    """
    k = k0(lam)
    zr = 0.5 * k * w**2
    ye = midpoints(ax, mx, centre[0]) if pts_y is None else np.asarray(pts_y)
    ze = midpoints(ay, my, centre[1]) if pts_z is None else np.asarray(pts_z)
    sy = -ye / f
    sz = -ze / f
    fa, fb = arms
    qa, qb = fa.length + 1j * zr, fb.length + 1j * zr
    ia = np.zeros((grid_y.size, grid_z.size))
    ib = np.zeros_like(ia)
    mutual = np.zeros_like(ia, dtype=complex)
    for ze_j, sz_j in zip(ze, sz, strict=True):
        c = np.sqrt(1.0 - sy**2 - sz_j**2)
        walk_a = sy * fa.length / c if beam_shift else 0.0 * c
        walk_b = sy * fb.length / c if beam_shift else 0.0 * c
        cen_a = (ye if beam_shift else 0.0 * ye) + walk_a + fa.shift_y
        cen_b = (ye if beam_shift else 0.0 * ye) + walk_b + fb.shift_y
        ya = (
            np.sqrt(1j * zr / qa)
            * np.exp(-0.5j * k * (grid_y[None, :] - cen_a[:, None]) ** 2 / qa)
            * np.exp(-1j * k * sy[:, None] * (grid_y[None, :] - fa.shift_y))
        )
        yb = (
            np.sqrt(1j * zr / qb)
            * np.exp(-0.5j * k * (grid_y[None, :] - cen_b[:, None]) ** 2 / qb)
            * np.exp(-1j * k * sy[:, None] * (grid_y[None, :] - fb.shift_y))
        )
        # The z centre depends on y_e only through 1/c: under 1e-5 mm in every scene here, so its mean is used.
        z0 = (ze_j if beam_shift else 0.0) + (sz_j * float(np.mean(1.0 / c)) if beam_shift else 0.0) * 1.0
        zc_a = (ze_j + sz_j * fa.length * float(np.mean(1.0 / c))) if beam_shift else 0.0
        zc_b = (ze_j + sz_j * fb.length * float(np.mean(1.0 / c))) if beam_shift else 0.0
        del z0
        za = (
            np.sqrt(1j * zr / qa)
            * np.exp(-0.5j * k * (grid_z[None, :] - zc_a) ** 2 / qa)
            * np.exp(-1j * k * sz_j * grid_z[None, :])
        )
        zb = (
            np.sqrt(1j * zr / qb)
            * np.exp(-0.5j * k * (grid_z[None, :] - zc_b) ** 2 / qb)
            * np.exp(-1j * k * sz_j * grid_z[None, :])
        )
        relative = np.exp(-1j * k * c * (fa.length - fb.length))
        ia += (np.abs(ya) ** 2).sum(axis=0)[:, None] * (np.abs(za) ** 2)
        ib += (np.abs(yb) ** 2).sum(axis=0)[:, None] * (np.abs(zb) ** 2)
        mutual += (ya * np.conj(yb) * relative[:, None]).sum(axis=0)[:, None] * (za * np.conj(zb))
    n = ye.size * ze.size
    return {"ia": ia / n, "ib": ib / n, "mutual": mutual / n}


def field_one(
    arm: Arm, ye: float, ze: float, f: float, w: float, grid_y: np.ndarray, grid_z: np.ndarray, lam: float = LAM
) -> np.ndarray:
    """One emitter, one arm, indexed [i_y, i_z], with the full axial phase referenced to the lens plane."""
    k = k0(lam)
    zr = 0.5 * k * w**2
    sy, sz = -ye / f, -ze / f
    c = np.sqrt(1.0 - sy**2 - sz**2)
    q = arm.length + 1j * zr
    cy = ye + sy * arm.length / c + arm.shift_y
    cz = ze + sz * arm.length / c + arm.shift_z
    yy = grid_y[:, None]
    zz = grid_z[None, :]
    # The emitter's own constant -k (ye^2 + ze^2) / 2f comes from the spherical wave; both arms share it.
    common = np.exp(-0.5j * k * (ye**2 + ze**2) / f)
    return (
        common
        * (1j * zr / q)
        * np.exp(-0.5j * k * ((yy - cy) ** 2 + (zz - cz) ** 2) / q)
        * np.exp(-1j * k * (c * arm.length + sy * (yy - arm.shift_y) + sz * (zz - arm.shift_z)))
    )


def asm_field(
    ye: float,
    ze: float,
    f: float,
    w: float,
    length: float,
    half: float,
    n: int,
    lam: float = LAM,
    spherical_exact: bool = True,
    lens_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """The same field by a plain ASM from a point emitter, ideal lens, free space: the check on the closed form. The
    grid is the ASM's own (no replay). The emitter's Gaussian weight is centred on its own axis at the lens."""
    k = k0(lam)
    xs = det_axis(n, half)
    dx = 2.0 * half / n
    yy = xs[:, None]
    zz = xs[None, :]
    rho2 = (yy - ye) ** 2 + (zz - ze) ** 2
    path = np.sqrt(f**2 + rho2) - f if spherical_exact else rho2 / (2.0 * f)
    field = np.exp(-rho2 / w**2) * np.exp(-1j * k * path) * np.exp(lens_sign * 0.5j * k * (yy**2 + zz**2) / f)
    # The array's first sample is at -half: shift so that the FFT's origin is the coordinate origin.
    centred = np.fft.ifftshift(field)
    fx = np.fft.fftfreq(n, dx) * 2.0 * np.pi
    kz = np.sqrt((k**2 - fx[:, None] ** 2 - fx[None, :] ** 2).astype(complex))
    out = np.fft.ifft2(np.fft.fft2(centred) * np.exp(-1j * kz * length))
    return np.fft.fftshift(out), xs


def v_area_from(dense: dict, d: float, w: float) -> float:
    """Plan 6.4: V_area = |sum mutual| / (1/2 sum (Ia + Ib)) / O(d), O(d) = exp(-d^2 / 2 w^2)."""
    denominator = 0.5 * (dense["ia"].sum() + dense["ib"].sum()) * np.exp(-(d**2) / (2 * w**2))
    return float(np.abs(dense["mutual"].sum()) / denominator)


def v_pixel_map(dense: dict) -> np.ndarray:
    """Pixel V, the value a fringe map shows: 2|Gamma_ab| / (I_a + I_b)."""
    return 2.0 * np.abs(dense["mutual"]) / np.maximum(dense["ia"] + dense["ib"], 1e-300)


def v_ref_1d(d: float, a: float, f: float, lam: float = LAM, n: int = 400001) -> float:
    """Plan 6.4a: |(1/a) int exp(i k d (cos alpha + sin alpha)) dx_e|, alpha = x_e/f."""
    alpha = midpoints(a, n) / f
    return float(np.abs(np.mean(np.exp(1j * k0(lam) * d * (np.cos(alpha) + np.sin(alpha))))))


def v_ref_2d(d: float, ax: float, ay: float, f: float, lam: float = LAM, nx: int = 8001, ny: int = 401) -> float:
    """The same integral over both emitter axes, without the small-angle split of the 1-D form. Pure phase, no beam."""
    xs = midpoints(ax, nx)[:, None] / f
    ys = midpoints(ay, ny)[None, :] / f
    c = np.sqrt(1.0 - xs**2 - ys**2)
    return float(np.abs(np.mean(np.exp(1j * k0(lam) * d * (c + xs)))))


def d_for_u(u: float, a: float, f: float, lam: float = LAM) -> float:
    return u * lam * f / a


def s_ts_table(
    d_um: float, delta_um: float, a: float = 0.2, f: float = 100.0, n_lam: int = 4001, n_x: int = 2001
) -> float:
    """Plan 6.4b table: Gaussian in wavelength, 530/30 nm, area V integrated densely."""
    lam0, fwhm = 530.0e-6, 30.0e-6
    sig = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    lams = lam0 + sig * np.linspace(-7.0, 7.0, n_lam)
    weight = np.exp(-0.5 * ((lams - lam0) / sig) ** 2)
    weight = weight / weight.sum()
    alpha = midpoints(a, n_x)[:, None] / f
    phase = 2.0 * np.pi * (delta_um * 1e-3 * np.cos(alpha) + d_um * 1e-3 * np.sin(alpha)) / lams[None, :]
    return float(np.abs((np.exp(1j * phase).mean(axis=0) * weight).sum()))


def rect_conv_gauss(x: np.ndarray, a: float, w: float) -> np.ndarray:
    """1-D rect(width a) convolved with exp(-2 r^2 / w^2), per unit emitter length, peak 1 for a wide rect: the
    emitters are the fraction of the rect under a Gaussian of integral sqrt(pi/2) w."""
    from math import erf

    s = np.sqrt(2.0) / w
    vec = np.vectorize(erf)
    return 0.5 * np.sqrt(np.pi / 2.0) * w * (vec(s * (x + a / 2.0)) - vec(s * (x - a / 2.0)))


def self_checks() -> dict[str, object]:
    """The sign test and the controls of the closed form. Each can fail: the flipped lens and the wrong mirror do."""
    out: dict[str, object] = {}
    f, w = 100.0, 2.0
    half, n = 12.0, 1024
    # Sign (preamble): an f = 100 lens focuses a collimated beam at +100. A plane wave through the lens, then ASM.
    k = k0()
    xs = det_axis(n, half)
    dx = 2.0 * half / n
    rr = xs[:, None] ** 2 + xs[None, :] ** 2
    for name, sign in (("converging", 1.0), ("flipped_lens_control", -1.0)):
        field = np.fft.ifftshift(np.exp(-rr / w**2) * np.exp(sign * 0.5j * k * rr / f))
        fx = np.fft.fftfreq(n, dx) * 2.0 * np.pi
        kz = np.sqrt((k**2 - fx[:, None] ** 2 - fx[None, :] ** 2).astype(complex))
        spectrum = np.fft.fft2(field)
        peaks = []
        zs = np.arange(40.0, 161.0, 10.0)
        for z in zs:
            peaks.append(float(np.abs(np.fft.ifft2(spectrum * np.exp(-1j * kz * z))).max()))
        out[f"sign_{name}_peak_at_z"] = float(zs[int(np.argmax(peaks))])
    # Closed form against the plain ASM, one emitter, amplitude and phase; the on-axis constant is included.
    errs = {}
    for ye, ze, z in ((0.0, 0.0, 300.0), (0.5, 0.0, 300.0), (0.5, -0.5, 302.2), (0.1, 0.1, 301.39)):
        u_asm, axis = asm_field(ye, ze, f, w, z, half, n, spherical_exact=False)
        u_cf = field_one(Arm(z), ye, ze, f, w, axis, axis)
        u_exact, _ = asm_field(ye, ze, f, w, z, half, n, spherical_exact=True)
        errs[f"ye={ye},ze={ze},Z={z}"] = {
            "closed_vs_asm_paraxial_sphere": float(np.linalg.norm(u_asm - u_cf) / np.linalg.norm(u_cf)),
            "closed_vs_asm_exact_sphere": float(np.linalg.norm(u_exact - u_cf) / np.linalg.norm(u_cf)),
        }
    out["closed_form_vs_asm"] = errs
    # Control: the same comparison with the shear sign wrong must fail.
    u_asm, axis = asm_field(0.5, 0.0, f, w, 301.0, half, n, spherical_exact=False)
    wrong = field_one(Arm(301.0), -0.5, 0.0, f, w, axis, axis)
    out["control_wrong_emitter_sign_rel_l2"] = float(np.linalg.norm(u_asm - wrong) / np.linalg.norm(wrong))
    return out


def main() -> int:
    out: dict[str, object] = {"self_checks": self_checks()}

    # Plan 6.4b table, re-integrated.
    out["s_ts_table"] = {
        str(d_um): [round(s_ts_table(d_um, de), 4) for de in (0, 2, 4, 8, 16)]
        for d_um in (0, 66, 133, 265, 400, 663, 1391)
    }

    # Plan 6.4 half-integer u: phase-only references, |sinc| and the 2-D form.
    half_u = {}
    for u in (0.5, 1.5, 2.5, 5.5, 10.5, 30.5, 41.5):
        d = d_for_u(u, 1.0, 100.0)
        half_u[str(u)] = {
            "d_mm": d,
            "abs_sinc": abs(np.sinc(u)),
            "v_ref_1d": v_ref_1d(d, 1.0, 100.0),
            "v_ref_2d_1x1": v_ref_2d(d, 1.0, 1.0, 100.0),
        }
    out["half_integer_phase_only"] = half_u

    # S-EV and S-EV' from the plan's parameters, on a fine grid: the beam-shift model with both arms' q.
    ev = {}
    for name, a, f_, w_, opd, half_grid in (("S-EV", 2.0, 50.0, 2.0, 1.2, 13.0), ("S-EV'", 1.0, 100.0, 0.4, 19.2, 2.6)):
        arms = mich_arms(offset=opd / 2.0)
        grid = np.linspace(-half_grid, half_grid, 513)
        zgrid = np.linspace(-3.0 * w_, 3.0 * w_, 65)
        dense = dense_two_arm(arms, a, 0.01, 2001, 3, f_, w_, grid, zgrid)
        pix = v_pixel_map(dense)
        ii = dense["ia"] + dense["ib"]
        c_y, c_z = grid.size // 2, zgrid.size // 2
        phase_only = np.abs(np.mean(np.exp(1j * k0() * opd * (np.cos(midpoints(a, 200001) / f_) - 1.0))))
        # The closed form of the overlap: free space is unitary, so the shift overlaps at the waist w, not at w(Z).
        s = midpoints(a, 200001) / f_
        overlap_waist = np.exp(-((s * opd) ** 2) / (2.0 * w_**2))
        zr = 0.5 * k0() * w_**2
        w_z = w_ * np.sqrt(1.0 + (300.0 / zr) ** 2)
        overlap_detector = np.exp(-((s * opd) ** 2) / (2.0 * w_z**2))
        phase = np.exp(1j * k0() * opd * (np.cos(s) - 1.0))
        ev[name] = {
            "v_area": v_area_from(dense, 0.0, w_),
            "v_area_phase_only": float(phase_only),
            "v_area_overlap_at_waist_closed": float(np.abs(np.mean(phase * overlap_waist))),
            "v_area_overlap_real_w_detector_model": float(np.abs(np.mean(phase * overlap_detector))),
            "pixel_v_centre": float(pix[c_y, c_z]),
            "pixel_v_intensity_weighted": float((pix * ii).sum() / ii.sum()),
            "S_over_w_nominal": a * abs(1.0 - 300.0 / f_) / w_,
            "w_detector": float(w_z),
        }
    out["s_ev"] = ev

    # The tilt rule of S-EV at its grids.
    alpha = 2.0 / 2.0 / 50.0
    out["s_ev_tilt_rule"] = {
        str(half_grid): {
            "phase_step_256": k0() * alpha * 2 * half_grid / 256,
            "phase_step_2048": k0() * alpha * 2 * half_grid / 2048,
            "n_needed_pi_over_2": k0() * alpha * 2 * half_grid / (np.pi / 2.0),
        }
        for half_grid in (6.0, 10.0, 10.024, 13.0)
    }

    # S-LI imaging numbers.
    lens_w = 0.01 * 400.0
    w_local = LAM * 400.0 / (np.pi * lens_w)
    out["s_li"] = {
        "w_lens_mm": lens_w,
        "w_local_mm": w_local,
        "S_over_w_local": 0.1 / w_local,
        "rule_M_3S_over_w": 3.0 * 0.1 / w_local,
    }
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
