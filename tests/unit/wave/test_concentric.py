"""Concentric exact-sphere transfer (wave/propagators/concentric.py), RC-1 alternative 1.

W1 uses analytic oracles only (registry conflict C6): exact spheres and cylinders, a direct
full-field BL-ASM in 1-D, and paraxial astigmatic Gaussians. The trace-backed cases
(AL100200G, cyl45.zmx, MPD124) are added in W4.
"""

import importlib
import math
import tomllib
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
import scipy.fft as sfft

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import (
    FRESNEL_VALIDITY_MAX_RAD,
    Field,
    Medium,
    PilotState,
    PopCase,
    Propagator,
)
from optray.wave.pilot import fresnel_eps_rad
from optray.wave.propagators.concentric import (
    ConcentricTransfer,
    concentric,
    reference_opl,
    reference_phase,
)

_CONST = tomllib.loads((Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
OP = _CONST["operator"]
CONC = OP["concentric"]
AC10 = _CONST["ac10"]

WL_UM = 0.5875618
WL_MM = WL_UM * 1e-3
K0 = 2 * math.pi / WL_MM
FORMULA_REL = 1e-12  # float round-off of the shared RC-1 formula (pilot.fresnel_eps_rad)


def fresnel_validity(k_m, ds, sin_t):
    """RC-1 ε_F through the shared pilot.fresnel_eps_rad, in (k_m, Δs, sinθ) form."""
    return fresnel_eps_rad(k_m / K0, WL_UM, ds, math.asin(sin_t))


# AL100200G-like glass segment (plan l.130-133): converging sphere inside the lens.
N_GLASS = 1.5195
R1_GLASS = -300.0  # signed (D18): focus 300 mm downstream
T_GLASS = 19.0
A_FILL = 42.5  # 85 mm fill -> edge sinθ ≈ 0.14


def _grid(shape, dx, dy):
    ny, nx = shape
    return (np.arange(nx) - nx // 2)[None, :] * dx, (np.arange(ny) - ny // 2)[:, None] * dy


def _field(u, dx, dy=None, *, n=1.0, s_mm=0.0, rep="plane", ref_R=None, frame=IDENTITY_FRAME):
    return Field(
        u=np.asarray(u, np.complex64),
        dx=dx,
        dy=dx if dy is None else dy,
        wl0_um=WL_UM,
        n=n,
        s_mm=s_mm,
        representation=rep,
        ref_Q=None,
        ref_R=ref_R,
        frame=frame,
    )


def _pilot_waist(s_waist, z_r, n=1.0, s_mm=0.0, theta=0.0):
    """Pilot with principal axes at θ: physical q_i = (s − s_waist_i) + i·zR_i, Q = R diag(q/n) Rᵀ."""
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    q = np.diag([(s_mm - sw + 1j * zr) / n for sw, zr in zip(s_waist, z_r, strict=True)])
    return PilotState(rot @ q @ rot.T, s_mm, n, WL_UM, IDENTITY_FRAME)


def _sphere_phase(r2, radius, n):
    """D18 exact sphere, written independently of the module: −k0·n·sgn(R)·(√(r² + R²) − |R|)."""
    return -K0 * n * math.copysign(1.0, radius) * (np.sqrt(r2 + radius**2) - abs(radius))


def _super_gauss(r, a, order=16):
    return np.exp(-((r / a) ** order))


def _wrms_waves(err, weight):
    """Intensity-weighted RMS (waves) of a phase error after piston removal."""
    w = weight / weight.sum()
    e = err - (w * err).sum()
    return math.sqrt(float((w * e**2).sum())) / (2 * math.pi)


def _radial_unwrap(wrapped, r, dr):
    """Unwrap a smooth, rotationally symmetric phase map against its unwrapped centre-row profile."""
    ny, nx = wrapped.shape
    row = np.unwrap(wrapped[ny // 2, nx // 2 :])
    prof = np.interp(r, np.arange(row.size) * dr, row)
    return wrapped + 2 * math.pi * np.round((prof - wrapped) / (2 * math.pi))


# --------------------------------------------------------------------------- protocol and helpers


def test_entrypoint_and_protocol():
    module, attr = ENTRYPOINTS["propagator.concentric"].split(":")
    assert getattr(importlib.import_module(module), attr) is concentric
    assert isinstance(concentric, Propagator)


def test_fresnel_validity_formula_and_switch():
    assert OP["fresnel_validity_max_rad"] == FRESNEL_VALIDITY_MAX_RAD
    k_m = K0 * N_GLASS
    sin_t = A_FILL / math.hypot(A_FILL, R1_GLASS)
    eps = fresnel_validity(k_m, T_GLASS, sin_t)
    assert eps == pytest.approx(k_m * T_GLASS * sin_t**4 / 8, rel=FORMULA_REL)
    assert fresnel_validity(k_m, -T_GLASS, sin_t) == eps  # |Δs|
    assert eps > FRESNEL_VALIDITY_MAX_RAD  # AL100200G glass segment must leave the Fresnel route
    assert fresnel_validity(k_m, T_GLASS, 0.01) < FRESNEL_VALIDITY_MAX_RAD


def test_reference_reduces_to_d18_sphere_and_is_ray_consistent():
    x, y = np.meshgrid(np.linspace(-40, 40, 41), np.linspace(-30, 30, 31))
    for radius in (R1_GLASS, 120.0):
        np.testing.assert_allclose(
            reference_phase(x, y, (radius, radius), K0, N_GLASS),
            _sphere_phase(x**2 + y**2, radius, N_GLASS),
            rtol=1e-12,
            atol=1e-9,
        )
    # Anamorphic: quadratic limit is the astigmatic pilot wavefront (u²/R_u + v²/R_v)/2.
    ru, rv = -1.0e4, 3.0e4
    small_x, small_y = x * 1e-2, y * 1e-2
    np.testing.assert_allclose(
        reference_opl(small_x, small_y, (ru, rv)), (small_x**2 / ru + small_y**2 / rv) / 2, rtol=1e-8, atol=1e-18
    )
    # Transport: along a ray t = (u/R_u, v/R_v) is fixed and F grows by Δs·(√(1+|t|²) − 1).
    ru, rv, ds = -100.0, -60.0, 30.0
    u2, v2 = x * (ru + ds) / ru, y * (rv + ds) / rv
    t2 = (x / ru) ** 2 + (y / rv) ** 2
    np.testing.assert_allclose(
        reference_opl(u2, v2, (ru + ds, rv + ds)) - reference_opl(x, y, (ru, rv)),
        ds * (np.sqrt(1 + t2) - 1),
        rtol=1e-10,
        atol=1e-12,
    )


# --------------------------------------------------------------------------- AL100200G glass segment


def _glass_input(n_px, dx):
    x, y = _grid((n_px, n_px), dx, dx)
    amp = _super_gauss(np.sqrt(x**2 + y**2), A_FILL)
    return x, y, amp


def test_glass_segment_matches_exact_sphere():
    """Converging exact sphere in glass (ε_F ≈ 15 rad): output phase vs the exact sphere ≤ λ/20 RMS."""
    dx = 0.2
    x, y, amp = _glass_input(512, dx)
    f = _field(amp, dx, n=N_GLASS, rep="sphere_exact", ref_R=(R1_GLASS, R1_GLASS))
    pilot = _pilot_waist((-R1_GLASS, -R1_GLASS), (1e-3, 1e-3), n=N_GLASS)
    res = concentric(f, pilot, T_GLASS, Medium(N_GLASS, "AL100200G-like"))

    r2 = R1_GLASS + T_GLASS
    m = r2 / R1_GLASS
    out = res.field
    assert out.representation == "sphere_exact" and out.ref_R == (r2, r2)
    assert (out.dx, out.dy) == pytest.approx((dx * m, dx * m), rel=1e-14)
    assert out.s_mm == T_GLASS and out.n == N_GLASS
    assert res.diagnostics["eps_F_rad"] > FRESNEL_VALIDITY_MAX_RAD

    # Exact oracle: the sphere stays a sphere (ref R2), amplitude A(x2·R1/R2)·R1/R2.
    x2, y2 = _grid(out.u.shape, out.dx, out.dy)
    exact_amp = _super_gauss(np.sqrt(x2**2 + y2**2) / m, A_FILL) / m
    u = out.u.astype(np.complex128)
    weight = exact_amp**2
    assert _wrms_waves(np.angle(u), weight) <= CONC["tol_rms_waves"]
    core = exact_amp > 0.5 / m
    assert np.abs(np.abs(u[core]) / exact_amp[core] - 1).max() < 0.02


def test_glass_segment_forced_fresnel_control_fails():
    """Paraxial Fresnel (quadratic reference, Fresnel kernel) on the same segment: error > λ/4 RMS."""
    dx, n_px = 0.08, 1280
    x, y, amp = _glass_input(n_px, dx)
    r2_in = x**2 + y**2
    k_m = K0 * N_GLASS
    r2 = R1_GLASS + T_GLASS
    m = r2 / R1_GLASS
    # Residual of the exact sphere against the quadratic reference −k_m r²/(2R).
    res_q = amp * np.exp(1j * (_sphere_phase(r2_in, R1_GLASS, N_GLASS) + k_m * r2_in / (2 * R1_GLASS)))
    fx = sfft.fftfreq(n_px, dx)
    f2 = fx[None, :] ** 2 + fx[:, None] ** 2
    z_eff = T_GLASS / m
    out_q = sfft.ifft2(sfft.fft2(res_q) * np.exp(1j * math.pi * (WL_MM / N_GLASS) * z_eff * f2)) / m
    rho2 = r2_in * m * m  # output radius² on the scaled grid
    fresnel_phase = np.angle(out_q) - k_m * rho2 / (2 * r2)
    err_wrapped = np.angle(np.exp(1j * (fresnel_phase - _sphere_phase(rho2, r2, N_GLASS))))
    err = _radial_unwrap(err_wrapped, np.sqrt(rho2), dx * m)
    weight = _super_gauss(np.sqrt(r2_in), A_FILL) ** 2
    rms = _wrms_waves(err, weight)
    assert rms > CONC["min_fresnel_control_rms_waves"]

    # The edge error is the RC-1 estimate ε_F = k_m·|Δs|·sin⁴θ/8 (θ at the fill radius).
    i_edge = n_px // 2 + round(A_FILL / dx)
    edge_err = abs(err[n_px // 2, i_edge] - err[n_px // 2, n_px // 2])
    sin_t = A_FILL / math.hypot(A_FILL, R1_GLASS)
    assert edge_err == pytest.approx(fresnel_validity(k_m, T_GLASS, sin_t), rel=0.1)


def test_glass_segment_round_trip_and_energy():
    dx = 0.2
    _, _, amp = _glass_input(512, dx)
    f = _field(amp, dx, n=N_GLASS, rep="sphere_exact", ref_R=(R1_GLASS, R1_GLASS))
    pilot = _pilot_waist((-R1_GLASS, -R1_GLASS), (1e-3, 1e-3), n=N_GLASS)
    med = Medium(N_GLASS, None)
    fwd = concentric(f, pilot, T_GLASS, med)
    p_in = float((np.abs(f.u.astype(np.complex128)) ** 2).sum()) * f.dx * f.dy
    p_out = float((np.abs(fwd.field.u.astype(np.complex128)) ** 2).sum()) * fwd.field.dx * fwd.field.dy
    assert abs(p_out / p_in - 1) <= AC10["tol_rel_power"]
    assert fwd.diagnostics["energy_ratio"] == pytest.approx(p_out / p_in, rel=1e-6)

    back = concentric(fwd.field, fwd.pilot, -T_GLASS, med)  # negative ds (F-asm-12)
    assert back.field.ref_R == pytest.approx((R1_GLASS, R1_GLASS), abs=1e-12)
    assert back.field.dx == pytest.approx(dx, rel=1e-12) and back.field.s_mm == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(back.pilot.Q, pilot.Q, atol=1e-12)
    assert np.abs(back.field.u - f.u).max() < 2e-3


# --------------------------------------------------------------------------- 1-D wave oracle (high NA)


def _asm_1d(u, dx, n, ds):
    """Direct full-field BL-ASM in 1-D (2× padding): the exact scalar oracle."""
    nx = u.size
    buf = np.zeros(2 * nx, np.complex128)
    buf[nx // 2 : nx // 2 + nx] = u
    f = sfft.fftfreq(2 * nx, dx)
    a = n / WL_MM
    kern = np.where(np.abs(f) < a, np.exp(1j * 2 * math.pi * ds * f**2 / (a + np.sqrt(np.abs(a * a - f * f)))), 0)
    return sfft.ifft(sfft.fft(buf) * kern)[nx // 2 : nx // 2 + nx]


def test_cylinder_matches_direct_asm_at_high_na():
    """Cylindrical wave, sinθ ≈ 0.2 in glass (ε_F ≈ 6 rad), vs full-field BL-ASM on a 0.25 µm grid."""
    n, r1, ds, a = 1.5195, -5.0, 2.0, 1.0
    r2 = r1 + ds
    assert fresnel_validity(K0 * n, ds, a / math.hypot(a, r1)) > FRESNEL_VALIDITY_MAX_RAD

    # Oracle on a fine grid.
    dxf = 0.25e-3
    xf = (np.arange(16384) - 8192) * dxf
    amp_f = _super_gauss(np.abs(xf), a, 10)
    u_or = _asm_1d(amp_f * np.exp(1j * _sphere_phase(xf**2, r1, n)), dxf, n, ds)
    res_or = u_or * np.exp(-1j * _sphere_phase(xf**2, r2, n))

    # Concentric on a coarse residual grid: a strip uniform in y, R_y → ∞ (no y scaling).
    dx = 2e-3
    x = (np.arange(2048) - 1024) * dx
    f = _field(_super_gauss(np.abs(x), a, 10)[None, :], dx, 1.0, n=n, rep="sphere_exact", ref_R=(r1, 1e15))
    pilot = _pilot_waist((-r1, -1e15), (1e-3, 1e-3), n=n)
    out = ConcentricTransfer(pad=1)(f, pilot, ds, Medium(n, None)).field
    x2 = (np.arange(2048) - 1024) * out.dx
    assert out.dx == pytest.approx(dx * r2 / r1, rel=1e-14) and out.dy == pytest.approx(1.0, rel=1e-12)

    ref = np.interp(x2, xf, res_or.real) + 1j * np.interp(x2, xf, res_or.imag)
    u = out.u[0].astype(np.complex128)
    weight = np.abs(ref) ** 2
    assert _wrms_waves(np.angle(u * np.conj(ref)), weight) <= CONC["tol_rms_waves"]
    core = np.abs(ref) > 0.5 * np.abs(ref).max()
    assert np.abs(np.abs(u[core]) / np.abs(ref[core]) - 1).max() < 0.02


# --------------------------------------------------------------------------- anamorphic


ANA_WAIST = (100.0, 60.0)  # s_waist along u, v: R_u = −100, R_v = −60 at s = 0
ANA_W0 = 0.0374  # w ≈ 0.5 mm at s = 0, zR ≈ 7.5 mm ≪ |R| (out→out)
ANA_DS = 30.0


def _astig_gauss(u, v, s):
    """Paraxial astigmatic Gaussian in its principal frame (air), q_i = (s − s_waist_i) + i·zR."""
    z_r = math.pi * ANA_W0**2 / WL_MM
    out = np.ones(np.broadcast(u, v).shape, np.complex128)
    for coord, sw in ((u, ANA_WAIST[0]), (v, ANA_WAIST[1])):
        q0, q = -sw + 1j * z_r, (s - sw) + 1j * z_r
        out = out * np.sqrt(q0 / q) * np.exp(-1j * K0 * coord**2 / (2 * q))
    return out


@pytest.mark.parametrize("theta_deg", [0.0, 45.0])
def test_anamorphic_matches_astigmatic_gaussian(theta_deg):
    """Per-axis scaling along Q's principal axes (cyl45-like at 45°) vs the analytic beam ≤ λ/20 RMS."""
    theta = math.radians(theta_deg)
    c, s = math.cos(theta), math.sin(theta)
    dx = 0.008
    x, y = _grid((512, 512), dx, dx)
    u_in = _astig_gauss(c * x + s * y, -s * x + c * y, 0.0)
    z_r = math.pi * ANA_W0**2 / WL_MM
    pilot = _pilot_waist(ANA_WAIST, (z_r, z_r), theta=theta)
    f = _field(u_in, dx)
    res = concentric(f, pilot, ANA_DS, Medium(1.0, None))
    out = res.field

    # Output axes are the principal axes (frame rotated by θ about z); radii R_i + Δs.
    ex, ey = np.array(out.frame.matrix)[:2, 0], np.array(out.frame.matrix)[:2, 1]
    assert abs(abs(ex @ np.array([c, s])) - 1) < 1e-12 or abs(abs(ex @ np.array([-s, c])) - 1) < 1e-12
    assert np.array(out.frame.matrix)[2, 3] == pytest.approx(ANA_DS, abs=1e-12)
    radii = sorted(out.ref_R)
    assert radii == pytest.approx(sorted(-sw + ANA_DS for sw in ANA_WAIST), abs=1e-6)
    for d_out, r_out in ((out.dx, out.ref_R[0]), (out.dy, out.ref_R[1])):  # d₂ = d₁·R₂/R₁ per axis
        assert d_out == pytest.approx(dx * r_out / (r_out - ANA_DS), rel=1e-9)

    # Reconstruct the full field and compare with the analytic beam at the same physical points.
    xl, yl = _grid(out.u.shape, out.dx, out.dy)
    full = out.u.astype(np.complex128) * np.exp(1j * reference_phase(xl, yl, out.ref_R, K0, 1.0))
    gx, gy = ex[0] * xl + ey[0] * yl, ex[1] * xl + ey[1] * yl
    exact = _astig_gauss(c * gx + s * gy, -s * gx + c * gy, ANA_DS)
    weight = np.abs(exact) ** 2
    assert _wrms_waves(np.angle(full * np.conj(exact)), weight) <= CONC["tol_rms_waves_anamorphic"]
    assert abs(res.diagnostics["energy_ratio"] - 1) <= AC10["tol_rel_power"]
    np.testing.assert_allclose(
        np.sort(np.linalg.eigvals(res.pilot.Q)),
        np.sort(np.linalg.eigvals(np.asarray(pilot.Q) + ANA_DS * np.eye(2))),
        atol=1e-9,
    )

    # Control: scaling both axes isotropically (mean magnification) must fail.
    m_iso = 0.5 * (70.0 / 100.0 + 30.0 / 60.0)
    xi, yi = _grid(out.u.shape, dx * m_iso, dx * m_iso)
    r_iso = 0.5 * (out.ref_R[0] + out.ref_R[1])
    amp_fix = math.sqrt(out.dx * out.dy) / (dx * m_iso)
    full_iso = amp_fix * out.u.astype(np.complex128) * np.exp(1j * reference_phase(xi, yi, (r_iso, r_iso), K0, 1.0))
    gx, gy = ex[0] * xi + ey[0] * yi, ex[1] * xi + ey[1] * yi
    exact_iso = _astig_gauss(c * gx + s * gy, -s * gx + c * gy, ANA_DS)
    w_iso = np.abs(exact_iso) ** 2
    assert _wrms_waves(np.angle(full_iso * np.conj(exact_iso)), w_iso) > CONC["tol_rms_waves_anamorphic"]


# --------------------------------------------------------------------------- D18 sign


W_LENS = 2.0


def _lens_input(sign):
    """w = 2 mm Gaussian behind a PARAXIAL f = 100 mm lens: D18 transmission exp(+i·k0·r²/(2f))."""
    f_mm, w = 100.0, W_LENS
    dx = 0.04
    x, y = _grid((512, 512), dx, dx)
    r2 = x**2 + y**2
    u = np.exp(-r2 / w**2) * np.exp(sign * 1j * K0 * r2 / (2 * f_mm))
    q = 1.0 / (-1.0 / f_mm - 1j * WL_MM / (math.pi * w**2))  # 1/q = 1/R − iλ/(πw²), R = −f
    pilot = PilotState(q * np.eye(2), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    return _field(u, dx), pilot, f_mm


def test_d18_converging_lens_focuses_at_plus_f():
    """A converging f = 100 mm lens focuses at +100 mm through the concentric reference."""
    f, pilot, f_mm = _lens_input(+1)
    assert all(sw == pytest.approx(f_mm, rel=1e-4) for sw in pilot.s_waist_mm)
    res = concentric(f, pilot, 98.0, Medium(1.0, None))
    assert res.warnings == ()
    assert res.field.ref_R[0] < 0  # still converging
    out = res.field
    xl, yl = _grid(out.u.shape, out.dx, out.dy)
    full = out.u.astype(np.complex128) * np.exp(1j * reference_phase(xl, yl, out.ref_R, K0, 1.0))

    # Independent full-field ASM from s = 99 mm: the on-axis intensity peaks at s = f.
    ny, nx = full.shape
    buf = np.zeros((2 * ny, 2 * nx), np.complex128)
    buf[ny // 2 : ny // 2 + ny, nx // 2 : nx // 2 + nx] = full
    spec = sfft.fft2(buf)
    fxs = sfft.fftfreq(2 * nx, out.dx)
    f2 = fxs[None, :] ** 2 + fxs[:, None] ** 2
    a = 1.0 / WL_MM
    kern_rate = 2 * math.pi * f2 / (a + np.sqrt(np.abs(a * a - f2)))
    s_scan = np.arange(99.0, 101.0001, 0.05)
    peak = [abs(sfft.ifft2(spec * np.exp(1j * kern_rate * (s - out.s_mm)))[ny, nx]) for s in s_scan]
    z_r_focus = math.pi * (WL_MM * f_mm / (math.pi * W_LENS)) ** 2 / WL_MM  # 0.47 mm
    assert abs(s_scan[int(np.argmax(peak))] - f_mm) <= 0.25 * z_r_focus


def test_d18_wrong_sign_lens_trips_nyquist_watch():
    """exp(−i·k0·r²/(2f)) is a diverging lens: against the converging pilot the residual aliases. It steps π per pixel
    over lit pixels (|u| ≥ 0.1·max), above the shared 3π/4 limit, so the watch still fires there (I5 R3d N15 twin of
    the LA1131 w 5 case whose lit residual steps 1.10 rad and stays silent)."""
    f, pilot, _ = _lens_input(-1)
    res = concentric(f, pilot, 50.0, Medium(1.0, None))
    assert res.diagnostics["nyquist_ratio"] > 1.0
    assert [code for code, _ in res.warnings] == ["nyquist"]


def _walk_off_input(step, b=0.3, n=512, dx=0.01, w=0.2, r1=-200.0):
    """A Gaussian (w 0.2 mm) on its exact sphere R1 plus a coincident copy of amplitude ``b`` tilted by ``step`` rad/px.
    Together their phase steps ≈ 0.6 rad/px on lit pixels; over the leg the copy walks off and, still lit
    (|u| ≥ 0.1·max), shows its own ``step`` on the OUTPUT."""
    x, y = _grid((n, n), dx, dx)
    u = np.exp(-(x * x + y * y) / (w * w)) * (1.0 + b * np.exp(1j * step * x / dx))
    q = (r1 + 1j * math.pi * w * w / WL_MM) * np.eye(2)
    return _field(u, dx, rep="sphere_exact", ref_R=(r1, r1)), PilotState(q, 0.0, 1.0, WL_UM, IDENTITY_FRAME)


@pytest.mark.parametrize(("step", "warns"), [(2.0, False), (2.6, True)])
def test_nyquist_watch_reads_the_lit_output_against_three_quarter_pi(step, warns):
    """I5 R3d N15 / V3e: the watch takes the larger lit step (|u| ≥ 0.1·max) of the input residual (≈ 0.6 rad/px here)
    and the output (the walked-off copy's ``step``), against 3π/4. 2.0 rad/px lies between π/2 and 3π/4: silent (kills
    a π/2 limit); 2.6 rad/px only on the output: warns (kills an input-only check)."""
    field, pilot = _walk_off_input(step)
    res = concentric(field, pilot, 50.0, Medium(1.0, None))
    assert any(code == "nyquist" for code, _ in res.warnings) == warns, res.warnings


# --------------------------------------------------------------------------- contract behaviour


def _small_sphere():
    dx = 0.2
    x, y = _grid((64, 64), dx, dx)
    amp = np.exp(-(x**2 + y**2) / 9.0)
    return _field(amp, dx, n=N_GLASS, rep="sphere_exact", ref_R=(-50.0, -50.0)), _pilot_waist(
        (50.0, 50.0), (1e-3, 1e-3), n=N_GLASS
    )


def test_zero_ds_returns_equivalent_new_field():
    f, pilot = _small_sphere()
    res = concentric(f, pilot, 0.0, Medium(N_GLASS, None))
    assert res.field is not f and res.field.ref_R == f.ref_R and res.field.s_mm == f.s_mm
    assert (res.field.dx, res.field.dy) == (f.dx, f.dy)
    np.testing.assert_array_equal(res.field.u, f.u)
    assert res.field.frame == f.frame


def test_frame_and_pilot_advance():
    f, pilot = _small_sphere()
    res = concentric(f, pilot, 10.0, Medium(N_GLASS, None))
    m = np.array(res.field.frame.matrix)
    np.testing.assert_allclose(m[:3, 3], [0.0, 0.0, 10.0])
    np.testing.assert_allclose(m[:3, :3], np.eye(3))
    assert res.pilot.s_mm == 10.0 and res.pilot.n == N_GLASS
    np.testing.assert_allclose(res.pilot.Q, np.asarray(pilot.Q) + (10.0 / N_GLASS) * np.eye(2))
    assert res.diagnostics["route"] == 1.0 and res.diagnostics["pop_case"] == 3.0  # concentric, out_out
    assert res.field.u.dtype == np.complex64 and not res.field.u.flags.writeable


@pytest.mark.parametrize(("ref_R", "ds"), [((-50.0, -50.0), 50.0), ((-50.0, -50.0), 60.0), ((-50.0, math.inf), 1.0)])
def test_rejects_reaching_or_crossing_the_centre(ref_R, ds):
    f, pilot = _small_sphere()
    f = _field(f.u, f.dx, n=N_GLASS, rep="sphere_exact", ref_R=ref_R)
    with pytest.raises(ValueError, match="reference radius"):
        concentric(f, pilot, ds, Medium(N_GLASS, None))


def test_rejects_bad_inputs():
    f, pilot = _small_sphere()
    with pytest.raises(ValueError, match="index"):
        concentric(f, pilot, 1.0, Medium(1.0, None))
    with pytest.raises(ValueError, match="pad"):
        ConcentricTransfer(pad=3)(f, pilot, 1.0, Medium(N_GLASS, None))
    quad = Field(
        u=np.asarray(f.u),
        dx=f.dx,
        dy=f.dy,
        wl0_um=WL_UM,
        n=N_GLASS,
        s_mm=0.0,
        representation="sphere_quad",
        ref_Q=np.eye(2, dtype=complex),
        ref_R=None,
        frame=IDENTITY_FRAME,
    )
    with pytest.raises(ValueError, match="sphere_exact"):
        concentric(quad, pilot, 1.0, Medium(N_GLASS, None))


def test_reports_the_actual_pop_case():
    """The segment 0 → 10 with the waist at 50 (zR = 45) starts out and ends in: ``out_in``."""
    f, _ = _small_sphere()
    pilot = _pilot_waist((50.0, 50.0), (45.0, 45.0), n=N_GLASS)
    res = concentric(f, pilot, 10.0, Medium(N_GLASS, None))
    assert res.pop_case == "out_in"
    assert get_args(PopCase)[int(res.diagnostics["pop_case"])] == "out_in"


# --- W5 P3b D2: rotated principal axes on an anisotropic grid ------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "dx", "dy"), [((512, 512), 0.004, 0.004), ((256, 512), 0.004, 0.008), ((512, 256), 0.008, 0.004)]
)
def test_rotated_pilot_keeps_the_whole_window_on_an_anisotropic_grid(shape, dx, dy):
    """arch-caustic red_rot: a plane Gaussian whose pilot axes are rotated 45° (waists 50/55 mm ahead, zR 2 mm) on a
    grid with dy = 2·dx: the principal-axis resample covers the ellipse inscribed in the input window, not a window
    of the input's pixel counts at the finer pitch (which dropped half of one axis: E 0.959 / 0.976)."""
    th = math.pi / 4
    pilot = _pilot_waist((50.0, 55.0), (2.0, 2.0), theta=th)
    x, y = _grid(shape, dx, dy)
    qi = np.linalg.inv(np.asarray(pilot.Q))
    u = np.exp(-0.5j * K0 * (qi[0, 0] * x * x + 2.0 * qi[0, 1] * x * y + qi[1, 1] * y * y))
    res = ConcentricTransfer()(_field(u, dx, dy), pilot, 10.0, Medium(1.0, None))
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=1e-3)
    if dx == dy:
        assert res.field.u.shape == shape  # square input with dx = dy: unchanged
