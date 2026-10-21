"""Scalar Debye focusing step (wave/propagators/debye.py): AC-9(2) Airy rings, energy, D18 sign."""

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import (
    DEBYE_THRESHOLD_RAD,
    Field,
    Medium,
    Propagator,
    pilot_from_waist,
)
from optray.wave.pilot import debye_criterion_rad as _criterion
from optray.wave.propagators.debye import (
    DebyeFocus,
    debye,
    energy_jacobian,
    focal_field,
    reference_sphere_phase,
    subtract_reference_sphere,
    to_pupil_dc,
)

AC = tomllib.loads((Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
AC08, AC09, AC10 = AC["ac08"], AC["ac09"], AC["ac10"]
PHYS, SLOW = AC09["physics"], AC09["slow_aperture"]
TOL_POWER = AC10["tol_rel_power"]
AIR = Medium(1.0, None)
FORMULA_REL = 1e-12  # float round-off of the shared criterion (pilot.debye_criterion_rad)


def debye_criterion_rad(k, a, z):
    """k·a⁴/(8|z|³) through the shared pilot.debye_criterion_rad, in air with k = 2π/λ."""
    return _criterion(1.0, 2.0 * math.pi / k * 1e3, a, z)


def _coords(n, dx):
    c = (np.arange(n) - n // 2) * dx
    return np.meshgrid(c, c)  # x[iy, ix], y[iy, ix]; axis at (n//2, n//2)


def _field(u, dx, wl_um, rep="sphere_exact", R=None, n_med=1.0, s_mm=0.0):
    return Field(
        u=np.asarray(u, np.complex64),
        dx=dx,
        dy=dx,
        wl0_um=wl_um,
        n=n_med,
        s_mm=s_mm,
        representation=rep,
        ref_Q=None,
        ref_R=None if R is None else (R, R),
        frame=IDENTITY_FRAME,
    )


def _pilot(a_mm, wl_um, s_mm=0.0, n_med=1.0):
    return pilot_from_waist((a_mm, a_mm), (s_mm, s_mm), s_mm, n_med, wl_um, IDENTITY_FRAME)


def _disk(a_mm, n=512, fill=1.08):
    """Uniform disk of radius a on an n² grid whose half-width is ``fill·a``."""
    dx = 2.0 * a_mm * fill / n
    x, y = _coords(n, dx)
    return (x**2 + y**2 <= a_mm * a_mm).astype(np.complex64), dx


def _power(f):
    u = f.u.astype(np.complex128)
    return float(np.vdot(u, u).real) * f.dx * f.dy


def _first_zero_um(f):
    """First dark ring along +x of the centre row: sign change of the field projected on the
    centre phase (real for a real, symmetric pupil), linearly interpolated."""
    ny, nx = f.u.shape
    row = f.u[ny // 2].astype(np.complex128)
    c = nx // 2
    v = (row * np.conj(row[c]) / abs(row[c])).real
    for j in range(c, nx - 1):
        if v[j] > 0.0 >= v[j + 1]:
            return ((j - c) + v[j] / (v[j] - v[j + 1])) * f.dx * 1e3
    raise AssertionError("no dark ring in the window")


def _exact_r1_um(wl_um, sin_u):
    return 3.8317059702075125 / (2.0 * math.pi / wl_um * sin_u)


# ---------------------------------------------------------------- criterion helper


def test_debye_criterion_formula_and_threshold():
    k = 2.0 * math.pi / (PHYS["lambda_um"] * 1e-3)
    a = PHYS["exit_semidiameter_mm"]
    z = a * math.sqrt(1.0 - PHYS["sin_u_prime"] ** 2) / PHYS["sin_u_prime"]
    assert debye_criterion_rad(k, a, z) == pytest.approx(k * a**4 / (8.0 * z**3), rel=FORMULA_REL)
    assert debye_criterion_rad(k, a, -z) == debye_criterion_rad(k, a, z)
    # AL100200G filled to ENPD 85 -> Debye (plan ≈ 637 rad); the slow 10 mm aperture stays on the
    # Fresnel path.
    assert debye_criterion_rad(k, a, z) > DEBYE_THRESHOLD_RAD
    assert debye_criterion_rad(k, a, z) == pytest.approx(PHYS["debye_criterion_rad"], rel=PHYS["tol_rel"])
    assert debye_criterion_rad(k, SLOW["aperture_diameter_mm"] / 2, z) < DEBYE_THRESHOLD_RAD
    assert debye_criterion_rad(k, SLOW["aperture_diameter_mm"] / 2, z) == pytest.approx(
        SLOW["fresnel_criterion_rad"], rel=SLOW["tol_rel"]
    )
    # MPD124 OAP: with the field support a = field_support_over_w·w (R9) the criterion is above the
    # threshold, so its focus is not on the Fresnel side.
    mpd = AC08["MPD124"]
    k8 = 2.0 * math.pi / (mpd["lambda_um"] * 1e-3)
    a8 = mpd["field_support_over_w"] * mpd["w_in_mm"]
    assert debye_criterion_rad(k8, a8, mpd["rfl_mm"]) == pytest.approx(
        mpd["debye_criterion_rad"], rel=mpd["tol_rel_criterion"]
    )
    assert debye_criterion_rad(k8, a8, mpd["rfl_mm"]) > DEBYE_THRESHOLD_RAD


# ---------------------------------------------------------------- D18 reference sphere


def test_reference_sphere_phase_d18():
    wl, R = 0.5, -100.0
    k0 = 2.0 * math.pi / (wl * 1e-3)
    r = np.linspace(0.0, 2.0, 21)
    phi = reference_sphere_phase(r, 0.0 * r, R, k0, 1.0)
    assert phi[0] == 0.0
    exact = k0 * (np.sqrt(r**2 + R**2) - abs(R))  # −k0·n·sgn(R)·(√(r²+R²) − |R|), R < 0
    np.testing.assert_allclose(phi, exact, rtol=1e-9)  # the direct form loses digits to cancellation
    assert np.all(np.diff(phi) > 0.0)  # converging: phase grows outward, like exp(+i k0 r²/2f)
    np.testing.assert_allclose(reference_sphere_phase(r, 0.0 * r, -R, k0, 1.0), -phi, rtol=0, atol=1e-12)
    # the index scales the phase (k = k0·n)
    np.testing.assert_allclose(reference_sphere_phase(r, 0.0 * r, R, k0, 1.5), 1.5 * phi, rtol=1e-12)


def test_d18_sign_converging_f100_lens_focuses_at_plus_100():
    """A PARAXIAL f = 100 mm lens, exp(+i·k0·r²/(2f)) (D18), at s = 0 is matched by the
    converging sphere R = −100 and the Debye step puts the focus at s = +100 mm."""
    wl, f_mm, a = 0.5, 100.0, 0.5
    k0 = 2.0 * math.pi / (wl * 1e-3)
    n = 256
    dx = 2.0 * a * 1.1 / n
    x, y = _coords(n, dx)
    lens = (x**2 + y**2 <= a * a) * np.exp(1j * k0 * (x**2 + y**2) / (2.0 * f_mm))
    plane = _field(lens, dx, wl, rep="plane")

    good = subtract_reference_sphere(plane, -f_mm)
    bad = subtract_reference_sphere(plane, +f_mm)
    assert good.representation == "sphere_exact" and good.ref_R == (-f_mm, -f_mm)
    lit = np.abs(good.u) > 0
    assert np.abs(np.angle(good.u[lit])).max() < 0.01  # residual k·r⁴/(8f³) ≈ 1e-4 rad
    assert np.abs(np.angle(bad.u[lit])).max() > 1.0  # wrong sign doubles the curvature

    pilot = _pilot(a, wl)
    ds_scan = np.arange(70.0, 131.0, 5.0)
    peak = []
    for ds in ds_scan:
        out = debye(good, pilot, float(ds), AIR).field
        assert out.s_mm == pytest.approx(ds)
        peak.append(abs(complex(out.u[n // 2, n // 2])) ** 2)
    assert ds_scan[int(np.argmax(peak))] == pytest.approx(f_mm)
    assert peak[0] < peak[int(np.argmax(peak))] and peak[-1] < peak[int(np.argmax(peak))]


# ---------------------------------------------------------------- resampling and Jacobian


def test_energy_jacobian_matches_finite_difference():
    R, h = -187.5, 1e-6
    for al, be in [(0.0, 0.0), (0.1, -0.05), (0.2, 0.15), (-0.5, 0.3)]:

        def xy(a, b):
            g = math.sqrt(1.0 - a * a - b * b)
            return np.array([math.copysign(abs(R), R) * a / g, math.copysign(abs(R), R) * b / g])

        jac = np.column_stack(
            [(xy(al + h, be) - xy(al - h, be)) / (2 * h), (xy(al, be + h) - xy(al, be - h)) / (2 * h)]
        )
        assert float(energy_jacobian(np.array(al), np.array(be), R)) == pytest.approx(abs(np.linalg.det(jac)), rel=1e-7)
    assert float(energy_jacobian(np.array(0.8), np.array(0.8), R)) == 0.0  # evanescent


@pytest.mark.parametrize("profile", ["gaussian", "disk"])
def test_pupil_resampling_conserves_energy(profile):
    wl, a, R = PHYS["lambda_um"], PHYS["exit_semidiameter_mm"], -187.5
    n = 512
    u, dx = _disk(a, n)
    if profile == "gaussian":
        x, y = _coords(n, dx)
        u = (u * np.exp(-(x**2 + y**2) / (0.5 * a) ** 2)).astype(np.complex64)
    f = _field(u, dx, wl, R=R)
    pupil = to_pupil_dc(f, 0.6 / n, 0.6 / n)
    assert pupil.representation == "pupil_dc" and pupil.ref_R == f.ref_R and pupil.s_mm == f.s_mm
    assert _power(pupil) == pytest.approx(_power(f), rel=TOL_POWER)
    # the strength factor is the energy Jacobian |R|/γ², not γ^(−1/2): flat input -> rising rim
    if profile == "disk":
        row = np.abs(pupil.u[n // 2]).astype(np.float64)
        alpha = (np.arange(n) - n // 2) * pupil.dx
        lit = row > 0.5 * row.max()
        edge = np.argmax(np.where(lit, np.abs(alpha), 0.0))
        g_edge = 1.0 - alpha[edge] ** 2
        assert row[edge] / row[n // 2] == pytest.approx(1.0 / g_edge, rel=1e-3)


# ---------------------------------------------------------------- AC-9(2) Airy and slow aperture


def test_airy_first_zero_physics_fast_aperture():
    """Uniform exit pupil, sin u′ = 0.213906 @ 0.532 µm -> r1 = 3.8317/(k·sin u′) = 1.517 µm ±3%."""
    wl, a, s = PHYS["lambda_um"], PHYS["exit_semidiameter_mm"], PHYS["sin_u_prime"]
    R = -a * math.sqrt(1.0 - s * s) / s
    u, dx = _disk(a)
    res = debye(_field(u, dx, wl, R=R), _pilot(a, wl), -R, AIR)
    r1 = _first_zero_um(res.field)
    assert r1 == pytest.approx(PHYS["r1_um"], rel=PHYS["tol_rel"])
    assert _exact_r1_um(wl, s) == pytest.approx(PHYS["r1_um"], rel=PHYS["tol_rel"] / 10)
    assert r1 / (res.field.dx * 1e3) >= AC09["paraxial"]["min_px_per_r1"]
    assert res.diagnostics["debye_criterion_rad"] > DEBYE_THRESHOLD_RAD


def test_airy_first_zero_slow_aperture():
    """10 mm aperture, f = 200 mm @ 0.532 µm -> 1.2197·λ·N = 12.98 µm ±2%."""
    wl, a, f_mm = SLOW["lambda_um"], SLOW["aperture_diameter_mm"] / 2, SLOW["f_mm"]
    u, dx = _disk(a)
    res = debye(_field(u, dx, wl, R=-f_mm), _pilot(a, wl), f_mm, AIR)
    assert _first_zero_um(res.field) == pytest.approx(SLOW["r1_um"], rel=SLOW["tol_rel"])


# ---------------------------------------------------------------- energy


@pytest.mark.parametrize("dz_mm", [0.0, 0.01, -0.02])
def test_focal_energy_conservation(dz_mm):
    wl, a, s = PHYS["lambda_um"], PHYS["exit_semidiameter_mm"], PHYS["sin_u_prime"]
    R = -a * math.sqrt(1.0 - s * s) / s
    u, dx = _disk(a)
    f = _field(u, dx, wl, R=R)
    res = debye(f, _pilot(a, wl), -R + dz_mm, AIR)
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)
    assert _power(res.field) == pytest.approx(_power(f), rel=TOL_POWER)
    assert res.diagnostics["nyquist_ratio"] < 1.0 and not res.warnings


# ---------------------------------------------------------------- reference: in-test BL-ASM


def _asm_reference(u, dx, wl_um, ds):
    """Full-field ASM envelope step exp(−i·(k_z − k)·ds), 2× padding, evanescent waves dropped."""
    n = u.shape[0]
    buf = np.zeros((2 * n, 2 * n), np.complex128)
    o = n // 2
    buf[o : o + n, o : o + n] = u
    fr = np.fft.fftfreq(2 * n, dx)
    f2 = fr[None, :] ** 2 + fr[:, None] ** 2
    a = 1.0 / (wl_um * 1e-3)
    prop = f2 < a * a
    h = np.where(prop, np.exp(2j * math.pi * ds * f2 / (a + np.sqrt(np.abs(a * a - f2)))), 0.0)
    out = np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(buf)) * h)
    return np.fft.fftshift(out)[o : o + n, o : o + n]


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_matches_angular_spectrum_reference(sign):
    """Complex focal field (Gouy phase, prefactor, lateral orientation) equals plain ASM from
    the plane field with the exact sphere restored. A tilt moves the spot off axis; R > 0 is
    the virtual focus of a diverging wave (ds < 0)."""
    wl, a, n, dx = 0.5, 0.5, 1024, 0.002
    R = sign * 20.0
    k = 2.0 * math.pi / (wl * 1e-3)
    x, y = _coords(n, dx)
    tilt = 0.002  # rad -> spot at x ≈ 40 µm
    residual = (x**2 + y**2 <= a * a) * np.exp(-1j * k * tilt * x)
    full = residual * np.exp(1j * reference_sphere_phase(x, y, R, k, 1.0))
    ref = _asm_reference(full, dx, wl, -R)

    out = DebyeFocus(dx_out_mm=dx)(_field(residual, dx, wl, R=R), _pilot(a, wl), -R, AIR).field
    assert out.dx == pytest.approx(dx) and out.u.shape == (n, n)
    got = out.u.astype(np.complex128)
    xc = -sign * tilt * abs(R)  # real focus at +tilt·|R|, virtual source at −tilt·|R|
    w = (np.abs(x - xc) < 0.2) & (np.abs(y) < 0.2)
    iy, ix = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
    jy, jx = np.unravel_index(np.argmax(np.abs(got)), got.shape)
    assert (iy, ix) == (jy, jx)
    assert x[iy, ix] == pytest.approx(xc, abs=2 * dx)
    overlap = np.vdot(ref[w], got[w]) / math.sqrt(np.vdot(ref[w], ref[w]).real * np.vdot(got[w], got[w]).real)
    assert 1.0 - overlap.real < TOL_POWER  # magnitude and phase (a wrong ±i prefactor gives 1)
    assert np.vdot(got[w], got[w]).real / np.vdot(ref[w], ref[w]).real == pytest.approx(1.0, rel=TOL_POWER)


DEFOCUS_MM = 0.5  # NA 0.025: defocus phase k·Δz·NA²/2 ≈ 2 rad at the rim, the field is far from real
PUPIL_SG_ORDER = 16  # super-Gaussian rim: a hard disk adds edge-diffraction terms Debye drops (1.3 % at 0.5 mm)


@pytest.mark.parametrize("dz", [-DEFOCUS_MM, DEFOCUS_MM])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_defocused_field_matches_angular_spectrum_reference(sign, dz):
    """Complex field at ds = −R ± 0.5 mm against plain ASM of the full plane field. An aberration-free
    focus has |U(Δz)| = |U(−Δz)|, so only the complex comparison off focus pins the sign of the
    defocus factor exp(−i·k·(γ − 1)·Δz) (review V5)."""
    wl, a, n, dx = 0.5, 0.5, 1024, 0.002
    R = sign * 20.0
    k = 2.0 * math.pi / (wl * 1e-3)
    x, y = _coords(n, dx)
    residual = np.exp(-((np.hypot(x, y) / a) ** PUPIL_SG_ORDER)).astype(np.complex128)
    full = residual * np.exp(1j * reference_sphere_phase(x, y, R, k, 1.0))
    ds = -R + dz
    ref = _asm_reference(full, dx, wl, ds)

    out = DebyeFocus(dx_out_mm=dx)(_field(residual, dx, wl, R=R), _pilot(a, wl), ds, AIR).field
    got = out.u.astype(np.complex128)
    w = (np.abs(x) < 0.2) & (np.abs(y) < 0.2)
    overlap = np.vdot(ref[w], got[w]) / math.sqrt(np.vdot(ref[w], ref[w]).real * np.vdot(got[w], got[w]).real)
    assert 1.0 - overlap.real < TOL_POWER
    assert np.vdot(got[w], got[w]).real / np.vdot(ref[w], ref[w]).real == pytest.approx(1.0, rel=TOL_POWER)


# ---------------------------------------------------------------- propagator contract


def test_propagator_protocol_state_update_and_pupil_reuse():
    wl, a, R = 0.532, 5.0, -200.0
    u, dx = _disk(a, 256)
    f = _field(u, dx, wl, R=R, s_mm=10.0)
    pilot = _pilot(a, wl, s_mm=10.0)
    assert isinstance(debye, Propagator)
    res = debye(f, pilot, 200.0, AIR)
    out = res.field
    assert out.representation == "plane" and out.ref_R is None and out.ref_Q is None
    assert out.s_mm == pytest.approx(210.0) and res.pilot.s_mm == pytest.approx(210.0)
    assert out.frame.matrix[2][3] == pytest.approx(200.0) and res.pilot.frame.matrix[2][3] == pytest.approx(200.0)
    np.testing.assert_allclose(res.pilot.Q, np.asarray(pilot.Q) + 200.0 * np.eye(2))
    assert res.diagnostics["route"] == 3.0  # index of "debye" in OutRoute
    assert res.diagnostics["theta_max_rad"] == pytest.approx(math.atan(a / abs(R)), rel=0.02)
    assert not f.u.flags.writeable and np.array_equal(f.u, u)  # input untouched

    pupil = res.extras["pupil"]
    assert pupil.representation == "pupil_dc" and pupil.s_mm == f.s_mm
    again = debye(pupil, pilot, 200.0, AIR).field
    np.testing.assert_array_equal(again.u, out.u)
    assert again.dx == out.dx
    u2, dx2, _ = focal_field(pupil, 200.0 + R + 0.5)
    np.testing.assert_allclose(debye(pupil, pilot, 200.5, AIR).field.u, u2, rtol=1e-6, atol=1e-6)
    assert dx2 == out.dx


def test_high_na_warns_scalar_limit():
    wl, a, R = 0.5, 0.05, -0.04
    u, dx = _disk(a, 128)
    res = DebyeFocus(px_per_r1=4.0)(_field(u, dx, wl, R=R), _pilot(a, wl), -R, AIR)
    assert "na_gt_0p5" in [code for code, _ in res.warnings]


def test_rejects_bad_inputs():
    wl = 0.5
    u, dx = _disk(1.0, 64)
    pilot = _pilot(1.0, wl)
    with pytest.raises(ValueError, match="sphere_exact"):
        debye(_field(u, dx, wl, rep="plane"), pilot, 10.0, AIR)
    with pytest.raises(ValueError, match="index"):
        debye(_field(u, dx, wl, R=-10.0), pilot, 10.0, Medium(1.5, "N-BK7"))
    astig = Field(
        u=u,
        dx=dx,
        dy=dx,
        wl0_um=wl,
        n=1.0,
        s_mm=0.0,
        representation="sphere_exact",
        ref_Q=None,
        ref_R=(-10.0, -12.0),
        frame=IDENTITY_FRAME,
    )
    with pytest.raises(ValueError, match="Rx == Ry"):
        debye(astig, pilot, 10.0, AIR)
    with pytest.raises(ValueError, match="direction-cosine grid"):
        DebyeFocus(dx_out_mm=1e-2)(_field(u, dx, wl, R=-2.0), pilot, 2.0, AIR)
    with pytest.raises(ValueError, match="plane"):
        subtract_reference_sphere(_field(u, dx, wl, R=-10.0), -10.0)
