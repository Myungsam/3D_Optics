"""Two-step Fresnel propagator (wave/propagators/fresnel2.py) against analytic Gaussian beams (AC-10)."""

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.optics_types import IDENTITY_FRAME, Frame
from optray.contracts.wave_types import Field, Medium, PilotState, Propagator, pilot_from_waist
from optray.wave.pilot import segment_route, waist_plane_s_mm
from optray.wave.propagators.fresnel2 import (
    NOISE_FLOOR_REL,
    TwoStepFresnel,
    band_half_width_px,
    fresnel2,
    fresnel2_grids,
    scaled_dft,
)

AC_CONSTANTS = Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml"
AC10 = tomllib.loads(AC_CONSTANTS.read_text(encoding="utf-8"))["ac10"]
WL_UM = AC10["free_space_lambda_um"]
WL_MM = WL_UM * 1e-3
TOL_P = AC10["tol_rel_power"]


def _grid(n, dx, dy=None):
    dy = dx if dy is None else dy
    return (np.arange(n) - n // 2)[None, :] * dx, (np.arange(n) - n // 2)[:, None] * dy


def _zr(w0, n_med=1.0):
    return math.pi * w0**2 * n_med / WL_MM


def _gauss_1d(x, z, w0, n_med=1.0):
    """1-D factor of the e^{-ikz} Gaussian envelope, waist at z = 0: √(q0/q)·exp(−i k_m x²/(2q))."""
    k = 2 * math.pi * n_med / WL_MM
    zr = _zr(w0, n_med)
    q = z + 1j * zr
    return np.sqrt(1j * zr / q) * np.exp(-1j * k * x**2 / (2 * q))


def _gauss(n, dx, zx, zy, w0x, w0y=None, n_med=1.0, dy=None):
    """Full field of a (simple astigmatic) Gaussian; z = s − s_waist per axis."""
    w0y = w0x if w0y is None else w0y
    x, y = _grid(n, dx, dy)
    return _gauss_1d(x, zx, w0x, n_med) * _gauss_1d(y, zy, w0y, n_med)


def _pilot(s_mm, s_waist, w0, n_med=1.0, frame=IDENTITY_FRAME):
    sw = s_waist if isinstance(s_waist, tuple) else (s_waist, s_waist)
    w = w0 if isinstance(w0, tuple) else (w0, w0)
    return pilot_from_waist(w, sw, s_mm, n_med, WL_UM, frame)


def _field(full, dx, s_mm, pilot=None, n_med=1.0, frame=IDENTITY_FRAME, dy=None):
    """``plane`` field from ``full``, or the ``sphere_quad`` residual against ``pilot.Q``."""
    dy = dx if dy is None else dy
    if pilot is None:
        return Field(full.astype(np.complex64), dx, dy, WL_UM, n_med, s_mm, "plane", None, None, frame)
    return Field(
        _residual(full, pilot.Q, dx, dy).astype(np.complex64),
        dx,
        dy,
        WL_UM,
        n_med,
        s_mm,
        "sphere_quad",
        pilot.Q,
        None,
        frame,
    )


def _phase_ref(q, n, dx, dy):
    """exp(i·φ_ref) with φ_ref = −(k0/2)·rᵀ Re(Q⁻¹) r (D10)."""
    c = np.linalg.inv(q).real
    x, y = _grid(n, dx, dy)
    return np.exp(-0.5j * (2 * math.pi / WL_MM) * (c[0, 0] * x * x + 2 * c[0, 1] * x * y + c[1, 1] * y * y))


def _residual(full, q, dx, dy):
    return full / _phase_ref(q, full.shape[0], dx, dy)


def _full(f):
    u = f.u.astype(np.complex128)
    if f.representation == "sphere_quad":
        u = u * _phase_ref(f.ref_Q, u.shape[0], f.dx, f.dy)
    return u


def _power(f):
    return float((np.abs(f.u.astype(np.complex128)) ** 2).sum() * f.dx * f.dy)


def _rel_err(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def _w_rms_x(f):
    x, _ = _grid(f.u.shape[0], f.dx, f.dy)
    i = np.abs(f.u.astype(np.complex128)) ** 2
    return 2 * math.sqrt(float((i * x**2).sum() / i.sum()))


# --- protocol and scaled DFT -------------------------------------------------------------------


def test_satisfies_propagator_protocol():
    assert isinstance(fresnel2, Propagator)
    assert isinstance(TwoStepFresnel(dx_out_mm=0.01), Propagator)


@pytest.mark.parametrize(("n", "m", "alpha"), [(16, 16, 1 / 16), (15, 22, 0.037), (32, 9, -0.21), (7, 7, 3.3)])
def test_scaled_dft_matches_direct_sum(n, m, alpha):
    rng = np.random.default_rng(1)
    f = rng.standard_normal((3, n)) + 1j * rng.standard_normal((3, n))
    p = np.arange(n) - n // 2
    q = np.arange(m) - m // 2
    direct = f @ np.exp(2j * np.pi * alpha * np.outer(p, q))
    np.testing.assert_allclose(scaled_dft(f, alpha, m, axis=1), direct, rtol=0, atol=1e-10 * np.abs(direct).max())
    np.testing.assert_allclose(scaled_dft(f.T, alpha, m, axis=0), direct.T, rtol=0, atol=1e-10 * np.abs(direct).max())


# --- out→out through a focus --------------------------------------------------------------------

N_F = 512
DX_F = 0.02  # 10.24 mm window for a ~1 mm beam
W0_F = 0.02  # waist radius, zR ≈ 1.99 mm
S_W = 100.0  # waist position


@pytest.mark.parametrize("n_med", [1.0, 1.5])
def test_focus_through_waist_matches_analytic(n_med):
    pilot = _pilot(0.0, S_W, W0_F, n_med)
    full_in = _gauss(N_F, DX_F, -S_W, -S_W, W0_F, n_med=n_med)
    res = fresnel2(_field(full_in, DX_F, 0.0, pilot, n_med), pilot, 250.0, Medium(n_med, None))

    out = res.field
    assert out.representation == "sphere_quad" and out.s_mm == 250.0 and out.n == n_med
    assert out.dx == pytest.approx(DX_F * 150.0 / 100.0, rel=1e-3)  # pilot-scaled grid (far field)
    assert _rel_err(_full(out), _gauss(N_F, out.dx, 150.0, 150.0, W0_F, n_med=n_med)) < 1e-4
    assert _power(out) == pytest.approx(_power(_field(full_in, DX_F, 0.0)), rel=TOL_P)
    np.testing.assert_allclose(res.pilot.Q, pilot.Q + (250.0 / n_med) * np.eye(2))
    assert res.pilot.s_mm == 250.0
    assert res.diagnostics["nyquist_ratio"] < 1.0
    assert res.warnings == ()


def test_extras_contain_waist_field():
    pilot = _pilot(0.0, S_W, W0_F)
    res = fresnel2(_field(_gauss(N_F, DX_F, -S_W, -S_W, W0_F), DX_F, 0.0, pilot), pilot, 250.0, Medium(1.0, None))
    waist = res.extras["waist"]
    assert isinstance(waist, Field)
    assert waist.representation == "plane" and waist.ref_Q is None and waist.ref_R is None
    assert waist.s_mm == pytest.approx(S_W, abs=1e-9)
    assert waist.dx == pytest.approx(DX_F * W0_F / 1.0, rel=0.01)  # same pixels per beam radius
    assert _rel_err(waist.u.astype(np.complex128), _gauss(N_F, waist.dx, 0.0, 0.0, W0_F)) < 1e-4
    assert _w_rms_x(waist) == pytest.approx(W0_F, rel=1e-3)
    assert _power(waist) == pytest.approx(_power(res.field), rel=1e-6)
    assert waist.frame.matrix[2][3] == pytest.approx(S_W)


def test_virtual_waist_outside_segment():
    """No focus inside the segment: s 0 → 60 with the waist at 100 still goes via the (virtual) waist."""
    pilot = _pilot(0.0, S_W, W0_F)
    res = fresnel2(_field(_gauss(N_F, DX_F, -S_W, -S_W, W0_F), DX_F, 0.0, pilot), pilot, 60.0, Medium(1.0, None))
    assert res.extras["waist"].s_mm == pytest.approx(S_W)
    assert _rel_err(_full(res.field), _gauss(N_F, res.field.dx, -40.0, -40.0, W0_F)) < 1e-4


def test_negative_ds_back_through_focus():
    pilot = _pilot(250.0, S_W, W0_F)
    full_in = _gauss(N_F, DX_F, 150.0, 150.0, W0_F)
    res = fresnel2(_field(full_in, DX_F, 250.0, pilot), pilot, -250.0, Medium(1.0, None))
    assert res.field.s_mm == 0.0
    assert _rel_err(_full(res.field), _gauss(N_F, res.field.dx, -S_W, -S_W, W0_F)) < 1e-4


def test_result_does_not_depend_on_pilot_accuracy():
    """The pilot only sets references and grids: a pilot 3 mm (1.5 zR) and 30 % off still gives the exact field."""
    true_pilot = _pilot(0.0, S_W, W0_F)
    bad_pilot = _pilot(0.0, 97.0, 1.3 * W0_F)
    full_in = _gauss(N_F, DX_F, -S_W, -S_W, W0_F)
    res = fresnel2(_field(full_in, DX_F, 0.0, bad_pilot), bad_pilot, 250.0, Medium(1.0, None))
    assert res.field.s_mm == 250.0
    assert _rel_err(_full(res.field), _gauss(N_F, res.field.dx, 150.0, 150.0, W0_F)) < 1e-3
    assert res.extras["waist"].s_mm == pytest.approx(97.0)
    assert true_pilot.s_waist_mm != bad_pilot.s_waist_mm


def test_astigmatic_pilot_separate_waists():
    sw = (100.0, 110.0)
    pilot = _pilot(0.0, sw, W0_F)
    full_in = _gauss(N_F, DX_F, -sw[0], -sw[1], W0_F)
    res = fresnel2(_field(full_in, DX_F, 0.0, pilot), pilot, 250.0, Medium(1.0, None))
    out = res.field
    assert res.extras["waist"].s_mm == pytest.approx(105.0)
    assert out.dx != pytest.approx(out.dy)
    ref = _gauss(N_F, out.dx, 250.0 - sw[0], 250.0 - sw[1], W0_F, dy=out.dy)
    assert _rel_err(_full(out), ref) < 1e-4
    assert _power(out) == pytest.approx(_power(_field(full_in, DX_F, 0.0)), rel=TOL_P)


FIELD_REL_ERR = 1e-4  # max |Δu|/max|u| vs the analytic beam, as in the stigmatic tests above
ASTIG_W0 = (0.02, 0.04)  # zR ≈ (1.99, 7.94) mm: the weighted waist plane leans to the tight x axis
ASTIG_SW = (100.0, 110.0)


def test_astigmatic_waist_plane_is_the_pilot_canonical_plane():
    """fresnel2 visits the zR⁻²-weighted waist plane of pilot.waist_plane_s_mm, the plane that
    segment_route caches (review R5 MED), not the arithmetic mean of the two waists."""
    pilot = _pilot(0.0, ASTIG_SW, ASTIG_W0)
    s_m = waist_plane_s_mm(pilot)
    assert s_m == pytest.approx(segment_route(pilot, 250.0, 0.0).waist_s_mm)
    assert abs(s_m - 0.5 * sum(ASTIG_SW)) > 1.0
    full_in = _gauss(N_F, DX_F, -ASTIG_SW[0], -ASTIG_SW[1], *ASTIG_W0)
    res = fresnel2(_field(full_in, DX_F, 0.0, pilot), pilot, 250.0, Medium(1.0, None))
    waist = res.extras["waist"]
    assert waist.s_mm == pytest.approx(s_m, abs=1e-9)
    want_w = _gauss(N_F, waist.dx, s_m - ASTIG_SW[0], s_m - ASTIG_SW[1], *ASTIG_W0, dy=waist.dy)
    assert _rel_err(waist.u.astype(np.complex128), want_w) < FIELD_REL_ERR
    out = res.field
    want = _gauss(N_F, out.dx, 250.0 - ASTIG_SW[0], 250.0 - ASTIG_SW[1], *ASTIG_W0, dy=out.dy)
    assert _rel_err(_full(out), want) < FIELD_REL_ERR
    assert _power(out) == pytest.approx(_power(_field(full_in, DX_F, 0.0)), rel=TOL_P)


# --- selectable output dx (A4) and AC-10 energy -------------------------------------------------


@pytest.mark.parametrize("dx_out", [0.01, 0.025])
def test_selectable_output_dx(dx_out):
    pilot = _pilot(0.0, S_W, W0_F)
    full_in = _gauss(N_F, DX_F, -S_W, -S_W, W0_F)
    prop = TwoStepFresnel(dx_out_mm=dx_out, dy_out_mm=dx_out)
    res = prop(_field(full_in, DX_F, 0.0, pilot), pilot, 250.0, Medium(1.0, None))
    assert res.field.dx == dx_out and res.field.dy == dx_out
    assert _rel_err(_full(res.field), _gauss(N_F, dx_out, 150.0, 150.0, W0_F)) < 1e-4
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_P)


def test_selectable_waist_dx():
    pilot = _pilot(0.0, S_W, W0_F)
    prop = TwoStepFresnel(dx_waist_mm=3e-4, dy_waist_mm=4e-4)
    res = prop(_field(_gauss(N_F, DX_F, -S_W, -S_W, W0_F), DX_F, 0.0, pilot), pilot, 250.0, Medium(1.0, None))
    waist = res.extras["waist"]
    assert (waist.dx, waist.dy) == (3e-4, 4e-4)
    assert _rel_err(waist.u.astype(np.complex128), _gauss(N_F, 3e-4, 0.0, 0.0, W0_F, dy=4e-4)) < 1e-4
    assert _rel_err(_full(res.field), _gauss(N_F, res.field.dx, 150.0, 150.0, W0_F)) < 1e-4


@pytest.mark.parametrize("start", ["waist", "before_waist"])
@pytest.mark.parametrize("ds", AC10["free_space_distances_mm"])
def test_ac10_free_space_energy_with_dx_change(ds, start):
    """AC-10 (1), Fresnel method: |ΔP/P| ≤ tol with an explicit 1.5× output dx change."""
    w0, n, dx = AC10["free_space_w0_mm"], 1024, 0.005
    s1 = 0.0 if start == "waist" else -ds / 2
    pilot = _pilot(s1, 0.0, w0)
    f_in = _field(_gauss(n, dx, s1, s1, w0), dx, s1)  # plane representation
    res = TwoStepFresnel(dx_out_mm=1.5 * dx, dy_out_mm=1.5 * dx)(f_in, pilot, ds, Medium(1.0, None))
    assert res.field.dx == 1.5 * dx
    assert abs(_power(res.field) / _power(f_in) - 1.0) <= TOL_P
    assert res.diagnostics["energy_ratio"] == pytest.approx(_power(res.field) / _power(f_in), rel=1e-6)
    # Two 50 mm steps of a zR ≈ 5 m beam: the n/d pre-chirp gradient at the window edge exceeds the
    # π/2 margin (in→in belongs to ASM); the propagator must flag that instead of claiming accuracy.
    if ds == 100.0 and start == "before_waist":
        assert [code for code, _ in res.warnings] == ["nyquist"]
    else:
        assert res.warnings == ()
        assert _rel_err(_full(res.field), _gauss(n, 1.5 * dx, s1 + ds, s1 + ds, w0)) < 1e-3


# --- band-limited default grids (fresnel2-grid) -------------------------------------------------

DISC_N, DISC_DX = 512, 0.025  # ±6.4 mm window around a ρ = 2 mm disc
DISC_RHO, DISC_SW = 2.0, 300.0  # hard-edged disc converging to a real focus at 300 mm
DISC_TOL_P = 0.01  # power kept vs the input disc
DISC_TOL_L2 = 0.03  # ‖I − I_ref‖/‖I_ref‖ on the output grid


def _disc():
    """Disc × converging phase (D18: exp(+i·k0·r²/(2f)) focuses at +f) and a Gaussian pilot whose
    radius at the lens is ρ, so its waist (λ·f/(π·ρ) ≈ 30 µm) is narrower than the Airy core (first zero 58 µm)."""
    k0 = 2 * math.pi / WL_MM
    x, y = _grid(DISC_N, DISC_DX)
    full = (np.hypot(x, y) <= DISC_RHO) * np.exp(1j * k0 * (x * x + y * y) / (2 * DISC_SW))
    return full, _pilot(0.0, DISC_SW, WL_MM * DISC_SW / (math.pi * DISC_RHO))


def _bl_asm_intensity(full, dx, ds, up=2):
    """Exact scalar oracle: full-field BL-ASM of the envelope over ``ds`` with 2× zero padding, on the
    ``up``× Fourier-upsampled input (pitch ``dx/up``, so the comparison interpolates little)."""
    if up > 1:
        m = full.shape[0]
        spec = np.zeros((up * m, up * m), np.complex128)
        spec[(up - 1) * m // 2 : (up + 1) * m // 2, (up - 1) * m // 2 : (up + 1) * m // 2] = np.fft.fftshift(
            np.fft.fft2(np.fft.ifftshift(full))
        )
        full, dx = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(spec))) * up * up, dx / up
    n = full.shape[0]
    f = np.fft.fftfreq(2 * n, dx)
    f2 = f[None, :] ** 2 + f[:, None] ** 2
    inv = 1.0 / WL_MM
    h = np.where(f2 < inv * inv, np.exp(2j * math.pi * ds * f2 / (inv + np.sqrt(np.abs(inv * inv - f2)))), 0.0)
    pad = np.zeros((2 * n, 2 * n), np.complex128)
    pad[n // 2 : n // 2 + n, n // 2 : n // 2 + n] = full
    out = np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(pad)) * h)
    return np.abs(np.fft.fftshift(out)) ** 2  # centre pixel n (= 2n//2)


def _intensity_l2(f, ref, dref):
    """Relative L2 of ``f``'s intensity against ``ref`` (pitch ``dref``) interpolated onto ``f``'s grid."""
    from scipy.interpolate import RegularGridInterpolator

    m = ref.shape[0]
    r = (np.arange(m) - m // 2) * dref
    itp = RegularGridInterpolator((r, r), ref, bounds_error=False, fill_value=0.0)
    x, y = _grid(f.u.shape[0], f.dx, f.dy)
    xx, yy = np.broadcast_arrays(x, y)
    want = itp(np.stack([yy.ravel(), xx.ravel()], -1)).reshape(xx.shape)
    got = np.abs(f.u.astype(np.complex128)) ** 2
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


@pytest.mark.parametrize("ds", [450.0, 600.0])
def test_hard_edged_disc_through_real_waist_matches_bl_asm(ds):
    """A clipped beam crossing a real waist: the pilot-scaled waist window (±97 µm) cut the Airy rings
    (P 0.91, L2 0.28–0.30); the band-limited waist grid holds the step-1 spectrum (fresnel2-rca root
    cause) up to WAIST_TAIL_REL."""
    full, pilot = _disc()
    f_in = _field(full, DISC_DX, 0.0, pilot)
    res = fresnel2(f_in, pilot, ds, Medium(1.0, None))
    assert res.extras["waist"].s_mm == pytest.approx(DISC_SW, abs=1e-6)
    p_in = _power(f_in)
    assert _power(res.extras["waist"]) == pytest.approx(p_in, rel=DISC_TOL_P)
    assert _power(res.field) == pytest.approx(p_in, rel=DISC_TOL_P)
    assert _intensity_l2(res.field, _bl_asm_intensity(full, DISC_DX, ds), DISC_DX / 2) <= DISC_TOL_L2


HG_N, HG_F, HG_W1 = 128, 100.0, 0.33  # ±3 w window (as pop4 sizes a TEM00) converging to a waist at 100 mm
HG_W0 = WL_MM * HG_F / (math.pi * HG_W1)


def _hg_on_tem00_window(m):
    """HG_m0 of the TEM00 pilot beam on the TEM00's ±3 w window: for m ≥ 2 the window truncates it,
    so its spectrum keeps edge tails (1e-6..1e-3 of its power) beyond the pilot-scaled waist band."""
    from numpy.polynomial.hermite import hermval

    dx = 6 * HG_W1 / HG_N
    x, _ = _grid(HG_N, dx)
    w_s = HG_W0 * math.hypot(1.0, HG_F / _zr(HG_W0))
    coef = np.zeros(m + 1)
    coef[m] = 1.0
    full = _gauss(HG_N, dx, -HG_F, -HG_F, HG_W0) * hermval(math.sqrt(2.0) * x / w_s, coef)
    pilot = _pilot(0.0, HG_F, HG_W0)
    return full, dx, pilot, _field(full, dx, 0.0, pilot)


@pytest.mark.parametrize("m", [2, 3, 5])
def test_truncated_mode_keeps_near_pilot_waist_grid(m):
    """I5 R3c F2: window-truncation tails are not band. With a 1e-8 tail the waist pitch went to the
    DFT cap (HG30/HG50: 11× the pilot pitch, Nyquist 8.3 from the window edge, HG50 L2 0.045); at
    WAIST_TAIL_REL the pitch stays within 2× of the pilot rule, with no warning and BL-ASM accuracy."""
    full, dx, pilot, f_in = _hg_on_tem00_window(m)
    res = fresnel2(f_in, pilot, 150.0, Medium(1.0, None))
    (pilot_w, _), _ = _legacy_grids(pilot, 0.0, 150.0, dx, dx)
    assert res.extras["waist"].dx <= 2.0 * pilot_w
    assert res.warnings == ()
    assert _power(res.field) == pytest.approx(_power(f_in), rel=DISC_TOL_P)
    assert _intensity_l2(res.field, _bl_asm_intensity(full, dx, 150.0), dx / 2) <= DISC_TOL_L2


def test_recorded_grids_bind_a_replay_to_the_build_grid():
    """Replay binding (I5 R3c F1): the realised waist/output pitches of one call, passed back as
    ``dx_waist_mm``/``dy_waist_mm``/``dx_out_mm``/``dy_out_mm``, put an input of another band on the
    same grids, whatever its own band would choose."""
    _, _, pilot, build_in = _hg_on_tem00_window(0)
    build = fresnel2(build_in, pilot, 150.0, Medium(1.0, None))
    w, out = build.extras["waist"], build.field
    bound = TwoStepFresnel(dx_waist_mm=w.dx, dy_waist_mm=w.dy, dx_out_mm=out.dx, dy_out_mm=out.dy)
    for replay_in in (_disc_like(build_in), _hg_on_tem00_window(5)[3]):
        res = bound(replay_in, pilot, 150.0, Medium(1.0, None))
        assert (res.extras["waist"].dx, res.extras["waist"].dy) == (w.dx, w.dy)
        assert (res.field.dx, res.field.dy) == (out.dx, out.dy)
        assert fresnel2(replay_in, pilot, 150.0, Medium(1.0, None)).extras["waist"].dx != w.dx


def _disc_like(f):
    """``f`` clipped to a hard disc of 1/3 its window half-width (≈ 1 w: a wide-band replay input)."""
    x, y = _grid(f.u.shape[0], f.dx, f.dy)
    r = (f.u.shape[0] // 2) * f.dx / 3
    return Field(
        (np.asarray(f.u) * (np.hypot(x, y) <= r)).astype(np.complex64),
        f.dx,
        f.dy,
        f.wl0_um,
        f.n,
        f.s_mm,
        f.representation,
        f.ref_Q,
        f.ref_R,
        f.frame,
    )


def _legacy_grids(pilot, s1, ds, dx, dy):
    """The pre-band pilot-scaled grids: waist ``d·w_m/w_1``, output ``d·w_2/w_1`` per axis."""
    s_m = waist_plane_s_mm(pilot)
    w1, wm, w2 = (
        [
            math.sqrt(WL_MM / (math.pi * -v))
            for v in np.diag(np.linalg.inv(pilot.Q + (s - s1) / pilot.n * np.eye(2)).imag)
        ]
        for s in (s1, s_m, s1 + ds)
    )
    return (dx * wm[0] / w1[0], dy * wm[1] / w1[1]), (dx * w2[0] / w1[0], dy * w2[1] / w1[1])


@pytest.mark.parametrize(
    ("s1", "ds", "s_waist", "w0", "n_med"),
    [
        (0.0, 250.0, S_W, W0_F, 1.0),  # through the focus
        (0.0, 250.0, S_W, W0_F, 1.5),
        (0.0, 60.0, S_W, W0_F, 1.0),  # virtual waist beyond the segment end
        (250.0, -250.0, S_W, W0_F, 1.0),  # backwards
        (0.0, 250.0, ASTIG_SW, ASTIG_W0, 1.0),  # astigmatic
    ],
)
def test_gaussian_keeps_pilot_scaled_grids(s1, ds, s_waist, w0, n_med):
    """A Gaussian on a window ≥ ±2.9 w keeps the pilot-scaled grids exactly (no regression)."""
    pilot = _pilot(s1, s_waist, w0, n_med)
    sw = s_waist if isinstance(s_waist, tuple) else (s_waist, s_waist)
    w = w0 if isinstance(w0, tuple) else (w0, w0)
    full = _gauss(N_F, DX_F, s1 - sw[0], s1 - sw[1], *w, n_med=n_med)
    f_in = _field(full, DX_F, s1, pilot, n_med)
    (dxw, dyw), (dx2, dy2) = _legacy_grids(pilot, s1, ds, DX_F, DX_F)
    s_m = waist_plane_s_mm(pilot)
    assert fresnel2_grids(f_in, pilot, s_m - s1, s1 + ds - s_m) == (
        pytest.approx((dxw, dyw), rel=1e-12),
        pytest.approx((dx2, dy2), rel=1e-12),
    )
    res = fresnel2(f_in, pilot, ds, Medium(n_med, None))
    assert (res.extras["waist"].dx, res.extras["waist"].dy) == pytest.approx((dxw, dyw), rel=1e-12)
    assert (res.field.dx, res.field.dy) == pytest.approx((dx2, dy2), rel=1e-12)


def test_grids_skip_steps_and_honour_waist_override():
    """``d1 = 0`` keeps the input grid at the waist; ``d2 = 0`` keeps the waist grid at the output;
    a given waist pitch caps the output pitch at the step-2 DFT period ``λ_m·|d2|/(N·dx_w)``."""
    full, pilot = _disc()
    f_in = _field(full, DISC_DX, 0.0, pilot)
    assert fresnel2_grids(f_in, pilot, 0.0, 100.0)[0] == (DISC_DX, DISC_DX)
    waist, out = fresnel2_grids(f_in, pilot, DISC_SW, 0.0)
    assert out == waist
    dxw = 0.05
    _, (dx2, dy2) = fresnel2_grids(f_in, pilot, DISC_SW, 300.0, waist_mm=(dxw, dxw))
    assert dx2 == pytest.approx(WL_MM * 300.0 / (DISC_N * dxw)) and dy2 == dx2


BAND_REL = 1e-8  # a tail well under a 5e-11 floor's share, so only the floor rule keeps the band narrow


def test_band_half_width_subtracts_a_round_off_floor():
    """A Gaussian spectrum (σ = 4 px, 1e-8 tail at ±16 px) over a flat floor at 5e-11 of the peak: the
    floor alone holds > BAND_REL of the power (it would set the band near N/2) but sits below
    NOISE_FLOOR_REL·max, so it is subtracted and the band is the Gaussian's."""
    n, sig, floor = 4096, 4.0, 5e-11
    k = np.arange(n) - n // 2
    gauss = np.exp(-0.5 * (k / sig) ** 2)
    noise = math.sqrt(floor) * np.exp(2j * math.pi * np.random.default_rng(5).random(n))
    assert floor * n / float((gauss**2).sum()) > BAND_REL
    u = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(gauss + noise)))[None, :]
    assert band_half_width_px(u, 1, BAND_REL) <= 18
    assert band_half_width_px(u.astype(np.complex64), 1, BAND_REL) <= 18


def test_band_half_width_keeps_a_full_band():
    """White noise fills the band: its floor is the signal, nothing is subtracted (band ≈ N/2)."""
    rng = np.random.default_rng(3)
    u = rng.standard_normal((256, 256)) + 1j * rng.standard_normal((256, 256))
    assert band_half_width_px(u, 1, BAND_REL) >= 127 and band_half_width_px(u, 0, BAND_REL) >= 127
    assert band_half_width_px(np.zeros((1, 64)) + 1.0, 1, BAND_REL) == 1  # DC only: at least 1 px
    assert NOISE_FLOOR_REL == 1e-8


# --- D18 sign convention ------------------------------------------------------------------------


def test_d18_converging_lens_focuses_at_plus_100():
    """A collimated beam times exp(+i·k0·r²/(2f)), f = 100 mm, focuses at +100 mm (not −100)."""
    f_mm, w, n, dx = 100.0, 0.5, 512, 0.01
    k0 = 2 * math.pi / WL_MM
    x, y = _grid(n, dx)
    full_in = _gauss(n, dx, 0.0, 0.0, w) * np.exp(1j * k0 * (x * x + y * y) / (2 * f_mm))
    q0 = 1j * _zr(w)
    q_lens = q0 / (-q0 / f_mm + 1.0)  # ABCD [[1, 0], [−1/f, 1]]
    pilot = PilotState(q_lens * np.eye(2, dtype=np.complex128), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    assert pilot.s_waist_mm[0] == pytest.approx(f_mm, rel=0.01)
    f_in = _field(full_in, dx, 0.0)

    # The field (not the pilot) decides: the narrowest plane over a pilot-independent scan is +100 mm.
    planes = np.arange(80.0, 121.0, 5.0)
    widths = [_w_rms_x(fresnel2(f_in, pilot, s, Medium(1.0, None)).field) for s in planes]
    assert planes[int(np.argmin(widths))] == pytest.approx(f_mm)
    assert min(widths) == pytest.approx(WL_MM * f_mm / (math.pi * w), rel=0.02)

    res = fresnel2(f_in, pilot, 2 * f_mm, Medium(1.0, None))
    assert res.extras["waist"].s_mm == pytest.approx(f_mm, rel=0.01)
    assert _w_rms_x(res.field) == pytest.approx(w, rel=0.02)  # symmetric about the focus: diverging would be ~3w


# --- contract rules -----------------------------------------------------------------------------


def _simple():
    pilot = _pilot(0.0, S_W, W0_F)
    return _field(_gauss(N_F, DX_F, -S_W, -S_W, W0_F), DX_F, 0.0, pilot), pilot


def test_index_mismatch_raises():
    f, p = _simple()
    with pytest.raises(ValueError, match="index"):
        fresnel2(f, p, 10.0, Medium(1.5, "N-BK7"))


def test_pilot_plane_mismatch_raises():
    f, _ = _simple()
    with pytest.raises(ValueError, match="pilot plane"):
        fresnel2(f, _pilot(1.0, S_W, W0_F), 10.0, Medium(1.0, None))


def test_unsupported_representation_raises():
    _, p = _simple()
    u = np.ones((8, 8), np.complex64)
    f = Field(u, 0.1, 0.1, WL_UM, 1.0, 0.0, "sphere_exact", None, (-100.0, -100.0), IDENTITY_FRAME)
    with pytest.raises(ValueError, match="sphere_exact"):
        fresnel2(f, p, 10.0, Medium(1.0, None))


def test_bad_option_raises():
    with pytest.raises(ValueError):
        TwoStepFresnel(dx_out_mm=0.0)


def test_ds_zero_returns_equivalent_new_field():
    f, p = _simple()
    res = fresnel2(f, p, 0.0, Medium(1.0, None))
    assert res.field is not f and res.field.s_mm == f.s_mm
    np.testing.assert_array_equal(res.field.u, f.u)
    np.testing.assert_array_equal(res.pilot.Q, p.Q)


def test_input_not_modified_and_output_readonly():
    f, p = _simple()
    before = f.u.copy()
    res = fresnel2(f, p, 250.0, Medium(1.0, None))
    np.testing.assert_array_equal(f.u, before)
    assert not res.field.u.flags.writeable and not res.extras["waist"].u.flags.writeable
    assert res.field.u.dtype == np.complex64


def test_frame_translates_along_local_z():
    c, s = math.cos(0.3), math.sin(0.3)
    frame = Frame(((c, 0.0, s, 1.0), (0.0, 1.0, 0.0, 2.0), (-s, 0.0, c, 3.0), (0.0, 0.0, 0.0, 1.0)))
    pilot = _pilot(0.0, S_W, W0_F, frame=frame)
    f = _field(_gauss(N_F, DX_F, -S_W, -S_W, W0_F), DX_F, 0.0, pilot, frame=frame)
    res = fresnel2(f, pilot, 250.0, Medium(1.0, None))
    for got, d in ((res.field.frame, 250.0), (res.pilot.frame, 250.0), (res.extras["waist"].frame, S_W)):
        origin = [got.matrix[i][3] for i in range(3)]
        np.testing.assert_allclose(origin, [1.0 + d * s, 2.0, 3.0 + d * c])
        assert [row[:3] for row in got.matrix] == [row[:3] for row in frame.matrix]


def test_undersampled_grid_warns_nyquist():
    pilot = _pilot(0.0, S_W, W0_F)
    f = _field(_gauss(N_F, DX_F, -S_W, -S_W, W0_F), DX_F, 0.0, pilot)
    res = TwoStepFresnel(dx_out_mm=1.0)(f, pilot, 250.0, Medium(1.0, None))  # window ≫ DFT period
    assert res.diagnostics["nyquist_ratio"] > 1.0
    assert "nyquist" in [code for code, _ in res.warnings]


def test_fast_beam_warns_fresnel_invalid():
    """A 5 µm waist (θ ≈ 0.04 rad, 2w ≈ 0.08 rad) over 1 m: ε_F = k·d·sin⁴θ/8 ≫ 0.5 rad."""
    w0, n = 0.005, 512
    pilot = _pilot(-1000.0, 0.0, w0)
    dx = 2 * 40.3 / n * 2  # ~ w(−1000) ≈ 40 mm; 2w each side on a 4w window
    f = _field(_gauss(n, dx, -1000.0, -1000.0, w0), dx, -1000.0, pilot)
    res = fresnel2(f, pilot, 2000.0, Medium(1.0, None))
    assert res.diagnostics["eps_F_rad"] > 0.5
    assert "fresnel_invalid" in [code for code, _ in res.warnings]
    assert res.diagnostics["route"] == 0.0  # index of "fresnel" in OutRoute


# --- W6 perf-fft: complex64 steps (lead decision), pinned on the AC-19 mask image -------------------------------

MASK_C64_REL_L2 = 1e-6  # AC-19 mask image, STEP_DTYPE complex64 vs complex128 (measured 4.3e-7 at 60 points)


def _ac19_mask_image(n_points):
    from optray.contracts.source_imaging_types import LedSource, Mask, Spectrum
    from optray.contracts.wave_types import GridSpec
    from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface
    from optray.glass.catalog import default_glass_provider
    from optray.imaging.imager import image_mask

    c = tomllib.loads(AC_CONSTANTS.read_text(encoding="utf-8"))["ac19"]
    led = LedSource(
        emitter_mm=tuple(c["led_emitter_mm"]),
        spectrum=Spectrum(center_um=c["led_center_nm"] * 1e-3, fwhm_um=c["led_fwhm_nm"] * 1e-3),
        pattern=c["led_pattern"],
        pattern_param=1.0,
        distance_mm=200.0,
    )
    lens = build_system(
        [
            make_surface(0, thickness=200.0),
            paraxial_surface(1, 100.0, 200.0, aperture_radius_mm=5.0, is_stop=True),
            make_surface(2),
        ],
        wavelengths_um=(c["led_center_nm"] * 1e-3,),
    )
    n = c["n"]
    ax = (np.arange(n) - n / 2) * (2.0 / n)
    xx, yy = np.meshgrid(ax, ax)
    t = ((xx**2 + yy**2) < 0.6**2).astype(np.float64)
    t[(np.abs(yy - 0.3) < 0.05) & (xx > 0.0)] = 0.0
    last = None
    for acc in image_mask(
        lens,
        default_glass_provider(),
        led,
        Mask(t=t, dx_mm=2.0 / n, dy_mm=2.0 / n, name="m"),
        200.0,
        GridSpec(),
        None,
        n_points=n_points,
    ):
        last = acc
    img = last.image() if callable(getattr(last, "image", None)) else last.image
    return np.asarray(img, np.float64), [code for code, _ in last.warnings]


@pytest.mark.slow
def test_complex64_steps_move_the_ac19_mask_image_by_at_most_1e_6(monkeypatch):
    from optray.wave import fft as wfft
    from optray.wave.propagators import fresnel2 as F

    assert F.STEP_DTYPE == np.complex64
    wfft.kernel_cache.clear()
    img64, warn64 = _ac19_mask_image(12)
    monkeypatch.setattr(F, "STEP_DTYPE", np.complex128)
    wfft.kernel_cache.clear()
    img128, warn128 = _ac19_mask_image(12)
    assert warn64 == warn128
    assert np.linalg.norm(img64 - img128) / np.linalg.norm(img128) <= MASK_C64_REL_L2
