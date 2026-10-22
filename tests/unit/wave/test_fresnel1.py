"""Single-step Fresnel propagator (wave/propagators/fresnel1.py) against analytic Gaussian beams (AC-10)."""

import importlib
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME, Frame
from optray.contracts.wave_types import (
    FRESNEL_VALIDITY_MAX_RAD,
    Field,
    Medium,
    PilotState,
    Propagator,
    pilot_from_waist,
)
from optray.wave.propagators.fresnel1 import Fresnel1, fresnel1, output_spacing

AC_CONSTANTS = Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml"
AC10 = tomllib.loads(AC_CONSTANTS.read_text(encoding="utf-8"))["ac10"]
TOL_POWER = AC10["tol_rel_power"]
WL_UM = AC10["free_space_lambda_um"]
W0_MM = AC10["free_space_w0_mm"]
AIR = Medium(1.0, None)

# (ds, n, N, pad, dx_in): grids that sample the AC-10 beam's Fresnel kernel (ds = 100 mm is a
# high Fresnel number, so it needs N = 1024); dx_in is off the balanced value so dx changes.
CASES = [
    (100.0, 1.0, 1024, 2, 0.0058),
    (100.0, 1.0, 1024, 1, 0.0058),
    (1000.0, 1.0, 512, 1, 0.0400),
    (1000.0, 1.0, 512, 2, 0.0300),
    (1000.0, 1.5, 512, 2, 0.0240),
]
CASE_IDS = [f"ds{c[0]:g}-n{c[1]:g}-N{c[2]}-pad{c[3]}" for c in CASES]


def _coords(n, d):
    return (np.arange(n) - n // 2) * d


def _grid(n, d):
    c = _coords(n, d)
    return np.meshgrid(c, c)  # x[iy, ix], y[iy, ix]; axis at (n//2, n//2)


def _k(n_med=1.0, wl_um=WL_UM):
    return 2 * math.pi * n_med / (wl_um * 1e-3)


def _gaussian(z_mm, n, d, n_med=1.0, w0=W0_MM):
    """Waist-at-0 Gaussian in the e^{-ikz} convention, carrier dropped: (q0/q)·exp(-i k_m r²/(2q))."""
    k = _k(n_med)
    zr = k * w0**2 / 2
    q = z_mm + 1j * zr
    x, y = _grid(n, d)
    return (1j * zr / q) * np.exp(-1j * k * (x**2 + y**2) / (2 * q))


def _field(u, d, n_med=1.0, s_mm=0.0, rep="plane", ref_q=None, frame=IDENTITY_FRAME):
    return Field(
        u=np.asarray(u).astype(np.complex64),
        dx=d,
        dy=d,
        wl0_um=WL_UM,
        n=n_med,
        s_mm=s_mm,
        representation=rep,
        ref_Q=ref_q,
        ref_R=None,
        frame=frame,
    )


def _pilot(n_med=1.0, w0=W0_MM, s_mm=0.0, s_waist=0.0, frame=IDENTITY_FRAME):
    return pilot_from_waist((w0, w0), (s_waist, s_waist), s_mm, n_med, WL_UM, frame)


def _full(f):
    """Full field u·exp(iφ_ref) for plane / sphere_quad (D10)."""
    u = f.u.astype(np.complex128)
    if f.representation == "plane":
        return u
    ny, nx = f.u.shape
    x, y = np.meshgrid(_coords(nx, f.dx), _coords(ny, f.dy))
    a = np.linalg.inv(f.ref_Q).real
    phase = -0.5 * f.k0_per_mm * (a[0, 0] * x * x + (a[0, 1] + a[1, 0]) * x * y + a[1, 1] * y * y)
    return u * np.exp(1j * phase)


def _power(f):
    return float((np.abs(f.u.astype(np.complex128)) ** 2).sum() * f.dx * f.dy)


def _d4sigma_x(f):
    i = np.abs(f.u.astype(np.complex128)) ** 2
    x, _ = _grid(f.u.shape[0], f.dx)
    return 2 * math.sqrt(float((i * x**2).sum() / i.sum()))


def _w_analytic(z, n_med=1.0, w0=W0_MM):
    zr = math.pi * w0**2 * n_med / (WL_UM * 1e-3)
    return w0 * math.sqrt(1 + (z / zr) ** 2)


def test_satisfies_propagator_protocol():
    assert isinstance(fresnel1, Propagator)


def test_entrypoint_resolves_to_default_instance():
    module, name = ENTRYPOINTS["propagator.fresnel1"].split(":")
    assert getattr(importlib.import_module(module), name) is fresnel1
    assert fresnel1.pad == 2 and fresnel1.output == "auto"


@pytest.mark.parametrize(("ds", "n_med", "n", "pad", "d"), CASES, ids=CASE_IDS)
@pytest.mark.parametrize("output", ["sphere_quad", "plane"])
def test_free_space_gaussian_matches_analytic(ds, n_med, n, pad, d, output):
    res = Fresnel1(pad=pad, output=output)(
        _field(_gaussian(0.0, n, d, n_med), d, n_med), _pilot(n_med), ds, Medium(n_med, None)
    )
    f = res.field
    assert f.representation == output
    assert f.dx == pytest.approx(output_spacing(pad * n, d, WL_UM * 1e-3 / n_med, ds), rel=1e-12)
    ref = _gaussian(ds, n, f.dx, n_med)
    err = np.abs(_full(f) - ref).max() / np.abs(ref).max()
    assert err < 1e-3
    assert _d4sigma_x(f) == pytest.approx(_w_analytic(ds, n_med), rel=1e-4)
    # The kernel chirp is sampled on every input grid here; only a plane output on a coarse
    # output grid (pad 1 at ds = 100 mm) may alias the multiplied-in output chirp.
    aliased = res.diagnostics["nyquist_ratio"] > 1.0
    assert [c for c, _ in res.warnings] == (["nyquist"] if aliased else [])
    if output == "sphere_quad":
        assert not aliased


@pytest.mark.parametrize(("ds", "n_med", "n", "pad", "d"), CASES, ids=CASE_IDS)
def test_energy_conserved_across_dx_change(ds, n_med, n, pad, d):
    """AC-10(1): P = Σ|U|²dxdy with the output dx, |ΔP/P| ≤ tol, while dx actually changes."""
    f_in = _field(_gaussian(0.0, n, d, n_med), d, n_med)
    res = Fresnel1(pad=pad)(f_in, _pilot(n_med), ds, Medium(n_med, None))
    assert abs(res.field.dx / d - 1.0) > 0.05
    ratio = _power(res.field) / _power(f_in)
    assert abs(ratio - 1.0) <= TOL_POWER
    assert res.diagnostics["energy_ratio"] == pytest.approx(ratio, rel=1e-6)


def test_dx_normalization_scales_amplitude():
    """Peak amplitude follows dx_in/dx_out for a beam far outside its Rayleigh range."""
    w0, ds, n, d = 0.05, 1000.0, 512, 0.004  # zR = 12.4 mm, w(ds) = 4.03 mm
    res = Fresnel1(pad=1)(_field(_gaussian(0.0, n, d, w0=w0), d), _pilot(w0=w0), ds, AIR)
    peak_out = float(np.abs(res.field.u).max())
    assert res.field.dx == pytest.approx(WL_UM * 1e-3 * ds / (n * d), rel=1e-12)
    assert peak_out == pytest.approx(w0 / _w_analytic(ds, w0=w0), rel=1e-3)
    assert _power(res.field) == pytest.approx(_power(_field(_gaussian(0.0, n, d, w0=w0), d)), rel=TOL_POWER)


def test_auto_output_follows_pilot_pop_case():
    """waist → far (out) gives sphere_quad with ref_Q = ds/n; inside zR gives plane."""
    w0, ds, n, d = 0.05, 1000.0, 512, 0.004
    far = fresnel1(_field(_gaussian(0.0, n, d, w0=w0), d), _pilot(w0=w0), ds, AIR)
    assert far.field.representation == "sphere_quad"
    np.testing.assert_allclose(far.field.ref_Q, ds * np.eye(2), rtol=0, atol=1e-12)
    ref = _gaussian(ds, n, far.field.dx, w0=w0)
    assert np.abs(_full(far.field) - ref).max() / np.abs(ref).max() < 1e-3

    near = fresnel1(_field(_gaussian(0.0, 1024, 0.0058), 0.0058), _pilot(), 100.0, AIR)
    assert near.field.representation == "plane"
    assert near.field.ref_Q is None


def test_glass_sphere_quad_reference_is_reduced():
    """In glass ref_Q = ds/n, so φ_ref = −k0·n·r²/(2·ds) = −k_m·r²/(2·ds)."""
    ds, n_med, n, d = 1000.0, 1.5, 512, 0.024
    res = Fresnel1(output="sphere_quad")(
        _field(_gaussian(0.0, n, d, n_med), d, n_med), _pilot(n_med), ds, Medium(n_med, "N-BK7")
    )
    np.testing.assert_allclose(res.field.ref_Q, (ds / n_med) * np.eye(2), rtol=0, atol=1e-12)
    assert res.field.n == n_med and res.pilot.n == n_med


@pytest.mark.parametrize("ds", AC10["free_space_distances_mm"])
def test_negative_ds_inverts_forward_step(ds):
    """sphere → waist with ds < 0 (out→in) recovers the input on its own grid."""
    n, pad = (1024, 2) if ds < 500 else (512, 2)
    d = math.sqrt(WL_UM * 1e-3 * ds / (pad * n))
    f0 = _field(_gaussian(0.0, n, d), d, s_mm=-ds, frame=IDENTITY_FRAME)
    p0 = _pilot(s_mm=-ds, s_waist=-ds)
    fwd = Fresnel1(pad=pad, output="sphere_quad")(f0, p0, ds, AIR)
    back = Fresnel1(pad=pad)(fwd.field, fwd.pilot, -ds, AIR)
    assert back.field.representation == "plane"  # back at the waist: POP in
    assert back.field.dx == pytest.approx(d, rel=1e-12)
    assert back.field.s_mm == pytest.approx(-ds, abs=1e-12)
    np.testing.assert_allclose(np.array(back.field.frame.matrix), np.array(IDENTITY_FRAME.matrix), atol=1e-12)
    np.testing.assert_allclose(back.pilot.Q, p0.Q, rtol=0, atol=1e-9)
    err = np.abs(back.field.u.astype(np.complex128) - f0.u).max()
    assert err < 1e-3
    assert abs(_power(back.field) / _power(f0) - 1.0) <= TOL_POWER


def test_negative_ds_focuses_virtual_waist():
    """A diverging sphere_quad field (waist 1000 mm upstream) back-propagated by −1000 mm is the waist."""
    w0, ds, n = 0.1, 1000.0, 512
    zr = math.pi * w0**2 / (WL_UM * 1e-3)
    d_far = 0.03
    x, y = _grid(n, d_far)
    q = ds + 1j * zr
    full = (1j * zr / q) * np.exp(-1j * _k() * (x**2 + y**2) / (2 * q))
    ref_q = ds * np.eye(2)
    u = full * np.exp(1j * _k() * (x**2 + y**2) / (2 * ds))  # remove φ_ref = −k r²/(2·ds)
    f = _field(u, d_far, s_mm=ds, rep="sphere_quad", ref_q=ref_q)
    res = fresnel1(f, _pilot(w0=w0, s_mm=ds), -ds, AIR)
    assert res.field.representation == "plane"
    assert res.diagnostics["nyquist_ratio"] < 1.0  # the input reference cancels the kernel chirp
    assert _d4sigma_x(res.field) == pytest.approx(w0, rel=1e-3)
    ref = _gaussian(0.0, n, res.field.dx, w0=w0)
    assert np.abs(_full(res.field) - ref).max() / np.abs(ref).max() < 1e-3


def test_rotated_astigmatic_sphere_quad_input():
    """General (rotated, astigmatic) Q: the full 2×2 reference chirp is applied."""
    n, d, ds = 512, 0.02, 400.0
    th = math.radians(30.0)
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    zr = np.array([math.pi * 0.6**2, math.pi * 1.0**2]) / (WL_UM * 1e-3)
    q_in = rot @ np.diag([-150.0 + 1j * zr[0], 250.0 + 1j * zr[1]]) @ rot.T
    q_out = q_in + ds * np.eye(2)

    def full(q, dd):
        x, y = _grid(n, dd)
        qi = np.linalg.inv(q)
        quad = qi[0, 0] * x * x + 2 * qi[0, 1] * x * y + qi[1, 1] * y * y
        return np.exp(-0.5j * _k() * quad)

    ref_q = np.linalg.inv(np.linalg.inv(q_in).real)
    a = np.linalg.inv(ref_q)
    x, y = _grid(n, d)
    u = full(q_in, d) * np.exp(0.5j * _k() * (a[0, 0] * x * x + 2 * a[0, 1] * x * y + a[1, 1] * y * y))
    f = _field(u, d, rep="sphere_quad", ref_q=ref_q)
    pilot = PilotState(q_in, 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    res = Fresnel1(output="sphere_quad")(f, pilot, ds, AIR)
    amp = np.sqrt(np.linalg.det(q_in) / np.linalg.det(q_out))
    ref = amp * full(q_out, res.field.dx)
    assert np.abs(_full(res.field) - ref).max() / np.abs(ref).max() < 2e-3
    np.testing.assert_allclose(res.pilot.Q, q_out, rtol=0, atol=1e-9)


@pytest.mark.parametrize("form", ["sphere_quad", "plane"])
def test_sign_converging_lens_focuses_at_plus_f(form):
    """D18: a PARAXIAL f = 100 mm lens exp(+i k0 r²/2f) then Fresnel focuses at s = +100 mm."""
    f_mm, w, n = 100.0, 1.0, 512
    d = 6.0 / n
    x, y = _grid(n, d)
    u = np.exp(-(x**2 + y**2) / w**2)
    if form == "sphere_quad":  # φ_ref = −(k0/2)·r²/(−f) = +k0 r²/(2f)
        field = _field(u, d, rep="sphere_quad", ref_q=-f_mm * np.eye(2))
    else:
        field = _field(u * np.exp(1j * _k() * (x**2 + y**2) / (2 * f_mm)), d)
    q_inv = (-1.0 / f_mm - 1j * WL_UM * 1e-3 / (math.pi * w**2)) * np.eye(2)
    pilot = PilotState(np.linalg.inv(q_inv), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    assert pilot.s_waist_mm[0] == pytest.approx(f_mm, rel=1e-3)  # sanity: pilot waist downstream

    widths = {}
    peaks = {}
    for z in (-f_mm, 0.9 * f_mm, f_mm, 1.1 * f_mm):
        res = Fresnel1(output="plane")(field, pilot, z, AIR)
        widths[z] = _d4sigma_x(res.field)
        peaks[z] = float((np.abs(res.field.u) ** 2).max())
    w_focus = WL_UM * 1e-3 * f_mm / (math.pi * w)
    assert widths[f_mm] == pytest.approx(w_focus, rel=1e-3)
    assert widths[f_mm] < 0.25 * min(widths[0.9 * f_mm], widths[1.1 * f_mm])
    assert widths[-f_mm] > 1.0 * w  # opposite sign: diverging, not focusing
    assert peaks[f_mm] > 1e3 * peaks[-f_mm]


def test_pilot_frame_and_s_update():
    """Q' = Q + ds/n; frame origin moves along local z; s_mm += ds for field and pilot (F-asm-4)."""
    c, s = math.cos(0.3), math.sin(0.3)
    frame = Frame(((1.0, 0.0, 0.0, 1.0), (0.0, c, s, 2.0), (0.0, -s, c, 3.0), (0.0, 0.0, 0.0, 1.0)))
    n_med, ds, n, d = 1.5, 1000.0, 512, 0.024
    p0 = _pilot(n_med, s_mm=5.0, s_waist=5.0, frame=frame)
    res = fresnel1(_field(_gaussian(0.0, n, d, n_med), d, n_med, s_mm=5.0, frame=frame), p0, ds, Medium(n_med, None))
    np.testing.assert_allclose(res.pilot.Q, p0.Q + (ds / n_med) * np.eye(2), rtol=0, atol=1e-12)
    assert res.field.s_mm == pytest.approx(5.0 + ds) and res.pilot.s_mm == pytest.approx(5.0 + ds)
    expected = np.array(frame.matrix)
    expected[:3, 3] += ds * expected[:3, 2]
    for fr in (res.field.frame, res.pilot.frame):
        np.testing.assert_allclose(np.array(fr.matrix), expected, rtol=0, atol=1e-12)
    assert res.pilot.s_waist_mm == pytest.approx(p0.s_waist_mm)


def test_zero_ds_returns_equivalent_new_field():
    n, d = 256, 0.04
    f = _field(_gaussian(0.0, n, d), d)
    res = fresnel1(f, _pilot(), 0.0, AIR)
    assert res.field is not f
    np.testing.assert_array_equal(res.field.u, f.u)
    assert (res.field.dx, res.field.s_mm, res.field.representation) == (f.dx, f.s_mm, f.representation)


@pytest.mark.parametrize("rep", ["sphere_exact", "pupil_dc"])
def test_rejects_unsupported_representation(rep):
    f = Field(np.ones((8, 8), np.complex64), 0.1, 0.1, WL_UM, 1.0, 0.0, rep, None, (100.0, 100.0), IDENTITY_FRAME)
    with pytest.raises(ValueError, match="plane"):
        fresnel1(f, _pilot(), 10.0, AIR)


def test_rejects_index_mismatch():
    f = _field(np.ones((8, 8)), 0.1, n_med=1.5)
    with pytest.raises(ValueError, match="index"):
        fresnel1(f, _pilot(1.5), 10.0, Medium(1.5 + 1e-9, None))


@pytest.mark.parametrize("kwargs", [{"pad": 3}, {"output": "sphere_exact"}])
def test_rejects_bad_options(kwargs):
    with pytest.raises(ValueError):
        Fresnel1(**kwargs)


def test_warns_nyquist_when_kernel_chirp_undersampled():
    """ds = 100 mm on N = 512 (high Fresnel number) aliases the kernel chirp."""
    n, d = 512, math.sqrt(WL_UM * 1e-3 * 100.0 / 512)
    res = Fresnel1(pad=1)(_field(_gaussian(0.0, n, d), d), _pilot(), 100.0, AIR)
    assert res.diagnostics["nyquist_ratio"] > 1.0
    assert [c for c, _ in res.warnings] == ["nyquist"]


def test_warns_fresnel_invalid_for_fast_beam():
    """ε_F = k_m·|ds|·sin⁴θ/8 > 0.5 rad: a 2 µm waist seen 1 mm away (θ ≈ 0.25 rad)."""
    w0, ds, n = 0.002, 1.0, 256
    d = math.sqrt(WL_UM * 1e-3 * ds / n)
    res = Fresnel1(pad=1)(_field(_gaussian(0.0, n, d, w0=w0), d), _pilot(w0=w0), ds, AIR)
    assert res.diagnostics["eps_F_rad"] > FRESNEL_VALIDITY_MAX_RAD
    assert "fresnel_invalid" in [c for c, _ in res.warnings]
    assert 0.0 < res.diagnostics["theta_max_rad"] < math.pi / 2


def test_does_not_modify_input():
    n, d = 256, 0.06
    f = _field(_gaussian(0.0, n, d), d)
    before = f.u.copy()
    p = _pilot()
    q_before = p.Q.copy()
    fresnel1(f, p, 1000.0, AIR)
    np.testing.assert_array_equal(f.u, before)
    np.testing.assert_array_equal(p.Q, q_before)
    assert f.dx == d and f.s_mm == 0.0


NYQ_W0, NYQ_SW, NYQ_N, NYQ_D, NYQ_DS = 0.01, -20.0, 256, 0.0045, 40.0  # diverging beam, R ≈ 20 mm at s = 0


def test_nyquist_includes_the_plane_input_phase():
    """A plane field carries its own curvature (here R ≈ 20 mm), which adds to the kernel chirp
    ``n/ds``: each alone is sampled (ratio < 1 at the window edge), their sum is not."""
    pilot = _pilot(w0=NYQ_W0, s_waist=NYQ_SW)
    z = 0.0 - NYQ_SW
    k = _k()
    zr = k * NYQ_W0**2 / 2
    x, y = _grid(NYQ_N, NYQ_D)
    q = z + 1j * zr
    u = (1j * zr / q) * np.exp(-1j * k * (x**2 + y**2) / (2 * q))
    edge = (NYQ_N // 2) * NYQ_D
    limit = math.pi / 2
    radius = z + zr**2 / z
    assert k * edge / radius * NYQ_D / limit < 1.0  # the field alone is sampled
    assert k * edge / NYQ_DS * NYQ_D / limit < 1.0  # the kernel alone is sampled
    res = fresnel1(_field(u, NYQ_D), pilot, NYQ_DS, AIR)
    assert res.diagnostics["nyquist_ratio"] > 1.0
    assert "nyquist" in [c for c, _ in res.warnings]


# --- W6 perf-fft: zoom Fresnel onto a given output grid (scaled DFT instead of pad-then-crop) ---------------------


ZOOM_ROUNDOFF_REL = 2e-6  # complex64 FFT (pad path) vs complex128 Bluestein (zoom path), max |Δu| / max |u|


@pytest.mark.parametrize("pad", [1, 2])
@pytest.mark.parametrize("ds", [1000.0, -1000.0])
@pytest.mark.parametrize("rep", ["plane", "sphere_quad"])
def test_zoom_on_the_pad_grid_equals_pad_then_crop(pad, ds, rep):
    d, n = 0.03, 256
    z0 = 400.0 if rep == "sphere_quad" else 0.0
    u = _gaussian(z0, n, d)
    pilot = _pilot(s_mm=z0)
    ref_q = np.asarray(pilot.Q) if rep == "sphere_quad" else None
    if rep == "sphere_quad":  # residual against the pilot's own sphere
        x, y = _grid(n, d)
        u = u * np.exp(0.5j * _k() * (x * x + y * y) * np.linalg.inv(ref_q).real[0, 0])
    f = _field(u, d, s_mm=z0, rep=rep, ref_q=ref_q)
    base = Fresnel1(pad=pad)(f, pilot, ds, AIR)
    grid = (base.field.u.shape, base.field.dx, base.field.dy)
    zoom = Fresnel1(pad=pad, out_grid=grid)(f, pilot, ds, AIR)
    assert (zoom.field.dx, zoom.field.dy, zoom.field.u.shape) == (base.field.dx, base.field.dy, base.field.u.shape)
    assert zoom.field.representation == base.field.representation
    err = np.abs(zoom.field.u.astype(np.complex128) - base.field.u).max() / np.abs(base.field.u).max()
    assert err <= ZOOM_ROUNDOFF_REL, err
    assert zoom.diagnostics["energy_ratio"] == pytest.approx(base.diagnostics["energy_ratio"], abs=1e-6)
    assert [c for c, _ in zoom.warnings] == [c for c, _ in base.warnings]


def _direct_fresnel(u, d_in, shape_out, dxo, dyo, ds, k_m):
    """The single-step Fresnel sum of a pre-chirped plane input, brute force (oracle)."""
    ny, nx = u.shape
    xi, yi = (np.arange(nx) - nx // 2) * d_in, (np.arange(ny) - ny // 2) * d_in
    xo, yo = (np.arange(shape_out[1]) - shape_out[1] // 2) * dxo, (np.arange(shape_out[0]) - shape_out[0] // 2) * dyo
    g = u * np.exp(-0.5j * k_m * (xi[None, :] ** 2 + yi[:, None] ** 2) / ds)
    kx = np.exp(1j * k_m * np.outer(xi, xo) / ds)  # (nx, mx)
    ky = np.exp(1j * k_m * np.outer(yo, yi) / ds)  # (my, ny)
    wl_m = 2 * math.pi / k_m
    out = (1j * d_in * d_in / (wl_m * ds)) * (ky @ g @ kx)
    return out * np.exp(-0.5j * k_m * (xo[None, :] ** 2 + yo[:, None] ** 2) / ds)


@pytest.mark.parametrize(
    ("shape_out", "dxo", "dyo"), [((17, 19), 0.11, 0.09), ((32, 32), 0.05, 0.05), ((9, 40), 0.2, 0.03)]
)
@pytest.mark.parametrize("ds", [700.0, -450.0])
def test_zoom_matches_the_direct_fresnel_sum(shape_out, dxo, dyo, ds):
    rng = np.random.default_rng(7)
    d, n = 0.04, 24
    u = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * np.exp(-((np.arange(n) - 12) ** 2) / 40.0)
    f = _field(u, d)
    res = Fresnel1(output="plane", out_grid=(shape_out, dxo, dyo))(f, _pilot(), ds, AIR)
    want = _direct_fresnel(f.u.astype(np.complex128), d, shape_out, dxo, dyo, ds, _k())
    assert res.field.u.shape == shape_out and (res.field.dx, res.field.dy) == (dxo, dyo)
    np.testing.assert_allclose(res.field.u, want, rtol=0, atol=1e-6 * np.abs(want).max())


def test_zoom_onto_a_section_grid_follows_the_analytic_beam():
    # 512² input at 0.03 mm → a 200² section at 0.05 mm, 1 m away (the pad path would give 0.0631 mm on 512²).
    d, n, ds = 0.03, 512, 1000.0
    f = _field(_gaussian(0.0, n, d), d)
    res = Fresnel1(output="plane", out_grid=((200, 200), 0.05, 0.05))(f, _pilot(), ds, AIR)
    x, y = np.meshgrid(_coords(200, 0.05), _coords(200, 0.05))
    k, zr = _k(), _k() * W0_MM**2 / 2
    q = ds + 1j * zr
    want = (1j * zr / q) * np.exp(-1j * k * (x**2 + y**2) / (2 * q))
    assert np.abs(res.field.u - want).max() / np.abs(want).max() < 1e-4
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)


def test_zoom_window_beyond_the_dft_period_warns_nyquist():
    d, n, ds = 0.03, 128, 1000.0
    period = WL_UM * 1e-3 * ds / d  # λ|ds|/d: 21 mm
    f = _field(_gaussian(0.0, n, d), d)  # sphere_quad output: no output-chirp sampling term, only the DFT period
    inside = Fresnel1(output="sphere_quad", out_grid=((64, 64), 0.9 * period / 64, 0.9 * period / 64))
    beyond = Fresnel1(output="sphere_quad", out_grid=((64, 64), 1.2 * period / 64, 1.2 * period / 64))
    inside, beyond = inside(f, _pilot(), ds, AIR), beyond(f, _pilot(), ds, AIR)
    assert "nyquist" not in [c for c, _ in inside.warnings]
    assert "nyquist" in [c for c, _ in beyond.warnings]
    assert beyond.diagnostics["nyquist_ratio"] >= 1.2 - 1e-9


@pytest.mark.parametrize("bad", [((0, 4), 0.1, 0.1), ((4, 4), 0.0, 0.1), ((4, 4), 0.1, float("inf"))])
def test_zoom_grid_is_validated(bad):
    with pytest.raises(ValueError, match="out_grid"):
        Fresnel1(out_grid=bad)
