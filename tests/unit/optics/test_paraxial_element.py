import math

import numpy as np
import pytest

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import Field, PilotState, SurfaceOperator, pilot_from_waist
from optray.contracts.zmx_types import make_surface, paraxial_surface
from optray.optics.paraxial_element import abcd, deflect, operator

WL_UM = 0.5
K0 = 2 * math.pi / (WL_UM * 1e-3)

FLOAT_REL = 1e-12
"""Relative round-off of a few float64 operations (closed-form results)."""
FLOAT_ABS = 1e-14
"""Absolute round-off of O(0.1) slopes."""
RAY_HEIGHT_ABS_MM = 1e-9
"""Ray height at the focus after a 100 mm lever arm: ~1e-14 slope error × 1e2 mm, generously."""
Q_CANCEL_REL = 1e-9
"""Waist distance −Re Q after f/(1 + (f/zR)²) cancellation, a few 1e-12 of (zR/f)²."""
PHASE_COMPLEX64_RAD = 1e-2
"""complex64 rounding of a lens phase of up to ~50 rad in the tested window (≈ 3e-6 rad; wide margin)."""
SPOT_SIZE_REL = 0.05
"""Second-moment w from a 0.005 mm grid and a 1 mm z scan vs λf/(πw) (sampling, not physics)."""
APERTURE_AREA_REL = 0.03
"""Pixelated (0.1 mm) disc of radius 1 mm: one-pixel edge ramp perimeter error ≲ 3 %."""


def _gauss_field(n_pix: int, d: float, w: float) -> Field:
    c = (np.arange(n_pix) - n_pix // 2) * d
    r2 = c[None, :] ** 2 + c[:, None] ** 2
    u = np.exp(-r2 / w**2).astype(np.complex64)
    return Field(u, d, d, WL_UM, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)


def _asm(u: np.ndarray, d: float, ds: float) -> np.ndarray:
    """Test-local envelope ASM, H = exp(-i (kz - k0) ds)."""
    f = np.fft.fftfreq(u.shape[0], d)
    f2 = f[None, :] ** 2 + f[:, None] ** 2
    kz = np.sqrt(np.maximum(K0**2 - (2 * math.pi) ** 2 * f2, 0.0))
    return np.fft.ifft2(np.fft.fft2(u) * np.exp(-1j * (kz - K0) * ds))


def test_abcd_matrix():
    m = abcd(paraxial_surface(1, 100.0, 0.0))
    assert np.array_equal(m, [[1.0, 0.0], [-0.01, 1.0]])
    assert np.array_equal(abcd(paraxial_surface(1, -50.0, 0.0)), [[1.0, 0.0], [0.02, 1.0]])


def test_abcd_infinite_focal_is_identity():
    assert np.array_equal(abcd(paraxial_surface(1, math.inf, 0.0)), np.eye(2))


def test_rejects_non_paraxial_surface():
    with pytest.raises(ValueError):
        abcd(make_surface(1))


def test_deflect_matches_formula():
    s = paraxial_surface(1, 100.0, 0.0)
    pos = np.array([[0.0, 0.0, 0.0], [10.0, -5.0, 0.0], [3.0, 4.0, 0.0]])
    t_in = np.array([[0.0, 0.0], [0.01, 0.02], [-0.1, 0.05]])
    d = np.column_stack([t_in, np.ones(3)])
    d /= np.linalg.norm(d, axis=1)[:, None]
    n = 1.0003
    out = deflect(s, pos, d, n)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    t_out = out[:, :2] / out[:, 2:3]
    assert np.allclose(t_out, t_in - pos[:, :2] / (n * 100.0), atol=FLOAT_ABS)
    assert np.allclose(out[0], [0.0, 0.0, 1.0])


def test_deflect_collimated_ray_hits_focus():
    f = 100.0
    s = paraxial_surface(1, f, 0.0)
    pos = np.array([[2.0, -3.0, 0.0]])
    out = deflect(s, pos, np.array([[0.0, 0.0, 1.0]]), 1.0)
    z_cross = -pos[0, 0] / (out[0, 0] / out[0, 2])
    assert z_cross == pytest.approx(f, rel=FLOAT_REL)
    assert pos[0, 1] + out[0, 1] / out[0, 2] * z_cross == pytest.approx(0.0, abs=RAY_HEIGHT_ABS_MM)


def test_deflect_converges_for_light_travelling_minus_z():
    """M4 (lead decision, Zemax convention): f > 0 converges whatever the propagation direction, as
    after a mirror. A collimated ray going −z at height h crosses the axis at local z = −f."""
    f = 100.0
    s = paraxial_surface(1, f, 0.0)
    pos = np.array([[2.0, -3.0, 0.0]])
    out = deflect(s, pos, np.array([[0.0, 0.0, -1.0]]), 1.0)
    assert out[0, 2] < 0.0
    z_cross = -pos[0, 0] / (out[0, 0] / out[0, 2])
    assert z_cross == pytest.approx(-f, rel=FLOAT_REL)
    assert pos[0, 1] + out[0, 1] / out[0, 2] * z_cross == pytest.approx(0.0, abs=RAY_HEIGHT_ABS_MM)


def test_deflect_minus_z_is_the_mirror_image_of_plus_z():
    s = paraxial_surface(1, 100.0, 0.0)
    pos = np.array([[10.0, -5.0, 0.0], [3.0, 4.0, 0.0]])
    d = np.array([[0.01, 0.02, 1.0], [-0.1, 0.05, 1.0]])
    d /= np.linalg.norm(d, axis=1)[:, None]
    flip = np.array([1.0, 1.0, -1.0])
    n = 1.0003
    np.testing.assert_allclose(deflect(s, pos, d * flip, n), deflect(s, pos, d, n) * flip, rtol=0, atol=FLOAT_ABS)


def test_deflect_infinite_focal_is_noop():
    s = paraxial_surface(1, math.inf, 0.0)
    d = np.array([[0.1, 0.2, math.sqrt(1 - 0.05)]])
    assert np.allclose(deflect(s, np.array([[5.0, 5.0, 0.0]]), d, 1.0), d)


def test_pilot_abcd_mapping():
    f = 100.0
    w0, wl_mm = 1.0, WL_UM * 1e-3
    zr = math.pi * w0**2 / wl_mm
    pilot = pilot_from_waist((w0, w0), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    op = operator(paraxial_surface(1, f, 0.0))
    res = op(_gauss_field(64, 0.1, 1.0), pilot)
    q_out = 1.0 / (1.0 / (1j * zr) - 1.0 / f)
    assert np.allclose(res.pilot.Q, np.diag([q_out, q_out]), rtol=FLOAT_REL)
    s_waist = res.pilot.s_waist_mm[0]
    assert s_waist == pytest.approx(-q_out.real + 0.0, rel=Q_CANCEL_REL)
    assert s_waist == pytest.approx(f / (1 + (f / zr) ** 2), rel=Q_CANCEL_REL)
    assert res.pilot.s_mm == 0.0 and res.pilot.n == 1.0


def test_pilot_thin_lens_relation():
    """1/q' = 1/q - 1/f for a waist f upstream of the lens."""
    f, w0 = 100.0, 0.05
    pilot = pilot_from_waist((w0, w0), (-f, -f), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    res = operator(paraxial_surface(1, f, 0.0))(_gauss_field(32, 0.01, w0), pilot)
    q = f + 1j * pilot.zR_mm[0]
    assert res.pilot.Q[0, 0] == pytest.approx(1.0 / (1.0 / q - 1.0 / f))
    assert res.pilot.Q[0, 1] == 0.0


def test_operator_is_surface_operator():
    op = operator(paraxial_surface(3, 50.0, 0.0))
    assert isinstance(op, SurfaceOperator)
    assert op.surface_index == 3 and op.model == "thin"


def test_phase_is_plus_k_rho2_over_2f():
    f = 100.0
    field = _gauss_field(64, 0.05, 1.0)
    pilot = PilotState(np.eye(2) * 1j, 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    out = operator(paraxial_surface(1, f, 0.0))(field, pilot).field
    c = (np.arange(64) - 32) * 0.05
    expected = K0 * (c[None, :] ** 2 + c[:, None] ** 2) / (2 * f)
    ratio = out.u / field.u
    dphi = np.angle(ratio * np.exp(-1j * expected))
    assert np.max(np.abs(dphi[20:44, 20:44])) <= PHASE_COMPLEX64_RAD


def test_sign_converging_lens_focuses_at_plus_f():
    f, w = 100.0, 1.0
    n_pix, d = 4096, 0.005
    field = _gauss_field(n_pix, d, w)
    pilot = PilotState(np.eye(2) * 1j * 1e4, 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    u = operator(paraxial_surface(1, f, 0.0))(field, pilot).field.u.astype(np.complex128)
    zs = np.arange(94.0, 106.5, 1.0)
    peaks = [np.abs(_asm(u, d, z)).max() ** 2 for z in zs]
    z_best = zs[int(np.argmax(peaks))]
    assert abs(z_best - f) <= 1.0
    # a diverging reading of the sign would focus at -f: nothing sharp at +f then
    neg = np.abs(_asm(u, d, -f)).max() ** 2
    assert max(peaks) > 100 * neg
    # focal spot w0' = lambda f / (pi w)
    i = np.abs(_asm(u, d, z_best)[n_pix // 2, :]) ** 2
    c = (np.arange(n_pix) - n_pix // 2) * d
    w_meas = 2 * math.sqrt(np.sum(i * c**2) / np.sum(i))
    assert w_meas == pytest.approx(WL_UM * 1e-3 * f / (math.pi * w), rel=SPOT_SIZE_REL)


def test_sphere_quad_reference_absorbs_lens_phase():
    f = 100.0
    q = np.diag([-200.0 + 0j, -200.0 + 0j]) + 1j * np.eye(2) * 5.0
    field = Field(np.ones((16, 16), np.complex64), 0.1, 0.1, WL_UM, 1.0, 0.0, "sphere_quad", q, None, IDENTITY_FRAME)
    pilot = PilotState(q, 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    out = operator(paraxial_surface(1, f, 0.0))(field, pilot).field
    assert np.allclose(np.linalg.inv(out.ref_Q), np.linalg.inv(q) - np.eye(2) / f)
    assert np.allclose(out.u, field.u)


def test_aperture_mask_applied():
    s = paraxial_surface(1, math.inf, 0.0, aperture_radius_mm=1.0)
    field = _gauss_field(64, 0.1, 1e6)  # flat top, amplitude 1
    pilot = PilotState(np.eye(2) * 1j, 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    u = operator(s)(field, pilot).field.u
    assert abs(u[32, 32]) == pytest.approx(1.0)
    assert abs(u[32, 32 + 5]) == pytest.approx(1.0)  # r = 0.5
    assert abs(u[32, 32 + 15]) == 0.0  # r = 1.5
    assert abs(u[0, 0]) == 0.0
    area = np.sum(np.abs(u)) * 0.1**2  # transmission area
    assert area == pytest.approx(math.pi, rel=APERTURE_AREA_REL)


def test_field_not_mutated():
    field = _gauss_field(16, 0.1, 1.0)
    before = field.u.copy()
    pilot = PilotState(np.eye(2) * 1j, 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    operator(paraxial_surface(1, 30.0, 0.0))(field, pilot)
    assert np.array_equal(field.u, before)


def test_pupil_dc_rejected():
    field = Field(
        np.ones((8, 8), np.complex64), 0.01, 0.01, WL_UM, 1.0, 0.0, "pupil_dc", None, (10.0, 10.0), IDENTITY_FRAME
    )
    pilot = PilotState(np.eye(2) * 1j, 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    with pytest.raises(ValueError):
        operator(paraxial_surface(1, 30.0, 0.0))(field, pilot)


def test_deflect_rejects_ray_in_the_surface_plane():
    """A direction with dz = 0 has no slope; it must raise, not return NaN/inf."""
    s = paraxial_surface(1, 100.0, 0.0)
    with pytest.raises(ValueError):
        deflect(s, np.array([[1.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]), 1.0)


@pytest.mark.parametrize("shape", [(7, 9), (8, 6)])
def test_grid_centre_is_pixel_ny2_nx2(shape):
    """Wave grid convention (contracts.wave_types, wave/metrics, asm padding): the frame origin is
    pixel (ny // 2, nx // 2), x = (ix − nx // 2)·dx. The lens phase is zero there and symmetric."""
    ny, nx = shape
    d = 0.1
    field = Field(np.ones(shape, np.complex64), d, d, WL_UM, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    pilot = PilotState(np.eye(2) * 1j, 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    u = operator(paraxial_surface(1, 100.0, 0.0))(field, pilot).field.u
    cy, cx = ny // 2, nx // 2
    assert np.angle(u[cy, cx]) == 0.0
    assert u[cy, cx + 1] == u[cy, cx - 1]
    assert u[cy + 1, cx] == u[cy - 1, cx]
