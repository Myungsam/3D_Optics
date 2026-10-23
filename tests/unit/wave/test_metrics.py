"""Beam metrics (wave/metrics.py) against analytic Gaussian and Airy patterns."""

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest
from scipy.special import j1

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import ISO11146_WINDOW, Field
from optray.wave.metrics import (
    airy_first_zero,
    centroid,
    contrast,
    iso11146_moments,
    radius_1e2,
    rms_wavefront,
    second_moment_radius,
    total_power,
)

AC_CONSTANTS = Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml"
AC09 = tomllib.loads(AC_CONSTANTS.read_text(encoding="utf-8"))["ac09"]
AIRY_ZERO = 3.8317059702075125  # first zero of J1


def _grid(nx, ny, dx, dy):
    x = (np.arange(nx) - nx // 2) * dx
    y = (np.arange(ny) - ny // 2) * dy
    return np.meshgrid(x, y)  # x[iy, ix]; frame origin at (ny//2, nx//2)


def _gauss_i(wx, wy, x0=0.0, y0=0.0, nx=512, ny=384, dx=0.01, dy=0.0125, i0=1.0):
    x, y = _grid(nx, ny, dx, dy)
    return i0 * np.exp(-2 * (x - x0) ** 2 / wx**2 - 2 * (y - y0) ** 2 / wy**2)


def _field(u, dx, dy):
    return Field(
        u=np.asarray(u, dtype=np.complex64),
        dx=dx,
        dy=dy,
        wl0_um=0.6328,
        n=1.0,
        s_mm=0.0,
        representation="plane",
        ref_Q=None,
        ref_R=None,
        frame=IDENTITY_FRAME,
    )


def _noisy(i, offset, sigma, seed=1):
    rng = np.random.default_rng(seed)
    return i + offset + rng.normal(0.0, sigma, i.shape)


# --- ISO 11146 second moments --------------------------------------------------------


def test_gaussian_field_radius_exact():
    dx, dy = 0.01, 0.0125
    x, y = _grid(512, 384, dx, dy)
    wx, wy = 0.40, 0.55
    # complex envelope with a curved phase: the metric must use |u|² only
    u = np.exp(-((x - 0.07) ** 2) / wx**2 - (y + 0.11) ** 2 / wy**2) * np.exp(1j * 40.0 * (x**2 + y**2))
    rx, ry = second_moment_radius(_field(u, dx, dy))
    assert rx == pytest.approx(wx, rel=1e-4)
    assert ry == pytest.approx(wy, rel=1e-4)


def test_gaussian_default_window_is_contract_constant():
    i = _gauss_i(0.3, 0.3)
    f = _field(np.sqrt(i), 0.01, 0.0125)
    assert second_moment_radius(f) == second_moment_radius(f, iso11146_window=ISO11146_WINDOW)


def test_array_and_field_forms_agree():
    i = _gauss_i(0.4, 0.5, x0=0.2)
    m = iso11146_moments(i, 0.01, 0.0125)
    rx, ry = second_moment_radius(_field(np.sqrt(i), 0.01, 0.0125))
    assert (m.wx, m.wy) == pytest.approx((rx, ry), rel=1e-6)
    assert m.xc == pytest.approx(0.2, abs=1e-6)
    assert m.n_iter >= 1


def test_noisy_tails_do_not_bias_radius():
    wx, wy = 0.40, 0.30
    clean = _gauss_i(wx, wy, x0=0.3, y0=-0.2)
    # σ_noise = 0.003 of the peak gives a random radius error of ~0.3 % in the 3w window
    i = _noisy(clean, offset=0.03, sigma=0.003)
    m = iso11146_moments(i, 0.01, 0.0125)
    assert m.wx == pytest.approx(wx, rel=0.01)
    assert m.wy == pytest.approx(wy, rel=0.01)
    assert m.baseline == pytest.approx(0.03, abs=1e-3)
    # control: plain full-frame moments of the same data are badly biased
    x, y = _grid(512, 384, 0.01, 0.0125)
    naive = 2 * math.sqrt(float((i * (x - (i * x).sum() / i.sum()) ** 2).sum() / i.sum()))
    assert naive > 2 * wx


def test_noise_without_offset_is_unbiased_over_seeds():
    w = 0.35
    clean = _gauss_i(w, w)
    r = [iso11146_moments(_noisy(clean, 0.0, 0.005, seed=s), 0.01, 0.0125).wx for s in range(16)]
    assert np.mean(r) == pytest.approx(w, rel=2e-3)


def test_window_excludes_far_feature():
    # a weak ghost spot 12w away would dominate an unwindowed second moment
    w = 0.2
    i = _gauss_i(w, w) + 0.01 * _gauss_i(w, w, x0=-2.4)
    m = iso11146_moments(i, 0.01, 0.0125)
    assert m.wx == pytest.approx(w, rel=1e-3)
    assert m.xc == pytest.approx(0.0, abs=1e-4)


def test_wider_window_converges_to_same_gaussian_radius():
    i = _gauss_i(0.3, 0.3)
    r3 = iso11146_moments(i, 0.01, 0.0125).wx
    r4 = iso11146_moments(i, 0.01, 0.0125, iso11146_window=4.0).wx
    assert r3 == pytest.approx(r4, rel=1e-6)


def test_dark_field_raises():
    with pytest.raises(ValueError):
        second_moment_radius(_field(np.zeros((64, 64)), 0.01, 0.01))


@pytest.mark.parametrize(
    "kwargs",
    [dict(data=np.ones(16), dx=0.1), dict(data=np.ones((8, 8)), dx=None), dict(data=np.ones((8, 8)), dx=-1.0)],
)
def test_bad_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        iso11146_moments(kwargs["data"], kwargs["dx"])


def test_bad_window_raises():
    with pytest.raises(ValueError):
        iso11146_moments(_gauss_i(0.3, 0.3), 0.01, 0.0125, iso11146_window=0.0)


# --- centroid, power, 1/e² ------------------------------------------------------------


def test_centroid_of_shifted_spot():
    x0, y0 = 0.373, -0.2117  # not on a pixel centre
    xc, yc = centroid(_gauss_i(0.25, 0.3, x0=x0, y0=y0), 0.01, 0.0125)
    assert xc == pytest.approx(x0, abs=1e-6)
    assert yc == pytest.approx(y0, abs=1e-6)


def test_centroid_of_shifted_spot_with_noise():
    x0, y0 = -0.611, 0.452
    i = _noisy(_gauss_i(0.25, 0.3, x0=x0, y0=y0), offset=0.02, sigma=0.003, seed=7)
    xc, yc = centroid(i, 0.01, 0.0125)
    assert abs(xc - x0) < 0.1 * 0.01
    assert abs(yc - y0) < 0.1 * 0.0125


def test_centroid_of_field_uses_frame_origin_at_centre_pixel():
    u = np.zeros((65, 64), dtype=np.complex64)
    u[32, 32] = 1.0  # (ny//2, nx//2)
    f = _field(u, 0.1, 0.2)
    assert centroid(f) == pytest.approx((0.0, 0.0), abs=1e-12)
    assert second_moment_radius(f) == (0.0, 0.0)  # a single pixel has zero width
    u = np.zeros((65, 64), dtype=np.complex64)
    u[30, 35] = 1.0
    assert centroid(_field(u, 0.1, 0.2)) == pytest.approx((0.3, -0.4), abs=1e-12)


def test_total_power_gaussian():
    i0, wx, wy = 2.5, 0.4, 0.3
    p = total_power(_gauss_i(wx, wy, i0=i0), 0.01, 0.0125)
    assert p == pytest.approx(i0 * math.pi * wx * wy / 2, rel=1e-9)


def test_total_power_field_matches_array():
    i = _gauss_i(0.4, 0.3)
    assert total_power(_field(np.sqrt(i), 0.01, 0.0125)) == pytest.approx(total_power(i, 0.01, 0.0125), rel=1e-6)


def test_radius_1e2_gaussian_off_pixel():
    wx, wy = 0.4, 0.3
    rx, ry = radius_1e2(_gauss_i(wx, wy, x0=0.0043, y0=-0.0061), 0.01, 0.0125)
    assert rx == pytest.approx(wx, rel=1e-3)
    assert ry == pytest.approx(wy, rel=1e-3)


def test_radius_1e2_beam_larger_than_grid_raises():
    with pytest.raises(ValueError):
        radius_1e2(_gauss_i(5.0, 5.0), 0.01, 0.0125)


# --- Airy first zero -----------------------------------------------------------------


def _airy(r1, x0, y0, n, dx):
    x, y = _grid(n, n, dx, dx)
    v = AIRY_ZERO * np.hypot(x - x0, y - y0) / r1
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(v > 0, 2 * j1(v) / v, 1.0)
    return a**2


@pytest.mark.parametrize("px_per_r1", [AC09["paraxial"]["min_px_per_r1"], 12.5])
def test_airy_first_zero_subpixel(px_per_r1):
    dx = 0.5e-3  # mm
    r1 = px_per_r1 * dx
    i = _airy(r1, x0=0.31 * dx, y0=-0.27 * dx, n=256, dx=dx)
    assert abs(airy_first_zero(i, dx) - r1) < 0.1 * dx


def test_airy_first_zero_field_and_explicit_center():
    dx = 0.5e-3
    r1 = 10 * dx
    i = _airy(r1, x0=3 * dx, y0=-2 * dx, n=128, dx=dx)
    f = _field(np.sqrt(i), dx, dx)
    assert abs(airy_first_zero(f, center=(3 * dx, -2 * dx)) - r1) < 0.05 * dx


def test_airy_first_zero_with_noise():
    dx = 0.5e-3
    r1 = 10 * dx
    i = _noisy(_airy(r1, 0.0, 0.0, 256, dx), offset=0.0, sigma=1e-3, seed=3)
    assert abs(airy_first_zero(i, dx) - r1) < 0.2 * dx


def test_airy_first_zero_gaussian_has_no_minimum():
    with pytest.raises(ValueError):
        airy_first_zero(_gauss_i(0.1, 0.1, nx=128, ny=128, dx=0.01, dy=0.01), 0.01)


# --- contrast, RMS wavefront ---------------------------------------------------------


def test_michelson_contrast():
    x = np.arange(480) / 480
    assert contrast((0.5 + 0.5 * np.cos(2 * math.pi * 48 * x)) ** 2) == pytest.approx(1.0, abs=1e-12)
    assert contrast(np.full(32, 3.0)) == 0.0


def test_harmonic_contrast_weak_grating():
    x = np.arange(256) / 256
    p = 1.0 + 0.1 * np.cos(2 * math.pi * 20 * x + 0.7)
    assert contrast(p, harmonic=20) == pytest.approx(0.1, rel=1e-12)
    assert contrast(np.tile(p, (5, 1)), harmonic=20) == pytest.approx(0.1, rel=1e-12)
    assert contrast(p, harmonic=21) == pytest.approx(0.0, abs=1e-12)


def test_harmonic_out_of_range_raises():
    with pytest.raises(ValueError):
        contrast(np.ones(16), harmonic=8)


def test_rms_wavefront_piston_removed():
    x, y = _grid(64, 64, 1.0, 1.0)
    w = 5.0 + 0.2 * np.cos(2 * math.pi * x / 16)  # RMS of a cosine = a/√2
    assert rms_wavefront(w) == pytest.approx(0.2 / math.sqrt(2), rel=1e-12)


def test_rms_wavefront_tilt_and_mask():
    dx = 0.05
    x, y = _grid(64, 64, dx, dx)
    pupil = np.hypot(x, y) <= 1.5
    z = 0.1 * (2 * (x**2 + y**2) / 1.5**2 - 1)  # defocus-like term
    w = np.where(pupil, 3.0 + 0.7 * x - 0.4 * y + z, np.nan)
    ref = float(np.sqrt(np.mean((z[pupil] - z[pupil].mean()) ** 2)))
    assert rms_wavefront(w, pupil, remove_tilt=True, dx=dx, dy=dx) == pytest.approx(ref, rel=1e-3)
    assert rms_wavefront(w, pupil) > 5 * ref


def test_rms_wavefront_weights():
    w = np.array([[0.0, 1.0, 100.0]])
    assert rms_wavefront(w, np.array([[1.0, 1.0, 0.0]])) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        rms_wavefront(w, np.array([[-1.0, 1.0, 1.0]]))
