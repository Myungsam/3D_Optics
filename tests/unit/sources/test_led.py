"""Unit tests for sources/led.py (spectrum sampling, patches, emission pattern, J_eff splat kernel)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from optray.contracts.source_imaging_types import LED_SPECTRUM_SAMPLES, LedSource, Spectrum
from optray.sources.led import emission_weight, make_patches, patch_size_mm, sample_spectrum, splat_kernel


def _led(emitter=(1.0, 2.0), pattern="lambertian", param=1.0) -> LedSource:
    return LedSource(emitter, Spectrum(0.53, 0.03), pattern, param, 100.0)


def test_spectrum_weights_sum_to_one_and_default_count():
    wl, w = sample_spectrum(Spectrum(0.53, 0.03))
    assert len(wl) == LED_SPECTRUM_SAMPLES
    assert w.sum() == pytest.approx(1.0, abs=1e-12)


def test_spectrum_is_symmetric_with_correct_fwhm_sigma():
    wl, _ = sample_spectrum(Spectrum(0.53, 0.03, 201))
    assert wl.mean() == pytest.approx(0.53, abs=1e-12)
    sigma = 0.03 / (2 * math.sqrt(2 * math.log(2)))
    assert wl.std() == pytest.approx(sigma, rel=0.02)
    assert np.all(np.diff(wl) > 0)


def test_monochromatic_gives_single_sample():
    wl, w = sample_spectrum(Spectrum(0.532, 0.0))
    assert wl.tolist() == [0.532]
    assert w.tolist() == [1.0]


@pytest.mark.parametrize("bad", [Spectrum(0.0, 0.0), Spectrum(0.5, -0.1), Spectrum(0.5, 0.1, 0), Spectrum(0.05, 1.0)])
def test_invalid_spectrum_raises(bad):
    with pytest.raises(ValueError):
        sample_spectrum(bad)


def test_lambertian_weight():
    led = _led(param=3.0)
    th = math.radians(30)
    assert emission_weight(led, np.array(math.tan(th)), np.array(0.0)) == pytest.approx(math.cos(th) ** 3)
    assert emission_weight(led, np.array(0.0), np.array(0.0)) == pytest.approx(1.0)


def test_gaussian_weight_is_e_minus_two_at_divergence_angle():
    led = _led(pattern="gaussian", param=0.2)
    w = emission_weight(led, np.array(math.tan(0.2)), np.array(0.0))
    assert w == pytest.approx(math.exp(-2.0), rel=1e-12)


def test_gaussian_nonpositive_divergence_raises():
    with pytest.raises(ValueError):
        emission_weight(_led(pattern="gaussian", param=0.0), np.array(0.0), np.array(0.0))


def test_patches_cover_emitter_with_equal_weights():
    led = _led((1.0, 2.0))
    ps = make_patches(led, (3, 2))
    assert len(ps) == 6
    assert sum(p.weight for p in ps) == pytest.approx(1.0)
    xs = sorted({round(p.center_mm[0], 12) for p in ps})
    ys = sorted({round(p.center_mm[1], 12) for p in ps})
    assert xs == pytest.approx([-1 / 3, 0.0, 1 / 3])
    assert ys == pytest.approx([-0.5, 0.5])
    assert patch_size_mm(led, (3, 2)) == pytest.approx((1 / 3, 1.0))


def test_single_patch_is_centred_and_default_is_3x3():
    assert make_patches(_led(), (1, 1))[0].center_mm == (0.0, 0.0)
    assert len(make_patches(_led())) == 9


def test_invalid_patch_counts_raise():
    with pytest.raises(ValueError):
        make_patches(_led(), (0, 3))


def test_kernel_zero_jacobian_is_delta():
    k = splat_kernel((1.0, 1.0), np.zeros((2, 2)), 33, 0.01, 0.01)
    assert k[16, 16] == pytest.approx(1.0)
    assert k.sum() == pytest.approx(1.0)
    assert np.count_nonzero(k) == 1


def test_kernel_sums_to_one_and_has_expected_second_moment():
    dx = 0.01
    k = splat_kernel((1.0, 0.5), np.diag([-1.0, 1.0]), 257, dx, dx)
    assert k.sum() == pytest.approx(1.0, abs=1e-12)
    x = (np.arange(257) - 128) * dx
    var_x = (k.sum(axis=0) * x**2).sum()
    var_y = (k.sum(axis=1) * x**2).sum()
    assert var_x == pytest.approx(1.0**2 / 12, rel=0.02)
    assert var_y == pytest.approx(0.5**2 / 12, rel=0.02)


def test_kernel_extent_follows_jacobian_scale():
    dx = 0.01
    k = splat_kernel((1.0, 1.0), 0.5 * np.eye(2), 201, dx, dx)
    cols = np.nonzero(k.sum(axis=0) > 1e-9)[0]
    assert (cols.max() - cols.min()) * dx == pytest.approx(0.5, abs=3 * dx)


def test_kernel_shear_places_mass_along_diagonal():
    dx = 0.01
    k = splat_kernel((1.0, 1.0), np.array([[1.0, 1.0], [0.0, 0.0]]), 301, dx, dx)
    assert np.count_nonzero(k.sum(axis=1) > 1e-12) <= 2  # y collapsed to one row
    cols = np.nonzero(k.sum(axis=0) > 1e-9)[0]
    assert (cols.max() - cols.min()) * dx == pytest.approx(2.0, abs=3 * dx)


def test_kernel_is_mirror_symmetric_for_negative_jacobian():
    k = splat_kernel((0.8, 0.8), -np.eye(2), 129, 0.02, 0.02)
    assert np.allclose(k, k[::-1, ::-1], atol=1e-12)


def test_kernel_off_grid_raises_and_bad_jacobian_raises():
    with pytest.raises(ValueError):
        splat_kernel((1.0, 1.0), np.eye(2), 11, 1e-6, 1e-6)
    with pytest.raises(ValueError):
        splat_kernel((1.0, 1.0), np.full((2, 2), np.nan), 11, 0.1, 0.1)


# --- R6 M2/M3/L6 -----------------------------------------------------------------------------------

_SIGMA_REL_TOL = 1e-9  # variance-preserving offsets make the population std exact
_KERNEL_FRACTION_ABS = 1e-12


def test_spectrum_std_preserved_at_small_n():
    for n in (9, 5, 3):
        wl, w = sample_spectrum(Spectrum(0.53, 0.03, n))
        sigma = 0.03 / (2 * math.sqrt(2 * math.log(2)))
        assert math.sqrt(float(np.sum(w * (wl - 0.53) ** 2))) == pytest.approx(sigma, rel=_SIGMA_REL_TOL)
        assert wl.mean() == pytest.approx(0.53, abs=1e-12)


def test_emission_weight_is_cos_m_not_projected_solid_angle_measure():
    # The pattern is the intensity cos^m(theta); the cos^(m+3) of the integration measure is applied
    # by the caller, not here.
    led = _led(param=1.0)
    assert emission_weight(led, np.array(math.tan(math.radians(60))), np.array(0.0)) == pytest.approx(0.5)
    led = _led(param=5.0)
    th = math.radians(20)
    t = math.tan(th)
    assert emission_weight(led, np.array(t / math.sqrt(2)), np.array(t / math.sqrt(2))) == pytest.approx(
        math.cos(th) ** 5
    )


def test_splat_kernel_reports_lost_fraction():
    k, lost = splat_kernel((1.0, 1.0), np.eye(2), 201, 0.01, 0.01, return_lost=True)
    assert lost == pytest.approx(0.0, abs=_KERNEL_FRACTION_ABS)
    assert k.sum() == pytest.approx(1.0, abs=_KERNEL_FRACTION_ABS)
    # grid half-width 0.5 mm * (n//2=50 px * 0.01) covers only half of a 2 mm emitter along x
    k, lost = splat_kernel((2.0, 0.2), np.eye(2), 101, 0.01, 0.01, return_lost=True)
    assert 0.4 < lost < 0.6
    assert k.sum() == pytest.approx(1.0, abs=_KERNEL_FRACTION_ABS)


def test_splat_kernel_default_return_unchanged():
    out = splat_kernel((1.0, 1.0), 0.5 * np.eye(2), 201, 0.01, 0.01)
    assert isinstance(out, np.ndarray)
