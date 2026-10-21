"""Unit tests for ``optray.imaging.analysis`` against closed-form images."""

from __future__ import annotations

import numpy as np
import pytest

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.source_imaging_types import Mask
from optray.contracts.wave_types import Field
from optray.imaging import analysis as an


def _grating(n: int, k: int, c: float, axis: int = 1) -> np.ndarray:
    x = np.arange(n) / n
    line = 1.0 + c * np.cos(2 * np.pi * k * x)
    return np.tile(line, (n, 1)) if axis == 1 else np.tile(line[:, None], (1, n))


def test_pixel_coords_centre_pixel_is_origin():
    ax = an.pixel_coords(8, 0.5)
    assert ax[4] == 0.0 and ax[0] == -2.0 and ax[-1] == 1.5


def test_michelson_contrast_known_values():
    assert an.michelson_contrast([1.0, 3.0]) == pytest.approx(0.5)
    assert an.michelson_contrast(np.full(5, 2.0)) == 0.0
    with pytest.raises(ValueError):
        an.michelson_contrast([0.0, 0.0])


@pytest.mark.parametrize("axis", [0, 1])
def test_harmonic_contrast_recovers_modulation_depth(axis):
    img = _grating(64, 5, 0.37, axis)
    assert an.harmonic_contrast(img, 5, axis) == pytest.approx(0.37, abs=1e-12)
    assert an.harmonic_contrast(img, 4, axis) == pytest.approx(0.0, abs=1e-12)


def test_harmonic_contrast_ignores_other_axis_and_validates():
    img = _grating(64, 5, 0.2, axis=1)
    assert an.harmonic_contrast(img, 5, axis=0) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        an.harmonic_contrast(img, 40)
    with pytest.raises(ValueError):
        an.harmonic_contrast(img, 5, axis=2)
    with pytest.raises(ValueError):
        an.harmonic_contrast(np.zeros((8, 8)), 1)


def test_transfer_value_divides_by_normalizer():
    img = _grating(64, 3, 0.05)
    assert an.transfer_value(img, 3, 0.1) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        an.transfer_value(img, 3, 0.0)


def test_diffraction_mtf_endpoints_and_monotonic():
    assert an.diffraction_mtf(0.0) == pytest.approx(1.0)
    assert an.diffraction_mtf(1.0) == pytest.approx(0.0)
    assert an.diffraction_mtf(1.7) == pytest.approx(0.0)
    v = np.linspace(0, 1, 50)
    assert np.all(np.diff(an.diffraction_mtf(v)) <= 0)


def test_mtf_cutoff_fit_recovers_truth_from_noisy_data():
    fc = 41.3
    nu = np.linspace(2, 36, 17)
    rng = np.random.default_rng(1)
    t = an.diffraction_mtf(nu / fc) + rng.normal(0, 1e-3, nu.size)
    assert an.mtf_cutoff_fit(nu, t, 40.0) == pytest.approx(fc, rel=5e-3)


def test_mtf_cutoff_fit_rejects_bad_shapes():
    with pytest.raises(ValueError):
        an.mtf_cutoff_fit([1.0, 2.0], [1.0], 40.0)


def test_coherent_cutoff_bracket():
    sweep = {48: 0.99, 49: 0.95, 51: 0.01, 52: 0.0}
    fc, hw = an.coherent_cutoff_bracket(sweep, 2.5, 0.9, 0.02)
    assert fc == pytest.approx(0.5 * (49 + 51) / 2.5)
    assert hw == pytest.approx(0.5 * 2 / 2.5)


def test_coherent_cutoff_bracket_errors():
    with pytest.raises(ValueError):
        an.coherent_cutoff_bracket({48: 0.99, 49: 0.95}, 2.5, 0.9, 0.02)
    with pytest.raises(ValueError):
        an.coherent_cutoff_bracket({48: 0.0, 49: 0.99}, 2.5, 0.9, 0.02)


def _blob(n: int, cx_px: float, cy_px: float, sx: float, sy: float) -> np.ndarray:
    ix = np.arange(n) - n // 2
    x, y = np.meshgrid(ix, ix)
    return np.exp(-((x - cx_px) ** 2) / (2 * sx**2) - ((y - cy_px) ** 2) / (2 * sy**2))


def test_centroid_axes_and_pitch():
    img = _blob(128, 10.0, -6.0, 3.0, 3.0)
    cx, cy = an.centroid(img, 0.1)
    assert cx == pytest.approx(1.0, abs=1e-6)
    assert cy == pytest.approx(-0.6, abs=1e-6)
    cx2, cy2 = an.centroid(img, 0.1, 0.2)
    assert cx2 == pytest.approx(1.0, abs=1e-6)
    assert cy2 == pytest.approx(-1.2, abs=1e-6)


def test_centroid_zero_weight_raises():
    with pytest.raises(ValueError):
        an.centroid(np.zeros((4, 4)), 1.0)
    with pytest.raises(ValueError):
        an.centroid(np.zeros(4), 1.0)


def test_rms_width_gaussian():
    img = _blob(256, 7.0, 3.0, 5.0, 8.0)
    wx, wy = an.rms_width(img, 0.5)
    assert wx == pytest.approx(2.5, rel=1e-3)
    assert wy == pytest.approx(4.0, rel=1e-3)


def test_magnification_inverted_unit_image_of_off_centre_object():
    obj = _blob(128, 12.0, -8.0, 4.0, 4.0)
    img = obj[::-1, ::-1]  # 180-degree rotation about pixel n // 2 maps index i -> n - i
    img = np.roll(img, 1, axis=(0, 1))
    mx, my = an.magnification(img, obj, (0.1, 0.1), (0.1, 0.1))
    assert mx == pytest.approx(-1.0, rel=1e-6)
    assert my == pytest.approx(-1.0, rel=1e-6)


def test_magnification_scaled_by_pitch():
    obj = _blob(64, 6.0, 4.0, 3.0, 3.0)
    mx, my = an.magnification(obj, obj, (0.2, 0.1), (0.1, 0.1))
    assert mx == pytest.approx(2.0) and my == pytest.approx(1.0)


def test_magnification_on_axis_reference_raises():
    obj = _blob(64, 0.0, 4.0, 3.0, 3.0)
    with pytest.raises(ValueError):
        an.magnification(obj, obj, (1.0, 1.0), (1.0, 1.0))


def test_mask_intensity_is_modulus_squared():
    t = np.array([[1.0, 0.5j], [0.0, -0.5]], dtype=np.complex64)
    out = an.mask_intensity(Mask(t=t, dx_mm=1.0, dy_mm=1.0))
    np.testing.assert_allclose(out, [[1.0, 0.25], [0.0, 0.25]])


def test_field_centroid_uses_field_pitch():
    intensity = _blob(64, 5.0, -3.0, 2.0, 2.0)
    u = np.sqrt(intensity).astype(np.complex64)
    field = Field(
        u=u,
        dx=0.01,
        dy=0.02,
        wl0_um=0.55,
        n=1.0,
        s_mm=0.0,
        representation="plane",
        ref_Q=None,
        ref_R=None,
        frame=IDENTITY_FRAME,
    )
    cx, cy = an.field_centroid(field)
    assert cx == pytest.approx(0.05, abs=1e-5)
    assert cy == pytest.approx(-0.06, abs=1e-5)



def test_contrast_dispatch():
    img = _grating(64, 5, 0.37)
    assert an.contrast([1.0, 3.0]) == pytest.approx(0.5)
    assert an.contrast(img, method="harmonic", k=5) == pytest.approx(0.37, abs=1e-12)
    with pytest.raises(ValueError):
        an.contrast(img, method="harmonic")
    with pytest.raises(ValueError):
        an.contrast(img, method="rms")


_NOISE_LEVEL = 1e-13  # asymmetric rounding-level residue on an otherwise centred reference


def test_magnification_near_zero_reference_centroid_raises():
    obj = _blob(64, 0.0, 0.0, 3.0, 3.0)
    obj[10, 10] += _NOISE_LEVEL  # centroid ~1e-15 mm, not exactly 0
    with pytest.raises(ValueError):
        an.magnification(obj, obj, (1.0, 1.0), (1.0, 1.0))
