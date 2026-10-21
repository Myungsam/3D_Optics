import numpy as np
import pytest

from optray.imaging.gratings import grating_mask


@pytest.mark.parametrize("k", [1, 3, 48, 49, 51, 52, 200])
def test_sin_amp_periodic_mean_and_harmonic(k):
    L = 2.0
    m = grating_mask(k / L, k, "sin_amp")
    nx = m.t.shape[1]
    assert m.periodic and m.t.shape == (nx, nx)
    assert nx * m.dx_mm == pytest.approx(L, rel=1e-12) and m.dy_mm == m.dx_mm
    spec = np.fft.fft(np.asarray(m.t).real[0]) / nx
    assert abs(spec[0]) == pytest.approx(0.5, abs=1e-12)
    assert abs(spec[k]) == pytest.approx(0.25, abs=1e-12)
    others = np.delete(np.abs(spec), [0, k, nx - k])
    assert others.max() < 1e-12


def test_rows_identical_and_range():
    m = grating_mask(10.0, 5, "sin_amp")
    assert np.all(m.t == m.t[0])
    assert m.t.min() >= 0 and m.t.max() <= 1 + 1e-15


def test_sin_int_intensity_is_sinusoidal():
    k = 7
    m = grating_mask(k / 3.0, k, "sin_int")
    inten = np.asarray(m.t).real[0] ** 2
    nx = inten.size
    spec = np.fft.fft(inten) / nx
    assert abs(spec[0]) == pytest.approx(0.5, abs=1e-12)
    assert abs(spec[k]) == pytest.approx(0.25, abs=1e-12)


def test_period_matches_frequency():
    m = grating_mask(25.0, 4, "sin_amp")
    assert m.t.shape[1] * m.dx_mm * 25.0 == pytest.approx(4.0, rel=1e-12)


@pytest.mark.parametrize(
    "args",
    [
        (0.0, 3, "sin_amp"),
        (-1.0, 3, "sin_amp"),
        (float("nan"), 3, "sin_amp"),
        (5.0, 0, "sin_amp"),
        (5.0, 2.5, "sin_amp"),
        (5.0, 3, "square"),
    ],
)
def test_invalid_inputs_raise(args):
    with pytest.raises(ValueError):
        grating_mask(*args)


def test_period_count_is_capped_so_the_mask_stays_bounded():
    from optray.imaging import gratings

    assert gratings.N_PERIODS_MAX * gratings.SAMPLES_PER_PERIOD_MIN <= 8192
    with pytest.raises(ValueError, match="n_periods"):
        grating_mask(5.0, gratings.N_PERIODS_MAX + 1, "sin_amp")
