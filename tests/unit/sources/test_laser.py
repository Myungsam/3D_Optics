import math

import pytest

from optray.contracts.source_imaging_types import GSM_POWER_CUT, MAX_REALTIME_MODES, LaserSource
from optray.sources.laser import gsm_modes


def _laser(m2=(1.2, 1.2), w0=(2.5, 2.5)):
    return LaserSource(wl_um=1.03, w0_mm=w0, waist_s_mm=-20.0, m2=m2)


def test_m2_one_is_single_mode_with_full_width():
    (mode,) = gsm_modes(_laser(m2=(1.0, 1.0)))
    assert (mode.m, mode.n, mode.weight) == (0, 0, 1.0)
    assert mode.w_b_mm == (2.5, 2.5)


def test_m2_1p2_gives_nine_modes_and_unit_weight_sum():
    modes = gsm_modes(_laser())
    assert len(modes) == 9 <= MAX_REALTIME_MODES
    assert sum(m.weight for m in modes) == pytest.approx(1.0, abs=1e-12)


def test_effective_m2_recovered_per_axis():
    for m2 in (1.05, 1.2, 1.5, 2.0, 2.8):
        modes = gsm_modes(_laser(m2=(m2, 1.0)))
        assert sum(m.weight * (2 * m.m + 1) for m in modes) == pytest.approx(m2, rel=1e-6)


def test_anisotropic_basis_width_and_grid():
    modes = gsm_modes(_laser(m2=(1.2, 1.0), w0=(2.5, 1.5)))
    assert {(m.m, m.n) for m in modes} == {(0, 0), (1, 0), (2, 0)}
    for m in modes:
        assert m.w_b_mm == pytest.approx((2.5 / math.sqrt(1.2), 1.5))


def test_power_cut_default_and_larger_cut_adds_modes():
    assert GSM_POWER_CUT == 0.999
    assert len(gsm_modes(_laser(), power_cut=0.99999)) > len(gsm_modes(_laser()))


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        gsm_modes(_laser(m2=(0.9, 1.0)))
    with pytest.raises(ValueError):
        gsm_modes(_laser(), power_cut=1.0)


# --- R6 M1/L1: mode-count cap and max_modes -------------------------------------------------------

from optray.sources import laser as laser_mod  # noqa: E402

_TOTAL_WEIGHT_ABS = 1e-12  # weights are normalised floats; sums agree to rounding
_HUGE_M2 = 1.0e9  # K ~ 1e10 per axis: an uncapped loop would never return
_HANG_BUDGET_S = 2.0  # the cap must reject before any per-mode work


def test_m2_1p5_gives_25_modes():
    modes = gsm_modes(_laser(m2=(1.5, 1.5)))
    assert len(modes) == 25  # beta = 0.2 -> K = 5 per axis (0.2^5 < 1e-3 <= 0.2^4)
    assert sum(m.weight for m in modes) == pytest.approx(1.0, abs=_TOTAL_WEIGHT_ABS)


def test_max_modes_keeps_highest_weights_and_renormalises():
    full = gsm_modes(_laser(m2=(1.5, 1.5)))
    modes = gsm_modes(_laser(m2=(1.5, 1.5)), max_modes=16)
    assert len(modes) == 16 <= MAX_REALTIME_MODES
    assert sum(m.weight for m in modes) == pytest.approx(1.0, abs=_TOTAL_WEIGHT_ABS)
    kept = {(m.m, m.n) for m in modes}
    dropped_max = max(m.weight for m in full if (m.m, m.n) not in kept)
    kept_min = min(m.weight for m in full if (m.m, m.n) in kept)
    assert kept_min >= dropped_max


def test_retained_power_fraction_is_reported():
    full = gsm_modes(_laser(m2=(1.5, 1.5)))
    modes, frac = laser_mod.gsm_modes_truncated(_laser(m2=(1.5, 1.5)), max_modes=16)
    kept = {(m.m, m.n) for m in modes}
    expected = sum(m.weight for m in full if (m.m, m.n) in kept)
    assert frac == pytest.approx(expected, abs=_TOTAL_WEIGHT_ABS)
    assert 0.0 < frac < 1.0
    _, frac_all = laser_mod.gsm_modes_truncated(_laser(m2=(1.5, 1.5)), max_modes=1000)
    assert frac_all == pytest.approx(1.0, abs=_TOTAL_WEIGHT_ABS)


def test_max_modes_larger_than_available_returns_all():
    assert len(gsm_modes(_laser(m2=(1.2, 1.2)), max_modes=100)) == 9


def test_huge_m2_raises_quickly_without_max_modes():
    import time

    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="max_modes"):
        gsm_modes(_laser(m2=(_HUGE_M2, _HUGE_M2)))
    assert time.perf_counter() - t0 < _HANG_BUDGET_S


def test_cap_boundary_is_the_module_constant():
    assert laser_mod.MAX_GSM_MODES >= MAX_REALTIME_MODES
    # M2 = 3 -> 10 x 10 modes, well inside the cap
    assert len(gsm_modes(_laser(m2=(3.0, 3.0)))) == 100 <= laser_mod.MAX_GSM_MODES


@pytest.mark.parametrize("max_modes", [0, -3])
def test_nonpositive_max_modes_raises(max_modes):
    with pytest.raises(ValueError):
        gsm_modes(_laser(), max_modes=max_modes)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"m2": (float("nan"), 1.0)},
        {"m2": (float("inf"), 1.0)},
        {"w0": (0.0, 1.0)},
        {"w0": (1.0, -1.0)},
        {"w0": (float("nan"), 1.0)},
        {"w0": (float("inf"), 1.0)},
    ],
)
def test_non_finite_or_nonpositive_laser_raises(kwargs):
    with pytest.raises(ValueError):
        gsm_modes(_laser(**kwargs))


def test_nan_power_cut_raises():
    with pytest.raises(ValueError):
        gsm_modes(_laser(), power_cut=float("nan"))
