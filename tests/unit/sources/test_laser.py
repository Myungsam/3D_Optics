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
