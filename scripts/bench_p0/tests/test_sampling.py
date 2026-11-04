"""Tests of scripts/bench_p0/proto/sampling.py (lane sheet p0-compose; plan §3.3 lines 237-262, §6.3, §6.4).

Run: ``uv run pytest scripts/bench_p0/tests/test_sampling.py -n 1``. The F tables of the plan are recomputed here from
the closed forms and dense integrals in this file, at small, mid and large values. Plan values were non-exclusive inline
measurements, so where they do not reproduce the test pins what this code measures and says so:

- F17 and F32, error against the dense transform. Plan: 30 nm ≤ 3e-5 (air), ≤ 1.6e-5 or 2.7e-5 (glass), 2 nm ≤ 2.1e-6 or
  5.5e-6, 50 nm ≤ 3e-5, 100 nm ≤ 6.4e-4. Measured: 30 nm 6.6e-5, 2 nm 2.3e-5, 50 nm 1.7e-4, 100 nm 9.0e-4. The floor is
  the cut at ±4.5 s_σ, which only a reference wider than the band sees. Against the tolerance of 4e-3 the conclusion
  stands.
- F32, V at the window edge. Plan: 30 nm ≤ 4.1e-8, 100 nm ≤ 2.9e-6. Measured with a band wider than ±4.5 s_σ: 8.7e-6 and
  1.7e-4.
- F17a: ``V`` at 6Δ_FWHM 8.5e-13 is the plan's truncation noise (here ≤ 1e-15 with a wide band); frame maximum 8.3e-6 is
  4.3e-6 here. The window-edge 9.6e-13 belongs to the older, wider window (full spread), which F32 replaced.
- F32, one-sided D_spread 100.3 and 501.4 µm: 100.6 and 503.2 here, +0.35 %. The plan's fw/λ² band explains 0.09 % of
  it; the rest is not traced and changes no rule.
- F24, L = 10 mm at 100 nm: K = 9 here, plan 10. F33: FWHM +24.3 % here, plan +24.8 %; its "200 nm 전단" is a spectral
  width. F7: 0.4622 here, plan 0.4631.
- Plan line 685, the S-TS rule comparison: (400, 4) M 17, 0.00144 and (1391, 0) M 32, 0.00184 are still from the
  replaced 13√u. The rule of today gives M 24, 0.00072 and M 44, 0.00096. Its table above that line reproduces entry by
  entry.

Checked here: Δλ 1 to 100 nm, D_max/Δ_FWHM 0 to 120, N-BK7 L 0 to 50 mm, u 0.25 to 300, S/w 0.1 to 50. Not checked: real
traced ``OPL_a`` (E2), shapes other than a Gaussian beyond recording that the rules fail (F33).
"""

from __future__ import annotations

import math

import common  # noqa: F401  (puts proto on sys.path)
import numpy as np
import pytest
from numpy.polynomial.hermite import hermgauss
from proto import metrics as mt
from proto import sampling as sp

from optray.contracts.source_imaging_types import Spectrum
from optray.sources.led import sample_spectrum

BAND_30 = sp.Band(0.53, 0.03)
_BK7_B = (1.03961212, 0.231792344, 1.01046945)
_BK7_C = (0.00600069867, 0.0200179144, 103.560653)


def n_bk7(lam_um):
    l2 = np.asarray(lam_um, dtype=np.float64) ** 2
    return np.sqrt(1.0 + sum(b * l2 / (l2 - c) for b, c in zip(_BK7_B, _BK7_C, strict=True)))


def glass_opl(length_um: float):
    return lambda sigma: (n_bk7(1.0 / np.asarray(sigma, dtype=np.float64)) - 1.0) * length_um


def glass_group(sigma, length_um: float):
    h = 1e-5

    def f(s):
        return s * (n_bk7(1.0 / s) - 1.0) * length_um

    return (f(sigma + h) - f(sigma - h)) / (2.0 * h)


def dense_gamma(band: sp.Band, d_um, opl=None, *, half: float = 8.0, group_um: float = 0.0):
    """The true response: a dense trapezoid over the spectrum well past the rule's ±4.5 s_σ, written apart from the
    rule."""
    d = np.atleast_1d(np.asarray(d_um, dtype=np.float64))
    lo = max(band.sigma0 - half * band.s_sigma, 0.4)
    hi = min(band.sigma0 + half * band.s_sigma, 3.2)
    count = int((hi - lo) * (float(np.abs(d).max()) + abs(group_um) + 2.0) * 10.0) + 8001
    sigma = np.linspace(lo, hi, count)
    lam = 1.0 / sigma
    weight = np.exp(-0.5 * ((lam - band.center_um) / (band.fwhm_um / sp.FWHM_PER_SIGMA)) ** 2) * lam * lam
    weight[0] *= 0.5
    weight[-1] *= 0.5
    weight /= weight.sum()
    if opl is not None:
        weight = weight * np.exp(-2j * np.pi * sigma * opl(sigma))
    out = np.empty(d.size, np.complex128)
    for start in range(0, d.size, 128):
        out[start : start + 128] = np.exp(-2j * np.pi * np.outer(d[start : start + 128], sigma)) @ weight
    return out


def rule_error(band: sp.Band, d_max_um: float, nodes: sp.SpectralNodes | None = None, samples: int = 2001) -> float:
    """Largest ||γ_rule| − |γ_true|| over ``0 ≤ D ≤ d_max_um``."""
    used = sp.spectrum_nodes(band, d_max_um=d_max_um) if nodes is None else nodes
    d = np.linspace(0.0, d_max_um, samples) if d_max_um > 0.0 else np.array([0.0])
    return float(np.max(np.abs(np.abs(sp.gamma_rule(used, d)) - np.abs(dense_gamma(band, d)))))


# ---- the band ------------------------------------------------------------------


def test_band_numbers_of_the_530_30_spectrum():
    band = BAND_30
    assert band.sigma0 == pytest.approx(1.0 / 0.53)
    assert band.delta_sigma == pytest.approx(1.0 / 0.515 - 1.0 / 0.545)
    assert 9.0 * band.s_sigma == pytest.approx(0.4085, abs=1e-3)
    assert band.delta_fwhm_um == pytest.approx(8.257, abs=1e-3)
    # The plan's 8.264 is the true FWHM of the wavelength Gaussian; the closed form from Δσ is 0.09 % below it.
    d = np.linspace(-24.0, 24.0, 9601)
    true_width = mt.fwhm(d, np.abs(sp.gamma_rule(sp.spectrum_nodes(band, n=4001), d)))
    assert true_width == pytest.approx(8.264, abs=1e-3)
    assert band.lam_min_um == pytest.approx(1.0 / (band.sigma0 + 4.5 * band.s_sigma))


def test_band_refuses_nonsense_and_a_laser_has_one_node_and_no_window():
    with pytest.raises(ValueError):
        sp.Band(0.53, -0.01)
    with pytest.raises(ValueError):
        sp.Band(0.0, 0.01)
    laser = sp.Band(0.6328)
    assert sp.n_sigma(laser, 100.0) == 1
    nodes = sp.spectrum_nodes(laser, d_max_um=100.0)
    assert nodes.n == 1
    assert nodes.sigma[0] == pytest.approx(1.0 / 0.6328)
    assert nodes.weight[0] == 1.0
    assert sp.window_half_width(laser) == math.inf
    assert sp.window_mask(np.array([1e9]), laser).all()
    assert laser.delta_fwhm_um == math.inf


def test_spectrum_nodes_are_a_normalized_uniform_trapezoid():
    nodes = sp.spectrum_nodes(BAND_30, d_max_um=24.0)
    assert nodes.n == 21
    assert not nodes.truncated
    steps = np.diff(nodes.sigma)
    assert np.max(np.abs(steps - steps[0])) <= 1e-13
    assert steps[0] <= 1.0 / (24.0 + 3.0 * BAND_30.delta_fwhm_um)
    assert nodes.sigma[0] == pytest.approx(BAND_30.sigma_lo)
    assert nodes.sigma[-1] == pytest.approx(BAND_30.sigma_hi)
    assert nodes.weight.sum() == pytest.approx(1.0)
    density = BAND_30.density(nodes.sigma)
    assert nodes.weight[0] / nodes.weight[1] == pytest.approx(0.5 * density[0] / density[1])
    with pytest.raises(ValueError, match="exactly one"):
        sp.spectrum_nodes(BAND_30)
    with pytest.raises(ValueError, match="exactly one"):
        sp.spectrum_nodes(BAND_30, n=5, d_max_um=3.0)
    with pytest.raises(ValueError, match="2 nodes"):
        sp.spectrum_nodes(BAND_30, n=1)


def test_a_band_past_the_glass_range_is_cut_and_renormalized():
    """Plan line 239: cut to the valid range, renormalize, warn. N uses the cut span."""
    wide = sp.Band(0.53, 0.1)
    cut = sp.spectrum_nodes(wide, d_max_um=10.0, lam_range_um=(0.5, 2.0))
    assert cut.truncated
    assert 1.0 / cut.sigma[-1] == pytest.approx(0.5)
    assert cut.sigma[0] == pytest.approx(wide.sigma_lo)
    assert cut.weight.sum() == pytest.approx(1.0)
    assert cut.n < sp.n_sigma(wide, 10.0)
    assert not sp.spectrum_nodes(wide, d_max_um=10.0, lam_range_um=(0.2, 3.0)).truncated
    with pytest.raises(ValueError, match="outside"):
        sp.spectrum_nodes(wide, d_max_um=10.0, lam_range_um=(5.0, 6.0))


# ---- F28, F16: the N rule and the rule it replaced ------------------------------


@pytest.mark.parametrize("d_max, count", [(0.0, 12), (3.0, 13), (6.0, 14), (12.0, 17), (24.0, 21), (90.0, 48)])
def test_f28_n_sigma_table(d_max, count):
    assert sp.n_sigma(BAND_30, d_max) == count
    assert sp.n_sigma(BAND_30, -d_max) == count


@pytest.mark.parametrize(
    "ratio, expected",
    [(0.24, 0.148), (0.36, 0.403), (0.48, 0.223), (0.6, 0.114), (0.73, 0.188), (1.0, 0.028), (1.5, 2.2e-4)],
)
def test_f16_old_rule_table_at_530_30(ratio, expected):
    """The rule ``δσ ≤ 1/(2D_max)`` fails on its own range: F16 reproduces."""
    d_max = ratio * BAND_30.delta_fwhm_um
    n = max(2, math.ceil(9.0 * BAND_30.s_sigma * 2.0 * d_max) + 1)
    assert rule_error(BAND_30, d_max, sp.spectrum_nodes(BAND_30, n=n)) == pytest.approx(expected, rel=0.03)


@pytest.mark.parametrize("fwhm_um", [0.002, 0.1])
def test_f16_old_rule_has_the_same_shape_at_other_widths(fwhm_um):
    band = sp.Band(0.53, fwhm_um)
    d_max = 0.36 * band.delta_fwhm_um
    n = math.ceil(9.0 * band.s_sigma * 2.0 * d_max) + 1
    assert rule_error(band, d_max, sp.spectrum_nodes(band, n=n)) == pytest.approx(0.40, abs=0.01)


@pytest.mark.parametrize(
    "fwhm_um, limit",
    # plan F17: 1, 10, 30, 50 nm ≤ 3e-5, 100 nm ≤ 6.4e-4; see the module docstring.
    [(0.001, 2.5e-5), (0.01, 3e-5), (0.03, 7e-5), (0.05, 1.7e-4), (0.1, 9.5e-4)],
)
def test_f17_new_rule_over_the_whole_range_in_air(fwhm_um, limit):
    band = sp.Band(0.53, fwhm_um)
    worst = 0.0
    counts = []
    for ratio in (0.0, 0.1, 0.24, 0.36, 0.5, 0.73, 1.0, 1.5, 2.0, 3.0, 6.0, 10.0, 30.0, 60.0, 120.0):
        d_max = ratio * band.delta_fwhm_um
        worst = max(worst, rule_error(band, d_max))
        counts.append(sp.n_sigma(band, d_max))
    assert worst <= limit
    assert worst <= 0.25 * 0.004  # a quarter of the tightest tolerance, 0.02·0.2
    assert (counts[0], counts[-1]) == (12, 416)


def _glass_frames(band: sp.Band, length_um: float, half_frame: float = 24.0, frames: int = 11) -> dict:
    """Scan the coherence window with frames of ±``half_frame``; for each take N from three definitions of D_max."""
    samples = np.linspace(band.sigma_lo, band.sigma_hi, 801)
    group = glass_group(samples, length_um)
    info = sp.frame_d_max(band, group, 0.0, 0.0, sigma=samples)
    window = info.window_um
    opl = glass_opl(length_um)
    result = {"spread": info.d_spread_um, "window": window, "per_frame": 0.0, "centre_cap": 0.0, "n_max": 0}
    for centre in np.linspace(-window, window, frames):
        relative = np.linspace(centre - half_frame, centre + half_frame, 41)
        relative = relative[np.abs(relative) <= window]
        if relative.size == 0:
            continue
        delta = relative - info.d_g_um  # Δ_ab(P), so that the group OPD at σ0 is ``relative``
        truth = np.abs(dense_gamma(band, delta, opl, group_um=2.0 * info.d_spread_um + info.d_g_um))
        frame = sp.frame_d_max(band, group, float(delta.min()), float(delta.max()), sigma=samples)
        nodes = sp.spectrum_nodes(band, d_max_um=frame.d_max_um)
        value = np.abs(sp.gamma_rule(nodes, delta, opl_um=opl(nodes.sigma)))
        result["per_frame"] = max(result["per_frame"], float(np.max(np.abs(value - truth))))
        result["n_max"] = max(result["n_max"], nodes.n)
        low_cap = min(frame.raw_um, info.d_spread_um + sp.WINDOW_FWHM * band.delta_fwhm_um)
        planted = sp.spectrum_nodes(band, d_max_um=low_cap)
        wrong = np.abs(sp.gamma_rule(planted, delta, opl_um=opl(planted.sigma)))
        result["centre_cap"] = max(result["centre_cap"], float(np.max(np.abs(wrong - truth))))
    return result


@pytest.mark.parametrize(
    "fwhm_um, length_mm, limit",
    [
        (0.03, 0.0, 7e-5),
        (0.03, 0.1, 7e-5),
        (0.03, 2.0, 5e-5),
        (0.03, 10.0, 3e-5),
        (0.03, 50.0, 3e-5),
        (0.002, 2.0, 3e-5),
        (0.002, 50.0, 3e-5),
        (0.1, 0.1, 9e-4),
        (0.1, 10.0, 3e-4),
    ],
)
def test_f17_f32_per_frame_d_max_holds_with_glass(fwhm_um, length_mm, limit):
    """N-BK7 from nothing to 50 mm, D_max per scan frame and capped by the window: the error stays far under 4e-3."""
    result = _glass_frames(sp.Band(0.53, fwhm_um), length_mm * 1e3)
    assert result["per_frame"] <= limit


@pytest.mark.parametrize(
    "fwhm_um, length_mm, at_least",
    [(0.03, 5.0, 0.03), (0.03, 10.0, 0.12), (0.03, 50.0, 0.1), (0.1, 2.0, 0.15), (0.1, 10.0, 0.1)],
)
def test_f32_cap_at_one_spread_breaks_the_rule(fwhm_um, length_mm, at_least):
    """The planted defect of F17 and F32: ``D_max`` capped at ``spread + 6Δ`` instead of ``2·spread + 6Δ``."""
    result = _glass_frames(sp.Band(0.53, fwhm_um), length_mm * 1e3, frames=21)
    assert result["centre_cap"] >= at_least
    assert result["per_frame"] <= 1e-3


@pytest.mark.parametrize("length_mm, one_side", [(2.0, 20.1), (10.0, 100.6), (50.0, 503.2)])
def test_f32_one_sided_spread(length_mm, one_side):
    samples = np.linspace(BAND_30.sigma_lo, BAND_30.sigma_hi, 801)
    info = sp.frame_d_max(BAND_30, glass_group(samples, length_mm * 1e3), 0.0, 0.0, sigma=samples)
    assert info.d_spread_um == pytest.approx(one_side, abs=0.1)
    assert info.window_um == pytest.approx(one_side + 6.0 * BAND_30.delta_fwhm_um, abs=0.1)


@pytest.mark.parametrize(
    "fwhm_um, length_mm, limit",
    # plan F32: 30 nm ≤ 4.1e-8, 100 nm ≤ 2.9e-6, on a reference no wider than the band; see the module docstring.
    [
        (0.03, 0.0, 1e-11),
        (0.03, 2.0, 1e-10),
        (0.03, 10.0, 1e-7),
        (0.03, 50.0, 1e-5),
        (0.1, 2.0, 2e-4),
        (0.1, 10.0, 2e-4),
    ],
)
def test_f32_true_v_at_the_window_edge_is_what_the_window_may_drop(fwhm_um, length_mm, limit):
    """The window sets the term to 0 past its edge; the true V there is far under the 4e-3 tolerance."""
    band = sp.Band(0.53, fwhm_um)
    length = length_mm * 1e3
    samples = np.linspace(band.sigma_lo, band.sigma_hi, 801)
    info = sp.frame_d_max(band, glass_group(samples, length), 0.0, 0.0, sigma=samples)
    edges = np.array([info.window_um, -info.window_um]) - info.d_g_um
    value = np.abs(dense_gamma(band, edges, glass_opl(length), group_um=2.0 * info.d_spread_um + info.d_g_um))
    assert float(value.max()) <= limit


def test_frame_d_max_cap_and_a_group_free_arm():
    band = BAND_30
    plain = sp.frame_d_max(band, 0.0, -24.0, 24.0)
    assert plain.d_max_um == pytest.approx(24.0)
    assert plain.d_spread_um == 0.0
    shifted = sp.frame_d_max(band, 66.0, -24.0, 24.0)
    assert shifted.raw_um == pytest.approx(90.0)
    assert shifted.d_g_um == pytest.approx(66.0)
    assert shifted.d_max_um == pytest.approx(6.0 * band.delta_fwhm_um)  # the window limits a frame past it (F32)
    assert sp.window_half_width(band, 10.0) == pytest.approx(10.0 + 6.0 * band.delta_fwhm_um)
    edge = 6.0 * band.delta_fwhm_um
    mask = sp.window_mask(np.array([0.0, edge - 1e-6, edge + 1e-6, -edge - 1e-6]), band)
    assert mask.tolist() == [True, True, False, False]


# ---- F17a: far frames, the window, the alias of a fixed N -----------------------


@pytest.mark.parametrize("multiple, value, rel", [(2.0, 3.07e-5, 0.02), (3.0, 3.13e-10, 0.02)])
def test_f17a_true_gamma(multiple, value, rel):
    assert float(np.abs(dense_gamma(BAND_30, multiple * BAND_30.delta_fwhm_um, half=12.0))[0]) == pytest.approx(
        value, rel=rel
    )


def test_f17a_gamma_at_six_widths_is_the_numerical_floor():
    assert float(np.abs(dense_gamma(BAND_30, 6.0 * BAND_30.delta_fwhm_um, half=20.0))[0]) <= 1e-15


def test_f17a_window_straddling_frame_with_the_rule():
    """Frame 42 to 90 µm: N = 48 and the window keep V tiny. The rule, not luck: without the window it still holds."""
    frame = np.linspace(42.0, 90.0, 4801)
    window = 6.0 * BAND_30.delta_fwhm_um
    nodes = sp.spectrum_nodes(BAND_30, d_max_um=90.0)
    assert nodes.n == 48
    assert float(np.abs(sp.gamma_rule(nodes, frame, window_um=window)).max()) <= 1e-5
    assert float(np.abs(sp.gamma_rule(nodes, frame)).max()) <= 2e-5


@pytest.mark.parametrize("n, at_um, window_on", [(21, 49.0, True), (35, 83.3, False)])
def test_f17a_negative_control_a_fixed_n_gives_false_coherence(n, at_um, window_on):
    """The plan's controls: V ≈ 1 where the truth is 0. N = 35's alias lies outside the window, so only with it off."""
    nodes = sp.spectrum_nodes(BAND_30, n=n)
    window = 6.0 * BAND_30.delta_fwhm_um if window_on else None
    period = (n - 1) / (9.0 * BAND_30.s_sigma)
    assert period == pytest.approx(at_um, abs=0.1)
    assert float(np.abs(sp.gamma_rule(nodes, [at_um], window_um=window))[0]) >= 0.99
    assert float(np.abs(dense_gamma(BAND_30, at_um, half=12.0))[0]) <= 1e-14


def test_window_stops_the_alias_of_n_35_but_not_of_n_21():
    """Why the frame test needs N = 21 for §6.3 and why window alone is no proof of sampling."""
    frame = np.linspace(42.0, 90.0, 4801)
    window = 6.0 * BAND_30.delta_fwhm_um
    assert float(np.abs(sp.gamma_rule(sp.spectrum_nodes(BAND_30, n=35), frame, window_um=window)).max()) <= 1e-5
    assert float(np.abs(sp.gamma_rule(sp.spectrum_nodes(BAND_30, n=21), frame, window_um=window)).max()) >= 0.9


@pytest.mark.parametrize("multiple", [5.0, 10.0, 50.0, 100.0])
def test_far_frames_test_the_window(multiple):
    """§6.3: far frames only exercise the window; with the window off the fixed N shows a false peak in some of them."""
    centre = multiple * BAND_30.delta_fwhm_um
    frame = np.linspace(centre - 24.0, centre + 24.0, 2401)
    window = 6.0 * BAND_30.delta_fwhm_um
    with_window = sp.gamma_rule(sp.spectrum_nodes(BAND_30, n=32), frame, window_um=window)
    assert float(np.abs(with_window).max()) <= 0.02
    n_rule = sp.n_sigma(BAND_30, centre + 24.0)
    no_window = sp.gamma_rule(sp.spectrum_nodes(BAND_30, n=n_rule), frame)
    assert float(np.abs(no_window).max()) <= 0.02


def test_section_6_3_numbers_of_the_frames():
    """α = 0.25 mrad: half value at 8.26 mm, |γ| 0.694 at the ±6 mm edge. ±6 mm at α gives D_max = 24 µm at 2 mrad."""
    half_opd = 0.5 * 8.264
    assert half_opd / (2.0 * 0.25e-3) * 1e-3 == pytest.approx(8.26, abs=0.01)
    edge = float(np.abs(dense_gamma(BAND_30, 2.0 * 0.25e-3 * 6.0 * 1e3))[0])
    assert edge == pytest.approx(0.694, abs=0.002)
    assert float(np.abs(dense_gamma(BAND_30, half_opd))[0]) == pytest.approx(0.5, abs=5e-4)
    for alpha_mrad, d_max in ((0.25, 3.0), (0.5, 6.0), (1.0, 12.0), (2.0, 24.0)):
        assert 2.0 * alpha_mrad * 1e-3 * 6.0 * 1e3 == pytest.approx(d_max)


# ---- F15, F7: forbidden quadratures, kept as a record (plan line 654) ------------


def test_f7_quantile_samples_of_the_v1_1_spectrum_miss_the_half_value():
    """``sources/led.sample_spectrum``: n = 9 gives |γ| 0.4622 at the FWHM point (plan 0.4631), true 0.5000 (plan
    0.5002). The bench does not use it."""
    lam, weight = sample_spectrum(Spectrum(0.53, 0.03, 9))
    half_opd = 0.5 * 8.264
    assert abs(np.sum(weight * np.exp(-2j * np.pi * half_opd / lam))) == pytest.approx(0.4622, abs=2e-4)
    assert float(np.abs(dense_gamma(BAND_30, half_opd))[0]) == pytest.approx(0.5000, abs=5e-4)


@pytest.mark.parametrize(
    "n, peak, at_um",
    [(9, 0.931, 42.9), (15, 0.967, 27.4), (21, 0.956, 32.3), (51, 0.908, 50.2)],
)
def test_f15_gauss_hermite_shows_false_coherence(n, peak, at_um):
    """Gauss-Hermite in wavelength, beyond 3Δ_FWHM where the truth is 0."""
    nodes, weights = hermgauss(n)
    weights = weights / weights.sum()
    sigma = 1.0 / (0.53 + math.sqrt(2.0) * (0.03 / sp.FWHM_PER_SIGMA) * nodes)
    d = np.linspace(3.0 * BAND_30.delta_fwhm_um, 200.0, 40001)
    response = np.abs(np.exp(-2j * np.pi * np.outer(d, sigma)) @ weights)
    assert float(response.max()) == pytest.approx(peak, abs=0.001)
    assert float(d[int(np.argmax(response))]) == pytest.approx(at_um, abs=0.1)


@pytest.mark.parametrize("length_mm, n, false_peak, true_peak", [(2.0, 15, 0.841, 0.8035), (10.0, 51, 0.440, 0.408)])
def test_f15_gauss_hermite_false_peak_with_glass(length_mm, n, false_peak, true_peak):
    """Gauss-Hermite in σ against a dense transform, within ±200 µm of the glass's group delay. Plan values within
    0.005."""
    length = length_mm * 1e3
    nodes, weights = hermgauss(n)
    weights = weights / weights.sum()
    sigma = BAND_30.sigma0 + math.sqrt(2.0) * BAND_30.s_sigma * nodes
    group = float(glass_group(np.array([BAND_30.sigma0]), length)[0])
    d = np.linspace(-200.0, 200.0, 20001) - group
    spectrum = weights * np.exp(-2j * np.pi * sigma * glass_opl(length)(sigma))
    response = np.abs(np.exp(-2j * np.pi * np.outer(d, sigma)) @ spectrum)
    assert float(response.max()) == pytest.approx(false_peak, abs=0.005)
    truth = np.abs(dense_gamma(BAND_30, d[::20], glass_opl(length), group_um=group + 200.0))
    assert float(truth.max()) == pytest.approx(true_peak, abs=0.002)
    assert float(response.max()) >= float(truth.max()) + 0.02


# ---- emitter rule --------------------------------------------------------------


def dirichlet(u, m: int):
    """|(1/M) Σ exp(i2πu t_j)| of the midpoint rule on t ∈ [−½, ½], closed form."""
    u = np.asarray(u, dtype=np.float64)
    denominator = m * np.sin(np.pi * u / m)
    safe = np.where(np.abs(denominator) > 1e-14, denominator, 1.0)
    return np.abs(np.where(np.abs(denominator) > 1e-14, np.sin(np.pi * u) / safe, 1.0))


def usage(u, m: int):
    """Error over the §6.4 tolerance."""
    reference = np.abs(np.sinc(u))
    return np.abs(dirichlet(u, m) - reference) / (0.02 * np.maximum(reference, 0.2))


def worst_usage(u_max: float, m: int, per_unit: int = 400) -> float:
    return float(usage(np.linspace(0.0, u_max, int(u_max * per_unit) + 2), m).max())


@pytest.mark.parametrize("u, value", [(2.5, 0.1273), (5.5, 0.0579), (10.5, 0.0303), (30.5, 0.0104), (41.5, 0.0077)])
def test_section_6_4_half_integer_sinc_values_and_the_rule_there(u, value):
    assert abs(np.sinc(u)) == pytest.approx(value, abs=5e-5)
    m = sp.m_rule(u).m
    assert abs(float(dirichlet(u, m)) - abs(np.sinc(u))) <= 0.02 * max(abs(np.sinc(u)), 0.2)


def test_midpoint_rule_is_the_closed_form():
    for m in (3, 15, 116):
        t = sp.emitter_points(1.0, m)
        assert t.size == m
        assert t.mean() == pytest.approx(0.0, abs=1e-15)
        assert t[0] == pytest.approx(-0.5 + 0.5 / m)
        for u in (0.3, 2.5, 41.5):
            assert float(dirichlet(u, m)) == pytest.approx(abs(np.exp(2j * np.pi * u * t).mean()), abs=1e-12)


@pytest.mark.parametrize(
    "u, m",
    [(1.0, 18), (1.5, 23), (2.5, 29), (5.0, 41), (10.0, 57), (30.0, 99), (41.5, 116), (80.0, 161)],
)
def test_f29_m_table(u, m):
    assert sp.m_rule(u).m == m
    assert sp.m_rule(u).m_coherence == m


def test_f29_tolerance_usage_over_25_values():
    """Plan: maximum 0.55 at u = 80, M = 161. Its "일반 범위 0.30~0.48" here runs to 0.50 at u = 60 and lower below u =
    1.5."""
    values = (
        0.25,
        0.5,
        1,
        1.5,
        2,
        2.5,
        3,
        4,
        5,
        5.5,
        7,
        10,
        10.5,
        15,
        20,
        30,
        30.5,
        41.5,
        50,
        60,
        80,
        100,
        150,
        200,
        300,
    )
    assert len(values) == 25
    table = {u: worst_usage(u, sp.m_rule(u).m_required) for u in values}
    assert max(table.values()) == pytest.approx(0.552, abs=0.002)
    assert max(table, key=table.get) == 80
    assert all(0.29 <= table[u] <= 0.50 for u in values if 1.5 <= u <= 60)
    assert table[0.25] <= 0.03
    assert table[1] <= 0.2


def test_f29_old_coefficient_fails_where_the_plan_says():
    """The plan's control: ``⌈13√u⌉`` at u = 41.5, M = 84 has error 0.00424 > 0.004, failing on 36.47 to 43.5 only."""

    def old_rule(u):
        if u <= 0.2:
            return 15
        return max(15, math.ceil(13.0 * math.sqrt(u)), math.ceil(2.0 * u) + 1)

    assert old_rule(41.5) == 84
    assert float(np.abs(dirichlet(41.5, 84) - abs(np.sinc(41.5)))) == pytest.approx(0.00424, abs=2e-5)
    scan = np.arange(0.005, 150.0001, 0.005)
    old = np.array([float(usage(u, old_rule(u))) for u in scan])
    bad = scan[old > 1.0]
    assert float(bad.min()) == pytest.approx(36.47, abs=0.01)
    assert float(bad.max()) == pytest.approx(43.5, abs=0.01)
    new = np.array([float(usage(u, sp.m_rule(u).m_required)) for u in scan])
    assert float(new.max()) <= 0.56


@pytest.mark.parametrize(
    "u_max, needed",
    [(2.5, 19), (5.0, 25), (7.0, 31), (10.0, 37), (30.0, 70), (50.0, 96), (60.0, 109), (100.0, 155)],
)
def test_f17b_least_m_that_holds_on_the_whole_interval(u_max, needed):
    """F17b's table of the smallest passing M; the rule's M (18√u) stays above it."""
    grid = np.linspace(0.0, u_max, int(u_max * 400) + 2)
    assert float(usage(grid, needed).max()) <= 1.0
    assert float(usage(grid, needed - 1).max()) > 1.0
    assert sp.m_rule(u_max).m_required >= needed


@pytest.mark.parametrize("ux, uy", [(1.5, 1.5), (2.5, 2.5), (5.5, 1.5), (0.2, 1.5), (0.05, 2.5)])
def test_f17b_product_of_two_axes_passes(ux, uy):
    mx, my = sp.m_rule(ux, 0.0).m, sp.m_rule(uy, 0.0).m
    reference = abs(np.sinc(ux) * np.sinc(uy))
    value = float(dirichlet(ux, mx) * dirichlet(uy, my))
    assert abs(value - reference) <= 0.02 * max(reference, 0.2)


@pytest.mark.parametrize("u, m, err", [(0.05, 3, 4.6e-4), (0.2, 5, 2.5e-3)])
def test_f17b_low_axis_errors(u, m, err):
    assert sp.m_rule(u).m == m
    assert float(np.abs(dirichlet(u, m) - abs(np.sinc(u)))) == pytest.approx(err, rel=0.03)


def test_f17b_random_jitter_leaves_a_contrast_where_the_truth_is_zero():
    """Why jitter was rejected: M = 15 at u = 15, M = 31 at u = 31 average about √(π/(4M)), plan's draws 0.248 and
    0.155."""
    rng = np.random.default_rng(7)
    for m, u in ((15, 15.0), (31, 31.0)):
        t = (np.arange(m) + rng.random((4000, m))) / m - 0.5
        mean_v = float(np.abs(np.exp(2j * np.pi * u * t).mean(axis=1)).mean())
        assert mean_v == pytest.approx(math.sqrt(math.pi / (4.0 * m)), rel=0.05)
        assert float(dirichlet(u, m)) == pytest.approx(1.0, abs=1e-9)  # the midpoint rule's own false value at u = M


def test_f30_even_opd_needs_the_edge_slope():
    """a = 2 mm, f = 50 mm, OPD 1.2 mm: the two edges have the same OPD, so an edge difference would say u = 0 and M =
    3."""
    a, f, opd, lam = 2.0, 50.0, 1200.0, 0.53
    k = 2.0 * math.pi / lam
    dense = sp.emitter_points(a, 400001)
    true_v = abs(np.exp(1j * k * opd * np.cos(dense / f)).mean())
    assert true_v == pytest.approx(0.6854, abs=5e-5)
    for m, value in ((3, 0.8304), (5, 0.7275), (15, 0.6894), (18, 0.6881), (25, 0.6868)):
        xe = sp.emitter_points(a, m)
        assert abs(np.exp(1j * k * opd * np.cos(xe / f)).mean()) == pytest.approx(value, abs=5e-5)
    u = sp.u_shear_opd(a, f, 0.0, opd, lam)
    assert u == pytest.approx(1.81, abs=0.005)
    assert sp.u_from_slope(a, opd * math.sin(0.5 * a / f) / f, lam) == pytest.approx(u)
    rule = sp.m_rule(u)
    assert rule.m == 25
    tolerance = 0.02 * max(true_v, 0.2)
    assert tolerance == pytest.approx(0.0137, abs=5e-5)
    assert abs(0.6868 - true_v) <= tolerance
    assert abs(0.8304 - true_v) > tolerance


def _shift_rel_l2(s_over_w: float, m: int, w: float = 1.0, margin_w: float = 4.0, dense: int = 4001) -> float:
    """F31's model: ``I = mean exp(−2(x − S·x_e)²/w²)``, S the full shift between the edge emitters, x_e ∈ [−½, ½]."""
    s = s_over_w * w
    half = 0.5 * s + margin_w * w
    x = np.linspace(-half, half, 8001)

    def intensity(points: np.ndarray) -> np.ndarray:
        total = np.zeros_like(x)
        for chunk in np.array_split(points, max(1, points.size // 100)):
            total += np.exp(-2.0 * (x[None, :] - s * chunk[:, None]) ** 2 / (w * w)).sum(axis=0)
        return total / points.size

    return mt.rel_l2(intensity(sp.emitter_points(1.0, m)), intensity(sp.emitter_points(1.0, dense)))


@pytest.mark.parametrize(
    "m, s_over_w, value, rel",
    [
        (3, 0.2, 6.4e-4, 0.05),
        (3, 0.5, 3.8e-3, 0.05),
        (3, 1.0, 0.012, 0.05),
        (3, 5.0, 0.27, 0.05),
        (3, 10.0, 0.94, 0.05),
        (3, 20.0, 1.68, 0.05),
        (5, 0.5, 1.4e-3, 0.1),
        (5, 1.0, 4.4e-3, 0.1),
        (5, 2.0, 9.5e-3, 0.1),
        (15, 5.0, 3.7e-3, 0.12),  # 3.4e-3 here, which is plan line 260's number
        (15, 10.0, 0.010, 0.05),
        (15, 20.0, 0.097, 0.05),
        (2, 0.6, 0.012, 0.05),  # plan line 260, no floor
        (6, 2.0, 6.3e-3, 0.05),
    ],
)
def test_f31_beam_shift_table(m, s_over_w, value, rel):
    assert _shift_rel_l2(s_over_w, m) == pytest.approx(value, rel=rel)


def test_f31_rule_keeps_intensity_under_the_limit_from_small_to_large_shift():
    """S/w = 0.1 to 50 with the rule's M: ≤ 3.4e-3 (plan line 260; F31 says 3.7e-3 on its own x range). Limit 5e-3."""
    worst = 0.0
    for s_over_w in (0.1, 0.2, 0.3, 0.5, 0.6, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0):
        worst = max(worst, _shift_rel_l2(s_over_w, sp.m_rule(0.0, s_over_w).m_required))
    assert worst == pytest.approx(3.4e-3, abs=2e-4)
    assert _shift_rel_l2(2.0, 5) > 5e-3  # below the floor of 15 it does not hold


def test_f31_half_width_reading_of_s_would_break_the_limit():
    """The plan's reason for the full-width S: read as half width, S/w = 5 is really 10, and M = 15 misses 5e-3."""
    assert _shift_rel_l2(10.0, 15) > 5e-3
    assert _shift_rel_l2(5.0, 15) < 5e-3


@pytest.mark.parametrize(
    "u, s_over_w, local, expected",
    [
        (0.0, 0.0, 0.0, 3),
        (0.05, 0.2, 0.0, 3),
        (0.0500001, 0.2, 0.0, 5),
        (0.05, 0.2000001, 0.0, 5),
        (0.2, 0.5, 0.0, 5),
        (0.2000001, 0.5, 0.0, 15),
        (0.2, 0.5000001, 0.0, 15),
        (0.25, 0.0, 0.0, 15),
        (0.69, 0.0, 0.0, 15),
        (1.0, 0.0, 0.0, 18),
        (0.0, 5.0, 0.0, 15),
        (0.0, 6.0, 0.0, 18),
        (0.0, 50.0, 0.0, 150),
        (0.0, 0.0, 40.0, 40),
        (0.0, 0.0, 2.0, 3),
        (100.0 / 201.0, 0.0, 0.0, 15),
    ],
)
def test_m_rule_branches_small_mid_large(u, s_over_w, local, expected):
    assert sp.m_rule(u, s_over_w, local).m == expected


def test_m_rule_takes_the_largest_condition_and_refuses_negative_input():
    rule = sp.m_rule(2.5, 10.0, 4.0)
    assert (rule.m_quad, rule.m_coherence, rule.m_shift, rule.m_local) == (15, 29, 30, 4)
    assert rule.m == 30
    assert rule.m_intensity == 30
    with pytest.raises(ValueError):
        sp.m_rule(-1.0)
    # Above u ≈ 80 the term 2u + 1 takes over from 18√u, which the plan's M list stops short of.
    assert sp.m_rule(100.0).m_coherence == 201
    assert sp.m_rule(100.0, m_cap=1000).m == 201


def test_cap_on_coherence_zeroes_the_interference_term_and_says_so():
    """Plan line 262. At u just above 80 the |sinc| envelope is under the 0.004 floor, so 0 is within tolerance."""
    at_cap = sp.m_rule(80.0)
    assert (at_cap.m, at_cap.zero_mutual, at_cap.warnings) == (161, False, ())
    over = sp.m_rule(80.01, 2.0)
    assert over.zero_mutual
    assert not over.intensity_untrusted
    assert over.warnings == ("coherence_undersampled",)
    assert over.m == 15  # what the intensity still needs
    assert 1.0 / (math.pi * 80.0) <= 0.004
    scan = np.arange(80.0, 400.0, 0.01)
    assert float(np.abs(np.sinc(scan)).max()) <= 0.004


def test_cap_on_the_beam_shift_keeps_the_points_and_marks_intensity_untrusted():
    over = sp.m_rule(0.0, 60.0)
    assert over.m_shift == 180
    assert over.m == 161
    assert over.intensity_untrusted
    assert not over.zero_mutual
    assert over.warnings == ("emitter_undersampled",)
    imaging = sp.m_rule(0.0, 0.0, 200.0)
    assert imaging.intensity_untrusted
    assert imaging.m == 161
    both = sp.m_rule(100.0, 60.0)
    assert both.warnings == ("coherence_undersampled", "emitter_undersampled")


def test_emitter_grid_product_cap():
    small = sp.emitter_grid(sp.m_rule(2.5), sp.m_rule(0.25))
    assert (small.mx, small.my, small.zero_mutual, small.intensity_untrusted) == (29, 15, False, False)
    exactly = sp.emitter_grid(sp.m_rule(12.6), sp.m_rule(12.6))
    assert exactly.mx * exactly.my <= sp.EMITTER_CAP
    assert not exactly.zero_mutual
    over = sp.emitter_grid(sp.m_rule(15.0), sp.m_rule(15.0))
    assert over.zero_mutual
    assert (over.mx, over.my) == (15, 15)
    assert over.warnings == ("coherence_undersampled",)
    # the intensity alone over the product cap: the larger axis shrinks and the badge says so
    shift = sp.emitter_grid(sp.m_rule(0.0, 40.0), sp.m_rule(0.0, 40.0))
    assert shift.intensity_untrusted
    assert shift.mx * shift.my <= sp.EMITTER_CAP


def test_zeroing_the_interference_term_at_the_caps_is_within_the_tolerance():
    """Every (u_x, u_y) that the caps turn to 0 has a true |sinc·sinc| within the tolerance's floor, 0.004."""
    values = np.unique(
        np.concatenate([np.arange(0.05, 3.0, 0.05), np.arange(3.0, 40.0, 0.5), np.arange(40.0, 320.0, 5.0)])
    )
    checked = 0
    for ux in values:
        for uy in values:
            grid = sp.emitter_grid(sp.m_rule(float(ux)), sp.m_rule(float(uy)))
            if grid.zero_mutual:
                checked += 1
                assert abs(np.sinc(ux) * np.sinc(uy)) <= 0.004
    assert checked > 1000


def _s_ts_dense(opd_um: float, shear_um: float) -> float:
    """§6.4b's reference: ``|∫S_λ (1/a)∫exp(i2π(Δ cos α + d sin α)/λ) dx_e dλ|``, a = 0.2 mm, f = 100 mm, 530/30 nm."""
    a_um, f_um = 200.0, 1e5
    count = int(max(4001, 40.0 * a_um * shear_um / (0.53 * f_um) + 4001))
    alpha = sp.emitter_points(a_um, count) / f_um
    group = opd_um * np.cos(alpha) + shear_um * np.sin(alpha)
    s = BAND_30.s_sigma
    sigma = np.linspace(
        BAND_30.sigma0 - 8.0 * s,
        BAND_30.sigma0 + 8.0 * s,
        max(4001, int(16.0 * s * float(np.abs(group).max()) * 12.0) + 1),
    )
    weight = BAND_30.density(sigma)
    weight[0] *= 0.5
    weight[-1] *= 0.5
    weight /= weight.sum()
    total = 0j
    for start in range(0, count, 512):
        total += complex((np.exp(2j * np.pi * np.outer(group[start : start + 512], sigma)) @ weight).sum())
    return abs(total / count)


def _s_ts_rule(opd_um: float, shear_um: float) -> tuple[float, int, int]:
    """The same V with the rule's M and N: windows per emitter, N from the frame's largest |D|."""
    a_mm, f_mm = 0.2, 100.0
    rule = sp.m_rule(sp.u_shear_opd(a_mm, f_mm, shear_um, opd_um, BAND_30.lam_min_um), 0.2)
    alpha = sp.emitter_points(a_mm, rule.m) / f_mm
    group = opd_um * np.cos(alpha) + shear_um * np.sin(alpha)
    nodes = sp.spectrum_nodes(BAND_30, d_max_um=float(np.abs(group).max()))
    window = sp.window_half_width(BAND_30)
    return abs(complex(sp.gamma_rule(nodes, group, window_um=window).mean())), rule.m, nodes.n


@pytest.mark.parametrize(
    "shear_um, row",
    [
        (0.0, (1.0000, 0.8496, 0.5222, 0.0769, 0.0001)),
        (66.0, (0.9009, 0.7655, 0.4707, 0.0694, 0.0001)),
        (133.0, (0.6338, 0.5388, 0.3319, 0.0493, 0.0000)),
        (265.0, (0.0000, 0.0116, 0.0143, 0.0042, 0.0000)),
        (400.0, (0.2094, 0.1784, 0.1105, 0.0168, 0.0000)),
        (663.0, (0.1250, 0.1069, 0.0669, 0.0105, 0.0000)),
        (1391.0, (0.0395, 0.0350, 0.0241, 0.0051, 0.0000)),
    ],
)
def test_s_ts_table_reproduces(shear_um, row):
    """Plan lines 675-683, dense integrals. The rule's M and N agree within §6.4's tolerance at every entry."""
    for opd_um, value in zip((0.0, 2.0, 4.0, 8.0, 16.0), row, strict=True):
        dense = _s_ts_dense(opd_um, shear_um)
        assert dense == pytest.approx(value, abs=6e-5)
        assert abs(_s_ts_rule(opd_um, shear_um)[0] - dense) <= 0.02 * max(dense, 0.2)


@pytest.mark.parametrize(
    "shear_um, opd_um, m, count, error",
    [
        (0.0, 4.0, 3, 13, 1e-5),
        (133.0, 4.0, 15, 13, 0.00061),
        (400.0, 4.0, 24, 13, 0.00072),
        (1391.0, 0.0, 44, 12, 0.00096),
    ],
)
def test_s_ts_rule_values_of_today(shear_um, opd_um, m, count, error):
    """Line 685's cases under today's rule; only (133, 4) is unchanged from the plan's text (see the module
    docstring)."""
    value, m_rule, n_rule = _s_ts_rule(opd_um, shear_um)
    assert (m_rule, n_rule) == (m, count)
    assert abs(value - _s_ts_dense(opd_um, shear_um)) == pytest.approx(error, abs=1e-5)


# ---- F41: pixel V and area V on the Gaussian model ------------------------------


def emitter_model(*, a_mm, f_mm, w_mm, l_mm=300.0, opd_um=0.0, d_um=0.0, lam=0.53, m=None, shift=True, nx=2001):
    """Emitter sum ``g_e(x)`` with the real beam centre ``c_e = x_e(1 − L/f)`` and phases ``φ_e``; dense when ``m`` is
    None."""
    s = a_mm * abs(1.0 - l_mm / f_mm)
    half = 0.5 * s + 4.0 * w_mm
    x = np.linspace(-half, half, nx)
    x_e = sp.emitter_points(a_mm, 8001 if m is None else m)
    alpha = x_e / f_mm
    k = 2.0 * math.pi / lam
    phi = k * (opd_um * np.cos(alpha) + d_um * np.sin(alpha))
    centre = x_e * (1.0 - l_mm / f_mm) if shift else np.zeros_like(x_e)
    numerator = np.zeros(nx, np.complex128)
    denominator = np.zeros(nx)
    for chunk in range(0, x_e.size, 512):
        g = np.exp(-2.0 * (x[None, :] - centre[chunk : chunk + 512, None]) ** 2 / (w_mm * w_mm))
        numerator += (g * np.exp(1j * phi[chunk : chunk + 512, None])).sum(axis=0)
        denominator += g.sum(axis=0)
    v_map = np.abs(numerator) / denominator
    v_area = abs(numerator.sum()) / denominator.sum()
    return x, v_map, denominator / x_e.size, v_area


S_EV = {"a_mm": 2.0, "f_mm": 50.0, "w_mm": 2.0, "opd_um": 1200.0}


def test_f41_s_ev_three_numbers_of_one_scene():
    """Centre pixel 0.9875, intensity-weighted mean 0.888, area integral 0.6854: Q13's three readings of "V"."""
    x, v_map, intensity, v_area = emitter_model(**S_EV)
    centre = int(np.argmin(np.abs(x)))
    assert float(v_map[centre]) == pytest.approx(0.9875, abs=2e-4)
    assert float((v_map * intensity).sum() / intensity.sum()) == pytest.approx(0.888, abs=1e-3)
    assert v_area == pytest.approx(0.6854, abs=1e-4)


@pytest.mark.parametrize(
    "a_mm, f_mm, u, centre_v, area_v",
    [
        (1.0, 100.0, 2.5, 0.0902, 0.1273),
        (1.0, 100.0, 5.5, 0.0409, 0.0579),
        (1.0, 100.0, 10.5, 0.0212, 0.0303),
        (0.2, 100.0, 0.5, 0.6384, 0.6366),
        (0.2, 100.0, 1.5, 0.2097, 0.2122),
    ],
)
def test_f41_pixel_and_area_v_with_shear(a_mm, f_mm, u, centre_v, area_v):
    d_um = u * 0.53 * f_mm / a_mm
    x, v_map, _, v_area = emitter_model(a_mm=a_mm, f_mm=f_mm, w_mm=2.0, d_um=d_um)
    assert float(v_map[int(np.argmin(np.abs(x)))]) == pytest.approx(centre_v, abs=3e-4)
    assert v_area == pytest.approx(area_v, abs=3e-4)


def test_f41_rule_m_against_the_dense_pixel_reference():
    x, dense_v, dense_i, _ = emitter_model(**S_EV)
    _, rule_v, rule_i, rule_area = emitter_model(**S_EV, m=25)
    result = mt.compare_v_pixels(rule_v, dense_v, dense_i)
    assert result.passed
    assert result.max_abs_err == pytest.approx(0.0067, abs=2e-4)
    assert mt.rel_l2(rule_i, dense_i) == pytest.approx(0.0012, abs=1e-4)
    assert rule_area == pytest.approx(0.6868, abs=1e-4)


@pytest.mark.parametrize("u", [0.25, 0.5, 1.0, 1.5, 2.5, 5.0, 5.5])
def test_f41_rule_m_on_the_s_s_scene_is_within_the_plan_bound(u):
    """S-S: a = 0.2 mm, f = 100 mm. Plan bound 0.0030."""
    d_um = u * 0.53 * 100.0 / 0.2
    params = {"a_mm": 0.2, "f_mm": 100.0, "w_mm": 2.0, "d_um": d_um, "opd_um": d_um}
    m = sp.m_rule(sp.u_shear_opd(0.2, 100.0, d_um, d_um, 0.53), 0.4 / 2.0).m
    _, dense_v, dense_i, _ = emitter_model(**params)
    _, rule_v, _, _ = emitter_model(**params, m=m)
    result = mt.compare_v_pixels(rule_v, dense_v, dense_i)
    assert result.passed
    assert result.max_abs_err <= 0.0030


def test_f41_negative_controls_on_the_s_ev_scene():
    """No beam shift passes the area V and fails pixel V and intensity; M = 3 fails the area V."""
    _, dense_v, dense_i, dense_area = emitter_model(**S_EV)
    tolerance = 0.02 * max(dense_area, 0.2)
    _, no_v, no_i, no_area = emitter_model(**S_EV, m=25, shift=False)
    assert no_area == pytest.approx(0.6868, abs=1e-4)
    assert abs(no_area - dense_area) <= tolerance
    pixel = mt.compare_v_pixels(no_v, dense_v, dense_i)
    assert not pixel.passed
    assert pixel.max_abs_err == pytest.approx(0.30, abs=0.01)
    assert mt.rel_l2(no_i, dense_i) == pytest.approx(1.39, abs=0.02)
    _, _, _, three_area = emitter_model(**S_EV, m=3)
    assert three_area == pytest.approx(0.8304, abs=1e-4)
    assert abs(three_area - dense_area) > tolerance


def test_f41_balanced_scene_is_held_by_the_shift_rule_alone():
    """u = 0, S/w = 5 (S-W): M = 15 gives 0.0034; M = 3 keeps area V = 1.0 and only the intensity catches it (0.27)."""
    balanced = {"a_mm": 2.0, "f_mm": 50.0, "w_mm": 2.0}
    assert sp.m_rule(0.0, 5.0).m == 15
    _, _, dense_i, _ = emitter_model(**balanced)
    _, _, rule_i, rule_area = emitter_model(**balanced, m=15)
    assert mt.rel_l2(rule_i, dense_i) == pytest.approx(0.0034, abs=2e-4)
    _, _, three_i, three_area = emitter_model(**balanced, m=3)
    assert three_area == pytest.approx(1.0, abs=1e-12)
    assert rule_area == pytest.approx(1.0, abs=1e-12)
    assert mt.rel_l2(three_i, dense_i) == pytest.approx(0.27, abs=0.01)


# ---- F33: estimators and the shape of the spectrum ------------------------------


def _n12_alias_case():
    d = np.linspace(-24.0, 24.0, 9601)
    truth = np.abs(sp.gamma_rule(sp.spectrum_nodes(BAND_30, n=4001), d))
    alias = np.abs(sp.gamma_rule(sp.spectrum_nodes(BAND_30, n=12), d))
    return d, truth, alias


def test_f33_fwhm_cannot_see_the_alias_of_n_12():
    d, truth, alias = _n12_alias_case()
    assert float(np.max(np.abs(alias - truth))) == pytest.approx(0.706, abs=1e-3)
    assert abs(mt.fwhm(d, alias) / mt.fwhm(d, truth) - 1.0) <= 1e-5  # plan: 0.000 %
    intensity = np.ones_like(d)
    assert not mt.compare_v_pixels(alias, truth, intensity).passed


def test_f33_centre_only_d_max_on_the_66_frame_passes_so_a_planted_case_is_needed():
    """Frame 66 ± 24 with D_max from its centre (N = 39) is dark under the window, though the alias sits in the frame: a
    pass proves nothing about that rule. The control is the frame round 0, where the same defect gives N = 12."""
    frame = np.linspace(42.0, 90.0, 4801)
    window = 6.0 * BAND_30.delta_fwhm_um
    centre_only = sp.spectrum_nodes(BAND_30, d_max_um=66.0)
    assert centre_only.n == 39
    assert float(np.abs(sp.gamma_rule(centre_only, frame, window_um=window)).max()) <= 1e-5
    assert float(np.abs(sp.gamma_rule(centre_only, frame)).max()) >= 0.5
    assert sp.spectrum_nodes(BAND_30, d_max_um=0.0).n == 12


def _shape(kind: str, lam: np.ndarray) -> np.ndarray:
    x = lam - 0.53
    if kind == "lorentz":
        return 1.0 / (1.0 + (x / 0.015) ** 2)
    if kind == "tophat":
        return (np.abs(x) <= 0.015) * 1.0
    if kind == "bimodal":  # a phosphor white LED
        s = sp.FWHM_PER_SIGMA
        return np.exp(-0.5 * ((lam - 0.45) / (0.02 / s)) ** 2) + 0.6 * np.exp(-0.5 * ((lam - 0.56) / (0.1 / s)) ** 2)
    raise ValueError(kind)


def _shape_dense(kind: str, d: np.ndarray) -> np.ndarray:
    s = BAND_30.s_sigma
    span = 40.0 * s if kind == "lorentz" else (1.0 / 0.35 - BAND_30.sigma0 if kind == "bimodal" else 12.0 * s)
    sigma = np.linspace(
        max(BAND_30.sigma0 - span, 0.1), BAND_30.sigma0 + span, int(span * 2 * float(np.abs(d).max()) * 12) + 20001
    )
    weight = _shape(kind, 1.0 / sigma) / sigma**2
    weight[0] *= 0.5
    weight[-1] *= 0.5
    weight /= weight.sum()
    return np.abs(np.exp(-2j * np.pi * np.outer(d, sigma)) @ weight)


def _shape_rule(kind: str, d: np.ndarray, d_max: float) -> np.ndarray:
    sigma = np.linspace(BAND_30.sigma_lo, BAND_30.sigma_hi, sp.n_sigma(BAND_30, d_max))
    weight = _shape(kind, 1.0 / sigma) / sigma**2
    weight[0] *= 0.5
    weight[-1] *= 0.5
    weight /= weight.sum()
    return np.abs(np.exp(-2j * np.pi * np.outer(d, sigma)) @ weight)


@pytest.mark.parametrize(
    "kind, d_max_ratio, v_error",
    [("lorentz", 1.0, 0.176), ("tophat", 1.0, 0.240), ("bimodal", 1.0, 0.551)],
)
def test_f33_the_rules_are_gaussian_only(kind, d_max_ratio, v_error):
    """Plan line 246: other shapes fail the Gaussian band. Recorded so nobody feeds one in."""
    d_max = d_max_ratio * BAND_30.delta_fwhm_um
    d = np.linspace(-d_max, d_max, 801)
    assert float(np.max(np.abs(_shape_rule(kind, d, d_max) - _shape_dense(kind, d)))) == pytest.approx(
        v_error, abs=2e-3
    )


def test_f33_lorentzian_fwhm_is_also_off():
    """Plan +24.8 %, here +24.3 %."""
    d_max = 6.0 * BAND_30.delta_fwhm_um
    d = np.linspace(-d_max, d_max, 4801)
    fine = np.linspace(-120.0 * BAND_30.delta_fwhm_um, 120.0 * BAND_30.delta_fwhm_um, 6001)
    ratio = mt.fwhm(d, _shape_rule("lorentz", d, d_max)) / mt.fwhm(fine, _shape_dense("lorentz", fine))
    assert ratio - 1.0 == pytest.approx(0.243, abs=0.01)


@pytest.mark.parametrize(
    "a_um, f_um, fwhm_um, true_v, over_tolerance",
    [
        (1000.0, 5e4, 0.2, 0.00504, True),
        (2000.0, 5e4, 0.2, 0.00504, True),
        (4000.0, 5e4, 0.3, 0.00794, True),
        (1000.0, 5e4, 0.1, 0.00245, False),
    ],
)
def test_f33_a_centre_emitter_window_loses_real_contrast(a_um, f_um, fwhm_um, true_v, over_tolerance):
    """OPD 7Δ_FWHM, so the centre emitter lies outside its window while an edge emitter has its packet in the detector.
    The plan's "200 nm, 300 nm 전단" are these spectral widths. Per-emitter windows keep this V; a centre window gives
    0."""
    band = sp.Band(0.53, fwhm_um)
    opd = 7.0 * band.delta_fwhm_um
    shear = opd / (a_um / (2.0 * f_um))
    count = int(max(2001, 40.0 * a_um * shear / (0.53 * f_um) + 2001))
    x_e = sp.emitter_points(a_um, count)
    alpha = x_e / f_um
    group = opd * np.cos(alpha) + shear * np.sin(alpha)
    span = 7.0 * band.s_sigma
    sigma = np.linspace(
        band.sigma0 - span, band.sigma0 + span, max(2001, int(2.0 * span * float(np.abs(group).max()) * 12.0) + 1)
    )
    weight = band.density(sigma)
    weight[0] *= 0.5
    weight[-1] *= 0.5
    weight /= weight.sum()
    total = 0j
    for start in range(0, count, 512):
        total += complex((np.exp(2j * np.pi * np.outer(group[start : start + 512], sigma)) @ weight).sum())
    value = abs(total / count)
    assert value == pytest.approx(true_v, abs=2e-5)
    assert (value > 0.004) is over_tolerance
    assert not sp.window_mask(np.array([opd]), band).all()  # a window from the centre emitter would have zeroed it
    assert sp.window_mask(group, band).any()  # the edge emitters' own windows keep their share


# ---- Chebyshev OPL -------------------------------------------------------------


def _least_k(fn, band: sp.Band) -> int:
    k = 2
    while not sp.fit_chebyshev_opl(fn, band.sigma_lo, band.sigma_hi, start=k, max_k=k).converged:
        k += 1
        assert k <= 30
    return k


@pytest.mark.parametrize(
    "fwhm_um, length_mm, least_k",
    [
        (0.03, 0.1, 4),
        (0.03, 1.0, 4),
        (0.03, 2.0, 5),
        (0.03, 10.0, 5),
        (0.03, 50.0, 6),
        (0.1, 2.0, 8),
        (0.1, 10.0, 9),  # plan F24: 10
        (0.1, 50.0, 10),
        (0.002, 2.0, 3),
        (0.002, 50.0, 3),
    ],
)
def test_f24_nodes_needed_for_one_milliradian(fwhm_um, length_mm, least_k):
    assert _least_k(glass_opl(length_mm * 1e3), sp.Band(0.53, fwhm_um)) == least_k


@pytest.mark.parametrize("fwhm_um, length_mm, k", [(0.03, 2.0, 6), (0.03, 50.0, 6), (0.1, 50.0, 12), (0.002, 50.0, 6)])
def test_chebyshev_doubling_meets_the_phase_limit_at_midpoints(fwhm_um, length_mm, k):
    band = sp.Band(0.53, fwhm_um)
    fn = glass_opl(length_mm * 1e3)
    fit = sp.fit_chebyshev_opl(fn, band.sigma_lo, band.sigma_hi)
    assert fit.k == k
    assert fit.converged
    assert fit.max_phase_err_rad <= 1e-3
    between = np.linspace(band.sigma_lo, band.sigma_hi, 1001)
    assert float(np.max(2.0 * np.pi * between * np.abs(fit(between) - fn(between)))) <= 2e-3


@pytest.mark.parametrize("length_mm", [0.1, 2.0, 50.0])
def test_chebyshev_group_opd_is_the_sellmeier_derivative(length_mm):
    length = length_mm * 1e3
    fit = sp.fit_chebyshev_opl(glass_opl(length), BAND_30.sigma_lo, BAND_30.sigma_hi, start=12, max_k=12)
    samples = np.linspace(BAND_30.sigma_lo, BAND_30.sigma_hi, 101)
    assert float(np.max(np.abs(fit.group(samples) - glass_group(samples, length)))) <= 1e-3 + 1e-4 * length_mm
    # the plan's table: n_g = 1.54926 at 530 nm, Δ_peak = (n_g − 1)L
    assert float(fit.group(np.array([BAND_30.sigma0]))[0]) == pytest.approx(0.54926 * length, rel=2e-4)


def test_chebyshev_refuses_to_pretend_on_a_rippled_path():
    """A path no low-order polynomial can follow: K doubles to its limit and ``converged`` is False. A smooth one stays
    at 6."""

    def rippled(sigma: float) -> float:
        return 0.01 * math.sin(2000.0 * sigma)

    fit = sp.fit_chebyshev_opl(rippled, BAND_30.sigma_lo, BAND_30.sigma_hi)
    assert fit.k == sp.CHEB_MAX
    assert not fit.converged
    assert fit.max_phase_err_rad > 1e-3
    assert fit.n_evals == (2 * 6 + 1) + (2 * 12 + 1) + (2 * 24 + 1)
    smooth = sp.fit_chebyshev_opl(lambda s: 1000.0 + 0.01 * s, BAND_30.sigma_lo, BAND_30.sigma_hi)
    assert smooth.k == 6
    assert smooth.n_evals == 13
    with pytest.raises(ValueError, match="empty"):
        sp.fit_chebyshev_opl(rippled, 2.0, 2.0)


def test_chebyshev_on_a_long_air_path_keeps_f64_precision():
    """A 2 m path with a very weak chromatic term: the piston must not cost the phase accuracy."""
    fit = sp.fit_chebyshev_opl(lambda s: 2e6 + 0.5 * s, BAND_30.sigma_lo, BAND_30.sigma_hi)
    assert fit.converged
    assert fit.max_phase_err_rad <= 1e-6


# ---- gamma_rule ----------------------------------------------------------------


def test_gamma_rule_with_opl_and_window():
    nodes = sp.spectrum_nodes(BAND_30, d_max_um=24.0)
    d = np.array([-3.0, 0.0, 3.0])
    plain = sp.gamma_rule(nodes, d)
    assert plain[1] == pytest.approx(1.0 * np.exp(0j) * (nodes.weight.sum()), abs=1e-12)
    shifted = sp.gamma_rule(nodes, d - 5.0, opl_um=np.full(nodes.n, 5.0))
    assert np.max(np.abs(shifted - plain)) <= 1e-12
    assert sp.gamma_rule(nodes, np.array([[1.0, 2.0]])).shape == (1, 2)
    assert sp.gamma_rule(nodes, d, window_um=1.0).tolist()[0] == 0.0
    # the sign the sum uses: exp(−i2πσD), so |D| decides V and the phase runs backward with D
    assert np.angle(plain[2] * np.exp(2j * np.pi * BAND_30.sigma0 * 3.0)) == pytest.approx(0.0, abs=2e-2)
