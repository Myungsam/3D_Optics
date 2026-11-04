"""Tests of scripts/bench_p0/proto/metrics.py (lane sheet p0-compose; plan §6.1 to §6.4, lines 641-668).

Run: ``uv run pytest scripts/bench_p0/tests/test_metrics.py -n 1``. The maps here are written from the closed forms, not
through ``compose``: an estimator is checked apart from what it measures, at small, mid and large values, and each one
has a defect planted that it must catch or a case where it must refuse (preamble rule 5).

Checked range of the spacing estimators: FFT peak 5 to 200 fringes, 4 to 64 px per fringe, V 0.02 to 1, arm ratio to
16:1, any direction. Phase fit on the map with ``background`` 1.5 to 4.9 fringes; on ``mutual`` 0.25 to 50. Not checked:
noisy maps, non-Gaussian beams apart from a flat one.
"""

from __future__ import annotations

import math

import common  # noqa: F401  (puts proto on sys.path)
import numpy as np
import pytest
from proto import metrics as mt


def mesh(n: int, d: float) -> tuple[np.ndarray, np.ndarray]:
    x = (np.arange(n) - n // 2) * d
    return np.meshgrid(x, x)


def fringes(
    n: int,
    half_mm: float,
    w_mm: float,
    spacing_mm: float,
    *,
    angle_deg: float = 0.0,
    v: float = 1.0,
    phase: float = 0.0,
    ratio: float = 1.0,
) -> dict:
    """``I = I1 + I2 + 2√(I1 I2)·γ·cos(2π f·r + φ)``, Gaussian arms of intensity ratio ``ratio``, ``V =
    2√ratio/(1+ratio)·γ``."""
    d = 2.0 * half_mm / n
    x, y = mesh(n, d)
    envelope = np.exp(-2.0 * (x * x + y * y) / (w_mm * w_mm))
    i1, i2 = envelope, ratio * envelope
    freq = 1.0 / spacing_mm
    fx, fy = freq * math.cos(math.radians(angle_deg)), freq * math.sin(math.radians(angle_deg))
    gamma = v * (1.0 + ratio) / (2.0 * math.sqrt(ratio))  # γ such that the visibility is v
    carrier = np.cos(2.0 * np.pi * (fx * x + fy * y) + phase)
    return {
        "image": i1 + i2 + 2.0 * np.sqrt(i1 * i2) * gamma * carrier,
        "background": i1 + i2,
        "d": d,
        "f": (fx, fy),
        "x": x,
        "y": y,
        "v": v,
    }


# ---- FFT peak ------------------------------------------------------------------


@pytest.mark.parametrize(
    "w_over_period, px_per_fringe, n",
    [(2.53, 16, 256), (2.53, 64, 1024), (5.0, 8, 256), (10.0, 8, 512), (10.0, 4.2, 512), (100.0, 4.1, 2048)],
)
def test_fft_peak_small_mid_large_counts_of_fringes(w_over_period, px_per_fringe, n):
    """5.06 fringes (the plan's w0 = 2.53Λ) to 200, down to about 4 px per fringe. Plan limit ±0.5 %."""
    half = n * 0.01 / 2.0
    spacing = px_per_fringe * 0.01
    w = w_over_period * spacing
    if 3.0 * w > half:
        half = 3.0 * w
        spacing = px_per_fringe * 2.0 * half / n
        w = w_over_period * spacing
    case = fringes(n, half, w, spacing)
    est = mt.fft_peak(case["image"], case["d"], case["d"])
    assert est.period_um == pytest.approx(spacing * 1e3, rel=1e-3)
    assert est.n_fringes == pytest.approx(2.0 * w_over_period, rel=0.05)
    assert est.px_per_fringe == pytest.approx(spacing / case["d"], rel=1e-3)
    assert est.method == "fft_peak"
    assert "undersampled" not in est.warnings


@pytest.mark.parametrize("angle_deg", [0.0, 17.0, 45.0, 90.0, 135.0, 171.0])
def test_fft_peak_any_direction_and_its_conjugate(angle_deg):
    case = fringes(512, 6.0, 2.0, 0.2, angle_deg=angle_deg)
    est = mt.fft_peak(case["image"], case["d"], case["d"])
    fx, fy = case["f"]
    sign = -1.0 if fx < -1e-9 or (abs(fx) <= 1e-9 and fy < 0.0) else 1.0
    assert est.fx_per_mm == pytest.approx(sign * fx, abs=2e-3)
    assert est.fy_per_mm == pytest.approx(sign * fy, abs=2e-3)
    assert est.fx_per_mm >= -1e-9


@pytest.mark.parametrize("v, ratio", [(1.0, 1.0), (0.1, 1.0), (0.02, 1.0), (0.8, 4.0), (0.2, 16.0)])
def test_fft_peak_low_contrast_and_unbalanced_arms(v, ratio):
    case = fringes(512, 6.0, 2.0, 0.15, v=v, ratio=ratio)
    assert mt.fft_peak(case["image"], case["d"], case["d"]).period_um == pytest.approx(150.0, rel=1e-3)
    with_background = mt.fft_peak(case["image"], case["d"], case["d"], case["background"])
    assert with_background.period_um == pytest.approx(150.0, rel=1e-3)


def test_fft_peak_phase_follows_the_carrier():
    for phase in (0.0, 0.7, -2.0):
        case = fringes(512, 6.0, 2.0, 0.15, phase=phase)
        est = mt.fft_peak(case["image"], case["d"], case["d"], case["background"])
        assert est.phase_rad == pytest.approx(phase, abs=1e-3)


def test_the_estimate_flips_its_phase_with_its_frequency():
    """A fringe with f_x < 0 is reported with f_x > 0, so its phase changes sign: the map must be the same either
    way."""
    case = fringes(512, 6.0, 2.0, 0.15, angle_deg=135.0, phase=0.7)
    for est in (
        mt.fft_peak(case["image"], case["d"], case["d"], case["background"]),
        mt.phase_fit(
            case["image"], case["d"], case["d"], case["background"], hint=(-0.9 * case["f"][0], -0.9 * case["f"][1])
        ),
    ):
        assert est.fx_per_mm > 0.0
        assert est.phase_rad == pytest.approx(-0.7, abs=2e-3)
        carrier = 2.0 * np.pi * (est.fx_per_mm * case["x"] + est.fy_per_mm * case["y"]) + est.phase_rad
        rebuilt = case["background"] * (1.0 + np.cos(carrier))
        assert mt.rel_l2(rebuilt, case["image"]) <= 2e-3


def test_fft_peak_warns_below_five_fringes_and_four_pixels():
    few = fringes(512, 6.0, 2.0, 1.0)  # 4 fringes across 2w
    assert "few_fringes" in mt.fft_peak(few["image"], few["d"], few["d"], few["background"]).warnings
    many = fringes(512, 6.0, 2.0, 0.2)
    assert "few_fringes" not in mt.fft_peak(many["image"], many["d"], many["d"]).warnings
    coarse = fringes(256, 6.0, 2.0, 3.0 * 12.0 / 256)  # 3 px per fringe
    assert "undersampled" in mt.fft_peak(coarse["image"], coarse["d"], coarse["d"]).warnings


def test_fft_peak_refuses_to_invent_a_fringe():
    """A beam with no fringes has no peak: the estimator raises, it does not report its side lobe."""
    d = 12.0 / 512
    x, y = mesh(512, d)
    beam = np.exp(-2.0 * (x * x + y * y) / 4.0)
    with pytest.raises(mt.FringeNotFound):
        mt.fft_peak(beam, d, d)
    with pytest.raises(mt.FringeNotFound):
        mt.fft_peak(beam, d, d, beam)
    with pytest.raises(mt.FringeNotFound):
        mt.fft_peak(np.ones((64, 64)), d, d)


def test_fft_peak_bare_maximum_without_refinement_is_worse():
    """Why it refines: the nearest FFT bin alone misses by about half a bin; here that exceeds the plan's ±0.5 %."""
    spacing = 12.0 / 15.5  # half way between two FFT bins
    case = fringes(256, 6.0, 2.0, spacing)
    win = np.hanning(256 + 2)[1:-1]
    spectrum = np.abs(np.fft.rfft2((case["image"] - case["image"].mean()) * win[None, :] * win[:, None]))
    spectrum[:, :3] = 0.0
    freq_axis = np.fft.rfftfreq(256, case["d"])
    bare = 1e3 / freq_axis[np.unravel_index(int(np.argmax(spectrum)), spectrum.shape)[1]]
    assert abs(bare / (spacing * 1e3) - 1.0) >= 0.005
    assert mt.fft_peak(case["image"], case["d"], case["d"]).period_um == pytest.approx(spacing * 1e3, rel=1e-3)


def test_flat_top_beam_filling_the_map():
    """Uniform illumination: the Hann window and the DC lobe's exclusion still find the fringe, with no background."""
    n, d = 512, 0.02
    x, _ = mesh(n, d)
    image = 1.0 + 0.5 * np.cos(2.0 * np.pi * x / 0.5)
    est = mt.fft_peak(image, d, d)
    assert est.period_um == pytest.approx(500.0, rel=1e-3)


# ---- phase fit -----------------------------------------------------------------


@pytest.mark.parametrize("n_fringes", [1.45, 1.5, 2.0, 2.5, 3.0, 4.0, 4.9])
@pytest.mark.parametrize("phase", [0.0, 1.0])
def test_phase_fit_few_fringes_with_background(n_fringes, phase):
    """§6.1's estimator below 5 fringes: within the plan's ±0.5 %. A 2w beam across ``n_fringes``, first frequency 20 %
    off."""
    w = 2.0
    spacing = 2.0 * w / n_fringes
    case = fringes(256, 8.0, w, spacing, phase=phase)
    est = mt.phase_fit(case["image"], case["d"], case["d"], case["background"], hint=(0.8 / spacing, 0.0))
    assert est.period_um == pytest.approx(spacing * 1e3, rel=5e-3)
    assert est.n_fringes == pytest.approx(n_fringes, rel=0.02)
    assert est.method == "phase_fit"
    assert abs(math.atan2(math.sin(est.phase_rad - phase), math.cos(est.phase_rad - phase))) <= 0.02
    assert "few_fringes" in est.warnings
    assert "below_phase_fit_range" not in est.warnings


def test_phase_fit_needed_because_the_fft_is_pulled_at_few_fringes():
    """The planted comparison: with no background the FFT cannot even search below 3 fringes across the beam."""
    w = 2.0
    spacing = 2.0 * w / 2.0
    case = fringes(512, 8.0, w, spacing)
    with pytest.raises(mt.FringeNotFound):
        mt.fft_peak(case["image"], case["d"], case["d"])


@pytest.mark.parametrize("n_fringes, at_least", [(1.25, 5e-3), (1.0, 3e-2)])
def test_phase_fit_below_range_drifts_and_says_so_and_the_mutual_fit_still_holds(n_fringes, at_least):
    """Below the range the map's two sidebands overlap, so it warns; ``mutual`` has one sideband."""
    w = 2.0
    spacing = 2.0 * w / n_fringes
    worst = 0.0
    for phase in (0.0, 1.0, math.pi / 2.0, 2.5):
        case = fringes(256, 8.0, w, spacing, phase=phase)
        est = mt.phase_fit(case["image"], case["d"], case["d"], case["background"], hint=(1.0 / spacing, 0.0))
        worst = max(worst, abs(est.period_um / (spacing * 1e3) - 1.0))
        assert "below_phase_fit_range" in est.warnings
    assert worst >= at_least
    x, y = case["x"], case["y"]
    mutual = np.exp(-2.0 * (x * x + y * y) / (w * w)) * np.exp(2j * np.pi * x / spacing)
    plane = mt.linear_phase_fit(mutual, case["d"], case["d"])
    assert plane.fx_per_mm == pytest.approx(1.0 / spacing, rel=1e-9)


@pytest.mark.parametrize("n_fringes", [0.25, 0.5, 1.0, 5.0, 50.0])
def test_linear_fit_of_mutual_any_count_of_fringes(n_fringes):
    w = 2.0
    spacing = 2.0 * w / n_fringes
    n = 2048 if n_fringes > 20.0 else 512
    d = 16.0 / n
    x, y = mesh(n, d)
    mutual = np.exp(-2.0 * (x * x + y * y) / (w * w)) * np.exp(1j * (2.0 * np.pi * x / spacing + 0.4))
    plane = mt.linear_phase_fit(mutual, d, d)
    assert 1e3 / plane.fx_per_mm == pytest.approx(spacing * 1e3, rel=1e-9)
    assert plane.phase0_rad == pytest.approx(0.4, abs=1e-9)


def test_fringe_period_picks_the_estimator_and_refuses_no_fringe():
    many = fringes(512, 6.0, 2.0, 0.2)
    assert mt.fringe_period(many["image"], many["d"], many["d"]).method == "fft_peak"
    few = fringes(256, 8.0, 2.0, 1.0)
    est = mt.fringe_period(few["image"], few["d"], few["d"], few["background"])
    assert est.method == "phase_fit"
    assert est.period_um == pytest.approx(1000.0, rel=5e-3)
    d = 16.0 / 512
    x, y = mesh(512, d)
    with pytest.raises(mt.FringeNotFound):
        mt.fringe_period(np.exp(-2.0 * (x * x + y * y) / 4.0), d, d)


# ---- linear phase fit ----------------------------------------------------------


@pytest.mark.parametrize("fx, fy", [(0.0, 0.0), (0.05, -0.02), (1.0, 0.5), (5.0, 8.0)])
def test_linear_phase_fit_recovers_the_plane_without_unwrapping(fx, fy):
    n, d = 256, 0.02
    x, y = mesh(n, d)
    phi0 = 0.9
    field = np.exp(-(x * x + y * y)) * np.exp(1j * (2.0 * np.pi * (fx * x + fy * y) + phi0))
    plane = mt.linear_phase_fit(field, d, d)
    assert plane.fx_per_mm == pytest.approx(fx, abs=1e-9)
    assert plane.fy_per_mm == pytest.approx(fy, abs=1e-9)
    assert plane.phase0_rad == pytest.approx(phi0, abs=1e-9)
    assert plane.rms_rad <= 1e-8


def test_linear_phase_fit_is_the_weighted_least_squares_plane():
    """A cubic phase on a flat map: the neighbour products give the mean slope 3βL²/3, the plane fit gives 3βL²/5, which
    is what a phase fit means. Checked against ``numpy.polyfit`` on the true phase."""
    n, d = 512, 0.01
    x, y = mesh(n, d)
    beta = 0.05
    phase = beta * x**3
    plane = mt.linear_phase_fit(np.exp(1j * phase), d, d)
    slope = np.polyfit(x.ravel(), phase.ravel(), 1)[0]
    assert plane.fx_per_mm == pytest.approx(slope / (2.0 * np.pi), rel=1e-3)
    half = float(np.abs(x).max())
    assert slope == pytest.approx(3.0 * beta * half * half / 5.0, rel=0.02)
    assert abs(plane.fy_per_mm) <= 1e-6


def test_linear_phase_fit_rms_sees_a_planted_curvature():
    n, d = 256, 0.02
    x, y = mesh(n, d)
    clean = np.exp(-(x * x + y * y))
    curved = clean * np.exp(1j * 0.5 * (x * x + y * y))
    assert mt.linear_phase_fit(curved, d, d).rms_rad >= 0.05
    assert mt.linear_phase_fit(clean, d, d).rms_rad <= 1e-8
    with pytest.raises(mt.FringeNotFound):
        mt.linear_phase_fit(np.zeros((8, 8)), d, d)


# ---- complex demodulation ------------------------------------------------------


@pytest.mark.parametrize("v", [1.0, 0.5, 0.05, 0.008])
@pytest.mark.parametrize("ratio", [1.0, 4.0])
def test_demodulate_gives_v_from_the_sideband(v, ratio):
    case = fringes(512, 6.0, 2.0, 0.15, v=v, ratio=ratio)
    demod = mt.demodulate(case["image"], case["d"], case["d"], case["f"])
    lit = case["background"] >= 0.1 * case["background"].max()
    assert np.max(np.abs(demod.v_map - v)[lit]) <= 0.01 * max(v, 0.05)
    assert demod.area_visibility() == pytest.approx(v, abs=0.01 * max(v, 0.05))


def test_demodulate_with_background_removes_the_dc_lobe_for_few_fringes():
    case = fringes(512, 8.0, 2.0, 1.0, v=0.3)  # 4 fringes
    no_background = mt.demodulate(case["image"], case["d"], case["d"], case["f"], relative_width=0.4)
    with_background = mt.demodulate(
        case["image"], case["d"], case["d"], case["f"], case["background"], relative_width=0.4
    )
    lit = case["background"] >= 0.1 * case["background"].max()
    assert np.max(np.abs(with_background.v_map - 0.3)[lit]) <= 3e-3
    assert np.max(np.abs(no_background.v_map - 0.3)[lit]) >= 3e-2  # the DC leak this option exists for


def test_demodulate_phase_map_and_a_wrong_carrier():
    case = fringes(512, 6.0, 2.0, 0.15, v=0.5, phase=0.6)
    demod = mt.demodulate(case["image"], case["d"], case["d"], case["f"])
    lit = case["background"] >= 0.1 * case["background"].max()
    assert np.max(np.abs(demod.phase - 0.6)[lit]) <= 1e-3
    detuned = mt.demodulate(case["image"], case["d"], case["d"], (case["f"][0] * 1.5, 0.0))
    assert detuned.area_visibility() <= 0.01  # the planted defect: the wrong carrier reads almost nothing
    with pytest.raises(mt.FringeNotFound):
        mt.demodulate(case["image"], case["d"], case["d"], (0.0, 0.0))


def test_max_min_contrast_is_not_what_v_measures():
    """Plan line 645 forbids max − min: a fringe across a Gaussian beam shows 1 in max/min at any demodulated V below
    1."""
    case = fringes(512, 6.0, 2.0, 0.15, v=0.5)
    image = case["image"]
    naive = (image.max() - image.min()) / (image.max() + image.min())
    assert naive >= 0.99
    assert mt.demodulate(image, case["d"], case["d"], case["f"]).area_visibility() == pytest.approx(0.5, abs=5e-3)


def test_demodulation_follows_a_slowly_varying_v():
    n, d = 512, 12.0 / 512
    x, y = mesh(n, d)
    spacing = 0.15
    v_true = 0.5 * (1.0 + np.tanh(x / 2.0)) * 0.8 + 0.1
    env = np.exp(-2.0 * (x * x + y * y) / 25.0)
    image = env * (1.0 + v_true * np.cos(2.0 * np.pi * x / spacing))
    demod = mt.demodulate(image, d, d, (1.0 / spacing, 0.0))
    lit = env >= 0.1
    assert np.max(np.abs(demod.v_map - v_true)[lit]) <= 2e-3


# ---- visibility from the mutual term -------------------------------------------


def test_v_from_mutual_map_and_area_for_sheared_arms():
    """Two Gaussian arms sheared by d, coherent: per pixel V is 2√(I₁I₂)/(I₁+I₂); §6.4's area V is 1 after dividing
    O(d)."""
    d = 12.0 / 512
    x, y = mesh(512, d)
    w = 1.5
    for shear in (0.1, 1.0, 2.0):
        ua = np.exp(-(((x - shear / 2.0) ** 2) + y * y) / (w * w))
        ub = np.exp(-(((x + shear / 2.0) ** 2) + y * y) / (w * w))
        ia, ib = np.abs(ua) ** 2, np.abs(ub) ** 2
        mutual = ua * np.conj(ub)
        v_map = mt.v_map_from_mutual(mutual, ia, ib)
        assert np.max(np.abs(v_map - 2.0 * np.sqrt(ia * ib) / (ia + ib))) <= 1e-12
        overlap = math.exp(-(shear * shear) / (2.0 * w * w))
        assert mt.v_mutual(mutual, ia, ib) == pytest.approx(overlap, rel=1e-6)
        assert mt.v_area(mutual, ia, ib, shear_mm=shear, w_mm=w) == pytest.approx(1.0, rel=1e-6)
    with pytest.raises(ValueError, match="w_mm"):
        mt.v_area(mutual, ia, ib, shear_mm=1.0)


def test_mutual_v_of_the_plan_mz_arms():
    """§6.2's MZ example: I_A = 0.1, I_B = 0.4 gives V = 0.8."""
    ia, ib = np.full((4, 4), 0.1), np.full((4, 4), 0.4)
    mutual = np.full((4, 4), math.sqrt(0.04) * np.exp(0.3j))
    assert mt.v_mutual(mutual, ia, ib) == pytest.approx(0.8)
    assert np.allclose(mt.v_map_from_mutual(mutual, ia, ib), 0.8)
    assert mt.v_area(mutual, ia, ib) == pytest.approx(0.8)


def test_v_map_is_zero_on_dark_pixels():
    assert (
        mt.v_map_from_mutual(np.zeros((2, 2), complex), np.zeros((2, 2)), np.zeros((2, 2))).tolist() == [[0.0, 0.0]] * 2
    )


# ---- pixel comparison ----------------------------------------------------------


@pytest.mark.parametrize(
    "v_ref, tol",
    [(1.0, 0.02), (0.5, 0.01), (0.2, 0.004), (0.1, 0.004), (0.0, 0.004)],
)
def test_v_tolerance_is_the_plan_formula(v_ref, tol):
    assert float(mt.v_tolerance(v_ref)) == pytest.approx(tol)


def test_compare_v_pixels_finds_a_planted_pixel_and_respects_the_mask():
    ref = np.full((8, 8), 0.5)
    v = ref.copy()
    intensity = np.ones((8, 8))
    assert mt.compare_v_pixels(v, ref, intensity).passed
    v[2, 3] += 0.011  # just over 0.02·0.5
    result = mt.compare_v_pixels(v, ref, intensity)
    assert not result.passed
    assert result.worst_index == (2, 3)
    assert result.max_abs_err == pytest.approx(0.011)
    assert result.max_usage == pytest.approx(1.1)
    dim = intensity.copy()
    dim[2, 3] = 0.05  # below 10 % of the peak: not compared
    assert mt.compare_v_pixels(v, ref, dim).passed
    assert not mt.compare_v_pixels(v, ref, dim, frac=0.01).passed
    v[2, 3] = 0.5 + 0.009
    assert mt.compare_v_pixels(v, ref, intensity).passed
    with pytest.raises(ValueError, match="shapes"):
        mt.compare_v_pixels(v, ref[:4], intensity)


def test_compare_v_pixels_uses_the_floor_at_small_v():
    ref = np.zeros((4, 4))
    assert mt.compare_v_pixels(np.full((4, 4), 0.0039), ref, np.ones((4, 4))).passed
    assert not mt.compare_v_pixels(np.full((4, 4), 0.0041), ref, np.ones((4, 4))).passed


def test_v_pixel_reference_small_mid_large():
    """Equal weights give the emitter mean, here |sinc(u)|; one bright emitter gives 1, and a shifted weight changes
    V."""
    x_e = ((np.arange(4001) + 0.5) / 4001 - 0.5)[:, None]
    for u in (0.1, 2.5, 30.5):
        v = mt.v_pixel_reference(np.ones((4001, 1)), 2.0 * np.pi * u * x_e)
        assert float(v[0]) == pytest.approx(abs(np.sinc(u)), abs=1e-5)
    weights = np.zeros((4001, 1))
    weights[17, 0] = 2.0
    assert float(mt.v_pixel_reference(weights, 2.0 * np.pi * 5.0 * x_e)[0]) == pytest.approx(1.0)
    narrow = np.exp(-((x_e / 0.1) ** 2))
    assert float(mt.v_pixel_reference(narrow, 2.0 * np.pi * 1.5 * x_e)[0]) > abs(np.sinc(1.5))


def test_rel_l2_values_and_refusal():
    a = np.array([1.0, 2.0, 2.0])
    assert mt.rel_l2(a, a) == 0.0
    assert mt.rel_l2(2.0 * a, a) == pytest.approx(1.0)
    assert mt.rel_l2(a * 1j, a) == pytest.approx(math.sqrt(2.0))
    with pytest.raises(ValueError, match="shapes"):
        mt.rel_l2(a, a[:2])


# ---- 4-step --------------------------------------------------------------------


@pytest.mark.parametrize("phase", [0.0, 0.01, 1.0, math.pi / 2.0, 3.0, -2.5])
@pytest.mark.parametrize("v", [1.0, 0.5, 0.01])
def test_four_step_recovers_phase_and_v(phase, v):
    frames = [2.0 * (1.0 + v * math.cos(phase + k * math.pi / 2.0)) for k in range(4)]
    result = mt.four_step(*frames)
    assert math.cos(float(result.phase) - phase) == pytest.approx(1.0, abs=1e-12)
    assert float(result.v) == pytest.approx(v, rel=1e-12)
    assert float(result.mean) == pytest.approx(2.0)


def test_four_step_on_maps_and_with_a_planted_step_error():
    d = 0.1
    x, _ = mesh(64, d)
    phase = 0.3 * x
    frames = [1.0 + 0.5 * np.cos(phase + k * math.pi / 2.0) for k in range(4)]
    result = mt.four_step(*frames)
    assert np.max(np.abs(result.phase - phase)) <= 1e-12
    wrong = [1.0 + 0.5 * math.cos(0.4 + k * math.pi / 3.0) for k in range(4)]  # steps of π/3, not π/2
    assert abs(float(mt.four_step(*wrong).phase) - 0.4) >= 0.2


# ---- FWHM ----------------------------------------------------------------------


@pytest.mark.parametrize("width", [0.5, 8.264, 100.0])
def test_fwhm_of_a_gaussian(width):
    x = np.linspace(-3.0 * width, 3.0 * width, 6001)
    y = np.exp(-4.0 * math.log(2.0) * (x / width) ** 2)
    assert mt.fwhm(x, y) == pytest.approx(width, rel=1e-5)


def test_fwhm_uses_the_main_lobe_and_refuses_a_cut_scan():
    x = np.linspace(-50.0, 50.0, 10001)
    y = np.exp(-(x**2) / 8.0) + 0.45 * np.exp(-((x - 30.0) ** 2) / 8.0)
    assert mt.fwhm(x, y) == pytest.approx(2.0 * math.sqrt(8.0 * math.log(2.0)), rel=1e-3)
    half_scan = x[x >= 0.0]
    with pytest.raises(ValueError, match="half maximum"):
        mt.fwhm(half_scan, np.exp(-(half_scan**2) / 8.0))
