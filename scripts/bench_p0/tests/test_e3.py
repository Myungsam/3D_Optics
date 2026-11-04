"""Tests of ``e3_preview.py`` (lane sheet row p0-preview; plan line 291, row at line 407).

Run: ``uv run pytest scripts/bench_p0/tests/test_e3.py -n 1``. The T1 and T0 here are the code the experiment times, on
the scene grids. Nothing asserts on wall-clock speed: that is the experiment's, under ``common.timed_section``.
"""

from __future__ import annotations

import math
from dataclasses import replace

import e3_preview as e3
import numpy as np
import pytest
from proto import compose as cp
from proto import metrics as mt
from proto import sampling as sp
from proto.bridge import chief_opl_mm
from proto.scene_path import arm_path, resolved

from optray.wave import fft as wfft
from tests.data.bench_scenes import (
    d_for_u_um,
    delta_t_for_opd_mm,
    s_d,
    s_ev_lowtilt,
    s_l,
    s_l_b,
    s_li,
    s_mich_l,
    s_mz_l,
    s_s,
    s_t,
    s_ts,
)

TIERS = pytest.mark.parametrize("fn", [e3.preview_t1, e3.preview_t0], ids=["T1", "T0"])


def _arms(scene):
    return scene.arms_at(scene.detector.id)


# --- the bridge shortcut and the OPL function ------------------------------------------------------------------------


@pytest.mark.parametrize("scene0", [s_s(d_for_u_um(0.5, 0.2)), s_d(2.0), s_mich_l(1.0)], ids=["S-S", "S-D", "laser"])
def test_bridged_equals_arm_path(scene0):
    scene = resolved(scene0)
    for arm in _arms(scene):
        fast, slow = e3.bridged(scene, arm), arm_path(scene, arm)
        assert fast.source == slow.source
        assert fast.system.surfaces == slow.system.surfaces
        assert np.array_equal(fast.T_path, slow.T_path)
        assert fast.phase_reference == slow.phase_reference


@pytest.mark.parametrize("scene0", [s_d(10.0), s_l_b(), s_mich_l(1.0)], ids=["S-D", "S-L-B", "laser"])
def test_opl_function_equals_chief_opl(scene0):
    scene = resolved(scene0)
    for arm in _arms(scene):
        path = e3.bridged(scene, arm)
        fn = e3.opl_function(path)
        for wl in (0.5, scene.source.wl_um, 0.7):
            assert fn(1.0 / wl) == pytest.approx(1e3 * chief_opl_mm(path, wl), abs=1e-7)


def test_air_arm_takes_one_trace_and_agrees_with_the_fit():
    scene = resolved(s_d(10.0))
    band = sp.Band(0.53, 0.03)
    air = e3.bridged(scene, _arms(scene)[0])
    glass = e3.bridged(scene, _arms(scene)[1])
    assert e3.fit_opl(air, band).k == 1
    assert e3.fit_opl(glass, band).k >= sp.CHEB_START
    full = sp.fit_chebyshev_opl(e3.opl_function(air), band.sigma_lo, band.sigma_hi)
    sigma = np.linspace(band.sigma_lo, band.sigma_hi, 21)
    phase_err = 2.0 * np.pi * sigma * np.abs(e3.fit_opl(air, band)(sigma) - full(sigma))
    assert float(phase_err.max()) <= sp.CHEB_TOL_RAD


# --- the sign and the Gouy phase -------------------------------------------------------------------------------------


def test_sign_a_converging_lens_focuses_at_plus_f():
    """Preamble: phase = −k0·OPL. T0's field 50 mm behind an f = 100 mm lens, carried on by H = exp(−i k_z Δs)."""
    assert e3.sign_test()["focus_z_mm"] == pytest.approx(100.0, abs=2.0)


def test_sign_negative_control_conjugate_focuses_on_the_wrong_side():
    assert e3.sign_test(flip=True)["focus_z_mm"] == pytest.approx(0.0, abs=2.0)


def test_gouy_of_free_space_is_the_textbook_one():
    w0, z = 0.2, 300.0
    base = s_mich_l(1.0)
    scene = resolved(replace(base, source=replace(base.source, w_mm=w0)))
    arm = _arms(scene)[1]
    path = e3.bridged(scene, arm)
    from proto.bridge import chief_ray

    chief = chief_ray(path)
    z_r = math.pi * w0 * w0 / (0.6328e-3)
    length = float(chief.opl[-1, 0])
    assert length == pytest.approx(300.0, abs=1e-9)
    assert e3.arm_gouy_rad(path, chief, None) == pytest.approx(math.atan(z / z_r), abs=1e-6)


def test_gouy_makes_t0_follow_the_wave_through_a_focus():
    scene = resolved(s_l())
    t1, t0 = e3.preview_t1(scene), e3.preview_t0(scene)
    assert e3.phase_compare(t0, t1)["phase_rms_waves"] <= 1.0 / 31.0
    no_gouy = e3.preview_t0(scene, defects=e3.Defects(no_gouy=True))
    assert e3.phase_compare(no_gouy, t1)["phase_rms_waves"] > 0.4


# --- spatial contrast ------------------------------------------------------------------------------------------------


@TIERS
@pytest.mark.parametrize(
    ("u", "far"),
    [(0.0, False), (0.5, False), (1.5, False), (5.5, False), (2.5, True), (41.5, True)],
)
def test_spatial_contrast_is_the_sinc_on_s_s(fn, u, far):
    a = 1.0 if far else 0.2
    scene = resolved(s_s(d_for_u_um(u, a), far))
    assert e3.preview_v_area(fn(scene), scene) == pytest.approx(abs(float(np.sinc(u))), abs=1.5e-3)


def test_analytic_reference_is_near_the_sinc_where_the_even_term_is_small():
    for u in (0.5, 1.5, 5.5):
        d = d_for_u_um(u, 0.2)
        assert e3.s_s_reference(d, 0.2) == pytest.approx(abs(float(np.sinc(u))), abs=2e-3)


def test_negative_control_spatial_off_and_wrong_slope_are_caught():
    scene = resolved(s_s(d_for_u_um(1.5, 0.2)))
    reference = abs(float(np.sinc(1.5)))
    off = e3.preview_v_area(e3.preview_t0(scene, defects=e3.Defects(no_spatial=True)), scene)
    assert abs(off - reference) > e3.V_TOL
    scene = resolved(s_s(d_for_u_um(0.5, 0.2)))
    wrong = e3.preview_v_area(e3.preview_t0(scene, defects=e3.Defects(slope_scale=1.5)), scene)
    assert abs(wrong - abs(float(np.sinc(0.5)))) > e3.V_TOL


@pytest.mark.parametrize("scene0", [s_l_b(), e3.lens_shear_scene(1.5)], ids=["S-L-B", "lens+shear"])
def test_launch_slope_is_the_derivative_of_the_opl_in_the_emitter(scene0):
    """Hamilton's point characteristic, the base of ``spatial_contrast``: ``∂OPL_a/∂x_e = −n0·L_a(P)``, checked on each
    arm by moving the emitter ±δ and differencing the OPL at fixed pixels. S-L-B's arm has real glass and aberration.
    The limit: 1e-5 of slope is u ≈ 0.004 at a = 0.2 mm; the ideal lens's ray OPL is good to O(h⁴/f³) only."""
    scene = resolved(scene0)
    det = e3.scene_detector(scene)
    up = e3.Upsample(det)
    delta = 0.02
    pick = (det.ny // 2 - 20, det.nx // 2 + 16)
    for arm in _arms(scene):
        path = e3.bridged(scene, arm)
        centre = e3.arm_maps(scene, path, det, e3.T0_RAYS)
        plus = e3.arm_maps(scene, path, det, e3.T0_RAYS, emitter_xy=(delta, 0.0))
        minus = e3.arm_maps(scene, path, det, e3.T0_RAYS, emitter_xy=(-delta, 0.0))
        g_plus = e3.t0_arm_at(plus, det, up, scene.source.wl_um, 1.0).g_mm[pick]
        g_minus = e3.t0_arm_at(minus, det, up, scene.source.wl_um, 1.0).g_mm[pick]
        qx, qy, *_ = e3._launch(centre, up)
        slope = float(up((qx / np.sqrt(1.0 + qx * qx + qy * qy)).astype(np.float32))[pick])
        assert (g_plus - g_minus) / (2.0 * delta) == pytest.approx(-slope, abs=1e-5)


def test_contrast_follows_a_slope_that_varies_across_the_beam():
    """A weak lens on one arm: u(P) grows with P, and the per-pixel sinc beats a u taken from the chief alone. The
    sinc's zeros are filled in by the second-order term, which is its limit: 0.15 here, and the candidate must improve
    on it."""
    row = e3.check_pixel_contrast(((0.0, 500.0),), (61, 7))[0]
    assert row["contrast_range_T0"][0] < 0.5 < 0.95 < row["contrast_range_T0"][1]
    assert row["max_abs_err_T0"] <= 0.15
    assert row["max_abs_err_T1"] <= 0.15
    assert row["max_abs_err_chief_only"] > 3.0 * row["max_abs_err_T0"]
    assert row["max_abs_err_second_order"] < row["max_abs_err_T0"]


def test_chebyshev_range_holds_its_tolerance():
    rows = e3.check_chebyshev()
    assert all(r["converged"] and r["phase_err_at_41_points_rad"] <= 5.0 * sp.CHEB_TOL_RAD for r in rows)
    assert [r["k"] for r in rows if r["fwhm_um"] == 0.1] and max(r["k"] for r in rows) <= sp.CHEB_MAX


def test_second_order_candidate_reaches_the_even_opd_and_leaves_s_s_alone():
    row = e3.check_even_opd()
    assert row["v_T0"] > 0.99  # the sinc's blind spot, as the docstring says
    assert row["v_second_order"] == pytest.approx(row["phase_only"], abs=0.01)
    for case in row["s_s"]:
        assert case["v_second_order"] == pytest.approx(case["v_sinc"], abs=1e-3)


def test_emitter_integral_against_quadrature():
    a = 1.0
    x = sp.emitter_points(a, 200001)
    for b, c in ((0.0, 0.0), (7.0, 0.0), (0.0, 5.0), (7.0, 5.0), (7.0, -5.0), (-40.0, 30.0), (1.0, 1e-5)):
        exact = np.mean(np.exp(-1j * (b * x + c * x * x)))
        value = e3.emitter_integral(np.array([b]), np.array([c]), a)[0]
        assert abs(value - exact) < 1e-5


# --- temporal term ---------------------------------------------------------------------------------------------------


@TIERS
@pytest.mark.parametrize(("length", "v_table"), [(2.0, 0.803), (10.0, 0.408)])
def test_s_d_peak_visibility_against_section_6_5(fn, length, v_table):
    scene = resolved(s_d(length))
    preview = fn(scene)
    v = mt.v_mutual(preview.mutual, *preview.arm_intensity)
    assert v == pytest.approx(e3.dense_s_d(scene), abs=2e-3)
    assert v == pytest.approx(v_table, rel=0.01)


def test_chebyshev_ran_on_the_glass_arm_only():
    scene = resolved(s_d(10.0))
    preview = e3.preview_t0(scene)
    assert preview.k_cheb == (1, 6)
    assert preview.cheb_err_rad <= sp.CHEB_TOL_RAD


def test_negative_controls_no_dispersion_and_frame_centre_d_max():
    scene = resolved(s_d(10.0))
    reference = e3.dense_s_d(scene)
    for defect in (e3.Defects(constant_opl=True), e3.Defects(d_max_um=0.0)):
        preview = e3.preview_t0(scene, defects=defect)
        v = mt.v_mutual(preview.mutual, *preview.arm_intensity)
        assert abs(v / reference - 1.0) > e3.S_D_TOL_REL


def test_s_ts_reference_reproduces_the_plan_table():
    for d, opd, value in ((0.0, 4.0, 0.5222), (133.0, 4.0, 0.3319), (400.0, 4.0, 0.1105), (1391.0, 0.0, 0.0395)):
        assert e3.s_ts_reference(d, opd) == pytest.approx(value, abs=1.5e-4)


@TIERS
def test_s_ts_product_of_the_two_terms(fn):
    d, opd = 133.0, 4.0
    scene = resolved(s_ts(d, delta_t_for_opd_mm(opd, d)))
    assert e3.preview_v_area(fn(scene), scene) == pytest.approx(e3.s_ts_reference(d, opd), abs=e3.V_TOL / 10.0)


@TIERS
def test_s_t_window_frame_has_almost_no_fringes(fn):
    """§6.3's window-straddling frame: OPD 66 ± 24 µm, V ≤ 0.02 everywhere, and the sum holds no false peak."""
    scene = resolved(s_t(2.0, 33.0))
    preview = fn(scene)
    v = mt.v_map_from_mutual(preview.mutual, *preview.arm_intensity)
    assert float(v.max()) <= 0.02


# --- fringes and what both tiers agree on ----------------------------------------------------------------------------


@TIERS
@pytest.mark.parametrize(("scene0", "alpha"), [(s_mich_l(1.0), 1.0), (s_mz_l(1.0), 1.0)], ids=["Mich", "MZ"])
def test_fringe_period_against_section_6_1(fn, scene0, alpha):
    scene = resolved(scene0)
    det = e3.scene_detector(scene)
    preview = fn(scene)
    estimate = mt.fringe_period(preview.intensity, det.dx, det.dy, sum(preview.arm_intensity))
    assert estimate.period_um == pytest.approx(0.6328 / (2.0 * math.sin(alpha * 1e-3)), rel=e3.FRINGE_TOL_REL)


@pytest.mark.parametrize(
    "scene0",
    [s_mich_l(1.0), s_t(2.0), s_d(10.0, 2.0), s_ts(133.0, delta_t_for_opd_mm(4.0, 133.0)), s_l(), s_l_b()],
    ids=["Mich", "S-T", "S-D", "S-TS", "S-L", "S-L-B"],
)
def test_t0_and_t1_agree(scene0):
    scene = resolved(scene0)
    compare = e3.phase_compare(e3.preview_t0(scene), e3.preview_t1(scene))
    assert compare["phase_rms_waves"] <= 0.01
    assert compare["intensity_rel_l2"] <= 0.02


def test_splitter_coefficients_are_complementary_at_d1_and_d2():
    """Plan §3.3's ``r = i√R``, ``t = √T``: the two outputs of a balanced MZ carry opposite interference terms."""
    scene = s_mz_l(1.0)
    d1 = [e3.arm_coeff(scene, arm) for arm in scene.arms_at("D1")]
    d2 = [e3.arm_coeff(scene, arm) for arm in scene.arms_at("D2")]
    assert d1[0] * np.conj(d1[1]) == pytest.approx(-d2[0] * np.conj(d2[1]))
    assert abs(d1[0]) ** 2 + abs(d2[0]) ** 2 == pytest.approx(0.5)


# --- T1's shortcuts --------------------------------------------------------------------------------------------------


def test_thin_only_where_every_surface_is_flat():
    flat = resolved(s_d(2.0))
    assert {e3.arm_surface_model(e3.bridged(flat, a)) for a in _arms(flat)} == {"thin"}
    lens = resolved(s_l())
    assert [e3.arm_surface_model(e3.bridged(lens, a)) for a in _arms(lens)] == ["ray", "thin"]


@pytest.mark.parametrize("scene0", [s_t(2.0), s_d(10.0)], ids=["S-T", "S-D"])
def test_thin_equals_ray_on_flat_arms(scene0):
    scene = resolved(scene0)
    thin, ray = e3.preview_t1(scene), e3.preview_t1(scene, model="ray")
    assert mt.rel_l2(thin.mutual, ray.mutual) <= 1e-5
    assert mt.rel_l2(thin.intensity, ray.intensity) <= 1e-5


def test_two_arms_in_parallel_give_the_serial_bits():
    scene = resolved(s_t(2.0))
    with wfft.fft_threads_scope(1):
        serial = e3.preview_t1(scene)
    with wfft.fft_threads_scope(4):
        parallel = e3.preview_t1(scene)
    assert np.array_equal(serial.intensity, parallel.intensity)
    with wfft.fft_threads_scope(1):
        serial_t0 = e3.preview_t0(scene)
    with wfft.fft_threads_scope(4):
        parallel_t0 = e3.preview_t0(scene)
    assert np.array_equal(serial_t0.intensity, parallel_t0.intensity)


# --- limits of the ray map -------------------------------------------------------------------------------------------


def test_t0_refuses_an_image_plane_and_t1_still_answers():
    scene = resolved(s_li())
    t0 = e3.preview_t0(scene)
    assert isinstance(t0, e3.Refused)
    assert t0.code == "near_caustic"
    t1 = e3.preview_t1(scene)
    assert isinstance(t1, e3.Preview)
    assert "공간 대비 없음" in t1.badges


def test_t0_marks_a_beam_past_its_rayleigh_range():
    base = s_mich_l(1.0)
    for w0, rough in ((2.0, False), (0.2, True)):
        scene = resolved(replace(base, source=replace(base.source, w_mm=w0)))
        assert ("대략" in e3.preview_t0(scene).badges) is rough


def test_t0_marks_an_oblique_ideal_lens_and_t1_refuses_it():
    base = s_t(2.0)
    moved = replace(
        base, parts=tuple(replace(p, position=(0.5, 0.0, -50.0)) if p.id == "COL" else p for p in base.parts)
    )
    scene = resolved(moved)
    t1, t0 = e3.preview_t1(scene), e3.preview_t0(scene)
    assert isinstance(t1, e3.Refused)
    assert t1.code == "paraxial_oblique"
    assert "대략" in t0.badges


def test_t0_clip_follows_the_wave():
    """A hard edge: a fan cell whose ray was vignetted is dark at its pixels. Power within 1 % of the wave's."""
    base = s_t(2.0)
    clipped = replace(base, parts=tuple(replace(p, radius_mm=3.0) if p.id == "M2" else p for p in base.parts))
    scene = resolved(clipped)
    t0, t1 = e3.preview_t0(scene), e3.preview_t1(scene)
    free = e3.preview_t0(resolved(base))
    p0, p1 = float(t0.arm_intensity[1].sum()), float(t1.arm_intensity[1].sum())
    assert p0 == pytest.approx(p1, rel=0.01)
    assert p0 < 0.995 * float(free.arm_intensity[1].sum())


@TIERS
def test_an_arm_that_leaves_the_detector_lights_nothing_and_breaks_nothing(fn):
    """A drag can throw one arm off the detector: the other arm's beam stays, and no LUT is sized from a polynomial
    far outside its fit. M2 tilted 40 mrad: 12 mm off a ±6 mm detector, 3 w clear of its edge."""
    base = s_t(0.0)
    tilted = (0.0, math.sin(0.04), -math.cos(0.04))
    moved = replace(base, parts=tuple(replace(p, normal=tilted) if p.id == "M2" else p for p in base.parts))
    scene = resolved(moved)
    preview = fn(scene)
    ia, ib = preview.arm_intensity
    assert float(ib.sum()) < 1e-3 * float(ia.sum())
    assert float(np.abs(preview.mutual).max()) < 0.05 * float(ia.max())
    assert np.all(np.isfinite(preview.intensity))


def test_a_scene_without_two_arms_is_refused():
    base = s_t(0.0)
    scene = resolved(replace(base, arms=base.arms[:1]))
    for fn in (e3.preview_t1, e3.preview_t0):
        result = fn(scene)
        assert isinstance(result, e3.Refused)
        assert result.code == "arm_count"


def test_fit_degree_defect_shows_in_the_residual():
    scene = resolved(s_l())
    coarse = e3.preview_t0(scene, defects=e3.Defects(fit_degrees=(2,)))
    fine = e3.preview_t0(scene)
    assert coarse.fit_rms_waves > e3.FIT_RMS_WAVES >= fine.fit_rms_waves


def test_upsample_is_exact_on_a_plane_and_keeps_the_grid():
    scene = resolved(s_t(2.0))
    det = e3.scene_detector(scene)
    up = e3.Upsample(det)
    xs, ys = det.axes_xy()
    coarse = (2.0 * up.xc[None, :] + 3.0 * up.yc[:, None] + 1.0).astype(np.float32)
    fine = up(coarse)
    assert fine.shape == det.shape
    assert float(np.abs(fine - (2.0 * xs[None, :] + 3.0 * ys[:, None] + 1.0)).max()) < 1e-4


def test_arm_at_detector_built_by_t0_is_a_compose_object():
    scene = resolved(s_t(2.0))
    det = e3.scene_detector(scene)
    maps = e3.arm_maps(scene, e3.bridged(scene, _arms(scene)[0]), det, e3.T0_RAYS)
    at = e3.t0_arm_at(maps, det, e3.Upsample(det), scene.source.wl_um, 0.5j)
    assert isinstance(at, cp.ArmAtDetector)
    assert at.amp.dtype == np.complex64
    assert at.intensity().max() == pytest.approx(0.25, rel=0.02)


# --- the even-OPD scene carries a real emitter along x ----------------------------------------------------------------


def test_even_opd_scene_is_what_the_check_says():
    scene = resolved(s_ev_lowtilt())
    assert scene.source.emitter_mm == (1.0, 0.01)
    assert scene.targets["v_area_phase_only"] == pytest.approx(0.6854, abs=1e-4)


# --- verdict ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("accuracy", "t1", "t0", "official", "verdict"),
    [
        (True, True, True, True, "합격"),
        (True, False, True, True, "복구"),
        (True, False, False, True, "사용자 보고"),
        (True, False, False, False, "미완료"),
        (False, True, True, True, "사용자 보고"),
        (False, True, True, False, "사용자 보고"),
    ],
)
def test_decide_follows_the_plan_row(accuracy, t1, t0, official, verdict):
    got, recovery = e3.decide(accuracy, t1, t0, official=official)
    assert got == verdict
    assert bool(recovery) is (verdict == "복구")
