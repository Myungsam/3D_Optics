"""Tests of ``e3_preview.py`` (lane sheet row p0-preview; plan line 291, row at line 407).

Run: ``uv run pytest scripts/bench_p0/tests/test_e3.py -n 1``. The T1 and T0 here are the code the experiment times, on
the scene grids. Nothing asserts on wall-clock speed: that is the experiment's, under ``common.timed_section``.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace

import common
import e3_preview as e3
import numpy as np
import pytest
from numpy.polynomial import chebyshev
from proto import compose as cp
from proto import metrics as mt
from proto import paraxial_patch
from proto import sampling as sp
from proto.bridge import BridgeRejected, chief_opl_mm
from proto.scene_path import arm_path, resolved

from optray.wave import fft as wfft
from tests.data.bench_scenes import (
    d_for_u_um,
    delta_t_for_opd_mm,
    e1g_pair,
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


def test_s_li_arms_carry_one_emitter_brightness():
    """The defect p0-e2-extra found in the job: the arms enter 150 and 250 mm from the emitter, ``point_field`` sets
    each plane's peak to 1, and the arms' power then differs by (250/150)², so balanced S-LI read V = 0.882."""
    scene = resolved(s_li())
    preview = e3.preview_t1(scene)
    ia, ib = preview.arm_intensity
    assert float(ib.sum()) / float(ia.sum()) == pytest.approx(1.0, abs=1e-3)
    assert mt.v_mutual(preview.mutual, ia, ib) == pytest.approx(1.0, abs=2e-3)


def test_t1_arm_powers_follow_t0_where_the_arms_enter_on_different_planes():
    """T0 has one reference plane for every arm by construction, so it is the referee, arm by arm, in absolute power."""
    scene = resolved(e3.s_li_defocused())
    t0, t1 = e3.preview_t0(scene), e3.preview_t1(scene)
    assert isinstance(t0, e3.Preview)
    for arm in (0, 1):
        assert float(t1.arm_intensity[arm].sum()) == pytest.approx(float(t0.arm_intensity[arm].sum()), rel=0.01)
    assert e3.phase_compare(t0, t1)["phase_rms_waves"] <= 0.02


def test_negative_control_each_plane_at_peak_one_restores_the_defect():
    scene = resolved(s_li())
    planted = e3.preview_t1(scene, defects=e3.Defects(per_plane_peak=True))
    ia, ib = planted.arm_intensity
    assert float(ib.sum()) / float(ia.sum()) == pytest.approx((250.0 / 150.0) ** 2, rel=1e-3)
    assert mt.v_mutual(planted.mutual, ia, ib) == pytest.approx(2.0 * (5.0 / 3.0) / (1.0 + (5.0 / 3.0) ** 2), abs=1e-3)


def test_the_arm_scale_touches_nothing_where_the_arms_share_a_plane():
    """Every scene with a collimator first, and a laser: the scale is exactly 1, so their bits are as before."""
    for scene0 in (s_t(2.0), s_mich_l(1.0)):
        scene = resolved(scene0)
        for arm in _arms(scene):
            path = e3.bridged(scene, arm)
            assert e3.emitter_scale(path, e3.t1_build(scene, path)) == 1.0
    scene = resolved(s_t(2.0))
    assert np.array_equal(
        e3.preview_t1(scene).intensity, e3.preview_t1(scene, defects=e3.Defects(per_plane_peak=True)).intensity
    )


def test_s_li_arms_keep_their_power_and_focus_on_the_image_plane():
    """The job's other S-LI defect, a sphere from the wrong distance, defocuses and loses power; T1 shows neither."""
    row = e3.check_s_li()
    assert [arm["r0_mm"] for arm in row["arms"]] == [150.0, 250.0]
    for arm in row["arms"]:
        assert arm["p_out_over_p_in"] == pytest.approx(1.0, abs=1e-3)
    for w in row["spot_w_um"]:
        assert w == pytest.approx(row["w_local_target_um"], rel=0.05)


def test_the_scale_is_exactly_one_on_every_other_timed_case():
    """What lets ``--s-li`` keep the other numbers: a plane-only check, so it holds without building anything."""
    scales = e3.scale_on_timed_cases()
    assert set(scales) == {label for label, _ in e3.TIMED_CASES}
    assert all(value == 1.0 for rows in scales.values() for value in rows)


def _copy_stored(tmp_path, monkeypatch) -> None:
    """The results folder a copy of E3's, as a run that is not official: only the drain may rewrite an official one."""
    shutil.copy(common.RESULTS / "E3.detail.json", tmp_path / "E3.detail.json")
    stored = json.loads((common.RESULTS / "E3.json").read_text(encoding="utf-8"))
    stored["timing"]["official"] = False
    stored["verdict"] = "미완료"  # what these numbers read when not official: S-LI is over the limit
    (tmp_path / "E3.json").write_text(json.dumps(stored, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))


def test_s_li_update_changes_s_li_only_and_says_where_the_rest_came_from(tmp_path, monkeypatch):
    _copy_stored(tmp_path, monkeypatch)
    before = common.read_result("E3")
    keep = before["params"].get("full_run_commit") or before["env"]["git_commit"]
    e3.update_s_li()
    after = common.read_result("E3")
    assert after["params"]["full_run_commit"] == keep
    assert after["timing"] == before["timing"]
    assert after["verdict"] == before["verdict"]
    old_rows = {(c["name"], c["case"]): c["value"] for c in before["criteria"] if "S-LI 균형" not in c["name"]}
    new_rows = {(c["name"], c["case"]): c["value"] for c in after["criteria"] if "S-LI 균형" not in c["name"]}
    assert new_rows == old_rows
    s_li_row = next(c for c in after["criteria"] if "S-LI 균형" in c["name"])
    assert s_li_row["passed"]
    assert sum(c["name"] == e3.S_LI_CONTROL for c in after["negative_controls"]) == 1
    assert any(keep in note for note in after["notes_ko"])
    assert after["params"]["accuracy"]["s_s"] == before["params"]["accuracy"]["s_s"]
    e3.update_s_li()  # a second time: still one control, still the full run's commit
    again = common.read_result("E3")
    assert again["params"]["full_run_commit"] == keep
    assert sum(c["name"] == e3.S_LI_CONTROL for c in again["negative_controls"]) == 1


def _stored_full_run(tmp_path, monkeypatch, *, official):
    """``main`` over stored numbers, nothing timed: the results folder a copy, ``run_timing`` handing back the table."""
    _copy_stored(tmp_path, monkeypatch)
    e3.update_s_li()  # a drain keeps the accuracy of the E3.json it finds: that one must hold S-LI's check
    stored = common.read_result("E3")
    detail = json.loads((tmp_path / "E3.detail.json").read_text(encoding="utf-8"))
    timing = {
        "table": detail["timing"],
        "warm_t1": stored["timing"]["warm_t1"],
        "calibration_ms": [1.0, 1.0],
        "load_before": None,
        "load_after": None,
        "threads": "시험",
    }
    record = common.TimedRecord(official=official, gpu=False, power={})
    monkeypatch.setattr(e3, "run_timing", lambda cases, runs: (timing, record))
    return stored, detail


def test_main_writes_a_full_run(tmp_path, monkeypatch):
    stored, detail = _stored_full_run(tmp_path, monkeypatch, official=False)
    detail["timing"]["S-LI 결상면"]["T1"]["p95_ms"] = 190.0  # T0 refuses it: over the limit, T0 is no recovery
    monkeypatch.setattr(e3, "run_accuracy", lambda: stored["params"]["accuracy"])
    monkeypatch.setattr(e3, "budget_probe", lambda cases: detail["budget_probe"])
    e3.main([])
    result = common.read_result("E3")
    assert result["verdict"] == "복구"
    assert result["timing"]["adopted"] == "T0"
    assert result["timing"]["t1_worst"] == stored["timing"]["t1_worst"]
    assert "full_run_commit" not in result["params"]
    assert any("S-LI 결상면" in note and "팔 전력비" in note for note in result["notes_ko"])
    assert any("한 팔 렌즈 5° 기움" in note for note in result["notes_ko"])


def test_main_in_the_drain_keeps_the_accuracy_it_finds_and_times_again(tmp_path, monkeypatch):
    """The drain's branch (``run_all.py --timed``), its clock replaced: no dense sum runs, S-LI's criterion comes along,
    and the budget probe stays out."""
    stored, _ = _stored_full_run(tmp_path, monkeypatch, official=True)
    monkeypatch.setenv("OPTRAY_BENCH_OFFICIAL", "1")

    def must_not_run():
        raise AssertionError("the drain keeps the accuracy part")

    monkeypatch.setattr(e3, "run_accuracy", must_not_run)
    e3.main([])
    result = common.read_result("E3")
    assert result["timing"]["official"] is True
    assert result["verdict"] == "사용자 보고"  # S-LI: T0 refuses it, T1 reads 246 ms against 200
    assert result["params"]["accuracy"]["s_s"] == stored["params"]["accuracy"]["s_s"]
    assert any("S-LI 균형" in c["name"] and c["passed"] for c in result["criteria"])
    assert any(stored["env"]["git_commit"] in note for note in result["notes_ko"])


def test_t0_marks_a_beam_past_its_rayleigh_range():
    base = s_mich_l(1.0)
    for w0, rough in ((2.0, False), (0.2, True)):
        scene = resolved(replace(base, source=replace(base.source, w_mm=w0)))
        assert ("대략" in e3.preview_t0(scene).badges) is rough


@pytest.mark.parametrize(
    "factory",
    [e3.tilted_collimator, e3.decentred_collimator, lambda: e1g_pair(5.0), e3.tilted_pair],
    ids=["tilted collimator", "decentred collimator", "decentred one arm", "tilted one arm"],
)
def test_an_oblique_ideal_lens_runs_t1_under_the_patch_and_marks_t0(factory):
    """The default bridge options reject it; both tiers answer, T0 with its badge (plan line 201), and they agree on the
    fringes to far below λ/31 once T0 reads the rays' directions instead of a neighbour ray's OPL."""
    scene = resolved(factory())
    assert isinstance(e3.bridged(scene, _arms(scene)[0]), BridgeRejected) or isinstance(
        e3.bridged(scene, _arms(scene)[1]), BridgeRejected
    )
    t1, t0 = e3.preview_t1(scene), e3.preview_t0(scene)
    assert isinstance(t1, e3.Preview)
    assert "대략" in t0.badges
    assert "대략" not in t1.badges
    assert e3.phase_compare(t0, t1)["phase_rms_waves"] <= 0.01


def test_t1_enters_the_patch_only_for_an_oblique_scene_and_leaves_it_as_found():
    was = paraxial_patch.is_installed()
    seen = []
    real = e3.run_arm

    def spy(*args, **kwargs):
        seen.append(paraxial_patch.is_installed())
        return real(*args, **kwargs)

    e3.run_arm = spy
    try:
        with wfft.fft_threads_scope(1):
            e3.preview_t1(resolved(s_t(2.0)))
            assert seen == [was, was]
            seen.clear()
            e3.preview_t1(resolved(e3.decentred_collimator()))
            assert seen == [True, True]
    finally:
        e3.run_arm = real
    assert paraxial_patch.is_installed() is was


def test_negative_control_the_old_operator_on_an_oblique_lens_is_seen():
    """Without the patch T1's build stops: v1.1's operator leaves the field off the chief, and the next surface says
    so."""
    result = e3.preview_t1(resolved(e1g_pair(5.0)), defects=e3.Defects(no_patch=True))
    assert isinstance(result, e3.Refused)
    assert result.code == "pipeline"


@pytest.mark.parametrize("theta", [5.0, 10.0])
def test_t0_on_a_tilted_lens_follows_the_ray_directions_and_the_planted_opl_does_not(theta):
    """Plan line 201. The rays' own frequency is the referee, no OPL in it: T1 and the real T0 sit on it, and T0 made to
    read a neighbour ray's OPL through the tilted lens does not."""
    scene = resolved(e3.tilted_collimator(theta))
    det = e3.scene_detector(scene)
    t1, t0 = e3.preview_t1(scene), e3.preview_t0(scene)
    planted = e3.preview_t0(scene, defects=e3.Defects(neighbour_opl=True))
    rays = e3.ray_fringe_per_mm(scene, det)
    assert e3.fringe_per_mm(t1, det) == pytest.approx(rays, rel=1e-3)
    assert e3.fringe_per_mm(t0, det) == pytest.approx(rays, rel=1e-3)
    assert abs(e3.fringe_per_mm(planted, det) / rays - 1.0) > 0.01
    assert e3.phase_compare(planted, t1)["phase_rms_waves"] > 1.0 / 31.0


def test_on_axis_t0_keeps_the_rays_opl():
    """The direction fit is for oblique scenes: the same wave on axis, and that scene's clock stays what it was."""
    scene = resolved(s_t(2.0))
    det = e3.scene_detector(scene)
    arm = _arms(scene)[0]
    path = e3.bridged(scene, arm)
    opl, directions = (e3.arm_maps(scene, path, det, e3.T0_RAYS, from_directions=f) for f in (False, True))
    up = e3.Upsample(det)
    g_opl = e3.t0_arm_at(opl, det, up, scene.source.wl_um, 1.0).g_mm
    g_dir = e3.t0_arm_at(directions, det, up, scene.source.wl_um, 1.0).g_mm
    lit = e3.t0_arm_at(opl, det, up, scene.source.wl_um, 1.0).intensity() > 0.1
    assert float(np.abs(g_opl - g_dir)[lit].max()) / (scene.source.wl_um * 1e-3) < 0.01


def test_wavefront_from_directions_recovers_a_known_surface():
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-1.0, 1.0, 2000), rng.uniform(-1.0, 1.0, 2000)
    half = (2.0, 3.0)
    known = np.zeros((5, 5))
    known[1, 0], known[0, 1], known[2, 0], known[1, 1], known[0, 3], known[2, 2] = 3e-3, -2e-3, 1e-3, 4e-4, 2e-4, -1e-4
    slope_x = chebyshev.chebval2d(x, y, chebyshev.chebder(known, axis=0)) / half[0]
    slope_y = chebyshev.chebval2d(x, y, chebyshev.chebder(known, axis=1)) / half[1]
    anchor = (0.2, -0.3)
    table, rms = e3.wavefront_from_directions(x, y, slope_x, slope_y, np.ones(x.size), half, anchor, 0.53)
    assert rms < 1e-9
    assert chebyshev.chebval2d(anchor[0], anchor[1], table) == pytest.approx(0.0, abs=1e-15)
    px, py = rng.uniform(-1.0, 1.0, 200), rng.uniform(-1.0, 1.0, 200)
    expected = chebyshev.chebval2d(px, py, known) - chebyshev.chebval2d(anchor[0], anchor[1], known)
    assert np.allclose(chebyshev.chebval2d(px, py, table), expected, atol=1e-12, rtol=0.0)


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


# --- what the drain times --------------------------------------------------------------------------------------------


def test_s_li_and_the_oblique_lens_are_on_the_timed_list():
    labels = dict(e3.TIMED_CASES)
    assert all(label in labels for label in e3.OBLIQUE_LABELS)
    assert [label for label, _ in e3.T1_ONLY_CASES] == ["S-LI 결상면"]


def test_timing_runs_t1_alone_on_a_scene_t0_refuses():
    cases = [c for c in e3.TIMED_CASES if c[0] == "S-S u=0.5"]
    timing, rec = e3.run_timing(cases, 1)
    assert set(timing["table"]["S-S u=0.5"]) == {"T1", "T0"}
    assert set(timing["table"]["S-LI 결상면"]) == {"T1"}
    assert len(timing["table"]["S-LI 결상면"]["T1"]["samples_ms"]) == 1
    assert rec.official is False
    rows = e3._timing_criteria(timing["table"])
    assert [c.case for c in rows if "S-LI" in c.case] == ["T1 S-LI 결상면"]
    assert "T0는 거부" in next(c.note for c in rows if "S-LI" in c.case)


# --- verdict ----------------------------------------------------------------------------------------------------------


def test_t0_covers_only_if_the_scenes_it_refuses_make_the_limit_on_t1() -> None:
    """S-LI has no T0: T0 refuses it, so its T1 is its only preview. The official run read 246 ms against 200."""

    def rows(*cases: tuple[str, float]) -> list[common.Criterion]:
        return [common.Criterion("미리보기 p95", value, 200.0, "<=", case=case) for case, value in cases]

    assert e3.t0_covers(rows(("T1 S-L", 887.0), ("T0 S-L", 65.0), ("T1 S-LI 결상면", 190.0)))
    assert not e3.t0_covers(rows(("T1 S-L", 887.0), ("T0 S-L", 65.0), ("T1 S-LI 결상면", 246.0)))
    assert not e3.t0_covers(rows(("T1 S-L", 100.0), ("T0 S-L", 201.0), ("T1 S-LI 결상면", 190.0)))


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
