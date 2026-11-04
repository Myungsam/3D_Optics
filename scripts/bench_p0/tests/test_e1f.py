"""Tests of ``e1_f_reverse.py`` (lane sheet row p0-e1f, plan lines 402, 759, 780).

Run: ``uv run pytest scripts/bench_p0/tests/test_e1f.py -n 1``. Grids are 256² at most: what a limit says at 512² is
the experiment's. Nothing here pins the failing range of the scan (a mirror on an aberrated focus): that is a finding
about the pipeline, measured on every run, and a fix must not turn these tests red. Nothing asserts on wall-clock speed.
"""

from __future__ import annotations

import json
import math

import e1_f_reverse as e1f
import numpy as np
import pytest
from proto.bridge import BridgeRejected, chief_opl_mm, chief_ray

from tests.data.bench_scenes import LA1131, s_ml

GRID = e1f.COARSE
BFL = e1f.bfl_of(LA1131)
SEED = e1f.Layout(LA1131, 1.0, e1f.SEED_GAP_MM, e1f.SEED_Z0_MM, e1f.SEED_BACK_MM)
CATSEYE = e1f.Layout(LA1131, 1.0, BFL)


# ---- sign (preamble) ------------------------------------------------------------------------------------------------


def test_a_converging_lens_focuses_ahead_and_its_phase_has_the_d18_sign() -> None:
    sign = e1f.sign_test()
    assert sign["focus_s_mm"] == pytest.approx(100.0, abs=0.5)
    assert sign["phase_measured_rad"] > 0.0
    assert sign["phase_measured_rad"] == pytest.approx(sign["phase_expected_rad"], rel=0.01)


def test_a_longer_arm_lowers_arg_m_by_k_times_the_path() -> None:
    """``arg M`` is ``−k·(OPL_a − OPL_b)``: lengthening arm b by λ/4 raises it by π/2, on the real S-ML arms."""
    scene = e1f.resolved(s_ml())
    run = e1f.run_michelson(scene, GRID)
    moved = e1f.run_michelson(e1f.with_part(scene, "M2", position=(0.0, 0.0, 100.0 + e1f.WL_MM / 8.0)), GRID)
    step = float(np.angle(moved.mutual.sum() * np.conj(run.mutual.sum())))
    assert step == pytest.approx(0.5 * math.pi, abs=e1f.LIMIT_STEP_RAD)


# ---- the unfolding ---------------------------------------------------------------------------------------------------


def test_flip_rows_maps_eta_to_minus_eta_on_the_field_grid() -> None:
    n = 8
    y = (np.arange(n) - n // 2).astype(np.float64)
    column = y[:, None]
    flipped = e1f.flip_rows(column)
    assert flipped[1:, 0] == pytest.approx(-y[1:])
    assert flipped[0, 0] == y[0]  # the row without a partner stays


def test_turning_a_lens_flips_sags_and_swaps_media() -> None:
    cross = e1f.crossings(e1f.load_part(e1f.AC_45089))
    back = e1f.turned(cross)
    assert [s.glass_name for s, _ in cross] == ["N-BAF10", "N-SF10", None]
    assert [s.glass_name for s, _ in back] == ["N-SF10", "N-BAF10", None]
    assert [s.curv for s, _ in back] == pytest.approx([-cross[2][0].curv, -cross[1][0].curv, -cross[0][0].curv])
    assert [z for _, z in back] == pytest.approx([0.0, cross[2][1] - cross[1][1], cross[2][1]])
    again = e1f.turned(back)
    assert [s.curv for s, _ in again] == pytest.approx([s.curv for s, _ in cross])
    assert [s.glass_name for s, _ in again] == [s.glass_name for s, _ in cross]


def test_turning_an_asphere_flips_its_polynomial_and_keeps_its_conic() -> None:
    cross = e1f.crossings(e1f.load_part(e1f.AC_AL))
    front = cross[0][0]
    turned_front = e1f.turned(cross)[-1][0]
    assert front.kind == "EVENASPH" and front.parm_dense(3)[1] != 0.0
    assert turned_front.parm_dense(3) == pytest.approx([-v for v in front.parm_dense(3)])
    assert turned_front.conic == front.conic
    assert turned_front.curv == -front.curv


def test_the_hand_written_file_refuses_what_it_does_not_cover() -> None:
    with pytest.raises(ValueError, match="outside"):
        e1f.crossings(e1f.load_part("mirror_fold.zmx"))


def test_the_image_of_a_frame_is_right_handed_and_goes_back() -> None:
    plane = e1f.MirrorPlane((0.0, 0.0, 10.0), e1f.mirror_normal(5.0))
    frame = e1f.translate_z(3.0)
    image = plane.frame_image(frame)
    assert np.linalg.det(image[:3, :3]) == pytest.approx(1.0)
    twice = plane.frame_image(image)
    assert twice[:3, 3] == pytest.approx(frame[:3, 3])
    assert twice[:3, :3] @ np.array([1.0, 0.0, 0.0]) == pytest.approx([1.0, 0.0, 0.0])


@pytest.mark.parametrize("alpha", [0.0, 5.0])
@pytest.mark.parametrize("gap", [e1f.SEED_GAP_MM, BFL])
def test_the_folded_chief_is_the_image_of_the_unfolded_one(gap, alpha) -> None:
    layout = e1f.Layout(LA1131, 1.0, gap, alpha_mrad=alpha)
    folded, unfolded = e1f.folded_path(layout), e1f.unfolded_path(layout)
    assert not isinstance(folded, BridgeRejected), folded
    a, b = chief_ray(folded).pos[:, 0], chief_ray(unfolded).pos[:, 0]
    mirror_row = 3  # object, two faces, mirror, two faces, detector; the unfolded file has no mirror row
    assert a.shape[0] == 7 and b.shape[0] == 6
    for j in range(1, mirror_row):
        assert a[j] == pytest.approx(b[j], abs=e1f.LIMIT_FRAME_MM)
    for j in range(mirror_row + 1, a.shape[0]):
        assert layout.plane.point_image(a[j]) == pytest.approx(b[j - 1], abs=e1f.LIMIT_FRAME_MM)
    assert abs(chief_opl_mm(folded) - chief_opl_mm(unfolded)) <= e1f.LIMIT_OPL_MM


def test_the_bridge_refuses_a_reverse_span_over_a_mirror() -> None:
    system = e1f.load_part("mirror_fold.zmx")
    source = e1f.BenchSource(
        e1f.LaserSource(e1f.WL_UM, (1.0, 1.0), 0.0, (1.0, 1.0)), e1f.frame_at((0, 0, 500.0), z=(0, 0, -1), x=(1, 0, 0))
    )
    path = e1f.build_path_system(
        [e1f.ZmxSpan(system, np.eye(4), "L", reverse=True), e1f.Detector((0.0, 0.0, -50.0), (0.0, 0.0, 1.0))],
        source,
        e1f.OFF,
    )
    assert isinstance(path, BridgeRejected) and path.code == "reverse_mirror"


# ---- independent references ------------------------------------------------------------------------------------------


def test_nbk7_of_the_fixture_is_the_providers() -> None:
    n = e1f.default_glass().indices(e1f.load_part(LA1131), e1f.WL_UM)[1]
    assert e1f.nbk7_index(e1f.WL_UM) == pytest.approx(float(n), abs=1e-12)


def test_abcd_gives_the_lens_values_and_free_space_gives_gouy() -> None:
    lens = e1f.la1131()
    forward = e1f.lens_forward(lens)
    assert -1.0 / forward[1, 0] == pytest.approx(49.99134146693615, abs=1e-9)  # EFL
    assert -forward[0, 0] / forward[1, 0] == pytest.approx(BFL, abs=1e-9)
    z, w0 = 300.0, 1.0
    z_r = math.pi * w0 * w0 / e1f.WL_MM
    assert np.angle(e1f.on_axis_factor(e1f.free_space(z), w0)) == pytest.approx(math.atan(z / z_r), abs=1e-12)
    assert e1f.beam_radius_abcd(e1f.free_space(z), w0) == pytest.approx(w0 * math.hypot(1.0, z / z_r), abs=1e-12)


def test_a_cats_eye_on_its_focus_is_minus_one_with_pi_of_gouy() -> None:
    m = e1f.double_pass_abcd(e1f.la1131(), e1f.Z0_MM, BFL, e1f.BACK_MM)
    assert m[0, 0] == pytest.approx(-1.0, abs=1e-9)
    assert m[1, 0] == pytest.approx(0.0, abs=1e-12)
    assert abs(float(e1f.wrap(np.angle(e1f.on_axis_factor(m, 8.0)) - math.pi))) <= 0.1


def test_the_ray_kernel_is_the_tracer_on_both_systems() -> None:
    rows = e1f.kernel_vs_trace(CATSEYE, (0.5, 1.0, 2.0, 3.0))
    assert max(rows.values()) <= 1e-9, rows


def test_the_ray_kernel_is_abcd_near_the_axis() -> None:
    lens = e1f.la1131()
    h = np.array([1e-4])
    y, opl = e1f.double_pass_rays(h, lens, e1f.Z0_MM, 30.0, e1f.BACK_MM)
    m = e1f.double_pass_abcd(lens, e1f.Z0_MM, 30.0, e1f.BACK_MM)
    assert y[0] / h[0] == pytest.approx(m[0, 0], abs=1e-6)
    axis = e1f.double_pass_rays(np.array([0.0]), lens, e1f.Z0_MM, 30.0, e1f.BACK_MM)[1][0]
    expected = e1f.Z0_MM + lens.n * lens.thickness + 60.0 + lens.n * lens.thickness + e1f.BACK_MM
    assert axis == pytest.approx(expected, abs=1e-9)
    assert abs(opl[0] - axis) < 1e-3


def test_v_ray_reproduces_the_scenes_pinned_number_and_the_plans_defect() -> None:
    scene = e1f.resolved(s_ml())
    det = e1f.compose_detector(scene)
    assert e1f.ray_maps(det, e1f.la1131(), 1.0, BFL).v == pytest.approx(scene.targets["v_ray"], abs=1e-3)
    assert e1f.ray_maps(det, e1f.la1131(), 1.0, e1f.NOMINAL_BFL_MM).v == pytest.approx(0.96, abs=0.01)


def test_the_reference_agrees_with_abcd_and_rays_on_its_own() -> None:
    row = e1f.reference_checks(CATSEYE, GRID)
    assert row["power_vs_input"] == pytest.approx(1.0, abs=1e-3)
    assert row["w_second_moment_mm"] == pytest.approx(row["w_abcd_mm"], rel=0.01)
    assert row["gauss_abcd_rel_i"] <= e1f.LIMIT_I
    assert row["rays_rel_i"] <= e1f.LIMIT_I
    assert row["convergence_rel_i"] <= e1f.LIMIT_I


# ---- the row ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("layout", [SEED, CATSEYE], ids=["seed", "catseye"])
def test_the_row_round_trip_holds_on_a_coarse_grid(layout) -> None:
    row = e1f.round_trip(layout, GRID, planes=True)
    assert "rejected" not in row, row
    assert row["rel_i_worst"] <= e1f.LIMIT_I and row["power_dev_worst"] <= e1f.LIMIT_P
    assert row["frame_err_mm"] <= e1f.LIMIT_FRAME_MM and row["opl_err_mm"] <= e1f.LIMIT_OPL_MM
    assert all(p["frame_err_mm"] <= e1f.LIMIT_FRAME_MM for p in row["planes"].values())
    assert set(row["planes"]) == {"before_mirror", "after_mirror", "before_reentry", "in_glass", "past_exit"}


def test_before_the_mirror_nothing_is_reflected_yet() -> None:
    row = e1f.round_trip(SEED, GRID, planes=True)
    assert row["planes"]["before_mirror"]["rel_c"] <= 1e-3
    assert row["planes"]["before_mirror"]["frame_err_mm"] <= e1f.LIMIT_FRAME_MM


def test_the_reverse_span_alone_matches_its_forward_copy() -> None:
    row = e1f.reverse_alone(e1f.Layout(LA1131, 1.0, 0.0, 30.0, 40.0), GRID)
    assert "rejected" not in row, row
    assert row["rel_i_worst"] <= e1f.LIMIT_I
    assert row["opl_err_mm"] <= e1f.LIMIT_OPL_MM


def test_s_ml_holds_v_phase_and_piston_on_a_coarse_grid() -> None:
    row = e1f.michelson_row(e1f.resolved(s_ml()), GRID, "S-ML")
    assert "rejected" not in row, row
    assert row["v_dev"] <= e1f.LIMIT_V
    assert row["phase_rms_rad"] <= e1f.LIMIT_PHASE_RAD
    assert row["piston_err_rad"] <= e1f.LIMIT_PISTON_RAD
    assert row["power_dev"] <= e1f.LIMIT_P
    assert row["four_step_v_dev"] <= 1e-9
    assert row["four_step_phase_err_rad"] <= 1e-6
    assert row["four_step_pixel_err_rad"] <= 1e-3
    assert row["arm_vs_unfolded"]["rel_i"] <= e1f.LIMIT_I


def test_four_real_mirror_positions_give_the_same_v_and_phase() -> None:
    row = e1f.four_step_by_moving_m2(GRID)
    assert row["v_dev"] <= e1f.LIMIT_V
    assert row["phase_err_rad"] <= e1f.LIMIT_STEP_RAD


def test_a_cats_eye_inverts_a_decentred_beam() -> None:
    row = e1f.catseye_decentred(GRID)
    assert row["v_dev"] <= e1f.LIMIT_V
    assert row["v_analytic"] == pytest.approx(math.exp(-2.0 * 0.34))


def test_a_tilted_cats_eye_shifts_the_beam_and_makes_no_fringes() -> None:
    row = e1f.catseye_tilted(GRID)
    assert row["v_dev"] <= e1f.LIMIT_V
    assert row["shift_err_mm"] <= 0.01
    assert row["fringes_across_2w"] <= e1f.FRINGE_FREE
    assert row["fringes_if_plain_mirror"] > 30.0


def test_fringes_from_the_intensity_map_give_the_same_v() -> None:
    row = e1f.fringes_with_m2_tilted(GRID)
    assert row["period_dev"] <= 0.005
    assert row["n_fringes"] >= 5.0
    assert row["method"] == "fft_peak"
    assert row["v_area"] == pytest.approx(0.9988, rel=e1f.LIMIT_V)


# ---- estimators can fail ---------------------------------------------------------------------------------------------


def test_every_negative_control_fires() -> None:
    controls = e1f.negative_controls(BFL, GRID)
    assert len(controls) >= 15
    assert [(c["name"], c["observed"]) for c in controls if not c["ok"]] == []


def test_the_comparison_sees_a_missing_flip_only_on_a_decentred_beam() -> None:
    round_arm, round_reference = e1f.run_pair(SEED, GRID, "ray", None)
    assert e1f.compare_fields(round_arm.field_path, round_reference.field_path, reflected=False)["rel_i"] <= e1f.LIMIT_I
    arm, reference = e1f.run_pair(SEED, GRID, "ray", e1f.DECENTRE)
    assert e1f.compare_fields(arm.field_path, reference.field_path)["rel_i"] <= e1f.LIMIT_I
    assert e1f.compare_fields(arm.field_path, reference.field_path, reflected=False)["rel_i"] > 0.1


def test_scan_table_counts_failures_and_silent_ones() -> None:
    plain = {"w_mm": 1.0, "warnings_reference": []}
    rows = [
        {**plain, "gap_mm": BFL, "rel_i": 0.5, "power_dev": 0.1, "fails": True, "silent": True},
        {**plain, "gap_mm": 20.0, "rel_i": 1e-6, "power_dev": 0.0, "fails": False, "silent": False},
        {**plain, "gap_mm": BFL + 1.0, "rel_i": 1e-3, "power_dev": 0.2, "fails": True, "silent": False},
        {
            **plain,
            "gap_mm": 100.0,
            "rel_i": 0.9,
            "power_dev": 0.0,
            "fails": True,
            "silent": False,
            "rejected": "pipeline",
        },
        {
            **plain,
            "gap_mm": 80.0,
            "rel_i": 0.7,
            "power_dev": 0.3,
            "fails": True,
            "silent": False,
            "warnings_reference": ["nyquist"],
        },
    ]
    row = e1f._scan_table(rows, BFL)["1"]
    assert row["cases"] == 4 and row["failed_near"] == 2 and row["failed_far"] == 1 and row["silent"] == 1
    assert row["near_rel_i"] == 0.5 and row["near_power_dev"] == 0.2 and row["far_rel_i"] == 0.9
    assert row["rejected"] == 1
    assert row["reference_warned"] == 1 and row["reference_warned_failed"] == 1  # its 0.7 is in no worst value
    assert row["worst_silent_rel_i"] == 0.5


def test_the_phase_against_the_rays_is_small_on_the_reference_and_sees_a_planted_defocus() -> None:
    field = e1f.run_arm(e1f.unfolded_path(CATSEYE), GRID).field_path
    assert e1f.phase_vs_rays(field, CATSEYE) <= 0.05
    ny, nx = field.u.shape
    x = (np.arange(nx) - nx // 2) * field.dx
    y = (np.arange(ny) - ny // 2) * field.dy
    defocus = np.exp(1j * math.pi * (x[None, :] ** 2 + y[:, None] ** 2))  # half a wave at r = w = 1 mm
    planted = e1f.replace(field, u=(np.asarray(field.u) * defocus).astype(np.complex64))
    assert e1f.phase_vs_rays(planted, CATSEYE) > e1f.LIMIT_PHASE_RAD
    assert e1f.phase_vs_rays(field, e1f.Layout(LA1131, 1.0, BFL, alpha_mrad=1.0)) is None  # round beams only


def test_the_route_fit_diagnostic_reads_the_mirror_and_leaves_no_patch_behind() -> None:
    row = e1f.route_fit_diagnostics(1.0, GRID)
    assert row["at_mirror"][0]["routed"] is False  # w0 = 1 stays below M2_ROUTE_MIN: the row's case never gets there
    assert row["as_is"]["rel_i"] == pytest.approx(row["fit_off"]["rel_i"], abs=1e-9)
    assert e1f.pipeline_module._Build._route_fit.__name__ == "_route_fit"


def test_loud_means_a_warning_that_says_the_number_may_be_wrong() -> None:
    assert e1f.loud(["fresnel_invalid", "energy_loss"])
    assert e1f.loud(["nyquist"])
    assert not e1f.loud(["fresnel_invalid", "grid_promoted"])


# ---- the result ------------------------------------------------------------------------------------------------------


def test_main_writes_a_valid_quick_result(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPTRAY_BENCH_QUICK", "1")
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("OPTRAY_BENCH_CKPT_DIR", str(tmp_path))
    e1f.main(("--fresh",))
    result = json.loads((tmp_path / "E1f.json").read_text(encoding="utf-8"))
    assert result["exp"] == "E1f"
    assert result["params"]["row_passed"] is True  # 128² here: the range's verdict is the experiment's
    assert all(c["ok"] for c in result["negative_controls"]), result["negative_controls"]
    assert result["checked_range"]["not_checked"]
    assert result["notes_ko"]
    detail = json.loads((tmp_path / "E1f.detail.json").read_text(encoding="utf-8"))
    assert {"scan", "references", "reverse_alone", "route_fit", "ml_widths", "grid_dependence"} <= set(detail)
    assert "verdict" in capsys.readouterr().out


def test_a_spent_budget_stops_between_cases_and_the_next_run_goes_on(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPTRAY_BENCH_QUICK", "1")
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("OPTRAY_BENCH_CKPT_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as stopped:
        e1f.main(("--fresh", "--budget-s", "0"))
    assert stopped.value.code == e1f.EXIT_OUT_OF_BUDGET
    assert not (tmp_path / "E1f.json").exists()
    assert "budget used" in capsys.readouterr().out
