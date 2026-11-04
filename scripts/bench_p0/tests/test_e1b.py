"""Tests of ``e1_b_parity.py`` (lane sheet row p0-e1b, plan lines 205-235, 398).

Run: ``uv run pytest scripts/bench_p0/tests/test_e1b.py -n 1``. Fields are 128², as in the script's quick run; the
experiment itself runs 256² and the range families. Nothing here asserts on wall-clock speed.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import e1_b_parity as e1b
import numpy as np
import pytest
from proto.bridge import BridgeRejected, frame_at, laser_input, pipeline
from proto.compose import Arm as ComposeArm
from proto.compose import Detector, evaluate_arm
from proto.scene_path import arm_path

from optray.contracts.wave_types import Field
from tests.data.bench_scenes import e1b_parity

GRID = e1b.QUICK_GRID
PX = 8.0 / 256.0
FLIP_PX = 2.0 * e1b.OFFSET_MM[1] / PX


# ---- the ray kernel ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "expected"),
    [(1, (0.5, 0.3)), (2, (0.5, -0.3)), (3, (0.5, 0.3))],
)
def test_kernel_lands_where_the_hand_says(n: int, expected: tuple[float, float]) -> None:
    """Worked by hand from the scene's numbers, for both ways of being off axis. n = 2: v = normal × u = −y."""
    scene = e1b_parity(n)
    assert e1b.trace_rays(scene, (0.0, 0.0)).uv[0] == pytest.approx(expected, abs=1e-12)
    assert e1b.trace_rays(e1b.on_vertex(scene), (0.5, 0.3)).uv[0] == pytest.approx(expected, abs=1e-12)


def test_kernel_chief_length_is_the_scene_path() -> None:
    """Off the vertices of the row: 50.3 + 49.7 mm on one mirror, the same 100 mm as on the vertices."""
    assert e1b.trace_rays(e1b_parity(1), (0.0, 0.0)).length[0] == pytest.approx(100.0, abs=1e-12)
    assert e1b.trace_rays(e1b_parity(3), (0.0, 0.0)).length[0] == pytest.approx(200.0, abs=1e-12)


def test_parity_of_the_rays_alternates_with_the_mirror_count() -> None:
    """The detector faces the beam, so no mirror is already −1 (it looks back at the source)."""
    dets = [float(np.linalg.det(e1b.ray_map(e1b.staircase(n)))) for n in range(5)]
    assert dets == pytest.approx([-1.0, 1.0, -1.0, 1.0, -1.0], abs=1e-12)


def test_kernel_sees_a_tilt_turn_the_right_way() -> None:
    """One mirror about x: +y on the source plane stays +z on the bench, so a slope in y reaches v as +, x as +."""
    rays = e1b.trace_rays(e1b.on_vertex(e1b_parity(1)), (0.0, 0.0), (1e-3, 2e-3))
    assert rays.uv[0] == pytest.approx((1e-3 * 100.0, 2e-3 * 100.0), abs=1e-3 * 100.0 * 1e-4)


def test_kernel_clip_uses_the_part_radius() -> None:
    scene = replace(e1b_parity(1), parts=(replace(e1b_parity(1).part("M1"), radius_mm=1.0),))
    alive = e1b.trace_rays(scene, [(0.0, 0.0), (0.0, 2.0)], clip=True).alive
    assert alive.tolist() == [True, False]


@pytest.mark.parametrize("n", [1, 2, 3])
def test_staircase_rebuilds_the_scene_module(n: int) -> None:
    """The families use ``staircase``; the row uses ``e1b_parity``. They must be the same bench."""
    ours, theirs = e1b.staircase(n, radius_mm=15.0), e1b.on_vertex(e1b_parity(n))
    for a, b in zip(ours.parts, theirs.parts, strict=True):
        assert np.asarray(a.position) == pytest.approx(np.asarray(b.position), abs=1e-12)
        assert np.asarray(a.normal) == pytest.approx(np.asarray(b.normal), abs=1e-12)
        assert a.radius_mm == b.radius_mm
    assert np.asarray(ours.detector.position) == pytest.approx(np.asarray(theirs.detector.position), abs=1e-12)
    assert np.asarray(ours.detector.normal) == pytest.approx(np.asarray(theirs.detector.normal), abs=1e-12)
    assert np.asarray(ours.detector.u_axis) == pytest.approx(np.asarray(theirs.detector.u_axis), abs=1e-12)
    assert ours.arms[0].path == theirs.arms[0].path
    assert ours.source == theirs.source


def test_frame_by_rule_is_right_handed_and_on_the_chief() -> None:
    scene = e1b.chain_scene(e1b.TWIST_NORMALS, [50.0] * 4)
    frame = e1b.frame_by_rule(scene)
    assert np.linalg.det(frame) == pytest.approx(1.0, abs=1e-12)
    assert frame.T @ frame == pytest.approx(np.eye(3), abs=1e-12)
    chief = e1b.trace_rays(scene, (0.0, 0.0))
    assert frame[:, 2] == pytest.approx(chief.direction[0], abs=1e-12)


def test_mirror_image_axes_turn_left_handed_on_odd_counts() -> None:
    """One 45° mirror about x: x stays, y → +Z, z → +Y, so the rule's y′ = z′ × x′ is −Z, opposite to the image of y."""
    image = e1b.mirror_image_axes(e1b_parity(1))
    assert image == pytest.approx(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]), abs=1e-12)
    assert np.linalg.det(image) == pytest.approx(-1.0, abs=1e-12)
    assert np.linalg.det(e1b.mirror_image_axes(e1b_parity(2))) == pytest.approx(1.0, abs=1e-12)
    assert e1b.frame_by_rule(e1b_parity(1))[:, 1] == pytest.approx((0.0, 0.0, -1.0), abs=1e-12)


def test_posed_scene_moves_nothing_on_the_detector() -> None:
    scene = e1b_parity(3)
    moved = e1b.posed(scene, e1b.GENERAL_POSE)
    assert e1b.trace_rays(moved, (0.2, -0.4)).uv[0] == pytest.approx(e1b.trace_rays(scene, (0.2, -0.4)).uv[0], abs=1e-9)


# ---- the estimator, without the bridge ------------------------------------------------------------------------------


def _synthetic(xc: float, yc: float, frame: np.ndarray) -> Field:
    n = 256
    d = 6.0 / n
    axis = (np.arange(n) - n // 2) * d
    u = np.exp(-((axis[None, :] - xc) ** 2) - (axis[:, None] - yc) ** 2).astype(np.complex64)
    return Field(u, d, d, 0.6328, 1.0, 0.0, "plane", None, None, e1b.as_frame(frame))


def _detector(position, normal, u_axis, half: float = 4.0, n_px: int = 256) -> Detector:
    pitch = 2.0 * half / n_px
    return Detector(e1b.as_frame(frame_at(position, normal, u_axis)), n_px, n_px, pitch, pitch)


def test_centroid_of_a_synthetic_field_on_a_facing_detector() -> None:
    """Frame x, y, z = X, Y, Z. A detector facing back along −z with u = X has v = (−Z) × X = −Y, so v reads −y."""
    field = _synthetic(0.5, 0.3, frame_at((0.0, 0.0, 0.0)))
    det = _detector((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    at = evaluate_arm(ComposeArm(field, 0.0), det)
    assert e1b.centroid(at.intensity(), det) == pytest.approx((0.5, -0.3), abs=1e-6)


def test_second_moments_of_a_synthetic_field() -> None:
    field = _synthetic(0.0, 0.0, frame_at((0.0, 0.0, 0.0)))
    det = _detector((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    at = evaluate_arm(ComposeArm(field, 0.0), det)
    # |u|² = exp(−2 r²/w²) with w = 1: variance w²/4 per axis
    assert e1b.second_moments(at.intensity(), det) == pytest.approx(np.diag([0.25, 0.25]), abs=1e-4)


def test_phase_slope_reads_a_ramp_with_the_sign_d18_gives() -> None:
    """A ray with direction cosine +a on x has OPL +a·x, phase −k0·a·x."""
    a = 1e-3
    n = 256
    d = 6.0 / n
    axis = (np.arange(n) - n // 2) * d
    k0 = 2.0 * math.pi / (0.6328e-3)
    u = (np.exp(-(axis[None, :] ** 2) - axis[:, None] ** 2) * e1b.opl_phase(a * axis[None, :], k0)).astype(np.complex64)
    field = Field(u, d, d, 0.6328, 1.0, 0.0, "plane", None, None, e1b.as_frame(frame_at((0.0, 0.0, 0.0))))
    det = _detector((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    su, sv = e1b.phase_slope(evaluate_arm(ComposeArm(field, 0.0), det), det)
    assert su / k0 == pytest.approx(-a, abs=1e-7)
    assert sv / k0 == pytest.approx(0.0, abs=1e-7)


# ---- the input ------------------------------------------------------------------------------------------------------


def test_beam_input_at_rest_is_the_bridge_laser_input() -> None:
    path = arm_path(e1b.on_vertex(e1b_parity(1)), 0)
    plane = pipeline(path, GRID, "ray").input_plane(False)
    ours, pilot = e1b.beam_input(path, plane, e1b.Beam())
    theirs, pilot_theirs = laser_input(path, plane)
    assert np.max(np.abs(np.asarray(ours.u) - np.asarray(theirs.u))) <= 2e-7
    assert ours.representation == theirs.representation
    assert ours.frame == theirs.frame
    assert np.array_equal(pilot.Q, pilot_theirs.Q)


def test_beam_input_moves_the_peak_along_the_source_frame() -> None:
    path = arm_path(e1b.on_vertex(e1b_parity(1)), 0)
    plane = pipeline(path, GRID, "ray").input_plane(False)
    field, _ = e1b.beam_input(path, plane, e1b.Beam(e1b.OFFSET_MM))
    x, y = e1b.plane_axes(plane)
    power = np.abs(np.asarray(field.u)) ** 2
    assert float(power.sum(axis=0) @ x) / float(power.sum()) == pytest.approx(0.5, abs=1e-4)
    assert float(power.sum(axis=1) @ y) / float(power.sum()) == pytest.approx(0.3, abs=1e-4)


def test_a_plane_off_the_waist_is_refused() -> None:
    """``beam_input`` writes a waist. A source nearer than 10 mm starts the input plane before it (``pipeline.py``)."""
    scene = e1b.chain_scene([(0.0, 1.0, -1.0)], [5.0, 50.0], start=(0.0, 0.0, -5.0))
    path = arm_path(scene, 0)
    assert not isinstance(path, BridgeRejected)
    plane = pipeline(path, GRID, "ray").input_plane(False)
    with pytest.raises(ValueError, match="not the waist"):
        e1b.beam_input(path, plane, e1b.Beam())


# ---- the row --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", e1b.ROW_MODELS)
@pytest.mark.parametrize("n", e1b.MIRROR_COUNTS)
@pytest.mark.parametrize("reading", list(e1b.READINGS))
def test_row_centroid_meets_the_limit(n: int, model: str, reading: str) -> None:
    scene, beam = e1b.reading_scene(n, reading)
    record = e1b.measure("", scene, model, beam, grid=GRID)
    assert record["err_px"] <= e1b.LIMIT_PX, record
    assert record["gap_mm"] <= e1b.LIMIT_GAP_MM
    assert record["origin_vs_kernel_mm"] <= 1e-9
    assert record["opl_vs_kernel_mm"] <= 1e-9
    assert record["axes_vs_rule"] <= 1e-12


@pytest.mark.parametrize("model", e1b.ROW_MODELS)
def test_measured_parity_alternates_like_the_rays(model: str) -> None:
    rows = e1b.measure_parity(GRID, (model,))
    assert [r["n"] for r in rows] == list(e1b.MIRROR_COUNTS)
    assert [round(r["det"]) for r in rows] == [1, -1, 1]
    assert all(r["det_product"] >= e1b.LIMIT_DET_PRODUCT for r in rows)
    assert all(r["map_err"] <= 0.01 for r in rows)


@pytest.mark.parametrize("n", e1b.MIRROR_COUNTS)
def test_the_f_picks_the_rays_map(n: int) -> None:
    row = e1b.image_row(n, "thin", GRID)
    assert row["best_map"] == row["rays_map"]
    assert row["best_rel_l2"] <= e1b.LIMIT_IMAGE_REL_L2
    assert row["next_rel_l2"] >= 0.5


def test_the_f_has_no_symmetry_the_estimator_could_hide_in() -> None:
    """Every other flip and quarter turn of the analytic F is far from it. Otherwise "best map" could not tell them."""
    axis = (np.arange(256) - 128) * PX
    x, y = np.meshgrid(axis, axis)
    k0 = 2.0 * math.pi / 0.6328e-3
    reference = np.abs(e1b.lobes_analytic(x, y, 100.0, k0)) ** 2
    distances = []
    for m in e1b._signed_quarter_turns():
        moved = np.abs(e1b.lobes_analytic(m[0, 0] * x + m[1, 0] * y, m[0, 1] * x + m[1, 1] * y, 100.0, k0)) ** 2
        distances.append(float(np.linalg.norm(moved - reference) / np.linalg.norm(reference)))
    assert sorted(distances)[0] == pytest.approx(0.0, abs=1e-12)
    assert sorted(distances)[1] >= 0.5


# ---- planted defects ------------------------------------------------------------------------------------------------


def _flip(xi, eta):
    return xi, -eta


@pytest.mark.parametrize("n", e1b.MIRROR_COUNTS)
def test_a_flip_in_the_compose_frame_shows_in_the_field_offset_reading(n: int) -> None:
    scene, beam = e1b.reading_scene(n, "offset")
    with e1b.planted_coordinates(_flip):
        record = e1b.measure("", scene, "thin", beam, grid=GRID)
    assert record["err_px"] == pytest.approx(FLIP_PX, abs=0.1)


@pytest.mark.parametrize("n", e1b.MIRROR_COUNTS)
def test_the_same_flip_does_not_show_in_the_scene_reading(n: int) -> None:
    """Why the row needs more than its scene: a centred Gaussian's centroid does not see the frame's handedness."""
    scene, beam = e1b.reading_scene(n, "scene")
    with e1b.planted_coordinates(_flip):
        record = e1b.measure("", scene, "thin", beam, grid=GRID)
    assert record["err_px"] < e1b.LIMIT_PX


@pytest.mark.parametrize("model", e1b.ROW_MODELS)
def test_an_array_flip_shows_on_odd_counts_and_cancels_on_even(model: str) -> None:
    errors = {}
    with e1b.planted_array_flip():
        for n in e1b.MIRROR_COUNTS:
            scene, beam = e1b.reading_scene(n, "offset")
            errors[n] = e1b.measure("", scene, model, beam, grid=GRID)["err_px"]
    assert errors[1] == pytest.approx(FLIP_PX, abs=0.1)
    assert errors[3] == pytest.approx(FLIP_PX, abs=0.1)
    assert errors[2] < e1b.LIMIT_PX


def test_a_planted_flip_is_gone_after_its_context() -> None:
    scene, beam = e1b.reading_scene(1, "offset")
    with e1b.planted_array_flip():
        flipped = e1b.measure("", scene, "thin", beam, grid=GRID)["err_px"]
    assert flipped > e1b.LIMIT_PX
    assert e1b.measure("", scene, "thin", beam, grid=GRID)["err_px"] <= e1b.LIMIT_PX


def test_an_origin_shift_reads_as_itself_around_the_limit() -> None:
    assert e1b.origin_shift_error(0.2, "thin", GRID) == pytest.approx(0.2, abs=0.01)
    assert e1b.origin_shift_error(0.05, "thin", GRID) == pytest.approx(0.05, abs=0.01)


def test_sign_of_opl_phase_a_converging_lens_focuses_ahead() -> None:
    """Preamble's sign test on the only phase this script makes."""
    result = e1b.sign_test(e1b.SIGN_TEST_F_MM)
    assert result["focus_mm"] == pytest.approx(100.0, abs=e1b.SIGN_TEST_TOL_MM)
    # the waist of a 1 mm beam behind f = 100 mm at 0.6328 µm: λf/(π·w0) = 20.14 µm
    assert result["w_min_mm"] == pytest.approx(0.6328e-3 * 100.0 / math.pi, rel=0.02)


def test_sign_of_opl_phase_a_diverging_lens_does_not() -> None:
    result = e1b.sign_test(-e1b.SIGN_TEST_F_MM)
    assert result["focus_mm"] is None or result["focus_mm"] < 0.0
    assert result["w_min_mm"] > 1.0


# ---- ranges with a known answer -------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", e1b.ROW_MODELS)
def test_a_tilted_beam_walks_and_its_phase_says_so(model: str) -> None:
    """Parity of direction as well as of position, through three mirrors."""
    record = e1b.measure(
        "", e1b.on_vertex(e1b_parity(3)), model, e1b.Beam(e1b.OFFSET_MM, (1e-3, 6e-4)), grid=GRID, slope=True
    )
    assert record["err_px"] <= e1b.LIMIT_PX
    assert record["ray_mm"] == pytest.approx((0.5 + 0.2, 0.3 + 0.12), abs=1e-3)
    assert record["slope_err_rad"] <= 1e-6


@pytest.mark.parametrize("model", e1b.ROW_MODELS)
def test_replay_of_an_off_centre_input_keeps_the_parity(model: str) -> None:
    scene, beam = e1b.reading_scene(1, "offset")
    assert e1b.measure("", scene, model, beam, grid=GRID, route="replay")["err_px"] <= e1b.LIMIT_PX


def test_the_two_michelson_arms_land_on_one_point() -> None:
    scene = e1b.michelson_scene()
    a = e1b.measure("", scene, "thin", e1b.Beam(e1b.OFFSET_MM), grid=GRID, arm=0)
    b = e1b.measure("", scene, "thin", e1b.Beam(e1b.OFFSET_MM), grid=GRID, arm=1)
    assert a["ray_mm"] == pytest.approx(b["ray_mm"], abs=1e-12)
    assert a["err_px"] <= e1b.LIMIT_PX and b["err_px"] <= e1b.LIMIT_PX


def test_rays_through_a_tilted_detector_stay_on_the_beam_axis() -> None:
    """Tilt about v stretches u by 1/cos θ; the chief stays on the pivot, so an off-axis hit moves out by that much."""
    scene = e1b.with_detector(e1b.on_vertex(e1b_parity(1)), tilt_deg=30.0, tilt_about_v=True)
    uv = e1b.trace_rays(scene, e1b.OFFSET_MM).uv[0]
    assert uv == pytest.approx((0.5 / math.cos(math.radians(30.0)), 0.3), abs=1e-12)


def test_clip_reference_moves_toward_the_mirror_centre() -> None:
    """The beam sits at +x of a small mirror, so the rim takes more of its +x side."""
    base = e1b.on_vertex(e1b_parity(1))
    scene = replace(base, parts=(replace(base.part("M1"), radius_mm=1.5),))
    reference = e1b.clip_reference(scene, e1b.Beam(e1b.OFFSET_MM))
    assert 0.0 < reference["kept"] < 1.0
    assert reference["uv"][0] < e1b.OFFSET_MM[0]


def test_clip_reference_without_a_rim_is_the_ray() -> None:
    scene = e1b.on_vertex(e1b_parity(1))
    reference = e1b.clip_reference(scene, e1b.Beam(e1b.OFFSET_MM))
    assert reference["kept"] == pytest.approx(1.0, abs=1e-12)
    assert reference["uv"] == pytest.approx(e1b.OFFSET_MM, abs=1e-9)


@pytest.mark.parametrize("model", e1b.ROW_MODELS)
def test_a_tilted_detector_inside_the_rayleigh_range_takes_the_zeta_route(model: str) -> None:
    """Otherwise the row's "compose frame" would never have run this branch of ``evaluate_arm``."""
    scene = e1b.with_detector(e1b.near_waist_scene(1), tilt_deg=30.0, tilt_about_v=True)
    record = e1b.measure("", scene, model, e1b.Beam((0.1, 0.06)), grid=GRID)
    assert record["zeta_segments"] > 0
    assert record["representation"] == "plane"
    assert record["det_pitch_mm"] == pytest.approx(8.0 / 1024.0)
    assert record["err_px"] <= e1b.LIMIT_PX


def test_window_margin_table_crosses_the_limit_where_the_tail_is_cut() -> None:
    """Tail cut at margin a: the centroid moves by (w/2)·φ(2a/w). From 2.5 w (the row) to 1 w it grows past the limit"""
    rows = [r for r in e1b.measure_window_margin(GRID) if r["model"] == "thin"]
    errors = [r["err_px"] for r in rows]
    assert [r["margin_w"] for r in rows] == sorted((r["margin_w"] for r in rows), reverse=True)
    assert errors == sorted(errors)
    assert errors[0] <= e1b.LIMIT_PX < errors[-1]


def test_random_scenes_are_reproducible_and_stay_on_the_detector() -> None:
    first = [e1b.random_scene(np.random.default_rng(e1b.RANDOM_SEED)) for _ in range(2)]
    assert first[0][0] == first[1][0] and first[0][1] == first[1][1]
    rng = np.random.default_rng(e1b.RANDOM_SEED)
    for _ in range(e1b.RANDOM_DRAWS):
        scene, beam, _ = e1b.random_scene(rng)
        hit = e1b.trace_rays(scene, beam.offset_mm, beam.cosines).uv[0]
        assert max(abs(hit)) <= scene.detector.half_width_mm - 2.0


# ---- the result -----------------------------------------------------------------------------------------------------


def test_main_writes_a_valid_quick_result(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPTRAY_BENCH_QUICK", "1")
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))
    e1b.main()
    result = json.loads((tmp_path / "E1b.json").read_text(encoding="utf-8"))
    assert result["exp"] == "E1b" and result["verdict"] == "합격"
    assert all(c["passed"] for c in result["criteria"])
    assert all(c["ok"] for c in result["negative_controls"])
    assert result["checked_range"]["not_checked"]
    assert result["summary_ko"]
    assert (tmp_path / "E1b.detail.json").is_file()
    assert "verdict" in capsys.readouterr().out
