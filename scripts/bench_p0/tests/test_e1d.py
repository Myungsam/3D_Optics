"""Tests of ``e1_d_two_arm.py`` (lane sheet row p0-e1d, plan line 400).

Run: ``uv run pytest scripts/bench_p0/tests/test_e1d.py -n 1``. The experiment holds every case; here are one row case
per scene, the reference against hand numbers, the preamble's sign test, and every negative control, which must fire on
a real run. Nothing here asserts on wall-clock speed.
"""

from __future__ import annotations

import math

import common
import e1_d_two_arm as e1d
import numpy as np
import pytest
from proto.bridge import BridgeRejected, chief_opl_mm, frame_at
from proto.compose import Detector as ComposeDetector
from proto.metrics import FringeNotFound, fft_peak
from proto.scene_path import arm_path

from tests.data.bench_scenes import HENE_UM, s_mich_l, s_mz_l

ALPHA = 1e-3


def _zero_tilt_mz(r1: float = 0.5, r2: float = 0.5):
    return e1d.with_part(s_mz_l(1.0, r1, r2), "M_B", normal=e1d._mz_zero_normal())


def _detector(half_mm: float = 3.0, n: int = 64, z_mm: float = 0.0) -> ComposeDetector:
    pitch = 2.0 * half_mm / n
    return ComposeDetector(e1d._as_frame(frame_at((0.0, 0.0, z_mm))), n, n, pitch, pitch)


# ---- the reference, against numbers worked out by hand --------------------------------------------------------------


def test_unfold_michelson_by_hand() -> None:
    scene = s_mich_l(1.0)
    tilted, plain = (e1d.unfold(scene, arm) for arm in scene.arms)
    two = 2.0 * ALPHA
    assert tilted.opl_mm == pytest.approx(150.0 + 150.0 / math.cos(two), abs=1e-11)
    assert tilted.hit == pytest.approx([0.0, -50.0, -150.0 * math.tan(two)], abs=1e-11)
    assert tilted.direction == pytest.approx([0.0, -math.cos(two), -math.sin(two)], abs=1e-14)
    assert plain.opl_mm == pytest.approx(300.0, abs=1e-11)
    assert plain.hit == pytest.approx([0.0, -50.0, 0.0], abs=1e-11)
    assert plain.direction == pytest.approx([0.0, -1.0, 0.0], abs=1e-14)


def test_unfold_mach_zehnder_by_hand() -> None:
    scene = s_mz_l(1.0)
    two = 2.0 * ALPHA
    a, b = (e1d.unfold(scene, arm) for arm in scene.arms_at("D1"))
    assert a.opl_mm == pytest.approx(300.0, abs=1e-11)
    assert a.direction == pytest.approx([1.0, 0.0, 0.0], abs=1e-14)
    assert b.opl_mm == pytest.approx(150.0 + 150.0 / math.cos(two), abs=1e-11)
    assert b.hit == pytest.approx([150.0, 100.0 + 150.0 * math.tan(two), 0.0], abs=1e-11)
    assert b.direction == pytest.approx([math.cos(two), math.sin(two), 0.0], abs=1e-14)
    a2, b2 = (e1d.unfold(scene, arm) for arm in scene.arms_at("D2"))
    assert a2.direction == pytest.approx([0.0, 1.0, 0.0], abs=1e-14)
    assert b2.direction == pytest.approx([math.sin(two), math.cos(two), 0.0], abs=1e-14)
    assert a2.opl_mm == pytest.approx(a.opl_mm, abs=1e-11)  # D2 is D1's mirror image across BS2
    assert b2.opl_mm == pytest.approx(b.opl_mm, abs=1e-11)


def test_unfold_agrees_with_the_bridge_and_sees_a_moved_mirror() -> None:
    scene = s_mich_l(2.0)
    arm = scene.arms[0]
    path = arm_path(scene, arm)
    assert not isinstance(path, BridgeRejected)
    assert e1d.unfold(scene, arm).opl_mm == pytest.approx(chief_opl_mm(path), abs=1e-11)
    moved = e1d.lengthened(scene, arm, 0.1)
    assert e1d.unfold(moved, arm).opl_mm - e1d.unfold(scene, arm).opl_mm == pytest.approx(0.1, abs=1e-5)


@pytest.mark.parametrize(
    ("scene", "det_id"), [(s_mich_l(1.0), "D"), (s_mz_l(1.0), "D1"), (s_mz_l(1.0), "D2")], ids=["mich", "D1", "D2"]
)
@pytest.mark.parametrize("which", [0, 1], ids=["arm a", "arm b"])
def test_lengthened_adds_the_requested_path(scene, det_id: str, which: int) -> None:
    """The step of the λ/4 measure: both ways of reading the path, the kernel and the bridge."""
    arm = scene.arms_at(det_id)[which]
    step = e1d.STEP_OPD_UM * e1d.UM_TO_MM
    moved = e1d.lengthened(scene, arm, step)
    assert e1d.unfold(moved, arm).opl_mm - e1d.unfold(scene, arm).opl_mm == pytest.approx(step, abs=1e-8)
    other = scene.arms_at(det_id)[1 - which]
    assert e1d.unfold(moved, other).opl_mm == pytest.approx(e1d.unfold(scene, other).opl_mm, abs=1e-12)
    before, after = arm_path(scene, arm), arm_path(moved, arm)
    assert chief_opl_mm(after) - chief_opl_mm(before) == pytest.approx(step, abs=1e-8)


@pytest.mark.parametrize("z_opl", [0.0, 300.0, 5000.0])
def test_gaussian_parts_are_the_complex_q_formula(z_opl: float) -> None:
    """``_gaussian`` splits ``(q0/q)·exp(−ik·r²/2q)`` into amplitude, path and Gouy phase; put it back together."""
    w0 = 0.5
    z_r = math.pi * w0 * w0 / e1d.WL_MM
    det = _detector(half_mm=3.0, n=64, z_mm=z_opl)
    chief = e1d.Chief(np.array([0.0, 0.0, z_opl]), np.array([0.0, 0.0, 1.0]), z_opl)
    amp, path, gouy = e1d._gaussian(chief, w0, det, 0.0)
    x, y = det.axes_xy()
    r2 = x[None, :] ** 2 + y[:, None] ** 2
    q = z_opl + 1j * z_r
    expected = (1j * z_r / q) * np.exp(-1j * e1d.K_PER_MM * r2 / (2.0 * q))
    got = amp * np.exp(1j * gouy) * np.exp(-1j * e1d.K_PER_MM * (path - z_opl))
    assert np.abs(got - expected).max() <= 2e-8  # k·z·eps: path holds z, 5000 mm at most


def test_gaussian_peak_is_one_on_the_input_plane() -> None:
    det = _detector(z_mm=250.0)
    chief = e1d.Chief(np.array([0.0, 0.0, 250.0]), np.array([0.0, 0.0, 1.0]), 250.0)
    amp, _, _ = e1d._gaussian(chief, 0.5, det, 250.0)
    assert float(amp.max()) == pytest.approx(1.0, abs=1e-12)


def test_gaussian_on_a_tilted_detector_uses_the_local_axial_distance() -> None:
    """A pixel at ζ along the chief is a Gaussian at z + ζ, r measured from the chief; and √cos θ on the amplitude."""
    theta = 0.1
    n = 32
    pitch = 0.1
    frame = frame_at(
        (0.0, 0.0, 100.0), (math.sin(theta), 0.0, math.cos(theta)), (math.cos(theta), 0.0, -math.sin(theta))
    )
    det = ComposeDetector(e1d._as_frame(frame), n, n, pitch, pitch)
    chief = e1d.Chief(np.array([0.0, 0.0, 100.0]), np.array([0.0, 0.0, 1.0]), 100.0)
    w0 = 0.5
    amp, path, gouy = e1d._gaussian(chief, w0, det, 0.0)
    j, i = 20, 25
    u, v = (i - n // 2) * pitch, (j - n // 2) * pitch
    point = frame[:3, 0] * u + frame[:3, 1] * v
    zeta = point[2]
    r2 = point[0] ** 2 + point[1] ** 2
    z = 100.0 + zeta
    z_r = math.pi * w0 * w0 / e1d.WL_MM
    assert path[j, i] == pytest.approx(z + 0.5 * r2 * z / (z * z + z_r * z_r), abs=1e-11)
    assert gouy[j, i] == pytest.approx(math.atan(z / z_r), abs=1e-14)
    w2 = w0 * w0 * (1.0 + (z / z_r) ** 2)
    expected = math.sqrt(math.cos(theta)) * math.sqrt(w0 * w0 / w2) * math.exp(-r2 / w2)
    assert amp[j, i] == pytest.approx(expected, rel=1e-12)


def test_plane_wave_period_is_the_plans_number() -> None:
    """§6.1: α = 1 mrad at 0.6328 µm is 316.4 µm, for either scene."""
    for scene, det_id in ((s_mich_l(1.0), "D"), (s_mz_l(1.0), "D1"), (s_mz_l(1.0), "D2")):
        det = e1d.compose_detector(scene, det_id)
        a, b = (e1d.unfold(scene, arm) for arm in scene.arms_at(det_id))
        assert e1d.plane_wave_period_um(a, b, det) == pytest.approx(316.4, abs=0.01)


def test_splitter_coefficients_by_hand() -> None:
    scene = s_mich_l(1.0)
    assert [e1d.arm_coefficient(scene, a) for a in scene.arms] == pytest.approx([0.5j, 0.5j])
    mz = s_mz_l(1.0)
    assert [e1d.arm_coefficient(mz, a) for a in mz.arms_at("D1")] == pytest.approx([0.5j, 0.5j])
    assert [e1d.arm_coefficient(mz, a) for a in mz.arms_at("D2")] == pytest.approx([0.5, -0.5])
    assert [e1d.arm_coefficient(mz, a, r_phase=False) for a in mz.arms_at("D2")] == pytest.approx([0.5, 0.5])
    variant = s_mz_l(1.0, 0.8, 0.5)
    powers = [abs(e1d.arm_coefficient(variant, a)) ** 2 for a in variant.arms_at("D1")]
    assert powers == pytest.approx([0.1, 0.4])  # plan §6.2


def test_reference_v_is_the_plans_value_without_a_tilt() -> None:
    """§6.2: S-MZ with R₁ 0.8, R₂ 0.5 and no tilt has V = 0.8 everywhere; a walked beam has V = 1 at its midpoint."""
    for det_id in ("D1", "D2"):
        scene = _zero_tilt_mz(0.8, 0.5)
        det = e1d.compose_detector(scene, det_id, 64)
        ref = e1d.reference(scene, det_id, det, 0.0)
        lit = ref.background >= e1d.LIT_FRAC * ref.background.max()
        assert ref.v_map[lit] == pytest.approx(0.8, abs=1e-9)
    scene = s_mich_l(2.0)
    det = e1d.compose_detector(scene, "D", 512)
    ref = e1d.reference(scene, "D", det, 0.0)
    lit = ref.background >= e1d.LIT_FRAC * ref.background.max()
    assert float(ref.v_map[lit].max()) == pytest.approx(1.0, abs=1e-5)
    assert float(ref.v_map[lit].min()) < 0.9


# ---- small helpers on synthetic numbers -----------------------------------------------------------------------------


def test_phase_stats_reads_a_known_piston_and_slope() -> None:
    y, x = np.mgrid[-8:8, -8:8].astype(float)
    ref = np.exp(-(x * x + y * y) / 40.0) * np.exp(0.3j * x)
    lit = np.abs(ref) > 0.1
    stats = e1d.phase_stats(ref * np.exp(0.05j), ref, lit)
    assert stats["piston_rad"] == pytest.approx(0.05, abs=1e-12)
    assert stats["rms_rad"] <= 1e-12
    assert stats["max_rad"] == pytest.approx(0.05, abs=1e-12)
    tilted = e1d.phase_stats(ref * np.exp(0.01j * x), ref, lit)
    assert tilted["rms_rad"] > 0.01
    assert tilted["max_rad"] > tilted["rms_rad"]


def test_v_error_is_relative_and_looks_only_at_lit_pixels() -> None:
    v_ref = np.array([0.5, 0.8, 1.0])
    lit = np.array([True, True, False])
    assert e1d.v_error_pct(np.array([0.505, 0.8, 0.0]), v_ref, lit) == pytest.approx(1.0)


def test_flipped_v_maps_each_row_to_its_mirror_row() -> None:
    image = np.arange(16.0).reshape(4, 4)
    flipped = e1d._flipped_v(image)
    # rows sit at (j − 2)·d: row 1 (−1) ↔ row 3 (+1), row 2 (0) stays, row 0 (−2) has no partner
    assert np.array_equal(flipped[1], image[3])
    assert np.array_equal(flipped[2], image[2])
    assert np.array_equal(flipped[3], image[1])
    assert not flipped[0].any()


def test_an_estimator_that_finds_nothing_gives_no_number() -> None:
    blank = np.zeros((32, 32))
    with pytest.raises(FringeNotFound):
        fft_peak(blank, 0.1, 0.1)
    assert e1d._try_estimate(fft_peak, blank, 0.1, 0.1) is None


def _row(**over) -> dict:
    keys = (
        "fft_pct", "fft_raw_pct", "phase_fit_pct", "mutual_fit_pct", "v_demod_pct", "v_demod_raw_pct",
        "v_demod_wide_pct", "v_demod_same_filter_pct", "v_area_pct",
        "v_mutual_pct", "four_step_v_pct", "mutual_map_err_rad", "mutual_map_rms_rad", "demod_err_rad",
        "phase_fit_err_rad", "fft_err_rad", "map_piston_rad", "map_rms_rad", "fit_absolute_rad", "four_step_piston_rad",
        "four_step_rms_rad", "chief_opl_mm", "chief_position_mm", "chief_direction", "chief_gap_mm",
    )  # fmt: skip
    row = dict.fromkeys(keys, 0.0)
    row.update(label="c", nyquist_ok=True, pipeline_warnings=[], compose_warnings=[])
    row.update(over)
    return row


@pytest.mark.parametrize(
    ("key", "bad", "good"),
    [
        ("fft_pct", -0.51, 0.49),
        ("phase_fit_pct", 0.51, -0.49),
        ("v_demod_pct", 1.01, 0.99),
        ("mutual_map_err_rad", -0.021, 0.019),
        ("four_step_piston_rad", 0.021, -0.019),
        ("chief_opl_mm", 2e-9, 5e-10),
    ],
)
def test_group_criteria_hold_the_limits_on_either_sign(key: str, bad: float, good: float) -> None:
    worst = e1d.group_criteria([_row(), _row(**{key: bad})], "g")
    assert not all(c.passed for c in worst)
    assert all(c.passed for c in e1d.group_criteria([_row(), _row(**{key: good})], "g"))


def test_group_criteria_count_nyquist_failures_and_warnings() -> None:
    assert not all(c.passed for c in e1d.group_criteria([_row(nyquist_ok=False)], "g"))
    assert not all(c.passed for c in e1d.group_criteria([_row(pipeline_warnings=["x"])], "g"))
    assert not all(c.passed for c in e1d.group_criteria([_row(compose_warnings=["x"])], "g"))


def test_a_missing_estimate_is_not_read_as_zero() -> None:
    """``fft_raw_pct`` None (no fringe found) must not pass as a perfect value of a real case."""
    criteria = e1d.group_criteria([_row(fft_raw_pct=None, label="only")], "g")
    assert not any(c.name.endswith("(배경 없음)") and c.name.startswith("간격") for c in criteria)
    assert not all(c.passed for c in criteria)


@pytest.mark.parametrize("key", e1d.DEFAULT_FILTER_KEYS)
def test_only_the_default_filter_leaves_the_gate_for_the_ac32_variants(key: str) -> None:
    row = _row(**{key: 1.5})
    assert not all(c.passed for c in e1d.group_criteria([row], "g"))
    assert all(c.passed for c in e1d.group_criteria([row], "g", gate_default_filter=False))


@pytest.mark.parametrize(
    "key", ["v_demod_wide_pct", "v_area_pct", "v_mutual_pct", "four_step_v_pct", "v_demod_same_filter_pct"]
)
def test_everything_else_stays_gated_for_the_ac32_variants(key: str) -> None:
    assert not all(c.passed for c in e1d.group_criteria([_row(**{key: 1.5})], "g", gate_default_filter=False))


# ---- the sign test the preamble asks of every lane computing a phase -------------------------------------------------


def test_converging_lens_focuses_at_plus_f_through_compose() -> None:
    sign = e1d.measure_sign()
    assert sign["focus_mm"] == 100.0
    assert sign["curvature_at_50mm_rad_per_mm2"] == pytest.approx(sign["curvature_expected"], rel=0.02)
    assert sign["curvature_expected"] > 0.0


def test_a_longer_path_lowers_the_phase_between_the_arms() -> None:
    """D18 rev2 on real fields: arm a +λ/4 gives −π/2, arm b +λ/4 gives +π/2, on every detector, at α = 0."""
    rows = e1d.measure_zero_tilt()
    assert len(rows) == 6
    for row in rows:
        sign = -1.0 if " arm a " in row["label"] else 1.0
        assert row["step_rad"] == pytest.approx(sign * math.pi / 2.0, abs=e1d.PHASE_LIMIT_RAD)
        assert abs(row["absolute_err_rad"]) <= e1d.PHASE_LIMIT_RAD


# ---- real runs -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [e1d.Case("mich", 2.0, "D"), e1d.Case("mz", 0.1, "D2"), e1d.Case("mz", 1.0, "D1", 0.8, 0.5)],
    ids=lambda c: c.label,
)
def test_one_row_case_inside_the_limits(case: e1d.Case) -> None:
    row = e1d.measure_case(case)
    for criterion in e1d.group_criteria([row], "g", gate_default_filter=case.r1 == 0.5):
        assert criterion.passed, criterion
    # the wave result is the Gaussian reference's, not merely within the plane-wave formula's tolerance
    assert abs(row["spacing_vs_gaussian_pct"]) <= 1e-3
    assert row["intensity_rel_l2"] <= 1e-5


def test_measured_spacing_needs_the_gaussian_curvature_term() -> None:
    """α = 1 mrad: same R = 1.31e6 mm about centres 0.3 mm apart, so the spacing is 0.0114 % over the plane-wave one."""
    s = e1d.sum_arms(s_mich_l(1.0), "D")
    row = e1d.spacing_of(s)
    z_r = math.pi * 4.0 / e1d.WL_MM
    radius = 300.0 + z_r * z_r / 300.0
    expected_pct = 100.0 * (0.3 / radius) / math.sin(2.0 * ALPHA)
    assert row["mutual_fit_pct"] == pytest.approx(expected_pct, abs=1e-4)
    assert row["fft_pct"] == pytest.approx(expected_pct, abs=1e-3)
    assert row["phase_fit_pct"] == pytest.approx(expected_pct, abs=1e-3)


def test_d1_and_d2_are_complementary() -> None:
    for case in (e1d.Case("mz", 1.0, "D1"), e1d.Case("mz", 1.0, "D1", 0.8, 0.3)):
        row = e1d.measure_complement(case)
        assert row["sum_vs_arms_max"] <= 1e-5
        assert row["fringe_depth_d1"] > 0.1  # the map really has fringes for the sum to cancel


def test_unequal_arms_tell_the_routes_apart() -> None:
    """The row's arms have one length, so its Gouy phases cancel exactly: here they differ by 0.15 rad and only the
    ``input_field`` route keeps it (F5)."""
    scene = e1d.tilted_michelson(0.0, 0.5, 200.0)
    s = e1d.sum_arms(scene, "D")
    a, b = s.ref.chiefs
    z_r = math.pi * 0.25 / e1d.WL_MM
    assert a.opl_mm == pytest.approx(300.0, abs=1e-9)
    assert b.opl_mm == pytest.approx(500.0, abs=1e-9)
    assert abs(math.atan(a.opl_mm / z_r) - math.atan(b.opl_mm / z_r)) > 5.0 * e1d.PHASE_LIMIT_RAD
    kept = e1d.phase_stats(s.mutual, s.ref.mutual, s.lit)
    assert abs(kept["piston_rad"]) <= e1d.PHASE_LIMIT_RAD
    assert kept["rms_rad"] <= e1d.PHASE_LIMIT_RAD
    dropped = e1d.sum_arms(scene, "D", planted=e1d.Planted(route=("analysis", "analysis")))
    lost = e1d.phase_stats(dropped.mutual, dropped.ref.mutual, dropped.lit)
    assert abs(lost["piston_rad"]) > e1d.PHASE_LIMIT_RAD


def test_few_fringes_warn_where_phase_fit_leaves_its_range() -> None:
    rows = e1d.measure_few_fringes()
    assert rows[0]["n_fringes"] < 1.4
    assert "below_phase_fit_range" in rows[0]["fit_warnings"]
    assert all("below_phase_fit_range" not in row["fit_warnings"] for row in rows[1:])
    for row in rows:
        assert abs(row["mutual_fit_pct"]) <= e1d.SPACING_LIMIT_PCT
    for row in rows[1:]:
        assert abs(row["phase_fit_pct"]) <= e1d.SPACING_LIMIT_PCT
    assert rows[0]["chooser_method"] == "phase_fit"


def test_f4_is_the_bin_of_a_plain_spectrum_peak() -> None:
    """The plan's F4, −0.19 %, −0.19 %, +0.14 %, is read off a padded FFT without interpolation."""
    rows = e1d.measure_f4()
    assert [row["alpha_mrad"] for row in rows] == [0.5, 1.0, 2.0]
    assert [row["plain_peak_pct"] for row in rows] == pytest.approx([-0.19, -0.19, 0.14], abs=0.01)


def test_rule6_iris_does_nothing_at_five_w_but_is_there() -> None:
    """G01: not a vacuous comparison, the iris is really in the tilted arm's path."""
    rows = e1d.measure_rule6()
    assert any("M1" in row["apertures"] for row in rows)
    for row in rows:
        assert row["rel_l2"] <= e1d.RULE6_LIMIT
        assert row["opl_difference_mm"] <= e1d.CHIEF_LIMIT_MM


# ---- negative controls: each estimator's planted defect must fire ---------------------------------------------------


@pytest.mark.parametrize(
    "control",
    [
        e1d.control_tilt,
        e1d.control_alias,
        e1d.control_amplitude,
        e1d.control_no_walk,
        e1d.control_opl,
        e1d.control_routes,
    ],
    ids=lambda f: f.__name__,
)
def test_planted_defects_fire(control) -> None:
    for entry in control():
        assert entry["ok"], entry


def test_step_error_coefficient_phase_iris_and_no_fringe_controls_fire() -> None:
    assert e1d.control_step_error()["ok"]
    assert e1d.control_r_phase()["ok"]
    assert e1d.control_small_iris()["ok"]
    assert e1d.control_no_fringe()["ok"]


def test_below_range_control_needs_the_warning_and_the_miss() -> None:
    row = {"n_fringes": 1.26, "fit_warnings": ["below_phase_fit_range"], "phase_fit_pct": 0.9, "mutual_fit_pct": 0.01}
    assert e1d.control_below_range([row])["ok"]
    assert not e1d.control_below_range([{**row, "fit_warnings": []}])["ok"]
    assert not e1d.control_below_range([{**row, "phase_fit_pct": 0.1}])["ok"]
    assert not e1d.control_below_range([{**row, "mutual_fit_pct": 0.9}])["ok"]


def test_flat_reference_control_compares_against_the_row() -> None:
    assert e1d.control_flat_reference({"v_flat_one_pct": 5.0, "v_mutual_pct": 1e-4})["ok"]
    assert not e1d.control_flat_reference({"v_flat_one_pct": 0.5, "v_mutual_pct": 1e-4})["ok"]


def test_module_constants_are_the_plans_row() -> None:
    assert e1d.ROW_ALPHAS == (0.1, 0.5, 1.0, 2.0)
    assert e1d.SPACING_LIMIT_PCT == 0.5
    assert e1d.V_LIMIT_PCT == 1.0
    assert e1d.PHASE_LIMIT_RAD == 0.02
    assert HENE_UM == 0.6328
    assert common.REPO.is_dir()
