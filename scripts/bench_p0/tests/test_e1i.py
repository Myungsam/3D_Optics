"""Tests of scripts/bench_p0/e1_i_cyl45.py (lane sheet row p0-e1i, plan row at line 405).

Run: ``uv run pytest scripts/bench_p0/tests/test_e1i.py -n 1``.

The ``v11_`` tests pin v1.1's defect on purpose: they are the evidence of F38 and they read v1.1's code, so a fix of
``inverse_aim._out_reference`` (Q12 option A or B) turns them red. The fix lane then inverts them; they are its
red-first tests. The ``counterfactual_`` tests show the same numbers with the reference replaced in this process only.
"""

from __future__ import annotations

import math

import common
import e1_i_cyl45 as e1i
import numpy as np
import pytest

import optray.wave.surface_op.inverse_aim as ia


def _wx(cache, s: float) -> float:
    return e1i.field_moments(cache.at(s))["wx"]


def test_moments_recover_a_known_gaussian_and_catch_a_planted_pitch():
    good, planted = e1i._moment_control()
    assert good == pytest.approx(1.0, abs=1e-4)
    assert planted == pytest.approx(1.1, abs=1e-4)


def test_cylinder_model_agrees_with_the_pipeline_pilot_at_every_rotation():
    model = e1i.cyl_model()
    for tz in (0.0, 30.0, 45.0, 60.0):
        _, cache = e1i.build(e1i.tz_system(tz), e1i.laser())
        for s in (1.5, 2.7, 3.5, 20.0):
            pilot = cache.pilot_at(s)
            want = model.widths_on(pilot.frame, s, tz)
            assert e1i.pilot_widths(pilot) == pytest.approx(want, rel=1e-6)


def test_cylinder_model_fails_on_a_wrong_index():
    wrong = e1i.Cylinder(1.6, 0.02, 3.0, e1i.wavelength(), 1.0, -10.0)
    _, cache = e1i.build(e1i.tz_system(0.0), e1i.laser())
    pilot = cache.pilot_at(43.0)
    assert e1i.pilot_widths(pilot)[1] != pytest.approx(wrong.widths_on(pilot.frame, 43.0, 0.0)[1], rel=1e-2)


def test_ray_moment_matches_the_model_on_a_weak_cylinder_and_catches_a_planted_index():
    good, planted = e1i._ray_control()
    assert good <= 2e-3
    assert planted > 2e-3


def test_ray_moment_does_not_need_a_single_valued_ray_map():
    """On the 45-940 rod at w0 = 0.5 the rim rays cross the axis before the exit plane: the sum still has a value."""
    lens = e1i.load("45-940.zmx")
    wl = e1i.wavelength()
    n = float(e1i.glass().indices(lens, wl)[1])
    out = e1i.ray_moment(lens.surfaces[1].curv, 3.0, lens.surfaces[2].curv, n, wl, 0.5, -10.0, (3.0, 20.0), 1.45)
    assert math.isfinite(out[3.0]) and out[20.0] > 3.0


def test_v11_flat_axis_width_follows_the_reference_radius():
    """F38: 1.178 at s = 2.7, and it is ``1 + d/R`` with R = n·10 mm, the distance to the waist in the glass."""
    _, cache = e1i.build(e1i.tz_system(0.0), e1i.laser())
    n = e1i.n_bk7()
    assert _wx(cache, 2.7) == pytest.approx(1.0 + 2.7 / (n * 10.0), rel=2e-3)
    assert _wx(cache, 3.0) == pytest.approx(1.0, abs=1e-3)  # the a2 map itself: right
    assert e1i.pilot_widths(cache.pilot_at(2.7))[0] == pytest.approx(1.0, abs=1e-4)  # the pilot: right
    assert cache.at(2.7).ref_R[0] == pytest.approx(n * 10.0 + 2.7, abs=1e-9)


def test_v11_defect_needs_no_bridge_no_coordbrk_no_parser():
    _, from_zmx = e1i.build(e1i.tz_system(0.0), e1i.laser())
    _, bare = e1i.build(e1i.bare_cylinder(), e1i.laser())
    assert _wx(bare, 2.7) == pytest.approx(_wx(from_zmx, 2.7), abs=1e-6)
    assert _wx(bare, 2.7) > 1.17


def test_v11_a2_straight_to_the_plane_is_right_the_hop_is_not():
    _, cache = e1i.build(e1i.tz_system(0.0), e1i.laser())
    inner = e1i.interior(cache)
    direct = inner.build(inner.a2_s(2.7))(*inner.start).field
    assert e1i.field_moments(direct)["wx"] == pytest.approx(1.0, abs=2e-3)
    assert _wx(cache, 2.7) > 1.17


def test_v11_rotation_flip_is_the_angle_range_boundary():
    rows = {r["theta_deg"]: r for r in e1i.flip_table()}
    lo, hi = rows[45.0 - e1i.EPS_DEG], rows[45.0 + e1i.EPS_DEG]
    assert lo["axes_angle_deg"] == pytest.approx(45.0, abs=1e-6)
    assert hi["axes_angle_deg"] == pytest.approx(-45.0, abs=1e-6)
    assert lo["ref_R"][0] == pytest.approx(hi["ref_R"][1], rel=1e-9)
    assert lo["ref_R"][0] * hi["ref_R"][0] < 0.0
    assert lo["ref_R_counterfactual"] == pytest.approx(hi["ref_R_counterfactual"], rel=1e-9)
    # the control: a tiny change away from the boundary swaps nothing
    a, b = rows[30.0 - e1i.EPS_DEG], rows[30.0 + e1i.EPS_DEG]
    assert a["ref_R"] == pytest.approx(b["ref_R"], rel=1e-9)


@pytest.mark.parametrize(("nx", "want"), [(256, "scaled"), (8192, "true")])
def test_concentric_alone_is_right_once_its_residual_is_sampled(nx, want):
    row = e1i.concentric_alone(nx)
    expected = row["scale"] if want == "scaled" else 1.0
    assert row["wx"] == pytest.approx(expected, rel=e1i.LAW_LIMIT if want == "scaled" else e1i.CHAIN_LIMIT)
    assert row["wy"] == pytest.approx(row["wy_truth"], rel=e1i.CHAIN_LIMIT)


def test_concentric_alone_needs_no_sampling_with_the_true_radius():
    n = e1i.n_bk7()
    true_r = n / (1.0 / e1i.cyl_model().q_axes(0.0)[0]).real
    assert e1i.concentric_alone(256, rx=true_r)["wx"] == pytest.approx(1.0, abs=e1i.CHAIN_LIMIT)


def test_counterfactual_cures_the_width_and_the_flip_and_leaves_nothing_behind():
    model = e1i.cyl_model()
    before = np.asarray(e1i.build(e1i.tz_system(0.0), e1i.laser())[1].at(2.7).u).copy()
    with e1i.counterfactual():
        _, cache = e1i.build(e1i.tz_system(0.0), e1i.laser())
        row = e1i.plane_row(cache, 2.7, model, 0.0)
        assert row["err"] <= e1i.CHAIN_LIMIT
        assert row["rms_waves"] <= 0.05
        _, lo = e1i.build(e1i.tz_system(45.0 - e1i.EPS_DEG), e1i.laser())
        _, hi = e1i.build(e1i.tz_system(45.0 + e1i.EPS_DEG), e1i.laser())
        assert e1i.rel_raw(lo.at(2.7), hi.at(2.7)) < 1e-6
    assert ia._out_reference is e1i.V11_REFERENCE
    after = np.asarray(e1i.build(e1i.tz_system(0.0), e1i.laser())[1].at(2.7).u)
    assert np.array_equal(before, after)


def test_real_bridge_is_innocent_where_v11_has_no_boundary_and_cured_where_it_has_one():
    """The bench's own bridge: tz = 0 equals the file in every pose under v1.1, tz = 45 under the counterfactual."""

    def worst(rows: list[dict]) -> float:
        return max(p["rel_raw"] for r in rows for p in r["planes"])

    assert worst(e1i.bridge_table(0.0)) <= 1e-6
    with e1i.counterfactual():
        assert worst(e1i.bridge_table(45.0)) <= 1e-6
        assert max(r["rel_raw"] for r in e1i.bridge_random(45.0, 2)) <= 1e-6


def test_random_bridge_poses_are_seeded_and_report_the_reference_order():
    first, again = e1i.bridge_random(45.0, 1), e1i.bridge_random(45.0, 1)
    assert first[0]["pose"] == again[0]["pose"]
    assert isinstance(first[0]["swapped"], bool)


def test_counterfactual_keeps_the_bits_of_a_spherical_lens():
    assert e1i.bit_identity("LA1131.zmx", 1.0, e1i.GRID_F38, n_planes=3)["bit_identical"]


def test_bit_identity_can_fail():
    """A reference that moves a radius by a part in 1e4 must show up, or the check above proves nothing."""
    system = e1i.load("LA1131.zmx")
    source = e1i.laser(1.0, wl_um=float(system.wavelengths_um[system.primary_wl_index]))
    a = e1i.build(system, source)[1].at(3.0)

    def nudged(pilot):
        rep, ref = e1i.V11_REFERENCE(pilot)
        return rep, None if ref is None else (ref[0] * 1.0001, ref[1] * 1.0001)

    with e1i.patched_reference(nudged):
        b = e1i.build(system, source)[1].at(3.0)
    assert not np.array_equal(a.u, b.u)


def test_coverage_scan_finds_the_constant_and_the_tests():
    cov = e1i.ac_coverage()
    assert "cyl45.zmx" in cov["anamorphic_cases"]
    assert any("test_toroidal" in name for name in cov["tests_naming_a_cylinder"])
    assert cov["tol_rms_waves_anamorphic"] == 0.05
    assert not cov["bench_scenes_name_a_cylinder"]
    assert cov["bench_scene_zmx_files"]  # the scan reads the scene file: an empty list would prove nothing
    assert cov["bench_scene_beam_radius_type"] == "float"


def test_committed_result_reports_a_v11_defect_for_the_user():
    result = common.read_result(e1i.EXP)
    assert result is not None, "scripts/bench_p0/results/E1i.json is written by the experiment and committed with it"
    assert result["verdict"] == "사용자 보고"
    names = {c["name"]: c for c in result["criteria"]}
    assert names["v1.1 결함 아님"]["passed"] is False
    assert all(nc["ok"] for nc in result["negative_controls"])
    assert any(note.startswith("[사용자 결정 Q12]") for note in result["notes_ko"])
    assert any(note.startswith("[AC 영향]") for note in result["notes_ko"])
