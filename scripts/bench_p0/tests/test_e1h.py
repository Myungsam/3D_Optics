"""Tests of ``e1_h_stop.py`` (lane sheet row p0-e1h, plan lines 186-190, 404).

Run: ``uv run pytest scripts/bench_p0/tests/test_e1h.py -n 1``. Grids are 64² (a chief does not depend on the grid; the
experiment checks that on 256²). The mirror scan itself is the experiment's, here only a few of its cases. Nothing here
asserts on wall-clock speed. The three fixed bridge defects are pinned, each with its defect planted back; the v1.1
findings are not, because M1 may fix them and the experiment measures them on every run.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import e1_h_stop as e1h
import numpy as np
import pytest
from proto.bridge import (
    BenchSource,
    BridgeRejected,
    Pass,
    build_path_system,
    chief_opl_mm,
    chief_ray,
    default_glass,
    frame_at,
    whole_file,
)

from optray.contracts.optics_types import RayBundle
from optray.contracts.source_imaging_types import LaserSource, PointSource
from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface
from optray.engine.session import Session
from optray.trace.aiming import aim_chief_ray
from optray.trace.tracer import trace

LIMIT = e1h.LIMIT_MM
ROW = e1h.ROW


@pytest.fixture(scope="module")
def session():
    session = Session(glass=default_glass())
    session.set_grid(e1h.SCAN)
    yield session
    session.close()


@pytest.fixture(scope="module")
def system():
    return e1h.landscape()


@pytest.fixture
def direct(session, system):
    return e1h.read_direct(session, system, e1h.session_source(*ROW))


def _ok(record: dict) -> None:
    """A comparison that passes rule 7's limits in every read-out it has."""
    assert "rejected" not in record, record
    for key in ("pos_frames_mm", "pos_side_mm", "start_mm", "opl_mm"):
        if record.get(key) is not None:
            assert record[key] <= LIMIT, (key, record)
    assert record["gap_mm"] <= e1h.LIMIT_GAP_MM, record


# ---- the row --------------------------------------------------------------------------------------------------------


def test_v1_in_ac16_is_the_lens_vertex_so_the_distance_is_from_the_stop(system) -> None:
    assert e1h.OBJECT_TO_STOP_MM == pytest.approx(80.0)
    assert system.surfaces[0].thickness == pytest.approx(e1h.OBJECT_TO_STOP_MM)
    path = e1h.whole(system, e1h.encodings(*ROW)["lens_axis"][0])
    assert path.source.distance_mm == pytest.approx(e1h.OBJECT_TO_STOP_MM)


def test_row_keeps_the_files_stop_and_gives_the_sessions_chief(session, system, direct) -> None:
    path = e1h.whole(system, e1h.encodings(*ROW)["lens_axis"][0])
    assert e1h._roles(path) == "ozzzd"  # no anchor
    assert path.system.stop_index == system.stop_index == 1
    record = e1h.compare(path, direct, "row")
    _ok(record)
    assert record["labels_mm"] <= LIMIT and record["label_offset_mm"] == pytest.approx(0.0, abs=LIMIT)
    assert np.linalg.norm(chief_ray(path).pos[1, 0]) <= LIMIT  # the chief crosses the stop's centre
    assert e1h.chief_error(path, direct) <= LIMIT


@pytest.mark.parametrize("options", [e1h.OFF, e1h.ON], ids=["off", "rule6"])
def test_row_fan_matches_the_session(session, system, direct, options) -> None:
    path = e1h.whole(system, e1h.encodings(*ROW)["lens_axis"][0], options)
    assert e1h.fan_error(path, session) <= LIMIT


def test_measure_row_reports_both_grids_and_ac16_values(session, system) -> None:
    row = e1h.measure_row(session, system)
    assert row["roles"] == "ozzzd"
    assert row["grid_independence_mm"] <= LIMIT
    for key in ("scan_off", "scan_on", "fine_off", "fine_on"):
        _ok(row[key])
        assert row[key]["fan_mm"] <= LIMIT
        assert row[key]["intensity_rel_l2"] <= 1e-6
    assert row["oracle"]["pos_mm"] <= LIMIT and row["oracle"]["opl_mm"] <= LIMIT
    assert row["distortion"]["distortion_pct"] == pytest.approx(
        e1h.AC16["distortion_pct"], abs=e1h.AC16["tol_distortion_pp"]
    )
    session.set_grid(e1h.SCAN)


# ---- the oracle -----------------------------------------------------------------------------------------------------


def test_oracle_reproduces_the_ac16_constants() -> None:
    c = e1h.AC16
    height = abs(e1h.oracle_meridional(10.0)[0][-1][0])
    d = e1h.distortion(height, 10.0)
    assert d["image_height_mm"] == pytest.approx(c["chief_ray_height_mm"], abs=1e-3)
    assert d["distortion_um"] == pytest.approx(c["distortion_um"], abs=0.1)
    assert d["distortion_pct"] == pytest.approx(c["distortion_pct"], abs=1e-3)
    at_5 = e1h.distortion(abs(e1h.oracle_meridional(5.0)[0][-1][0]), 5.0)
    assert at_5["distortion_um"] == pytest.approx(c["distortion_at_5mm_um"], abs=0.1)


def test_oracle_index_comes_from_the_fixture_and_agrees_with_the_provider(system) -> None:
    n = default_glass().indices(system, e1h.WL)[2]
    assert e1h._nbk7(e1h.WL) == pytest.approx(float(n), abs=1e-12)


@pytest.mark.parametrize(("hx", "hy"), [(0.0, 10.0), (10.0, -10.0), (0.0, 1e-3), (0.0, 0.0), (25.0, -25.0)])
def test_bridge_matches_the_oracle(system, hx, hy) -> None:
    path = e1h.whole(system, e1h.encodings(hx, hy)["lens_axis"][0])
    error = e1h.oracle_error(path, hx, hy)
    assert error["pos_mm"] <= LIMIT and error["opl_mm"] <= LIMIT


# ---- the rule where it can fail -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["lens_axis", "emitter_axis", "to_stop_axis", "general_pose"])
@pytest.mark.parametrize(("hx", "hy"), [(0.0, 10.0), (-10.0, 5.0)])
def test_every_encoding_gives_the_same_chief(session, system, name, hx, hy) -> None:
    direct = e1h.read_direct(session, system, e1h.session_source(hx, hy))
    source, pose = e1h.encodings(hx, hy)[name]
    record = e1h.compare(e1h.whole(system, source, e1h.OFF, pose), direct, name, pose=pose)
    _ok(record)
    assert record["roles"] == "ozzzd"


def test_a_mirror_before_the_stop_gives_the_unfolded_chief(session, system) -> None:
    direct = e1h.read_direct(session, system, e1h.session_source(*ROW))
    path, start = e1h.fold_path(system, *ROW)
    record = e1h.compare(path, direct, "fold", start_bench=start)
    _ok(record)
    assert record["roles"] == "omzzzd" and record["stop_row"] == 2  # no anchor: the file's stop behind the mirror
    assert record["label_offset_mm"] == pytest.approx(e1h.FOLD_LEG_MM, abs=LIMIT)  # s = 0 at the mirror (D19)
    assert record["labels_mm"] <= LIMIT


def test_a_removed_pass_forces_an_anchor_that_is_not_the_stop(session, system, direct) -> None:
    elements = [Pass((0.0, 0.0, -40.0), (0.0, 0.0, 1.0), None, "P"), whole_file(system, part="L")]
    path = build_path_system(elements, e1h.encodings(*ROW)["lens_axis"][0], e1h.ON)
    assert e1h._roles(path) == "oazzzd" and path.system.stop_index == 2
    _ok(e1h.compare(path, direct, "pass"))


@pytest.mark.parametrize("k", [2, 3])
def test_the_stop_on_a_lens_face_stays_there(session, system, k) -> None:
    variant = e1h.stop_on(system, k)
    direct = e1h.read_direct(session, variant, e1h.session_source(*ROW))
    path = e1h.whole(variant, e1h.encodings(*ROW)["emitter_axis"][0])
    assert path.system.stop_index == k
    record = e1h.compare(path, direct, f"stop on {k}", side_is_chief=k == 2)
    _ok(record)
    stop_hit = e1h.to_bench(path.T_path, chief_ray(path).pos[:, 0])[k]
    assert stop_hit == pytest.approx([0.0, 0.0, e1h.vertex_s_mm(variant)[k]], abs=1e-8)


def test_a_decentred_stop_aperture_is_the_aiming_target(session, system) -> None:
    variant = e1h.with_stop_aperture(system, *e1h.DECENTRE)
    direct = e1h.read_direct(session, variant, e1h.session_source(*ROW))
    path = e1h.whole(variant, e1h.encodings(*ROW)["emitter_axis"][0], e1h.ON)
    _ok(e1h.compare(path, direct, "decentred"))
    hit = e1h.to_bench(path.T_path, chief_ray(path).pos[:, 0])[1]
    assert hit[:2] == pytest.approx(e1h.DECENTRE, abs=1e-8)


def test_of_two_stops_the_first_stays(session, system) -> None:
    gap = 30.0
    variant = e1h.two_lens_direct(system, 1, gap)
    direct = e1h.read_direct(session, variant, e1h.session_source(0.0, 2.0))
    path = e1h.two_span_path(system, 0.0, 2.0, gap)
    assert [s.index for s in path.system.surfaces if s.is_stop] == [1]
    _ok(e1h.compare(path, direct, "two", index={j: j for j in range(1, len(variant.surfaces))}))


def test_a_stop_at_the_end_of_a_reverse_span(session, system) -> None:
    h, distance, after = 5.0, 60.0, 50.0
    variant = e1h.reversed_direct(system, distance, after)
    direct = e1h.read_direct(session, variant, PointSource(e1h.WL, (0.0, h), distance, 0.02))
    path, pose = e1h.reverse_path(system, h, distance, after)
    assert path.system.stop_index == 3
    index = {j: j for j in range(1, len(variant.surfaces))}
    _ok(e1h.compare(path, direct, "reverse", pose=pose, index=index, side_is_chief=False))


@pytest.mark.parametrize("encoding", ["lens_axis", "emitter_axis", "to_stop_axis", "general_pose"])
@pytest.mark.parametrize("kind", ["flag_cleared", "decentred_aperture", "decentring_coordbrk"])
def test_a_no_stop_file_gives_the_sessions_chief_in_every_encoding(session, system, encoding, kind) -> None:
    variant = {
        "flag_cleared": e1h.stop_on(system, None),
        "decentred_aperture": e1h.stop_on(e1h.with_stop_aperture(system, *e1h.DECENTRE), None),
        "decentring_coordbrk": e1h.no_stop_decentred_file(),
    }[kind]
    direct = e1h.read_direct(session, variant, e1h.session_source(*ROW))
    source, pose = e1h.encodings(*ROW)[encoding]
    path = e1h.whole(variant, source, e1h.ON, pose)
    _ok(e1h.compare(path, direct, f"{kind}, {encoding}", pose=pose))
    assert path.system.stop_index == 1 and path.origin[1].role == "zmx"


def test_a_laser_stays_on_the_axis_whatever_the_stop_aperture(session, system) -> None:
    variant = e1h.with_stop_aperture(system, *e1h.DECENTRE)
    laser = LaserSource(e1h.WL, (1.0, 1.0), -20.0, (1.0, 1.0))
    direct = e1h.read_direct(session, variant, laser, (0.0, 0.0, -20.0))
    path = e1h.whole(variant, BenchSource(laser, frame_at((0, 0, -20.0), x=(1, 0, 0))))
    record = e1h.compare(path, direct, "laser", point_source=False, side_is_chief=False)
    _ok(record)
    assert np.abs(chief_ray(path).pos[1:, 0, :2]).max() <= 1e-12


# ---- estimators can fail --------------------------------------------------------------------------------------------


def test_every_negative_control_fires(session, system) -> None:
    controls = e1h.negative_controls(session, system)
    assert len(controls) >= 15
    assert [c["name"] for c in controls if not c["ok"]] == []


def test_the_row_alone_cannot_see_the_stop(session, system) -> None:
    """Why the families exist: rule 7's anchor, behind a removed ``Pass``, takes the very same point."""
    finding = e1h.finding_blind_spot(session, system)
    assert finding["roles"] == "oazzzd" and finding["error_mm"] <= LIMIT


def test_chief_error_counts_a_rejected_path_as_infinite(session, system, direct) -> None:
    assert e1h.chief_error(BridgeRejected("path_no_chief", "x"), direct) == math.inf


# ---- the three fixed bridge defects, each with its defect planted back ----------------------------------------------


def test_rule6_leaves_the_aim_target_and_still_clips(session) -> None:
    check = e1h.check_rule6_keeps_target(session)
    assert check["fired"], "the case must exercise rule 6 on the stop"
    assert check["after_mm"] <= LIMIT and check["off_mm"] <= LIMIT and check["gap_mm"] <= e1h.LIMIT_GAP_MM
    assert check["planted_back_mm"] == pytest.approx(0.5, abs=1e-3)
    assert check["extent_still_clips"]
    assert check["wide_times_10_rel_l2"] <= e1h.LIMIT_U < check["extent_removed_rel_l2"]


def test_the_extent_edge_is_what_the_rays_in_the_clip_check_straddle(session) -> None:
    """The control of the clip check: with the extent gone, every ray of it gets through the stop."""
    system = e1h._stop_in_a_decentred_glass_run()
    bench = BenchSource(PointSource(e1h.WL, (0.0, 0.0), 1.0, 0.05), frame_at((0, 0, -100.0), x=(1, 0, 0)))
    path = e1h.whole(system, bench, e1h.ON)
    stop = path.system.stop_index
    surfaces = list(path.system.surfaces)
    surfaces[stop] = replace(surfaces[stop], apertures=surfaces[stop].apertures[:1])  # the wide one alone
    xs = np.array([5.4, -4.4, -4.6, 5.6])
    rays = RayBundle(np.column_stack([xs, np.zeros(4), np.full(4, -100.0)]), np.tile((0.0, 0.0, 1.0), (4, 1)), e1h.WL)
    failed = trace(replace(path.system, surfaces=tuple(surfaces)), rays, default_glass()).fail_surface
    assert stop not in failed.tolist()


def test_an_anchor_stop_gives_a_point_source_the_fan_the_cone_says() -> None:
    check = e1h.check_anchor_beam_size()
    assert check["roles"] == "oamd"
    assert check["enpd_mm"] == pytest.approx(check["enpd_by_hand_mm"], abs=LIMIT)
    assert check["error_mm"] <= LIMIT and check["fan_width_mm"] > 1.0
    assert check["planted_back_fan_width_mm"] == 0.0


def test_fan_width_by_hand_is_the_plain_cone_on_axis() -> None:
    assert e1h.fan_width_by_hand(0.0, 50.0, 50.0, 2.0) == pytest.approx(8.0)
    assert e1h.fan_width_by_hand(0.0, 50.0, 0.0, 2.0) == pytest.approx(4.0)
    assert e1h.fan_width_by_hand(1.0, 50.0, 50.0, 2.0) != pytest.approx(8.0, abs=1e-6)  # an off-axis emitter tilts it


def test_a_no_stop_file_aims_where_a_session_aims(session) -> None:
    check = e1h.check_no_stop_file(session)
    assert check["roles"] == "ozzzd" and check["stop_row"] == 1
    assert check["error_mm"] <= LIMIT
    assert check["planted_back_mm"] == pytest.approx(1.757, abs=2e-3)


def test_fixed_criteria_pass_and_their_controls_fire(session, system) -> None:
    fixed = e1h.measure_fixed(session)
    slb = e1h.finding_s_l_b()
    assert [c.name for c in e1h.fixed_criteria(fixed, slb) if not c.passed] == []
    assert [c["name"] for c in e1h.fixed_controls(fixed) if not c["ok"]] == []
    assert slb["fan_width_at_collimator_mm"] > 1.0


# ---- the candidate seed ---------------------------------------------------------------------------------------------


def test_candidate_is_the_old_aim_without_a_mirror_before_the_stop(system) -> None:
    args = (system, (0.0, 10.0, -e1h.OBJECT_TO_STOP_MM), e1h.WL, default_glass())
    ours, theirs = e1h.aim_seeded_on_axis(*args), aim_chief_ray(*args)
    assert np.array_equal(ours.pos, theirs.pos) and np.array_equal(ours.dir, theirs.dir)


@pytest.mark.parametrize(("legs", "to_emitter"), [((40.0,), 40.0), ((10.0,), 10.0), ((160.0,), 160.0)])
def test_candidate_finds_the_on_axis_chief_exactly_where_the_legs_are_equal(system, legs, to_emitter) -> None:
    with e1h.seeded_on_axis():
        path, emitter, distance = e1h.chain_path(system, (e1h.FOLD_NORMAL,), legs, to_emitter, 0.0, 0.0)
        assert not isinstance(path, BridgeRejected), path
        reference = e1h.planes_chief(system, PointSource(e1h.WL, (0.0, 0.0), distance, 0.02)).pos[:, 0]
        pos = e1h.to_bench(path.T_path, chief_ray(path).pos[:, 0])
        worst = max(float(np.linalg.norm(pos[j] - reference[k])) for j, k in e1h.file_rows(path).items())
        assert worst <= LIMIT
        assert np.linalg.norm(pos[0] - emitter) <= LIMIT
        assert np.array_equal(chief_ray(path).dir[0, 0], [0.0, 0.0, 1.0])  # the seed itself: no residual


def test_candidate_refuses_an_emitter_conjugate_to_the_stop() -> None:
    """Every ray from the point reaches the same place on the stop: there is no chief to aim, and it must say so."""
    system = build_system(
        [
            make_surface(0, thickness=100.0),
            paraxial_surface(1, 50.0, 100.0),
            make_surface(2, thickness=10.0, is_stop=True),
            make_surface(3),
        ],
        wavelengths_um=(e1h.WL,),
    )
    with pytest.raises(ValueError, match="Jacobian"):
        e1h.aim_seeded_on_axis(system, (0.5, 0.0, -100.0), e1h.WL, default_glass())


def test_findings_are_numbers_and_the_candidate_clears_the_plan_scene(session, system) -> None:
    findings = e1h.measure_findings(session, system)
    side = findings["v11_side_view_centre_ray"]
    assert all(math.isfinite(v) for v in side.values())
    candidate = findings["s_l_b_a_arm"]["rule_7_as_planned_with_candidate"]
    assert candidate["h_at_collimator_mm"] == 0.0 and candidate["run_arm"] == "ok" and candidate["stop_part"] == "L1"
    assert isinstance(findings["aim_fails_on_a_plain_v11_session"]["session_with_candidate"], list)


# ---- the result -----------------------------------------------------------------------------------------------------


def test_main_writes_a_valid_quick_result(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPTRAY_BENCH_QUICK", "1")
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))
    e1h.main()
    result = json.loads((tmp_path / "E1h.json").read_text(encoding="utf-8"))
    assert result["exp"] == "E1h" and result["verdict"] == "합격"
    assert all(c["passed"] for c in result["criteria"])
    assert all(c["ok"] for c in result["negative_controls"])
    assert result["checked_range"]["not_checked"]
    assert (tmp_path / "E1h.detail.json").is_file()
    assert "verdict" in capsys.readouterr().out


def test_chief_opl_of_the_row_is_the_session_polyline(session, system, direct) -> None:
    path = e1h.whole(system, e1h.encodings(*ROW)["lens_axis"][0])
    assert abs(chief_opl_mm(path) - direct.opl) <= LIMIT
    assert abs(chief_opl_mm(path) - e1h.oracle_points(*ROW)[1]) <= LIMIT
