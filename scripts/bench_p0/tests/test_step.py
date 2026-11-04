"""Tests of proto/step_child.py and e8_step.py (experiment E8, lane sheet row p0-step).

Run: ``uv run pytest scripts/bench_p0/tests/test_step.py -n 1``. Files, caches and results live in ``tmp_path``. Every
test that needs OCP goes through a child process, so this test process has to stay free of OCP too, which the last test
checks. Nothing here asserts on wall-clock speed except that a clock contains a planted delay.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import common
import e8_step as e8
import numpy as np
import psutil
import pytest
from proto import step_child as sc

PROTO = Path(sc.__file__).parent
IDENTITY = e8.pose_matrix((0.0, 0.0, 1.0), 0.0, (0.0, 0.0, 0.0))
SMALL = sc.MeshSettings(linear_mm=0.05, angular_rad=0.35, budget=800_000)


def box(a: float = 10.0, b: float = 7.0, c: float = 4.0, matrix: list | None = None) -> dict:
    return {"kind": "box", "params": {"a": a, "b": b, "c": c}, "matrix": matrix or IDENTITY}


def sphere(r: float = 5.0, matrix: list | None = None) -> dict:
    return {"kind": "sphere", "params": {"r": r}, "matrix": matrix or IDENTITY}


@pytest.fixture
def step_file(tmp_path: Path) -> Path:
    path = tmp_path / "mount.step"
    sc.build_step([box(), sphere(matrix=e8.pose_matrix((1.0, 2.0, 3.0), 30.0, (40.0, 0.0, 0.0)))], path, facts=False)
    return path


# ---- the sign and closed forms of the estimators, no child involved --------------------


def test_signed_volume_of_a_unit_cube_and_its_inverse():
    vertices = np.array([(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    triangles = np.array([t for a, b, c, d in faces for t in ((a, b, c), (a, c, d))])
    assert e8.signed_volume(vertices, triangles) == pytest.approx(1.0)
    assert e8.signed_volume(vertices, triangles[:, [0, 2, 1]]) == pytest.approx(-1.0)
    assert e8.open_edges(vertices, triangles) == 0
    assert e8.open_edges(vertices, triangles[1:]) == 3


def test_open_edges_joins_copies_that_a_rounding_step_would_separate():
    tol = 1e-7
    a, b = (0.5 * tol - 1e-13, 0.0, 0.0), (0.5 * tol + 1e-13, 0.0, 0.0)
    assert round(a[0] / tol) != round(b[0] / tol)
    vertices = np.array([a, b, (0.0, 5.0, 0.0), (0.0, 0.0, 5.0), (-5.0, 0.0, 0.0)])
    # a tetrahedron whose apex is held twice, once on each side of the rounding step
    tetrahedron = np.array([[0, 2, 3], [0, 3, 4], [1, 4, 2], [2, 4, 3]])
    assert e8.open_edges(vertices, tetrahedron) == 0


def test_open_edges_ignores_a_triangle_collapsed_at_a_pole():
    vertices = np.array([(0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)])
    closed = [[0, 2, 3], [1, 3, 4], [1, 4, 2], [2, 4, 3]]
    assert e8.open_edges(vertices, np.array(closed)) == 0
    # the two copies of the pole make this one a line, whose two remaining edges coincide
    assert e8.open_edges(vertices, np.array([*closed, [0, 1, 2]])) == 0


def test_analytic_part_matches_a_numeric_volume():
    part = {
        "kind": "cone",
        "params": {"r1": 3.0, "r2": 1.0, "h": 5.0},
        "matrix": e8.pose_matrix((1.0, 2.0, 3.0), 137.5, (10.0, -20.0, 30.0)),
    }
    z = np.linspace(0.0, 5.0, 200_001)
    radius = 3.0 + (1.0 - 3.0) * z / 5.0
    area = np.pi * radius**2
    volume = np.trapezoid(area, z)
    centroid_local = np.trapezoid(area * z, z) / volume
    item = e8.analytic_part(part)
    assert item["volume"] == pytest.approx(volume, rel=1e-9)
    matrix = np.array(part["matrix"])
    expected = matrix[:, :3] @ np.array([0.0, 0.0, centroid_local]) + matrix[:, 3]
    assert np.allclose(item["centroid"], expected, atol=1e-8)


def test_rotation_is_proper_and_keeps_its_axis():
    r = e8.rotation((1.0, 2.0, 3.0), 137.5)
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-14)
    assert np.linalg.det(r) == pytest.approx(1.0)
    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    assert np.allclose(r @ axis, axis, atol=1e-14)


def test_vertex_normals_follow_the_winding():
    vertices = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
    triangles = np.array([[0, 1, 2]])
    assert np.allclose(sc.vertex_normals(vertices, triangles), (0.0, 0.0, 1.0))
    assert np.allclose(sc.vertex_normals(vertices, triangles[:, [0, 2, 1]]), (0.0, 0.0, -1.0))


@pytest.mark.parametrize(
    ("at_probe", "below", "budget", "expected"),
    [
        (10, None, 800_000, 0),  # far under the budget even at the fastest growth
        (20_000, None, 800_000, None),  # might not fit: measure the growth first
        (20_000, 40_000, 800_000, 0),  # growth 2: level 0 predicted 160,000
        (200_000, 400_000, 800_000, 1),  # growth 2: level 0 predicted 1,600,000, level 1 800,000
        (300_000, 600_000, 800_000, 2),  # growth 2: level 1 predicted 1,200,000; stay on the probe below
    ],
)
def test_choose_start_level(at_probe, below, budget, expected):
    assert sc.choose_start_level(at_probe, below, budget) == expected


def test_level_deflection_grows_both_and_caps_the_angle():
    settings = sc.MeshSettings(0.01, 0.2, 100)
    assert sc.level_deflection(settings, 0) == (0.01, 0.2)
    linear, angular = sc.level_deflection(settings, 3)
    assert linear == pytest.approx(0.08)
    assert angular == pytest.approx(0.675)
    assert sc.level_deflection(settings, 10)[1] == sc.ANGULAR_CAP_RAD


def test_settings_key_covers_each_field():
    base = sc.MeshSettings(0.02, 0.2, 800_000)
    assert base.key() == sc.MeshSettings(0.02, 0.2, 800_000).key()
    others = (sc.MeshSettings(0.03, 0.2, 800_000), sc.MeshSettings(0.02, 0.3, 800_000), sc.MeshSettings(0.02, 0.2, 1))
    assert all(other.key() != base.key() for other in others)


# ---- isolation ---------------------------------------------------------------------------


def run_python(code: str, **kwargs) -> subprocess.CompletedProcess:
    command, env = sc._child_command()
    return subprocess.run(
        [command[0], "-P", "-c", textwrap.dedent(code)],
        capture_output=True,
        encoding="utf-8",
        env={**env, **kwargs},
        timeout=300,
    )


def test_a_parent_that_imports_step_child_and_common_has_no_ocp(step_file, tmp_path):
    done = run_python(
        f"""
        import json, sys
        sys.path.insert(0, {str(common.BENCH_P0)!r})
        import common
        from proto import step_child as sc
        import e8_step
        common.env_info()
        before = sc.ocp_in_process()
        mesh = sc.import_step({str(step_file)!r}, {str(tmp_path / "isolated")!r}, sc.MeshSettings(), threads=1)
        print(json.dumps([before, sc.ocp_in_process(), mesh.source, mesh.report["ocp_loaded"]]))
        """
    )
    assert done.returncode == 0, done.stderr
    before, after, source, child_had_ocp = json.loads(done.stdout.strip().splitlines()[-1])
    assert before == [] and after == []
    assert source == "child" and child_had_ocp


def test_the_ocp_check_catches_a_planted_import():
    done = run_python(
        f"""
        import json, sys
        sys.path.insert(0, {str(PROTO)!r})
        import step_child as sc
        before = sc.ocp_in_process()
        import OCP
        print(json.dumps([before, sc.ocp_in_process()]))
        """
    )
    assert done.returncode == 0, done.stderr
    before, after = json.loads(done.stdout.strip().splitlines()[-1])
    assert before == []
    assert "OCP" in after
    assert any(item.lower().endswith(".pyd") for item in after)


def test_popen_pid_is_the_process_doing_the_work(step_file, tmp_path):
    sha256 = sc.file_sha256(step_file)
    job = sc.start_mesh_child(step_file, sha256, tmp_path / "cache", SMALL)
    report = job.wait(300.0)
    job.close()
    assert report["pid"] == job.process.pid != os.getpid()


# ---- the cache ------------------------------------------------------------------------------


def test_second_import_starts_no_child_and_returns_the_same_bits(step_file, tmp_path, monkeypatch):
    first = sc.import_step(step_file, tmp_path / "cache", SMALL)
    assert first.source == "child"
    assert e8.child_arrays_mismatch(first) == []

    def refuse(mode):
        raise AssertionError(f"child started on a hit: {mode}")

    monkeypatch.setattr(sc, "_spawn", refuse)
    second = sc.import_step(step_file, tmp_path / "cache", SMALL)
    assert second.source == "cache"
    for name in ("vertices", "normals", "triangles", "part_ranges"):
        assert np.array_equal(getattr(first, name), getattr(second, name))
    assert not second.vertices.flags.writeable
    assert second.vertices.dtype == np.float64 and second.normals.dtype == np.float32
    assert second.triangles.dtype == np.int32


@pytest.mark.parametrize(
    ("damage", "reason"),
    [(e8.flip_middle_byte, "CRC"), (e8.cut_in_half, "zip")],
)
def test_damaged_cache_is_detected_removed_and_rebuilt(step_file, tmp_path, damage, reason):
    cache = tmp_path / "cache"
    good = sc.import_step(step_file, cache, SMALL)
    sha256 = sc.file_sha256(step_file)
    target = sc.cache_file(cache, sha256, SMALL)
    damage(target)
    with pytest.raises(sc.CacheInvalid, match=reason):
        sc.read_cache(target, sha256, SMALL)
    assert sc.load_cached(step_file, cache, SMALL) is None
    assert not target.exists(), "a damaged file must be removed, also on Windows where a leaked handle blocks that"
    rebuilt = sc.import_step(step_file, cache, SMALL)
    assert rebuilt.source == "child"
    assert np.array_equal(rebuilt.vertices, good.vertices)


def test_cache_of_another_file_under_this_key_is_refused(step_file, tmp_path):
    cache = tmp_path / "cache"
    other = tmp_path / "other.step"
    sc.build_step([box(3.0, 2.0, 1.0)], other, facts=False)
    sc.import_step(other, cache, SMALL)
    sha256 = sc.file_sha256(step_file)
    target = sc.cache_file(cache, sha256, SMALL)
    target.write_bytes(sc.cache_file(cache, sc.file_sha256(other), SMALL).read_bytes())
    with pytest.raises(sc.CacheInvalid, match="step_sha256"):
        sc.read_cache(target, sha256, SMALL)
    assert sc.import_step(step_file, cache, SMALL).source == "child"


def test_changed_settings_and_changed_file_miss_the_cache(step_file, tmp_path):
    cache = tmp_path / "cache"
    first = sc.import_step(step_file, cache, SMALL)
    finer = sc.MeshSettings(SMALL.linear_mm / 4.0, SMALL.angular_rad / 2.0, SMALL.budget)
    assert sc.load_cached(step_file, cache, finer) is None
    other_level = sc.import_step(step_file, cache, finer)
    assert other_level.source == "child" and len(other_level.triangles) > len(first.triangles)

    sc.build_step([box(a=11.0), sphere(matrix=e8.pose_matrix((1.0, 2.0, 3.0), 30.0, (40.0, 0.0, 0.0)))], step_file)
    assert sc.load_cached(step_file, cache, SMALL) is None
    changed = sc.import_step(step_file, cache, SMALL)
    assert changed.source == "child"
    longest = [mesh.vertices[np.unique(e8.part_mesh(mesh, 0)[1])][:, 0].max() for mesh in (first, changed)]
    assert longest == pytest.approx([10.0, 11.0])


# ---- crashes, kills and files that cannot be used ------------------------------------------


def test_crash_during_save_leaves_no_cache_and_the_next_import_works(step_file, tmp_path):
    cache = tmp_path / "cache"
    sha256 = sc.file_sha256(step_file)
    job = sc.start_mesh_child(step_file, sha256, cache, SMALL, plant={"crash_during_save": True})
    with pytest.raises(sc.StepImportError, match="exit code 9"):
        job.wait(300.0)
    assert job.tmp.exists(), "the crash must really happen after the temporary file was started"
    assert not job.target.exists()
    job.close()
    assert not job.tmp.exists()
    assert sc.import_step(step_file, cache, SMALL).source == "child"


def test_killing_a_running_child_ends_it_and_cleans_up(step_file, tmp_path):
    sha256 = sc.file_sha256(step_file)
    job = sc.start_mesh_child(step_file, sha256, tmp_path / "cache", SMALL, plant={"delay_s": 120.0})
    process = psutil.Process(job.process.pid)
    assert process.is_running()
    job.close()
    assert not psutil.pid_exists(job.process.pid)
    assert not job.target.exists() and not job.tmp.exists() and not job.report_path.exists()


def test_timeout_kills_the_child_and_says_so(step_file, tmp_path):
    with pytest.raises(sc.StepImportError, match="still running"):
        sc.import_step(step_file, tmp_path / "cache", SMALL, timeout_s=0.5, plant={"delay_s": 120.0})


@pytest.mark.parametrize(
    ("name", "content", "reason"),
    [
        ("garbage.step", b"this is not a STEP file\n", "not a readable STEP"),
        ("empty.stp", b"", "not a readable STEP"),
        ("mount.sldprt", b"ISO-10303-21;\n", "not a STEP file"),
    ],
)
def test_unusable_files_are_refused_with_a_reason(tmp_path, name, content, reason):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(sc.StepImportError, match=reason):
        sc.import_step(path, tmp_path / "cache", SMALL)
    assert sc.load_cached(path, tmp_path / "cache", SMALL) is None


def test_missing_file_is_refused(tmp_path):
    with pytest.raises(sc.StepImportError, match="no such file"):
        sc.import_step(tmp_path / "missing.step", tmp_path / "cache", SMALL)


def test_uppercase_stp_suffix_is_accepted(step_file, tmp_path):
    other = tmp_path / "MOUNT.STP"
    other.write_bytes(step_file.read_bytes())
    assert sc.import_step(other, tmp_path / "cache", SMALL).source == "child"


def test_korean_path_with_spaces_reads_and_writes(step_file, tmp_path):
    folder = tmp_path / "한글 폴더" / "마운트 파일"
    folder.mkdir(parents=True)
    source = folder / "부품 1.step"
    source.write_bytes(step_file.read_bytes())
    assert len(sc.import_step(source, tmp_path / "cache", SMALL).triangles) > 0
    out = folder / "내보낸 파일.step"
    sc.rewrite_step(source, out)
    assert out.stat().st_size > 0


# ---- round trip ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def round_trip(tmp_path_factory):
    folder = tmp_path_factory.mktemp("round_trip")
    parts = e8.round_trip_parts()
    good = folder / "good.step"
    gen0 = sc.build_step(parts, good)
    return folder, parts, good, gen0


def test_round_trip_of_all_kinds_stays_within_the_limit(round_trip):
    _, parts, good, gen0 = round_trip
    before = e8.compare_to_analytic(gen0, parts)
    after = e8.compare_to_analytic(sc.probe_step(good), parts)
    for row in (before, after):
        assert row["part_count_error"] == 0 and row["one_to_one"] and row["vertex_count_error"] == 0
        assert row["vertex_mm"] <= e8.LIMIT_ROUND_TRIP_MM
        assert row["centroid_mm"] <= e8.LIMIT_ROUND_TRIP_MM
        assert row["volume_rel"] <= 1e-6


def test_rounded_coordinates_are_caught(round_trip):
    folder, parts, good, _ = round_trip
    rounded = folder / "rounded.step"
    assert e8.rounded_copy(good, rounded, 5) > 100
    found = e8.compare_to_analytic(sc.probe_step(rounded), parts)
    assert found["vertex_mm"] > e8.LIMIT_ROUND_TRIP_MM


@pytest.mark.parametrize(("shift", "over_limit"), [(1e-5, True), (2e-7, False)])
def test_a_moved_part_reads_as_exactly_that_shift(round_trip, shift, over_limit):
    folder, parts, _, _ = round_trip
    moved = [dict(part) for part in parts]
    matrix = [list(row) for row in parts[8]["matrix"]]
    matrix[0][3] += shift
    moved[8] = {**parts[8], "matrix": matrix}
    path = folder / f"moved-{shift:g}.step"
    sc.build_step(moved, path, facts=False)
    found = e8.compare_to_analytic(sc.probe_step(path), parts)
    assert found["vertex_mm"] == pytest.approx(shift, rel=0.05)
    assert (found["vertex_mm"] > e8.LIMIT_ROUND_TRIP_MM) is over_limit


def test_a_missing_part_is_counted(round_trip):
    folder, parts, _, _ = round_trip
    fewer = folder / "fewer.step"
    sc.build_step(parts[:-1], fewer, facts=False)
    assert e8.compare_to_analytic(sc.probe_step(fewer), parts)["part_count_error"] == 1


def test_a_file_lying_about_its_unit_is_caught(round_trip):
    folder, parts, good, _ = round_trip
    lied = folder / "wrong-unit.step"
    assert e8.wrong_unit_copy(good, lied) == 1
    assert e8.compare_to_analytic(sc.probe_step(lied), parts)["vertex_mm"] > 1.0


@pytest.mark.parametrize("unit", ["INCH", "M"])
def test_other_file_units_come_back_in_mm(tmp_path, unit):
    parts = [box(25.4, 50.8, 127.0)]
    path = tmp_path / f"{unit}.step"
    sc.build_step(parts, path, unit=unit, facts=False)
    report = sc.probe_step(path)
    assert report["unit_names"], "the reader must name the unit of the file"
    assert e8.compare_to_analytic(report, parts)["vertex_mm"] <= e8.LIMIT_ROUND_TRIP_MM


def test_rewriting_keeps_surfaces_at_the_same_parameters(round_trip):
    folder, _, good, _ = round_trip
    again = folder / "again.step"
    sc.rewrite_step(good, again)
    first = sc.probe_step(good)
    second = sc.probe_step(again, uv_from=first)
    row = e8.compare_reports(first, second)
    assert second["uv_reused"]
    assert row["surface_mm"] is not None and row["surface_mm"] <= e8.LIMIT_ROUND_TRIP_MM
    assert row["part_count_error"] == 0 and row["face_count_error"] == 0


def test_comparing_reports_sees_a_moved_surface(tmp_path):
    first_file, second_file = tmp_path / "a.step", tmp_path / "b.step"
    sc.build_step([sphere()], first_file, facts=False)
    sc.build_step([sphere(matrix=e8.pose_matrix((0.0, 0.0, 1.0), 0.0, (1e-5, 0.0, 0.0)))], second_file, facts=False)
    first = sc.probe_step(first_file)
    row = e8.compare_reports(first, sc.probe_step(second_file, uv_from=first))
    assert row["surface_mm"] == pytest.approx(1e-5, rel=0.01)


# ---- the mesh ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mesh_case(tmp_path_factory):
    folder = tmp_path_factory.mktemp("mesh")
    parts = e8.round_trip_parts()[:6]  # the 1 mm scale: quick, and the small end of the checked range
    step = folder / "parts.step"
    gen0 = sc.build_step(parts, step)
    order = e8.compare_to_analytic(gen0, parts)["order"]
    settings = sc.MeshSettings(0.002, 0.1, 800_000)
    return folder, parts, step, order, settings, sc.import_step(step, folder / "cache", settings)


def test_mesh_matches_the_closed_forms(mesh_case):
    _, parts, _, order, _, mesh = mesh_case
    row = e8.mesh_vs_analytic(mesh, parts, order)
    assert row["open_edges"] == 0
    assert row["volume_over_bound"] <= 1.0
    assert row["prismatic_aabb_mm"] <= e8.LIMIT_ROUND_TRIP_MM
    assert row["curved_overshoot_mm"] <= e8.LIMIT_ROUND_TRIP_MM
    assert row["sphere_vertex_mm"] <= e8.LIMIT_ROUND_TRIP_MM
    assert row["sphere_normal_min_dot"] > 0.9
    assert all(e8.signed_volume(*e8.part_mesh(mesh, i)) > 0.0 for i in range(len(parts)))


def test_a_child_that_forgets_reversed_faces_is_caught(mesh_case):
    folder, parts, step, order, settings, _ = mesh_case
    bad = e8.fresh_import(step, folder / "reverse", settings, 1, plant={"no_reverse": True})
    assert e8.mesh_vs_analytic(bad, parts, order)["volume_over_bound"] > 1.0


def test_a_child_that_forgets_locations_is_caught(tmp_path):
    parts = e8.shared_instance_parts()
    step = tmp_path / "shared.step"
    sc.build_step(parts, step, assembly=True)
    order = e8.compare_to_analytic(sc.probe_step(step), parts)["order"]
    settings = sc.MeshSettings(0.05, 0.35, 800_000)
    fine = sc.import_step(step, tmp_path / "fine", settings)
    assert e8.mesh_vs_analytic(fine, parts, order)["prismatic_aabb_mm"] <= e8.LIMIT_ROUND_TRIP_MM
    bad = e8.fresh_import(step, tmp_path / "bad", settings, 1, plant={"no_location": True})
    assert e8.mesh_vs_analytic(bad, parts, order)["prismatic_aabb_mm"] > e8.LIMIT_ROUND_TRIP_MM


def test_budget_is_met_by_a_coarser_level_and_reached_the_same_way_as_directly(step_file, tmp_path):
    fine = sc.MeshSettings(0.005, 0.1, 10**9)
    full = sc.import_step(step_file, tmp_path / "full", fine)
    assert full.header["level"] == 0
    budget = len(full.triangles) // 5
    held = sc.import_step(step_file, tmp_path / "held", sc.MeshSettings(0.005, 0.1, budget))
    assert held.header["level"] > 0 and held.header["budget_met"]
    assert len(held.triangles) <= budget
    direct = sc.MeshSettings(held.header["linear_mm_used"], held.header["angular_rad_used"], 10**9)
    same = sc.import_step(step_file, tmp_path / "direct", direct)
    assert same.header["level"] == 0
    assert np.array_equal(held.vertices, same.vertices) and np.array_equal(held.triangles, same.triangles)


def test_an_impossible_budget_is_reported_not_hidden(step_file, tmp_path):
    mesh = sc.import_step(step_file, tmp_path / "cache", sc.MeshSettings(0.05, 0.35, 1))
    assert len(mesh.triangles) > 1
    assert mesh.header["budget_met"] is False


def test_thread_count_does_not_change_the_bits(step_file, tmp_path):
    row = e8.determinism(tmp_path, step_file, (1, 1, 2))
    assert row["bit_identical"] and row["triangle_difference"] == 0 and row["aabb_mm"] == 0.0


def test_a_request_too_long_for_a_command_line_reaches_the_child(step_file):
    """CreateProcess refuses a command line over 32 kB (WinError 206); a probe carries a table per face."""
    report = sc.probe_step(step_file, uv_from={"face_uv": [[0.0, 1.0, 0.0, 1.0]] * 5000})
    assert report["n_solids"] == 2 and not report["uv_reused"]


def test_faces_outside_any_solid_get_their_own_range(tmp_path):
    step = tmp_path / "sheet.step"
    sc.build_step([box(), {"kind": "sheet", "params": {"w": 5.0, "d": 3.0}, "matrix": IDENTITY}], step, facts=False)
    report = sc.probe_step(step)
    assert report["n_solids"] == 1 and report["n_faces"] == 7
    mesh = sc.import_step(step, tmp_path / "cache", SMALL)
    assert len(mesh.part_ranges) == 2 and mesh.part_ranges[1][1] == len(mesh.triangles)
    vertices, triangles = e8.part_mesh(mesh, 1)
    assert np.allclose(np.ptp(vertices[np.unique(triangles)], axis=0), (5.0, 3.0, 0.0))
    assert e8.open_edges(vertices, triangles) == 4, "a bare rectangle is open along its four sides"
    assert e8.open_edges(*e8.part_mesh(mesh, 0)) == 0


def test_mirrored_bodies_keep_their_volume_and_winding(tmp_path):
    parts = e8.mirrored_parts()
    assert all(np.linalg.det(np.array(part["matrix"])[:, :3]) < 0.0 for part in parts)
    step = tmp_path / "mirrored.step"
    sc.build_step(parts, step, facts=False)
    row = e8.compare_to_analytic(sc.probe_step(step), parts)
    assert row["part_count_error"] == 0 and row["vertex_count_error"] == 0
    assert row["vertex_mm"] <= e8.LIMIT_ROUND_TRIP_MM and row["volume_rel"] <= 1e-6
    mesh = sc.import_step(step, tmp_path / "cache", SMALL)
    checked = e8.mesh_vs_analytic(mesh, parts, row["order"])
    assert checked["volume_over_bound"] <= 1.0 and checked["open_edges"] == 0
    assert checked["sphere_normal_min_dot"] > 0.9
    assert all(e8.signed_volume(*e8.part_mesh(mesh, i)) > 0.0 for i in range(len(parts)))


def test_every_part_kind_builds_with_the_volume_it_should_have(tmp_path):
    parts = e8.family_parts("mixed", 6) + e8.family_parts("dense", 2)
    report = sc.build_step(parts, tmp_path / "kinds.step")
    assert report["n_solids"] == 6 + 3 + 2  # a screw is a core and a thread
    plate = next(solid for solid in report["solids"] if solid["faces"] > 40)
    assert plate["volume"] == pytest.approx(e8.analytic_part(parts[0])["volume"], rel=1e-9)
    mesh = sc.import_step(tmp_path / "kinds.step", tmp_path / "cache", SMALL)
    assert e8.mesh_vs_facts(mesh, report)["inverted_parts"] == 0
    assert e8.mesh_open_edges(mesh) == 0


# ---- the clock and the experiment -------------------------------------------------------------


def test_the_import_clock_contains_the_child(step_file, tmp_path):
    delayed = e8.cold_import(step_file, tmp_path / "cache", SMALL, 1, plant={"delay_s": 3.0})
    assert delayed["wall_s"] >= 3.0  # a lower bound only: not a speed assertion, a slow machine cannot break it
    assert delayed["phases"]["import_ocp_s"] > 0.0


def test_unbuffered_read_returns_a_positive_time(step_file):
    seconds = e8.unbuffered_read_s(step_file)
    if sys.platform == "win32":
        assert seconds is not None and seconds > 0.0
    assert e8.unbuffered_read_s(step_file.with_name("missing.bin")) is None


def test_real_mount_time_is_never_judged_against_a_scaled_limit():
    row = {
        "bytes": 20_000_000,
        "samples": [{"wall_s": 40.0, "triangles": 1000}],
        "hit": {"max_s": 0.1},
        "generations_rewrite": {"vertex_mm": 0.0, "centroid_mm": 0.0, "surface_mm": 0.0},
    }
    criteria = _real_criteria(row)
    assert criteria.value == "검증" and "시간 한도 없는 크기" in criteria.note
    assert _real_criteria({**row, "bytes": 2_000_000}).value == "불합격"
    assert _real_criteria({**row, "samples": [{"wall_s": 1.0, "triangles": 900_000}]}).value == "불합격"


def _real_criteria(real: dict) -> common.Criterion:
    timed = {"f": {"runs": [dict(wall_s=1.0, triangles=1, budget_met=True)], "hit": {"max_s": 0.1}}}
    position = {
        "part_count_error": 0,
        "face_count_error": 0,
        "vertex_mm": 0.0,
        "centroid_mm": 0.0,
        "surface_mm": 0.0,
    }
    mesh = {
        "volume_over_bound": 0.1,
        "open_edges": 0,
        "faces_unmeshed": 0,
        "inverted_parts": 0,
        "prismatic_aabb_mm": 0.0,
        "sphere_vertex_mm": 0.0,
        "sphere_normal_min_dot": 1.0,
    }
    row = {"file": position, "rewritten": position, "mesh": mesh}
    acc = {
        "round_trip": {"case": row},
        "families": {
            "f": {"generations": position, "generations_rewrite": position, "mesh": mesh, "array_mismatches": []}
        },
    }
    determinism = {"triangle_difference": 0, "aabb_mm": 0.0, "bit_identical": True}
    criteria = e8._criteria(timed, acc, [determinism], [], 1, real)
    return next(c for c in criteria if c.name == "step_real_mount")


@pytest.mark.slow
def test_quick_run_writes_a_full_result_and_never_a_verdict(tmp_path):
    results = tmp_path / "results"
    env = {
        **os.environ,
        "OPTRAY_BENCH_QUICK": "1",
        "OPTRAY_BENCH_RESULTS_DIR": str(results),
        "OPTRAY_BENCH_CKPT_DIR": str(tmp_path / "ckpt"),
        "OPTRAY_E8_WORK": str(tmp_path / "work"),
    }
    mount = tmp_path / "mount.step"
    sc.build_step([box()], mount, facts=False)
    done = subprocess.run(
        [sys.executable, str(common.BENCH_P0 / "e8_step.py"), "--real-mount", str(mount)],
        capture_output=True,
        encoding="utf-8",
        env=env,
        timeout=900,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads((results / "E8.json").read_text(encoding="utf-8"))
    assert result["verdict"] == "미완료"
    assert result["timing"]["official"] is False
    names = {criterion["name"] for criterion in result["criteria"]}
    assert {"2 MB STEP 첫 가져오기", "삼각형 수", "캐시 적중", "step_real_mount"} <= names
    assert all(control["ok"] for control in result["negative_controls"]), [
        control["name"] for control in result["negative_controls"] if not control["ok"]
    ]
    assert all(c["passed"] for c in result["criteria"]), [c["name"] for c in result["criteria"] if not c["passed"]]
    assert result["env"]["cadquery_ocp"] == "8.0.1.1.0"
    detail = json.loads((results / "E8.detail.json").read_text(encoding="utf-8"))
    assert detail["real_mount"]["bytes"] == mount.stat().st_size


def test_this_test_process_never_loaded_ocp():
    assert sc.ocp_in_process() == []
