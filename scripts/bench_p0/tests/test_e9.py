"""Tests of scripts/bench_p0/e9_f64.py and shaders/arith_f64.wgsl (lane sheet row p0-f64, plan 174-176, row 413).

Run: ``uv run pytest scripts/bench_p0/tests/test_e9.py -n 1``. Everything on the GPU goes through
``common.gpu_exclusive()``. No time limit here: speed belongs to the experiment and the lead's drain.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys

import common
import e9_f64 as e9
import numpy as np
import pytest
from proto import fast_gpu as fg

from optray.contracts.optics_types import RayBundle
from optray.glass.catalog import default_glass_provider
from optray.trace.tracer import trace
from optray.zmx.load import load_zmx


@pytest.fixture(scope="module")
def device():
    with common.gpu_exclusive():
        yield fg.acquire_device(required_features=["shader-f64"])


@pytest.fixture(scope="module")
def demo_table():
    return fg.demo_scene()


# ---- the estimators, with no GPU ---------------------------------------------------


def test_classifier_tells_the_two_forms_apart():
    rng = np.random.default_rng(1)
    hi = rng.uniform(256.0, 512.0, 1000)
    low = rng.uniform(-0.49, 0.49, 1000) * np.spacing(hi)
    strict = (hi - hi) - low
    moved = hi - (hi + low)
    assert np.mean(strict != moved) > 0.99
    assert e9.classify_reassociation(strict, strict, moved) == "strict"
    assert e9.classify_reassociation(moved, strict, moved) == "reassociated"
    mixed = strict.copy()
    mixed[::2] = moved[::2]
    assert e9.classify_reassociation(mixed, strict, moved) == "mixed"
    with pytest.raises(ValueError, match="cannot tell"):
        e9.classify_reassociation(strict, strict, strict)


@pytest.mark.parametrize("float_type", [np.float64, np.float32])
def test_two_prod_error_is_the_exact_rounding_error(float_type):
    """Checked in integers: the product's bits, shifted, against the rounded product and the claimed error."""
    rng = np.random.default_rng(2)
    a = rng.uniform(1.0, 2.0, 200).astype(float_type)
    b = rng.uniform(1.0, 2.0, 200).astype(float_type)
    p = a * b
    err = e9.two_prod_error(a, b, p)
    for x, y, q, e in zip(a.tolist(), b.tolist(), p.tolist(), err.tolist(), strict=True):
        exact = float(x).as_integer_ratio(), float(y).as_integer_ratio()
        numerator = exact[0][0] * exact[1][0]
        denominator = exact[0][1] * exact[1][1]
        rq, re = float(q).as_integer_ratio(), float(e).as_integer_ratio()
        # x y == q + e exactly
        assert numerator * rq[1] * re[1] == denominator * (rq[0] * re[1] + re[0] * rq[1])
    assert np.mean(err != 0.0) > 0.9


def test_full_points_keep_all_their_bits():
    """``fg.surface_points`` rounds to f32, whose square is exact in f64: f64 arithmetic must not be fed that."""
    extent = (fg.EXT_CIRC, 12.7, 12.7, 0.0, 0.0)
    points = e9.full_points(extent, 2000, "uniform", seed=3)
    assert np.mean(points.astype(np.float32).astype(np.float64) != points) > 0.99
    assert np.all(np.hypot(points[:, 0], points[:, 1]) <= 12.7)
    rim = e9.full_points(extent, 2000, "rim", seed=3)
    assert np.all(np.hypot(rim[:, 0], rim[:, 1]) >= 0.99 * 12.7 * (1.0 - 1e-12))
    vertex = e9.full_points(extent, 2000, "vertex", seed=3)
    assert np.hypot(vertex[:, 0], vertex[:, 1]).min() < 1e-5


def test_rigid_motion_keeps_the_geometry(demo_table):
    """The moved bench is the same bench: same events, differences at round-off, every surface moved."""
    motion = e9.rigid_motion(4)
    rotation, shift = motion
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-14)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    assert np.linalg.norm(shift) > 1.0
    pos, direction = fg.demo_rays(300, seed=5)
    cpu = fg.cpu_trace(demo_table, pos, direction, max_depth=fg.MAX_DEPTH)
    moved = fg.cpu_trace(e9.moved_table(demo_table, motion), *e9.moved_rays(pos, direction, motion))
    stats = e9.compare(e9.events_of_cpu(moved, motion), cpu)
    assert stats["n_unmatched"] == 0
    assert stats["pos_max_mm"] < 1e-9
    assert stats["nonzero_pos_fraction"] > 0.5  # it really did round differently


def test_compare_counts_what_is_only_on_one_side(demo_table):
    pos, direction = fg.demo_rays(100, seed=6)
    cpu = fg.cpu_trace(demo_table, pos, direction, max_depth=fg.MAX_DEPTH)
    events = e9.events_of_cpu(cpu)
    stats = e9.compare(events, cpu, demo_table)
    assert stats["n_unmatched"] == 0
    assert stats["pos_max_mm"] == 0.0
    assert stats["nonzero_pos_fraction"] == 0.0
    fewer = e9.compare(events[:-3], cpu)
    assert fewer["n_unmatched"] == 3
    shifted = events.copy()
    shifted["pos_opl"][0, 0] += 3e-9
    worse = e9.compare(shifted, cpu)
    assert worse["pos_max_mm"] == pytest.approx(3e-9, rel=1e-3)
    assert worse["n_pos_over"] + worse["n_escape_over"] == 1


def test_merge_takes_maxima_and_sums():
    a = {"n_roots": 2, "pos_max_mm": 1e-12, "terminal_agreement": 1.0, "counters_diff": {}, "worst_surface": "A"}
    b = {
        "n_roots": 3,
        "pos_max_mm": 2e-12,
        "terminal_agreement": 0.5,
        "counters_diff": {"tir": [1, 2]},
        "worst_surface": "B",
    }
    merged = e9.merge_stats([a, b])
    assert merged["n_roots"] == 5
    assert merged["pos_max_mm"] == 2e-12
    assert merged["terminal_agreement"] == 0.5
    assert merged["worst_surface"] == "B"
    assert merged["counters_diff"] == {"tir": [1, 2]}


def test_verdict_has_only_the_row_recovery():
    good = common.Criterion("x", 1.0, 2.0, "<=")
    bad = common.Criterion("y", 3.0, 2.0, "<=")
    assert e9.verdict_of([good]) == ("합격", [])
    verdict, recovery = e9.verdict_of([good, bad])
    assert verdict == "복구"
    assert "CPU f64" in recovery[0]


def test_speed_rows_can_fail_and_the_note_can_be_replaced():
    """The official run replaces rows starting with 속도 and the note starting with 속도(: keep the spellings."""
    case = {
        "n_roots": 10,
        "ratio_warm": 2.9,
        "ratio_new_job": 3.1,
        "ratio_process": 0.5,
        "gpu_f64_median_ms": 1.0,
        "cpu_budget_ms": [2.0],
        "cpu_one_ms": [3.0],
        "f64_over_f32": 1.5,
    }
    speed = {"x": case, "sweep": [{"n_roots": 10, "ratio_one": 1.0}], "software_control": {}}
    rows = e9.speed_criteria(speed)
    assert [row.passed for row in rows] == [False, True]
    assert all(row.name.startswith("속도") for row in rows)
    assert e9.speed_note(speed).startswith("속도(")
    assert "2.9배" in e9.speed_summary(rows)


def test_official_run_keeps_the_accuracy_and_replaces_the_clocks(tmp_path, monkeypatch):
    """The drain's branch, with no GPU and no perf lock: only its own clocks, summary and note may change."""
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("OPTRAY_BENCH_CKPT_DIR", str(tmp_path))
    accuracy = common.Criterion("기준 장면: 위치", 1e-13, e9.LIMIT_MM, "<=", "S-L", "mm")
    old_clock = common.Criterion("속도: GPU f64 / CPU f64 (잠정)", 10.0, e9.SPEED_MIN, ">=", "x", "배")
    common.write_result(
        e9.EXP,
        "합격",
        "앞; 속도 최소 10.0배(잠정, ≥ 3); 뒤",
        [accuracy, old_clock],
        negative_controls=[{"name": "c", "expected": "e", "observed": "o", "ok": True}],
        checked_range={"n": 1},
        params={"summary_head": "앞", "summary_tail": "뒤"},
        notes_ko=["다른 노트", "속도(잠정, 공식은 drain): 옛 시계"],
    )
    common.write_detail(e9.EXP, {"scenes": {"S-L": 1}, "speed": {"old": 1}})
    case = {
        "n_roots": 10,
        "ratio_warm": 4.0,
        "ratio_new_job": 2.0,
        "ratio_process": 0.5,
        "gpu_f64_median_ms": 1.0,
        "gpu_f64_ms": [9.0, 1.0, 2.0],
        "cpu_budget_ms": [2.0],
        "cpu_one_ms": [3.0],
        "f64_over_f32": 1.5,
    }
    speed = {"demo_scene": case, "sweep": [{"n_roots": 10, "ratio_one": 1.0}], "software_control": {}}

    class Record:
        def timing(self, samples_ms, **extra):
            assert samples_ms == [1.0, 2.0]  # the first run after the pipeline is not a warm clock
            return {"official": True, "samples_ms": samples_ms, **extra}

    monkeypatch.setattr(common, "official", lambda: True)
    monkeypatch.setattr(e9, "run_speed", lambda size: (speed, Record()))
    e9.main()
    result = common.read_result(e9.EXP)
    by_name = {c["name"]: c for c in result["criteria"]}
    assert by_name["기준 장면: 위치"]["value"] == 1e-13
    assert "속도: GPU f64 / CPU f64 (잠정)" not in by_name
    assert by_name["속도: GPU f64 / CPU f64 (공식)"]["value"] == 4.0
    assert by_name["속도: 새 작업, 버퍼와 파이프라인부터 (공식)"]["passed"] is False
    assert result["verdict"] == "복구"  # a failed clock means the row's recovery, whatever the accuracy
    assert result["summary_ko"] == "앞; 속도 최소 2.0배(공식, ≥ 3); 뒤"
    assert result["notes_ko"][0] == "다른 노트"
    assert len(result["notes_ko"]) == 2
    assert result["notes_ko"][1].startswith("속도(공식)")
    assert result["timing"]["official"] is True
    detail = json.loads((tmp_path / f"{e9.EXP}.detail.json").read_text(encoding="utf-8"))
    assert detail["scenes"] == {"S-L": 1}
    assert detail["speed"]["demo_scene"]["ratio_warm"] == 4.0


def test_every_mutant_applies():
    """A control whose anchor moved would silently test nothing."""
    assert len(e9.MUTANTS) >= 20
    assert len({m[0] for m in e9.MUTANTS}) == len(e9.MUTANTS)
    for _, file_name, old, new in e9.MUTANTS:
        assert old != new
        assert e9.mutate(file_name, old, new)[file_name] != (fg.SHADER_DIR / f"{file_name}.wgsl").read_text("utf-8")
    with pytest.raises(ValueError, match="anchor"):
        e9.mutate("trace", "no such text in the shader", "x")


def test_uncached_shader_differs_and_means_the_same(demo_table):
    first = e9.uncached_sources()["intersect"]
    original = (fg.SHADER_DIR / "intersect.wgsl").read_text("utf-8")
    assert first != original
    line = next(s for s in first.splitlines() if s.startswith("const SEED_BRANCH_SLACK"))
    value = float(line.split("=")[1].split(";")[0])
    assert value == pytest.approx(1e-6, rel=1e-8)


def test_manifest_has_the_lens_copies():
    files = e9.manifest_files()
    assert {"LA1131.zmx", "AL100200G.zmx", "AX2510-A.zmx", "45-940.zmx"} <= set(files)


def test_script_docstring_names_the_rerun():
    text = (common.BENCH_P0 / "e9_f64.py").read_text(encoding="utf-8")
    assert "uv run python scripts/bench_p0/e9_f64.py" in text
    assert "row 413" in text


def test_rev_key_covers_the_measuring_code_and_not_the_notes():
    """Regression: a marker found in rev_key's own text stopped the hash at line 140: stale checkpoints came back."""
    source = e9.measuring_source()
    for name in ("def rim_stress", "def child_view", "def run_speed", "def build_controls", "MUTANTS"):
        assert name in source, name
    assert "def build_notes" not in source
    assert "def finish" not in source
    assert len(e9.rev_key()) == 16


# ---- arithmetic ---------------------------------------------------------------------


def test_arith_probe_is_exact_where_ieee_requires_it(device):
    """Add, subtract and multiply are correctly rounded on this GPU; anything else would invalidate the limit."""
    with common.gpu_exclusive():
        report = e9.arith_report(device, "f64", 4096)
    for name in ("add", "sub", "mul"):
        assert report[name]["exact_fraction"] == 1.0, name
    assert report["sqrt"]["ulp_max"] <= 2.0
    assert report["normalize"]["ulp_max"] <= 8.0
    assert report["reassociation"]["differ_fraction"] > 0.9
    assert report["reassociation"]["written_form_equal_moved_fraction"] == 1.0


def test_arith_probe_sees_f32_really_is_narrower(device):
    """Negative control: the same probe at f32 must give f32 results, or the width never reached the shader."""
    values = np.array([[1.0 + 2.0**-40, 1.0, 0.0, 0.0]], dtype=np.float64)
    with common.gpu_exclusive():
        wide = e9.run_arith(device, "f64", "basic", values)
        narrow = e9.run_arith(device, "f32", "basic", values)
    assert wide[0, 0] == 2.0 + 2.0**-40
    assert narrow[0, 0] == 2.0


# ---- the f64 tracer ---------------------------------------------------------------


@pytest.mark.parametrize("way", [1.0, -1.0])
def test_converging_lens_focuses_at_plus_f_in_f64(device, way):
    """The preamble's sign test on the f64 path: f = 100 mm focuses at +100 mm, the element OPL has the D18 sign."""
    f = 100.0
    b = fg.TableBuilder()
    b.lens_ideal("L", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 20.0, f_mm=f)
    b.detector("D", (0.0, 0.0, way * f), (0.0, 0.0, -way), 20.0)
    h = np.array([0.0, 0.5, 2.0, 5.0, 10.0])
    pos = np.column_stack([h, np.zeros(len(h)), np.full(len(h), -way * 50.0)])
    direction = np.tile((0.0, 0.0, way), (len(h), 1))
    with common.gpu_exclusive():
        tracer = fg.FastTracer(device, real="f64", max_rays=64, max_segments=0, max_events=64, max_depth=8)
        tracer.set_table(b.build())
        tracer.set_rays(pos, direction)
        tracer.run()
        events = tracer.read_events()
    at_d = events[events["tag"][:, 2] >> 2 == 1]
    at_d = at_d[np.argsort(at_d["tag"][:, 0])]
    assert len(at_d) == len(h)
    assert np.max(np.abs(at_d["pos_opl"][:, :2])) < 1e-12
    expected = np.sqrt(f * f + h * h) - f - h * h / (2.0 * f)
    assert np.max(np.abs(at_d["pos_opl"][:, 3] - at_d["pos_opl"][0, 3] - expected)) < 1e-12
    wrong_sign = np.sqrt(f * f + h * h) - f + h * h / (2.0 * f)  # what the opposite element sign would give
    assert np.max(np.abs(at_d["pos_opl"][:, 3] - at_d["pos_opl"][0, 3] - wrong_sign)) > 0.1


def test_sign_test_function_agrees(device):
    result = e9.sign_test(device)
    assert result["focus_max_mm"] <= e9.LIMIT_MM
    assert result["opl_max_mm"] <= e9.LIMIT_MM


@pytest.mark.parametrize("general", [False, True])
def test_demo_scene_within_the_limit(device, demo_table, general):
    table = demo_table
    pos, direction = fg.demo_rays(5000, seed=7)
    if general:
        motion = e9.rigid_motion(1)
        table = e9.moved_table(demo_table, motion)
        pos, direction = e9.moved_rays(pos, direction, motion)
    stats = e9.trace_case(device, table, pos, direction)
    assert stats["n_unmatched"] == 0
    assert stats["counters_diff"] == {}
    assert stats["pos_max_mm"] <= e9.LIMIT_MM
    assert stats["opl_max_mm"] <= e9.LIMIT_MM
    assert stats["nonzero_pos_fraction"] > 0.1  # the GPU's own numbers, not a copy


@pytest.mark.parametrize("file_name", ["LA1131.zmx", "AL100200G.zmx", "AX2510-A.zmx", "45-940.zmx", "mirror_fold.zmx"])
@pytest.mark.parametrize("general", [False, True])
def test_gpu_f64_against_the_project_sequential_tracer(device, file_name, general):
    """The reference that shares no code with the shader, on the four kinds and a folded path."""
    glass = default_glass_provider()
    system = load_zmx(common.zmx_path(file_name), glass=glass).system
    wl = system.wavelengths_um[system.primary_wl_index]
    builder = fg.TableBuilder(glass)
    builder.zmx("L", file_name, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=wl, pilot_w_mm=5.0)
    table = builder.build()
    radius = 0.9 * min(abs(table.rows[0].extent[1]), abs(table.rows[0].extent[2]))
    pos, direction = fg.fan_rays(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2000, radius=radius, theta=1e-2, back_mm=30.0, seed=14
    )
    seq = trace(system, RayBundle(pos, direction, wl), glass, start_surface=1)
    stats = e9.sequential_run(device, table, pos, direction, seq, e9.rigid_motion(3) if general else None)
    assert stats["n_compared"] > 100
    assert stats["pos_max_mm"] <= e9.LIMIT_MM
    assert stats["opl_max_mm"] <= e9.LIMIT_MM


def test_sequential_comparison_sees_a_planted_index(device):
    """Negative control: the lens index off by 1e-8 in the table, which only the sequential tracer does not share."""
    glass = default_glass_provider()
    system = load_zmx(common.zmx_path("LA1131.zmx"), glass=glass).system
    builder = fg.TableBuilder(glass)
    builder.zmx("L", "LA1131.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=0.5876)
    table = builder.build()
    pos, direction = fg.fan_rays((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 500, radius=10.0, theta=1e-2, back_mm=30.0, seed=15)
    seq = trace(system, RayBundle(pos, direction, 0.5876), glass, start_surface=1)
    table.rows[0] = e9.replace(table.rows[0], n_plus=table.rows[0].n_plus * (1.0 + 1e-8))
    stats = e9.sequential_run(device, table, pos, direction, seq)
    assert stats["n_compared"] > 100
    assert stats["opl_max_mm"] > e9.LIMIT_MM


def test_trace_case_sees_a_defect_just_over_the_limit(device):
    """A mirror moved by 2e-9 mm along its normal: what the estimator resolves, against what f64 round-off gives."""
    b = fg.TableBuilder()
    b.mirror("M", (0.0, 0.0, 50.0), (0.0, 1.0, -1.0), 20.0)
    b.detector("D", (0.0, 80.0, 50.0), (0.0, -1.0, 0.0), 30.0)
    table = b.build()
    pos, direction = fg.fan_rays((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 500, radius=5.0, theta=1e-3, back_mm=0.0, seed=8)
    good = e9.trace_case(device, table, pos, direction, noise_seed=None)
    assert good["pos_max_mm"] <= 1e-12
    cpu = fg.cpu_trace(table, pos, direction)
    planted = fg.FastTable(list(table.rows), table.bound, table.part_bound)
    planted.rows[0] = e9.replace(planted.rows[0], origin=planted.rows[0].origin + 2e-9 * planted.rows[0].rotation[:, 2])
    with common.gpu_exclusive():
        tracer = e9.make_tracer(device, cpu, len(pos), max_depth=fg.MAX_DEPTH)
        tracer.set_table(planted)
        tracer.set_rays(pos, direction)
        tracer.run()
        events = tracer.read_events()
    assert e9.compare(events, cpu)["pos_max_mm"] > e9.LIMIT_MM


def test_branching_rules_fire_and_agree(device):
    for case in e9.branching_cases(200):
        stats = e9.trace_case(device, case["table"], case["pos"], case["direction"], noise_seed=None, **case["options"])
        assert stats["n_unmatched"] == 0, case["label"]
        assert stats["counters_diff"] == {}, case["label"]
        assert stats["pos_max_mm"] <= e9.LIMIT_MM, case["label"]
        for name in case["must_fire"]:
            assert stats["counters"].get(name, 0) > 0, (case["label"], name)


def test_power_stays_f32_on_the_f64_path(device):
    """R = 0.3 is not a power of two: the f32 ray power shows, within a few f32 ulps. A documented limit."""
    table = e9.splitter_grid()
    pos, direction = fg.fan_rays((-30.0, 0.0, 0.0), (1.0, 0.0, 0.0), 100, radius=3.0, theta=1e-3, back_mm=0.0, seed=9)
    stats = e9.trace_case(device, table, pos, direction, noise_seed=None)
    assert 1e-9 < stats["power_rel_max"] < e9.SELF_CHECK_POWER_REL


def test_sag_and_hit_on_the_four_kinds(device):
    table = e9.lens_table(*e9.PLACEMENTS["+500 tilted"])
    quads = table.arrays()["quad"]
    with common.gpu_exclusive():
        probe = fg.SagProbe(device, table, real="f64")
    for _, file_name, surface in e9.KIND_CASES:
        index = table.index(f"{file_name}:{surface}")
        row = table.rows[index]
        xy = e9.full_points(row.extent, 5000, "uniform", seed=10)
        pos, direction = e9.aimed(row, xy, math.radians(30.0), seed=11)
        sag = e9.sag_stats(probe, index, row, xy)
        hit = e9.hit_stats(probe, index, row, quads[index], pos, direction)
        assert sag["z_max_mm"] <= e9.LIMIT_MM, file_name
        assert sag["n_domain_mismatch"] == 0, file_name
        assert hit["n_hit_cpu"] > 0, file_name
        assert hit["pos_max_mm"] <= e9.LIMIT_MM, file_name
        assert hit["newton_max"] <= e9.NEWTON_LIMIT, file_name


def test_sag_sees_a_planted_coefficient(device):
    """Negative control on a real coefficient, at the size of the limit's reach."""
    table = e9.lens_table(*e9.PLACEMENTS["origin"])
    index = table.index("LA1131.zmx:S1")
    row = table.rows[index]
    planted = fg.FastTable(list(table.rows), table.bound, table.part_bound)
    planted.rows[index] = e9.replace(row, surface=e9.replace(row.surface, curv=row.surface.curv * (1.0 + 1e-8)))
    xy = e9.full_points(row.extent, 5000, "uniform", seed=12)
    with common.gpu_exclusive():
        stats = e9.sag_stats(fg.SagProbe(device, planted, real="f64"), index, row, xy)
    assert stats["z_max_mm"] > e9.LIMIT_MM


@pytest.mark.parametrize(
    ("stress", "key"),
    [
        (e9.apex_stress, "bands_by_r_mm"),
        (e9.rim_stress, "bands_by_rim_distance_mm"),
        (e9.critical_stress, "bands_by_delta_rad"),
    ],
)
def test_conditioning_bands_are_populated_and_grow_toward_the_bad_spot(device, stress, key):
    """Regression: a wrong half width left every rim band empty, and the table read as a perfect score.

    The nearest band must be worse than the farthest, for GPU and CPU alike: if the error did not grow, the case would
    not be near what it claims.
    """
    row = stress(device, 4000)
    rows = row[key]
    assert all(band["n"] > 0 for band in rows), rows
    assert rows[0]["noise_max"] > rows[-1]["noise_max"], rows
    assert rows[0]["gpu_max"] > rows[-1]["gpu_max"], rows


# ---- self-check and the decision --------------------------------------------------


def test_self_check_passes_and_reaches_every_kind(device):
    table = e9.self_check_table()
    check = e9.self_check(device, table=table)
    assert check["ok"], check["reason"]
    assert check["pos_max_mm"] <= e9.LIMIT_MM
    pos, direction = e9.self_check_rays(e9.SELF_CHECK_RAYS, e9.SELF_CHECK_SEED)
    assert len(pos) == e9.SELF_CHECK_RAYS  # plan 176
    cpu = fg.cpu_trace(table, pos, direction, max_depth=fg.MAX_DEPTH)
    reached = {table.rows[code >> 2].surface.kind for code in np.unique(cpu.code[cpu.code < fg.CODE_ESCAPE])}
    assert {"STANDARD", "EVENASPH", "ODDASPHE", "TOROIDAL", "PARAXIAL"} <= reached


@pytest.mark.parametrize("label", [m[0] for m in e9.MUTANTS])
def test_self_check_catches_each_planted_defect(device, label):
    """Every piece of the shader: a defect big enough to pass the limit must not pass the 1,000 rays."""
    _, file_name, old, new = next(m for m in e9.MUTANTS if m[0] == label)
    check = e9.self_check(device, sources=e9.mutate(file_name, old, new))
    assert not check["ok"]
    assert not check["reason"].startswith("장치 오류"), check["reason"]  # a shader that fails to compile tests nothing


def test_backend_choice_on_the_real_adapters():
    """Plan 176, AC-29: no feature, or a failed check, means CPU f64 with its own status; else GPU f64."""
    import wgpu

    with common.gpu_exclusive():
        adapters = wgpu.gpu.enumerate_adapters_sync()
        with_f64 = [a for a in adapters if "shader-f64" in a.features]
        d3d12 = [a for a in adapters if a.info["backend_type"] == "D3D12" and "shader-f64" not in a.features]
        assert with_f64 and d3d12  # this PC's facts; if a driver changes them the experiment must be read again
        assert e9.choose_bulk_backend(d3d12[0])["backend"] == "cpu"
        assert e9.choose_bulk_backend(d3d12[0])["status"] == e9.STATUS_NO_F64
        good = e9.choose_bulk_backend(with_f64[0])
        assert good["backend"] == "gpu-f64"
        assert good["status"] == e9.STATUS_GPU_F64
        _, file_name, old, new = next(m for m in e9.MUTANTS if "f32" in m[0])
        bad = e9.choose_bulk_backend(with_f64[0], sources=e9.mutate(file_name, old, new))
        assert bad["backend"] == "cpu"
        assert bad["status"] == e9.STATUS_SELF_CHECK_FAILED


def test_cpu_fallback_is_bit_identical_on_repeat(demo_table):
    """AC-29's premise."""
    pos, direction = fg.demo_rays(500, seed=13)
    first = fg.cpu_trace(demo_table, pos, direction, max_depth=fg.MAX_DEPTH)
    second = fg.cpu_trace(demo_table, pos, direction, max_depth=fg.MAX_DEPTH)
    assert first.pos.tobytes() == second.pos.tobytes()
    assert first.opl.tobytes() == second.opl.tobytes()
    assert first.dir.tobytes() == second.dir.tobytes()


def test_device_without_the_feature_refuses_f64():
    with common.gpu_exclusive():
        plain = fg.acquire_device()
        with pytest.raises(Exception, match="FLOAT64"):
            fg.FastTracer(plain, real="f64", max_rays=16, max_segments=0, max_events=16)


# ---- fresh processes -----------------------------------------------------------------


def test_required_features_is_refused_for_this_feature():
    """Plan 174's spelling. When a wgpu upgrade accepts it this fails, and the note and the plan text can change."""
    with common.gpu_exclusive():
        row = e9.run_child("order:required")
    assert row.get("wgpu_raised") is True, row
    assert row.get("pygfx_raised") is True, row
    assert row.get("in_feature_enum") is False, row
    assert row.get("adapter_promises_f64") is True, row


def test_preferred_features_gives_the_shared_device_f64():
    """The route that works: one device for the renderer and for f64, and f32 results that do not notice."""
    with common.gpu_exclusive():
        plain = e9.run_child("view:plain")
        shared = e9.run_child("view:shared")
    assert not plain.get("crashed"), plain
    assert not shared.get("crashed"), shared
    assert plain["device_has_f64"] is False
    assert shared["device_has_f64"] is True
    assert plain["f32_hash"] == plain["f32_hash_repeat"]
    assert shared["f32_hash"] == plain["f32_hash"]
    assert shared["f32_hash_after_f64"] == plain["f32_hash"]
    assert shared["f64"]["pos_max_mm"] <= e9.LIMIT_MM
    assert shared["lit_pixels_after_f64"] > 100


def test_a_child_crash_is_a_result():
    row = e9.run_child("no_such_mode")
    assert row["crashed"] is True
    assert row["exit_code"] != 0
    assert "no_such_mode" in row["stderr"]


def test_importing_the_script_pulls_in_no_renderer():
    """The default device exists once per process: the renderer belongs to the children."""
    code = "import sys, common, e9_f64; print('pygfx' in sys.modules, 'rendercanvas' in sys.modules)"
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        encoding="utf-8",
        cwd=common.BENCH_P0,
        env={**common.os.environ, "PYTHONPATH": str(common.BENCH_P0)},
        timeout=120,
    )
    assert done.stdout.split() == ["False", "False"], done.stderr
