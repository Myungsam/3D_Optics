"""Tests of scripts/bench_p0/e4_view.py (lane sheet row p0-view).

Run: ``uv run pytest scripts/bench_p0/tests/test_e4.py -n 1``. No test shows a window: ``QT_QPA_PLATFORM=offscreen`` is
checked, the Qt runs use the bitmap present, and no test asserts a time (the script's controls do, in a real window).
All GPU work is inside ``common.gpu_exclusive()``.
"""

from __future__ import annotations

import os

import common
import e4_view as e4
import numpy as np
import pytest
import wgpu
from proto import fast_gpu as fg
from wgpu.backends.wgpu_native._ffi import lib

SMALL = {"frames": 8, "warm": 2, "n_roots": 2_000, "n_display": 200, "max_rays": 12_000, "max_segments": 4_000}


@pytest.fixture(scope="module")
def bench():
    assert os.environ.get("QT_QPA_PLATFORM") == "offscreen", "these tests must not open a window on the user's desktop"
    with common.gpu_exclusive():
        device = e4.view_device()
        yield e4.Bench(device, period_ns=52.083)


@pytest.fixture(scope="module")
def window(bench):
    win = e4.BenchWindow()
    yield win
    win.close()


@pytest.fixture(scope="module")
def stamped_device():
    """A headless device that surely has timestamps, whatever created the pygfx device first."""
    with common.gpu_exclusive():
        yield fg.acquire_device(required_features=["timestamp-query"])


def small_run(name: str = "t", **changes) -> e4.Run:
    return e4.Run(name, present="bitmap", **{**SMALL, **changes})


# ---- pure rules ------------------------------------------------------------------


def test_private_scan_counts_spots_not_accesses():
    one = "def f(b):\n    b._a = 1\n    b._c = 2\n"
    assert e4.private_api_spots(one) == ["f"]
    two = one + "def g(b):\n    return b._a\n"
    assert e4.private_api_spots(two) == ["f", "g"]


def test_private_scan_lets_own_attributes_and_dunders_pass():
    source = "class A:\n    def m(self):\n        return self._x, self.__class__, type(self).__name__\n"
    assert e4.private_api_spots(source) == []


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("from wgpu.backends.wgpu_native._ffi import lib\n", True),
        ("import wgpu._classes\n", True),
        ("from pygfx.renderers import _x\n", True),
        ("from optray.trace.tracer import _normals\n", False),
        ("from wgpu.utils import get_default_device\n", False),
    ],
)
def test_private_scan_covers_imports_of_the_three_libraries(source, found):
    assert bool(e4.private_api_spots(source)) is found


def test_view_code_has_exactly_one_private_spot():
    spots = e4.scan_private_spots()
    assert spots == {"e4_view.py": ["shared_line_buffer"], "fast_gpu.py": []}


def test_sweep_starts_at_rest_and_moves_every_frame():
    assert e4.sweep_px(0.0) == pytest.approx(0.0)
    times = np.linspace(0.0, 2.0 * e4.SWEEP_S, 2001)
    values = np.array([e4.sweep_px(t) for t in times])
    assert values.max() == pytest.approx(e4.SWEEP_PX, rel=1e-2)
    assert values.min() == pytest.approx(-e4.SWEEP_PX, rel=1e-2)
    # at 120 fps the pointer still lands on a new integer pixel: the drag never idles
    per_frame = np.abs([e4.sweep_px(t + 1 / 120) - e4.sweep_px(t) for t in times[:-1]])
    assert np.median(per_frame) > 1.0
    assert e4.SWEEP_PX * e4.MM_PER_PX == pytest.approx(12.0)


def test_missed_vblanks():
    period = 1.0 / 60.0
    steady = np.arange(201) * period
    assert e4.missed_vblanks(steady, 60.0) == 0
    rng = np.random.default_rng(1)
    jitter = steady + rng.uniform(-0.006, 0.006, 201)
    jitter[0], jitter[-1] = steady[0], steady[-1]
    assert e4.missed_vblanks(jitter, 60.0) == 0  # p95 of these intervals is far above 16.7 ms
    assert np.percentile(np.diff(jitter) * 1e3, 95) > 20.0
    skipped = np.delete(steady, 100)
    assert e4.missed_vblanks(skipped, 60.0) == 1
    assert e4.missed_vblanks(steady[:1], 60.0) == 0


def test_soak_blocks_show_a_late_slowdown():
    intervals = [10.0] * 1000 + [20.0] * 500  # 10 s at 100 fps, then 10 s at 50 fps
    blocks = e4.soak_blocks(intervals, block_s=5.0)
    assert [b["from_s"] for b in blocks] == [0.0, 5.0, 10.0, 15.0]
    assert [round(b["p50"]) for b in blocks] == [10, 10, 20, 20]
    assert e4.soak_blocks([]) == []


def test_history_note_shows_the_slowest_run_of_the_commit():
    def entry(commit, interval, verdict):
        return {
            "git_commit": commit,
            "interval_p95_ms": interval,
            "gpu_p95_ms": interval - 2.0,
            "fence_p95_ms": None,
            "verdict": verdict,
        }

    history = [entry("old", 99.0, "사용자 보고"), entry("new", 13.0, "합격"), entry("new", 16.0, "사용자 보고")]
    note = e4.history_note(history, "new")
    assert "2회" in note
    assert "간격 p95 13.0~16.0 ms" in note
    assert "GPU p95 11.0~14.0 ms" in note
    assert "99" not in note
    assert "펜스" not in note  # nothing measured, nothing said
    assert "합격 1회" in note
    assert "사용자 보고 1회" in note


def test_foreground_is_asked_of_the_window_system(bench, window):
    assert window.holds_foreground() in (True, False)


def test_percentiles_of_nothing_is_none():
    assert e4.percentiles([]) is None
    assert e4.percentiles([1.0, 2.0, 3.0])["max"] == 3.0


def test_capacity_check():
    fits = {"counters": {"seg_count": 400_000, "ray_overflow": 0}, "max_segments": 400_000}
    assert e4.capacity_ok(fits)
    too_many = {"counters": {"seg_count": 400_001, "ray_overflow": 0}, "max_segments": 400_000}
    assert not e4.capacity_ok(too_many)
    overflow = {"counters": {"seg_count": 10, "ray_overflow": 1}, "max_segments": 400_000}
    assert not e4.capacity_ok(overflow)


def test_ray_colour_is_found_and_nothing_else():
    picture = np.full((40, 40, 4), 60, dtype=np.uint8)
    assert e4.ray_pixels(picture) == 0
    picture[5:9, 5:15, :3] = (127, 255, 48)
    assert e4.ray_pixels(picture) == 40
    picture[20:30, 20:30, :3] = (154, 164, 178)  # a part
    assert e4.ray_pixels(picture) == 40


def _good_summary() -> dict:
    stats = {"p50": 10.0, "p95": 12.0, "max": 14.0, "mean": 10.5}
    return {
        "interval_ms": stats,
        "gpu_busy_ms": stats,
        "gpu_trace_ms": stats,
        "trace_submit_cpu_ms": {"p50": 1.0},
        "render_cpu_ms": {"p50": 4.0},
        "event_latency_ms": stats,
        "fence_ms": stats,
        "missed_vblanks": 0,
        "reads": 0,
        "frames": 200,
        "new_table_frames": 200,
        "n_roots": e4.N_ROOTS,
        "n_display": e4.N_DISPLAY,
        "max_segments": e4.MAX_SEGMENTS,
        "counters": {"max_generation_over_roots": 4.0, "seg_count": 361_000, "ray_overflow": 0},
    }


def _good_final() -> dict:
    return {"far_fraction": 0.0, "segment_count_error": 0.0, "unused_cells_nan": True, "separators_nan": True}


def _criteria(main=None, fence=None, vsync=None, spots=None, final=None, pixels=5000):
    main = main or _good_summary()
    return e4.build_criteria(
        main,
        fence if fence is not None else _good_summary(),
        vsync if vsync is not None else _good_summary(),
        spots if spots is not None else {"e4_view.py": ["shared_line_buffer"], "fast_gpu.py": []},
        fg.demo_scene(),
        final or _good_final(),
        pixels,
    )


def test_all_good_passes_every_criterion():
    assert all(c.passed for c in _criteria())


@pytest.mark.parametrize(
    "plant",
    [
        lambda s: s["interval_ms"].update(p95=16.8),
        lambda s: s["gpu_busy_ms"].update(p95=16.8),
        lambda s: s.update(reads=1),
        lambda s: s.update(frames=199),
        lambda s: s.update(new_table_frames=150),
        lambda s: s["event_latency_ms"].update(p95=16.1),
        lambda s: s["counters"].update(max_generation_over_roots=1.0),
        lambda s: s["counters"].update(seg_count=e4.MAX_SEGMENTS + 1),
        lambda s: s["counters"].update(ray_overflow=1),
        lambda s: s.update(n_roots=199_999),
        lambda s: s.update(n_display=10_000),
    ],
)
def test_each_planted_value_fails_a_criterion(plant):
    main = _good_summary()
    main["interval_ms"] = dict(main["interval_ms"])
    main["gpu_busy_ms"] = dict(main["gpu_busy_ms"])
    main["event_latency_ms"] = dict(main["event_latency_ms"])
    plant(main)
    assert sum(not c.passed for c in _criteria(main=main)) == 1


def test_other_inputs_can_fail_too():
    two = {"e4_view.py": ["shared_line_buffer", "other"], "fast_gpu.py": []}
    assert sum(not c.passed for c in _criteria(spots=two)) == 1
    assert sum(not c.passed for c in _criteria(final={**_good_final(), "far_fraction": 0.01})) == 1
    assert sum(not c.passed for c in _criteria(final={**_good_final(), "segment_count_error": 0.01})) == 1
    assert sum(not c.passed for c in _criteria(final={**_good_final(), "unused_cells_nan": False})) == 1
    assert sum(not c.passed for c in _criteria(pixels=10)) == 1
    # the timestamps' scale, both ways, against the fence: GPU p50 is 10.0 ms and the CPU's part is 5.0 ms
    for fence_p50, fails in ((12.0, 0), (9.0, 1), (16.0, 1)):
        fence = _good_summary()
        fence["fence_ms"] = {"p50": fence_p50, "p95": fence_p50}
        assert sum(not c.passed for c in _criteria(fence=fence)) == fails, fence_p50
    missed = _good_summary()
    missed["missed_vblanks"] = e4.VSYNC_MISS_LIMIT + 1
    assert sum(not c.passed for c in _criteria(vsync=missed)) == 1


def test_a_run_that_did_not_happen_fails_its_control_and_its_criteria():
    main = _good_summary()
    controls = e4.build_controls(
        {"main": main},
        "def f(b):\n    return b._x\n",
        {"lit_nan": 500, "repeat_changed": 0, "extra_with_zero": 500},
        {"seg_count": 2, "max_segments": 1, "ray_overflow": 1, "caught": True},
        {"far_fraction": 0.5},
    )
    failed = [c["name"] for c in controls if not c["ok"]]
    assert len(failed) == 5
    assert all("대조" in name for name in failed)
    empty = e4.build_criteria(
        main, None, None, {"e4_view.py": [], "fast_gpu.py": []}, fg.demo_scene(), _good_final(), 5000
    )
    assert sum(not c.passed for c in empty) == 3  # not measured never passes


def test_controls_fail_when_the_defect_goes_unnoticed():
    main = _good_summary()
    runs = {"main": main}
    for name in ("planted_20ms", "planted_trace_x3", "fence", "bitmap_default", "pick_events_default"):
        runs[name] = _good_summary()  # nothing planted shows: all quiet, no reads
    controls = e4.build_controls(
        runs,
        "def f(b):\n    return b._x\n",
        {"lit_nan": 500, "repeat_changed": 0, "extra_with_zero": 5},
        {"seg_count": 1, "max_segments": 1, "ray_overflow": 0, "caught": False},
        {"far_fraction": 1e-5},
    )
    by_name = {c["name"]: c["ok"] for c in controls}
    assert sum(not ok for ok in by_name.values()) == 8
    assert [name for name, ok in by_name.items() if ok] == ["비공개 API 둘째 곳을 심음"]


# ---- the measuring tools on a real GPU --------------------------------------------


def test_read_watch_counts_reads_and_only_reads(stamped_device):
    device = stamped_device
    with common.gpu_exclusive():
        buffer = device.create_buffer(size=16, usage=wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST, label="b")
        before = type(buffer).map_async
        with e4.ReadWatch(device) as watch:
            watch.phase = "drag"
            device.queue.write_buffer(buffer, 0, b"\0" * 16)
            assert watch.count("drag") == 0
            device.queue.read_buffer(buffer)
            assert watch.count("drag") == 1
            watch.phase = ""
            device.queue.read_buffer(buffer)
            assert watch.count("drag") == 1
        assert type(buffer).map_async is before
        device.queue.read_buffer(buffer)
        assert watch.count("drag") == 1


def test_read_watch_separates_the_present_download(stamped_device):
    device = stamped_device
    with common.gpu_exclusive():
        usage = wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST
        with e4.ReadWatch(device) as watch:
            watch.phase = "drag"
            present = device.create_buffer(size=16, usage=usage, label="copy-buffer")
            present.map_sync("read")
            present.unmap()
            assert watch.count("drag") == 1
            assert watch.count("drag", exclude_label="copy-buffer") == 0


def test_submit_clock_brackets_submissions_and_reads_nothing_during_them(stamped_device):
    device = stamped_device
    with common.gpu_exclusive():
        tracer = e4.ViewTracer(device, max_rays=4096, max_segments=64, max_depth=8)
        tracer.set_table(fg.demo_scene())
        tracer.set_rays(*fg.demo_rays(500, seed=1))
        before = type(device.queue).submit
        with e4.ReadWatch(device) as watch, e4.SubmitClock(device) as clock:
            tracer.run()  # not recording: no markers
            assert clock.spans == []
            clock.recording, watch.phase = True, "drag"
            for frame in range(3):
                clock.frame = frame
                tracer.run()
                tracer.run()
            clock.recording, watch.phase = False, ""
            assert watch.count("drag") == 0
            spans = clock.frame_ms(52.0)
        assert type(device.queue).submit is before
    assert sorted(spans) == [0, 1, 2]
    durations = np.array(list(spans.values()))
    assert durations.shape == (3, 2)
    assert np.all(durations > 0.0)
    assert np.all(durations < 1000.0)  # raw ticks at the right scale, not garbage


def test_clock_fit_matches_what_the_driver_says(stamped_device):
    device = stamped_device
    with common.gpu_exclusive():
        fit = e4.timestamp_period_ns(device)
        driver = float(lib.wgpuQueueGetTimestampPeriod(device.queue._internal))
    assert fit["period_ns"] == pytest.approx(driver, rel=0.02)
    assert fit["n_used"] > fit["n_stamps"] // 2


def test_plan_clock_is_still_broken_in_the_pinned_wgpu(stamped_device):
    """Plan 408's clock: when wgpu is upgraded this fails, and the docstring's Clocks section must change."""
    with common.gpu_exclusive():
        assert e4.plan_clock_state(stamped_device).startswith("TypeError")


def test_counter_history_needs_no_read_in_the_frame(stamped_device):
    device = stamped_device
    with common.gpu_exclusive():
        history = device.create_buffer(
            size=3 * e4.COUNTER_BYTES, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
        )
        tracer = e4.ViewTracer(device, max_rays=4096, max_segments=64, max_depth=8)
        tracer.set_table(fg.demo_scene())
        with e4.ReadWatch(device) as watch:
            watch.phase = "drag"
            for frame, n in enumerate((10, 40, 20)):
                tracer.set_rays(*fg.demo_rays(n, seed=2))
                encoder = device.create_command_encoder()
                tracer.encode(encoder)
                tracer.copy_counters(encoder, history, frame)
                device.queue.submit([encoder.finish()])
            assert watch.count("drag") == 0
        rows = np.frombuffer(device.queue.read_buffer(history), dtype=np.uint32).reshape(3, -1)
    generation = list(fg.COUNTER_NAMES).index("max_generation")
    assert rows[:, generation].tolist() == [40, 160, 80]  # 4 × roots, frame by frame


# ---- scenes and the check against CPU f64 -------------------------------------------


def test_moved_table_is_what_move_part_does():
    table = fg.demo_scene()
    part = table.rows[table.index("M_A")].part
    arrays = table.arrays()
    fg.move_part(arrays, part, (1.25, 0.0, 0.0))
    for key, value in e4.moved_table(table, part, 1.25).arrays().items():
        assert np.array_equal(arrays[key], value), key


def test_demo_scene_is_the_plans_scene():
    assert e4.count_parts(fg.demo_scene()) == (e4.N_PARTS, e4.N_SPLITTERS)


def test_cavity_scene_keeps_the_rays_and_doubles_them(stamped_device):
    table = e4.cavity_scene()
    assert e4.count_parts(table) == (e4.N_PARTS, e4.N_SPLITTERS)
    pos, direction = e4.cavity_rays(20, seed=3)
    cpu = fg.cpu_trace(table, pos, direction, max_depth=12)
    assert cpu.counters["escaped"] == 0
    assert cpu.counters["max_generation"] > 4 * 20  # beyond what 2 splitters in series can do
    sizes = e4.generation_sizes(cpu, 20)
    assert sizes[0] == 20
    assert sizes[-1] > 4 * sizes[0]
    with common.gpu_exclusive():
        tracer = e4.ViewTracer(stamped_device, max_rays=1 << 16, max_segments=64, max_depth=12)
        tracer.set_table(table)
        tracer.set_rays(pos, direction)
        tracer.run()
        counters = tracer.read_counters()
    assert counters["rays_traced"] == cpu.counters["rays_traced"]
    assert counters["depth_limited"] == cpu.counters["depth_limited"]


def test_cavity_overflow_is_counted_and_the_frame_ends(stamped_device):
    table = e4.cavity_scene()
    with common.gpu_exclusive():
        tracer = e4.ViewTracer(stamped_device, max_rays=2_000, max_segments=1_000, max_depth=fg.MAX_DEPTH)
        tracer.set_table(table)
        tracer.set_rays(*e4.cavity_rays(1_000, seed=4), n_display=1_000)
        tracer.run()
        counters = tracer.read_counters()
        segments = tracer.read_segments()
    assert counters["ray_overflow"] > 0
    assert counters["max_generation"] <= 2_000
    assert counters["seg_count"] > 1_000
    assert segments.shape[0] == 1_000
    assert np.isfinite(segments[:, :2]).all()


def test_final_check_agrees_and_catches_a_stale_buffer(stamped_device):
    table = fg.demo_scene()
    part = table.rows[table.index("M_A")].part
    moved = e4.moved_table(table, part, 3.0)
    pos, direction = fg.demo_rays(400, seed=5)
    with common.gpu_exclusive():
        tracer = e4.ViewTracer(stamped_device, max_rays=4096, max_segments=20_000, max_depth=fg.MAX_DEPTH)
        tracer.set_table(moved)
        tracer.set_rays(pos, direction, n_display=400)
        tracer.run()
        segments = tracer.read_segments()
    good = e4.final_frame_check(segments, moved, pos, direction, max_depth=fg.MAX_DEPTH)
    assert good["far_fraction"] <= e4.FINAL_MAX_FAR_FRACTION
    assert good["n_gpu_segments"] == good["n_cpu_segments"]
    assert good["unused_cells_nan"] and good["separators_nan"]
    assert good["generation_sizes"][:3] == [400, 400, 800]
    stale = e4.final_frame_check(segments, table, pos, direction, max_depth=fg.MAX_DEPTH)
    assert stale["far_fraction"] > 0.05


# ---- the whole loop: QMainWindow, dock, canvas, pointer events, offscreen -------------


def test_zero_in_place_of_nan_draws_stray_lines(bench):
    result = e4.zero_gap_control(bench)
    assert result["repeat_changed"] == 0
    assert result["lit_nan"] > 100
    assert result["extra_with_zero"] > 100


def test_undersized_buffers_are_caught(bench):
    result = e4.capacity_control(bench)
    assert result["caught"]
    assert result["seg_count"] > result["max_segments"]
    assert result["ray_overflow"] > 0


def test_window_is_a_main_window_with_the_canvas_in_a_dock(bench, window):
    canvas = window.new_canvas(small_run())
    assert window.dock.widget() is canvas
    assert isinstance(window.win, e4.QtWidgets.QMainWindow)
    assert window.win.testAttribute(e4.QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating)
    window.close_canvas()


def test_a_drag_moves_the_part_every_frame_and_the_picture_follows(bench, window):
    summary = e4.run_drag(small_run(save_picture=False), bench, window, keep_final=True)
    assert summary["frames"] == SMALL["frames"]
    assert not summary["timed_out"]
    assert summary["new_table_frames"] >= SMALL["frames"] - 1  # the sweep's turning point can repeat a pixel
    assert summary["reads"] > 0  # the bitmap present downloads each frame ...
    assert summary["reads_outside_present"] == 0  # ... and nothing else reads: no picking, no line buffer read
    assert summary["reads_warm"] >= 0
    counters = summary["counters"]
    assert counters["max_generation_over_roots"] > 3.0
    assert e4.capacity_ok(summary)
    final = summary["final"]
    assert final["offset_mm"] != 0.0
    assert e4.ray_pixels(final["snapshot"]) > 100
    table, part = bench.scene("demo")
    pos, direction = bench.rays("demo", SMALL["n_roots"])
    check = e4.final_frame_check(
        final["segments"],
        e4.moved_table(table, part, final["offset_mm"]),
        pos[: SMALL["n_display"]],
        direction[: SMALL["n_display"]],
        max_depth=fg.MAX_DEPTH,
    )
    assert check["far_fraction"] <= e4.FINAL_MAX_FAR_FRACTION
    assert check["segment_count_error"] <= e4.FINAL_MAX_FAR_FRACTION


def test_skipping_the_trace_would_be_caught_by_the_final_check(bench, window):
    """The frame's trace is what follows the drag: a buffer from before the drag does not match the moved table."""
    table, part = bench.scene("demo")
    pos, direction = bench.rays("demo", SMALL["n_roots"])
    run = small_run()
    tracer, _ = bench.tracer_for(run)
    tracer.set_table(table)
    tracer.set_rays(pos, direction, n_display=run.n_display)
    with common.gpu_exclusive():
        tracer.run()
        stale = tracer.read_segments()
    summary = e4.run_drag(run, bench, window, keep_final=True)
    check = e4.final_frame_check(
        stale,
        e4.moved_table(table, part, summary["final"]["offset_mm"]),
        pos[: run.n_display],
        direction[: run.n_display],
        max_depth=fg.MAX_DEPTH,
    )
    assert check["far_fraction"] > e4.FINAL_MAX_FAR_FRACTION


def test_pygfx_default_events_read_on_every_pointer_event(bench, window):
    summary = e4.run_drag(small_run(pick_events=True), bench, window)
    assert summary["reads_outside_present"] >= summary["frames"]


def test_the_fence_is_a_read(bench, window):
    summary = e4.run_drag(small_run(fence=True), bench, window)
    assert summary["reads_outside_present"] >= summary["frames"]
    assert summary["fence_ms"]["p50"] >= summary["gpu_busy_ms"]["p50"]  # the fence holds the GPU's time


def test_the_write_buffer_path_draws_the_same_rays_with_reads(bench, window):
    summary = e4.run_drag(small_run(line_path="write_buffer"), bench, window, keep_final=True)
    assert summary["reads_outside_present"] >= summary["frames"]
    assert e4.ray_pixels(summary["final"]["snapshot"]) > 100


def test_three_traces_in_a_frame_are_three_traces(bench, window):
    """A plant must really plant: the indirect arguments are per submission, so the repeats are not empty dispatches."""
    summary = e4.run_drag(small_run(trace_repeat=3), bench, window)
    assert summary["counters"]["max_generation_over_roots"] > 3.0
    if "timestamp-query" in bench.device.features:
        assert summary["submissions_per_frame"] >= 5.0


def test_dock_float_keeps_drawing_and_the_window_id(bench, window):
    summary = e4.run_drag(small_run(dock_float=True, frames=12), bench, window)
    assert summary["frames"] == 12
    assert not summary["win_id_changed"]


def test_cavity_runs_through_the_same_loop(bench, window):
    summary = e4.run_drag(small_run(scene="cavity", max_rays=4_000, max_segments=2_000), bench, window)
    assert summary["frames"] == SMALL["frames"]
    assert summary["counters"]["ray_overflow"] > 0
    assert not e4.capacity_ok(summary)


def test_script_docstring_names_the_rerun_and_the_plan_row():
    text = (common.BENCH_P0 / "e4_view.py").read_text(encoding="utf-8")
    assert "uv run python scripts/bench_p0/e4_view.py" in text
    assert "plan row 408" in text
