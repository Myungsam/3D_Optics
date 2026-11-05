"""Verifier p0-v-gpu, E4: the lane's clocks, read count and private-API count, offscreen (never a visible window).

Plan row 408, lines 343-346. ``e4_view`` and ``proto.fast_gpu`` are the things under test. What is mine:

- **The plan's clock, repaired.** ``on_submitted_work_done`` fails only because the wrapper declares a callback of three
  arguments for a C type of four. Here a 4-argument callback goes straight to ``wgpuQueueOnSubmittedWorkDone``, so the
  row's own clock runs for the first time, with no map and no read. It is compared with the lane's timestamps and
  with its
  fence, frame by frame, on the same frames. (Scratch use of wgpu's internals; nothing here proposes it for the view.)
- **Read count at the C boundary.** The lane patches ``GPUBuffer.map_async``; this counts ``wgpuBufferMapAsync`` itself.
- **Private spots.** My own AST walk, which also looks for ``getattr``/``setattr`` with a private name.
- **Worst branching.** The lane's closed cavity, and a plain Fabry-Perot etalon (two parallel splitters), which is not a
  contrived ring, at R = 0.5 and 0.9, with the same 200k roots, 20k drawn and the same buffers as the main case.

Offscreen rendering has no present, so these are the method's numbers, not the row's: frame interval and vsync need the
real window, which a verifier must not open. Numbers are provisional, on a loaded PC.

Re-run: ``uv run python scripts/bench_p0/verify/p0-v-gpu_e4_method.py [ast|scale|clock|branch]``.
"""

from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(common.os.environ["LOCALAPPDATA"]) / "optray" / "bench_p0" / "verify" / "p0-v-gpu"
SIZE = (2272, 1472)
"""The main run's physical window, from ``E4.json``."""


def scan_private(path: Path) -> list[str]:
    """Every access to a private name on another object, with its enclosing function: independent of the lane's scan."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []

    def walk(node: ast.AST, where: str) -> None:
        for child in ast.iter_child_nodes(node):
            here = where
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                here = f"{where}.{child.name}" if where else child.name
            if isinstance(child, ast.Attribute) and child.attr.startswith("_") and not child.attr.startswith("__"):
                owner = child.value
                if not (isinstance(owner, ast.Name) and owner.id in ("self", "cls")):
                    found.append(f"{here}: .{child.attr} on {ast.unparse(owner)} (line {child.lineno})")
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id in ("getattr", "setattr")
            ):
                if len(child.args) > 1 and isinstance(child.args[1], ast.Constant):
                    if str(child.args[1].value).startswith("_"):
                        found.append(f"{here}: {child.func.id} {child.args[1].value} (line {child.lineno})")
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in child.names]
                module = getattr(child, "module", "") or ""
                text = ".".join([module, *names])
                if any(part.startswith("_") and not part.startswith("__") for part in text.split(".")):
                    if module.split(".")[0] in ("pygfx", "wgpu", "rendercanvas") or names[0].split(".")[0] in (
                        "pygfx",
                        "wgpu",
                        "rendercanvas",
                    ):
                        found.append(f"{here}: import {text} (line {child.lineno})")
            walk(child, here)

    walk(tree, "")
    return found


def cmd_ast() -> dict:
    base = HERE.parent
    return {name: scan_private(base / name) for name in ("e4_view.py", "proto/fast_gpu.py")}


class WorkDone:
    """The plan's clock with the callback the C header declares. Fires from a device poll; nothing is mapped."""

    def __init__(self, device) -> None:
        from wgpu.backends.wgpu_native import _api

        self.device = device
        self._api = _api
        self.done_at: float | None = None
        self.status: int | None = None

        def fired(status, _message, _u1, _u2) -> None:
            self.done_at = time.perf_counter()
            self.status = int(status)

        self._callback = _api.ffi.callback("void(WGPUQueueWorkDoneStatus, WGPUStringView, void *, void *)", fired)

    def arm(self) -> None:
        api = self._api
        self.done_at = None
        info = api.new_struct(
            "WGPUQueueWorkDoneCallbackInfo", mode=api.lib.WGPUCallbackMode_AllowProcessEvents, callback=self._callback
        )
        api.libf.wgpuQueueOnSubmittedWorkDone(self.device.queue._internal, info)

    def wait(self, limit_s: float = 5.0) -> float:
        """Pumps events until it fires. The limit matters: this runs inside the GPU lock, which other lanes wait for."""
        api = self._api
        instance = api.get_wgpu_instance()
        deadline = time.perf_counter() + limit_s
        while self.done_at is None:
            self.device._poll(False)
            api.libf.wgpuInstanceProcessEvents(instance)
            if time.perf_counter() > deadline:
                raise TimeoutError("the work-done callback did not fire")
        return self.done_at


class CountMaps:
    """Counts ``wgpuBufferMapAsync`` where it leaves Python."""

    def __enter__(self) -> CountMaps:
        from wgpu.backends.wgpu_native import _api

        self.count = 0
        self._api = _api
        self._original = _api.libf.wgpuBufferMapAsync

        def counted(*args):
            self.count += 1
            return self._original(*args)

        _api.libf.wgpuBufferMapAsync = counted
        return self

    def __exit__(self, *_) -> None:
        self._api.libf.wgpuBufferMapAsync = self._original


SCALE_SHADER = """
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var x: f32 = f32(id.x) * 1e-3;
    for (var i: u32 = 0u; i < 64u; i++) {
        x = sqrt(x * x + 1.0) - 0.5;
    }
    data[id.x] = x;
}
"""


def cmd_scale() -> dict:
    """Does a timestamp tick mean what the lane's fit says? Known work from 1 to 40 ms, against the repaired clock."""
    import e4_view as e4
    import wgpu

    out: dict = {}
    with common.gpu_exclusive():
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        device = adapter.request_device_sync(required_features=["timestamp-query"])
        n = 2_000_000
        buffer = device.create_buffer(size=n * 4, usage=wgpu.BufferUsage.STORAGE)
        module = device.create_shader_module(code=SCALE_SHADER)
        pipeline = device.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})
        bind = device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[{"binding": 0, "resource": {"buffer": buffer, "offset": 0, "size": buffer.size}}],
        )
        out["lane_period_fit"] = e4.timestamp_period_ns(device)
        period = out["lane_period_fit"]["period_ns"]
        clock = e4.SubmitClock(device)
        done = WorkDone(device)
        rows = []
        with clock:
            for repeats in (1, 4, 16, 48):
                walls, spans = [], []
                clock.recording = True
                for frame in range(10):
                    clock.frame = frame + repeats * 100
                    encoder = device.create_command_encoder()
                    cp = encoder.begin_compute_pass()
                    cp.set_pipeline(pipeline)
                    cp.set_bind_group(0, bind)
                    for _ in range(repeats):
                        cp.dispatch_workgroups((n + 255) // 256)
                    cp.end()
                    start = time.perf_counter()
                    device.queue.submit([encoder.finish()])
                    done.arm()
                    walls.append((done.wait() - start) * 1e3)
                clock.recording = False
                spans = [v[0] for k, v in sorted(clock.frame_ms(period).items()) if k // 100 == repeats]
                rows.append(
                    {
                        "dispatches": repeats,
                        "plan_clock_median_ms": float(np.median(walls)),
                        "timestamp_median_ms": float(np.median(spans)),
                        "status": done.status,
                    }
                )
        out["rows"] = rows
        out["under_load"] = back_to_back(device, pipeline, bind, n, period)
    return out


def back_to_back(device, pipeline, bind, n: int, period: float) -> dict:
    """Is the tick the same under load? Frames queued with no gap, for a second or so: the fit above slept between
    stamps.

    On the GPU's own timeline: begin of each submission to the next (the true period), against its span between the
    markers.
    On the wall: first submit to last done, which no constant latency can move much over this many frames.
    """
    import e4_view as e4

    frames, repeats = 40, 24
    clock = e4.SubmitClock(device)
    done = WorkDone(device)
    with clock:
        clock.recording = True
        encoders = []
        for _ in range(frames):
            encoder = device.create_command_encoder()
            cp = encoder.begin_compute_pass()
            cp.set_pipeline(pipeline)
            cp.set_bind_group(0, bind)
            for _ in range(repeats):
                cp.dispatch_workgroups((n + 255) // 256)
            cp.end()
            encoders.append(encoder.finish())
        start = time.perf_counter()
        for frame, command in enumerate(encoders):
            clock.frame = frame
            device.queue.submit([command])
        done.arm()
        end = done.wait(30.0)
        clock.recording = False
        stamps = clock.read()
    begin, finish = stamps[0::2], stamps[1::2]
    span = (finish - begin) * period * 1e-6
    gap = (begin[1:] - finish[:-1]) * period * 1e-6
    wall = (end - start) * 1e3
    timeline = (finish[-1] - begin[0]) * period * 1e-6
    return {
        "frames": frames,
        "dispatches_per_frame": repeats,
        "wall_first_submit_to_last_done_ms": wall,
        "gpu_timeline_first_begin_to_last_end_ms": timeline,
        "wall_over_timeline": wall / timeline,
        "sum_of_spans_ms": float(span.sum()),
        "timeline_over_sum_of_spans": float(timeline / span.sum()),
        "span_median_ms": float(np.median(span)),
        "gap_median_ms": float(np.median(gap)),
        "gap_max_ms": float(gap.max()),
    }


def serial_frames(device, bench_parts, frames: int, how: str, period: float) -> dict:
    """``frames`` serial frames of the main case, each timed by the repaired plan clock or by the lane's fence."""
    import e4_view as e4
    from proto import fast_gpu as fg

    tracer, renderer, view, arrays, part, target = bench_parts
    clock = e4.SubmitClock(device)
    done = WorkDone(device)
    rec = {"cpu": [], "wall": []}
    delta = 1e-2
    with clock, CountMaps() as maps:
        before = maps.count
        clock.recording = True
        for frame in range(frames):
            clock.frame = frame
            fg.move_part(arrays, part, ((-1.0) ** frame * delta, 0.0, 0.0))
            start = time.perf_counter()
            tracer.set_table(arrays)
            encoder = device.create_command_encoder()
            tracer.encode(encoder)
            device.queue.submit([encoder.finish()])
            renderer.render(view.scene, view.camera)
            cpu = time.perf_counter()
            if how == "plan_clock":
                done.arm()
                end = done.wait()
            elif how == "fence":
                tracer.wait()
                end = time.perf_counter()
            else:
                end = cpu
                device._poll(False)
            rec["cpu"].append((cpu - start) * 1e3)
            rec["wall"].append((end - start) * 1e3)
        clock.recording = False
        reads = maps.count - before
        spans = clock.frame_ms(period)
    busy = [sum(spans[k]) for k in sorted(spans)]
    trace = [spans[k][0] for k in sorted(spans)]
    skip = 3

    def p(values, q=95):
        return float(np.percentile(values[skip:], q))

    return {
        "how": how,
        "frames": frames,
        "reads_c_boundary": reads,
        "wall_p50": p(rec["wall"], 50),
        "wall_p95": p(rec["wall"]),
        "cpu_record_p50": p(rec["cpu"], 50),
        "cpu_record_p95": p(rec["cpu"]),
        "timestamp_busy_p50": p(busy, 50),
        "timestamp_busy_p95": p(busy),
        "timestamp_trace_p50": p(trace, 50),
        "submissions": float(np.mean([len(v) for v in spans.values()])),
    }


def build_main(device, table, part_name, rays, *, max_rays=1_200_000, max_segments=400_000, n_display=20_000):
    import e4_view as e4
    import pygfx as gfx

    tracer = e4.ViewTracer(device, max_rays=max_rays, max_segments=max_segments, max_depth=32)
    arrays = table.arrays()
    tracer.set_table(arrays)
    tracer.set_rays(*rays, n_display=n_display)
    buffer = e4.shared_line_buffer(tracer)
    target = gfx.Texture(dim=2, size=(*SIZE, 1), format="rgba8unorm")
    renderer = gfx.renderers.WgpuRenderer(target, enable_events=False, pixel_scale=1)
    view = e4.build_view(table, buffer, e4.Run("verifier"))
    part = table.rows[table.index(part_name)].part
    return tracer, renderer, view, arrays, part, target


def cmd_clock() -> dict:
    """The main case on the plan's clock, on the fence and with no wait, the same frames counted at the C boundary."""
    import e4_view as e4
    from proto import fast_gpu as fg

    out: dict = {}
    table = fg.demo_scene()
    rays = fg.demo_rays(200_000, seed=e4.RAY_SEED)
    with common.gpu_exclusive():
        device = e4.view_device()
        period = e4.timestamp_period_ns(device)["period_ns"]
        out["period_ns"] = period
        parts = build_main(device, table, "M_A", rays)
        parts[0].wait()
        rows = []
        for how in ("plan_clock", "fence", "plan_clock", "fence", "none"):
            rows.append(serial_frames(device, parts, 40, how, period))
            parts[0].wait()
        out["rows"] = rows
    return out


def etalon_scene(r: float) -> object:
    """A Fabry-Perot etalon in demo_scene's bench: two parallel splitters 10 mm apart, then a lens and a detector.

    10 parts as in the main case: the four lens kinds, of which LA1131 and AL100200G are in the beam, the others
    beside it.
    """
    from proto import fast_gpu as fg

    b = fg.TableBuilder()
    wl = 0.5876
    b.lens_ideal("COL", (-60.0, 0.0, 0.0), (1.0, 0.0, 0.0), 19.0, f_mm=1000.0)
    b.splitter("E1", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 19.0, r=r)
    b.splitter("E2", (10.0, 0.0, 0.0), (1.0, 0.0, 0.0), 19.0, r=r)
    b.zmx("LA", "LA1131.zmx", (40.0, 0.0, 0.0), (1.0, 0.0, 0.0), wl_um=wl)
    b.zmx("AL", "AL100200G.zmx", (120.0, 0.0, 0.0), (1.0, 0.0, 0.0), wl_um=wl)
    b.detector("D1", (400.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 40.0)
    b.mirror("M_A", (0.0, 150.0, 0.0), (0.0, -1.0, 0.0), 19.0)
    b.mirror("M_B", (0.0, -150.0, 0.0), (0.0, 1.0, 0.0), 19.0)
    b.zmx("AX", "AX2510-A.zmx", (100.0, 150.0, 0.0), (1.0, 0.0, 0.0), wl_um=wl)
    b.zmx("TO", "45-940.zmx", (100.0, -150.0, 0.0), (1.0, 0.0, 0.0), wl_um=wl)
    return b.build()


def cmd_branch() -> dict:
    """Worst branching against the row's 16.7 ms: GPU time per frame by the lane's own clock, nothing else changed."""
    import e4_view as e4
    from proto import fast_gpu as fg

    out: dict = {}
    table_demo = fg.demo_scene()
    cases = [
        ("main case, demo_scene", table_demo, fg.demo_rays(200_000, seed=e4.RAY_SEED), "M_A"),
        ("the lane's closed cavity", e4.cavity_scene(), e4.cavity_rays(200_000, seed=e4.RAY_SEED), "M_E"),
    ]
    for r in (0.04, 0.5, 0.9):
        scene = etalon_scene(r)
        rays = fg.fan_rays(
            (-60.0, 0.0, 0.0), (1.0, 0.0, 0.0), 200_000, radius=6.0, theta=2e-3, back_mm=100.0, seed=e4.RAY_SEED
        )
        cases.append((f"etalon R = {r}", scene, rays, "E2"))
    with common.gpu_exclusive():
        device = e4.view_device()
        period = e4.timestamp_period_ns(device)["period_ns"]
        for label, table, rays, moved in cases:
            parts = build_main(device, table, moved, rays)
            tracer = parts[0]
            tracer.wait()
            row = serial_frames(device, parts, 25, "none", period)
            tracer.wait()
            counters = tracer.read_counters()
            row["counters"] = {
                k: counters[k]
                for k in (
                    "rays_traced",
                    "max_generation",
                    "seg_count",
                    "ray_overflow",
                    "depth_limited",
                    "low_power",
                    "newton_failed",
                )
            }
            out[label] = row
            del parts, tracer
    return out


COMMANDS = {"ast": cmd_ast, "scale": cmd_scale, "clock": cmd_clock, "branch": cmd_branch}


def main() -> None:
    name = sys.argv[1]
    start = time.perf_counter()
    result = COMMANDS[name]()
    print(f"{name}: {time.perf_counter() - start:.1f} s")
    (OUT / f"e4_{name}.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
