"""Verifier p0-v-gpu, E4: is ``queue.on_submitted_work_done`` in the pinned wgpu really broken? Minimal, no lane code.

Plan row 408 names it for real GPU time. The lanes say it raises ``TypeError``. This asks wgpu directly, on the three
ways of calling it (sync, async, and the raw lib call the wrapper makes), on a device that has just run real work, and
prints the wgpu source lines the failure comes from, so the claim can be read as well as run.

Also: a fence the lanes could fairly use instead (a mapped 4-byte copy) and the adapter's ``timestamp-query`` feature,
measured on one known workload, so a clock that does not measure GPU work would show: the fence must grow with the
dispatch size, and the timestamp span must agree with it.

Re-run: ``uv run python scripts/bench_p0/verify/p0-v-gpu_e4_work_done.py``. Holds the GPU lock briefly; no window.
"""

from __future__ import annotations

import inspect
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import numpy as np  # noqa: E402

SHADER = """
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


def main() -> None:
    import wgpu

    print("wgpu", wgpu.__version__, wgpu.__file__)
    with common.gpu_exclusive():
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        print("adapter", adapter.info["device"], adapter.info["backend_type"])
        print("timestamp-query in adapter.features:", "timestamp-query" in adapter.features)
        device = adapter.request_device_sync(required_features=["timestamp-query"])
        queue = device.queue
        n = 2_000_000
        buffer = device.create_buffer(size=n * 4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
        probe = device.create_buffer(size=4, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
        module = device.create_shader_module(code=SHADER)
        pipeline = device.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})
        bind = device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[{"binding": 0, "resource": {"buffer": buffer, "offset": 0, "size": buffer.size}}],
        )

        query = device.create_query_set(type="timestamp", count=2)
        qbuf = device.create_buffer(size=16, usage=wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC)
        qread = device.create_buffer(size=16, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)

        def submit(count: int) -> None:
            enc = device.create_command_encoder()
            cp = enc.begin_compute_pass(
                timestamp_writes={"query_set": query, "beginning_of_pass_write_index": 0, "end_of_pass_write_index": 1}
            )
            cp.set_pipeline(pipeline)
            cp.set_bind_group(0, bind)
            cp.dispatch_workgroups((count + 255) // 256)
            cp.end()
            enc.resolve_query_set(query, 0, 2, qbuf, 0)
            enc.copy_buffer_to_buffer(qbuf, 0, qread, 0, 16)
            enc.copy_buffer_to_buffer(buffer, 0, probe, 0, 4)
            queue.submit([enc.finish()])

        def fence() -> None:
            probe.map_sync("READ")
            probe.unmap()

        print("\n-- 1. the plan's call, after real work is queued")
        for label, attr in (
            ("on_submitted_work_done_sync", "on_submitted_work_done_sync"),
            ("on_submitted_work_done_async", "on_submitted_work_done_async"),
            ("on_submitted_work_done", "on_submitted_work_done"),
        ):
            func = getattr(queue, attr, None)
            print(label, "exists" if func is not None else "does not exist on this wgpu")
            if func is None:
                continue
            submit(n)
            try:
                result = func()
                if inspect.isawaitable(result):
                    import asyncio

                    result = asyncio.run(_drain(result))
                print("  returned", repr(result))
            except Exception:
                print("  raised:", "".join(traceback.format_exc().splitlines(True)[-4:]))
            fence()

        print("\n-- 2. the wgpu source where it is called, and the C declaration")
        from wgpu.backends import wgpu_native

        src_file = Path(wgpu_native.__file__).with_name("_api.py")
        text = src_file.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(text):
            if (
                "wgpuQueueOnSubmittedWorkDone" in line
                or "WGPUQueueWorkDoneCallback" in line
                or "on_submitted_work_done" in line
            ):
                print(f"  _api.py:{i + 1}: {line.strip()}")
        for i, line in enumerate(text):
            if "def on_submitted_work_done" in line:
                print(f"  --- {src_file.name} from line {i + 1}")
                for j in range(i, min(i + 30, len(text))):
                    print("   ", text[j])
                break
        header_dir = Path(wgpu.__file__).parent / "resources"
        for header in sorted(header_dir.glob("*.h")):
            lines = header.read_text(encoding="utf-8", errors="replace").splitlines()
            for i, line in enumerate(lines):
                if "WGPUQueueWorkDoneCallback" in line:
                    print(f"  {header.name}:{i + 1}: {line.strip()}")

        print("\n-- 3. what clocks measure: fence and timestamp span against the dispatch size (each must grow)")
        period = queue.get_timestamp_period() if hasattr(queue, "get_timestamp_period") else None
        print("timestamp period attr:", period)
        for count in (n // 16, n // 4, n):
            walls, spans = [], []
            for _ in range(8):
                start = time.perf_counter()
                submit(count)
                fence()
                walls.append((time.perf_counter() - start) * 1e3)
                stamps = np.frombuffer(
                    bytes(queue.read_buffer(qbuf)) if False else _read(device, qread), dtype=np.uint64
                )
                spans.append(float(stamps[1] - stamps[0]))
            print(
                f"  {count:8d} items: submit-to-fence median {np.median(walls):8.2f} ms, timestamp span median {np.median(spans):14.0f} ticks"  # noqa: E501
            )


async def _drain(awaitable):
    return await awaitable


def _read(device, buffer) -> bytes:
    buffer.map_sync("READ")
    data = bytes(buffer.read_mapped())
    buffer.unmap()
    return data


if __name__ == "__main__":
    main()
