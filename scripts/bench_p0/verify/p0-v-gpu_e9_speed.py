"""Verifier p0-v-gpu, E9: is the 3x speed row measured on a fair clock? (plan row 413; provisional, the PC is loaded).

Three questions the lane's clock does not answer, each with the lane's own tracers as the things under test:

- **Load.** The code says "a loaded PC cannot flatter the ratio" because it divides the fastest CPU clock by the
slowest GPU
  clock. Wall time of a CPU job under 30 lanes is inflated, while the GPU sits behind its lock. So next to each wall
  clock
  this records the CPU seconds the job really got: wall x threads / CPU seconds is the inflation.
- **Which CPU.** Plan 170 and AC-29 name ``PreciseRays`` as the CPU f64 path; the prototype is ``proto/nonseq.py``.
The lane
  compared ``fast_gpu.cpu_trace``. Both run here on the same rays through the same lens, one thread, by CPU seconds.
- **Job size.** ``new job`` is gated at 200k roots; a bulk job for illuminance or stray light is larger. The first job's
  build cost shrinks with it. Measured at 200k, and as 5 chunks of 200k.

Re-run: ``uv run python scripts/bench_p0/verify/p0-v-gpu_e9_speed.py [cpu|gpu|nonseq]``. No official timing here.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import numpy as np  # noqa: E402
from proto import fast_gpu as fg  # noqa: E402

from tests.data import bench_scenes as bs  # noqa: E402

OUT = Path(common.os.environ["LOCALAPPDATA"]) / "optray" / "bench_p0" / "verify" / "p0-v-gpu"


def case(label: str, n: int):
    if label == "S-Mich-L":
        scene = bs.s_mich_l(1.0)
        pos, dirs = fg.source_rays(scene.source, n, seed=183)
        return fg.table_from_scene(scene), pos, dirs
    if label == "demo_scene":
        pos, dirs = fg.demo_rays(n, seed=181)
        return fg.demo_scene(), pos, dirs
    if label == "AL100200G":
        builder = fg.TableBuilder()
        builder.zmx("L", "AL100200G.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=0.5876)
        pos, dirs = fg.fan_rays((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), n, radius=45.0, theta=1e-3, back_mm=5.0, seed=184)
        return builder.build(), pos, dirs
    raise ValueError(label)


def cpu_clock(table, pos, dirs, threads: int) -> dict:
    """Wall and CPU seconds of one job, split as the lane splits it."""
    parts = np.array_split(np.arange(len(pos)), threads)

    def one(ix):
        return fg.cpu_trace(table, pos[ix], dirs[ix], max_depth=fg.MAX_DEPTH).counters["event_count"]

    wall = time.perf_counter()
    cpu = time.process_time()
    if threads == 1:
        events = one(parts[0])
    else:
        with ThreadPoolExecutor(threads) as pool:
            events = sum(pool.map(one, parts))
    wall = time.perf_counter() - wall
    cpu = time.process_time() - cpu
    return {"threads": threads, "wall_ms": wall * 1e3, "cpu_ms": cpu * 1e3, "events": int(events)}


def cmd_cpu() -> dict:
    """CPU clocks only, no GPU lock. 100k roots keep this under a minute on the loaded PC; the ratio scales with n."""
    out: dict = {}
    with common._thread_limits(1):
        for label in ("S-Mich-L", "demo_scene"):
            table, pos, dirs = case(label, 100_000)
            rows = [cpu_clock(table, pos, dirs, 4) for _ in range(2)] + [cpu_clock(table, pos, dirs, 1)]
            for row in rows:
                row["inflation_wall_x_threads_over_cpu"] = row["wall_ms"] * row["threads"] / row["cpu_ms"]
            out[label] = rows
    out["other_cpu"] = common.other_cpu(0.5)["others_pct"]
    return out


def gpu_clock(table, pos, dirs) -> dict:
    with common.gpu_exclusive():
        device = fg.acquire_device(required_features=["shader-f64"])
        cpu = fg.cpu_trace(table, pos[:1000], dirs[:1000], max_depth=fg.MAX_DEPTH)
        scale = len(pos) / 1000
        room = {
            "max_rays": int(max(cpu.counters["max_generation"], 1000) * scale * 1.2) + 1024,
            "max_events": int(cpu.counters["event_count"] * scale * 1.2) + 1024,
        }

        def job(tracer):
            tracer.set_rays(pos, dirs)
            tracer.run()
            tracer.read_events()
            tracer.read_counters()

        new_job, warm, warm_cpu = [], [], []
        for _ in range(3):
            start = time.perf_counter()
            tracer = fg.FastTracer(device, real="f64", max_segments=0, max_depth=fg.MAX_DEPTH, **room)
            tracer.set_table(table)
            job(tracer)
            new_job.append((time.perf_counter() - start) * 1e3)
            del tracer
        tracer = fg.FastTracer(device, real="f64", max_segments=0, max_depth=fg.MAX_DEPTH, **room)
        tracer.set_table(table)
        job(tracer)
        for _ in range(5):
            start, cpu = time.perf_counter(), time.process_time()
            job(tracer)
            warm.append((time.perf_counter() - start) * 1e3)
            warm_cpu.append((time.process_time() - cpu) * 1e3)
    return {"new_job_ms": new_job, "warm_ms": warm, "warm_cpu_seconds_ms": warm_cpu}


def cmd_gpu() -> dict:
    out: dict = {}
    for label in ("S-Mich-L", "demo_scene"):
        table, pos, dirs = case(label, 200_000)
        out[label] = gpu_clock(table, pos, dirs)
    return out


def cmd_nonseq() -> dict:
    """The named CPU path against the lane's stand-in, the same rays through one lens, one thread, by CPU seconds."""
    from proto import nonseq

    from optray.glass.catalog import default_glass_provider
    from optray.zmx.load import load_zmx

    out: dict = {}
    glass = default_glass_provider()
    with common._thread_limits(1):
        for name in ("AL100200G.zmx", "LA1131.zmx"):
            n = 100_000
            builder = fg.TableBuilder(glass)
            builder.zmx("L", name, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=0.5876)
            table = builder.build()
            radius = 45.0 if name.startswith("AL") else 11.0
            pos, dirs = fg.fan_rays(
                (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), n, radius=radius, theta=1e-3, back_mm=5.0, seed=185
            )
            system = load_zmx(common.zmx_path(name), glass=glass).system
            precise = nonseq.build_table(system, 0.5876, glass)
            rows = []
            for _ in range(2):
                start, cpu = time.perf_counter(), time.process_time()
                fg.cpu_trace(table, pos, dirs, max_depth=fg.MAX_DEPTH)
                stand_in = (time.perf_counter() - start, time.process_time() - cpu)
                start, cpu = time.perf_counter(), time.process_time()
                nonseq.trace_nonseq(precise, pos, dirs)
                named = (time.perf_counter() - start, time.process_time() - cpu)
                rows.append(
                    {
                        "cpu_trace_wall_ms": stand_in[0] * 1e3,
                        "cpu_trace_cpu_ms": stand_in[1] * 1e3,
                        "trace_nonseq_wall_ms": named[0] * 1e3,
                        "trace_nonseq_cpu_ms": named[1] * 1e3,
                        "cpu_trace_over_nonseq_by_cpu": stand_in[1] / named[1],
                    }
                )
            out[name] = rows
    return out


COMMANDS = {"cpu": cmd_cpu, "gpu": cmd_gpu, "nonseq": cmd_nonseq}


def main() -> None:
    name = sys.argv[1]
    start = time.perf_counter()
    result = COMMANDS[name]()
    print(f"{name}: {time.perf_counter() - start:.1f} s")
    (OUT / f"e9_speed_{name}.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
