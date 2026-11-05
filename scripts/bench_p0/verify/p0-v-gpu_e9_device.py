"""Verifier p0-v-gpu, E9: the device claims, in fresh processes, with no lane code except the tracer under test.

- Which adapters of this PC promise ``shader-f64``, and does each promise hold when a device is asked for it?
- ``preconfigure_default_device(required_features={"shader-f64"})``: plan line 174's spelling. Refused as the lane says?
- ``preferred_features``: does it give the feature on Vulkan, and drop it silently on an adapter without it?
- f32 tracer results on a device with and without the feature: identical bits, after sorting, as the lane says?
- The driver's arithmetic in f32 and f64 against strict IEEE (numpy): add, subtract, multiply, divide, sqrt, and whether
  ``(a - b) - c`` is reassociated, the fact behind ``to_local`` and every "no TwoSum" rule in the lane's notes.

Re-run: ``uv run python scripts/bench_p0/verify/p0-v-gpu_e9_device.py`` (spawns one fresh process per question).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import numpy as np  # noqa: E402

ARITH = """
@group(0) @binding(0) var<storage, read> a: array<REAL>;
@group(0) @binding(1) var<storage, read> b: array<REAL>;
@group(0) @binding(2) var<storage, read> c: array<REAL>;
@group(0) @binding(3) var<storage, read_write> out: array<REAL>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = arrayLength(&a);
    if (id.x >= n) { return; }
    let i = id.x;
    switch OP {
        case 0: { out[i] = a[i] + b[i]; }
        case 1: { out[i] = a[i] - b[i]; }
        case 2: { out[i] = a[i] * b[i]; }
        case 3: { out[i] = a[i] / b[i]; }
        case 4: { out[i] = sqrt(a[i]); }
        case 5: { out[i] = (a[i] - b[i]) - c[i]; }
        default: { out[i] = a[i] * b[i] - c[i]; }
    }
}
"""


def adapters() -> dict:
    import wgpu

    out = []
    for adapter in wgpu.gpu.enumerate_adapters_sync():
        info = adapter.info
        promises = "shader-f64" in adapter.features
        try:
            device = adapter.request_device_sync(required_features=["shader-f64"])
            has = "shader-f64" in device.features
            device.create_shader_module(code="@compute @workgroup_size(1) fn main() { var x: f64 = 1.0; x = x * 2.0; }")
            real = has
            error = None
        except Exception as exc:  # noqa: BLE001 - the failure is the finding
            real, error = False, f"{type(exc).__name__}: {str(exc)[:90]}"
        out.append(
            {
                "adapter": f"{info['backend_type']} {info['adapter_type']} {info['device']}",
                "promises": promises,
                "real": real,
                "error": error,
            }
        )
    return {"adapters": out}


def preconfigure_required() -> dict:
    import wgpu

    try:
        wgpu.preconfigure_default_device("verifier", required_features={"shader-f64"})
    except Exception as exc:  # noqa: BLE001
        return {"raised": type(exc).__name__, "message": str(exc)[:200]}
    return {"raised": None}


def preconfigure_preferred(backend: str) -> dict:
    import wgpu

    adapter = next(
        a
        for a in wgpu.gpu.enumerate_adapters_sync()
        if a.info["backend_type"] == backend and a.info["adapter_type"] != "CPU"
    )
    wgpu.preconfigure_default_device("verifier", adapter=adapter, preferred_features={"shader-f64"})
    device = wgpu.utils.get_default_device()
    return {"backend": backend, "device_has_f64": "shader-f64" in device.features}


def f32_hash(with_feature: bool) -> dict:
    from proto import fast_gpu as fg

    table = fg.demo_scene()
    pos, dirs = fg.demo_rays(20_000, seed=4245)
    device = fg.acquire_device(required_features=["shader-f64"] if with_feature else [])
    tracer = fg.FastTracer(device, max_segments=0, max_events=800_000, max_rays=120_000, max_depth=fg.MAX_DEPTH)
    tracer.set_table(table)
    tracer.set_rays(pos, dirs)
    tracer.run()
    events = tracer.read_events()
    order = np.lexsort((events["tag"][:, 1], events["tag"][:, 0]))
    return {
        "with_feature": with_feature,
        "events": len(events),
        "sha256": hashlib.sha256(events[order].tobytes()).hexdigest()[:16],
    }


def arith(real: str) -> dict:
    from proto import fast_gpu as fg

    code_real = {"f32": "f32", "f64": "f64"}[real]
    ftype = {"f32": np.float32, "f64": np.float64}[real]
    bits = {"f32": 24, "f64": 53}[real]
    rng = np.random.default_rng(94)
    n = 1 << 18
    a = (rng.uniform(1.0, 2.0, n) * 2.0 ** rng.integers(-6, 8, n)).astype(ftype)
    b = (rng.uniform(1.0, 2.0, n) * 2.0 ** rng.integers(-6, 8, n)).astype(ftype)
    c = (rng.uniform(1.0, 2.0, n) * 2.0 ** rng.integers(-12, 2, n)).astype(ftype)
    device = fg.acquire_device(required_features=["shader-f64"])
    import wgpu

    usage = wgpu.BufferUsage
    buffers = [device.create_buffer_with_data(data=x.tobytes(), usage=usage.STORAGE) for x in (a, b, c)]
    out_buffer = device.create_buffer(size=a.nbytes, usage=usage.STORAGE | usage.COPY_SRC)
    strict = {
        "add": a + b,
        "sub": a - b,
        "mul": a * b,
        "div": a / b,
        "sqrt": np.sqrt(a),
    }
    report: dict = {"real": real}
    for op, name in enumerate(("add", "sub", "mul", "div", "sqrt", "reassoc", "fma")):
        text = ARITH.replace("REAL", code_real).replace("OP", f"{op}u")
        module = device.create_shader_module(code=text)
        pipe = device.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})
        entries = [
            {"binding": i, "resource": {"buffer": b_, "offset": 0, "size": b_.size}} for i, b_ in enumerate(buffers)
        ]
        entries = [*entries, {"binding": 3, "resource": {"buffer": out_buffer, "offset": 0, "size": out_buffer.size}}]
        bind = device.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=entries)
        encoder = device.create_command_encoder()
        cp = encoder.begin_compute_pass()
        cp.set_pipeline(pipe)
        cp.set_bind_group(0, bind)
        cp.dispatch_workgroups((n + 63) // 64)
        cp.end()
        device.queue.submit([encoder.finish()])
        got = np.frombuffer(device.queue.read_buffer(out_buffer), dtype=ftype)
        if name in strict:
            want = strict[name]
            ulps = np.abs(got.astype(np.float64) - want.astype(np.float64)) / np.spacing(np.abs(want)).astype(
                np.float64
            )
            report[name] = {"exact_fraction": float(np.mean(got == want)), "ulp_max": float(ulps.max())}
        elif name == "reassoc":
            written = (a - b) - c
            moved = a - (b + c)
            report[name] = {
                "equal_written_form": float(np.mean(got == written)),
                "equal_a_minus_b_plus_c": float(np.mean(got == moved)),
                "fraction_where_the_two_forms_differ": float(np.mean(written != moved)),
            }
        else:
            from fractions import Fraction

            sample = np.arange(0, n, 64)
            exact = np.array(
                [float(Fraction(float(a[i])) * Fraction(float(b[i])) - Fraction(float(c[i]))) for i in sample],
                dtype=np.float64,
            ).astype(ftype)
            written = a * b - c
            report[name] = {
                "equal_two_roundings": float(np.mean(got[sample] == written[sample])),
                "equal_single_rounding_fma": float(np.mean(got[sample] == exact)),
                "fraction_where_they_differ": float(np.mean(written[sample] != exact)),
            }
    report["mantissa_bits"] = bits
    return report


def child(mode: str) -> None:
    head, _, tail = mode.partition(":")
    if head in ("adapters", "preconfigure_required", "preconfigure_preferred"):
        function = {
            "adapters": adapters,
            "preconfigure_required": preconfigure_required,
            "preconfigure_preferred": lambda: preconfigure_preferred(tail),
        }[head]
        with common.gpu_exclusive():
            print("VERIFIER " + json.dumps(function()))
        return
    if head == "f32_hash":
        with common.gpu_exclusive():
            print("VERIFIER " + json.dumps(f32_hash(tail == "on")))
        return
    if head == "arith":
        with common.gpu_exclusive():
            print("VERIFIER " + json.dumps(arith(tail)))
        return
    raise ValueError(mode)


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(sys.argv[2])
        return
    results = {}
    for mode in (
        "adapters",
        "preconfigure_required",
        "preconfigure_preferred:Vulkan",
        "preconfigure_preferred:D3D12",
        "f32_hash:off",
        "f32_hash:on",
        "arith:f32",
        "arith:f64",
    ):
        done = subprocess.run(
            [sys.executable, __file__, "--child", mode], capture_output=True, text=True, timeout=240, encoding="utf-8"
        )
        line = next((x for x in done.stdout.splitlines() if x.startswith("VERIFIER ")), None)
        results[mode] = json.loads(line[9:]) if line else {"failed": (done.stderr or "")[-600:]}
        print(mode, json.dumps(results[mode]))


if __name__ == "__main__":
    main()
