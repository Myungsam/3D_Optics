"""wgpu compute prototype: non-sequential nearest-hit refraction in f32 on this GPU, and its f32 error vs f64.

Pre-P0 prototype: it takes the GPU at import, so run it only from a wrapper holding ``common.gpu_exclusive()``.
"""

import struct
import time

import numpy as np
import wgpu

WGSL = """
struct Ray { pos: vec4<f32>, dir: vec4<f32> };   // pos.w = OPL; dir.w = refractive index now
struct Surf { z: f32, c: f32, n_after: f32, pad: f32 };
struct Params { n_rays: u32, n_surf: u32, n_bounce: u32, pad: u32 };
@group(0) @binding(0) var<storage, read_write> rays: array<Ray>;
@group(0) @binding(1) var<storage, read> surfs: array<Surf>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.n_rays) { return; }
    var p = rays[id.x].pos.xyz; var opl = rays[id.x].pos.w;
    var d = rays[id.x].dir.xyz; var n = rays[id.x].dir.w;
    for (var b = 0u; b < params.n_bounce; b++) {
        var best_t = 1e30; var best_i = -1;
        for (var i = 0u; i < params.n_surf; i++) {      // brute force: every surface, every bounce
            let s = surfs[i];
            let t0 = (s.z - p.z) / d.z;
            let x = p.xy + t0 * d.xy;
            let f = s.c * dot(x, x);
            let g = d.z - s.c * dot(x, d.xy);
            let disc = g * g - s.c * f;
            if (disc < 0.0) { continue; }
            let t = t0 + f / (g + sqrt(disc));
            if (t > 1e-4 && t < best_t) { best_t = t; best_i = i32(i); }
        }
        if (best_i < 0) { break; }
        let s = surfs[best_i];
        p = p + best_t * d; opl = opl + n * best_t;
        let nrm = normalize(vec3<f32>(-s.c * p.x, -s.c * p.y, 1.0 - s.c * (p.z - s.z)));
        let mu = n / s.n_after;
        let ci = dot(d, nrm);
        let k = 1.0 - mu * mu * (1.0 - ci * ci);
        if (k < 0.0) { break; }
        d = normalize(mu * d + (sqrt(k) - mu * ci) * nrm);
        n = s.n_after;
    }
    rays[id.x] = Ray(vec4<f32>(p, opl), vec4<f32>(d, n));
}
"""


def f64_reference(pos0, surfs, bounces):
    p, d = pos0[:, :3].astype(np.float64).copy(), np.tile([0.0, 0.0, 1.0], (len(pos0), 1))
    n, opl = np.ones(len(p)), np.zeros(len(p))
    for b in range(bounces):
        z, c, n2, _ = surfs[b]
        t0 = (z - p[:, 2]) / d[:, 2]
        x = p[:, :2] + t0[:, None] * d[:, :2]
        f = c * (x**2).sum(1)
        g = d[:, 2] - c * (x * d[:, :2]).sum(1)
        t = t0 + f / (g + np.sqrt(g * g - c * f))
        p = p + t[:, None] * d
        opl += n * t
        nrm = np.column_stack([-c * p[:, 0], -c * p[:, 1], 1 - c * (p[:, 2] - z)])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        mu = n / n2
        ci = (d * nrm).sum(1)
        d = mu[:, None] * d + (np.sqrt(1 - mu * mu * (1 - ci * ci)) - mu * ci)[:, None] * nrm
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        n = np.full(len(p), n2)
    return p, opl


adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
print("adapter:", adapter.info["device"], "|", adapter.info["backend_type"])
print(
    "shader-f64 feature:",
    "shader-f64" in adapter.features,
    "| features with 'float':",
    [f for f in adapter.features if "float" in f],
)
device = adapter.request_device_sync(
    required_limits={
        "max_storage_buffer_binding_size": min(2**31 - 4, adapter.limits["max-storage-buffer-binding-size"]),
        "max_buffer_size": min(2**32 - 4, adapter.limits["max-buffer-size"]),
    }
)
module = device.create_shader_module(code=WGSL)
pipeline = device.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})


def run(rays0, surfs, bounces, repeats=8):
    n_rays, n_surf = len(rays0), len(surfs)
    usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
    b_rays = device.create_buffer_with_data(data=rays0.tobytes(), usage=usage)
    b_surf = device.create_buffer_with_data(data=np.array(surfs, np.float32).tobytes(), usage=wgpu.BufferUsage.STORAGE)
    b_par = device.create_buffer_with_data(
        data=struct.pack("4I", n_rays, n_surf, bounces, 0), usage=wgpu.BufferUsage.UNIFORM
    )
    bg = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[
            {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
            for i, b in enumerate((b_rays, b_surf, b_par))
        ],
    )
    times = []
    out = None
    for _ in range(repeats):
        device.queue.write_buffer(b_rays, 0, rays0.tobytes())
        t = time.perf_counter()
        enc = device.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(pipeline)
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups((n_rays + 255) // 256)
        cp.end()
        device.queue.submit([enc.finish()])
        out = np.frombuffer(device.queue.read_buffer(b_rays), np.float32).reshape(-1, 8)
        times.append(time.perf_counter() - t)
    return float(np.median(times[1:])), out


rng = np.random.default_rng(0)


def make_rays(n, radius=1.0, z=-5.0):
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    th = rng.uniform(0, 2 * np.pi, n)
    a = np.zeros((n, 8), np.float32)
    a[:, 0], a[:, 1], a[:, 2] = r * np.cos(th), r * np.sin(th), z
    a[:, 6] = 1.0  # dir z
    a[:, 7] = 1.0  # index
    return a


print("-- throughput (includes copy back to the CPU), brute-force nearest hit")
for n, m, b in ((1_000_000, 10, 10), (1_000_000, 50, 10), (10_000_000, 50, 10), (1_000_000, 200, 20)):
    surfs = [(float(i * 20), 1 / 500.0, 1.5 if i % 2 == 0 else 1.0, 0.0) for i in range(m)]
    dt, _ = run(make_rays(n), surfs, b)
    print(f"N {n:>10,}  surfaces {m:3d}  bounces {b:2d}  {dt * 1e3:8.1f} ms  {n / dt / 1e6:8.1f} M rays/s")

print("-- f32 error vs f64, LA1131-like lens (R 25.8, t 5.3, n 1.5168), image at 46.3 mm, wl 0.5876 um")
surfs = [(0.0, 1 / 25.8, 1.5168, 0.0), (5.3, 0.0, 1.0, 0.0), (5.3 + 46.3, 0.0, 1.0, 0.0)]
for radius, label in ((1.0, "w = 1 mm"), (10.0, "r = 10 mm")):
    rays = make_rays(1_000_000, radius=radius)
    _, gpu = run(rays, surfs, 3)
    ref_p, ref_opl = f64_reference(rays.astype(np.float64), surfs, 3)
    dp = np.linalg.norm(gpu[:, :3].astype(np.float64) - ref_p, axis=1)
    dopl = gpu[:, 3].astype(np.float64) - ref_opl
    # OPL relative to its mean: what a wavefront/interference result sees
    e = dopl - dopl.mean()
    print(
        f"{label}: position err max {dp.max() * 1e3:.3f} um, p99 {np.percentile(dp, 99) * 1e3:.3f} um; "
        f"OPL err rms {e.std() / 0.5876e-3:.3f} waves, max {np.abs(e).max() / 0.5876e-3:.3f} waves"
    )


print("-- GPU f64 attempt")
if "shader-f64" in adapter.features:
    try:
        dev64 = adapter.request_device_sync(
            required_features=["shader-f64"],
            required_limits={
                "max_storage_buffer_binding_size": min(2**31 - 4, adapter.limits["max-storage-buffer-binding-size"]),
                "max_buffer_size": min(2**32 - 4, adapter.limits["max-buffer-size"]),
            },
        )
        code = (
            WGSL.replace("f32", "f64")
            .replace("var best_t = 1e30;", "var best_t: f64 = 1e30;")
            .replace("t > 1e-4", "t > f64(1e-4)")
        )
        m64 = dev64.create_shader_module(code=code)
        p64 = dev64.create_compute_pipeline(layout="auto", compute={"module": m64, "entry_point": "main"})

        def run64(rays0, surfs, bounces, repeats=6):
            n_rays = len(rays0)
            usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
            br = dev64.create_buffer_with_data(data=rays0.tobytes(), usage=usage)
            bs = dev64.create_buffer_with_data(
                data=np.array(surfs, np.float64).tobytes(), usage=wgpu.BufferUsage.STORAGE
            )
            bp = dev64.create_buffer_with_data(
                data=struct.pack("4I", n_rays, len(surfs), bounces, 0), usage=wgpu.BufferUsage.UNIFORM
            )
            bg = dev64.create_bind_group(
                layout=p64.get_bind_group_layout(0),
                entries=[
                    {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                    for i, b in enumerate((br, bs, bp))
                ],
            )
            times = []
            for _ in range(repeats):
                dev64.queue.write_buffer(br, 0, rays0.tobytes())
                t = time.perf_counter()
                enc = dev64.create_command_encoder()
                cp = enc.begin_compute_pass()
                cp.set_pipeline(p64)
                cp.set_bind_group(0, bg)
                cp.dispatch_workgroups((n_rays + 255) // 256)
                cp.end()
                dev64.queue.submit([enc.finish()])
                out = np.frombuffer(dev64.queue.read_buffer(br), np.float64).reshape(-1, 8)
                times.append(time.perf_counter() - t)
            return float(np.median(times[1:])), out

        surfs50 = [(float(i * 20), 1 / 500.0, 1.5 if i % 2 == 0 else 1.0, 0.0) for i in range(50)]
        dt, _ = run64(make_rays(1_000_000).astype(np.float64), surfs50, 10)
        print(f"f64 N 1,000,000 surfaces 50 bounces 10: {dt * 1e3:.1f} ms, {1 / dt:.1f} M rays/s")
        rays = make_rays(1_000_000, radius=10.0).astype(np.float64)
        _, gpu = run64(rays, surfs, 3)
        ref_p, ref_opl = f64_reference(rays, surfs, 3)
        dp = np.linalg.norm(gpu[:, :3] - ref_p, axis=1)
        e = gpu[:, 3] - ref_opl
        e = e - e.mean()
        print(f"f64 r=10: position err max {dp.max() * 1e3:.2e} um; OPL err rms {e.std() / 0.5876e-3:.2e} waves")
    except Exception as exc:
        print("f64 failed:", type(exc).__name__, str(exc)[:300])
