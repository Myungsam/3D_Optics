"""Offscreen pygfx benchmark on this PC: a 3DOptix-like scene (PBR, shadow, instanced parts, ray segments).

Pre-P0 prototype: it takes the GPU at import, so run it only from a wrapper holding ``common.gpu_exclusive()``.
"""

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
import pygfx as gfx
import wgpu
from PIL import Image
from rendercanvas.offscreen import RenderCanvas

N_PARTS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
N_RAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
proc = psutil.Process(os.getpid())
rss0 = proc.memory_info().rss
adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
print("adapter:", adapter.info["device"], "|", adapter.info["backend_type"])

canvas = RenderCanvas(size=(1600, 900))
renderer = gfx.WgpuRenderer(canvas)
scene = gfx.Scene()
scene.add(gfx.AmbientLight(intensity=0.4))
sun = gfx.DirectionalLight(intensity=2.5, cast_shadow=True)
sun.local.position = (200, 400, 300)
scene.add(sun)

floor = gfx.Mesh(gfx.box_geometry(800, 2, 800), gfx.MeshStandardMaterial(color="#555"))
floor.local.y = -40
floor.receive_shadow = True
scene.add(floor)

part_geo = gfx.cylinder_geometry(10, 10, 12, radial_segments=64, height_segments=32)
n_tri = len(part_geo.indices.data)
parts = gfx.InstancedMesh(part_geo, gfx.MeshStandardMaterial(color="#222", roughness=0.4, metalness=0.8), N_PARTS)
rng = np.random.default_rng(0)
for i in range(N_PARTS):
    m = np.eye(4)
    m[:3, 3] = rng.uniform(-300, 300), rng.uniform(-30, 60), rng.uniform(-300, 300)
    parts.set_matrix_at(i, m)
parts.cast_shadow = True
scene.add(parts)

seg = np.zeros((N_RAYS * 2, 3), np.float32)
seg[::2] = rng.uniform(-5, 5, (N_RAYS, 3)) + [-300, 10, 0]
seg[1::2] = rng.uniform(-5, 5, (N_RAYS, 3)) + [300, 10, 0]
rays = gfx.Line(gfx.Geometry(positions=seg), gfx.LineSegmentMaterial(thickness=1.0, color="#7f0"))
scene.add(rays)

camera = gfx.PerspectiveCamera(50, 16 / 9)
camera.show_object(scene)
canvas.request_draw(lambda: renderer.render(scene, camera))

t0 = time.perf_counter()
first = canvas.draw()
t_first = time.perf_counter() - t0
times = []
for _ in range(40):
    camera.local.position = camera.local.position + np.array([1.0, 0.0, 0.0])
    t = time.perf_counter()
    canvas.draw()
    times.append(time.perf_counter() - t)
times = np.array(times[5:]) * 1e3
print(f"parts {N_PARTS} x {n_tri} tris = {N_PARTS * n_tri:,} tris; ray segments {N_RAYS:,}; 1600x900")
print(
    f"first frame {t_first:.2f} s; frame median {np.median(times):.1f} ms, "
    f"p95 {np.percentile(times, 95):.1f} ms (includes readback)"
)
print(f"RSS growth {(proc.memory_info().rss - rss0) / 2**20:.0f} MB, RSS total {proc.memory_info().rss / 2**20:.0f} MB")

png = Path(tempfile.gettempdir()) / f"pygfx_{N_PARTS}.png"
Image.fromarray(np.asarray(first)[..., :3]).save(png)
print("image", png, np.asarray(first).shape, "nonblack", float((np.asarray(first)[..., :3].sum(-1) > 0).mean()))
