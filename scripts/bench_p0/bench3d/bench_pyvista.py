"""Offscreen PyVista/VTK benchmark with the same scene size (merged parts, no instancing helper).

``pyvista`` is not in ``uv.lock``, so this copy needs ``uv run --with pyvista``.
"""

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
import pyvista as pv

N_PARTS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
N_RAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
proc = psutil.Process(os.getpid())
rss0 = proc.memory_info().rss

rng = np.random.default_rng(0)
base = pv.Cylinder(radius=10, height=12, resolution=64, capping=True).triangulate().subdivide(2)
n_tri = base.n_cells
parts = pv.MultiBlock()
points = []
faces = []
offset = 0
b_pts = np.asarray(base.points)
b_faces = base.faces.reshape(-1, 4).copy()
for _ in range(N_PARTS):
    points.append(b_pts + rng.uniform(-300, 300, 3))
    f = b_faces.copy()
    f[:, 1:] += offset
    faces.append(f)
    offset += len(b_pts)
mesh = pv.PolyData(np.vstack(points), np.vstack(faces).ravel())

seg = np.zeros((N_RAYS * 2, 3), np.float32)
seg[::2] = rng.uniform(-5, 5, (N_RAYS, 3)) + [-300, 10, 0]
seg[1::2] = rng.uniform(-5, 5, (N_RAYS, 3)) + [300, 10, 0]
lines = np.column_stack([np.full(N_RAYS, 2), np.arange(0, N_RAYS * 2, 2), np.arange(1, N_RAYS * 2, 2)]).ravel()
rays = pv.PolyData(seg, lines=lines)

pl = pv.Plotter(off_screen=True, window_size=(1600, 900), lighting="three lights")
pl.add_mesh(mesh, color="#222222", pbr=True, metallic=0.8, roughness=0.4)
pl.add_mesh(rays, color="#77ff00", line_width=1)
pl.add_mesh(pv.Cube(center=(0, -40, 0), x_length=800, y_length=2, z_length=800), color="#555555")
pl.enable_shadows()
print("gpu:", [ln for ln in pl.render_window.ReportCapabilities().splitlines() if "renderer" in ln.lower()][:1])
t0 = time.perf_counter()
pl.show(auto_close=False, interactive=False)
t_first = time.perf_counter() - t0
times = []
for _ in range(40):
    pl.camera.azimuth += 0.2
    t = time.perf_counter()
    pl.render()
    times.append(time.perf_counter() - t)
times = np.array(times[5:]) * 1e3
print(f"parts {N_PARTS} x {n_tri} tris = {N_PARTS * n_tri:,} tris; ray segments {N_RAYS:,}; 1600x900")
print(f"first frame {t_first:.2f} s; frame median {np.median(times):.1f} ms, p95 {np.percentile(times, 95):.1f} ms")
print(f"RSS growth {(proc.memory_info().rss - rss0) / 2**20:.0f} MB, RSS total {proc.memory_info().rss / 2**20:.0f} MB")
pl.screenshot(Path(tempfile.gettempdir()) / f"pyvista_{N_PARTS}.png")
pl.close()
