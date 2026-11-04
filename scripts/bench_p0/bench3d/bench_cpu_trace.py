"""Throughput of the project's real f64 tracer (numpy) on bundled lenses."""

import time
from pathlib import Path

import numpy as np

from optray.contracts.optics_types import RayBundle
from optray.glass.catalog import default_glass_provider
from optray.trace.tracer import trace
from optray.zmx.load import load_zmx

ROOT = Path(__file__).resolve().parents[3] / "tests" / "data" / "zmx"
glass = default_glass_provider()
rng = np.random.default_rng(0)
for name in ("LA1131.zmx", "45-089.zmx", "AL100200G.zmx"):
    r = load_zmx(ROOT / name, glass=glass)
    system = r.system
    for n in (10_000, 200_000, 1_000_000):
        rad = 1.0 * np.sqrt(rng.uniform(0, 1, n))
        th = rng.uniform(0, 2 * np.pi, n)
        pos = np.column_stack([rad * np.cos(th), rad * np.sin(th), np.full(n, -5.0)])
        d = np.tile([0.0, 0.0, 1.0], (n, 1))
        t = time.perf_counter()
        res = trace(system, RayBundle(pos, d, system.wavelengths_um[system.primary_wl_index]), glass)
        dt = time.perf_counter() - t
        print(
            f"{name:15s} surfaces {len(system.surfaces):2d}  N {n:>9,}  {dt * 1e3:8.1f} ms  "
            f"{n / dt / 1e6:6.2f} M rays/s  valid {res.valid.mean():.3f}"
        )
