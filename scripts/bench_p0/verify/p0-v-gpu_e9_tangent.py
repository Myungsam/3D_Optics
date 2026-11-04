"""Verifier p0-v-gpu, E9: the rays the lane left out at |cos i| < 1e-3, against 40 digits instead of against CPU f64.

The lane reports 51 hits over 1e-9 mm among 19,192 near-tangent rays on the rod, GPU against CPU, and that the CPU
differs
from itself by more. Neither says which side is wrong. Here the same kind of ray (aimed at the rod's rim from 1 to
1000 mm,
up to 60 degrees off axis, the part at the origin and at +500 mm tilted) goes through ``SagProbe.hit`` in f64 and
through
``fast_gpu.cpu_first_forward``, and both are compared with the closed-form root at 40 digits, by cos i decade.

Re-run: ``uv run --with mpmath python scripts/bench_p0/verify/p0-v-gpu_e9_tangent.py``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
from proto import fast_gpu as fg  # noqa: E402

spec = importlib.util.spec_from_file_location("p0_v_gpu_trace_ref", HERE / "p0-v-gpu_trace_ref.py")
tr = importlib.util.module_from_spec(spec)
sys.modules["p0_v_gpu_trace_ref"] = tr
spec.loader.exec_module(tr)

LIMIT = 1e-9


def rim_rays(rng, n: int, c: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aimed at the rim, gap log-uniform, up to 60 degrees off axis: near-tangent only where the two happen to line
    up."""
    gap = 10.0 ** rng.uniform(-14.0, -2.0, n)
    y = rng.choice((-1.0, 1.0), n) * 1.5 * (1.0 - gap)
    x = rng.uniform(-5.0, 5.0, n)
    tilt = math.radians(60.0) * np.sqrt(rng.uniform(0, 1, n))
    psi = rng.uniform(0, 2 * math.pi, n)
    side = rng.choice((-1.0, 1.0), n)
    d_l = np.column_stack((np.sin(tilt) * np.cos(psi), np.sin(tilt) * np.sin(psi), side * np.cos(tilt)))
    return x, y, d_l, gap


def tangent_rays(rng, n: int, c: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aimed along the tangent at points all over the part of the rod within 60 degrees of the axis, off it by
    1e-9..1e-2 rad.

    This is the population the lane's filter removes: its rays at 30 and 60 degrees meet the tangent at mid-surface too.
    """
    y = rng.choice((-1.0, 1.0), n) * rng.uniform(0.75, 1.45, n)
    x = rng.uniform(-5.0, 5.0, n)
    q = np.sqrt((1.0 - c * y) * (1.0 + c * y))
    normal = np.column_stack((np.zeros(n), -c * y, q))
    tangent = np.column_stack((np.zeros(n), q, c * y))
    eps = 10.0 ** rng.uniform(-9.0, -2.0, n)
    side = rng.choice((-1.0, 1.0), n)
    out = rng.uniform(-0.3, 0.3, n)  # out of the y-z plane: x does not change the surface, so cos i keeps its size
    d_l = np.cos(eps)[:, None] * tangent + side[:, None] * np.sin(eps)[:, None] * normal
    d_l = d_l * np.cos(out)[:, None] + np.column_stack((np.sin(out), np.zeros(n), np.zeros(n)))
    return x, y, d_l, eps


def run(label: str, position, axis, n: int, mp_max: int, population=rim_rays) -> dict:
    builder = fg.TableBuilder()
    builder.zmx("L", "45-940.zmx", position, axis, wl_um=0.5876)
    table = builder.build()
    row = table.rows[0]
    rng = np.random.default_rng(91)
    c = float(row.surface.curv)
    x, y, d_l, _ = population(rng, n, c)
    z = c * y * y / (1.0 + np.sqrt((1.0 - c * y) * (1.0 + c * y)))
    dist = 10.0 ** rng.uniform(0.0, 3.0, n)
    p_l = np.column_stack((x, y, z)) - dist[:, None] * d_l
    pos, dirs = row.origin + p_l @ row.rotation.T, d_l @ row.rotation.T

    # the exact local ray, from the f64 global one the GPU receives
    lp = (pos - row.origin) @ row.rotation
    ld = dirs @ row.rotation
    quad = table.arrays()["quad"][0]
    t_min = np.full(n, -fg.T_EPS_F64)
    cpu = fg.cpu_first_forward(row.surface, quad, row.extent, lp, ld, t_min, np.zeros(n, dtype=bool))
    with common.gpu_exclusive():
        device = fg.acquire_device(required_features=["shader-f64"])
        got = fg.SagProbe(device, table, real="f64").hit(0, pos, dirs)
    hit = got[:, 7] > 0.0
    both = hit & cpu["ok"]
    q = np.sqrt(np.maximum((1.0 - c * cpu["hit"][:, 1]) * (1.0 + c * cpu["hit"][:, 1]), 0.0))
    normal = np.column_stack((np.zeros(n), -c * cpu["hit"][:, 1], q))
    cos_i = np.abs(np.sum(ld * normal, axis=1))
    edges = np.array([0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 2.0])
    rows = []
    part = tr.Part("rod", "cyl", curv=float(row.surface.curv), extent=("rect", row.extent[1], row.extent[2]))
    rng2 = np.random.default_rng(92)
    for k in range(len(edges) - 1):
        pick = np.flatnonzero(both & (cos_i >= edges[k]) & (cos_i < edges[k + 1]))
        chosen = pick if pick.size <= mp_max else rng2.choice(pick, mp_max, replace=False)
        gpu_err, cpu_err = [], []
        for i in chosen:
            p_mp = [
                sum(
                    mp.mpf(float(row.rotation[r, j])) * (mp.mpf(float(pos[i, r])) - mp.mpf(float(row.origin[r])))
                    for r in range(3)
                )
                for j in range(3)
            ]
            d_mp = [
                sum(mp.mpf(float(row.rotation[r, j])) * mp.mpf(float(dirs[i, r])) for r in range(3)) for j in range(3)
            ]
            roots = tr._mp_roots(part, tuple(p_mp), tuple(d_mp))
            if not roots:
                continue
            t_cpu = mp.mpf(float(cpu["t"][i]))
            t = min(roots, key=lambda v: abs(v - t_cpu))
            truth = [p_mp[j] + t * d_mp[j] for j in range(3)]
            gpu_err.append(float(mp.sqrt(sum((mp.mpf(float(got[i, j])) - truth[j]) ** 2 for j in range(3)))))
            cpu_err.append(float(mp.sqrt(sum((mp.mpf(float(cpu["hit"][i, j])) - truth[j]) ** 2 for j in range(3)))))
        rows.append(
            {
                "cos_i": [float(edges[k]), float(edges[k + 1])],
                "n_rays": int(pick.size),
                "n_checked": len(gpu_err),
                "gpu_max": float(max(gpu_err, default=0.0)),
                "gpu_over": int(sum(v > LIMIT for v in gpu_err)),
                "cpu_max": float(max(cpu_err, default=0.0)),
                "cpu_over": int(sum(v > LIMIT for v in cpu_err)),
                "gpu_vs_cpu_max": float(np.linalg.norm(got[pick, :3] - cpu["hit"][pick], axis=1).max(initial=0.0)),
                "gpu_vs_cpu_over": int(
                    np.count_nonzero(np.linalg.norm(got[pick, :3] - cpu["hit"][pick], axis=1) > LIMIT)
                ),
            }
        )
    return {
        "label": label,
        "n": n,
        "only_gpu": int(np.count_nonzero(hit & ~cpu["ok"])),
        "only_cpu": int(np.count_nonzero(cpu["ok"] & ~hit)),
        "bands": rows,
    }


def main() -> None:
    out = []
    for name, population, n in (("rim", rim_rays, 200_000), ("tangent", tangent_rays, 60_000)):
        out.append(run(f"{name}, origin", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), n, 1200, population))
        out.append(run(f"{name}, +500 tilted", (499.93, -499.87, 499.81), (1.0, 2.0, 3.0), n, 1200, population))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
