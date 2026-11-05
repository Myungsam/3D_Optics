"""Verifier p0-v-gpu, E5: FastRays loses oblique hits on a flat surface far from its vertex (not in the lane's
checked range).

Found through the rod: 177 of 50,000 roots end as ``escape`` on the GPU where a wide detector should absorb them, all
one way,
with ``newton_failed`` = 351. A flat surface has the exact root ``t = -q.z / d.z``, but ``first_forward`` still runs
Newton on
it. With no sag and no gradient, the round-off floor in ``newton`` (intersect.wgsl:91) is 0, so the step must fall
below the
tolerance. The step is the round-off of ``q.z + t d.z`` divided by ``d.z``, which does not converge at all once it is
above
the tolerance: 8 evaluations pass, the root is given up, and the ray goes on through the surface.

Here: hit rate on one flat surface against angle and offset, f32 and f64, at the origin and at +500 mm, with the
closed form
as the reference (every ray hits, inside the extent). Then the same shader with the floor extended by the round-off
of that
sum, as a what-if held in memory only: the losses must go away if this is the cause, and the rod's paths must agree
again.

Re-run: ``uv run --with mpmath python scripts/bench_p0/verify/p0-v-gpu_e5_plane.py``.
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
import numpy as np  # noqa: E402
from proto import fast_gpu as fg  # noqa: E402

spec = importlib.util.spec_from_file_location("p0_v_gpu_e9", HERE / "p0-v-gpu_e9.py")
e9 = importlib.util.module_from_spec(spec)
sys.modules["p0_v_gpu_e9"] = e9
spec.loader.exec_module(e9)

ANGLES = (0.0, 30.0, 45.0, 60.0, 70.0, 80.0, 85.0, 88.0)
OFFSETS = (1.0, 10.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
NOISE_OLD = "let noise = ulps_eps * (abs(s.z) * s.w + abs(s.ax * x) + abs(s.ay * y)) / abs(den);"
NOISE_NEW = (
    "let noise = ulps_eps * ((abs(s.z) + abs(q.z) + abs(t * d.z)) * s.w + abs(s.ax * x) + abs(s.ay * y)) / abs(den);"
)


def rays_on_plane(row: fg.TableSurface, offset: float, angle_deg: float, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Rays that hit the plane ``offset`` mm from the vertex, ``angle_deg`` off its normal, from 100 mm of path away."""
    psi = rng.uniform(0.0, 2.0 * math.pi, n)
    hit = np.column_stack((offset * np.cos(psi), offset * np.sin(psi), np.zeros(n)))
    theta = math.radians(angle_deg)
    az = rng.uniform(0.0, 2.0 * math.pi, n)
    side = rng.choice((-1.0, 1.0), n)
    d_l = np.column_stack((math.sin(theta) * np.cos(az), math.sin(theta) * np.sin(az), side * math.cos(theta)))
    p_l = hit - 100.0 * d_l
    return row.origin + p_l @ row.rotation.T, d_l @ row.rotation.T


def grid(probe: fg.SagProbe, row: fg.TableSurface, real: str, n: int) -> list[dict]:
    rng = np.random.default_rng(93)
    rows = []
    for angle in ANGLES:
        for offset in OFFSETS:
            pos, dirs = rays_on_plane(row, offset, angle, n, rng)
            if real == "f32":
                pos, dirs = pos.astype(np.float32), dirs.astype(np.float32)
            got = probe.hit(0, pos, dirs).astype(np.float64)
            hits = int(np.count_nonzero(got[:, 7] > 0.0))
            rows.append(
                {"angle": angle, "offset": offset, "lost": n - hits, "evals_max": int(got[:, 9].max(initial=0))}
            )
    return rows


def table_of(position, axis) -> fg.FastTable:
    builder = fg.TableBuilder()
    builder.detector("D", position, axis, 2000.0)
    return builder.build()


def show(rows: list[dict], n: int) -> list[str]:
    lines = []
    for angle in ANGLES:
        cells = [next(r for r in rows if r["angle"] == angle and r["offset"] == o) for o in OFFSETS]
        lines.append(f"  {angle:4.0f} deg: " + " ".join(f"{100.0 * c['lost'] / n:6.1f}" for c in cells))
    return lines


def main() -> None:
    n = 2000
    out: dict = {"offsets_mm": OFFSETS, "angles_deg": ANGLES, "n_per_cell": n}
    source = (fg.SHADER_DIR / "intersect.wgsl").read_text(encoding="utf-8")
    if NOISE_OLD not in source:
        raise ValueError("the what-if lost its anchor in intersect.wgsl")
    what_if = {"intersect": source.replace(NOISE_OLD, NOISE_NEW)}
    with common.gpu_exclusive():
        device = fg.acquire_device(required_features=["shader-f64"])
        for label, position, axis in (
            ("origin", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ("+500 tilted", (499.93, -499.87, 499.81), (1.0, 2.0, 3.0)),
        ):
            table = table_of(position, axis)
            row = table.rows[0]
            out[f"{label} f32"] = grid(fg.SagProbe(device, table), row, "f32", n)
            out[f"{label} f32 with the what-if floor"] = grid(
                fg.SagProbe(device, table, sources=what_if), row, "f32", n
            )
            out[f"{label} f64"] = grid(fg.SagProbe(device, table, real="f64"), row, "f64", n)
    print("percent of rays lost, by angle (rows) and offset from the vertex in mm (columns):", OFFSETS)
    for key, rows in out.items():
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            print(key, "evals max", max(r["evals_max"] for r in rows))
            print("\n".join(show(rows, n)))

    # the rod's beam through the tracer, shader as it is and with the what-if floor
    table = e9.rod_table((-499.93, 499.87, -499.81), (1.0, 2.0, 3.0))
    pos, dirs = e9.beam(np.array((-499.93, 499.87, -499.81)), (1.0, 2.0, 3.0), 50_000, 2.0, 1e-3, 30.0, 85)
    own = e9.tree.tree_np(e9.bench_from_table(table), pos, dirs)
    n_events = int(len(own["root"]) * 1.2) + 2048
    for label, kw in (("as it is", {}), ("with the what-if floor", {"sources": what_if})):
        gpu, counters = e9.gpu_events(table, pos, dirs, "f32", n_events, 200_000, **kw)
        out[f"rod at -500 mm, {label}"] = {
            "newton_failed": counters["newton_failed"],
            "max_newton": counters["max_newton"],
            "terminal_agreement": e9.terminal_agreement(gpu, own),
        }
        print(f"rod at -500 mm, {label}:", out[f"rod at -500 mm, {label}"])
    (e9.OUT / "e5_plane.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
