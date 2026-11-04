"""Verifier p0-v-bridge: the reference tracer checked on closed forms, then against v1.1 on the original files.

Rerun: ``uv run python scripts/bench_p0/verify/p0-v-bridge_ref_check.py``. Runs in under a minute with no proto import.
Planted defects: the reference's own +tx sign and a wrong index must both trip the closed-form checks.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402

spec = importlib.util.spec_from_file_location("v_bridge_ref", HERE / "p0-v-bridge_ref.py")
ref = importlib.util.module_from_spec(spec)
sys.modules["v_bridge_ref"] = ref
spec.loader.exec_module(ref)

from optray.contracts.optics_types import RayBundle  # noqa: E402
from optray.geometry.frames import surface_frames  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.trace.tracer import trace  # noqa: E402
from optray.zmx.load import load_zmx  # noqa: E402

NS = ref.NS_F
GLASS = default_glass_provider()
FILES = (
    "mirror_fold",
    "MPD124-M01",
    "PS810-A",
    "plate_coordbrk20",
    "plate_scbd20",
    "45-089",
    "AL100200G",
    "AL75150G",
    "LA1131",
    "landscape",
    "cyl45",
    "AX2510-A",
    "22-155",
    "45-940",
    "RC04SMA-P01",
    "BSF2550",
)


def load(name):
    return load_zmx(common.ZMX_DIR / f"{name}.zmx", glass=GLASS).system


def closed_forms() -> list[str]:
    """A tilted plate's lateral shift and a tilted flat's reflection against their textbook forms."""
    lines = []
    system = load("plate_coordbrk20")
    media = GLASS.indices(system, 0.6328)
    pose = ref.pose_from(NS, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0))
    events = ref.part_events(NS, system, media, pose, last=len(system.surfaces) - 2)
    rows = ref.trace_events(NS, events, (0.0, 0.0, -10.0), (0.0, 0.0, 1.0))
    n = max(media)
    thickness = max(s.thickness for s in system.surfaces if s.glass_name)
    theta = math.radians(20.0)
    thetap = math.asin(math.sin(theta) / n)
    shift = thickness * math.sin(theta) * (1.0 - math.cos(theta) / (n * math.cos(thetap)))
    # the exit ray is parallel to +z and displaced in y; the sign follows +tx, which turns local z toward -y
    glass_rows = [r for r in rows if r[1][2] == r[1][2]]
    out_y = glass_rows[-1][0][1] - glass_rows[-1][1][1] / glass_rows[-1][1][2] * glass_rows[-1][0][2]
    lines.append(f"plate shift: reference {out_y:.12f} closed form magnitude {shift:.12f} n={n:.8f}")
    assert abs(abs(out_y) - shift) < 1e-11, (out_y, shift)
    # +tx turns the plate normal toward -y; the ray in glass bends toward that normal, so the exit ray moves toward -y
    assert out_y < 0.0, out_y
    d = ref.reflect(NS, (0.0, 0.0, 1.0), (0.0, math.sin(math.radians(45.0)), -math.cos(math.radians(45.0))))
    assert abs(d[1] - 1.0) < 1e-12 and abs(d[2]) < 1e-12, d
    lines.append(f"45 deg reflect +z -> {tuple(round(v, 15) for v in d)}")

    # planted: a wrong rotation sign in the reference moves the shift to the other side of the axis
    flipped = replace(system, surfaces=tuple(_flip_tx(s) for s in system.surfaces))
    ev_bad = ref.part_events(NS, flipped, media, pose, last=len(system.surfaces) - 2)
    bad = ref.trace_events(NS, ev_bad, (0.0, 0.0, -10.0), (0.0, 0.0, 1.0))
    out_bad = bad[-1][0][1] - bad[-1][1][1] / bad[-1][1][2] * bad[-1][0][2]
    assert out_bad * out_y < 0.0, (out_bad, out_y)
    lines.append(f"planted +tx sign flip: shift {out_bad:.6f} has the opposite sign, closed-form check trips")

    # planted: a wrong index moves the shift
    wrong = [m + 0.05 if m > 1.0 else m for m in media]
    ev_idx = ref.part_events(NS, system, wrong, pose, last=len(system.surfaces) - 2)
    idx = ref.trace_events(NS, ev_idx, (0.0, 0.0, -10.0), (0.0, 0.0, 1.0))
    out_idx = idx[-1][0][1] - idx[-1][1][1] / idx[-1][1][2] * idx[-1][0][2]
    assert abs(abs(out_idx) - shift) > 1e-3, (out_idx, shift)
    lines.append(f"planted index +0.05: shift {out_idx:.6f} vs {shift:.6f}, closed-form check trips")
    return lines


def _flip_tx(s):
    if s.kind != "COORDBRK":
        return s
    return replace(s, parm=tuple((i, -v if i == 3 else v) for i, v in s.parm))


def versus_v11() -> list[str]:
    """Reference frames and traced rays against v1.1 ``surface_frames`` and ``trace`` on the original files."""
    lines = []
    worst_frame = worst_pos = worst_opl = 0.0
    for name in FILES:
        system = load(name)
        if system is None:
            lines.append(f"{name:18s} rejected by the loader, not compared")
            continue
        media = GLASS.indices(system, 0.6328)
        chain = ref.surface_chain(NS, system.surfaces)
        frames = surface_frames(system)
        fe = 0.0
        for k in range(1, len(system.surfaces)):
            m = np.asarray(frames[k].matrix)
            a = ref.to_float_rigid(chain[k])
            fe = max(fe, ref.frame_error(a, (tuple(map(tuple, m[:3, :3])), tuple(m[:3, 3])))[0])
        pose = ref.pose_from(NS, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0))
        events = ref.part_events(NS, system, media, pose)
        pe, oe = 0.0, 0.0
        for x, y, tx, ty in ((0.0, 0.0, 0.0, 0.0), (0.3, -0.2, 0.0, 0.0), (0.1, 0.25, 0.002, -0.001)):
            d = np.array([tx, ty, 1.0])
            d = d / np.linalg.norm(d)
            p = (x, y, -1.0)
            try:
                rows = ref.trace_events(NS, events, p, tuple(d))
            except (ValueError, ZeroDivisionError) as exc:
                lines.append(f"{name}: ref failed ({exc}) at start {p}")
                continue
            res = trace(system, RayBundle(np.array([p], float), np.array([d], float), 0.6328), GLASS)
            real = [k for k in range(1, len(system.surfaces)) if system.surfaces[k].kind != "COORDBRK"]
            for row, k in zip(rows, real, strict=True):
                pe = max(pe, float(np.max(np.abs(np.array(row[0]) - res.pos[k, 0]))))
                oe = max(oe, abs(row[2] - float(res.opl[k, 0])))
        worst_frame, worst_pos, worst_opl = max(worst_frame, fe), max(worst_pos, pe), max(worst_opl, oe)
        lines.append(f"{name:18s} frame {fe:.2e} mm  hit {pe:.2e} mm  opl {oe:.2e} mm  surfaces {len(system.surfaces)}")
    lines.append(f"WORST frame {worst_frame:.2e} hit {worst_pos:.2e} opl {worst_opl:.2e}")
    return lines


def landscape_chief() -> list[str]:
    """AC-16 chief ray height by own aiming at the stop centre, against the constant table."""
    system = load("landscape")
    wl = 0.5875618
    media = GLASS.indices(system, wl)
    pose = ref.pose_from(NS, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0))
    events = ref.part_events(NS, system, media, pose)
    stop_row = next(i for i, e in enumerate(events) if e.surf.is_stop)
    obj = (0.0, 10.0, -80.0)  # SURF 1 is the stop, V1 lies 20 mm after it, the object 100 mm before V1
    d = ref.aim(NS, events, stop_row, obj)
    rows = ref.trace_events(NS, events, obj, d)
    return [
        f"landscape chief image y {rows[-1][0][1]:.9f} mm, at z {rows[-1][0][2]:.6f}, OPL {rows[-1][2]:.9f} mm",
        f"AC-16 table chief_ray_height_mm 9.750; DISZ list {[s.thickness for s in system.surfaces]}",
    ]


if __name__ == "__main__":
    for block in (closed_forms(), versus_v11(), landscape_chief()):
        print("\n".join(block))
