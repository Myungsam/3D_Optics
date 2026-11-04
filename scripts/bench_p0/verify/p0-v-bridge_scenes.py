"""Verifier p0-v-bridge: every arm of every scene against the independent tracer (E1a note, 141 arms).

Rerun: ``uv run python scripts/bench_p0/verify/p0-v-bridge_scenes.py [--short]``. Geometry only, under a minute.

``bench_scenes`` and ``scene_path.arm_elements`` only say what is on the path. The chief, the hits and the OPL come from
``p0-v-bridge_ref.py`` on those plain numbers. A planted 1e-6 mm shift of one element must trip the comparison.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402

spec = importlib.util.spec_from_file_location("v_bridge_ref", HERE / "p0-v-bridge_ref.py")
ref = importlib.util.module_from_spec(spec)
sys.modules["v_bridge_ref"] = ref
spec.loader.exec_module(ref)

from proto.bridge import (  # noqa: E402
    BenchOptions,
    BridgeRejected,
    Detector,
    IdealLens,
    Mirror,
    Pass,
    ZmxSpan,
    build_path_system,
    chief_opl_mm,
    chief_ray,
)
from proto.scene_path import arm_elements, resolved, scene_source  # noqa: E402

from optray.contracts.source_imaging_types import PointSource  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from tests.data.bench_scenes import all_cases  # noqa: E402

NS = ref.NS_F
GLASS = default_glass_provider()


def to_rigid(m):
    m = np.asarray(m, dtype=np.float64)
    return tuple(tuple(float(m[i, j]) for j in range(3)) for i in range(3)), tuple(float(m[i, 3]) for i in range(3))


def events_of(elements, wl, *, plant=None):
    events = []
    stop_row = None
    for e in elements:
        if isinstance(e, ZmxSpan):
            system = e.system
            media = GLASS.indices(system, wl)
            last = len(system.surfaces) - 2 if e.last is None else e.last
            pose = to_rigid(e.pose)
            new = ref.part_events(NS, system, media, pose, first=e.first, last=last, reverse=e.reverse)
            for ev in new:
                if stop_row is None and ev.surf.is_stop:
                    stop_row = len(events) + new.index(ev)
            events.extend(new)
        elif isinstance(e, Mirror):
            pos = tuple(float(v) for v in e.position)
            if plant is not None:
                nrm = ref.unit(NS, tuple(float(v) for v in e.normal))
                pos = ref.add(pos, ref.scale(plant, nrm))
            events.append(
                ref.Event(ref.flat(is_mirror=True), ref.mirror_pose(NS, pos, tuple(e.normal)), 1.0, 1.0, "mirror")
            )
        elif isinstance(e, IdealLens):
            s = ref.flat("PARAXIAL", parm=((1, e.f_mm),))
            events.append(ref.Event(s, ref.mirror_pose(NS, tuple(e.position), tuple(e.axis)), 1.0, 1.0, "paraxial"))
        elif isinstance(e, Detector):
            events.append(
                ref.Event(ref.flat(), ref.mirror_pose(NS, tuple(e.position), tuple(e.normal)), 1.0, 1.0, "none")
            )
        elif not isinstance(e, Pass):
            raise TypeError(e)
    return events, stop_row


def main() -> None:
    arms = rejected = refused = 0
    worst_hit = worst_dir = worst_opl = 0.0
    where = {}
    rejects = []
    for label, raw in all_cases():
        scene = resolved(raw)
        oblique = label.startswith("E1g-pair")
        for arm in scene.arms:
            arms += 1
            elements = arm_elements(scene, arm)
            source = scene_source(scene)
            path = build_path_system(elements, source, BenchOptions(allow_oblique_paraxial=oblique), glass=GLASS)
            if isinstance(path, BridgeRejected):
                rejected += 1
                rejects.append((label, path.code, path.reason[:70]))
                continue
            wl = path.source.wl_um
            events, stop_row = events_of(elements, wl)
            m = np.asarray(source.frame)
            p0 = tuple(float(v) for v in m[:3, 3])
            d0 = tuple(float(v) for v in m[:3, 2])
            if isinstance(path.source, PointSource) and stop_row is not None:
                axis = ref.trace_events(NS, events[: stop_row + 1], p0, d0)[-1][0]
                local = ref.mat_t_vec(events[stop_row].frame[0], ref.sub(axis, events[stop_row].frame[1]))
                ap = next((a for a in events[stop_row].surf.apertures if not a.obscuration and a.a > 0.0), None)
                target = (ap.dx, ap.dy) if ap is not None else (0.0, 0.0)
                if math.hypot(local[0] - target[0], local[1] - target[1]) > 1e-9:
                    d0 = ref.aim(NS, events, stop_row, p0, target, seed=d0)
            try:
                rows = ref.trace_events(NS, events, p0, d0)
            except (ValueError, ZeroDivisionError) as ex:
                refused += 1
                rejects.append((label, "reference", str(ex)[:70]))
                continue
            chief = chief_ray(path)
            t = np.asarray(path.T_path)
            kept = [
                j
                for j in range(1, len(path.system.surfaces))
                if path.origin[j].role not in ("anchor", "pass") and path.system.surfaces[j].kind != "COORDBRK"
            ]
            for row, j in zip(rows, kept, strict=True):
                hit = (t @ np.append(chief.pos[j, 0], 1.0))[:3]
                gap = float(np.max(np.abs(hit - np.asarray(row[0]))))
                if gap > worst_hit:
                    worst_hit, where["hit"] = gap, label
                dd = t[:3, :3] @ chief.dir[j, 0]
                angle = float(np.max(np.abs(dd - np.asarray(row[1]))))
                if angle > worst_dir:
                    worst_dir, where["dir"] = angle, label
            opl = abs(chief_opl_mm(path) - float(rows[-1][2]))
            if opl > worst_opl:
                worst_opl, where["opl"] = opl, label
    print(f"arms {arms}, bridge rejected {rejected}, reference failed {refused}")
    print(f"worst hit {worst_hit:.2e} mm, direction {worst_dir:.2e}, OPL {worst_opl:.2e} mm; where {where}")
    for row in rejects[:12]:
        print("  ", row)

    # planted: one mirror moved 1e-6 mm along its normal, in the reference only
    for label, raw in all_cases():
        scene = resolved(raw)
        elements = arm_elements(scene, scene.arms[0])
        if not any(isinstance(e, Mirror) for e in elements):
            continue
        source = scene_source(scene)
        path = build_path_system(elements, source, BenchOptions(), glass=GLASS)
        if isinstance(path, BridgeRejected):
            continue
        events, _ = events_of(elements, path.source.wl_um, plant=1e-6)
        m = np.asarray(source.frame)
        rows = ref.trace_events(NS, events, tuple(m[:3, 3]), tuple(m[:3, 2]))
        print(
            f"planted 1e-6 mm mirror shift along its normal on {label}: OPL gap "
            f"{abs(chief_opl_mm(path) - float(rows[-1][2])):.2e} mm"
        )
        break


def led_margins() -> None:
    """Do the plan's LED scenes stay clear of rule 6's blind spot? The emitter's corners, central rays along the
    emission
    axis, walked through the arm by my tracer: how far from each part's edge, in pilot w, where rule 6 added no
    aperture."""
    worst = {}
    for label, raw in all_cases():
        scene = resolved(raw)
        if scene.source.kind != "led":
            continue
        half_x, half_y = (0.5 * v for v in (scene.source.emitter_mm or (0.0, 0.0)))
        for arm in scene.arms:
            elements = arm_elements(scene, arm)
            source = scene_source(scene)
            path = build_path_system(elements, source, BenchOptions(), glass=GLASS)
            if isinstance(path, BridgeRejected):
                continue
            wl = path.source.wl_um
            events = []
            for e in elements:
                if isinstance(e, ZmxSpan):
                    system = e.system
                    media = GLASS.indices(system, wl)
                    last = len(system.surfaces) - 2 if e.last is None else e.last
                    new = ref.part_events(
                        NS, system, media, to_rigid(e.pose), first=e.first, last=last, reverse=e.reverse
                    )
                    for ev in new:
                        events.append((ev, e.part, ev.surf.index))
                elif isinstance(e, Mirror):
                    s = ref.flat(is_mirror=True)
                    events.append(
                        (
                            ref.Event(s, ref.mirror_pose(NS, tuple(e.position), tuple(e.normal)), 1.0, 1.0, "mirror"),
                            e.part,
                            None,
                        )
                    )
                elif isinstance(e, IdealLens):
                    s = ref.flat("PARAXIAL", parm=((1, e.f_mm),))
                    events.append(
                        (
                            ref.Event(s, ref.mirror_pose(NS, tuple(e.position), tuple(e.axis)), 1.0, 1.0, "paraxial"),
                            e.part,
                            None,
                        )
                    )
                elif isinstance(e, Pass):
                    events.append(
                        (
                            ref.Event(
                                ref.flat(), ref.mirror_pose(NS, tuple(e.position), tuple(e.normal)), 1.0, 1.0, "none"
                            ),
                            e.part,
                            None,
                        )
                    )
                elif isinstance(e, Detector):
                    events.append(
                        (
                            ref.Event(
                                ref.flat(), ref.mirror_pose(NS, tuple(e.position), tuple(e.normal)), 1.0, 1.0, "none"
                            ),
                            e.part,
                            None,
                        )
                    )
            m = np.asarray(source.frame)
            rows_by_key = {(r.part, r.file_index): r for r in path.extents}
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    p0 = tuple(m[:3, 3] + sx * half_x * m[:3, 0] + sy * half_y * m[:3, 1])
                    try:
                        rows = ref.trace_events(NS, [ev for ev, _, _ in events], p0, tuple(m[:3, 2]))
                    except (ValueError, ZeroDivisionError):
                        continue
                    for (ev, part, k), row in zip(events, rows, strict=True):
                        ledger = rows_by_key.get((part, k))
                        if ledger is None or ledger.added:
                            continue
                        local = ref.mat_t_vec(ev.frame[0], ref.sub(row[0], ev.frame[1]))
                        cos_t = math.cos(math.radians(ledger.theta_deg))
                        margin = (ledger.r_mm - math.hypot(local[0], local[1])) * cos_t / ledger.w_mm
                        if scene.name not in worst or margin < worst[scene.name][0]:
                            worst[scene.name] = (
                                margin,
                                part,
                                label,
                                ledger.r_mm,
                                ledger.w_mm,
                                float(np.hypot(local[0], local[1])),
                            )
    print("-- LED scenes: smallest (R - |emitter corner's central ray|) cos(theta) / w over parts without an aperture")
    for name, (margin, part, label, r_mm, w_mm, hit) in sorted(worst.items()):
        print(
            f"   {name:10s} margin {margin:7.2f} w at part {part} ({label}): R {r_mm:.3f}, w {w_mm:.4f}, corner ray "
            f"at {hit:.3f} mm"
        )


def run_scope():
    """``--short``: one thread and no slot, for pieces under the brief's 20 s; it still yields to a perf drain."""
    if "--short" in sys.argv:
        from tests._infra import locks

        locks.wait_while_perf_pending()
        return common._thread_limits(1)
    return common.cpu_slots(1)


if __name__ == "__main__":
    with run_scope():
        if "--led" in sys.argv:
            led_margins()
        else:
            main()
