"""Verifier p0-v-bridge, E1a geometry: bridge frames, chief rays and OPLs against the independent reference.

Rerun: ``uv run --with mpmath python scripts/bench_p0/verify/p0-v-bridge_frames.py [--mp] [--short] [--group NAME]
[--stride K]``, groups rigid, oblique, mirror, reverse, pass, emitter, extra, planted. Double-precision reference by
default; ``--mp`` uses 60 digits, so a double-precision difference is the bridge's own error. Scenes cover what plan row
E1a does not: poses out to 5 m and near gimbal lock, parts decentred and tilted against the source, compound-tilt
mirrors
out to 80 degrees incidence, reversed spans, ``Pass`` planes, off-axis emitters and decentred stops. A planted defect in
the bridged system must trip each comparison.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import dataclass, field, replace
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
    BenchSource,
    BridgeRejected,
    Detector,
    Mirror,
    Pass,
    ZmxSpan,
    build_path_system,
    chief_opl_mm,
    chief_ray,
    frame_at,
    rigid,
    whole_file,
)

from optray.contracts.source_imaging_types import LaserSource, PointSource  # noqa: E402
from optray.contracts.zmx_types import Aperture, build_system, make_surface  # noqa: E402
from optray.geometry.frames import surface_frames  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.zmx.load import load_zmx  # noqa: E402

GLASS = default_glass_provider()
WL = 0.6328
_CACHE: dict[str, object] = {}


def load(name):
    if name not in _CACHE:
        _CACHE[name] = load_zmx(common.ZMX_DIR / f"{name}.zmx", glass=GLASS).system
    return _CACHE[name]


def to_rigid(ns, m):
    m = np.asarray(m, dtype=np.float64)
    return (
        tuple(tuple(ns.f(float(m[i, j])) for j in range(3)) for i in range(3)),
        tuple(ns.f(float(m[i, 3])) for i in range(3)),
    )


@dataclass
class Scene:
    name: str
    elements: list  # bridge elements in path order
    source: BenchSource
    plan: list = field(default_factory=list)  # reference: (kind, ...) in path order
    stop: tuple | None = None  # reference chief rule for a point source: ("event", row, (x, y)) or ("axis_at", t0)


def reference_events(ns, scene: Scene):
    """Events in the bench from the scene's plain numbers. Never reads the bridged system."""
    events = []
    labels = []
    for item in scene.plan:
        kind = item[0]
        if kind == "file":
            _, system, pose, first, last, reverse, part = item
            media = GLASS.indices(system, WL)
            new = ref.part_events(
                ns, system, media, to_rigid(ns, pose), first=first, last=last, reverse=reverse, tag=f"{part}:"
            )
            events.extend(new)
            labels.extend((part, int(e.label.split(":")[1])) for e in new)
        elif kind == "mirror":
            _, pos, normal, part = item
            s = ref.flat(is_mirror=True)
            events.append(ref.Event(s, ref.mirror_pose(ns, pos, normal), 1.0, 1.0, "mirror", part))
            labels.append((part, None))
        elif kind == "ideal":
            _, pos, axis, f, part = item
            s = ref.flat("PARAXIAL", parm=((1, f),))
            events.append(ref.Event(s, ref.mirror_pose(ns, pos, axis), 1.0, 1.0, "paraxial", part))
            labels.append((part, None))
        elif kind == "det":
            _, pos, normal, part = item
            events.append(ref.Event(ref.flat(), ref.mirror_pose(ns, pos, normal), 1.0, 1.0, "none", part))
            labels.append((part, None))
        else:
            raise ValueError(kind)
    return events, labels


def reference_verdict(ns, scene: Scene) -> str:
    """What my tracer says about an axis ray on a path the bridge rejected: where it fails or which aperture blocks
    it."""
    try:
        events, _ = reference_events(ns, scene)
    except ValueError as ex:
        return f"no reference: {ex}"
    src = to_rigid(ns, scene.source.frame)
    p, d = src[1], ref.col(src[0], 2)
    for k in range(1, len(events) + 1):
        try:
            rows = ref.trace_events(ns, events[:k], p, d)
        except (ValueError, ZeroDivisionError) as ex:
            return f"my tracer: fails at event {k - 1} ({ev_name(events[k - 1])}): {type(ex).__name__}"
        ev = events[k - 1]
        local = ref.mat_t_vec(ev.frame[0], ref.sub(rows[-1][0], ev.frame[1]))
        for ap in getattr(ev.surf, "apertures", ()):
            r = math.hypot(float(local[0]) - ap.dx, float(local[1]) - ap.dy)
            if not ap.obscuration and ap.kind == "circ" and r > ap.a:
                return f"my tracer: blocked at event {k - 1} ({ev_name(ev)}), r {r:.4f} > aperture {ap.a:.4f}"
    return "my tracer: the axis ray passes every aperture"


def ev_name(ev) -> str:
    return ev.label or ev.action


def compare(ns, scene: Scene, *, tamper=None) -> dict:
    """Largest bench-coordinate difference between bridge and reference over all surfaces of one scene."""
    path = build_path_system(scene.elements, scene.source, BenchOptions(extent_apertures=False), glass=GLASS)
    if isinstance(path, BridgeRejected):
        return {"scene": scene.name, "rejected": path.code, "reason": path.reason, "ref": reference_verdict(ns, scene)}
    if tamper is not None:
        path = tamper(path)
    frames = surface_frames(path.system)
    t = np.asarray(path.T_path)
    events, labels = reference_events(ns, scene)
    src = to_rigid(ns, scene.source.frame)
    # source origin and direction: laser or emitter
    src_o = src[1]
    src_d = ref.col(src[0], 2)
    wl = WL
    if isinstance(path.source, PointSource):
        off = ref.mat_vec(src[0], (ns.f(path.source.xy_mm[0]), ns.f(path.source.xy_mm[1]), ns.f(0)))
        src_o = ref.add(src_o, off)
        if scene.stop[0] == "event":
            _, row, target = scene.stop
            src_d = ref.aim(ns, events, row, src_o, target)
        else:
            foot = ref.add(src[1], ref.scale(ns.f(scene.stop[1]), ref.col(src[0], 2)))
            src_d = ref.unit(ns, ref.sub(foot, src_o))
    rows = ref.trace_events(ns, events, src_o, src_d)
    chief = chief_ray(path, wl)
    s_ref_opl = chief_opl_mm(path, wl)

    frame_err = axis_err = hit_err = dir_err = opl_err = 0.0
    for ev, label, row in zip(events, labels, rows, strict=True):
        part, k = label
        if k is None:
            j = path.surface_index(part)
        else:
            j = path.surface_index(part, k)
        m = t @ np.asarray(frames[j].matrix, dtype=np.float64)
        o_b = tuple(ns.f(float(v)) for v in m[:3, 3])
        if k is None:  # bench planes: the normal is a line and the x axis is free, compare position and the line only
            nrm = ref.col(ev.frame[0], 2)
            frame_err = max(frame_err, abs(float(ref.dot(ref.sub(o_b, ev.frame[1]), nrm))))
            z_b = tuple(ns.f(float(v)) for v in m[:3, 2])
            axis_err = max(axis_err, float(ref.norm(ns, ref.cross(z_b, nrm))))
        else:
            r_b = tuple(tuple(ns.f(float(m[a, b])) for b in range(3)) for a in range(3))
            pos, ang = ref.frame_error((r_b, o_b), ev.frame)
            frame_err = max(frame_err, pos)
            axis_err = max(axis_err, ang)
        p_b = np.append(chief.pos[j, 0], 1.0)
        hit = t @ p_b
        hit_err = max(hit_err, max(abs(float(hit[a]) - float(row[0][a])) for a in range(3)))
        d = t[:3, :3] @ chief.dir[j, 0]
        dir_err = max(dir_err, max(abs(float(d[a]) - float(row[1][a])) for a in range(3)))
    opl_err = abs(s_ref_opl - float(rows[-1][2]))
    return {
        "scene": scene.name,
        "frame_mm": frame_err,
        "axis": axis_err,
        "hit_mm": hit_err,
        "dir": dir_err,
        "opl_mm": opl_err,
        "n": len(rows),
        "placement": path.placement_residual_mm,
        "opl": float(rows[-1][2]),
    }


def laser_source(frame, w0=1.0):
    return BenchSource(LaserSource(WL, (w0, w0), 0.0, (1.0, 1.0)), frame)


POSES = {
    "id": (0.0, 0.0, 0.0, (0.0, 0.0, 0.0)),
    "big": (31.7, -41.3, 171.9, (500.0, -300.0, 250.0)),
    "5m": (-123.4, 56.7, 89.1, (5000.0, -5000.0, 5000.0)),
    "rx90": (90.0, 0.0, 0.0, (10.0, 20.0, 30.0)),
    "ry90": (0.0, 90.0, 0.0, (10.0, 20.0, 30.0)),
    "ry-90": (17.0, -90.0, 33.0, (-300.0, 7.0, 11.0)),
    "near_gimbal": (12.0, 89.9999999, -77.0, (40.0, -500.0, 3.0)),
    "rz180": (0.0, 0.0, 180.0, (1.0, 2.0, 3.0)),
    "rx180": (180.0, 0.0, 0.0, (-1.0, 2.0, -3.0)),
    "tiny": (1e-9, -1e-9, 1e-9, (1e-9, 2e-9, 0.0)),
}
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
    "22-155",
    "45-940",
)
RIGID_WAIST = -20.0


def rigid_scenes() -> list[Scene]:
    """Whole files with the source carried along (the plan's rigid move), every file at every pose."""
    out = []
    for name in FILES:
        system = load(name)
        for pname, (rx, ry, rz, t) in POSES.items():
            pose = rigid(rx, ry, rz, t)
            source = laser_source(pose @ frame_at((0.0, 0.0, RIGID_WAIST)))
            last = len(system.surfaces) - 1
            out.append(
                Scene(
                    f"rigid {name} @ {pname}",
                    [whole_file(system, pose, "L")],
                    source,
                    [("file", system, pose, 1, last, False, "L")],
                )
            )
    return out


def oblique_scenes() -> list[Scene]:
    """The part alone moved against the source: decentred, tilted, both, with the source frame itself off the bench "
    "axes."""
    out = []
    base = rigid(20.0, -35.0, 60.0, (100.0, 200.0, -50.0))
    cases = (
        ("dec", 0.0, 0.0, 0.0, (1.5, -0.7, 0.0)),
        ("tilt", 10.0, 0.0, 0.0, (0.0, 0.0, 0.0)),
        ("tilt+dec", 5.0, -7.0, 13.0, (2.0, 1.0, 3.0)),
        ("big tilt", 40.0, 25.0, -60.0, (0.5, 0.5, 0.0)),
    )
    for name in ("LA1131", "45-089", "AL100200G", "22-155", "PS810-A", "plate_scbd20", "landscape"):
        system = load(name)
        for cname, rx, ry, rz, t in cases:
            pose = base @ rigid(rx, ry, rz, t)
            source = laser_source(base @ frame_at((0.0, 0.0, -50.0)))
            last = len(system.surfaces) - 1
            out.append(
                Scene(
                    f"oblique {name} {cname}",
                    [whole_file(system, pose, "L")],
                    source,
                    [("file", system, pose, 1, last, False, "L")],
                )
            )
    return out


def mirror_scenes() -> list[Scene]:
    """Compound-tilt flat mirrors at 5, 45, 80 degrees incidence, a lens along the folded beam, a tilted detector."""
    out = []
    lens = load("45-089")
    for inc in (5.0, 45.0, 80.0):
        for az in (0.0, 37.0, 90.0, 210.0):
            for base_name, base in (("id", np.eye(4)), ("big", rigid(31.7, -41.3, 171.9, (500.0, -300.0, 250.0)))):
                a, z = math.radians(inc), math.radians(az)
                d0 = np.array([0.0, 0.0, 1.0])
                n1 = np.array([math.sin(a) * math.cos(z), math.sin(a) * math.sin(z), -math.cos(a)])
                d1 = d0 - 2.0 * float(d0 @ n1) * n1
                m1 = np.array([0.0, 0.0, 0.0])
                n2 = np.array([0.3, -0.5, 0.7]) / np.linalg.norm([0.3, -0.5, 0.7])
                if abs(float(d1 @ n2)) < 0.25:
                    n2 = np.array([0.7, 0.5, -0.3]) / np.linalg.norm([0.7, 0.5, -0.3])
                m2 = m1 + 70.0 * d1
                d2 = d1 - 2.0 * float(d1 @ n2) * n2
                lens_pose = frame_at(m2 + 40.0 * d2, d2)
                det = m2 + 300.0 * d2
                to_b = lambda p, base=base: (base @ np.append(p, 1.0))[:3]  # noqa: E731
                rot_b = lambda v, base=base: base[:3, :3] @ v  # noqa: E731
                elements = [
                    Mirror(to_b(m1), rot_b(n1), None, "M1"),
                    Mirror(to_b(m2), rot_b(n2), None, "M2"),
                    ZmxSpan(lens, base @ lens_pose, "L"),
                    Detector(to_b(det), rot_b(d2 + np.array([0.02, -0.01, 0.0]))),
                ]
                plan = [
                    ("mirror", tuple(to_b(m1)), tuple(rot_b(n1)), "M1"),
                    ("mirror", tuple(to_b(m2)), tuple(rot_b(n2)), "M2"),
                    ("file", lens, base @ lens_pose, 1, len(lens.surfaces) - 2, False, "L"),
                    ("det", tuple(to_b(det)), tuple(rot_b(d2 + np.array([0.02, -0.01, 0.0]))), "D"),
                ]
                source = laser_source(base @ frame_at((0.0, 0.0, -50.0)))
                out.append(Scene(f"mirror inc{inc:g} az{az:g} {base_name}", elements, source, plan))
    return out


def reverse_scenes() -> list[Scene]:
    """Parts crossed from behind, alone and in a round trip with a mirror, at a tilted pose."""
    out = []
    for name in ("LA1131", "45-089", "AL100200G", "22-155", "PS810-A"):
        system = load(name)
        last = len(system.surfaces) - 2
        # file axis reversed against the source: the surfaces come in reverse order, light travels local -z
        pose_rev = rigid(180.0, 0.0, 0.0, (0.0, 0.0, 0.0)) @ rigid(2.0, -3.0, 0.0, (0.2, -0.1, 0.0))
        z_last = float(np.asarray(surface_frames(system)[last].matrix)[2, 3])
        src_frame = frame_at((0.0, 0.0, -30.0 - z_last))
        out.append(
            Scene(
                f"reverse {name}",
                [ZmxSpan(system, pose_rev, "L", reverse=True), Detector((0.0, 0.0, 200.0), (0.0, 0.0, 1.0))],
                laser_source(src_frame),
                [
                    ("file", system, pose_rev, 1, last, True, "L"),
                    ("det", (0.0, 0.0, 200.0), (0.0, 0.0, 1.0), "D"),
                ],
            )
        )
        # round trip: forward through the part, off a tilted mirror behind it, back through the same placed surfaces
        base = rigid(25.0, 40.0, -15.0, (100.0, -50.0, 30.0))
        pose = base @ rigid(1.0, 2.0, 0.0, (0.3, 0.2, 0.0))
        back = (base @ np.array([0.0, 0.0, z_last + 60.0, 1.0]))[:3]
        normal = base[:3, :3] @ np.array([0.0, math.sin(math.radians(0.3)), -math.cos(math.radians(0.3))])
        det = (base @ np.array([0.0, 0.0, -300.0, 1.0]))[:3]
        det_n = base[:3, :3] @ np.array([0.0, 0.0, -1.0])
        elements = [
            ZmxSpan(system, pose, "F"),
            Mirror(back, normal, None, "M"),
            ZmxSpan(system, pose, "B", reverse=True),
            Detector(det, det_n),
        ]
        plan = [
            ("file", system, pose, 1, last, False, "F"),
            ("mirror", tuple(back), tuple(normal), "M"),
            ("file", system, pose, 1, last, True, "B"),
            ("det", tuple(det), tuple(det_n), "D"),
        ]
        out.append(Scene(f"round trip {name}", elements, laser_source(base @ frame_at((0.0, 0.0, -80.0))), plan))
    return out


def pass_scenes() -> list[Scene]:
    """``Pass`` planes without an aperture are removed; the reference has no event for them at all."""
    out = []
    lens = load("LA1131")
    base = rigid(10.0, 20.0, 30.0, (5.0, 6.0, 7.0))
    p1 = (base @ np.array([0.0, 0.0, -40.0, 1.0]))[:3]
    p2 = (base @ np.array([0.0, 0.0, 80.0, 1.0]))[:3]
    nrm = base[:3, :3] @ np.array([0.0, 1.0, 1.0])
    det = (base @ np.array([0.0, 0.0, 150.0, 1.0]))[:3]
    det_n = base[:3, :3] @ np.array([0.0, 0.0, 1.0])
    plan = [
        ("file", lens, base, 1, len(lens.surfaces) - 2, False, "L"),
        ("det", tuple(det), tuple(det_n), "D"),
    ]
    src = laser_source(base @ frame_at((0.0, 0.0, -70.0)))
    out.append(
        Scene("pass after lens", [ZmxSpan(lens, base, "L"), Pass(p2, nrm, None, "P"), Detector(det, det_n)], src, plan)
    )
    out.append(
        Scene("pass first", [Pass(p1, nrm, None, "P"), ZmxSpan(lens, base, "L"), Detector(det, det_n)], src, plan)
    )
    out.append(
        Scene(
            "two passes",
            [Pass(p1, nrm, None, "P"), ZmxSpan(lens, base, "L"), Pass(p2, nrm, None, "Q"), Detector(det, det_n)],
            src,
            plan,
        )
    )
    return out


def _stop_file(*, stop_at: int, cap=None, before=None, name="stopfile"):
    """A synthetic doublet-free file: plane stop or a stop on a glass surface, with a chosen aperture and decenter."""
    surfaces = [
        make_surface(0, thickness=50.0),
        make_surface(1, thickness=10.0, is_stop=stop_at == 1, before=before if stop_at == 1 else None),
        make_surface(2, curv=1.0 / 60.0, thickness=4.0, glass_name="N-BK7", is_stop=stop_at == 2),
        make_surface(3, curv=-1.0 / 60.0, thickness=20.0, is_stop=stop_at == 3),
        make_surface(4, thickness=0.0),
    ]
    if cap is not None:
        surfaces[stop_at] = replace(surfaces[stop_at], apertures=(cap,))
    return build_system(surfaces, name=name, wavelengths_um=(WL,))


def emitter_scenes() -> list[Scene]:
    """Off-axis point emitters, stops with decentred apertures, on the axis and behind a fold."""
    out = []
    from optray.contracts.zmx_types import Decenter

    def point(frame, xy, na=0.05):
        return BenchSource(PointSource(WL, xy, 0.0, na), frame)

    base = rigid(15.0, -25.0, 80.0, (40.0, -30.0, 20.0))
    cap_dec = Aperture("circ", 0.0, 3.0, 3.0, 0.4, -0.3, False)
    for stop_at, cap in ((1, cap_dec), (2, cap_dec), (3, cap_dec), (1, None), (2, None)):
        system = _stop_file(stop_at=stop_at, cap=cap)
        target = (cap.dx, cap.dy) if cap is not None else (0.0, 0.0)
        for xy in ((0.0, 0.0), (0.0, 2.0), (3.0, -4.0), (10.0, 10.0)):
            src = point(base @ frame_at((0.0, 0.0, -50.0)), xy)
            plan = [("file", system, base, 1, len(system.surfaces) - 1, False, "L")]
            out.append(
                Scene(
                    f"emitter stop{stop_at} cap={cap is not None} xy={xy}",
                    [whole_file(system, base, "L")],
                    src,
                    plan,
                    ("event", stop_at - 1, target),
                )
            )
    # a decentred stop surface (SCBD on the stop) and a tilted one
    for dec in (Decenter(0.7, -0.4, 0.0, 0.0, 0.0, 0), Decenter(0.2, 0.1, 6.0, -4.0, 0.0, 0)):
        system = _stop_file(stop_at=1, cap=Aperture("circ", 0.0, 3.0, 3.0, 0.0, 0.0, False), before=dec)
        for xy in ((0.0, 0.0), (0.0, 2.0), (5.0, -2.0)):
            src = point(base @ frame_at((0.0, 0.0, -50.0)), xy)
            plan = [("file", system, base, 1, len(system.surfaces) - 1, False, "L")]
            out.append(
                Scene(
                    f"emitter decentred stop tx={dec.tx_deg:g} xy={xy}",
                    [whole_file(system, base, "L")],
                    src,
                    plan,
                    ("event", 0, (0.0, 0.0)),
                )
            )
    return out


def scad_file():
    """Everything the chain can hold in one synthetic file: order-1 SCBD on SURF 1, SCAD, order-1 COORDBRK, a later "
    "SCBD."""
    from optray.contracts.zmx_types import Decenter

    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(
                1,
                curv=1.0 / 80.0,
                thickness=3.0,
                glass_name="N-BK7",
                is_stop=True,
                before=Decenter(0.4, -0.2, 3.0, -2.0, 10.0, 1),
            ),
            make_surface(2, curv=-1.0 / 80.0, thickness=20.0, after=Decenter(0.1, 0.2, -4.0, 1.0, 5.0, 0)),
            make_surface(
                3,
                "COORDBRK",
                parm=((1, 0.3), (2, 0.1), (3, 2.0), (4, -1.0), (5, 30.0), (6, 1.0)),
                thickness=15.0,
            ),
            make_surface(4, curv=1.0 / 100.0, thickness=2.0, glass_name="N-SF10"),
            make_surface(5, thickness=25.0, before=Decenter(-0.1, 0.05, 1.0, 0.0, 0.0, 0)),
            make_surface(6, thickness=0.0),
        ],
        name="chain test",
        wavelengths_um=(WL,),
        gcat=("SCHOTT",),
    )


def extra_scenes() -> list[Scene]:
    """Outside the lane's range: reversed COORDBRK, partial spans, SCAD and order 1, a source close to the first part,
    a source on it, several files with different catalogs in series."""
    out = []
    base = rigid(25.0, 40.0, -15.0, (100.0, -50.0, 30.0))

    # reverse spans through a COORDBRK pair (E1h lists this as not checked)
    for name in ("plate_coordbrk20", "cyl45", "mirror_fold"):
        system = load(name)
        last = len(system.surfaces) - 2
        pose_rev = base @ rigid(180.0, 0.0, 0.0, (0.0, 0.0, 0.0))
        chain = surface_frames(system)
        z_far = float(np.asarray(chain[last].matrix)[2, 3])
        src = laser_source(base @ frame_at((0.0, 0.0, -40.0 - z_far)))
        det = (base @ np.array([0.0, 0.0, 100.0, 1.0]))[:3]
        det_n = base[:3, :3] @ np.array([0.0, 0.0, 1.0])
        out.append(
            Scene(
                f"reverse with COORDBRK {name}",
                [ZmxSpan(system, pose_rev, "L", reverse=True), Detector(det, det_n)],
                src,
                [("file", system, pose_rev, 1, last, True, "L"), ("det", tuple(det), tuple(det_n), "D")],
            )
        )

    # a partial forward span, starting after a COORDBRK or an SCBD
    for name, first, last in (
        ("plate_coordbrk20", 2, 3),
        ("plate_scbd20", 2, 2),
        ("mirror_fold", 3, 3),
        ("PS810-A", 2, 3),
    ):
        system = load(name)
        pose = base
        chain = np.asarray(surface_frames(system)[first].matrix)
        z_axis = pose[:3, :3] @ chain[:3, 2]
        at = (pose @ chain[:, 3])[:3]
        src = laser_source(frame_at(at - 60.0 * z_axis, z_axis))
        direction = pose[:3, :3] @ np.asarray(surface_frames(system)[last].matrix)[:3, 2]
        if system.surfaces[first].is_mirror:
            direction = np.array([0.3, 0.8, 0.2])
            direction = direction / np.linalg.norm(direction)
        det = at + 80.0 * direction
        out.append(
            Scene(
                f"partial span {name} {first}..{last}",
                [ZmxSpan(system, pose, "L", first, last), Detector(det, direction)],
                src,
                [("file", system, pose, first, last, False, "L"), ("det", tuple(det), tuple(direction), "D")],
            )
        )

    # SCAD, order 1 breaks, a later SCBD; identity and big pose, source carried along
    system = scad_file()
    for pname in ("id", "big", "ry90"):
        rx, ry, rz, tr = POSES[pname] if pname != "ry90" else POSES["ry90"]
        pose = rigid(rx, ry, rz, tr)
        src = laser_source(pose @ frame_at((0.0, 0.0, -30.0)))
        last = len(system.surfaces) - 1
        out.append(
            Scene(
                f"SCAD and order 1 @ {pname}",
                [whole_file(system, pose, "L")],
                src,
                [("file", system, pose, 1, last, False, "L")],
            )
        )

    # a source 1 mm from the first part and one on it: s0 and the phase reference part ways (LEAD_MM = 10)
    lens = load("LA1131")
    for dist in (1.0, 0.0, 9.99, 10.0, 10.01):
        pose = base
        src = laser_source(pose @ frame_at((0.0, 0.0, -dist)))
        last = len(lens.surfaces) - 1
        out.append(
            Scene(
                f"source {dist} mm before",
                [whole_file(lens, pose, "L")],
                src,
                [("file", lens, pose, 1, last, False, "L")],
            )
        )

    # several files in series, each with its own GCAT: the bridge has one catalog list per system
    names = ("LA1131", "45-089", "AL100200G", "AX2510-A", "22-155", "45-940", "plate_coordbrk20", "cyl45")
    z = 0.0
    elements, plan = [], []
    for i, name in enumerate(names):
        system = load(name)
        pose = rigid(t=(0.0, 0.0, z))
        part = f"F{i}"
        elements.append(ZmxSpan(system, pose, part))
        plan.append(("file", system, pose, 1, len(system.surfaces) - 2, False, part))
        z += float(np.asarray(surface_frames(system)[len(system.surfaces) - 2].matrix)[2, 3]) + 60.0
    det = (0.0, 0.0, z)
    elements.append(Detector(det, (0.0, 0.0, 1.0)))
    plan.append(("det", det, (0.0, 0.0, 1.0), "D"))
    out.append(Scene("eight files in series", elements, laser_source(frame_at((0.0, 0.0, -30.0)), 0.3), plan))
    return out


def tamper_conic(path):
    surfaces = list(path.system.surfaces)
    j = next(i for i, s in enumerate(surfaces) if s.curv != 0.0)
    surfaces[j] = replace(surfaces[j], curv=surfaces[j].curv * (1.0 + 1e-6))
    return replace(path, system=replace(path.system, surfaces=tuple(surfaces)))


def tamper_glass(path):
    surfaces = list(path.system.surfaces)
    j = next(i for i, s in enumerate(surfaces) if s.glass_name is not None)
    surfaces[j] = replace(surfaces[j], glass_name="F_SILICA")
    return replace(path, system=replace(path.system, surfaces=tuple(surfaces)))


def tamper_after(path):
    surfaces = list(path.system.surfaces)
    surfaces[-2] = replace(surfaces[-2], thickness=surfaces[-2].thickness + 1e-8)
    return replace(path, system=replace(path.system, surfaces=tuple(surfaces)))


def main() -> None:
    use_mp = "--mp" in sys.argv
    ns = ref.ns_mp() if use_mp else ref.NS_F
    groups = {
        "rigid": rigid_scenes(),
        "oblique": oblique_scenes(),
        "mirror": mirror_scenes(),
        "reverse": reverse_scenes(),
        "pass": pass_scenes(),
        "emitter": emitter_scenes(),
        "extra": extra_scenes(),
    }
    print(f"reference: {'mpmath 60 digits' if use_mp else 'double'}")
    only = sys.argv[sys.argv.index("--group") + 1] if "--group" in sys.argv else None
    stride = int(sys.argv[sys.argv.index("--stride") + 1]) if "--stride" in sys.argv else 1
    for gname, scenes in groups.items():
        if only is not None and gname != only:
            continue
        scenes = scenes[::stride]
        worst = {"frame_mm": 0.0, "axis": 0.0, "hit_mm": 0.0, "dir": 0.0, "opl_mm": 0.0}
        where = dict.fromkeys(worst, "")
        rejected = []
        failed = []
        for sc in scenes:
            try:
                r = compare(ns, sc)
            except (ValueError, ZeroDivisionError, KeyError) as exc:
                failed.append((sc.name, f"{type(exc).__name__}: {exc}"))
                continue
            if "rejected" in r:
                rejected.append((sc.name, r["rejected"], r["reason"][:60], r["ref"]))
                continue
            for key in worst:
                if r[key] > worst[key]:
                    worst[key], where[key] = r[key], sc.name
        print(f"== {gname}: {len(scenes)} scenes, {len(rejected)} rejected, {len(failed)} reference failures")
        for key in worst:
            print(f"   {key:9s} {worst[key]:.3e}   at {where[key]}")
        for row in rejected[:12]:
            print("   REJECT", row)
        for row in failed[:12]:
            print("   REF-FAIL", row)

    if only is not None and only != "planted":
        return
    # planted defects: the same comparison must trip although nothing else changes
    probe = next(sc for sc in groups["rigid"] if sc.name == "rigid 45-089 @ big")
    clean = compare(ns, probe)
    print(
        "planted, on",
        probe.name,
        f"clean frame {clean['frame_mm']:.2e} hit {clean['hit_mm']:.2e} opl {clean['opl_mm']:.2e}",
    )
    for name, fn in (
        ("curv x(1+1e-6)", tamper_conic),
        ("glass F_SILICA", tamper_glass),
        ("thickness +1e-8", tamper_after),
    ):
        r = compare(ns, probe, tamper=fn)
        print(f"  {name:18s} frame {r['frame_mm']:.2e} hit {r['hit_mm']:.2e} dir {r['dir']:.2e} opl {r['opl_mm']:.2e}")


def run_scope():
    """``--short``: one thread and no slot, for pieces under the brief's 20 s; it still yields to a perf drain."""
    if "--short" in sys.argv:
        from tests._infra import locks

        locks.wait_while_perf_pending()
        return common._thread_limits(1)
    return common.cpu_slots(1)


if __name__ == "__main__":
    with run_scope():
        main()
