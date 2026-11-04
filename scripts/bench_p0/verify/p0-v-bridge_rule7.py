"""Verifier p0-v-bridge, rule 7 and E1h: stop choice, aiming, the anchor shortcut, the fan. Written to break the fixes.

Rerun: ``uv run python scripts/bench_p0/verify/p0-v-bridge_rule7.py [--short] [--part NAME]``; parts row, nostop,
anchor,
misalign, offaxis, collimator, curved, fan. Geometry only except ``nostop``, under a minute.

Reference: ``p0-v-bridge_ref.py``. Its aiming seeds from the straight ray the source axis gives, and traces the real
mirror sequence in the bench, so it does not share the straight-line seed of ``trace/aiming.py``. A planted aim
target and
a planted mirror tilt must each trip the comparison.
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

import proto.bridge as br  # noqa: E402
from proto.bridge import (  # noqa: E402
    BenchOptions,
    BenchSource,
    BridgeRejected,
    Detector,
    IdealLens,
    Mirror,
    Pass,
    ZmxSpan,
    build_path_system,
    chief_opl_mm,
    chief_ray,
    frame_at,
    rigid,
    run_arm,
    whole_file,
)

from optray.contracts.source_imaging_types import (  # noqa: E402
    LaserSource,
    LedSource,
    PlaneWaveSource,
    PointSource,
    Spectrum,
)
from optray.contracts.wave_types import GridSpec  # noqa: E402
from optray.contracts.zmx_types import Decenter, build_system, make_surface  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.gui.adapters.side_view_real import build_side_view  # noqa: E402
from optray.zmx.load import load_zmx  # noqa: E402

NS = ref.NS_F
GLASS = default_glass_provider()
WL = 0.5875618


def load(name):
    return load_zmx(common.ZMX_DIR / f"{name}.zmx", glass=GLASS).system


def to_rigid(m):
    m = np.asarray(m, dtype=np.float64)
    return tuple(tuple(float(m[i, j]) for j in range(3)) for i in range(3)), tuple(float(m[i, 3]) for i in range(3))


def point(frame, xy=(0.0, 0.0), na=0.05, theta=None, wl=WL):
    return BenchSource(PointSource(wl, xy, 0.0, na), frame, theta)


def events_of(plan, wl=WL):
    out = []
    for item in plan:
        if item[0] == "file":
            _, system, pose, first, last = item
            media = GLASS.indices(system, wl)
            out.extend(ref.part_events(NS, system, media, to_rigid(pose), first=first, last=last))
        elif item[0] == "mirror":
            s = ref.flat(is_mirror=True)
            out.append(ref.Event(s, ref.mirror_pose(NS, item[1], item[2]), 1.0, 1.0, "mirror", "M"))
        elif item[0] == "ideal":
            s = ref.flat("PARAXIAL", parm=((1, item[3]),))
            out.append(ref.Event(s, ref.mirror_pose(NS, item[1], item[2]), 1.0, 1.0, "paraxial", "I"))
        elif item[0] == "det":
            out.append(ref.Event(ref.flat(), ref.mirror_pose(NS, item[1], item[2]), 1.0, 1.0, "none", "D"))
    return out


def emitter_point(source):
    m = np.asarray(source.frame)
    x, y = source.source.xy_mm
    return tuple(m[:3, 3] + x * m[:3, 0] + y * m[:3, 1])


def bridge_hits(path):
    chief = chief_ray(path)
    t = np.asarray(path.T_path)
    return [(t @ np.append(chief.pos[j, 0], 1.0))[:3] for j in range(1, len(path.system.surfaces))], chief


def gap_to_reference(path, events, rows, skip_roles=("anchor", "pass")):
    """Largest bench distance between bridge chief hits and reference hits, surface by surface in path order."""
    hits, chief = bridge_hits(path)
    kept = [
        h
        for j, h in enumerate(hits, start=1)
        if path.origin[j].role not in skip_roles and path.system.surfaces[j].kind != "COORDBRK"
    ]
    return max(float(np.max(np.abs(np.asarray(r[0]) - h))) for r, h in zip(rows, kept, strict=True))


def row_scene() -> None:
    """The plan row on its own numbers: landscape.zmx, emitter (0, 10), object 100 mm before V1, 0.5875618 um."""
    system = load("landscape")
    print("-- row: landscape, 5 emitter heights and 3 poses; [ac16].tol_chief_vs_oracle_mm = 1e-6")
    worst = 0.0
    for name, pose in (
        ("id", np.eye(4)),
        ("big", rigid(31.7, -41.3, 171.9, (500.0, -300.0, 250.0))),
        ("gimbal", rigid(0.0, 90.0, 0.0, (10.0, 20.0, 30.0))),
    ):
        for h in (0.0, 0.001, 5.0, 10.0, 40.0):
            source = point(pose @ frame_at((0.0, 0.0, -80.0)), (0.0, h), 0.02)
            path = build_path_system(
                [whole_file(system, pose, "L")], source, BenchOptions(extent_apertures=False), glass=GLASS
            )
            if isinstance(path, BridgeRejected):
                print(f"   {name} h={h}: rejected {path.code}")
                continue
            events = events_of([("file", system, pose, 1, len(system.surfaces) - 1)])
            d = ref.aim(NS, events, 0, emitter_point(source))
            rows = ref.trace_events(NS, events, emitter_point(source), d)
            gap = gap_to_reference(path, events, rows)
            opl = abs(chief_opl_mm(path) - rows[-1][2])
            worst = max(worst, gap)
            if h == 10.0:
                y = (np.asarray(rows[-1][0]) - np.asarray(pose[:3, 3])) @ pose[:3, 1]
                print(f"   {name} h=10: image y {y:.9f}, chief gap {gap:.2e} mm, OPL gap {opl:.2e} mm")
    print(f"   worst chief gap over heights and poses {worst:.2e} mm")
    # planted: aiming at the stop 1e-5 mm off centre must trip 1e-6, proving the comparison can fail
    events = events_of([("file", system, np.eye(4), 1, len(system.surfaces) - 1)])
    source = point(frame_at((0.0, 0.0, -80.0)), (0.0, 10.0), 0.02)
    path = build_path_system(
        [whole_file(system, np.eye(4), "L")], source, BenchOptions(extent_apertures=False), glass=GLASS
    )
    d = ref.aim(NS, events, 0, emitter_point(source), (0.0, 1e-5))
    rows = ref.trace_events(NS, events, emitter_point(source), d)
    print(f"   planted stop target +1e-5 mm: gap {gap_to_reference(path, events, rows):.2e} mm (must exceed 1e-6)")
    # the AC-16 table from my own numbers: paraxial magnification by a marginal-free two-ray limit
    d0 = ref.aim(NS, events, 0, (0.0, 1e-4, -80.0))
    r0 = ref.trace_events(NS, events, (0.0, 1e-4, -80.0), d0)
    m = r0[-1][0][1] / 1e-4
    y_c = ref.trace_events(NS, events, emitter_point(source), ref.aim(NS, events, 0, emitter_point(source)))[-1][0][1]
    dist = 100.0 * (y_c - 10.0 * m) / (10.0 * m)
    print(
        f"   my AC-16: m {m:.6f} (table -0.99306), chief y {y_c:.6f} (table magnitude 9.750), distortion {dist:.4f} % "
        "(table -1.819)"
    )


def no_stop_file(*, dx=1.2, dy=-0.6, sd=None):
    extra = {} if sd is None else {"semi_diameter": sd, "semi_diameter_auto": False}
    return build_system(
        [
            make_surface(0, thickness=100.0),
            make_surface(
                1,
                curv=1.0 / 60.0,
                thickness=4.0,
                glass_name="N-BK7",
                before=Decenter(dx, dy, 0.0, 0.0, 0.0, 0),
                **extra,
            ),
            make_surface(2, curv=-1.0 / 60.0, thickness=50.0, **extra),
            make_surface(3, thickness=0.0),
        ],
        name="no stop, SURF 1 decentred",
        wavelengths_um=(WL,),
    )


def no_stop() -> None:
    """A no-STOP file first (the fix), then with things in front of it that do no optics at all."""
    system = no_stop_file()
    pose = rigid(15.0, -25.0, 80.0, (40.0, -30.0, 20.0))
    print(
        "-- no-STOP file, SURF 1 decentred (1.2, -0.6): chief hit on SURF 1 vs its vertex; a direct Session aims at "
        "the vertex"
    )
    src_frame = pose @ frame_at((0.0, 0.0, -100.0))
    events = events_of([("file", system, pose, 1, len(system.surfaces) - 1)])
    v1 = np.asarray(events[0].frame[1])
    for xy in ((0.0, 0.0), (0.0, 2.0), (5.0, -3.0)):
        source = point(src_frame, xy)
        d = ref.aim(NS, events, 0, emitter_point(source))
        rows = ref.trace_events(NS, events, emitter_point(source), d)
        path = build_path_system(
            [whole_file(system, pose, "L")], source, BenchOptions(extent_apertures=False), glass=GLASS
        )
        gap = gap_to_reference(path, events, rows)
        hit = bridge_hits(path)[0][path.surface_index("L", 1) - 1]
        print(
            f"   first element xy={xy}: chief vs my aim {gap:.2e} mm; hit vs SURF 1 vertex "
            f"{np.max(np.abs(hit - v1)):.2e} mm"
        )
    # the same lens with a Pass in front. A removed Pass has no optical effect, so physics cannot depend on it
    pass_at = (pose @ np.array([0.0, 0.0, -30.0, 1.0]))[:3]
    normal = pose[:3, :3] @ np.array([0.0, 1.0, 1.0])
    rows_direct = {}
    for xy in ((0.0, 0.0), (0.0, 2.0), (5.0, -3.0)):
        source = point(src_frame, xy)
        d = ref.aim(NS, events, 0, emitter_point(source))
        rows_direct[xy] = ref.trace_events(NS, events, emitter_point(source), d)
        path = build_path_system(
            [Pass(pass_at, normal, None, "P"), whole_file(system, pose, "L")],
            source,
            BenchOptions(extent_apertures=False),
            glass=GLASS,
        )
        if isinstance(path, BridgeRejected):
            print(f"   behind a removed Pass xy={xy}: rejected {path.code} {path.reason}")
            continue
        gap = gap_to_reference(path, events, rows_direct[xy])
        hit = bridge_hits(path)[0][path.surface_index("L", 1) - 1]
        print(
            f"   behind a removed Pass xy={xy}: stop role {path.origin[path.system.stop_index].role}; chief moved "
            f"{gap:.3f} mm"
            f" against the file alone; SURF 1 hit {hit - v1}"
        )
    # the emitter must not care either way for its cone power: measure the cone pointing change
    source = point(src_frame, (0.0, 0.0))
    d_direct = ref.aim(NS, events, 0, emitter_point(source))
    axis = np.asarray(src_frame[:3, 2])
    print(
        "   on-axis emitter: file alone chief angle to the source axis "
        f"{math.degrees(math.acos(float(np.dot(d_direct, axis)))):.4f} deg"
    )
    # the wave behind a removed Pass: same lens, same LED, same emitter point; the chief alone differs
    wave_wl = WL
    theta = 0.01
    led = LedSource((0.0, 0.0), Spectrum(wave_wl, 0.0), "gaussian", theta, 100.0)
    extent = no_stop_file(sd=6.0)
    for na_label, na in (("cone 3 theta", math.sin(3.0 * theta)), ("cone 0.015", 0.015), ("cone 0.012", 0.012)):
        results = []
        for label, elements in (
            ("alone", [whole_file(extent, pose, "L")]),
            ("behind Pass", [Pass(pass_at, normal, None, "P"), whole_file(extent, pose, "L")]),
        ):
            source = BenchSource(PointSource(wave_wl, (0.0, 0.0), 1.0, na), src_frame, theta)
            path = build_path_system(elements, source, BenchOptions(extent_apertures=False), glass=GLASS)
            grid = GridSpec(n=256, preview_n=256, n_max=256, auto_promote=False)
            plane = br.pipeline(path, grid).input_plane()
            arm = run_arm(path, grid, input_field=br.emitter_input(path, plane, led, wave_wl, (0.0, 0.0), na=na))
            if isinstance(arm, BridgeRejected):
                results.append((label, arm.code, None))
                continue
            f = arm.field
            u = np.abs(np.asarray(f.u, np.complex128)) ** 2
            m = np.asarray(f.frame.matrix)
            ny, nx = u.shape
            xs = (np.arange(nx) - nx // 2) * f.dx
            ys = (np.arange(ny) - ny // 2) * f.dy
            cx = float((u.sum(0) * xs).sum() / u.sum())
            cy = float((u.sum(1) * ys).sum() / u.sum())
            centre = m[:3, 3] + cx * m[:3, 0] + cy * m[:3, 1]
            results.append((label, float(u.sum()) * f.dx * f.dy, centre))
        if results[0][2] is None or results[1][2] is None:
            print(f"   LED {na_label}: {results}")
        else:
            print(
                f"   LED {na_label}: detector power alone {results[0][1]:.6f}, behind Pass {results[1][1]:.6f} (ratio "
                "- 1 "
                f"{results[1][1] / results[0][1] - 1.0:+.2e}); centroid moved "
                f"{np.max(np.abs(results[0][2] - results[1][2])):.3e} mm"
            )
    # COORDBRK SURF 1 no-STOP files, unchanged by the fix but still in the fix's branch
    for name in ("plate_coordbrk20", "cyl45"):
        s = load(name)
        media = GLASS.indices(s, WL)
        for xy in ((0.0, 0.0), (3.0, 1.0)):
            f = pose @ frame_at((0.0, 0.0, -40.0))
            source = point(f, xy)
            path = build_path_system(
                [whole_file(s, pose, "L")], source, BenchOptions(extent_apertures=False), glass=GLASS
            )
            ev = ref.part_events(NS, s, media, to_rigid(pose))
            stop_event = ref.Event(
                ref.flat(), ref.compose(to_rigid(pose), ref.surface_chain(NS, s.surfaces)[1]), 1.0, 1.0, "none"
            )
            dd = ref.aim(NS, [stop_event], 0, emitter_point(source))
            rows = ref.trace_events(NS, ev, emitter_point(source), dd)
            if isinstance(path, BridgeRejected):
                print(f"   {name} xy={xy}: rejected {path.code}")
                continue
            print(
                f"   {name} xy={xy}: stop role {path.origin[path.system.stop_index].role}, chief vs my aim "
                f"{gap_to_reference(path, ev, rows):.2e} mm"
            )


def fold_scene(delta_rad=0.0, l1=100.0, l2=60.0, axis_turn=(0.0, 1.0, 0.0), base=None, stop_system=None):
    """Emitter, flat mirror, then a lens whose STOP lies on the folded axis. ``delta_rad`` tilts the mirror out of "
    "true."""
    base = np.eye(4) if base is None else base
    system = load("landscape") if stop_system is None else stop_system
    r = base[:3, :3]
    d0 = np.array([0.0, 0.0, 1.0])
    d1 = np.asarray(axis_turn, float) / np.linalg.norm(axis_turn)
    nominal = (d0 - d1) / np.linalg.norm(d0 - d1)
    side = np.cross(nominal, np.array([1.0, 0.0, 0.0]))
    if np.linalg.norm(side) < 1e-6:
        side = np.cross(nominal, np.array([0.0, 1.0, 0.0]))
    side = side / np.linalg.norm(side)
    normal = nominal * math.cos(delta_rad) + side * math.sin(delta_rad)
    m = (base @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]
    src = base @ frame_at((0.0, 0.0, -l1))
    lens_pose = frame_at(m + r @ (l2 * d1), r @ d1)
    return system, src, m, r @ normal, lens_pose


def stop_row_of(events):
    return next(i for i, e in enumerate(events) if getattr(e.surf, "is_stop", False))


def fold_compare(delta, xy, l1=100.0, l2=60.0, axis_turn=(0.0, 1.0, 0.0), base=None, label=""):
    system, src, m, normal, lens_pose = fold_scene(delta, l1, l2, axis_turn, base)
    source = point(src, xy, 0.02)
    last = len(system.surfaces) - 2
    plan = [("mirror", tuple(m), tuple(normal)), ("file", system, lens_pose, 1, last)]
    events = events_of(plan)
    det_at = (lens_pose @ np.array([0.0, 0.0, 180.0, 1.0]))[:3]
    det_n = lens_pose[:3, 2]
    full = [*events, *events_of([("det", tuple(det_at), tuple(det_n))])]
    stop = stop_row_of(events)
    p0 = emitter_point(source)
    target = np.asarray(lens_pose @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]
    d_mirror = ref.reflect(NS, tuple(target - m), tuple(normal))
    seed = ref.unit(NS, tuple(np.asarray(m) + (np.asarray(m) - np.asarray(d_mirror)) * 0.0 - np.asarray(p0)))
    d = ref.aim(NS, full, stop, p0, seed=seed)
    rows = ref.trace_events(NS, full, p0, d)
    t_mirror = float(np.dot(np.asarray(rows[0][0]) - np.asarray(p0), d))
    elements = [Mirror(m, normal, None, "M"), ZmxSpan(system, lens_pose, "L"), Detector(det_at, det_n)]
    path = build_path_system(elements, source, BenchOptions(extent_apertures=False), glass=GLASS)
    if isinstance(path, BridgeRejected):
        return {
            "label": label,
            "delta": delta,
            "xy": xy,
            "code": path.code,
            "reason": path.reason[:90],
            "ref_ok": t_mirror > 0.0,
        }
    gap = gap_to_reference(path, full, rows)
    hit_stop = bridge_hits(path)[0][path.surface_index("L", 1) - 1]
    miss = float(np.max(np.abs(hit_stop - target)))
    return {
        "label": label,
        "delta": delta,
        "xy": xy,
        "role": path.origin[path.system.stop_index].role,
        "gap": gap,
        "miss_stop": miss,
        "opl": abs(chief_opl_mm(path) - float(rows[-1][2])),
        "ref_ok": t_mirror > 0.0,
    }


def show(r):
    if "code" in r:
        print(
            f"   {r['label']} delta={r['delta']:.1e} xy={r['xy']}: REJECTED {r['code']}: {r['reason']} (reference has "
            f"the chief: {r['ref_ok']})"
        )
    else:
        print(
            f"   {r['label']} delta={r['delta']:.1e} xy={r['xy']}: stop={r['role']:6s} chief gap {r['gap']:.2e} mm, "
            f"stop-centre miss {r['miss_stop']:.2e} mm, OPL gap {r['opl']:.2e} mm"
        )


def anchor() -> None:
    print("-- rule 7 addition: on-axis emitter, stop behind a fold. Same chief as aiming would give?")
    base = rigid(31.7, -41.3, 171.9, (500.0, -300.0, 250.0))
    for label, kw in (
        ("45 deg", {}),
        ("45 deg big pose", {"base": base}),
        ("equal arms", {"l1": 60.0, "l2": 60.0}),
        ("oblique fold", {"axis_turn": (0.3, 0.9, -0.2)}),
        ("near retro", {"axis_turn": (0.05, 0.02, -1.0), "l1": 100.0, "l2": 300.0}),
    ):
        show(fold_compare(0.0, (0.0, 0.0), label=label, **kw))
    # the field: shortcut on against plain aiming on the same scene, where plain aiming answers at all
    system, src, m, normal, lens_pose = fold_scene(0.0)
    source = point(src, (0.0, 0.0), 0.02)
    det_at = (lens_pose @ np.array([0.0, 0.0, 180.0, 1.0]))[:3]
    elements = [Mirror(m, normal, None, "M"), ZmxSpan(system, lens_pose, "L"), Detector(det_at, lens_pose[:3, 2])]
    grid = GridSpec(n=128, preview_n=128)
    with_short = build_path_system(elements, source, BenchOptions(extent_apertures=False), glass=GLASS)
    saved = br._axis_ray_reaches_a_far_stop
    br._axis_ray_reaches_a_far_stop = lambda *a, **k: False
    plain = build_path_system(elements, source, BenchOptions(extent_apertures=False), glass=GLASS)
    br._axis_ray_reaches_a_far_stop = saved
    fa, fb = run_arm(with_short, grid), run_arm(plain, grid)
    worst_u = 0.0
    for s in (-50.0, 0.0, 30.0, 60.0, 80.0, 85.0, 150.0):
        qa, qb = fa.cache.at(s), fb.cache.at(s)
        ua, ub = np.asarray(qa.u, np.complex128), np.asarray(qb.u, np.complex128)
        if ua.shape == ub.shape and math.isclose(qa.dx, qb.dx, rel_tol=1e-9):
            worst_u = max(worst_u, float(np.linalg.norm(ua - ub) / np.linalg.norm(ua)))
        else:
            worst_u = math.inf
    pa = float(np.sum(np.abs(np.asarray(fa.field.u, np.complex128)) ** 2)) * fa.field.dx * fa.field.dy
    pb = float(np.sum(np.abs(np.asarray(fb.field.u, np.complex128)) ** 2)) * fb.field.dx * fb.field.dy
    print(
        f"   field, shortcut against plain aiming, stop roles {with_short.origin[with_short.system.stop_index].role}/"
        f"{plain.origin[plain.system.stop_index].role}: u rel L2 up to s = 150: {worst_u:.2e}; OPL gap "
        f"{abs(fa.opl_mm - fb.opl_mm):.2e} mm; end plane power gap {abs(pa / pb - 1.0):.2e}, pitch there "
        f"{fa.field.dx:.5f}/{fb.field.dx:.5f} "
        f"(the end plane sits beyond the Fresnel validity, warnings {[c for c, _ in fa.warnings]})"
    )
    # what aiming would do if the shortcut were off, on the same system
    print("   the same scenes with the shortcut monkeypatched off (plain aim_chief_ray):")
    original = br._axis_ray_reaches_a_far_stop
    br._axis_ray_reaches_a_far_stop = lambda *a, **k: False
    try:
        for label, kw in (
            ("45 deg", {}),
            ("45 deg big pose", {"base": base}),
            ("equal arms", {"l1": 60.0, "l2": 60.0}),
            ("oblique fold", {"axis_turn": (0.3, 0.9, -0.2)}),
            ("near retro", {"axis_turn": (0.05, 0.02, -1.0), "l1": 100.0, "l2": 300.0}),
        ):
            show(fold_compare(0.0, (0.0, 0.0), label=label, **kw))
    finally:
        br._axis_ray_reaches_a_far_stop = original


def misalign() -> None:
    print("-- the shortcut needs perfect alignment: tilt the mirror by delta, on-axis emitter")
    for label, kw in (
        ("45 deg", {}),
        ("equal arms", {"l1": 60.0, "l2": 60.0}),
        ("near retro", {"axis_turn": (0.05, 0.02, -1.0), "l2": 300.0}),
    ):
        for delta in (1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2):
            show(fold_compare(delta, (0.0, 0.0), label=label, **kw))


def offaxis() -> None:
    print("-- off-axis emitter, stop behind a fold (E1a lists this as not checked; E1h: 96/495 rounded scans fail)")
    for label, kw in (
        ("45 deg", {}),
        ("equal arms", {"l1": 60.0, "l2": 60.0}),
        ("oblique fold", {"axis_turn": (0.3, 0.9, -0.2)}),
        ("near retro", {"axis_turn": (0.05, 0.02, -1.0), "l2": 300.0}),
    ):
        for xy in ((0.0, 1e-3), (0.0, 1.0), (1.0, 0.0), (3.0, -2.0), (10.0, 10.0)):
            show(fold_compare(0.0, xy, label=label, **kw))


def collimator() -> None:
    print("-- ideal collimator first, fold, lens with STOP (S-L-B style), on-axis emitter; mirror tilted by delta")
    system = load("landscape")
    for delta in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4):
        for allow in (False, True):
            m = np.array([0.0, 0.0, 150.0])
            nominal = np.array([0.0, -1.0, 1.0]) / math.sqrt(2.0)
            side = np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0)
            normal = nominal * math.cos(delta) + side * math.sin(delta)
            lens_pose = frame_at(m + np.array([0.0, 60.0, 0.0]), (0.0, 1.0, 0.0))
            det_at = (lens_pose @ np.array([0.0, 0.0, 180.0, 1.0]))[:3]
            source = point(frame_at((0.0, 0.0, -100.0)), (0.0, 0.0), 0.02, theta=0.005)
            elements = [
                IdealLens((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 100.0, None, "COL"),
                Mirror(m, normal, None, "M"),
                ZmxSpan(system, lens_pose, "L"),
                Detector(det_at, lens_pose[:3, 2]),
            ]
            path = build_path_system(
                elements, source, BenchOptions(extent_apertures=False, allow_oblique_paraxial=allow), glass=GLASS
            )
            tag = f"   delta={delta:.0e} allow_oblique={allow!s:5s}"
            if isinstance(path, BridgeRejected):
                print(f"{tag} REJECTED {path.code}: {path.reason[:100]}")
            else:
                hits, _ = bridge_hits(path)
                col = hits[path.surface_index("COL") - 1]
                print(
                    f"{tag} stop={path.origin[path.system.stop_index].role} chief h at collimator "
                    f"{np.hypot(col[0], col[1]):.3e} mm"
                )


def curved() -> None:
    """Stop behind refracting power and off-axis emitter: does a wrong root get through without a rejection?"""
    print("-- stop behind a strong lens, emitter off axis; several rays can reach one stop point near a caustic")
    lens = load("45-089")
    r_ok = 0
    r_rej = 0
    worst = 0.0
    wrong = []
    for z_stop in (2.0, 4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 12.0, 30.0):
        stop_file = build_system(
            [
                make_surface(0, thickness=50.0),
                *[replace(s, index=i + 1, is_stop=False, apertures=()) for i, s in enumerate(lens.surfaces[1:4])],
                make_surface(4, thickness=20.0, is_stop=True),
                make_surface(5, thickness=0.0),
            ],
            name="stop behind a lens",
            wavelengths_um=(WL,),
            gcat=lens.gcat,
        )
        surfaces = list(stop_file.surfaces)
        surfaces[3] = replace(surfaces[3], thickness=z_stop)
        stop_file = replace(stop_file, surfaces=tuple(surfaces))
        for xy in ((0.0, 0.0), (0.0, 0.5), (0.3, -0.2), (1.0, 0.0), (0.0, 5.0)):
            source = point(frame_at((0.0, 0.0, -50.0)), xy, 0.01)
            events = events_of([("file", stop_file, np.eye(4), 1, len(stop_file.surfaces) - 1)])
            stop = 3
            p0 = emitter_point(source)
            path = build_path_system(
                [whole_file(stop_file, np.eye(4), "L")], source, BenchOptions(extent_apertures=False), glass=GLASS
            )
            try:
                d = ref.aim(NS, events, stop, p0, seed=ref.unit(NS, (0.0 - p0[0], 0.0 - p0[1], 50.0)))
                rows = ref.trace_events(NS, events, p0, d)
            except (ValueError, ZeroDivisionError):
                rows = None
            if isinstance(path, BridgeRejected):
                r_rej += 1
                if rows is not None:
                    wrong.append((z_stop, xy, "rejected but reference has one", path.code))
                continue
            r_ok += 1
            if rows is None:
                # my Newton failed near the caustic: check the bridge's own ray through my tracer instead
                chief = chief_ray(path)
                tt = np.asarray(path.T_path)
                d_b = tuple(tt[:3, :3] @ chief.dir[0, 0])
                back = ref.trace_events(NS, events, p0, d_b)
                miss = float(np.max(np.abs(np.asarray(back[stop][0]) - np.asarray(events[stop].frame[1]))))
                wrong.append(
                    (
                        z_stop,
                        xy,
                        f"my Newton failed; the bridge's ray misses the stop centre by {miss:.2e} mm in my tracer",
                    )
                )
                continue
            gap = gap_to_reference(path, events, rows)
            worst = max(worst, gap)
            if gap > 1e-6:
                wrong.append((z_stop, xy, f"different ray, gap {gap:.3f} mm"))
    print(f"   answered {r_ok}, rejected {r_rej}, worst gap {worst:.2e} mm")
    for row in wrong[:20]:
        print("   ", row)


def fan() -> None:
    """Rule 7's beam size through the real side view: fan width on the first real surface for each kind of stop."""
    print("-- side-view fan through build_side_view: half width at the first surface after the source")
    lens = load("landscape")
    np_lens = load("LA1131")

    cases = []
    mirror_only = [Mirror((0.0, 0.0, 0.0), (0.0, -1.0, 1.0), None, "M"), Detector((0.0, 50.0, 0.0), (0.0, -1.0, 0.0))]
    cases.append(
        (
            "point, anchor, 100 mm, theta 0.01",
            mirror_only,
            point(frame_at((0.0, 0.0, -100.0)), (0.0, 0.0), 0.03, theta=0.01),
            "2 r tan(theta)",
        )
    )
    cases.append(
        (
            "point, anchor, 1 mm, theta 0.01",
            mirror_only,
            point(frame_at((0.0, 0.0, -1.0)), (0.0, 0.0), 0.03, theta=0.01),
            "2 r tan(theta)",
        )
    )
    cases.append(
        (
            "point, anchor, 100 mm, no theta, na 0.03",
            mirror_only,
            point(frame_at((0.0, 0.0, -100.0)), (0.0, 0.0), 0.03),
            "cone",
        )
    )
    cases.append(
        (
            "laser, anchor",
            mirror_only,
            BenchSource(LaserSource(WL, (1.5, 1.5), 0.0, (1.0, 1.0)), frame_at((0.0, 0.0, -100.0))),
            "2 w0",
        )
    )
    lens_pose = frame_at((0.0, 60.0, 0.0), (0.0, 1.0, 0.0))
    far = [
        Mirror((0.0, 0.0, 0.0), (0.0, -1.0, 1.0), None, "M"),
        ZmxSpan(lens, lens_pose, "L"),
        Detector((0.0, 240.0, 0.0), (0.0, -1.0, 0.0)),
    ]
    cases.append(
        (
            "point on axis, far STOP r=3, theta 0.05",
            far,
            point(frame_at((0.0, 0.0, -500.0)), (0.0, 0.0), 0.15, theta=0.05),
            "shortcut: anchor",
        )
    )
    cases.append(
        (
            "point off axis 1 mm, far STOP r=3, theta 0.05",
            far,
            point(frame_at((0.0, 0.0, -500.0)), (0.0, 1.0), 0.15, theta=0.05),
            "aim",
        )
    )
    cases.append(
        (
            "point on axis, file first, ENPD 22.86",
            [whole_file(np_lens, np.eye(4), "L")],
            point(frame_at((0.0, 0.0, -50.0)), (0.0, 0.0), 0.02, theta=0.01),
            "file enpd",
        )
    )
    for label, elements, source, what in cases:
        path = build_path_system(elements, source, BenchOptions(extent_apertures=False), glass=GLASS)
        if isinstance(path, BridgeRejected):
            print(f"   {label}: rejected {path.code} {path.reason[:80]}")
            continue
        wl = path.source.wl_um
        stop = path.system.stop_index
        try:
            view = build_side_view(path.system, GLASS, wl, 11, source=path.source)
        except ValueError as ex:
            print(f"   {label}: enpd {path.system.enpd_mm:.4f}, stop {path.origin[stop].role}; side view failed: {ex}")
            continue
        paths = np.asarray(view.ray_paths)
        widths = []
        for row in range(1, min(paths.shape[1], len(path.system.surfaces) + 1)):
            ok = np.isfinite(paths[:, row, 0])
            widths.append(
                float(np.max(np.linalg.norm(paths[ok, row] - paths[paths.shape[0] // 2, row], axis=1), initial=0.0))
            )
        print(
            f"   {label}: enpd {path.system.enpd_mm:.4f} ({what}), stop {path.origin[stop].role}, valid "
            f"{int(view.ray_valid.sum())}/{len(view.ray_valid)}, half width per surface {[round(w, 3) for w in widths]}"
        )


def others() -> None:
    """E1h families not reached above: two stops on one path, an emitter behind a reversed span, a plane wave."""
    print("-- two stops, the first stays; emitter through a reversed span; plane wave on the axis")
    system = load("landscape")
    last = len(system.surfaces) - 2
    z_end = float(np.asarray(br.surface_frames(system)[last].matrix)[2, 3])
    pose2 = rigid(t=(0.0, 0.0, z_end + 30.0))
    source = point(frame_at((0.0, 0.0, -80.0)), (0.0, 2.0), 0.02)
    det = (pose2 @ np.array([0.0, 0.0, 120.0, 1.0]))[:3]
    path = build_path_system(
        [ZmxSpan(system, np.eye(4), "A"), ZmxSpan(system, pose2, "B"), Detector(det, (0.0, 0.0, 1.0))],
        source,
        BenchOptions(extent_apertures=False),
        glass=GLASS,
    )
    events = events_of(
        [("file", system, np.eye(4), 1, last), ("file", system, pose2, 1, last), ("det", tuple(det), (0.0, 0.0, 1.0))]
    )
    d = ref.aim(NS, events, 0, emitter_point(source))
    rows = ref.trace_events(NS, events, emitter_point(source), d)
    stops = [s.index for s in path.system.surfaces if s.is_stop]
    gap = gap_to_reference(path, events, rows)
    print(f"   two stops: flags on {stops} of {path.origin[stops[0]].part}, chief gap {gap:.2e} mm")
    # planted: aiming at the second stop must not agree
    second = next(i for i, e in enumerate(events) if getattr(e.surf, "is_stop", False) and i > 0)
    wrong = ref.trace_events(NS, events, emitter_point(source), ref.aim(NS, events, second, emitter_point(source)))
    print(
        f"   planted, the second stop aimed instead: gap {gap_to_reference(path, events, wrong):.2e} mm (must exceed "
        "1e-6)"
    )

    s1 = load("landscape")
    media = GLASS.indices(s1, WL)
    back = float(np.asarray(br.surface_frames(s1)[3].matrix)[2, 3])
    frame = frame_at((0.0, 0.0, back + 60.0), z=(0.0, 0.0, -1.0), x=(1.0, 0.0, 0.0))
    source = point(frame, (0.0, 5.0), 0.02)
    path = build_path_system(
        [ZmxSpan(s1, np.eye(4), "L", 1, 3, reverse=True), Detector((0.0, 0.0, -50.0), (0.0, 0.0, -1.0))],
        source,
        BenchOptions(extent_apertures=False),
        glass=GLASS,
    )
    ev = ref.part_events(NS, s1, media, to_rigid(np.eye(4)), first=1, last=3, reverse=True)
    ev = [*ev, *events_of([("det", (0.0, 0.0, -50.0), (0.0, 0.0, -1.0))])]
    stop_row = next(i for i, e in enumerate(ev) if getattr(e.surf, "is_stop", False))
    rows = ref.trace_events(NS, ev, emitter_point(source), ref.aim(NS, ev, stop_row, emitter_point(source)))
    print(
        "   emitter (0, 5) through the reversed lens, its stop last: chief gap "
        f"{gap_to_reference(path, ev, rows):.2e} mm"
    )

    pose = rigid(31.7, -41.3, 171.9, (500.0, -300.0, 250.0))
    source = BenchSource(PlaneWaveSource(WL, 4.0), pose @ frame_at((0.0, 0.0, -30.0)))
    path = build_path_system([whole_file(s1, pose, "L")], source, BenchOptions(extent_apertures=False), glass=GLASS)
    ev = events_of([("file", s1, pose, 1, len(s1.surfaces) - 1)])
    m = np.asarray(source.frame)
    rows = ref.trace_events(NS, ev, tuple(m[:3, 3]), tuple(m[:3, 2]))
    gap = gap_to_reference(path, ev, rows)
    print(
        f"   plane wave: chief gap {gap:.2e} mm, OPL from the reference plane gap "
        f"{abs(chief_opl_mm(path) - rows[-1][2]):.2e} mm"
    )


PARTS = {
    "others": others,
    "row": row_scene,
    "nostop": no_stop,
    "anchor": anchor,
    "misalign": misalign,
    "offaxis": offaxis,
    "collimator": collimator,
    "curved": curved,
    "fan": fan,
}


def run_scope():
    """``--short``: one thread and no slot, for pieces under the brief's 20 s; it still yields to a perf drain."""
    if "--short" in sys.argv:
        from tests._infra import locks

        locks.wait_while_perf_pending()
        return common._thread_limits(1)
    return common.cpu_slots(1)


if __name__ == "__main__":
    only = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else None
    with run_scope():
        for name, fn in PARTS.items():
            if only is None or only == name:
                fn()
