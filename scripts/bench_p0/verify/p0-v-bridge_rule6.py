"""Verifier p0-v-bridge, rule 6: the threshold, the wide aperture, the rule's blind spots, and the power question.

Rerun: ``uv run python scripts/bench_p0/verify/p0-v-bridge_rule6.py [--short] [--part NAME]``; parts threshold, wide,
rect,
obscuration, walk, pinhole, m2, fallback, led, pass. Each part runs well under a minute at n = 256 unless it says
otherwise.

References are closed forms or my own ray integrals, never the bridge: w(z) of a Gaussian, q through thin and thick
lenses from my own refraction matrices, power inside a circle by numeric integration, and encircled energy at a focus
from
a weighted fan through ``p0-v-bridge_ref.py``.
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
    chief_ray,
    emitter_input,
    frame_at,
    pipeline,
    rigid,
    run_arm,
    whole_file,
)

from optray.contracts.source_imaging_types import LaserSource, LedSource, PointSource, Spectrum  # noqa: E402
from optray.contracts.wave_types import GridSpec  # noqa: E402
from optray.contracts.zmx_types import Aperture, build_system, make_surface  # noqa: E402
from optray.geometry.apertures import aperture_mask  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.zmx.load import load_zmx  # noqa: E402

NS = ref.NS_F
GLASS = default_glass_provider()
WL = 0.6328
LMM = WL * 1e-3


def load(name):
    return load_zmx(common.ZMX_DIR / f"{name}.zmx", glass=GLASS).system


def power(f) -> float:
    return float(np.sum(np.abs(np.asarray(f.u, dtype=np.complex128)) ** 2)) * f.dx * f.dy


def laser(frame, w0=1.0, m2=1.0):
    return BenchSource(LaserSource(WL, (w0, w0), 0.0, (m2, m2)), frame)


def w_at(w0, z):
    zr = math.pi * w0 * w0 / LMM
    return w0 * math.sqrt(1.0 + (z / zr) ** 2)


def q_to_w(q):
    return math.sqrt(LMM / (math.pi * (-(1.0 / q).imag)))


def ledger(path, part, file_index=None):
    for row in path.extents:
        if row.part == part and (file_index is None or row.file_index == file_index):
            return row
    raise KeyError(part)


def fraction_in_circle(w, h, radius, cos_t=1.0):
    """Power fraction of a TEM00 of radius ``w``, centred ``h`` from the centre of a circle foreshortened by "
    "``cos_t``."""
    g = np.linspace(-6.0 * w, 6.0 * w, 4801)
    x, y = np.meshgrid(g, g)
    d = np.exp(-2.0 * (x * x + y * y) / (w * w))
    return float(d[(x / radius) ** 2 + ((y - h * cos_t) / (radius * cos_t)) ** 2 <= 1.0].sum() / d.sum())


def threshold() -> None:
    print("-- the ledger's w, h, theta, R against closed forms, and the threshold flipping where (R-h)cos(theta) = 5w")
    worst_w = worst_h = worst_t = 0.0
    flips = []
    for w0, l1 in ((1.0, 100.0), (0.2, 300.0), (0.05, 200.0), (3.0, 50.0)):
        for inc in (0.0, 30.0, 45.0, 80.0):
            for h in (0.0, 2.0, 9.0):
                a = math.radians(inc)
                # a mirror that turns the axis by 2 inc, hit h off centre along its in-plane direction
                normal = np.array([0.0, math.sin(a), -math.cos(a)])
                along = np.array([0.0, math.cos(a), math.sin(a)])
                w_true = w_at(w0, l1)
                edge = h + 5.0 * w_true / math.cos(a)
                for scale, expected in ((1.0 - 1e-6, True), (1.0 + 1e-6, False)):
                    r = edge * scale
                    d_out = (
                        np.array([0.0, math.sin(2.0 * a), -math.cos(2.0 * a)]) if inc else np.array([0.0, 0.0, -1.0])
                    )
                    path = build_path_system(
                        [Mirror(-h * along, normal, r, "M"), Detector(30.0 * d_out, d_out)],
                        laser(frame_at((0.0, 0.0, -l1)), w0),
                        glass=GLASS,
                    )
                    if isinstance(path, BridgeRejected):
                        flips.append((w0, inc, h, scale, path.code))
                        continue
                    row = ledger(path, "M")
                    worst_w = max(worst_w, abs(row.w_mm / w_true - 1.0))
                    worst_h = max(worst_h, abs(row.h_mm - h))
                    worst_t = max(worst_t, abs(row.theta_deg - inc))
                    if row.added != expected:
                        flips.append((w0, inc, h, scale, f"added={row.added}"))
    print(
        f"   w rel err {worst_w:.2e}, h err {worst_h:.2e} mm, theta err {worst_t:.2e} deg, threshold misfires "
        f"{len(flips)}"
    )
    for row in flips[:10]:
        print("   ", row)

    # planted: the same check with the threshold constant changed must misfire
    original = br.RULE6_R_OVER_W
    br.RULE6_R_OVER_W = 4.9
    path = build_path_system(
        [
            Mirror((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0 - 1e-6) * 5.0 * w_at(1.0, 100.0), "M"),
            Detector((0.0, 0.0, -30.0), (0.0, 0.0, -1.0)),
        ],
        laser(frame_at((0.0, 0.0, -100.0))),
        glass=GLASS,
    )
    br.RULE6_R_OVER_W = original
    print(f"   planted 4.9 instead of 5: R just under 5w is now added={ledger(path, 'M').added} (must be False)")

    print("   w behind a lens: ledger against my own ABCD, and against the measured D4sigma/2 of the field")
    f = 100.0
    for w0, d in ((1.0, 50.0), (1.0, 95.0), (1.0, 100.0), (1.0, 130.0), (5.0, 100.0)):
        l1 = 60.0
        zr = math.pi * w0 * w0 / LMM
        q = complex(l1, zr)
        q = q / (1.0 - q / f)
        q = q + d
        w_true = q_to_w(q)
        path = build_path_system(
            [
                IdealLens((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), f, None, "L"),
                Mirror((0.0, 0.0, d), (0.0, 0.0, -1.0), 1000.0, "M"),
                Detector((0.0, 0.0, d - 5.0), (0.0, 0.0, -1.0)),
            ],
            laser(frame_at((0.0, 0.0, -l1)), w0),
            glass=GLASS,
        )
        print(
            f"     ideal lens f=100, w0={w0}, mirror {d} mm behind: ledger {ledger(path, 'M').w_mm:.6f}, closed form "
            f"{w_true:.6f}"
        )
    lens = load("LA1131")
    media = GLASS.indices(lens, WL)
    n = float(media[1])
    r1 = 1.0 / lens.surfaces[1].curv
    t = lens.surfaces[1].thickness
    mat = (
        np.array(
            [[1.0, 0.0], [0.0, n]]
        )  # back face flat: reduced angle -> plain angle, the reduced form keeps it simple
        @ np.array([[1.0, t / n], [0.0, 1.0]])
        @ np.array([[1.0, 0.0], [-(n - 1.0) / r1, 1.0]])
    )
    a_m, b_m, c_m, d_m = mat[0, 0], mat[0, 1], mat[1, 0] / n, mat[1, 1] / n
    for w0, gap in ((1.0, 30.0), (1.0, 44.2), (1.0, 60.0), (0.2, 44.2)):
        q = complex(40.0, math.pi * w0 * w0 / LMM)
        q = (a_m * q + b_m) / (c_m * q + d_m)
        q = q + gap
        w_true = q_to_w(q)
        pose = np.eye(4)
        s2 = float(np.asarray(br.surface_frames(lens)[2].matrix)[2, 3])
        path = build_path_system(
            [
                ZmxSpan(lens, pose, "L"),
                Mirror((0.0, 0.0, s2 + gap), (0.0, 0.0, -1.0), 1000.0, "M"),
                Detector((0.0, 0.0, s2 + gap - 5.0), (0.0, 0.0, -1.0)),
            ],
            laser(frame_at((0.0, 0.0, -40.0)), w0),
            BenchOptions(),
            glass=GLASS,
        )
        print(
            f"     LA1131, w0={w0}, mirror {gap} mm behind: ledger {ledger(path, 'M').w_mm:.6f}, my ABCD {w_true:.6f}"
        )


def decentred_extent_file(cap, *, stop_on=1, r1=60.0):
    """A stop on a glass face with no aperture of its own; the extent comes from another face of the same glass run."""
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=1.0 / r1, thickness=4.0, glass_name="N-BK7", is_stop=stop_on == 1, semi_diameter=7.0),
            replace(
                make_surface(2, curv=-1.0 / r1, thickness=50.0, is_stop=stop_on == 2, semi_diameter=7.0),
                apertures=(cap,),
            ),
            make_surface(3, thickness=0.0),
        ],
        name="decentred extent",
        wavelengths_um=(WL,),
    )


def wide() -> None:
    print("-- the wide aperture: must clip nothing at any pose, and aiming must stay on the vertex")
    n = 256
    grid = GridSpec(n=n, preview_n=n)
    caps = (
        ("small c", Aperture("circ", 0.0, 2.0, 2.0, 0.8, -0.5, False)),
        ("c=R", Aperture("circ", 0.0, 2.0, 2.0, 2.0, 0.0, False)),
        ("c>>R", Aperture("circ", 0.0, 1.0, 1.0, 20.0, -15.0, False)),
    )
    radii = {"small c": 60.0, "c=R": 60.0, "c>>R": 3000.0}
    poses = (
        ("id", np.eye(4)),
        ("big", rigid(31.7, -41.3, 171.9, (500.0, -300.0, 250.0))),
        ("tilt", rigid(10.0, -7.0, 33.0, (0.3, -0.2, 0.0))),
    )
    for cap_name, cap in caps:
        system = decentred_extent_file(cap, r1=radii[cap_name])
        for pose_name, pose in poses:
            cx, cy = cap.dx, cap.dy
            aim_at = (pose @ np.array([cx, cy, 0.0, 1.0]))[:3] - pose[:3, 2] * 60.0
            frame = pose @ frame_at((cx, cy, -60.0))  # source axis through the extent's centre, so the laser passes it
            _ = aim_at
            source = laser(frame, 1.5)
            path = build_path_system([whole_file(system, pose, "L")], source, glass=GLASS)
            if isinstance(path, BridgeRejected):
                print(f"   {cap_name} {pose_name}: rejected {path.code}")
                continue
            stop = path.system.surfaces[path.system.stop_index]
            kinds = [(round(a.a, 4), a.dx, a.dy) for a in stop.apertures]
            # the wave: same build with the wide aperture removed, and with it 100 times wider
            ok = kinds and len(kinds) == 2
            line = f"   {cap_name:8s} {pose_name:5s} stop apertures {kinds}"
            if ok:
                wide_ap, ext = stop.apertures
                x = np.arange(-4 * n, 4 * n) * (wide_ap.a / n)
                xx, yy = np.meshgrid(x, x)
                pixel = wide_ap.a / n
                m_both = aperture_mask(stop, xx, yy, pixel, pixel)
                m_ext = aperture_mask(replace(stop, apertures=(ext,)), xx, yy, pixel, pixel)
                line += f"; mask diff on +-4 wide {float(np.max(np.abs(m_both - m_ext))):.1e}"
                reference = _run(path, grid)
                without = _with_stop(path, (ext,))
                wider = _with_stop(path, (replace(wide_ap, a=100.0 * wide_ap.a, b=100.0 * wide_ap.a), ext))
                if reference is None:
                    line += "; laser build failed"
                else:
                    u0 = reference
                    du1 = _run(without, grid)
                    du2 = _run(wider, grid)
                    line += f"; field rel L2 without {_rel(u0, du1):.1e}, 100x wider {_rel(u0, du2):.1e}"
            print(line)
    # a stop-centre chief close to the edge: the extent still decides, the wide aperture never does
    print("   emitter aimed through the vertex with the extent's rim just on the chief: extent decides, wide never")
    cap = Aperture("circ", 0.0, 2.0, 2.0, 1.9, 0.0, False)
    system = decentred_extent_file(cap)
    for dx in (0.0, 0.05, -0.05, 0.11, -0.11):
        c = replace(cap, dx=1.9 + dx)
        system = decentred_extent_file(c)
        source = BenchSource(PointSource(WL, (0.0, 0.0), 0.0, 0.05), frame_at((0.0, 0.0, -60.0)), 0.01)
        path = build_path_system([whole_file(system, np.eye(4), "L")], source, glass=GLASS)
        if isinstance(path, BridgeRejected):
            print(f"     extent centre x={c.dx:.2f} (R 2): rejected {path.code}: {path.reason[:70]}")
            continue
        chief = chief_ray(path)
        hit = chief.pos[path.system.stop_index, 0]
        print(
            f"     extent centre x={c.dx:.2f} (R 2): chief hit on the stop {np.max(np.abs(hit)):.2e} mm from the "
            f"vertex, apertures on stop {len(path.system.surfaces[path.system.stop_index].apertures)}"
        )


def _with_stop(path, apertures):
    surfaces = list(path.system.surfaces)
    k = path.system.stop_index
    surfaces[k] = replace(surfaces[k], apertures=apertures)
    return replace(path, system=replace(path.system, surfaces=tuple(surfaces)))


def _run(path, grid):
    cache = pipeline(path, grid).build_cache()
    s = cache.s_range()[1]
    return cache.at(s)


def _rel(a, b) -> float:
    if a.u.shape != b.u.shape or a.dx != b.dx:
        return math.inf
    x, y = np.asarray(a.u, np.complex128), np.asarray(b.u, np.complex128)
    return float(np.linalg.norm(x - y) / np.linalg.norm(x))


def rect() -> None:
    """Rule 6 reads a rectangular or elliptic extent as a circle of the smaller half width."""
    print("-- rectangular and elliptic extents: the same glass run, one face with SQAP or ELAP, the other with nothing")
    n = 256
    grid = GridSpec(n=n, preview_n=n)
    for name, cap in (
        ("rect 6 x 1.5", Aperture("rect", 0.0, 6.0, 1.5, 0.0, 0.0, False)),
        ("ellip 6 x 1.5", Aperture("ellip", 0.0, 6.0, 1.5, 0.0, 0.0, False)),
        ("rect 3 x 2", Aperture("rect", 0.0, 3.0, 2.0, 0.0, 0.0, False)),
    ):
        for w0 in (1.0, 2.0):
            faces = [
                make_surface(0, thickness=math.inf),
                make_surface(1, curv=1.0 / 200.0, thickness=4.0, glass_name="N-BK7", is_stop=True),
                replace(make_surface(2, curv=-1.0 / 200.0, thickness=30.0), apertures=(cap,)),
                make_surface(3, thickness=0.0),
            ]
            system = build_system(faces, name="rect", wavelengths_um=(WL,))
            source = laser(frame_at((0.0, 0.0, -40.0)), w0)
            direct = build_path_system(
                [whole_file(system, np.eye(4), "L")], source, BenchOptions(extent_apertures=False), glass=GLASS
            )
            ruled = build_path_system([whole_file(system, np.eye(4), "L")], source, glass=GLASS)
            a, b = run_arm(direct, grid), run_arm(ruled, grid)
            pa, pb = power(a.field), power(b.field)
            base = math.pi * w0 * w0 / 2.0
            added = [(r.file_index, r.r_mm, r.added) for r in ruled.extents]
            own = (
                math.erf(math.sqrt(2.0) * cap.a / w0) * math.erf(math.sqrt(2.0) * cap.b / w0)
                if cap.kind == "rect"
                else math.nan
            )
            circle = 1.0 - math.exp(-2.0 * min(cap.a, cap.b) ** 2 / (w0 * w0))
            print(
                f"   {name:14s} w0={w0}: power file's own aperture only {pa / base:.5f} (closed form {own:.5f}), with "
                f"rule 6 {pb / base:.5f} "
                f"(the circle alone {circle:.5f}; lost {1.0 - pb / pa:.2%} more); ledger {added}"
            )


def obscuration_only() -> None:
    """A central obscuration is an explicit aperture, so rule 6 adds no outer edge even with a non-auto "
    "semi-diameter."""
    print("-- a face with only a central obscuration and a non-auto semi-diameter of 3 mm")
    w0 = 3.0
    grid = GridSpec(n=256, preview_n=256)
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(
                1,
                curv=1.0 / 200.0,
                thickness=4.0,
                glass_name="N-BK7",
                is_stop=True,
                semi_diameter=3.0,
                semi_diameter_auto=False,
                apertures=(Aperture("circ", 0.0, 0.5, 0.5, 1.5, 0.0, True),),  # off the chief: rule 8 keeps the arm
            ),
            make_surface(2, curv=-1.0 / 200.0, thickness=30.0, semi_diameter=3.0, semi_diameter_auto=False),
            make_surface(3, thickness=0.0),
        ],
        name="obscured",
        wavelengths_um=(WL,),
    )
    source = laser(frame_at((0.0, 0.0, -40.0)), w0)
    path = build_path_system([whole_file(system, np.eye(4), "L")], source, glass=GLASS)
    arm = run_arm(path, grid)
    p = power(arm.field) / (math.pi * w0 * w0 / 2.0)
    g = np.linspace(-15.0, 15.0, 3001)
    xx, yy = np.meshgrid(g, g)
    density = np.exp(-2.0 * (xx * xx + yy * yy) / (w0 * w0))
    open_part = (xx - 1.5) ** 2 + yy * yy > 0.25
    with_edge = float(density[open_part & (xx * xx + yy * yy <= 9.0)].sum() / density.sum())
    no_edge = float(density[open_part].sum() / density.sum())
    print(
        f"   ledger {[(r.file_index, r.r_mm, r.added) for r in path.extents]}; wave power {p:.5f}; closed form with "
        "the "
        f"part's edge R 3: {with_edge:.5f}, with the obscuration alone: {no_edge:.5f}"
    )
    mirror_obscured()


def alias() -> None:
    """Side finding: an emitter point's tilt above the field's Nyquist limit aliases and the beam walks the wrong "
    "way."""
    print("-- side finding: emitter x = 1 mm behind a collimator, n = 256, window set by the on-axis point")
    f, theta, wl = 100.0, 0.005, 0.53
    grid = GridSpec(n=256, preview_n=256)
    led_src = LedSource((2.0, 2.0), Spectrum(wl, 0.0), "gaussian", theta, f)
    na = math.sin(math.atan(math.tan(3.0 * theta) + math.sqrt(2.0) / f))
    elements = [
        IdealLens((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), f, None, "COL"),
        Mirror((0.0, 0.0, 300.0), (0.0, -1.0, 1.0), None, "M"),
        Detector((0.0, 40.0, 300.0), (0.0, -1.0, 0.0)),
    ]
    path = build_path_system(
        elements, BenchSource(PointSource(wl, (0.0, 0.0), 1.0, na), frame_at((0.0, 0.0, -f)), theta)
    )
    for x in (0.5, 1.0):
        plane = pipeline(path, grid).input_plane()
        arm = run_arm(path, grid, input_field=emitter_input(path, plane, led_src, wl, (x, 0.0), na=na))
        f150 = arm.cache.at(150.0)
        u = np.abs(np.asarray(f150.u, np.complex128)) ** 2
        xs = (np.arange(u.shape[1]) - u.shape[1] // 2) * f150.dx
        c = float((u.sum(0) * xs).sum() / u.sum())
        step = 2.0 * math.pi / (wl * 1e-3) * (x / f) * f150.dx
        print(
            f"   x={x}: centroid at s = 150 {c:+.3f} mm, the ray says {x * (1.0 - 150.0 / f):+.3f}; tilt phase per "
            "pixel "
            f"{step:.2f} rad (Nyquist pi), warnings {sorted({w for w, _ in arm.warnings})}"
        )


def mirror_obscured() -> None:
    """The same with no sibling face to lend an edge: one mirror with an obscuration and a non-auto semi-diameter."""
    w0 = 3.0
    grid = GridSpec(n=256, preview_n=256)
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(
                1,
                thickness=-30.0,
                is_mirror=True,
                is_stop=True,
                semi_diameter=3.0,
                semi_diameter_auto=False,
                apertures=(Aperture("circ", 0.0, 0.5, 0.5, 1.5, 0.0, True),),
            ),
            make_surface(2, thickness=0.0),
        ],
        name="obscured mirror",
        wavelengths_um=(WL,),
    )
    path = build_path_system([whole_file(system, np.eye(4), "L")], laser(frame_at((0.0, 0.0, -40.0)), w0), glass=GLASS)
    arm = run_arm(path, grid)
    p = power(arm.field) / (math.pi * w0 * w0 / 2.0)
    print(f"   one mirror: ledger {[(r.file_index, r.added) for r in path.extents]}, wave power {p:.5f}")


def pinhole() -> None:
    """Rule 6's no-aperture branch trusts the Gaussian pilot. Behind real spherical aberration the beam is far wider."""
    print("-- a real aperture rule 6 removes: pinhole of radius R at the paraxial focus of an aberrated lens")
    lens = load("LA1131")
    n = 256
    grid = GridSpec(n=n, preview_n=n)
    media = GLASS.indices(lens, WL)
    last = len(lens.surfaces) - 2
    z_exit = float(np.asarray(br.surface_frames(lens)[last].matrix)[2, 3])
    # paraxial focus from my own tracer: a ray at small height
    events = ref.part_events(NS, lens, media, ref.pose_from(NS, 0, 0, 0, (0, 0, 0)), last=last)
    rows = ref.trace_events(NS, events, (0.0, 1e-3, -10.0), (0.0, 0.0, 1.0))
    p, d = rows[-1][0], rows[-1][1]
    z_focus = p[2] - p[1] * d[2] / d[1]
    print(
        f"   paraxial focus at z = {z_focus:.4f} mm from SURF 1 by my tracer, {z_focus - z_exit:.4f} mm behind the "
        "flat face"
    )
    only_w0 = float(sys.argv[sys.argv.index("--w0") + 1]) if "--w0" in sys.argv else None
    only_r = float(sys.argv[sys.argv.index("--r") + 1]) if "--r" in sys.argv else None
    for w0 in (2.0, 5.0, 8.0):
        if only_w0 is not None and w0 != only_w0:
            continue
        # encircled energy at that plane from a Gaussian-weighted fan through my tracer, the independent answer
        radii = np.linspace(0.005, 3.0 * w0, 240)
        hits = []
        weights = []
        for rho in radii:
            rows = ref.trace_events(NS, events, (0.0, float(rho), -10.0), (0.0, 0.0, 1.0))
            p, d = rows[-1][0], rows[-1][1]
            y = p[1] + d[1] / d[2] * (z_focus - p[2])
            hits.append(abs(y))
            clip = rho <= lens.surfaces[1].semi_diameter
            weights.append(rho * math.exp(-2.0 * rho * rho / (w0 * w0)) * (1.0 if clip else 0.0))
        hits, weights = np.asarray(hits), np.asarray(weights)
        for r in (0.03, 0.1, 0.3):
            if only_r is not None and r != only_r:
                continue
            truth = float(weights[hits <= r].sum() / weights.sum())
            elements = [
                ZmxSpan(lens, np.eye(4), "L"),
                Pass((0.0, 0.0, z_focus), (0.0, 0.0, 1.0), r, "PH"),
                Detector((0.0, 0.0, z_focus + 5.0), (0.0, 0.0, 1.0)),
            ]
            source = laser(frame_at((0.0, 0.0, -10.0)), w0)
            ruled = build_path_system(elements, source, glass=GLASS)
            original = br.RULE6_R_OVER_W
            br.RULE6_R_OVER_W = 1e9
            forced = build_path_system(elements, source, glass=GLASS)
            br.RULE6_R_OVER_W = original
            row = ledger(ruled, "PH")
            a = run_arm(ruled, grid)
            b = run_arm(forced, grid)
            pa = power(a.field) if not isinstance(a, BridgeRejected) else math.nan
            pb = power(b.field) if not isinstance(b, BridgeRejected) else math.nan
            print(
                f"   w0={w0} pinhole R={r}: pilot w {row.w_mm:.5f}, added={row.added}; ray truth passes {truth:.3f}; "
                f"wave rule 6 {pa / (math.pi * w0 * w0 / 2.0):.3f}, wave with the aperture forced in "
                f"{pb / (math.pi * w0 * w0 / 2.0):.3f}"
            )


def m2() -> None:
    print("-- M2: the pilot takes w0 and ignores M2, so rule 6 sizes against a beam narrower than the laser's real one")
    for m2_value in (1.0, 1.5, 4.0, 16.0):
        for l1 in (500.0, 5000.0):
            w0 = 0.5
            zr = math.pi * w0 * w0 / LMM
            w_real = w0 * math.sqrt(1.0 + (m2_value * l1 / zr) ** 2)
            r = 5.0 * w_at(w0, l1) * 1.0000001
            path = build_path_system(
                [Mirror((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), r, "M"), Detector((0.0, 0.0, -30.0), (0.0, 0.0, -1.0))],
                laser(frame_at((0.0, 0.0, -l1)), w0, m2_value),
                glass=GLASS,
            )
            row = ledger(path, "M")
            lost = math.exp(-2.0 * (r / w_real) ** 2)
            print(
                f"   M2={m2_value:4.1f} L={l1:6.0f}: ledger w {row.w_mm:.4f}, real w {w_real:.4f}; R = {r:.4f}, "
                f"added={row.added}, "
                f"power the missing aperture should have cut {lost:.3e}"
            )


def fallback() -> None:
    """The "3w" fallback the lead dropped: what it would have done. A lens with no aperture, no non-auto "
    "semi-diameter."""
    print("-- the dropped 3w fallback: laser on a lens with no known extent, chief h off the vertex")
    system = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, curv=1.0 / 150.0, thickness=4.0, glass_name="N-BK7", is_stop=True),
            make_surface(2, curv=-1.0 / 150.0, thickness=50.0),
            make_surface(3, thickness=0.0),
        ],
        name="no extent",
        wavelengths_um=(WL,),
    )
    n = 256
    grid = GridSpec(n=n, preview_n=n)
    w0 = 1.0
    for h in (0.0, 0.5, 1.0, 2.0, 2.9, 3.5):
        source = laser(frame_at((0.0, h, -40.0)), w0)
        path = build_path_system([whole_file(system, np.eye(4), "L")], source, glass=GLASS)
        arm = run_arm(path, grid)
        p_none = power(arm.field) / (math.pi * w0 * w0 / 2.0)
        three = _forced_aperture(path, 1, Aperture("circ", 0.0, 3.0 * w0, 3.0 * w0, 0.0, 0.0, False))
        arm3 = run_arm(three, grid)
        p3 = power(arm3.field) / (math.pi * w0 * w0 / 2.0) if not isinstance(arm3, BridgeRejected) else math.nan
        truth = fraction_in_circle(w0, h, 3.0 * w0)
        print(
            f"   h={h:3.1f} w: added {[r.added for r in path.extents]}, power no fallback {p_none:.6f}; 3w fallback "
            f"wave {p3:.6f}, closed form {truth:.6f}; loss {1.0 - p3 / p_none:.2e}"
        )


def _forced_aperture(path, surface_index, ap):
    surfaces = list(path.system.surfaces)
    surfaces[surface_index] = replace(surfaces[surface_index], apertures=(*surfaces[surface_index].apertures, ap))
    return replace(path, system=replace(path.system, surfaces=tuple(surfaces)))


def led() -> None:
    """LED: w = r tan(theta) against the pilot's whole cone. The power at the detector for parts from 2w to 16w."""
    print("-- LED power against the size of a part: rule as built (w = r tan theta), whole-cone w, closed form")
    theta = 0.02
    r = 100.0
    w = r * math.tan(theta)
    n = 256
    grid = GridSpec(n=n, preview_n=n)
    led_src = LedSource((0.0, 0.0), Spectrum(0.53, 0.0), "gaussian", theta, r)
    na = math.sin(3.0 * theta)
    wl = 0.53
    for ratio in (2.0, 3.0, 4.0, 4.9, 5.1, 6.0, 8.0, 12.0, 16.0):
        radius = ratio * w
        elements = [
            IdealLens((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), r, radius, "COL"),
            Mirror((0.0, 0.0, 200.0), (0.0, -1.0, 1.0), radius * math.sqrt(2.0), "M"),
            Detector((0.0, 150.0, 200.0), (0.0, -1.0, 0.0)),
        ]
        results = {}
        for label, half_angle in (("theta", theta), ("cone", None)):
            source = BenchSource(PointSource(wl, (0.0, 0.0), 1.0, na), frame_at((0.0, 0.0, -r)), half_angle)
            path = build_path_system(elements, source, glass=GLASS)
            if isinstance(path, BridgeRejected):
                results[label] = (path.code, math.nan)
                continue
            plane = pipeline(path, grid).input_plane()
            field_in = emitter_input(path, plane, led_src, wl, (0.0, 0.0), na=na)
            arm = run_arm(path, grid, input_field=field_in)
            if isinstance(arm, BridgeRejected):
                results[label] = (arm.code, math.nan)
                continue
            results[label] = ([row.added for row in path.extents], power(arm.field))
        no = BenchSource(PointSource(wl, (0.0, 0.0), 1.0, na), frame_at((0.0, 0.0, -r)), theta)
        free = build_path_system(elements, no, BenchOptions(extent_apertures=False), glass=GLASS)
        plane = pipeline(free, grid).input_plane()
        arm0 = run_arm(free, grid, input_field=emitter_input(free, plane, led_src, wl, (0.0, 0.0), na=na))
        p0 = power(arm0.field)
        truth = 1.0 - math.exp(-2.0 * ratio * ratio)
        a, b = results["theta"], results["cone"]
        print(
            f"   R={ratio:4.1f} w: closed form {truth:.6f}; rule (theta) {a[1] / p0:.6f} added {a[0]}; whole cone "
            f"{b[1] / p0:.6f} added {b[0]}; "
            f"theta vs cone {abs(a[1] / b[1] - 1.0):.2e}"
        )


def pass_plane() -> None:
    """The first element removed: s must stay on it, and an iris on the first element must act."""
    print("-- Pass planes: removal, iris, first element; rule 5 and rule 6 together")
    grid = GridSpec(n=256, preview_n=256)
    w0 = 1.0
    src = laser(frame_at((0.0, 0.0, -50.0)), w0)
    normal = (0.0, 1.0, 1.0)
    for r in (1.0, 2.0, 4.9 * w_at(w0, 50.0) / math.sqrt(2.0) * 1.0, 8.0, None):
        elements = [Pass((0.0, 0.0, 0.0), normal, r, "P"), Detector((0.0, 0.0, 100.0), (0.0, 0.0, 1.0))]
        path = build_path_system(elements, src, glass=GLASS)
        arm = run_arm(path, grid)
        p = power(arm.field) / (math.pi * w0 * w0 / 2.0)
        roles = [o.role for o in path.origin]
        rows = [(round(x.r_mm, 3), round(x.w_mm, 4), x.added, x.surface) for x in path.extents]
        cos_t = 1.0 / math.sqrt(2.0)
        truth = fraction_in_circle(w_at(w0, 50.0), 0.0, r, cos_t) if r else 1.0
        print(f"   R={r}: roles {roles}, ledger {rows}, power {p:.6f}, closed form {truth:.6f}")


def walk() -> None:
    """Rule 6 judges the on-axis emitter point. An extended LED's other points walk across a part behind a collimator:
    the point x lands at x (1 - L/f). The grid holds the walk and keeps k alpha dx below pi (part ``alias`` shows what
    happens above it)."""
    print("-- extended LED: an emitter point walks x (1 - L/f) on a part sized just past the rule's 5 w about the axis")
    f = 100.0
    wl = 0.53
    k = 2.0 * math.pi / (wl * 1e-3)
    for theta, half, length in ((0.02, 1.0, 300.0), (0.01, 1.0, 500.0), (0.005, 1.0, 500.0)):
        w = f * math.tan(theta)
        radius = 5.2 * w_gauss_led(w, length, wl) / math.cos(math.radians(45.0))
        reach = math.hypot(half, half) * abs(1.0 - length / f) + 3.0 * w_gauss_led(w, length, wl) + 0.5
        dx = 2.0 * reach / 1024.0
        grid = GridSpec(n=1024, preview_n=1024, n_max=1024, auto_promote=False, dx_mm=dx, dy_mm=dx)
        led_src = LedSource((2.0 * half, 2.0 * half), Spectrum(wl, 0.0), "gaussian", theta, f)
        tan_t = math.tan(3.0 * theta) + math.hypot(half, half) / f
        na = math.sin(math.atan(tan_t))
        elements = [
            IdealLens((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), f, None, "COL"),
            Mirror((0.0, 0.0, length), (0.0, -1.0, 1.0), radius, "M"),
            Detector((0.0, 40.0, length), (0.0, -1.0, 0.0)),
        ]
        source = BenchSource(PointSource(wl, (0.0, 0.0), 1.0, na), frame_at((0.0, 0.0, -f)), theta)
        cone = BenchSource(PointSource(wl, (0.0, 0.0), 1.0, na), frame_at((0.0, 0.0, -f)), None)
        ruled = build_path_system(elements, source, glass=GLASS)
        whole_cone = build_path_system(elements, cone, glass=GLASS)
        row = ledger(ruled, "M")
        cos_t = math.cos(math.radians(45.0))
        print(
            f"   theta {theta}: pilot w at the mirror {row.w_mm:.4f}, R {radius:.3f}, (R-h)cos45 = "
            f"{(radius - row.h_mm) * cos_t:.3f}, "
            f"rule adds {row.added}; whole-cone w adds {ledger(whole_cone, 'M').added}; k alpha dx at the emitter edge "
            f"{k * half / f * dx:.2f} rad"
        )
        for x in (0.0, 0.5, 1.0):
            delta = x * (1.0 - length / f)
            powers = []
            for path in (ruled, whole_cone):
                plane = pipeline(path, grid, "thin").input_plane()
                field_in = emitter_input(path, plane, led_src, wl, (x, 0.0), na=na)
                arm = run_arm(path, grid, "thin", input_field=field_in)
                powers.append(power(arm.field) if not isinstance(arm, BridgeRejected) else math.nan)
            truth = _walk_fraction(row.w_mm, delta, radius, cos_t)
            print(
                f"     emitter x={x}: lands {delta:.2f} mm; whole-cone path over rule path "
                f"{powers[1] / powers[0]:.5f}; "
                f"closed form inside the tilted disc {truth:.5f}"
            )
        g = np.linspace(-half, half, 21)
        lost = [
            1.0 - _walk_fraction2(row.w_mm, ex * (1.0 - length / f), ey * (1.0 - length / f), radius, cos_t)
            for ex in g
            for ey in g
        ]
        print(
            f"     uniform square emitter +-{half}: closed-form power the part should cut {float(np.mean(lost)):.3e}; "
            "rule path cuts none"
        )


def w_gauss_led(w_at_lens, length, wl):
    zr = math.pi * w_at_lens * w_at_lens / (wl * 1e-3)
    return w_at_lens * math.sqrt(1.0 + (length / zr) ** 2)


def _walk_fraction2(w, cx, cy, radius, cos_t):
    """Gaussian of radius ``w`` centred (cx, cy) in the beam plane, a disc foreshortened along y by ``cos_t``."""
    g = np.linspace(-6.0 * w, 6.0 * w, 601)
    x, y = np.meshgrid(g + cx, g + cy)
    d = np.exp(-2.0 * ((x - cx) ** 2 + (y - cy) ** 2) / (w * w))
    return float(d[(x / radius) ** 2 + (y / (radius * cos_t)) ** 2 <= 1.0].sum() / d.sum())


def _walk_fraction(w, delta, radius, cos_t):
    """Gaussian of radius ``w`` centred ``delta`` off the axis along x, a disc foreshortened along y by ``cos_t``."""
    g = np.linspace(-6.0 * w, 6.0 * w, 2401)
    x, y = np.meshgrid(g + delta, g)
    d = np.exp(-2.0 * ((x - delta) ** 2 + y * y) / (w * w))
    return float(d[(x / radius) ** 2 + (y / (radius * cos_t)) ** 2 <= 1.0].sum() / d.sum())


PARTS = {
    "walk": walk,
    "threshold": threshold,
    "wide": wide,
    "rect": rect,
    "obscuration": obscuration_only,
    "alias": alias,
    "pinhole": pinhole,
    "m2": m2,
    "fallback": fallback,
    "led": led,
    "pass": pass_plane,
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
