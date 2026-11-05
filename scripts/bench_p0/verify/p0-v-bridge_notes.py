"""Verifier p0-v-bridge: the physical claims in E1h's notes, each with my own number.

Rerun: ``uv run python scripts/bench_p0/verify/p0-v-bridge_notes.py --short``. Under a minute.

Chief heights come from ``p0-v-bridge_ref.py``. ``build_side_view``, ``paraxial_j`` and the pipeline's labels are the
v1.1
functions the claims are about, so they run as the thing tested.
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

from proto.bridge import (  # noqa: E402
    BenchOptions,
    BenchSource,
    BridgeRejected,
    Detector,
    Mirror,
    ZmxSpan,
    build_path_system,
    chief_ray,
    frame_at,
    pipeline,
    rigid,
    whole_file,
)

import optray.wave.pipeline as pl  # noqa: E402
from optray.contracts.source_imaging_types import LaserSource, LedSource, PointSource, Spectrum  # noqa: E402
from optray.contracts.wave_types import GridSpec  # noqa: E402
from optray.contracts.zmx_types import build_system, make_surface  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.gui.adapters.side_view_real import FAN_FILL, build_side_view  # noqa: E402
from optray.sources.led_section import paraxial_j  # noqa: E402
from optray.zmx.load import load_zmx  # noqa: E402

NS = ref.NS_F
GLASS = default_glass_provider()
WL = 0.5875618
SYSTEM = load_zmx(common.ZMX_DIR / "landscape.zmx", glass=GLASS).system


def identity():
    return ref.pose_from(NS, 0, 0, 0, (0, 0, 0))


def events_for(system, wl=WL):
    return ref.part_events(NS, system, GLASS.indices(system, wl), identity())


def chief_range() -> None:
    """E1h: h = 45 passes direct but rule 6 refuses (h 13.3479 > 12.7); h = 50 negative_path, t = -0.208947; h = 55 "
    "misses."""
    print("-- chief range against the emitter height, my tracer, at the lens faces")
    events = events_for(SYSTEM)
    for h in (40.0, 45.0, 50.0, 55.0, 80.0):
        p0 = (0.0, h, -80.0)
        try:
            d = ref.aim(NS, events, 0, p0)
            rows = ref.trace_events(NS, events, p0, d)
        except (ValueError, ZeroDivisionError) as ex:
            print(f"   h={h}: my tracer finds no chief: {type(ex).__name__} {ex}")
            continue
        h2, h3 = abs(rows[1][0][1]), abs(rows[2][0][1])
        glass_t = ref.dot(ref.sub(rows[2][0], rows[1][0]), rows[1][1])
        print(
            f"   h={h}: |y| on the front face {h2:.4f}, back face {h3:.4f}; path in the glass {glass_t:.6f} mm; image "
            f"y {rows[-1][0][1]:.4f}"
        )

    def source(h):
        return BenchSource(PointSource(WL, (0.0, h), 1.0, 0.02), frame_at((0.0, 0.0, -80.0), x=(1.0, 0.0, 0.0)))

    for h in (45.0, 50.0, 55.0):
        on = build_path_system([whole_file(SYSTEM, None, "L")], source(h), glass=GLASS)
        off = build_path_system(
            [whole_file(SYSTEM, None, "L")], source(h), BenchOptions(extent_apertures=False), glass=GLASS
        )
        text = [p.code + ": " + p.reason[:60] if isinstance(p, BridgeRejected) else "ok" for p in (on, off)]
        print(f"   bridge h={h}: rule 6 on {text[0]} | off {text[1]}")


def side_view_claims() -> None:
    """E1h: v1.1 side view misses the chief: stop on the back face 0.137 mm at the stop; fold 90.0 mm; laser, "
    "decentred 0.729."""
    print("-- v1.1 side view against my chief")
    surfaces = tuple(replace(s, is_stop=s.index == 3) for s in SYSTEM.surfaces)
    moved = replace(SYSTEM, surfaces=surfaces, stop_index=3)
    file = replace(moved, surfaces=(replace(moved.surfaces[0], thickness=80.0), *moved.surfaces[1:]))
    source = PointSource(WL, (0.0, 10.0), 80.0, 0.2)
    view = build_side_view(file, GLASS, WL, 1, source=source)
    events = events_for(moved)
    d = ref.aim(NS, events, 2, (0.0, 10.0, -80.0))
    rows = ref.trace_events(NS, events, (0.0, 10.0, -80.0), d)
    gaps = [
        float(np.linalg.norm(np.asarray(view.ray_paths[0, k + 1]) - np.asarray(rows[k][0]))) for k in range(len(rows))
    ]
    print(
        f"   stop on the back face, point source: centre ray vs chief per surface {[round(g, 4) for g in gaps]} (E1h "
        "0.137 at the stop)"
    )

    source_b = BenchSource(PointSource(WL, (0.0, 10.0), 1.0, 0.2), frame_at((0.0, 0.0, -80.0), x=(1.0, 0.0, 0.0)))
    leg = 40.0
    normal = np.array([0.0, -1.0, 1.0]) / math.sqrt(2.0)
    lens_pose = frame_at((0.0, leg, -40.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    det = (lens_pose @ np.array([0.0, 0.0, 121.0, 1.0]))[:3]
    path = build_path_system(
        [
            Mirror((0.0, 0.0, -40.0), normal, None, "M"),
            ZmxSpan(SYSTEM, lens_pose, "L"),
            Detector(det, lens_pose[:3, 2]),
        ],
        source_b,
        BenchOptions(extent_apertures=False),
        glass=GLASS,
    )
    if isinstance(path, BridgeRejected):
        print(f"   fold before the stop: rejected {path.code}: {path.reason[:80]}")
    else:
        stop = path.system.stop_index
        v2 = build_side_view(path.system, GLASS, WL, 1, source=path.source)
        print(
            f"   fold before the stop: side view centre ray vs chief at the stop "
            f"{float(np.linalg.norm(v2.ray_paths[0, stop] - chief_ray(path).pos[stop, 0])):.3f} mm (E1h 90.0, its own "
            "legs)"
        )
    deco = list(SYSTEM.surfaces)
    deco[1] = replace(deco[1], apertures=(replace(deco[1].apertures[0], dx=0.5, dy=-0.3),))
    deco_sys = replace(SYSTEM, surfaces=tuple(deco))
    laser = LaserSource(WL, (1.0, 1.0), -20.0, (1.0, 1.0))
    v3 = build_side_view(deco_sys, GLASS, WL, 1, source=laser)
    ev3 = events_for(SYSTEM)
    rows3 = ref.trace_events(NS, ev3, (0.0, 0.0, -20.0), (0.0, 0.0, 1.0))
    gaps3 = [
        float(np.linalg.norm(np.asarray(v3.ray_paths[0, k + 1]) - np.asarray(rows3[k][0]))) for k in range(len(rows3))
    ]
    print(
        "   laser, stop aperture decentred (0.5, -0.3): centre ray vs axis ray per surface "
        f"{[round(g, 4) for g in gaps3]} (E1h worst 0.729)"
    )


def paraxial_j_claim() -> None:
    """E1h: led_section.paraxial_j gives a matrix on the file and None on any bridged system, because of the entry "
    "before."""
    led = LedSource((1.0, 1.0), Spectrum(WL, 0.0), "lambertian", 1.0, 80.0)
    file = replace(SYSTEM, surfaces=(replace(SYSTEM.surfaces[0], thickness=80.0), *SYSTEM.surfaces[1:]))
    s_image = 121.125254
    direct = paraxial_j(file, GLASS, led, WL, s_image)
    source = BenchSource(PointSource(WL, (0.0, 0.0), 1.0, 0.05), frame_at((0.0, 0.0, -80.0), x=(1.0, 0.0, 0.0)))
    path = build_path_system([whole_file(SYSTEM, None, "L")], source, BenchOptions(extent_apertures=False), glass=GLASS)
    bridged = paraxial_j(path.system, GLASS, led, WL, s_image)
    print(
        f"-- paraxial_j on the file {None if direct is None else np.round(direct, 6).tolist()}; on the bridged system "
        f"{bridged}; entry before {path.system.surfaces[1].before}"
    )


def reverse_label_claim() -> None:
    """E1h: labels of a reversed curved face differ from a hand-written forward file by 2 sag (0.118 mm)."""
    h, distance, after = 5.0, 60.0, 50.0
    s1, s2, s3 = SYSTEM.surfaces[1:4]
    stop_kw = {"semi_diameter": s1.semi_diameter, "semi_diameter_auto": False, "apertures": s1.apertures}
    hand = build_system(
        [
            make_surface(0, thickness=distance),
            make_surface(1, curv=-s3.curv, thickness=s2.thickness, glass_name=s2.glass_name),
            make_surface(2, curv=-s2.curv, thickness=s1.thickness),
            make_surface(3, thickness=after, is_stop=True, **stop_kw),
            make_surface(4),
        ],
        name="by hand",
        wavelengths_um=(WL,),
        gcat=SYSTEM.gcat,
    )
    back = float(np.asarray(br_frames(SYSTEM)[3].matrix)[2, 3])
    frame = frame_at((0.0, 0.0, back + distance), z=(0.0, 0.0, -1.0), x=(1.0, 0.0, 0.0))
    source = BenchSource(PointSource(WL, (0.0, h), 1.0, 0.02), frame)
    path = build_path_system(
        [ZmxSpan(SYSTEM, rigid(), "L", 1, 3, reverse=True), Detector((0.0, 0.0, -after), (0.0, 0.0, -1.0))],
        source,
        BenchOptions(extent_apertures=False),
        glass=GLASS,
    )
    grid = GridSpec(n=64, preview_n=64, n_max=64, auto_promote=False)
    b1 = pl._Build(pipeline(path, grid), None, False)
    b1.run()
    b2 = pl._Build(pl.WavePipeline(hand, GLASS, PointSource(WL, (0.0, -h), distance, 0.02), grid), None, False)
    b2.run()
    l1, l2 = list(b1.labels), list(b2.labels)
    chief = chief_ray(path)
    curved = path.surface_index("L", 2)
    hit = chief.pos[curved, 0]
    frame_m = np.asarray(br_frames(path.system)[curved].matrix)
    local = (hit - frame_m[:3, 3]) @ frame_m[:3, :3]
    print(
        f"-- reversed labels: bridge {[round(v, 4) for v in l1]}; by hand {[round(v, 4) for v in l2]}; "
        f"largest difference {max(abs(a - b) for a, b in zip(l1, l2, strict=False)):.4f} mm; local z of the chief on "
        "the curved face "
        f"{local[2]:.4f}, so 2 sag = {2.0 * abs(local[2]):.4f} (E1h 0.118)"
    )


def br_frames(system):
    from optray.geometry.frames import surface_frames

    return surface_frames(system)


def chief_is_pipelines() -> None:
    """E1a: chief_ray equals the pipeline's chief bit for bit. E1a ran it on lasers; here also an off-axis point "
    "source."""
    grid = GridSpec(n=64, preview_n=64, n_max=64, auto_promote=False)
    pose = rigid(31.7, -41.3, 171.9, (500.0, -300.0, 250.0))
    for label, source in (
        ("laser", BenchSource(LaserSource(WL, (1.0, 1.0), 0.0, (1.0, 1.0)), pose @ frame_at((0.0, 0.0, -30.0)))),
        ("point (0, 10)", BenchSource(PointSource(WL, (0.0, 10.0), 1.0, 0.02), pose @ frame_at((0.0, 0.0, -80.0)))),
    ):
        path = build_path_system(
            [whole_file(SYSTEM, pose, "L")], source, BenchOptions(extent_apertures=False), glass=GLASS
        )
        b = pl._Build(pipeline(path, grid), None, False)
        b.run()
        ours = chief_ray(path)
        same = np.array_equal(ours.pos, b.chief.pos, equal_nan=True) and np.array_equal(
            ours.opl, b.chief.opl, equal_nan=True
        )
        print(f"-- chief_ray vs the pipeline's chief, {label}: bit-identical {same}")


def fan_claim() -> None:
    """E1h: anchor fan full width equals the hand calculation. Mine: FAN_FILL x enpd on the anchor plane, in the "
    "anchor's plane."""
    theta = 0.025
    source = BenchSource(PointSource(WL, (0.0, 0.0), 1.0, 0.2), frame_at((0.0, 0.0, -100.0)), theta)
    path = build_path_system(
        [Mirror((0.0, 0.0, 0.0), (0.0, -1.0, 1.0), None, "M"), Detector((0.0, 50.0, 0.0), (0.0, -1.0, 0.0))],
        source,
        BenchOptions(extent_apertures=False),
        glass=GLASS,
    )
    view = build_side_view(path.system, GLASS, WL, 11, source=path.source)
    paths = np.asarray(view.ray_paths)
    rows = [float(np.max(np.linalg.norm(paths[:, r] - paths[5, r], axis=1))) for r in range(paths.shape[1])]
    print(
        f"-- fan: enpd {path.system.enpd_mm:.4f}, 2 r tan(theta) {2.0 * 100.0 * math.tan(theta):.4f}, FAN_FILL "
        f"{FAN_FILL}; half width at each row "
        f"{[round(v, 4) for v in rows]}; expected half width at the anchor {FAN_FILL * path.system.enpd_mm / 2.0:.4f}"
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
        chief_range()
        side_view_claims()
        paraxial_j_claim()
        reverse_label_claim()
        chief_is_pipelines()
        fan_claim()
