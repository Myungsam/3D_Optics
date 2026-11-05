"""Tests of the path bridge prototype ``proto/bridge.py`` (plan §3.2, lane sheet row p0-bridge).

Run: ``uv run pytest scripts/bench_p0/tests/test_bridge.py -n 1``. Grids are small (128², cap 256²); the experiment
itself is ``e1_a_geometry.py``. Nothing here asserts on wall-clock speed.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import common
import e1_a_geometry as e1a
import numpy as np
import pytest
from proto import bridge
from proto.bridge import (
    BenchOptions,
    BenchSource,
    BridgeRejected,
    Detector,
    IdealLens,
    Mirror,
    Pass,
    PathSystem,
    ZmxSpan,
    build_path_system,
    chief_opl_mm,
    chief_ray,
    default_glass,
    emitter_input,
    euler_xyz_deg,
    frame_at,
    gouy_phase,
    laser_input,
    pipeline,
    rigid,
    run_arm,
    whole_file,
    with_wavelength,
)
from proto.scene_path import arm_elements, arm_path, lens_values, resolved, scene_led, scene_source

import optray.wave.pipeline as pl
from optray.contracts.optics_types import Frame, RayBundle
from optray.contracts.source_imaging_types import LaserSource, PlaneWaveSource, PointSource
from optray.contracts.wave_types import Field, GridSpec
from optray.contracts.zmx_types import Aperture, Decenter, build_system, make_surface
from optray.geometry.apertures import aperture_pass
from optray.geometry.frames import _rotation, decenter_transform, surface_frames
from optray.gui.adapters.side_view_real import FAN_FILL, build_side_view
from optray.trace.tracer import trace
from optray.zmx.load import load_zmx
from tests.data.bench_scenes import (
    GAP_2EFL,
    LensRule,
    all_cases,
    e1b_parity,
    s_d,
    s_l,
    s_l_al,
    s_l_b,
    s_mich_l,
    s_ml,
    s_s,
    s_t,
)
from tests.unit.infra.test_bench_scenes import chief_leaf

WL = 0.6328
WL_LED = 0.53
GRID = GridSpec(n=128, preview_n=128, n_max=256)
OFF = BenchOptions(extent_apertures=False)
GENERAL = rigid(33.0, 47.0, -112.0, (500.0, -400.0, 300.0))
LIMIT_FRAME_MM, LIMIT_OPL_MM, LIMIT_U = 1e-11, 1e-9, 1e-6  # plan line 397


def load(name: str):
    return load_zmx(common.zmx_path(f"{name}.zmx"), glass=default_glass()).system


def laser(w: float = 1.0, waist_s: float = -20.0) -> LaserSource:
    return LaserSource(WL, (w, w), waist_s, (1.0, 1.0))


def build(system, source, grid=GRID):
    b = pl._Build(pl.WavePipeline(system, default_glass(), source, grid), None, False)
    return b, b.run()


def path_build(path, grid=GRID):
    b = pl._Build(pipeline(path, grid), None, False)
    return b, b.run()


def rel_l2(a, b) -> float:
    assert a.u.shape == b.u.shape and math.isclose(a.dx, b.dx, rel_tol=1e-9) and math.isclose(a.dy, b.dy, rel_tol=1e-9)
    ua, ub = a.u.astype(np.complex128), b.u.astype(np.complex128)
    return float(np.linalg.norm(ua - ub) / np.linalg.norm(ua))


def as_tuple(m) -> tuple:
    return tuple(tuple(float(v) for v in row) for row in m)


def waist_frame(pose=None, s: float = -20.0):
    return (np.eye(4) if pose is None else pose) @ rigid(t=(0.0, 0.0, s))


def beam_w(field) -> float:
    """D4σ/2 along x of a field, in mm."""
    inten = np.abs(field.u.astype(np.complex128)) ** 2
    x = (np.arange(inten.shape[1]) - inten.shape[1] // 2) * field.dx
    power = inten.sum()
    centre = (inten.sum(axis=0) * x).sum() / power
    return 2.0 * math.sqrt((inten.sum(axis=0) * (x - centre) ** 2).sum() / power)


def beam_centroid(field) -> float:
    """Centroid along x of a field, in mm."""
    inten = np.abs(field.u.astype(np.complex128)) ** 2
    x = (np.arange(inten.shape[1]) - inten.shape[1] // 2) * field.dx
    return float((inten.sum(axis=0) * x).sum() / inten.sum())


def power(field) -> float:
    return float(np.sum(np.abs(field.u.astype(np.complex128)) ** 2)) * field.dx * field.dy


def gauss_fraction(w: float, inside) -> float:
    """Power fraction of a TEM00 (1/e² radius w) inside a region of its beam plane: an independent numeric integral."""
    g = np.linspace(-4.5 * w, 4.5 * w, 2401)
    x, y = np.meshgrid(g, g)
    density = np.exp(-2.0 * (x * x + y * y) / (w * w))
    return float(density[inside(x, y)].sum() / density.sum())


def stations(b) -> list[int]:
    """Surfaces where the pipeline's chief path and labels are tied: operators' surfaces and the last one."""
    out = []
    for op in b.ops:
        out += list(range(op.first, op.end + 1))
    return sorted({*out, b.last})


# ---- rotations -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("b_deg", [0.0, 45.0, -80.0, 89.9999999, 90.0 - 1e-9, 90.0, -90.0, 90.0 - 1e-13])
def test_euler_round_trip_stays_at_round_off_up_to_gimbal(b_deg: float) -> None:
    rng = np.random.default_rng(int(abs(b_deg) * 1e6) % 2**31)
    for a_deg, c_deg in rng.uniform(-180.0, 180.0, (40, 2)):
        r = _rotation(0, a_deg) @ _rotation(1, b_deg) @ _rotation(2, c_deg)
        a2, b2, c2 = euler_xyz_deg(r)
        back = _rotation(0, a2) @ _rotation(1, b2) @ _rotation(2, c2)
        assert np.abs(back - r).max() <= 2e-15


# ---- rule 3: copy, same s ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mirror_fold", "PS810-A", "45-089", "plate_coordbrk20"])
def test_identity_pose_is_bit_identical_to_the_file(name: str) -> None:
    o = load(name)
    src = laser()
    path = build_path_system([whole_file(o)], BenchSource(src, waist_frame()), OFF)
    assert not isinstance(path, BridgeRejected)
    assert path.source.waist_s_mm == src.waist_s_mm
    assert [s.thickness for s in path.system.surfaces] == [s.thickness for s in o.surfaces]
    bo, co = build(o, src)
    bb, cb = path_build(path)
    assert bb.labels == bo.labels
    assert np.array_equal(bb.chief.opl, bo.chief.opl, equal_nan=True)
    end = co.s_range()[1]
    for s in (-5.0, bo.labels[1], 0.5 * (bo.labels[1] + end), end):
        assert np.array_equal(co.at(s).u, cb.at(s).u)


@pytest.mark.parametrize("name", ["MPD124-M01", "plate_coordbrk20"])
def test_general_pose_matches_the_file_at_the_same_s(name: str) -> None:
    """MPD124 is the F37 file: |ΔV| ≠ |DISZ|, so only the copy rule gives the same s."""
    o = load(name)
    w = 2.0 if name == "MPD124-M01" else 1.0
    src = laser(w)
    path = build_path_system([whole_file(o, GENERAL)], BenchSource(src, waist_frame(GENERAL)), OFF)
    assert not isinstance(path, BridgeRejected)
    bo, co = build(o, src)
    bb, cb = path_build(path)
    assert max(abs(a - b) for a, b in zip(bo.labels, bb.labels, strict=True)) <= 1e-11
    frames_o, frames_b = (surface_frames(s) for s in (o, path.system))
    for k in range(1, len(o.surfaces)):
        err = np.abs(np.asarray(frames_o[k].matrix) - np.asarray(frames_b[k].matrix)).max()
        assert err <= LIMIT_FRAME_MM
    assert np.nanmax(np.abs(bo.chief.opl[1:] - bb.chief.opl[1:])) <= LIMIT_OPL_MM
    end = co.s_range()[1]
    for s in (-5.0, bo.labels[2], 0.5 * (bo.labels[2] + end), end):
        a, b = co.at(s), cb.at(s)
        assert rel_l2(a, b) <= LIMIT_U
        bench = np.abs(GENERAL @ np.asarray(a.frame.matrix) - path.T_path @ np.asarray(b.frame.matrix)).max()
        assert bench <= LIMIT_FRAME_MM


# ---- rule 3: recomposed placement ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name,w", [("MPD124-M01", 2.0), ("PS810-A", 1.0), ("plate_coordbrk20", 1.0), ("45-089", 1.0)])
def test_every_surface_its_own_element_gives_the_same_physical_planes(name: str, w: float) -> None:
    """Between elements ``after`` and |ΔV| are recomposed. Labels may differ (MPD124: F37), the physics must not."""
    o = load(name)
    src = laser(w)
    real = [k for k in range(1, len(o.surfaces)) if o.surfaces[k].kind != "COORDBRK"]
    spans = [ZmxSpan(o, GENERAL, f"S{k}", k, k) for k in real]
    path = build_path_system(spans, BenchSource(src, waist_frame(GENERAL)), OFF)
    assert not isinstance(path, BridgeRejected)
    bo, co = build(o, src)
    bb, cb = path_build(path)
    index = {k: path.surface_index(f"S{k}", k) for k in real}
    for k in real:
        assert abs(bb.chief.opl[index[k], 0] - bo.chief.opl[k, 0]) <= LIMIT_OPL_MM
    tied = stations(bo)
    for a_, b_ in zip(tied[:-1], tied[1:], strict=True):
        for fraction in (0.0, 0.5, 1.0):
            fo = co.at(float(bo.labels[a_] + fraction * (bo.labels[b_] - bo.labels[a_])))
            fb = cb.at(float(bb.labels[index[a_]] + fraction * (bb.labels[index[b_]] - bb.labels[index[a_]])))
            assert rel_l2(fo, fb) <= LIMIT_U
            bench = np.abs(GENERAL @ np.asarray(fo.frame.matrix) - path.T_path @ np.asarray(fb.frame.matrix)).max()
            assert bench <= LIMIT_FRAME_MM


@pytest.mark.parametrize("name,w", [("PS810-A", 1.0), ("45-089", 0.5), ("mirror_fold", 1.0)])
def test_part_moved_against_the_source_equals_scbd_on_surf1(name: str, w: float) -> None:
    """A non-rigid move: the entry ``before`` is a real decenter and tilt, compared with the same SCBD in the file."""
    o = load(name)
    d = Decenter(0.3, -0.2, 1.0, -0.5, 17.0, 0)
    move = np.eye(4)
    move[:3, :3], move[:3, 3] = decenter_transform(d)
    direct = replace(o, surfaces=(o.surfaces[0], replace(o.surfaces[1], before=d), *o.surfaces[2:]))
    src = laser(w)
    path = build_path_system([whole_file(o, GENERAL @ move)], BenchSource(src, waist_frame(GENERAL)), OFF)
    assert not isinstance(path, BridgeRejected)
    bo, co = build(direct, src)
    bb, cb = path_build(path)
    assert np.nanmax(np.abs(bo.chief.opl[1:] - bb.chief.opl[1:])) <= LIMIT_OPL_MM
    end = co.s_range()[1]
    for s in (bo.labels[2], 0.5 * (bo.labels[2] + end), end):
        assert rel_l2(co.at(s), cb.at(s)) <= LIMIT_U


def _flipped_la1131(o):
    s1, s2 = o.surfaces[1], o.surfaces[2]
    faces = {"semi_diameter": 12.7, "semi_diameter_auto": False, "apertures": s1.apertures}
    return build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=s1.thickness, glass_name=s1.glass_name, is_stop=True, **faces),
            make_surface(2, curv=-s1.curv, thickness=s2.thickness, **faces),
            make_surface(3),
        ],
        wavelengths_um=o.wavelengths_um,
        primary_wl_index=o.primary_wl_index,
        gcat=o.gcat,
    )


@pytest.mark.parametrize("pose", [rigid(), GENERAL], ids=["identity", "general"])
def test_reverse_span_equals_the_flipped_prescription(pose) -> None:
    """LA1131 walked backwards (rules 3, 4) against the prescription written the other way round."""
    o = load("LA1131")
    tc, gap = o.surfaces[1].thickness, o.surfaces[2].thickness
    flipped = _flipped_la1131(o)
    src = laser(1.0)
    placed = pose @ rigid(180.0, 0.0, 0.0, (0.0, 0.0, tc))
    detector = Detector((pose @ np.array([0.0, 0.0, tc + gap, 1.0]))[:3], pose[:3, 2])
    path = build_path_system(
        [ZmxSpan(o, placed, "L", 1, 2, reverse=True), detector], BenchSource(src, waist_frame(pose)), OFF
    )
    assert not isinstance(path, BridgeRejected)
    # the reversed S2 is a plane leaving into glass, the reversed S1 the convex face leaving into air
    assert [s.glass_name for s in path.system.surfaces[1:]] == [o.surfaces[1].glass_name, None, None]
    assert path.system.surfaces[2].curv == o.surfaces[1].curv
    bo, co = build(flipped, src)
    bb, cb = path_build(path)
    assert bb.labels == pytest.approx(bo.labels, abs=1e-11)
    assert abs(bb.chief.opl[-1, 0] - bo.chief.opl[-1, 0]) <= LIMIT_OPL_MM
    for s in (-5.0, 0.0, 2.67, tc, 20.0, tc + gap):
        a, b = co.at(s), cb.at(s)
        assert rel_l2(a, b) <= LIMIT_U
        assert (
            np.abs(pose @ np.asarray(a.frame.matrix) - path.T_path @ np.asarray(b.frame.matrix)).max() <= LIMIT_FRAME_MM
        )


def test_reverse_span_refuses_a_mirror() -> None:
    o = load("mirror_fold")
    path = build_path_system(
        [ZmxSpan(o, rigid(), "M", 1, 3, reverse=True), Detector((0, 0, 500.0), (0, 0, 1.0))],
        BenchSource(laser(), waist_frame(s=-600.0)),
        OFF,
    )
    assert isinstance(path, BridgeRejected) and path.code == "reverse_mirror"


@pytest.mark.parametrize("pose", [rigid(), GENERAL], ids=["identity", "general"])
def test_mirror_fold_rebuilt_from_built_in_elements(pose) -> None:
    o = load("mirror_fold")
    src = laser()
    r = pose[:3, :3]
    at = lambda v: (pose @ np.array([*v, 1.0]))[:3]  # noqa: E731
    elements = [
        Mirror(at((0, 0, 50.0)), r @ np.array([0.0, -1.0, 1.0]), 25.0, "M"),
        Detector(at((0, 40.0, 50.0)), r @ [0, -1.0, 0]),
    ]
    path = build_path_system(elements, BenchSource(src, waist_frame(pose)), OFF)
    assert not isinstance(path, BridgeRejected)
    assert path.source.waist_s_mm == pytest.approx(-70.0, abs=1e-11)  # s = 0 on the first element
    bo, co = build(o, src)
    bb, cb = path_build(path)
    assert abs(bb.chief.opl[-1, 0] - bo.chief.opl[-1, 0]) <= LIMIT_OPL_MM
    for s in (-10.0, 20.0, 50.0, 70.0, 90.0):
        a, b = co.at(s), cb.at(s - 50.0)
        assert rel_l2(a, b) <= LIMIT_U
        assert (
            np.abs(pose @ np.asarray(a.frame.matrix) - path.T_path @ np.asarray(b.frame.matrix)).max() <= LIMIT_FRAME_MM
        )


# ---- rule 8 and the t > 0 precondition -----------------------------------------------------------------------------


def _fold(detector_y: float, position=(0.0, 0.0, 0.0), radius=15.0, options=OFF):
    source = BenchSource(laser(1.0, 0.0), frame_at((0, 0, -50.0), x=(1, 0, 0)))
    elements = [Mirror(position, (0, 1.0, -1.0), radius, "M"), Detector((0, detector_y, 0.0), (0, -1.0, 0))]
    return build_path_system(elements, source, options), source


def test_a_sign_error_on_the_axis_is_rejected_where_the_trace_stays_silent() -> None:
    """F10: the sequential trace takes t < 0 quietly (here OPL 50 − 100 = −50); the bridge says ``negative_path``."""
    good, _ = _fold(50.0)
    assert not isinstance(good, BridgeRejected)
    assert chief_opl_mm(good) == pytest.approx(100.0, abs=1e-11)
    bad, _ = _fold(-100.0)
    assert isinstance(bad, BridgeRejected) and bad.code == "negative_path"
    last_gap = len(good.system.surfaces) - 2
    wrong = tuple(replace(s, thickness=-100.0) if s.index == last_gap else s for s in good.system.surfaces)
    rays = RayBundle(np.array([[0.0, 0.0, -50.0]]), np.array([[0.0, 0.0, 1.0]]), WL)
    res = trace(replace(good.system, surfaces=wrong), rays, default_glass())
    assert bool(res.valid[0]) and float(res.opl[-1, 0]) == pytest.approx(-50.0, abs=1e-9)


def test_chief_outside_a_part_is_rejected() -> None:
    """The chief misses the mirror's extent (rule 8); with extents off, D20 says nothing clips and the path is kept."""
    position = (0.0, 20.0 / math.sqrt(2.0), 20.0 / math.sqrt(2.0))  # 20 mm from the hit along the mirror
    on, _ = _fold(50.0, position, radius=15.0, options=BenchOptions())
    assert isinstance(on, BridgeRejected) and on.code == "path_no_chief"
    off, _ = _fold(50.0, position, radius=15.0, options=OFF)
    assert not isinstance(off, BridgeRejected)


def test_central_obscuration_on_the_chief_is_rejected() -> None:
    o = load("LA1131")
    blocked = Aperture("circ", 0.0, 1.0, 1.0, 0.0, 0.0, True)
    s1 = replace(o.surfaces[1], apertures=(*o.surfaces[1].apertures, blocked))
    system = replace(o, surfaces=(o.surfaces[0], s1, *o.surfaces[2:]))
    path = build_path_system([whole_file(system)], BenchSource(laser(), waist_frame()), OFF)
    assert isinstance(path, BridgeRejected) and path.code == "path_no_chief" and path.surface == 1


def test_a_missed_surface_is_rejected_not_raised() -> None:
    o = load("LA1131")
    path = build_path_system([whole_file(o, rigid(t=(0.0, 200.0, 0.0)))], BenchSource(laser(), waist_frame()), OFF)
    assert isinstance(path, BridgeRejected) and path.code == "path_no_chief"


def test_medium_mismatch_and_source_behind_are_rejected() -> None:
    o = load("LA1131")
    mid_glass = build_path_system(
        [ZmxSpan(o, rigid(), "L", 2, 2), Detector((0, 0, 100.0), (0, 0, 1.0))], BenchSource(laser(), waist_frame()), OFF
    )
    assert isinstance(mid_glass, BridgeRejected) and mid_glass.code == "medium_mismatch"
    behind = build_path_system(
        [Mirror((0, 0, 0.0), (0, 1.0, -1.0), 10.0, "M"), Detector((0, 50.0, 0), (0, -1.0, 0))],
        BenchSource(PointSource(WL, (0.0, 0.0), 1.0, 0.01), frame_at((0, 0, 5.0))),
        OFF,
    )
    assert isinstance(behind, BridgeRejected) and behind.code == "source_behind"


def test_a_malformed_call_raises() -> None:
    source = BenchSource(laser(), waist_frame())
    with pytest.raises(ValueError, match="end at a Detector"):
        build_path_system([Mirror((0, 0, 0.0), (0, 1.0, -1.0), 10.0)], source)
    with pytest.raises(ValueError, match="only be the last"):
        build_path_system([Detector((0, 0, 1.0), (0, 0, 1.0)), Detector((0, 0, 2.0), (0, 0, 1.0))], source)
    sheared = rigid()
    sheared[0, 1] = 0.5
    with pytest.raises(ValueError, match="rigid"):
        build_path_system([whole_file(load("plate"), sheared)], source)


def test_a_pipeline_failure_comes_back_as_a_rejection(monkeypatch) -> None:
    good, _ = _fold(50.0)
    assert not isinstance(good, BridgeRejected)

    def fail(*_args, **_kwargs):
        raise ValueError("planted")

    monkeypatch.setattr(pl.WavePipeline, "build_cache", fail)
    out = run_arm(good, GRID)
    assert isinstance(out, BridgeRejected) and out.code == "pipeline" and "planted" in out.reason


# ---- ideal lens threshold (plan §3.2) ------------------------------------------------------------------------------


def _ideal(position=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), options=OFF, f=100.0):
    return build_path_system(
        [IdealLens(position, axis, f, 20.0, "L"), Detector((0.0, 0.0, 100.0), (0.0, 0.0, 1.0))],
        BenchSource(laser(), waist_frame()),
        options,
    )


@pytest.mark.parametrize(
    "position,axis,code",
    [
        ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None),
        ((0.0, 5e-13, 0.0), (0.0, 0.0, 1.0), None),
        ((0.0, 5e-12, 0.0), (0.0, 0.0, 1.0), "paraxial_oblique"),
        ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), "paraxial_oblique"),
        ((0.0, 0.0, 0.0), (0.0, 5e-10, 1.0), None),
        ((0.0, 0.0, 0.0), (0.0, 5e-9, 1.0), "paraxial_oblique"),
        ((0.0, 0.0, 0.0), (0.0, math.sin(math.radians(10.0)), math.cos(math.radians(10.0))), "paraxial_oblique"),
    ],
)
def test_oblique_ideal_lens_is_rejected_past_the_threshold(position, axis, code) -> None:
    path = _ideal(position, axis)
    if code is None:
        assert not isinstance(path, BridgeRejected)
    else:
        assert isinstance(path, BridgeRejected) and path.code == code


def test_oblique_ideal_lens_passes_once_the_patch_says_so() -> None:
    assert not isinstance(_ideal((1.0, 0.0, 0.0), options=BenchOptions(allow_oblique_paraxial=True)), BridgeRejected)


def test_converging_lens_focuses_at_plus_f() -> None:
    """The preamble's sign test: f = 100 mm focuses at +100 mm, through the bridge, in either axis direction."""
    for axis in ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)):
        path = _ideal(axis=axis)
        assert not isinstance(path, BridgeRejected)
        arm = run_arm(path, GridSpec(n=256, preview_n=256, n_max=512))
        assert not isinstance(arm, BridgeRejected)
        widths = {s: beam_w(arm.cache.at(s)) for s in (90.0, 99.0, 100.0)}
        expect = WL * 1e-3 * 100.0 / (math.pi * 1.0)
        assert widths[100.0] == pytest.approx(expect, rel=0.03)
        assert widths[90.0] > widths[99.0] > widths[100.0]


# ---- rules 5, 6: extents -------------------------------------------------------------------------------------------


def _at_hit(offset: float, tilt_deg: float, radius: float, w: float, options: BenchOptions):
    """A mirror whose chief hit (the origin) lies ``offset`` along it from its vertex, at incidence ``tilt_deg``."""
    t = math.radians(tilt_deg)
    normal = np.array([0.0, math.sin(t), -math.cos(t)])
    along = np.array([0.0, math.cos(t), math.sin(t)])
    d_out = np.array([0.0, math.sin(2.0 * t), -math.cos(2.0 * t)])
    vertex = -offset * along
    elements = [Mirror(vertex, normal, radius, "M"), Detector(50.0 * d_out, -d_out)]
    return build_path_system(elements, BenchSource(laser(w, 0.0), frame_at((0, 0, -50.0), x=(1, 0, 0))), options)


@pytest.mark.parametrize(
    "offset,tilt_deg,radius,w,added",
    [
        (0.0, 45.0, 15.0, 1.0, False),  # wide part: no aperture, no operator change
        (9.0, 45.0, 10.0, 1.5, True),  # F35: r/w = 6.67 yet the hit is 1 mm from the edge
        (0.0, 80.0, 10.0, 2.0, True),  # F35: r/w = 5 at grazing incidence
        (0.0, 0.0, 5.01, 1.0, False),  # just above r/w = 5 at normal incidence (w = 1.00005 at the mirror)
        (0.0, 0.0, 4.99, 1.0, True),  # just below
    ],
)
def test_rule6_adds_an_aperture_only_where_the_beam_can_reach_the_edge(offset, tilt_deg, radius, w, added) -> None:
    path = _at_hit(offset, tilt_deg, radius, w, BenchOptions())
    assert not isinstance(path, BridgeRejected)
    mirror = path.system.surfaces[path.surface_index("M")]
    assert bool(mirror.apertures) == added
    row = next(r for r in path.extents if r.part == "M")
    assert row.added == added and row.h_mm == pytest.approx(offset, abs=1e-9) and row.r_mm == radius
    assert row.theta_deg == pytest.approx(tilt_deg, abs=1e-9)
    assert row.w_mm == pytest.approx(w, rel=1e-3)
    if added:
        ap = mirror.apertures[-1]
        assert (ap.kind, ap.a, ap.b, ap.obscuration) == ("circ", radius, radius, False)


def test_rule6_clips_as_the_beam_really_meets_the_rim_and_extents_off_does_not() -> None:
    """F35's two cases against an independent integral: 45° h = 9, 80° centred."""
    grid = GridSpec(n=256, preview_n=256, n_max=512)
    cases = [(9.0, 45.0, 10.0, 1.5, "offset"), (0.0, 80.0, 10.0, 2.0, "centred")]
    for offset, tilt_deg, radius, w, _label in cases:
        cos_t = math.cos(math.radians(tilt_deg))
        expect = gauss_fraction(
            w,
            lambda x, y, r=radius, c=cos_t, h=offset: ((x / r) ** 2 + ((y - h * c) / (r * c)) ** 2) <= 1.0,
        )
        on, off = (_at_hit(offset, tilt_deg, radius, w, o) for o in (BenchOptions(), OFF))
        assert not isinstance(on, BridgeRejected) and not isinstance(off, BridgeRejected)
        arm_on, arm_off = run_arm(on, grid), run_arm(off, grid)
        assert not isinstance(arm_on, BridgeRejected) and not isinstance(arm_off, BridgeRejected)
        p0 = math.pi * w * w / 2.0
        assert power(arm_off.field) / p0 == pytest.approx(1.0, abs=2e-3)
        assert power(arm_on.field) / p0 == pytest.approx(expect, abs=5e-3)
        assert expect < 0.95


def test_rule6_keeps_a_wide_part_bit_identical() -> None:
    on, off = (_at_hit(0.0, 45.0, 15.0, 1.0, o) for o in (BenchOptions(), OFF))
    assert not isinstance(on, BridgeRejected) and not isinstance(off, BridgeRejected)
    a, b = run_arm(on, GRID), run_arm(off, GRID)
    assert np.array_equal(a.field.u, b.field.u)


def test_rule5_removes_a_splitter_pass_unless_rule6_needs_it() -> None:
    source = BenchSource(laser(1.0, 0.0), frame_at((0, 0, -50.0), x=(1, 0, 0)))
    normal = (0.0, 1.0, -1.0)
    elements = [Mirror((0, 0, 100.0), (0, 0, 1.0), 15.0, "M2"), Detector((0, 0, 0.0), (0, 0, 1.0))]
    wide = build_path_system(
        [Pass((0, 0, 0.0), normal, 15.0, "BS"), *elements[:1], Pass((0, 0, 50.0), normal, 15.0, "B2"), elements[1]],
        source,
    )
    assert not isinstance(wide, BridgeRejected)
    assert [o.role for o in wide.origin] == ["object", "anchor", "mirror", "detector"]
    assert wide.system.surfaces[1].thickness == pytest.approx(100.0)
    assert wide.source.waist_s_mm == pytest.approx(-50.0)  # s stays on the removed first element
    narrow = build_path_system(
        [Pass((0, 0, 0.0), normal, 15.0, "BS"), *elements[:1], Pass((0, 0, 50.0), normal, 6.0, "B2"), elements[1]],
        source,
    )
    assert not isinstance(narrow, BridgeRejected)
    assert [o.role for o in narrow.origin] == ["object", "anchor", "mirror", "pass", "detector"]
    iris = narrow.system.surfaces[3]
    assert iris.apertures and iris.apertures[0].a == 6.0
    built = pl._Build(pipeline(narrow, GRID), None, False)
    built._prepare()
    assert [(op.kind, op.first) for op in built.ops] == [("element", 2), ("aperture", 3)]


def test_rule6_zmx_extents_follow_the_physical_part() -> None:
    glass_run = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=2.0, glass_name="N-BK7", semi_diameter=4.0, semi_diameter_auto=False),
            make_surface(2, thickness=10.0, semi_diameter=3.0, semi_diameter_auto=True),  # auto: takes the run's 4.0
            make_surface(3),
        ],
        wavelengths_um=(WL,),
    )
    path = build_path_system(
        [ZmxSpan(glass_run, rigid()), Detector((0, 0, 12.0), (0, 0, 1.0))], BenchSource(laser(1.0), waist_frame())
    )
    assert not isinstance(path, BridgeRejected)
    assert [(r.r_mm, r.added) for r in path.extents] == [(4.0, True), (4.0, True)]
    assert all(path.system.surfaces[path.surface_index("", k)].apertures for k in (1, 2))
    # an explicit aperture stays alone and first (pipeline.py:1431 reads the stop's first aperture): none is added
    la = load("LA1131")
    explicit = build_path_system([whole_file(la)], BenchSource(laser(5.0), waist_frame()))
    assert not isinstance(explicit, BridgeRejected)
    assert explicit.extents == () and explicit.system.surfaces[1].apertures == la.surfaces[1].apertures


def test_auto_diam_is_not_an_extent() -> None:
    """F35, plan §3.1: an auto DIAM is a ray height. With nothing else known there is no aperture and no loss."""
    auto_only = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=2.0, glass_name="N-BK7", semi_diameter=0.5, semi_diameter_auto=True),
            make_surface(2, thickness=10.0, semi_diameter=0.5, semi_diameter_auto=True),
            make_surface(3),
        ],
        wavelengths_um=(WL,),
    )
    path = build_path_system([whole_file(auto_only)], BenchSource(laser(2.0), waist_frame()))
    assert not isinstance(path, BridgeRejected)
    assert path.extents == () and not any(s.apertures for s in path.system.surfaces)
    arm = run_arm(path, GRID)
    assert not isinstance(arm, BridgeRejected)
    assert power(arm.field) / (math.pi * 2.0) == pytest.approx(1.0, abs=2e-3)


def test_an_auto_face_takes_the_explicit_aperture_of_its_glass_run() -> None:
    """22-155: S1 has CLAP 2.7, S2 only an auto DIAM; S2's extent is the glass run's 2.7, not its own ray height."""
    o = load("22-155")
    assert o.surfaces[1].apertures and not o.surfaces[2].apertures and o.surfaces[2].semi_diameter_auto
    wide = build_path_system([whole_file(o)], BenchSource(laser(2.0), waist_frame()))
    assert not isinstance(wide, BridgeRejected)
    assert [(r.file_index, r.r_mm, r.added) for r in wide.extents] == [(2, 2.7, True)]
    narrow = build_path_system([whole_file(o)], BenchSource(laser(0.2), waist_frame()))
    assert not isinstance(narrow, BridgeRejected)
    assert [(r.file_index, r.r_mm, r.added) for r in narrow.extents] == [(2, 2.7, False)]
    assert narrow.system.surfaces[1].apertures == o.surfaces[1].apertures and not narrow.system.surfaces[2].apertures


# ---- rule 7: stop and the one chief definition ---------------------------------------------------------------------


def test_zmx_stop_stays_and_a_second_one_is_cleared() -> None:
    plate = load("plate")
    stops = [k for k, s in enumerate(plate.surfaces) if s.is_stop]
    assert stops
    first_stop = stops[0]
    second = rigid(t=(0.0, 0.0, 100.0))
    path = build_path_system(
        [ZmxSpan(plate, rigid(), "P1"), ZmxSpan(plate, second, "P2"), Detector((0, 0, 200.0), (0, 0, 1.0))],
        BenchSource(laser(), waist_frame()),
        OFF,
    )
    assert not isinstance(path, BridgeRejected)
    flagged = [j for j, s in enumerate(path.system.surfaces) if s.is_stop]
    assert flagged == [path.surface_index("P1", first_stop)]
    assert path.system.stop_index == flagged[0]
    assert path.origin[1].role == "zmx"  # no anchor: the file keeps its own stop


def test_without_a_stop_the_anchor_is_the_stop_and_carries_the_beam_size() -> None:
    path, _ = _fold(50.0)
    assert not isinstance(path, BridgeRejected)
    assert path.origin[1].role == "anchor" and path.system.stop_index == 1 and path.system.surfaces[1].is_stop
    assert path.system.surfaces[1].semi_diameter == 0.0  # a semi-diameter would kill the pipeline's envelope rays
    assert path.system.enpd_mm == pytest.approx(2.0)


@pytest.mark.parametrize(
    "source_case",
    ["laser", "plane", "point_axis", "point_off"],
)
def test_chief_ray_is_the_pipelines_own(source_case: str) -> None:
    o = load("landscape")
    if source_case == "laser":
        src = BenchSource(laser(), waist_frame())
    elif source_case == "plane":
        src = BenchSource(PlaneWaveSource(WL, 4.0), frame_at((0, 0, -30.0)))
    elif source_case == "point_axis":
        src = BenchSource(PointSource(WL, (0.0, 0.0), 1.0, 0.02), frame_at((0, 0, -80.0), x=(1, 0, 0)))
    else:
        src = BenchSource(PointSource(WL, (0.0, 10.0), 1.0, 0.02), frame_at((0, 0, -80.0), x=(1, 0, 0)))
    path = build_path_system([whole_file(o)], src, OFF)
    assert not isinstance(path, BridgeRejected)
    built = pl._Build(pipeline(path, GRID), None, False)
    built._prepare()
    ours = chief_ray(path)
    assert np.array_equal(ours.pos, built.chief.pos, equal_nan=True)
    assert np.array_equal(ours.dir, built.chief.dir, equal_nan=True)
    assert np.array_equal(ours.opl, built.chief.opl, equal_nan=True)


def test_point_source_chief_goes_through_the_files_stop() -> None:
    """Rule 7 in use: the aperture stays the aiming target. An off-axis emitter's chief crosses the stop's centre."""
    o = load("landscape")
    src = BenchSource(PointSource(WL, (0.0, 10.0), 1.0, 0.02), frame_at((0, 0, -80.0), x=(1, 0, 0)))
    path = build_path_system([whole_file(o)], src, OFF)
    assert not isinstance(path, BridgeRejected)
    assert path.source.distance_mm == pytest.approx(80.0)
    chief = chief_ray(path)
    assert np.abs(chief.pos[1, 0]).max() <= 1e-9  # the stop is SURF 1, its centre the origin
    assert chief.pos[0, 0] == pytest.approx([0.0, 10.0, -80.0])


# ---- one arm: phase reference, Gouy, frames ------------------------------------------------------------------------


def _free_arm(waist_to_detector: float, w: float, grid=GRID):
    source = BenchSource(LaserSource(WL, (w, w), 0.0, (1.0, 1.0)), frame_at((0, 0, 0.0), x=(1, 0, 0)))
    return build_path_system([Detector((0, 0, waist_to_detector), (0, 0, 1.0))], source, OFF)


@pytest.mark.parametrize("distance", [150.0, 1000.0])
def test_gouy_phase_is_kept_through_free_space(distance: float) -> None:
    """On-axis phase of the envelope at z from the waist is +atan(z/zR): F5 says the analysis segment loses it."""
    w = 0.2
    z_r = math.pi * w * w / (WL * 1e-3)
    path = _free_arm(distance, w)
    assert not isinstance(path, BridgeRejected)
    arm = run_arm(path, GridSpec(n=256, preview_n=256, n_max=1024))
    assert not isinstance(arm, BridgeRejected)
    u = arm.field.u
    assert float(np.angle(u[u.shape[0] // 2, u.shape[1] // 2])) == pytest.approx(math.atan(distance / z_r), abs=0.02)
    assert arm.opl_mm == pytest.approx(distance, abs=1e-11)
    # negative control: the same path through the analytic source leg has no such phase
    analysis = pipeline(path, GridSpec(n=256, preview_n=256, n_max=1024)).build_cache()
    v = analysis.at(analysis.s_range()[1]).u
    assert abs(float(np.angle(v[v.shape[0] // 2, v.shape[1] // 2]))) < 0.5 * math.atan(distance / z_r)


def test_gouy_phase_on_an_input_plane_before_the_waist() -> None:
    """A waist 5 mm after s0: ψ(s0) < 0 goes into the input, and the field at the waist has phase 0 there."""
    w = 0.1
    z_r = math.pi * w * w / (WL * 1e-3)
    source = BenchSource(LaserSource(WL, (w, w), 0.0, (1.0, 1.0)), frame_at((0, 0, -5.0), x=(1, 0, 0)))
    path = build_path_system([Detector((0, 0, 0.0), (0, 0, 1.0))], source, OFF)
    assert not isinstance(path, BridgeRejected)
    assert path.source.waist_s_mm == pytest.approx(-5.0)
    grid = GridSpec(n=256, preview_n=256, n_max=512)
    pipe = pipeline(path, grid)
    plane = pipe.input_plane()
    assert plane.s_mm == pytest.approx(-10.0)
    field, _pilot = laser_input(path, plane)
    centre = field.u[field.u.shape[0] // 2, field.u.shape[1] // 2]
    assert float(np.angle(centre)) == pytest.approx(math.atan(-5.0 / z_r), abs=1e-6)
    assert gouy_phase(path.source, -10.0, 1.0) == pytest.approx(math.atan(-5.0 / z_r), abs=1e-12)
    assert abs(centre) == pytest.approx(1.0, abs=1e-6)  # peak amplitude 1 on the input plane
    arm = run_arm(path, grid)
    assert not isinstance(arm, BridgeRejected)
    at_waist = arm.cache.at(-5.0).u
    assert float(np.angle(at_waist[at_waist.shape[0] // 2, at_waist.shape[1] // 2])) == pytest.approx(0.0, abs=2e-3)
    bare, _ = laser_input(path, plane, gouy=False)
    assert float(np.angle(bare.u[bare.u.shape[0] // 2, bare.u.shape[1] // 2])) == pytest.approx(0.0, abs=1e-6)
    # OPL from the waist plane, not from the input plane 5 mm before it
    assert arm.opl_mm == pytest.approx(5.0, abs=1e-11)


def _michelson_arms(pose, delta: float = 0.0, waist_to_bs: float = 50.0):
    tr = lambda v: (pose @ np.array([*v, 1.0]))[:3]  # noqa: E731
    r = pose[:3, :3]
    bs_normal = r @ np.array([0.0, -1.0, 1.0])
    source = BenchSource(laser(1.0, 0.0), pose @ rigid(t=(0.0, 0.0, -waist_to_bs)))
    detector = Detector(tr((0.0, -50.0, 0.0)), r @ np.array([0.0, 1.0, 0.0]))
    arm1 = [
        Mirror(tr((0, 0, 0.0)), bs_normal, 15.0, "BS"),
        Mirror(tr((0.0, 100.0 + delta, 0.0)), r @ np.array([0.0, -1.0, 0.0]), 10.0, "M1"),
        Pass(tr((0, 0, 0.0)), bs_normal, 15.0, "BS"),
        detector,
    ]
    arm2 = [
        Pass(tr((0, 0, 0.0)), bs_normal, 15.0, "BS"),
        Mirror(tr((0.0, 0.0, 100.0)), r @ np.array([0.0, 0.0, -1.0]), 10.0, "M2"),
        Mirror(tr((0, 0, 0.0)), bs_normal, 15.0, "BS"),
        detector,
    ]
    return [build_path_system(a, source) for a in (arm1, arm2)]


@pytest.mark.parametrize("pose", [rigid(), GENERAL], ids=["identity", "general"])
def test_two_arms_share_the_input_plane_and_the_reference_and_land_on_the_same_bench_plane(pose) -> None:
    delta = 0.123
    p1, p2 = _michelson_arms(pose, delta)
    assert not isinstance(p1, BridgeRejected) and not isinstance(p2, BridgeRejected)
    assert p1.phase_reference.s_mm == pytest.approx(p2.phase_reference.s_mm, abs=1e-11)
    a1, a2 = run_arm(p1, GRID), run_arm(p2, GRID)
    assert not isinstance(a1, BridgeRejected) and not isinstance(a2, BridgeRejected)
    assert a1.cache.plane.s_mm == pytest.approx(a2.cache.plane.s_mm, abs=1e-11)
    assert a1.opl_mm - a2.opl_mm == pytest.approx(2.0 * delta, abs=1e-11)
    assert a2.opl_mm == pytest.approx(50.0 + 100.0 + 100.0 + 50.0, abs=1e-11)
    assert a1.chief_gap_mm <= 1e-9 and a2.chief_gap_mm <= 1e-9
    # both chiefs end on the detector's axis in the bench, whatever the path frames were
    end = (pose @ np.array([0.0, -50.0, 0.0, 1.0]))[:3]
    for arm in (a1, a2):
        m = np.asarray(arm.field.frame.matrix)
        assert np.abs(m[:3, 3] - end).max() <= 1e-9
        assert np.abs(m[:3, 2] - pose[:3, :3] @ np.array([0.0, -1.0, 0.0])).max() <= 1e-9
    # the field values do not care which arm they took: same power, same width
    assert power(a1.field) == pytest.approx(power(a2.field), rel=1e-4)
    assert beam_w(a1.field) == pytest.approx(beam_w(a2.field), rel=1e-4)


def test_replay_lands_on_the_same_bench_plane() -> None:
    p1, _ = _michelson_arms(GENERAL)
    arm = run_arm(p1, GRID)
    assert not isinstance(arm, BridgeRejected)
    again = arm.replay(arm.input[0])
    assert np.array_equal(again.u, arm.field.u)
    assert again.frame == arm.field.frame


def test_no_negative_path_on_any_loadable_test_lens() -> None:
    """No false rejection: every loadable file in tests/data/zmx goes through with its virtual COORDBRK segments."""
    names = sorted(p.name for p in Path(common.ZMX_DIR).glob("*.zmx"))
    loaded = 0
    for name in names:
        res = load_zmx(common.zmx_path(name), glass=default_glass())
        if not res.ok:
            continue
        loaded += 1
        path = build_path_system([whole_file(res.system)], BenchSource(laser(), waist_frame()), OFF)
        if isinstance(path, BridgeRejected):
            assert path.code != "negative_path", (name, path)
    assert loaded >= 15


def test_module_docstring_names_the_public_api() -> None:
    doc = bridge.__doc__
    for name in (
        "build_path_system",
        "run_arm",
        "chief_ray",
        "chief_opl_mm",
        "laser_input",
        "emitter_input",
        "ArmField",
    ):
        assert name in doc


# ---- scene_path: bench_scenes data + arm → elements ---------------------------------------------------------------


def _scene_cases():
    return list(all_cases())


@pytest.mark.parametrize("label,scene", _scene_cases(), ids=[label for label, _ in _scene_cases()])
def test_every_arm_of_every_scene_matches_the_scene_kernel(label: str, scene) -> None:
    """The bridge's chief against the independent ray kernel of ``tests/unit/infra/test_bench_scenes.py``, in the bench:
    hit on the detector, direction, OPL from the source point. Only a decentred ideal lens may be refused before E1g."""
    scene = resolved(scene)
    for arm in scene.arms:
        path = arm_path(scene, arm)
        decentred = label.startswith("E1g-pair") and "L:P" in arm.path
        if decentred:
            assert isinstance(path, BridgeRejected) and path.code == "paraxial_oblique", arm.path
            path = arm_path(scene, arm, BenchOptions(allow_oblique_paraxial=True))
        assert not isinstance(path, BridgeRejected), (arm.path, path)
        chief = chief_ray(path)
        leaf = chief_leaf(scene, arm)
        hit = (path.T_path @ np.array([*chief.pos[-1, 0], 1.0]))[:3]
        assert np.abs(hit - np.asarray(leaf.q)).max() <= 1e-9
        assert np.abs(path.T_path[:3, :3] @ chief.dir[-1, 0] - np.asarray(leaf.d)).max() <= 1e-12
        assert chief_opl_mm(path) == pytest.approx(leaf.opl, abs=1e-9)


def test_kernel_comparison_sees_a_moved_mirror() -> None:
    """Negative control of the test above: one mirror 1 µm off in the bridge only."""
    scene = s_mich_l(1.0)
    arm = scene.arms[0]
    moved_part = replace(scene.part("M1"), position=(0.0, 100.001, 0.0))
    other = replace(scene, parts=tuple(moved_part if p.id == "M1" else p for p in scene.parts))
    path = arm_path(other, arm)
    assert not isinstance(path, BridgeRejected)
    assert abs(chief_opl_mm(path) - chief_leaf(scene, arm).opl) > 1e-3


def test_tokens_become_the_right_elements() -> None:
    """Direction of travel against a part's normal decides a reverse span (bench_scenes module docstring)."""
    s = resolved(s_l())
    elements = arm_elements(s, s.arms[0])  # BS1:T, M_A:R, L1:P, L2:P, BS2:R, D1
    assert [type(e).__name__ for e in elements] == ["Pass", "Mirror", "ZmxSpan", "ZmxSpan", "Mirror", "Detector"]
    assert [e.reverse for e in elements if isinstance(e, ZmxSpan)] == [True, False]  # convex faces toward each other
    flats = resolved(s_l_al())
    assert [e.reverse for e in arm_elements(flats, flats.arms[0]) if isinstance(e, ZmxSpan)] == [False, True]
    ml = resolved(s_ml())
    # BS:R, LA:P, M1:R, LA:P, BS:T, D: forward to the mirror, backward from it
    assert [e.reverse for e in arm_elements(ml, ml.arms[0]) if isinstance(e, ZmxSpan)] == [False, True]
    d = s_d(2.0)
    assert [e.reverse for e in arm_elements(d, d.arms[1]) if isinstance(e, ZmxSpan)] == [
        False,
        True,
    ]  # the plate
    with pytest.raises(ValueError, match="does not fit"):
        arm_elements(s, replace(s.arms[0], path=("M_A:T", "D1")))
    with pytest.raises(ValueError, match="resolve"):
        arm_elements(s_l(), s_l().arms[0])


def test_lens_values_come_from_the_file_at_the_rules_wavelength() -> None:
    """LA1131 nominal f = 49.8 mm, bf = 46.3 mm at 587.6 nm (tests/data/nominal_values.csv); the rule's λ moves them."""
    rule = LensRule(GAP_2EFL, "LA1131.zmx", 0.5876, {})
    values = lens_values(rule)
    assert values.efl_mm == pytest.approx(49.8, rel=5e-3)
    assert values.bfl_mm == pytest.approx(46.3, rel=5e-3)
    assert values.thickness_mm == pytest.approx(5.34)
    assert lens_values(replace(rule, wl_um=0.6328)).bfl_mm == pytest.approx(46.467, abs=2e-3)  # plan iteration 7, S-ML
    assert resolved(s_ml()).part("M1").position[1] == pytest.approx(50.0 + 5.34 + 46.467, abs=2e-3)
    plain = s_mich_l(1.0)
    assert resolved(plain) is plain


def test_s_l_b_chief_is_the_axis_ray_exactly() -> None:
    """Rule 7's addition: without it aiming through the folds left h = 9.6e-10 mm at the collimator (rejected)."""
    scene = resolved(s_l_b())
    arm = scene.arms[0]
    assert "L1:P" in arm.path
    path = arm_path(scene, arm)
    assert not isinstance(path, BridgeRejected), path
    assert path.origin[path.system.stop_index].role == "anchor"
    chief = chief_ray(path)
    collimator = path.surface_index("COL")
    assert chief.pos[collimator, 0][0] == 0.0 and chief.pos[collimator, 0][1] == 0.0


def test_a_stop_on_the_axis_keeps_its_own_aim() -> None:
    """Rule 7 itself: the file's stop stays, on axis too (the addition above needs a stop off the axis)."""
    o = load("landscape")
    src = BenchSource(PointSource(WL, (0.0, 0.0), 1.0, 0.02), frame_at((0, 0, -80.0), x=(1, 0, 0)))
    path = build_path_system([whole_file(o)], src, OFF)
    assert not isinstance(path, BridgeRejected)
    assert path.system.stop_index == o.stop_index and path.origin[1].role == "zmx"


def _gaussian_led_arm(scene, options: BenchOptions):
    path = arm_path(scene, 0, options)
    assert not isinstance(path, BridgeRejected)
    grid = GridSpec(n=256, preview_n=256, n_max=512)
    plane = pipeline(path, grid).input_plane()
    given = emitter_input(path, plane, scene_led(scene, path), scene.source.wl_um, na=path.source.na)
    arm = run_arm(path, grid, input_field=given)
    assert not isinstance(arm, BridgeRejected)
    return path, arm


def test_led_rule6_starts_from_the_1_over_e2_angle_not_from_the_cone() -> None:
    """The pipeline's pilot for a point source is the cone (w = 3θ·r). Rule 6 takes r·tan θ: on S-T the BS (R·cos 45° =
    10.6 mm) is above 5 w = 10.0 and needs no aperture; the cone would put one on it. COL and M1, R = 10 mm, sit at
    r/w = 4.999, so they take one, and it changes nothing (F36: nothing moves at r/w ≥ 5 on a Gaussian beam)."""
    scene = s_t()
    source = scene_source(scene)
    path, on = _gaussian_led_arm(scene, BenchOptions())
    rows = {r.part: r for r in path.extents}
    assert rows["COL"].w_mm == pytest.approx(100.0 * math.tan(scene.source.theta_rad), rel=1e-9)
    assert {r.part for r in path.extents if r.added} == {"COL", "M1"}
    cone = build_path_system(arm_elements(scene, scene.arms[0]), replace(source, emission_half_angle_rad=None))
    assert not isinstance(cone, BridgeRejected)
    assert {r.part for r in cone.extents if r.added} == {"COL", "BS", "M1"}  # negative control
    _, off = _gaussian_led_arm(scene, OFF)
    assert rel_l2(off.field, on.field) <= LIMIT_U


def test_another_wavelength_changes_only_the_media() -> None:
    """``chief_opl_mm(path, wl)`` and ``with_wavelength``: the dense-σ OPL of §3.3, against the kernel's dispersion."""
    scene = s_d(2.0)
    air, plate = arm_path(scene, 0), arm_path(scene, 1)
    assert not isinstance(air, BridgeRejected) and not isinstance(plate, BridgeRejected)
    for wl in (0.50, 0.53, 0.56):
        assert chief_opl_mm(air, wl) == pytest.approx(chief_leaf(scene, scene.arms[0], wl_um=wl).opl, abs=1e-9)
        assert chief_opl_mm(plate, wl) == pytest.approx(chief_leaf(scene, scene.arms[1], wl_um=wl).opl, abs=1e-9)
    assert chief_opl_mm(air, 0.50) == chief_opl_mm(air, 0.56)  # no glass on that arm
    assert chief_opl_mm(plate, 0.50) > chief_opl_mm(plate, 0.56)  # normal dispersion
    other = with_wavelength(plate, 0.50)
    assert other.system is plate.system and other.source.wl_um == 0.50
    assert chief_opl_mm(other) == chief_opl_mm(plate, 0.50)
    assert chief_ray(other).wl_um == 0.50


def _flat_field(n: int, dx: float, amplitude: float = 1.0) -> Field:
    return Field(
        np.full((n, n), amplitude, np.complex64), dx, dx, WL, 1.0, 0.0, "plane", None, None, Frame(as_tuple(np.eye(4)))
    )


@pytest.mark.parametrize("ratio", [1.0 + 1e-8, 1.0 - 1e-8, 1.0 + 1e-5, 1.0 - 1e-5])
def test_the_ac50_estimator_keeps_the_edge_ring_of_a_field_that_fills_its_window(ratio: float) -> None:
    """A pitch ratio just off 1 moves the outermost pixels a hair outside: they are the edge, not zero (2.6 % of the
    L2 norm on LA1131 w0 5, 256²). Either sign. Red before ``resampled``: the floor read 0.024, true 1.3e-12."""
    a, b = _flat_field(64, 0.01), _flat_field(64, 0.01 / ratio)
    assert e1a.intensity_rel_l2_any_grid(a, b) <= 1e-9
    assert e1a.interpolation_floor(a, b) <= 1e-9


def test_the_ac50_estimator_counts_a_smaller_window_as_zero_outside_and_a_scale_error() -> None:
    """Negative controls: the clamp is sub-pixel only, and a real difference still shows."""
    a, small = _flat_field(64, 0.01), _flat_field(32, 0.01)
    assert e1a.intensity_rel_l2_any_grid(a, small) > 0.5
    assert e1a.intensity_rel_l2_any_grid(a, _flat_field(64, 0.01, 1.001)) == pytest.approx(2e-3, rel=0.01)
    assert e1a.edge_over_peak(a) == 1.0


def test_led_scene_runs_and_replays_an_off_axis_emitter_point() -> None:
    """The route p0-samples takes: build on the on-axis point, replay another emitter point on the same input plane."""
    grid = GridSpec(n=256, preview_n=256, n_max=512)
    scene = s_s(d_um=0.0)
    path = arm_path(scene, 0)
    assert not isinstance(path, BridgeRejected)
    led = scene_led(scene, path)
    plane = pipeline(path, grid).input_plane()
    built = emitter_input(path, plane, led, WL_LED, (0.0, 0.0), na=path.source.na)
    arm = run_arm(path, grid, input_field=built)
    assert not isinstance(arm, BridgeRejected)
    assert arm.opl_mm == pytest.approx(chief_leaf(scene, scene.arms[0]).opl, abs=1e-9)
    assert arm.chief_gap_mm <= 1e-9
    moved = emitter_input(path, plane, led, WL_LED, (0.05, 0.0), na=path.source.na)[0]
    again = arm.replay(moved)
    assert again.frame == arm.field.frame
    x = (np.arange(again.u.shape[1]) - again.u.shape[1] // 2) * again.dx
    inten = np.abs(again.u.astype(np.complex128)) ** 2
    walked = abs(float((inten.sum(axis=0) * x).sum() / inten.sum()))
    still = abs(beam_centroid(arm.field))
    # a collimated emitter point walks by a·|1 − L/f| (F41): L = 300 mm after f = 100 mm gives 0.1 mm for a = 0.05 mm
    assert still <= 1e-3
    assert walked == pytest.approx(0.05 * abs(1.0 - 300.0 / 100.0), abs=0.02)


@pytest.mark.parametrize("model", ["ray", "thin", "hybrid"])
def test_every_surface_model_runs_through_an_off_axis_fold(model: str) -> None:
    """E1b's route: an off-axis source on 45° mirrors, a1 and a2 alike, frame on the chief."""
    scene = e1b_parity(3)
    path = arm_path(scene, 0)
    assert not isinstance(path, BridgeRejected)
    arm = run_arm(path, GRID, model)
    assert not isinstance(arm, BridgeRejected)
    assert arm.chief_gap_mm <= 1e-9
    hit = np.asarray(arm.field.frame.matrix)[:3, 3]
    assert hit == pytest.approx(np.asarray(chief_leaf(scene, scene.arms[0]).q), abs=1e-9)


def test_chief_gap_sees_an_oblique_ideal_lens_without_the_patch() -> None:
    """F18: past the threshold the v1.1 operator keeps its frame on the old axis; ``chief_gap_mm`` is the check."""
    path = _ideal((1.0, 0.0, 0.0), options=BenchOptions(extent_apertures=False, allow_oblique_paraxial=True))
    assert not isinstance(path, BridgeRejected)
    arm = run_arm(path, GRID)
    assert not isinstance(arm, BridgeRejected)
    assert arm.chief_gap_mm > 0.1  # f = 100, h = 1, 100 mm after the lens: the chief crosses the axis at 1 mm off


# ---- the three bridge findings of E1h (scripts/bench_p0/results/E1h.json) -----------------------------------------


def _direct_chief(system, source):
    """The chief a direct Session's pipeline takes on the file itself."""
    built = pl._Build(pl.WavePipeline(system, default_glass(), source, GRID), None, False)
    built._prepare()
    return built.chief


def _stop_with_a_decentred_glass_run():
    """LA1131 with no aperture on its stop S1 and a decentred one on S2, the other face of the same glass."""
    la = load("LA1131")
    decentred = Aperture("circ", 0.0, 5.0, 5.0, 0.5, 0.0, False)
    surfaces = list(la.surfaces)
    surfaces[1] = replace(surfaces[1], apertures=(), semi_diameter_auto=True)
    surfaces[2] = replace(surfaces[2], apertures=(decentred,), semi_diameter_auto=True)
    source = PointSource(WL, (0.0, 1.0), 100.0, 0.05)
    bench = BenchSource(replace(source, distance_mm=1.0), frame_at((0, 0, -100.0), x=(1, 0, 0)))
    return replace(la, surfaces=tuple(surfaces)), source, bench, decentred


def test_rule6_on_a_stop_without_an_aperture_leaves_the_aim_target_alone() -> None:
    """E1h: rule 6's decentred aperture became the stop's first, so the chief moved 0.50 mm off a direct Session's."""
    system, source, bench, decentred = _stop_with_a_decentred_glass_run()
    direct = _direct_chief(system, source)
    assert np.abs(direct.pos[1, 0][:2]).max() <= 1e-9  # a Session aims at the vertex
    path = build_path_system([whole_file(system)], bench, BenchOptions())
    assert not isinstance(path, BridgeRejected)
    stop = path.system.surfaces[path.system.stop_index]
    assert stop.apertures, "rule 6 must still clip this stop"
    assert np.nanmax(np.abs(chief_ray(path).pos[1:] - direct.pos[1:])) <= 1e-9
    # the physical extent still clips where it is: centred on x = 0.5, radius 5
    passed = aperture_pass(stop, np.array([5.4, -4.4, -4.6, 5.6]), np.zeros(4))
    assert passed.tolist() == [True, True, False, False]
    # negative control: that aperture first is the defect, and the comparison sees it
    wrong = replace(stop, apertures=(decentred,))
    surfaces = tuple(wrong if s.index == stop.index else s for s in path.system.surfaces)
    moved = chief_ray(replace(path, system=replace(path.system, surfaces=surfaces)))
    assert np.abs(moved.pos[1, 0] - direct.pos[1, 0]).max() == pytest.approx(0.5, abs=1e-6)


def test_rule6_keeps_a_stop_with_its_own_aperture_as_the_file_wrote_it() -> None:
    """No placeholder where none is needed: a centred extent, or an aperture the file already has."""
    plain = build_path_system([whole_file(load("plate_coordbrk20"))], BenchSource(laser(9.0), waist_frame()))
    assert not isinstance(plain, BridgeRejected)
    assert [len(s.apertures) for s in plain.system.surfaces if s.is_stop] == [1]
    la = load("LA1131")
    own = build_path_system([whole_file(la)], BenchSource(laser(5.0), waist_frame()))
    assert not isinstance(own, BridgeRejected)
    assert own.system.surfaces[1].apertures == la.surfaces[1].apertures


def _fan_spread(path: PathSystem, wl_um: float) -> float:
    fan = build_side_view(path.system, path.glass, wl_um, 3, source=path.source).ray_paths
    return float(np.max(np.ptp(fan[:, -1], axis=0)))


def test_an_anchor_stop_carries_a_point_sources_beam_size() -> None:
    """E1h: enpd None and no semi-diameter gave the side view's fan a radius of 0 (rule 7's second clause)."""
    source = BenchSource(PointSource(WL, (0.0, 1.0), 1.0, 0.05), frame_at((0, 0, -50.0), x=(1, 0, 0)))
    elements = [Mirror((0.0, 0.0, 0.0), (0.0, 1.0, -1.0), None, "M"), Detector((0.0, 50.0, 0.0), (0.0, -1.0, 0.0))]
    path = build_path_system(elements, source, OFF)
    assert not isinstance(path, BridgeRejected)
    assert path.origin[path.system.stop_index].role == "anchor"
    assert path.system.surfaces[path.system.stop_index].semi_diameter == 0.0
    diameter = 2.0 * 50.0 * math.tan(math.asin(0.05))
    assert path.system.enpd_mm == pytest.approx(diameter)
    # the fan leaves the emitter and is ±FAN_FILL·a at the anchor, 50 mm on: twice that at the detector, 100 mm on.
    # The emitter sits 1 mm off the axis, so the fan is not quite symmetric about it (rel 2e-4)
    assert _fan_spread(path, WL) == pytest.approx(2.0 * FAN_FILL * diameter, rel=1e-3)


def test_the_s_l_b_arm_with_the_anchor_stop_has_its_beam_size_too() -> None:
    """The arm E1h named. With the LED's 1/e² half angle known, the beam is that one, as in rule 6."""
    scene = resolved(s_l_b())
    path = arm_path(scene, 0)
    assert not isinstance(path, BridgeRejected)
    assert path.origin[path.system.stop_index].role == "anchor"
    theta = scene.source.theta_rad
    assert path.system.enpd_mm == pytest.approx(2.0 * 100.0 * math.tan(theta))
    assert _fan_spread(path, scene.source.wl_um) > 0.1


def _no_stop_file_with_a_decentred_first_surface():
    lens = load("landscape").surfaces[2]
    decentre = ((1, 1.5), (2, -0.7), (3, 0.0), (4, 0.0), (5, 0.0), (6, 0.0))
    return build_system(
        [
            make_surface(0, thickness=80.0),
            make_surface(1, "COORDBRK", parm=decentre, thickness=5.0),
            make_surface(2, curv=lens.curv, thickness=lens.thickness, glass_name=lens.glass_name),
            make_surface(3, thickness=90.0),
            make_surface(4),
        ],
        enpd_mm=6.0,
        wavelengths_um=(WL,),
    )


def test_a_file_without_a_stop_aims_where_a_session_aims() -> None:
    """E1h: stop_index is 1 with no STOP keyword, so a Session aims at SURF 1's frame; an anchor on the source axis
    landed 1.76 mm away."""
    system = _no_stop_file_with_a_decentred_first_surface()
    assert not any(s.is_stop for s in system.surfaces) and system.stop_index == 1
    source = PointSource(WL, (0.0, 10.0), 80.0, 0.02)
    direct = _direct_chief(system, source)
    bench = BenchSource(replace(source, distance_mm=1.0), frame_at((0, 0, -80.0), x=(1, 0, 0)))
    path = build_path_system([whole_file(system)], bench, OFF)
    assert not isinstance(path, BridgeRejected)
    assert [o.role for o in path.origin][:2] == ["object", "zmx"] and path.system.stop_index == 1
    assert np.nanmax(np.abs(chief_ray(path).pos[1:] - direct.pos[1:])) <= 1e-9
    # negative control: the anchor rule, as a file further down a path still gets it, misses by E1h's 1.76 mm
    anchored = build_path_system([Pass((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None, "P"), whole_file(system)], bench, OFF)
    assert not isinstance(anchored, BridgeRejected)
    assert anchored.origin[anchored.system.stop_index].role == "anchor"
    chief = chief_ray(anchored)
    misses = [np.linalg.norm(chief.pos[anchored.surface_index("", k), 0] - direct.pos[k, 0]) for k in range(1, 5)]
    assert max(misses) == pytest.approx(1.757, abs=2e-3)


def test_a_flagged_stop_further_down_still_wins_over_the_files_implicit_one() -> None:
    """Rule 7's order: the implicit stop is only for a path with no ``is_stop`` at all."""
    first = _no_stop_file_with_a_decentred_first_surface()
    second = load("plate")
    path = build_path_system(
        [
            ZmxSpan(first, rigid(), "A"),
            ZmxSpan(second, rigid(t=(0.0, 0.0, 200.0)), "B"),
            Detector((0, 0, 400.0), (0, 0, 1.0)),
        ],
        BenchSource(laser(), waist_frame()),
        OFF,
    )
    assert not isinstance(path, BridgeRejected)
    assert path.origin[path.system.stop_index].part == "B"
    assert sum(s.is_stop for s in path.system.surfaces) == 1


# ---- AC-50b on one pitch (p0-v-bridge R1) ---------------------------------------------------------------------------


def test_ac50_one_pitch_takes_the_grid_out_of_a_hard_clip() -> None:
    """The verifier's refuting case at its own 256²: on two pitches 45-089 w0 1.1 reads far above the old bound; on one
    pitch it does not, and the analysis route is still v1.1 from the first operator on, bit for bit. At 128² the same
    case reads 8.6e-6 on two pitches, which is the discontinuity itself, so this test does not shrink the grid."""
    row = e1a.ac50_case("45-089", 1.1, -20.0, "256")
    assert row["worst_i_rel_l2"] > 1e-4  # the different-pitch value stays on record
    assert row["one_pitch_i_rel_l2"] < row["worst_i_rel_l2"] / 10.0
    assert row["one_pitch_other_grid_planes"] == 0
    assert row["first_op_inside_rayleigh"] is True
    assert row["analysis_moved_from_first_op"] == 0.0
    assert row["one_pitch_vs_v11"] < row["worst_i_rel_l2"] / 10.0


def test_ac50_one_pitch_says_when_it_cannot_hold(monkeypatch) -> None:
    """A lens outside the source's Rayleigh range: B's first gap has a Fresnel leg with its own pitch, so ``dx_mm`` does
    not reach the first operator and the row says so instead of claiming one pitch."""
    monkeypatch.setitem(e1a.GRIDS, "256", GridSpec(n=128, preview_n=128, n_max=256))
    row = e1a.ac50_case("LA1131", 0.3, -1000.0, "256")
    assert row["first_op_inside_rayleigh"] is False
    assert row["one_pitch_other_grid_planes"] > 0
    assert row["b_first_op_pitch_rel"] > 0.1


def test_ac50_controls_catch_what_they_plant(monkeypatch) -> None:
    """An amplitude error reads 2e-3, and a 0.1 % larger aperture is above the constant the table would propose."""
    monkeypatch.setitem(e1a.GRIDS, "256", GridSpec(n=128, preview_n=128, n_max=256))
    amplitude, aperture = e1a.ac50_planted()
    assert amplitude == pytest.approx(2e-3, rel=0.05)
    assert aperture > 1e-4


def test_ac50_only_rewrites_that_section_and_nothing_else(tmp_path, monkeypatch) -> None:
    """``--ac50-only`` through the real ``write_result``: the other criteria, controls, notes and params stay, the old
    AC-50 proposals, controls, notes and range key go, and the result says which commit measured what."""
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("OPTRAY_BENCH_QUICK", "1")
    monkeypatch.setitem(e1a.GRIDS, "256", GridSpec(n=64, preview_n=64, n_max=128))
    kept = common.Criterion("복소 u rel L2", 1e-7, 1e-6, "<=", case="c", note="n")
    other = {"name": "기하 대조", "expected": "e", "observed": "o", "ok": True}
    common.write_result(
        "E1a",
        "미완료",
        "기하 통과, AC-50b 후보 측정 3.85e-04",
        [kept],
        proposals={"ac50.max_rel_l2_bridge": 5.8e-4, "ac50.max_rel_l2_bridge_without_hard_clip": 3.9e-5},
        negative_controls=[other, {**other, "name": "AC-50 추정기: 옛 값"}],
        checked_range={"grid": ["256"], "ac50_waist_mm": [0.0]},
        params={"copy": [1], "ac50": [{"old": True}]},
        notes_ko=[
            "AC-50b 최악은 옛 값",
            "격자가 다른 평면의 옛 설명",
            "규칙 7. 계획 문구와 다르므로 lead 확인 필요.",
            "다른 기록",
        ],
    )
    gating = common.read_result("E1a")["env"]["git_commit"]
    review = [{"waist": -100.0, "s": 25.0, "with_ratio_factor": 4e-4, "without_factor": 2e-5}]

    e1a.ac50_only(lambda group, params, fn: {"rows": review} if group == "ac50_review" else fn(), "abc1234def")

    out = common.read_result("E1a")
    assert out["verdict"] == "미완료"
    assert out["criteria"] == [kept.to_dict()]
    assert out["summary_ko"].startswith("기하 통과, AC-50b 한 간격 측정 ")
    names = [c["name"] for c in out["negative_controls"]]
    assert names[0] == "기하 대조" and "AC-50 추정기: 옛 값" not in names and len(names) == 5
    assert "ac50_waist_mm" not in out["checked_range"] and out["checked_range"]["grid"] == ["256"]
    assert out["params"]["copy"] == [1] and out["params"]["gating_from_commit"] == gating
    assert {"old": True} not in out["params"]["ac50"]
    assert "ac50.max_rel_l2_bridge_without_hard_clip" not in out["proposals"]
    assert out["proposals"]["ac50.max_rel_l2_bridge"] < 5.8e-4
    assert out["proposals"]["ac50.max_rel_l2_bridge_table"] == [
        ["LA1131", 1.0, -10.0, 256],
        ["LA1131", 1.0, -100.0, 256],
    ]
    notes = out["notes_ko"]
    assert "다른 기록" in notes and "AC-50b 최악은 옛 값" not in notes and "격자가 다른 평면의 옛 설명" not in notes
    assert f"규칙 7. {e1a.RULE7_DECISION}" in notes
    assert f"AC-50b 절만 abc1234에서 다시 쟀다. 나머지 수치는 {gating[:7]}의 측정값이다." in notes
