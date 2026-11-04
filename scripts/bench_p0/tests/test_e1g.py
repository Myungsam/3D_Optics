"""Tests of proto/paraxial_patch.py and e1_g_ideal_lens.py (lane sheet row p0-e1g, plan lines 196-203, 403, 806).

Run: ``uv run pytest scripts/bench_p0/tests/test_e1g.py -n 1``. Every test restores the patch state it found. Nothing
here asserts on wall-clock speed.
"""

from __future__ import annotations

import math
from dataclasses import replace

import e1_g_ideal_lens as e1g
import numpy as np
import pytest
from proto import paraxial_patch

import optray.wave.pipeline as pipeline
from optray.contracts.optics_types import Frame, RayBundle
from optray.contracts.wave_types import Field, PilotState
from optray.contracts.zmx_types import Aperture
from optray.geometry.frames import surface_frames
from optray.optics.paraxial_element import _aperture_mask
from optray.trace.tracer import trace
from tests.data.bench_scenes import E1G_IDEAL_LENS, e1g_pair

GRID = e1g.COARSE_GRID
PLANES = 9


@pytest.fixture(autouse=True)
def _patch_on():
    with paraxial_patch.patched(True):
        yield


def test_install_is_idempotent_and_uninstall_restores_the_method() -> None:
    original = paraxial_patch._ORIGINAL
    paraxial_patch.uninstall()
    assert pipeline._Build._operator is original and not paraxial_patch.is_installed()
    paraxial_patch.install()
    paraxial_patch.install()
    assert paraxial_patch.is_installed()
    with paraxial_patch.patched(False):
        assert pipeline._Build._operator is original
    assert paraxial_patch.is_installed()


@pytest.mark.parametrize("name", list(e1g.BIT_SCENES))
def test_on_axis_stays_bit_identical(name: str) -> None:
    run = e1g.BIT_SCENES[name]
    with paraxial_patch.patched(False):
        old = run()
    assert old == run()


def test_bit_identity_can_fail() -> None:
    """The comparison itself sees a one-pixel change of a field and a changed frame."""
    scene = e1g.lens_scene("off", "t", (1.0, 0.0))
    _, cache = e1g.build(scene, 1.0, GRID)
    field = cache.at(50.0)
    moved = replace(field, u=np.roll(np.asarray(field.u), 1, axis=1))
    assert e1g._field_bits(moved) != e1g._field_bits(field)
    with paraxial_patch.patched(False):
        _, v11 = e1g.build(scene, 1.0, GRID)
    assert e1g.cache_bits(v11, (50.0,)) != e1g.cache_bits(cache, (50.0,))


def test_thresholds_pick_the_path_and_the_new_path_is_continuous() -> None:
    rows = {row["name"]: row for row in e1g.threshold_cases()}
    for below in ("h 아래", "θ 아래"):
        assert rows[below]["old_path"] and rows[below]["bit_equal"] and rows[below]["frame_diff"] == 0.0
    for above in ("h 위", "θ 위"):
        assert not rows[above]["old_path"]
        assert rows[above]["rel_l2"] <= 1e-5
    assert rows["h 위"]["frame_diff"] > 0.0


def test_a_converging_lens_focuses_at_plus_f_on_both_paths() -> None:
    """Preamble rule: the D18 sign. Against the moments directly: the beam is narrowest 100 mm behind the lens, and a
    diverging lens only grows."""
    for h in (0.0, 1.0):
        scene = e1g.lens_scene("sign", "t", (h, 0.0))
        b, cache = e1g.build(scene, 1.0, GRID)
        lo, hi = b.labels[scene.k], b.labels[scene.k + 1]
        span = b.paths[scene.k + 1] - b.paths[scene.k]
        sizes = {d: e1g.moments(cache.at(lo + d * (hi - lo) / span))["sxx"] for d in (50.0, 100.0, 150.0)}
        assert sizes[100.0] < 0.01 * min(sizes[50.0], sizes[150.0])
        flipped = e1g.lens_scene("sign", "t", (h, 0.0), f=-100.0)
        b, cache = e1g.build(flipped, 1.0, GRID)
        lo, hi = b.labels[flipped.k], b.labels[flipped.k + 1]
        span = b.paths[flipped.k + 1] - b.paths[flipped.k]
        grown = [e1g.moments(cache.at(lo + d * (hi - lo) / span))["sxx"] for d in (50.0, 100.0, 150.0)]
        assert grown[0] < grown[1] < grown[2]


@pytest.mark.parametrize(
    ("h", "tilt"),
    [((0.1, 0.0), (0.0, 0.0)), ((5.0, 0.0), (0.0, 0.0)), ((0.0, 0.0), (0.0, 20.0)), ((5.0, 0.0), (0.0, 10.0)),
     ((3.0, 3.0), (10.0, 5.0)), ((10.0, 0.0), (0.0, 20.0))],
)  # fmt: skip
def test_curvature_block_is_stigmatic_and_c_alone_is_not(h, tilt) -> None:
    """C·A⁻¹ = −(cos θ′/f)·I for any h and θ. C alone is astigmatic when A ≠ I in-plane relative to out-of-plane."""
    scene = e1g.lens_scene("block", "t", h, tilt)
    b, _ = e1g.build(scene, 1.0, GRID)
    chief = paraxial_patch.chief_at_surface(b.free, b.chief, scene.k, e1g.WL_UM, e1g.glass())
    a, c = chief.block[:2, :2], chief.block[2:, :2]
    expected = -math.cos(scene.theta_out) / e1g.F_MM * np.eye(2)
    assert np.max(np.abs(c @ np.linalg.inv(a) - expected)) <= 1e-9 * abs(expected[0, 0])
    if tilt == (0.0, 0.0) and h == (5.0, 0.0):
        assert np.max(np.abs(c - expected)) > 1e-3 * abs(expected[0, 0])  # the F34 defect, C alone


@pytest.mark.parametrize("scene", [*e1g.plan_scenes(), *e1g.extra_scenes()], ids=lambda s: s.name)
def test_expected_chief_formulas_match_the_tracer(scene: e1g.Scene) -> None:
    """The formulas of ``_scene`` and the tracer agree, so a criterion against them can only fail on the wave."""
    rays = RayBundle(np.array([[0.0, 0.0, -10.0]]), np.array([[0.0, 0.0, 1.0]]), e1g.WL_UM)
    res = trace(scene.system, rays, e1g.glass())
    assert np.max(np.abs(res.pos[scene.k, 0] - scene.hit)) <= 1e-11
    assert np.max(np.abs(res.dir[scene.k - 1, 0] - scene.d_in)) <= 1e-12
    assert np.max(np.abs(res.dir[scene.k, 0] - scene.d_out)) <= 1e-12
    m = np.asarray(surface_frames(scene.system)[scene.k].matrix)
    assert np.max(np.abs(m[:3, 2] - scene.axis)) <= 1e-12


@pytest.mark.parametrize(
    ("scene", "focus"),
    [
        (e1g.lens_scene("t", "t", tilt_deg=(0.0, 5.0)), 100.38),
        (e1g.lens_scene("t", "t", tilt_deg=(0.0, 10.0)), 101.54),
        (e1g.lens_scene("t", "t", tilt_deg=(0.0, 20.0)), 106.42),
        (e1g.lens_scene("t", "t", (5.0, 0.0), (0.0, 10.0)), 102.529),
        (e1g.lens_scene("t", "t", (-5.0, 0.0), (0.0, 10.0)), 100.794),
        (e1g.mirror_scene("t", "t", 5.0), 100.245),
        (e1g.mirror_scene("t", "t", 10.0), 100.990),
    ],
    ids=["θ5", "θ10", "θ20", "h5θ10", "same sign", "mirror 5", "mirror 10"],
)
def test_focus_references_are_the_numbers_of_the_plan(scene: e1g.Scene, focus: float) -> None:
    assert scene.focus_mm == pytest.approx(focus, abs=5e-3)


def test_parallel_rays_meet_at_the_reference() -> None:
    """The authority: h = 5, θ = 10°. A wrong distance gives a real spot, so the check can fail."""
    scene = e1g.lens_scene("rays", "t", (5.0, 0.0), (0.0, 10.0))
    p, d, weight = e1g.ray_fan(scene, 1.0, 0.0)
    at_focus = e1g.ray_focus(scene, p, d, weight, scene.focus_mm)
    assert at_focus["spot_mm"] <= 1e-11
    assert max(abs(at_focus["min"]), abs(at_focus["max"])) <= 1e-10
    off = e1g.ray_focus(scene, p, d, weight, e1g.F_MM / math.cos(scene.theta_in))
    assert off["spot_mm"] > 1e-3
    assert off["min"] == pytest.approx(scene.focus_mm - e1g.F_MM / math.cos(scene.theta_in), abs=1e-8)


def test_frame_follows_the_chief_and_the_operator_keeps_the_grid() -> None:
    scene = e1g.lens_scene("frame", "t", (5.0, 0.0), (0.0, 10.0))
    b, cache = e1g.build(scene, 1.0, GRID)
    after = cache.at(b.labels[scene.k])
    before = cache.at(b.labels[scene.k] - 1e-3)
    frame = np.asarray(after.frame.matrix)
    assert np.max(np.abs(frame[:3, 2] - scene.d_out)) <= 1e-12
    assert np.max(np.abs(frame[:3, 3] - scene.hit)) <= 1e-11
    assert np.cross(frame[:3, 0], frame[:3, 1]) @ scene.d_out == pytest.approx(1.0)
    assert after.dx == pytest.approx(before.dx, rel=1e-6)  # the same pitch; the Fresnel leg may pad the window
    assert after.representation == "sphere_quad"
    with paraxial_patch.patched(False):
        b_old, cache_old = e1g.build(scene, 1.0, GRID)
        old = np.asarray(cache_old.at(b_old.labels[scene.k]).frame.matrix)
    assert np.linalg.norm(old[:3, 2] - scene.d_out) > 0.01  # v1.1 keeps the incoming frame


def _operator_on(scene: e1g.Scene, w: float) -> tuple[Field, PilotState, paraxial_patch.ChiefAtSurface]:
    b, cache = e1g.build(scene, w, GRID)
    s = b.labels[scene.k] - 1e-3
    chief = paraxial_patch.chief_at_surface(b.free, b.chief, scene.k, e1g.WL_UM, e1g.glass())
    return cache.at(s), cache.pilot_at(s), chief


@pytest.mark.parametrize(("h", "tilt"), [(5.0, 0.0), (1.0, 10.0), (3.0, 20.0)])
def test_aperture_is_a_disc_about_the_vertex_on_the_lens_plane(h: float, tilt: float) -> None:
    """Row (v): the mask as a map. On the input plane the disc about the vertex is an ellipse centred at −h·cos θ."""
    w, r = 2.0, 4.0
    scene = e1g.lens_scene("mask", "t", (h, 0.0), (0.0, tilt), aperture=r)
    field, pilot, chief = _operator_on(scene, w)
    out = paraxial_patch.operator(scene.system.surfaces[scene.k], chief)(field, pilot)
    x, y = e1g.plane_xy(field)
    cos_t = math.cos(math.radians(tilt))
    lit = np.abs(field.u) > 1e-3 * np.abs(field.u).max()
    ratio = np.abs(out.field.u[lit]) / np.abs(field.u[lit])
    radius = np.hypot(np.broadcast_to(h + x / cos_t, lit.shape), np.broadcast_to(y, lit.shape))[lit]
    edge = 1.5 * field.dx / cos_t
    assert np.max(np.abs(ratio[radius < r - edge] - 1.0)) <= 1e-6
    assert np.max(ratio[radius > r + edge]) == 0.0
    centred = _aperture_mask(Aperture("circ", 0.0, r, r, 0.0, 0.0, False), x, y, field.dx, field.dy)
    assert np.any(np.abs(centred[lit] - ratio) > 0.5)  # v1.1's field-centred mask is another map


@pytest.mark.parametrize(
    ("w", "h", "kept"),
    [(1.0, 1.0, 0.9659), (2.0, 1.0, 0.9971), (2.0, 5.0, 0.1329)],
)
def test_clip_reference_against_a_dense_grid_and_the_scene_table(w: float, h: float, kept: float) -> None:
    ref = e1g.clip_reference(w, h, 0.0, 2.0 * w)
    assert ref["kept"] == pytest.approx(kept, abs=1e-4)
    g = np.linspace(-5.0 * w, 5.0 * w, 1601)
    x, y = np.meshgrid(g, g)
    weight = np.exp(-2.0 * (x * x + y * y) / (w * w)) * ((x + h) ** 2 + y * y <= (2.0 * w) ** 2)
    density = 2.0 / (math.pi * w * w) * (g[1] - g[0]) ** 2
    assert float(weight.sum()) * density == pytest.approx(ref["kept"], abs=2e-3)
    assert float((weight * x).sum() / weight.sum()) == pytest.approx(ref["centroid_mm"], abs=2e-2)


def test_aperture_case_passes_and_v11_fails() -> None:
    row = e1g.aperture_case(2.0, 5.0, 0.0, e1g.FULL_GRID)
    assert row["kept_rel"] <= e1g.MAX_CLIP_REL and row["lost_rel"] <= e1g.MAX_CLIP_REL
    with paraxial_patch.patched(False):
        v11 = e1g.aperture_case(2.0, 5.0, 0.0, e1g.FULL_GRID)
    assert v11["kept_rel"] > e1g.MAX_CLIP_REL


def test_warnings_fire_and_stay_silent() -> None:
    def codes(*args, **kwargs) -> set[str]:
        scene = e1g.lens_scene("warn", "t", *args, **kwargs)
        return {code for code, _ in e1g.build(scene, 1.0, GRID)[1].warnings}

    assert codes((5.0, 0.0)) == {"paraxial_oblique", "paraxial_large_h"}  # 1.25e-3; 7.8e-5 mm against 2e-5 mm
    assert codes((3.0, 0.0)) == set()  # 4.5e-4; 1.0e-5 mm
    assert codes((0.0, 0.0), (0.0, 10.0)) == set()  # a tilted lens alone has cos θ′ = cos θ
    assert codes((1.0, 0.0), (0.0, 10.0)) == {"paraxial_oblique"}
    assert "paraxial_large_h" not in codes((5.0, 0.0), f=1000.0)  # 7.8e-8 mm


def test_replay_warning_limit_ii() -> None:
    silent, loud = e1g.replay_warning_check(6e-3), e1g.replay_warning_check(16e-3)
    for path in ("옛 경로", "새 경로"):
        assert "paraxial_oblique" not in silent[path]
        assert "paraxial_oblique" in loud[path]
        assert "paraxial_oblique" not in loud[path + " 빌드"]


def test_old_path_warning_does_not_touch_the_field() -> None:
    """The wrapper adds a warning on a tilted input, the field stays v1.1's."""
    scene = e1g.lens_scene("wrap", "t")
    system = scene.system
    _, field, pilot = e1g._input_field(system, 2.0, -10.0, e1g.WARN_GRID)
    x, _ = e1g.plane_xy(field)
    tilted = replace(field, u=(field.u * np.exp(-1j * e1g.K0 * 16e-3 * x)).astype(np.complex64))
    surface = system.surfaces[scene.k]
    with_warning = paraxial_patch.operator(surface)(tilted, pilot)
    plain = paraxial_patch.paraxial_element.operator(surface)(tilted, pilot)
    assert with_warning.field.u.tobytes() == plain.field.u.tobytes()
    assert [code for code, _ in with_warning.warnings] == ["paraxial_oblique"]
    assert not plain.warnings
    assert paraxial_patch.residual_tilt_rad(tilted) == pytest.approx(16e-3, rel=1e-3)


def test_replay_of_the_build_input_equals_at_on_the_new_path() -> None:
    scene = e1g.lens_scene("replay", "t", (5.0, 0.0), (0.0, 10.0))
    source, field, pilot = e1g._input_field(scene.system, 1.0, -10.0, GRID)
    cache = pipeline.WavePipeline(scene.system, e1g.glass(), source, GRID, input_field=(field, pilot)).build_cache()
    s = scene.path_in + 50.0
    assert cache.replay(field, s).u.tobytes() == cache.at(s).u.tobytes()


def test_row_iii_passes_and_the_controls_fail_the_same_estimators() -> None:
    """The F34 case: the model within the plan's limits; C alone and v1.1 outside them."""
    scene = e1g.lens_scene("(iii)", "iii", (5.0, 0.0), (0.0, 10.0))
    good = e1g.scan(scene, 1.0, GRID, PLANES)
    assert good["focus_ref_mm"] == pytest.approx(102.529, abs=1e-3)
    assert good["focus_err_mm"] <= good["focus_limit_mm"]
    assert good["xy_diff_mm"] <= good["xy_limit_mm"]
    assert good["centroid_px"] <= e1g.MAX_CENTROID_PX
    assert good["direction"] <= e1g.MAX_DIRECTION
    assert good["rms_waves"] <= e1g.MAX_RMS_WAVES
    assert good["origin_mm"] <= 1e-11
    with paraxial_patch.variant(curvature="c"):
        c_only = e1g.scan(scene, 1.0, GRID, PLANES)
    assert c_only["xy_diff_mm"] > c_only["xy_limit_mm"]
    with paraxial_patch.patched(False):
        v11 = e1g.scan(scene, 1.0, GRID, PLANES)
    assert v11["direction"] > e1g.MAX_DIRECTION
    assert v11["centroid_px"] > e1g.MAX_CENTROID_PX
    assert v11["focus_err_mm"] > v11["focus_limit_mm"]


def test_mirror_before_the_lens_stays_on_the_chief() -> None:
    row = e1g.scan(e1g.mirror_scene("(iv)", "iv", 10.0), 1.0, GRID, PLANES)
    assert row["h_mm"] == pytest.approx(20.0 * math.tan(math.radians(10.0)))
    assert row["focus_err_mm"] <= row["focus_limit_mm"]
    assert row["xy_diff_mm"] <= row["xy_limit_mm"]
    assert row["direction"] <= e1g.MAX_DIRECTION
    assert row["centroid_px"] <= e1g.MAX_CENTROID_PX


def test_light_along_minus_z_is_handled_as_the_ray_model_says() -> None:
    row = e1g.scan(e1g.mirror_minus_z_scene("−z", 10.0), 1.0, GRID, PLANES)
    assert row["focus_err_mm"] <= row["focus_limit_mm"]
    assert row["direction"] <= e1g.MAX_DIRECTION


def test_focus_estimator_finds_a_planted_astigmatism() -> None:
    offsets = np.linspace(-4.0, 4.0, 17)
    zr, w0_sq = 2.0, 4e-4
    sxx = 0.25 * w0_sq * (1.0 + ((offsets - 0.3) / zr) ** 2)
    syy = 0.25 * w0_sq * (1.0 + ((offsets + 0.2) / zr) ** 2)
    v = e1g.focus_vertices(offsets, sxx, syy, np.zeros_like(sxx))
    assert v["x"] == pytest.approx(0.3, abs=1e-9)
    assert v["y"] == pytest.approx(-0.2, abs=1e-9)
    assert v["max"] - v["min"] == pytest.approx(0.5, abs=1e-9)
    assert v["w0_min"] == pytest.approx(math.sqrt(w0_sq), rel=1e-9)


def test_four_step_recovers_a_planted_phase_and_v() -> None:
    amp = np.array([1.0, 0.5, 2.0])
    phase = np.array([0.3, -2.0, 3.0])
    ua = np.ones(3, dtype=np.complex128)
    ub = amp * np.exp(1j * phase)
    got_phase, got_v = e1g.four_step(ua, ub)
    assert got_phase == pytest.approx(phase, abs=1e-12)
    assert got_v == pytest.approx(2.0 * amp / (1.0 + amp * amp), abs=1e-12)


def _synthetic(representation: str, tilt_mrad: float = 0.0) -> Field:
    """A Gaussian with radius of curvature 500 mm in a frame tilted about y, on a known plane."""
    n, half, w = 256, 4.0, 1.0
    dx = 2.0 * half / n
    axis = (np.arange(n) - n // 2) * dx
    x, y = np.meshgrid(axis, axis)
    q = 1.0 / (1.0 / 500.0 - 1j * e1g.WL_MM / (math.pi * w * w))
    u = np.exp(-0.5j * e1g.K0 * (x * x + y * y) / q)
    t = tilt_mrad * 1e-3
    m = ((math.cos(t), 0.0, math.sin(t), 0.0), (0.0, 1.0, 0.0, 0.0), (-math.sin(t), 0.0, math.cos(t), 0.0))
    frame = Frame((*m, (0.0, 0.0, 0.0, 1.0)))
    if representation == "plane":
        return Field(u.astype(np.complex64), dx, dx, e1g.WL_UM, 1.0, 0.0, "plane", None, None, frame)
    ref = np.eye(2, dtype=np.complex128) * q
    amp = np.exp(0.5 * e1g.K0 * (x * x + y * y) * (1.0 / q).imag)
    return Field(amp.astype(np.complex64), dx, dx, e1g.WL_UM, 1.0, 0.0, "sphere_quad", ref, None, frame)


def test_detector_evaluation_is_the_same_wave_in_either_representation() -> None:
    """On the field's own plane and off it (a tilted frame): §3.3's plane and sphere_quad branches give the same U. The
    OPL enters with −k0, and a wrong reference sign would show here."""
    axis = np.linspace(-2.0, 2.0, 41)
    x, y = np.meshgrid(axis, axis)
    points = np.stack([x, y, np.zeros_like(x)], axis=-1)
    plane, quad = _synthetic("plane"), _synthetic("sphere_quad")
    a, b = e1g.arm_on_detector(plane, 0.25, points), e1g.arm_on_detector(quad, 0.25, points)
    lit = np.abs(a) > 1e-2
    assert np.max(np.abs(a[lit] - b[lit])) <= 1e-3
    q = 1.0 / (1.0 / 500.0 - 1j * e1g.WL_MM / math.pi)
    exact = np.exp(-0.5j * e1g.K0 * (x * x + y * y) / q) * np.exp(-1j * e1g.K0 * 0.25)
    assert np.max(np.abs(b[lit] - exact[lit])) <= 1e-3
    wrong = np.exp(+0.5j * e1g.K0 * (x * x + y * y) / np.conj(q)) * np.exp(-1j * e1g.K0 * 0.25)
    assert np.max(np.abs(b[lit] - wrong[lit])) > 0.5
    tilted = e1g.arm_on_detector(_synthetic("sphere_quad", 2.0), 0.0, points)
    carrier = np.exp(-1j * e1g.K0 * math.sin(2e-3) * x)  # the tilted frame's ζ = x·sin t on these points
    exact_tilted = np.exp(-0.5j * e1g.K0 * (x * x + y * y) / q) * carrier
    assert np.max(np.abs(tilted[lit] - exact_tilted[lit])) <= 5e-3


def test_pair_reference_matches_the_angular_spectrum() -> None:
    row = e1g.pair_reference_check(5.0)
    assert row["rms_rad"] <= 1e-3
    assert row["v_pixel_err"] <= 1e-3


def test_pair_phase_passes_and_the_controls_fail() -> None:
    limit = 2.0 * math.pi * e1g.MAX_RMS_WAVES
    good = e1g.pair_case(5.0, e1g.PAIR_GRID)
    assert good["rms_rad"] <= limit
    assert good["v_area_err"] <= e1g.MAX_V and good["v_pixel_err"] <= e1g.MAX_V
    assert good["px_per_fringe_detector"] >= e1g.MIN_PX_PER_FRINGE
    assert good["chief_x_mm"] == pytest.approx(0.5, abs=1e-6)
    assert good["direction_x"] == pytest.approx(5e-3, rel=1e-4)
    with paraxial_patch.patched(False):
        v11 = e1g.pair_case(5.0, e1g.PAIR_GRID)
    assert v11["rms_rad"] > limit and v11["v_pixel_err"] > e1g.MAX_V
    without = e1g.pair_case(1.0, e1g.PAIR_GRID, chief_piston=False)
    assert without["rms_rad"] > limit


def test_pair_through_the_bridge_is_the_same_wave() -> None:
    row = e1g.pair_bridge_case(5.0, e1g.PAIR_GRID)
    assert row["rms_rad"] <= 2.0 * math.pi * e1g.MAX_RMS_WAVES
    assert row["v_pixel_err"] <= e1g.MAX_V
    assert row["chief_gap_mm"] <= 1e-9


def test_cases_are_the_scene_table() -> None:
    table = E1G_IDEAL_LENS
    assert table["f_mm"] == e1g.F_MM and table["wl_um"] == e1g.WL_UM and table["w_mm"] == e1g.W_MM
    scenes = e1g.plan_scenes()
    for row, cases in table["cases"].items():
        found = [scene for scene in scenes if scene.row == row]
        assert len(found) == len(cases)
        for scene, (h, theta) in zip(found, cases, strict=True):
            assert scene.h_mm == pytest.approx(h)
            assert math.degrees(scene.theta_in) == pytest.approx(abs(theta))
    for (h, theta), focus in table["focus_ref_mm"].items():
        assert e1g.lens_scene("t", "t", (h, 0.0), (0.0, abs(theta))).focus_mm == pytest.approx(focus, abs=5e-3)
    iv = table["iv"]
    assert iv["mirror_to_lens_mm"] == e1g.MIRROR_TO_LENS_MM
    for theta, h, focus in zip(iv["theta_deg"], iv["h_mm"], iv["focus_ref_mm"], strict=True):
        scene = e1g.mirror_scene("t", "t", theta)
        assert scene.h_mm == pytest.approx(h, abs=1e-4)
        assert scene.focus_mm == pytest.approx(focus, abs=1e-3)
    v = table["v"]
    assert v["aperture_radius_over_w"] == 2.0
    for (w, h), kept in zip(v["cases"], v["kept_power"], strict=True):
        assert (w, h, 0.0) in e1g.APERTURE_CASES
        assert e1g.clip_reference(w, h, 0.0, 2.0 * w)["kept"] == pytest.approx(kept, abs=1e-4)
    pair = e1g_pair(5.0)
    assert pair.detector.n_px == e1g.PAIR_N and pair.detector.half_width_mm == e1g.PAIR_HALF_MM
    assert pair.part("L").params["f_mm"] == e1g.PAIR_F_MM and pair.source.w_mm == e1g.PAIR_W_MM


def test_clipped_beam_is_the_same_on_v11s_own_path() -> None:
    """Row (v): the strongly clipped beam's numbers come from the mask, not from the patch's geometry."""
    new, old = e1g.aperture_case(2.0, 5.0, 0.0, GRID), e1g.aperture_old_path_case(2.0, 5.0, GRID)
    assert new["kept"] == pytest.approx(old["kept"], rel=1e-5)
    assert new["centroid_mm"] == pytest.approx(old["centroid_mm"], abs=1e-5)
    assert old["kept_rel"] <= e1g.MAX_CLIP_REL


def test_fan_offset_is_the_second_order_term_of_the_ray_map() -> None:
    """The non-gating centroid value: its size against the formula in the result's notes, at the scan's ends."""
    w, zr = 2.0, e1g.zr_out(2.0)
    scene = e1g.lens_scene("fan", "t", tilt_deg=(0.0, 20.0))
    row = e1g.scan(scene, w, GRID, PLANES)
    c, s = math.cos(scene.theta_out), math.sin(scene.theta_out)
    delta2 = (w * w / 4.0) / math.cos(scene.theta_in) ** 2
    offset_mm = (c * c * 2.0 * zr / e1g.F_MM) * (c * s / e1g.F_MM) * delta2
    assert row["centroid_fan_um"] == pytest.approx(offset_mm * 1e3, rel=0.05)
    assert row["centroid_px"] <= 1e-3  # the wave stays on the chief
    assert row["centroid_fan_px"] > 10.0 * row["centroid_px"]


def test_pair_estimator_reads_a_planted_piston() -> None:
    x, y, _ = e1g.detector_points()
    ua, ub = e1g.pair_reference(1.0, x, y)
    row = e1g.pair_metrics(ua, ub * np.exp(0.1j), ua, ub)
    assert row["piston_rad"] == pytest.approx(0.1, abs=1e-9)
    assert row["rms_rad"] == pytest.approx(0.1, abs=1e-9)
    assert row["rms_no_piston_rad"] <= 1e-9


def test_input_rule_ray_moves_the_waist_to_the_ray_focus() -> None:
    """The limit E1g reports: with a curved input the plan's Q⁻¹ + C·A⁻¹ misses the ray model by more than the limit,
    and the ray rule does not."""
    plan, ray = e1g.non_collimated_case("plan", GRID, PLANES), e1g.non_collimated_case("ray", GRID, PLANES)
    assert plan["focus_err_mm"] > plan["focus_limit_mm"]
    assert ray["focus_err_mm"] <= ray["focus_limit_mm"]
    assert ray["ray_stigmatic_spot_mm"] <= 1e-6


def test_patch_rejects_a_field_off_the_chief() -> None:
    scene = e1g.lens_scene("off chief", "t", (1.0, 0.0))
    field, pilot, chief = _operator_on(scene, 1.0)
    bad = replace(chief, d_in=np.array([0.0, 0.01, math.sqrt(1.0 - 1e-4)]))
    with pytest.raises(ValueError, match="not the chief ray"):
        paraxial_patch.operator(scene.system.surfaces[scene.k], bad)(field, pilot)
