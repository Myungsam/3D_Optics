"""Tests of scripts/bench_p0/e1_c_phase_closure.py (plan row E1c, line 399; RK1, "E1c를 영구 테스트로", line 336).

Run: ``uv run pytest scripts/bench_p0/tests/test_e1c.py -n 1``. Small grids, under two minutes in all. The closure tests
are the permanent form of the experiment on the routes it found good; the rest proves the estimators can fail, by
planted defects, and pins the hard-disc finding so that a later change of it shows up here.
"""

from __future__ import annotations

import dataclasses
import math

import e1_c_phase_closure as e1c
import numpy as np
import pytest

from optray.wave.propagators.concentric import ConcentricTransfer
from optray.wave.propagators.fresnel1 import Fresnel1

LIMIT = e1c.LIMIT_RAD
N_GRID = 128


def _worst_closure(rec: dict, field: str) -> float:
    return max(abs(s["closure"][field]) for s in rec["splits"].values() if "closure" in s)


def _worst_absolute(rec: dict, field: str, reference: str = "vs_beam") -> float:
    return max(abs(s[reference][field]) for s in rec["splits"].values())


def _legs(rec: dict, k: int = 1) -> str:
    return rec["splits"][str(k)]["legs"]


def test_a_converging_f100_lens_focuses_at_plus_100_mm():
    # The preamble's sign test, through the pipeline and the closed form, with its negative control.
    cache, beam = e1c.laser_cache(e1c.paraxial_system(100.0, 150.0, e1c.WL_HENE_UM), 1.0, -10.0, e1c.WL_HENE_UM, 256)
    peak = {s: abs(e1c.axis_value(cache.at(s))) for s in (90.0, 100.0, 110.0)}
    assert peak[100.0] > max(peak[90.0], peak[110.0])
    after = beam.free(10.0)
    assert -after.thin(100.0).qx.real == pytest.approx(100.0, abs=0.1)
    assert -after.thin(-100.0).qx.real == pytest.approx(-100.0, abs=0.1)


def test_gouy_phase_rises_through_a_focus_by_pi():
    # D18: +atan(z/zR) from a waist. Far before and far past a focus the axis phase differs by π, in the closed form.
    wl = e1c.WL_HENE_UM
    zr = math.pi * 0.2**2 / (wl * 1e-3)
    assert np.angle(e1c.Beam.from_waist(0.2, 100.0, wl).axis) == pytest.approx(math.atan(100.0 / zr))
    start = e1c.Beam.from_waist(0.2, -1e5, wl)
    end = start.free(2e5)
    assert np.angle(end.axis / start.axis) == pytest.approx(math.pi - 2.0 * zr / 1e5, abs=1e-5)


def test_beam_through_equals_free_and_thin():
    wl = e1c.WL_HENE_UM
    b = e1c.Beam.from_waist(0.2, 30.0, wl)
    via_free = b.free(25.0)
    via_abcd = b.through(np.array([[1.0, 25.0], [0.0, 1.0]]), 1.0)
    assert via_abcd.qx == pytest.approx(via_free.qx)
    assert via_abcd.axis == pytest.approx(via_free.axis)
    via_thin = b.thin(40.0)
    via_lens = b.through(np.array([[1.0, 0.0], [-1.0 / 40.0, 1.0]]), 1.0)
    assert via_lens.qx == pytest.approx(via_thin.qx)
    assert via_lens.axis == pytest.approx(via_thin.axis)


def test_compare_reads_a_planted_piston_and_rms():
    x = np.linspace(-2.0, 2.0, 65)
    xg, yg = np.meshgrid(x, x)
    g = np.exp(-(xg * xg + yg * yg)).astype(complex)
    assert e1c.compare(g, g).piston == 0.0
    d = e1c.compare(g * np.exp(0.03j), g)
    assert d.piston == pytest.approx(0.03) and d.rms == pytest.approx(0.0, abs=1e-12)
    tilt = 0.2 * xg
    weight = np.abs(g) ** 2
    expected = math.sqrt(float(np.sum(weight * tilt**2) / np.sum(weight)))
    assert e1c.compare(g * np.exp(1j * tilt), g).rms == pytest.approx(expected, rel=1e-3)


def test_sample_full_field_reads_any_representation_and_refuses_outside_the_window():
    beam = e1c.Beam.from_waist(0.2, 400.0, e1c.WL_HENE_UM)  # out of the Rayleigh range: sphere_quad
    field, _ = e1c.beam_field(beam, 0.0, 256)
    assert field.representation == "sphere_quad"
    half = 2.0 * beam.radii()[0]
    xq, yq = e1c.target_grid((half, half), 21)
    xg, yg = np.meshgrid(xq, yq)
    assert e1c.compare(e1c.sample_full_field(field, xq, yq), beam.at(xg, yg)).rel_l2 < 1e-5
    with pytest.raises(ValueError, match="outside the field window"):
        e1c.sample_full_field(field, np.array([1e3]), np.array([0.0]))


def test_rayleigh_sommerfeld_matches_the_closed_form_and_its_flipped_kernel_does_not():
    start = e1c.Beam.from_waist(0.2, 0.0, e1c.WL_HENE_UM)
    end = start.free(100.0)
    field, _ = e1c.beam_field(start, 0.0, 128)
    half = 2.0 * end.radii()[0]
    xq, yq = e1c.target_grid((half, half), 5)
    xg, yg = np.meshgrid(xq, yq)
    closed = end.at(xg, yg)
    right = e1c.compare(e1c.rayleigh_sommerfeld(field, 100.0, xq, yq), closed)
    assert abs(right.piston) < 1e-3 and right.rms < 1e-3
    flipped = np.conj(e1c.rayleigh_sommerfeld(dataclasses.replace(field, u=np.conj(field.u)), 100.0, xq, yq))
    assert abs(e1c.compare(flipped, closed).piston) > LIMIT


def test_exact_line_agrees_with_the_quadrature_of_the_pixelated_disc():
    a, radius, wl = 5.0, 100.0, 0.5876
    field, _ = e1c.disc_on_sphere(a, radius, wl, 256)
    rs = np.linspace(0.0, 30e-3, 9)
    truth = e1c.exact_line(a, radius, radius, wl, rs)
    quad = e1c.rayleigh_sommerfeld(field, radius, rs, np.array([0.0]))[0]
    d = e1c.compare(quad, truth, area=rs + 1e-9)
    assert abs(d.piston) < 1e-3 and d.rms < 2e-3
    # at the focus of an ideal disc the axis phase is exactly +π/2 (D18), whatever the numbers
    assert np.angle(truth[0]) == pytest.approx(math.pi / 2.0, abs=1e-6)


@pytest.mark.parametrize(
    ("w0", "z0", "length", "route"),
    [
        (0.2, 0.0, 100.0, "asm"),  # the plan's Fresnel numbers: ASM at 0.6328 µm, zR = 198.6 mm
        (0.2, -150.0, 300.0, "asm"),
        (0.2, 0.0, 1000.0, "fresnel"),
        (0.2, -1000.0, 2000.0, "fresnel2"),
        (0.05, 100.0, 200.0, "concentric"),
    ],
)
def test_gaussian_free_routes_close_and_match_the_abcd_gouy_phase(w0, z0, length, route):
    seg = e1c.free_segment(w0, z0, length, N_GRID)
    rec = e1c.measure(seg)
    assert route in _legs(rec)
    assert abs(rec["gouy_rad"]) > LIMIT  # the limit can see a dropped Gouy phase
    assert _worst_closure(rec, "piston") <= LIMIT
    assert _worst_closure(rec, "rms") <= LIMIT
    assert _worst_absolute(rec, "piston") <= LIMIT
    assert _worst_absolute(rec, "axis") <= LIMIT


def test_gaussian_behind_an_ideal_lens_closes_through_the_pipeline():
    seg = e1c.paraxial_segment(0.2, 50.0, 30.0, N_GRID)
    rec = e1c.measure(seg)
    assert "concentric" in _legs(rec)
    assert rec["gouy_rad"] > LIMIT
    assert _worst_closure(rec, "rms") <= LIMIT
    assert _worst_absolute(rec, "piston") <= LIMIT
    assert abs(rec["others"]["at"]["vs_beam"]["piston"]) <= LIMIT


def test_gaussian_debye_route_matches_rayleigh_sommerfeld_on_a_sphere():
    w, radius, wl = 2.0, 100.0, e1c.WL_HENE_UM
    field, pilot = e1c.gauss_on_sphere(w, radius, wl, N_GRID)
    half = 2.0 * wl * 1e-3 * radius / (math.pi * w)
    seg = e1c.Segment(field, pilot, radius, e1c.AIR, e1c.pop4_on(N_GRID), (half, half), rs_points=5)
    rec = e1c.measure(seg)
    assert "debye" in _legs(rec)
    assert _worst_closure(rec, "piston") <= LIMIT
    assert _worst_absolute(rec, "piston", "vs_rs") <= LIMIT
    assert _worst_absolute(rec, "rms", "vs_rs") <= LIMIT


def test_a_global_phase_on_the_input_comes_out_unchanged():
    # What the plan's "TEM00 times its Gouy phase" rests on: no decision of the build reads the phase of the input.
    phi = 0.7
    system = e1c.paraxial_system(50.0, 80.0, e1c.WL_HENE_UM)
    base, _ = e1c.laser_cache(system, 0.2, -10.0, e1c.WL_HENE_UM, N_GRID)
    turned, _ = e1c.laser_cache(system, 0.2, -10.0, e1c.WL_HENE_UM, N_GRID, factor=complex(np.exp(1j * phi)))
    a, b = base.at(30.0), turned.at(30.0)
    assert a.u.shape == b.u.shape and a.dx == b.dx and a.representation == b.representation
    ua, ub = np.asarray(a.u, complex), np.asarray(b.u, complex)
    assert np.linalg.norm(ub * np.exp(-1j * phi) - ua) / np.linalg.norm(ua) < 1e-5


def test_a_replay_of_the_build_input_is_at_bit_for_bit():
    system = e1c.paraxial_system(50.0, 80.0, e1c.WL_HENE_UM)
    beam = e1c.Beam.from_waist(0.2, 0.0, e1c.WL_HENE_UM)
    source = e1c.LaserSource(e1c.WL_HENE_UM, (0.2, 0.2), -10.0, (1.0, 1.0))
    grid = e1c.GridSpec(n=N_GRID, preview_n=N_GRID)
    plane = e1c.WavePipeline(system, e1c.GLASS, source, grid).input_plane()
    given = e1c.input_on_plane(plane, beam)
    cache = e1c.WavePipeline(system, e1c.GLASS, source, grid, input_field=given).build_cache()
    assert np.array_equal(cache.at(30.0).u, cache.replay(given[0], 30.0).u)


def test_the_analytic_source_leg_drops_the_gouy_phase_and_the_estimator_reads_it():
    # F5, the planted defect the engine already has: no input_field, the axis value is real on every plane.
    wl = e1c.WL_HENE_UM
    system = e1c.dummy_gap_system(100.0, wl)
    source = e1c.LaserSource(wl, (0.2, 0.2), -10.0, (1.0, 1.0))
    grid = e1c.GridSpec(n=N_GRID, preview_n=N_GRID)
    field = e1c.WavePipeline(system, e1c.GLASS, source, grid).build_cache().at(90.0)
    gouy = math.atan(100.0 / (math.pi * 0.2**2 / (wl * 1e-3)))
    assert e1c.wrap(np.angle(e1c.axis_value(field)) - gouy) == pytest.approx(-gouy, abs=1e-5)


def test_a_planted_fresnel_prefactor_error_is_read_as_its_size():
    seg = e1c.free_segment(0.2, 0.0, 1000.0, N_GRID)
    with e1c.planted_piston(Fresnel1, -math.pi / 2.0):
        rec = e1c.measure(seg, (1,))
    assert rec["splits"]["1"]["vs_beam"]["piston"] == pytest.approx(-math.pi / 2.0, abs=1e-3)


def test_a_small_planted_piston_per_leg_adds_up_in_the_five_hop_closure():
    seg = e1c.free_segment(0.05, 100.0, 200.0, N_GRID)
    with e1c.planted_piston(ConcentricTransfer, 0.02):
        rec = e1c.measure(seg)
    assert rec["splits"]["2"]["closure"]["piston"] == pytest.approx(0.02, abs=2e-3)
    assert rec["splits"]["5"]["closure"]["piston"] == pytest.approx(0.08, abs=2e-3)
    assert abs(rec["splits"]["2"]["closure"]["piston"]) <= LIMIT < abs(rec["splits"]["5"]["closure"]["piston"])


def test_route_change_is_found_at_the_rayleigh_range_with_no_jump_until_one_is_planted():
    fn, half = e1c.sweep_free(0.2, 0.0, 100.0, N_GRID)
    clean = e1c.find_route_changes(fn, (1.2, 1.3), half)
    assert len(clean) == 1 and clean[0]["from"] == "asm" and clean[0]["to"] == "fresnel"
    assert clean[0]["x"] == pytest.approx(math.pi * 0.2**2 / 100.0 * 1e3, rel=2e-6)  # zR = 100 mm
    assert abs(clean[0]["axis"]) <= 1e-3
    with e1c.planted_piston(Fresnel1, 0.1):
        dirty = e1c.find_route_changes(fn, (1.2, 1.3), half)
    assert dirty[0]["axis"] == pytest.approx(0.1, abs=1e-3)


def test_gaussian_route_changes_stay_within_the_limit_at_the_debye_boundary():
    fn, half = e1c.sweep_sphere("gauss", 1.48, 100.0, 0.0, 256)
    rows = e1c.find_route_changes(fn, (0.6, 0.7), half)
    assert [row["from"].split("+")[0] for row in rows] == ["debye"]
    assert abs(rows[0]["axis"]) <= LIMIT and abs(rows[0]["piston"]) <= LIMIT and rows[0]["rms"] <= LIMIT


def test_hard_disc_jumps_at_the_debye_boundary_by_a_third_of_the_criterion():
    # The finding, pinned: Fresnel at its validity limit is off by k·a⁴/(8R³)/3 ≈ 0.167 rad on a uniform disc. A piston
    # alone would be a global-phase patch; the RMS that stays after it is why that cannot fix this.
    fn, half = e1c.sweep_sphere("disc", 4.48, 100.0, 0.0, 256)
    rows = e1c.find_route_changes(fn, (0.6, 0.7), half)
    assert len(rows) == 1
    assert abs(rows[0]["axis"]) == pytest.approx(0.5 / 3.0, abs=0.03)
    assert abs(rows[0]["axis"]) > LIMIT and rows[0]["rms"] > LIMIT


def test_hard_disc_past_its_focus_is_wrong_and_debye_then_asm_is_right():
    # The finding, pinned, against the exact integral. If M1 changes the route, this test tells and goes with it.
    a, radius, wl, n_grid = 5.0, 100.0, 0.5876, 256
    na = a / math.hypot(a, radius)
    field, pilot = e1c.disc_on_sphere(a, radius, wl, n_grid)
    dz = 1.0
    plane = radius + dz
    rs = np.linspace(0.0, 1.2 * na * dz, 17)
    truth = e1c.exact_line(a, radius, plane, wl, rs)
    end, _, hops = e1c.walk(field, pilot, plane, 1, e1c.AIR, e1c.pop4_on(n_grid))
    assert e1c.legs_text(hops) == "debye+asm+concentric"
    built, _ = e1c.line_compare(end, rs, truth)
    assert built.rms > LIMIT
    grid = e1c.GridSpec(n=n_grid, preview_n=n_grid)
    plan = (("debye", 0.0, radius, grid.pad, None), ("asm", radius, plane, grid.pad, None))
    limited = dataclasses.replace(e1c.pop4_on(n_grid), plan=plan)(field, pilot, plane, e1c.AIR)
    assert e1c.line_compare(limited.field, rs, truth)[0].rms < LIMIT


def test_the_past_focus_failure_is_not_sampling_but_the_light_at_steep_reference_angles():
    # The finding's cause, pinned: the same leg from the same plane does not care how finely its input is sampled, and
    # it is right once the light steep against its reference sphere is gone (reference: quadrature of the same field).
    a, radius, wl, n_grid = 5.0, 100.0, 0.5876, 256
    na = a / math.hypot(a, radius)
    field, pilot = e1c.disc_on_sphere(a, radius, wl, n_grid)
    start, start_pilot, r_h = e1c.handover_plane(field, pilot, n_grid)
    plane = radius + 1.0
    d = plane - start.s_mm
    rs = np.linspace(0.0, 1.2 * na * 1.0, 17)
    truth = e1c.exact_line(a, radius, plane, wl, rs)
    leg = e1c.ConcentricTransfer(pad=2)
    coarse = e1c.line_compare(leg(start, start_pilot, d, e1c.AIR).field, rs, truth)[0]
    fine = e1c.line_compare(leg(e1c.upsampled(start, 2), start_pilot, d, e1c.AIR).field, rs, truth)[0]
    assert coarse.rms > LIMIT and fine.rms > LIMIT
    cut = e1c.windowed(start, r_h * 0.3 / math.sqrt(1.0 - 0.3**2))
    same = e1c.rayleigh_sommerfeld(cut, d, rs, np.array([0.0]), lit_rel=1e-7)[0]
    assert e1c.line_compare(leg(cut, start_pilot, d, e1c.AIR).field, rs, same)[0].rms < coarse.rms / 2.0


def test_ray_axis_value_is_the_abcd_gouy_phase_plus_the_lens_aberration_piston():
    # The plan's literal ABCD reference misses this lens's own aberration piston; the ray-only value finds it, and the
    # wave result agrees with the rays, so the 0.08 rad is the lens's and not a route's.
    wl = e1c.WL_AL100200G_UM
    seg, facts = e1c.lens_segment("AL100200G.zmx", wl, 256, dz_mm=0.0, enpd_mm=e1c.ENPD_AL100200G_MM, rs_points=1)
    end, _, _ = e1c.walk(seg.field, seg.pilot, seg.length, 1, seg.medium, seg.prop)
    u0 = np.angle(e1c.axis_value(end))
    assert abs(e1c.wrap(u0 - np.angle(seg.ray_axis))) <= 2e-3
    assert abs(e1c.wrap(u0 - facts["literal_abcd_axis_rad"])) > LIMIT


def test_ray_reference_leaves_out_what_the_exit_aperture_blocks_and_says_so():
    # AL100200G's exit aperture is the marginal ray's height at 0.532 µm. At 0.6328 µm the marginal rays land past it
    # and are blocked, in the fan as in the wave field: the reference says so instead of failing or hiding it.
    system = e1c.load_lens("AL100200G.zmx")
    _, design = e1c.ray_axis_value(system, 2, 0.532, 206.0, 42.5, nodes=1000)
    assert design["blocked_area_fraction"] == 0.0 and design["blocked_at_surfaces"] == []
    _, red = e1c.ray_axis_value(system, 2, 0.6328, 206.0, 42.5, nodes=4000)
    assert 0.0 < red["blocked_area_fraction"] < 2e-3
    assert red["blocked_at_surfaces"] == [2]
    assert red["last_ray_mm"] == pytest.approx(42.492, abs=2e-3)


def test_ray_reference_refuses_a_failure_that_is_not_an_aperture():
    # A planted failure of another kind: with the apertures gone the fan runs off the steep asphere. The reference
    # cannot say what such a ray means, so it must not drop it silently.
    system = e1c.load_lens("AL100200G.zmx")
    free = dataclasses.replace(system, surfaces=tuple(dataclasses.replace(s, apertures=()) for s in system.surfaces))
    with pytest.raises(ValueError, match="a ray of the fan failed"):
        e1c.ray_axis_value(free, 2, 0.532, 206.0, 2000.0, nodes=200)
