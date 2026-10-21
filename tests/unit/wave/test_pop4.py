"""POP four-case propagator (wave/propagators/pop4.py) against analytic Gaussian beams, AC-9 and AC-10.

The analytic e^{−ikz} Gaussian envelope (waist amplitude 1) is the oracle for every route; the
comparison restores each output's reference phase, keeps the piston (a wrong Gouy phase fails) and
weights the phase error by the analytic intensity.
"""

import dataclasses
import importlib
import math
import tomllib
from pathlib import Path
from typing import get_args

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import (
    DEBYE_THRESHOLD_RAD,
    FIELD_DTYPE,
    Field,
    GridSpec,
    Medium,
    OutRoute,
    PilotState,
    PopCase,
    Propagator,
    pilot_from_waist,
    sphere_exact_phase,
)
from optray.wave.metrics import airy_first_zero, second_moment_radius
from optray.wave.pilot import segment_route
from optray.wave.propagators.asm import asm
from optray.wave.propagators.concentric import concentric
from optray.wave.propagators.debye import AIRY_R1_COEF, debye, subtract_reference_sphere
from optray.wave.propagators.pop4 import Pop4, debye_estimate_rad, pop4, theta_max_rad

_AC = tomllib.loads((Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
AC09, AC10 = _AC["ac09"], _AC["ac10"]
TOL_POWER = AC10["tol_rel_power"]  # |P_out/P_in − 1|
TOL_RMS_WAVES = _AC["operator"]["concentric"]["tol_rms_waves"]  # λ/20 phase vs the analytic beam
TOL_RADIUS = _AC["ac08"]["tol_rel"]  # second-moment radius vs the analytic w(z)
AIR = Medium(1.0, None)
CASES: tuple[str, ...] = get_args(PopCase)
ROUTES: tuple[str, ...] = get_args(OutRoute)
WINDOW_W = 4.0  # input half-window in beam radii of the wider end of the segment


def _coords(shape, dx, dy):
    ny, nx = shape
    return (np.arange(nx) - nx // 2)[None, :] * dx, (np.arange(ny) - ny // 2)[:, None] * dy


def _g1(x, z, z_r, k0):
    """1-D factor of the analytic envelope, waist at z = 0: √(i·zR/q)·exp(−i·k0·x²/(2q))."""
    q = z + 1j * z_r
    return np.sqrt(1j * z_r / q) * np.exp(-1j * k0 * x * x / (2.0 * q))


def _full(f: Field) -> np.ndarray:
    """Envelope with the field's reference phase restored."""
    u = f.u.astype(np.complex128)
    x, y = _coords(u.shape, f.dx, f.dy)
    if f.representation == "sphere_exact":
        return u * np.exp(1j * sphere_exact_phase(x, y, f.ref_R, f.k0_per_mm, f.n))
    if f.representation == "sphere_quad":
        c = np.linalg.inv(f.ref_Q).real
        return u * np.exp(-0.5j * f.k0_per_mm * (c[0, 0] * x * x + (c[0, 1] + c[1, 0]) * x * y + c[1, 1] * y * y))
    assert f.representation == "plane"
    return u


def _power(f: Field) -> float:
    return float(np.sum(np.abs(f.u) ** 2, dtype=np.float64)) * f.dx * f.dy


def _errors(f: Field, zx, zy, zrx, zry) -> tuple[float, float]:
    """(intensity-weighted RMS phase error in waves, max |u − exact| / max|exact|) vs the analytic beam."""
    u = _full(f)
    x, y = _coords(u.shape, f.dx, f.dy)
    exact = _g1(x, zx, zrx, f.k0_per_mm) * _g1(y, zy, zry, f.k0_per_mm)
    w = np.abs(exact) ** 2
    rms = math.sqrt(float((w * np.angle(u * np.conj(exact)) ** 2).sum() / w.sum())) / (2.0 * math.pi)
    return rms, float(np.abs(u - exact).max() / np.abs(exact).max())


def _w(z, w0, z_r):
    return w0 * math.sqrt(1.0 + (z / z_r) ** 2)


def _as_plane(f: Field) -> Field:
    return Field(_full(f).astype(FIELD_DTYPE), f.dx, f.dy, f.wl0_um, f.n, f.s_mm, "plane", None, None, f.frame)


def _gaussian_input(z0, w0, wl_um, n_grid, half_window, rep):
    """Stigmatic beam at z0 = s − s_waist (s = z0, waist at s = 0) in ``rep`` and its pilot."""
    k0 = 2.0 * math.pi / (wl_um * 1e-3)
    pilot = pilot_from_waist((w0, w0), (0.0, 0.0), z0, 1.0, wl_um, IDENTITY_FRAME)
    z_r = pilot.zR_mm[0]
    dx = 2.0 * half_window / n_grid
    x, y = _coords((n_grid, n_grid), dx, dx)
    u = _g1(x, z0, z_r, k0) * _g1(y, z0, z_r, k0)
    field = Field(u.astype(FIELD_DTYPE), dx, dx, wl_um, 1.0, z0, "plane", None, None, IDENTITY_FRAME)
    if rep == "sphere_quad":
        ref_q = np.asarray(pilot.Q)
        c = np.linalg.inv(ref_q).real
        res = u * np.exp(0.5j * k0 * (c[0, 0] * x * x + c[1, 1] * y * y))
        field = dataclasses.replace(field, u=res.astype(FIELD_DTYPE), representation="sphere_quad", ref_Q=ref_q)
    elif rep == "sphere_exact":
        ref_r = (z0, z0)  # centred on the waist (contract: R_i = s − s_waist_i)
        res = u * np.exp(-1j * sphere_exact_phase(x, y, ref_r, k0, 1.0))
        field = dataclasses.replace(field, u=res.astype(FIELD_DTYPE), representation="sphere_exact", ref_R=ref_r)
    return field, pilot


# --- entry point and invariants ------------------------------------------------------------------------


def test_entrypoint_is_the_module_level_propagator():
    module, attr = ENTRYPOINTS["propagator.pop4"].split(":")
    obj = getattr(importlib.import_module(module), attr)
    assert obj is pop4 and isinstance(obj, Propagator)


def test_rejects_pupil_dc_and_mismatched_inputs():
    field, pilot = _gaussian_input(0.0, 0.1, 0.6328, 64, 0.4, "plane")
    pupil = Field(field.u, 0.01, 0.01, field.wl0_um, 1.0, 0.0, "pupil_dc", None, (-10.0, -10.0), IDENTITY_FRAME)
    with pytest.raises(ValueError, match="pop4 needs"):
        pop4(pupil, pilot, 1.0, AIR)
    with pytest.raises(ValueError):
        pop4(field, pilot, 1.0, Medium(1.5, "N-BK7"))
    with pytest.raises(ValueError):
        pop4(field, dataclasses.replace(pilot, s_mm=1.0), 1.0, AIR)


def test_zero_step_returns_new_equivalent_objects():
    field, pilot = _gaussian_input(0.0, 0.1, 0.6328, 64, 0.4, "plane")
    res = pop4(field, pilot, 0.0, AIR)
    assert res.field is not field and res.pilot is not pilot
    np.testing.assert_array_equal(res.field.u, field.u)
    assert res.pop_case == "in_in" and res.diagnostics["energy_ratio"] == 1.0


# --- 1. analytic Gaussian through all four POP cases ---------------------------------------------------

GAUSS_WL_UM = 0.6328
GAUSS_W0 = 0.1  # zR ≈ 49.6 mm
GAUSS_D = 80.0  # in_in from −d/2 stays inside zR
GAUSS_N = 256


def _start_z(case, d, z_r):
    """z0 = s − s_waist that makes [z0, z0 + d] the requested case (same rule as AC-10)."""
    return {"in_in": -d / 2, "in_out": z_r - d / 2, "out_in": -z_r - d / 2, "out_out": 2.0 * z_r}[case]


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["forward", "backward"])
@pytest.mark.parametrize("case", CASES)
def test_gaussian_matches_the_analytic_beam_in_every_pop_case(case, sign):
    z_r = math.pi * GAUSS_W0**2 / (GAUSS_WL_UM * 1e-3)
    d = sign * GAUSS_D
    z0 = sign * _start_z(case, GAUSS_D, z_r)  # mirrored: the backward segment has the same case
    z1 = z0 + d
    rep = "plane" if abs(z0) <= z_r else "sphere_quad"
    half = WINDOW_W * max(_w(z0, GAUSS_W0, z_r), _w(z1, GAUSS_W0, z_r))
    field, pilot = _gaussian_input(z0, GAUSS_W0, GAUSS_WL_UM, GAUSS_N, half, rep)
    res = pop4(field, pilot, d, AIR)

    assert res.pop_case == case and CASES[int(res.diagnostics["pop_case"])] == case
    if case != "in_in":
        assert ROUTES[int(res.diagnostics["route"])] == "fresnel"  # paraxial beam: ε_F ≪ 0.5 rad
        assert res.field.dx != pytest.approx(field.dx)  # a Fresnel leg rescaled the grid
    assert res.field.s_mm == pytest.approx(z1) and res.pilot.s_mm == pytest.approx(z1)
    rms, _ = _errors(res.field, z1, z1, z_r, z_r)
    assert rms <= TOL_RMS_WAVES
    assert _power(res.field) / _power(field) == pytest.approx(1.0, abs=TOL_POWER)
    assert res.diagnostics["energy_ratio"] == pytest.approx(_power(res.field) / _power(field))
    wx, wy = second_moment_radius(_as_plane(res.field))
    assert wx == pytest.approx(_w(z1, GAUSS_W0, z_r), rel=TOL_RADIUS)
    assert wy == pytest.approx(_w(z1, GAUSS_W0, z_r), rel=TOL_RADIUS)
    codes = [c for c, _ in res.warnings]
    assert "pop_case_mismatch" not in codes and "energy_loss" not in codes and "nyquist" not in codes, codes


def test_route_through_the_waist_caches_the_waist_plane():
    z_r = math.pi * GAUSS_W0**2 / (GAUSS_WL_UM * 1e-3)
    z0 = z_r - GAUSS_D / 2
    half = WINDOW_W * _w(z0 + GAUSS_D, GAUSS_W0, z_r)
    field, pilot = _gaussian_input(z0, GAUSS_W0, GAUSS_WL_UM, GAUSS_N, half, "plane")
    res = pop4(field, pilot, GAUSS_D, AIR)
    waist = res.extras["waist"]
    assert waist.s_mm == pytest.approx(0.0, abs=1e-9) and waist.representation == "plane"
    rms, _ = _errors(waist, 0.0, 0.0, z_r, z_r)
    assert rms <= TOL_RMS_WAVES


@pytest.mark.parametrize("ds", [100.0, 50.0], ids=["out_out", "to_waist"])
def test_sphere_exact_input_on_a_fresnel_route(ds):
    """A converging exact-sphere Gaussian (a2 output form) re-referenced to sphere_quad for Fresnel."""
    w0, f = 0.05, 50.0
    z_r = math.pi * w0**2 / (GAUSS_WL_UM * 1e-3)
    half = WINDOW_W * _w(f, w0, z_r)
    field, pilot = _gaussian_input(-f, w0, GAUSS_WL_UM, GAUSS_N, half, "sphere_exact")
    res = pop4(field, pilot, ds, AIR)
    assert ROUTES[int(res.diagnostics["route"])] == "fresnel"
    rms, _ = _errors(res.field, ds - f, ds - f, z_r, z_r)
    assert rms <= TOL_RMS_WAVES
    assert _power(res.field) / _power(field) == pytest.approx(1.0, abs=TOL_POWER)


TO_FRESNEL_N = 1.5  # medium index, so n/R differs from 1/R
TO_FRESNEL_HALF_MM = 2.0  # half-window: quadratic phase ~10³ rad, quartic excess < 1 rad at R = 40 mm
TO_FRESNEL_GRID = 64
RESIDUAL_ABS_SLACK_RAD = 1e-5  # complex64 storage of the residual on top of the quartic bound


@pytest.mark.parametrize("ref_r", [(-40.0, -40.0), (-40.0, math.inf), (25.0, 60.0)], ids=["stig", "cyl", "astig"])
def test_to_fresnel_reference_is_n_over_r(ref_r):
    """V3 LOW: ``_to_fresnel`` gives ``Re(ref_Q⁻¹) = diag(n/R_x, n/R_y)`` (0 for a flat axis), and for a
    pure sphere the residual is only the quartic excess ``k0·n·r⁴/(8|R|³)``, not a doubled quadratic."""
    from optray.wave.propagators.pop4 import _to_fresnel

    wl = GAUSS_WL_UM
    k0 = 2.0 * math.pi / (wl * 1e-3)
    dx = 2.0 * TO_FRESNEL_HALF_MM / TO_FRESNEL_GRID
    x, y = _coords((TO_FRESNEL_GRID, TO_FRESNEL_GRID), dx, dx)
    u = np.ones((TO_FRESNEL_GRID, TO_FRESNEL_GRID), dtype=FIELD_DTYPE)  # pure sphere: envelope 1
    field = Field(u, dx, dx, wl, TO_FRESNEL_N, 0.0, "sphere_exact", None, ref_r, IDENTITY_FRAME)
    pilot = pilot_from_waist((0.05, 0.05), (40.0, 40.0), 0.0, TO_FRESNEL_N, wl, IDENTITY_FRAME)

    out = _to_fresnel(field, pilot)
    assert out.representation == "sphere_quad"
    expected = np.diag([0.0 if math.isinf(r) else TO_FRESNEL_N / r for r in ref_r])
    np.testing.assert_allclose(np.linalg.inv(out.ref_Q).real, expected, rtol=1e-12, atol=1e-15)
    if ref_r[0] == ref_r[1]:
        r_max = math.hypot(float(np.max(np.abs(x))), float(np.max(np.abs(y))))
        quartic = k0 * TO_FRESNEL_N * r_max**4 / (8.0 * abs(ref_r[0]) ** 3)
        assert float(np.max(np.abs(np.angle(out.u)))) <= quartic + RESIDUAL_ABS_SLACK_RAD


# --- 2. AC-10 free-space energy conservation through pop4 ---------------------------------------------


@pytest.mark.parametrize("d_mm", AC10["free_space_distances_mm"])
@pytest.mark.parametrize("case", CASES)
def test_ac10_free_space_power_is_conserved(case, d_mm):
    wl_um, w0 = AC10["free_space_lambda_um"], AC10["free_space_w0_mm"]
    z_r = math.pi * w0**2 / (wl_um * 1e-3)
    z0 = {"in_in": 0.0, "in_out": z_r - d_mm / 2, "out_in": -z_r - d_mm / 2, "out_out": 2.0 * z_r}[case]
    half = WINDOW_W * max(_w(z0, w0, z_r), _w(z0 + d_mm, w0, z_r))
    rep = "plane" if abs(z0) <= z_r else "sphere_quad"
    field, pilot = _gaussian_input(z0, w0, wl_um, 512, half, rep)
    res = pop4(field, pilot, d_mm, AIR)
    assert res.pop_case == case
    assert res.field.s_mm == pytest.approx(z0 + d_mm)
    assert _power(res.field) / _power(field) == pytest.approx(1.0, abs=TOL_POWER)
    if case in ("in_out", "out_in"):
        assert res.field.dx != pytest.approx(field.dx)


# --- 3. Fresnel-invalid routes: Debye legs end at the waist, then ASM ----------------------------------

KEPLER_F, KEPLER_W0, KEPLER_N = 50.0, 0.01, 256


def _kepler():
    """Exact-sphere Gaussian converging to a 10 µm waist 50 mm downstream (test_route_execution geometry)."""
    z_r = math.pi * KEPLER_W0**2 / (GAUSS_WL_UM * 1e-3)
    half = WINDOW_W * _w(KEPLER_F, KEPLER_W0, z_r)
    field, pilot = _gaussian_input(-KEPLER_F, KEPLER_W0, GAUSS_WL_UM, KEPLER_N, half, "sphere_exact")
    return field, pilot, z_r


def test_kepler_estimates_trigger_the_debye_route_and_match_the_analytic_beam():
    field, pilot, z_r = _kepler()
    assert theta_max_rad(field, pilot, 2 * KEPLER_F) > 0.05  # support 3 w at the lens
    assert debye_estimate_rad(field, pilot, 2 * KEPLER_F) > DEBYE_THRESHOLD_RAD
    res = pop4(field, pilot, 2.0 * KEPLER_F, AIR)
    assert res.pop_case == "out_out" and ROUTES[int(res.diagnostics["route"])] == "debye"
    assert "pupil" in res.extras
    rms, _ = _errors(res.field, KEPLER_F, KEPLER_F, z_r, z_r)
    assert rms <= TOL_RMS_WAVES
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)
    assert "fresnel_invalid" in [c for c, _ in res.warnings]


def test_debye_leg_ends_at_the_focus_then_asm_beats_the_old_route():
    """R5 rereview (w2-notes): the route's Debye leg ends at waist + zR. Old = one Debye step there;
    pop4 = Debye to the focus, then ASM. Beam f = 100 mm, w = 0.5 mm at the lens, λ = 0.5 µm."""
    wl_um, f, w = 0.5, 100.0, 0.5
    k0 = 2.0 * math.pi / (wl_um * 1e-3)
    pilot = PilotState(np.eye(2) / (-1.0 / f - 1j * wl_um * 1e-3 / (math.pi * w * w)), 0.0, 1.0, wl_um, IDENTITY_FRAME)
    sw, z_r = pilot.s_waist_mm[0], pilot.zR_mm[0]
    n, dx = 1024, 0.003
    x, y = _coords((n, n), dx, dx)
    u = _g1(x, -sw, z_r, k0) * _g1(y, -sw, z_r, k0)
    field = Field(u.astype(FIELD_DTYPE), dx, dx, wl_um, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    forced = Pop4(theta_max_rad=0.1, debye_rad=10.0 * DEBYE_THRESHOLD_RAD)
    route = segment_route(pilot, sw + z_r, 0.1, debye_rad=10.0 * DEBYE_THRESHOLD_RAD)
    assert [st.kind for st in route.steps] == ["debye"] and route.steps[0].s_to_mm == pytest.approx(sw + z_r)

    old = debye(subtract_reference_sphere(field, -sw), pilot, sw + z_r, AIR)
    new = forced(field, pilot, sw + z_r, AIR)
    old_rms, old_max = _errors(old.field, z_r, z_r, z_r, z_r)
    new_rms, new_max = _errors(new.field, z_r, z_r, z_r, z_r)
    assert old_max > 1e-2  # measured 4.6e-2 (rms 1.1e-2 waves)
    assert new_max < 1e-3 and new_rms < 1e-3  # measured 9.4e-5 (rms 1.2e-5 waves)

    old_end = concentric(old.field, old.pilot, 200.0 - (sw + z_r), AIR)
    new_end = forced(field, pilot, 200.0, AIR)
    assert (
        _errors(new_end.field, 200.0 - sw, 200.0 - sw, z_r, z_r)[1]
        < 0.1 * _errors(old_end.field, 200.0 - sw, 200.0 - sw, z_r, z_r)[1]
    )


# --- 4. astigmatic ASM leg between separated waists -----------------------------------------------------


def _astigmatic():
    """x waist at s = 50 (zR 2 mm), y waist at s = 80 (zR 20 mm), plane field at s = 0 (R5 x5 setup)."""
    wl_um = 0.5
    pilot = PilotState(np.diag([-50 + 2j, -80 + 20j]), 0.0, 1.0, wl_um, IDENTITY_FRAME)
    n, dx = 512, 0.005
    x, y = _coords((n, n), dx, dx)
    k0 = 2.0 * math.pi / (wl_um * 1e-3)
    u = _g1(x, -50.0, 2.0, k0) * _g1(y, -80.0, 20.0, k0)
    field = Field(u.astype(FIELD_DTYPE), dx, dx, wl_um, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    return field, pilot


def test_astigmatic_asm_leg_keeps_the_energy_by_widening_the_window():
    field, pilot = _astigmatic()
    route = segment_route(pilot, 150.0, 0.1)
    assert [(st.kind, st.s_from_mm, st.s_to_mm) for st in route.steps] == [
        ("concentric", 0.0, 48.0),
        ("asm", 48.0, 82.0),
        ("concentric", 82.0, 150.0),
    ]
    # The fixed-grid ASM leg loses most of the power (w2-notes: ratio 0.39).
    mid = concentric(field, pilot, 48.0, AIR)
    plain = asm(_as_plane(mid.field), mid.pilot, 34.0, AIR)
    assert plain.diagnostics["energy_ratio"] < 0.5

    res = Pop4(theta_max_rad=0.1)(field, pilot, 150.0, AIR)
    codes = [c for c, _ in res.warnings]
    assert "grid_promoted" in codes and "energy_loss" not in codes
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)
    rms, worst = _errors(res.field, 100.0, 70.0, 2.0, 20.0)
    assert rms <= TOL_RMS_WAVES and worst < 0.05

    fixed = Pop4(grid=GridSpec(auto_promote=False), theta_max_rad=0.1)(field, pilot, 150.0, AIR)
    assert "energy_loss" in [c for c, _ in fixed.warnings]


# --- 5. AC-9: Debye trigger on a synthetic exact-sphere field -----------------------------------------


def _converging_disc(a_mm, z_mm, wl_um, n_grid=512):
    """Uniform disc on an exact sphere converging to s = z (AC-9 form) with the uniform-aperture pilot."""
    dx = 2.0 * a_mm / (0.8 * n_grid)
    x, y = _coords((n_grid, n_grid), dx, dx)
    u = np.broadcast_to(x * x + y * y <= a_mm * a_mm, (n_grid, n_grid)).astype(FIELD_DTYPE)
    field = Field(u, dx, dx, wl_um, 1.0, 0.0, "sphere_exact", None, (-z_mm, -z_mm), IDENTITY_FRAME)
    q_inv = -1.0 / z_mm - 1j * (wl_um * 1e-3) / (math.pi * a_mm**2)
    return field, PilotState(np.eye(2) / q_inv, 0.0, 1.0, wl_um, IDENTITY_FRAME)


def test_ac09_filled_aperture_routes_to_debye_with_the_637_rad_criterion():
    phys, geo = AC09["physics"], AC09["fresnel_consistency"]
    field, pilot = _converging_disc(geo["a_mm"], geo["z_mm"], phys["lambda_um"])
    res = pop4(field, pilot, geo["z_mm"], AIR)
    assert ROUTES[int(res.diagnostics["route"])] == "debye"
    assert res.diagnostics["debye_criterion_rad"] == pytest.approx(
        phys["debye_criterion_rad"], rel=phys["tol_rel_criterion"]
    )
    out = res.field
    assert out.representation == "plane" and out.s_mm == pytest.approx(geo["z_mm"])
    r1_mm = airy_first_zero(out)
    assert r1_mm * 1e3 == pytest.approx(phys["r1_um"], rel=phys["tol_rel"])
    assert r1_mm / out.dx >= AC09["paraxial"]["min_px_per_r1"]
    sin_u = geo["a_mm"] / math.hypot(geo["a_mm"], geo["z_mm"])
    assert r1_mm == pytest.approx(AIRY_R1_COEF * phys["lambda_um"] * 1e-3 / sin_u, rel=phys["tol_rel"])


def test_ac09_slow_aperture_stays_on_the_fresnel_route():
    slow = AC09["slow_aperture"]
    field, pilot = _converging_disc(slow["aperture_diameter_mm"] / 2.0, slow["z_mm"], slow["lambda_um"])
    res = pop4(field, pilot, slow["z_mm"], AIR)
    assert ROUTES[int(res.diagnostics["route"])] == "fresnel"
    assert res.diagnostics["debye_criterion_rad"] == pytest.approx(
        slow["fresnel_criterion_rad"], rel=AC09["physics"]["tol_rel_criterion"]
    )
    assert res.diagnostics["debye_criterion_rad"] < DEBYE_THRESHOLD_RAD
    assert res.field.s_mm == pytest.approx(slow["z_mm"])


def test_debye_estimate_needs_a_focus_ahead_within_reach():
    field, pilot, _ = _kepler()
    assert debye_estimate_rad(field, pilot, -10.0) is None  # focus behind the direction of travel
    assert debye_estimate_rad(field, pilot, 10.0) is None  # segment ends before the focal region
    astig = dataclasses.replace(field, ref_R=(-KEPLER_F, -2 * KEPLER_F))
    assert debye_estimate_rad(astig, pilot, 2 * KEPLER_F) is None  # no single focus
