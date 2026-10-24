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
from optray.wave.propagators.fresnel2 import band_half_width_px
from optray.wave.propagators.pop4 import (
    MAX_PITCH_COARSEN,
    Pop4,
    _beam_radii,
    _caustic_grid,
    _decimate,
    _fit_window,
    _tail_half_width_px,
    _to_plane,
    debye_estimate_rad,
    fresnel_cuts_beam,
    pop4,
    theta_max_rad,
)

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


@pytest.mark.parametrize("rep_mode", ["auto", "sphere_exact"])
@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["forward", "backward"])
@pytest.mark.parametrize("case", CASES)
def test_gaussian_matches_the_analytic_beam_in_every_pop_case(case, sign, rep_mode):
    """``auto``: plane inside zR, sphere_quad outside; ``sphere_exact``: the a2 output form (I2 R3 L7)."""
    z_r = math.pi * GAUSS_W0**2 / (GAUSS_WL_UM * 1e-3)
    d = sign * GAUSS_D
    z0 = sign * _start_z(case, GAUSS_D, z_r)  # mirrored: the backward segment has the same case
    z1 = z0 + d
    rep = rep_mode if rep_mode != "auto" else ("plane" if abs(z0) <= z_r else "sphere_quad")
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
KEPLER_THETA_MIN = 0.05  # support 3 w at the lens: θ ≈ atan(3 mm / 50 mm) = 0.06
OLD_DEBYE_MAX_MIN = 1e-2  # one Debye step to waist + zR: measured max 4.6e-2 (rms 1.1e-2 waves)
NEW_DEBYE_MAX = 1e-3  # Debye to the focus + ASM: measured max 9.4e-5 (rms 1.2e-5 waves)
DEBYE_END_GAIN = 0.1  # pop4 at 200 mm at least 10x better than the old Debye + concentric chain


def _kepler():
    """Exact-sphere Gaussian converging to a 10 µm waist 50 mm downstream (test_route_execution geometry)."""
    z_r = math.pi * KEPLER_W0**2 / (GAUSS_WL_UM * 1e-3)
    half = WINDOW_W * _w(KEPLER_F, KEPLER_W0, z_r)
    field, pilot = _gaussian_input(-KEPLER_F, KEPLER_W0, GAUSS_WL_UM, KEPLER_N, half, "sphere_exact")
    return field, pilot, z_r


def test_kepler_estimates_trigger_the_debye_route_and_match_the_analytic_beam():
    field, pilot, z_r = _kepler()
    assert theta_max_rad(field, pilot, 2 * KEPLER_F) > KEPLER_THETA_MIN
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
    assert old_max > OLD_DEBYE_MAX_MIN
    assert new_max < NEW_DEBYE_MAX and new_rms < NEW_DEBYE_MAX

    old_end = concentric(old.field, old.pilot, 200.0 - (sw + z_r), AIR)
    new_end = forced(field, pilot, 200.0, AIR)
    assert (
        _errors(new_end.field, 200.0 - sw, 200.0 - sw, z_r, z_r)[1]
        < DEBYE_END_GAIN * _errors(old_end.field, 200.0 - sw, 200.0 - sw, z_r, z_r)[1]
    )


# --- 4. astigmatic ASM leg between separated waists -----------------------------------------------------


ASTIG_THETA = 0.1  # forced θ_max: ε_F ≈ 7.9 rad over 150 mm, so the route is Fresnel-invalid
FIXED_GRID_ENERGY_MAX = 0.5  # a fixed-grid ASM leg between the waists: measured ratio 0.39
ASTIG_MAX_REL = 0.05  # max |u − exact|/max|exact| of pop4 on the 512² input: measured 9.3e-3
M1_ASM_RATIO_MAX = 2.0  # review I2 R3 M1 target: pop4 RMS phase error at most 2× one ASM leg


def _astigmatic(nx=512, ny=512):
    """x waist at s = 50 (zR 2 mm), y waist at s = 80 (zR 20 mm), plane field at s = 0 (R5 x5 setup)."""
    wl_um = 0.5
    pilot = PilotState(np.diag([-50 + 2j, -80 + 20j]), 0.0, 1.0, wl_um, IDENTITY_FRAME)
    dx = 0.005
    x, y = _coords((ny, nx), dx, dx)
    k0 = 2.0 * math.pi / (wl_um * 1e-3)
    u = _g1(x, -50.0, 2.0, k0) * _g1(y, -80.0, 20.0, k0)
    field = Field(u.astype(FIELD_DTYPE), dx, dx, wl_um, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    return field, pilot


def test_astigmatic_asm_leg_keeps_the_energy_by_widening_the_window():
    field, pilot = _astigmatic()
    route = segment_route(pilot, 150.0, ASTIG_THETA)
    # I2 R3 M1: the ASM region spans both near fields, x [48, 52] and y [60, 100] (was [48, 82]).
    assert [(st.kind, st.s_from_mm, st.s_to_mm) for st in route.steps] == [
        ("concentric", 0.0, 48.0),
        ("asm", 48.0, 100.0),
        ("concentric", 100.0, 150.0),
    ]
    # The fixed-grid ASM leg loses most of the power (w2-notes: ratio 0.39).
    mid = concentric(field, pilot, 48.0, AIR)
    plain = asm(_as_plane(mid.field), mid.pilot, 34.0, AIR)
    assert plain.diagnostics["energy_ratio"] < FIXED_GRID_ENERGY_MAX

    res = Pop4(theta_max_rad=ASTIG_THETA)(field, pilot, 150.0, AIR)
    codes = [c for c, _ in res.warnings]
    assert "grid_promoted" in codes and "energy_loss" not in codes
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)
    rms, worst = _errors(res.field, 100.0, 70.0, 2.0, 20.0)
    assert rms <= TOL_RMS_WAVES and worst < ASTIG_MAX_REL

    fixed = Pop4(grid=GridSpec(auto_promote=False), theta_max_rad=ASTIG_THETA)(field, pilot, 150.0, AIR)
    losses = [text for c, text in fixed.warnings if c == "energy_loss"]
    # I2 R3 L6: the ASM leg that loses the power is named, besides the segment total.
    assert any(text.startswith("[asm 48→100 mm]") for text in losses), losses
    assert any(not text.startswith("[") for text in losses), losses


def test_astigmatic_fresnel_invalid_route_is_no_worse_than_twice_one_asm_leg():
    """Review I2 R3 M1 on the widened input (x half-window 2.9 w_x): pop4 was 3x worse than one ASM
    (4.7e-4 vs 1.6e-4 waves) because its last concentric leg started 2 mm from the y waist (zR 20)."""
    field, pilot = _astigmatic(nx=1024)
    res = Pop4(theta_max_rad=ASTIG_THETA)(field, pilot, 150.0, AIR)
    single = asm(field, pilot, 150.0, AIR)
    rms, _ = _errors(res.field, 100.0, 70.0, 2.0, 20.0)
    rms_asm, _ = _errors(single.field, 100.0, 70.0, 2.0, 20.0)
    assert rms <= M1_ASM_RATIO_MAX * rms_asm, (rms, rms_asm)
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)


def test_window_widening_coarsens_the_pitch_when_n_max_binds():
    """I2 R3 L1: with n_max too small for the zero-padded window, the pitch is coarsened further
    (down to one sample per Nyquist interval of the band at the window's loss budget) instead of capping
    the window (was energy 0.960 at n_max = 1024). At n_max = 96 even the ×16 limit does not fit: the window is
    capped, the grid warning says so and the segment reports energy_loss (E 0.975). (W5 P3b: the ×7 that passed
    here came from a float32 band estimate; with the concentric → ASM hand-off the ASM leg starts on a 3× coarser
    pitch and fits down to n_max ≈ 200, losing 0.27 % at 128.) W6 option (a): up to n_max ≈ 874 the whole segment runs
    as one widened ASM leg without coarsening, so the route's coarsening is checked at n_max = 600."""
    field, pilot = _astigmatic()
    res = Pop4(grid=GridSpec(n_max=600), theta_max_rad=ASTIG_THETA)(field, pilot, 150.0, AIR)
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)
    rms, _ = _errors(res.field, 100.0, 70.0, 2.0, 20.0)
    assert rms <= TOL_RMS_WAVES
    promoted = [text for c, text in res.warnings if c == "grid_promoted"]
    assert promoted and all("성김" in text for text in promoted)  # the warning says the pitch was coarsened

    capped = Pop4(grid=GridSpec(n_max=96), theta_max_rad=ASTIG_THETA)(field, pilot, 150.0, AIR)
    codes = [c for c, _ in capped.warnings]
    assert any(c == "grid_promoted" and "성김" in t and "창 제한" in t for c, t in capped.warnings)
    assert "energy_loss" in codes


def test_window_widening_caps_the_pitch_coarsening():
    """I2 R3 L2: the coarsening factor never exceeds MAX_PITCH_COARSEN; past it the window is capped
    and the warning says so (the segment then reports energy_loss)."""
    wl_um, z_r, n_max = 0.5, 0.5, 512
    w0 = math.sqrt(wl_um * 1e-3 * z_r / math.pi)
    dx = w0 / 128.0  # the band is ~8 of 1024 bins: oversampling alone would allow a 64x coarser pitch
    pilot = PilotState(np.diag([1j * z_r, 1j * z_r]), 0.0, 1.0, wl_um, IDENTITY_FRAME)
    x, y = _coords((32, 1024), dx, dx)
    k0 = 2.0 * math.pi / (wl_um * 1e-3)
    u = _g1(x, 0.0, z_r, k0) * np.exp(-((y / (4.0 * dx)) ** 2))
    field = Field(u.astype(FIELD_DTYPE), dx, dx, wl_um, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    wide, warning = _fit_window(field, pilot, 1000.0, n_max)  # the beam grows 2000x
    assert wide.dx / dx == pytest.approx(MAX_PITCH_COARSEN)
    assert wide.u.shape[1] <= n_max
    assert warning is not None and warning[0] == "grid_promoted" and "창 제한" in warning[1]


# --- 4b. astigmatic Fresnel routes (review I2 R3 H1) ----------------------------------------------------

H1_WL_UM = 0.5
H1_SW = (50.0, 51.5)  # x, y waists: the zR⁻²-weighted waist plane 51.103 lies outside the in region
H1_ZR = (1.0, 0.6)  # POP in region [50.9, 51.0]
H1_N, H1_HALF = 256, 0.3


def _h1_input(s0):
    k0 = 2.0 * math.pi / (H1_WL_UM * 1e-3)
    q = [complex(s0 - sw, zr) for sw, zr in zip(H1_SW, H1_ZR, strict=True)]
    pilot = PilotState(np.diag(q), s0, 1.0, H1_WL_UM, IDENTITY_FRAME)
    dx = 2.0 * H1_HALF / H1_N
    x, y = _coords((H1_N, H1_N), dx, dx)
    u = _g1(x, s0 - H1_SW[0], H1_ZR[0], k0) * _g1(y, s0 - H1_SW[1], H1_ZR[1], k0)
    return Field(u.astype(FIELD_DTYPE), dx, dx, H1_WL_UM, 1.0, s0, "plane", None, None, IDENTITY_FRAME), pilot


@pytest.mark.parametrize(
    ("s0", "ds", "case"),
    [
        (50.95, 0.1501, "in_out"),  # R3 repro: rms 0.347 waves, 67 % of the power lost
        (50.95, 0.16, "in_out"),
        (50.95, 0.5, "in_out"),
        (50.95, 2.0, "in_out"),
        (50.95, -1.0, "in_out"),
        (52.5, -1.55, "out_in"),
        (52.5, -0.6, "out_out"),
        (52.5, -2.0, "out_out"),  # two-step Fresnel aliased: P_out/P_in = 3
    ],
)
def test_astigmatic_fresnel_route_matches_the_analytic_beam(s0, ds, case):
    field, pilot = _h1_input(s0)
    res = pop4(field, pilot, ds, AIR)
    assert res.pop_case == case and ROUTES[int(res.diagnostics["route"])] == "fresnel"
    s1 = s0 + ds
    rms, _ = _errors(res.field, s1 - H1_SW[0], s1 - H1_SW[1], *H1_ZR)
    assert rms <= TOL_RMS_WAVES
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)
    assert _power(res.field) / _power(field) == pytest.approx(1.0, abs=TOL_POWER)
    codes = [c for c, _ in res.warnings]
    # I2 R3 L3: a Fresnel leg's own ε_F check never contradicts the route's decision.
    assert "fresnel_invalid" not in codes and "energy_loss" not in codes, res.warnings


def test_short_fresnel_leg_runs_as_asm():
    """The Fresnel output half-window λ_m·|d|/(2·pad·d) must hold the beam; a few-µm leg cannot."""
    field, pilot = _h1_input(51.0)
    assert fresnel_cuts_beam(field, pilot, 0.1, 2)
    assert not fresnel_cuts_beam(field, pilot, 2.0, 2)
    res = pop4(field, pilot, 0.1001, AIR)
    assert res.field.dx == pytest.approx(field.dx)  # ASM keeps the pitch; Fresnel would give 4e-5 mm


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


def test_backward_debye_segment_matches_the_analytic_beam():
    """The Kepler segment run backwards: a sphere diverging in +s (R = +50) converges for ds < 0."""
    z_r = math.pi * KEPLER_W0**2 / (GAUSS_WL_UM * 1e-3)
    half = WINDOW_W * _w(KEPLER_F, KEPLER_W0, z_r)
    field, pilot = _gaussian_input(KEPLER_F, KEPLER_W0, GAUSS_WL_UM, KEPLER_N, half, "sphere_exact")
    res = pop4(field, pilot, -2.0 * KEPLER_F, AIR)
    assert ROUTES[int(res.diagnostics["route"])] == "debye"
    rms, _ = _errors(res.field, -KEPLER_F, -KEPLER_F, z_r, z_r)
    assert rms <= TOL_RMS_WAVES
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)


# --- 6. sphere_exact reference centre vs the pilot waist (review I2 R3 M2) ------------------------------

M2_SAMPLED_SHIFT_MM = 1.0  # 2 zR: re-referencing adds ≈ 0.4 rad per pixel at the support edge
M2_ALIASED_SHIFT_MM = 5.0  # 10 zR: ≈ 2.1 rad per pixel, above NYQUIST_GRADIENT_LIMIT = π/2


def _kepler_about(shift_mm):
    """The Kepler beam (pilot waist at s = 0) held as sphere_exact about a centre at s = −shift_mm."""
    field, pilot, z_r = _kepler()
    full = _full(field)
    x, y = _coords(full.shape, field.dx, field.dy)
    ref_r = (-KEPLER_F + shift_mm, -KEPLER_F + shift_mm)
    res = full * np.exp(-1j * sphere_exact_phase(x, y, ref_r, field.k0_per_mm, 1.0))
    return dataclasses.replace(field, u=res.astype(FIELD_DTYPE), ref_R=ref_r), pilot, z_r


@pytest.mark.parametrize("ds", [KEPLER_F - 1.0, 2.0 * KEPLER_F], ids=["before_focus", "through_focus"])
@pytest.mark.parametrize("debye_rad", [0.0, None], ids=["concentric", "debye"])
def test_sphere_exact_centre_off_the_pilot_waist_is_re_referenced(ds, debye_rad):
    """A centre 2 zR before the pilot waist: the concentric radius −49 reached 0 at s = −1 (ValueError)."""
    field, pilot, z_r = _kepler_about(M2_SAMPLED_SHIFT_MM)
    res = Pop4(debye_rad=debye_rad)(field, pilot, ds, AIR)
    z1 = ds - KEPLER_F
    rms, _ = _errors(res.field, z1, z1, z_r, z_r)
    assert rms <= TOL_RMS_WAVES
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)


@pytest.mark.parametrize(
    ("ref_r", "debye_rad", "centre"),
    [((-45.0, -45.0), 0.0, "-5"), ((-55.0, -55.0), None, "5")],
    ids=["concentric", "debye"],
)
def test_sphere_exact_centre_far_off_the_pilot_waist_is_rejected(ref_r, debye_rad, centre):
    """R3 probe3: the same residual relabelled about a centre 10 zR off cannot be re-referenced on
    this grid; pop4 names both planes instead of crashing in concentric or stopping Debye short."""
    field, pilot, _ = _kepler()
    moved = dataclasses.replace(field, ref_R=ref_r)
    with pytest.raises(ValueError, match=rf"centre s = {centre} mm.*pilot waist s = 0 mm"):
        Pop4(debye_rad=debye_rad)(moved, pilot, 2.0 * KEPLER_F, AIR)


# --- 7. estimates for astigmatic and rotated pilots (review I2 R3 L4, L5) -------------------------------

ASTIG_WAIST_SEP_MM = 0.2  # R3 probe9: y waist 0.2 mm behind x (0.4 zR)
THETA_ROT_REL = 0.02  # θ_max of a rotated beam vs the aligned one: support pixels quantise differently
MARGINAL_W_REL = 1e-3  # pilot marginal width vs the 2σ of the sampled intensity


def _kepler_astigmatic(rep):
    k0 = 2.0 * math.pi / (GAUSS_WL_UM * 1e-3)
    sw = (0.0, ASTIG_WAIST_SEP_MM)
    pilot = pilot_from_waist((KEPLER_W0, KEPLER_W0), sw, -KEPLER_F, 1.0, GAUSS_WL_UM, IDENTITY_FRAME)
    z_r = pilot.zR_mm[0]
    dx = 2.0 * WINDOW_W * _w(KEPLER_F, KEPLER_W0, z_r) / KEPLER_N
    x, y = _coords((KEPLER_N, KEPLER_N), dx, dx)
    u = _g1(x, -KEPLER_F - sw[0], z_r, k0) * _g1(y, -KEPLER_F - sw[1], z_r, k0)
    field = Field(u.astype(FIELD_DTYPE), dx, dx, GAUSS_WL_UM, 1.0, -KEPLER_F, "plane", None, None, IDENTITY_FRAME)
    if rep == "sphere_quad":
        c = np.linalg.inv(np.asarray(pilot.Q)).real
        res = u * np.exp(0.5j * k0 * (c[0, 0] * x * x + c[1, 1] * y * y))
        field = dataclasses.replace(field, u=res.astype(FIELD_DTYPE), representation="sphere_quad", ref_Q=pilot.Q)
    elif rep == "sphere_exact":
        ref_r = (-KEPLER_F - sw[0], -KEPLER_F - sw[1])
        res = u * np.exp(-1j * sphere_exact_phase(x, y, ref_r, k0, 1.0))
        field = dataclasses.replace(field, u=res.astype(FIELD_DTYPE), representation="sphere_exact", ref_R=ref_r)
    return field, pilot


def test_debye_estimate_does_not_depend_on_the_representation():
    """An astigmatic beam has no single Debye focus whichever way it is held (was 0.87 rad for plane /
    sphere_quad and None for sphere_exact)."""
    for rep in ("plane", "sphere_quad", "sphere_exact"):
        field, pilot = _kepler_astigmatic(rep)
        assert debye_estimate_rad(field, pilot, 2.0 * KEPLER_F) is None, rep
    stig = {
        rep: debye_estimate_rad(*_gaussian_input(-KEPLER_F, KEPLER_W0, GAUSS_WL_UM, KEPLER_N, 4.0, rep), 100.0)
        for rep in ("plane", "sphere_quad", "sphere_exact")
    }
    assert stig["plane"] == pytest.approx(stig["sphere_quad"]) == pytest.approx(stig["sphere_exact"])


def _rotated_beam(theta, n=512, dx=0.008):
    """Intensity of the _astigmatic beam (x waist 50, y waist 80) with its axes rotated by θ."""
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    q = rot @ np.diag([-50 + 2j, -80 + 20j]) @ rot.T
    pilot = PilotState(q, 0.0, 1.0, 0.5, IDENTITY_FRAME)
    x, y = _coords((n, n), dx, dx)
    im = np.linalg.inv(q).imag
    k0 = 2.0 * math.pi / 0.5e-3
    amp = np.exp(0.5 * k0 * (im[0, 0] * x * x + 2.0 * im[0, 1] * x * y + im[1, 1] * y * y))
    field = Field(amp.astype(FIELD_DTYPE), dx, dx, 0.5, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    return field, pilot


def test_rotated_pilot_uses_marginal_widths_and_principal_axes():
    """I2 R3 L5: for an off-diagonal Q the grid-axis width is the marginal one and θ_max follows the
    principal axes (Re(Q_ii) is not s − s_waist there)."""
    field, pilot = _rotated_beam(math.radians(30.0))
    inten = np.abs(field.u).astype(np.float64) ** 2
    x, y = _coords(inten.shape, field.dx, field.dy)
    for i, (coord, marginal) in enumerate(((x[0], inten.sum(axis=0)), (y[:, 0], inten.sum(axis=1)))):
        two_sigma = 2.0 * math.sqrt(float((marginal * coord**2).sum() / marginal.sum()))
        assert _beam_radii(np.asarray(pilot.Q), pilot.wl0_mm)[i] == pytest.approx(two_sigma, rel=MARGINAL_W_REL)
    aligned = theta_max_rad(*_rotated_beam(0.0), 150.0)
    for deg in (30.0, 45.0, 90.0):
        assert theta_max_rad(*_rotated_beam(math.radians(deg)), 150.0) == pytest.approx(aligned, rel=THETA_ROT_REL)


# --- 8. band-limited resampling (R3 L7) ---------------------------------------------------------------

DECIMATE_ABS = 1e-9  # band-limited resampling vs analytic samples (R3 probe2: 3e-16)


@pytest.mark.parametrize("n_fine", [300, 303])
def test_decimate_is_exact_on_a_band_limited_field(n_fine):
    """Resampling to 3x the pitch reproduces the analytic coarse samples and keeps Σ|u|²·d."""
    r, d, w = 3, 1.0, 30.0
    xf = (np.arange(n_fine) - n_fine // 2) * d
    fine = np.exp(-((xf / w) ** 2))[None, :] * np.ones((4, 1))
    n_new = n_fine // r
    coarse = _decimate(fine, r, n_new, axis=1)
    xc = (np.arange(n_new) - n_new // 2) * d * r
    np.testing.assert_allclose(coarse, np.exp(-((xc / w) ** 2))[None, :] * np.ones((4, 1)), rtol=0, atol=DECIMATE_ABS)
    p_fine = float((np.abs(fine) ** 2).sum()) * d
    assert float((np.abs(coarse) ** 2).sum()) * d * r == pytest.approx(p_fine, rel=DECIMATE_ABS)


# --- W5 P3: one side of the focus (out_out without the waist in the span) -------------------------------------

STOP_WL_UM, STOP_A, STOP_FOCUS = 0.53, 2.0, 300.0  # lead / led-section red case: 2 mm stop, focus 300 mm away
STOP_PROFILE_TOL = 0.03  # rel. L2 of the radial profile vs an exact ASM (lead acceptance)


def _stopped_cone(n=512, dx=0.01):
    """Hard-edged disc (r = 2 mm) converging to 300 mm on its pilot sphere (``sphere_quad`` about the pilot)."""
    w0 = STOP_WL_UM * 1e-3 * STOP_FOCUS / (math.pi * STOP_A)
    pilot = pilot_from_waist((w0, w0), (STOP_FOCUS, STOP_FOCUS), 0.0, 1.0, STOP_WL_UM, IDENTITY_FRAME)
    x = (np.arange(n) - n // 2) * dx
    r = np.hypot(x[None, :], x[:, None])
    u = (r <= STOP_A).astype(FIELD_DTYPE)
    field = Field(u, dx, dx, STOP_WL_UM, 1.0, 0.0, "sphere_quad", np.asarray(pilot.Q), None, IDENTITY_FRAME)
    return field, pilot


def _asm_oracle(field, d, n_big=1024, dx=0.005):
    """Exact ASM (pad 2) of the full field of ``_stopped_cone`` over ``d``: intensity on n_big² at ``dx``."""
    k = field.k0_per_mm
    curv = np.linalg.inv(np.asarray(field.ref_Q)).real[0, 0]
    x = (np.arange(n_big) - n_big // 2) * dx
    xx, yy = np.meshgrid(x, x)
    r2 = xx * xx + yy * yy
    u = np.zeros((2 * n_big, 2 * n_big), complex)
    u[n_big // 2 : n_big // 2 + n_big, n_big // 2 : n_big // 2 + n_big] = (r2 <= STOP_A**2) * np.exp(
        -0.5j * k * curv * r2
    )
    f = np.fft.fftfreq(2 * n_big, dx)
    fx, fy = np.meshgrid(f, f)
    kz = np.sqrt(np.maximum(k * k - (2.0 * math.pi) ** 2 * (fx * fx + fy * fy), 0.0))
    out = np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(u)) * np.exp(-1j * (kz - k) * d))
    return np.abs(np.fft.fftshift(out)[n_big // 2 : n_big // 2 + n_big, n_big // 2 : n_big // 2 + n_big]) ** 2, dx


def _radial_profile(intensity, dx, dy, edges):
    ny, nx = intensity.shape
    xx, yy = np.meshgrid((np.arange(nx) - nx // 2) * dx, (np.arange(ny) - ny // 2) * dy)
    idx = np.digitize(np.hypot(xx, yy).ravel(), edges)
    prof = np.bincount(idx, weights=intensity.ravel(), minlength=edges.size + 1)[1 : edges.size]
    prof = prof / np.maximum(np.bincount(idx, minlength=edges.size + 1)[1 : edges.size], 1)
    return prof / (prof * edges[1:] * np.diff(edges)).sum()


@pytest.mark.parametrize("ds", [50.0, 100.0])
def test_one_sided_out_out_runs_one_concentric_leg_and_keeps_the_stopped_disc(ds):
    """A call that ends before the focus (waist plane outside the span) runs one concentric leg on the exact pilot
    sphere: the disc of r = 2·(300 − s)/300 with its edge ringing (rel. L2 ≤ 3 % vs ASM), power kept. Through the
    virtual waist fresnel2's pilot-following waist window (±0.045 mm < Airy r1) kept P 0.84, rel. L2 0.52."""
    field, pilot = _stopped_cone()
    res = pop4(field, pilot, ds, AIR)
    assert res.pop_case == "out_out" and ROUTES[int(res.diagnostics["route"])] == "fresnel"
    assert any("[concentric" in text for _, text in res.warnings) or res.field.representation == "sphere_exact"
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)
    assert not any(code == "energy_loss" for code, _ in res.warnings)
    oracle, odx = _asm_oracle(field, ds)
    edges = np.linspace(0.0, 1.3 * STOP_A * (STOP_FOCUS - ds) / STOP_FOCUS, 80)
    got = _radial_profile(np.abs(res.field.u.astype(complex)) ** 2, res.field.dx, res.field.dy, edges)
    ref = _radial_profile(oracle, odx, odx, edges)
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) <= STOP_PROFILE_TOL


def test_one_sided_pair_keeps_fresnel2_when_the_exact_sphere_would_alias():
    """The PARAXIAL case: a parabolic wavefront at NA 0.22 (a = 41 mm, focus 187.5 mm) on a 64² grid differs from the
    exact sphere by hundreds of radians at the rim; the pair stays fresnel2 (no concentric leg)."""
    a, focus, wl = 41.06, 187.5, 0.532
    w0 = wl * 1e-3 * focus / (math.pi * a)
    pilot = pilot_from_waist((w0, w0), (focus, focus), 0.0, 1.0, wl, IDENTITY_FRAME)
    n, dx = 64, 2.0 * 1.25 * a / 64
    x = (np.arange(n) - n // 2) * dx
    u = (np.hypot(x[None, :], x[:, None]) <= a).astype(FIELD_DTYPE)
    field = Field(u, dx, dx, wl, 1.0, 0.0, "sphere_quad", np.asarray(pilot.Q), None, IDENTITY_FRAME)
    route = segment_route(pilot, 5.0, 0.0)  # θ_max = 0: the PARAXIAL binding (Fresnel route)
    assert route.out_route == "fresnel"
    assert [kind for kind, _, _ in Pop4()._legs(route, field, pilot)] != ["concentric"]


# --- W5 P3b: noise-aware band estimate (rule shared with fresnel2) ----------------------------------------------


STRICT_TAIL = 1e-8  # the pre-D1 BAND_TAIL_REL: the tail where round-off can pass for band


def _plain_band_px(u, axis):
    spec = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(np.asarray(u, np.complex128))))) ** 2
    return max(_tail_half_width_px(spec.sum(axis=1 - axis), STRICT_TAIL), 1)


def test_band_estimate_is_stable_under_round_off_noise():
    """perf-fft FYI: the 1e-8 band tail must not read complex64 round-off as band. A Gaussian (w = 8 px on 1024²)
    stored in complex64, and the same with white noise at 1e-6 of the peak amplitude (a c64 chain's floor and
    then some), give the band of the exact complex128 field; the plain tail rule widens to the noisy floor."""
    n, w = 1024, 8.0
    x = np.arange(n) - n // 2
    g = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (w * w))
    exact = band_half_width_px(g.astype(np.complex128), 1, STRICT_TAIL)
    rng = np.random.default_rng(7)
    noisy = g + 1e-6 * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    for u in (g.astype(FIELD_DTYPE), noisy.astype(FIELD_DTYPE)):
        assert abs(band_half_width_px(u, 1, STRICT_TAIL) - exact) <= 1
        assert abs(band_half_width_px(u, 0, STRICT_TAIL) - exact) <= 1
    assert _plain_band_px(noisy.astype(FIELD_DTYPE), 1) > exact + 20  # what the rule protects against


def test_band_estimate_keeps_a_real_hard_edge_tail():
    """A hard-edged disc's sinc² tail stays above NOISE_FLOOR_REL of the marginal peak: nothing is subtracted and the
    band is the plain tail rule's."""
    n = 512
    x = np.arange(n) - n // 2
    disc = (np.hypot(x[None, :], x[:, None]) <= 60).astype(FIELD_DTYPE)
    assert band_half_width_px(disc, 1, STRICT_TAIL) == _plain_band_px(disc, 1)


def test_band_of_a_complex64_spectrum_is_the_complex128_one():
    """perf-fft repro: the astigmatic case's field before its ASM leg (concentric 0→48) has the same x band at
    BAND_TAIL_REL whether its spectrum is taken from the complex64 or the complex128 samples."""
    field, pilot = _astigmatic()
    u = _to_plane(concentric(field, pilot, 48.0, AIR).field).u
    band = band_half_width_px(u, 1, STRICT_TAIL)
    assert band == band_half_width_px(np.asarray(u, np.complex128), 1, STRICT_TAIL)
    assert band >= 40  # the float32 marginal read 35; float64 reads 45, 43 once its 6e-12 round-off floor is removed


def test_tail_half_width_resolves_a_tail_below_float32_eps():
    """A float32 marginal whose tail fraction lies between 1e-8 and 1e-7: the cumulative sum runs in float64."""
    n = 101
    m = np.zeros(n, np.float32)
    m[n // 2] = 1.0
    m[n // 2 + 20] = 5e-8  # 5e-8 of the power 20 px out
    assert _tail_half_width_px(m, 1e-8) == 20
    assert _tail_half_width_px(m, 1e-7) == 0


# --- W5 P3b D3: concentric → ASM hand-off before the caustic -----------------------------------------------------


def _caustic_disc(n, d=0.011):
    """arch-caustic red_handoff: a hard-edged disc (r 3.6 mm) on its exact sphere R = −93.2 mm, embedded-M² pilot with
    zR 1.1 mm (AC-16's routed beam after LA1131), λ 0.5876 µm."""
    wl, a, radius, zr = 0.5876, 3.6, -93.2, 1.1
    x = (np.arange(n) - n // 2)[None, :] * d
    y = (np.arange(n) - n // 2)[:, None] * d
    u = ((x * x + y * y) <= a * a).astype(FIELD_DTYPE)
    field = Field(u, d, d, wl, 1.0, 0.0, "sphere_exact", None, (radius, radius), IDENTITY_FRAME)
    pilot = PilotState(np.diag([radius + 1j * zr, radius + 1j * zr]), 0.0, 1.0, wl, IDENTITY_FRAME)
    return field, pilot


_CAUSTIC_POP4 = Pop4(grid=GridSpec(n_max=2048), theta_max_rad=0.05, debye_rad=0.0)


@pytest.mark.parametrize("n", [1024, 2048])
@pytest.mark.parametrize("ds", [92.2, 95.8], ids=["before_focus", "past_focus"])
def test_inbound_concentric_leg_hands_off_to_asm_before_its_window_fails(n, ds):
    """The concentric leg into the caustic shrinks its window with |R| while the residual's spread does not: it runs
    only while the scaled window holds that spread (|R| ≥ R_min), then ASM continues (the input zero-padded when the
    cut would come too late for the plane field's sampling). Without it: E 0.95–0.99 with energy_loss."""
    field, pilot = _caustic_disc(n)
    res = _CAUSTIC_POP4(field, pilot, ds, AIR)
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)
    assert not any(code == "energy_loss" for code, _ in res.warnings)


def test_hand_off_is_a_window_adaptation_and_binds_for_replay():
    """With auto_promote off the route's legs are kept (AC-18). The plan of a build call bound into the prop is used
    as it is for another input (replay): the same cut and padding, so the same output grid for a tilted disc."""
    field, pilot = _caustic_disc(1024)
    plan = _CAUSTIC_POP4.handoff_plan(field, pilot, 92.2)
    assert plan is not None and plan[0] is not None  # this call hands off
    off = dataclasses.replace(_CAUSTIC_POP4, grid=GridSpec(n_max=2048, auto_promote=False))
    assert off.handoff_plan(field, pilot, 92.2) is None
    bound = dataclasses.replace(_CAUSTIC_POP4, handoff=plan)
    x = (np.arange(1024) - 512)[None, :] * field.dx
    tilted = dataclasses.replace(field, u=(field.u * np.exp(-1j * field.k0_per_mm * 2e-3 * x)).astype(FIELD_DTYPE))
    a, b = bound(field, pilot, 92.2, AIR), bound(tilted, pilot, 92.2, AIR)
    assert (b.field.u.shape, b.field.dx) == (a.field.u.shape, a.field.dx)
    free = _CAUSTIC_POP4(field, pilot, 92.2, AIR)
    np.testing.assert_array_equal(a.field.u, free.field.u)  # bound == computed for the build's own input


# --- rca-mask C2: a Fresnel1 leg's window and pad from the pre-chirped input's band ---------------------------


def test_hard_disc_fresnel_leg_keeps_the_exact_in_window_power():
    """A hard disc (r 0.4 mm, plane, N 256 at 10 µm, λ 0.5 µm) on a short-zR pilot (w0 50 µm, waist on the input
    plane: ASM 0→zR then a Fresnel leg) over 100 mm: the Fresnel1 leg at pad 2 kept half its alias period and lost
    3.5 % of the power, which an exact ASM keeps inside the same output window; the leg runs at pad 1 when the
    pre-chirped input's band (tail 1e-3) is wider than 1/pad of the grid."""
    wl, n, dx = 0.5, 256, 0.01
    pilot = pilot_from_waist((0.05, 0.05), (0.0, 0.0), 0.0, 1.0, wl, IDENTITY_FRAME)
    x = (np.arange(n) - n // 2) * dx
    u = (np.hypot(x[None, :], x[:, None]) <= 0.4).astype(FIELD_DTYPE)
    field = Field(u, dx, dx, wl, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    res = Pop4(grid=GridSpec(n_max=256, auto_promote=False))(field, pilot, 100.0, AIR)
    big = 4096  # exact ASM on a 41 mm window, then the power inside the pop4 output window
    ub = np.zeros((big, big), complex)
    ub[big // 2 - n // 2 : big // 2 + n // 2, big // 2 - n // 2 : big // 2 + n // 2] = u
    k = 2.0 * math.pi / (wl * 1e-3)
    f = np.fft.fftfreq(big, dx)
    fx, fy = np.meshgrid(f, f)
    kz = np.sqrt(np.maximum(k * k - (2.0 * math.pi) ** 2 * (fx * fx + fy * fy), 0.0))
    out = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(ub)) * np.exp(-1j * (kz - k) * 100.0)))
    xb = (np.arange(big) - big // 2) * dx
    hx, hy = 0.5 * res.field.u.shape[1] * res.field.dx, 0.5 * res.field.u.shape[0] * res.field.dy
    inside = (np.abs(xb)[None, :] <= hx) & (np.abs(xb)[:, None] <= hy)
    exact = float((np.abs(out) ** 2)[inside].sum() / (np.abs(ub) ** 2).sum())
    assert res.diagnostics["energy_ratio"] == pytest.approx(exact, abs=1e-3)
    assert exact > 0.999  # the output window holds the beam


# --- W5 P3 past focus, arch-caustic D5: a caustic Debye leg for an aberrated inbound beam ----------------------


def _aberrated_exit(n=1024, d=0.02, w=4.0, radius=-45.0, kappa=5e-6, r_c=6.0):
    """A lens-exit-like beam (LA1131 at w = 5 mm, routed): a Gaussian w on its exact sphere R with a spherical-
    aberration residual φ = −k·κ·r⁴ (slope 4κr³: 4.3 mrad at r_c = 6 mm, the edge of |u| ≥ 0.1·max), continued with
    that slope beyond r_c so the residual stays sampled (≤ 0.9 rad/px); embedded pilot zR 2 mm."""
    wl = 0.6328
    x = (np.arange(n) - n // 2) * d
    r = np.hypot(x[None, :], x[:, None])
    k = 2.0 * math.pi / (wl * 1e-3)
    phase = -k * kappa * np.where(r <= r_c, r**4, r_c**4 + 4.0 * r_c**3 * (r - r_c))
    u = (np.exp(-r * r / (w * w)) * np.exp(1j * phase)).astype(FIELD_DTYPE)
    field = Field(u, d, d, wl, 1.0, 0.0, "sphere_exact", None, (radius, radius), IDENTITY_FRAME)
    pilot = PilotState(np.diag([radius + 2j, radius + 2j]), 0.0, 1.0, wl, IDENTITY_FRAME)
    return field, pilot


def test_aberrated_inbound_concentric_leg_becomes_a_caustic_debye_leg():
    """D5 gate: the concentric leg into the caustic moves a residual slope δ by δ·z_eff in its scaled frame where a ray
    moves J·δ·z_eff (J = 1/γ³ radially): the angle error e = δ_q·(1 − γ³)·|Δs|/|R_end| > 1e-2·NA (here, the LA1131
    w = 5 exit) sends the leg to Debye at the reference centre, then ASM. A hard disc on its exact sphere (residual
    slope 0) keeps the concentric → ASM hand-off (D3)."""
    pop = Pop4(grid=GridSpec(n_max=2048), theta_max_rad=0.29, debye_rad=0.0)
    field, pilot = _aberrated_exit()
    _, _, route, cur = pop._route(field, pilot, 50.0)
    legs = pop._legs(route, cur, pilot)
    assert legs[0][0] == "debye_caustic" and legs[0][2] == pytest.approx(45.0) and legs[1][0] == "asm", legs
    disc, disc_pilot = _caustic_disc(1024)
    _, _, route, cur = _CAUSTIC_POP4._route(disc, disc_pilot, 92.2)
    assert _CAUSTIC_POP4._legs(route, cur, disc_pilot)[0][0] == "concentric"
    off = dataclasses.replace(pop, grid=GridSpec(n_max=2048, auto_promote=False))
    _, _, route, cur = off._route(field, pilot, 50.0)
    assert off._legs(route, cur, pilot)[0][0] == "concentric"  # a window adaptation: off with auto_promote


def test_caustic_debye_leg_keeps_the_power_and_binds_its_grid():
    """D5 grid: the caustic Debye leg focuses onto a grid sized to the residual's caustic (λ_m·B·|R|, B the residual
    half-band at HANDOFF_TAIL_REL, pitch λ_m/(3·NA)); power kept; the recorded plan carries that grid, so a replay of
    a tilted input on the bound plan lands on the same output grid."""
    pop = Pop4(grid=GridSpec(n_max=2048), theta_max_rad=0.29, debye_rad=0.0)
    field, pilot = _aberrated_exit()
    record: list = []
    res = dataclasses.replace(pop, record=record)(field, pilot, 50.0, AIR)
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)
    leg = next(entry for entry in record if entry[0] == "debye_caustic")
    assert leg[4] is not None  # the caustic grid (shape, dx_out, dx_out)
    x = (np.arange(field.u.shape[1]) - field.u.shape[1] // 2)[None, :] * field.dx
    tilted = dataclasses.replace(field, u=(field.u * np.exp(-1j * field.k0_per_mm * 1e-3 * x)).astype(FIELD_DTYPE))
    bound = dataclasses.replace(pop, plan=tuple(record))
    a, b = bound(field, pilot, 50.0, AIR), bound(tilted, pilot, 50.0, AIR)
    assert (b.field.u.shape, b.field.dx) == (a.field.u.shape, a.field.dx) == (res.field.u.shape, res.field.dx)


def _caustic_cap_notes(res):
    return [text for code, text in res.warnings if code == "energy_loss" and "caustic 창 제한" in text]


def test_caustic_gate_measures_the_full_leg_span():
    """R3d N12: the D5 gate measures e/NA over the leg's full physical span, not over the span up to the D3 cut, which
    the grid cap moves: at n_max = the input N (1024) the cut came earlier, e/NA fell under 1e-2 and D3 ran
    (radius 3.22 mm vs 0.38 mm 5 mm past the centre, with only nyquist notes). The capped call keeps D5 and lands
    within 2 % of the n_max = 2048 radius, or its caustic leg warns the fold (N14: energy_loss "caustic 창 제한")."""
    field, pilot = _aberrated_exit()
    capped, full = (Pop4(grid=GridSpec(n_max=n), theta_max_rad=0.29, debye_rad=0.0) for n in (1024, 2048))
    _, _, route, cur = capped._route(field, pilot, 50.0)
    assert capped._legs(route, cur, pilot)[0][0] == "debye_caustic"
    a, b = capped(field, pilot, 50.0, AIR), full(field, pilot, 50.0, AIR)
    ra, rb = second_moment_radius(a.field)[0], second_moment_radius(b.field)[0]
    assert ra == pytest.approx(rb, rel=0.02) or _caustic_cap_notes(a), (ra, rb, a.warnings)


def test_capped_caustic_focus_matches_the_uncapped_one():
    """rca-asm53 secondary finding (fixed by R3d N12): the κ = 5e-6 exit at n_max 1024 cut its concentric leg early,
    fell back to D3 and focused to r 1.185 mm against 0.0655 mm, silently. At the reference centre (ds 45) the capped
    call now matches the n_max 2048 focus within [ac08].tol_rel, or warns."""
    field, pilot = _aberrated_exit()
    capped, full = (
        Pop4(grid=GridSpec(n_max=n), theta_max_rad=0.29, debye_rad=0.0)(field, pilot, 45.0, AIR) for n in (1024, 2048)
    )
    ra, rb = second_moment_radius(capped.field)[0], second_moment_radius(full.field)[0]
    assert ra == pytest.approx(rb, rel=TOL_RADIUS) or _caustic_cap_notes(capped), (ra, rb, capped.warnings)


def test_capped_caustic_grid_warns_with_the_wanted_n():
    """R3d N3/N14: a caustic grid capped at n_max whose window folds more than ENERGY_LOSS_WARN_REL of the light
    (κ = 2e-5 wants N ≈ 4300; here capped at 1024, fold 1.4 %) says so once, at the leg that folds: ONE power warning,
    the leg's energy_loss "[debye_caustic …] caustic 창 제한" with the wanted and the used N. The following ASM leg's crop
    and the segment total are that same loss and are not warned again (I5 V3d blocker 2: with the ASM filter off there
    were three). A capped grid that folds less carries no cap note (V3d F2). An uncapped leg (the LA1131-like exit,
    κ = 5e-6, wants ≈ 1190 at n_max 2048) has none."""
    field, pilot = _aberrated_exit(kappa=2e-5)
    record: list = []
    pop = Pop4(grid=GridSpec(n_max=1024), theta_max_rad=0.29, debye_rad=0.0, record=record)
    res = pop(field, pilot, 44.0, AIR)
    # V3d F1 / V3e: the oversample-1.5 window folds 4.2 % here, so the grid drops to oversample 1 (fold 1.4 %): its
    # pitch is 1.5× the uncapped λ_m/(3·NA). Keeping 1.5 up to a larger fold gave P 0.9715, radius −17 % at ds 44.
    window = next(entry[4] for entry in record if entry[0] == "debye_caustic")
    assert window[1] == pytest.approx(1.5 * _caustic_grid(field, 1 << 20)[1], rel=1e-9), window
    power = [(code, text) for code, text in res.warnings if code == "energy_loss" or "전력" in text]
    assert len(power) == 1, power
    code, text = power[0]
    assert code == "energy_loss" and text.startswith("[debye_caustic") and "caustic 창 제한" in text, power
    assert "4310" in text and "1024" in text, text
    field, pilot = _aberrated_exit()
    pop = Pop4(grid=GridSpec(n_max=2048), theta_max_rad=0.29, debye_rad=0.0)
    assert not _caustic_cap_notes(pop(field, pilot, 50.0, AIR))


def test_capped_caustic_grid_without_a_fold_keeps_its_far_field_clean():
    """I5 V3d F1: κ = 1.5e-5 wants N ≈ 3550; capped at 2048 its oversample-1.5 window folds nothing, so the grid keeps
    that oversample (only a folding 1.5 window drops it). With the drop, 0.9 % of the power aliased into a far halo
    5 mm past the centre (encircled energy within 0.8 mm 0.991 against 1.000)."""
    field, pilot = _aberrated_exit(kappa=1.5e-5)
    f = Pop4(grid=GridSpec(n_max=2048), theta_max_rad=0.29, debye_rad=0.0)(field, pilot, 50.0, AIR).field
    inten = np.abs(f.u.astype(np.complex128)) ** 2
    x, y = np.meshgrid(
        (np.arange(f.u.shape[1]) - f.u.shape[1] // 2) * f.dx, (np.arange(f.u.shape[0]) - f.u.shape[0] // 2) * f.dy
    )
    assert inten[np.hypot(x, y) <= 0.8].sum() / inten.sum() >= 0.999


@pytest.mark.parametrize("defect", ["astigmatic", "plane"])
def test_bound_caustic_debye_leg_rejects_a_field_it_cannot_map(defect):
    """R3d N13: the caustic Debye leg maps its input by the input's own ref_R[0]; a direct Pop4(plan=...) call with an
    astigmatic sphere or a plane field would be mapped wrongly, so it raises."""
    field, pilot = _aberrated_exit(n=256, d=0.08)
    plan = (("debye_caustic", 0.0, 45.0, 2, _caustic_grid(field, 2048)),)
    bad = (
        dataclasses.replace(field, ref_R=(-45.0, -47.0))
        if defect == "astigmatic"
        else dataclasses.replace(field, representation="plane", ref_R=None)
    )
    with pytest.raises(ValueError, match="caustic"):
        Pop4(grid=GridSpec(n_max=2048), theta_max_rad=0.29, debye_rad=0.0, plan=plan)(bad, pilot, 45.0, AIR)


# --- I5 R3b LOW 5: the hand-off's sampling bound at the cut --------------------------------------------------


def _cut_plane_step(field, pilot, plan):
    """Largest wrapped phase step (rad/px) of the plane field at the hand-off cut, over |u| ≥ 1e-2·max."""
    from optray.wave.propagators.pop4 import _pad_at_least, _to_plane

    s_cut, shape = plan[0], plan[1]
    f = _pad_at_least(field, shape) if shape is not None else field
    plane = _to_plane(concentric(f, pilot, s_cut - field.s_mm, AIR).field)
    u = np.asarray(plane.u, np.complex128)
    lit = np.abs(u) >= 1e-2 * np.abs(u).max()
    step = 0.0
    for axis in (0, 1):
        pair = np.delete(lit, 0, axis=axis) & np.delete(lit, -1, axis=axis)
        d = np.abs(np.angle(np.delete(u, 0, axis=axis) * np.conj(np.delete(u, -1, axis=axis))))
        step = max(step, float(d[pair].max()))
    return step


def test_hand_off_cut_keeps_the_plane_field_within_half_nyquist():
    """R3b LOW 5: in the scaled frame the residual keeps its band B, so at the cut the plane field steps
    d·(h·R/(λ_m·R1²) + B)·2π per pixel: R_max = (1/(4d) − B)·λ_m·R1²/h keeps it ≤ π/2. The old bound scaled B by R/|R1|
    and cut where the plane field stepped 2.34 rad/px (caustic disc, N 1024)."""
    field, pilot = _caustic_disc(1024)
    plan = _CAUSTIC_POP4.handoff_plan(field, pilot, 92.2)
    assert plan is not None and plan[0] is not None
    assert _cut_plane_step(field, pilot, plan) <= 0.5 * math.pi * 1.05


def test_capped_hand_off_padding_warns():
    """R3b LOW 5: when the padding the cut needs is capped at n_max (here the input's own N), the plane field at the cut
    is under-sampled and the call says so (nyquist), where it was silent."""
    field, pilot = _caustic_disc(1024)
    capped = dataclasses.replace(_CAUSTIC_POP4, grid=GridSpec(n_max=1024))
    res = capped(field, pilot, 92.2, AIR)
    assert any(code == "nyquist" and "전환" in text for code, text in res.warnings), res.warnings


# --- W6 perf-fft: lit_phase_step row blocks on threads, same value ----------------------------------------------


def _lit_phase_step_reference(u):
    """The single-pass W5 implementation, the reference of the row-block version."""
    from optray.wave.propagators.pop4 import CAUSTIC_LIT_REL

    a = np.asarray(u)
    inten = a.real * a.real + a.imag * a.imag
    peak = float(inten.max(initial=0.0))
    if peak <= 0.0:
        return 0.0
    lit = inten >= CAUSTIC_LIT_REL * CAUSTIC_LIT_REL * peak
    worst = 0.0
    for pair, nxt, cur in ((lit[:, 1:] & lit[:, :-1], a[:, 1:], a[:, :-1]), (lit[1:] & lit[:-1], a[1:], a[:-1])):
        if pair.any():
            worst = max(worst, float(np.abs(np.angle(nxt[pair] * np.conj(cur[pair]))).max()))
    return worst


@pytest.mark.parametrize("shape", [(1024, 1024), (515, 300), (2, 700), (700, 2), (1, 9), (9, 1), (1, 1), (0, 4)])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_lit_phase_step_equals_the_single_pass_value(shape, dtype):
    from optray.wave.propagators.pop4 import lit_phase_step

    rng = np.random.default_rng(sum(shape))
    ny, nx = shape
    y, x = np.mgrid[0:ny, 0:nx]
    amp = np.exp(-(((x - nx / 2) / max(nx, 1)) ** 2 + ((y - ny / 2) / max(ny, 1)) ** 2) * 6.0)
    u = (amp * np.exp(1j * (0.004 * (x * x + 0.7 * y * y) + 0.3 * rng.standard_normal(shape)))).astype(dtype)
    assert lit_phase_step(u) == _lit_phase_step_reference(u)
    assert lit_phase_step(np.zeros(shape, dtype)) == 0.0
    if u.size:  # the worst pair on a block edge row (the y pair across two row blocks)
        v = u.copy()
        v[ny // 2, :] *= np.exp(2.9j)
        assert lit_phase_step(v) == _lit_phase_step_reference(v)


# --- W6 sub-tolerance ASM leg skip (user/lead decision: SKIP_PHASE_RAD = 1e-2, never across a waist) -----------

LED_SKIP_REL_L2 = 5e-4  # LED full tier, skipped vs unskipped (measured 3.4e-4)


def test_leg_phase_follows_the_gaussian_band():
    from optray.wave.propagators.pop4 import leg_phase_rad

    w0, n, dx = 0.05, 256, 0.004  # sin θ ≈ λ·B, B ≈ the 1e-6 tail of exp(−2π²w0²f²)
    field, _ = _gaussian_input(0.0, w0, GAUSS_WL_UM, n, n * dx / 2, "plane")
    wl = GAUSS_WL_UM * 1e-3
    b_tail = math.sqrt(math.log(1e6) / 2.0) / (math.pi * w0)
    for d in (1e-4, 1e-3):
        phase = leg_phase_rad(field, d, 1.0)
        want = 2 * math.pi / wl * d * (1 - math.sqrt(1 - 2 * (wl * b_tail) ** 2))
        assert phase == pytest.approx(want, rel=0.25)
        assert leg_phase_rad(field, -d, 1.0) == phase


def test_long_legs_take_the_nyquist_bound_without_a_band_estimate(monkeypatch):
    import optray.wave.propagators.pop4 as P

    field, _ = _gaussian_input(0.0, 0.05, GAUSS_WL_UM, 256, 0.5, "plane")
    monkeypatch.setattr(P, "band_half_width_px", lambda *a, **k: pytest.fail("band estimate on a long leg"))
    assert P.leg_phase_rad(field, 50.0, 1.0) > P.SKIP_BOUND_RAD


def test_no_skip_across_a_pilot_waist():
    import optray.wave.propagators.pop4 as P

    field, pilot = _gaussian_input(-1e-4, 0.5, GAUSS_WL_UM, 128, 2.0, "plane")  # waist 0.1 µm ahead
    assert P.leg_phase_rad(field, 2e-4, 1.0) < P.SKIP_PHASE_RAD  # tiny phase, but the waist is inside
    assert not P._skippable(field, pilot, -1e-4, 1e-4, AIR)
    assert P._skippable(field, pilot, -1e-4, -0.5e-4, AIR)


def _led_full_tier_replays():
    import optray.sources.led_section as ls
    from optray.contracts.engine_api import ENTRYPOINTS
    from optray.contracts.source_imaging_types import LedSource, Spectrum
    from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface
    from optray.glass.catalog import default_glass_provider

    c = _AC["ac19"]
    led = LedSource(
        emitter_mm=tuple(c["led_emitter_mm"]),
        spectrum=Spectrum(center_um=c["led_center_nm"] * 1e-3, fwhm_um=c["led_fwhm_nm"] * 1e-3),
        pattern=c["led_pattern"],
        pattern_param=1.0,
        distance_mm=200.0,
    )
    lens = build_system(
        [
            make_surface(0, thickness=200.0),
            paraxial_surface(1, 100.0, 200.0, aperture_radius_mm=5.0, is_stop=True),
            make_surface(2),
        ],
        wavelengths_um=(c["led_center_nm"] * 1e-3,),
    )
    module, name = ENTRYPOINTS["wave_pipeline"].split(":")
    fac = getattr(__import__(module, fromlist=[name]), name)
    cache, plane = ls._build(lens, default_glass_provider(), led, 0.53, GridSpec(), False, None, fac)
    na = ls.cone_na(lens, led)
    out = []
    for x in (0.0, 0.25):
        r = cache.replay(ls.point_field(plane, led, 0.53, (x, 0.0), na=na)[0], 200.0)
        out.append((np.asarray(r.u), [code for code, _ in cache.replay_warnings()]))
    plans = [step.frozen(step.start, step.length).plan for step in cache.chain if hasattr(step, "frozen")]
    return out, cache.at(200.0), plans


@pytest.mark.slow
def test_led_full_tier_skip_stays_within_5e_4_of_the_unskipped_path(monkeypatch):
    import optray.wave.propagators.pop4 as P
    from optray.wave import fft as wfft

    skipped, at_s, plans = _led_full_tier_replays()
    assert any(row[0] == "skip" for plan in plans if plan for row in plan)  # the build recorded it
    np.testing.assert_array_equal(skipped[0][0], at_s.u)  # the replay follows the build's plan
    monkeypatch.setattr(P, "SKIP_PHASE_RAD", 0.0)
    wfft.kernel_cache.clear()
    full, _, plans0 = _led_full_tier_replays()
    assert not any(row[0] == "skip" for plan in plans0 if plan for row in plan)
    for (u_skip, w_skip), (u_full, w_full) in zip(skipped, full, strict=True):
        assert w_skip == w_full
        a, b = u_full.astype(np.complex128), u_skip.astype(np.complex128)
        assert np.linalg.norm(b - a) / np.linalg.norm(a) <= LED_SKIP_REL_L2


LASER_SKIP_FIELD_REL_L2 = 5e-4  # AC-9 f/10 focus, skipped vs unskipped field (measured 3.44e-4)
LASER_SKIP_INTENSITY_REL_L2 = 1e-5  # the same, |u|² (measured 3.1e-6)
LASER_SKIP_AIRY_R1_REL = 1e-5  # Airy r₁ of the focus (measured 7.18435 vs 7.18436 µm)


def _laser_sections(make, n_planes=7):
    """(skip rows in the build's frozen plans, [(s, at(s) as complex128, warning codes)]) of the cache ``make()``."""
    from optray.wave import fft as wfft

    wfft.clear_caches()
    cache = make()
    rows = sum(
        row[0] == "skip"
        for st in cache.chain
        if hasattr(st, "frozen")
        for row in (st.frozen(st.start, st.length).plan or ())
    )
    lo, hi = cache.s_range()
    planes = [float(s) for s in np.linspace(lo, hi, n_planes)]
    return rows, [(s, cache.at(s), [code for code, _ in cache.warnings_at(s)]) for s in planes]


def _la1131_c1():
    from optray.contracts.source_imaging_types import LaserSource
    from optray.glass.catalog import default_glass_provider
    from optray.wave import pipeline as pl
    from tests.unit.wave import test_pipeline_replay_oracle as R

    glass = default_glass_provider()
    la = pl._resolve("load_zmx")(R.DATA / "LA1131.zmx").system
    src = LaserSource(R.WL_UM, (1.0, 1.0), 0.0, (1.0, 1.0))
    plane = pl.WavePipeline(la, glass, src, GridSpec(), "ray").input_plane()
    tem00 = R._tem00_input(plane, 1.0, 0.0)
    return pl.WavePipeline(la, glass, src, GridSpec(), "ray", input_field=tem00).build_cache()


def _ac09_paraxial_f10():
    from optray.contracts.source_imaging_types import PlaneWaveSource
    from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface
    from optray.glass.catalog import default_glass_provider
    from optray.wave import pipeline as pl

    c = _AC["ac09"]["paraxial"]
    a = c["aperture_diameter_mm"] / 2.0
    lens = build_system(
        [
            make_surface(0, thickness=math.inf),
            paraxial_surface(1, c["f_mm"], c["f_mm"], aperture_radius_mm=a, is_stop=True),
            make_surface(2),
        ],
        wavelengths_um=(c["lambda_um"],),
        enpd_mm=2.0 * a,
    )
    source = PlaneWaveSource(wl_um=c["lambda_um"], diameter_mm=c["aperture_diameter_mm"])
    return pl.WavePipeline(lens, default_glass_provider(), source, GridSpec(), "ray").build_cache()


@pytest.mark.slow
def test_laser_paths_keep_the_leg_skip_within_its_pinned_bounds(monkeypatch):
    """User decision (W6, via the lead): "the sub-tolerance leg skip stays on ALL paths, laser included, since the
    criterion is physical (phase < 1e-2 rad)". Pinned against SKIP_PHASE_RAD = 0 on two laser builds:

    - LA1131 C1 (TEM00 w = 1 mm, waist on SURF 1): the build records no skip, so at() is bit-identical with equal
      warnings at every plane;
    - AC-9 paraxial f/10: the only skipped leg is the ZERO-LENGTH ASM tail 100 → 100 after the Fresnel leg into the
      focus (physically the identity). The skip drops only that leg's band-limit/pad/crop round trip: field rel L2
      3.44e-4 at the focus (a near-uniform 3e-4 rad phase), intensity 3.1e-6, Airy r₁ 7.18435 vs 7.18436 µm.
    """
    import optray.wave.propagators.pop4 as P

    for make, exact in ((_la1131_c1, True), (_ac09_paraxial_f10, False)):
        rows, skipped = _laser_sections(make)
        with monkeypatch.context() as m:
            m.setattr(P, "SKIP_PHASE_RAD", 0.0)
            rows0, full = _laser_sections(make)
        assert rows0 == 0 and rows == (0 if exact else 1)
        for (s, f_skip, w_skip), (_, f_full, w_full) in zip(skipped, full, strict=True):
            assert w_skip == w_full, s
            a, b = f_full.u.astype(np.complex128), f_skip.u.astype(np.complex128)
            if exact:
                np.testing.assert_array_equal(b, a)
                continue
            assert (f_skip.dx, f_skip.dy) == (f_full.dx, f_full.dy)
            assert np.linalg.norm(b - a) / np.linalg.norm(a) <= LASER_SKIP_FIELD_REL_L2, s
            i_skip, i_full = np.abs(b) ** 2, np.abs(a) ** 2
            assert np.linalg.norm(i_skip - i_full) / np.linalg.norm(i_full) <= LASER_SKIP_INTENSITY_REL_L2, s
        if not exact:
            r_skip, r_full = airy_first_zero(skipped[-1][1]), airy_first_zero(full[-1][1])
            assert abs(r_skip / r_full - 1.0) <= LASER_SKIP_AIRY_R1_REL


# --- W6 option (a): one widened ASM leg for an astigmatic concentric route (lead decision) ---------------------


@pytest.mark.parametrize("nx", [512, 1024])
def test_astigmatic_route_runs_as_one_widened_asm_leg(nx):
    from optray.wave.propagators.pop4 import SINGLE_ASM_ROUTE_NOTE

    field, pilot = _astigmatic(nx=nx)
    record = []
    res = Pop4(theta_max_rad=ASTIG_THETA, record=record)(field, pilot, 150.0, AIR)
    assert [row[0] for row in record] == ["asm"] and (record[0][1], record[0][2]) == (0.0, 150.0)
    assert res.field.representation == "plane" and (res.field.dx, res.field.dy) == (field.dx, field.dy)
    rms, worst = _errors(res.field, 100.0, 70.0, 2.0, 20.0)
    assert rms <= TOL_RMS_WAVES and worst < ASTIG_MAX_REL
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)
    notes = [t for c, t in res.warnings if c == "fresnel_invalid"]
    assert notes and all(SINGLE_ASM_ROUTE_NOTE in t and "concentric" not in t for t in notes)
    assert ("grid_promoted" in [c for c, _ in res.warnings]) == (nx == 512)  # only a real widening warns
    replay = Pop4(theta_max_rad=ASTIG_THETA, plan=tuple(record))(field, pilot, 150.0, AIR)  # a replay follows it
    np.testing.assert_array_equal(replay.field.u, res.field.u)
    assert [w for w in replay.warnings if w[0] == "fresnel_invalid"] == [
        w for w in res.warnings if w[0] == "fresnel_invalid"
    ]


def test_astigmatic_route_is_kept_when_one_asm_leg_needs_a_coarser_pitch():
    field, pilot = _astigmatic()
    record = []
    res = Pop4(grid=GridSpec(n_max=600), theta_max_rad=ASTIG_THETA, record=record)(field, pilot, 150.0, AIR)
    assert [row[0] for row in record] == ["concentric", "asm", "concentric"]
    assert any("concentric 경로 사용" in t for c, t in res.warnings if c == "fresnel_invalid")


def test_rotated_astigmatic_pilot_keeps_the_route():
    """The gate needs the pilot's principal axes on the grid axes (the widened window and the edge-phase check are
    per grid axis): the same beam unrotated passes it, rotated by 0.3 rad it does not."""
    from optray.wave.propagators.pop4 import _single_asm_fits

    field, pilot = _astigmatic()
    c, s_ = math.cos(0.3), math.sin(0.3)
    rot = np.array([[c, -s_], [s_, c]])
    rotated = PilotState(rot @ np.asarray(pilot.Q) @ rot.T, 0.0, 1.0, pilot.wl0_um, IDENTITY_FRAME)
    assert rotated.axes_angle_rad != 0.0
    assert _single_asm_fits(segment_route(pilot, 150.0, ASTIG_THETA), field, pilot, GridSpec())
    route = segment_route(rotated, 150.0, ASTIG_THETA)
    assert not _single_asm_fits(route, field, rotated, GridSpec())


def test_stigmatic_beam_keeps_the_concentric_route():
    """One sphere: the waists coincide, so the gate does not apply (the concentric scaled frame is the right tool)."""
    from optray.wave.propagators.pop4 import _single_asm_fits

    field, pilot = _gaussian_input(-200.0, 0.02, GAUSS_WL_UM, 256, 3.0, "plane")
    route = segment_route(pilot, 150.0, ASTIG_THETA)
    assert not _single_asm_fits(route, field, pilot, GridSpec())


# --- W6 perf-fft: a widened ASM window gets a fast padded FFT length ------------------------------------------

FAST_WINDOW_REL_L2 = 1e-3  # astigmatic route, fast vs exact window, common window (measured 4.6e-4 / 1.8e-4)


def test_fit_window_rounds_a_widened_axis_to_a_fast_padded_length():
    from scipy.fft import next_fast_len

    field, pilot = _astigmatic()
    mid = concentric(field, pilot, 48.0, AIR)
    plane = _as_plane(mid.field)
    wide, note = _fit_window(plane, mid.pilot, 52.0, 2048, pad=2)
    assert note is not None and note[0] == "grid_promoted"
    for axis in (0, 1):
        n_new = wide.u.shape[axis]
        if n_new != plane.u.shape[axis]:  # widened: its padded FFT length is fast
            assert next_fast_len(2 * n_new) == 2 * n_new and n_new % 2 == 0
    small, small_pilot = _gaussian_input(0.0, 0.1, GAUSS_WL_UM, 250, 1.0, "plane")  # ±10 w, zR 50 mm
    same, none = _fit_window(small, small_pilot, 1.0, 2048, pad=2)  # nothing grows: grid kept, no warning
    assert none is None and same.u.shape == small.u.shape == (250, 250)


def test_fit_window_keeps_the_exact_count_when_the_fast_one_passes_n_max(monkeypatch):
    import optray.wave.propagators.pop4 as P

    field, pilot = _astigmatic()
    mid = concentric(field, pilot, 48.0, AIR)
    plane = _as_plane(mid.field)
    exact, _ = _fit_window(plane, mid.pilot, 52.0, 2048, pad=2)
    monkeypatch.setattr(P.wfft, "fast_pad_cells", lambda n, pad: n + 10_000)  # never within n_max
    capped, _ = _fit_window(plane, mid.pilot, 52.0, 2048, pad=2)
    assert all(c <= 2048 for c in capped.u.shape) and capped.u.shape[0] <= exact.u.shape[0]


@pytest.mark.parametrize("nx", [512, 1024])
def test_fast_window_route_matches_the_exact_window_route(monkeypatch, nx):
    import optray.wave.propagators.pop4 as P

    field, pilot = _astigmatic(nx=nx)
    fast = Pop4(theta_max_rad=ASTIG_THETA)(field, pilot, 150.0, AIR)
    monkeypatch.setattr(P.wfft, "fast_pad_cells", lambda n, pad: n)
    exact = Pop4(theta_max_rad=ASTIG_THETA)(field, pilot, 150.0, AIR)
    assert [c for c, _ in fast.warnings] == [c for c, _ in exact.warnings]
    sh = tuple(min(a, b) for a, b in zip(fast.field.u.shape, exact.field.u.shape, strict=True))

    def crop(u):
        oy, ox = (u.shape[0] - sh[0]) // 2, (u.shape[1] - sh[1]) // 2
        return u[oy : oy + sh[0], ox : ox + sh[1]].astype(np.complex128)

    a, b = crop(exact.field.u), crop(fast.field.u)
    assert np.linalg.norm(b - a) / np.linalg.norm(a) <= FAST_WINDOW_REL_L2
    for res in (fast, exact):
        rms, worst = _errors(res.field, 100.0, 70.0, 2.0, 20.0)
        assert rms <= TOL_RMS_WAVES and worst < ASTIG_MAX_REL


# --- W6 zero-border zoom: a Fresnel1 leg from its nonzero core onto the pad path's grid (lead decision) ---------

ZOOM_REL_L2 = 1e-6  # zoom vs padded FFT on the same output grid (measured 3.5e-7 on the LED geometry)


def _padded_fresnel_input(n_core=96, n_grid=320):
    """A converging Gaussian (waist 60 mm ahead) on an n_core² core, zero-padded to n_grid² (pipeline focus padding)."""
    field, pilot = _gaussian_input(-60.0, 0.05, GAUSS_WL_UM, n_core, 0.6, "plane")
    big = np.zeros((n_grid, n_grid), FIELD_DTYPE)
    o = n_grid // 2 - n_core // 2
    big[o : o + n_core, o : o + n_core] = field.u
    return dataclasses.replace(field, u=big), pilot


def _fresnel_leg(field, pilot, d, monkeypatch=None, zoom=True):
    import optray.wave.propagators.pop4 as P

    if not zoom:
        monkeypatch.setattr(P, "ZOOM_CORE_MAX_FRACTION", 0.0)
    plan = (("fresnel", field.s_mm, field.s_mm + d, 2, None),)
    return Pop4(theta_max_rad=0.001, plan=plan)(field, pilot, d, AIR)


@pytest.mark.parametrize("d", [59.0, 40.0])
def test_zero_border_zoom_equals_the_padded_fft_on_the_same_grid(monkeypatch, d):
    field, pilot = _padded_fresnel_input()
    zoomed = _fresnel_leg(field, pilot, d)
    padded = _fresnel_leg(field, pilot, d, monkeypatch, zoom=False)
    assert zoomed.field.u.shape == padded.field.u.shape
    assert (zoomed.field.dx, zoomed.field.dy, zoomed.field.representation) == (
        padded.field.dx,
        padded.field.dy,
        padded.field.representation,
    )
    a, b = padded.field.u.astype(np.complex128), zoomed.field.u.astype(np.complex128)
    assert np.linalg.norm(b - a) / np.linalg.norm(a) <= ZOOM_REL_L2
    assert zoomed.warnings == padded.warnings
    assert zoomed.diagnostics["nyquist_ratio"] == pytest.approx(padded.diagnostics["nyquist_ratio"], rel=1e-12)


def test_zero_border_zoom_needs_a_small_core():
    from optray.wave.propagators.pop4 import _zero_border_zoom

    field, _ = _padded_fresnel_input(n_core=200, n_grid=320)  # core 200/320 > 0.5 of the window
    assert _zero_border_zoom(field, 2, 50.0, AIR) is None
    small, _ = _padded_fresnel_input(n_core=96, n_grid=320)
    core, grid = _zero_border_zoom(small, 2, 50.0, AIR)
    assert core.u.shape[0] <= 160 and grid[0] == (320, 320)
    assert np.sum(np.abs(core.u) ** 2) == pytest.approx(np.sum(np.abs(small.u) ** 2), rel=1e-12)  # only zeros left


@pytest.mark.slow
def test_led_full_tier_zero_border_zoom_stays_within_1e_6(monkeypatch):
    import optray.wave.propagators.pop4 as P
    from optray.wave import fft as wfft

    zoomed, _, _ = _led_full_tier_replays()
    monkeypatch.setattr(P, "ZOOM_CORE_MAX_FRACTION", 0.0)
    wfft.kernel_cache.clear()
    padded, _, _ = _led_full_tier_replays()
    for (u_z, w_z), (u_p, w_p) in zip(zoomed, padded, strict=True):
        assert w_z == w_p and u_z.shape == u_p.shape
        a, b = u_p.astype(np.complex128), u_z.astype(np.complex128)
        assert np.linalg.norm(b - a) / np.linalg.norm(a) <= ZOOM_REL_L2


# --- drain #6: a leg another leg follows is kept (leg_cache) ----------------------------------------------------------


def _tight_waist(n=128, dx=0.0005, w0=0.002):
    """A 2 µm waist on its waist plane: past zR the route is ASM through the region, then concentric."""
    pilot = pilot_from_waist((w0, w0), (0.0, 0.0), 0.0, 1.0, GAUSS_WL_UM, IDENTITY_FRAME)
    x = (np.arange(n) - n // 2) * dx
    u = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / w0**2).astype(FIELD_DTYPE)
    return Field(u, dx, dx, GAUSS_WL_UM, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME), pilot


@pytest.mark.parametrize("bound", [False, True], ids=["planned", "bound_plan"])
def test_an_asm_leg_another_leg_follows_is_kept_and_its_calls_stay_bit_identical(bound, monkeypatch):
    """The ASM leg through the region (waist → zR) is the same for every plane past it: the second call from the same
    input (planned, or on a bound plan as a replay runs) takes it from ``leg_cache`` (one AngularSpectrum run, not
    two) and both calls equal fresh ones (nothing kept) bit for bit; a last leg (a plane inside the region) is not
    kept."""
    from optray.wave.propagators import asm as asm_mod
    from optray.wave.propagators import pop4 as pop4_mod

    f, p = _tight_waist()
    prop = Pop4(grid=GridSpec(n=128, preview_n=64, auto_promote=False))
    planes = (0.2, 0.15)
    calls = []
    with monkeypatch.context() as m:
        m.setattr(pop4_mod, "leg_cache", pop4_mod.wfft.KernelCache(0))  # nothing kept: the fresh calls
        fresh = []
        for ds in planes:
            record: list = []
            fresh.append(dataclasses.replace(prop, record=record)(f, p, ds, AIR))
            assert [row[0] for row in record] == ["asm", "concentric"]
            calls.append(dataclasses.replace(prop, plan=tuple(record)) if bound else prop)
    runs = []
    real = asm_mod.AngularSpectrum.__call__
    monkeypatch.setattr(asm_mod.AngularSpectrum, "__call__", lambda self, *a: runs.append(1) or real(self, *a))
    pop4_mod.leg_cache.clear()
    for call, ds, want in zip(calls, planes, fresh, strict=True):
        res = call(f, p, ds, AIR)
        np.testing.assert_array_equal(res.field.u, want.field.u)
        assert (res.field.dx, res.field.ref_R, res.field.frame) == (want.field.dx, want.field.ref_R, want.field.frame)
        assert res.diagnostics == want.diagnostics and res.warnings == want.warnings
    assert runs == [1] and pop4_mod.leg_cache.info().hits == 1
    pop4_mod.leg_cache.clear()
    prop(f, p, 0.01, AIR)  # inside the region: one ASM leg, the last
    assert pop4_mod.leg_cache.info().entries == 0
