"""Fresnel-invalid POP routes (wave/pilot.segment_route) executed step by step with the real
propagators and compared with the analytic Gaussian beam (review R5 HIGH).

Each returned ``RouteStep`` is run with its propagator (``asm``, ``concentric``, ``debye``,
``fresnel1``); between steps the field is converted only where a propagator needs another
representation (``sphere_exact`` -> ``plane`` for ASM, ``plane`` -> ``sphere_exact`` for Debye).
The beams are paraxial (the analytic Gaussian is exact for them); ``θ_max`` is passed large on purpose,
as W4's a2 rays would report for a fast aperture, so the routes are the Fresnel-invalid ones.
"""

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import (
    DEBYE_THRESHOLD_RAD,
    Field,
    Medium,
    PilotState,
    pilot_from_waist,
    sphere_exact_phase,
)
from optray.wave.metrics import second_moment_radius
from optray.wave.pilot import debye_criterion_rad, segment_route
from optray.wave.propagators.asm import asm
from optray.wave.propagators.concentric import concentric
from optray.wave.propagators.debye import debye, subtract_reference_sphere
from optray.wave.propagators.fresnel1 import fresnel1

_AC = tomllib.loads((Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
WL_UM = _AC["ac10"]["free_space_lambda_um"]
WL_MM = WL_UM * 1e-3
K0 = 2.0 * math.pi / WL_MM
TOL_POWER = _AC["ac10"]["tol_rel_power"]  # |P_out/P_in − 1|
TOL_RMS_WAVES = _AC["operator"]["concentric"]["tol_rms_waves"]  # λ/20, phase vs the analytic beam
TOL_RADIUS = _AC["ac08"]["tol_rel"]  # second-moment radius vs the analytic w(z)
AIR = Medium(1.0, None)
N_GRID = 256
WINDOW_W = 4.0  # input half-window in beam radii (tail exp(−2·16) of the peak intensity)

_RUN = {"asm": asm, "concentric": concentric, "fresnel": fresnel1}


def _coords(n, dx, dy):
    c = np.arange(n) - n // 2
    return c[None, :] * dx, c[:, None] * dy


def _gauss(x, y, z, z_r):
    """Analytic e^{−ikz} envelope, waist amplitude 1 at z = 0: (i·zR/q)·exp(−i·k0·r²/(2q)), q = z + i·zR."""
    q = z + 1j * z_r
    return (1j * z_r / q) * np.exp(-1j * K0 * (x * x + y * y) / (2.0 * q))


def _w(z, w0, z_r):
    return w0 * math.sqrt(1.0 + (z / z_r) ** 2)


def _plane_u(f: Field) -> np.ndarray:
    """Full envelope on the field's own grid (sphere_exact reference restored)."""
    u = f.u.astype(np.complex128)
    if f.representation == "sphere_exact":
        x, y = _coords(u.shape[0], f.dx, f.dy)
        u = u * np.exp(1j * sphere_exact_phase(x, y, f.ref_R, f.k0_per_mm, f.n))
    else:
        assert f.representation == "plane"
    return u


def _as_plane(f: Field) -> Field:
    if f.representation == "plane":
        return f
    return Field(_plane_u(f).astype(np.complex64), f.dx, f.dy, f.wl0_um, f.n, f.s_mm, "plane", None, None, f.frame)


def _execute(route, field: Field, pilot: PilotState):
    """Run every step of ``route``; return the end field and every step's PropResult."""
    results = []
    for st in route.steps:
        assert field.s_mm == pytest.approx(st.s_from_mm, abs=1e-9) and pilot.s_mm == field.s_mm
        ds = st.s_to_mm - st.s_from_mm
        if st.kind == "asm":
            res = asm(_as_plane(field), pilot, ds, AIR)
        elif st.kind == "debye":
            if field.representation == "plane":
                r_ref = field.s_mm - pilot.s_waist_mm[0]
                field = subtract_reference_sphere(field, r_ref)
            res = debye(field, pilot, ds, AIR)
        else:
            res = _RUN[st.kind](field, pilot, ds, AIR)
        results.append(res)
        field, pilot = res.field, res.pilot
    assert field.s_mm == pytest.approx(route.steps[-1].s_to_mm, abs=1e-9)
    return field, results


def _wrms_waves(err, weight):
    """Intensity-weighted RMS phase error (waves), piston kept: a wrong Gouy phase fails too."""
    w = weight / weight.sum()
    return math.sqrt(float((w * err**2).sum())) / (2.0 * math.pi)


def _compare(out: Field, z_end, w0, z_r, p_in):
    u = _plane_u(out)
    x, y = _coords(u.shape[0], out.dx, out.dy)
    exact = _gauss(x, y, z_end, z_r)
    weight = np.abs(exact) ** 2
    assert _wrms_waves(np.angle(u * np.conj(exact)), weight) <= TOL_RMS_WAVES
    p_out = float((np.abs(u) ** 2).sum()) * out.dx * out.dy
    assert p_out / p_in == pytest.approx(1.0, abs=TOL_POWER)
    wx, wy = second_moment_radius(_as_plane(out))
    assert wx == pytest.approx(_w(z_end, w0, z_r), rel=TOL_RADIUS)
    assert wy == pytest.approx(_w(z_end, w0, z_r), rel=TOL_RADIUS)


def _assert_clean(results):
    for res in results:
        codes = [code for code, _ in res.warnings]
        assert "energy_loss" not in codes and "nyquist" not in codes and "pop_case_mismatch" not in codes, codes


# --- review R5: in→out through the waist, Fresnel-invalid ------------------------------------------


def test_r5_case_executes_and_matches_the_analytic_gaussian():
    """Q = (−2 + 6.34i)·I, ds = 20, θ = 0.3: ASM to the Rayleigh boundary, then concentric."""
    pilot = PilotState(complex(-2.0, 6.34) * np.eye(2), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    sw, z_r = pilot.s_waist_mm[0], pilot.zR_mm[0]
    w0 = math.sqrt(z_r * WL_MM / math.pi)
    route = segment_route(pilot, 20.0, 0.3)
    assert [st.kind for st in route.steps] == ["asm", "concentric"]

    dx = WINDOW_W * _w(0.0 - sw, w0, z_r) / (N_GRID // 2)
    x, y = _coords(N_GRID, dx, dx)
    u0 = _gauss(x, y, 0.0 - sw, z_r)
    p_in = float((np.abs(u0) ** 2).sum()) * dx * dx
    field = Field(u0.astype(np.complex64), dx, dx, WL_UM, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    out, results = _execute(route, field, pilot)
    assert out.representation == "sphere_exact" and out.s_mm == pytest.approx(20.0)
    _compare(out, 20.0 - sw, w0, z_r, p_in)
    _assert_clean(results)


# --- Kepler-expander-like through-focus segment ------------------------------------------------------

KEPLER_F = 50.0  # first lens focal length: segment lens -> focus -> second lens at 2f
KEPLER_W0 = 0.01  # focal waist (input beam w ≈ 1 mm at the lens)
KEPLER_THETA = 0.1  # a2-ray angle of the filled aperture: ε_F ≈ 12 rad over 100 mm
KEPLER_APERTURE = 3.0  # semi-aperture for the Debye criterion (3 w at the lens)


def _kepler_input():
    z_r = math.pi * KEPLER_W0**2 / WL_MM
    pilot = pilot_from_waist((KEPLER_W0, KEPLER_W0), (KEPLER_F, KEPLER_F), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    dx = WINDOW_W * _w(-KEPLER_F, KEPLER_W0, z_r) / (N_GRID // 2)
    x, y = _coords(N_GRID, dx, dx)
    full = _gauss(x, y, -KEPLER_F, z_r)
    p_in = float((np.abs(full) ** 2).sum()) * dx * dx
    ref_r = (-KEPLER_F, -KEPLER_F)  # converging sphere centred on the waist
    res = full * np.exp(-1j * sphere_exact_phase(x, y, ref_r, K0, 1.0))
    field = Field(res.astype(np.complex64), dx, dx, WL_UM, 1.0, 0.0, "sphere_exact", None, ref_r, IDENTITY_FRAME)
    return field, pilot, z_r, p_in


def test_kepler_through_focus_concentric_asm_concentric():
    field, pilot, z_r, p_in = _kepler_input()
    route = segment_route(pilot, 2.0 * KEPLER_F, KEPLER_THETA)
    assert route.case == "out_out" and route.out_route == "concentric"
    assert [(st.kind, st.s_to_mm) for st in route.steps] == [
        ("concentric", pytest.approx(KEPLER_F - z_r)),
        ("asm", pytest.approx(KEPLER_F + z_r)),
        ("concentric", 2.0 * KEPLER_F),
    ]
    out, results = _execute(route, field, pilot)
    _compare(out, KEPLER_F, KEPLER_W0, z_r, p_in)
    _assert_clean(results)
    assert [res.pop_case for res in results] == ["out_in", "in_in", "in_out"]


def test_kepler_through_focus_debye_then_concentric():
    field, pilot, z_r, p_in = _kepler_input()
    d_rad = debye_criterion_rad(1.0, WL_UM, KEPLER_APERTURE, KEPLER_F)
    assert d_rad > DEBYE_THRESHOLD_RAD
    route = segment_route(pilot, 2.0 * KEPLER_F, KEPLER_THETA, debye_rad=d_rad)
    assert route.out_route == "debye"
    assert [(st.kind, st.s_to_mm) for st in route.steps] == [
        ("debye", pytest.approx(KEPLER_F + z_r)),
        ("concentric", 2.0 * KEPLER_F),
    ]
    out, results = _execute(route, field, pilot)
    _compare(out, KEPLER_F, KEPLER_W0, z_r, p_in)
    _assert_clean(results)
