"""Behaviour shared by all five propagators (wave/propagators/_common.py, contract v1.2/v1.3):
input invariants, typed ``PropResult.pop_case``, the ``energy_loss`` warning and the contract frame step."""

import math
import tomllib
from pathlib import Path
from typing import get_args

import numpy as np
import pytest

from optray.contracts.optics_types import Frame
from optray.contracts.wave_types import (
    ENERGY_LOSS_WARN_REL,
    Field,
    Medium,
    PopCase,
    pilot_from_waist,
    sphere_exact_phase,
)
from optray.wave.pilot import pop_case
from optray.wave.propagators.asm import asm
from optray.wave.propagators.concentric import ConcentricTransfer, concentric
from optray.wave.propagators.debye import DebyeFocus, debye
from optray.wave.propagators.fresnel1 import fresnel1
from optray.wave.propagators.fresnel2 import TwoStepFresnel, fresnel2

_AC = tomllib.loads((Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
WL_UM = _AC["ac10"]["free_space_lambda_um"]
WL_MM = WL_UM * 1e-3
K0 = 2.0 * math.pi / WL_MM
TOL_POWER = _AC["ac10"]["tol_rel_power"]
W0 = 0.05  # waist at s = 0, zR ≈ 12.4 mm
Z_R = math.pi * W0**2 / WL_MM
AIR = Medium(1.0, None)
_C, _S = math.cos(0.3), math.sin(0.3)
TILTED = Frame(((_C, 0.0, _S, 1.0), (0.0, 1.0, 0.0, 2.0), (-_S, 0.0, _C, 3.0), (0.0, 0.0, 0.0, 1.0)))


def _gauss(n, dx, s):
    c = (np.arange(n) - n // 2) * dx
    x, y = c[None, :], c[:, None]
    q = s + 1j * Z_R
    return (1j * Z_R / q) * np.exp(-1j * K0 * (x * x + y * y) / (2.0 * q)), x, y


def _setup(s, n, dx, rep):
    """Gaussian field (waist at 0) at plane ``s`` as ``plane`` or as the ``sphere_exact`` residual about
    the waist, and its pilot, both in the tilted frame."""
    u, x, y = _gauss(n, dx, s)
    ref_r = None
    if rep == "sphere_exact":
        ref_r = (s, s)
        u = u * np.exp(-1j * sphere_exact_phase(x, y, ref_r, K0, 1.0))
    field = Field(u.astype(np.complex64), dx, dx, WL_UM, 1.0, s, rep, None, ref_r, TILTED)
    return field, pilot_from_waist((W0, W0), (0.0, 0.0), s, 1.0, WL_UM, TILTED)


# name -> (propagator, lossy propagator, s0, ds, n, dx, representation, lossy ds, lossy n, lossy dx)
CASES = {
    "asm": (asm, asm, 0.0, 5.0, 128, 0.005, "plane", 200.0, 128, 0.005),
    "fresnel1": (fresnel1, fresnel1, 0.0, 100.0, 64, 0.01, "plane", 100.0, 32, 0.03),
    "fresnel2": (
        fresnel2,
        TwoStepFresnel(dx_out_mm=0.002, dy_out_mm=0.002),
        -100.0,
        200.0,
        256,
        0.01,
        "plane",
        200.0,
        256,
        0.01,
    ),
    "concentric": (concentric, ConcentricTransfer(), -100.0, 50.0, 128, 0.02, "sphere_exact", 50.0, 32, 0.02),
    "debye": (debye, DebyeFocus(dx_out_mm=0.0005), -100.0, 100.0, 128, 0.02, "sphere_exact", 100.0, 128, 0.02),
}
NAMES = list(CASES)


def _clean(name):
    prop, _, s0, ds, n, dx, rep, *_ = CASES[name]
    field, pilot = _setup(s0, n, dx, rep)
    return prop, field, pilot, ds


def _codes(res):
    return [code for code, _ in res.warnings]


@pytest.mark.parametrize("name", NAMES)
def test_pop_case_typed_and_matches_pilot(name):
    prop, field, pilot, ds = _clean(name)
    res = prop(field, pilot, ds, AIR)
    want = pop_case(pilot, ds)
    assert res.pop_case == want
    assert res.diagnostics["pop_case"] == float(get_args(PopCase).index(want))


@pytest.mark.parametrize("name", NAMES)
def test_clean_step_conserves_power_without_warning(name):
    prop, field, pilot, ds = _clean(name)
    res = prop(field, pilot, ds, AIR)
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=TOL_POWER)
    assert "energy_loss" not in _codes(res)


@pytest.mark.parametrize("name", NAMES)
def test_energy_loss_is_warned(name):
    _, prop, s0, _, _, _, rep, ds, n, dx = CASES[name]
    field, pilot = _setup(s0, n, dx, rep)
    res = prop(field, pilot, ds, AIR)
    assert abs(res.diagnostics["energy_ratio"] - 1.0) > ENERGY_LOSS_WARN_REL
    assert "energy_loss" in _codes(res)


@pytest.mark.parametrize("name", NAMES)
def test_frames_step_along_local_z_by_the_contract(name):
    prop, field, pilot, ds = _clean(name)
    res = prop(field, pilot, ds, AIR)
    assert res.field.frame == field.frame.translated_along_z(ds)
    assert res.pilot.frame == pilot.frame.translated_along_z(ds)


def _mismatches(field, pilot):
    yield "pilot plane", field, pilot_from_waist((W0, W0), (0.0, 0.0), pilot.s_mm + 1.0, 1.0, WL_UM, TILTED), AIR
    other_wl = pilot_from_waist((W0, W0), (0.0, 0.0), pilot.s_mm, 1.0, 1.001 * WL_UM, TILTED)
    yield "wavelength", field, other_wl, AIR
    yield "pilot index", field, pilot_from_waist((W0, W0), (0.0, 0.0), pilot.s_mm, 1.5, WL_UM, TILTED), AIR
    glass = Medium(1.5, "N-BK7")
    yield "field index", field, pilot_from_waist((W0, W0), (0.0, 0.0), pilot.s_mm, 1.5, WL_UM, TILTED), glass


@pytest.mark.parametrize("name", NAMES)
def test_shared_input_invariants(name):
    prop, field, pilot, ds = _clean(name)
    for match, f, p, medium in _mismatches(field, pilot):
        with pytest.raises(ValueError, match=match):
            prop(f, p, ds, medium)
    with pytest.raises(ValueError, match="finite"):
        prop(field, pilot, math.inf, AIR)


def test_asm_warns_pop_case_mismatch_off_in_in():
    field, pilot = _setup(0.0, 128, 0.005, "plane")
    inside = asm(field, pilot, 5.0, AIR)
    assert inside.pop_case == "in_in" and "pop_case_mismatch" not in _codes(inside)
    off = asm(field, pilot, 40.0, AIR)  # ends beyond zR ≈ 12.4 mm
    assert off.pop_case == "in_out" and "pop_case_mismatch" in _codes(off)
