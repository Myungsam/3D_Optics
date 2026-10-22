"""pop4 against independent oracles (I5 R3b review M2, L6): the concentric → ASM hand-off (W5 P3b D3) by encircled
energy against an exact fine ASM, and a capped ASM window that loses power reports it."""

import functools
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import FIELD_DTYPE, Field, GridSpec, Medium, PilotState
from optray.wave.propagators.pop4 import Pop4
from tests.unit.wave._exact_asm import disc_on_sphere_focus, encircled_energy, grid_coords

_AC = tomllib.loads((Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
TOL_POWER = _AC["ac10"]["tol_rel_power"]  # |P_out/P_in − 1| above this is energy_loss (= ENERGY_LOSS_WARN_REL)
AIR = Medium(1.0, None)

# --- M2: concentric → ASM hand-off vs an exact fine ASM ---------------------------------------------------------

CAUSTIC_WL_UM, CAUSTIC_A_MM, CAUSTIC_R_MM, CAUSTIC_ZR_MM = 0.5876, 3.6, -93.2, 1.1
ORACLE_N, ORACLE_D_MM = 4096, 0.0025  # 10.24 mm window over the 7.2 mm disc; 200 cycles/mm vs its 66 cycles/mm rim
EE_RADII_REL = np.linspace(0.05, 2.0, 40)  # encircled-energy radii in units of the geometric spot radius
# No ac_constants key covers an encircled-energy profile. Bound from the I5 R3b measurements on this case: the hand-off
# as built is within 0.016-0.023 of the oracle (n = 1024 and 2048), the D3 cut moved to the leg start (ASM on the
# aliased plane field from the first plane) is off by 0.37. The oracle converges to 1e-5 (pitch 2.0/2.5/3.0 µm), and
# replacing its continuous disc by the test's 11 µm staircase disc (band-limited x4) moves the error by < 1e-3.
EE_TOL_ABS = 0.03
CAUSTIC_POP4 = Pop4(grid=GridSpec(n_max=2048), theta_max_rad=0.05, debye_rad=0.0)


def _caustic_disc(n, d=0.011):
    """arch-caustic red_handoff (AC-16's routed beam after LA1131): a hard-edged disc of radius 3.6 mm on its exact
    sphere R = −93.2 mm, embedded-M² pilot with zR 1.1 mm, λ 0.5876 µm."""
    x, y = grid_coords((n, n), d, d)
    u = (x * x + y * y <= CAUSTIC_A_MM**2).astype(FIELD_DTYPE)
    field = Field(u, d, d, CAUSTIC_WL_UM, 1.0, 0.0, "sphere_exact", None, (CAUSTIC_R_MM,) * 2, IDENTITY_FRAME)
    q = CAUSTIC_R_MM + 1j * CAUSTIC_ZR_MM
    return field, PilotState(np.diag([q, q]), 0.0, 1.0, CAUSTIC_WL_UM, IDENTITY_FRAME)


def _spot_radius(ds):
    """Geometric radius of the disc's cone at ``ds`` (the convergence centre lies at |R|)."""
    return CAUSTIC_A_MM * abs(abs(CAUSTIC_R_MM) - ds) / abs(CAUSTIC_R_MM)


@functools.cache
def _oracle_ee(ds):
    """Encircled energy of the exact ASM of the continuous disc on its sphere (one per ds, shared by both n)."""
    inten = disc_on_sphere_focus(CAUSTIC_A_MM, CAUSTIC_R_MM, CAUSTIC_WL_UM, ds, ORACLE_N, ORACLE_D_MM)
    return encircled_energy(inten, ORACLE_D_MM, ORACLE_D_MM, EE_RADII_REL * _spot_radius(ds))


@pytest.mark.parametrize("n", [1024, 2048])
@pytest.mark.parametrize("ds", [92.2, 95.8], ids=["before_focus", "past_focus"])
def test_concentric_hand_off_matches_an_exact_fine_asm_in_encircled_energy(n, ds):
    """The inbound concentric leg hands off to ASM before its scaled window fails (D3). The section 1 mm before and
    2.6 mm past the convergence centre, as encircled energy over 0.05–2 geometric spot radii, must match an exact
    band-limited ASM of the same disc on a 4096² grid at 2.5 µm (computed here with numpy, no optray propagator).
    Power alone does not see a wrong cut: ASM from the leg start on the aliased plane field keeps E = 0.9993."""
    field, pilot = _caustic_disc(n)
    out = CAUSTIC_POP4(field, pilot, ds, AIR).field
    inten = np.abs(out.u.astype(np.complex128)) ** 2
    got = encircled_energy(inten, out.dx, out.dy, EE_RADII_REL * _spot_radius(ds))
    err = np.abs(got - _oracle_ee(ds))
    assert err.max() <= EE_TOL_ABS, (float(err.max()), float(EE_RADII_REL[int(np.argmax(err))]))


# --- L6: a capped ASM window that loses power reports energy_loss ---------------------------------------------------

ASTIG_THETA = 0.1  # forced θ_max: Fresnel-invalid over 150 mm, so the route is concentric / ASM / concentric
CAPPED_N_MAX = 80  # the ASM leg needs N 206 even at the ×16 coarsening limit: the window is capped and loses ~6 %


def _g1(x, z, z_r, k0):
    """1-D analytic Gaussian envelope (waist amplitude 1 at z = 0): √(i·zR/q)·exp(−i·k0·x²/(2q)), q = z + i·zR."""
    q = z + 1j * z_r
    return np.sqrt(1j * z_r / q) * np.exp(-1j * k0 * x * x / (2.0 * q))


def _astigmatic(n=512, dx=0.005):
    """x waist at s = 50 (zR 2 mm), y waist at s = 80 (zR 20 mm), plane field at s = 0, λ 0.5 µm."""
    wl_um = 0.5
    x, y = grid_coords((n, n), dx, dx)
    k0 = 2.0 * math.pi / (wl_um * 1e-3)
    u = _g1(x, -50.0, 2.0, k0) * _g1(y, -80.0, 20.0, k0)
    field = Field(u.astype(FIELD_DTYPE), dx, dx, wl_um, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    return field, PilotState(np.diag([-50 + 2j, -80 + 20j]), 0.0, 1.0, wl_um, IDENTITY_FRAME)


def _power(field):
    return float(np.sum(np.abs(field.u.astype(np.complex128)) ** 2)) * field.dx * field.dy


def test_capped_asm_window_that_loses_power_reports_energy_loss():
    """I5 R3b L6: the positive branch of "energy_loss exactly when the capped window costs power". With n_max = 80 the
    ASM leg's window is capped (its grid note says so) and the segment keeps measurably less than 1 − tol_rel_power of
    the input power (own power sums, not pop4's diagnostic): pop4 must warn energy_loss and report that ratio."""
    field, pilot = _astigmatic()
    res = Pop4(grid=GridSpec(n_max=CAPPED_N_MAX), theta_max_rad=ASTIG_THETA)(field, pilot, 150.0, AIR)
    kept = _power(res.field) / _power(field)
    assert kept < 1.0 - TOL_POWER  # premise: the cap costs power (about 6 %)
    assert any(code == "energy_loss" for code, _ in res.warnings), res.warnings
    assert res.diagnostics["energy_ratio"] == pytest.approx(kept, rel=1e-6)
