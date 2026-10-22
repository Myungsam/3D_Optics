"""pop4 against independent oracles (I5 R3b review M2, L6): the concentric → ASM hand-off (W5 P3b D3) by encircled
energy against an exact fine ASM, and a capped ASM window that loses power reports it."""

import dataclasses
import functools
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import FIELD_DTYPE, Field, GridSpec, Medium, PilotState
from optray.wave.propagators import pop4 as pop4_module
from optray.wave.propagators.pop4 import Pop4, _onto_window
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


# --- R3c F6: the general hand-off scope (a lone inbound concentric leg, no ASM leg after it) -------------------------

# Bound from the measurements on these planes (the route is one concentric leg 0 → ds; the hand-off cuts it at 67.4 and
# runs ASM to ds): built 0.0040 / 0.0037; with the hand-off restricted to a concentric leg followed by ASM (the scope
# before 326a48b) the leg runs to ds on its shrinking window, 0.0106 / 0.0155, and loses 1.1 % / 1.6 % of the power.
EE_TOL_ABS_LONE_LEG = 0.0075


@pytest.mark.parametrize("ds", [90.0, 91.0])
def test_hand_off_of_a_lone_inbound_concentric_leg_matches_an_exact_fine_asm(ds):
    """I5 R3c F6 (326a48b): 3.2 and 2.2 mm before the convergence centre the route of the caustic disc is one inbound
    concentric leg, not followed by ASM. The hand-off still cuts it where its scaled window stops holding the
    residual's spread. Encircled energy within EE_TOL_ABS_LONE_LEG of the exact fine ASM, and the power kept within
    tol_rel_power (own power sums)."""
    field, pilot = _caustic_disc(1024)
    out = CAUSTIC_POP4(field, pilot, ds, AIR).field
    inten = np.abs(out.u.astype(np.complex128)) ** 2
    err = np.abs(encircled_energy(inten, out.dx, out.dy, EE_RADII_REL * _spot_radius(ds)) - _oracle_ee(ds))
    assert err.max() <= EE_TOL_ABS_LONE_LEG, (float(err.max()), float(EE_RADII_REL[int(np.argmax(err))]))
    assert _power(out) == pytest.approx(_power(field), rel=TOL_POWER)


# --- R3c F3: the bound ASM window of a replay (``_onto_window``) ----------------------------------------------------


def _gaussian(n, d, w):
    x, y = grid_coords((n, n), d, d)
    u = np.exp(-(x * x + y * y) / (w * w)).astype(FIELD_DTYPE)
    return Field(u, d, d, 0.5, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)


def _power_notes(warnings):
    return [(code, text) for code, text in warnings if code == "nyquist" and "전력" in text]


def test_bound_asm_window_crop_that_drops_power_warns_a_power_nyquist():
    """R3b M1 / M4: a replay's ASM leg input is put on the build's window (same pitch, 64² of 10 µm); a Gaussian of
    w = 0.4 mm on 128² loses ~ 10 % to the crop: one power nyquist."""
    field, warnings = _gaussian(128, 0.01, 0.4), []
    out = _onto_window(field, ((64, 64), 0.01, 0.01), warnings, "[asm 0→1 mm]")
    assert (out.u.shape, out.dx, out.dy) == ((64, 64), 0.01, 0.01)
    assert 1.0 - _power(out) / _power(field) > TOL_POWER  # premise: the crop costs power
    assert len(_power_notes(warnings)) == 1, warnings


def test_bound_asm_window_crop_of_zero_padding_is_silent():
    """The same crop of a Gaussian inside the window (w = 0.08 mm on ±0.32 mm) keeps the power and adds no note."""
    field, warnings = _gaussian(128, 0.01, 0.08), []
    out = _onto_window(field, ((64, 64), 0.01, 0.01), warnings, "[asm 0→1 mm]")
    assert _power(out) == pytest.approx(_power(field), rel=1e-6)
    assert warnings == []


def test_bound_asm_window_pitch_out_of_reach_keeps_the_field_pitch_and_warns():
    """A build window pitch that is not an integer multiple of the field's (15 µm on 10 µm) cannot be reached by
    band-limited decimation: the field keeps its own pitch on that axis. That pitch is finer than the build's, so the
    note is a grid adaptation, grid_promoted (R3d N1; lead-authorised edit in the pilot-m2 N1 commit)."""
    field, warnings = _gaussian(128, 0.01, 0.08), []
    out = _onto_window(field, ((64, 64), 0.015, 0.015), warnings, "[asm 0→1 mm]")
    assert (out.dx, out.dy) == (0.01, 0.01)
    assert [code for code, _ in warnings] == ["grid_promoted", "grid_promoted"], warnings


def test_bound_asm_window_pitch_coarser_than_the_build_still_warns_nyquist():
    """R3d N1, the other side of the rule: a field coarser than the build window (20 µm onto 15 µm) keeps its own
    pitch, which under-samples against the build's choice, so the note stays nyquist."""
    field, warnings = _gaussian(128, 0.02, 0.16), []
    out = _onto_window(field, ((64, 64), 0.015, 0.015), warnings, "[asm 0→1 mm]")
    assert (out.dx, out.dy) == (0.02, 0.02)
    assert [code for code, _ in warnings] == ["nyquist", "nyquist"], warnings


# --- R3d N6: one lossy leg, one energy_loss ---------------------------------------------------------------------------


def _energy_losses(warnings):
    return [text for code, text in warnings if code == "energy_loss"]


def test_a_single_lossy_leg_reports_its_loss_once():
    """I5 R3d N6 (R3c F4 in pop4): with n_max = 80 only the capped ASM leg loses power (~ 6 %); the segment total then
    repeats that one loss, so pop4 keeps one energy_loss, the leg's own (prefixed "[asm a→b mm]")."""
    field, pilot = _astigmatic()
    res = Pop4(grid=GridSpec(n_max=CAPPED_N_MAX), theta_max_rad=ASTIG_THETA)(field, pilot, 150.0, AIR)
    assert _power(res.field) / _power(field) < 1.0 - TOL_POWER  # premise: a loss above the threshold
    losses = _energy_losses(res.warnings)
    assert len(losses) == 1 and losses[0].startswith("[asm "), losses


def test_two_lossy_legs_keep_their_own_lines_and_the_segment_total():
    """With n_max = 64 the ASM leg and the last concentric leg both lose power: two leg lines and the unprefixed segment
    total (two physical losses; the total is what the segment kept)."""
    field, pilot = _astigmatic()
    res = Pop4(grid=GridSpec(n_max=64), theta_max_rad=ASTIG_THETA)(field, pilot, 150.0, AIR)
    losses = _energy_losses(res.warnings)
    assert sum(text.startswith("[") for text in losses) == 2, losses
    assert sum(not text.startswith("[") for text in losses) == 1, losses


# --- R3d N5 / N11: the caustic Debye leg (D5) -------------------------------------------------------------------------

CAUSTIC_EXIT_POP4 = Pop4(grid=GridSpec(n_max=2048), theta_max_rad=0.29, debye_rad=0.0)
CAUSTIC_CENTRE_DS = 45.0  # the exit sphere R = −45 mm converges here


def _aberrated_exit(n=1024, d=0.02, kappa=5e-6, w=4.0, radius=-45.0, r_c=6.0):
    """A routed lens exit (LA1131 at w = 5 mm like): a Gaussian w on its exact sphere R with a spherical-aberration
    residual φ = −k·κ·r⁴ continued linearly beyond r_c (the edge of |u| ≥ 0.1·max), embedded pilot zR 2 mm."""
    wl = 0.6328
    x, y = grid_coords((n, n), d, d)
    r = np.hypot(x, y)
    k = 2.0 * math.pi / (wl * 1e-3)
    phase = -k * kappa * np.where(r <= r_c, r**4, r_c**4 + 4.0 * r_c**3 * (r - r_c))
    u = (np.exp(-r * r / (w * w)) * np.exp(1j * phase)).astype(FIELD_DTYPE)
    field = Field(u, d, d, wl, 1.0, 0.0, "sphere_exact", None, (radius, radius), IDENTITY_FRAME)
    return field, PilotState(np.diag([radius + 2j, radius + 2j]), 0.0, 1.0, wl, IDENTITY_FRAME)


def _recorded(pop, field, pilot, ds):
    """The build call's result, its recorded leg plan and the prop with that plan and hand-off bound (as a segment)."""
    record = []
    res = dataclasses.replace(pop, record=record)(field, pilot, ds, AIR)
    return res, tuple(record), dataclasses.replace(pop, plan=tuple(record), handoff=pop.handoff_plan(field, pilot, ds))


def test_caustic_debye_replay_lands_on_the_bound_focal_grid():
    """I5 R3d N5: a replay through a bound caustic Debye leg runs on the build's focal grid. To the reference centre
    (ds = 45, the leg's own output plane) the build (κ = 5e-6) sizes the grid N 1186 for its residual's caustic; an
    input with a stronger residual (κ = 8e-6) would size its own N 1898. On the bound plan it lands on the build's N
    and pitch, and keeps its power or warns (it keeps 1 − 1e-5)."""
    field, pilot = _aberrated_exit()
    build, plan, bound = _recorded(CAUSTIC_EXIT_POP4, field, pilot, CAUSTIC_CENTRE_DS)
    assert [leg[0] for leg in plan] == ["debye_caustic"]  # premise: the D5 leg ends on this plane
    wide, _ = _aberrated_exit(kappa=8e-6)
    own = CAUSTIC_EXIT_POP4(wide, pilot, CAUSTIC_CENTRE_DS, AIR).field
    assert own.u.shape != build.field.u.shape  # premise: its own focal grid differs
    res = bound(wide, pilot, CAUSTIC_CENTRE_DS, AIR)
    assert (res.field.u.shape, res.field.dx, res.field.dy) == (build.field.u.shape, build.field.dx, build.field.dy)
    kept = _power(res.field) / _power(wide)
    assert kept >= 1.0 - TOL_POWER or _energy_losses(res.warnings), kept


# Bound from measurement (κ 5e-6 exit at 40 µm pitch, 768², 3 mm past the centre): the pupil taken by cubic spline from
# the 2× FFT-upsampled residual keeps 1 − 3e-5 of the power; straight from the input samples (no upsampling) 1 − 7e-4.
CAUSTIC_POWER_TOL = 2e-4


def test_caustic_debye_leg_keeps_the_power_of_a_coarsely_sampled_residual():
    """I5 R3d N11 (CAUSTIC_UPSAMPLE): free space keeps the power. A residual sampled at 40 µm (1.3 rad/px at its lit
    edge) goes through the caustic Debye leg to 3 mm past the reference centre within CAUSTIC_POWER_TOL."""
    field, pilot = _aberrated_exit(n=768, d=0.04)
    res, plan, _ = _recorded(CAUSTIC_EXIT_POP4, field, pilot, 48.0)
    assert plan[0][0] == "debye_caustic"  # premise: the D5 route
    assert _power(res.field) / _power(field) == pytest.approx(1.0, abs=CAUSTIC_POWER_TOL)


# --- R3d N11: prof-mask fix A (a bound plan runs as recorded, no leg/alias/pad/grid decision) -------------------------


def _focus_beam(n=256, dx=0.005, z_r=2.0, waist_s=100.0, wl_um=0.5):
    """A stigmatic Gaussian (zR 2 mm) converging to a waist 100 mm downstream, plane field at s = 0."""
    x, y = grid_coords((n, n), dx, dx)
    k0 = 2.0 * math.pi / (wl_um * 1e-3)
    u = _g1(x, -waist_s, z_r, k0) * _g1(y, -waist_s, z_r, k0)
    field = Field(u.astype(FIELD_DTYPE), dx, dx, wl_um, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    q = -waist_s + 1j * z_r
    return field, PilotState(np.diag([q, q]), 0.0, 1.0, wl_um, IDENTITY_FRAME)


def _raise(*_args, **_kwargs):
    raise AssertionError("a bound plan decided a leg, alias, pad or grid")


FIX_A_CASES = {
    "fresnel2": (Pop4(grid=GridSpec(n_max=1024)), _focus_beam, 150.0),
    "fresnel_asm": (Pop4(grid=GridSpec(n_max=1024)), _focus_beam, 99.0),
    "concentric_asm": (Pop4(grid=GridSpec(n_max=1024), theta_max_rad=ASTIG_THETA), _astigmatic, 150.0),
    "hand_off": (CAUSTIC_POP4, lambda: _caustic_disc(1024), 92.2),
    "debye_caustic": (CAUSTIC_EXIT_POP4, _aberrated_exit, 50.0),
}


@pytest.mark.parametrize("name", list(FIX_A_CASES))
def test_a_bound_plan_runs_as_recorded_without_deciding(name, monkeypatch):
    """I5 R3d N11 (prof-mask fix A): under a bound plan pop4 runs the recorded legs, pads and grids. It never calls the
    leg, alias, Fresnel-pad, Fresnel-cut, hand-off or caustic-grid decisions (each patched to raise here), and for the
    build's own input it gives the build call's field bit for bit. Routes: fresnel2 through a waist, Fresnel + ASM, the
    astigmatic concentric/ASM/concentric, the concentric → ASM hand-off and the caustic Debye leg."""
    pop, make, ds = FIX_A_CASES[name]
    field, pilot = make()
    build, _, bound = _recorded(pop, field, pilot, ds)
    monkeypatch.setattr(Pop4, "_legs", _raise)
    monkeypatch.setattr(Pop4, "_caustic_legs", _raise)
    for fn in ("_two_step_aliases", "fresnel_leg_pad", "fresnel_cuts_beam", "_concentric_handoff", "_caustic_grid"):
        monkeypatch.setattr(pop4_module, fn, _raise)
    res = bound(field, pilot, ds, AIR)
    np.testing.assert_array_equal(res.field.u, build.field.u)
    assert (res.field.dx, res.field.dy) == (build.field.dx, build.field.dy)
