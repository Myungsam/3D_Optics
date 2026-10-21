"""POP in/out decision, route table, RC-1 switch and waist-cache helpers (wave/pilot.py)."""

import math
import tomllib
from pathlib import Path
from typing import get_args

import numpy as np
import pytest

from optray.contracts.optics_types import IDENTITY_FRAME, Frame
from optray.contracts.wave_types import (
    DEBYE_THRESHOLD_RAD,
    FRESNEL_VALIDITY_MAX_RAD,
    OutRoute,
    PilotState,
    PopCase,
    pilot_from_waist,
)
from optray.wave.pilot import (
    RouteStep,
    apply_abcd,
    asm_region_s_mm,
    debye_criterion_rad,
    fresnel_eps_rad,
    in_region_s_mm,
    is_in,
    near_caustic_warning,
    out_route,
    pop_case,
    propagate,
    segment_route,
    waist_in_span,
    waist_pilot,
    waist_plane_s_mm,
)

AC = tomllib.loads((Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
WL_UM = 0.6328
WL_MM = WL_UM * 1e-3
SMALL_THETA = 1e-3  # ε_F tiny -> Fresnel valid


def _zr(w0, n=1.0):
    return math.pi * w0 * w0 * n / WL_MM


def _pilot(w0=(0.05, 0.05), sw=(0.0, 0.0), s=0.0, n=1.0, frame=IDENTITY_FRAME):
    return pilot_from_waist(w0, sw, s, n, WL_UM, frame)


def _rot(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def _rotated(p: PilotState, theta) -> PilotState:
    r = _rot(theta)
    return PilotState(r @ p.Q @ r.T, p.s_mm, p.n, p.wl0_um, p.frame)


def _thin_lens(c_mat):
    """Reduced 4×4 thin element in air: [[I, 0], [−P, I]] with power matrix P (1/mm)."""
    m = np.eye(4)
    m[2:, :2] = -np.asarray(c_mat)
    return m


def _free(d, n=1.0):
    m = np.eye(4)
    m[:2, 2:] = (d / n) * np.eye(2)
    return m


# --- in/out decision ---------------------------------------------------------------------


def test_is_in_rayleigh_boundary():
    zr = _zr(0.05)  # ≈ 12.41 mm
    p = _pilot()
    assert is_in(p)
    assert is_in(p, 0.999 * zr) and is_in(p, -0.999 * zr)
    assert not is_in(p, 1.001 * zr) and not is_in(p, -1.001 * zr)


def test_is_in_uses_physical_rayleigh_range_in_glass():
    n = 1.5
    zr = _zr(0.05, n)  # zR = π w0² n/λ0 (Im Q = zR/n)
    p = _pilot(n=n)
    assert is_in(p, 0.99 * zr) and not is_in(p, 1.01 * zr)
    assert is_in(p, 1.2 * _zr(0.05))  # beyond the air zR, still in


def test_in_requires_both_axes():
    # x: tight (zR ≈ 12.4 mm); y: loose (zR ≈ 1241 mm). At s = 100 only y is in.
    p = _pilot(w0=(0.05, 0.5))
    assert not is_in(p, 100.0)
    assert is_in(p, 10.0)
    swapped = _pilot(w0=(0.5, 0.05))
    assert not is_in(swapped, 100.0) and is_in(swapped, 10.0)


# --- routing table -----------------------------------------------------------------------


def _steps(route):
    return [(st.kind, st.s_from_mm, st.s_to_mm) for st in route.steps]


STEP_ABS_MM = 1e-9  # leg boundaries are computed from Q; this only absorbs float round-off


def _assert_steps(route, want):
    """Kinds equal, planes equal within STEP_ABS_MM, and the legs chain end to end exactly."""
    got = _steps(route)
    assert [k for k, _, _ in got] == [k for k, _, _ in want]
    for (_, a0, a1), (_, b0, b1) in zip(got, want, strict=True):
        assert a0 == pytest.approx(b0, abs=STEP_ABS_MM) and a1 == pytest.approx(b1, abs=STEP_ABS_MM)
    for a, b in zip(route.steps, route.steps[1:], strict=False):
        assert a.s_to_mm == b.s_from_mm


def test_route_in_in():
    p = _pilot(w0=(0.5, 0.5), s=-20.0)  # zR ≈ 1241 mm
    r = segment_route(p, 50.0, theta_max_rad=0.3)  # large θ is irrelevant for in_in
    assert r.case == "in_in" and pop_case(p, 50.0) == "in_in"
    assert r.out_route is None and r.eps_F_rad is None and r.warnings == ()
    assert _steps(r) == [("asm", -20.0, 30.0)]
    assert r.diagnostics["pop_case"] == get_args(PopCase).index("in_in")
    assert "route" not in r.diagnostics
    assert r.waist_s_mm == pytest.approx(0.0, abs=1e-9)


def test_route_in_out():
    p = _pilot(s=-5.0)  # zR ≈ 12.4 mm
    r = segment_route(p, 105.0, SMALL_THETA)
    assert r.case == "in_out" and r.out_route == "fresnel"
    w = r.waist_s_mm
    assert w == pytest.approx(0.0, abs=1e-9)
    assert _steps(r) == [("asm", -5.0, w), ("fresnel", w, 100.0)]
    assert r.diagnostics["route"] == get_args(OutRoute).index("fresnel")
    assert r.diagnostics["pop_case"] == get_args(PopCase).index("in_out")


def test_route_out_in():
    p = _pilot(s=-100.0)
    r = segment_route(p, 105.0, SMALL_THETA)
    assert r.case == "out_in"
    w = r.waist_s_mm
    assert _steps(r) == [("fresnel", -100.0, w), ("asm", w, 5.0)]


def test_route_out_out_through_focus():
    p = _pilot(s=-100.0)
    r = segment_route(p, 200.0, SMALL_THETA)
    assert r.case == "out_out" and r.out_route == "fresnel"
    w = r.waist_s_mm
    assert -100.0 < w < 100.0
    assert _steps(r) == [("fresnel", -100.0, w), ("fresnel", w, 100.0)]


def test_route_out_out_virtual_waist_same_path():
    # Diverging beam, waist 100 mm upstream of the segment: sphere -> virtual waist -> sphere.
    p = _pilot(s=0.0, sw=(-100.0, -100.0))
    r = segment_route(p, 50.0, SMALL_THETA)
    assert r.case == "out_out"
    assert r.waist_s_mm == pytest.approx(-100.0, abs=1e-9)
    w = r.waist_s_mm
    assert _steps(r) == [("fresnel", 0.0, w), ("fresnel", w, 50.0)]
    assert not waist_in_span(p, 0.0, 50.0)


def test_route_negative_ds():
    p = _pilot(s=100.0)
    r = segment_route(p, -200.0, SMALL_THETA)
    assert r.case == "out_out"
    assert _steps(r)[-1][2] == pytest.approx(-100.0)


def test_every_case_reached_and_steps_are_contiguous():
    cases = {
        "in_in": (_pilot(w0=(0.5, 0.5)), 10.0),
        "in_out": (_pilot(), 100.0),
        "out_in": (_pilot(s=-100.0), 100.0),
        "out_out": (_pilot(s=-100.0), 200.0),
    }
    for want, (p, ds) in cases.items():
        r = segment_route(p, ds, SMALL_THETA)
        assert r.case == want
        assert r.steps[0].s_from_mm == p.s_mm
        assert r.steps[-1].s_to_mm == pytest.approx(p.s_mm + ds)
        for a, b in zip(r.steps, r.steps[1:], strict=False):
            assert a.s_to_mm == b.s_from_mm


# --- RC-1 Fresnel validity switch ---------------------------------------------------------


def test_threshold_constants_match_ac_constants():
    assert AC["operator"]["fresnel_validity_max_rad"] == FRESNEL_VALIDITY_MAX_RAD
    assert DEBYE_THRESHOLD_RAD == FRESNEL_VALIDITY_MAX_RAD


def test_fresnel_eps_formula():
    n, ds, th = 1.5, 19.0, math.asin(0.1408)
    k_m = 2 * math.pi * n / (0.532e-3)
    assert fresnel_eps_rad(n, 0.532, ds, th) == pytest.approx(k_m * ds * 0.1408**4 / 8, rel=1e-12)
    assert fresnel_eps_rad(n, 0.532, -ds, th) == fresnel_eps_rad(n, 0.532, ds, th)


def test_debye_criterion_against_ac_constants():
    c = AC["ac09"]["fresnel_consistency"]
    val = debye_criterion_rad(1.0, c["lambda_um"], c["a_mm"], c["z_mm"])
    assert val == pytest.approx(AC["ac09"]["physics"]["debye_criterion_rad"], rel=5e-3)
    # MPD124: the criterion uses the field support a = field_support_over_w·w, not the 1/e² radius
    # (R9). It is above the threshold, so the focus is not on the Fresnel side.
    m = AC["ac08"]["MPD124"]
    a = m["field_support_over_w"] * m["w_in_mm"]
    val = debye_criterion_rad(1.0, m["lambda_um"], a, m["rfl_mm"])
    assert val == pytest.approx(m["debye_criterion_rad"], rel=m["tol_rel_criterion"])
    assert val > DEBYE_THRESHOLD_RAD
    assert out_route(0.0, val) == "debye"


def test_out_route_table():
    lim = FRESNEL_VALIDITY_MAX_RAD
    assert out_route(lim) == "fresnel"  # boundary: ε_F ≤ limit keeps Fresnel
    assert out_route(math.nextafter(lim, 1.0)) == "concentric"
    assert out_route(17.0, residual_nyquist_ok=False) == "element_a2"
    assert out_route(0.1, residual_nyquist_ok=False) == "fresnel"
    assert out_route(0.1, debye_rad=637.0) == "debye"
    assert out_route(17.0, debye_rad=637.0) == "debye"
    assert out_route(17.0, debye_rad=0.17) == "concentric"


def _theta_for_eps(eps, n, ds):
    k_m = 2 * math.pi * n / WL_MM
    return math.asin((8 * eps / (k_m * abs(ds))) ** 0.25)


def test_segment_route_concentric_when_fresnel_invalid():
    p = _pilot(s=-100.0, n=1.5)
    zr = _zr(0.05, 1.5)
    th = _theta_for_eps(17.0, 1.5, 200.0)
    r = segment_route(p, 200.0, th)
    assert r.case == "out_out" and r.out_route == "concentric"
    assert r.eps_F_rad == pytest.approx(17.0, rel=1e-9)
    # Through the focus: concentric legs stop at the Rayleigh boundary, ASM crosses the waist (R5 HIGH).
    _assert_steps(r, [("concentric", -100.0, -zr), ("asm", -zr, zr), ("concentric", zr, 100.0)])
    assert r.diagnostics["route"] == get_args(OutRoute).index("concentric")
    assert r.diagnostics["eps_F_rad"] == pytest.approx(17.0, rel=1e-9)
    assert [code for code, _ in r.warnings] == ["fresnel_invalid"]
    assert r.waist_s_mm == pytest.approx(0.0, abs=1e-9)  # still cached


def test_segment_route_fresnel_just_below_threshold():
    p = _pilot(s=-100.0)
    th = _theta_for_eps(0.49, 1.0, 200.0)
    r = segment_route(p, 200.0, th)
    assert r.out_route == "fresnel" and r.warnings == ()


def test_segment_route_element_a2_and_debye():
    p = _pilot(s=-100.0)
    th = _theta_for_eps(5.0, 1.0, 200.0)
    r = segment_route(p, 200.0, th, residual_nyquist_ok=False)
    zr = _zr(0.05)
    assert r.out_route == "element_a2"
    _assert_steps(r, [("element_a2", -100.0, -zr), ("asm", -zr, zr), ("element_a2", zr, 100.0)])
    r = segment_route(p, 100.0, SMALL_THETA, debye_rad=637.0)
    assert r.case == "out_in" and r.out_route == "debye"
    assert _steps(r) == [("debye", -100.0, 0.0)]
    assert r.diagnostics["debye_criterion_rad"] == 637.0
    assert r.diagnostics["route"] == get_args(OutRoute).index("debye")


# --- Fresnel-invalid routes never cross a reference centre (R5 HIGH) ----------------------------

R5_Q = complex(-2.0, 6.34)  # review R5: waist 2 mm ahead of the start plane, zR = 6.34 mm
R5_DS = 20.0
R5_THETA = 0.3  # ε_F ≫ 0.5 rad -> concentric
BIG_THETA = 0.5  # any segment below is Fresnel-invalid
BOUNDARY_REL = 1e-12  # relative float slack on |s − s_waist| = zR at a leg end


def _q_pilot(q, s=0.0, n=1.0):
    return PilotState(q * np.eye(2), s, n, WL_UM, IDENTITY_FRAME)


def _assert_out_legs_keep_their_side(p, r):
    """Every non-ASM leg (except Debye) keeps R_i = s − s_waist_i of one sign on every axis and ends at
    least zR_t (the tighter axis) from every waist, so the concentric transfer never reaches a centre."""
    zr_t = min(p.zR_mm)
    for st in r.steps:
        if st.kind in ("asm", "debye"):
            continue
        for sw in p.s_waist_mm:
            r0, r1 = st.s_from_mm - sw, st.s_to_mm - sw
            assert r0 * r1 > 0.0
            assert min(abs(r0), abs(r1)) >= zr_t * (1.0 - BOUNDARY_REL)


def test_r5_in_out_through_waist_splits_at_rayleigh_boundary():
    """Review R5: Q = (−2 + 6.34i)·I, ds = 20, θ = 0.3 was one concentric step across the centre."""
    p = _q_pilot(R5_Q)
    sw, zr = p.s_waist_mm[0], p.zR_mm[0]
    assert (sw, zr) == pytest.approx((2.0, 6.34))
    r = segment_route(p, R5_DS, R5_THETA)
    assert r.case == "in_out" and r.out_route == "concentric"
    _assert_steps(r, [("asm", 0.0, sw + zr), ("concentric", sw + zr, R5_DS)])
    _assert_out_legs_keep_their_side(p, r)
    assert [code for code, _ in r.warnings] == ["fresnel_invalid"]


def test_fresnel_invalid_out_in_and_reverse():
    zr = _zr(0.05)
    r = segment_route(_pilot(s=-100.0), 105.0, BIG_THETA)
    assert r.case == "out_in"
    _assert_steps(r, [("concentric", -100.0, -zr), ("asm", -zr, 5.0)])
    back = segment_route(_pilot(s=100.0), -200.0, BIG_THETA)
    assert back.case == "out_out"
    _assert_steps(back, [("concentric", 100.0, zr), ("asm", zr, -zr), ("concentric", -zr, -100.0)])
    _assert_out_legs_keep_their_side(_pilot(), back)


def test_fresnel_invalid_out_out_same_side_is_one_concentric_step():
    p = _pilot(s=20.0)  # waist at 0, segment [20, 70] diverging away from it
    r = segment_route(p, 50.0, BIG_THETA)
    _assert_steps(r, [("concentric", 20.0, 70.0)])
    conv = segment_route(_pilot(s=-90.0), 50.0, BIG_THETA)  # converging, stops before the waist region
    _assert_steps(conv, [("concentric", -90.0, -40.0)])


def test_debye_leg_ends_past_the_focus_region_then_concentric():
    zr = _zr(0.05)
    r = segment_route(_pilot(s=-100.0), 200.0, BIG_THETA, debye_rad=637.0)
    assert r.out_route == "debye"
    _assert_steps(r, [("debye", -100.0, zr), ("concentric", zr, 100.0)])
    _assert_out_legs_keep_their_side(_pilot(), r)


def test_debye_needs_a_converging_leg():
    """A segment that only moves away from the waist has no focus to reach: Debye falls back."""
    r = segment_route(_pilot(s=20.0), 50.0, BIG_THETA, debye_rad=637.0)
    assert r.out_route == "concentric"
    _assert_steps(r, [("concentric", 20.0, 70.0)])
    r = segment_route(_pilot(s=20.0), 50.0, SMALL_THETA, debye_rad=637.0)
    assert r.out_route == "fresnel"  # Fresnel-valid table, unchanged
    assert [k for k, _, _ in _steps(r)] == ["fresnel", "fresnel"]


def test_astigmatic_asm_region_pads_each_axis_by_its_own_zr():
    """Review I2 R3 M1: the region is the union of both near fields, so no concentric leg starts or
    ends inside the Rayleigh range of the wide axis (padding by the tighter zR left y at 0.25 zR_y)."""
    p = _pilot(w0=(0.05, 0.1), sw=(10.0, -40.0), s=-200.0)
    zr_x, zr_y = p.zR_mm
    assert (zr_x, zr_y) == pytest.approx((_zr(0.05), _zr(0.1)))
    assert asm_region_s_mm(p) == pytest.approx((-40.0 - zr_y, 10.0 + zr_x))
    assert -40.0 - zr_y < -40.0 - zr_x  # the old lower edge (tighter zR) lay inside y's near field
    r = segment_route(p, 400.0, BIG_THETA)
    _assert_steps(
        r,
        [("concentric", -200.0, -40.0 - zr_y), ("asm", -40.0 - zr_y, 10.0 + zr_x), ("concentric", 10.0 + zr_x, 200.0)],
    )
    _assert_out_legs_keep_their_side(p, r)
    for st in r.steps:
        if st.kind == "concentric":
            for s in (st.s_from_mm, st.s_to_mm):
                for sw, zr in zip(p.s_waist_mm, p.zR_mm, strict=True):
                    assert abs(s - sw) >= zr * (1.0 - BOUNDARY_REL)


# Review I2 R3 H1: x waist 50 mm (zR 1), y waist 51.5 mm (zR 0.6), λ 0.5 µm. The POP in region is
# [50.9, 51.0]; the zR⁻²-weighted waist plane 51.103 lies outside it.
H1_WL_UM = 0.5
H1_Q = (complex(0.95, 1.0), complex(-0.55, 0.6))  # Q at s = 50.95: (s − s_waist_i) + i·zR_i
H1_S0 = 50.95


def test_astigmatic_fresnel_route_clamps_the_waist_plane_into_the_in_region():
    p = PilotState(np.diag(H1_Q), H1_S0, 1.0, H1_WL_UM, IDENTITY_FRAME)
    lo, hi = in_region_s_mm(p)
    assert (lo, hi) == pytest.approx((50.9, 51.0))
    w = waist_plane_s_mm(p)
    assert w > hi  # outside the in region: the old in_out ASM leg ran 50.95 -> 51.103 past s1 = 51.1001
    r = segment_route(p, 0.1501, SMALL_THETA)
    assert r.case == "in_out" and r.out_route == "fresnel"
    _assert_steps(r, [("asm", H1_S0, hi), ("fresnel", hi, H1_S0 + 0.1501)])
    assert r.waist_s_mm == pytest.approx(w)  # the cached plane is unchanged
    back = segment_route(propagate(p, 1.55), -1.55, SMALL_THETA)
    assert back.case == "out_in"
    _assert_steps(back, [("fresnel", H1_S0 + 1.55, hi), ("asm", hi, H1_S0)])
    lower = segment_route(propagate(p, -0.05), -2.0, SMALL_THETA)  # weighted waist above: clamp to hi
    assert lower.case == "in_out" and _steps(lower)[0][2] == pytest.approx(hi)
    for st in (*r.steps, *back.steps, *lower.steps):
        if st.kind == "asm":
            assert is_in(p, st.s_from_mm) and is_in(p, st.s_to_mm)


@pytest.mark.parametrize("s0", [-300.0, -100.0, -12.0, -5.0, 0.0, 7.0, 15.0, 120.0])
@pytest.mark.parametrize("ds", [-400.0, -150.0, -20.0, 3.0, 20.0, 150.0, 400.0])
@pytest.mark.parametrize("debye_rad", [None, 637.0])
def test_fresnel_invalid_routes_chain_and_never_cross_a_centre(s0, ds, debye_rad):
    p = _pilot(s=s0)
    r = segment_route(p, ds, BIG_THETA, debye_rad=debye_rad)
    assert r.steps[0].s_from_mm == s0 and r.steps[-1].s_to_mm == s0 + ds
    for a, b in zip(r.steps, r.steps[1:], strict=False):
        assert a.s_to_mm == b.s_from_mm
        assert a.kind != b.kind
    assert all((st.s_to_mm - st.s_from_mm) * ds > 0.0 for st in r.steps)
    _assert_out_legs_keep_their_side(p, r)
    for st in r.steps:
        if st.kind == "asm":
            assert is_in(p, st.s_from_mm) and is_in(p, st.s_to_mm)


def test_in_in_ignores_out_route_inputs():
    p = _pilot(w0=(0.5, 0.5))
    r = segment_route(p, 10.0, 0.5, debye_rad=637.0, residual_nyquist_ok=False)
    assert r.case == "in_in" and r.out_route is None
    assert [st.kind for st in r.steps] == ["asm"]


# --- astigmatic pilots ---------------------------------------------------------------------


@pytest.mark.parametrize("theta", [math.radians(30.0), math.pi / 4, -math.radians(20.0)])
def test_rotated_astigmatic_pilot_same_decision(theta):
    base = _pilot(w0=(0.05, 0.3), sw=(10.0, -40.0), s=-30.0)
    rot = _rotated(base, theta)
    assert sorted(rot.s_waist_mm) == pytest.approx(sorted(base.s_waist_mm), abs=1e-9)
    assert sorted(rot.zR_mm) == pytest.approx(sorted(base.zR_mm), rel=1e-12)
    for s in (-30.0, 0.0, 5.0, 10.0, 25.0, 60.0, 400.0):
        assert is_in(rot, s) == is_in(base, s)
    for ds in (20.0, 45.0, 100.0, 600.0):
        rb, rr = segment_route(base, ds, SMALL_THETA), segment_route(rot, ds, SMALL_THETA)
        assert rr.case == rb.case
        assert rr.waist_s_mm == pytest.approx(rb.waist_s_mm, abs=1e-9)


def test_astigmatic_waist_plane_weighted_toward_tight_axis():
    p = _pilot(w0=(0.05, 0.3), sw=(10.0, -40.0))
    zx, zy = _zr(0.05), _zr(0.3)
    want = (10.0 / zx**2 - 40.0 / zy**2) / (1 / zx**2 + 1 / zy**2)
    assert waist_plane_s_mm(p) == pytest.approx(want, rel=1e-12)
    assert abs(waist_plane_s_mm(p) - 10.0) < 0.1
    stig = _pilot(sw=(7.0, 7.0), s=-50.0)
    assert waist_plane_s_mm(stig) == pytest.approx(7.0, abs=1e-9)


def test_cyl45_like_pilot():
    """Collimated beam through a cylinder (f = 100 mm) rotated 45°: one axis focuses at +100."""
    f, w = 100.0, 1.0
    p0 = _pilot(w0=(w, w))  # zR ≈ 4.96 m, waist at the lens
    r = _rot(math.pi / 4)
    power = r @ np.diag([1.0 / f, 0.0]) @ r.T
    p1 = apply_abcd(p0, _thin_lens(power), 1.0)

    assert abs(p1.Q[0, 1]) > 1e-3  # off-diagonal (rotated) astigmatism
    assert np.allclose(p1.Q, p1.Q.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(p1.Q.imag) > 0)  # Im Q ≻ 0 kept
    assert abs(abs(p1.axes_angle_rad) - math.pi / 4) < 1e-9

    zr = _zr(w)
    sw = sorted(p1.s_waist_mm)
    want_focus = f * zr**2 / (zr**2 + f**2)  # lens-to-waist, Gaussian focus shift
    assert sw[1] == pytest.approx(want_focus, rel=1e-9)
    assert sw[0] == pytest.approx(0.0, abs=1e-9)  # unpowered axis keeps its waist

    assert is_in(p1, want_focus)  # both axes in at the focus
    assert not is_in(p1, 50.0)  # focused axis is out half-way, the other axis is in
    assert not is_in(p1)  # at the lens too: zR of the focused axis ≈ f²/zR ≈ 2 mm
    assert pop_case(p1, want_focus) == "out_in"
    assert pop_case(propagate(p1, want_focus - 1.0), 2.0) == "in_in"
    assert pop_case(propagate(p1, want_focus), 100.0) == "in_out"
    assert pop_case(p1, 2 * f) == "out_out"
    assert waist_plane_s_mm(p1) == pytest.approx(want_focus, rel=1e-6)
    # The cached waist pilot: focused axis at its waist (pure imaginary q).
    wp = waist_pilot(p1)
    assert wp.s_mm == pytest.approx(want_focus, rel=1e-6)


# --- waist inside vs outside --------------------------------------------------------------


def test_waist_inside_vs_outside_segment():
    p = _pilot(s=-10.0, sw=(2.0, 2.0))  # e.g. ball lens: waist inside [0, 5]
    assert waist_in_span(p, 0.0, 5.0) and waist_in_span(p, 5.0, 0.0)
    code, text = near_caustic_warning(p, 0.0, 5.0)
    assert code == "near_caustic" and "2.000" in text
    assert not waist_in_span(p, 3.0, 8.0)
    assert near_caustic_warning(p, 3.0, 8.0) is None
    assert not waist_in_span(p, 2.0, 8.0)  # on the boundary is not inside

    inside = segment_route(propagate(p, 10.0 - 100.0), 200.0, SMALL_THETA)  # s0 = -100
    assert inside.steps[0].s_to_mm == pytest.approx(2.0)
    lo, hi = -100.0, 100.0
    assert lo < inside.waist_s_mm < hi

    outside = segment_route(propagate(p, 30.0), 50.0, SMALL_THETA)  # [20, 70], waist at 2
    assert outside.case == "out_out"
    assert outside.waist_s_mm == pytest.approx(2.0)
    assert not (20.0 < outside.waist_s_mm < 70.0)


def test_astigmatic_near_caustic_any_axis():
    p = _pilot(w0=(0.05, 0.3), sw=(10.0, -40.0))
    assert waist_in_span(p, 5.0, 15.0)  # x waist
    assert waist_in_span(p, -45.0, -35.0)  # y waist
    assert not waist_in_span(p, 15.0, 30.0)


# --- propagation consistency ----------------------------------------------------------------


@pytest.mark.parametrize("n", [1.0, 1.5168])
@pytest.mark.parametrize("ds", [0.0, 37.5, -120.0])
def test_propagate_matches_pilot_from_waist(n, ds):
    w0, sw, s0 = (0.04, 0.12), (12.0, -30.0), -55.0
    p = pilot_from_waist(w0, sw, s0, n, WL_UM, IDENTITY_FRAME)
    got = propagate(p, ds)
    want = pilot_from_waist(w0, sw, s0 + ds, n, WL_UM, IDENTITY_FRAME)
    assert np.allclose(got.Q, want.Q, rtol=0, atol=1e-12)
    assert got.s_mm == s0 + ds and got.n == n and got.wl0_um == WL_UM
    assert got.s_waist_mm == pytest.approx(sw, abs=1e-9)
    assert got.zR_mm == pytest.approx(want.zR_mm, rel=1e-12)
    assert not got.Q.flags.writeable


def test_propagate_rotated_astigmatic_q_adds_ds_over_n():
    p = _rotated(_pilot(w0=(0.04, 0.12), sw=(12.0, -30.0), n=1.5), math.radians(30.0))
    got = propagate(p, 25.0)
    assert np.allclose(got.Q, p.Q + (25.0 / 1.5) * np.eye(2), atol=1e-12)
    assert got.axes_angle_rad == pytest.approx(p.axes_angle_rad, abs=1e-9)


def test_propagate_moves_frame_along_local_z():
    c, s = math.cos(0.3), math.sin(0.3)
    frame = Frame(
        (
            (c, 0.0, s, 1.0),
            (0.0, 1.0, 0.0, 2.0),
            (-s, 0.0, c, 3.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    got = propagate(_pilot(frame=frame), 10.0).frame.matrix
    assert [row[3] for row in got[:3]] == pytest.approx([1.0 + 10 * s, 2.0, 3.0 + 10 * c])
    assert [row[:3] for row in got] == [row[:3] for row in frame.matrix]
    assert got[3] == (0.0, 0.0, 0.0, 1.0)


def test_apply_abcd_free_space_equals_propagate():
    p = _rotated(_pilot(w0=(0.04, 0.12), sw=(12.0, -30.0), n=1.5), 0.4)
    via_m = apply_abcd(p, _free(40.0, 1.5), 1.5)
    assert np.allclose(via_m.Q, propagate(p, 40.0).Q, atol=1e-12)
    assert via_m.s_mm == p.s_mm and via_m.frame is p.frame


def test_converging_lens_focuses_at_plus_f():
    """Sign test (D18): a converging f = 100 mm lens focuses at +100 mm."""
    f, w = 100.0, 1.0
    p = apply_abcd(_pilot(w0=(w, w)), _thin_lens(np.eye(2) / f), 1.0)
    zr = _zr(w)
    want = f * zr**2 / (zr**2 + f**2)
    assert p.s_waist_mm == pytest.approx((want, want), rel=1e-12)
    assert want == pytest.approx(100.0, rel=1e-3)
    w0_focus = math.sqrt(p.zR_mm[0] * WL_MM / math.pi)
    assert w0_focus == pytest.approx(WL_MM * f / (math.pi * w), rel=1e-3)  # λf/(πw)
    # Re(Q⁻¹) = n/R < 0: converging.
    assert np.all(np.diag(np.linalg.inv(p.Q).real) < 0)
    wp = waist_pilot(p)
    assert np.allclose(wp.Q.real, 0.0, atol=1e-9)
    assert is_in(wp) and pop_case(p, 2 * f) == "out_out"


def test_apply_abcd_into_glass_and_mirror():
    p = _pilot(w0=(0.5, 0.5))
    # Plane interface air -> glass is the identity in reduced form; physical zR scales by n.
    g = apply_abcd(p, np.eye(4), 1.5)
    assert g.n == 1.5 and np.allclose(g.Q, p.Q)
    assert g.zR_mm[0] == pytest.approx(1.5 * p.zR_mm[0], rel=1e-12)
    assert g.zR_mm[0] == pytest.approx(_zr(0.5, 1.5), rel=1e-12)
    # Plane mirror: n' = −n, reduced Q continuous, stored index |n'|.
    mirror = apply_abcd(p, np.eye(4), -1.0)
    assert mirror.n == 1.0 and np.allclose(mirror.Q, p.Q)


def test_apply_abcd_rejects_bad_shape():
    with pytest.raises(ValueError):
        apply_abcd(_pilot(), np.eye(2), 1.0)


def test_route_step_is_value_type():
    assert RouteStep("asm", 0.0, 1.0) == RouteStep("asm", 0.0, 1.0)
