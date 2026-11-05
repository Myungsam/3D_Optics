"""Tests of ``e1_e_lens_arm.py`` (lane sheet row p0-e1e, plan lines 401, 645, 757-758).

Run: ``uv run pytest scripts/bench_p0/tests/test_e1e.py -n 1``. Grids are small here: the numbers against the plan's
limits come from the experiment. What these tests pin is that the ray kernel is right on its own terms (analytic cases
and ``optray.trace``), that the estimators read back what is planted in them, and that a wave going through the bridge
obeys the sign convention. Nothing here asserts on wall-clock speed.
"""

from __future__ import annotations

import json
import math

import e1_e_lens_arm as e1e
import numpy as np
import pytest
from proto import compose as cp
from proto import metrics as mt
from proto.bridge import default_glass, run_arm
from proto.scene_path import arm_path, load_part, resolved

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import FIELD_DTYPE, Field
from tests.data.bench_scenes import AL100200G, HENE_UM, LA1131, Arm, Detector, Part, Scene, Source, s_l, s_l_al
from tests.data.bench_scenes import X as AXIS_X

WL = HENE_UM
K = 2.0 * math.pi / (WL * 1e-3)
LIMIT = e1e.LAMBDA_OVER_31_RAD


def one_lens_scene(name: str, z_det: float, wl_um: float = WL, w_mm: float = 1.0, *, reverse: bool = False) -> Scene:
    """A lens with its file axis along +z (or −z, so light crosses it in reverse) on a straight path."""
    normal = (0.0, 0.0, -1.0 if reverse else 1.0)
    return Scene(
        "one lens",
        {},
        (Part("L", "lens_zmx", (0.0, 0.0, 0.0), normal, 50.0, {"zmx": name}),),
        Source("laser", (0.0, 0.0, -30.0), (0.0, 0.0, 1.0), AXIS_X, wl_um, w_mm),
        (Detector("D", (0.0, 0.0, z_det), (0.0, 0.0, -1.0), AXIS_X, 3.0 * w_mm, 64),),
        64,
        (Arm("D", ("D",), ("L:P", "D")),),
        ("mutual",),
    )


# ---- the prescription and the index ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [LA1131, AL100200G])
def test_singlet_from_the_text_equals_the_parser(name) -> None:
    rx = e1e.read_singlet(name)
    s1 = load_part(name).surfaces[1]
    assert rx.curv == s1.curv
    assert rx.conic == s1.conic
    assert rx.thickness_mm == s1.thickness
    assert rx.glass == s1.glass_name == "N-BK7"
    if s1.kind == "EVENASPH":
        assert (rx.a4, rx.a6) == (s1.parm[1][1], s1.parm[2][1])


def test_singlet_reader_refuses_what_the_kernel_cannot_trace() -> None:
    with pytest.raises(ValueError, match="flat SURF 2|N-BK7"):
        e1e.read_singlet("45-089.zmx")


def test_index_agrees_with_the_glass_provider() -> None:
    system = load_part(LA1131)
    for wl in (0.486, 0.532, WL):
        assert e1e.n_bk7(wl) == pytest.approx(float(default_glass().indices(system, wl)[1]), abs=1e-9)


# ---- the kernel, analytic -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("reverse", [False, True])
def test_kernel_gives_the_thick_lens_formula_near_the_axis(reverse) -> None:
    """EFL from C and the back focus from D, either way through a plano-convex lens."""
    rx = e1e.read_singlet(LA1131)
    n = e1e.n_bk7(WL)
    efl = 1.0 / ((n - 1.0) * rx.curv)
    scene = one_lens_scene(LA1131, 80.0, reverse=reverse)
    m = e1e.ray_matrix(scene, scene.arms[0])
    assert -1.0 / m.c == pytest.approx(efl, rel=1e-7)
    assert m.a * m.d - m.b * m.c == pytest.approx(1.0, abs=1e-7)  # air on both ends: det = 1 in reduced form


def test_kernel_axial_path_is_the_sum_of_its_legs() -> None:
    rx = e1e.read_singlet(LA1131)
    scene = one_lens_scene(LA1131, 80.0)
    hit = e1e.trace_arm(scene, scene.arms[0], 0.0, 0.0)
    assert float(hit.opl) == pytest.approx(30.0 + e1e.n_bk7(WL) * rx.thickness_mm + 80.0 - rx.thickness_mm, abs=1e-12)


def test_aspheric_lens_is_stigmatic_at_its_design_wavelength() -> None:
    """AL100200G in its design direction, convex to the collimated beam at 532 nm: rays across most of the 85 mm pupil
    meet within the Airy radius, which a sag or normal error of the kernel would not allow."""
    rx = e1e.read_singlet(AL100200G)
    n = e1e.n_bk7(0.532)
    efl = 1.0 / ((n - 1.0) * rx.curv)
    bfl = efl - rx.thickness_mm / n
    scene = one_lens_scene(AL100200G, rx.thickness_mm + bfl, wl_um=0.532, w_mm=5.0)
    r = np.linspace(0.0, 40.0, 81)
    hit = e1e.trace_arm(scene, scene.arms[0], r, 0.0 * r)
    assert np.max(np.hypot(hit.u, hit.v)) <= 1.22 * 0.532e-3 * efl / 40.0


@pytest.mark.parametrize(
    "factory",
    [s_l, s_l_al, lambda: s_l_al(convex_facing=True), lambda: s_l(convex_facing=False)],
    ids=["S-L", "S-L-AL", "S-L-AL-convex", "S-L-flats"],
)
def test_kernel_agrees_with_the_repo_tracer_along_a_whole_arm(factory) -> None:
    scene = resolved(factory())
    for arm in scene.arms[:4]:
        out = e1e.kernel_vs_tracer(scene, arm)
        assert out["position_mm"] <= e1e.TRACE_TOL_MM, (arm.path, out)
        assert out["opl_mm"] <= e1e.TRACE_TOL_MM, (arm.path, out)


def test_kernel_follows_a_moved_lens_like_the_repo_tracer() -> None:
    scene = e1e.moved(resolved(s_l()), "L2", (0.03, 0.0, 0.05))
    out = e1e.kernel_vs_tracer(scene, scene.arms[0])
    assert out["position_mm"] <= e1e.TRACE_TOL_MM
    assert out["opl_mm"] <= e1e.TRACE_TOL_MM


def test_lens_pair_inverts_the_image_and_arm_b_does_not() -> None:
    scene = resolved(s_l())
    a = e1e.ray_matrix(scene, scene.arms[0])
    b = e1e.ray_matrix(scene, scene.arms[1])
    assert a.a == pytest.approx(-1.0, abs=1e-6)
    assert a.c == pytest.approx(0.0, abs=1e-9)
    assert b.a == pytest.approx(1.0, abs=1e-9)
    assert b.b == pytest.approx(600.0, abs=1e-6)
    # path to the first and from the last principal plane: the 4f takes 2·EFL off, and the glass counts t/n
    rx = e1e.read_singlet(LA1131)
    n = e1e.n_bk7(WL)
    efl = 1.0 / ((n - 1.0) * rx.curv)
    to_detector = 600.0 - 2.0 * rx.thickness_mm * (1.0 - 1.0 / n)
    assert a.b == pytest.approx(-(to_detector - 4.0 * efl), abs=1e-5)


# ---- the ray map --------------------------------------------------------------------------------------------------


def test_ray_map_lands_on_every_pixel_and_keeps_the_power() -> None:
    scene = resolved(s_l())
    spec = scene.detector
    u, v, dx = e1e.detector_axes_mm(spec, 128)
    rm = e1e.ray_map(scene, scene.arms[0], u, v)
    assert rm.valid.all()
    assert rm.worst_residual_mm <= e1e.AIM_TOL_MM
    hit = e1e.trace_arm(scene, scene.arms[0], rm.x0, rm.y0)
    assert np.max(np.hypot(hit.u - u, hit.v - v)) <= e1e.AIM_TOL_MM
    # ∫I dA = π w²/2, the input's power: the Jacobian is the right one
    assert float(np.sum(rm.intensity)) * dx * dx == pytest.approx(math.pi / 2.0, rel=1e-4)


def test_ray_map_sees_the_inversion() -> None:
    """Pixel (u, v) comes from the input point the transport matrix sends to (−u, −v), by the lens pair's A = −1."""
    scene = resolved(s_l())
    u, v = np.array([[0.7]]), np.array([[-0.2]])
    rm = e1e.ray_map(scene, scene.arms[0], u, v)
    r = e1e.transport_matrix(scene, scene.arms[0])
    plain = r @ np.array([float(rm.x0[0, 0]), float(rm.y0[0, 0])])
    assert plain == pytest.approx([-0.7, 0.2], abs=2e-3)  # the rest is the lens's aberration, at r = 0.73 mm


def test_ray_map_leaves_out_a_pixel_behind_a_fold() -> None:
    """Far out on the strongly aberrated S-L the map folds back: such a pixel must not count as measured."""
    scene = resolved(e1e.with_beam(s_l(), 2.5))
    axis = np.linspace(0.0, 7.4, 64)
    u, v = axis[None, :], np.zeros((1, 64))
    rm = e1e.ray_map(scene, scene.arms[0], u, v)
    assert rm.valid[0, 0]
    assert not rm.valid.all()


def test_r2_of_a_free_arm_is_the_exact_gaussian() -> None:
    """R2 on arm B (no lens) against the closed form, phase and amplitude: that term of the reference is not fitted."""
    scene = resolved(s_l())
    arm = scene.arms[1]
    u, v, _ = e1e.detector_axes_mm(scene.detector, 64)
    rm = e1e.ray_map(scene, arm, u, v)
    got = e1e.ray_field(scene, arm, rm, u, v, diffraction=True) / e1e.splitter_coeff(scene, arm)
    z = 600.0
    z_r = math.pi / (WL * 1e-3)
    q = complex(z, z_r)
    exact = (1j * z_r / q) * np.exp(-0.5j * K * (u * u + v * v) / q) * np.exp(-1j * K * z)
    assert mt.rel_l2(got, exact) <= 1e-6


def test_r2_with_a_lens_is_the_exact_gaussian_after_an_ideal_lens() -> None:
    """z = 150 mm behind an f = 100 mm lens (past the focus): a matrix with C ≠ 0 and A < 0, closed form again."""
    scene = e1e.sign_scene(150.0, 1.5, 64)
    arm = scene.arms[0]
    u, v, _ = e1e.detector_axes_mm(scene.detector)
    rm = e1e.ray_map(scene, arm, u, v)
    m = rm.matrix
    assert (m.a, m.b, m.c, m.d) == pytest.approx((-0.5, 125.0, -0.01, 0.5), abs=1e-7)
    got = e1e.ray_field(scene, arm, rm, u, v, diffraction=True)
    z_r = math.pi / (WL * 1e-3)
    q0 = 1j * z_r
    q = (m.a * q0 + m.b) / (m.c * q0 + m.d)
    exact = np.exp(-1j * K * float(e1e.trace_arm(scene, arm, 0.0, 0.0).opl)) / (m.a + m.b / q0)
    exact = exact * np.exp(-0.5j * K * (u * u + v * v) / q)
    lit = np.abs(exact) ** 2 >= 1e-3 * float(np.max(np.abs(exact) ** 2))
    # the closed form is paraxial, the kernel's free path is not: 150 mm·(√(1 + s²) − 1 − s²/2), s = 2r/f, is the rest
    slope2 = 4.0 * (u * u + v * v) / (100.0 * 100.0)
    exact = exact * np.exp(-1j * K * 150.0 * (np.sqrt(1.0 + slope2) - 1.0 - 0.5 * slope2))
    assert phase_of(got, exact, lit) <= 1e-3
    assert mt.rel_l2(got[lit], exact[lit]) <= 1e-3


def phase_of(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    return float(np.max(np.abs(np.angle(a * np.conj(b)))[mask]))


# ---- the estimators ------------------------------------------------------------------------------------------------


def gaussian_map(n: int = 128, half: float = 3.0, w: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    axis = (np.arange(n) - n // 2) * (2.0 * half / n)
    x, y = np.meshgrid(axis, axis)
    return np.exp(-(x * x + y * y) / (w * w)), x * x + y * y


def test_phase_stats_reads_back_a_planted_piston_and_a_planted_curvature() -> None:
    amp, r2 = gaussian_map()
    ref = amp * np.exp(1j * 3.0)  # a carrier, so nothing passes because it is 0
    mask = np.ones_like(amp, dtype=bool)
    weight = amp * amp
    assert e1e.phase_stats(ref, ref, weight, mask)["rms_abs_rad"] == pytest.approx(0.0, abs=1e-12)

    piston = e1e.phase_stats(ref * np.exp(0.15j), ref, weight, mask)
    assert piston["rms_abs_rad"] == pytest.approx(0.15, abs=1e-12)
    assert piston["piston_rad"] == pytest.approx(0.15, abs=1e-12)
    assert piston["rms_rad"] == pytest.approx(0.0, abs=1e-12)

    c = 0.2
    curved = e1e.phase_stats(ref * np.exp(1j * c * r2), ref, weight, mask)
    # weight exp(−2r²): r² is exponential with mean and deviation ½, so the RMS about the mean is c/2
    assert curved["rms_rad"] == pytest.approx(0.5 * c, rel=2e-2)


def test_phase_stats_survives_a_wrapped_carrier() -> None:
    amp, _ = gaussian_map()
    ref = amp * np.exp(1j * 1e4 * np.arange(amp.size).reshape(amp.shape))  # a phase that wraps from pixel to pixel
    out = e1e.phase_stats(ref * np.exp(0.1j), ref, amp, np.ones_like(amp, dtype=bool))
    assert out["rms_abs_rad"] == pytest.approx(0.1, abs=1e-9)


def test_phase_stats_looks_only_inside_the_mask_and_counts_an_empty_one_as_failed() -> None:
    amp, r2 = gaussian_map()
    bad = np.where(r2 > 4.0, 2.0, 0.0)
    inside = r2 <= 4.0
    out = e1e.phase_stats(amp * np.exp(1j * bad), amp, amp, inside)
    assert out["rms_abs_rad"] == pytest.approx(0.0, abs=1e-12)
    assert out["n"] == int(inside.sum())
    empty = e1e.phase_stats(amp, amp, amp, np.zeros_like(amp, dtype=bool))
    assert empty["n"] == 0 and not empty["rms_abs_rad"] < math.inf


@pytest.mark.parametrize("c", [0.0, 0.1, 0.4, 1.5])
def test_v_of_two_gaussians_with_a_curvature_between_them_is_the_closed_form(c) -> None:
    amp, r2 = gaussian_map(256, 4.0)
    a, b = amp + 0j, amp * np.exp(1j * c * r2)
    expected = 1.0 / math.sqrt(1.0 + (0.5 * c) ** 2)
    assert e1e._v_of(a, b) == pytest.approx(expected, abs=1e-6)
    assert mt.v_mutual(a * np.conj(b), np.abs(a) ** 2, np.abs(b) ** 2) == pytest.approx(expected, abs=1e-6)


def test_lit_mask_needs_both_arms() -> None:
    a = np.array([1.0, 1.0, 1e-4, 1e-4])
    b = np.array([1.0, 1e-4, 1.0, 1e-4])
    assert e1e.lit_mask(a, b).tolist() == [True, False, False, False]


def test_upsampling_keeps_the_samples_and_the_origin() -> None:
    amp, r2 = gaussian_map(64, 3.0)
    u = (amp * np.exp(0.3j * r2)).astype(FIELD_DTYPE)
    field = Field(u, 6.0 / 64, 6.0 / 64, WL, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    fine = e1e.upsampled(field, 4)
    assert fine.dx == pytest.approx(field.dx / 4.0)
    centre = 4 * 64 // 2
    assert np.asarray(fine.u)[centre, centre] == pytest.approx(u[32, 32], abs=1e-5)
    assert np.asarray(fine.u)[centre + 40, centre - 20] == pytest.approx(u[32 + 10, 32 - 5], abs=1e-5)


def test_interp_table_falls_with_sampling_and_quotes_the_right_size() -> None:
    rows = e1e.interp_kernel_table()
    for kind in ("quadratic", "quartic"):
        values = [r["rel_l2_lit"] for r in rows if r["kind"] == kind]
        assert values == sorted(values, reverse=True)
    quad = {r["px_per_fringe_at_w"]: r["rel_l2_lit"] for r in rows if r["kind"] == "quadratic"}
    assert quad[8.0] <= 1.5e-3 <= quad[4.0]  # p0-compose's size for this case: 1.5e-3 at 8, 2.3 % at 4 px per fringe
    assert quad[4.0] <= 4e-2


# ---- the sign test ------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sign():
    return e1e.sign_test(128, 64)


def test_a_converging_lens_focuses_at_plus_100_mm(sign) -> None:
    assert abs(sign["z_focus_mm"] - 100.0) <= e1e.SIGN_TOL_MM
    assert sign["w_focus_mm"] == pytest.approx(sign["w_nominal_mm"], rel=0.05)


def test_wave_converges_before_the_focus_and_diverges_after_it(sign) -> None:
    assert sign["z50"]["converges"] is True and sign["z50"]["phase_step_outward_rad"] > 0.0
    assert sign["z150"]["converges"] is False and sign["z150"]["phase_step_outward_rad"] < 0.0


def test_wave_and_kernel_agree_on_the_phase_and_the_pi_of_the_focus(sign) -> None:
    assert sign["z50"]["r2"]["rms_abs_rad"] <= LIMIT
    assert sign["z150"]["r2"]["rms_abs_rad"] <= LIMIT  # R2's g holds the π; a missing one would read π here
    assert sign["z50"]["conjugate_rms_rad"] > LIMIT


def test_a_diverging_lens_does_not_pass_as_converging() -> None:
    """The estimator of ``converges`` itself: f = −100 mm reads as diverging on the same plane."""
    scene = e1e.sign_scene(50.0, 3.0, 64)
    part = Part("L", "lens_ideal", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 12.7, {"f_mm": -100.0})
    scene = Scene(scene.name, scene.scan, (part,), scene.source, scene.detectors, 128, scene.arms, scene.v_kind)
    here = e1e._require(run_arm(e1e._require(arm_path(scene, 0)), e1e.field_grid(128)))
    field = cp.evaluate_arm(cp.Arm(here.field, here.opl_mm), e1e.compose_detector(scene.detector)).u()
    assert float(np.angle(np.sum(field[:, 35:] * np.conj(field[:, 34:-1])))) < 0.0


# ---- scene variants -------------------------------------------------------------------------------------------------


def test_with_beam_keeps_rule_5w_and_three_w_on_the_detector() -> None:
    scene = resolved(e1e.with_beam(s_l(), 2.0))
    assert scene.source.w_mm == 2.0
    assert scene.detector.half_width_mm == 6.0
    assert all(p.radius_mm >= 16.0 for p in scene.parts if p.kind in ("mirror", "splitter"))
    assert scene.targets == {}


def test_ideal_variant_is_afocal_and_keeps_the_arm() -> None:
    scene = resolved(e1e.ideal_lenses(s_l()))
    assert [p.kind for p in scene.parts if p.id in ("L1", "L2")] == ["lens_ideal", "lens_ideal"]
    m = e1e.ray_matrix(scene, scene.arms[0])
    assert m.a == pytest.approx(-1.0, abs=1e-7)
    assert m.c == pytest.approx(0.0, abs=1e-9)
    assert scene.arms[0].path == s_l().arms[0].path


def test_wavelength_variant_moves_the_gap_with_the_lens() -> None:
    scene = resolved(e1e.at_wavelength(s_l(), 0.532))
    m = e1e.ray_matrix(scene, scene.arms[0])
    assert scene.source.wl_um == 0.532
    assert m.c == pytest.approx(0.0, abs=1e-9)


def test_tilted_m_b_is_the_scene_modules_tilt() -> None:
    base = s_l()
    want = s_l(m_b_tilt_mrad=1.0).part("M_B").normal
    assert e1e._tilted_m_b(base.part("M_B"), 1.0).normal == pytest.approx(want, abs=1e-15)
    assert e1e._tilted_m_b(base.part("M_A"), 1.0) is base.part("M_A")


def test_stepped_mirror_adds_a_quarter_wave_to_arm_b_only() -> None:
    scene = resolved(s_l())
    arm_a, arm_b = scene.arms[0], scene.arms[1]
    for k in (1, 3):
        moved = e1e.stepped(scene, k)
        change = float(e1e.trace_arm(moved, arm_b, 0.0, 0.0).opl - e1e.trace_arm(scene, arm_b, 0.0, 0.0).opl)
        assert change == pytest.approx(k * WL * 1e-3 / 4.0, abs=1e-12)
        assert float(e1e.trace_arm(moved, arm_a, 0.0, 0.0).opl) == float(e1e.trace_arm(scene, arm_a, 0.0, 0.0).opl)


def test_splitter_coefficients_are_the_compose_convention() -> None:
    scene = resolved(s_l())
    a1, b1, a2, b2 = scene.arms
    assert e1e.splitter_coeff(scene, a1) == pytest.approx(0.5j)
    assert e1e.splitter_coeff(scene, b1) == pytest.approx(0.5j)
    assert e1e.splitter_coeff(scene, a2) == pytest.approx(0.5)
    assert e1e.splitter_coeff(scene, b2) == pytest.approx(-0.5)


# ---- whole scene on small grids --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_bundle():
    return e1e.bundle(s_l(), 128, 64)


def test_small_bundle_runs_every_measurement(small_bundle) -> None:
    case = small_bundle["case"]
    assert case["v_r1"] == pytest.approx(small_bundle["pinned_v_ray"], abs=e1e.PIN_TOL)
    assert case["opl_mm"][0] == pytest.approx(case["opl_ray_mm"][0], abs=e1e.TRACE_TOL_MM)
    assert case["opl_mm"][1] == pytest.approx(case["opl_ray_mm"][1], abs=e1e.TRACE_TOL_MM)
    assert case["abcd_a"]["a"] < 0.0 < case["abcd_b"]["a"]
    assert small_bundle["four_step"]["phase_pixel_rms_rad"] <= 1e-3
    assert small_bundle["four_step"]["v_dev_abs"] <= 1e-3


def test_planted_defects_change_what_they_should(small_bundle) -> None:
    planted = small_bundle["planted"]
    case = small_bundle["case"]
    assert planted["conjugate_rms_rad"] > 1.5 * case["signal_rms_rad"]
    assert planted["minus_abs_rms_rad"] == pytest.approx(math.pi, abs=0.3)
    assert planted["minus_rms_rad"] == pytest.approx(case["r1"]["rms_rad"], abs=1e-9)
    assert planted["piston_abs_rms_rad"] > e1e.PLANTED_PISTON_RAD - 0.1
    assert planted["tripled_rms_rad"] > 1.5 * case["signal_rms_rad"]


@pytest.fixture(scope="module")
def asym():
    return e1e.asymmetric_check(s_l(), 128, 64)


def test_asymmetric_beam_shows_the_inversion_of_the_lens_pair(asym) -> None:
    """Arm A's image is inverted and arm B's is not, so the odd parts cancel in the overlap: the closed form with
    ε² = a² + b² (⟨x²⟩ = w²/4), and the wave agrees with it. The round beam of the scene cannot show any of this."""
    epsilon2 = e1e.ASYM_A**2 + e1e.ASYM_B**2
    assert asym["v_ref"] == pytest.approx((1.0 - epsilon2 / 4.0) / (1.0 + epsilon2 / 4.0), abs=0.02)
    assert asym["wave"]["v_dev_rel"] <= 2e-3
    assert asym["wave"]["amp_a_rel_l2_lit"] <= 5e-3


def test_mirror_images_of_arm_a_show_in_v_and_amplitude(asym) -> None:
    for name in ("rot180", "mirror_u", "mirror_v"):
        assert asym[name]["v_dev_rel"] > e1e.V_TOL_REL, name
        assert asym[name]["amp_a_rel_l2_lit"] > 20.0 * asym["wave"]["amp_a_rel_l2_lit"], name
    # no inversion: the same beam in both arms, so only the round scene's own aberration is left
    assert asym["rot180"]["v"] == pytest.approx(0.981, abs=5e-3)


def test_mirrored_is_about_the_detector_centre() -> None:
    amp = (np.arange(16.0).reshape(4, 4) + 1j).astype(FIELD_DTYPE)
    at = cp.ArmAtDetector(amp, np.zeros((4, 4)), 1.0, WL, 0.0)
    both = np.asarray(e1e._mirrored(at, (0, 1)).amp)
    # pixel 2 is the centre: (j, i) reads what was at (4 − j, 4 − i) wherever that lies on the grid
    assert both[2, 2] == amp[2, 2]
    assert both[1, 3] == amp[3, 1]
    assert both[3, 1] == amp[1, 3]


# ---- where a residual enters --------------------------------------------------------------------------------------


def test_fresnel_model_without_aberration_is_the_closed_form() -> None:
    """Direct quadrature against R2's own Gaussian: the sign of the kernel, the π of the focus, the amplitude."""
    out = e1e.fresnel_thin_model(1.0, 50.0, 0.0)
    assert out["rms_rad"] <= 1e-5
    assert abs(out["piston_rad"]) <= 1e-5
    assert out["amp_rel_l2"] <= 1e-5


@pytest.mark.parametrize(("w", "f", "a"), [(1.0, 50.0, -0.17), (2.5, 50.0, -0.17), (5.0, 201.7, -2e-3)])
def test_fresnel_model_says_the_wave_behind_a_focus_is_the_eikonal(w, f, a) -> None:
    out = e1e.fresnel_thin_model(w, f, a)
    assert out["signal_rms_rad"] > 0.1
    assert out["rms_rad"] <= 1e-3


def test_fresnel_model_can_fail() -> None:
    """A reference that does not know the aberration reads the aberration back."""
    out = e1e.fresnel_thin_model(2.0, 50.0, -0.17, a_reference=0.0)
    assert out["signal_rms_rad"] > LIMIT
    assert out["rms_rad"] > LIMIT
    assert out["rms_rad"] > 1000.0 * e1e.fresnel_thin_model(2.0, 50.0, -0.17)["rms_rad"]


def test_quartic_coefficient_is_the_arm_s_own_aberration() -> None:
    scene = resolved(s_l())
    a = e1e.quartic_coefficient(scene)
    rms_of_quartic = abs(a) * math.sqrt(1.25) * scene.source.w_mm**4  # weight exp(−2r²/w²)
    assert rms_of_quartic == pytest.approx(0.176, rel=0.1)
    assert abs(e1e.quartic_coefficient(resolved(s_l_al()))) <= 1e-5 * abs(a)


def test_plane_walk_reads_each_plane(small_bundle) -> None:
    rows = e1e.plane_walk(s_l(), 128, 64)
    assert [row["s_mm"] for row in rows] == sorted(row["s_mm"] for row in rows)
    assert len(rows) == 6
    assert all(row["r2_rms_rad"] <= 0.02 for row in rows)
    assert rows[0]["r2_rms_rad"] <= rows[-1]["r2_rms_rad"]  # before anything can go wrong


def test_power_row_says_the_plan_limits_are_blind_on_s_l() -> None:
    row = e1e.power_row(s_l(), 128, 64)
    assert row["real"]["fires"] is False
    assert row["smallest_error_caught"] > 1.0  # λ/31 is above the whole aberration
    assert row["half_missing"]["fires"] is False
    assert row["ideal"]["fires"] is False
    # what was planted, on top of the wave's own distance from R1 (its diffraction): the triangle inequality
    spread = row["real"]["rms_rad"]
    assert (
        0.5 * row["signal_rms_rad"] - spread <= row["half_missing"]["rms_rad"] <= 0.5 * row["signal_rms_rad"] + spread
    )
    assert row["ideal"]["r2_rms_rad"] > 10.0 * row["real"]["r2_rms_rad"]  # R2's residual can still tell them apart


def test_power_row_says_the_convex_scene_has_power() -> None:
    row = e1e.power_row(s_l_al(convex_facing=True), 128, 64)
    assert row["real"]["fires"] is False
    assert row["smallest_error_caught"] < 0.5
    assert row["half_missing"]["fires"] is True
    assert row["ideal"]["fires"] is True


def test_power_proposals_recommend_only_what_the_row_supports() -> None:
    entry = {"fires": True}
    good = {"real": {"fires": False}, "half_missing": entry, "ideal": entry}
    assert e1e._power_proposals({}) == {}
    assert e1e._power_proposals({"S-L-AL 볼록": good})["ac36.power_recommended"] == "a"
    bad = {"real": {"fires": True}, "half_missing": entry, "ideal": entry}
    assert e1e._power_proposals({"S-L-AL 볼록": bad})["ac36.power_recommended"] != "a"
    blind = {"real": {"fires": False}, "half_missing": {"fires": False}, "ideal": entry}
    assert e1e._power_proposals({"S-L-AL 볼록": blind})["ac36.power_recommended"] != "a"


def test_route_summary_takes_the_first_leg_past_the_asm_and_leaves_the_oracle_out() -> None:
    def row(case: str, routes: list[str], rms: float, abs_rms: float) -> dict:
        return {"case": case, "routes_a": routes, "r2_rms_rad": rms, "r2_abs_rms_rad": abs_rms}

    table = [
        row("a", ["asm", "asm", "debye", "asm", "concentric"], 1e-3, 2e-3),
        row("b", ["asm", "debye", "asm"], 3e-3, 1e-3),
        row("c", ["asm", "concentric", "debye"], 5e-3, 6e-3),
        row("S-L thin", ["asm", "fresnel2"], 0.4, 0.5),
        {"case": "failed", "error": "no chief"},
    ]
    out = e1e.route_summary(table)
    assert sorted(out) == ["concentric", "debye"]
    assert out["debye"] == {"cases": 2, "worst_case": "b", "r2_rms_rad": 3e-3, "r2_abs_rms_rad": 2e-3}
    assert out["concentric"]["worst_case"] == "c"


def test_field_grid_keeps_the_contract_cap_unless_asked() -> None:
    assert e1e.field_grid(512).n_max == 2048
    assert e1e.field_grid(2048, 4096).n_max == 4096


# ---- the result ------------------------------------------------------------------------------------------------------


def test_main_writes_a_valid_quick_result(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPTRAY_BENCH_QUICK", "1")
    monkeypatch.setenv("OPTRAY_BENCH_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("OPTRAY_BENCH_CKPT_DIR", str(tmp_path / "ckpt"))
    e1e.main([])
    result = json.loads((tmp_path / "E1e.json").read_text(encoding="utf-8"))
    assert result["exp"] == "E1e" and result["verdict"] in ("합격", "사용자 보고")
    assert result["checked_range"]["not_checked"]
    assert result["negative_controls"]
    assert {c["case"] for c in result["criteria"]} >= {"S-L", "S-L-AL"}
    assert (tmp_path / "E1e.detail.json").is_file()
    assert "verdict" in capsys.readouterr().out
