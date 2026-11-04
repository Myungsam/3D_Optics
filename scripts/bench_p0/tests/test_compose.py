"""Tests of scripts/bench_p0/proto/compose.py (lane sheet p0-compose; plan §3.3 lines 205-235, 266-272, 283-284).

Run: ``uv run pytest scripts/bench_p0/tests/test_compose.py -n 1``. Fields here are synthetic contract ``Field``
objects, so no bridge is involved. Every part has an analytic case at small, mid and large values and a planted defect.

Real pipeline fields appear in one group: a ``Field`` carried to a nearby plane against the pipeline's own field there.
Not checked here: the bridge's paths and whole scenes (E1d, E1e do that), twisted ``ref_Q`` over the ASM route (warning
only), glass arms with a wavelength-dependent frame (E2).
"""

from __future__ import annotations

import math

import common
import numpy as np
import pytest
from proto import compose as cp
from proto import metrics as mt
from proto import sampling as sp

from optray.contracts.optics_types import IDENTITY_FRAME, Frame
from optray.contracts.source_imaging_types import LaserSource
from optray.contracts.wave_types import FIELD_DTYPE, Field, GridSpec, sphere_exact_phase
from optray.glass.catalog import default_glass_provider
from optray.wave.pipeline import WavePipeline
from optray.wave.propagators.asm import AngularSpectrum
from optray.zmx.load import load_zmx

WL = 0.6328
WL_MM = WL * 1e-3
K = 2.0 * math.pi / WL_MM


def rot_frame(origin=(0.0, 0.0, 0.0), rx: float = 0.0, ry: float = 0.0) -> Frame:
    """Local z along the chief ray: rotation about x by ``rx``, then about y by ``ry`` (z tilts toward +x for ry >
    0)."""
    cx, sx, cy, sy = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry)
    rot = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rows = tuple((*(float(v) for v in row), float(o)) for row, o in zip(rot, origin, strict=True))
    return Frame((*rows, (0.0, 0.0, 0.0, 1.0)))


def axes(n: int, d: float) -> np.ndarray:
    return (np.arange(n) - n // 2) * d


def mesh(n: int, d: float) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(axes(n, d), axes(n, d))


def make_field(u, d, *, wl=WL, n=1.0, rep="plane", q=None, r=None, frame=IDENTITY_FRAME, dy=None) -> Field:
    return Field(np.asarray(u, dtype=FIELD_DTYPE), d, d if dy is None else dy, wl, n, 0.0, rep, q, r, frame)


def flat_field(half_mm: float, *, frame=IDENTITY_FRAME, n=1.0, wl=WL, count: int = 64) -> Field:
    return make_field(np.ones((count, count)), 2.0 * half_mm / count, frame=frame, n=n, wl=wl)


def square_detector(half_mm: float, count: int, frame=IDENTITY_FRAME) -> cp.Detector:
    return cp.Detector(frame, count, count, 2.0 * half_mm / count, 2.0 * half_mm / count)


# ---- plane waves ---------------------------------------------------------------


@pytest.mark.parametrize(
    "theta_a, theta_b, n, half_mm, count",
    [
        (0.5e-4, -0.5e-4, 1.0, 6.0, 128),  # small: α = 0.05 mrad each way
        (1e-3, -1e-3, 1.0, 6.0, 512),  # mid
        (2e-3, 0.0, 1.0, 6.0, 512),  # asymmetric
        (1e-3, -1e-3, 1.5, 6.0, 1024),  # in glass
        (0.1, -0.1, 1.0, 0.1, 512),  # large
        (0.35, 0.1, 1.0, 0.05, 512),  # large, asymmetric
    ],
)
def test_two_plane_waves_match_the_closed_form(theta_a, theta_b, n, half_mm, count):
    det = square_detector(half_mm, count)
    arms = [
        cp.Arm(flat_field(1.5 * half_mm / math.cos(t), frame=rot_frame(ry=t), n=n), 0.0) for t in (theta_a, theta_b)
    ]
    out = cp.compose(arms, det)
    x = axes(count, det.dx)[None, :]
    k_n = K * n
    ca, cb = math.cos(theta_a), math.cos(theta_b)
    closed = ca + cb + 2.0 * math.sqrt(ca * cb) * np.cos(k_n * (math.sin(theta_a) - math.sin(theta_b)) * x)
    assert out.warnings == ()
    assert np.max(np.abs(out.intensity - closed)) <= 1e-5 * max(ca + cb, 1.0)
    opd = n * (math.sin(theta_a) - math.sin(theta_b)) * x
    assert np.max(np.abs(out.opd_mm[(0, 1)] - opd)) <= 1e-12


@pytest.mark.parametrize("alpha_mrad, half_mm", [(0.1, 24.0), (0.5, 6.0), (1.0, 6.0), (2.0, 6.0), (10.0, 1.2)])
def test_fringe_spacing_of_tilted_arms_small_mid_large(alpha_mrad, half_mm):
    """Plan §6.1, symmetric tilts: Λ = λ/(2 sin α). α = 0.1 mrad has the plan's 5.06 fringes with w = 8 mm."""
    alpha = alpha_mrad * 1e-3
    spacing_mm = WL_MM / (2.0 * math.sin(alpha))
    w = max(2.0, 2.53 * spacing_mm) if alpha_mrad < 10.0 else 0.3
    count = 1024
    det = square_detector(half_mm, count)
    x, y = mesh(count, det.dx)
    envelope = np.exp(-(x * x + y * y) / (w * w))
    arms = []
    for t in (alpha, -alpha):
        frame = rot_frame(ry=t)
        field = make_field(envelope, det.dx, frame=frame)  # same grid, the frame only turns the phase front
        arms.append(cp.Arm(field, 0.0))
    out = cp.compose(arms, det)
    est = mt.fringe_period(out.intensity, det.dx, det.dy, sum(out.arm_intensity))
    assert est.period_um == pytest.approx(spacing_mm * 1e3, rel=1e-3)  # plan limit ±0.5 %
    assert est.px_per_fringe > 4.0
    assert est.fx_per_mm == pytest.approx(1.0 / spacing_mm, rel=1e-3)
    assert abs(est.fy_per_mm) <= 1e-3 / spacing_mm
    plane = mt.linear_phase_fit(out.mutual[(0, 1)], det.dx, det.dy)  # the other estimator, on the same scene
    assert abs(plane.fx_per_mm) == pytest.approx(1.0 / spacing_mm, rel=1e-5)
    assert plane.fx_per_mm < 0.0  # arg(U_a U_b*) = −k·Δ, and arm a has the larger path at +x


def test_f4_spacing_error_is_smaller_than_the_plan_fft_estimator():
    """F4 measured −0.19 % at α = 0.5, 1 mrad with a bare FFT maximum on 1024², ±6 mm, w0 = 2 mm. That is the nearest
    bin, and the refined peak is 100 times closer. F4's +0.14 % at 2 mrad does not reproduce: the nearest bin gives
    −0.20 % there."""
    w = 2.0
    count = 1024
    det = square_detector(6.0, count)
    x, y = mesh(count, det.dx)
    envelope = np.exp(-(x * x + y * y) / (w * w))
    for alpha_mrad in (0.5, 1.0, 2.0):
        alpha = alpha_mrad * 1e-3
        arms = [cp.Arm(make_field(envelope, det.dx, frame=rot_frame(ry=t)), 0.0) for t in (alpha, -alpha)]
        out = cp.compose(arms, det)
        est = mt.fft_peak(out.intensity, det.dx, det.dy)
        expected = WL / (2.0 * math.sin(alpha))
        assert abs(est.period_um / expected - 1.0) <= 2e-5
        bins = 12.0 * 1e3 / expected
        nearest = 12.0 * 1e3 / round(bins)
        assert nearest / expected - 1.0 == pytest.approx(
            {0.5: -0.0019, 1.0: -0.0019, 2.0: -0.0020}[alpha_mrad], abs=1e-4
        )


def test_opl_and_coefficient_signs():
    """Phase is −k0·OPL (D18): a longer path in arm b raises arg(U_a U_b*) by +k·OPL_b; r = i√R adds +π/2."""
    det = square_detector(1.0, 32)
    base = flat_field(2.0)
    plain = cp.compose([cp.Arm(base, 0.0), cp.Arm(base, 0.0)], det).mutual[(0, 1)]
    assert np.max(np.abs(plain - 1.0)) <= 1e-6
    for opl in (WL_MM / 8.0, WL_MM / 4.0, 0.3 * WL_MM):
        late = cp.compose([cp.Arm(base, 0.0), cp.Arm(base, opl)], det).mutual[(0, 1)]
        assert np.max(np.abs(late - np.exp(1j * K * opl))) <= 1e-6
    beam_split = cp.compose(
        [cp.Arm(base, 0.0, coeff=1j * math.sqrt(0.3)), cp.Arm(base, 0.0, coeff=math.sqrt(0.7))], det
    )
    expected = 1j * math.sqrt(0.3 * 0.7)
    assert np.max(np.abs(beam_split.mutual[(0, 1)] - expected)) <= 1e-6
    assert np.max(np.abs(beam_split.arm_intensity[0] - 0.3)) <= 1e-6
    assert np.max(np.abs(beam_split.arm_intensity[1] - 0.7)) <= 1e-6
    both_complex = cp.compose([cp.Arm(base, 0.0, coeff=np.exp(0.3j)), cp.Arm(base, 0.0, coeff=0.5 * np.exp(0.8j))], det)
    assert np.max(np.abs(both_complex.mutual[(0, 1)] - 0.5 * np.exp(-0.5j))) <= 1e-6  # c_a · c_b*


def test_intensity_equals_the_direct_sum_of_the_fields_and_mutual_is_the_cross_term():
    det = square_detector(3.0, 128)
    x, y = mesh(128, det.dx)
    u = np.exp(-(x * x + y * y) / 4.0)
    a = cp.Arm(make_field(u, det.dx, frame=rot_frame(ry=1e-3)), 0.123, coeff=1j * math.sqrt(0.4))
    b = cp.Arm(make_field(0.7 * u, det.dx, frame=rot_frame(rx=-1e-3)), 0.456, coeff=math.sqrt(0.6))
    at_a, at_b = cp.evaluate_arm(a, det), cp.evaluate_arm(b, det)
    direct = np.abs(at_a.u() + at_b.u()) ** 2
    out = cp.compose([a, b], det)
    assert np.max(np.abs(out.intensity - direct)) <= 1e-6 * direct.max()
    product = at_a.u() * np.conj(at_b.u())
    assert np.max(np.abs(out.mutual[(0, 1)] - product)) <= 1e-6 * np.abs(product).max()


@pytest.mark.parametrize("ratio, opl_mm", [(1.0, 0.0), (0.25, 0.3 * WL_MM), (0.01, 17.2 * WL_MM)])
def test_fringeless_arms_mutual_v_and_four_step_agree(ratio, opl_mm):
    """§6.2: same direction, so no fringes. V from ``mutual`` against 4 frames with arm b's path moved by λ/4 each."""
    det = square_detector(2.0, 64)
    x, y = mesh(64, det.dx)
    u = np.exp(-(x * x + y * y) / 1.0)
    frames = []
    for k in range(4):
        arms = [
            cp.Arm(make_field(u, det.dx), opl_mm),
            cp.Arm(make_field(math.sqrt(ratio) * u, det.dx), k * WL_MM / 4.0),
        ]
        frames.append(cp.compose(arms, det).intensity)
    base = cp.compose(
        [cp.Arm(make_field(u, det.dx), opl_mm), cp.Arm(make_field(math.sqrt(ratio) * u, det.dx), 0.0)], det
    )
    step = mt.four_step(*frames)
    lit = u > 0.1
    expected_v = 2.0 * math.sqrt(ratio) / (1.0 + ratio)
    assert np.max(np.abs(step.v - expected_v)[lit]) <= 1e-5
    mutual = base.mutual[(0, 1)]
    assert np.max(np.abs(mt.v_map_from_mutual(mutual, *base.arm_intensity) - expected_v)[lit]) <= 1e-5
    assert mt.v_mutual(mutual, *base.arm_intensity) == pytest.approx(expected_v, abs=1e-5)
    difference = step.phase - np.angle(mutual)
    assert np.max(np.abs(np.angle(np.exp(1j * difference)))[lit]) <= 1e-4
    assert np.max(np.abs(np.angle(mutual * np.exp(1j * K * opl_mm)))[lit]) <= 1e-6


def test_mz_example_v_and_quarter_wave_phase_through_the_fringes():
    """§6.2's MZ: I_A = 0.1, I_B = 0.4, tilted arms: V = 0.8 by demodulation, ``mutual`` and 4 frames; λ/4 moves the
    phase π/2."""
    count = 512
    det = square_detector(6.0, count)
    x, y = mesh(count, det.dx)
    envelope = np.exp(-(x * x + y * y) / 4.0)
    alpha = 1e-3

    def run(opl_b: float) -> cp.Composition:
        arm_a = cp.Arm(make_field(envelope, det.dx, frame=rot_frame(ry=alpha)), 0.0, coeff=math.sqrt(0.1))
        arm_b = cp.Arm(make_field(envelope, det.dx, frame=rot_frame(ry=-alpha)), opl_b, coeff=1j * math.sqrt(0.4))
        return cp.compose([arm_a, arm_b], det)

    base, shifted = run(0.0), run(WL_MM / 4.0)
    background = sum(base.arm_intensity)
    est = mt.fringe_period(base.intensity, det.dx, det.dy, background)
    assert est.method == "fft_peak"
    demod = mt.demodulate(base.intensity, det.dx, det.dy, (est.fx_per_mm, est.fy_per_mm))
    assert demod.area_visibility() == pytest.approx(0.8, abs=0.008 * 0.1)  # plan limit ±1 %
    lit = envelope >= 0.1
    v_map = mt.v_map_from_mutual(base.mutual[(0, 1)], *base.arm_intensity)
    assert np.max(np.abs(v_map - 0.8)[lit]) <= 1e-5
    # Over a map with fringes the mutual term averages out: the map ratio is for arms of one direction only.
    assert mt.v_mutual(base.mutual[(0, 1)], *base.arm_intensity) <= 1e-6
    other = mt.fringe_period(shifted.intensity, det.dx, det.dy, background)
    step = np.angle(np.exp(1j * (other.phase_rad - est.phase_rad)))
    assert abs(step) == pytest.approx(math.pi / 2.0, abs=0.002)  # plan limit 0.02 rad
    # U_b's phase falls with its path, so arg(U_a U_b*) rises by π/2. The estimate reports the same fringe with f_x > 0,
    # cos(2π f_x x + φ), and arm a has the larger path at +x: there φ = −arg(U_a U_b*) at the origin, which falls.
    assert step < 0.0
    centre = det.ny // 2, det.nx // 2
    moved = np.angle(shifted.mutual[(0, 1)][centre] * np.conj(base.mutual[(0, 1)][centre]))
    assert moved == pytest.approx(math.pi / 2.0, abs=1e-5)


def test_three_arm_sum_has_three_pair_terms():
    det = square_detector(1.0, 16)
    arms = [cp.Arm(flat_field(2.0), opl) for opl in (0.0, 0.1, 0.2)]
    out = cp.compose(arms, det)
    assert set(out.mutual) == {(0, 1), (0, 2), (1, 2)}
    direct = np.abs(sum(cp.evaluate_arm(arm, det).u() for arm in arms)) ** 2
    assert np.max(np.abs(out.intensity - direct)) <= 1e-5


def test_compose_refuses_two_wavelengths_and_pupil_fields():
    det = square_detector(1.0, 8)
    arms = [cp.Arm(flat_field(2.0), 0.0), cp.Arm(flat_field(2.0, wl=0.5), 0.0)]
    with pytest.raises(ValueError, match="one wavelength"):
        cp.compose(arms, det)
    pupil = make_field(np.ones((8, 8)), 0.01, rep="pupil_dc", r=(100.0, 100.0))
    with pytest.raises(ValueError, match="pupil_dc"):
        cp.evaluate_arm(cp.Arm(pupil, 0.0), det)


# ---- spherical arms ------------------------------------------------------------


@pytest.mark.parametrize("radius", [20.0, 100.0, 1000.0, -100.0, -20.0])
def test_sphere_vs_plane_arm_gives_the_known_rings(radius):
    half = 1.0
    count = 512
    det = square_detector(half, count)
    x, y = mesh(count, det.dx)
    sphere = make_field(np.ones((64, 64)), 2.0 * 1.5 * half / 64, rep="sphere_exact", r=(radius, radius))
    out = cp.compose([cp.Arm(sphere, 0.0), cp.Arm(flat_field(1.5 * half), 0.0)], det)
    r2 = x * x + y * y
    excess = np.sign(radius) * (np.sqrt(r2 + radius * radius) - abs(radius))
    assert np.max(np.abs(out.opd_mm[(0, 1)] - excess)) <= 1e-11
    closed = 2.0 + 2.0 * np.cos(K * excess)
    assert np.max(np.abs(out.intensity - closed)) <= 1e-5


def test_f21_ring_spacing_at_the_detector_edge():
    """F21: R = 100 mm vs a plane arm, r = 6 mm: fringe 10.57 µm, 1.80 px on 2048²·12 mm."""
    r = 6.0
    slope = r / math.hypot(r, 100.0)
    spacing_um = WL / slope
    assert spacing_um == pytest.approx(10.57, abs=0.005)
    assert spacing_um / (12.0 / 2048 * 1e3) == pytest.approx(1.80, abs=0.005)


@pytest.mark.parametrize(
    "radius, tilt_deg, half",
    [(100.0, 10.0, 3.0), (100.0, 30.0, 3.0), (50.0, 30.0, 3.0), (1000.0, 45.0, 6.0), (-200.0, 30.0, 6.0)],
)
def test_sphere_exact_on_a_tilted_detector_is_the_spherical_wave(radius, tilt_deg, half):
    """The ray map with its amplitude gives the exact wave; the plan's text (no amplitude factor) is off by order
    ζ/R."""
    count = 512
    d = 2.0 * half / count
    x, y = mesh(count, d)
    field = make_field(
        abs(radius) / np.sqrt(x * x + y * y + radius * radius), d, rep="sphere_exact", r=(radius, radius)
    )
    tilt = math.radians(tilt_deg)
    det = square_detector(0.75 * half, 256, frame=rot_frame(ry=tilt))
    xi, eta, zeta, cos_theta = cp.frame_coordinates(IDENTITY_FRAME, det)
    assert cos_theta == pytest.approx(math.cos(tilt))
    rho = np.sqrt(xi * xi + eta * eta + (radius + zeta) ** 2)
    exact = abs(radius) / rho * np.exp(-1j * K * np.sign(radius) * (rho - abs(radius))) * math.sqrt(cos_theta)
    with_factor = cp.evaluate_arm(cp.Arm(field, 0.0), det)
    plan_text = cp.evaluate_arm(cp.Arm(field, 0.0), det, ray_amplitude=False)
    assert with_factor.warnings == ()
    assert mt.rel_l2(with_factor.u(), exact) <= 3e-7
    first_order = float(np.abs(zeta).max()) / abs(radius)
    assert mt.rel_l2(plan_text.u(), exact) >= 0.2 * first_order  # the defect is visible and has the expected size


@pytest.mark.parametrize(
    "rx, ry, zeta_mm",
    [(100.0, 100.0, 20.0), (100.0, 300.0, 20.0), (math.inf, 200.0, -30.0), (-500.0, -200.0, 40.0)],
)
def test_ray_map_conserves_power_per_axis_on_a_parallel_plane(rx, ry, zeta_mm):
    """Anamorphic references too: a beam carried to another plane keeps its power with the amplitude factor, not
    without."""
    half = 8.0
    d = 2.0 * half / 512
    x, y = mesh(512, d)
    field = make_field(np.exp(-(x * x + y * y) / 4.0), d, rep="sphere_exact", r=(rx, ry))
    det = cp.Detector(rot_frame(origin=(0.0, 0.0, zeta_mm)), 512, 512, 1.5 * d, 1.5 * d)
    power_in = float(np.sum(np.abs(field.u) ** 2)) * d * d
    at = cp.evaluate_arm(cp.Arm(field, 0.0), det, theta_res=0.0)
    assert float(at.intensity().sum()) * det.dx * det.dy == pytest.approx(power_in, rel=1e-3)
    plain = cp.evaluate_arm(cp.Arm(field, 0.0), det, theta_res=0.0, ray_amplitude=False)
    scale_x = 1.0 if math.isinf(rx) else (rx + zeta_mm) / rx
    scale_y = 1.0 if math.isinf(ry) else (ry + zeta_mm) / ry
    assert float(plain.intensity().sum()) * det.dx * det.dy == pytest.approx(power_in * scale_x * scale_y, rel=1e-3)


def gaussian_on_plane(xi, eta, zeta, q0: complex, wl_mm: float = WL_MM, n: float = 1.0):
    """The exact paraxial Gaussian beam, 1 at the origin of the plane where q = q0."""
    k_m = 2.0 * math.pi * n / wl_mm
    q = q0 + zeta
    return q0 / q * np.exp(-0.5j * k_m * (xi * xi + eta * eta) / q) * np.exp(-1j * k_m * zeta)


def quad_gaussian_field(w0: float, z0: float, half: float, count: int) -> tuple[Field, complex]:
    """The pipeline's ``_gauss_field`` outside the Rayleigh range: amplitude only, the phase in ``ref_Q``."""
    q0 = complex(z0, math.pi * w0 * w0 / WL_MM)
    d = 2.0 * half / count
    x, y = mesh(count, d)
    u = np.exp(0.5 * K * ((x * x + y * y) * (1.0 / q0)).imag)
    return make_field(u, d, rep="sphere_quad", q=np.diag([q0, q0])), q0


@pytest.mark.parametrize(
    "w0, z0, tilt_deg, ray_limit, plan_at_least",
    [
        (0.05, 100.0, 10.0, 6e-5, 5e-4),
        (0.05, 100.0, 30.0, 2e-4, 1.5e-3),
        (0.05, -100.0, 30.0, 2e-4, 1.5e-3),
        (0.2, 500.0, 30.0, 2e-4, 4e-4),
    ],
)
def test_sphere_quad_on_a_tilted_detector_needs_the_ray_map(w0, z0, tilt_deg, ray_limit, plan_at_least):
    """Against the exact Gaussian. Plan line 218 has ``ξ′ = ξ`` for ``sphere_quad``; following the reference's rays is 5
    to 14 times closer, so ``quad_ray_map=True`` is the default and this is a reported difference from the plan."""
    field, q0 = quad_gaussian_field(w0, z0, 6.0, 1024)
    det = square_detector(3.0, 512, frame=rot_frame(ry=math.radians(tilt_deg)))
    xi, eta, zeta, cos_theta = cp.frame_coordinates(IDENTITY_FRAME, det)
    exact = gaussian_on_plane(xi, eta, zeta, q0) * math.sqrt(cos_theta)
    assert mt.rel_l2(cp.evaluate_arm(cp.Arm(field, 0.0), det).u(), exact) <= ray_limit
    assert mt.rel_l2(cp.evaluate_arm(cp.Arm(field, 0.0), det, quad_ray_map=False).u(), exact) >= plan_at_least


@pytest.mark.parametrize("twist_deg, tilt_deg", [(0.0, 30.0), (30.0, 30.0), (60.0, 45.0)])
def test_sphere_quad_astigmatic_and_twisted_gaussian_on_a_tilted_detector(twist_deg, tilt_deg):
    """General 2×2 ``ref_Q`` (AC-14 style astigmatism, axes rotated): the exact 2-D Gaussian
    ``det(I + z·Q⁻¹)^(−½) exp(−(i k/2) rᵀ(Q + z)⁻¹ r − i k z)`` against the sum."""
    t = math.radians(twist_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    zr_x, zr_y = math.pi * 0.05**2 / WL_MM, math.pi * 0.08**2 / WL_MM
    q = rot @ np.diag([complex(100.0, zr_x), complex(160.0, zr_y)]) @ rot.T
    half, count = 6.0, 1024
    d = 2.0 * half / count
    x, y = mesh(count, d)
    inverse = np.linalg.inv(q)
    quad = inverse[0, 0] * x * x + (inverse[0, 1] + inverse[1, 0]) * x * y + inverse[1, 1] * y * y
    field = make_field(np.exp(0.5 * K * quad.imag), d, rep="sphere_quad", q=q)
    det = square_detector(3.0, 512, frame=rot_frame(ry=math.radians(tilt_deg)))
    xi, eta, zeta, cos_theta = cp.frame_coordinates(IDENTITY_FRAME, det)
    a, b, c, e = q[0, 0] + zeta, q[0, 1], q[1, 0], q[1, 1] + zeta
    det_shift = a * e - b * c
    prefactor = np.sqrt(np.linalg.det(q) / det_shift)
    quad_shift = (e * xi * xi - (b + c) * xi * eta + a * eta * eta) / det_shift
    exact = prefactor * np.exp(-0.5j * K * quad_shift) * np.exp(-1j * K * zeta) * math.sqrt(cos_theta)
    at = cp.evaluate_arm(cp.Arm(field, 0.0), det)
    assert at.n_segments == 0
    assert mt.rel_l2(at.u(), exact) <= 2.5e-4
    assert mt.rel_l2(cp.evaluate_arm(cp.Arm(field, 0.0), det, quad_ray_map=False).u(), exact) >= 5e-4


def test_sphere_quad_twisted_reference_over_the_asm_route_warns():
    q0 = complex(100.0, 5.0)
    t = math.radians(30.0)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    q = rot @ np.diag([q0, q0 + 60.0]) @ rot.T
    field = make_field(np.ones((64, 64)), 0.1, rep="sphere_quad", q=q)
    det = square_detector(1.0, 16, frame=rot_frame(ry=0.5))
    at = cp.evaluate_arm(cp.Arm(field, 0.0), det, theta_res=1e-3, eps_rad=1e-9)
    assert "zeta_asm_astigmatic" in at.warnings
    # The planes are capped: this criterion asks for about 2 million of them, each an FFT pair.
    assert at.n_segments == cp.ZETA_SEGMENT_CAP
    assert "fringe_tilt_steep" in at.warnings


@pytest.mark.parametrize("n", [1.0, 1.5])
def test_sphere_quad_in_glass_uses_the_reduced_q(n):
    """Q = q/n in glass (D10): ``G`` holds one 1/n, and the exact beam in that medium has k_m = n·k0."""
    w0, z0 = 0.05, 100.0
    q0 = complex(z0, math.pi * w0 * w0 * n / WL_MM)
    half, count = 6.0, 1024
    d = 2.0 * half / count
    x, y = mesh(count, d)
    reduced = q0 / n
    u = np.exp(0.5 * K * ((x * x + y * y) * (1.0 / reduced)).imag)
    field = make_field(u, d, n=n, rep="sphere_quad", q=np.diag([reduced, reduced]))
    det = square_detector(3.0, 512, frame=rot_frame(ry=math.radians(30.0)))
    xi, eta, zeta, cos_theta = cp.frame_coordinates(IDENTITY_FRAME, det)
    exact = gaussian_on_plane(xi, eta, zeta, q0, n=n) * math.sqrt(cos_theta)
    assert mt.rel_l2(cp.evaluate_arm(cp.Arm(field, 0.0), det).u(), exact) <= 2e-4


def test_sphere_quad_quadratic_phase_matches_the_contract_reference_at_zeta_zero():
    """At ζ = 0 G is D10's reference: ``φ_ref = −(k0/2)·rᵀ Re(ref_Q⁻¹) r``."""
    q0 = complex(300.0, 20.0)
    q = np.array([[q0, 0.0], [0.0, q0 + 50.0]])
    field = make_field(np.ones((64, 64)), 0.1, rep="sphere_quad", q=q)
    det = square_detector(2.0, 64)
    at = cp.evaluate_arm(cp.Arm(field, 0.0), det)
    x, y = mesh(64, det.dx)
    expected = -0.5 * K * (x * x * (1.0 / q[0, 0]).real + y * y * (1.0 / q[1, 1]).real)
    assert np.max(np.abs(-K * at.path_mm() - expected)) <= 1e-9


def test_sphere_f_matches_the_contract_function():
    """Array radii here, scalar radii in ``sphere_exact_phase``; also anamorphic and infinite radii."""
    x, y = mesh(32, 0.3)
    for rx, ry in [(100.0, 100.0), (50.0, -80.0), (math.inf, 40.0), (-30.0, math.inf), (7.0, 7.0)]:
        field = make_field(np.ones((32, 32)), 0.3, rep="sphere_exact", r=(rx, ry))
        path = cp.reference_path(field, x, y, np.zeros_like(x))
        contract = -sphere_exact_phase(x, y, (rx, ry), K, 1.0) / K
        assert np.max(np.abs(path.g_mm - contract)) <= 1e-12


def test_zero_radius_row_takes_the_plane_path_with_a_warning():
    """A tilted detector crossing the reference centre: R + ζ = 0 on one pixel row (plan line 228)."""
    radius = 50.0
    field = make_field(np.ones((64, 64)), 1.0, rep="sphere_exact", r=(radius, radius))
    # ζ = (j − ny//2)·dy on a detector tilted 90° about x: row j = ny//2 − 50 is exactly at ζ = −50.
    det = cp.Detector(rot_frame(rx=math.pi / 2.0), 8, 128, 0.5, 1.0)
    xi, eta, zeta, cos_theta = cp.frame_coordinates(IDENTITY_FRAME, det)
    row = det.ny // 2 - 50
    assert np.array_equal(zeta[row], np.full(det.nx, -radius))
    with pytest.raises(ValueError):
        sphere_exact_phase(xi[row], eta[row], (radius + float(zeta[row, 0]), radius), K, 1.0)
    at = cp.evaluate_arm(cp.Arm(field, 0.0), det, theta_res=0.0)
    assert at.warnings == ("near_caustic",)
    assert np.array_equal(at.g_mm[row], zeta[row])
    assert np.all(np.isfinite(at.g_mm))
    assert np.all(np.isfinite(at.amp))
    assert cos_theta == pytest.approx(0.0, abs=1e-12)


def test_past_the_reference_centre_warns_and_keeps_the_signed_geometry():
    radius = 10.0
    field = make_field(np.ones((64, 64)), 1.0, rep="sphere_exact", r=(radius, radius))
    det = cp.Detector(rot_frame(origin=(0.0, 0.0, -15.0)), 16, 16, 0.25, 0.25)
    path = cp.reference_path(field, *cp.frame_coordinates(IDENTITY_FRAME, det)[:3])
    assert path.warnings == ("near_caustic",)
    x, y = mesh(16, 0.25)
    assert np.max(np.abs(path.g_mm - (-np.sqrt(x * x + y * y + 25.0) - radius))) <= 1e-12


def test_quad_reference_is_regular_through_the_waist_and_warns_past_its_real_focus():
    """``ref_Q`` with Im Q > 0 has no focus of its own, so a plane through the waist is quiet. The real curvature it
    carries does cross a centre at ζ = (z0² + zR²)/|z0|: only there does the ray map warn, and everything stays
    finite."""
    field, q0 = quad_gaussian_field(0.05, -5.0, 1.0, 256)
    through_waist = cp.Detector(rot_frame(origin=(0.0, 0.0, 5.0)), 64, 64, 0.02, 0.02)
    at = cp.evaluate_arm(cp.Arm(field, 0.0), through_waist, theta_res=0.0)
    assert np.all(np.isfinite(at.g_mm))
    assert at.warnings == ()
    centre = abs(q0) ** 2 / 5.0
    past = cp.Detector(rot_frame(origin=(0.0, 0.0, centre + 1.0)), 64, 64, 0.02, 0.02)
    beyond = cp.evaluate_arm(cp.Arm(field, 0.0), past, theta_res=0.0)
    assert beyond.warnings == ("near_caustic",)
    assert np.all(np.isfinite(beyond.g_mm))
    assert np.all(np.isfinite(beyond.amp))


# ---- the residual over ζ -------------------------------------------------------


def _plane_gaussian(w0: float, half: float, count: int) -> Field:
    d = 2.0 * half / count
    x, y = mesh(count, d)
    return make_field(np.exp(-(x * x + y * y) / (w0 * w0)), d)


@pytest.mark.parametrize(
    "w0, tilt_deg",
    [(0.1, 30.0), (0.03, 30.0), (0.03, 60.0), (0.015, 60.0), (0.015, 75.0)],
)
def test_plane_gaussian_on_a_tilted_detector_asm_route(w0, tilt_deg):
    """Against the exact Gaussian. Without the ASM route the error grows with ε_ζ; with it, it stays small."""
    field = _plane_gaussian(w0, 16.0 * w0, 512)
    tilt = math.radians(tilt_deg)
    half = 3.0 * w0 / math.cos(tilt)
    det = square_detector(half, 256, frame=rot_frame(ry=tilt))
    xi, eta, zeta, cos_theta = cp.frame_coordinates(IDENTITY_FRAME, det)
    exact = gaussian_on_plane(xi, eta, zeta, complex(0.0, math.pi * w0 * w0 / WL_MM)) * math.sqrt(cos_theta)
    eps = cp.eps_zeta(field, float(np.abs(zeta).max()))
    routed = cp.evaluate_arm(cp.Arm(field, 0.0), det)
    frozen = cp.evaluate_arm(cp.Arm(field, 0.0), det, eps_rad=1e9)
    err_routed, err_frozen = mt.rel_l2(routed.u(), exact), mt.rel_l2(frozen.u(), exact)
    if eps > cp.EPS_ZETA_RAD:
        assert routed.n_segments >= 1
        assert err_routed <= 0.2 * err_frozen
        assert err_routed <= 1e-3
    else:
        assert routed.n_segments == 0
        assert err_frozen <= 2e-3


def test_picking_the_nearest_plane_is_no_better_than_no_asm_so_the_route_blends():
    """Why ``evaluate_arm`` blends: with planes at ±ζ_max/2 the bright centre, exact without ASM, sits furthest from
    both."""
    w0 = 0.03
    field = _plane_gaussian(w0, 16.0 * w0, 512)
    tilt = math.radians(30.0)
    det = square_detector(3.0 * w0 / math.cos(tilt), 256, frame=rot_frame(ry=tilt))
    xi, eta, zeta, cos_theta = cp.frame_coordinates(IDENTITY_FRAME, det)
    exact = gaussian_on_plane(xi, eta, zeta, complex(0.0, math.pi * w0 * w0 / WL_MM)) * math.sqrt(cos_theta)
    interp = cp.InterpMap(field.u.shape, field.dx, field.dy, xi, eta, 3)
    low, high = float(zeta.min()), float(zeta.max())
    planes = [0.75 * low + 0.25 * high, 0.25 * low + 0.75 * high]
    parts = [interp.apply(cp._residual_asm(field.u, field.dx, field.dy, WL_MM, z, z)) for z in planes]
    nearest = np.where(np.abs(zeta - planes[0]) <= np.abs(zeta - planes[1]), parts[0], parts[1])
    u_nearest = math.sqrt(cos_theta) * nearest * np.exp(-1j * K * zeta)
    frozen = cp.evaluate_arm(cp.Arm(field, 0.0), det, eps_rad=1e9).u()
    routed = cp.evaluate_arm(cp.Arm(field, 0.0), det).u()
    assert mt.rel_l2(u_nearest, exact) >= mt.rel_l2(frozen, exact)
    assert mt.rel_l2(routed, exact) <= 0.25 * mt.rel_l2(frozen, exact)


def test_asm_route_survives_a_plane_through_the_reference_centre():
    """A ζ plane exactly on R + ζ = 0 has no Talanov distance; the plane-path fallback must not divide by zero."""
    radius = 5.0
    d = 0.02
    x, y = mesh(128, d)
    field = make_field(np.exp(-(x * x + y * y)), d, rep="sphere_exact", r=(radius, radius))
    det = cp.Detector(rot_frame(origin=(0.0, 0.0, -radius)), 16, 16, 0.1, 0.1)
    at = cp.evaluate_arm(cp.Arm(field, 0.0), det, theta_res=1e-2, eps_rad=1e-6)
    assert at.n_segments == 1
    assert "near_caustic" in at.warnings
    assert np.all(np.isfinite(at.amp))


def test_eps_zeta_is_the_formula():
    field = _plane_gaussian(0.1, 1.6, 512)
    theta = cp.residual_theta(field)
    # Gaussian amplitude: power falls to 1e-4 at f = √(ln 1e4 / (2π²w²))
    f_edge = math.sqrt(math.log(1e4) / (2.0 * math.pi**2 * 0.1**2))
    assert theta == pytest.approx(WL_MM * f_edge, rel=0.02)
    assert cp.eps_zeta(field, 2.0, theta) == pytest.approx(K * 2.0 * theta * theta / 2.0)
    x, y = mesh(512, 0.01)
    tilted_phase = make_field(np.exp(-(x * x + y * y)) * np.exp(2j * np.pi * 3.0 * x), 0.01)
    edge = math.sqrt(math.log(1e4) / (2.0 * math.pi**2))
    assert cp.residual_theta(tilted_phase) == pytest.approx((3.0 + edge) * WL_MM, rel=0.06)  # 0.2 /mm FFT bins


def test_steep_tilt_warns_after_eight_segments():
    field = _plane_gaussian(0.01, 0.16, 512)
    det = square_detector(0.2, 64, frame=rot_frame(ry=math.radians(70.0)))
    at = cp.evaluate_arm(cp.Arm(field, 0.0), det)
    assert at.n_segments > cp.MAX_ZETA_SEGMENTS
    assert "fringe_tilt_steep" in at.warnings


@pytest.mark.parametrize("w0, z0, tilt_deg", [(0.01, 3.0, 30.0), (0.01, 3.0, 60.0), (0.01, -4.0, 60.0)])
def test_sphere_quad_asm_route_against_the_exact_gaussian(w0, z0, tilt_deg):
    """ε_ζ > 0.05 with a real reference curvature: the Talanov distance and the real reference hold the error down."""
    field, q0 = quad_gaussian_field(w0, z0, 2.0, 1024)
    det = square_detector(0.8, 256, frame=rot_frame(ry=math.radians(tilt_deg)))
    xi, eta, zeta, cos_theta = cp.frame_coordinates(IDENTITY_FRAME, det)
    exact = gaussian_on_plane(xi, eta, zeta, q0) * math.sqrt(cos_theta)
    routed = cp.evaluate_arm(cp.Arm(field, 0.0), det)
    frozen = cp.evaluate_arm(cp.Arm(field, 0.0), det, eps_rad=1e9)
    assert routed.n_segments >= 1
    err_routed, err_frozen = mt.rel_l2(routed.u(), exact), mt.rel_l2(frozen.u(), exact)
    assert err_routed <= 0.25 * err_frozen
    assert err_routed <= 5e-3


# ---- real pipeline fields -------------------------------------------------------


def _reference_phase(field: Field) -> np.ndarray:
    """``φ_ref`` as the contract states it per representation, on the field's own grid."""
    ny, nx = field.u.shape
    x, y = np.meshgrid((np.arange(nx) - nx // 2) * field.dx, (np.arange(ny) - ny // 2) * field.dy)
    if field.representation == "plane":
        return np.zeros((ny, nx))
    if field.representation == "sphere_quad":
        c = np.linalg.inv(np.asarray(field.ref_Q)).real
        return -0.5 * field.k0_per_mm * (c[0, 0] * x * x + (c[0, 1] + c[1, 0]) * x * y + c[1, 1] * y * y)
    return sphere_exact_phase(x, y, field.ref_R, field.k0_per_mm, field.n)


def _carried_error(cache, s_from: float, s_to: float) -> tuple[float, float, Field, cp.ArmAtDetector]:
    """A field carried from ``s_from`` to the pipeline's grid at ``s_to``: complex rel L2 up to a piston, and the power
    ratio."""
    start, end = cache.at(s_from), cache.at(s_to)
    det = cp.Detector(end.frame, end.u.shape[1], end.u.shape[0], end.dx, end.dy)
    at = cp.evaluate_arm(cp.Arm(start, 0.0), det)
    theirs = end.u.astype(np.complex128) * np.exp(1j * _reference_phase(end))
    mine = at.u()
    aligned = mine * np.exp(-1j * np.angle(np.vdot(theirs, mine)))
    power = float(at.intensity().sum()) * det.dx * det.dy / (float(np.sum(np.abs(start.u) ** 2)) * start.dx * start.dy)
    return mt.rel_l2(aligned, theirs), power, start, at


@pytest.fixture(scope="module")
def la1131_cache():
    glass = default_glass_provider()
    system = load_zmx(common.zmx_path("LA1131.zmx"), glass=glass).system
    source = LaserSource(0.6328, (1.0, 1.0), -10.0, (1.0, 1.0))
    return WavePipeline(system, glass, source, GridSpec(n=256, preview_n=256)).build_cache()


@pytest.mark.parametrize(
    "s_from, s_to, rep, limit",
    [
        (-5.0, -3.0, "plane", 3e-4),  # in the object space
        (2.0, 3.0, "sphere_exact", 1e-4),  # in the glass, n = 1.515
        (10.0, 11.0, "sphere_exact", 2e-4),  # behind the lens, converging
        (30.0, 35.0, "sphere_exact", 4e-3),
        (43.0, 44.0, "sphere_exact", 5e-3),
        (47.0, 47.5, "sphere_exact", 7e-3),  # just below ε_ζ = 0.05, close to the focus
        (60.0, 61.0, "sphere_exact", 4e-3),  # past the focus, diverging
        (60.0, 65.0, "sphere_exact", 1e-5),  # above 0.05: the ASM route, the pipeline's own algorithm
        (120.0, 125.0, "sphere_exact", 3e-4),
    ],
)
def test_real_field_carried_to_a_nearby_plane_matches_the_pipeline(la1131_cache, s_from, s_to, rep, limit):
    """LA1131, w0 = 1 mm. ``G``, the ray map and its amplitude against the pipeline's own field; the contract's
    ``φ_ref`` too."""
    error, power, start, at = _carried_error(la1131_cache, s_from, s_to)
    assert start.representation == rep
    assert error <= limit
    assert power == pytest.approx(1.0, abs=1e-3)
    assert at.warnings == ()


def test_real_sphere_quad_field_carried_in_the_object_space():
    """A beam past its Rayleigh range before the first surface: the pipeline's ``sphere_quad``, both ends analytic."""
    glass = default_glass_provider()
    system = load_zmx(common.zmx_path("LA1131.zmx"), glass=glass).system
    source = LaserSource(0.6328, (0.1, 0.1), -300.0, (1.0, 1.0))
    cache = WavePipeline(system, glass, source, GridSpec(n=256, preview_n=256)).build_cache()
    for s_from, s_to, limit in ((-200.0, -199.0, 1e-4), (-200.0, -190.0, 1e-3), (-100.0, -80.0, 1e-3)):
        error, power, start, _ = _carried_error(cache, s_from, s_to)
        assert start.representation == "sphere_quad"
        assert error <= limit
        assert power == pytest.approx(1.0, abs=1e-3)


# ---- sign test (preamble: a converging f = 100 mm lens focuses at +100 mm) ------


def _lens_field(f_mm: float, w: float, half: float, count: int) -> Field:
    d = 2.0 * half / count
    x, y = mesh(count, d)
    return make_field(np.exp(-(x * x + y * y) / (w * w)) * np.exp(0.5j * K * (x * x + y * y) / f_mm), d)


@pytest.mark.parametrize(
    "f_mm, w, half, count", [(100.0, 0.5, 2.0, 512), (50.0, 0.3, 1.2, 512), (200.0, 1.0, 3.0, 512)]
)
def test_a_converging_paraxial_lens_focuses_at_plus_f(f_mm, w, half, count):
    """Transmission ``exp(+i k0 r²/2f)`` through ``evaluate_arm``'s ASM route: the on-axis peak sits at +f; ``−f`` has
    none."""
    lens = _lens_field(f_mm, w, half, count)
    diverging = _lens_field(-f_mm, w, half, count)
    zs = f_mm * np.array([0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5])
    peak, other = [], []
    for z in zs:
        det = cp.Detector(rot_frame(origin=(0.0, 0.0, float(z))), 1, 1, 0.01, 0.01)
        peak.append(float(cp.evaluate_arm(cp.Arm(lens, 0.0), det).intensity()[0, 0]))
        other.append(float(cp.evaluate_arm(cp.Arm(diverging, 0.0), det).intensity()[0, 0]))
    assert zs[int(np.argmax(peak))] == pytest.approx(f_mm, rel=0.051)
    assert peak[4] >= 10.0 * peak[0]
    assert max(other) <= 1.01 and other[0] >= other[-1]  # the sign-flipped lens only spreads


@pytest.mark.parametrize(
    "radius, rep_field", [(-100.0, "sphere_exact"), (-100.0, "sphere_quad"), (100.0, "sphere_exact")]
)
def test_lens_phase_on_a_plane_grid_equals_the_converging_reference(radius, rep_field):
    """``exp(+i k0 r²/2f)`` in ``û`` and R = −f in the reference are one wave, in the sign the contract states."""
    f_mm = -radius
    r_max = 1.0
    count = 512
    d = 2.0 * r_max / count
    x, y = mesh(count, d)
    lens = make_field(np.exp(0.5j * K * (x * x + y * y) / f_mm), d)
    if rep_field == "sphere_exact":
        ref = make_field(np.ones((count, count)), d, rep="sphere_exact", r=(radius, radius))
    else:
        q = complex(radius, 1e-9 * abs(radius))
        ref = make_field(np.ones((count, count)), d, rep="sphere_quad", q=np.diag([q, q]))
    det = square_detector(r_max * 0.9, 128)
    as_lens = cp.evaluate_arm(cp.Arm(lens, 0.0), det).u()
    as_ref = cp.evaluate_arm(cp.Arm(ref, 0.0), det).u()
    quartic = K * (r_max * 0.9 * math.sqrt(2.0)) ** 4 / (8.0 * abs(radius) ** 3)
    assert float(np.max(np.abs(np.angle(as_lens * np.conj(as_ref))))) <= 2.0 * quartic + 1e-3


# ---- obliquity -----------------------------------------------------------------


@pytest.mark.parametrize("tilt_deg", [1.0, 30.0, 60.0])
def test_sqrt_cos_conserves_power_on_a_tilted_detector(tilt_deg):
    w = 0.5
    field = _plane_gaussian(w, 8.0 * w, 512)
    tilt = math.radians(tilt_deg)
    det = square_detector(4.0 * w / math.cos(tilt), 256, frame=rot_frame(ry=tilt))
    power_in = float(np.sum(np.abs(field.u) ** 2)) * field.dx * field.dy
    power = float(cp.evaluate_arm(cp.Arm(field, 0.0), det).intensity().sum()) * det.dx * det.dy
    assert power == pytest.approx(power_in, rel=1e-3)
    planted = float(cp.evaluate_arm(cp.Arm(field, 0.0), det, use_cos=False).intensity().sum()) * det.dx * det.dy
    assert planted == pytest.approx(power_in / math.cos(tilt), rel=1e-3)


def test_frame_transform_is_rigid_with_a_mirrored_basis():
    """A frame from a fold (x′ = reflect(x), y′ = z′ × x′): the points come back through the transpose."""
    z_dir = np.array([0.0, 1.0, 0.0])
    x_dir = np.array([1.0, 0.0, 0.0])
    y_dir = np.cross(z_dir, x_dir)
    origin = np.array([1.0, 2.0, 3.0])
    frame = Frame(
        (
            (x_dir[0], y_dir[0], z_dir[0], origin[0]),
            (x_dir[1], y_dir[1], z_dir[1], origin[1]),
            (x_dir[2], y_dir[2], z_dir[2], origin[2]),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    det = cp.Detector(rot_frame(origin=(0.0, 5.0, 0.0), rx=0.2), 4, 6, 0.5, 0.25)
    xi, eta, zeta, _ = cp.frame_coordinates(frame, det)
    x, y = det.axes_xy()
    d = np.asarray(det.frame.matrix)
    for j in range(det.ny):
        for i in range(det.nx):
            point = d[:3, 3] + x[i] * d[:3, 0] + y[j] * d[:3, 1]
            rel = point - origin
            assert xi[j, i] == pytest.approx(rel @ x_dir, abs=1e-12)
            assert eta[j, i] == pytest.approx(rel @ y_dir, abs=1e-12)
            assert zeta[j, i] == pytest.approx(rel @ z_dir, abs=1e-12)


# ---- L2: interpolation ---------------------------------------------------------


def _interp_case(px_per_cycle: float, curved: bool = False):
    n, d, w = 256, 0.02, 1.0
    x, y = mesh(n, d)
    xq, yq = mesh(200, 0.0171)
    xq, yq = xq + 0.37 * d, yq + 0.11 * d
    if curved:
        length = w * px_per_cycle * d

        def phase(a, b):
            return np.pi * (a * a + b * b) / length

    else:
        fx = 1.0 / (px_per_cycle * d)

        def phase(a, b):
            return 2.0 * np.pi * fx * a

    u = np.exp(-(x * x + y * y) / (w * w)) * np.exp(1j * phase(x, y))
    truth = np.exp(-(xq * xq + yq * yq) / (w * w)) * np.exp(1j * phase(xq, yq))
    field = make_field(u, d)
    return field, xq, yq, truth, np.abs(truth) > 0.3


@pytest.mark.parametrize(
    "px_per_cycle, cubic_limit, bilinear_at_least",
    [(64.0, 1e-6, 5e-4), (16.0, 1e-4, 1e-2), (8.0, 1.5e-3, 4e-2), (4.0, 2.5e-2, 0.15)],
)
def test_interp_map_error_without_tilt_removal(px_per_cycle, cubic_limit, bilinear_at_least):
    """The kernels alone, small to the plan's input-tilt limit of 4 px per cycle."""
    field, xq, yq, truth, lit = _interp_case(px_per_cycle)
    cubic = cp.InterpMap(field.u.shape, field.dx, field.dy, xq, yq, 3).apply(field.u)
    bilinear = cp.InterpMap(field.u.shape, field.dx, field.dy, xq, yq, 1).apply(field.u)
    assert mt.rel_l2(cubic[lit], truth[lit]) <= cubic_limit
    assert mt.rel_l2(bilinear[lit], truth[lit]) >= bilinear_at_least


def _path_of(xq: np.ndarray, yq: np.ndarray) -> cp.RefPath:
    return cp.RefPath(np.zeros_like(xq), xq, yq, 1.0)


@pytest.mark.parametrize("px_per_cycle", [64.0, 16.0, 8.0, 4.0, 3.0])
def test_tilt_removal_makes_a_linear_phase_exact(px_per_cycle):
    field, xq, yq, truth, lit = _interp_case(px_per_cycle)
    interp = cp.InterpMap(field.u.shape, field.dx, field.dy, xq, yq, 3)
    tilt = cp.residual_tilt(field)
    assert tilt[0] == pytest.approx(1.0 / (px_per_cycle * field.dx), rel=1e-6)
    assert abs(tilt[1]) <= 1e-6 / field.dx
    out = cp._interpolate(interp, field.u, field, _path_of(xq, yq), tilt)
    assert mt.rel_l2(out[lit], truth[lit]) <= 1e-6
    bare = cp._interpolate(interp, field.u, field, _path_of(xq, yq), (0.0, 0.0))
    if px_per_cycle <= 4.0:
        assert mt.rel_l2(bare[lit], truth[lit]) >= 0.01  # the plan's limit needs the removal


@pytest.mark.parametrize("px_per_cycle, limit", [(64.0, 1e-6), (16.0, 1e-4), (8.0, 1.5e-3), (4.0, 4e-2)])
def test_curved_residual_error_is_recorded(px_per_cycle, limit):
    """Tilt removal does not help a curved residual: this is the kernel's real limit (px per cycle at r = w)."""
    field, xq, yq, truth, _ = _interp_case(px_per_cycle, curved=True)
    interp = cp.InterpMap(field.u.shape, field.dx, field.dy, xq, yq, 3)
    out = cp._interpolate(interp, field.u, field, _path_of(xq, yq), cp.residual_tilt(field))
    wide = np.abs(truth) > 1e-2
    assert mt.rel_l2(out[wide], truth[wide]) <= limit


def test_interp_map_is_exact_on_the_grid_and_zero_outside():
    n, d = 64, 0.1
    rng = np.random.default_rng(3)
    u = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))).astype(FIELD_DTYPE)
    x, y = mesh(n, d)
    for order in (1, 3):
        on_grid = cp.InterpMap((n, n), d, d, x, y, order).apply(u)
        assert np.max(np.abs(on_grid - u)) <= 2e-5 if order == 3 else np.array_equal(on_grid, u)
    far = cp.InterpMap((n, n), d, d, x + 100.0, y, 3)
    assert not far.inside.any()
    assert np.array_equal(far.apply(u), np.zeros((n, n), FIELD_DTYPE))
    # one sample past the last column is outside, the last column is inside
    edge_x = np.array([[axes(n, d)[-1], axes(n, d)[-1] + 1e-6]])
    edge = cp.InterpMap((n, n), d, d, edge_x, np.zeros_like(edge_x), 3)
    assert edge.inside.tolist() == [[True, False]]


def test_interp_map_refuses_a_field_of_another_shape():
    interp = cp.InterpMap((8, 8), 0.1, 0.1, np.zeros((2, 2)), np.zeros((2, 2)), 3)
    with pytest.raises(ValueError, match="shape"):
        interp.apply(np.zeros((9, 9), FIELD_DTYPE))
    with pytest.raises(ValueError, match="order"):
        cp.InterpMap((8, 8), 0.1, 0.1, np.zeros((2, 2)), np.zeros((2, 2)), 2)


def test_interp_cache_reuses_the_same_frame_and_misses_a_moved_one():
    w = 0.5
    field = _plane_gaussian(w, 4.0, 128)
    det = square_detector(2.0, 64)
    cache = cp.InterpCache()
    first = cp.evaluate_arm(cp.Arm(field, 0.0), det, cache=cache)
    again = cp.evaluate_arm(cp.Arm(field, 0.0), det, cache=cache)
    assert (cache.hits, cache.misses) == (1, 1)
    assert np.array_equal(first.amp, again.amp)
    other_data = make_field(0.5 * field.u, field.dx)
    cp.evaluate_arm(cp.Arm(other_data, 0.0), det, cache=cache)
    assert (cache.hits, cache.misses) == (2, 1)  # another replay on the same grid
    moved = make_field(field.u, field.dx, frame=rot_frame(origin=(0.1, 0.0, 0.0)))
    shifted = cp.evaluate_arm(cp.Arm(moved, 0.0), det, cache=cache)
    assert (cache.hits, cache.misses) == (2, 2)  # a frame that moves (prism, plan line 283) rebuilds
    assert not np.array_equal(shifted.amp, first.amp)
    direct = cp.evaluate_arm(cp.Arm(moved, 0.0), det)
    assert np.array_equal(shifted.amp, direct.amp)
    sphere_a = make_field(field.u, field.dx, rep="sphere_exact", r=(100.0, 100.0))
    sphere_b = make_field(field.u, field.dx, rep="sphere_exact", r=(90.0, 90.0))
    tilted = square_detector(2.0, 64, frame=rot_frame(ry=0.3))
    cp.evaluate_arm(cp.Arm(sphere_a, 0.0), tilted, cache=cache)
    cp.evaluate_arm(cp.Arm(sphere_b, 0.0), tilted, cache=cache)
    assert cache.misses == 4  # the reference radius sets the ray map (glass arms, F26)


def test_interp_cache_keeps_its_byte_budget():
    field = _plane_gaussian(0.5, 4.0, 64)
    one = cp.InterpMap(field.u.shape, field.dx, field.dy, *mesh(32, 0.1), 3).nbytes
    cache = cp.InterpCache(max_bytes=int(2.5 * one))
    for k in range(6):
        cp.evaluate_arm(cp.Arm(field, 0.0), square_detector(1.0 + k * 0.1, 32), cache=cache)
    assert len(cache._maps) == 2
    assert cache.misses == 6


# ---- L3: carrier-free LUT ------------------------------------------------------

_BK7_B = (1.03961212, 0.231792344, 1.01046945)
_BK7_C = (0.00600069867, 0.0200179144, 103.560653)


def n_bk7(lam_um):
    l2 = np.asarray(lam_um, dtype=np.float64) ** 2
    return np.sqrt(1.0 + sum(b * l2 / (l2 - c) for b, c in zip(_BK7_B, _BK7_C, strict=True)))


def glass_group_um(sigma, length_um):
    h = 1e-5

    def f(s):
        return s * (n_bk7(1.0 / s) - 1.0) * length_um

    return (f(sigma + h) - f(sigma - h)) / (2.0 * h)


@pytest.mark.parametrize(
    "length_mm, linear, cubic",
    [(0.0, 0.00275, 3.81e-6), (0.1, 0.00275, 3.81e-6), (2.0, 0.00145, 2.1e-6), (10.0, 0.00083, 1.2e-6)],
)
def test_f27_lut_error(length_mm, linear, cubic):
    """F27: Δ_FWHM/16 grid, 530/30 nm, over the whole window, against the same rule sum."""
    band = sp.Band(0.53, 0.03)
    length = length_mm * 1e3
    samples = np.linspace(band.sigma_lo, band.sigma_hi, 801)
    group = glass_group_um(samples, length)
    frame = sp.frame_d_max(band, group, 0.0, 0.0)
    window = frame.window_um
    nodes = sp.spectrum_nodes(band, d_max_um=2.0 * frame.d_spread_um + sp.WINDOW_FWHM * band.delta_fwhm_um)
    opl = (n_bk7(1.0 / nodes.sigma) - 1.0) * length
    lo, hi = -window - frame.d_g_um, window - frame.d_g_um
    query = np.linspace(lo, hi, 8001)
    truth = sp.gamma_rule(nodes, query, opl_um=opl)
    step = band.delta_fwhm_um / 16.0
    lut1 = cp.CarrierFreeLUT(nodes.sigma, nodes.weight, band.sigma0, step, lo, hi, opl_ab_um=opl, order=1)
    lut3 = cp.CarrierFreeLUT(nodes.sigma, nodes.weight, band.sigma0, step, lo, hi, opl_ab_um=opl, order=3)
    assert float(np.max(np.abs(lut1(query) - truth))) <= linear
    assert float(np.max(np.abs(lut3(query) - truth))) <= cubic


def test_lut_carrier_is_exact_and_the_outside_is_zero():
    band = sp.Band(0.53, 0.03)
    nodes = sp.spectrum_nodes(band, d_max_um=24.0)
    lut = cp.CarrierFreeLUT(nodes.sigma, nodes.weight, band.sigma0, band.delta_fwhm_um / 16.0, -24.0, 24.0)
    on_table = lut.grid_um[10:40]
    assert np.max(np.abs(lut(on_table) - sp.gamma_rule(nodes, on_table))) <= 1e-12
    assert np.array_equal(lut(np.array([-25.0, 1e3])), np.zeros(2, complex))
    assert abs(lut(np.array([0.0]))[0] - 1.0) <= 0.00275  # between two table points, the linear error of F27


def test_lut_carries_a_chromatic_coefficient_and_the_opl():
    """``c_a c_b*`` and ``OPL_ab`` sit inside the table: compare a splitter with a σ slope and a glass path to the
    direct sum."""
    band = sp.Band(0.53, 0.03)
    nodes = sp.spectrum_nodes(band, d_max_um=2.0 * 20.2 + 6.0 * band.delta_fwhm_um)
    coeff = 0.5j * (1.0 + 0.3 * (nodes.sigma - band.sigma0) / band.s_sigma / 4.5)
    opl = (n_bk7(1.0 / nodes.sigma) - 1.0) * 2000.0
    group = float(glass_group_um(np.array([band.sigma0]), 2000.0)[0])
    lo, hi = -group - 30.0, -group + 30.0
    lut = cp.CarrierFreeLUT(
        nodes.sigma, nodes.weight, band.sigma0, band.delta_fwhm_um / 64.0, lo, hi, opl_ab_um=opl, coeff_ab=coeff
    )
    query = np.linspace(lo, hi, 1201)
    direct = np.exp(-2j * np.pi * np.outer(query, nodes.sigma)) @ (
        nodes.weight * coeff * np.exp(-2j * np.pi * nodes.sigma * opl)
    )
    assert float(np.max(np.abs(lut(query) - direct))) <= 2e-4
    no_coeff = cp.CarrierFreeLUT(
        nodes.sigma, nodes.weight, band.sigma0, band.delta_fwhm_um / 64.0, lo, hi, opl_ab_um=opl
    )
    assert float(np.max(np.abs(no_coeff(query) - direct))) >= 0.1


def test_lut_with_the_carrier_left_out_would_have_needed_a_fine_table():
    """Why the carrier is separate: the same grid on the full ``Γ`` misses every fringe (a planted defect)."""
    band = sp.Band(0.53, 0.03)
    nodes = sp.spectrum_nodes(band, d_max_um=24.0)
    step = band.delta_fwhm_um / 16.0
    grid = np.arange(-24.0, 24.0 + step, step)
    query = np.linspace(-20.0, 20.0, 4001)
    truth = sp.gamma_rule(nodes, query)
    full = sp.gamma_rule(nodes, grid)
    bare = np.interp(query, grid, full.real) + 1j * np.interp(query, grid, full.imag)
    assert float(np.max(np.abs(bare - truth))) >= 0.05
    lut = cp.CarrierFreeLUT(nodes.sigma, nodes.weight, band.sigma0, step, -24.0, 24.0)
    assert float(np.max(np.abs(lut(query) - truth))) <= 0.00275


def test_lut_mutual_on_detector_equals_the_direct_sum():
    """Two tilted arms, 530/30 nm: per-pixel Γ from the LUT against L0's direct sum over σ."""
    band = sp.Band(0.53, 0.03)
    count = 256
    det = square_detector(3.0, count)
    x, y = mesh(count, det.dx)
    envelope = np.exp(-(x * x + y * y) / 9.0)
    alpha = 2e-3
    opl_ab_mm = 1e-3 * 3.0
    a = cp.Arm(make_field(envelope, det.dx, wl=0.53, frame=rot_frame(ry=alpha)), opl_ab_mm)
    b = cp.Arm(make_field(envelope, det.dx, wl=0.53, frame=rot_frame(ry=-alpha)), 0.0)
    at_a, at_b = cp.evaluate_arm(a, det), cp.evaluate_arm(b, det)
    delta_um = 1e3 * cp.opd_map(at_a, at_b)
    d_max = float(np.max(np.abs(delta_um))) + 3.0
    nodes = sp.spectrum_nodes(band, d_max_um=d_max)
    direct = cp.MutualSum(2, det.shape)
    for s, w in zip(nodes.sigma, nodes.weight, strict=True):
        direct.add([at_a, at_b], w, sigma_per_um=s)
    lut = cp.CarrierFreeLUT(
        nodes.sigma,
        nodes.weight,
        band.sigma0,
        band.delta_fwhm_um / 16.0,
        float(delta_um.min()),
        float(delta_um.max()),
        opl_ab_um=1e3 * opl_ab_mm,
    )
    fast = cp.lut_mutual(at_a, at_b, lut)
    weight = np.abs(at_a.amp) ** 2
    assert float(np.max(np.abs(fast - direct.mutual[(0, 1)]))) <= 0.00275 * float(weight.max())
    summed = cp.MutualSum(2, det.shape)
    summed.add_terms([at_a.intensity(), at_b.intensity()], {(0, 1): fast})
    assert mt.rel_l2(summed.intensity, direct.intensity) <= 5e-3


def test_hat_weights_partition_the_spectrum_and_nodes_reproduce_a_chromatic_amplitude():
    """N_env = 3 with an envelope product linear in σ: the hats recover L0's sum, a single node does not."""
    band = sp.Band(0.53, 0.03)
    nodes = sp.spectrum_nodes(band, d_max_um=24.0)
    env_nodes = np.linspace(band.sigma_lo, band.sigma_hi, 3)
    hats = cp.hat_weights(nodes.sigma, nodes.weight, env_nodes)
    assert np.max(np.abs(hats.sum(axis=0) - nodes.weight)) <= 1e-15
    assert cp.hat_weights(nodes.sigma, nodes.weight, env_nodes[:1]).shape == (1, nodes.n)

    def envelope(s):
        return 1.0 + 0.5 * (s - band.sigma0) / (band.sigma_hi - band.sigma0)

    query = np.linspace(-20.0, 20.0, 401)
    truth = np.exp(-2j * np.pi * np.outer(query, nodes.sigma)) @ (nodes.weight * envelope(nodes.sigma))
    total = np.zeros(query.size, complex)
    step = band.delta_fwhm_um / 16.0
    for k, s_k in enumerate(env_nodes):
        lut = cp.CarrierFreeLUT(nodes.sigma, hats[k], band.sigma0, step, -24.0, 24.0, order=3)
        total += envelope(s_k) * lut(query)
    assert float(np.max(np.abs(total - truth))) <= 1e-4
    one_node = cp.CarrierFreeLUT(nodes.sigma, nodes.weight, band.sigma0, step, -24.0, 24.0, order=3)
    assert float(np.max(np.abs(one_node(query) - truth))) >= 0.03  # one envelope node misses the chromatic amplitude


def test_lut_refuses_bad_arguments():
    with pytest.raises(ValueError, match="order"):
        cp.CarrierFreeLUT([1.0, 2.0], [0.5, 0.5], 1.5, 0.1, 0.0, 1.0, order=2)
    with pytest.raises(ValueError, match="empty"):
        cp.CarrierFreeLUT([1.0, 2.0], [0.5, 0.5], 1.5, 0.1, 1.0, 0.0)
    with pytest.raises(ValueError, match="points"):  # sized before it allocates
        cp.CarrierFreeLUT([1.0, 2.0], [0.5, 0.5], 1.5, 1e-3, -1e5, 1e5)


def test_opd_excursion_feeds_the_l3_decision():
    """F26's LA1131: about 1.8 rad across the band at r = 0.4 mm turns L3 off once the nodes reach N_σ/2."""
    sigma_max = 1.0 / 0.515
    excursion = cp.opd_excursion_rad(sigma_max, np.array([0.0, 0.15]), np.array([0.0, 0.0]))
    assert excursion == pytest.approx(2.0 * math.pi * sigma_max * 0.15)
    assert sp.lut_nodes_decision(0.04, 1, 32) == "ok"
    assert sp.lut_nodes_decision(excursion, 1, 32) == "more_nodes"
    assert sp.lut_nodes_decision(excursion, 16, 32) == "direct"


# ---- temporal coherence through the whole sum ----------------------------------


def _broadband_scene(alpha_mrad: float, opl_um: float, nodes: sp.SpectralNodes, band: sp.Band, count: int = 512):
    """A mirror tilted by α turns the beam by 2α: two plane arms ±α, Δ = 2x·sin α over ±6 mm, one OPL offset, a smooth
    beam. Returns V(P), the sum and Δ(P)."""
    det = square_detector(6.0, count)
    x, y = mesh(count, det.dx)
    envelope = np.exp(-(x * x + y * y) / 64.0)
    alpha = alpha_mrad * 1e-3
    arm_a = cp.Arm(make_field(envelope, det.dx, wl=band.center_um, frame=rot_frame(ry=alpha)), opl_um * 1e-3)
    arm_b = cp.Arm(make_field(envelope, det.dx, wl=band.center_um, frame=rot_frame(ry=-alpha)), 0.0)
    at_a, at_b = cp.evaluate_arm(arm_a, det), cp.evaluate_arm(arm_b, det)
    total = cp.MutualSum(2, det.shape)
    delta_um = 1e3 * cp.opd_map(at_a, at_b) + opl_um
    keep = sp.window_mask(delta_um, band)
    for s, w in zip(nodes.sigma, nodes.weight, strict=True):
        total.add([at_a, at_b], w, sigma_per_um=s, windows={(0, 1): keep})
    v = mt.v_map_from_mutual(total.mutual[(0, 1)], total.arm_intensity[0], total.arm_intensity[1])
    return v, total, delta_um


def _dense_v(band: sp.Band, delta_um: np.ndarray) -> np.ndarray:
    """Dense FT of the wavelength Gaussian, wider than the job's band: the §6.3 reference."""
    lo, hi = band.sigma0 - 8.0 * band.s_sigma, band.sigma0 + 8.0 * band.s_sigma
    n = int((hi - lo) * (float(np.abs(delta_um).max()) + 1.0) * 12.0) + 4001
    sigma = np.linspace(lo, hi, n)
    w = band.density(sigma)
    w[0] *= 0.5
    w[-1] *= 0.5
    w /= w.sum()
    grid = np.linspace(float(delta_um.min()), float(delta_um.max()), 2001)
    magnitude = np.abs(np.exp(-2j * np.pi * np.outer(grid, sigma)) @ w)
    return np.interp(delta_um, grid, magnitude)


@pytest.mark.parametrize("alpha_mrad, d_max_um", [(0.0, 0.0), (0.25, 3.0), (1.0, 12.0), (2.0, 24.0)])
def test_broadband_v_map_matches_the_dense_transform(alpha_mrad, d_max_um):
    """§6.3 frames: the pixel V of the real sum, with N from the rule, against the dense FT."""
    band = sp.Band(0.53, 0.03)
    nodes = sp.spectrum_nodes(band, d_max_um=d_max_um)
    v, total, delta_um = _broadband_scene(alpha_mrad, 0.0, nodes, band)
    assert float(np.abs(delta_um).max()) <= d_max_um + 0.05
    result = mt.compare_v_pixels(v, _dense_v(band, delta_um), total.intensity, frac=0.05)
    assert result.passed
    assert result.max_abs_err <= 2e-4


def test_centre_only_d_max_is_caught_per_pixel_but_not_by_fwhm():
    """F33: D_max taken from the frame centre (0) gives N = 12 on the ±24 µm frame: pixel V fails, FWHM stays blind."""
    band = sp.Band(0.53, 0.03)
    bad = sp.spectrum_nodes(band, d_max_um=0.0)
    assert bad.n == 12
    v, total, delta_um = _broadband_scene(2.0, 0.0, bad, band)
    reference = _dense_v(band, delta_um)
    result = mt.compare_v_pixels(v, reference, total.intensity, frac=0.05)
    assert not result.passed
    assert result.max_abs_err >= 0.3
    row = delta_um.shape[0] // 2
    width_ref = mt.fwhm(delta_um[row], reference[row])
    width_bad = mt.fwhm(delta_um[row], v[row])
    assert abs(width_bad / width_ref - 1.0) <= 1e-3


def test_window_straddling_frame_is_dark_and_a_fixed_n_is_not():
    """§6.3's sample test: centre OPD 66 µm, ±24 µm. The rule (N = 48) stays dark; fixed N = 21 shows V ≈ 1 at 49 µm."""
    band = sp.Band(0.53, 0.03)
    rule = sp.spectrum_nodes(band, d_max_um=90.0)
    assert rule.n == 48
    v_rule, total, delta_um = _broadband_scene(2.0, 66.0, rule, band)
    assert float(delta_um.min()) <= 42.1 and float(delta_um.max()) >= 89.9
    assert float(v_rule.max()) <= 0.02
    v_fixed, _, _ = _broadband_scene(2.0, 66.0, sp.spectrum_nodes(band, n=21), band)
    assert float(v_fixed.max()) >= 0.9
    at_peak = delta_um[np.unravel_index(int(np.argmax(v_fixed)), v_fixed.shape)]
    assert at_peak == pytest.approx(49.0, abs=0.2)


def test_mutual_sum_counts_weights_and_windowed_pixels_lose_only_the_cross_term():
    det = square_detector(1.0, 8)
    at = cp.evaluate_arm(cp.Arm(flat_field(2.0), 0.0), det)
    total = cp.MutualSum(2, det.shape)
    keep = np.zeros(det.shape, bool)
    keep[0, 0] = True
    total.add([at, at], 0.25, windows={(0, 1): keep})
    total.add([at, at], 0.75, windows={(0, 1): keep})
    assert total.total_weight == pytest.approx(1.0)
    assert total.intensity[0, 0] == pytest.approx(4.0, abs=1e-5)
    assert total.intensity[3, 3] == pytest.approx(2.0, abs=1e-5)


# ---- spatial coherence through the whole sum -----------------------------------


def _emitter_scene(
    *,
    a_mm: float,
    f_mm: float,
    l_mm: float,
    w_mm: float,
    d_mm: float = 0.0,
    opd_mm: float = 0.0,
    m: int,
    wl: float = 0.53,
    beam_shift: bool = True,
    nx: int = 1024,
    replay: bool = False,
    tilt_removal: bool = True,
    opl_b_mm: float = 0.0,
):
    """Plan §6.4a on one line: for each emitter x_e the two arms are plane waves of direction α = x_e/f, beam centre
    ``c_e = x_e(1 − L/f) ± d/2``, OPD ``d·cos α + opd·cos α`` through ``opl_mm``. With ``replay`` the frame stays normal
    and the tilt sits in ``û`` as in a replay; otherwise the frame turns with the emitter."""
    s = a_mm * abs(1.0 - l_mm / f_mm)
    half = 0.5 * s + 3.0 * w_mm + abs(d_mm)
    k_mm = 2.0 * math.pi / (wl * 1e-3)
    det = cp.Detector(IDENTITY_FRAME, nx, 1, 2.0 * half / nx, 1.0)
    half_field = half * 1.5
    limit_mm = 0.5 * math.pi / (k_mm * 0.5 * a_mm / f_mm)  # k·α_max·dx = π/2, the plan's input-tilt limit
    nf = math.ceil(2.0 * half_field / limit_mm) if replay else 512
    d_field = 2.0 * half_field / nf
    x_f = axes(nf, d_field)
    total = cp.MutualSum(2, det.shape)
    for x_e in sp.emitter_points(a_mm, m):
        alpha = x_e / f_mm
        centre = x_e * (1.0 - l_mm / f_mm) if beam_shift else 0.0
        arms = []
        for sign in (1.0, -1.0):
            shift = centre + sign * 0.5 * d_mm
            if replay:
                profile = np.exp(-((x_f - shift) ** 2) / (w_mm * w_mm)) * np.exp(
                    -1j * k_mm * (x_f - shift) * math.sin(alpha)
                )
                frame = IDENTITY_FRAME
            else:
                profile = np.exp(-(x_f * x_f) / (w_mm * w_mm))
                frame = rot_frame(origin=(shift, 0.0, 0.0), ry=alpha)
            field = make_field(np.ones((5, 1)) * profile[None, :], d_field, wl=wl, frame=frame, dy=1.0)
            arms.append(field)
        opl_a = (d_mm + opd_mm) * math.cos(alpha)
        tilt = None if tilt_removal else (0.0, 0.0)
        at_a = cp.evaluate_arm(cp.Arm(arms[0], opl_a), det, theta_res=0.0, tilt_per_mm=tilt)
        at_b = cp.evaluate_arm(cp.Arm(arms[1], opl_b_mm), det, theta_res=0.0, tilt_per_mm=tilt)
        total.add([at_a, at_b], 1.0 / m)
    return det, total


def _emitter_reference(
    x: np.ndarray, *, a_mm, f_mm, l_mm, w_mm, d_mm=0.0, opd_mm=0.0, wl=0.53, m_dense=4001
) -> tuple[np.ndarray, np.ndarray, float]:
    """Dense per-pixel references, written independently of the sum above: V_ref(P), I(P), V_area."""
    k_mm = 2.0 * math.pi / (wl * 1e-3)
    x_e = ((np.arange(m_dense) + 0.5) / m_dense - 0.5) * a_mm
    alpha = x_e / f_mm
    c_e = x_e * (1.0 - l_mm / f_mm)
    phi = k_mm * ((d_mm + opd_mm) * np.cos(alpha) + d_mm * np.sin(alpha))
    g = np.exp(-2.0 * (x[None, :] - c_e[:, None]) ** 2 / (w_mm * w_mm))
    v_ref = mt.v_pixel_reference(g, phi[:, None])
    i_ref = 2.0 * g.mean(axis=0) * math.exp(-(d_mm * d_mm) / (2.0 * w_mm * w_mm))
    v_area = abs(np.exp(1j * phi).mean())
    return v_ref, i_ref, v_area


def _v_of(total: cp.MutualSum) -> np.ndarray:
    return mt.v_map_from_mutual(total.mutual[(0, 1)], total.arm_intensity[0], total.arm_intensity[1])


S_EV = {"a_mm": 2.0, "f_mm": 50.0, "l_mm": 300.0, "w_mm": 2.0, "opd_mm": 1.2}


def test_s_ev_area_v_pixel_v_and_intensity_through_compose():
    """F30, F41 on the real sum: M = 25 from the rule; area V 0.6868, pixel V and intensity against the dense
    reference."""
    u = sp.u_shear_opd(2.0, 50.0, 0.0, 1200.0, 0.53)
    s_over_w = 10.0 / 2.0
    m = sp.m_rule(u, s_over_w).m
    assert m == 25
    det, total = _emitter_scene(**S_EV, m=m)
    x = det.axes_xy()[0]
    v_ref, i_ref, v_area_ref = _emitter_reference(x, **S_EV)
    assert v_area_ref == pytest.approx(0.6854, abs=5e-4)
    v_area = mt.v_area(total.mutual[(0, 1)], total.arm_intensity[0], total.arm_intensity[1])
    assert abs(v_area - v_area_ref) <= 0.02 * max(v_area_ref, 0.2)
    assert v_area == pytest.approx(0.6868, abs=1e-3)
    result = mt.compare_v_pixels(_v_of(total)[None, 0], v_ref[None, :], total.intensity)
    assert result.passed
    assert result.max_abs_err <= 0.0075
    assert mt.rel_l2((total.arm_intensity[0] + total.arm_intensity[1])[0], i_ref) <= 5e-3


def test_s_ev_planted_defects_are_caught():
    """F41: M = 3 fails area V; no beam shift passes area V but fails pixel V and intensity."""
    det, three = _emitter_scene(**S_EV, m=3)
    v_ref, i_ref, v_area_ref = _emitter_reference(det.axes_xy()[0], **S_EV)
    v_three = mt.v_area(three.mutual[(0, 1)], three.arm_intensity[0], three.arm_intensity[1])
    assert v_three == pytest.approx(0.8304, abs=1e-3)
    assert abs(v_three - v_area_ref) > 0.02 * max(v_area_ref, 0.2)
    _, no_shift = _emitter_scene(**S_EV, m=25, beam_shift=False)
    v_no_shift = mt.v_area(no_shift.mutual[(0, 1)], no_shift.arm_intensity[0], no_shift.arm_intensity[1])
    assert abs(v_no_shift - v_area_ref) <= 0.02 * max(v_area_ref, 0.2)  # the area V alone would pass
    pixel = mt.compare_v_pixels(_v_of(no_shift)[None, 0], v_ref[None, :], no_shift.intensity)
    assert not pixel.passed
    assert pixel.max_abs_err == pytest.approx(0.30, abs=0.02)
    assert mt.rel_l2((no_shift.arm_intensity[0] + no_shift.arm_intensity[1])[0], i_ref) == pytest.approx(1.39, abs=0.05)


@pytest.mark.parametrize("u, a_mm", [(0.5, 0.2), (1.5, 0.2), (2.5, 1.0), (5.5, 1.0), (10.5, 1.0), (41.5, 1.0)])
def test_half_integer_u_gives_sinc_through_compose(u, a_mm):
    """§6.4: arms of a sheared MZ on the real sum, the rule's M, area V against |sinc(u)|."""
    f_mm = 100.0
    wl = 0.53
    d_mm = u * (wl * 1e-3) * f_mm / a_mm
    u_rule = sp.u_shear_opd(a_mm, f_mm, d_mm * 1e3, d_mm * 1e3, wl)
    s = a_mm * 2.0
    m = sp.m_rule(u_rule, s / 2.0).m
    det, total = _emitter_scene(a_mm=a_mm, f_mm=f_mm, l_mm=300.0, w_mm=2.0, d_mm=d_mm, m=m, wl=wl, nx=512)
    v = mt.v_area(total.mutual[(0, 1)], total.arm_intensity[0], total.arm_intensity[1], shear_mm=d_mm, w_mm=2.0)
    reference = abs(math.sin(math.pi * u) / (math.pi * u))
    assert abs(v - reference) <= 0.02 * max(reference, 0.2)
    if u == 41.5:
        _, old = _emitter_scene(a_mm=a_mm, f_mm=f_mm, l_mm=300.0, w_mm=2.0, d_mm=d_mm, m=84, wl=wl, nx=512)
        v_old = mt.v_area(old.mutual[(0, 1)], old.arm_intensity[0], old.arm_intensity[1], shear_mm=d_mm, w_mm=2.0)
        assert abs(v_old - reference) > 0.02 * max(reference, 0.2)  # the old 13√u rule, planted


def test_partial_coherence_mutual_v_and_four_step_agree_per_pixel():
    """§6.2's cross-check on a scene with partial spatial coherence: the V and phase of ``mutual`` against 4 frames."""
    params = {"a_mm": 0.2, "f_mm": 100.0, "l_mm": 300.0, "w_mm": 2.0, "d_mm": 0.1, "m": 15, "nx": 256}
    frames = []
    for k in range(4):
        _, total = _emitter_scene(**params, opl_b_mm=k * 0.53e-3 / 4.0)
        frames.append(total.intensity[0])
    _, base = _emitter_scene(**params)
    step = mt.four_step(*frames)
    v = _v_of(base)[0]
    lit = base.intensity[0] >= 0.1 * base.intensity[0].max()
    assert 0.7 <= float(v[lit].min()) <= 0.9  # really partial: sinc(0.38) = 0.78
    assert np.max(np.abs(step.v - v)[lit]) <= 2e-4
    difference = step.phase - np.angle(base.mutual[(0, 1)][0])
    assert np.max(np.abs(np.angle(np.exp(1j * difference)))[lit]) <= 2e-3


def test_fixed_m_gives_false_contrast_at_u_equal_m():
    """§6.4's kept regression: a fixed M = 15 at u = 15 returns V = 1 where the truth is 0; the rule's M does not."""
    f_mm, a_mm, wl = 100.0, 1.0, 0.53
    d_mm = 15.0 * (wl * 1e-3) * f_mm / a_mm
    _, fixed = _emitter_scene(a_mm=a_mm, f_mm=f_mm, l_mm=300.0, w_mm=2.0, d_mm=d_mm, m=15, wl=wl, nx=512)
    v_fixed = mt.v_area(fixed.mutual[(0, 1)], fixed.arm_intensity[0], fixed.arm_intensity[1], shear_mm=d_mm, w_mm=2.0)
    assert v_fixed >= 0.9
    m = sp.m_rule(sp.u_shear_opd(a_mm, f_mm, d_mm * 1e3, d_mm * 1e3, wl), 1.0).m
    assert m >= 70
    _, rule = _emitter_scene(a_mm=a_mm, f_mm=f_mm, l_mm=300.0, w_mm=2.0, d_mm=d_mm, m=m, wl=wl, nx=512)
    v_rule = mt.v_area(rule.mutual[(0, 1)], rule.arm_intensity[0], rule.arm_intensity[1], shear_mm=d_mm, w_mm=2.0)
    assert v_rule <= 0.004


def test_replay_style_tilt_in_the_residual_equals_a_turning_frame():
    """A replay keeps the frame, so the edge emitter's tilt sits in ``û`` right at the input-tilt limit (a = 1 mm,
    f = 100 mm, λ = 0.53 µm, the plan's dx of 26 µm). With tilt removal the sum is right; without it the intensity is
    off."""
    params = {"a_mm": 1.0, "f_mm": 100.0, "l_mm": 300.0, "w_mm": 2.0, "d_mm": 0.05}
    m = 31
    det, turning = _emitter_scene(**params, m=m, nx=733)
    _, replayed = _emitter_scene(**params, m=m, nx=733, replay=True)
    _, no_removal = _emitter_scene(**params, m=m, nx=733, replay=True, tilt_removal=False)
    i_ref = turning.intensity[0]
    assert mt.rel_l2(replayed.intensity[0], i_ref) <= 1e-3
    assert mt.rel_l2(no_removal.intensity[0], i_ref) >= 2.0 * mt.rel_l2(replayed.intensity[0], i_ref)


# ---- Nyquist -------------------------------------------------------------------


def _disc_field(r_mm: float, half: float, count: int, **kwargs) -> Field:
    d = 2.0 * half / count
    x, y = mesh(count, d)
    return make_field((x * x + y * y <= r_mm * r_mm).astype(float), d, **kwargs)


def test_f21_warns_at_2048_and_reports_the_plan_pixels():
    """R = 100 mm vs a plane arm, lit to r = 6 mm, 2048²·12 mm: 1.80 px per fringe, so the grid cannot be promoted."""
    sphere = _disc_field(6.01, 8.0, 512, rep="sphere_exact", r=(100.0, 100.0))
    plane = _disc_field(6.01, 8.0, 512)
    det = square_detector(6.0, 2048)
    report = cp.nyquist_check([[cp.Arm(sphere, 0.0), cp.Arm(plane, 0.0)]], det)
    assert not report.ok
    assert report.px_per_fringe == pytest.approx(1.80, abs=0.01)
    assert report.warnings == ("fringe_aliased",)
    assert report.promoted_n is None
    assert report.n_needed > 2048
    r_worst = math.hypot(*report.worst_xy_mm)
    assert r_worst == pytest.approx(6.0, abs=0.05)


@pytest.mark.parametrize("radius", [100.0, 1000.0, -300.0])
def test_nyquist_reference_slope_matches_the_analytic_gradient(radius):
    """Folding-free central difference vs ``k·r/√(r² + R²)``, on a corner with the arm lit everywhere."""
    half = 2.0
    sphere = make_field(np.ones((64, 64)), 2.0 * 1.5 * half / 64, rep="sphere_exact", r=(radius, radius))
    plane = flat_field(1.5 * half)
    det = square_detector(half, 256)
    report = cp.nyquist_check([[cp.Arm(sphere, 0.0), cp.Arm(plane, 0.0)]], det)
    r = math.hypot(*report.worst_xy_mm)
    assert report.max_slope_rad_per_mm == pytest.approx(K * r / math.hypot(r, radius), rel=1e-6)
    assert r == pytest.approx(half * math.sqrt(2.0), abs=det.dx * 2.0)


def test_nyquist_promotes_a_grid_that_can_be_met_and_the_promoted_grid_passes():
    sphere = make_field(np.ones((64, 64)), 0.25, rep="sphere_exact", r=(1000.0, 1000.0))
    plane = flat_field(8.0)
    det = square_detector(6.0, 256)
    arms = [[cp.Arm(sphere, 0.0), cp.Arm(plane, 0.0)]]
    report = cp.nyquist_check(arms, det)
    assert not report.ok
    assert report.warnings == ()
    assert report.promoted_n == 1024
    finer = cp.promote_detector(det, report)
    assert (finer.nx, finer.ny) == (1024, 1024)
    assert finer.dx * finer.nx == pytest.approx(det.dx * det.nx)
    again = cp.nyquist_check(arms, finer)
    assert again.ok
    assert again.px_per_fringe >= 4.0
    assert cp.promote_detector(finer, again) is finer


def test_nyquist_equal_plane_arms_have_no_slope():
    field = flat_field(8.0)
    report = cp.nyquist_check([[cp.Arm(field, 0.0), cp.Arm(field, 1.0)]], square_detector(6.0, 64))
    assert report.ok
    assert report.max_slope_rad_per_mm == pytest.approx(0.0, abs=1e-6)
    assert report.px_per_fringe == math.inf


def test_nyquist_residual_slope_is_local_and_does_not_fold():
    """Each arm's residual slope is 3 rad per field pixel. Their difference, 6 rad per field pixel, would fold on any
    coarse sampling of the phase difference; the pixel-neighbour sum reports it in full."""
    count = 128
    d = 0.05
    x, _ = mesh(count, d)
    slope = 3.0 / d
    a = make_field(np.exp(1j * slope * x), d)
    b = make_field(np.exp(-1j * slope * x), d)
    det = square_detector(2.0, 64)
    report = cp.nyquist_check([[cp.Arm(a, 0.0), cp.Arm(b, 0.0)]], det)
    assert report.max_slope_rad_per_mm == pytest.approx(2.0 * slope, rel=1e-4)


def test_nyquist_geometric_and_residual_slopes_add_with_their_signs():
    """A frame tilted by θ has phase −k·x·sin θ; a residual of +k·x·sin θ cancels it: no fringes, no alias."""
    theta = 1e-3
    d = 0.02
    count = 256
    x, _ = mesh(count, d)
    k_s = K * math.sin(theta)
    cancels = make_field(np.exp(1j * k_s * x), d, frame=rot_frame(ry=theta))
    adds = make_field(np.exp(-1j * k_s * x), d, frame=rot_frame(ry=theta))
    reference = flat_field(4.0)
    det = square_detector(2.0, 64)
    near_zero = cp.nyquist_check([[cp.Arm(cancels, 0.0), cp.Arm(reference, 0.0)]], det)
    double = cp.nyquist_check([[cp.Arm(adds, 0.0), cp.Arm(reference, 0.0)]], det)
    assert near_zero.max_slope_rad_per_mm <= 1e-3 * k_s
    assert double.max_slope_rad_per_mm == pytest.approx(2.0 * k_s, rel=1e-4)


def test_nyquist_only_the_large_emitter_corner_exceeds():
    """Plan line 272: the centre emitter passes, a corner emitter's residual tilt fails; the report names it."""
    d = 0.02
    count = 256
    x, _ = mesh(count, d)
    centre = [cp.Arm(flat_field(4.0), 0.0), cp.Arm(flat_field(4.0), 0.0)]
    corner_tilt = 1.0 / (0.05 * 3.0)  # 3 px per cycle on a 0.05 mm detector pixel
    corner = make_field(np.exp(2j * np.pi * corner_tilt * x), d)
    corner_arms = [cp.Arm(corner, 0.0), cp.Arm(flat_field(4.0), 0.0)]
    det = square_detector(2.0, 80)
    alone = cp.nyquist_check([centre], det)
    assert alone.ok
    both = cp.nyquist_check([centre, centre, corner_arms], det)
    assert not both.ok
    assert both.worst_emitter == 2
    assert both.px_per_fringe == pytest.approx(3.0, rel=1e-3)
    assert both.promoted_n == 160


def test_nyquist_ignores_dark_pixels():
    """A steep reference on pixels where one arm is below 1e-3 of its peak does not count (plan line 268)."""
    sphere_small = _disc_field(0.5, 8.0, 512, rep="sphere_exact", r=(100.0, 100.0))
    plane = flat_field(8.0)
    det = square_detector(6.0, 512)
    report = cp.nyquist_check([[cp.Arm(sphere_small, 0.0), cp.Arm(plane, 0.0)]], det)
    assert report.ok
    assert math.hypot(*report.worst_xy_mm) <= 0.55
    dark = make_field(np.zeros((64, 64)), 0.25)
    silent = cp.nyquist_check([[cp.Arm(dark, 0.0), cp.Arm(plane, 0.0)]], det)
    assert silent.ok
    assert silent.n_lit_points == 0
    assert silent.max_slope_rad_per_mm == 0.0


def test_undersampled_fringes_are_visible_to_nyquist_though_the_fft_is_fooled():
    """An alias the FFT cannot see: 1.25 px per fringe looks like 5 px per fringe. Nyquist reports the truth."""
    count = 1024
    half = 6.0
    det = square_detector(half, count)
    true_spacing_mm = 1.25 * det.dx
    theta = math.asin(WL_MM / true_spacing_mm / 2.0)
    arms = [cp.Arm(flat_field(8.0, frame=rot_frame(ry=t)), 0.0) for t in (theta, -theta)]
    out = cp.compose(arms, det)
    x, y = mesh(count, det.dx)
    envelope = np.exp(-(x * x + y * y) / 9.0)
    est = mt.fft_peak(out.intensity * envelope, det.dx, det.dy)
    assert est.px_per_fringe == pytest.approx(5.0, rel=0.01)
    assert "undersampled" not in est.warnings
    report = cp.nyquist_check([arms], det)
    assert report.px_per_fringe == pytest.approx(1.25, rel=1e-3)
    assert not report.ok


def test_asm_helper_agrees_with_the_contract_propagator():
    """``_residual_asm`` and the pipeline's ``AngularSpectrum`` give one result for a plane field (bit-close)."""
    from optray.contracts.wave_types import Medium, pilot_from_waist

    field = _plane_gaussian(0.05, 0.8, 256)
    pilot = pilot_from_waist((0.05, 0.05), (0.0, 0.0), 0.0, 1.0, WL, IDENTITY_FRAME)
    ours = cp._residual_asm(field.u, field.dx, field.dy, WL_MM, 5.0, 5.0)
    theirs = AngularSpectrum()(field, pilot, 5.0, Medium(1.0, None)).field.u
    assert np.max(np.abs(ours - theirs)) <= 2e-6 * float(np.abs(theirs).max())
