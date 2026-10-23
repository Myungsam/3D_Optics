"""a1 thin-element surface operator (wave/surface_op/thin.py): D18 sign, sag phase, D20 apertures."""

import dataclasses
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from optray.contracts.optics_types import Frame, RayBundle
from optray.contracts.wave_types import Field, Medium, PilotState, pilot_from_waist
from optray.contracts.zmx_types import Aperture, build_system, make_surface, paraxial_surface
from optray.geometry.frames import surface_frames
from optray.glass.catalog import default_glass_provider
from optray.trace.tracer import trace
from optray.wave.metrics import second_moment_radius
from optray.wave.propagators.asm import AngularSpectrum
from optray.wave.surface_op import thin as thin_module
from optray.wave.surface_op.thin import build_operator

WL_UM = 0.5
N_GLASS = 1.5
GLASS = {"glass_name": "___BLANK", "model_glass": (N_GLASS, 60.0)}
# numerics-only tolerances (no AC key)
PHASE_TOL_RAD = 1e-5  # paraxial element: exact closed form, float32 field round-off only
SAG_PHASE_TOL_RAD = 1e-3  # sag phase vs the closed-form sphere (Richardson carrier removal, float32 field)
PARAXIAL_RMS_WAVES = 0.02  # λ/50: exact sphere vs its paraxial parabola on the weak c = 0.01 surface
PILOT_TOL_REL = 1e-6  # reduced power / waist from the Richardson Hessian
AMP_TOL = 1e-6  # unclipped amplitude is unchanged (pure phase screen)
FOCUS_TOL_REL = 0.05  # ASM focal spot vs λf/(πw0) on a 512² grid
FRAME_TOL = 1e-12  # frame axes vs the chief ray
MIRROR_FOCUS_TOL_REL = 1e-3  # pilot waist of the R = 200 mm mirror vs R/2 (Gaussian waist shift)


def _system(surface, image_thickness=10.0):
    return build_system(
        [make_surface(0, thickness=10.0), surface, make_surface(2, thickness=image_thickness)],
        wavelengths_um=(WL_UM,),
    )


def _chief(system, glass, offset=(0.0, 0.0), direction=(0.0, 0.0, 1.0), index=1):
    frame = np.asarray(surface_frames(system)[index].matrix)
    d = np.asarray(direction, dtype=float)
    pos = frame[:3, 3] + frame[:3, :3] @ np.array([*offset, 0.0]) - 2.0 * d
    bundle = RayBundle(pos=pos[None, :], dir=d[None, :], wl_um=WL_UM, surface_index=index)
    result = trace(system, bundle, glass, start_surface=index)
    assert result.valid.all()
    return result


def _gaussian(system, glass, n_pix, dx, w0, n_in=1.0, index=1, chief=None):
    chief = chief or _chief(system, glass, index=index)
    frame = surface_frames(system)[index]
    c = (np.arange(n_pix) - n_pix // 2) * dx
    x, y = np.meshgrid(c, c)
    field = Field(
        u=np.exp(-(x * x + y * y) / (w0 * w0)).astype(np.complex64),
        dx=dx,
        dy=dx,
        wl0_um=WL_UM,
        n=n_in,
        s_mm=0.0,
        representation="plane",
        ref_Q=None,
        ref_R=None,
        frame=frame,
    )
    pilot = pilot_from_waist((w0, w0), (0.0, 0.0), 0.0, n_in, WL_UM, frame)
    return chief, field, pilot, x, y


def _n_glass(system, glass):
    return glass.indices(system, WL_UM)[1]  # the model glass is dispersive: not exactly N_GLASS at WL_UM


def _operator(system, glass, chief, index=1, **kwargs):
    return build_operator(system, glass, chief, index, WL_UM, **kwargs)


def test_paraxial_f100_focuses_at_plus_100():
    """D18: a converging f = 100 mm element focuses at s = +100 (pilot waist and ASM propagation)."""
    f_mm, w0 = 100.0, 0.5
    system = _system(paraxial_surface(1, f_mm, 100.0))
    glass = default_glass_provider()
    chief, field, pilot, _, _ = _gaussian(system, glass, 512, 0.0078, w0)
    result = _operator(system, glass, chief)(field, pilot)
    z_r = math.pi * w0 * w0 / (WL_UM * 1e-3)
    s_waist = f_mm / (1.0 + (f_mm / z_r) ** 2)  # Gaussian-beam waist shift, ~ f for z_R >> f
    assert result.pilot.s_waist_mm[0] == pytest.approx(s_waist, rel=PILOT_TOL_REL)
    assert result.pilot.s_waist_mm[1] == pytest.approx(s_waist, rel=PILOT_TOL_REL)
    asm = AngularSpectrum()
    radius = {}
    for z in (70.0, f_mm, 130.0):
        out = asm(result.field, result.pilot, z, Medium(1.0, None))
        radius[z] = second_moment_radius(out.field)[0]
    assert radius[f_mm] < 0.5 * min(radius[70.0], radius[130.0])
    assert radius[f_mm] == pytest.approx(WL_UM * 1e-3 * f_mm / (math.pi * w0), rel=FOCUS_TOL_REL)


def test_paraxial_phase_is_exp_plus_i_k0_rho2_over_2f():
    f_mm = 100.0
    system = _system(paraxial_surface(1, f_mm, 100.0))
    glass = default_glass_provider()
    chief, field, pilot, x, y = _gaussian(system, glass, 64, 0.1, 1.0)
    out = _operator(system, glass, chief)(field, pilot).field
    k0 = field.k0_per_mm
    expected = field.u * np.exp(1j * k0 * (x * x + y * y) / (2.0 * f_mm))
    weight = np.abs(field.u) ** 2 > 1e-4
    err = np.angle(out.u[weight] * np.conj(expected[weight]))
    assert np.max(np.abs(err)) < PHASE_TOL_RAD


def test_weak_sphere_matches_paraxial_lens_phase():
    """STANDARD sphere n = 1 -> 1.5: phase = k0 (n′ − n) sag; paraxially exp(+i k0 (n′ − n) c ρ²/2)."""
    c = 0.01
    system = _system(make_surface(1, curv=c, **GLASS))
    glass = default_glass_provider()
    chief, field, pilot, x, y = _gaussian(system, glass, 64, 0.05, 0.8)
    res = _operator(system, glass, chief)(field, pilot)
    r2 = x * x + y * y
    sag = c * r2 / (1.0 + np.sqrt(1.0 - c * c * r2))
    n2 = _n_glass(system, glass)
    expected = np.exp(1j * field.k0_per_mm * (n2 - 1.0) * sag)
    weight = np.abs(field.u) ** 2 > 1e-6
    err = np.angle(res.field.u[weight] * np.conj(field.u[weight] * expected[weight]))
    assert np.max(np.abs(err)) < SAG_PHASE_TOL_RAD
    paraxial = np.exp(1j * field.k0_per_mm * (n2 - 1.0) * c * r2 / 2.0)
    rms = np.sqrt(np.mean(np.angle(res.field.u[weight] * np.conj(field.u[weight] * paraxial[weight])) ** 2))
    assert rms / (2 * math.pi) < PARAXIAL_RMS_WAVES
    # pilot: reduced power (n′ − n)c
    q_in = pilot.Q[0, 0]
    assert 1.0 / res.pilot.Q[0, 0] == pytest.approx(1.0 / q_in - (n2 - 1.0) * c, rel=PILOT_TOL_REL)
    assert res.field.n == pytest.approx(n2)
    assert res.pilot.n == pytest.approx(n2)


def test_strong_sphere_exact_sag_phase():
    """No small-angle shortcut: the phase is k0 (n′ − n)·sag(ρ) with the exact sphere sag."""
    c = 0.05
    system = _system(make_surface(1, curv=c, **GLASS))
    glass = default_glass_provider()
    chief, field, pilot, x, y = _gaussian(system, glass, 64, 0.2, 3.0)
    res = _operator(system, glass, chief)(field, pilot)
    r2 = x * x + y * y
    sag = c * r2 / (1.0 + np.sqrt(1.0 - c * c * r2))
    expected = np.exp(1j * field.k0_per_mm * (_n_glass(system, glass) - 1.0) * sag)
    # compare after removing the (zero) linear carrier: the axis is stationary, so none is removed
    weight = np.abs(field.u) ** 2 > 1e-4
    err = np.angle(res.field.u[weight] * np.conj(field.u[weight] * expected[weight]))
    assert np.max(np.abs(err)) < SAG_PHASE_TOL_RAD


def test_aperture_clips_with_antialiasing_and_diam_does_not():
    r_ap, dx = 3.0, 0.1
    ap = Aperture("circ", 0.0, r_ap, r_ap, 0.0, 0.0, False)
    glass = default_glass_provider()
    clipped = _system(make_surface(1, curv=0.01, apertures=(ap,), **GLASS))
    chief, field, pilot, x, y = _gaussian(clipped, glass, 128, dx, 100.0)
    out = _operator(clipped, glass, chief)(field, pilot).field
    amp = np.abs(out.u) / np.abs(field.u)
    r = np.hypot(x, y)
    np.testing.assert_allclose(amp[r < r_ap - 1.5 * dx], 1.0, atol=AMP_TOL)
    assert np.all(amp[r > r_ap + 1.5 * dx] == 0.0)
    edge = (r > r_ap - 0.5 * dx) & (r < r_ap + 0.5 * dx)
    assert np.any((amp[edge] > 0.05) & (amp[edge] < 0.95))
    # D20: semi_diameter alone never clips
    open_sys = _system(make_surface(1, curv=0.01, semi_diameter=1.0, semi_diameter_auto=False, **GLASS))
    chief, field, pilot, _, _ = _gaussian(open_sys, glass, 128, dx, 100.0)
    out = _operator(open_sys, glass, chief)(field, pilot).field
    np.testing.assert_allclose(np.abs(out.u), np.abs(field.u), rtol=AMP_TOL)


def test_energy_conserved_without_aperture():
    system = _system(make_surface(1, curv=0.02, **GLASS))
    glass = default_glass_provider()
    chief, field, pilot, _, _ = _gaussian(system, glass, 128, 0.1, 2.0)
    out = _operator(system, glass, chief)(field, pilot).field
    p_in, p_out = float(np.sum(np.abs(field.u) ** 2)), float(np.sum(np.abs(out.u) ** 2))
    assert p_out == pytest.approx(p_in, rel=AMP_TOL)


def test_field_and_pilot_invariants():
    system = _system(make_surface(1, curv=0.02, **GLASS))
    glass = default_glass_provider()
    chief, field, pilot, _, _ = _gaussian(system, glass, 64, 0.1, 2.0)
    op = _operator(system, glass, chief)
    assert op.model == "thin" and op.surface_index == 1
    res = op(field, pilot)
    out = res.field
    assert out.u.dtype == np.complex64 and out.u.shape == field.u.shape and not out.u.flags.writeable
    assert (out.dx, out.dy, out.wl0_um, out.s_mm) == (field.dx, field.dy, field.wl0_um, field.s_mm)
    assert out.representation == "plane" and out.ref_Q is None and out.ref_R is None
    assert res.pilot.s_mm == field.s_mm and res.pilot.wl0_um == field.wl0_um
    assert res.pilot.frame is out.frame
    m = np.asarray(out.frame.matrix)
    np.testing.assert_allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=FRAME_TOL)
    assert np.linalg.det(m[:3, :3]) == pytest.approx(1.0)
    np.testing.assert_allclose(m[:3, 2], chief.dir[1, 0], atol=FRAME_TOL)
    np.testing.assert_allclose(m[:3, 3], np.asarray(field.frame.matrix)[:3, 3])
    # the input is untouched and Q stays symmetric
    assert np.array_equal(field.u, _gaussian(system, glass, 64, 0.1, 2.0)[1].u)
    np.testing.assert_allclose(res.pilot.Q, res.pilot.Q.T)


def test_sphere_quad_keeps_total_field_and_exact_is_baked():
    system = _system(make_surface(1, curv=0.02, **GLASS))
    glass = default_glass_provider()
    chief, field, pilot, x, y = _gaussian(system, glass, 64, 0.1, 2.0)
    op = _operator(system, glass, chief)
    plain = op(field, pilot).field
    ref_q = np.diag([300.0 + 0j, 300.0 + 0j])
    k0 = field.k0_per_mm
    quad = Field(
        u=(field.u * np.exp(0.5j * k0 / 300.0 * (x * x + y * y))).astype(np.complex64),
        dx=field.dx,
        dy=field.dy,
        wl0_um=WL_UM,
        n=1.0,
        s_mm=0.0,
        representation="sphere_quad",
        ref_Q=ref_q,
        ref_R=None,
        frame=field.frame,
    )
    out = op(quad, pilot).field
    assert out.representation == "sphere_quad"
    q_inv = np.linalg.inv(out.ref_Q).real
    ref = -0.5 * k0 * (q_inv[0, 0] * x * x + 2 * q_inv[0, 1] * x * y + q_inv[1, 1] * y * y)
    ref_in = -0.5 * k0 / 300.0 * (x * x + y * y)
    weight = np.abs(field.u) ** 2 > 1e-4
    total_out = out.u * np.exp(1j * ref)
    # total(sphere_quad out) == total(sphere_quad in) * thin phase, the thin phase being plain.u / field.u
    in_total = quad.u * np.exp(1j * ref_in)
    thin_phase = plain.u / np.where(np.abs(field.u) > 0, field.u, 1.0)
    err = np.angle(total_out[weight] * np.conj(in_total[weight] * thin_phase[weight]))
    assert np.max(np.abs(err)) < SAG_PHASE_TOL_RAD

    exact = Field(
        u=field.u,
        dx=field.dx,
        dy=field.dy,
        wl0_um=WL_UM,
        n=1.0,
        s_mm=0.0,
        representation="sphere_exact",
        ref_Q=None,
        ref_R=(-100.0, -100.0),
        frame=field.frame,
    )
    assert op(exact, pilot).field.representation == "plane"

    pupil = Field(
        u=field.u,
        dx=1e-3,
        dy=1e-3,
        wl0_um=WL_UM,
        n=1.0,
        s_mm=0.0,
        representation="pupil_dc",
        ref_Q=None,
        ref_R=(-100.0, -100.0),
        frame=field.frame,
    )
    with pytest.raises(ValueError, match="pupil_dc"):
        op(pupil, pilot)


def test_factory_argument_errors():
    system = _system(make_surface(1, curv=0.02, **GLASS))
    glass = default_glass_provider()
    chief = _chief(system, glass)
    with pytest.raises(ValueError, match="element mode"):
        _operator(system, glass, chief, end_surface_index=2)
    with pytest.raises(ValueError, match="out_s_mm"):
        _operator(system, glass, chief, out_s_mm=5.0)
    assert _operator(system, glass, chief, out_s_mm=0.0).surface_index == 1
    with pytest.raises(ValueError, match="surface_index"):
        _operator(system, glass, chief, index=7)


def _frame(ex, ey, ez, origin) -> Frame:
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = ex, ey, ez, origin
    return Frame(tuple(tuple(float(v) for v in row) for row in m))  # type: ignore[arg-type]


def _plane_field(frame, n=1.0, s_mm=0.0):
    field = Field(
        u=np.ones((32, 32), np.complex64),
        dx=0.1,
        dy=0.1,
        wl0_um=WL_UM,
        n=n,
        s_mm=s_mm,
        representation="plane",
        ref_Q=None,
        ref_R=None,
        frame=frame,
    )
    return field, pilot_from_waist((1.0, 1.0), (0.0, 0.0), s_mm, n, WL_UM, frame)


def test_oblique_refraction_frame_follows_chief_and_stays_right_handed():
    system = _system(make_surface(1, curv=0.02, **GLASS))
    glass = default_glass_provider()
    d = np.array([0.0, math.sin(0.1), math.cos(0.1)])
    chief = _chief(system, glass, direction=tuple(d))
    ex = np.array([1.0, 0.0, 0.0])
    field, pilot = _plane_field(_frame(ex, np.cross(d, ex), d, chief.pos[1, 0]))
    res = _operator(system, glass, chief)(field, pilot)
    m = np.asarray(res.field.frame.matrix)[:3, :3]
    np.testing.assert_allclose(m[:, 2], chief.dir[1, 0], atol=FRAME_TOL)
    assert np.linalg.det(m) == pytest.approx(1.0)


def test_field_axis_must_follow_the_chief_ray():
    """I3 R2 L1: the rays leave along the field's z and the output follows the chief ray, so the two
    must agree; a vertex frame under a chief tilted by 0.1 rad is rejected."""
    system = _system(make_surface(1, curv=0.02, **GLASS))
    glass = default_glass_provider()
    chief = _chief(system, glass, direction=(0.0, math.sin(0.1), math.cos(0.1)))
    field, pilot = _plane_field(surface_frames(system)[1])
    with pytest.raises(ValueError, match="chief"):
        _operator(system, glass, chief)(field, pilot)


def test_inputs_are_checked():
    """I3 R2 L2: the Propagator invariants (field and pilot index = medium before the surface, same plane)."""
    system = _system(make_surface(1, curv=0.02, **GLASS))
    glass = default_glass_provider()
    chief, field, pilot, _, _ = _gaussian(system, glass, 32, 0.1, 1.0)
    op = _operator(system, glass, chief)
    with pytest.raises(ValueError, match="index"):
        op(*_gaussian(system, glass, 32, 0.1, 1.0, n_in=N_GLASS)[1:3])
    with pytest.raises(ValueError, match="plane"):
        op(field, PilotState(pilot.Q, 1.0, pilot.n, pilot.wl0_um, pilot.frame))


def test_out_s_uses_the_chief_hit_s():
    """I3 R2 L3 (same rule as a2): an off-vertex chief hit (y = 3 mm, local z = sag) is accepted at its
    own s, the factory allows the off-vertex label slack, and at call time out_s_mm must equal the
    field plane s (the output stays on the input plane)."""
    c, h = 0.02, 3.0
    system = _system(make_surface(1, curv=c, **GLASS))
    glass = default_glass_provider()
    chief = _chief(system, glass, offset=(0.0, h))
    sag = c * h * h / (1.0 + math.sqrt(1.0 - c * c * h * h))
    axes = np.eye(3)
    field, pilot = _plane_field(_frame(*axes, chief.pos[1, 0]), s_mm=sag)
    assert _operator(system, glass, chief, out_s_mm=sag)(field, pilot).field.s_mm == sag
    with pytest.raises(ValueError, match="out_s_mm"):
        _operator(system, glass, chief, out_s_mm=0.0)(field, pilot)
    with pytest.raises(ValueError, match="out_s_mm"):
        _operator(system, glass, chief, out_s_mm=3.0 * sag)


def test_concave_mirror_focuses_at_half_radius_with_reversed_axis():
    radius = 200.0
    system = _system(make_surface(1, curv=-1.0 / radius, is_mirror=True, thickness=-50.0))
    glass = default_glass_provider()
    chief, field, pilot, _, _ = _gaussian(system, glass, 64, 0.1, 1.0)
    res = _operator(system, glass, chief)(field, pilot)
    m = np.asarray(res.field.frame.matrix)[:3, :3]
    np.testing.assert_allclose(m[:, 2], [0.0, 0.0, -1.0], atol=FRAME_TOL)
    assert np.linalg.det(m) == pytest.approx(1.0)
    assert res.field.n == pytest.approx(1.0)
    # reduced power of a mirror (n′ = -n in the unfolded sense) is 2/R: the focus lies R/2 ahead
    assert res.pilot.s_waist_mm[0] == pytest.approx(radius / 2.0, rel=MIRROR_FOCUS_TOL_REL)


# --- map reuse (W6 lane perf-surfaceop, row 4a) ------------------------------------------------------

REPLAY_TOL_REL = 1e-6  # row 4a: a cached call vs the build output / a fresh operator


@pytest.fixture
def opl_calls(monkeypatch):
    """Points per ``_ThinOperator._opl`` call (empty: the call applied a cached map)."""
    calls: list[int] = []
    original = thin_module._ThinOperator._opl

    def spy(self, xs, *args):
        calls.append(np.size(xs))
        return original(self, xs, *args)

    monkeypatch.setattr(thin_module._ThinOperator, "_opl", spy)
    return calls


def _with_u(field, u):
    return dataclasses.replace(field, u=np.asarray(u, dtype=np.complex64))


def _assert_same(got, want):
    u, v = got.field.u.astype(np.complex128), want.field.u.astype(np.complex128)
    assert np.max(np.abs(u - v)) <= REPLAY_TOL_REL * np.max(np.abs(v))
    for attr in ("dx", "dy", "n", "s_mm", "representation", "ref_R"):
        assert getattr(got.field, attr) == getattr(want.field, attr), attr
    assert got.field.frame.matrix == want.field.frame.matrix and got.pilot.frame is got.field.frame
    np.testing.assert_array_equal(got.pilot.Q, want.pilot.Q)
    if want.field.ref_Q is not None:
        np.testing.assert_array_equal(got.field.ref_Q, want.field.ref_Q)


def _mirror_and_lens():
    """A refracting sphere with an aperture (the mask is part of the map) and a concave mirror (array flip)."""
    ap = Aperture("circ", 0.0, 1.5, 1.5, 0.3, 0.0, False)
    lens = _system(make_surface(1, curv=0.02, apertures=(ap,), **GLASS))
    mirror = _system(make_surface(1, curv=-1.0 / 200.0, is_mirror=True, thickness=-50.0))
    return [lens, mirror]


@pytest.mark.parametrize("which", [0, 1], ids=["lens_with_aperture", "mirror"])
def test_repeated_and_new_envelope_calls_apply_the_cached_map(opl_calls, which):
    """Row 4a: the OPL and the aperture mask depend on the plane, grid, reference and pilot, not on ``u``.
    The build's own input again returns the build output bit for bit, and a tilted or shifted envelope on
    the same plane equals a fresh operator, both without recomputing the OPL."""
    system = _mirror_and_lens()[which]
    glass = default_glass_provider()
    chief, field, pilot, x, y = _gaussian(system, glass, 64, 0.1, 1.0)
    op = _operator(system, glass, chief)
    build = op(field, pilot)
    assert opl_calls  # premise: the build computed the OPL
    opl_calls.clear()
    again = op(field, pilot)
    np.testing.assert_array_equal(again.field.u, build.field.u)
    _assert_same(again, build)
    for u in (field.u * np.exp(0.7j * x / field.dx), np.exp(-((x - 0.8) ** 2 + y * y) / 0.5)):
        other = _with_u(field, u)
        cached = op(other, pilot)
        assert opl_calls == []
        _assert_same(cached, _operator(system, glass, chief)(other, pilot))
        opl_calls.clear()


def test_an_input_off_the_build_plane_or_pilot_is_computed_afresh(opl_calls):
    """Row 4a fallback: another pitch, reference or pilot recomputes the OPL and equals a fresh operator; the
    build's map stays cached next to it (``MAP_CACHE_SIZE``)."""
    system = _mirror_and_lens()[0]
    glass = default_glass_provider()
    chief, field, pilot, _, _ = _gaussian(system, glass, 64, 0.1, 1.0)
    op = _operator(system, glass, chief)
    build = op(field, pilot)
    others = [
        _gaussian(system, glass, 64, 0.11, 1.0, chief=chief)[1:3],
        (dataclasses.replace(field, representation="sphere_quad", ref_Q=pilot.Q), pilot),
        (field, pilot_from_waist((2.0, 2.0), (-30.0, -30.0), 0.0, 1.0, WL_UM, field.frame)),
    ]
    for f2, p2 in others:
        opl_calls.clear()
        res = op(f2, p2)
        assert opl_calls
        _assert_same(res, _operator(system, glass, chief)(f2, p2))
        opl_calls.clear()
        _assert_same(op(field, pilot), build)
        assert opl_calls == []
    assert 0 < op.map_nbytes <= thin_module.MAP_CACHE_SIZE * 16 * field.u.size


def test_concurrent_calls_match_serial_results():
    """Sessions replay from worker threads: concurrent calls on two planes and several envelopes each return
    what a fresh operator returns."""
    system = _mirror_and_lens()[0]
    glass = default_glass_provider()
    chief, field, pilot, x, _ = _gaussian(system, glass, 64, 0.1, 1.0)
    other = _gaussian(system, glass, 64, 0.11, 1.0, chief=chief)[1:3]
    jobs = [(_with_u(field, field.u * np.exp(1j * t * x / field.dx)), pilot) for t in (0.0, 0.3, 0.9)]
    jobs = [*jobs, other] * 4
    want = [_operator(system, glass, chief)(f, p) for f, p in jobs]
    op = _operator(system, glass, chief)
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(lambda job: op(*job), jobs))
    for g, w in zip(got, want, strict=True):
        _assert_same(g, w)


# --- map_energy_ratio (contract v1.12): the numeric map's power ratio, aperture clipping excluded ------------------

MAP_RATIO_TOL_REL = 1e-6  # float32 field round-off of the sums


def _power(u):
    return float(np.sum(np.abs(u.astype(np.complex128)) ** 2))


def test_map_energy_ratio_without_apertures_is_the_total_ratio():
    """v1.12: a phase screen without apertures keeps the power; the map ratio is the total ratio (1)."""
    system = _system(make_surface(1, curv=0.02, **GLASS))
    glass = default_glass_provider()
    chief, field, pilot, _, _ = _gaussian(system, glass, 128, 0.1, 2.0)
    res = _operator(system, glass, chief)(field, pilot)
    total = _power(res.field.u) / _power(field.u)
    assert res.diagnostics["map_energy_ratio"] == pytest.approx(total, rel=MAP_RATIO_TOL_REL)
    assert res.diagnostics["map_energy_ratio"] == pytest.approx(1.0, rel=MAP_RATIO_TOL_REL)


def test_map_energy_ratio_excludes_the_aperture_clip():
    """v1.12: a decentred r = 1.5 mm aperture clips most of a w = 2 mm beam (physical, D20); the map ratio
    leaves the clip out and stays 1, the field keeps the clip."""
    ap = Aperture("circ", 0.0, 1.5, 1.5, 0.5, 0.0, False)
    system = _system(make_surface(1, curv=0.02, apertures=(ap,), **GLASS))
    glass = default_glass_provider()
    chief, field, pilot, _, _ = _gaussian(system, glass, 128, 0.1, 2.0)
    res = _operator(system, glass, chief)(field, pilot)
    assert _power(res.field.u) / _power(field.u) < 0.9  # premise: the aperture clips
    assert res.diagnostics["map_energy_ratio"] == pytest.approx(1.0, rel=MAP_RATIO_TOL_REL)


def test_map_energy_ratio_shows_the_missed_points():
    """v1.12: points of the input plane whose ray misses the surface (a R = 5 mm sphere under a ±6.4 mm window)
    are zero in the field; that numeric loss is the map ratio, the input power outside the surface's reach."""
    c = 0.2
    system = _system(make_surface(1, curv=c, **GLASS))
    glass = default_glass_provider()
    chief, field, pilot, x, y = _gaussian(system, glass, 128, 0.1, 100.0)
    res = _operator(system, glass, chief)(field, pilot)
    reach = np.hypot(x, y) < 1.0 / c
    expected = _power(field.u[reach]) / _power(field.u)
    assert expected < 0.9  # premise: rays miss
    assert res.diagnostics["map_energy_ratio"] == pytest.approx(expected, rel=1e-3)
    assert res.diagnostics["map_energy_ratio"] == pytest.approx(_power(res.field.u) / _power(field.u), rel=1e-6)
