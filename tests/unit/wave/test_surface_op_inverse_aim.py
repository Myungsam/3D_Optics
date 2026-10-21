"""a2 inverse-aimed ray-OPD operator (wave/surface_op/inverse_aim.py; plan §2.3(a) a2, RC-1 alt. 2, RC-3, D14, D18-D20).

Oracles are written here: a meridional vector-Snell trace of a collimated beam carried back to the
output tangent plane (strong asphere), the thin element ``exp(+i·k0·(n′ − n)·sag)`` (weak sphere), the
PARAXIAL operator (``exp(+i·k0·r²/(2f))``), point sources collimated by an ideal lens, a flat fold
mirror, and surface-by-surface chaining with the ASM propagator for element mode.
"""

from __future__ import annotations

import importlib
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts import zmx_types as zt
from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME, Frame, RayBundle
from optray.contracts.wave_types import (
    A2_NEWTON_TOL_MM,
    GRID_N_PREVIEW,
    Field,
    Medium,
    PilotState,
    SurfaceOperator,
    pilot_from_waist,
    sphere_exact_phase,
)
from optray.trace.tracer import trace
from optray.wave.metrics import total_power
from optray.wave.surface_op import inverse_aim
from optray.wave.surface_op.inverse_aim import build_operator

_DATA = Path(__file__).resolve().parents[2] / "data"
OP = tomllib.loads((_DATA / "ac_constants.toml").read_text(encoding="utf-8"))["operator"]

INF = math.inf
WL_UM = 0.5875618
N_GLASS = 1.5168  # any fixed n > 1 serves the synthetic cases
PHASE_TOL_WAVES = 1e-3  # exact-geometry cases: spline and Newton residue only
ENERGY_TOL_REL = 1e-4
AMP_TOL_REL = 1e-3
ORACLE_FD_MM = 1e-6
ORACLE_ITER = 50


def _entry(key):
    module, _, name = ENTRYPOINTS[key].partition(":")
    return getattr(importlib.import_module(module), name)


class FakeGlass:
    """``indices`` only; the media follow ``system.surfaces`` (the operator traces a cut copy)."""

    def __init__(self, media: tuple[float, ...]):
        self.media = media

    def indices(self, system, wl_um):
        return self.media[: len(system.surfaces)]


def std(i: int, thickness: float = 0.0, **kw) -> zt.Surface:
    return zt.make_surface(i, "STANDARD", thickness=thickness, **kw)


def _grid(n: int, d: float):
    c = (np.arange(n) - n // 2) * d
    return np.meshgrid(c, c)


def _frame_at(origin, ez=(0.0, 0.0, 1.0)) -> Frame:
    m = np.eye(4)
    m[:3, 2], m[:3, 3] = ez, origin
    return Frame(tuple(tuple(float(v) for v in row) for row in m))  # type: ignore[arg-type]


def _field(u, d, n, frame, *, s_mm=0.0, rep="plane", ref_R=None, ref_Q=None, wl_um=WL_UM) -> Field:
    return Field(
        u=np.asarray(u, dtype=np.complex64),
        dx=d,
        dy=d,
        wl0_um=wl_um,
        n=n,
        s_mm=s_mm,
        representation=rep,
        ref_Q=ref_Q,
        ref_R=ref_R,
        frame=frame,
    )


def _chief(system, glass, index, frame, wl_um=WL_UM):
    m = np.asarray(frame.matrix)
    origin, axis = m[:3, 3], m[:3, 2]
    bundle = RayBundle(pos=(origin - axis)[None, :], dir=axis[None, :], wl_um=wl_um, surface_index=index)
    return trace(system, bundle, glass, start_surface=index)


def _total(field: Field):
    """x, y and ``u·exp(i·φ_ref)`` on the field's grid (plane or sphere_exact)."""
    ny, nx = field.u.shape
    x, y = np.meshgrid((np.arange(nx) - nx // 2) * field.dx, (np.arange(ny) - ny // 2) * field.dy)
    u = field.u.astype(np.complex128)
    if field.representation == "plane":
        return x, y, u
    assert field.representation == "sphere_exact"
    return x, y, u * np.exp(1j * sphere_exact_phase(x, y, field.ref_R, field.k0_per_mm, field.n))


def _rms_waves(err, weight):
    w = weight / weight.sum()
    piston = np.angle(np.sum(w * np.exp(1j * err)))
    e = np.angle(np.exp(1j * (err - piston)))
    return float(np.sqrt(np.sum(w * e * e)) / (2.0 * np.pi))


class _Lens:
    """A fixture lens with its axial chief ray from SURF ``index``'s vertex frame."""

    def __init__(self, part, index, wl_um):
        result = _entry("load_zmx")(_DATA / "zmx" / f"{part}.zmx")
        assert result.ok, result.message
        self.system = result.system
        self.glass = _entry("default_glass_provider")()
        self.index, self.wl_um = index, wl_um
        self.surface = self.system.surfaces[index]
        n = self.glass.indices(self.system, wl_um)
        self.n1, self.n2 = n[index - 1], n[index]
        self.media = n
        self.frame = _entry("surface_frames")(self.system)[index]
        self.chief = _chief(self.system, self.glass, index, self.frame, wl_um)

    def gaussian(self, w, n_grid, half_width):
        d = 2.0 * half_width / n_grid
        x, y = _grid(n_grid, d)
        field = _field(np.exp(-(x * x + y * y) / (w * w)), d, self.n1, self.frame, wl_um=self.wl_um)
        return field, pilot_from_waist((w, w), (0.0, 0.0), 0.0, self.n1, self.wl_um, self.frame)

    def operator(self, **kw):
        return build_operator(self.system, self.glass, self.chief, self.index, self.wl_um, **kw)


# --- independent meridional oracle (collimated beam, conic + even polynomial) ---------------------


def _sag(surface, r):
    c, k = surface.curv, surface.conic
    root = np.sqrt(1.0 - (1.0 + k) * c * c * r * r)
    z, slope = c * r * r / (1.0 + root), c * r / root
    for i, a in surface.parm:
        if surface.kind == "EVENASPH" and 1 <= i <= 8:
            z, slope = z + a * r ** (2 * i), slope + 2 * i * a * r ** (2 * i - 1)
    return z, slope


def _land(surface, n1, n2, h):
    """Landing height on the output tangent plane z = 0 and OPL from z = 0, ray at input height h."""
    z, slope = _sag(surface, h)
    norm = np.sqrt(1.0 + slope * slope)
    nx, nz = -slope / norm, 1.0 / norm
    mu = n1 / n2
    g = np.sqrt(1.0 - mu * mu * (1.0 - nz * nz)) - mu * nz
    dx, dz = g * nx, mu + g * nz
    t = -z / dz
    return h + t * dx, n1 * z + n2 * t


def _oracle_phase(surface, n1, n2, wl_um, r):
    h = np.array(r, dtype=float)
    for _ in range(ORACLE_ITER):
        x = _land(surface, n1, n2, h)[0]
        slope = (_land(surface, n1, n2, h + ORACLE_FD_MM)[0] - _land(surface, n1, n2, h - ORACLE_FD_MM)[0]) / (
            2.0 * ORACLE_FD_MM
        )
        step = (x - r) / slope
        h = h - step
        if np.max(np.abs(step), initial=0.0) <= 1e-12:
            break
    return -2.0 * np.pi / (wl_um * 1e-3) * _land(surface, n1, n2, h)[1], h


# --- helpers of the module -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rep", "ref"),
    [
        ("sphere_exact", (75.0, 75.0)),
        ("sphere_exact", (-40.0, 120.0)),
        ("sphere_exact", (INF, -60.0)),
        ("sphere_quad", None),
    ],
)
def test_reference_ray_cosines_are_the_reference_phase_gradient(rep, ref):
    """(α, β) = −∇φ_ref/(k0·n): the rays start normal to the input reference wavefront."""
    x, y = _grid(9, 2.5)
    ref_q = np.array([[30.0 + 2j, 4.0], [4.0, -55.0 + 1j]]) if rep == "sphere_quad" else None
    f = _field(np.ones_like(x), 1.0, N_GLASS, IDENTITY_FRAME, rep=rep, ref_R=ref, ref_Q=ref_q)
    a, b = inverse_aim._ref_cosines(f, x, y)
    h = 1e-5
    phi = inverse_aim._ref_phase
    gx = (phi(f, x + h, y) - phi(f, x - h, y)) / (2 * h)
    gy = (phi(f, x, y + h) - phi(f, x, y - h)) / (2 * h)
    scale = -1.0 / (f.k0_per_mm * f.n)
    np.testing.assert_allclose(a, scale * gx, rtol=0, atol=1e-7)
    np.testing.assert_allclose(b, scale * gy, rtol=0, atol=1e-7)


def test_factory_satisfies_the_entrypoint_and_protocol():
    assert _entry("surface_op.ray") is build_operator
    lens = _Lens("LA1131", 1, WL_UM)
    op = lens.operator()
    assert isinstance(op, SurfaceOperator)
    assert (op.surface_index, op.model) == (1, "ray")


# --- accuracy against oracles ----------------------------------------------------------------------


def test_paraxial_lens_matches_paraxial_operator_and_focuses_downstream():
    """PARAXIAL f = 100 mm: a2 equals ``paraxial_element.operator`` and (D18) converges to s = +100 mm."""
    f_mm = 100.0
    lens = zt.paraxial_surface(1, f_mm, f_mm)
    system = zt.build_system([std(0, INF), lens, std(2)])
    glass = FakeGlass((1.0, 1.0, 1.0))
    chief = _chief(system, glass, 1, IDENTITY_FRAME)
    x, y = _grid(128, 0.05)
    w = 1.5
    field = _field(np.exp(-(x * x + y * y) / (w * w)), 0.05, 1.0, IDENTITY_FRAME)
    pilot = pilot_from_waist((w, w), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)

    ray = build_operator(system, glass, chief, 1, WL_UM)(field, pilot)
    ref = _entry("paraxial_element.operator")(lens)(field, pilot)

    _, _, t2 = _total(ray.field)
    t1 = ref.field.u.astype(np.complex128)
    weight = np.abs(t1) ** 2
    assert _rms_waves(np.angle(t2 * np.conj(t1)), weight) <= PHASE_TOL_WAVES
    np.testing.assert_allclose(np.abs(t2), np.abs(t1), rtol=0, atol=AMP_TOL_REL)
    # D18: R < 0 converges with the centre at s − R, on the pilot waist f/(1 + (f/zR)²) just before the focus
    z_r = math.pi * w * w / (WL_UM * 1e-3)
    waist = f_mm / (1.0 + (f_mm / z_r) ** 2)
    assert ray.field.representation == "sphere_exact"
    np.testing.assert_allclose(ray.field.ref_R, (-waist, -waist), rtol=1e-6)
    np.testing.assert_allclose(ray.pilot.s_waist_mm, (waist, waist), rtol=1e-6)
    # the total phase is +k0·r²/(2f) near the axis (relative to the chief ray)
    k0 = ray.field.k0_per_mm
    near = np.hypot(x, y) <= 0.5
    expected = np.exp(1j * k0 * (x * x + y * y) / (2.0 * f_mm))
    assert _rms_waves(np.angle(t2 * np.conj(expected))[near], weight[near]) <= PHASE_TOL_WAVES


def test_weak_sphere_matches_the_thin_element():
    """LA1131 S1, w = 1 mm: a2 and the a1 thin element agree to λ/50 (plan l.100), spline path (N > n_rays)."""
    cfg = OP["weak_surface"]
    lens = _Lens(cfg["part"], cfg["surface"], WL_UM)
    field, pilot = lens.gaussian(cfg["w_mm"], GRID_N_PREVIEW, 4.0 * cfg["w_mm"])
    res = lens.operator()(field, pilot)
    x, y, t2 = _total(res.field)
    z, _ = _sag(lens.surface, np.hypot(x, y))
    t1 = field.u * np.exp(1j * field.k0_per_mm * (lens.n2 - lens.n1) * z)
    assert _rms_waves(np.angle(t2 * np.conj(t1)), np.abs(t2) ** 2) <= cfg["tol_rms_waves"]
    assert res.field.u.shape == field.u.shape and (res.field.dx, res.field.dy) == (field.dx, field.dy)
    assert res.diagnostics["n_holes"] == 0.0
    assert res.diagnostics["newton_max_residual_mm"] <= A2_NEWTON_TOL_MM


@pytest.fixture(scope="module")
def strong():
    """AL100200G S1 filled to 85 mm (cos² roll-off) at λ = 0.532 µm on a 256² grid."""
    cfg = OP["a2_vs_traced"]
    lens = _Lens(cfg["part"], cfg["surface"], cfg["lambda_um"])
    radius = 0.5 * cfg["fill_diameter_mm"]
    taper = 0.1 * radius
    d = 2.0 * 1.25 * (radius + taper) / GRID_N_PREVIEW
    x, y = _grid(GRID_N_PREVIEW, d)
    edge = np.clip((np.hypot(x, y) - radius) / taper, 0.0, 1.0)
    field = _field(np.cos(0.5 * np.pi * edge) ** 2, d, lens.n1, lens.frame, wl_um=lens.wl_um)
    pilot = pilot_from_waist((radius, radius), (0.0, 0.0), 0.0, lens.n1, lens.wl_um, lens.frame)
    return lens, field, pilot, radius, lens.operator()(field, pilot)


def test_strong_asphere_matches_the_traced_oracle(strong):
    """AL100200G S1 at 85 mm: a2 within λ/20 RMS of the exact traced wavefront (K1, plan l.96)."""
    lens, _, _, radius, res = strong
    x, y, total = _total(res.field)
    r = np.hypot(x, y)
    inside = r <= _land(lens.surface, lens.n1, lens.n2, np.array(radius))[0]
    assert np.all(np.abs(res.field.u[inside]) > 0.0)
    phi, _ = _oracle_phase(lens.surface, lens.n1, lens.n2, lens.wl_um, r[inside])
    err = np.angle(total[inside] * np.exp(-1j * phi))
    assert _rms_waves(err, np.abs(total[inside]) ** 2) <= OP["a2_vs_traced"]["tol_rms_waves"]


def test_strong_asphere_amplitude_is_the_inverse_root_jacobian(strong):
    """|u_out(r)| = |u_in(h)|·|det J|^(−1/2), det J = (x/h)·dx/dh for the radial map h → x."""
    lens, _, _, radius, res = strong
    x, y, _ = _total(res.field)
    r = np.hypot(x, y)
    pick = (r > 1.0) & (r < 0.9 * radius)
    _, h = _oracle_phase(lens.surface, lens.n1, lens.n2, lens.wl_um, r[pick])
    slope = (
        _land(lens.surface, lens.n1, lens.n2, h + ORACLE_FD_MM)[0]
        - _land(lens.surface, lens.n1, lens.n2, h - ORACLE_FD_MM)[0]
    ) / (2.0 * ORACLE_FD_MM)
    expected = (r[pick] / h * slope) ** -0.5  # input amplitude is 1 inside the fill radius
    np.testing.assert_allclose(np.abs(res.field.u[pick]), expected, rtol=AMP_TOL_REL)


def test_d14_output_plane_and_converging_reference(strong):
    """Single surface: output on the S1 tangent plane (s = 0) in the glass, converging exact sphere (D18)."""
    lens, field, _, _, res = strong
    assert abs(res.field.s_mm) <= A2_NEWTON_TOL_MM and abs(res.pilot.s_mm) <= A2_NEWTON_TOL_MM
    assert res.field.n == lens.n2 and res.pilot.n == lens.n2
    assert res.field.representation == "sphere_exact"
    rx, ry = res.field.ref_R
    assert rx == ry < 0.0  # converging: centre downstream at s − R
    np.testing.assert_allclose(np.asarray(res.field.frame.matrix), np.asarray(field.frame.matrix), atol=1e-12)


def test_energy_is_conserved(strong):
    """Σ|u|²·dx·dy is unchanged by the map (the aperture at 50 mm is outside the 46.75 mm fill)."""
    _, field, _, _, res = strong
    ratio = total_power(res.field) / total_power(field)
    assert abs(ratio - 1.0) <= ENERGY_TOL_REL
    assert res.diagnostics["energy_ratio"] == pytest.approx(ratio, rel=1e-6)


def test_jacobian_seed_only_changes_the_newton_start(strong):
    """RC-3: a seed (even a poor one) gives the same field as the self-seeded operator."""
    lens, field, pilot, _, res = strong
    seeded = lens.operator(jacobian_seed=lambda i: np.eye(4))(field, pilot)
    np.testing.assert_allclose(seeded.field.u, res.field.u, rtol=0, atol=1e-5)
    assert seeded.diagnostics["n_holes"] == res.diagnostics["n_holes"] == 0.0


@pytest.mark.parametrize("rep", ["sphere_exact", "sphere_quad"])
def test_point_source_is_collimated_by_an_ideal_lens(rep):
    """Input rays follow the input reference: a point source 100 mm before an f = 100 mm lens leaves
    collimated, so 50 mm later (element mode) the map is the identity and the wavefront is flat."""
    f_mm = 100.0
    system = zt.build_system([std(0, INF), zt.paraxial_surface(1, f_mm, 50.0), std(2, 10.0), std(3)])
    glass = FakeGlass((1.0,) * 4)
    chief = _chief(system, glass, 1, IDENTITY_FRAME)
    pilot = pilot_from_waist((0.02, 0.02), (-f_mm, -f_mm), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    d = 0.05
    x, y = _grid(128, d)
    w = 1.0
    amp = np.exp(-(x * x + y * y) / (w * w))
    if rep == "sphere_exact":
        field = _field(amp, d, 1.0, IDENTITY_FRAME, rep=rep, ref_R=(f_mm, f_mm))
    else:
        field = _field(amp, d, 1.0, IDENTITY_FRAME, rep=rep, ref_Q=pilot.Q)
    res = build_operator(system, glass, chief, 1, WL_UM, end_surface_index=2)(field, pilot)
    assert res.field.s_mm == pytest.approx(50.0, abs=1e-12)
    _, _, total = _total(res.field)
    np.testing.assert_allclose(np.abs(total), amp, rtol=0, atol=AMP_TOL_REL)
    lit = amp > 1e-2
    # the ideal lens leaves the sphere − paraboloid difference k0·r⁴/(8R³) (≤ 5e-3 waves at r = 2 mm)
    assert _rms_waves(np.angle(total)[lit], (amp**2)[lit]) <= 2e-3


def test_element_mode_matches_surface_by_surface_with_asm():
    """LA1131 S1..S2 in one operator equals S1, ASM through the glass, S2; the interior section at
    the centre (s = 2.67 mm) equals S1 + ASM to that plane (RC-1 alternative 2). The S1 output is a
    converging ``sphere_exact`` field; it is handed to ASM as a ``plane`` field, sampled finely enough."""
    lens = _Lens("LA1131", 1, WL_UM)
    field, pilot = lens.gaussian(0.25, 256, 1.0)
    t = lens.system.surfaces[1].thickness
    asm = _entry("propagator.asm")
    medium = Medium(lens.n2, "N-BK7")

    s1 = lens.operator()(field, pilot)
    assert s1.field.representation == "sphere_exact"
    as_plane = _field(_total(s1.field)[2], s1.field.dx, s1.field.n, s1.field.frame, wl_um=WL_UM)
    mid = asm(as_plane, s1.pilot, 0.5 * t, medium)
    ref_mid = _total(mid.field)[2]
    inner = lens.operator(end_surface_index=2, out_s_mm=0.5 * t)(field, pilot)
    assert inner.field.s_mm == pytest.approx(0.5 * t, abs=1e-12) and inner.field.n == lens.n2
    tot = _total(inner.field)[2]
    assert _rms_waves(np.angle(tot * np.conj(ref_mid)), np.abs(ref_mid) ** 2) <= OP["weak_surface"]["tol_rms_waves"]

    end = asm(as_plane, s1.pilot, t, medium)
    chained = build_operator(lens.system, lens.glass, lens.chief, 2, WL_UM)(end.field, end.pilot)
    element = lens.operator(end_surface_index=2)(field, pilot)
    assert element.field.s_mm == pytest.approx(t, abs=1e-12) and element.field.n == 1.0
    a, b = _total(chained.field)[2], _total(element.field)[2]
    assert _rms_waves(np.angle(b * np.conj(a)), np.abs(a) ** 2) <= OP["weak_surface"]["tol_rms_waves"]
    np.testing.assert_allclose(np.abs(b), np.abs(a), rtol=0, atol=1e-2)
    np.testing.assert_allclose(element.pilot.s_waist_mm, chained.pilot.s_waist_mm, rtol=1e-6)


def test_fold_mirror_keeps_a_flat_wavefront_in_a_right_handed_frame():
    """Flat mirror tilted 45° (COORDBRK): output z along the reflected chief ray, right-handed axes,
    unit amplitude map and a flat phase."""
    cb = zt.make_surface(1, "COORDBRK", parm=((1, 0.0), (2, 0.0), (3, 45.0), (4, 0.0), (5, 0.0), (6, 0.0)))
    mirror = std(2, -20.0, is_mirror=True)
    system = zt.build_system([std(0, INF), cb, mirror, std(3)])
    glass = FakeGlass((1.0,) * 4)
    chief = _chief(system, glass, 1, IDENTITY_FRAME)
    x, y = _grid(64, 0.1)
    amp = np.exp(-((x - 0.5) ** 2 + y * y) / 1.0)
    field = _field(amp, 0.1, 1.0, IDENTITY_FRAME)
    pilot = pilot_from_waist((1.0, 1.0), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    res = build_operator(system, glass, chief, 2, WL_UM)(field, pilot)
    m = np.asarray(res.field.frame.matrix)
    np.testing.assert_allclose(m[:3, 2], chief.dir[2, 0], atol=1e-12)
    assert np.linalg.det(m[:3, :3]) == pytest.approx(1.0, abs=1e-12)
    u = res.field.u.astype(np.complex128)
    # lead mirror rule: x′ = reflect(x) = x here (x lies in the mirror plane), so the x offset is kept
    assert np.max(np.abs(np.abs(u) - amp)) <= AMP_TOL_REL
    assert _rms_waves(np.angle(u)[amp > 1e-2], (amp**2)[amp > 1e-2]) <= PHASE_TOL_WAVES
    assert res.field.representation == "plane"


# --- holes and apertures ---------------------------------------------------------------------------


def _single(surface, media):
    system = zt.build_system([std(0, INF), surface, std(2, 10.0), std(3)])
    glass = FakeGlass(media)
    return system, glass, _chief(system, glass, 1, IDENTITY_FRAME)


@pytest.mark.parametrize(
    ("tilt_deg", "curv"),
    [(45.0, 0.0), (0.0, -1.0 / 1000.0), (5.0, -1.0 / 1000.0)],
    ids=["flat_fold45", "concave_axial", "concave_tilt5"],
)
def test_mirror_output_frame_and_orientation_match_a1(tilt_deg, curv):
    """Lead rule (mirror basis, shared with a1 and parabasal): x′ = x − 2(x·N)N, z′ = outgoing chief,
    y′ = z′ × x′. a1 and a2 give the same output frame, the same array orientation (a1 flips the array
    along y) and, on these weak mirrors, the same field. An off-centre elliptical beam exposes any flip."""
    cb = zt.make_surface(1, "COORDBRK", parm=((1, 0.0), (2, 0.0), (3, tilt_deg), (4, 0.0), (5, 0.0), (6, 0.0)))
    system = zt.build_system([std(0, INF), cb, std(2, -20.0, curv=curv, is_mirror=True), std(3)])
    glass = FakeGlass((1.0,) * 4)
    chief = _chief(system, glass, 1, IDENTITY_FRAME)
    d = 0.05
    x, y = _grid(128, d)
    x0, y0 = 0.6, -0.9
    amp = np.exp(-((x - x0) ** 2) / 1.0 - (y - y0) ** 2 / 0.5)
    field = _field(amp, d, 1.0, IDENTITY_FRAME)
    pilot = pilot_from_waist((1.0, 1.0), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)

    a2 = build_operator(system, glass, chief, 2, WL_UM)(field, pilot)
    a1 = _entry("surface_op.thin")(system, glass, chief, 2, WL_UM)(field, pilot)

    m1, m2 = np.asarray(a1.field.frame.matrix), np.asarray(a2.field.frame.matrix)
    np.testing.assert_allclose(m2, m1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(m2[:3, 2], chief.dir[2, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(m2[:3, 1], np.cross(m2[:3, 2], m2[:3, 0]), rtol=0, atol=1e-12)
    # the input x axis lies in the mirror plane for a tilt about x, so x′ = x and y′ is flipped
    np.testing.assert_allclose(m2[:3, 0], (1.0, 0.0, 0.0), rtol=0, atol=1e-12)

    i2 = np.abs(a2.field.u.astype(np.complex128)) ** 2
    yc = float(np.sum(i2 * y) / np.sum(i2))
    assert yc == pytest.approx(-y0, abs=2 * d)  # y′ = −reflect(y): the beam centre lands at y′ = −y0
    np.testing.assert_allclose(np.abs(a2.field.u), np.abs(a1.field.u), rtol=0, atol=2e-3)
    t1 = _total(a1.field)[2]
    t2 = _total(a2.field)[2]
    assert _rms_waves(np.angle(t2 * np.conj(t1)), np.abs(t1) ** 2) <= OP["weak_surface"]["tol_rms_waves"]


def test_missed_rays_leave_holes():
    """Air → glass hemisphere R = 5 mm under a 12 mm window: rays from h ≥ 5 mm miss. The rim rays are
    stretched out to the landing radius of the grazing ray (about 10.5 mm); beyond it are holes."""
    surface = std(1, 10.0, curv=1.0 / 5.0, glass_name="G")
    system, glass, chief = _single(surface, (1.0, N_GLASS, 1.0, 1.0))
    d = 0.1875
    x, y = _grid(128, d)
    field = _field(np.ones_like(x), d, 1.0, IDENTITY_FRAME)
    pilot = pilot_from_waist((12.0, 12.0), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    res = build_operator(system, glass, chief, 1, WL_UM, n_rays=64)(field, pilot)
    u = res.field.u
    assert np.all(np.isfinite(u))
    assert res.diagnostics["n_holes"] > 0
    r = np.hypot(x, y)
    r_rim = _land(surface, 1.0, N_GLASS, np.array(5.0 - 1e-9))[0]
    assert np.all(u[r > r_rim + 2 * d] == 0.0)
    r_lit = _land(surface, 1.0, N_GLASS, np.array(4.9))[0]  # continuation reaches the stretched rim
    assert np.all(np.abs(u[r < r_lit]) > 0.0)


def test_tir_rays_leave_holes():
    """Glass → air through a convex R = 10 mm sphere: rays with h/R > 1/n are totally reflected."""
    system, glass, chief = _single(std(1, 10.0, curv=-1.0 / 10.0), (N_GLASS, 1.0, 1.0, 1.0))
    x, y = _grid(128, 0.07)
    field = _field(np.ones_like(x), 0.07, N_GLASS, IDENTITY_FRAME)
    pilot = pilot_from_waist((4.0, 4.0), (0.0, 0.0), 0.0, N_GLASS, WL_UM, IDENTITY_FRAME)
    res = build_operator(system, glass, chief, 1, WL_UM, n_rays=64)(field, pilot)
    assert res.diagnostics["n_holes"] > 0
    lit = np.abs(res.field.u) > 0.0
    r = np.hypot(x, y)
    assert np.all(lit[r < 4.0]) and not np.any(lit[r > 8.0])


def test_aperture_vignettes_with_an_antialiased_edge():
    """D20: an explicit 2 mm aperture clips the field with a soft edge one pixel wide; no hard holes."""
    ap = zt.Aperture("circ", 0.0, 2.0, 2.0, 0.0, 0.0, False)
    system, glass, chief = _single(std(1, 10.0, curv=0.02, glass_name="G", apertures=(ap,)), (1.0, N_GLASS, 1.0, 1.0))
    d = 0.05
    x, y = _grid(128, d)
    field = _field(np.ones_like(x), d, 1.0, IDENTITY_FRAME)
    pilot = pilot_from_waist((3.0, 3.0), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    res = build_operator(system, glass, chief, 1, WL_UM)(field, pilot)
    a = np.abs(res.field.u)
    r = np.hypot(x, y)
    assert res.diagnostics["n_holes"] == 0.0
    assert np.all(a[r > 2.0 + 2 * d] == 0.0)
    assert np.all(a[r < 2.0 - 2 * d] > 0.9)
    edge = a[(r > 2.0 - 0.3 * d) & (r < 2.0 + 0.3 * d)]
    assert edge.size and np.all((edge > 0.05) & (edge < 0.95))


# --- validation ---------------------------------------------------------------------------------------


def test_bad_spans_and_out_s_raise():
    lens = _Lens("LA1131", 1, WL_UM)
    t = lens.system.surfaces[1].thickness
    with pytest.raises(ValueError, match="span"):
        build_operator(lens.system, lens.glass, lens.chief, 2, WL_UM, end_surface_index=1)
    with pytest.raises(ValueError, match="span"):
        build_operator(lens.system, lens.glass, lens.chief, 0, WL_UM)
    with pytest.raises(ValueError, match="out_s_mm"):
        lens.operator(end_surface_index=2, out_s_mm=t + 0.1)
    with pytest.raises(ValueError, match="out_s_mm"):
        lens.operator(out_s_mm=-0.1)
    with pytest.raises(ValueError, match="n_rays"):
        lens.operator(n_rays=2)
    late = _chief(lens.system, lens.glass, 2, _entry("surface_frames")(lens.system)[2])
    with pytest.raises(ValueError, match="chief"):
        build_operator(lens.system, lens.glass, late, 1, WL_UM)


def test_inputs_are_checked():
    lens = _Lens("LA1131", 1, WL_UM)
    field, pilot = lens.gaussian(1.0, 32, 4.0)
    op = lens.operator()
    with pytest.raises(ValueError, match="index"):
        op(_field(field.u, field.dx, lens.n2, lens.frame), pilot)
    with pytest.raises(ValueError, match="pupil_dc"):
        op(_field(field.u, 0.01, lens.n1, lens.frame, rep="pupil_dc", ref_R=(-50.0, -50.0)), pilot)
    off = PilotState(pilot.Q, 1.0, pilot.n, pilot.wl0_um, pilot.frame)
    with pytest.raises(ValueError, match="plane"):
        op(field, off)
