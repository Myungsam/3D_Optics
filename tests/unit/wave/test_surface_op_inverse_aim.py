"""a2 inverse-aimed ray-OPD operator (wave/surface_op/inverse_aim.py; plan §2.3(a) a2, RC-1 alt. 2, RC-3, D14, D18-D20).

Oracles are written here: a meridional vector-Snell trace of a collimated beam carried back to the
output tangent plane (strong asphere), the thin element ``exp(+i·k0·(n′ − n)·sag)`` (weak sphere), the
PARAXIAL operator (``exp(+i·k0·r²/(2f))``), point sources collimated by an ideal lens, a flat fold
mirror, and surface-by-surface chaining with the ASM propagator for element mode.
"""

from __future__ import annotations

import importlib
import math
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from optray.contracts import zmx_types as zt
from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME, Frame, RayBundle
from optray.contracts.wave_types import (
    A2_GRID,
    A2_NEWTON_TOL_MM,
    ENERGY_LOSS_WARN_REL,
    GRID_N_DEFAULT,
    GRID_N_PREVIEW,
    NYQUIST_GRADIENT_LIMIT,
    Field,
    Medium,
    PilotState,
    SurfaceOperator,
    pilot_from_waist,
    sphere_exact_phase,
)
from optray.trace.tracer import trace
from optray.wave import fft as wfft
from optray.wave.metrics import total_power
from optray.wave.surface_op import inverse_aim
from optray.wave.surface_op.inverse_aim import build_operator

_DATA = Path(__file__).resolve().parents[2] / "data"
OP = tomllib.loads((_DATA / "ac_constants.toml").read_text(encoding="utf-8"))["operator"]

INF = math.inf
WL_UM = 0.5875618
N_GLASS = 1.5168  # any fixed n > 1 serves the synthetic cases
# numerics-only tolerances (no AC key): the exact-geometry cases leave only spline and Newton residue,
# measured <= 1e-5 waves, <= 2e-5 relative energy and <= 3e-6 relative amplitude (I3 R2 oracle)
PHASE_TOL_WAVES = 1e-3
ENERGY_TOL_REL = 1e-4
AMP_TOL_REL = 1e-3
ORACLE_FD_MM = 1e-6
ORACLE_ITER = 50
ORACLE_TOL_MM = 1e-13  # oracle sag-intersection and landing Newton
FRAME_TOL = 1e-9  # output frame axes vs the chief ray / an independently built frame
PILOT_TOL_REL = 1e-6  # pilot waist positions and diagnostics copied from the same arrays
SEED_TOL = 1e-5  # field difference caused by a different Newton start (converged to A2_NEWTON_TOL_MM)
POINT_SOURCE_TOL_WAVES = 2e-3  # sphere − paraboloid of the ideal lens, k0·r⁴/(8R³) <= 5e-3 waves at r = 2 mm
CHAIN_AMP_TOL = 1e-2  # element vs surface-by-surface amplitude: ASM sampling of the glass gap
RATIO_TOL_REL = 1e-3  # nyquist_ratio of an exactly linear envelope phase (complex64 round-off)
THETA_TOL_RAD = 1e-6  # theta_max of an exact identity map
MIN_RAYS_OVERRIDE = 8  # an explicit n_rays, unlike either tier
COSINE_FD_TOL = 1e-7  # central difference (h = 1e-5 mm) of the reference phase vs the analytic cosines
MIRROR_AMP_TOL = 2e-3  # a1 (no remap, no |det J|) vs a2 on the weak R = 1000 mm mirror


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


def _frame_axes(ex, ey, ez, origin) -> Frame:
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = ex, ey, ez, origin
    return Frame(tuple(tuple(float(v) for v in row) for row in m))  # type: ignore[arg-type]


def _codes(res) -> list[str]:
    return [code for code, _ in res.warnings]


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

    def gaussian(self, w, n_grid, half_width, frame=None):
        frame = frame or self.frame
        d = 2.0 * half_width / n_grid
        x, y = _grid(n_grid, d)
        field = _field(np.exp(-(x * x + y * y) / (w * w)), d, self.n1, frame, wl_um=self.wl_um)
        return field, pilot_from_waist((w, w), (0.0, 0.0), 0.0, self.n1, self.wl_um, frame)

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
        if np.max(np.abs(step), initial=0.0) <= ORACLE_TOL_MM:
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
    np.testing.assert_allclose(a, scale * gx, rtol=0, atol=COSINE_FD_TOL)
    np.testing.assert_allclose(b, scale * gy, rtol=0, atol=COSINE_FD_TOL)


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
    np.testing.assert_allclose(ray.field.ref_R, (-waist, -waist), rtol=PILOT_TOL_REL)
    np.testing.assert_allclose(ray.pilot.s_waist_mm, (waist, waist), rtol=PILOT_TOL_REL)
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
    np.testing.assert_allclose(np.asarray(res.field.frame.matrix), np.asarray(field.frame.matrix), atol=FRAME_TOL)


def test_energy_is_conserved(strong):
    """Σ|u|²·dx·dy is unchanged by the map (the aperture at 50 mm is outside the 46.75 mm fill)."""
    _, field, _, _, res = strong
    ratio = total_power(res.field) / total_power(field)
    assert abs(ratio - 1.0) <= ENERGY_TOL_REL
    assert res.diagnostics["energy_ratio"] == pytest.approx(ratio, rel=PILOT_TOL_REL)
    assert "energy_loss" not in _codes(res)


def test_jacobian_seed_only_changes_the_newton_start(strong):
    """RC-3: a seed (even a poor one) gives the same field as the self-seeded operator."""
    lens, field, pilot, _, res = strong
    seeded = lens.operator(jacobian_seed=lambda i: np.eye(4))(field, pilot)
    np.testing.assert_allclose(seeded.field.u, res.field.u, rtol=0, atol=SEED_TOL)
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
    assert res.field.s_mm == pytest.approx(50.0, abs=A2_NEWTON_TOL_MM)
    _, _, total = _total(res.field)
    np.testing.assert_allclose(np.abs(total), amp, rtol=0, atol=AMP_TOL_REL)
    lit = amp > 1e-2
    # the ideal lens leaves the sphere − paraboloid difference k0·r⁴/(8R³) (≤ 5e-3 waves at r = 2 mm)
    assert _rms_waves(np.angle(total)[lit], (amp**2)[lit]) <= POINT_SOURCE_TOL_WAVES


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
    assert inner.field.s_mm == pytest.approx(0.5 * t, abs=A2_NEWTON_TOL_MM) and inner.field.n == lens.n2
    tot = _total(inner.field)[2]
    assert _rms_waves(np.angle(tot * np.conj(ref_mid)), np.abs(ref_mid) ** 2) <= OP["weak_surface"]["tol_rms_waves"]

    end = asm(as_plane, s1.pilot, t, medium)
    chained = build_operator(lens.system, lens.glass, lens.chief, 2, WL_UM)(end.field, end.pilot)
    element = lens.operator(end_surface_index=2)(field, pilot)
    assert element.field.s_mm == pytest.approx(t, abs=A2_NEWTON_TOL_MM) and element.field.n == 1.0
    a, b = _total(chained.field)[2], _total(element.field)[2]
    assert _rms_waves(np.angle(b * np.conj(a)), np.abs(a) ** 2) <= OP["weak_surface"]["tol_rms_waves"]
    np.testing.assert_allclose(np.abs(b), np.abs(a), rtol=0, atol=CHAIN_AMP_TOL)
    np.testing.assert_allclose(element.pilot.s_waist_mm, chained.pilot.s_waist_mm, rtol=PILOT_TOL_REL)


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
    np.testing.assert_allclose(m[:3, 2], chief.dir[2, 0], atol=FRAME_TOL)
    assert np.linalg.det(m[:3, :3]) == pytest.approx(1.0, abs=FRAME_TOL)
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
    np.testing.assert_allclose(m2, m1, rtol=0, atol=FRAME_TOL)
    np.testing.assert_allclose(m2[:3, 2], chief.dir[2, 0], rtol=0, atol=FRAME_TOL)
    np.testing.assert_allclose(m2[:3, 1], np.cross(m2[:3, 2], m2[:3, 0]), rtol=0, atol=FRAME_TOL)
    # the input x axis lies in the mirror plane for a tilt about x, so x′ = x and y′ is flipped
    np.testing.assert_allclose(m2[:3, 0], (1.0, 0.0, 0.0), rtol=0, atol=FRAME_TOL)

    i2 = np.abs(a2.field.u.astype(np.complex128)) ** 2
    yc = float(np.sum(i2 * y) / np.sum(i2))
    assert yc == pytest.approx(-y0, abs=2 * d)  # y′ = −reflect(y): the beam centre lands at y′ = −y0
    np.testing.assert_allclose(np.abs(a2.field.u), np.abs(a1.field.u), rtol=0, atol=MIRROR_AMP_TOL)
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


# --- off-axis chief rays (I3 R2 M3, L7) -----------------------------------------------------------

OBLIQUE_DEG = 10.0
OBLIQUE_HIT_MM = 15.0  # chief hit height on AL100200G S1 (local z = 1.085 mm, off the vertex)
OUT_STEP_MM = 0.5
OFF_AXIS_FILL_MM = 30.0
OFF_AXIS_GRID = 128
ORACLE_STRIDE = 4  # compare the oracle on every 4th output pixel per axis
ORACLE_FILL_FRACTION = 0.95  # inside the flat part of the fill (the cos² taper starts at 1.0)
AMP_FILL_FRACTION = 0.9
LIT_AMP = 0.5  # output pixels compared with the oracle: well inside the lit core


def _sag3(surface, x, y):
    """(z, ∂z/∂x, ∂z/∂y) of the in-test meridional sag ``_sag`` (rotationally symmetric)."""
    r = np.hypot(x, y)
    z, slope = _sag(surface, r)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(r > 0.0, slope / r, 0.0)
    return z, g * x, g * y


def _oblique(lens, theta_deg, y_hit):
    """Input frame (origin = chief hit at local (0, y_hit), z = chief, x = surface x) and the chief ray."""
    m = np.asarray(lens.frame.matrix)
    rot, origin = m[:3, :3], m[:3, 3]
    t = math.radians(theta_deg)
    d = rot @ np.array([0.0, math.sin(t), math.cos(t)])
    hit = origin + rot @ np.array([0.0, y_hit, float(_sag(lens.surface, np.array(abs(y_hit)))[0])])
    frame = _frame_axes(rot[:, 0], np.cross(d, rot[:, 0]), d, hit)
    bundle = RayBundle(pos=(hit - d)[None, :], dir=d[None, :], wl_um=lens.wl_um, surface_index=lens.index)
    return frame, trace(lens.system, bundle, lens.glass, start_surface=lens.index)


def _refract_land(lens, start, d, out_origin, out_dir):
    """Exact 3-D oracle: rays (start, d) meet the surface (sag Newton), refract (vector Snell) and go on
    to the plane through ``out_origin`` normal to ``out_dir``; returns (landing point, OPL)."""
    m = np.asarray(lens.frame.matrix)
    rot, org = m[:3, :3], m[:3, 3]
    pl, dl = (start - org) @ rot, d @ rot
    t = -pl[:, 2] / dl[:, 2]
    for _ in range(ORACLE_ITER):
        z, gx, gy = _sag3(lens.surface, pl[:, 0] + t * dl[:, 0], pl[:, 1] + t * dl[:, 1])
        dt = (pl[:, 2] + t * dl[:, 2] - z) / (dl[:, 2] - gx * dl[:, 0] - gy * dl[:, 1])
        t = t - dt
        if np.max(np.abs(dt)) <= ORACLE_TOL_MM:
            break
    hit = pl + t[:, None] * dl
    _, gx, gy = _sag3(lens.surface, hit[:, 0], hit[:, 1])
    nrm = np.stack([-gx, -gy, np.ones_like(gx)], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    mu = lens.n1 / lens.n2
    ci = np.sum(dl * nrm, axis=1)
    d2 = mu * dl + (np.sqrt(1.0 - mu * mu * (1.0 - ci * ci)) - mu * ci)[:, None] * nrm
    hit_g, d2_g = hit @ rot.T + org, d2 @ rot.T
    t2 = -((hit_g - out_origin) @ out_dir) / (d2_g @ out_dir)
    return hit_g + t2[:, None] * d2_g, lens.n1 * t + lens.n2 * t2


def test_off_axis_chief_matches_an_exact_3d_oracle():
    """AL100200G S1, chief at 10° hitting y = 15 mm, filled to r = 30 mm (128², default ray grid). Output
    frame: origin at the hit, z = Snell-refracted chief, x = Rodrigues-carried input x. Phase within
    PHASE_TOL_WAVES and amplitude |det J|^(−1/2) within AMP_TOL_REL of an exact 3-D trace with Newton
    landing inversion (independent of the project geometry)."""
    lens = _Lens("AL100200G", 1, OP["a2_vs_traced"]["lambda_um"])
    frame, chief = _oblique(lens, OBLIQUE_DEG, OBLIQUE_HIT_MM)
    fin = np.asarray(frame.matrix)
    o, ex, ey, d_in = fin[:3, 3], fin[:3, 0], fin[:3, 1], fin[:3, 2]
    taper = 0.1 * OFF_AXIS_FILL_MM
    d = 2.0 * 1.25 * (OFF_AXIS_FILL_MM + taper) / OFF_AXIS_GRID
    x, y = _grid(OFF_AXIS_GRID, d)
    edge = np.clip((np.hypot(x, y) - OFF_AXIS_FILL_MM) / taper, 0.0, 1.0)
    field = _field(np.cos(0.5 * np.pi * edge) ** 2, d, lens.n1, frame, wl_um=lens.wl_um)
    pilot = pilot_from_waist((OFF_AXIS_FILL_MM,) * 2, (0.0, 0.0), 0.0, lens.n1, lens.wl_um, frame)
    res = lens.operator()(field, pilot)

    m = np.asarray(res.field.frame.matrix)
    d_out = chief.dir[1, 0]
    axis = np.cross(d_in, d_out)
    sin_a, cos_a = np.linalg.norm(axis), d_in @ d_out
    k = axis / sin_a
    ex_out = ex * cos_a + np.cross(k, ex) * sin_a + k * (k @ ex) * (1.0 - cos_a)
    np.testing.assert_allclose(m[:3, 3], o, rtol=0, atol=FRAME_TOL)
    np.testing.assert_allclose(m[:3, 2], d_out, rtol=0, atol=FRAME_TOL)
    np.testing.assert_allclose(m[:3, 0], ex_out, rtol=0, atol=FRAME_TOL)

    _, _, total = _total(res.field)
    u = res.field.u.astype(np.complex128)
    sub = np.zeros(u.shape, dtype=bool)
    sub[::ORACLE_STRIDE, ::ORACLE_STRIDE] = True
    sel = sub & (np.abs(u) > LIT_AMP)
    target = np.stack([x[sel], y[sel]], axis=1)

    def land(xy):
        start = o + xy[:, :1] * ex + xy[:, 1:] * ey
        q, opl = _refract_land(lens, start, np.broadcast_to(d_in, start.shape), o, d_out)
        return np.stack([(q - o) @ m[:3, 0], (q - o) @ m[:3, 1]], axis=1), opl

    def jac(xy):
        h = ORACLE_FD_MM
        cols = [(land(xy + e)[0] - land(xy - e)[0]) / (2.0 * h) for e in (np.array([h, 0.0]), np.array([0.0, h]))]
        return np.stack(cols, axis=2)

    xi = target.copy()
    for _ in range(ORACLE_ITER):
        step = np.linalg.solve(jac(xi), (land(xi)[0] - target)[..., None])[..., 0]
        xi -= step
        if np.max(np.abs(step)) <= ORACLE_TOL_MM:
            break
    q, opl = land(xi)
    assert np.max(np.abs(q - target)) <= A2_NEWTON_TOL_MM
    r_in = np.hypot(xi[:, 0], xi[:, 1])
    keep = r_in <= ORACLE_FILL_FRACTION * OFF_AXIS_FILL_MM
    err = np.angle(total[sel][keep] * np.exp(1j * res.field.k0_per_mm * opl[keep]))
    assert _rms_waves(err, np.abs(total[sel][keep]) ** 2) <= PHASE_TOL_WAVES
    inner = r_in <= AMP_FILL_FRACTION * OFF_AXIS_FILL_MM
    expected = np.abs(np.linalg.det(jac(xi[inner]))) ** -0.5
    np.testing.assert_allclose(np.abs(u[sel][inner]), expected, rtol=AMP_TOL_REL)


def test_out_s_follows_the_call_time_chief_path():
    """M3 (I3 R2): AL100200G, chief at 10 deg hitting S1 at y = 15 mm (local z 1.085 mm) with the field
    labelled s = 0. The call-time rule (s = field.s_mm + sum of chief segments) picks the last surface:
    a plane 0.5 mm past the S2 hit (span S1..S3) is in air (S2 refracts, n = 1), one 0.5 mm after the
    S1 hit is in the glass, and the same plane past S2 with the span ending at S2 is outside the span
    (the factory accepts it within the off-vertex slack; the call raises)."""
    lens = _Lens("AL100200G", 1, OP["a2_vs_traced"]["lambda_um"])
    frame, chief = _oblique(lens, OBLIQUE_DEG, OBLIQUE_HIT_MM)
    seg = float((chief.pos[2, 0] - chief.pos[1, 0]) @ chief.dir[1, 0])
    field, pilot = lens.gaussian(1.0, 32, 4.0, frame)

    def at(out_s, end):
        return lens.operator(end_surface_index=end, out_s_mm=out_s, n_rays=16)

    after = at(seg + OUT_STEP_MM, 3)(field, pilot)
    m = np.asarray(after.field.frame.matrix)
    assert after.field.n == lens.media[2] == after.pilot.n
    assert after.field.s_mm == pytest.approx(seg + OUT_STEP_MM, abs=A2_NEWTON_TOL_MM)
    np.testing.assert_allclose(m[:3, 2], chief.dir[2, 0], rtol=0, atol=FRAME_TOL)
    np.testing.assert_allclose(m[:3, 3], chief.pos[2, 0] + OUT_STEP_MM * chief.dir[2, 0], rtol=0, atol=FRAME_TOL)

    inside = at(OUT_STEP_MM, 2)(field, pilot)
    assert inside.field.n == lens.media[1]
    np.testing.assert_allclose(np.asarray(inside.field.frame.matrix)[:3, 2], chief.dir[1, 0], rtol=0, atol=FRAME_TOL)

    beyond = at(seg + OUT_STEP_MM, 2)
    with pytest.raises(ValueError, match="out_s_mm"):
        beyond(field, pilot)


# --- diagnostics and warnings (I3 R2 M4, M5, L7) ----------------------------------------------------


def test_map_loss_out_of_the_window_warns_energy_loss():
    """M4: a diverging element (c = −0.1, n = 1.5, 10 mm) spreads a w = 2.5 mm beam past the ±4 mm
    output window; the lost power is reported (energy_ratio) and warned (energy_loss)."""
    system = zt.build_system([std(0, INF), std(1, 10.0, curv=-0.1, glass_name="G"), std(2, 10.0), std(3)])
    glass = FakeGlass((1.0, 1.5, 1.0, 1.0))
    chief = _chief(system, glass, 1, IDENTITY_FRAME)
    d, w = 0.125, 2.5
    x, y = _grid(64, d)
    field = _field(np.exp(-(x * x + y * y) / (w * w)), d, 1.0, IDENTITY_FRAME)
    pilot = pilot_from_waist((w, w), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    res = build_operator(system, glass, chief, 1, WL_UM, end_surface_index=2, n_rays=32)(field, pilot)
    assert 1.0 - res.diagnostics["energy_ratio"] > ENERGY_LOSS_WARN_REL
    assert "energy_loss" in _codes(res)


@pytest.mark.parametrize(("centre_mm", "end"), [(2.0, 1), (2.0, 2), (10.0, 1)], ids=["partial", "element", "blocked"])
def test_chief_blocked_by_an_aperture_is_accepted_with_a_warning(centre_mm, end):
    """M4: the chief ray misses a decentred 1 mm aperture. The operator is still built (central
    obscurations need a blocked chief) and traces without the aperture; the light through the aperture
    survives, and an energy_loss warning names the blocked chief. A beam that is blocked entirely
    (aperture outside the window) gives a zero field and the same warning."""
    ap = zt.Aperture("circ", 0.0, 1.0, 1.0, centre_mm, 0.0, False)
    system = zt.build_system(
        [std(0, INF), std(1, 5.0, curv=0.02, glass_name="G", apertures=(ap,)), std(2, 10.0), std(3)]
    )
    glass = FakeGlass((1.0, N_GLASS, 1.0, 1.0))
    chief = _chief(system, glass, 1, IDENTITY_FRAME)
    assert not chief.valid[0]
    d, w = 0.05, 1.5
    x, y = _grid(128, d)
    field = _field(np.exp(-(x * x + y * y) / (w * w)), d, 1.0, IDENTITY_FRAME)
    pilot = pilot_from_waist((w, w), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    res = build_operator(system, glass, chief, 1, WL_UM, end_surface_index=end, n_rays=32)(field, pilot)
    assert "energy_loss" in _codes(res)
    lit = np.abs(res.field.u) > 0.0
    if centre_mm < x.max():
        assert lit.any() and not lit[np.hypot(x, y) < 0.5].any()
    else:
        assert not lit.any() and res.diagnostics["energy_ratio"] == 0.0


def test_nyquist_ratio_counts_the_input_envelope_phase():
    """M5: a flat air–air surface leaves the residual D = 0, but an input envelope tilted by 2 rad per
    pixel (diagonal) stays in the output: nyquist_ratio = 2/(π/2) (vector norm of the full phase step)
    and a nyquist warning."""
    system = zt.build_system([std(0, INF), std(1, 10.0), std(2)])
    glass = FakeGlass((1.0, 1.0, 1.0))
    chief = _chief(system, glass, 1, IDENTITY_FRAME)
    d, step = 0.05, 2.0
    x, y = _grid(64, d)
    u = np.exp(-(x * x + y * y)) * np.exp(1j * step * (x + y) / (d * math.sqrt(2.0)))
    pilot = pilot_from_waist((1.0, 1.0), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    res = build_operator(system, glass, chief, 1, WL_UM, n_rays=32)(_field(u, d, 1.0, IDENTITY_FRAME), pilot)
    assert res.diagnostics["nyquist_ratio"] == pytest.approx(step / NYQUIST_GRADIENT_LIMIT, rel=RATIO_TOL_REL)
    assert "nyquist" in _codes(res)


def test_nyquist_warns_on_a_strong_single_surface_but_not_on_the_element(strong):
    """I3 R2 M1/L7: AL100200G S1 alone leaves a residual far above Nyquist (warned); the whole element
    S1..S2 against its exact output sphere is well sampled (silent)."""
    lens, field, pilot, _, res = strong
    assert res.diagnostics["nyquist_ratio"] > 1.0 and "nyquist" in _codes(res)
    element = lens.operator(end_surface_index=2)(field, pilot)
    assert element.diagnostics["nyquist_ratio"] <= 1.0 and "nyquist" not in _codes(element)


def test_theta_max_is_the_steepest_lit_ray():
    """A point source R = 20 mm before a flat air–air surface: the map is the identity, so θ_max is the
    angle of the reference normal, asin(r/√(r² + R²)), at the outermost ray-grid node whose input
    amplitude is above ``LIT_REL`` of the maximum."""
    radius, n_rays, w, d = 20.0, 32, 1.0, 0.1
    system = zt.build_system([std(0, INF), std(1, 10.0), std(2)])
    glass = FakeGlass((1.0, 1.0, 1.0))
    chief = _chief(system, glass, 1, IDENTITY_FRAME)
    x, y = _grid(64, d)
    amp = np.exp(-(x * x + y * y) / (w * w))
    field = _field(amp, d, 1.0, IDENTITY_FRAME, rep="sphere_exact", ref_R=(radius, radius))
    pilot = pilot_from_waist((0.01, 0.01), (-radius, -radius), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    res = build_operator(system, glass, chief, 1, WL_UM, n_rays=n_rays)(field, pilot)
    g = np.linspace(x[0, 0], x[0, -1], n_rays)
    gx, gy = np.meshgrid(g, g)
    node_amp = np.exp(-(gx * gx + gy * gy) / (w * w))
    r = np.hypot(gx, gy)[node_amp > inverse_aim.LIT_REL * node_amp.max()].max()
    expected = math.asin(r / math.hypot(r, radius))
    assert res.diagnostics["theta_max_rad"] == pytest.approx(expected, abs=THETA_TOL_RAD)


@pytest.mark.parametrize(("n_grid", "n_rays"), [(GRID_N_PREVIEW, 64), (GRID_N_DEFAULT, A2_GRID)])
def test_default_ray_grid_follows_the_grid_tier(monkeypatch, n_grid, n_rays):
    """Lead decision (I3 R2 M2): without ``n_rays`` the ray grid follows the field's tier, 64 for the
    256² preview and 128 (A2_GRID) for the 512² full grid; an explicit ``n_rays`` overrides it."""
    assert (inverse_aim.PREVIEW_N_RAYS, inverse_aim.FULL_N_RAYS) == (64, A2_GRID)
    assert inverse_aim.n_rays_for_grid(n_grid) == n_rays
    shapes = []
    original = inverse_aim.InverseAimOperator._invert

    def spy(self, field, inp, out, target, shape, lin):
        shapes.append(shape)
        return original(self, field, inp, out, target, shape, lin)

    monkeypatch.setattr(inverse_aim.InverseAimOperator, "_invert", spy)
    lens = _Lens("LA1131", 1, WL_UM)
    field, pilot = lens.gaussian(1.0, n_grid, 4.0)
    lens.operator()(field, pilot)
    lens.operator(n_rays=MIN_RAYS_OVERRIDE)(field, pilot)
    assert shapes == [(n_rays, n_rays), (MIN_RAYS_OVERRIDE, MIN_RAYS_OVERRIDE)]


def test_sibling_ignores_a_chief_block_behind_its_last_surface():
    """I3 R2 N1: AL100200G with the chief vignetted at S2 (decentred 1 mm aperture); an output plane
    inside the glass (after S1 only) never meets S2, so the sibling operator must not warn energy_loss."""
    ap = zt.Aperture("circ", 0.0, 1.0, 1.0, 10.0, 0.0, False)
    lens = _Lens("AL100200G", 1, OP["a2_vs_traced"]["lambda_um"])
    surfaces = list(lens.system.surfaces)
    surfaces[2] = replace(surfaces[2], apertures=(ap,))
    system = replace(lens.system, surfaces=tuple(surfaces))
    chief = _chief(system, lens.glass, 1, lens.frame, lens.wl_um)
    assert not chief.valid[0]
    field, pilot = lens.gaussian(1.0, 32, 4.0)
    op = build_operator(system, lens.glass, chief, 1, lens.wl_um, end_surface_index=2, out_s_mm=OUT_STEP_MM, n_rays=16)
    assert "energy_loss" not in _codes(op(field, pilot))


def test_factory_hands_a_chief_block_inside_its_span_to_the_operator():
    """I4 V2 gap N1, the factory site (``build_operator`` → ``chief_blocked_at``), isolated from the sibling
    site: a single-surface operator whose chief misses a decentred aperture on its own surface warns once that
    the aperture blocks the chief, naming that surface, while part of the beam still passes (so neither the
    map-loss nor the fully-blocked warning stands in for it). The same surface without the aperture (a valid
    chief, ``chief_blocked_at`` None) warns nothing."""
    ap = zt.Aperture("circ", 0.0, 1.0, 1.0, 2.0, 0.0, False)
    glass = FakeGlass((1.0, N_GLASS, 1.0, 1.0))
    d, w = 0.05, 1.5
    x, y = _grid(128, d)
    field = _field(np.exp(-(x * x + y * y) / (w * w)), d, 1.0, IDENTITY_FRAME)
    pilot = pilot_from_waist((w, w), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    for apertures in ((ap,), ()):
        system = zt.build_system(
            [std(0, INF), std(1, 5.0, curv=0.02, glass_name="G", apertures=apertures), std(2, 10.0), std(3)]
        )
        chief = _chief(system, glass, 1, IDENTITY_FRAME)
        assert bool(chief.valid[0]) is not bool(apertures)  # premise: only the aperture blocks the chief
        res = build_operator(system, glass, chief, 1, WL_UM, n_rays=32)(field, pilot)
        blocked = [text for code, text in res.warnings if code == "energy_loss" and "chief ray" in text]
        if apertures:
            assert res.diagnostics["energy_ratio"] > inverse_aim.BLOCKED_POWER_REL  # part of the beam passes
            assert len(blocked) == 1 and blocked[0].startswith("면 1 ") and _codes(res).count("energy_loss") == 1
        else:
            assert blocked == [] and "energy_loss" not in _codes(res)


# --- map reuse (W6 lane perf-surfaceop, row 4a) ------------------------------------------------------

REPLAY_N = 128  # above the 64-ray preview tier: the node maps are raised to the pixels by the spline
REPLAY_W_MM, REPLAY_HALF_MM = 1.0, 3.0
REPLAY_TOL_REL = 1e-6  # row 4a: the build's own input replayed through the cached map
REPLAY_PHASE_TOL_WAVES = 1.0 / 50.0  # row 4a: another envelope on the build's plane vs a fresh trace
REPLAY_POWER_TOL_REL = 1e-2
FRAME_TILT_RAD = 0.01  # an input plane tilted about y: not the build's plane


@pytest.fixture
def traces(monkeypatch):
    """Rays traced per ``InverseAimOperator._trace`` call (empty: the call applied a cached map)."""
    calls: list[int] = []
    original = inverse_aim.InverseAimOperator._trace

    def spy(self, pos, dirs):
        calls.append(pos.shape[0])
        return original(self, pos, dirs)

    monkeypatch.setattr(inverse_aim.InverseAimOperator, "_trace", spy)
    return calls


def _replay_lens():
    lens = _Lens("LA1131", 1, WL_UM)
    field, pilot = lens.gaussian(REPLAY_W_MM, REPLAY_N, REPLAY_HALF_MM)
    return lens, field, pilot


def _with_u(field, u):
    return replace(field, u=np.asarray(u, dtype=np.complex64))


def _tilt(step_x, step_y=0.0):
    """The envelope tilted by ``step_x``/``step_y`` rad per pixel (a linear phase on the same plane)."""

    def make(field):
        x, y = _grid(field.u.shape[0], field.dx)
        return _with_u(field, field.u * np.exp(1j * (step_x * x / field.dx + step_y * y / field.dy)))

    return make


def _offset_narrow(field):
    x, y = _grid(field.u.shape[0], field.dx)
    return _with_u(field, np.exp(-((x - 0.7) ** 2 + (y + 0.4) ** 2) / 0.36))


def _assert_same_result(got, want, tol=REPLAY_TOL_REL):
    """Same field (``tol`` of the peak), plane, reference, pilot, diagnostics and warnings."""
    u, v = got.field.u.astype(np.complex128), want.field.u.astype(np.complex128)
    assert np.max(np.abs(u - v)) <= tol * np.max(np.abs(v))
    for attr in ("dx", "dy", "wl0_um", "n", "s_mm", "representation", "ref_R"):
        assert getattr(got.field, attr) == getattr(want.field, attr), attr
    assert got.field.frame.matrix == want.field.frame.matrix
    np.testing.assert_array_equal(got.pilot.Q, want.pilot.Q)
    assert (got.pilot.s_mm, got.pilot.frame.matrix) == (want.pilot.s_mm, want.pilot.frame.matrix)
    assert got.diagnostics.keys() == want.diagnostics.keys()
    for key, value in want.diagnostics.items():
        assert got.diagnostics[key] == pytest.approx(value, rel=REPLAY_TOL_REL, abs=1e-12), key
    assert _codes(got) == _codes(want)


def test_repeated_call_applies_the_cached_map_without_tracing(traces):
    """Row 4a: the second call with the build's own input (same plane, grid and pilot) traces no ray and
    returns the build's output (≤ 1e-6 relative; the same map, so bit for bit)."""
    lens, field, pilot = _replay_lens()
    op = lens.operator(end_surface_index=2)
    build = op(field, pilot)
    assert traces  # premise: the build traced
    traces.clear()
    again = op(field, pilot)
    assert traces == []
    _assert_same_result(again, build)
    np.testing.assert_array_equal(again.field.u, build.field.u)


@pytest.mark.parametrize(
    "make",
    [_tilt(0.3), _tilt(0.8, -0.8), _offset_narrow, _tilt(2.0)],
    ids=["tilt_x", "tilt_diagonal", "offset_narrow", "tilt_beyond_nyquist"],
)
def test_another_envelope_on_the_build_plane_matches_a_fresh_trace(traces, make):
    """Row 4a: an input on the build's plane, grid and pilot with another envelope (tilted, shifted,
    narrower) is served from the cached map, without tracing, and matches a fresh operator's trace of the
    same input within λ/50 RMS phase and 1 % power (in fact to round-off: the a2 rays follow the input
    reference, not the envelope). The u-dependent diagnostics are the input's own, so a tilt the map
    cannot carry warns nyquist on the cached path exactly as on a fresh trace (never silently)."""
    lens, field, pilot = _replay_lens()
    op = lens.operator(end_surface_index=2)
    op(field, pilot)
    other = make(field)
    traces.clear()
    cached = op(other, pilot)
    assert traces == []
    fresh = lens.operator(end_surface_index=2)(other, pilot)
    a, b = cached.field.u.astype(np.complex128), fresh.field.u.astype(np.complex128)
    weight = np.abs(b) ** 2
    assert _rms_waves(np.angle(a * np.conj(b)), weight) <= REPLAY_PHASE_TOL_WAVES
    assert abs(float(np.sum(np.abs(a) ** 2)) / float(weight.sum()) - 1.0) <= REPLAY_POWER_TOL_REL
    _assert_same_result(cached, fresh)
    if fresh.diagnostics["nyquist_ratio"] > 1.0:
        assert "nyquist" in _codes(cached)


def _tilted_frame(frame):
    m = np.asarray(frame.matrix)
    c, s = math.cos(FRAME_TILT_RAD), math.sin(FRAME_TILT_RAD)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return _frame_axes(rot @ m[:3, 0], rot @ m[:3, 1], rot @ m[:3, 2], m[:3, 3])


def _other_plane(kind, lens, field, pilot):
    """An input that does not lie on the build's plane, grid, reference or pilot."""
    if kind == "pitch":
        return lens.gaussian(REPLAY_W_MM, REPLAY_N, 1.1 * REPLAY_HALF_MM)
    if kind == "grid":
        n = REPLAY_N + 16
        return lens.gaussian(REPLAY_W_MM, n, REPLAY_HALF_MM * n / REPLAY_N)
    if kind == "tilted_plane":
        return lens.gaussian(REPLAY_W_MM, REPLAY_N, REPLAY_HALF_MM, frame=_tilted_frame(lens.frame))
    if kind == "reference":
        return replace(field, representation="sphere_quad", ref_Q=pilot.Q), pilot
    assert kind == "pilot"
    return field, pilot_from_waist((2.0, 2.0), (-30.0, -30.0), 0.0, lens.n1, lens.wl_um, lens.frame)


@pytest.mark.parametrize("kind", ["pitch", "grid", "tilted_plane", "reference", "pilot"])
def test_an_input_off_the_build_plane_or_pilot_is_traced_afresh(traces, kind):
    """Row 4a fallback: another pitch, grid size, input plane (tilted out of the build's plane), reference or
    pilot changes the rays or the output reference, so the call traces afresh (never applies the build's map)
    and equals a fresh operator. The build's map stays cached next to the new one."""
    lens, field, pilot = _replay_lens()
    op = lens.operator(end_surface_index=2)
    build = op(field, pilot)
    f2, p2 = _other_plane(kind, lens, field, pilot)
    traces.clear()
    res = op(f2, p2)
    assert traces  # traced afresh
    _assert_same_result(res, lens.operator(end_surface_index=2)(f2, p2))
    traces.clear()
    _assert_same_result(op(field, pilot), build)
    assert traces == []


def test_map_cache_is_bounded_and_reports_its_memory():
    """At most ``MAP_CACHE_SIZE`` maps per operator (least recently used dropped); ``map_nbytes`` counts them,
    with the stored multiplier in complex64 (row 4a memory rule)."""
    lens, field, pilot = _replay_lens()
    op = lens.operator(end_surface_index=2)
    assert op.map_nbytes == 0
    op(field, pilot)
    one = op.map_nbytes
    n_pix = REPLAY_N * REPLAY_N
    assert 8 * n_pix <= one <= 64 * n_pix  # complex64 multiplier ≤ one map ≤ 64 bytes per pixel
    op(field, pilot)
    assert op.map_nbytes == one
    for kind in ("pitch", "pilot", "reference"):
        op(*_other_plane(kind, lens, field, pilot))
    assert op.map_nbytes <= inverse_aim.MAP_CACHE_SIZE * one


def test_concurrent_calls_share_the_maps_and_match_serial_results():
    """Sessions replay from worker threads: concurrent calls (the build's plane with several envelopes and a
    second plane traced concurrently) each return what a fresh operator returns for that input."""
    lens, field, pilot = _replay_lens()
    other = _other_plane("pitch", lens, field, pilot)
    jobs = [(make(field), pilot) for make in (lambda f: f, _tilt(0.3), _offset_narrow, _tilt(0.5, 0.5))]
    jobs = [*jobs, other] * 3
    want = [lens.operator(end_surface_index=2)(f, p) for f, p in jobs]
    op = lens.operator(end_surface_index=2)
    op(field, pilot)
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(lambda job: op(*job), jobs))
    for g, w in zip(got, want, strict=True):
        _assert_same_result(g, w)


# --- map_energy_ratio (contract v1.12): the numeric map's power ratio, aperture clipping excluded ------------------

MAP_RATIO_TOL_REL = 1e-6  # the same sum with float32 map weights against the complex64 multiplier
CLIP_W_MM, CLIP_HALF_MM = 8.0, 16.0  # LA1131 (r = 12.7 mm apertures on both faces) clips 0.65 % of w = 8 mm


def _without_apertures(system):
    return replace(system, surfaces=tuple(replace(s, apertures=()) for s in system.surfaces))


def test_map_energy_ratio_is_the_total_ratio_without_apertures():
    """v1.12: on LA1131 at w = 1 mm the r = 12.7 mm apertures pass everything, so the map ratio is the
    operator's total power ratio."""
    lens, field, pilot = _replay_lens()
    res = lens.operator(end_surface_index=2)(field, pilot)
    d = res.diagnostics
    assert d["map_energy_ratio"] == pytest.approx(d["energy_ratio"], rel=MAP_RATIO_TOL_REL)


def test_map_energy_ratio_excludes_the_aperture_clip():
    """v1.12: LA1131 at w = 8 mm loses 0.65 % at its apertures (physical, D20). The map ratio leaves the clip
    out: it equals the total ratio of the same element with its apertures removed, and stays within
    ENERGY_LOSS_WARN_REL of 1. Field and warnings are those of the clipped call (only a diagnostic is added)."""
    lens = _Lens("LA1131", 1, WL_UM)
    field, pilot = lens.gaussian(CLIP_W_MM, REPLAY_N, CLIP_HALF_MM)
    res = lens.operator(end_surface_index=2)(field, pilot)
    assert res.diagnostics["energy_ratio"] < 1.0 - 5e-3  # premise: the apertures clip
    free = _without_apertures(lens.system)
    open_res = build_operator(free, lens.glass, lens.chief, 1, lens.wl_um, end_surface_index=2)(field, pilot)
    expected = open_res.diagnostics["energy_ratio"]
    assert res.diagnostics["map_energy_ratio"] == pytest.approx(expected, rel=MAP_RATIO_TOL_REL)
    assert abs(res.diagnostics["map_energy_ratio"] - 1.0) <= ENERGY_LOSS_WARN_REL


def test_map_energy_ratio_shows_the_holes():
    """v1.12: the hemisphere of test_missed_rays_leave_holes (no apertures) leaves holes; the map ratio reports
    that numeric loss, equal to the total ratio, and the map-loss warning stands."""
    surface = std(1, 10.0, curv=1.0 / 5.0, glass_name="G")
    system, glass, chief = _single(surface, (1.0, N_GLASS, 1.0, 1.0))
    d = 0.1875
    x, _ = _grid(128, d)
    field = _field(np.ones_like(x), d, 1.0, IDENTITY_FRAME)
    pilot = pilot_from_waist((12.0, 12.0), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    res = build_operator(system, glass, chief, 1, WL_UM, n_rays=64)(field, pilot)
    ratio = res.diagnostics["map_energy_ratio"]
    assert res.diagnostics["n_holes"] > 0 and 1.0 - ratio > ENERGY_LOSS_WARN_REL
    assert ratio == pytest.approx(res.diagnostics["energy_ratio"], rel=MAP_RATIO_TOL_REL)
    assert "energy_loss" in _codes(res)


def test_map_energy_ratio_is_the_calls_own_on_a_cached_map(traces):
    """The ratio depends on the input envelope, so a cached call reports its own (as a fresh trace does)."""
    lens = _Lens("LA1131", 1, WL_UM)
    field, pilot = lens.gaussian(CLIP_W_MM, REPLAY_N, CLIP_HALF_MM)
    op = lens.operator(end_surface_index=2)
    op(field, pilot)
    other = _offset_narrow(field)
    traces.clear()
    cached = op(other, pilot)
    assert traces == []
    fresh = lens.operator(end_surface_index=2)(other, pilot)
    assert cached.diagnostics["map_energy_ratio"] == fresh.diagnostics["map_energy_ratio"]


# --- R8 thread budget (I6 R1 perf H1): the a2 sampling stays within wave.fft.fft_threads() -------------------------

BUDGET_N = 512  # above SAMPLE_CHUNK_MIN points: the sampling would split if the budget allowed it


@pytest.fixture
def ndimage_calls(monkeypatch):
    """(thread id, fft_threads() seen) per spline_filter / map_coordinates call of inverse_aim, and the most calls
    running at once."""
    lock, state, seen = threading.Lock(), {"now": 0, "max": 0}, []

    def spy(fn):
        def wrapped(*args, **kw):
            with lock:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
                seen.append((threading.get_ident(), wfft.fft_threads()))
            try:
                return fn(*args, **kw)
            finally:
                with lock:
                    state["now"] -= 1

        return wrapped

    monkeypatch.setattr(inverse_aim, "spline_filter", spy(inverse_aim.spline_filter))
    monkeypatch.setattr(inverse_aim, "map_coordinates", spy(inverse_aim.map_coordinates))
    return seen, state


def _budget_inputs():
    rng = np.random.default_rng(7)
    shape = (BUDGET_N, BUDGET_N)
    u = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    field = _field(u, 0.01, 1.0, IDENTITY_FRAME)
    rows, cols = np.meshgrid(np.arange(BUDGET_N) * 0.97 + 3.1, np.arange(BUDGET_N) * 0.98 + 2.3, indexing="ij")
    coords = np.stack([rows, cols])
    terms = rng.standard_normal((6, *shape)).astype(np.float32)
    return field, coords, terms


def _sample_all(field, coords, terms):
    sampler = inverse_aim._Sampler(field)
    lit = np.ones(field.u.shape, dtype=bool)
    return sampler.at(coords), inverse_aim._nyquist_ratio(field, coords, terms, lit)


def test_a2_sampling_runs_on_the_caller_under_a_one_thread_budget(ndimage_calls):
    """I6 R1 H1: under ``fft_threads_scope(1)`` (a pool task, the 1-thread warm helper) the spline prefilter, the
    cubic sampling and the Nyquist sampling of a 512² field all run on the calling thread."""
    seen, state = ndimage_calls
    with wfft.fft_threads_scope(1):
        _sample_all(*_budget_inputs())
    assert seen and {tid for tid, _ in seen} == {threading.get_ident()}
    assert state["max"] == 1


def test_a2_sampling_stays_within_the_callers_budget_and_matches_the_serial_path(ndimage_calls):
    """I6 R1 H1: under ``fft_threads_scope(4)`` at most 4 sampling calls run at once, each in a ``wave.fft`` pool
    task (``fft_threads() == 1`` there, so nothing nests); ``scope(2)`` caps it at 2. The samples and the Nyquist
    ratio are array-equal to the one-thread path (every point is evaluated alone, same order)."""
    seen, state = ndimage_calls
    inputs = _budget_inputs()
    with wfft.fft_threads_scope(1):
        serial = _sample_all(*inputs)
    for budget in (4, 2):
        seen.clear()
        state["max"] = 0
        with wfft.fft_threads_scope(budget):
            split = _sample_all(*inputs)
        assert 2 <= state["max"] <= budget
        assert any(tid != threading.get_ident() for tid, _ in seen)
        assert all(inner == 1 for tid, inner in seen if tid != threading.get_ident())
        np.testing.assert_array_equal(split[0], serial[0])
        assert split[1] == serial[1]


def test_a2_operator_output_does_not_depend_on_the_thread_budget():
    """The whole a2 call (512² LA1131 element, build and cached replay) is array-equal under budgets 1 and 4."""
    lens = _Lens("LA1131", 1, WL_UM)
    field, pilot = lens.gaussian(REPLAY_W_MM, BUDGET_N, REPLAY_HALF_MM)
    out = {}
    for budget in (1, 4):
        with wfft.fft_threads_scope(budget):
            op = lens.operator(end_surface_index=2)
            out[budget] = (op(field, pilot), op(_offset_narrow(field), pilot))
    for a, b in zip(out[1], out[4], strict=True):
        np.testing.assert_array_equal(a.field.u, b.field.u)
        assert a.diagnostics == b.diagnostics and a.warnings == b.warnings


# --- split first Newton update (W6 drain #4, AC-18 45-089 preview): same values, fewer rays ---------------------


def test_split_evaluation_equals_the_one_call_evaluation_bit_for_bit():
    """The first Newton update traces the difference rays only where the base ray lands. On the hemisphere of
    test_missed_rays_leave_holes (most of a 12 mm window unreachable) and on LA1131, the split evaluation gives
    the same ok flags and, for every ok node, bit-identical landing, cosines, OPL, aperture hits and Jacobian."""
    surface = std(1, 10.0, curv=1.0 / 5.0, glass_name="G")
    system, glass, chief = _single(surface, (1.0, N_GLASS, 1.0, 1.0))
    x, _ = _grid(128, 0.1875)
    hemi = build_operator(system, glass, chief, 1, WL_UM, n_rays=64)
    lens = _Lens("LA1131", 1, WL_UM)
    cases = [
        (hemi, _field(np.ones_like(x), 0.1875, 1.0, IDENTITY_FRAME), True),
        (lens.operator(end_surface_index=2), lens.gaussian(CLIP_W_MM, REPLAY_N, CLIP_HALF_MM)[0], False),
    ]
    for op, field, some_fail in cases:
        inp, out, *_ = op._planes(field)
        g = np.linspace(-0.5, 0.5, 48) * field.u.shape[0] * field.dx
        gx, gy = np.meshgrid(g, g)
        xy = np.stack([gx.ravel(), gy.ravel()], axis=1)
        one, j1 = op._evaluate(field, inp, out, xy)
        two, j2 = op._evaluate(field, inp, out, xy, split=True)
        np.testing.assert_array_equal(two.ok, one.ok)
        ok = one.ok
        assert ok.any() and (not some_fail or not ok.all())  # premise: the hemisphere leaves failing nodes
        pairs = [(one.xy, two.xy), (one.cos, two.cos), (one.opl, two.opl), (j1, j2)]
        pairs += list(zip(one.ap_hits, two.ap_hits, strict=True))
        for a, b in pairs:
            np.testing.assert_array_equal(b[ok], a[ok])
