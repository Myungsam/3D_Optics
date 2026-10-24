"""trace/tracer: real 3D sequential trace against independent oracles (plan §3.1, M2, D11, D19, D20, AC-5/7 premises).

Oracles are closed forms written here, not the sag modules: line–sphere/plane/cylinder roots, a
60-step bisection on a hand-written asphere sag, the exact Snell plate shift
``t sin i (1 − cos i / sqrt(n² − sin² i))``, the paraboloid focus (MPD124-M01) and the 45 deg fold.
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
from optray.contracts.optics_types import INTERSECT_TOL_MM, RayBundle, RayFailure
from optray.contracts.zmx_types import Aperture, Decenter
from optray.geometry.frames import surface_frames, vertex_s_mm
from optray.trace import tracer
from optray.trace.tracer import trace

_DATA = Path(__file__).parents[2] / "data"
_AC = tomllib.loads((_DATA / "ac_constants.toml").read_text(encoding="utf-8"))
AC05 = _AC["ac05"]
AC07 = _AC["ac07"]
SCBD = _AC["decisions"]["scbd_semantics"]

INF = math.inf
N_BK7_D = 1.5168
"""N-BK7 at λd (rounded catalogue value); any fixed n > 1 serves the closed-form oracles."""
ROOT_TOL_MM = 1e-12
"""Hit position vs closed-form root: INTERSECT_TOL_MM plus a few ulps of O(10 mm) coordinates."""
ANGLE_TOL = 1e-12
"""Direction components after one refraction/reflection: a few ulps of O(1) values."""
OPL_TOL_MM = 1e-11
"""OPL over O(100 mm) paths: a few ulps per segment."""


class FakeGlass:
    """``indices`` only; the media tuple follows ``system.surfaces`` (entry i = medium after surface i)."""

    def __init__(self, media: tuple[float, ...]):
        self.media = media

    def indices(self, system, wl_um):
        assert len(self.media) == len(system.surfaces)
        return self.media


def std(i: int, thickness: float = 0.0, **kw) -> zt.Surface:
    return zt.make_surface(i, "STANDARD", thickness=thickness, **kw)


def cb(i: int, dx=0.0, dy=0.0, tx=0.0, ty=0.0, tz=0.0, order=0.0, thickness=0.0) -> zt.Surface:
    return zt.make_surface(
        i, "COORDBRK", parm=tuple(enumerate((dx, dy, tx, ty, tz, order), start=1)), thickness=thickness
    )


def bundle(pos, dirs, wl_um: float = 0.5875618, opl=None) -> RayBundle:
    pos = np.atleast_2d(np.asarray(pos, dtype=float))
    dirs = np.atleast_2d(np.asarray(dirs, dtype=float))
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    return RayBundle(pos=pos, dir=np.broadcast_to(dirs, pos.shape).copy(), wl_um=wl_um, opl=opl)


def one_surface(surface: zt.Surface, n_after: float = 1.0, n_before: float = 1.0):
    """Object, ``surface`` as SURF 1 (vertex at the global origin), image 50 mm downstream."""
    system = zt.build_system([std(0, INF), surface, std(2)])
    return system, FakeGlass((n_before, n_after, n_after))


def random_rays(n: int, seed: int, *, x=3.0, y=9.9, z0=-5.0, max_deg=40.0):
    rng = np.random.default_rng(seed)
    ang = np.radians(rng.uniform(-max_deg, max_deg, n))
    p = np.stack([rng.uniform(-x, x, n), rng.uniform(-y, y, n), np.full(n, z0)], axis=1)
    d = np.stack([np.zeros(n), np.sin(ang), np.cos(ang)], axis=1)
    return p, d


def sphere_root(p, d, center, radius, near: bool):
    """Line–sphere roots; ``near`` picks −b − √disc, else −b + √disc (NaN without a real root)."""
    oc = p - center
    b = np.sum(oc * d, axis=1)
    disc = b * b - (np.sum(oc * oc, axis=1) - radius * radius)
    root = np.sqrt(np.where(disc >= 0.0, disc, np.nan))
    return -b - root if near else -b + root


# --- contract shape ---------------------------------------------------------------------------


def test_entrypoint_resolves_to_trace():
    module, attr = ENTRYPOINTS["trace"].split(":")
    assert getattr(importlib.import_module(module), attr) is trace


def test_result_shapes_rows_and_flags():
    system, glass = one_surface(std(1, 50.0, curv=0.02), N_BK7_D)
    p, d = random_rays(7, 1, y=3.0, max_deg=5.0)
    res = trace(system, bundle(p, d), glass)
    assert res.pos.shape == res.dir.shape == (3, 7, 3)
    assert res.opl.shape == (3, 7)
    assert res.valid.dtype == np.bool_ and res.valid.all()
    assert res.fail_reason.dtype == np.int8 and (res.fail_reason == RayFailure.OK).all()
    assert res.fail_surface.dtype == np.int64 and (res.fail_surface == -1).all()
    assert res.start_surface == 1 and res.wl_um == 0.5875618
    np.testing.assert_array_equal(res.pos[0], p)  # row 0 is the input bundle (D11)
    np.testing.assert_array_equal(res.opl[0], 0.0)


def test_start_surface_selects_rows_and_the_medium_before_it():
    # Ray starts inside the glass (medium after SURF 1) and is traced from SURF 2 on.
    system = zt.build_system([std(0, INF), std(1, 10.0, glass_name="G"), std(2, 30.0), std(3)])
    glass = FakeGlass((1.0, N_BK7_D, 1.0, 1.0))
    res = trace(system, bundle([[0.0, 0.0, 4.0]], [[0.0, 0.0, 1.0]], opl=np.array([7.0])), glass, start_surface=2)
    assert res.pos.shape == (3, 1, 3) and res.start_surface == 2
    np.testing.assert_allclose(res.pos[1, 0], (0.0, 0.0, 10.0), atol=ROOT_TOL_MM)
    np.testing.assert_allclose(res.pos[2, 0], (0.0, 0.0, 40.0), atol=ROOT_TOL_MM)
    np.testing.assert_allclose(res.opl[:, 0], (7.0, 7.0 + 6.0 * N_BK7_D, 7.0 + 6.0 * N_BK7_D + 30.0), atol=OPL_TOL_MM)


@pytest.mark.parametrize("start", [-1, 4])
def test_start_surface_out_of_range_raises(start):
    system = zt.build_system([std(0, INF), std(1, 10.0), std(2), std(3)])
    with pytest.raises(ValueError, match="start_surface"):
        trace(system, bundle([[0, 0, -1.0]], [[0, 0, 1.0]]), FakeGlass((1.0,) * 4), start_surface=start)


@pytest.mark.parametrize("bad", [(0.0, 0.0, 2.0), (math.nan, 0.0, 1.0), (0.0, math.inf, 1.0)])
def test_non_unit_or_non_finite_directions_raise(bad):
    system, glass = one_surface(std(1, 10.0))
    rays = RayBundle(pos=np.zeros((1, 3)), dir=np.array([bad]), wl_um=0.55)
    with pytest.raises(ValueError, match="unit"):
        trace(system, rays, glass)


# --- intersection vs closed forms -----------------------------------------------------------


@pytest.mark.parametrize("kind", ["STANDARD", "EVENASPH", "ODDASPHE"])
@pytest.mark.parametrize("radius", [10.0, -10.0])
def test_sphere_intersection_matches_line_sphere_root(kind, radius):
    system, glass = one_surface(zt.make_surface(1, kind, curv=1.0 / radius, thickness=50.0))
    p, d = random_rays(4000, 2, y=9.0)
    if radius < 0:
        p[:, 2] = -15.0  # start upstream of the concave sheet (vertex at 0, rim at z = −10)
    res = trace(system, bundle(p, d), glass)
    center = np.array([0.0, 0.0, radius])
    # the vertex-side hemisphere is the root nearer the start for both signs here
    t = sphere_root(p, d, center, abs(radius), near=radius > 0)
    hit = p + t[:, None] * d
    expected = np.isfinite(t) & (hit[:, 2] / radius <= 1.0)
    got = res.fail_reason != RayFailure.MISSED
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_allclose(res.pos[1][expected], hit[expected], rtol=0, atol=ROOT_TOL_MM)
    np.testing.assert_allclose(res.opl[1][expected], t[expected], rtol=0, atol=ROOT_TOL_MM)


def test_near_rim_repro_r4_has_no_missed_real_hits():
    """W2 notes (R4 r4a.py): R = 10 EVENASPH sphere, rays from z = −5; a vertex-plane seed lost 4/15069."""
    s = zt.make_surface(1, "EVENASPH", curv=0.1, thickness=50.0)
    system, glass = one_surface(s)
    rng = np.random.default_rng(0)
    n = 20000
    y0 = rng.uniform(-9.9, 9.9, n)
    x0 = rng.uniform(-3, 3, n)
    ang = np.radians(rng.uniform(-40, 40, n))
    d = np.stack([np.zeros(n), np.sin(ang), np.cos(ang)], 1)
    p = np.stack([x0, y0, np.full(n, -5.0)], 1)
    t = sphere_root(p, d, np.array([0.0, 0.0, 10.0]), 10.0, near=True)
    hit = p + t[:, None] * d
    real = np.isfinite(t) & (hit[:, 2] <= 10.0)
    assert real.sum() == 15069
    res = trace(system, bundle(p, d), glass)
    missed = res.fail_reason == RayFailure.MISSED
    assert not (missed & real).any()
    assert not (~missed & ~real).any()
    np.testing.assert_allclose(res.pos[1][real], hit[real], rtol=0, atol=ROOT_TOL_MM)


def test_grazing_rim_hits_within_a_micron_of_the_equator_are_found():
    # rays parallel to the axis at r = R − ε hit the R = 10 hemisphere just before its rim
    eps = np.array([1e-3, 1e-5, 1e-6])
    r = 10.0 - eps
    p = np.stack([np.zeros_like(r), r, np.full_like(r, -1.0)], axis=1)
    for kind in ("STANDARD", "EVENASPH"):
        system, glass = one_surface(zt.make_surface(1, kind, curv=0.1, thickness=50.0))
        res = trace(system, bundle(p, [0.0, 0.0, 1.0]), glass)
        assert (res.fail_reason == RayFailure.OK).all(), kind
        z = 10.0 - np.sqrt(100.0 - r * r)
        np.testing.assert_allclose(res.pos[1][:, 2], z, rtol=0, atol=GRAZING_Z_TOL_MM)


GRAZING_Z_TOL_MM = 1e-9
"""Hit z of an axis-parallel ray at r = R − ε: the sag itself is only known to ~eps·R·dz/dr (dz/dr ≈ 2e3)."""
C_45089_S1 = 0.242130750605327
"""45-089 SURF 1 curvature, R = 4.13 mm (tests/data/zmx/45-089.zmx)."""


def vertex_sheet_root(p, d, radius):
    """Line–sphere root on the vertex sheet z ≤ R of a sphere with its vertex at the origin (NaN if none)."""
    center = np.array([0.0, 0.0, radius])
    with np.errstate(invalid="ignore"):
        t1 = sphere_root(p, d, center, radius, near=True)
        t2 = sphere_root(p, d, center, radius, near=False)
    on1 = (p + t1[:, None] * d)[:, 2] <= radius
    on2 = (p + t2[:, None] * d)[:, 2] <= radius
    return np.where(on1, t1, np.where(on2, t2, np.nan))


def test_oblique_near_rim_hit_on_a_steep_sphere_converges():
    """R2 M1 repro: 45-089 SURF 1 at 20 deg from y0 = −5.6331. The seed is the exact root, but the vertical
    residual z − sag stalls at 5e-12 (slope 1.5e4); the step along the ray is 1e-15 mm."""
    system, glass = one_surface(std(1, 10.0, curv=C_45089_S1))
    th = math.radians(20.0)
    p = np.array([[0.0, -5.6331, 0.0]])
    d = np.array([[0.0, math.sin(th), math.cos(th)]])
    res = trace(system, bundle(p, d), glass)
    assert res.fail_reason.tolist() == [RayFailure.OK]
    t = vertex_sheet_root(p, d, 1.0 / C_45089_S1)
    np.testing.assert_allclose(res.pos[1], p + t[:, None] * d, rtol=0, atol=ROOT_TOL_MM)


@pytest.mark.parametrize("kind", ["STANDARD", "EVENASPH"])
@pytest.mark.parametrize("radius", [1.0 / C_45089_S1, 10.0, 50.0])
def test_oblique_rays_lose_no_real_hit_near_the_rim(kind, radius):
    """R2 rimnc.py: 200k rays at ±40 deg over ±1.6 R lost 3 / 5 / 28 real hits as NO_CONVERGENCE."""
    system, glass = one_surface(zt.make_surface(1, kind, curv=1.0 / radius, thickness=10.0))
    rng = np.random.default_rng(3)
    n = 200_000
    ang = np.radians(rng.uniform(-40.0, 40.0, n))
    d = np.stack([np.zeros(n), np.sin(ang), np.cos(ang)], axis=1)
    p = np.stack([np.zeros(n), rng.uniform(-1.6 * radius, 1.6 * radius, n), np.zeros(n)], axis=1)
    res = trace(system, bundle(p, d), glass)
    t = vertex_sheet_root(p, d, radius)
    real = np.isfinite(t)
    assert real.sum() == 129293
    reason = res.fail_reason
    assert not (real & (reason == RayFailure.NO_CONVERGENCE)).any()
    assert not (real & (reason == RayFailure.MISSED)).any()
    assert not (~real & (reason == RayFailure.OK)).any()
    hit = res.pos[1][real]
    np.testing.assert_allclose(np.linalg.norm(hit - (0.0, 0.0, radius), axis=1), radius, rtol=0, atol=ROOT_TOL_MM)


def test_ray_past_the_rim_is_missed_and_later_rows_are_nan():
    system, glass = one_surface(std(1, 50.0, curv=0.1))
    res = trace(system, bundle([[0.0, 10.5, -1.0], [0.0, 1.0, -1.0]], [0.0, 0.0, 1.0]), glass)
    assert res.fail_reason.tolist() == [RayFailure.MISSED, RayFailure.OK]
    assert res.fail_surface.tolist() == [1, -1]
    assert res.valid.tolist() == [False, True]
    assert np.isnan(res.pos[1:, 0]).all() and np.isnan(res.opl[1:, 0]).all() and np.isnan(res.dir[1:, 0]).all()


def test_asphere_ray_outside_the_sag_domain_is_missed_not_unconverged():
    # base sphere R = 10 plus an r⁴ term: Newton runs (not an exact quadric) and must still report MISSED
    s = zt.make_surface(1, "EVENASPH", curv=0.1, parm=((2, 1e-5),), thickness=50.0)
    system, glass = one_surface(s)
    d = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.6, 0.8]])
    p = np.array([[0.0, 10.5, -1.0], [0.0, 1.0, -1.0], [0.0, 8.0, -1.0]])
    res = trace(system, bundle(p, d), glass)
    assert res.fail_reason.tolist() == [RayFailure.MISSED, RayFailure.OK, RayFailure.MISSED]


def test_asphere_ray_with_no_real_root_is_missed():
    """R2 L1: sag 0.025 r² − 1e-4 r⁴ peaks at 1.5625 (r² = 125) and then falls; a ray along +y at z = 3
    never meets it although the base paraboloid has a root, so Newton runs and finds no bracket."""
    s = zt.make_surface(1, "EVENASPH", curv=0.05, conic=-1.0, parm=((2, -1e-4),), thickness=50.0)
    system, glass = one_surface(s)
    p = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 1.0]])
    res = trace(system, bundle(p, [0.0, 1.0, 0.0]), glass)
    # both rays end MISSED: the first at SURF 1 (no root), the control (z = 1) only at the image plane it runs parallel to
    assert res.fail_reason.tolist() == [RayFailure.MISSED, RayFailure.MISSED]
    assert res.fail_surface.tolist() == [1, 2]
    y = res.pos[1, 1, 1]  # z = 1 is reached where 0.025 y² − 1e-4 y⁴ = 1
    assert 0.025 * y**2 - 1e-4 * y**4 == pytest.approx(1.0, abs=ROOT_TOL_MM)


def test_newton_evaluates_each_point_once(monkeypatch):
    """R2 L5: one sag evaluation per Newton step (the old domain check re-evaluated every trial point)."""
    seen = []
    real_sag_fn = tracer._sag_fn

    def counting(kind):
        sag = real_sag_fn(kind)

        def wrapped(surface, x, y):
            if surface.index == 1:
                seen.append(np.column_stack([x, y]))
            return sag(surface, x, y)

        return wrapped

    monkeypatch.setattr(tracer, "_sag_fn", counting)
    s = zt.make_surface(1, "EVENASPH", curv=AL_C, conic=AL_K, parm=tuple(enumerate(AL_ALPHAS, 1)), thickness=50.0)
    system, glass = one_surface(s)
    p, d = random_rays(500, 4, x=10.0, y=42.0, z0=-10.0, max_deg=20.0)
    assert trace(system, bundle(p, d), glass).valid.all()
    points = np.concatenate(seen)
    assert len(seen) > 1
    assert len(np.unique(points, axis=0)) == len(points)


def test_ray_travelling_minus_z_hits_the_vertex_hemisphere():
    # after a fold, rays come back toward −z: they must still land on the sag sheet (z ≤ R for c > 0)
    system, glass = one_surface(std(1, 50.0, curv=0.1))
    p = np.array([[0.0, 3.0, 4.0], [1.0, -2.0, 30.0]])  # inside the sphere, and beyond it
    d = np.array([[0.0, 0.1, -1.0], [0.0, 0.05, -1.0]])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    res = trace(system, bundle(p, d), glass)
    c = np.array([0.0, 0.0, 10.0])
    oc = p - c
    b = np.sum(oc * d, axis=1)
    disc = b * b - (np.sum(oc * oc, axis=1) - 100.0)
    roots = np.stack([-b - np.sqrt(disc), -b + np.sqrt(disc)], axis=1)
    hits = p[:, None, :] + roots[:, :, None] * d[:, None, :]
    pick = np.argmin(np.where(hits[:, :, 2] <= 10.0, 0, 1), axis=1)
    expected = hits[np.arange(2), pick]
    assert res.valid.all()
    np.testing.assert_allclose(res.pos[1], expected, rtol=0, atol=ROOT_TOL_MM)


def test_flat_and_tilted_plane_intersections():
    tilt = 25.0
    system = zt.build_system([std(0, INF), cb(1, dy=2.0, tx=tilt, thickness=0.0), std(2, 10.0), std(3)])
    p, d = random_rays(200, 3, y=5.0, z0=-20.0, max_deg=30.0)
    rays = bundle(p, d)
    res = trace(system, rays, FakeGlass((1.0,) * 4))
    a = math.radians(tilt)
    normal = np.array([0.0, -math.sin(a), math.cos(a)])
    origin = np.array([0.0, 2.0, 0.0])
    t = ((origin - p) @ normal) / (d @ normal)
    np.testing.assert_allclose(res.pos[1], p + t[:, None] * d, rtol=0, atol=ROOT_TOL_MM)  # COORDBRK row (D11)
    np.testing.assert_allclose(res.pos[2], p + t[:, None] * d, rtol=0, atol=ROOT_TOL_MM)  # SURF 2 vertex plane
    t3 = ((origin + 10.0 * normal - p) @ normal) / (d @ normal)
    np.testing.assert_allclose(res.pos[3], p + t3[:, None] * d, rtol=0, atol=ROOT_TOL_MM)
    np.testing.assert_array_equal(res.dir[1:], np.broadcast_to(rays.dir, (3, 200, 3)))  # air: directions untouched


def test_virtual_segment_has_negative_path():
    # SURF 2 sits 5 mm upstream of SURF 1 (DISZ −5): sequential tracing goes back along the line
    system = zt.build_system([std(0, INF), std(1, -5.0), std(2, 20.0), std(3)])
    res = trace(system, bundle([[0.0, 1.0, -2.0]], [0.0, 0.0, 1.0]), FakeGlass((1.0,) * 4))
    np.testing.assert_allclose(res.pos[1:, 0, 2], (0.0, -5.0, 15.0), atol=ROOT_TOL_MM)
    np.testing.assert_allclose(res.opl[1:, 0], (2.0, -3.0, 17.0), atol=ROOT_TOL_MM)


def _even_sag(c, k, alphas, r2):
    z = c * r2 / (1.0 + np.sqrt(1.0 - (1.0 + k) * c * c * r2))
    return z + sum(a * r2 ** (i + 1) for i, a in enumerate(alphas))


def _odd_sag(c, k, betas, r2):
    z = c * r2 / (1.0 + np.sqrt(1.0 - (1.0 + k) * c * c * r2))
    r = np.sqrt(r2)
    return z + sum(b * r ** (i + 1) for i, b in enumerate(betas))


def _bisect_root(sag_of_r2, p, d, lo, hi):
    """60 bisections of h(t) = z(t) − sag(r²(t)) on [lo, hi] (h changes sign there)."""

    def h(t):
        q = p + t[:, None] * d
        return q[:, 2] - sag_of_r2(q[:, 0] ** 2 + q[:, 1] ** 2)

    lo, hi = np.full(len(p), lo), np.full(len(p), hi)
    h_lo = h(lo)
    assert (h_lo * h(hi) < 0).all()
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        h_mid = h(mid)
        left = np.sign(h_mid) == np.sign(h_lo)
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
        h_lo = np.where(left, h_mid, h_lo)
    return 0.5 * (lo + hi)


# AL100200G SURF 1 (tests/data/zmx/AL100200G.zmx) and a strongly perturbed odd asphere
AL_C, AL_K = 9.625146704175739643e-03, -1.0
AL_ALPHAS = (0.0, 4.7161598299657301e-08, 6.9611893658457779e-13)
ODD_C, ODD_K, ODD_BETAS = 0.02, -0.5, (0.01, -1e-3, 2e-5, -1e-7)


@pytest.mark.parametrize("case", ["evenasph_al100200g", "oddasphe"])
def test_asphere_intersection_matches_independent_bisection(case):
    if case == "evenasph_al100200g":
        s = zt.make_surface(1, "EVENASPH", curv=AL_C, conic=AL_K, parm=tuple(enumerate(AL_ALPHAS, 1)), thickness=50.0)
        sag_of_r2 = lambda r2: _even_sag(AL_C, AL_K, AL_ALPHAS, r2)  # noqa: E731
        p, d = random_rays(500, 4, x=10.0, y=42.0, z0=-10.0, max_deg=20.0)
    else:
        s = zt.make_surface(1, "ODDASPHE", curv=ODD_C, conic=ODD_K, parm=tuple(enumerate(ODD_BETAS, 1)), thickness=50.0)
        sag_of_r2 = lambda r2: _odd_sag(ODD_C, ODD_K, ODD_BETAS, r2)  # noqa: E731
        p, d = random_rays(500, 5, x=5.0, y=15.0, z0=-10.0, max_deg=20.0)
    system, glass = one_surface(s)
    res = trace(system, bundle(p, d), glass)
    assert res.valid.all()
    t = _bisect_root(sag_of_r2, p, d, 0.0, 40.0)
    np.testing.assert_allclose(res.pos[1], p + t[:, None] * d, rtol=0, atol=ROOT_TOL_MM)
    hit = res.pos[1]
    np.testing.assert_allclose(hit[:, 2], sag_of_r2(hit[:, 0] ** 2 + hit[:, 1] ** 2), rtol=0, atol=INTERSECT_TOL_MM)


def test_toroidal_cylinder_matches_line_circle_root_independent_of_x():
    radius = 12.0
    s = zt.make_surface(1, "TOROIDAL", curv=1.0 / radius, thickness=50.0)
    p, d = random_rays(500, 6, x=20.0, y=11.0, z0=-5.0, max_deg=10.0)
    d[:, 0] = 0.2  # skew rays: the x component must not matter for a cylinder about x
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    system, glass = one_surface(s)
    res = trace(system, bundle(p, d), glass)
    # circle y² + (z − R)² = R² in the y-z projection
    py, pz, dy, dz = p[:, 1], p[:, 2], d[:, 1], d[:, 2]
    a = dy * dy + dz * dz
    b = py * dy + (pz - radius) * dz
    c = py * py + (pz - radius) ** 2 - radius * radius
    with np.errstate(invalid="ignore"):
        t = (-b - np.sqrt(b * b - a * c)) / a  # NaN: no real root
    hit = p + t[:, None] * d
    real = hit[:, 2] <= radius
    np.testing.assert_array_equal(res.valid, real)
    np.testing.assert_allclose(res.pos[1][real], hit[real], rtol=0, atol=ROOT_TOL_MM)


def test_newton_that_never_settles_reports_no_convergence(monkeypatch):
    # sag z = cbrt(y − 1): Newton on a cube root doubles its error every step
    def cbrt_sag(surface, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        u = y - 1.0
        z = np.cbrt(u)
        with np.errstate(divide="ignore"):
            dz = np.where(u == 0.0, np.inf, 1.0 / (3.0 * np.cbrt(u) ** 2))
        return z, np.zeros_like(z), dz

    monkeypatch.setattr(tracer, "_sag_fn", lambda kind: cbrt_sag)
    system, glass = one_surface(cb(1, thickness=10.0))
    d = np.array([[0.0, 1.0, 1e-9]])
    res = trace(system, bundle([[0.0, 1.5, 0.0]], d), glass)
    assert res.fail_reason.tolist() == [RayFailure.NO_CONVERGENCE]
    assert res.fail_surface.tolist() == [1]
    assert np.isnan(res.pos[1, 0]).all()


# --- refraction, reflection, TIR ---------------------------------------------------------------


@pytest.mark.parametrize("theta_deg", [0.0, 10.0, 30.0, 60.0, 89.0])
def test_plane_refraction_obeys_snell(theta_deg):
    system, glass = one_surface(std(1, 10.0, glass_name="G"), N_BK7_D)
    th = math.radians(theta_deg)
    res = trace(system, bundle([[0.0, 0.0, -1.0]], [[math.sin(th), 0.0, math.cos(th)]]), glass)
    d = res.dir[1, 0]
    sin_t = math.sin(th) / N_BK7_D
    np.testing.assert_allclose(d, (sin_t, 0.0, math.sqrt(1.0 - sin_t * sin_t)), rtol=0, atol=ANGLE_TOL)


def test_sphere_refraction_obeys_snell_with_the_analytic_normal():
    radius = 20.0
    system, glass = one_surface(std(1, 50.0, curv=1.0 / radius, glass_name="G"), N_BK7_D)
    p, d = random_rays(300, 7, x=4.0, y=12.0, max_deg=20.0)
    res = trace(system, bundle(p, d), glass)
    assert res.valid.all()
    hit, d2 = res.pos[1], res.dir[1]
    nrm = (np.array([0.0, 0.0, radius]) - hit) / radius  # inward = along the propagation
    cos1 = np.sum(d * nrm, axis=1)
    cos2 = np.sum(d2 * nrm, axis=1)
    np.testing.assert_allclose(np.sqrt(1 - cos1**2), N_BK7_D * np.sqrt(1 - cos2**2), rtol=0, atol=ANGLE_TOL)
    # incident, normal and refracted rays are coplanar
    np.testing.assert_allclose(np.sum(np.cross(d, nrm) * d2, axis=1), 0.0, atol=ANGLE_TOL)
    np.testing.assert_allclose(np.linalg.norm(d2, axis=1), 1.0, atol=1e-15)


def test_total_internal_reflection_fails_with_tir_and_keeps_the_hit():
    # glass -> air at the back face of a block: 45 deg inside N-BK7 exceeds the 41.25 deg critical angle
    system = zt.build_system([std(0, INF), std(1, 10.0, glass_name="G"), std(2, 10.0), std(3)])
    glass = FakeGlass((1.0, N_BK7_D, 1.0, 1.0))
    s45 = math.sqrt(0.5)
    rays = bundle([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], [[0.0, s45, s45], [0.0, 0.5, math.sqrt(0.75)]])
    res = trace(system, rays, glass, start_surface=2)
    assert res.fail_reason.tolist() == [RayFailure.TIR, RayFailure.OK]
    assert res.fail_surface.tolist() == [2, -1]
    np.testing.assert_allclose(res.pos[1, 0], (0.0, 9.0, 10.0), atol=ROOT_TOL_MM)
    np.testing.assert_allclose(res.opl[1, 0], N_BK7_D * 9.0 * math.sqrt(2.0), atol=OPL_TOL_MM)
    assert np.isnan(res.dir[1, 0]).all() and np.isnan(res.pos[2, 0]).all()


@pytest.mark.parametrize("theta_deg", [0.0, 20.0])
def test_flat_mirror_reflects_and_keeps_a_positive_path(theta_deg):
    th = math.radians(theta_deg)
    system = zt.build_system([std(0, INF), std(1, 30.0), std(2, -20.0, is_mirror=True), std(3)])
    res = trace(system, bundle([[0.0, 0.0, -1.0]], [[0.0, math.sin(th), math.cos(th)]]), FakeGlass((1.0,) * 4))
    np.testing.assert_allclose(res.dir[2, 0], (0.0, math.sin(th), -math.cos(th)), atol=ANGLE_TOL)
    np.testing.assert_allclose(res.pos[3, 0, 2], 10.0, atol=ROOT_TOL_MM)
    np.testing.assert_allclose(res.opl[3, 0], 51.0 / math.cos(th), atol=OPL_TOL_MM)


# --- AC-5 premise: plate lateral shift ----------------------------------------------------------


def _snell_shift(t_mm, incidence_rad, n):
    s = math.sin(incidence_rad)
    return t_mm * s * (1.0 - math.cos(incidence_rad) / math.sqrt(n * n - s * s))


def _plate(variant: str):
    t = AC05["plate_thickness_mm"]
    if variant == "plate":
        surfaces = [std(0, INF), std(1, t, glass_name="N-BK7", is_stop=True), std(2, 20.0), std(3)]
        return zt.build_system(surfaces), 0.0, 2
    if variant == "coordbrk":
        a = AC05["coordbrk_tilt_deg"]
        surfaces = [
            std(0, INF),
            cb(1, tx=a),
            std(2, t, glass_name="N-BK7", is_stop=True),
            std(3),
            cb(4, tx=-a, order=1.0, thickness=20.0),
            std(5),
        ]
        return zt.build_system(surfaces), a, 3
    a = AC05["scbd_tilt_deg"]
    surfaces = [
        std(0, INF),
        std(1, t, glass_name="N-BK7", is_stop=True, before=Decenter(0, 0, a, 0, 0, 0)),
        std(2, 20.0, before=Decenter(0, 0, 0, 0, 0, 0)),
        std(3),
    ]
    return zt.build_system(surfaces), a, 2


@pytest.mark.parametrize("variant", ["plate", "coordbrk", "scbd"])
@pytest.mark.parametrize("theta_deg", AC05["incidence_deg"])
@pytest.mark.parametrize("azimuth", AC05["azimuths"])
def test_plate_lateral_shift_matches_exact_snell(variant, theta_deg, azimuth):
    system, tilt_deg, row = _plate(variant)
    media = tuple(N_BK7_D if s.glass_name else 1.0 for s in system.surfaces)
    th = math.radians(theta_deg)
    d0 = np.array([math.sin(th), 0.0, math.cos(th)]) if azimuth == "x" else np.array([0.0, math.sin(th), math.cos(th)])
    perp = np.array([0.0, 1.0, 0.0]) if azimuth == "x" else np.array([1.0, 0.0, 0.0])
    p = np.array([off * perp - 5.0 * d0 for off in (0.0, 1.0, -1.0)])
    res = trace(system, bundle(p, d0), FakeGlass(media))
    assert res.valid.all()
    a = math.radians(tilt_deg)
    incidence = math.acos(float(d0 @ np.array([0.0, -math.sin(a), math.cos(a)])))
    expected = _snell_shift(AC05["plate_thickness_mm"], incidence, N_BK7_D)
    rel = res.pos[row] - p
    shift = np.linalg.norm(rel - (rel @ d0)[:, None] * d0, axis=1)
    np.testing.assert_allclose(shift, expected, rtol=0, atol=AC05["tol_abs_mm"])
    np.testing.assert_allclose(res.dir[row], np.tile(d0, (3, 1)), rtol=0, atol=1e-12)


def test_plate_shift_at_30_degrees_reproduces_the_published_value():
    # independent N-BK7 Sellmeier at λd so the published 1.97621 mm applies
    lam2 = AC05["lambda_um"] ** 2
    b, c = (1.03961212, 0.231792344, 1.01046945), (0.00600069867, 0.0200179144, 103.560653)
    n = math.sqrt(1.0 + sum(bi * lam2 / (lam2 - ci) for bi, ci in zip(b, c, strict=True)))
    system, _, row = _plate("plate")
    d0 = np.array([0.5, 0.0, math.sqrt(0.75)])
    res = trace(system, bundle([-5.0 * d0], d0), FakeGlass((1.0, n, 1.0, 1.0)))
    rel = res.pos[row, 0] + 5.0 * d0
    shift = np.linalg.norm(rel - (rel @ d0) * d0)
    assert shift == pytest.approx(AC05["shift_at_30deg_mm"], abs=5e-6)  # published value has 6 digits


# --- folded fixtures (AC-7 premises) ----------------------------------------------------------------

C_MPD = -1.153122908714379787e-02
DY_MPD = -3.592102448428e01
MPD124 = zt.build_system(
    [
        std(0, INF),
        std(1, 76.199999999999989),
        std(
            2,
            -43.360512242138306,
            curv=C_MPD,
            conic=-1.0,
            is_mirror=True,
            is_stop=True,
            before=Decenter(0.0, DY_MPD, 0.0, 0.0, 0.0, 0),
            apertures=(Aperture("circ", 0.0, 12.699999999999999, 12.699999999999999, 0.0, -DY_MPD, False),),
        ),
        cb(3, tx=-45.0),
        std(4),
    ]
)
"""tests/data/zmx/MPD124-M01.zmx, hand-built as in tests/unit/geometry/test_frames.py (load.py is W2)."""


def test_mpd124_oap_focuses_a_collimated_beam_to_the_parent_focus():
    yy, xx = np.meshgrid(np.linspace(-14.0, 14.0, 57), np.linspace(-14.0, 14.0, 57))
    p = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, -1.0)], axis=1)
    res = trace(MPD124, bundle(p, [0.0, 0.0, 1.0], wl_um=0.55), FakeGlass((1.0,) * 5))
    inside = np.hypot(p[:, 0], p[:, 1]) <= 12.699999999999999
    np.testing.assert_array_equal(res.valid, inside)
    assert (res.fail_reason[~inside] == RayFailure.VIGNETTED).all()
    assert (res.fail_surface[~inside] == 2).all()
    vertex = np.array([0.0, DY_MPD, 76.199999999999989])
    focus = vertex + (0.0, 0.0, 1.0 / (2.0 * C_MPD))  # paraboloid focus at R/2
    spot = res.pos[-1, inside] - focus
    rms = math.sqrt(np.mean(np.sum(spot**2, axis=1)))
    assert rms <= SCBD["max_mpd124_rms_spot_mm"]
    np.testing.assert_allclose(res.pos[3, inside], np.broadcast_to(focus, spot.shape), rtol=0, atol=1e-9)
    # a paraboloid has equal paths from a plane normal to its axis to the focus
    assert np.ptp(res.opl[-1, inside]) <= OPL_TOL_MM
    # the chief ray (global y = 0) leaves along the image frame's −z (SURF 4 frame, keep rule)
    chief = np.flatnonzero((p[:, 0] == 0.0) & (p[:, 1] == 0.0))[0]
    image_z = np.array(surface_frames(MPD124)[4].matrix)[:3, 2]
    np.testing.assert_allclose(res.dir[-1, chief], -image_z, atol=1e-12)


def test_mpd124_vignetted_rows_keep_the_hit_on_the_mirror_then_nan():
    res = trace(MPD124, bundle([[0.0, 13.5, -1.0]], [0.0, 0.0, 1.0]), FakeGlass((1.0,) * 5))
    assert res.fail_reason.tolist() == [RayFailure.VIGNETTED]
    z = 76.199999999999989 + C_MPD * (13.5 - DY_MPD) ** 2 / 2.0
    np.testing.assert_allclose(res.pos[2, 0], (0.0, 13.5, z), atol=ROOT_TOL_MM)
    assert np.isnan(res.dir[2, 0]).all() and np.isnan(res.pos[3:, 0]).all()


MIRROR_FOLD = zt.build_system(
    [
        std(0, INF),
        std(1, 50.0),
        cb(2, tx=45.0),
        std(3, 0.0, is_mirror=True, is_stop=True),
        cb(4, tx=45.0, thickness=-40.0),
        std(5),
    ]
)
"""tests/data/zmx/mirror_fold.zmx (Zemax fold recipe), hand-built as in test_frames.py."""


def test_mirror_fold_chief_ray_passes_every_vertex():
    res = trace(MIRROR_FOLD, bundle([[0.0, 0.0, -1.0]], [0.0, 0.0, 1.0]), FakeGlass((1.0,) * 6))
    assert res.valid.all()
    origins = np.array([np.array(f.matrix)[:3, 3] for f in surface_frames(MIRROR_FOLD)])
    np.testing.assert_allclose(res.pos[1:, 0], origins[1:], rtol=0, atol=AC07["tol_frame_origin_mm"])
    # unfolded path s (D19): OPL in air minus the 1 mm lead-in equals the vertex s
    np.testing.assert_allclose(
        res.opl[1:, 0] - 1.0, vertex_s_mm(MIRROR_FOLD)[1:], rtol=0, atol=AC07["tol_frame_origin_mm"]
    )
    np.testing.assert_allclose(res.dir[-1, 0], (0.0, 1.0, 0.0), atol=1e-15)


def test_mirror_fold_off_axis_rays_land_on_the_folded_image_plane():
    p = np.array([[2.0, 3.0, -1.0], [-1.0, -4.0, -1.0]])
    res = trace(MIRROR_FOLD, bundle(p, [0.0, 0.0, 1.0]), FakeGlass((1.0,) * 6))
    # 45 deg mirror through (0, 0, 50): hit z = 50 + y; reflected along +y to the plane y = 40
    np.testing.assert_allclose(res.pos[3], [[2.0, 3.0, 53.0], [-1.0, -4.0, 46.0]], atol=1e-12)
    np.testing.assert_allclose(res.pos[5], [[2.0, 40.0, 53.0], [-1.0, 40.0, 46.0]], atol=1e-12)
    np.testing.assert_allclose(res.opl[5], 91.0, atol=OPL_TOL_MM)


# --- PARAXIAL (D1, D18) and apertures (D20) ---------------------------------------------------------


def test_paraxial_converging_lens_focuses_at_plus_f_with_the_element_opl():
    f = 100.0
    system = zt.build_system([std(0, INF), zt.paraxial_surface(1, f, f), std(2)])
    h = np.array([0.0, 1.0, 5.0, -3.0])
    p = np.stack([0.5 * h, h, np.full_like(h, -2.0)], axis=1)
    res = trace(system, bundle(p, [0.0, 0.0, 1.0]), FakeGlass((1.0,) * 3))
    np.testing.assert_allclose(res.pos[2][:, :2], 0.0, atol=1e-12)  # D18 sign test: focus at +f
    np.testing.assert_allclose(res.pos[2][:, 2], f, atol=1e-12)
    rho2 = 1.25 * h * h
    np.testing.assert_allclose(res.opl[1], 2.0 - rho2 / (2.0 * f), atol=OPL_TOL_MM)  # element OPL −r²/(2f)
    np.testing.assert_allclose(res.opl[2], 2.0 - rho2 / (2.0 * f) + np.sqrt(f * f + rho2), atol=OPL_TOL_MM)


def test_paraxial_lens_after_a_mirror_converges_like_cardinal():
    """R2 M4 (lead decision, Zemax): f > 0 converges after a mirror too. Flat mirror at z = 30, PARAXIAL
    f = 100 at z = 10 in mirror space (DISZ −100): focus 100 mm along the reflected direction, z = −90."""
    from optray.paraxial.cardinal import cardinal_points

    f = 100.0
    system = zt.build_system(
        [std(0, INF), std(1, 30.0), std(2, -20.0, is_mirror=True), zt.paraxial_surface(3, f, -f), std(4)]
    )
    glass = FakeGlass((1.0,) * 5)
    card = cardinal_points(system, 0.55, glass, "y")
    assert card.efl_mm == pytest.approx(f, rel=1e-12) and card.bfl_mm == pytest.approx(f, rel=1e-12)
    h = np.array([0.0, 1.0, 2.0, -1.5])
    p = np.stack([0.5 * h, h, np.full_like(h, -1.0)], axis=1)
    res = trace(system, bundle(p, [0.0, 0.0, 1.0], wl_um=0.55), glass)
    assert res.valid.all()
    np.testing.assert_allclose(res.pos[4][:, :2], 0.0, atol=1e-12)
    np.testing.assert_allclose(res.pos[4][:, 2], 10.0 - f, atol=1e-12)
    # element OPL −r²/(2f) has the same (converging) sign as the deflection: 31 + 20 to the lens, then to the focus
    rho2 = 1.25 * h * h
    np.testing.assert_allclose(res.opl[3], 51.0 - rho2 / (2.0 * f), atol=OPL_TOL_MM)
    np.testing.assert_allclose(res.opl[4], 51.0 - rho2 / (2.0 * f) + np.sqrt(f * f + rho2), atol=OPL_TOL_MM)
    # equal OPL across the beam up to the thin-lens r⁴/(8f³) term of the −r²/(2f) element
    assert np.ptp(res.opl[4]) <= np.max(rho2) ** 2 / (8.0 * f**3)


def test_coordbrk_inside_glass_keeps_the_glass_medium():
    """R2 Q1 (lead decision, Zemax): a COORDBRK inherits the previous medium. A zero-tilt break inside an
    N-BK7 lens must trace exactly like the same lens without it."""
    from optray.contracts.glass_types import GlassRecord
    from optray.glass.catalog import GlassCatalog

    record = GlassRecord(
        name="N-BK7",
        catalog="SCHOTT",
        db_path="specs/schott/optical/N-BK7.yml",
        formula="conrady",
        coefficients=(N_BK7_D, 0.0, 0.0),
        wl_range_um=(0.3, 2.5),
        birefringent=False,
    )
    glass = GlassCatalog(lambda: [record])
    plain = zt.build_system(
        [std(0, INF), std(1, 10.0, curv=0.05, glass_name="N-BK7"), std(2, 30.0, curv=-0.02), std(3)]
    )
    broken = zt.build_system(
        [
            std(0, INF),
            std(1, 4.0, curv=0.05, glass_name="N-BK7"),
            cb(2, thickness=6.0),
            std(3, 30.0, curv=-0.02),
            std(4),
        ]
    )
    assert glass.indices(broken, 0.55)[2] == pytest.approx(N_BK7_D)
    p, d = random_rays(200, 9, x=3.0, y=6.0, z0=-5.0, max_deg=10.0)
    a = trace(plain, bundle(p, d, wl_um=0.55), glass)
    b = trace(broken, bundle(p, d, wl_um=0.55), glass)
    assert a.valid.all() and b.valid.all()
    np.testing.assert_allclose(b.pos[[0, 1, 3, 4]], a.pos, rtol=0, atol=ROOT_TOL_MM)
    np.testing.assert_allclose(b.dir[[0, 1, 3, 4]], a.dir, rtol=0, atol=ANGLE_TOL)
    np.testing.assert_allclose(b.opl[[0, 1, 3, 4]], a.opl, rtol=0, atol=OPL_TOL_MM)


def test_paraxial_infinite_focal_length_is_a_plain_plane():
    system = zt.build_system([std(0, INF), zt.paraxial_surface(1, INF, 10.0), std(2)])
    d = np.array([[0.0, 0.1, 1.0]])
    res = trace(system, bundle([[0.0, 1.0, -1.0]], d), FakeGlass((1.0,) * 3))
    np.testing.assert_allclose(res.dir[2, 0], d[0] / np.linalg.norm(d), atol=1e-15)


def test_explicit_apertures_clip_and_semi_diameter_never_does():
    ap = (Aperture("circ", 1.0, 5.0, 5.0, 0.0, 0.0, False), Aperture("rect", 0.0, 0.5, 0.5, 2.0, 0.0, True))
    system = zt.build_system(
        [std(0, INF), std(1, 10.0, apertures=ap), std(2, 10.0, semi_diameter=0.1, semi_diameter_auto=False), std(3)]
    )
    y = np.array([0.0, 3.0, 6.0, 0.0])
    x = np.array([0.0, 0.0, 0.0, 2.0])
    res = trace(system, bundle(np.stack([x, y, np.full(4, -1.0)], 1), [0.0, 0.0, 1.0]), FakeGlass((1.0,) * 4))
    # r < r_min, inside the annulus, outside a, inside the obscuration
    assert res.fail_reason.tolist() == [RayFailure.VIGNETTED, RayFailure.OK, RayFailure.VIGNETTED, RayFailure.VIGNETTED]
    assert res.fail_surface.tolist() == [1, -1, 1, 1]
    assert np.isfinite(res.pos[3, 1]).all()  # SURF 2 DIAM 0.1 does not clip (D20)


def test_paraxial_aperture_vignettes():
    system = zt.build_system([std(0, INF), zt.paraxial_surface(1, 50.0, 50.0, aperture_radius_mm=2.0), std(2)])
    res = trace(system, bundle([[0.0, 1.0, -1.0], [0.0, 3.0, -1.0]], [0.0, 0.0, 1.0]), FakeGlass((1.0,) * 3))
    assert res.fail_reason.tolist() == [RayFailure.OK, RayFailure.VIGNETTED]


def test_frame_after_an_infinite_gap_misses():
    system = zt.build_system([std(0, INF), std(1, INF), std(2)])
    res = trace(system, bundle([[0.0, 0.0, -1.0]], [0.0, 0.0, 1.0]), FakeGlass((1.0,) * 3))
    assert res.fail_reason.tolist() == [RayFailure.MISSED]
    assert res.fail_surface.tolist() == [2]
    np.testing.assert_allclose(res.pos[1, 0], 0.0, atol=0)


def test_ray_exactly_tangent_at_the_vertex_hits_the_vertex():
    """A ray along +y in the vertex plane of a sphere touches it at the vertex (0/0 Newton step, I2 R2 N1)."""
    system, glass = one_surface(zt.make_surface(1, "STANDARD", curv=0.1, thickness=50.0))
    res = trace(system, bundle([0.0, -5.0, 0.0], [0.0, 1.0, 0.0]), glass)
    assert res.fail_reason[0] != RayFailure.NO_CONVERGENCE
    np.testing.assert_allclose(res.pos[1, 0], [0.0, 0.0, 0.0], atol=1e-12)


def test_a_hit_exactly_on_a_hemisphere_rim_fails_at_that_surface():
    """W7 core L3 (Edmund 67-380, R = 0.5, FLAP 0.5, a ray at h = 0.5): the sag gradient is infinite at the rim, so
    no finite normal exists; the ray grazes the surface and is MISSED there (it was OK with a NaN direction and then
    MISSED one surface later). A ray just inside the rim still traces."""
    rim = Aperture("circ", 0.0, 0.5, 0.5, 0.0, 0.0, False)
    system = zt.build_system(
        [std(0, INF), std(1, 1.0, curv=2.0, apertures=(rim,)), std(2, 5.0, curv=-2.0, apertures=(rim,)), std(3)]
    )
    glass = FakeGlass((1.0, 1.4585, 1.0, 1.0))
    res = trace(system, bundle([[0.0, 0.5, -5.0], [0.0, 0.4999, -5.0]], [0.0, 0.0, 1.0]), glass)
    assert res.fail_reason[0] == RayFailure.MISSED and res.fail_surface[0] == 1
    assert np.all(np.isnan(res.dir[1:, 0]))
    assert res.fail_reason[1] == RayFailure.OK and np.all(np.isfinite(res.dir[:, 1]))
    ok = res.fail_reason == RayFailure.OK
    assert np.all(np.isfinite(res.dir[:, ok]))  # no OK ray carries a NaN direction
