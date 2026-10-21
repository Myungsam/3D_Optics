"""STANDARD (conic) sag/gradient/normal and the shared plane sag (plan M2)."""

from __future__ import annotations

from decimal import Decimal, getcontext

import numpy as np
import pytest

from optray.contracts import zmx_types as zt
from optray.contracts.zmx_types import Surface
from optray.geometry.sag.standard import normal, plane_sag, sag

TOL = 1e-9
UNIT_TOL = 1e-14  # unit-normal components: a few ulp of O(1) values
PARABOLA_TOL = 1e-13  # mm; c<=0.05 paraboloid z and slope at r<=10
CONIC_EQ_TOL = 1e-8  # conic-equation residual, R ~ 1e2 so terms are O(1e3)
GRAD_FD_TOL = 1e-8  # central difference, h = 1e-5
SYMMETRY_TOL = 1e-14  # mm; sag at (r, 0) vs (r/sqrt2, r/sqrt2)
SPHERE_NORMAL_TOL = 1e-12  # normal vs direction to the centre


def make_surface(curv, conic=0.0, kind="STANDARD") -> Surface:
    return zt.make_surface(1, kind, curv=curv, conic=conic, semi_diameter=50.0)


def ref_sag_decimal(c, k, r):
    getcontext().prec = 60
    c, k, r = Decimal(c), Decimal(k), Decimal(r)
    r2 = r * r
    return float(c * r2 / (1 + (1 - (1 + k) * c * c * r2).sqrt()))


@pytest.mark.parametrize(
    ("c", "k"),
    [(0.02, 0.0), (-0.0125, 0.0), (0.01, -0.5), (0.01, 2.0), (0.02, -1.0), (0.01, -2.5), (-0.03, -4.0)],
)
def test_closed_form_vs_high_precision(c, k):
    r = np.linspace(0.0, 25.0, 26)
    z, _, _ = sag(make_surface(c, k), r, np.zeros_like(r))
    ref = np.array([ref_sag_decimal(c, k, float(v)) for v in r])
    assert np.max(np.abs(z - ref)) < TOL


def test_sphere_exact():
    R = 50.0
    r = np.array([0.0, 5.0, 20.0, 40.0])
    z, _, _ = sag(make_surface(1 / R), r, 0 * r)
    assert np.max(np.abs(z - (R - np.sqrt(R * R - r * r)))) < TOL


def test_paraboloid_closed_form():
    c = 0.02
    x = np.linspace(-20, 20, 41)[:, None]
    y = np.linspace(-15, 15, 31)[None, :]
    z, gx, gy = sag(make_surface(c, -1.0), x, y)
    assert np.max(np.abs(z - c * (x**2 + y**2) / 2)) < PARABOLA_TOL
    assert np.max(np.abs(gx - c * x)) < PARABOLA_TOL
    assert np.max(np.abs(gy - c * y)) < PARABOLA_TOL


def test_hyperbola_closed_form():
    c, k = 0.01, -3.0
    R = 1 / c
    r = np.linspace(0, 60, 13)
    z, _, _ = sag(make_surface(c, k), r, 0 * r)
    # conic equation: (1+k) z² - 2 R z + r² = 0
    assert np.max(np.abs((1 + k) * z**2 - 2 * R * z + r**2)) < CONIC_EQ_TOL
    assert np.all(np.isfinite(z))  # no domain limit for k < -1


@pytest.mark.parametrize(("c", "k"), [(0.02, 0.0), (0.01, -0.5), (0.02, -1.0), (0.01, -3.0), (-0.015, 1.5)])
def test_gradient_vs_finite_difference(c, k):
    s = make_surface(c, k)
    rng = np.random.default_rng(1)
    x = rng.uniform(-20, 20, 50)
    y = rng.uniform(-20, 20, 50)
    h = 1e-5
    _, gx, gy = sag(s, x, y)
    fx = (sag(s, x + h, y)[0] - sag(s, x - h, y)[0]) / (2 * h)
    fy = (sag(s, x, y + h)[0] - sag(s, x, y - h)[0]) / (2 * h)
    assert np.max(np.abs(gx - fx)) < GRAD_FD_TOL
    assert np.max(np.abs(gy - fy)) < GRAD_FD_TOL


def test_flat_surface_curv_zero():
    x = np.linspace(-10, 10, 7)
    y = np.linspace(3, -3, 7)
    for k in (0.0, -1.0, 5.0):
        z, gx, gy = sag(make_surface(0.0, k), x, y)
        assert np.all(z == 0) and np.all(gx == 0) and np.all(gy == 0)


def test_vertex_and_symmetry():
    s = make_surface(0.03, -0.4)
    z, gx, gy = sag(s, np.array([0.0]), np.array([0.0]))
    assert z[0] == 0 and gx[0] == 0 and gy[0] == 0
    za = sag(s, np.array([3.0]), np.array([4.0]))[0]
    zb = sag(s, np.array([-5.0]), np.array([0.0]))[0]
    assert abs(za[0] - zb[0]) < SYMMETRY_TOL


def test_nan_beyond_sphere_hemisphere():
    s = make_surface(0.1)  # R = 10
    z, gx, gy = sag(s, np.array([9.9, 10.5]), np.array([0.0, 0.0]))
    assert np.isfinite(z[0])
    assert np.isnan(z[1]) and np.isnan(gx[1]) and np.isnan(gy[1])


def test_broadcast_and_scalar_shapes():
    s = make_surface(0.02, -0.3)
    z, gx, gy = sag(s, np.linspace(-5, 5, 4)[:, None], np.linspace(-5, 5, 6)[None, :])
    assert z.shape == gx.shape == gy.shape == (4, 6)
    z0, _, _ = sag(s, 1.0, 2.0)
    assert np.shape(z0) == ()


def test_normal_unit_and_direction():
    s = make_surface(0.02, -0.5)
    x = np.array([0.0, 5.0, -8.0])
    y = np.array([0.0, 3.0, 2.0])
    n = normal(s, x, y)
    assert n.shape == (3, 3)
    assert np.allclose(np.linalg.norm(n, axis=-1), 1.0, atol=UNIT_TOL)
    assert np.all(n[:, 2] > 0)
    assert np.allclose(n[0], [0, 0, 1])
    # perpendicular to the surface tangents
    _, gx, gy = sag(s, x, y)
    assert np.allclose(np.sum(n * np.stack([np.ones(3), np.zeros(3), gx], -1), -1), 0, atol=UNIT_TOL)
    assert np.allclose(np.sum(n * np.stack([np.zeros(3), np.ones(3), gy], -1), -1), 0, atol=UNIT_TOL)


def test_sphere_normal_points_to_center():
    R = 40.0
    s = make_surface(1 / R)
    x, y = np.array([6.0]), np.array([8.0])
    z, _, _ = sag(s, x, y)
    n = normal(s, x, y)[0]
    to_center = np.array([-6.0, -8.0, R - z[0]]) / R
    assert np.allclose(n, to_center, atol=SPHERE_NORMAL_TOL)


def test_normal_is_finite_at_the_conic_rim():
    s = make_surface(0.25)  # R = 4 (c, c² and r² exact in binary): q = 0 at r = 4, the surface is vertical
    n = normal(s, np.array([4.0, 0.0, -4.0]), np.array([0.0, 4.0, 0.0]))
    assert np.isfinite(n).all()
    assert np.allclose(n, [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]], atol=UNIT_TOL)


@pytest.mark.parametrize("kind", ["COORDBRK", "PARAXIAL"])
def test_plane_sag(kind):
    s = make_surface(0.05, -2.0, kind=kind)
    x = np.linspace(-9, 9, 5)[:, None]
    y = np.linspace(-4, 4, 3)[None, :]
    z, gx, gy = plane_sag(s, x, y)
    assert z.shape == gx.shape == gy.shape == (5, 3)
    assert not z.any() and not gx.any() and not gy.any()
