"""TOROIDAL sag (plan M2: y curve + y²…y¹⁴, rotation radius PARM 1)."""

from __future__ import annotations

import numpy as np
import pytest

from optray.contracts import zmx_types as zt
from optray.contracts.zmx_types import Surface
from optray.geometry.sag.toroidal import sag


def tor(curv, conic=0.0, parm=(), **kw) -> Surface:
    return zt.make_surface(1, "TOROIDAL", curv=curv, conic=conic, parm=tuple(parm), **kw)


# 45-940 SURF 1 (tests/data/zmx/45-940.zmx): c = 2/3, all PARM 0
EO = tor(6.666666666666666297e-01, parm=tuple((i, 0.0) for i in range(9)))
ASPH = tor(0.02, -0.5, ((1, 0.0), (2, 1e-6), (3, -2e-9), (8, 1e-22)))
ROT = tor(0.02, -0.5, ((1, 80.0), (2, 1e-6), (3, -2e-9)))
ROT_NEG = tor(-0.02, 0.0, ((1, -60.0),))


def fd(s, x, y, h=1e-3):
    gx = (sag(s, x + h, y)[0] - sag(s, x - h, y)[0]) / (2 * h)
    gy = (sag(s, x, y + h)[0] - sag(s, x, y - h)[0]) / (2 * h)
    return gx, gy


def test_cylinder_matches_circle_and_is_x_independent():
    y = np.linspace(-1.4, 1.4, 15)
    x = np.linspace(-1.5, 1.5, 15)
    z0, gx0, gy0 = sag(EO, np.zeros_like(y), y)
    c = EO.curv
    np.testing.assert_allclose(z0, (1 - np.sqrt(1 - c * c * y * y)) / c, atol=1e-14)
    for xv in x:
        z, gx, gy = sag(EO, np.full_like(y, xv), y)
        np.testing.assert_array_equal(z, z0)
        np.testing.assert_array_equal(gy, gy0)
        assert not gx.any()


def test_vertex():
    for s in (EO, ASPH, ROT, ROT_NEG):
        z, gx, gy = sag(s, np.array([0.0]), np.array([0.0]))
        assert (z[0], gx[0], gy[0]) == (0.0, 0.0, 0.0)


def test_asphere_polynomial_terms():
    y = np.array([0.0, 3.0, 7.0])
    c, k = ASPH.curv, ASPH.conic
    ref = c * y**2 / (1 + np.sqrt(1 - (1 + k) * c * c * y**2)) + 1e-6 * y**2 - 2e-9 * y**4 + 1e-22 * y**14
    np.testing.assert_allclose(sag(ASPH, 0 * y, y)[0], ref, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("s", [EO, ASPH, ROT, ROT_NEG])
def test_gradients_match_finite_differences(s):
    rng = np.random.default_rng(0)
    lim = 0.6 if s is EO else 4.0  # EO circle ends at |y| = 1/c = 1.5; stay clear of the FD truncation error near it
    x = rng.uniform(-lim, lim, 40)
    y = rng.uniform(-lim, lim, 40)
    _, gx, gy = sag(s, x, y)
    fx, fy = fd(s, x, y, 1e-5 if s.parm_dense(1)[0] == 0.0 else 1e-3)  # rotated: large z, roundoff dominates
    np.testing.assert_allclose(gx, fx, atol=1e-8)
    np.testing.assert_allclose(gy, fy, atol=1e-8)


def test_rotation_radius_x_curvature_and_torus():
    # x-curvature at the vertex is 1/R
    x = np.array([1e-3])
    for r in (80.0, -60.0):
        s = tor(0.0, parm=((1, r),))
        np.testing.assert_allclose(sag(s, x, 0 * x)[0], x * x / (2 * r), rtol=1e-6)
    # points lie on a circle of radius |R - zy| about the axis at z = R
    x = np.linspace(-5, 5, 9)
    y = np.linspace(-3, 3, 9)
    z = sag(ROT, x, y)[0]
    # zy from the y curve of the same surface with R = 0
    cyl = tor(0.02, -0.5, ((1, 0.0), (2, 1e-6), (3, -2e-9)))
    zy = sag(cyl, 0 * y, y)[0]
    np.testing.assert_allclose((80.0 - z) ** 2 + x**2, (80.0 - zy) ** 2, rtol=1e-12)


def test_imaginary_root_is_nan():
    z, gx, gy = sag(tor(0.5), np.array([0.0]), np.array([3.0]))  # |y| > 1/c
    assert np.isnan(z[0]) and np.isnan(gy[0])
    z, _, _ = sag(ROT, np.array([200.0]), np.array([0.0]))  # |x| > |R - zy|
    assert np.isnan(z[0])


def test_broadcast_and_shapes():
    x = np.linspace(-1, 1, 4)[:, None]
    y = np.linspace(-1, 1, 5)[None, :]
    for s in (EO, ROT):
        z, gx, gy = sag(s, x, y)
        assert z.shape == gx.shape == gy.shape == (4, 5)
