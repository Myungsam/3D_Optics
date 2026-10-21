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
CYL_TOL = 1e-14  # mm; cylinder vs analytic circle, |y| <= 1.4
SAG_RTOL = 1e-13  # asphere polynomial terms vs direct evaluation
SAG_ATOL = 1e-15  # mm
GRAD_FD_TOL = 1e-8  # central difference vs analytic gradient
VERTEX_CURVATURE_RTOL = 1e-6  # x = 1e-3: sag ~ x^2/2R plus O(x^4) terms
TORUS_RTOL = 1e-12  # circle identity (R - z)^2 + x^2 = (R - zy)^2
CIRCLE_TOL = 1e-10  # mm; circle-identity residual after sqrt of O(10) values (double precision, ~1e-14 observed)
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
    np.testing.assert_allclose(z0, (1 - np.sqrt(1 - c * c * y * y)) / c, atol=CYL_TOL)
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
    np.testing.assert_allclose(sag(ASPH, 0 * y, y)[0], ref, rtol=SAG_RTOL, atol=SAG_ATOL)


@pytest.mark.parametrize("s", [EO, ASPH, ROT, ROT_NEG])
def test_gradients_match_finite_differences(s):
    rng = np.random.default_rng(0)
    lim = 0.6 if s is EO else 4.0  # EO circle ends at |y| = 1/c = 1.5; stay clear of the FD truncation error near it
    x = rng.uniform(-lim, lim, 40)
    y = rng.uniform(-lim, lim, 40)
    _, gx, gy = sag(s, x, y)
    fx, fy = fd(s, x, y, 1e-5 if s.parm_dense(1)[0] == 0.0 else 1e-3)  # rotated: large z, roundoff dominates
    np.testing.assert_allclose(gx, fx, atol=GRAD_FD_TOL)
    np.testing.assert_allclose(gy, fy, atol=GRAD_FD_TOL)


def test_rotation_radius_x_curvature_and_torus():
    # x-curvature at the vertex is 1/R
    x = np.array([1e-3])
    for r in (80.0, -60.0):
        s = tor(0.0, parm=((1, r),))
        np.testing.assert_allclose(sag(s, x, 0 * x)[0], x * x / (2 * r), rtol=VERTEX_CURVATURE_RTOL)
    # points lie on a circle of radius |R - zy| about the axis at z = R
    x = np.linspace(-5, 5, 9)
    y = np.linspace(-3, 3, 9)
    z = sag(ROT, x, y)[0]
    # zy from the y curve of the same surface with R = 0
    cyl = tor(0.02, -0.5, ((1, 0.0), (2, 1e-6), (3, -2e-9)))
    zy = sag(cyl, 0 * y, y)[0]
    np.testing.assert_allclose((80.0 - z) ** 2 + x**2, (80.0 - zy) ** 2, rtol=TORUS_RTOL)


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


def test_y_curve_crossing_the_rotation_axis_stays_continuous():
    # zy = 0.1 y^2 passes z = R = 5 at |y| = sqrt(50); beyond it R - zy < 0 and the sheet flips side.
    s = tor(0.2, -1.0, ((1, 5.0),))
    y = np.linspace(5.0, 9.0, 41)
    zy = 0.1 * y * y
    z, _, gy = sag(s, np.zeros_like(y), y)
    np.testing.assert_allclose(z, zy, atol=CIRCLE_TOL)  # x = 0 follows the y curve through the crossing
    np.testing.assert_allclose(gy, 0.2 * y, atol=CIRCLE_TOL)
    x = np.full_like(y, 0.5)
    z, _, _ = sag(s, x, y)
    w = 5.0 - zy
    ok = np.abs(w) > 0.6  # |R - zy| < |x| has no real root (NaN)
    assert (w[ok] > 0).any() and (w[ok] < 0).any()  # both sides of the axis are exercised
    np.testing.assert_allclose((5.0 - z[ok]) ** 2 + x[ok] ** 2, w[ok] ** 2, atol=CIRCLE_TOL)
    assert np.all(np.sign(z[ok] - 5.0) == np.sign(-w[ok]))  # the root keeps the side of R - zy
