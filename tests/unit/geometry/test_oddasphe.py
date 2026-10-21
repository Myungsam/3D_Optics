"""ODDASPHE sag: high-precision values, finite-difference gradients, r -> 0 limit."""

from __future__ import annotations

import tomllib
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np

from optray.contracts import zmx_types as zt
from optray.contracts.zmx_types import Surface
from optray.geometry.sag.oddasphe import sag

AC07 = tomllib.loads((Path(__file__).parents[2] / "data" / "ac_constants.toml").read_text("utf8"))["ac07"]
SAG_TOL = AC07["tol_vertex_on_sag_mm"]
CONE_SLOPE_RTOL = 1e-14  # axicon slope is a constant; one ulp of PARM 1
ZERO_SLOPE_ATOL = 1e-15  # gy on the y = 0 line
GRAD_FD_RTOL = 1e-6  # central difference, h = 1e-6
GRAD_FD_ATOL = 1e-8
ORIGIN_SLOPE_RTOL = 1e-12  # r down to 1e-12 mm: slope still the cone slope


def make_odd(curv, conic, parm) -> Surface:
    return zt.make_surface(2, "ODDASPHE", curv=curv, conic=conic, parm=tuple(parm), semi_diameter=12.7)


# AX2510-A SURF 2 (tests/data/zmx/AX2510-A.zmx): pure cone z = PARM1 * r
AX = make_odd(0.0, 0.0, [(i, -1.763269807085e-01 if i == 1 else 0.0) for i in range(1, 9)])
# Mixed surface exercising conic base and every odd/even power
MIX = make_odd(
    0.02, -0.7, [(1, 1e-3), (2, -2e-4), (3, 3e-5), (4, -4e-6), (5, 5e-7), (6, -6e-8), (7, 7e-9), (8, -8e-10)]
)


def ref_sag(c, k, betas, r):
    getcontext().prec = 60
    c, k, r = Decimal(c), Decimal(k), Decimal(r)
    z = c * r * r / (1 + (1 - (1 + k) * c * c * r * r).sqrt())
    for i, b in betas:
        z += Decimal(b) * r**i
    return float(z)


def test_axicon_cone_matches_high_precision():
    r = np.array([0.0, 0.5, 3.0, 12.7])
    z, gx, gy = sag(AX, r, np.zeros_like(r))
    for ri, zi in zip(r, z, strict=True):
        assert abs(zi - ref_sag(0.0, 0.0, [(1, -1.763269807085e-01)], ri)) < SAG_TOL
    np.testing.assert_allclose(gx[1:], -1.763269807085e-01, rtol=CONE_SLOPE_RTOL)
    np.testing.assert_allclose(gy, 0.0, atol=ZERO_SLOPE_ATOL)


def test_mixed_matches_high_precision():
    betas = [(i, v) for i, v in MIX.parm]
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-8, 8, 50), rng.uniform(-8, 8, 50)
    z, _, _ = sag(MIX, x, y)
    for xi, yi, zi in zip(x, y, z, strict=True):
        r = float(np.hypot(xi, yi))
        assert abs(zi - ref_sag(MIX.curv, MIX.conic, betas, r)) < SAG_TOL


def test_gradient_matches_finite_difference():
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-8, 8, 100), rng.uniform(-8, 8, 100)
    h = 1e-6
    for surf in (AX, MIX):
        _, gx, gy = sag(surf, x, y)
        fx = (sag(surf, x + h, y)[0] - sag(surf, x - h, y)[0]) / (2 * h)
        fy = (sag(surf, x, y + h)[0] - sag(surf, x, y - h)[0]) / (2 * h)
        np.testing.assert_allclose(gx, fx, rtol=GRAD_FD_RTOL, atol=GRAD_FD_ATOL)
        np.testing.assert_allclose(gy, fy, rtol=GRAD_FD_RTOL, atol=GRAD_FD_ATOL)


def test_origin_limit_is_finite():
    z, gx, gy = sag(AX, np.array([0.0]), np.array([0.0]))
    assert z[0] == 0.0 and gx[0] == 0.0 and gy[0] == 0.0
    z, gx, gy = sag(MIX, np.array([0.0]), np.array([0.0]))
    assert z[0] == 0.0 and np.isfinite(gx[0]) and np.isfinite(gy[0])
    # near-origin points approach the cone slope, never overflow
    tiny = np.array([1e-150, 1e-12, 1e-6])
    _, gx, gy = sag(AX, tiny, np.zeros(3))
    np.testing.assert_allclose(gx, -1.763269807085e-01, rtol=ORIGIN_SLOPE_RTOL)
    assert np.all(np.isfinite(gy))


def test_reduces_to_conic_when_betas_zero():
    zero = make_odd(0.02, -0.7, [])
    z, gx, _ = sag(zero, np.array([3.0]), np.array([4.0]))
    assert abs(z[0] - ref_sag(0.02, -0.7, [], 5.0)) < SAG_TOL
    assert np.isfinite(gx[0])


def test_nan_outside_conic_domain():
    sph = make_odd(0.1, 0.0, [(1, 1e-3)])  # R = 10 mm
    z, gx, gy = sag(sph, np.array([9.0, 11.0]), np.array([0.0, 0.0]))
    assert np.isfinite(z[0])
    assert np.isnan(z[1]) and np.isnan(gx[1]) and np.isnan(gy[1])


def test_broadcast_and_shape():
    x = np.linspace(-5, 5, 7)[:, None]
    y = np.linspace(-5, 5, 5)[None, :]
    z, gx, gy = sag(MIX, x, y)
    assert z.shape == gx.shape == gy.shape == (7, 5)
    zs, _, _ = sag(MIX, np.array(3.0), np.array(-2.0))
    assert zs.shape == ()
