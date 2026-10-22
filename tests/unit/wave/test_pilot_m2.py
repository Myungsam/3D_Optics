"""Routing pilot from ray second moments (wave/pilot_m2.py): reference sphere, embedded-M² Q, Nyquist ratio."""

import math

import numpy as np
import pytest

from optray.contracts.wave_types import NYQUIST_GRADIENT_LIMIT, sphere_exact_phase
from optray.wave import pilot_m2 as pm

WL_UM = 0.6328
K0 = 2.0 * math.pi / (WL_UM * 1e-3)
REL = 1e-6  # numerics of the fit (deterministic rays, no sampling)


def _fan(w, half, n=61):
    """Ray grid over ±half with the Gaussian weights of a 1/e² radius w (input intensity)."""
    g = np.linspace(-half, half, n)
    x, y = (a.ravel() for a in np.meshgrid(g, g))
    return np.stack([x, y], axis=1), np.exp(-2.0 * (x * x + y * y) / (w * w))


def test_sphere_cosines_are_the_gradient_of_the_sphere_exact_reference():
    x, y = np.array([0.0, 3.0, -2.0, 7.5]), np.array([0.0, -1.0, 4.0, 2.5])
    for radii in ((40.0, 40.0), (-25.0, 60.0), (math.inf, -30.0)):
        c = tuple(0.0 if math.isinf(r) else 1.0 / r for r in radii)
        a, b = pm.sphere_cosines(x, y, c)
        h = 1e-5
        # OPL = n·F and φ = −k0·n·F, so (α, β) = −∇φ/(k0·n)
        da = -(sphere_exact_phase(x + h, y, radii, K0, 1.0) - sphere_exact_phase(x - h, y, radii, K0, 1.0)) / (
            2 * h * K0
        )
        db = -(sphere_exact_phase(x, y + h, radii, K0, 1.0) - sphere_exact_phase(x, y - h, radii, K0, 1.0)) / (
            2 * h * K0
        )
        np.testing.assert_allclose(a, da, atol=1e-9)
        np.testing.assert_allclose(b, db, atol=1e-9)


def test_unaberrated_gaussian_gives_back_its_own_pilot():
    """Rays of an ideal converging sphere (R = −40 mm) weighted by a w = 2 mm Gaussian: the reference is that
    sphere, M² = 1, and the embedded Q is the Gaussian's, Q⁻¹ = n/R − i·λ0/(π·w²) (the size from the ray moments)."""
    n, radius, w = 1.0, -40.0, 2.0
    xy, weight = _fan(w, 3.0 * w)
    a, b = pm.sphere_cosines(xy[:, 0], xy[:, 1], (1.0 / radius, 1.0 / radius))
    fit = pm.fit_route(xy, n * np.stack([a, b], axis=1), weight, n, K0)
    assert fit is not None
    assert fit.curvature == pytest.approx((1.0 / radius, 1.0 / radius), rel=REL)
    assert fit.residual < 1e-12 and fit.m2 == pytest.approx(1.0, rel=REL)
    lit = weight >= pm.LIT_WEIGHT
    sigma2 = float(np.sum(weight[lit] * xy[lit, 0] ** 2) / np.sum(weight[lit]))
    expected = n / radius - 1j * (WL_UM * 1e-3) / (math.pi * 4.0 * sigma2)
    np.testing.assert_allclose(np.linalg.inv(fit.q), np.diag([expected, expected]), rtol=REL)
    assert 4.0 * sigma2 == pytest.approx(w * w, rel=1e-3)  # the moments see the w of the Gaussian


def test_spherical_aberration_takes_the_minimax_sphere_and_reports_an_embedded_m2():
    """Rays of R = −45 mm plus a cubic (spherical-aberration) direction error δu = κ·r²·r: the minimax sphere leaves a
    smaller largest residual than the least-squares curvature; M² = 2k0·σx·√D (one axis) and the embedded Gaussian
    has G = √D/σx, so Im Q⁻¹ = −G."""
    n, radius, w, kappa = 1.0, -45.0, 5.0, -2e-5
    xy, weight = _fan(w, 3.0 * w, n=81)
    x, y = xy[:, 0], xy[:, 1]
    a, b = pm.sphere_cosines(x, y, (1.0 / radius, 1.0 / radius))
    r2 = x * x + y * y
    u = n * np.stack([a, b], axis=1) + kappa * r2[:, None] * xy
    fit = pm.fit_route(xy, u, weight, n, K0)
    lit = weight >= pm.LIT_WEIGHT * weight.max()
    c_ls = float(np.sum(weight[lit] * x[lit] * u[lit, 0]) / np.sum(weight[lit] * x[lit] ** 2))
    a_ls, b_ls = pm.sphere_cosines(x[lit], y[lit], (c_ls, c_ls))
    worst_ls = float(np.max(np.hypot(u[lit, 0] - a_ls, u[lit, 1] - b_ls)))
    assert fit.residual < 0.5 * worst_ls
    assert fit.curvature[0] == pytest.approx(fit.curvature[1], rel=1e-4)
    assert fit.m2 > pm.M2_ROUTE_MIN
    q_inv = np.linalg.inv(fit.q)
    assert q_inv.real == pytest.approx(np.diag(fit.curvature), rel=1e-12)
    assert q_inv[0, 0].imag < 0.0 and abs(q_inv[0, 1].imag) < 1e-9 * abs(q_inv[0, 0].imag)
    # one-axis identity of the embedded Gaussian: (−Im Q⁻¹)·σx² = M²/(2k0) on the beam's principal axis
    w_lit = weight[lit]
    sx2 = float(np.sum(w_lit * (x[lit] - np.sum(w_lit * x[lit]) / w_lit.sum()) ** 2) / w_lit.sum())
    assert -q_inv[0, 0].imag * sx2 == pytest.approx(fit.m2 / (2.0 * K0), rel=1e-6)
    assert pm.nyquist_ratio(fit, K0, 0.01) == pytest.approx(K0 * fit.residual * 0.01 / NYQUIST_GRADIENT_LIMIT)


def test_rotated_astigmatic_spread_keeps_its_cross_terms():
    """An extra direction spread only along the 45° diagonal (a rotated astigmatic beam): Im Q⁻¹ carries the
    off-diagonal term of the diagonal spread, Re Q⁻¹ stays the (axis-aligned) reference sphere."""
    n, radius, w = 1.0, -60.0, 2.0
    xy, weight = _fan(w, 3.0 * w)
    x, y = xy[:, 0], xy[:, 1]
    a, b = pm.sphere_cosines(x, y, (1.0 / radius, 1.0 / radius))
    s = 1e-3 * np.sin(7.0 * (x + y))  # direction noise along (1, 1)/√2
    u = np.stack([n * a + s, n * b + s], axis=1)
    q_inv = np.linalg.inv(pm.fit_route(xy, u, weight, n, K0).q)
    g = -q_inv.imag
    assert g[0, 1] > 0.1 * g[0, 0]
    vals, vecs = np.linalg.eigh(g)
    assert abs(abs(vecs[0, 1]) - abs(vecs[1, 1])) < 1e-6  # the wide principal axis is the diagonal
    assert abs(q_inv.real[0, 1]) < 1e-12 * abs(q_inv.real[0, 0])


def test_too_few_lit_rays_give_no_fit():
    xy = np.array([[0.0, 0.0], [1.0, 0.0]])
    assert pm.fit_route(xy, np.zeros((2, 2)), np.ones(2), 1.0, K0) is None
