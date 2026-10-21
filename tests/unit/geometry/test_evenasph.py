"""EVENASPH sag/normal/intersection (plan M2, AC-7 tolerances from ac_constants [ac07])."""

from __future__ import annotations

import time
import tomllib
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.optics_types import RayFailure
from optray.contracts.zmx_types import Surface
from optray.geometry.sag.evenasph import intersect, normal, sag, sag_gradient

AC07 = tomllib.loads((Path(__file__).parents[2] / "data" / "ac_constants.toml").read_text("utf8"))["ac07"]
SAG_TOL = AC07["tol_vertex_on_sag_mm"]


def make_surface(curv, conic, parm=(), semi_diameter=50.0) -> Surface:
    return Surface(
        index=1, kind="EVENASPH", curv=curv, conic=conic, parm=tuple(parm), xdat=(), thickness=0.0,
        glass_name=None, is_mirror=False, model_glass=None, semi_diameter=semi_diameter,
        semi_diameter_auto=False, apertures=(), before=None, after=None, is_stop=False,
    )


# AL100200G SURF 1 (tests/data/zmx/AL100200G.zmx)
AL = make_surface(
    9.625146704175739643e-03, -1.0, ((1, 0.0), (2, 4.7161598299657301e-08), (3, 6.9611893658457779e-13)),
    semi_diameter=42.5,
)


def ref_sag_decimal(c, k, alphas, r):
    """Independent 60-digit evaluation of the sag formula."""
    getcontext().prec = 60
    c, k, r = Decimal(c), Decimal(k), Decimal(r)
    r2 = r * r
    z = c * r2 / (1 + (1 - (1 + k) * c * c * r2).sqrt())
    for i, a in alphas:
        z += Decimal(a) * r2**i
    return float(z)


def test_paraboloid_closed_form():
    c = 0.02
    s = make_surface(c, -1.0)
    x = np.linspace(-20, 20, 41)[:, None]
    y = np.linspace(-15, 15, 31)[None, :]
    expected = c * (x**2 + y**2) / 2
    assert np.max(np.abs(sag(s, x, y) - expected)) < 1e-13


def test_sphere_closed_form():
    s = make_surface(0.01, 0.0)
    r = np.array([0.0, 10.0, 50.0])
    R = 100.0
    assert np.allclose(sag(s, r, 0 * r), R - np.sqrt(R * R - r * r), atol=1e-12)


@pytest.mark.parametrize("h", [0.0, 1.0, 10.0, 30.0, 42.5])
def test_al100200g_sag_vs_decimal(h):
    ref = ref_sag_decimal(AL.curv, AL.conic, [(2, AL.parm[1][1]), (3, AL.parm[2][1])], h)
    got = float(sag(AL, np.array([h]), np.array([0.0]))[0])
    assert abs(got - ref) <= SAG_TOL
    # rotational symmetry
    got_d = float(sag(AL, np.array([h / np.sqrt(2)]), np.array([h / np.sqrt(2)]))[0])
    assert abs(got_d - ref) <= SAG_TOL


def test_all_eight_parm_terms():
    parm = tuple((i, 1e-3 / 10**i) for i in range(1, 9))
    s = make_surface(0.01, -0.5, parm)
    h = 7.0
    ref = ref_sag_decimal(s.curv, s.conic, list(parm), h)
    assert abs(float(sag(s, np.array([h]), np.array([0.0]))[0]) - ref) < 1e-12


def test_normal_vs_finite_difference():
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-30, 30, (2, 200))
    e = 1e-5
    fx = (sag(AL, x + e, y) - sag(AL, x - e, y)) / (2 * e)
    fy = (sag(AL, x, y + e) - sag(AL, x, y - e)) / (2 * e)
    gx, gy = sag_gradient(AL, x, y)
    assert np.max(np.abs(gx - fx)) < 1e-8 and np.max(np.abs(gy - fy)) < 1e-8
    n = normal(AL, x, y)
    assert np.allclose(np.linalg.norm(n, axis=-1), 1.0, atol=1e-15)
    ref = np.stack([-fx, -fy, np.ones_like(fx)], -1)
    ref /= np.linalg.norm(ref, axis=-1, keepdims=True)
    assert np.max(np.abs(n - ref)) < 1e-8


def _rays(n, rng, tilt=0.2, span=35.0):
    pos = np.zeros((n, 3))
    pos[:, :2] = rng.uniform(-span, span, (n, 2))
    pos[:, 2] = -5.0
    d = np.stack([rng.uniform(-tilt, tilt, n), rng.uniform(-tilt, tilt, n), np.ones(n)], -1)
    return pos, d / np.linalg.norm(d, axis=-1, keepdims=True)


def test_intersection_residual():
    pos, d = _rays(5000, np.random.default_rng(2))
    t, pts, fail = intersect(AL, pos, d)
    ok = fail == RayFailure.OK
    assert ok.mean() > 0.9
    resid = np.abs(pts[ok, 2] - sag(AL, pts[ok, 0], pts[ok, 1]))
    assert resid.max() <= 1e-9
    assert np.allclose(pts[ok], pos[ok] + t[ok, None] * d[ok], atol=1e-12)


def test_intersection_miss_beyond_semi_diameter():
    pos = np.array([[0.0, 0.0, -1.0], [60.0, 0.0, -1.0], [-45.0, 0.0, -1.0]])
    d = np.tile([0.0, 0.0, 1.0], (3, 1))
    _, pts, fail = intersect(AL, pos, d)
    assert list(fail) == [RayFailure.OK, RayFailure.MISSED, RayFailure.MISSED]
    assert np.isnan(pts[1]).all()


def test_intersection_miss_imaginary_root():
    s = make_surface(0.1, 0.0, semi_diameter=100.0)  # R = 10, sphere exists only for r <= 10
    pos = np.array([[12.0, 0.0, -1.0]])
    _, _, fail = intersect(s, pos, np.array([[0.0, 0.0, 1.0]]))
    assert fail[0] == RayFailure.MISSED


def test_parallel_ray_is_miss():
    _, _, fail = intersect(AL, np.array([[1.0, 0.0, -1.0]]), np.array([[1.0, 0.0, 0.0]]))
    assert fail[0] != RayFailure.OK


@pytest.mark.perf
def test_timing_512_squared():
    n = 512 * 512
    pos, d = _rays(n, np.random.default_rng(3), tilt=0.05, span=40.0)
    intersect(AL, pos[:1000], d[:1000])
    t0 = time.perf_counter()
    _, _, fail = intersect(AL, pos, d)
    dt = time.perf_counter() - t0
    print(f"intersect {n} rays: {dt:.3f} s, ok={np.mean(fail == 0):.3f}")
    assert dt < 2.0
