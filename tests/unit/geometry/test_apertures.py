"""Aperture clipping and anti-aliased mask (D20; AC-10 clip loss from ac_constants [ac10])."""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.wave_types import APERTURE_SUPERSAMPLE
from optray.contracts.zmx_types import Aperture, make_surface
from optray.geometry.apertures import aperture_mask, aperture_pass

AC10 = tomllib.loads((Path(__file__).parents[2] / "data" / "ac_constants.toml").read_text("utf8"))["ac10"]
TOL_POWER = AC10["tol_rel_power"]
AREA_TOL = 1e-3  # relative; anti-aliased pixel area vs analytic shape (0.02-0.05 mm pitch)
CENTROID_TOL = 1e-3  # mm; mask centroid vs aperture decenter (<= 0.05 mm pitch)
CLIP_LOSS_ABS = 1e-4  # absolute floor for the tiny clip loss of the widest aperture


def _surf(*apertures: Aperture, **kw):
    return make_surface(1, apertures=tuple(apertures), **kw)


def _grid(n: int, dx: float, cx: float = 0.0, cy: float = 0.0):
    c = (np.arange(n) - n // 2) * dx
    x, y = np.meshgrid(c + cx, c + cy)
    return x, y


def _area(mask, dx):
    return float(mask.sum()) * dx * dx


def test_no_apertures_is_ones_and_passes():
    s = make_surface(1, semi_diameter=0.5, semi_diameter_auto=False)
    x, y = _grid(8, 0.5)
    assert np.all(aperture_mask(s, x, y, 0.5, 0.5) == 1.0)
    assert np.all(aperture_pass(s, x, y))


def test_diam_never_clips():
    s = make_surface(1, semi_diameter=0.1, semi_diameter_auto=False)
    assert aperture_pass(s, np.array([5.0]), np.array([5.0]))[0]


def test_circ_pass_and_inner_radius():
    s = _surf(Aperture("circ", 1.0, 3.0, 3.0, 0, 0, False))
    x = np.array([0.5, 1.0, 2.0, 3.0, 3.01])
    ok = aperture_pass(s, x, np.zeros(5))
    assert ok.tolist() == [False, True, True, True, False]


def test_rect_and_ellip_pass():
    r = _surf(Aperture("rect", 0, 2.0, 1.0, 0, 0, False))
    assert aperture_pass(r, np.array([1.9, 2.1, 0.0]), np.array([0.9, 0.0, 1.1])).tolist() == [True, False, False]
    e = _surf(Aperture("ellip", 0, 2.0, 1.0, 0, 0, False))
    assert aperture_pass(e, np.array([1.9, 0.0, 1.5]), np.array([0.0, 1.1, 0.9])).tolist() == [True, False, False]


@pytest.mark.parametrize(
    ("ap", "area"),
    [
        (Aperture("circ", 0, 3.3, 3.3, 0, 0, False), math.pi * 3.3**2),
        (Aperture("circ", 1.1, 3.3, 3.3, 0, 0, False), math.pi * (3.3**2 - 1.1**2)),
        (Aperture("rect", 0, 2.37, 1.61, 0, 0, False), 4 * 2.37 * 1.61),
        (Aperture("ellip", 0, 3.3, 1.7, 0, 0, False), math.pi * 3.3 * 1.7),
    ],
)
def test_mask_area_matches_analytic(ap, area):
    dx = 0.02
    x, y = _grid(500, dx)  # 10 mm window
    m = aperture_mask(_surf(ap), x, y, dx, dx)
    assert 0.0 <= m.min() and m.max() <= 1.0
    assert _area(m, dx) == pytest.approx(area, rel=AREA_TOL)


def test_mask_is_antialiased_not_binary():
    dx = 0.1
    x, y = _grid(100, dx)
    m = aperture_mask(_surf(Aperture("circ", 0, 2.0, 2.0, 0, 0, False)), x, y, dx, dx)
    assert np.any((m > 0) & (m < 1))
    assert m.shape == x.shape


def test_default_supersample_is_contract_constant():
    dx = 0.1
    x, y = _grid(60, dx)
    s = _surf(Aperture("circ", 0, 2.0, 2.0, 0, 0, False))
    assert np.array_equal(aperture_mask(s, x, y, dx, dx), aperture_mask(s, x, y, dx, dx, APERTURE_SUPERSAMPLE))


def test_supersample_one_is_binary_pass():
    dx = 0.1
    x, y = _grid(60, dx)
    s = _surf(Aperture("circ", 0, 2.0, 2.0, 0, 0, False))
    assert np.array_equal(aperture_mask(s, x, y, dx, dx, 1), aperture_pass(s, x, y).astype(float))


def test_decentred_aperture():
    dx = 0.05
    ap = Aperture("circ", 0, 2.0, 2.0, 1.3, -0.7, False)
    x, y = _grid(200, dx)
    m = aperture_mask(_surf(ap), x, y, dx, dx)
    assert _area(m, dx) == pytest.approx(math.pi * 4.0, rel=AREA_TOL)
    cx = float((m * x).sum() / m.sum())
    cy = float((m * y).sum() / m.sum())
    assert cx == pytest.approx(1.3, abs=CENTROID_TOL)
    assert cy == pytest.approx(-0.7, abs=CENTROID_TOL)
    assert aperture_pass(_surf(ap), np.array([1.3]), np.array([-0.7]))[0]
    assert not aperture_pass(_surf(ap), np.array([-1.0]), np.array([0.5]))[0]  # 2.3 mm from centre


def test_obscuration_is_complement():
    dx = 0.05
    x, y = _grid(200, dx)
    open_ = Aperture("rect", 0, 2.0, 1.5, 0.4, 0.2, False)
    obsc = Aperture("rect", 0, 2.0, 1.5, 0.4, 0.2, True)
    m1 = aperture_mask(_surf(open_), x, y, dx, dx)
    m2 = aperture_mask(_surf(obsc), x, y, dx, dx)
    assert np.allclose(m1 + m2, 1.0)
    assert np.array_equal(aperture_pass(_surf(open_), x, y), ~aperture_pass(_surf(obsc), x, y))


def test_obscuration_inside_clear_aperture_makes_annulus():
    dx = 0.05
    x, y = _grid(200, dx)
    s = _surf(Aperture("circ", 0, 4.0, 4.0, 0, 0, False), Aperture("circ", 0, 1.5, 1.5, 0, 0, True))
    m = aperture_mask(s, x, y, dx, dx)
    assert _area(m, dx) == pytest.approx(math.pi * (16.0 - 2.25), rel=AREA_TOL)


def test_broadcastable_axes():
    s = _surf(Aperture("circ", 0, 1.0, 1.0, 0, 0, False))
    xv = (np.arange(-20, 20) * 0.1)[None, :]
    yv = (np.arange(-20, 20) * 0.1)[:, None]
    m = aperture_mask(s, xv, yv, 0.1, 0.1)
    assert m.shape == (40, 40)
    xg, yg = np.meshgrid(xv[0], yv[:, 0])
    assert np.array_equal(m, aperture_mask(s, xg, yg, 0.1, 0.1))


def test_gaussian_clip_loss_through_circular_aperture():
    """Transmitted power fraction is 1 - exp(-2 a^2 / w^2) (ac10 clip_loss_formula)."""
    w = AC10["la1131_w_mm"]
    dx = 0.02
    x, y = _grid(512, dx)  # 10.24 mm window, field at edge ~ exp(-2*25)
    inten = np.exp(-2.0 * (x**2 + y**2) / w**2)
    for a in (0.5 * w, w, 1.5 * w):
        m = aperture_mask(_surf(Aperture("circ", 0, a, a, 0, 0, False)), x, y, dx, dx)
        frac = float((inten * m).sum() / inten.sum())
        loss = 1.0 - frac
        assert loss == pytest.approx(math.exp(-2.0 * a**2 / w**2), rel=TOL_POWER, abs=CLIP_LOSS_ABS)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [(0.0, 1.0, [True, False, True]), (1.0, 0.0, [True, True, False]), (0.0, 0.0, [True, False, False])],
)
def test_zero_ellipse_axis_does_not_warn_and_degenerates_to_a_segment(a, b, expected):
    x = np.array([0.0, 0.5, 0.0])
    y = np.array([0.0, 0.0, 0.5])
    with np.errstate(all="raise"):
        ok = aperture_pass(_surf(Aperture("ellip", 0, a, b, 0, 0, False)), x, y)
    assert ok.tolist() == expected


@pytest.mark.parametrize("bad", [0, -1])
def test_supersample_is_validated_even_without_apertures(bad):
    x, y = _grid(4, 0.1)
    with pytest.raises(ValueError, match="supersample"):
        aperture_mask(make_surface(1), x, y, 0.1, 0.1, bad)


@pytest.mark.parametrize("kind", ["rect", "ellip"])
def test_r_min_is_rejected_for_rect_and_ellip(kind):
    s = _surf(Aperture(kind, 0.5, 2.0, 1.0, 0, 0, False))
    with pytest.raises(ValueError, match="r_min"):
        aperture_pass(s, np.array([1.0]), np.array([0.0]))
