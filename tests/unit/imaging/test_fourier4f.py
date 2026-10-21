import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.imaging.fourier4f import fourier4f_image, source_lattice
from optray.imaging.gratings import grating_mask

with (Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml").open("rb") as _fh:
    C = tomllib.load(_fh)["ac15"]
COH, INC, COST = C["coherent"], C["incoherent"], C["cost"]
L = C["window_mm"]
F1, F2, RHO = C["f1_mm"], C["f2_mm"], C["stop_radius_mm"]
NA = RHO / F1


def _run(mask_t, dx, pts, wl, **kw):
    return fourier4f_image(mask_t, dx, dx, f1_mm=F1, f2_mm=F2, stop_radius_mm=RHO, wl_um=wl, source_points=pts, **kw)


def _michelson(p):
    return (p.max() - p.min()) / (p.max() + p.min())


def _weak(window, n, k, crossed=False):
    dx = window / n
    ax = (np.arange(n) - n // 2) * dx
    xx, yy = np.meshgrid(ax, ax)
    nu = k / window
    t = 1.0 + 0.05 * np.cos(2 * np.pi * nu * xx)
    if crossed:
        t = t + 0.05 * np.cos(2 * np.pi * nu * yy)
    return t / t.max(), dx


def _transfer(img, k, axis=0):
    spec = np.fft.fft2(img)
    v = spec[0, k] if axis == 0 else spec[k, 0]
    return 2 * abs(v) / abs(spec[0, 0]) / INC["contrast_normalizer"]


def _hopkins(nu, pupil_r, source_r):
    rows = 20000
    sy = (np.arange(rows) + 0.5) / rows * 2 * pupil_r - pupil_r
    dsy = 2 * pupil_r / rows
    a = np.sqrt(np.maximum(pupil_r**2 - sy**2, 0.0))
    b = np.sqrt(np.maximum(source_r**2 - sy**2, 0.0))
    den = np.sum(np.clip(np.minimum(a, b) - np.maximum(-a, -b), 0.0, None)) * dsy
    out = []
    for v in nu:
        lo = np.maximum.reduce([-a, -v - a, -b])
        hi = np.minimum.reduce([a, -v + a, b])
        out.append(np.sum(np.clip(hi - lo, 0.0, None)) * dsy / den)
    return np.asarray(out)


@pytest.mark.parametrize("k", COH["k_set"])
def test_coherent_step_at_na_over_lambda(k):
    m = grating_mask(k / L, k, "sin_amp")
    img = _run(m.t.real, m.dx_mm, [[0.0, 0.0]], COH["lambda_um"])
    c = _michelson(img.mean(axis=0))
    if k < COH["k_cutoff"]:
        assert c >= COH["min_contrast_below"]
    else:
        assert c <= COH["max_contrast_above"]


def test_unit_transmission_gives_unit_intensity_and_m_squared_area_factor():
    ones = np.ones((16, 16))
    pt = [[0.0, 0.0]]
    assert _run(ones, 0.1, pt, 0.5) == pytest.approx(1.0)
    img = fourier4f_image(ones, 0.1, 0.1, f1_mm=100.0, f2_mm=200.0, stop_radius_mm=RHO, wl_um=0.5, source_points=pt)
    assert img == pytest.approx(0.25)  # image area grows by m^2 = 4


def test_off_axis_tilt_shifts_the_pupil():
    # grating at 18 lp/mm passes on axis; a +-18 lp/mm tilt walks one order out of the 20 lp/mm stop
    k = 45  # 18 lp/mm
    m = grating_mask(k / L, k, "sin_amp")
    on = _run(m.t.real, m.dx_mm, [[0.0, 0.0]], COH["lambda_um"]).mean(axis=0)
    # tilt by +18: orders 0 and -1 at nu' = 0, -18 -> pupil at 18, 0 (both pass); order +1 at 36 stops
    tilted = _run(m.t.real, m.dx_mm, [[18.0, 0.0]], COH["lambda_um"]).mean(axis=0)
    assert _michelson(on) > 0.99
    assert _michelson(tilted) < 0.99
    assert tilted.mean() == pytest.approx(on.mean() * (0.25 + 0.0625) / (0.25 + 0.125), rel=0.05)


def test_source_lattice_counts_match_ac15_budget():
    pts = source_lattice(L, COST["source_disc_radius_lpmm"])
    assert 11277 <= len(pts) <= 11289
    assert np.max(np.hypot(*pts.T)) <= COST["source_disc_radius_lpmm"] * (1 + 1e-9)
    assert len(source_lattice(L / 3, COST["source_disc_radius_lpmm"])) == COST["stationarity_source_points"]


def test_weak_object_transfer_matches_hopkins_tcc_at_sigma_1_2():
    lam_mm = INC["lambda_um"] * 1e-3
    pupil_r = NA / lam_mm
    src_r = INC["sigma"] * pupil_r
    pts = source_lattice(L, src_r)
    ks = INC["k_set"]
    meas = []
    for k in ks:
        t, dx = _weak(L, COST["n_x"], k)
        meas.append(_transfer(_run(t, dx, pts, INC["lambda_um"]), k))
    ref = _hopkins(np.asarray(ks) / L, pupil_r, src_r)
    assert np.max(np.abs(np.asarray(meas) - ref)) <= INC["tol_abs_tcc"]


def test_2d_path_matches_1d_for_x_equals_y():
    lam_mm = INC["lambda_um"] * 1e-3
    pupil_r = NA / lam_mm
    window = L / 3
    pts = source_lattice(window, INC["sigma"] * pupil_r)
    k = 10  # 30 / 3: same frequency as k = 30 on the full window
    n = COST["stationarity_n"]
    t1, dx = _weak(window, n, k)
    t2, _ = _weak(window, n, k, crossed=True)
    img_1d = _run(t1, dx, pts, INC["lambda_um"])
    img_2d = _run(t2, dx, pts, INC["lambda_um"])
    assert abs(_transfer(img_2d, k, 0) - _transfer(img_1d, k, 0)) <= INC["tol_abs_tcc"]
    assert abs(_transfer(img_2d, k, 1) - _transfer(img_2d, k, 0)) <= INC["tol_abs_tcc"]
    # forcing the 2D transform on the y-invariant mask reproduces the 1D reduction
    np.testing.assert_allclose(
        _run(t1, dx, pts[::7], INC["lambda_um"], mode="2d"),
        _run(t1, dx, pts[::7], INC["lambda_um"], mode="1d"),
        atol=1e-12,
    )


def test_weights_normalise_and_validation():
    t, dx = _weak(L, 64, 5)
    a = _run(t, dx, [[0.0, 0.0], [3.0, 0.0]], 0.5, weights=[1.0, 1.0])
    b = _run(t, dx, [[0.0, 0.0], [3.0, 0.0]], 0.5, weights=[5.0, 5.0])
    np.testing.assert_allclose(a, b)
    with pytest.raises(ValueError):
        _run(np.arange(16.0).reshape(4, 4), 0.1, [[0.0, 0.0]], 0.5, mode="1d")
    with pytest.raises(ValueError):
        _run(t, dx, [[0.0, 0.0]], 0.5, weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        _run(t, dx, np.zeros((0, 2)), 0.5)
