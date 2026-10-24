"""resample_to_grid (wave/resample.py) against analytic Gaussians and the AC-16 grid change."""

import importlib
import inspect
import math

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import Field, GridSpec, ResampleToGridFn
from optray.wave.resample import resample_to_grid

POWER_RTOL = 1e-3


def _gauss(n: int, dx: float, dy: float, w: float, tilt: float = 0.0) -> np.ndarray:
    x = (np.arange(n) - n // 2) * dx
    y = (np.arange(n) - n // 2) * dy
    X, Y = np.meshgrid(x, y)
    return (np.exp(-(X**2 + Y**2) / w**2 + 1j * tilt * X)).astype(np.complex64)


def _field(u: np.ndarray, dx: float, dy: float, **kw) -> Field:
    return Field(
        u=u, dx=dx, dy=dy, wl0_um=0.633, n=1.0, s_mm=12.5,
        representation=kw.get("representation", "plane"),
        ref_Q=kw.get("ref_Q"), ref_R=kw.get("ref_R"), frame=IDENTITY_FRAME,
    )  # fmt: skip


def _power(u: np.ndarray, dx: float, dy: float) -> float:
    return float(np.sum(np.abs(u) ** 2, dtype=np.float64) * dx * dy)


def _ipower(i: np.ndarray, dx: float, dy: float) -> float:
    return float(np.sum(i, dtype=np.float64) * dx * dy)


@pytest.mark.parametrize(
    ("n_in", "d_in", "n_out", "d_out"),
    [(1048, 6.87e-3, 1024, 4e-3), (256, 8e-3, 512, 3e-3), (256, 4e-3, 256, 9e-3)],
)
def test_gaussian_power_and_shape(n_in, d_in, n_out, d_out):
    w = 0.15 if d_in * n_in < 2 else 0.4  # mm, well inside every window
    src = _field(_gauss(n_in, d_in, d_in, w), d_in, d_in)
    out = resample_to_grid(src, GridSpec(n=n_out, dx_mm=d_out, dy_mm=d_out))
    assert out.u.shape == (n_out, n_out)
    assert (out.dx, out.dy) == (d_out, d_out)
    p_in, p_out = _power(src.u, d_in, d_in), _power(out.u, d_out, d_out)
    assert p_out == pytest.approx(p_in, rel=POWER_RTOL)
    assert p_in == pytest.approx(math.pi * w * w / 2, rel=POWER_RTOL)
    ref = _gauss(n_out, d_out, d_out, w)
    tol = 2e-2 if d_out > d_in else 2e-3  # area weighting smooths slightly
    assert np.max(np.abs(np.abs(out.u) - np.abs(ref))) < tol


def test_chief_stays_on_centre_pixel():
    src = _field(_gauss(129, 5e-3, 5e-3, 0.1), 5e-3, 5e-3)
    for n_out, d_out in [(64, 3e-3), (200, 5e-3), (100, 11e-3)]:
        out = resample_to_grid(src, GridSpec(n=n_out, dx_mm=d_out, dy_mm=d_out))
        iy, ix = np.unravel_index(np.argmax(np.abs(out.u)), out.u.shape)
        assert (iy, ix) == (n_out // 2, n_out // 2)
        assert abs(out.u[n_out // 2, n_out // 2]) == pytest.approx(1.0, abs=5e-2)


def test_anisotropic_pitch():
    dx_s, dy_s = 6e-3, 3e-3
    x = (np.arange(256) - 128) * dx_s
    y = (np.arange(256) - 128) * dy_s
    X, Y = np.meshgrid(x, y)
    u = np.exp(-(X**2 / 0.3**2 + Y**2 / 0.15**2)).astype(np.complex64)
    src = _field(u, dx_s, dy_s)
    out = resample_to_grid(src, GridSpec(n=300, dx_mm=4e-3, dy_mm=5e-3))  # x finer, y coarser
    assert (out.dx, out.dy) == (4e-3, 5e-3)
    assert _power(out.u, 4e-3, 5e-3) == pytest.approx(_power(u, dx_s, dy_s), rel=POWER_RTOL)
    xo = (np.arange(300) - 150) * 4e-3
    yo = (np.arange(300) - 150) * 5e-3
    Xo, Yo = np.meshgrid(xo, yo)
    ref = np.exp(-(Xo**2 / 0.3**2 + Yo**2 / 0.15**2))
    assert np.max(np.abs(np.abs(out.u) - ref)) < 2e-2


def test_field_semantics_preserved():
    q = np.array([[1.0 + 2.0j, 0.0], [0.0, 1.0 + 2.0j]])
    src = _field(_gauss(64, 4e-3, 4e-3, 0.05), 4e-3, 4e-3, representation="sphere_quad", ref_Q=q)
    out = resample_to_grid(src, GridSpec(n=32, dx_mm=8e-3, dy_mm=8e-3))
    assert isinstance(out, Field)
    assert (out.s_mm, out.n, out.wl0_um, out.frame) == (src.s_mm, src.n, src.wl0_um, src.frame)
    assert out.representation == "sphere_quad"
    assert out.u.dtype == np.complex64


def test_phase_slope_power_kept_when_coarser():
    # A phase ramp across a target pixel would cancel in a plain amplitude average.
    d_in, d_out = 4e-3, 12e-3
    tilt = 2 * math.pi / (3 * d_in) * 0.9  # ~0.9 cycles per 3 source pixels
    src = _field(_gauss(240, d_in, d_in, 0.3, tilt), d_in, d_in)
    out = resample_to_grid(src, GridSpec(n=80, dx_mm=d_out, dy_mm=d_out))
    assert _power(out.u, d_out, d_out) == pytest.approx(_power(src.u, d_in, d_in), rel=POWER_RTOL)


def test_intensity_in_intensity_out():
    d_in, d_out = 6.87e-3, 4e-3
    inten = np.abs(_gauss(1048, d_in, d_in, 0.4)) ** 2
    out = resample_to_grid(inten, GridSpec(n=1024, dx_mm=d_out, dy_mm=d_out), src_dx_mm=d_in, src_dy_mm=d_in)
    assert isinstance(out, np.ndarray) and out.shape == (1024, 1024)
    assert out.dtype == np.float64
    assert _ipower(out, d_out, d_out) == pytest.approx(_ipower(inten, d_in, d_in), rel=POWER_RTOL)
    with pytest.raises(ValueError):
        resample_to_grid(inten, GridSpec(n=64, dx_mm=d_in, dy_mm=d_in))


def test_equal_pitch_is_identity_crop():
    src = _field(_gauss(128, 5e-3, 5e-3, 0.1), 5e-3, 5e-3)
    out = resample_to_grid(src, GridSpec(n=64, dx_mm=5e-3, dy_mm=5e-3))
    np.testing.assert_allclose(out.u, src.u[32:96, 32:96], atol=1e-6)


def test_preview_tier_keeps_window():
    src = _field(_gauss(256, 4e-3, 4e-3, 0.1), 4e-3, 4e-3)
    g = GridSpec(n=256, preview_n=128, dx_mm=4e-3, dy_mm=4e-3)
    out = resample_to_grid(src, g, tier="preview")
    assert out.u.shape == (128, 128) and out.dx == pytest.approx(8e-3)
    assert _power(out.u, out.dx, out.dy) == pytest.approx(_power(src.u, 4e-3, 4e-3), rel=POWER_RTOL)


def test_entrypoint_matches_protocol():
    module, _, attr = ENTRYPOINTS["resample_to_grid"].partition(":")
    fn = getattr(importlib.import_module(module), attr)
    assert fn is resample_to_grid
    want = inspect.signature(ResampleToGridFn.__call__).parameters
    got = inspect.signature(fn).parameters
    assert [p for p in want if p != "self"] == list(got)
    for name, p in want.items():
        if name != "self":
            assert got[name].kind == p.kind and got[name].default == p.default


def test_intensity_unequal_pitch():
    dx_s, dy_s = 6e-3, 3e-3
    x = (np.arange(256) - 128) * dx_s
    y = (np.arange(256) - 128) * dy_s
    X, Y = np.meshgrid(x, y)
    inten = np.exp(-2 * (X**2 / 0.3**2 + Y**2 / 0.15**2))
    out = resample_to_grid(inten, GridSpec(n=300, dx_mm=4e-3, dy_mm=5e-3), src_dx_mm=dx_s, src_dy_mm=dy_s)
    assert out.shape == (300, 300)
    assert _ipower(out, 4e-3, 5e-3) == pytest.approx(_ipower(inten, dx_s, dy_s), rel=POWER_RTOL)
    assert np.unravel_index(np.argmax(out), out.shape) == (150, 150)


def test_intensity_hard_disc_no_overshoot():
    d_in = 5e-3
    x = (np.arange(256) - 128) * d_in
    X, Y = np.meshgrid(x, x)
    disc = (X**2 + Y**2 <= 0.3**2).astype(np.float64)
    for n_out, d_out in [(512, 2.3e-3), (400, 3.1e-3), (128, 9e-3)]:
        out = resample_to_grid(disc, GridSpec(n=n_out, dx_mm=d_out, dy_mm=d_out), src_dx_mm=d_in, src_dy_mm=d_in)
        assert out.max() <= disc.max() + 1e-12
        assert out.min() >= 0.0
        assert _ipower(out, d_out, d_out) == pytest.approx(_ipower(disc, d_in, d_in), rel=POWER_RTOL)


@pytest.mark.parametrize(("dx_out", "dy_out"), [(0.010, 0.040), (0.040, 0.010)])
def test_mixed_axes_keep_band_limited_interpolation_on_the_finer_axis(dx_out, dy_out):
    """W7 L2: one axis finer, one coarser. The finer axis keeps the Whittaker-Shannon interpolation (smooth, no
    area-blend staircase): its cut through the chief equals that of a resample that changes only that axis, while the
    coarser axis is area-weighted with the power kept. (The 2-D area rebuild gave 0.956/0.971/0.985 vs a smooth
    0.961/0.978/0.990 near the peak: about 0.5 %.)"""
    d_in, w = 0.020, 0.1  # inside the finer axis' 0.64 mm target window
    src = _field(_gauss(64, d_in, d_in, w), d_in, d_in)
    out = resample_to_grid(src, GridSpec(n=64, dx_mm=dx_out, dy_mm=dy_out))
    fine_axis = 1 if dx_out < d_in else 0
    only_fine = resample_to_grid(
        src, GridSpec(n=64, dx_mm=dx_out if fine_axis == 1 else d_in, dy_mm=dy_out if fine_axis == 0 else d_in)
    )
    a = np.abs(out.u.astype(np.complex128))
    b = np.abs(only_fine.u.astype(np.complex128))
    cut = (lambda m: m[32, :]) if fine_axis == 1 else (lambda m: m[:, 32])
    ref_cut = cut(b) * (a[32, 32] / b[32, 32])  # the coarse axis' area mean scales the chief row/column
    np.testing.assert_allclose(cut(a), ref_cut, rtol=2e-4, atol=1e-6)
    p_in, p_out = _power(src.u, d_in, d_in), _power(out.u, dx_out, dy_out)
    assert p_out == pytest.approx(p_in, rel=POWER_RTOL)
