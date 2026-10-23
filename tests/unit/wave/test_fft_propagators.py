"""The other propagators on the shared FFT layer (W6 perf-fft): concentric, Debye and Fresnel1 reuse their kernels
from ``wave.fft.kernel_cache`` (bit-identical repeat calls) and cap the FFT workers. pop4 and TwoStepFresnel are
pilot-m2's (P3) until it merges."""

import math

import numpy as np
import pytest
import scipy.fft as sfft

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import FIELD_DTYPE, Field, Medium, pilot_from_waist, sphere_exact_phase
from optray.wave import fft as wfft
from optray.wave.propagators.concentric import ConcentricTransfer, concentric, residual_kernel
from optray.wave.propagators.debye import debye
from optray.wave.propagators.fresnel1 import Fresnel1
from optray.wave.propagators.fresnel2 import TwoStepFresnel, fresnel2, scaled_dft

AIR = Medium(1.0, None)
WL_UM = 0.6328
K0 = 2.0 * math.pi / (WL_UM * 1e-3)


def _coords(n, d):
    c = (np.arange(n) - n // 2) * d
    return c[None, :], c[:, None]


def _beam(z0, w0, n, d, rep="plane"):
    """Stigmatic Gaussian at s = 0 with its waist at s = −z0 (z0 = s − s_waist), and its pilot."""
    pilot = pilot_from_waist((w0, w0), (-z0, -z0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    zr = pilot.zR_mm[0]
    x, y = _coords(n, d)
    q = z0 + 1j * zr
    u = (1j * zr / q) * np.exp(-1j * K0 * (x * x + y * y) / (2.0 * q))
    ref_r = None
    if rep == "sphere_exact":
        ref_r = (z0, z0)
        u = u * np.exp(-1j * sphere_exact_phase(x, y, ref_r, K0, 1.0))
    return Field(u.astype(FIELD_DTYPE), d, d, WL_UM, 1.0, 0.0, rep, None, ref_r, IDENTITY_FRAME), pilot


def _case(name):
    if name == "concentric":
        f, p = _beam(-60.0, 0.05, 128, 0.02)
        return concentric, f, p, 20.0
    if name == "debye":
        f, p = _beam(-50.0, 0.01, 128, 0.04, rep="sphere_exact")
        return debye, f, p, 50.0
    if name == "fresnel1_pad2":
        f, p = _beam(0.0, 0.2, 128, 0.02)
        return Fresnel1(pad=2), f, p, 500.0
    if name == "fresnel1_pad1":
        f, p = _beam(0.0, 0.2, 128, 0.02)
        return Fresnel1(pad=1, output="plane"), f, p, -500.0
    if name == "fresnel2":  # sphere → virtual waist → sphere, default (band-limited) grids
        f, p = _beam(-400.0, 0.2, 128, 0.02)
        return fresnel2, f, p, 800.0
    if name == "fresnel2_bound":  # a frozen plan's grids (pop4 replay)
        f, p = _beam(-400.0, 0.2, 128, 0.02)
        return TwoStepFresnel(dx_waist_mm=0.004, dy_waist_mm=0.004, dx_out_mm=0.02, dy_out_mm=0.02), f, p, 800.0
    raise KeyError(name)


NAMES = ["concentric", "debye", "fresnel1_pad2", "fresnel1_pad1", "fresnel2", "fresnel2_bound"]


@pytest.mark.parametrize("name", NAMES)
def test_repeat_call_reuses_every_kernel_and_is_bit_identical(name):
    prop, f, p, ds = _case(name)
    wfft.kernel_cache.clear()
    first = prop(f, p, ds, AIR)
    built = wfft.kernel_cache.info().misses
    assert built >= 1
    again = prop(f, p, ds, AIR)
    info = wfft.kernel_cache.info()
    assert info.misses == built and info.hits >= built
    np.testing.assert_array_equal(again.field.u, first.field.u)
    assert (again.field.dx, again.field.dy) == (first.field.dx, first.field.dy)
    assert again.diagnostics == first.diagnostics
    prop(f, p, 0.9 * ds, AIR)  # another distance: new kernels
    assert wfft.kernel_cache.info().misses > built


@pytest.mark.parametrize("name", NAMES)
def test_ffts_use_the_capped_worker_count(name, monkeypatch):
    seen = []
    for fn in ("fft", "ifft", "fft2", "ifft2"):
        real = getattr(sfft, fn)

        def call(x, *args, _real=real, _fn=fn, **kwargs):
            seen.append((_fn, kwargs.get("workers")))
            return _real(x, *args, **kwargs)

        monkeypatch.setattr(sfft, fn, call)
    prop, f, p, ds = _case(name)
    wfft.kernel_cache.clear()
    with sfft.set_workers(8):
        prop(f, p, ds, AIR)
    assert seen and all(w == wfft.MAX_WORKERS for _, w in seen), seen


def test_explicit_worker_option_is_capped_too(monkeypatch):
    seen = []
    real = sfft.fft2
    monkeypatch.setattr(sfft, "fft2", lambda x, *a, **k: seen.append(k.get("workers")) or real(x, *a, **k))
    f, p = _beam(-60.0, 0.05, 64, 0.02)
    ConcentricTransfer(workers=16)(f, p, 20.0, AIR)
    assert seen == [wfft.MAX_WORKERS]


def _full_residual_kernel(shape, du, dv, wl_m_mm, zu, zv, limit):
    """Pre-W6 full-grid concentric kernel, the reference of the quadrant build."""
    nyp, nxp = shape
    a = 1.0 / wl_m_mm
    fu = sfft.fftfreq(nxp, du)[None, :]
    fv = sfft.fftfreq(nyp, dv)[:, None]
    f2 = fu**2 + fv**2
    prop = f2 < a * a
    root = np.sqrt(np.where(prop, a * a - f2, 0.0))
    phase = 2.0 * math.pi * (zu * fu**2 + zv * fv**2) / (a + root)
    h = np.where(prop, np.exp(1j * phase), 0.0)
    if limit:
        lu = 1.0 / (wl_m_mm * math.sqrt((2.0 * zu / (nxp * du)) ** 2 + 1.0))
        lv = 1.0 / (wl_m_mm * math.sqrt((2.0 * zv / (nyp * dv)) ** 2 + 1.0))
        h = h * ((np.abs(fu) <= lu) & (np.abs(fv) <= lv))
    return h


@pytest.mark.parametrize("shape", [(256, 512), (65, 30), (1, 2)])
@pytest.mark.parametrize("limit", [True, False])
def test_concentric_quadrant_kernel_equals_the_full_grid_formula(shape, limit):
    args = (shape, 0.004, 0.003, 0.5e-3, 37.0, -12.0, limit)
    q, _, _ = residual_kernel(*args)
    np.testing.assert_array_equal(wfft.unfold_quadrant(q, shape), _full_residual_kernel(*args))


# --- Debye pupil resampling: cached linear map (W6 perf-fft, replay cost) -------------------------------------------


def _rgi_to_pupil_dc(field, d_alpha, d_beta):
    """Pre-W6 ``to_pupil_dc`` (RegularGridInterpolator, linear), the bit-for-bit reference of the cached map."""
    from scipy.interpolate import RegularGridInterpolator

    from optray.wave.propagators.debye import energy_jacobian

    r = float(field.ref_R[0])
    ny, nx = field.u.shape
    yc, xc = (np.arange(ny) - ny // 2) * field.dy, (np.arange(nx) - nx // 2) * field.dx
    a2, b2 = np.meshgrid((np.arange(nx) - nx // 2) * d_alpha, (np.arange(ny) - ny // 2) * d_beta)
    g2 = 1.0 - a2**2 - b2**2
    inside = g2 > 0.0
    scale = math.copysign(abs(r), r) / np.sqrt(np.where(inside, g2, 1.0))
    pts = np.stack((b2 * scale, a2 * scale), axis=-1)
    interp = RegularGridInterpolator((yc, xc), np.asarray(field.u), method="linear", bounds_error=False, fill_value=0.0)
    p = interp(pts) * np.sqrt(energy_jacobian(a2, b2, r))
    p[~inside] = 0.0
    return p.astype(FIELD_DTYPE)


@pytest.mark.parametrize(
    ("z0", "n", "d", "shape_xy", "na_fill"),
    [(-50.0, 128, 0.04, None, 0.9), (30.0, 96, 0.05, (96, 80), 0.9), (-20.0, 64, 0.1, (64, 77), 1.4)],
    ids=["converging", "diverging-rect", "beyond-window"],
)
def test_cached_pupil_map_equals_the_regular_grid_interpolator_bit_for_bit(z0, n, d, shape_xy, na_fill):
    from optray.wave.propagators.debye import to_pupil_dc

    f, _ = _beam(z0, 0.05, n, d, rep="sphere_exact")
    if shape_xy is not None:  # non-square grid, dy ≠ dx
        rng = np.random.default_rng(4)
        u = (rng.standard_normal(shape_xy) + 1j * rng.standard_normal(shape_xy)).astype(FIELD_DTYPE)
        f = Field(u, d, 0.8 * d, WL_UM, 1.0, 0.0, "sphere_exact", None, f.ref_R, IDENTITY_FRAME)
    ny, nx = f.u.shape
    half = (nx // 2) * f.dx  # na_fill > 1 asks for points beyond the window (fill 0) and outside γ² > 0
    da = na_fill * half / math.hypot(half, abs(z0)) / (nx // 2)
    db = na_fill * half / math.hypot(half, abs(z0)) / (ny // 2)
    wfft.kernel_cache.clear()
    first = to_pupil_dc(f, da, db)
    again = to_pupil_dc(f, da, db)
    np.testing.assert_array_equal(first.u, _rgi_to_pupil_dc(f, da, db))
    np.testing.assert_array_equal(again.u, first.u)
    assert (first.dx, first.dy, first.representation) == (da, db, "pupil_dc")


def test_pupil_map_is_cached_per_grid_and_radius():
    from optray.wave.propagators.debye import to_pupil_dc

    f, _ = _beam(-50.0, 0.05, 64, 0.04, rep="sphere_exact")
    wfft.kernel_cache.clear()
    to_pupil_dc(f, 0.004, 0.004)
    assert wfft.kernel_cache.info()[:2] == (0, 1)
    to_pupil_dc(f, 0.004, 0.004)
    assert wfft.kernel_cache.info()[:2] == (1, 1)
    to_pupil_dc(f, 0.0041, 0.004)
    g = Field(f.u, f.dx, f.dy, WL_UM, 1.0, 0.0, "sphere_exact", None, (-49.0, -49.0), IDENTITY_FRAME)
    to_pupil_dc(g, 0.004, 0.004)
    assert wfft.kernel_cache.info()[:2] == (1, 3)


def test_non_linear_pupil_methods_keep_the_interpolator():
    from optray.wave.propagators.debye import to_pupil_dc

    f, _ = _beam(-50.0, 0.05, 64, 0.04, rep="sphere_exact")
    wfft.kernel_cache.clear()
    p = to_pupil_dc(f, 0.004, 0.004, method="cubic")
    assert p.representation == "pupil_dc" and wfft.kernel_cache.info().misses == 0


def test_scaled_dft_reuses_its_chirps():
    rng = np.random.default_rng(2)
    f = rng.standard_normal((5, 40)) + 1j * rng.standard_normal((5, 40))
    wfft.kernel_cache.clear()
    a = scaled_dft(f, 1.0 / 300.0, 33, axis=1)
    assert wfft.kernel_cache.info()[:2] == (0, 1)
    b = scaled_dft(f, 1.0 / 300.0, 33, axis=1)
    np.testing.assert_array_equal(a, b)
    scaled_dft(f, 1.0 / 300.0, 34, axis=1)
    scaled_dft(f, 1.0 / 301.0, 33, axis=1)
    assert wfft.kernel_cache.info()[:2] == (1, 3)


def _direct_dft(f, alpha, m):
    n = f.shape[-1]
    p = np.arange(n) - n // 2
    q = np.arange(m) - m // 2
    return f @ np.exp(2j * math.pi * alpha * np.outer(p, q))


@pytest.mark.parametrize(("n", "m", "alpha"), [(40, 33, 1.0 / 300.0), (64, 64, -1.0 / 64.0), (31, 50, 0.013)])
def test_cached_scaled_dft_still_matches_the_direct_sum(n, m, alpha):
    rng = np.random.default_rng(5)
    f = rng.standard_normal((3, n)) + 1j * rng.standard_normal((3, n))
    want = _direct_dft(f, alpha, m)
    wfft.kernel_cache.clear()
    for _ in range(2):  # cold, then from the cache
        got = scaled_dft(f, alpha, m, axis=1)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-10 * np.abs(want).max())
        np.testing.assert_allclose(scaled_dft(f.T, alpha, m, axis=0), want.T, rtol=0, atol=1e-10 * np.abs(want).max())


def test_fresnel2_band_estimate_keeps_a_complex128_chirp_and_the_steps_run_in_step_dtype():
    from optray.wave.propagators import fresnel2 as F

    f, p = _beam(-400.0, 0.2, 128, 0.02)
    wfft.kernel_cache.clear()
    fresnel2(f, p, 800.0, AIR)
    pre = {k[-1]: wfft.kernel_cache._entries[k][0].dtype for k in wfft.kernel_cache._entries if k[0] == "fresnel2_pre"}
    assert pre[np.dtype(np.complex128).str] == np.complex128  # the band estimate (fresnel2_grids)
    assert pre[np.dtype(F.STEP_DTYPE).str] == F.STEP_DTYPE == np.complex64  # the steps
    blue = [k for k in wfft.kernel_cache._entries if k[0] == "bluestein"]
    assert blue and all(k[-1] == np.dtype(np.complex64).str for k in blue)
