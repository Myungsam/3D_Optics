"""The other propagators on the shared FFT layer (W6 perf-fft): concentric, Debye, Fresnel1, TwoStepFresnel and
pop4 reuse their kernels from ``wave.fft.kernel_cache`` (bit-identical repeat calls) and cap the FFT workers."""

import math

import numpy as np
import pytest
import scipy.fft as sfft

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import FIELD_DTYPE, Field, Medium, PilotState, pilot_from_waist, sphere_exact_phase
from optray.wave import fft as wfft
from optray.wave.propagators.concentric import ConcentricTransfer, concentric, residual_kernel
from optray.wave.propagators.debye import debye
from optray.wave.propagators.fresnel1 import Fresnel1
from optray.wave.propagators.fresnel2 import fresnel2, scaled_dft
from optray.wave.propagators.pop4 import Pop4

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


def _astigmatic(n=128):
    pilot = PilotState(np.diag([-50 + 2j, -80 + 20j]), 0.0, 1.0, 0.5, IDENTITY_FRAME)
    d, k0 = 0.02, 2.0 * math.pi / 0.5e-3
    x, y = _coords(n, d)
    gx = np.sqrt(2j / (-50 + 2j)) * np.exp(-1j * k0 * x * x / (2 * (-50 + 2j)))
    gy = np.sqrt(20j / (-80 + 20j)) * np.exp(-1j * k0 * y * y / (2 * (-80 + 20j)))
    return Field((gx * gy).astype(FIELD_DTYPE), d, d, 0.5, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME), pilot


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
    if name == "fresnel2":
        f, p = _beam(-400.0, 0.2, 128, 0.02)
        return fresnel2, f, p, 800.0
    if name == "pop4_astigmatic":
        f, p = _astigmatic()
        return Pop4(theta_max_rad=0.1), f, p, 150.0
    raise KeyError(name)


NAMES = ["concentric", "debye", "fresnel1_pad2", "fresnel1_pad1", "fresnel2", "pop4_astigmatic"]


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
