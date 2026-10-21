"""BL-ASM propagator (wave/propagators/asm.py) against analytic Gaussian beams (AC-10)."""

import math
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import Field, Medium, PilotState, Propagator
from optray.wave.propagators.asm import (
    AngularSpectrum,
    asm,
    band_limit,
    transfer_function,
)

AC_CONSTANTS = Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml"
AC10 = tomllib.loads(AC_CONSTANTS.read_text(encoding="utf-8"))["ac10"]
WL_UM = AC10["free_space_lambda_um"]
W0_MM = AC10["free_space_w0_mm"]
N_GRID = 512
DX_MM = 0.02  # 10.24 mm window, field at the edge ~ exp(-26)


def _grid(n=N_GRID, dx=DX_MM):
    c = (np.arange(n) - n // 2) * dx
    return np.meshgrid(c, c)  # x[iy, ix], y[iy, ix]; axis at (n//2, n//2)


def _gaussian(z_mm, n_med=1.0, w0=W0_MM, wl_um=WL_UM, n=N_GRID, dx=DX_MM):
    """Envelope of a waist-at-0 Gaussian in the e^{-ikz} convention: (q0/q)·exp(-i k_m r²/(2q))."""
    k = 2 * math.pi * n_med / (wl_um * 1e-3)
    zr = k * w0**2 / 2
    q = z_mm + 1j * zr
    x, y = _grid(n, dx)
    return (1j * zr / q) * np.exp(-1j * k * (x**2 + y**2) / (2 * q))


def _field(u, n_med=1.0, s_mm=0.0, dx=DX_MM):
    return Field(
        u=u.astype(np.complex64), dx=dx, dy=dx, wl0_um=WL_UM, n=n_med, s_mm=s_mm,
        representation="plane", ref_Q=None, ref_R=None, frame=IDENTITY_FRAME,
    )


def _pilot(n_med=1.0, w0=W0_MM):
    zr = math.pi * w0**2 * n_med / (WL_UM * 1e-3)  # physical z_R in the medium
    return PilotState(Q=(1j * zr / n_med) * np.eye(2, dtype=np.complex128), s_waist_mm=0.0, zR_mm=(zr, zr), frame=IDENTITY_FRAME)


def _d4sigma_x(f):
    x, _ = _grid(f.u.shape[0], f.dx)
    i = np.abs(f.u.astype(np.complex128)) ** 2
    return 2 * math.sqrt(float((i * x**2).sum() / i.sum()))


def _power(f):
    return float((np.abs(f.u.astype(np.complex128)) ** 2).sum() * f.dx * f.dy)


def _w_analytic(z, n_med=1.0):
    zr = math.pi * W0_MM**2 * n_med / (WL_UM * 1e-3)
    return W0_MM * math.sqrt(1 + (z / zr) ** 2)


def test_satisfies_propagator_protocol():
    assert isinstance(asm, Propagator)


@pytest.mark.parametrize("ds", AC10["free_space_distances_mm"])
@pytest.mark.parametrize("pad", [1, 2])
def test_free_space_gaussian_matches_analytic(ds, pad):
    res = AngularSpectrum(pad=pad)(_field(_gaussian(0.0)), _pilot(), ds, Medium(1.0, None))
    ref = _gaussian(ds)
    err = np.abs(res.field.u - ref).max() / np.abs(ref).max()
    assert err < 1e-4
    assert _d4sigma_x(res.field) == pytest.approx(_w_analytic(ds), rel=1e-4)
    assert res.field.u.dtype == np.complex64
    assert res.field.s_mm == ds
    assert (res.field.dx, res.field.dy) == (DX_MM, DX_MM)
    assert res.field.frame is IDENTITY_FRAME and res.field.representation == "plane"
    assert res.warnings == ()


@pytest.mark.parametrize("ds", AC10["free_space_distances_mm"])
def test_energy_conserved(ds):
    f = _field(_gaussian(0.0))
    res = asm(f, _pilot(), ds, Medium(1.0, None))
    assert abs(_power(res.field) / _power(f) - 1) <= AC10["tol_rel_power"]
    assert res.diagnostics["energy_ratio"] == pytest.approx(_power(res.field) / _power(f), rel=1e-6)


@pytest.mark.parametrize("ds", AC10["free_space_distances_mm"])
def test_glass_uses_reduced_wavelength(ds):
    n_med = 1.5
    res = asm(_field(_gaussian(0.0, n_med), n_med), _pilot(n_med), ds, Medium(n_med, "N-BK7"))
    ref = _gaussian(ds, n_med)
    assert np.abs(res.field.u - ref).max() / np.abs(ref).max() < 1e-4
    assert _d4sigma_x(res.field) == pytest.approx(_w_analytic(ds, n_med), rel=1e-4)
    if ds >= 1000.0:  # vacuum λ would give a 1% wider beam here
        assert abs(_d4sigma_x(res.field) / _w_analytic(ds) - 1) > 5e-3


def test_pilot_reduced_q_update():
    n_med = 1.5
    pilot = _pilot(n_med)
    res = asm(_field(_gaussian(0.0, n_med), n_med), pilot, 300.0, Medium(n_med, None))
    np.testing.assert_allclose(res.pilot.Q, pilot.Q + (300.0 / n_med) * np.eye(2))
    assert res.pilot.s_waist_mm == pilot.s_waist_mm and res.pilot.zR_mm == pilot.zR_mm
    assert res.pilot.frame is pilot.frame
    # Reduced Q reproduces the propagated field's curvature: exp(-i k0/2 r²/Q̂).
    k0 = 2 * math.pi / (WL_UM * 1e-3)
    x, y = _grid()
    q_hat = res.pilot.Q[0, 0]
    pilot_u = np.exp(-1j * k0 * (x**2 + y**2) / (2 * q_hat))
    ratio = res.field.u / pilot_u  # only the constant Gouy/amplitude factor remains
    core = (x**2 + y**2) < (2 * W0_MM) ** 2
    assert np.ptp(np.angle(ratio[core])) < 1e-4
    assert np.ptp(np.abs(ratio[core])) < 1e-4


def test_back_propagation_recovers_field():
    # Off-axis, tilted, astigmatic content well inside the band limit.
    x, y = _grid()
    u0 = _gaussian(0.0) * np.exp(1j * 2 * math.pi * 3.0 * x) + 0.5 * np.exp(-((x - 1.5) ** 2 + (y + 1) ** 2) / 0.3**2)
    f0 = _field(u0)
    fwd = asm(f0, _pilot(), 500.0, Medium(1.0, None))
    back = asm(fwd.field, fwd.pilot, -500.0, Medium(1.0, None))
    assert np.abs(back.field.u - f0.u).max() / np.abs(f0.u).max() < 1e-5
    assert back.field.s_mm == 0.0
    np.testing.assert_allclose(back.pilot.Q, _pilot().Q, atol=1e-12)


def test_band_limit_formula():
    wl = WL_UM * 1e-3
    # Matsushima 2009 Eq. (13) with Δu = 1/(2·S_x), S_x = N·dx and 2× padding.
    s_x = N_GRID * DX_MM
    expected = 1 / (wl * math.sqrt((2 * (1 / (2 * s_x)) * 1000.0) ** 2 + 1))
    assert band_limit(2 * N_GRID, DX_MM, wl, 1000.0) == pytest.approx(expected, rel=1e-12)
    assert band_limit(N_GRID, DX_MM, wl, 0.0) == pytest.approx(1 / wl)
    assert band_limit(N_GRID, DX_MM, wl, -1000.0) == band_limit(N_GRID, DX_MM, wl, 1000.0)
    res = asm(_field(_gaussian(0.0)), _pilot(), 1000.0, Medium(1.0, None))
    assert res.diagnostics["band_limit_fx_per_mm"] == pytest.approx(expected, rel=1e-12)


def test_transfer_function_band_limit_mask():
    wl = WL_UM * 1e-3
    h, ux, uy = transfer_function((2 * N_GRID, 2 * N_GRID), DX_MM, DX_MM, wl, 1000.0)
    fx = np.fft.fftfreq(2 * N_GRID, DX_MM)
    inside = (np.abs(fx) <= ux)[None, :] & (np.abs(fx) <= uy)[:, None]
    assert ux == uy == pytest.approx(band_limit(2 * N_GRID, DX_MM, wl, 1000.0))
    assert ux < 0.5 / DX_MM  # the limit is active at 1 m
    assert np.all(h[~inside] == 0)
    np.testing.assert_allclose(np.abs(h[inside]), 1.0, rtol=1e-6)


def test_band_limit_passes_tilt_below_limit():
    # 3 cycles/mm walks off 1.9 mm at 1 m, well inside the window and the 16.2/mm limit.
    x, y = _grid()
    u0 = np.exp(-(x**2 + y**2) / W0_MM**2) * np.exp(1j * 2 * math.pi * 3.0 * x)
    res = asm(_field(u0), _pilot(), 1000.0, Medium(1.0, None))
    assert res.diagnostics["energy_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert res.warnings == ()


def test_band_limit_removes_wraparound():
    # Unpadded grid, ds = 1 m: limit 8.1 cycles/mm. A 10/mm tilt walks off 6.3 mm, past the
    # 5.12 mm half-window; without the limit it wraps back in (aliasing), with it it is removed.
    x, y = _grid()
    u0 = np.exp(-(x**2 + y**2) / W0_MM**2) * np.exp(1j * 2 * math.pi * 10.0 * x)
    unlimited = AngularSpectrum(pad=1, limit=False)(_field(u0), _pilot(), 1000.0, Medium(1.0, None))
    assert unlimited.diagnostics["energy_ratio"] > 0.99
    limited = AngularSpectrum(pad=1)(_field(u0), _pilot(), 1000.0, Medium(1.0, None))
    assert limited.diagnostics["band_limit_fx_per_mm"] == pytest.approx(8.09, abs=0.01)
    assert limited.diagnostics["energy_ratio"] < 1e-6
    assert any(w.startswith("asm_energy_loss") for w in limited.warnings)


def test_evanescent_components_decay():
    dx = 2e-4  # 0.2 µm: Nyquist 2500/mm > 1/λ = 1580/mm
    n = 64
    x, _ = _grid(n, dx)
    u0 = np.exp(1j * 2 * math.pi * (24 / (n * dx)) * x)  # 1875 cycles/mm on an FFT bin, evanescent
    f0 = Field(u=u0.astype(np.complex64), dx=dx, dy=dx, wl0_um=WL_UM, n=1.0, s_mm=0.0,
               representation="plane", ref_Q=None, ref_R=None, frame=IDENTITY_FRAME)
    for ds in (2e-3, -2e-3):
        res = AngularSpectrum(pad=1, limit=False)(f0, _pilot(), ds, Medium(1.0, None))
        assert np.isfinite(res.field.u).all()
        assert res.diagnostics["energy_ratio"] < 1e-6


@pytest.mark.parametrize("rep", ["sphere_exact", "sphere_quad", "pupil_dc"])
def test_rejects_non_plane(rep):
    f = _field(_gaussian(0.0))
    f.representation = rep
    with pytest.raises(ValueError, match="plane"):
        asm(f, _pilot(), 10.0, Medium(1.0, None))


def test_rejects_index_mismatch():
    with pytest.raises(ValueError, match="index"):
        asm(_field(_gaussian(0.0), n_med=1.0), _pilot(), 10.0, Medium(1.5, None))


def test_warns_outside_rayleigh_range():
    res = asm(_field(_gaussian(0.0)), _pilot(), 6000.0, Medium(1.0, None))  # z_R ≈ 4965 mm
    assert any(w.startswith("asm_out_of_rayleigh") for w in res.warnings)


def test_does_not_modify_input():
    f = _field(_gaussian(0.0))
    before = f.u.copy()
    AngularSpectrum(pad=1)(f, _pilot(), 100.0, Medium(1.0, None))
    asm(f, _pilot(), 100.0, Medium(1.0, None))
    np.testing.assert_array_equal(f.u, before)


@pytest.mark.perf
@pytest.mark.parametrize("pad", [1, 2])
def test_perf_asm_step_512(pad):
    prop = AngularSpectrum(pad=pad, workers=6)
    f, p, m = _field(_gaussian(0.0)), _pilot(), Medium(1.0, None)
    prop(f, p, 100.0, m)
    times = []
    for _ in range(30):
        t0 = time.perf_counter()
        prop(f, p, 100.0, m)
        times.append(time.perf_counter() - t0)
    p95 = float(np.percentile(times, 95))
    print(f"ASM 512² pad={pad} workers=6: median {np.median(times) * 1e3:.1f} ms, p95 {p95 * 1e3:.1f} ms")
    assert p95 <= 0.04  # plan §2.3(c): one transform per z change <= 40 ms
