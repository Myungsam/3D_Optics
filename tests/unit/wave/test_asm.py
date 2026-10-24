"""BL-ASM propagator (wave/propagators/asm.py) against analytic Gaussian beams (AC-10)."""

import dataclasses
import math
import time
import tomllib
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
import scipy.fft

from optray.contracts.optics_types import IDENTITY_FRAME, Frame
from optray.contracts.wave_types import (
    DiagnosticKey,
    Field,
    GridSpec,
    Medium,
    PilotState,
    PopCase,
    Propagator,
    pilot_from_waist,
)
from optray.wave import fft as wfft
from optray.wave.pilot import pop_case
from optray.wave.propagators.asm import (
    AngularSpectrum,
    apply_quadrant,
    asm,
    band_limit,
    cached_transfer_quadrant,
    transfer_function,
    transfer_quadrant,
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


def _field(u, n_med=1.0, s_mm=0.0, dx=DX_MM, frame=IDENTITY_FRAME):
    return Field(
        u=u.astype(np.complex64),
        dx=dx,
        dy=dx,
        wl0_um=WL_UM,
        n=n_med,
        s_mm=s_mm,
        representation="plane",
        ref_Q=None,
        ref_R=None,
        frame=frame,
    )


def _pilot(n_med=1.0, w0=W0_MM, frame=IDENTITY_FRAME):
    return pilot_from_waist((w0, w0), (0.0, 0.0), 0.0, n_med, WL_UM, frame)


def _asm(pad=2, limit=True):
    return AngularSpectrum(grid=GridSpec(pad=pad), limit=limit)


def _tilted_frame(angle_rad=0.3, origin=(1.0, 2.0, 3.0)):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return Frame(
        (
            (c, 0.0, s, origin[0]),
            (0.0, 1.0, 0.0, origin[1]),
            (-s, 0.0, c, origin[2]),
            (0.0, 0.0, 0.0, 1.0),
        )
    )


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


def test_default_pad_comes_from_gridspec():
    assert asm.grid.pad == GridSpec().pad == 2


@pytest.mark.parametrize("ds", AC10["free_space_distances_mm"])
@pytest.mark.parametrize("pad", [1, 2])
def test_free_space_gaussian_matches_analytic(ds, pad):
    res = _asm(pad)(_field(_gaussian(0.0)), _pilot(), ds, Medium(1.0, None))
    ref = _gaussian(ds)
    err = np.abs(res.field.u - ref).max() / np.abs(ref).max()
    assert err < 1e-4
    assert _d4sigma_x(res.field) == pytest.approx(_w_analytic(ds), rel=1e-4)
    assert res.field.u.dtype == np.complex64
    assert res.field.s_mm == ds and res.pilot.s_mm == ds
    assert (res.field.dx, res.field.dy) == (DX_MM, DX_MM)
    assert res.field.representation == "plane"
    assert res.warnings == ()
    assert set(res.diagnostics) <= set(get_args(DiagnosticKey))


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
    assert res.pilot.s_mm == 300.0 and res.pilot.n == n_med and res.pilot.wl0_um == WL_UM
    np.testing.assert_allclose(res.pilot.s_waist_mm, pilot.s_waist_mm, atol=1e-9)
    np.testing.assert_allclose(res.pilot.zR_mm, pilot.zR_mm, rtol=1e-12)
    # Reduced Q reproduces the propagated field's curvature: exp(-i k0/2 r²/Q̂).
    x, y = _grid()
    pilot_u = np.exp(-1j * res.pilot.k0_per_mm * (x**2 + y**2) / (2 * res.pilot.Q[0, 0]))
    ratio = res.field.u / pilot_u  # only the constant Gouy/amplitude factor remains
    core = (x**2 + y**2) < (2 * W0_MM) ** 2
    assert np.ptp(np.angle(ratio[core])) < 1e-4
    assert np.ptp(np.abs(ratio[core])) < 1e-4


@pytest.mark.parametrize("ds", [250.0, -40.0])
def test_frames_translate_along_local_z(ds):
    frame = _tilted_frame()
    res = asm(_field(_gaussian(0.0), frame=frame), _pilot(frame=frame), ds, Medium(1.0, None))
    m0 = np.array(frame.matrix)
    for out in (res.field.frame, res.pilot.frame):
        m1 = np.array(out.matrix)
        np.testing.assert_array_equal(m1[:, :3], m0[:, :3])
        np.testing.assert_allclose(m1[:3, 3], m0[:3, 3] + ds * m0[:3, 2], rtol=1e-15)
        assert m1[3].tolist() == [0.0, 0.0, 0.0, 1.0]


def test_zero_ds_returns_equivalent_new_field():
    f = _field(_gaussian(0.0), s_mm=5.0)
    p = pilot_from_waist((W0_MM, W0_MM), (0.0, 0.0), 5.0, 1.0, WL_UM, IDENTITY_FRAME)
    res = asm(f, p, 0.0, Medium(1.0, None))
    assert res.field is not f and res.pilot is not p
    np.testing.assert_array_equal(res.field.u, f.u)
    assert res.field.s_mm == 5.0 and res.field.frame == f.frame
    np.testing.assert_array_equal(res.pilot.Q, p.Q)


def test_back_propagation_recovers_field():
    # Off-axis, tilted content well inside the band limit.
    x, y = _grid()
    u0 = _gaussian(0.0) * np.exp(1j * 2 * math.pi * 3.0 * x) + 0.5 * np.exp(-((x - 1.5) ** 2 + (y + 1) ** 2) / 0.3**2)
    f0 = _field(u0)
    fwd = asm(f0, _pilot(), 500.0, Medium(1.0, None))
    back = asm(fwd.field, fwd.pilot, -500.0, Medium(1.0, None))
    assert np.abs(back.field.u - f0.u).max() / np.abs(f0.u).max() < 1e-5
    assert back.field.s_mm == 0.0 and back.field.frame == IDENTITY_FRAME
    np.testing.assert_allclose(back.pilot.Q, _pilot().Q, atol=1e-12)


def test_paraxial_lens_focuses_downstream():
    """D18: PARAXIAL exp(+i k0 r²/(2f)) followed by ASM converges at +f (Gaussian-corrected)."""
    f_mm, w_mm, n, dx = 100.0, 0.4, 512, 0.005
    x, y = _grid(n, dx)
    k0 = 2 * math.pi / (WL_UM * 1e-3)
    u0 = np.exp(-(x**2 + y**2) / w_mm**2) * np.exp(1j * k0 * (x**2 + y**2) / (2 * f_mm))
    p_in = pilot_from_waist((w_mm, w_mm), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    p_lens = PilotState(np.linalg.inv(np.linalg.inv(p_in.Q) - np.eye(2) / f_mm), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    zr_in = p_in.zR_mm[0]
    s_focus = f_mm / (1 + (f_mm / zr_in) ** 2)  # 98.44 mm
    w_focus = WL_UM * 1e-3 * f_mm / (math.pi * w_mm) / math.sqrt(1 + (f_mm / zr_in) ** 2)
    assert p_lens.s_waist_mm == pytest.approx((s_focus, s_focus), abs=1e-9)

    f0 = _field(u0, dx=dx)
    s_scan = np.arange(90.0, 110.01, 0.5)
    radii = [_d4sigma_x(asm(f0, p_lens, s, Medium(1.0, None)).field) for s in s_scan]
    assert s_scan[int(np.argmin(radii))] == pytest.approx(s_focus, abs=0.5)
    assert min(radii) == pytest.approx(w_focus, rel=0.02)
    # Opposite lens sign diverges: the beam at +f is larger than at the lens.
    p_div = PilotState(np.linalg.inv(np.linalg.inv(p_in.Q) + np.eye(2) / f_mm), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    assert _d4sigma_x(asm(_field(np.conj(u0), dx=dx), p_div, f_mm, Medium(1.0, None)).field) > w_mm


def test_band_limit_formula():
    wl = WL_UM * 1e-3
    # Matsushima 2009 Eq. (13) with Δu = 1/(2·S_x), S_x = N·dx and 2× padding.
    s_x = N_GRID * DX_MM
    expected = 1 / (wl * math.sqrt((2 * (1 / (2 * s_x)) * 1000.0) ** 2 + 1))
    assert band_limit(2 * N_GRID, DX_MM, wl, 1000.0) == pytest.approx(expected, rel=1e-12)
    assert band_limit(N_GRID, DX_MM, wl, 0.0) == pytest.approx(1 / wl)
    assert band_limit(N_GRID, DX_MM, wl, -1000.0) == band_limit(N_GRID, DX_MM, wl, 1000.0)
    d = asm(_field(_gaussian(0.0)), _pilot(), 1000.0, Medium(1.0, None)).diagnostics
    assert d["band_limit_fx_per_mm"] == d["band_limit_fy_per_mm"] == pytest.approx(expected, rel=1e-12)
    assert d["nyquist_fx_per_mm"] == d["nyquist_fy_per_mm"] == pytest.approx(0.5 / DX_MM)
    assert d["pad"] == 2.0
    d1 = _asm(pad=1, limit=False)(_field(_gaussian(0.0)), _pilot(), 1000.0, Medium(1.0, None)).diagnostics
    assert d1["pad"] == 1.0 and d1["band_limit_fx_per_mm"] == math.inf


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


def test_band_limit_removes_wraparound():
    # Unpadded grid, ds = 1 m: limit 8.1 cycles/mm. A 10/mm tilt walks off 6.3 mm, past the
    # 5.12 mm half-window; without the limit it wraps back in (aliasing), with it it is removed.
    x, y = _grid()
    u0 = np.exp(-(x**2 + y**2) / W0_MM**2) * np.exp(1j * 2 * math.pi * 10.0 * x)
    assert band_limit(N_GRID, DX_MM, WL_UM * 1e-3, 1000.0) == pytest.approx(8.09, abs=0.01)
    unlimited = _asm(pad=1, limit=False)(_field(u0), _pilot(), 1000.0, Medium(1.0, None))
    assert unlimited.diagnostics["energy_ratio"] > 0.99
    limited = _asm(pad=1)(_field(u0), _pilot(), 1000.0, Medium(1.0, None))
    assert limited.diagnostics["energy_ratio"] < 1e-6


def test_evanescent_components_removed():
    dx = 2e-4  # 0.2 µm: Nyquist 2500/mm > 1/λ = 1580/mm
    n = 64
    x, _ = _grid(n, dx)
    u0 = np.exp(1j * 2 * math.pi * (24 / (n * dx)) * x)  # 1875 cycles/mm on an FFT bin, evanescent
    for ds in (2e-3, -2e-3):
        res = _asm(pad=1, limit=False)(_field(u0, dx=dx), _pilot(), ds, Medium(1.0, None))
        assert np.isfinite(res.field.u).all()
        assert res.diagnostics["energy_ratio"] < 1e-10


@pytest.mark.parametrize(
    "ds, w0_y, case",
    [(100.0, W0_MM, "in_in"), (6000.0, W0_MM, "in_out"), (100.0, 0.1, "in_out")],
)
def test_pop_case_needs_both_axes_in(ds, w0_y, case):
    # z_R = 4965 mm for w0 = 1 mm; w0_y = 0.1 mm gives z_R,y = 49.6 mm, so +100 mm is out (D8).
    pilot = pilot_from_waist((W0_MM, w0_y), (0.0, 0.0), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    res = asm(_field(_gaussian(0.0)), pilot, ds, Medium(1.0, None))
    assert get_args(PopCase)[int(res.diagnostics["pop_case"])] == case


@pytest.mark.parametrize(
    "rep, ref_Q, ref_R",
    [
        ("sphere_exact", None, (100.0, 100.0)),
        ("sphere_quad", 100.0 * np.eye(2, dtype=np.complex128), None),
        ("pupil_dc", None, (-50.0, -50.0)),
    ],
)
def test_rejects_non_plane(rep, ref_Q, ref_R):
    f = dataclasses.replace(_field(_gaussian(0.0)), representation=rep, ref_Q=ref_Q, ref_R=ref_R)
    with pytest.raises(ValueError, match="plane"):
        asm(f, _pilot(), 10.0, Medium(1.0, None))


def test_rejects_index_mismatch():
    with pytest.raises(ValueError, match="field index"):
        asm(_field(_gaussian(0.0), n_med=1.0), _pilot(), 10.0, Medium(1.0 + 1e-9, None))
    with pytest.raises(ValueError, match="pilot index"):
        asm(_field(_gaussian(0.0), n_med=1.5), _pilot(1.0), 10.0, Medium(1.5, None))


def test_rejects_pilot_on_other_plane():
    p = pilot_from_waist((W0_MM, W0_MM), (0.0, 0.0), 1.0, 1.0, WL_UM, IDENTITY_FRAME)
    with pytest.raises(ValueError, match="plane"):
        asm(_field(_gaussian(0.0)), p, 10.0, Medium(1.0, None))


def test_does_not_modify_input():
    f = _field(_gaussian(0.0))
    before = f.u.copy()
    _asm(pad=1)(f, _pilot(), 100.0, Medium(1.0, None))
    asm(f, _pilot(), 100.0, Medium(1.0, None))
    np.testing.assert_array_equal(f.u, before)


@pytest.mark.perf
@pytest.mark.parametrize("pad", [1, 2])
def test_perf_asm_step_512(pad):
    prop = _asm(pad)
    f, p, m = _field(_gaussian(0.0)), _pilot(), Medium(1.0, None)
    prop(f, p, 100.0, m)
    times = []
    with scipy.fft.set_workers(6):  # interactive lane (plan §2.3(c), F-asm-8)
        for i in range(30):
            t0 = time.perf_counter()
            prop(f, p, 100.0 + i, m)
            times.append(time.perf_counter() - t0)
    p95 = float(np.percentile(times, 95))
    print(f"ASM 512² pad={pad} workers=6: median {np.median(times) * 1e3:.1f} ms, p95 {p95 * 1e3:.1f} ms")
    assert p95 <= 0.04  # plan §2.3(c): one transform per z change <= 40 ms


def test_pop_case_carries_the_pilot_to_the_end_plane():
    """Twisted astigmatism: the waists seen from the end plane differ from those at the start, so the
    end-plane decision must use the pilot carried there (as pilot.is_in does), not the start waists."""
    c, s = math.cos(0.3), math.sin(0.3)
    rot = np.array([[c, -s], [s, c]])
    q_inv = rot @ np.diag([1.0 / 30.0, -1.0 / 80.0]) @ rot.T + 1j * np.diag([-1.0 / 5.0, -1.0 / 20.0])
    pilot = PilotState(np.linalg.inv(q_inv), 0.0, 1.0, WL_UM, IDENTITY_FRAME)
    ds = 5.0
    want = pop_case(pilot, ds)
    assert want == "in_out"
    res = asm(_field(_gaussian(0.0, w0=0.05, n=64, dx=0.01), dx=0.01), pilot, ds, Medium(1.0, None))
    assert res.pop_case == want
    assert get_args(PopCase)[int(res.diagnostics["pop_case"])] == want


# --- W6 perf-fft: shared FFT layer (wave/fft.py) ---------------------------------------------------------------


def _kinds() -> dict[str, int]:
    """Entries of ``wave.fft.kernel_cache`` per kind: "asm" kernels and their ds-independent "asm_parts"."""
    out: dict[str, int] = {}
    for key in wfft.kernel_cache._entries:
        out[key[0]] = out.get(key[0], 0) + 1
    return out


def test_kernel_is_cached_per_grid_distance_and_medium():
    wfft.kernel_cache.clear()
    f, p = _field(_gaussian(0.0)), _pilot()
    asm(f, p, 100.0, Medium(1.0, None))
    assert wfft.kernel_cache.info()[:2] == (0, 2) and _kinds() == {"asm": 1, "asm_parts": 1}
    asm(f, p, 100.0, Medium(1.0, None))
    assert wfft.kernel_cache.info()[:2] == (1, 2)
    asm(f, p, 101.0, Medium(1.0, None))  # a new kernel from the same parts
    _asm(pad=1)(f, p, 100.0, Medium(1.0, None))  # other padded shape: new parts too
    _asm(limit=False)(f, p, 100.0, Medium(1.0, None))  # band limit is part of the kernel, not of the parts
    assert _kinds() == {"asm": 4, "asm_parts": 2}
    fg, pg = _field(_gaussian(0.0, 1.5), 1.5), _pilot(1.5)
    asm(fg, pg, 100.0, Medium(1.5, "N-BK7"))
    asm(fg, pg, 100.0, Medium(1.5, None))  # glass name is not part of the key
    assert _kinds() == {"asm": 5, "asm_parts": 3}


def test_cached_kernel_gives_the_cold_result_bit_for_bit():
    f, p, m = _field(_gaussian(0.0)), _pilot(), Medium(1.0, None)
    wfft.kernel_cache.clear()
    cold = asm(f, p, 250.0, m)
    warm = asm(f, p, 250.0, m)
    assert wfft.kernel_cache.info().hits == 1
    np.testing.assert_array_equal(warm.field.u, cold.field.u)
    assert warm.diagnostics == cold.diagnostics


def test_cached_kernel_is_a_read_only_quadrant_of_the_transfer_function():
    wfft.kernel_cache.clear()
    res = asm(_field(_gaussian(0.0)), _pilot(), 100.0, Medium(1.0, None))
    assert res.field.u.flags.writeable is False  # Field arrays are read-only (contract); the kernel too
    shape, wl = (2 * N_GRID, 2 * N_GRID), WL_UM * 1e-3
    q, ux, uy = cached_transfer_quadrant(shape, DX_MM, DX_MM, WL_UM * 1e-3, 100.0, Medium(1.0, None))
    assert wfft.kernel_cache.info().hits == 1 and _kinds()["asm"] == 1  # the propagator's own entry
    assert not q.flags.writeable and q.dtype == np.complex64 and q.shape == (N_GRID + 1, N_GRID + 1)
    asm_bytes = sum(nbytes for key, (_, nbytes) in wfft.kernel_cache._entries.items() if key[0] == "asm")
    assert asm_bytes == q.nbytes  # a quarter of the full grid
    h, hux, huy = transfer_function(shape, DX_MM, DX_MM, wl, 100.0)
    np.testing.assert_array_equal(h[: N_GRID + 1, : N_GRID + 1], q)
    assert (ux, uy) == (hux, huy)


@pytest.mark.parametrize("shape", [(1024, 1024), (525, 600), (14, 27), (1, 2), (2, 1)])
def test_apply_quadrant_equals_multiplying_by_the_full_kernel(shape):
    rng = np.random.default_rng(1)
    spec = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    q, _, _ = transfer_quadrant(shape, 0.02, 0.013, WL_UM * 1e-3, 250.0)
    h, _, _ = transfer_function(shape, 0.02, 0.013, WL_UM * 1e-3, 250.0)
    want = spec * h
    apply_quadrant(spec, q)
    np.testing.assert_array_equal(spec, want)


def test_linear_padding_is_exactly_pad_times_n_and_keeps_the_chief_ray_centred():
    # The padded size sets the Matsushima band limit, so it stays pad·n (2·257 = 514), never next_fast_len (525):
    # rounding up moved pop4's widened-window results by up to 7.8e-5 (W6 perf-fft, numerics unchanged rule).
    n, dx, ds = 257, 0.04, 1000.0
    res = asm(_field(_gaussian(0.0, n=n, dx=dx), dx=dx), _pilot(), ds, Medium(1.0, None))
    wl = WL_UM * 1e-3
    assert res.diagnostics["band_limit_fx_per_mm"] == pytest.approx(band_limit(514, dx, wl, ds), rel=1e-12)
    ref = _gaussian(ds, n=n, dx=dx)
    assert np.abs(res.field.u - ref).max() / np.abs(ref).max() < 1e-4
    assert res.field.u.shape == (n, n)


def test_ffts_use_the_capped_worker_count(monkeypatch):
    seen = []
    for name in ("fft2", "ifft2"):
        real = getattr(scipy.fft, name)

        def call(x, *args, _real=real, _name=name, **kwargs):
            seen.append((_name, kwargs.get("workers")))
            return _real(x, *args, **kwargs)

        monkeypatch.setattr(scipy.fft, name, call)
    with scipy.fft.set_workers(6):
        asm(_field(_gaussian(0.0)), _pilot(), 100.0, Medium(1.0, None))
        _asm(pad=1)(_field(_gaussian(0.0)), _pilot(), 100.0, Medium(1.0, None))
    assert seen and all(w == wfft.MAX_WORKERS for _, w in seen), seen


def _full_grid_transfer(shape, dx, dy, wl_m_mm, ds, limit):
    """Reference H evaluated on every FFT bin (the pre-W6 formula), for the quadrant-mirror test."""
    a = 1.0 / wl_m_mm
    fx, fy = scipy.fft.fftfreq(shape[1], dx), scipy.fft.fftfreq(shape[0], dy)
    f2 = fy[:, None] ** 2 + fx[None, :] ** 2
    phase = (2.0 * math.pi * f2 / (a + np.sqrt(np.abs(a * a - f2))) * ds).astype(np.float32)
    h = (np.cos(phase) + 1j * np.sin(phase)).astype(np.complex64)
    h[f2 >= a * a] = 0
    if limit:
        h[np.abs(fy) > band_limit(shape[0], dy, wl_m_mm, ds), :] = 0
        h[:, np.abs(fx) > band_limit(shape[1], dx, wl_m_mm, ds)] = 0
    return h


@pytest.mark.parametrize("shape", [(1024, 1024), (525, 600), (14, 27), (1, 2), (2, 1)])
@pytest.mark.parametrize("limit", [True, False])
def test_quadrant_kernel_equals_the_full_grid_formula_bit_for_bit(shape, limit):
    dx, dy, wl = 0.02, 0.013, WL_UM * 1e-3
    for ds in (1000.0, -37.5):
        h, _, _ = transfer_function(shape, dx, dy, wl, ds, limit=limit)
        np.testing.assert_array_equal(h, _full_grid_transfer(shape, dx, dy, wl, ds, limit))


def test_quadrant_kernel_keeps_evanescent_bins_at_zero():
    shape, d, wl = (64, 48), 2e-4, WL_UM * 1e-3  # Nyquist 2500/mm > 1/λ: the corners are evanescent
    h, _, _ = transfer_function(shape, d, d, wl, 2e-3, limit=False)
    np.testing.assert_array_equal(h, _full_grid_transfer(shape, d, d, wl, 2e-3, False))
    assert np.count_nonzero(h == 0) > 0


def test_ds_independent_parts_live_in_the_byte_bounded_kernel_cache():
    """W7 wave L4: the |f| axes, phase per mm and evanescent mask of a grid are kept in ``wave.fft.kernel_cache``
    (bytes counted, LRU, read-only), not in an uncapped lru_cache; a second ds reuses them."""
    from optray.wave import fft as wfft
    from optray.wave.propagators import asm as asm_mod

    wfft.kernel_cache.clear()
    parts = asm_mod._kernel((64, 48), 0.004, 0.005, 0.5e-3)
    info = wfft.kernel_cache.info()
    assert info.entries == 1 and info.nbytes == sum(a.nbytes for a in parts)
    assert not any(a.flags.writeable for a in parts)
    asm_mod.transfer_quadrant((64, 48), 0.004, 0.005, 0.5e-3, 3.0)
    asm_mod.transfer_quadrant((64, 48), 0.004, 0.005, 0.5e-3, 7.0)
    assert wfft.kernel_cache.info().entries == 1 and wfft.kernel_cache.info().hits == 2
    wfft.kernel_cache.clear()


def test_energy_ratio_is_summed_in_float64():
    """W7 wave L5 (lead-approved, diagnostic only): P_out/P_in from float64 sums (complex64 sums drifted 4e-5 at
    1024²); the field is unchanged."""
    rng = np.random.default_rng(11)
    n = 1024
    u = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex64)
    field = Field(u, 0.002, 0.002, 0.6328, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    pilot = pilot_from_waist((0.5, 0.5), (0.0, 0.0), 0.0, 1.0, 0.6328, IDENTITY_FRAME)
    res = asm(field, pilot, 5.0, Medium(1.0, None))
    p = lambda v: float(np.sum(np.abs(v.astype(np.complex128)) ** 2))  # noqa: E731
    assert res.diagnostics["energy_ratio"] == pytest.approx(p(res.field.u) / p(u), rel=1e-9, abs=0)
