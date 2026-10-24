"""The other propagators on the shared FFT layer (W6 perf-fft): concentric, Debye and Fresnel1 reuse their kernels
from ``wave.fft.kernel_cache`` (bit-identical repeat calls) and cap the FFT workers. pop4 and TwoStepFresnel are
pilot-m2's (P3) until it merges."""

import dataclasses
import math
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import scipy.fft as sfft

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.wave_types import FIELD_DTYPE, Field, Medium, pilot_from_waist, sphere_exact_phase
from optray.wave import fft as wfft
from optray.wave.propagators import concentric as cmod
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
    cmod.input_cache.clear()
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
    cmod.input_cache.clear()
    with sfft.set_workers(8):
        prop(f, p, ds, AIR)
    assert seen and all(w == wfft.MAX_WORKERS for _, w in seen), seen


def test_explicit_worker_option_is_capped_too(monkeypatch):
    seen = []
    real = sfft.fft2
    monkeypatch.setattr(sfft, "fft2", lambda x, *a, **k: seen.append(k.get("workers")) or real(x, *a, **k))
    f, p = _beam(-60.0, 0.05, 64, 0.02)
    cmod.input_cache.clear()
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


def _fresh(prop, f, p, ds, monkeypatch):
    """The call with an empty input cache that stores nothing (today's path)."""
    with monkeypatch.context() as m:
        m.setattr(cmod, "input_cache", wfft.KernelCache(0))
        return prop(f, p, ds, AIR)


@pytest.mark.parametrize("rep", ["plane", "sphere_exact"])
def test_concentric_input_cache_hits_on_the_same_input_and_stays_bit_identical(rep, monkeypatch):
    f, p = _beam(-60.0, 0.05, 128, 0.02, rep=rep)
    other, _ = _beam(-60.0, 0.06, 128, 0.02, rep=rep)
    cmod.input_cache.clear()
    for k, ds in enumerate((20.0, 7.5, 33.0)):  # one input, many planes (a GSM mode's memoised anchor)
        got = concentric(f, p, ds, AIR)
        info = cmod.input_cache.info()
        assert (info.misses, info.hits, info.entries) == (1, k, 1)
        want = _fresh(concentric, f, p, ds, monkeypatch)
        np.testing.assert_array_equal(got.field.u, want.field.u)
        assert got.diagnostics == want.diagnostics and got.warnings == want.warnings
    concentric(other, p, 20.0, AIR)  # another input: a miss and a second entry
    assert cmod.input_cache.info().misses == 2 and cmod.input_cache.info().entries == 2


def test_a_plane_input_cache_hit_skips_its_residual_and_stays_bit_identical(monkeypatch):
    """Drain #6: a ``plane`` input is keyed by the plane field, so a hit also skips ``_plane_residual`` (the
    pilot-sphere residual: an exp over the grid); a fresh call (nothing cached) gives the same bits."""
    f, p = _beam(-60.0, 0.05, 128, 0.02)
    cmod.input_cache.clear()
    calls = []
    real = cmod._plane_residual
    monkeypatch.setattr(cmod, "_plane_residual", lambda *a: calls.append(1) or real(*a))
    for ds in (20.0, 7.5, 33.0):
        got = concentric(f, p, ds, AIR)
        assert calls == [1]
        want = _fresh(concentric, f, p, ds, monkeypatch)
        np.testing.assert_array_equal(got.field.u, want.field.u)
        assert (got.field.dx, got.field.ref_R, got.field.frame) == (want.field.dx, want.field.ref_R, want.field.frame)
        assert got.diagnostics == want.diagnostics and got.warnings == want.warnings
        calls.clear()
        calls.append(1)
    finer = dataclasses.replace(f, dx=0.019, dy=0.019)  # same samples on another grid: another residual
    concentric(finer, p, 20.0, AIR)
    assert calls == [1, 1] and cmod.input_cache.info().entries == 2


def test_concentric_input_cache_key_collision_recomputes(monkeypatch):
    f, p = _beam(-60.0, 0.05, 128, 0.02)
    u = f.u.copy()
    u[64, 70] *= 1.5  # differs from f away from the first sample
    g = dataclasses.replace(f, u=u)
    monkeypatch.setattr(cmod, "INPUT_KEY_SAMPLES", 1)  # the key samples element 0 only: f and g collide
    cmod.input_cache.clear()
    concentric(f, p, 20.0, AIR)
    got = concentric(g, p, 20.0, AIR)
    assert cmod.input_cache.info().hits == 1  # the key hit ...
    want = _fresh(concentric, g, p, 20.0, monkeypatch)  # ... but g's own input side was used
    np.testing.assert_array_equal(got.field.u, want.field.u)
    assert got.diagnostics == want.diagnostics


@pytest.mark.parametrize(("rep", "copy_bytes"), [("plane", 8), ("sphere_exact", 16)])
def test_concentric_input_cache_evicts_past_its_budget(monkeypatch, rep, copy_bytes):
    f, p = _beam(-60.0, 0.05, 64, 0.02, rep=rep)
    g, _ = _beam(-60.0, 0.06, 64, 0.02, rep=rep)
    entry = 64 * 64 * (copy_bytes + 16 * 4)  # input copy (a plane field's c64 u, else the c128 residual) + spectrum
    monkeypatch.setattr(cmod, "input_cache", wfft.KernelCache(int(1.5 * entry)))
    first = concentric(f, p, 20.0, AIR)
    concentric(g, p, 20.0, AIR)
    info = cmod.input_cache.info()
    assert (info.misses, info.entries, info.nbytes) == (2, 1, entry)  # f evicted (LRU)
    again = concentric(f, p, 20.0, AIR)
    assert cmod.input_cache.info().misses == 3
    np.testing.assert_array_equal(again.field.u, first.field.u)
    assert cmod.CONCENTRIC_INPUT_CACHE_MAX_BYTES == 384 * 2**20  # lead decisions (W6 P1, P2b)


def test_concentric_cached_input_side_is_read_only_and_never_written():
    f, p = _beam(-60.0, 0.05, 128, 0.02, rep="sphere_exact")
    cmod.input_cache.clear()
    concentric(f, p, 20.0, AIR)
    ((value, _),) = cmod.input_cache._entries.values()
    arrays = [a for a in value if isinstance(a, np.ndarray)]
    assert len(arrays) == 2 and not any(a.flags.writeable for a in arrays)
    before = [a.copy() for a in arrays]
    for ds in (5.0, 20.0, 41.0):
        concentric(f, p, ds, AIR)
    for a, b in zip(arrays, before, strict=True):
        np.testing.assert_array_equal(a, b)


def test_concentric_reused_product_buffer_is_bit_identical_to_a_fresh_one(monkeypatch):
    f, p = _beam(-60.0, 0.05, 128, 0.02, rep="sphere_exact")
    with monkeypatch.context() as m:
        m.setattr(cmod, "SCRATCH_MAX_PER_SHAPE", 0)  # nothing kept: a new buffer every call
        m.setattr(cmod, "_scratch", OrderedDict())
        want = [_fresh(concentric, f, p, ds, monkeypatch) for ds in (20.0, 7.5)]
    monkeypatch.setattr(
        cmod, "_scratch", OrderedDict({(256, 256): [np.full((256, 256), np.nan + 1j * np.nan)]})
    )  # dirty
    for ds, w in zip((20.0, 7.5), want, strict=True):
        got = concentric(f, p, ds, AIR)
        np.testing.assert_array_equal(got.field.u, w.field.u)
        assert got.diagnostics == w.diagnostics and got.warnings == w.warnings


def test_concentric_product_buffers_are_reused_and_capped(monkeypatch):
    f, p = _beam(-60.0, 0.05, 128, 0.02, rep="sphere_exact")
    monkeypatch.setattr(cmod, "_scratch", OrderedDict())
    concentric(f, p, 20.0, AIR)
    ((shape, free),) = cmod._scratch.items()
    assert shape == (256, 256) and len(free) == 1
    kept = free[0]
    concentric(f, p, 9.0, AIR)
    assert len(cmod._scratch[shape]) == 1 and cmod._scratch[shape][0] is kept
    taken = [cmod._take_scratch(shape) for _ in range(6)]
    assert taken[0] is kept and len({id(b) for b in taken}) == 6
    for b in taken:
        cmod._give_scratch(b)
    assert len(cmod._scratch[shape]) == cmod.SCRATCH_MAX_PER_SHAPE == 4


def test_concurrent_concentric_calls_never_share_a_product_buffer(monkeypatch):
    monkeypatch.setattr(cmod, "_scratch", OrderedDict())
    shape = (64, 64)
    barrier = threading.Barrier(4)

    def hold(k):
        buf = cmod._take_scratch(shape)
        buf[...] = k  # sentinel
        barrier.wait()  # all four hold a buffer at once
        intact = bool(np.all(buf == k))
        barrier.wait()
        cmod._give_scratch(buf)
        return id(buf), intact

    with ThreadPoolExecutor(4) as pool:
        for _ in range(3):  # later rounds take the returned buffers
            got = list(pool.map(hold, range(4)))
            assert len({i for i, _ in got}) == 4 and all(ok for _, ok in got)
    beams = [_beam(-60.0, w, 128, 0.02, rep="sphere_exact") for w in (0.04, 0.05, 0.06, 0.07)]
    want = [_fresh(concentric, f, p, 20.0, monkeypatch).field.u for f, p in beams]
    with ThreadPoolExecutor(4) as pool:
        for _ in range(3):
            got = list(pool.map(lambda fp: concentric(fp[0], fp[1], 20.0, AIR).field.u, beams))
            for g, w in zip(got, want, strict=True):
                np.testing.assert_array_equal(g, w)


def test_concentric_free_buffers_stay_within_the_byte_cap_across_shapes(monkeypatch):
    assert cmod.CONCENTRIC_SCRATCH_MAX_BYTES == 256 * 2**20  # I6 R1 M3
    monkeypatch.setattr(cmod, "_scratch", OrderedDict())
    a, b, c = (64, 64), (32, 128), (128, 32)  # 64 KiB each
    monkeypatch.setattr(cmod, "CONCENTRIC_SCRATCH_MAX_BYTES", 3 * 64 * 64 * 16)
    for shape in (a, a, b, b):
        cmod._give_scratch(np.empty(shape, np.complex128))
    assert {s: len(f) for s, f in cmod._scratch.items()} == {a: 1, b: 2}  # the least recently used shape gave one up
    kept_a = cmod._scratch[a][0]
    assert cmod._take_scratch(a) is kept_a  # a is now the most recently used
    cmod._give_scratch(kept_a)
    cmod._give_scratch(np.empty(c, np.complex128))
    assert {s: len(f) for s, f in cmod._scratch.items()} == {a: 1, c: 1, b: 1}
    assert sum(x.nbytes for f in cmod._scratch.values() for x in f) <= cmod.CONCENTRIC_SCRATCH_MAX_BYTES


def test_clear_caches_empties_every_fft_layer_cache_and_results_stay_bit_identical():
    from optray.wave.propagators import asm as asm_mod
    from optray.wave.propagators import pop4 as pop4_mod

    f, p = _beam(-60.0, 0.05, 128, 0.02, rep="sphere_exact")
    g, q = _beam(0.0, 0.2, 128, 0.02)
    h, r = _beam(0.0, 0.002, 128, 0.0005)  # a 2 µm waist: ASM through its region, then concentric (pop4.leg_cache)
    wfft.clear_caches()

    def run():
        return (
            concentric(f, p, 20.0, AIR).field.u,
            asm_mod.asm(g, q, 30.0, AIR).field.u,
            pop4_mod.pop4(h, r, 0.2, AIR).field.u,
        )

    first = run()
    assert wfft.kernel_cache.info().entries and cmod.input_cache.info().entries and cmod._scratch
    assert any(k[0] == "asm_parts" for k in wfft.kernel_cache._entries) and pop4_mod.leg_cache.info().entries
    wfft.clear_caches()
    assert wfft.kernel_cache.info() == (0, 0, 0, 0) and cmod.input_cache.info() == (0, 0, 0, 0)
    assert not cmod._scratch and pop4_mod.leg_cache.info() == (0, 0, 0, 0)
    again = run()
    for x, y in zip(first, again, strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("budget", [1, 3, 4])
@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_row_block_chirps_equal_the_whole_array_formula_bit_for_bit(budget, dtype, monkeypatch):
    """W6 drain #4: fresnel2's chirps are built in row blocks on ``wave.fft.map_rows``; every op is elementwise, so the
    bits (sign of zero included) are those of the whole-array expression, at any thread budget."""
    from optray.wave.propagators import fresnel2 as f2

    monkeypatch.setattr(wfft.kernel_cache, "get", lambda key, build: build())
    shape, dx, dy, d, n, wl0 = (37, 64), 0.0039, 0.0041, 87.0, 1.33, 0.53e-3
    c = np.array([[1.1e-3, 2e-4], [3e-4, -0.9e-3]])
    k0 = 2.0 * math.pi / wl0
    x, y = f2._coords(shape, dx, dy)
    pre = np.exp(-0.5j * k0 * (f2._quad(c, x, y) + (n / d) * (x * x + y * y))).astype(dtype)
    post = np.exp(1j * (-0.5 * k0 * ((n / d) * (x * x + y * y) - f2._quad(c, x, y)))).astype(dtype)
    bits = np.uint64 if dtype == np.complex128 else np.uint32
    with wfft.fft_threads_scope(budget):
        got_pre = f2._pre_chirp(shape, dx, dy, c, d, n, wl0, dtype)
        got_post = f2._post_chirp(shape, dx, dy, c, d, n, wl0, dtype)
    for got, want in ((got_pre, pre), (got_post, post)):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got.view(bits), want.view(bits))


@pytest.mark.parametrize("budget", [1, 3, 4])
def test_row_block_asm_quadrant_equals_the_whole_array_formula_bit_for_bit(budget):
    """W6 drain #4: ASM's ds-independent parts and the cos/sin of its quadrant are built in row blocks."""
    from optray.wave.propagators import asm as asm_mod

    shape, dx, dy, wl, ds = (41, 30), 0.0004, 0.0007, 0.6328e-3, 3.0
    a = 1.0 / wl
    fx, fy = wfft.freq_quadrant(shape[1], dx), wfft.freq_quadrant(shape[0], dy)
    f2 = fy[:, None] ** 2 + fx[None, :] ** 2
    ppm = 2.0 * math.pi * f2 / (a + np.sqrt(np.abs(a * a - f2)))
    phase = (ppm * ds).astype(np.float32)
    want = np.empty(phase.shape, np.complex64)
    np.cos(phase, out=want.real)
    np.sin(phase, out=want.imag)
    want[f2 >= a * a] = 0
    wfft.kernel_cache.clear()
    with wfft.fft_threads_scope(budget):
        got, *_ = asm_mod.transfer_quadrant(shape, dx, dy, wl, ds, limit=False)
        _, _, got_ppm, got_evan = asm_mod._kernel(shape, dx, dy, wl)
    np.testing.assert_array_equal(got_ppm.view(np.uint64), ppm.view(np.uint64))
    np.testing.assert_array_equal(got_evan, f2 >= a * a)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
    wfft.kernel_cache.clear()
