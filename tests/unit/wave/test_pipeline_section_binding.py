"""W6 section binding (lead decision (A), inert by default): ``WavePipeline(section_grid=((ny, nx), dx, dy))`` makes a
replay to the range end land directly on that grid (the last Fresnel leg as ``Fresnel1(out_grid=…)``), while ``at(s)``
keeps the padded build everywhere. Oracles on the AC-19 LED full tier (0.53 µm point fields)."""

import functools

import numpy as np
import pytest

from optray.contracts.wave_types import Field, GridSpec
from optray.wave import fft as wfft
from optray.wave import pipeline as pl
from optray.wave.resample import resample_to_grid
from tests.unit.wave import test_pop4 as T

PAD_GRID_REL_L2 = 1e-6  # bound onto the padded path's own grid vs the padded replay
OTHER_PITCH_REL_L2 = 1e-4  # bound at 1.0 µm vs the padded replay sinc-resampled onto that grid


def _led(section_grid=None):
    import optray.sources.led_section as ls
    from optray.contracts.source_imaging_types import LedSource, Spectrum
    from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface
    from optray.glass.catalog import default_glass_provider

    c = T._AC["ac19"]
    led = LedSource(
        emitter_mm=tuple(c["led_emitter_mm"]),
        spectrum=Spectrum(center_um=c["led_center_nm"] * 1e-3, fwhm_um=c["led_fwhm_nm"] * 1e-3),
        pattern=c["led_pattern"],
        pattern_param=1.0,
        distance_mm=200.0,
    )
    lens = build_system(
        [
            make_surface(0, thickness=200.0),
            paraxial_surface(1, 100.0, 200.0, aperture_radius_mm=5.0, is_stop=True),
            make_surface(2),
        ],
        wavelengths_um=(c["led_center_nm"] * 1e-3,),
    )
    fac = functools.partial(pl.WavePipeline, section_grid=section_grid)
    cache, plane = ls._build(lens, default_glass_provider(), led, 0.53, GridSpec(), False, None, fac)
    na = ls.cone_na(lens, led)
    inputs = [ls.point_field(plane, led, 0.53, (x, 0.0), na=na)[0] for x in (0.0, 0.1)]
    return cache, inputs


def _replays(cache, inputs):
    out = []
    for f in inputs:
        r = cache.replay(f, 200.0)
        out.append((r, [code for code, _ in cache.replay_warnings()]))
    return out


@pytest.fixture(scope="module")
def unbound():
    cache, inputs = _led()
    return cache, inputs, _replays(cache, inputs)


def _rel_l2(a, b):
    a, b = np.asarray(a, np.complex128), np.asarray(b, np.complex128)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_section_grid_is_validated():
    for bad in (((0, 4), 1.0, 1.0), ((4, 4), 0.0, 1.0), ((4, 4), 1.0, float("nan"))):
        with pytest.raises(ValueError, match="section_grid"):
            _led(bad)


@pytest.mark.slow
def test_binding_leaves_at_s_unchanged_and_lands_on_the_padded_grid(unbound):
    cache0, inputs, rep0 = unbound
    ref = cache0.at(200.0)
    wfft.kernel_cache.clear()
    cache1, inputs1 = _led(((ref.u.shape[0], ref.u.shape[1]), ref.dx, ref.dy))
    for s in (0.0, 50.0, 150.0, 199.9, 200.0):  # every plane of the build, the bound end plane included
        np.testing.assert_array_equal(cache1.at(s).u, cache0.at(s).u)
        assert cache1.warnings_at(s) == cache0.warnings_at(s)
    for (r1, w1), (r0, w0) in zip(_replays(cache1, inputs1), rep0, strict=True):
        assert w1 == w0 and r1.u.shape == r0.u.shape and (r1.dx, r1.dy) == (r0.dx, r0.dy)
        # The padded path holds its Fresnel window (the zero-filled border beyond it comes from the skip leg's window
        # fit); the zoom also fills that border with the field's own wings. On the padded window: round-off.
        lit = np.abs(r0.u) > 0
        rows, cols = np.flatnonzero(lit.any(axis=1)), np.flatnonzero(lit.any(axis=0))
        inner = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        assert _rel_l2(r1.u[inner], r0.u[inner]) <= PAD_GRID_REL_L2


@pytest.mark.slow
def test_binding_at_another_pitch_matches_the_resampled_padded_replay(unbound):
    cache0, inputs, rep0 = unbound
    # Finer than the padded 1.2 µm (the oracle is a sinc interpolation); 1.02 mm keeps 99.78 % of each point's image
    # (the stop's diffraction wings), within the binding's ENERGY_LOSS_WARN_REL/2 (a 0.51 mm window keeps 99.41 %).
    section = ((1024, 1024), 1.0e-3, 1.0e-3)
    wfft.kernel_cache.clear()
    cache1, inputs1 = _led(section)
    for (r1, w1), (r0, w0) in zip(_replays(cache1, inputs1), rep0, strict=True):
        assert (r1.u.shape, r1.dx, r1.dy) == section and w1 == w0
        target = GridSpec(n=1024, preview_n=1024, n_max=1024, dx_mm=1.0e-3, dy_mm=1.0e-3)
        oracle = resample_to_grid(r0, target)
        assert isinstance(oracle, Field)
        assert _rel_l2(r1.u, oracle.u) <= OTHER_PITCH_REL_L2


@pytest.mark.slow
def test_binding_that_would_clip_refuses_and_keeps_the_padded_replay(unbound):
    _, _, rep0 = unbound
    wfft.kernel_cache.clear()
    cache1, inputs1 = _led(((32, 32), 1.0e-3, 1.0e-3))  # 32 µm: clips every point's image
    for (r1, w1), (r0, w0) in zip(_replays(cache1, inputs1), rep0, strict=True):
        assert w1 == w0
        np.testing.assert_array_equal(r1.u, r0.u)  # refused: today's path, bit for bit
