"""Unit tests for sources/led_section.py (isoplanatic LED convolution, contract v1.9 C1/C2/C3/C5).

``resample_to_grid`` (C3) and the pipeline's ``input_field``/``input_plane`` (C1) are real; ``replay``
(C2, lane pilot-m2 P2) is not merged yet. Two stand-ins carry the C2 signature until it is:

- ``_FakePipeline``: an analytic PARAXIAL lens (optional stop at the lens) followed by an angular-spectrum
  (Fresnel-exact) leg on the input grid, for the bulk of the tests (fast, any anamorphic lens).
- ``_replay_by_rebuild``: the real ``WavePipeline`` whose ``replay(field, s)`` rebuilds the pipeline with
  ``input_field=(field, on-axis pilot)`` and returns ``at(s)``; slower, so only the coherent-limit set-up
  runs on it here. AC-13 is the end-to-end check once P2 lands.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import math
from collections import deque
from concurrent.futures import CancelledError

import numpy as np
import pytest
from scipy.signal import fftconvolve

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.source_imaging_types import LedSource, PointSource, Spectrum
from optray.contracts.wave_types import (
    FIELD_DTYPE,
    Field,
    GridSpec,
    InputPlane,
    ReplayableFieldCache,
    sphere_exact_phase,
)
from optray.contracts.zmx_types import PARAXIAL_FOCAL_PARM, build_system, make_surface, paraxial_surface
from optray.glass.catalog import default_glass_provider
from optray.sources import led_section as mod
from optray.sources.led_section import (
    LED_MAX_NA,
    centroid,
    cone_na,
    led_section_iter,
    measure_j_eff,
    point_field,
)
from optray.wave.metrics import second_moment_radius
from optray.wave.pipeline import WavePipeline
from optray.wave.resample import resample_to_grid

# --- fakes (C1 InputFieldPipeline, C2 ReplayableFieldCache, C3 resample_to_grid) -------------------


class _FakeCache:
    is_preview: bool

    def __init__(self, pipe: _FakePipeline, plane: InputPlane, preview: bool) -> None:
        self.pipe, self.plane, self.is_preview = pipe, plane, preview
        self.replays = 0

    def replay(self, field_in: Field, out_s_mm: float) -> Field:
        assert field_in.u.shape == self.plane.shape and field_in.dx == self.plane.dx_mm
        assert field_in.s_mm == self.plane.s_mm and field_in.representation == "sphere_exact"
        self.replays += 1
        ny, nx = field_in.u.shape
        x = ((np.arange(nx) - nx // 2) * field_in.dx)[None, :]
        y = ((np.arange(ny) - ny // 2) * field_in.dy)[:, None]
        k0 = field_in.k0_per_mm
        u = field_in.u.astype(np.complex128) * np.exp(1j * sphere_exact_phase(x, y, field_in.ref_R, k0, 1.0))
        if self.pipe.rim is not None:
            u = u * (np.hypot(x, y) <= self.pipe.rim)
        u = u * np.exp(1j * k0 * (x * x / (2 * self.pipe.fx) + y * y / (2 * self.pipe.fy)))  # D18 PARAXIAL
        if out_s_mm != 0.0:  # angular spectrum, zero-padded 2x, envelope kernel exp(+i2πΔs(1/λ − √(1/λ² − f²)))
            shape = (2 * ny, 2 * nx)
            fx = np.fft.fftfreq(shape[1], field_in.dx)[None, :]
            fy = np.fft.fftfreq(shape[0], field_in.dy)[:, None]
            inv = 1.0 / field_in.wl0_mm
            f2 = fx * fx + fy * fy
            h = np.where(
                f2 < inv * inv, np.exp(2j * np.pi * out_s_mm * f2 / (inv + np.sqrt(np.abs(inv * inv - f2)))), 0
            )
            u = np.fft.ifft2(np.fft.fft2(u, shape) * h)[:ny, :nx]
        frame = IDENTITY_FRAME.translated_along_z(out_s_mm)
        return Field(
            u.astype(FIELD_DTYPE), field_in.dx, field_in.dy, field_in.wl0_um, 1.0, out_s_mm, "plane", None, None, frame
        )

    def replay_warnings(self):
        return []

    def at(self, s_mm):
        return self.replay(self.pipe.input_field[0], s_mm)

    def warnings_at(self, s_mm):
        return []

    def medium_mask(self, s_mm):
        return np.ones(self.plane.shape, dtype=bool)

    def ideal_at(self, s_mm):
        return np.zeros(self.plane.shape)

    def s_range(self):
        return (0.0, math.inf)


class _FakePipeline:
    """Analytic PARAXIAL lens at SURF 1 (stop radius from its aperture, ``fy`` optional for an anamorphic
    lens), input plane at its vertex with a fixed ``pitch`` (the preview tier keeps the window)."""

    built: list[_FakePipeline] = []

    def __init__(self, system, glass, source, grid, surface_model="ray", *, input_field=None, pitch, fy=None):
        assert isinstance(source, PointSource) and source.xy_mm == (0.0, 0.0)
        lens = system.surfaces[1]
        assert lens.kind == "PARAXIAL"
        self.fx = dict(lens.parm)[PARAXIAL_FOCAL_PARM]
        self.fy = self.fx if fy is None else fy
        self.rim = lens.apertures[0].a if lens.apertures else None
        self.source, self.grid, self.input_field, self.pitch = source, grid, input_field, pitch
        _FakePipeline.built.append(self)

    def input_plane(self, preview=False):
        n = self.grid.preview_n if preview else self.grid.n
        d = self.pitch * self.grid.n / n
        return InputPlane(0.0, IDENTITY_FRAME, 1.0, d, d, (n, n))

    def build_cache(self, cancel=None, preview=False):
        field, pilot = self.input_field
        plane = self.input_plane(preview)
        assert field.u.shape == plane.shape and field.wl0_um == self.source.wl_um
        assert pilot.s_mm == field.s_mm and pilot.n == field.n and pilot.wl0_um == field.wl0_um
        return _FakeCache(self, plane, preview)


class _RebuildCache:
    """C2 stand-in over a real cache: ``replay`` = a fresh build with ``input_field=(field, pilot)``."""

    def __init__(self, cache, rebuild, preview: bool) -> None:
        self.cache, self.rebuild, self.is_preview = cache, rebuild, preview
        self.replays = 0

    def replay(self, field_in: Field, out_s_mm: float) -> Field:
        self.replays += 1
        return self.rebuild(field_in).build_cache(None, self.is_preview).at(out_s_mm)

    def replay_warnings(self):
        return []

    def at(self, s_mm):
        return self.cache.at(s_mm)

    def warnings_at(self, s_mm):
        return self.cache.warnings_at(s_mm)

    def medium_mask(self, s_mm):
        return self.cache.medium_mask(s_mm)

    def ideal_at(self, s_mm):
        return self.cache.ideal_at(s_mm)

    def s_range(self):
        return self.cache.s_range()


class _RebuildPipeline:
    def __init__(self, pipe, rebuild) -> None:
        self.pipe, self.rebuild = pipe, rebuild

    def input_plane(self, preview=False):
        return self.pipe.input_plane(preview)

    def build_cache(self, cancel=None, preview=False):
        return _RebuildCache(self.pipe.build_cache(cancel, preview), self.rebuild, preview)


def _replay_by_rebuild(factory):
    """Wrap a real C1 ``WavePipelineFactory`` so its caches replay by rebuilding (until P2)."""

    def make(system, glass, source, grid, surface_model="ray", *, input_field=None):
        pipe = factory(system, glass, source, grid, surface_model, input_field=input_field)
        if input_field is None:
            return pipe
        pilot = input_field[1]

        def rebuild(field):
            return factory(system, glass, source, grid, surface_model, input_field=(field, pilot))

        return _RebuildPipeline(pipe, rebuild)

    return make


def _run(system, led, s_mm, grid, patches=(3, 3), *, pitch=None, fy=None, preview=False, cancel=None, real=False):
    if real:
        factory = _replay_by_rebuild(WavePipeline)
        glass = default_glass_provider()
    else:
        factory = functools.partial(_FakePipeline, pitch=pitch, fy=fy)
        glass = None
    return mod._led_iter(
        system, glass, led, s_mm, grid, patches, cancel, preview=preview, factory=factory, resample=resample_to_grid
    )


def _section(system, led, s_mm, grid, patches=(3, 3), **kw) -> np.ndarray:
    (acc,) = deque(_run(system, led, s_mm, grid, patches, **kw), maxlen=1)
    return acc.image()


# --- geometry: AC-13 shaped set-ups -------------------------------------------------------------------

_DEF_L, _DEF_F, _DEF_RHO, _DEF_Z = 60.0, 50.0, 2.0, 100.0  # LED -> stop/lens, f, stop radius, defocus plane
_DEF_PITCH, _DEF_N = 0.0118, 512
_COH_D, _COH_F, _COH_THETA, _COH_WL = 200.0, 100.0, 2e-3, 0.6328
_COH_PITCH, _COH_N = 0.008, 256


def _def_system():
    return build_system(
        [
            make_surface(0, thickness=_DEF_L),
            paraxial_surface(1, _DEF_F, 300.0, aperture_radius_mm=_DEF_RHO, is_stop=True),
            make_surface(2),
        ],
        wavelengths_um=(0.53,),
    )


def _def_led(emitter=(1.0, 1.0), spectrum=None) -> LedSource:
    return LedSource(emitter, spectrum or Spectrum(0.53, 0.0), "lambertian", 1.0, _DEF_L)


def _def_grid(n=_DEF_N, preview_n=256) -> GridSpec:
    return GridSpec(n=n, preview_n=preview_n, dx_mm=_DEF_PITCH, dy_mm=_DEF_PITCH, auto_promote=False)


def _coh_system():
    return build_system(
        [make_surface(0, thickness=_COH_D), paraxial_surface(1, _COH_F, _COH_D), make_surface(2)],
        wavelengths_um=(_COH_WL,),
    )


def _coh_led(size) -> LedSource:
    return LedSource((size, size), Spectrum(_COH_WL, 0.0), "gaussian", _COH_THETA, _COH_D)


def _coh_grid() -> GridSpec:
    return GridSpec(n=_COH_N, dx_mm=_COH_PITCH, dy_mm=_COH_PITCH, auto_promote=False)


def _coords(n, d):
    return (np.arange(n) - n // 2) * d


def _rel_l2(a, ref):
    a, ref = a / a.sum(), ref / ref.sum()
    return float(np.linalg.norm(a - ref) / np.linalg.norm(ref))


def _block(a, k=16):
    ny, nx = a.shape
    return a.reshape(ny // k, k, nx // k, k).sum(axis=(1, 3))


def _box(half_x, half_y, d):
    m = int(np.ceil(max(half_x, half_y) / d)) + 1
    k = np.arange(-m, m + 1) * d

    def overlap(h):
        return np.clip(np.minimum(k + d / 2, h) - np.maximum(k - d / 2, -h), 0.0, None)

    return np.outer(overlap(half_y), overlap(half_x))


def _disc_box(blur, mag, n, d, emitter=(1.0, 1.0)):
    """Geometric model: the on-axis point's blur disc ⊛ the emitter scaled by |mag| (delta when 0)."""
    x = _coords(n, d)
    disc = (np.hypot(x[None, :], x[:, None]) <= blur).astype(float)
    if mag == 0.0:
        return disc
    return fftconvolve(disc, _box(abs(mag) * emitter[0] / 2, abs(mag) * emitter[1] / 2, d), mode="same")


def _def_abcd(z):
    a = 1.0 - z / _DEF_F
    b = _DEF_L * a + z
    a_eff = a - b / _DEF_L
    return a, a_eff, abs(a - a_eff) * _DEF_RHO


def _gauss(n, d, w, cx=0.0, cy=0.0):
    x = _coords(n, d)
    return np.exp(-2.0 * ((x[None, :] - cx) ** 2 + (x[:, None] - cy) ** 2) / w**2)


_CACHE: dict[tuple, np.ndarray] = {}


def _cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


# --- point field (C1 input) --------------------------------------------------------------------------


def _plane(d=0.01, n=128, s=0.0):
    return InputPlane(s, IDENTITY_FRAME, 1.0, d, d, (n, n))


def test_point_field_lies_on_the_plane_as_sphere_exact_about_the_emitter():
    plane = _plane()
    field, pilot = point_field(plane, _def_led(), 0.53, (0.0, 0.0))
    assert field.u.shape == plane.shape and field.u.dtype == FIELD_DTYPE
    assert (field.dx, field.dy, field.s_mm, field.n, field.frame) == (plane.dx_mm, plane.dy_mm, 0.0, 1.0, plane.frame)
    assert field.representation == "sphere_exact" and field.ref_R == (_DEF_L, _DEF_L)
    assert (pilot.s_mm, pilot.n, pilot.wl0_um, pilot.frame) == (0.0, 1.0, 0.53, plane.frame)
    # pilot: the reference sphere (Re Q⁻¹ = n/R) with a positive width term
    q_inv = np.linalg.inv(pilot.Q)
    assert q_inv[0, 0].real == pytest.approx(1.0 / _DEF_L, rel=1e-12)
    assert q_inv[0, 0].imag < 0
    # on-axis point: the residual phase is flat (the reference is its own sphere)
    assert np.max(np.abs(np.angle(field.u))) < 1e-6


def test_lambertian_point_field_intensity_is_cos_m_plus_3():
    plane = _plane(d=0.5, n=128)  # ±32 mm at 60 mm: θ up to ~28°
    field, _ = point_field(plane, _def_led(), 0.53, (0.0, 0.0))
    x = _coords(128, 0.5)
    cos = _DEF_L / np.sqrt(_DEF_L**2 + x[None, :] ** 2 + x[:, None] ** 2)
    np.testing.assert_allclose(np.abs(field.u) ** 2, cos ** (1 + 3), rtol=1e-5)


def test_gaussian_point_field_width_and_pilot():
    plane = _plane(d=0.01, n=256)
    field, pilot = point_field(plane, _coh_led(0.0), _COH_WL, (0.0, 0.0))
    x = _coords(256, 0.01)
    theta = np.arctan(np.hypot(x[None, :], x[:, None]) / _COH_D)
    expected = np.exp(-2 * theta**2 / _COH_THETA**2) * np.cos(theta) ** 3
    np.testing.assert_allclose(np.abs(field.u) ** 2, expected, rtol=1e-5, atol=1e-7)
    w = math.sqrt(-(_COH_WL * 1e-3) / (math.pi * np.linalg.inv(pilot.Q)[0, 0].imag))
    assert w == pytest.approx(_COH_THETA * _COH_D, rel=0.01)


def test_off_axis_point_enters_as_a_linear_phase_with_the_d18_sign():
    # D18: phase = −k0·OPL, so a point at +x_p is nearer the plane's +x side: residual ≈ +k0·x·x_p/r0.
    xp = 0.1
    plane = _plane(d=0.01, n=128)
    field, _ = point_field(plane, _coh_led(0.0), _COH_WL, (xp, 0.0))
    row = np.unwrap(np.angle(field.u[64, :].astype(np.complex128)))
    slope = np.polyfit(_coords(128, 0.01), row, 1)[0]
    k0 = 2 * math.pi / (_COH_WL * 1e-3)
    assert slope == pytest.approx(k0 * xp / _COH_D, rel=1e-3)
    assert np.max(np.abs(np.diff(np.unwrap(np.angle(field.u[:, 64].astype(np.complex128)))))) < 1e-4  # no y tilt


def test_point_field_is_dark_behind_the_emitter_and_rejects_a_plane_through_it():
    plane = InputPlane(-_DEF_L, IDENTITY_FRAME.translated_along_z(-_DEF_L), 1.0, 0.01, 0.01, (8, 8))
    with pytest.raises(ValueError, match="through the emitter"):
        point_field(plane, _def_led(), 0.53, (0.0, 0.0))
    field, _ = point_field(_plane(s=0.0), dataclasses.replace(_def_led(), distance_mm=-5.0), 0.53, (0.0, 0.0))
    assert not np.any(field.u)


# --- cone NA ----------------------------------------------------------------------------------------


def test_cone_na_from_stop_pattern_and_cap():
    led = _def_led()
    assert cone_na(_def_system(), led) == pytest.approx(math.sin(math.atan((2.0 + math.sqrt(0.5)) / 60.0)), rel=1e-12)
    coh = _coh_led(0.2)
    expected = math.sin(math.atan(math.tan(3 * _COH_THETA) + 0.5 * math.hypot(0.2, 0.2) / _COH_D))
    assert cone_na(_coh_system(), coh) == pytest.approx(expected, rel=1e-12)
    assert cone_na(_coh_system(), dataclasses.replace(led, distance_mm=200.0)) == LED_MAX_NA  # Lambertian, no rim


# --- J_eff (2×2 centroid Jacobian) ---------------------------------------------------------------------


def _j(system, led, s, pitch, n, *, fy=None, size=(1 / 3, 1 / 3), centre=(0.0, 0.0)):
    pipe = _FakePipeline(
        system,
        None,
        PointSource(led.spectrum.center_um, (0.0, 0.0), led.distance_mm, 0.1),
        GridSpec(n=n),
        pitch=pitch,
        fy=fy,
    )
    plane = pipe.input_plane()
    pipe.input_field = point_field(plane, led, led.spectrum.center_um, (0.0, 0.0))
    cache = pipe.build_cache()
    return measure_j_eff(cache, plane, led, led.spectrum.center_um, centre, size, s)[1]


def test_j_eff_at_defocus_with_stop_follows_the_chief_through_the_stop():
    _, a_eff, _ = _def_abcd(_DEF_Z)  # −z/L = −1.667, not A = −1
    j = _j(_def_system(), _def_led(), _DEF_Z, _DEF_PITCH, _DEF_N, centre=(1 / 3, 0.0))
    np.testing.assert_allclose(np.diag(j), [a_eff, a_eff], rtol=0.02)
    assert abs(j[0, 1]) < 0.02 and abs(j[1, 0]) < 0.02


def test_j_eff_vanishes_at_the_stop_image_plane():
    j = _j(_def_system(), _def_led(), 0.0, _DEF_PITCH, _DEF_N)
    assert np.max(np.abs(j)) < 0.02


def test_j_eff_is_anamorphic_for_a_gaussian_pattern_through_a_cylindrical_lens():
    # No stop, mean ray angle 0: the centroid follows A per axis, A_x = 1 − 200/100, A_y = 1 − 200/80.
    j = _j(_coh_system(), _coh_led(0.2), _COH_D, _COH_PITCH, _COH_N, fy=80.0, size=(0.05, 0.05))
    np.testing.assert_allclose(np.diag(j), [-1.0, -1.5], rtol=0.02)
    assert abs(j[0, 1]) < 0.02 and abs(j[1, 0]) < 0.02


def test_centroid_of_dark_field_is_none_and_gives_zero_j():
    dark = Field(np.zeros((4, 4), FIELD_DTYPE), 0.1, 0.1, 0.5, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    assert centroid(dark) is None

    class _Dark:
        def replay(self, field_in, out_s_mm):
            return dark

    _, j = measure_j_eff(_Dark(), _plane(n=4), _def_led(), 0.53, (0.0, 0.0), (0.3, 0.3), 1.0)
    assert not np.any(j)


# --- sections against geometric / analytic references -----------------------------------------------


def _def_section(z):
    return _cached(("def", z), lambda: _section(_def_system(), _def_led(), z, _def_grid(), pitch=_DEF_PITCH))


def test_defocus_stop_section_matches_the_j_eff_geometric_model():
    # AC-13 (a) shape: disc of the point ⊛ the emitter scaled by A_eff, within 3 % in 16×16 bins
    a, a_eff, blur = _def_abcd(_DEF_Z)
    image = _def_section(_DEF_Z)
    model = _disc_box(blur, a_eff, _DEF_N, _DEF_PITCH)
    control = _disc_box(blur, a, _DEF_N, _DEF_PITCH)
    err, err_control = _rel_l2(_block(image), _block(model)), _rel_l2(_block(image), _block(control))
    assert err <= 0.03, err
    assert err_control >= 0.10, err_control


def test_pupil_plane_section_is_finite_and_the_sharp_stop_disc():
    # AC-13 (c) shape: J_eff -> 0 gives a delta kernel (no det J division), the emitter does not blur the stop
    image = _def_section(0.0)
    assert np.all(np.isfinite(image)) and image.sum() > 0
    err = _rel_l2(_block(image), _block(_disc_box(_DEF_RHO, 0.0, _DEF_N, _DEF_PITCH)))
    blurred = _rel_l2(_block(image), _block(_disc_box(_DEF_RHO, 1.0, _DEF_N, _DEF_PITCH)))
    assert err <= 0.03 < blurred, (err, blurred)


def _coh_section(size, patches=(3, 3), s=_COH_D):
    key = ("coh", size, patches, s)
    return _cached(key, lambda: _section(_coh_system(), _coh_led(size), s, _coh_grid(), patches, pitch=_COH_PITCH))


def test_coherent_limit_small_emitter_matches_the_laser_spot():
    # AC-13 coherent limit shape: Gaussian pattern θ -> laser of waist λ/(πθ), imaged 2f-2f (|m| = 1)
    w0 = _COH_WL * 1e-3 / (math.pi * _COH_THETA)
    err = _rel_l2(_coh_section(0.001), _gauss(_COH_N, _COH_PITCH, w0))
    assert err < 0.02, err


def test_coherent_limit_emitter_sum_agrees_with_the_convolution():
    # A 16×16 explicit sum of laser spots at A·x_p = −x_p (AC-13 cross-check 1 shape)
    size = 0.05
    w0 = _COH_WL * 1e-3 / (math.pi * _COH_THETA)
    pts = ((np.arange(16) + 0.5) / 16 - 0.5) * size
    explicit = sum(_gauss(_COH_N, _COH_PITCH, w0, -xp, -yp) for xp in pts for yp in pts)
    image = _coh_section(size)
    assert _rel_l2(image, explicit) <= 0.03
    assert _rel_l2(image, _gauss(_COH_N, _COH_PITCH, w0)) > 0.03  # the emitter size is not ignored


def _encircled(image, d, radius):
    x = _coords(image.shape[0], d)
    return float(image[np.hypot(x[None, :], x[:, None]) <= radius].sum() / image.sum())


def test_converging_lens_images_the_point_at_its_paraxial_image():
    # D18 sign test: LED 60 mm before a PARAXIAL f = 50 lens images at +300 mm (converging, not diverging).
    led = _def_led((0.0, 0.0))
    ee = {}  # power within 0.1 mm (≈ the Airy radius 1.22λ/NA at NA 2/300; the ±50 mm blur discs have r = 0.33)
    for s in (250.0, 300.0, 350.0):
        image = _cached(("sign", s), lambda s=s: _section(_def_system(), led, s, _def_grid(), (1, 1), pitch=_DEF_PITCH))
        ee[s] = _encircled(image, _DEF_PITCH, 0.1)
    assert ee[300.0] > 0.5 and ee[300.0] > 3 * max(ee[250.0], ee[350.0]), ee


def test_zero_size_emitter_gives_the_point_image_unblurred():
    image = _coh_section(0.0, (1, 1))
    assert np.all(np.isfinite(image))
    assert _rel_l2(image, _coh_section(0.0, (3, 3))) < 1e-6  # every patch is the same point, J columns zero


# --- real C1 pipeline (WavePipeline input_field) with the rebuild replay ----------------------------


def _real_coh_grid():
    w0 = _COH_WL * 1e-3 / (math.pi * _COH_THETA)
    dx = (0.1 + 3.0 * w0) / (_COH_N // 2)  # AC-13's window: |A|·0.2/2 + 3 w
    return GridSpec(n=_COH_N, dx_mm=dx, dy_mm=dx, auto_promote=False), w0


def test_point_field_passes_the_real_pipeline_input_check_and_focuses_at_2f():
    led = _coh_led(0.0)
    source = PointSource(_COH_WL, (0.0, 0.0), _COH_D, cone_na(_coh_system(), led))
    glass = default_glass_provider()
    plane = WavePipeline(_coh_system(), glass, source, GridSpec(n=_COH_N)).input_plane(False)
    given = point_field(plane, led, _COH_WL, (0.0, 0.0))
    cache = WavePipeline(_coh_system(), glass, source, GridSpec(n=_COH_N), input_field=given).build_cache()
    w0 = _COH_WL * 1e-3 / (math.pi * _COH_THETA)
    np.testing.assert_allclose(second_moment_radius(cache.at(_COH_D)), [w0, w0], rtol=0.02)
    off = (dataclasses.replace(given[0], s_mm=plane.s_mm + 1.0), given[1])
    with pytest.raises(ValueError, match="input_field"):
        WavePipeline(_coh_system(), glass, source, GridSpec(n=_COH_N), input_field=off).build_cache()


def test_real_pipeline_coherent_limit_and_emitter_sum():
    grid, w0 = _real_coh_grid()
    small = _cached(("real", 0.001), lambda: _section(_coh_system(), _coh_led(0.001), _COH_D, grid, real=True))
    assert _rel_l2(small, _gauss(_COH_N, grid.dx_mm, w0)) < 0.02
    size = 0.05
    pts = ((np.arange(16) + 0.5) / 16 - 0.5) * size
    explicit = sum(_gauss(_COH_N, grid.dx_mm, w0, -xp, -yp) for xp in pts for yp in pts)
    image = _cached(("real", size), lambda: _section(_coh_system(), _coh_led(size), _COH_D, grid, real=True))
    assert _rel_l2(image, explicit) <= 0.03


# --- progressive iterator (C5) ------------------------------------------------------------------------


def test_iterator_yields_preview_then_full_batches_with_monotonic_progress():
    led = _def_led(spectrum=Spectrum(0.53, 0.02, 3))
    grid = _def_grid(n=128, preview_n=64)
    snapshots = [
        (acc.is_preview, acc.n_done, acc.n_total, acc.progress, acc.image().shape)
        for acc in _run(_def_system(), led, 40.0, grid, preview=True, pitch=0.05)
    ]
    assert snapshots[0][:3] == (True, 1, 1) and snapshots[0][4] == (64, 64)
    full = snapshots[1:]
    assert [s[1] for s in full] == list(range(1, 28)) and all(s[2] == 27 and not s[0] for s in full)
    assert all(s[4] == (128, 128) for s in full)
    progress = [s[3] for s in full]
    assert progress == sorted(progress) and progress[-1] == 1.0


def test_iterator_final_image_equals_led_section_and_weights_are_normalised():
    led = _def_led(spectrum=Spectrum(0.53, 0.02, 3))
    grid = _def_grid(n=128, preview_n=64)
    accs = list(_run(_def_system(), led, 40.0, grid, preview=True, pitch=0.05))
    final = accs[-1].image()
    direct = _section(_def_system(), led, 40.0, grid, pitch=0.05)
    np.testing.assert_allclose(final, direct, rtol=1e-12, atol=0)
    mono = _section(_def_system(), _def_led(), 40.0, grid, pitch=0.05)
    assert final.sum() == pytest.approx(mono.sum(), rel=0.02)  # spectrum weights sum to 1


def test_iterator_builds_one_pipeline_cache_per_wavelength_centre_first():
    _FakePipeline.built.clear()
    led = _def_led(spectrum=Spectrum(0.53, 0.02, 3))
    list(_run(_def_system(), led, 40.0, _def_grid(n=64, preview_n=32), preview=False, pitch=0.1))
    with_field = [p.source.wl_um for p in _FakePipeline.built if p.input_field is not None]
    assert len(with_field) == 3 and with_field[0] == pytest.approx(0.53)


class _Token:
    def __init__(self, cancelled=False):
        self.cancelled = cancelled

    def is_cancelled(self):
        return self.cancelled


def test_cancel_is_checked_per_batch_and_before_building():
    token = _Token()
    it = _run(_def_system(), _def_led(), 40.0, _def_grid(n=64, preview_n=32), preview=True, pitch=0.1, cancel=token)
    assert next(it).is_preview
    token.cancelled = True
    with pytest.raises(CancelledError):
        next(it)
    _FakePipeline.built.clear()
    with pytest.raises(CancelledError):
        next(_run(_def_system(), _def_led(), 40.0, _def_grid(n=64), pitch=0.1, cancel=_Token(True)))
    assert _FakePipeline.built == []


def test_grid_without_pitch_keeps_the_first_field_pitch():
    grid = GridSpec(n=64, preview_n=32, auto_promote=False)
    accs = list(_run(_def_system(), _def_led(), 40.0, grid, preview=True, pitch=0.1))
    assert (accs[0].dx_mm, accs[0].dy_mm) == pytest.approx((0.2, 0.2))  # preview tier: native preview pitch
    assert (accs[-1].dx_mm, accs[-1].dy_mm) == pytest.approx((0.1, 0.1))  # full tier: the same window


def test_pipeline_without_input_field_support_is_rejected():
    class _Old:
        def __init__(self, *args, **kw):
            pass

        def build_cache(self, cancel=None, preview=False):
            raise AssertionError

    it = mod._led_iter(
        _def_system(),
        None,
        _def_led(),
        40.0,
        _def_grid(n=64),
        (1, 1),
        None,
        preview=False,
        factory=_Old,
        resample=resample_to_grid,
    )
    with pytest.raises(TypeError, match="v1.9 C1"):
        next(it)


def test_fake_cache_satisfies_the_replayable_protocol():
    pipe = _FakePipeline(_def_system(), None, PointSource(0.53, (0.0, 0.0), _DEF_L, 0.1), GridSpec(n=16), pitch=0.1)
    pipe.input_field = point_field(pipe.input_plane(), _def_led(), 0.53, (0.0, 0.0))
    assert isinstance(pipe.build_cache(), ReplayableFieldCache)


def test_entrypoints_resolve_to_this_module():
    for key, fn in (("led_section", mod.led_section), ("led_section_iter", led_section_iter)):
        module, attr = ENTRYPOINTS[key].split(":")
        assert getattr(importlib.import_module(module), attr) is fn
