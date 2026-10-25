"""Unit tests for sources/led_section.py (isoplanatic LED convolution, contract v1.9 C1/C2/C3/C5).

``resample_to_grid`` (C3) is always the real one. The pipeline is either the real ``WavePipeline``
(C1 ``input_field``/``input_plane``, C2 ``replay``; the coherent-limit set-up) or ``_FakePipeline``, an
analytic PARAXIAL lens (optional stop at the lens, optional anamorphic ``fy``) followed by an
angular-spectrum (Fresnel-exact) leg on the input grid, for the bulk of the tests (fast and exact, so the
convolution itself is tested independently of the pipeline numerics). AC-13 is the end-to-end check.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import math
import threading
from collections import deque
from concurrent.futures import CancelledError
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import fftconvolve

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.optics_types import IDENTITY_FRAME, Frame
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
    CONE_TAPER,
    LED_MAX_NA,
    centroid,
    cone_kept_fraction,
    cone_na,
    led_section_iter,
    measure_j_eff,
    point_field,
)
from optray.wave.fft import fft_threads, fft_threads_scope
from optray.wave.metrics import second_moment_radius
from optray.wave.pipeline import WavePipeline
from optray.wave.resample import resample_to_grid
from optray.zmx.load import load_zmx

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
        return [("nyquist", f"replay {self.replays}")] if self.pipe.noisy else []

    def at(self, s_mm):
        return self.replay(self.pipe.input_field[0], s_mm)

    def warnings_at(self, s_mm):
        return [("energy_loss", "build")] if self.pipe.noisy else []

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

    def __init__(
        self, system, glass, source, grid, surface_model="ray", *, input_field=None, pitch, fy=None, noisy=False
    ):
        assert isinstance(source, PointSource) and source.xy_mm == (0.0, 0.0)
        lens = system.surfaces[1]
        assert lens.kind == "PARAXIAL"
        self.fx = dict(lens.parm)[PARAXIAL_FOCAL_PARM]
        self.fy = self.fx if fy is None else fy
        self.rim = lens.apertures[0].a if lens.apertures else None
        self.source, self.grid, self.input_field, self.pitch, self.noisy = source, grid, input_field, pitch, noisy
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


def _run(
    system, led, s_mm, grid, patches=(3, 3), *, pitch=None, fy=None, preview=False, cancel=None, real=False, noisy=False
):
    glass = default_glass_provider()  # the fakes ignore it; the preview tier's paraxial J reads it
    if real:
        factory = WavePipeline
    else:
        factory = functools.partial(_FakePipeline, pitch=pitch, fy=fy, noisy=noisy)
    return mod._led_iter(
        system, glass, led, s_mm, grid, patches, cancel, preview=preview, factory=factory, resample=resample_to_grid
    )


def _section(system, led, s_mm, grid, patches=(3, 3), **kw) -> np.ndarray:
    (acc,) = deque(_run(system, led, s_mm, grid, patches, **kw), maxlen=1)
    return acc.image()


# --- geometry: AC-13 shaped set-ups -------------------------------------------------------------------

_DEF_L, _DEF_F, _DEF_RHO, _DEF_Z = 60.0, 50.0, 2.0, 100.0  # LED -> stop/lens, f, stop radius, defocus plane
_DEF_PITCH, _DEF_N = 0.0118, 512
HANG_S = 120.0  # gated-thread tests: a deadlock fails after this, it never orders anything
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


def test_point_field_is_confined_to_the_cone_with_a_soft_edge():
    # I5 R1 M3a: the pattern inside the cone radius a = r0·tan(asin(na)), a raised-cosine roll-off over
    # CONE_TAPER·a outside it, and nothing beyond (not the whole square window).
    na = 0.15
    a = _DEF_L * math.tan(math.asin(na))
    plane = _plane(d=0.1, n=256)  # ±12.8 mm > a·(1 + CONE_TAPER)
    cone, _ = point_field(plane, _def_led(), 0.53, (0.0, 0.0), na=na)
    free, _ = point_field(plane, _def_led(), 0.53, (0.0, 0.0))
    x = _coords(256, 0.1)
    r = np.hypot(x[None, :], x[:, None])
    inside, beyond = r <= a, r >= a * (1 + CONE_TAPER)
    np.testing.assert_allclose(np.abs(cone.u[inside]), np.abs(free.u[inside]), rtol=1e-6)
    assert not np.any(cone.u[beyond]) and np.all(free.u[beyond] != 0)
    row = np.abs(cone.u[128, 128:]) / np.abs(free.u[128, 128:])
    edge = (x[128:] > a) & (x[128:] < a * (1 + CONE_TAPER))
    assert np.all((row[edge] > 0) & (row[edge] < 1)) and np.all(np.diff(row[edge]) < 0)


def _rim_system(rim, d):
    return build_system(
        [make_surface(0, thickness=d), paraxial_surface(1, 50.0, 100.0, aperture_radius_mm=rim), make_surface(2)],
        wavelengths_um=(0.53,),
    )


def test_capped_cone_keeps_the_pattern_power_fraction_and_warns():
    # I5 R1 M3b: a Lambertian 5 mm before a 12.7 mm rim is accepted to NA ≈ 0.93; the LED_MAX_NA cone keeps
    # (1 − cos^(m+1) θ_cap)/(1 − cos^(m+1) θ_rim) of that light (the sin² ratio for m = 1), warned as energy_loss.
    led = LedSource((1.0, 1.0), Spectrum(0.53, 0.0), "lambertian", 1.0, 5.0)
    system = _rim_system(12.7, 5.0)
    th_rim = math.atan((12.7 + math.sqrt(0.5)) / 5.0)
    th_cap = math.asin(LED_MAX_NA)
    expected = (1 - math.cos(th_cap) ** 2) / (1 - math.cos(th_rim) ** 2)
    assert cone_kept_fraction(system, led) == pytest.approx(expected, rel=1e-4)
    assert cone_kept_fraction(_def_system(), _def_led()) == 1.0  # the stop binds below the cap
    accs = list(_run(system, led, 50.0, _def_grid(n=64, preview_n=32), (1, 1), preview=True, pitch=0.5))
    for acc in (accs[0], accs[-1]):
        assert any(code == "energy_loss" and f"{expected:.1%}" in text for code, text in acc.warnings), acc.warnings
    quiet = list(_run(_def_system(), _def_led(), 40.0, _def_grid(n=64, preview_n=32), (1, 1), pitch=0.1))
    assert quiet[-1].warnings == []


def test_capped_gaussian_cone_kept_fraction_is_the_pattern_integral():
    from scipy.integrate import quad

    theta0 = 0.5  # 3θ0 > asin(LED_MAX_NA): the cap binds, no rim
    led = LedSource((0.0, 0.0), Spectrum(0.53, 0.0), "gaussian", theta0, 100.0)
    th_u = math.atan(math.tan(3 * theta0))

    def power(t):
        return quad(lambda th: math.exp(-2 * th * th / theta0**2) * math.sin(th), 0.0, t)[0]

    assert cone_kept_fraction(_coh_system(), led) == pytest.approx(power(math.asin(LED_MAX_NA)) / power(th_u), rel=1e-4)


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


class _MapCache:
    """Replay stand-in whose output is a Gaussian spot at ``M·c``, c the ``|u|²`` centroid of the input
    (the point position for a Gaussian-pattern point), so ``J_eff`` must come out as M (any M)."""

    is_preview = False

    def __init__(self, m, plane, w=0.05, input_field=None):
        self.m, self.plane, self.w, self.input_field = np.asarray(m, dtype=float), plane, w, input_field
        self.replays = 0
        self._lock = threading.Lock()

    def _spot(self, field_in, out_s_mm):
        cx, cy = self.m @ np.asarray(centroid(field_in))
        n, d = self.plane.shape[0], self.plane.dx_mm
        u = np.sqrt(_gauss(n, d, self.w, cx, cy)).astype(FIELD_DTYPE)
        return Field(u, d, d, field_in.wl0_um, 1.0, out_s_mm, "plane", None, None, IDENTITY_FRAME)

    def replay(self, field_in, out_s_mm):
        with self._lock:
            self.replays += 1
        return self._spot(field_in, out_s_mm)

    def replay_warnings(self):
        return []

    def warnings_at(self, s_mm):
        return []

    def at(self, s_mm):  # the build's own section: the replay of its input field
        assert self.input_field is not None
        return self._spot(self.input_field, s_mm)

    def medium_mask(self, s_mm):
        raise AssertionError

    def ideal_at(self, s_mm):
        raise AssertionError

    def s_range(self):
        return (0.0, math.inf)


class _MapPipeline:
    """Builds ``cache_cls`` caches of the map ``m`` (a matrix, or a function of λ for lateral colour)."""

    caches: list[_MapCache] = []

    def __init__(self, system, glass, source, grid, surface_model="ray", *, input_field=None, m, cache_cls=None):
        self.m = m(source.wl_um) if callable(m) else m
        self.input_field, self.cache_cls = input_field, cache_cls or _MapCache

    def input_plane(self, preview=False):
        return _plane(d=0.01, n=256)

    def build_cache(self, cancel=None, preview=False):
        cache = self.cache_cls(self.m, self.input_plane(), input_field=self.input_field[0])
        _MapPipeline.caches.append(cache)
        return cache


_SHEAR = [[1.0, 0.8], [0.0, 1.0]]  # non-symmetric: J and its transpose differ


def test_j_eff_columns_are_the_derivatives_along_x_p_and_y_p():
    # I5 R1 L6: a non-symmetric map is recovered, not its transpose
    m = [[-1.0, 0.4], [0.1, -1.5]]
    plane = _plane(d=0.01, n=256)
    j = measure_j_eff(_MapCache(m, plane), plane, _coh_led(0.04), _COH_WL, (0.01, -0.02), (0.04, 0.04), 1.0)[1]
    np.testing.assert_allclose(j, m, atol=2e-3)


def test_section_kernel_follows_a_non_symmetric_j_eff():
    # I5 R1 L6 at section level: a 0.4 x 0.1 mm emitter sheared by J = [[1, 0.8], [0, 1]] (x_out = x + 0.8 y)
    from scipy.signal import fftconvolve

    led = dataclasses.replace(_coh_led(0.0), emitter_mm=(0.4, 0.1))
    grid = GridSpec(n=256, dx_mm=0.01, dy_mm=0.01, auto_promote=False)
    factory = functools.partial(_MapPipeline, m=_SHEAR)
    it = mod._led_iter(
        _coh_system(), None, led, 1.0, grid, (1, 1), None, preview=False, factory=factory, resample=resample_to_grid
    )
    (acc,) = deque(it, maxlen=1)
    image = acc.image()
    edges = np.append(_coords(256, 0.01) - 0.005, 1.28 - 0.005)
    xs, ys = np.meshgrid(((np.arange(800) + 0.5) / 800 - 0.5) * 0.4, ((np.arange(200) + 0.5) / 200 - 0.5) * 0.1)
    spot = _gauss(256, 0.01, 0.05)

    def model(j):
        xm, ym = j[0][0] * xs + j[0][1] * ys, j[1][0] * xs + j[1][1] * ys
        hist = np.histogram2d(ym.ravel(), xm.ravel(), bins=(edges, edges))[0]
        return fftconvolve(hist, spot, mode="full")[128 : 128 + 256, 128 : 128 + 256]

    assert _rel_l2(image, model(_SHEAR)) < 0.02
    assert _rel_l2(image, model(np.transpose(_SHEAR))) > 0.10


def test_section_conserves_the_point_power_for_non_unit_det_j():
    # I5 V1: no det J division anywhere: the section power equals the patch point's own power, |det J| != 1
    cases = (
        (_def_system(), _def_led((0.5, 0.5)), _DEF_Z, 0.025, 256, None),  # J ≈ −1.667·I, det ≈ 2.78
        (_coh_system(), _coh_led(0.05), _COH_D, _COH_PITCH, _COH_N, 80.0),  # J ≈ diag(−1, −1.5), det ≈ 1.5
    )
    for system, led, s, pitch, n, fy in cases:
        grid = GridSpec(n=n, dx_mm=pitch, dy_mm=pitch, auto_promote=False)
        image = _section(system, led, s, grid, (1, 1), pitch=pitch, fy=fy)
        j = _j(system, led, s, pitch, n, fy=fy, size=led.emitter_mm)
        source = PointSource(led.spectrum.center_um, (0.0, 0.0), led.distance_mm, 0.1)
        pipe = _FakePipeline(system, None, source, GridSpec(n=n), pitch=pitch, fy=fy)
        plane = pipe.input_plane()
        pipe.input_field = point_field(plane, led, led.spectrum.center_um, (0.0, 0.0), na=cone_na(system, led))
        point = pipe.build_cache().replay(pipe.input_field[0], s)
        p_point = float((np.abs(point.u.astype(np.complex128)) ** 2).sum()) * pitch * pitch
        assert abs(np.linalg.det(j)) > 1.4
        assert image.sum() * pitch * pitch == pytest.approx(p_point, rel=1e-3)  # det J would scale it 1.5-2.8x


def test_kernel_spilling_off_the_grid_is_warned():
    # I5 R1 L1: J = −1.667·I maps a 4 mm emitter to ≈ 6.7 mm, wider than the 64 × 0.05 mm output grid
    grid = GridSpec(n=64, dx_mm=0.05, dy_mm=0.05, auto_promote=False)
    factory = functools.partial(_MapPipeline, m=[[-5 / 3, 0.0], [0.0, -5 / 3]])

    def warnings(size):
        led = dataclasses.replace(_coh_led(0.0), emitter_mm=(size, size))
        it = mod._led_iter(
            _coh_system(), None, led, 1.0, grid, (1, 1), None, preview=False, factory=factory, resample=resample_to_grid
        )
        return list(it)[-1].warnings

    spill = warnings(4.0)
    assert any(code == "energy_loss" and "커널" in text for code, text in spill), spill
    assert not any("커널" in text for _, text in warnings(0.2))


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


def test_build_and_replay_warnings_are_surfaced_once_per_tier():
    accs = list(
        _run(
            _def_system(), _def_led(), 40.0, _def_grid(n=64, preview_n=32), (1, 1), preview=True, pitch=0.1, noisy=True
        )
    )
    preview, full = accs[0], accs[-1]
    # preview: cache.at(s) + paraxial J, no replay (prof-led C2); full: the on-axis patch is at(s) (the fake's at
    # counts as its replay 1), its two J replays add theirs
    assert preview.warnings == [("energy_loss", "build")]
    assert full.warnings == [("energy_loss", "build"), ("nyquist", "replay 2"), ("nyquist", "replay 3")]
    quiet = list(_run(_def_system(), _def_led(), 40.0, _def_grid(n=64, preview_n=32), (1, 1), pitch=0.1))
    assert quiet[-1].warnings == []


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


# --- W6 perf: point field, paraxial J, pool, chromatic J, cancel, window -----------------------------


def _point_field_reference(plane, led, wl_um, xy_mm, na=None):
    """The wave-5 ``point_field`` ((ny, nx, 3) geometry, complex ``exp``), kept as the oracle of the rewrite."""
    ny, nx = plane.shape
    x = (np.arange(nx) - nx // 2) * plane.dx_mm
    y = (np.arange(ny) - ny // 2) * plane.dy_mm
    m = np.asarray(plane.frame.matrix, dtype=np.float64)
    p = m[:3, 3] + x[None, :, None] * m[:3, 0] + y[:, None, None] * m[:3, 1]
    ez, origin = m[:3, 2], m[:3, 3]
    r0 = float(np.linalg.norm(origin - np.array([0.0, 0.0, -led.distance_mm])))
    centre = origin - r0 * ez
    point = np.array([xy_mm[0], xy_mm[1], -led.distance_mm])
    d = p - point
    rho = np.linalg.norm(d, axis=-1)
    rho_c = np.linalg.norm(p - centre, axis=-1)
    ahead = d[..., 2] > 0.0
    dz = np.where(ahead, d[..., 2], 1.0)
    weight = mod.emission_weight(led, d[..., 0] / dz, d[..., 1] / dz)
    amp = np.where(ahead, np.sqrt(weight * np.clip((d @ ez) / rho, 0.0, None)) * (r0 / rho), 0.0)
    if na is not None:
        a = r0 * math.tan(math.asin(min(na, 1.0 - 1e-12)))
        t = (np.hypot(x[None, :], y[:, None]) - a) / (CONE_TAPER * a)
        amp = amp * np.where(t <= 0.0, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(t, 0.0, 1.0))))
    diff = ((2.0 * p - point - centre) @ (centre - point)) / (rho + rho_c)
    k0 = 2.0 * math.pi / (wl_um * 1e-3)
    inten = amp * amp
    w2 = 2.0 * float((inten * (x[None, :] ** 2 + y[:, None] ** 2)).sum()) / float(inten.sum())
    return (amp * np.exp(-1j * k0 * plane.n * diff)).astype(FIELD_DTYPE), w2


def test_point_field_matches_the_wave5_formula():
    # W6 perf: separable geometry and cos/sin instead of (ny, nx, 3) arrays and a complex exp; the same field
    # to complex64 rounding (rel L2 1e-7), the same pilot width to 1e-12
    c, sn = math.cos(0.1), math.sin(0.1)  # a tilted, shifted plane exercises every frame column
    frame = Frame(((c, 0.0, sn, 0.3), (0.0, 1.0, 0.0, -0.2), (-sn, 0.0, c, 5.0), (0.0, 0.0, 0.0, 1.0)))
    plane = InputPlane(5.0, frame, 1.0, 0.02, 0.03, (96, 128))
    for led, xy, na in ((_def_led(), (0.3, -0.2), 0.1), (_coh_led(0.2), (-0.05, 0.08), None)):
        field, pilot = point_field(plane, led, led.spectrum.center_um, xy, na=na)
        u_ref, w2_ref = _point_field_reference(plane, led, led.spectrum.center_um, xy, na=na)
        a, b = field.u.astype(np.complex128), u_ref.astype(np.complex128)
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < 1e-7
        w2 = -(led.spectrum.center_um * 1e-3) / (math.pi * np.linalg.inv(pilot.Q)[0, 0].imag)
        assert w2 == pytest.approx(w2_ref, rel=1e-12)


def test_paraxial_j_is_the_chief_ray_through_the_stop():
    # the defocus set-up (stop at the lens): J = A − B·A_L/B_L = A_eff, at defocused planes and at the stop
    glass = default_glass_provider()
    for z in (_DEF_Z, 40.0, 300.0):
        j = mod.paraxial_j(_def_system(), glass, _def_led(), 0.53, z)
        np.testing.assert_allclose(j, np.diag([_def_abcd(z)[1]] * 2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mod.paraxial_j(_def_system(), glass, _def_led(), 0.53, 0.0), 0.0, atol=1e-12)
    # before the lens: the chief ray from x_e through the stop centre, 1 − (L − 20)/L at s = −20
    j = mod.paraxial_j(_def_system(), glass, _def_led(), 0.53, -20.0)
    np.testing.assert_allclose(np.diag(j), [1.0 - 40.0 / 60.0] * 2, rtol=1e-12)


def test_paraxial_j_of_a_gaussian_pattern_without_stop_is_a():
    # no clipping stop: a Gaussian pattern's mean ray stays parallel to the axis, J = A = 1 − z/f behind 2f
    glass = default_glass_provider()
    for z in (_COH_D, 150.0):
        j = mod.paraxial_j(_coh_system(), glass, _coh_led(0.2), _COH_WL, z)
        np.testing.assert_allclose(j, np.diag([1.0 - z / _COH_F] * 2), rtol=1e-12, atol=1e-12)


def test_paraxial_j_matches_the_measured_j_on_the_fake_lens():
    # the preview's J (paraxial) against the full tier's (finite-difference replays): one model, two routes
    glass = default_glass_provider()
    measured = _j(_def_system(), _def_led(), _DEF_Z, _DEF_PITCH, _DEF_N, centre=(1 / 3, 0.0))
    np.testing.assert_allclose(mod.paraxial_j(_def_system(), glass, _def_led(), 0.53, _DEF_Z), measured, atol=0.02)


def test_paraxial_j_declines_mirrors_and_planes_past_the_image():
    glass = default_glass_provider()
    mirror = build_system(
        [make_surface(0, thickness=60.0), make_surface(1, thickness=-50.0, is_mirror=True), make_surface(2)],
        wavelengths_um=(0.53,),
    )
    assert mod.paraxial_j(mirror, glass, _def_led(), 0.53, 10.0) is None
    assert mod.paraxial_j(_def_system(), glass, _def_led(), 0.53, 300.0 + 1.0) is None


def test_preview_tier_is_at_plus_the_paraxial_j():
    # prof-led C2: the preview image is the build's own at(s) convolved with the paraxial-J kernel, no replay
    led = _def_led()
    grid = _def_grid(n=128, preview_n=64)
    _FakePipeline.built.clear()
    accs = _run(_def_system(), led, _DEF_Z, grid, (1, 1), preview=True, pitch=0.05)
    preview = next(accs)
    accs.close()
    pipe = _FakePipeline.built[-1]
    cache = pipe.build_cache(preview=True)
    field = cache.at(_DEF_Z)
    j = mod.paraxial_j(_def_system(), default_glass_provider(), led, 0.53, _DEF_Z)
    image = mod._patch_image(field, j, led.emitter_mm, grid, "preview", resample_to_grid)[0]
    assert preview.is_preview
    np.testing.assert_allclose(preview.image(), image, rtol=1e-12, atol=0)


def _map_run(m, led, grid, patches=(3, 3), *, cache_cls=None, cancel=None):
    factory = functools.partial(_MapPipeline, m=m, cache_cls=cache_cls)
    return mod._led_iter(
        _coh_system(), None, led, 1.0, grid, patches, cancel, preview=False, factory=factory, resample=resample_to_grid
    )


def _chromatic(wl):
    return np.diag([-(1.0 + 20.0 * (wl - 0.53))] * 2)  # J −0.6 / −1 / −1.4 at 0.51 / 0.53 / 0.55 µm


def _colour_led():
    return dataclasses.replace(_coh_led(0.4), spectrum=Spectrum(0.53, 0.02, 3))


_MAP_GRID = GridSpec(n=256, dx_mm=0.01, dy_mm=0.01, auto_promote=False)


def test_full_tier_measures_j_once_per_patch_at_the_centre_wavelength():
    # 3 λ × 3×3 patches: centre λ 2 (reference J, its field from at()) + 8×3; every other λ 2 + 8×1 replays
    _MapPipeline.caches.clear()
    deque(_map_run(_chromatic, _colour_led(), _MAP_GRID), maxlen=1)
    assert [c.replays for c in _MapPipeline.caches] == [2 + 8 * 3, 2 + 8, 2 + 8]


def test_lateral_colour_reaches_every_patch_through_the_reference_patch():
    # J_p(λ) = J_p(λ_c) + J_ref(λ) − J_ref(λ_c) equals the per-λ J of a map whose J is the same for all patches
    led = _colour_led()
    (acc,) = deque(_map_run(_chromatic, led, _MAP_GRID), maxlen=1)
    wls, wts = mod.sample_spectrum(led.spectrum)
    plane = _plane(d=0.01, n=256)
    size = mod.patch_size_mm(led, (3, 3))
    na = cone_na(_coh_system(), led)

    def reference(j_of):
        total = np.zeros((256, 256))
        for wl, w in zip(wls, wts, strict=True):
            cache = _MapCache(_chromatic(wl), plane)
            for patch in mod.make_patches(led, (3, 3)):
                field = cache.replay(point_field(plane, led, wl, patch.center_mm, na=na)[0], 1.0)
                total += (
                    w * patch.weight * mod._patch_image(field, j_of(wl), size, _MAP_GRID, "full", resample_to_grid)[0]
                )
        return total

    assert _rel_l2(acc.image(), reference(_chromatic)) < 1e-6
    assert _rel_l2(acc.image(), reference(lambda wl: _chromatic(0.53))) > 1e-2  # the colour term matters here


def test_pool_result_equals_the_serial_order(monkeypatch):
    # results are added in the serial (λ, patch) order: one thread or three give the same bits
    (pooled,) = deque(_map_run(_chromatic, _colour_led(), _MAP_GRID), maxlen=1)
    monkeypatch.setattr(mod, "LED_POOL_THREADS", 1)
    (serial,) = deque(_map_run(_chromatic, _colour_led(), _MAP_GRID), maxlen=1)
    np.testing.assert_array_equal(pooled.image(), serial.image())
    assert pooled.warnings == serial.warnings


class _GateCache(_MapCache):
    """Replays after the first ``FREE`` (the reference patch's J) block until ``release``: slow replays in flight
    when the cancel comes. Ordering comes from these events only; ``HANG_S`` turns a hang into a failure."""

    FREE = 2
    release = threading.Event()
    cond = threading.Condition()
    ended = 0

    def replay(self, field_in, out_s_mm):
        with _GateCache.cond:
            self.replays += 1
            blocked = self.replays > self.FREE
            _GateCache.cond.notify_all()
        if blocked:
            assert _GateCache.release.wait(HANG_S)
        try:
            return self._spot(field_in, out_s_mm)
        finally:
            with _GateCache.cond:
                _GateCache.ended += 1
                _GateCache.cond.notify_all()


def _wait_for(predicate):
    with _GateCache.cond:
        assert _GateCache.cond.wait_for(predicate, HANG_S)


_GATE_GRID = GridSpec(n=64, dx_mm=0.04, dy_mm=0.04, auto_promote=False)


def test_cancel_ends_the_iterator_while_replays_are_still_in_flight():
    # LED cancel latency (I5 R3a carry-over): the iterator does not wait for running replays, and nothing new
    # starts once the token is set
    _GateCache.release.clear()
    _GateCache.ended = 0
    _MapPipeline.caches.clear()
    token = _Token()
    it = _map_run(np.eye(2), _coh_led(0.4), _GATE_GRID, cache_cls=_GateCache, cancel=token)
    assert next(it).n_done == 1  # the reference patch: at() + its two free J replays
    cache = _MapPipeline.caches[-1]
    _wait_for(lambda: cache.replays == 2 + mod._pool_size())  # every pool thread blocked in a replay
    token.cancelled = True
    with pytest.raises(CancelledError):
        next(it)
    assert _GateCache.ended == 2  # returned with every patch replay still running
    _GateCache.release.set()
    _wait_for(lambda: _GateCache.ended == 2 + mod._pool_size())
    assert cache.replays == 2 + mod._pool_size()  # the queued patches never started


def test_closing_the_iterator_stops_its_pool():
    _GateCache.release.clear()
    _GateCache.ended = 0
    _MapPipeline.caches.clear()
    it = _map_run(np.eye(2), _coh_led(0.4), _GATE_GRID, cache_cls=_GateCache)
    next(it)
    cache = _MapPipeline.caches[-1]
    _wait_for(lambda: cache.replays == 2 + mod._pool_size())
    it.close()
    _GateCache.release.set()
    _wait_for(lambda: _GateCache.ended == cache.replays)
    assert cache.replays == 2 + mod._pool_size()  # the in-flight ones only


def test_window_without_pitch_holds_the_mapped_emitter_and_the_point_image():
    # prof-led side finding 1: a 1 mm emitter imaged at |J| = 1 needs a window > 1 mm; the first field's own
    # window (64 × 0.01 = 0.64 mm) would cut the edge patches and spill the kernel
    led = dataclasses.replace(_coh_led(0.0), emitter_mm=(1.0, 1.0))
    grid = GridSpec(n=64, preview_n=64, auto_promote=False)
    factory = functools.partial(_MapPipeline, m=-np.eye(2))
    it = mod._led_iter(
        _coh_system(), None, led, 1.0, grid, (3, 3), None, preview=False, factory=factory, resample=resample_to_grid
    )
    final = list(it)[-1]
    d4s = 2.0 * 0.05  # the fake's spot exp(−2r²/w²), w = 0.05: σ = w/2, D4σ = 2w
    assert final.dx_mm * 64 == pytest.approx(mod.WINDOW_MARGIN * (1.0 + d4s), rel=1e-3)
    assert not any("커널" in text for _, text in final.warnings)
    spot = math.pi * 0.05**2 / 2.0  # the power of every patch's spot (unit amplitude): the section's power
    assert final.image().sum() * final.dx_mm * final.dy_mm == pytest.approx(spot, rel=0.01)  # edge patches kept
    cut = GridSpec(n=64, dx_mm=0.01, dy_mm=0.01, auto_promote=False)  # the first field's own window
    it = mod._led_iter(
        _coh_system(), None, led, 1.0, cut, (3, 3), None, preview=False, factory=factory, resample=resample_to_grid
    )
    assert list(it)[-1].image().sum() * 0.01 * 0.01 < 0.8 * spot  # what that window would have cut


def test_kernel_spill_is_noted_once_per_tier():
    # I5 R1 LOW: every patch of every λ spills on this grid; one note for the tier
    grid = GridSpec(n=64, dx_mm=0.05, dy_mm=0.05, auto_promote=False)
    led = dataclasses.replace(_coh_led(0.0), emitter_mm=(12.0, 12.0), spectrum=Spectrum(_COH_WL, 0.02, 3))
    factory = functools.partial(_MapPipeline, m=[[-5 / 3, 0.0], [0.0, -5 / 3]])
    it = mod._led_iter(
        _coh_system(), None, led, 1.0, grid, (3, 3), None, preview=False, factory=factory, resample=resample_to_grid
    )
    warnings = list(it)[-1].warnings
    assert sum("커널" in text for _, text in warnings) == 1, warnings


def test_default_window_keeps_the_power_of_a_wider_window():
    # lead pin (W6): the no-pitch default window holds >= 99.5 % of what a twice-as-wide window at the same pitch
    # holds (the wave-5 default cut 9.8 % of the AC-19 LED image at its edge patches)
    led = dataclasses.replace(_coh_led(0.0), emitter_mm=(1.0, 1.0))
    factory = functools.partial(_MapPipeline, m=-np.eye(2))

    def final(grid):
        it = mod._led_iter(
            _coh_system(), None, led, 1.0, grid, (3, 3), None, preview=False, factory=factory, resample=resample_to_grid
        )
        acc = list(it)[-1]
        return acc.image().sum() * acc.dx_mm * acc.dy_mm, acc.dx_mm

    default, dx = final(GridSpec(n=64, preview_n=64, auto_promote=False))
    wide, _ = final(GridSpec(n=128, preview_n=128, dx_mm=dx, dy_mm=dx, auto_promote=False))
    assert default >= 0.995 * wide


class _BudgetCache(_MapCache):
    """Records the FFT thread budget each replay runs under and how many replays run at once."""

    seen: list = []
    running = 0
    guard = threading.Lock()

    def replay(self, field_in, out_s_mm):
        with _BudgetCache.guard:
            _BudgetCache.running += 1
            _BudgetCache.seen.append((fft_threads(), _BudgetCache.running))
        try:
            return super().replay(field_in, out_s_mm)
        finally:
            with _BudgetCache.guard:
                _BudgetCache.running -= 1


def test_pool_follows_the_callers_fft_budget_and_never_nests():
    # wave.fft budget (lead, W6): at most fft_threads() tasks at once, each with a budget of 1
    led = _colour_led()
    for budget in (2, 4):
        _BudgetCache.seen = []
        with fft_threads_scope(budget):
            deque(_map_run(_chromatic, led, _MAP_GRID, cache_cls=_BudgetCache), maxlen=1)
        assert {b for b, _ in _BudgetCache.seen} == {1}
        assert max(r for _, r in _BudgetCache.seen) <= min(budget, mod.LED_POOL_THREADS)


def test_patches_in_flight_follow_a_budget_that_drops_mid_job(monkeypatch):
    # R8 (perf-session's dynamic lanes): read live at every submit; after a drop from 4 to 2, tasks in flight (submit
    # to end) never exceed 2 once the earlier ones drained, and the image keeps the serial-order bits
    cond = threading.Condition()
    state = {"inflight": 0, "dropped": False, "drained": False, "before": 0, "after": 0, "submitted_after": 0}
    submit = mod._submit

    def counted(pool, fn, *args):
        with cond:
            state["inflight"] += 1
            if state["drained"]:
                state["after"] = max(state["after"], state["inflight"])
                state["submitted_after"] += 1
            elif not state["dropped"]:
                state["before"] = max(state["before"], state["inflight"])

        def task(*a):
            try:
                threading.Event().wait(0.002)  # overlap only; nothing is ordered by it
                return fn(*a)
            finally:
                with cond:
                    state["inflight"] -= 1
                    state["drained"] = state["drained"] or (state["dropped"] and state["inflight"] <= 2)

        return submit(pool, task, *args)

    with fft_threads_scope(1):
        (serial,) = deque(_map_run(_chromatic, _colour_led(), _MAP_GRID), maxlen=1)
    monkeypatch.setattr(mod, "_submit", counted)
    it = _map_run(_chromatic, _colour_led(), _MAP_GRID)
    with fft_threads_scope(4):
        for _ in range(4):  # four patches of the centre λ under 4
            next(it)
    with cond:
        state["dropped"] = True
        state["drained"] = state["inflight"] <= 2
    with fft_threads_scope(2):
        rest = list(it)
    assert state["before"] <= 4 and state["submitted_after"] > 0
    assert state["after"] <= 2
    np.testing.assert_array_equal(rest[-1].image(), serial.image())


def test_section_reports_the_plane_frame_of_a_tilted_system():
    # I6 R2 L4: behind a 1° COORDBRK tilt the plane at s is not the identity frame; both tiers report the frame
    # the laser section reports there (field.frame of the same system at the same s, the axial chief frame, A5)
    from optray.contracts.source_imaging_types import LaserSource

    tilt = make_surface(1, "COORDBRK", parm=((1, 0.0), (2, 0.0), (3, 1.0), (4, 0.0), (5, 0.0), (6, 0.0)))
    lens = paraxial_surface(2, 50.0, 100.0, aperture_radius_mm=3.0, is_stop=True)
    system = build_system([make_surface(0, thickness=60.0), tilt, lens, make_surface(3)], wavelengths_um=(0.53,))
    glass = default_glass_provider()
    s = 80.0
    grid = GridSpec(n=64, preview_n=32, auto_promote=False)
    laser = WavePipeline(system, glass, LaserSource(0.53, (0.5, 0.5), -60.0, (1.0, 1.0)), grid).build_cache()
    expected = np.asarray(laser.at(s).frame.matrix)
    assert not np.allclose(expected, np.asarray(IDENTITY_FRAME.matrix))
    accs = list(
        mod._led_iter(
            system,
            glass,
            _def_led((0.2, 0.2)),
            s,
            grid,
            (1, 1),
            None,
            preview=True,
            factory=WavePipeline,
            resample=resample_to_grid,
        )
    )
    for acc in (accs[0], accs[-1]):  # preview and full tier
        np.testing.assert_allclose(np.asarray(acc.frame.matrix), expected, atol=1e-9)


def test_paraxial_j_on_an_infinite_image_gap_is_finite_or_declined():
    """W7 core M1: with ``DISZ INFINITY`` before the image (Edmund ball lenses) the image gap is an infinite
    translation; a plane in it has no paraxial J here (None: J is measured by replay), never NaN. Planes in the lens
    keep their J."""
    glass = default_glass_provider()
    ball = build_system(
        [
            make_surface(0, thickness=200.0),
            make_surface(1, curv=2.0, thickness=1.0, glass_name="N-BK7", is_stop=True),
            make_surface(2, curv=-2.0, thickness=math.inf),
            make_surface(3),
        ],
        wavelengths_um=(0.53,),
    )
    inside = mod.paraxial_j(ball, glass, _def_led(), 0.53, 0.5)
    assert inside is not None and np.all(np.isfinite(inside))
    assert mod.paraxial_j(ball, glass, _def_led(), 0.53, 5.0) is None
    at_vertex = mod.paraxial_j(ball, glass, _def_led(), 0.53, 1.0)  # the back vertex itself still has its J
    assert at_vertex is not None and np.all(np.isfinite(at_vertex))


def test_s_end_reaches_the_point_pipelines_and_extends_the_led_range():
    # W7 round 2 r2-m1 (contract v1.14 set_s_end): s_end_mm goes to the point-source pipeline's probe and build, so an
    # LED section past the image label equals, bit for bit, LA1131 with its image surface moved to s_end (the point
    # images at ~66 mm, past the 49.54 mm label: without s_end the plane there is the image plane's frozen window,
    # 44 % off); the planes of the old range keep their bits against s_end None. s_end = 80 mm is a value whose
    # label sum rounds as the moved thickness's does (other ends differ from the moved lens by ~1e-14 relative)
    system = load_zmx(Path(__file__).resolve().parents[2] / "data" / "zmx" / "LA1131.zmx").system
    glass = default_glass_provider()
    led = LedSource((0.05, 0.05), Spectrum(0.5876, 0.0), "gaussian", 0.01, 200.0)
    grid = GridSpec(n=128, preview_n=64, n_max=512)
    image, s_end = 49.54486329487, 80.0
    last = len(system.surfaces) - 2
    moved = dataclasses.replace(
        system,
        surfaces=tuple(
            dataclasses.replace(x, thickness=x.thickness + (s_end - image)) if x.index == last else x
            for x in system.surfaces
        ),
    )
    focus = image + 20.0
    plain = mod.led_section(system, glass, led, focus, grid)
    want = mod.led_section(moved, glass, led, focus, grid)
    assert np.linalg.norm(plain - want) > 0.1 * np.linalg.norm(want)  # the extension matters at this plane
    for s in (image + 10.0, focus, s_end):
        ext = mod.led_section(system, glass, led, s, grid, s_end_mm=s_end)
        np.testing.assert_array_equal(ext, mod.led_section(moved, glass, led, s, grid), err_msg=f"s = {s}")
    pitched = GridSpec(n=128, dx_mm=0.003, dy_mm=0.003, auto_promote=False)  # the preview holds no window
    (acc,) = deque(led_section_iter(system, glass, led, focus, pitched, s_end_mm=s_end), maxlen=1)
    np.testing.assert_array_equal(acc.image(), mod.led_section(moved, glass, led, focus, pitched))
    for s in (2.0, 0.5 * image, image):
        np.testing.assert_array_equal(
            mod.led_section(system, glass, led, s, grid, s_end_mm=s_end), mod.led_section(system, glass, led, s, grid)
        )


def _moved_image_surface(system, image, end):
    surfs = list(system.surfaces)
    surfs[-2] = dataclasses.replace(surfs[-2], thickness=surfs[-2].thickness + (end - image))
    return dataclasses.replace(system, surfaces=tuple(surfs))


def test_the_preview_j_past_the_image_label_follows_s_up_to_s_end():
    # W7 round 2 (perf-session test (b)): with s_end_mm the preview tier's paraxial J carries the image gap on past the
    # image label, as the point pipeline's appended segment does, so on a grid without pitch (the preview picks the
    # window the full tier keeps) the iterator equals LA1131 with its image surface moved to s_end, preview and final.
    # It used to measure J by replay there (0.4 % off in pitch, 13 % in L2 for the session's Lambertian LED). Bit for
    # bit at an end whose label sum aligns (80 mm); at image + 20 mm this point source's pipeline itself differs from
    # the moved lens by ~1e-14 (summation order), bounded here by 1e-11. Without s_end_mm and past s_end, J is None
    system = load_zmx(Path(__file__).resolve().parents[2] / "data" / "zmx" / "LA1131.zmx").system
    glass = default_glass_provider()
    led = LedSource((0.05, 0.05), Spectrum(0.53, 0.0), "gaussian", 0.01, 200.0)
    grid = GridSpec(n=64, preview_n=32, auto_promote=False)
    image = 49.54486329487
    z = image + 12.0
    for end, rtol in ((80.0, 0.0), (image + 20.0, 1e-11)):
        moved = _moved_image_surface(system, image, end)
        got = list(led_section_iter(system, glass, led, z, grid, s_end_mm=end))
        ref = list(led_section_iter(moved, glass, led, z, grid))
        for a, b in ((got[0], ref[0]), (got[-1], ref[-1])):
            assert a.dx_mm == pytest.approx(b.dx_mm, rel=rtol, abs=0.0), end
            if rtol == 0.0:
                np.testing.assert_array_equal(a.image(), b.image())
            else:
                assert np.linalg.norm(a.image() - b.image()) <= rtol * np.linalg.norm(b.image()), end
        for q in (image + 3.0, z, end):
            want = mod.paraxial_j(moved, glass, led, 0.53, q)
            np.testing.assert_allclose(mod.paraxial_j(system, glass, led, 0.53, q, s_end_mm=end), want, rtol=1e-15)
            assert mod.paraxial_j(system, glass, led, 0.53, q) is None
        assert mod.paraxial_j(system, glass, led, 0.53, end + 1.0, s_end_mm=end) is None
