"""Unit tests for imaging/imager.image_mask (plan M6, A5, C1/C2/C4).

The wave pipeline (C1 input_field, C2 replay), ``resample_to_grid`` (C3) and ``fourier4f_image`` are
in-test fakes that implement the v1.9 Protocols:

- ``FakePipeline`` is an ideal 4f imager with m = −1 on its input grid: circular FFT, a pupil
  ``|ν| ≤ na/λ``, and both axes reversed about the centre pixel. On a window-periodic mask this is the
  model of ``fourier4f_image``, so the replay path and the 4f dispatch must agree.
- ``fake_fourier4f`` follows the documented contract of lane fourier4f: a tilt ``exp(+2πi s·r)``, mask
  orientation, and the intensity divided by ``m²``.
"""

from __future__ import annotations

import dataclasses
import gc
import math
import threading
from concurrent.futures import CancelledError

import numpy as np
import pytest

from optray.contracts.optics_types import IDENTITY_FRAME
from optray.contracts.source_imaging_types import (
    LaserSource,
    LedSource,
    Mask,
    PlaneWaveSource,
    PointSource,
    ProgressiveAccumulator,
    Spectrum,
)
from optray.contracts.wave_types import (
    Field,
    GridSpec,
    InputFieldPipeline,
    InputPlane,
    ReplayableFieldCache,
)
from optray.contracts.zmx_types import Aperture, build_system, make_surface, paraxial_surface
from optray.imaging import imager

_REAL_RESOLVERS = (imager._pipeline_factory, imager._resample, imager._fourier4f)  # before the fakes patch them

WL = 0.5
HANG_S = 120.0  # gated-thread tests: a deadlock fails after this, it never orders anything
F = 100.0
RHO = 1.0
L = 2.5
N = 64


# --- fakes ------------------------------------------------------------------------------------------------


def _reverse(a: np.ndarray) -> np.ndarray:
    ny, nx = a.shape
    return a[np.ix_((2 * (ny // 2) - np.arange(ny)) % ny, (2 * (nx // 2) - np.arange(nx)) % nx)]


class FakeCache:
    def __init__(self, field: Field, plane: InputPlane, na: float, preview: bool) -> None:
        self.field, self.plane, self.na, self.is_preview = field, plane, na, preview
        self.replays = 0
        self._lock = threading.Lock()
        self._local = threading.local()  # replay_warnings per calling thread (contract v1.11), as the real cache

    def replay(self, field_in: Field, out_s_mm: float) -> Field:
        with self._lock:
            self.replays += 1
        self._local.warnings = FakePipeline.replay_warn(field_in)
        return self._image(field_in, out_s_mm)

    def _image(self, field_in: Field, out_s_mm: float) -> Field:
        assert field_in.u.shape == self.plane.shape and field_in.s_mm == self.plane.s_mm
        assert field_in.dx == self.plane.dx_mm and field_in.frame == self.plane.frame
        u = np.asarray(field_in.u, np.complex128)
        if field_in.representation == "sphere_quad":
            ny, nx = u.shape
            x = (np.arange(nx) - nx // 2)[None, :] * field_in.dx
            y = (np.arange(ny) - ny // 2)[:, None] * field_in.dy
            c = np.linalg.inv(np.asarray(field_in.ref_Q)).real
            u = u * np.exp(-0.5j * field_in.k0_per_mm * (c[0, 0] * x * x + c[1, 1] * y * y))
        fx = np.fft.fftfreq(u.shape[1], field_in.dx)
        fy = np.fft.fftfreq(u.shape[0], field_in.dy)
        pupil = fx[None, :] ** 2 + fy[:, None] ** 2 <= (self.na / (field_in.wl0_um * 1e-3)) ** 2
        out = _reverse(np.fft.ifft2(np.fft.fft2(u) * pupil))
        frame = field_in.frame.translated_along_z(out_s_mm - field_in.s_mm)
        return Field(
            out.astype(np.complex64),
            field_in.dx,
            field_in.dy,
            field_in.wl0_um,
            1.0,
            out_s_mm,
            "plane",
            None,
            None,
            frame,
        )

    def replay_warnings(self) -> list:
        return list(self._local.warnings)

    def at(self, s_mm: float) -> Field:
        return self._image(self.field, s_mm)

    def warnings_at(self, s_mm: float) -> list:
        return list(FakePipeline.build_warn)

    def medium_mask(self, s_mm: float) -> np.ndarray:
        return np.zeros(self.plane.shape, bool)

    def ideal_at(self, s_mm: float) -> np.ndarray:
        return np.zeros(self.plane.shape)

    def s_range(self) -> tuple[float, float]:
        return (self.plane.s_mm, 1e3)


class FakePipeline:
    na = math.inf
    build_warn: tuple = ()
    replay_warn = staticmethod(lambda field_in: [])
    built: list[tuple[Field, object]] = []
    caches: list[FakeCache] = []

    def __init__(self, system, glass, source, grid, surface_model="ray", *, input_field=None) -> None:
        assert isinstance(source, LaserSource)
        self.source, self.grid, self.input_field = source, grid, input_field

    def input_plane(self, preview: bool = False) -> InputPlane:
        s = min(self.source.waist_s_mm, -10.0)  # the real pipeline's laser source plane
        n = self.grid.preview_n if preview else self.grid.n
        return InputPlane(s, IDENTITY_FRAME.translated_along_z(s), 1.0, self.grid.dx_mm, self.grid.dy_mm, (n, n))

    def build_cache(self, cancel=None, preview: bool = False) -> FakeCache:
        field, pilot = self.input_field
        plane = self.input_plane(preview)
        assert field.u.shape == plane.shape and field.s_mm == plane.s_mm and pilot.s_mm == plane.s_mm
        FakePipeline.built.append((field, pilot))
        cache = FakeCache(field, plane, self.na, preview)
        FakePipeline.caches.append(cache)
        return cache


def fake_resample(data, grid, *, tier="full", src_dx_mm=None, src_dy_mm=None):
    """Nearest-neighbour, chief at the centre pixel, intensity density kept."""
    n = grid.preview_n if tier == "preview" else grid.n
    if grid.dx_mm is None:
        dx, dy = src_dx_mm, src_dy_mm
    else:
        scale = grid.n / grid.preview_n if tier == "preview" else 1.0
        dx, dy = grid.dx_mm * scale, grid.dy_mm * scale
    ny, nx = data.shape
    ix = np.rint((np.arange(n) - n // 2) * dx / src_dx_mm).astype(int) + nx // 2
    iy = np.rint((np.arange(n) - n // 2) * dy / src_dy_mm).astype(int) + ny // 2
    out = np.zeros((n, n))
    okx, oky = (ix >= 0) & (ix < nx), (iy >= 0) & (iy < ny)
    out[np.ix_(oky, okx)] = data[np.ix_(iy[oky], ix[okx])]
    return out


F4_CALLS: list[int] = []


def fake_fourier4f(t, dx_mm, dy_mm, *, f1_mm, f2_mm, stop_radius_mm, wl_um, source_points, weights=None, mode="auto"):
    pts = np.atleast_2d(source_points)
    w = np.ones(len(pts)) if weights is None else np.asarray(weights)
    F4_CALLS.append(len(pts))
    spec = np.fft.fft2(np.asarray(t, np.complex128))
    fx = np.fft.fftfreq(t.shape[1], dx_mm)[None, :]
    fy = np.fft.fftfreq(t.shape[0], dy_mm)[:, None]
    nu_c2 = (stop_radius_mm / (wl_um * 1e-3 * f1_mm)) ** 2
    acc = np.zeros(t.shape)
    for (sx, sy), wi in zip(pts, w, strict=True):
        u = np.fft.ifft2(spec * (((fx + sx) ** 2 + (fy + sy) ** 2) <= nu_c2))
        acc += wi * np.abs(u) ** 2
    return acc / (w.sum() * (f2_mm / f1_mm) ** 2)


class FakeGlass:
    def indices(self, system, wl_um):
        return (1.0,) * len(system.surfaces)


class Token:
    def __init__(self) -> None:
        self.flag = False

    def is_cancelled(self) -> bool:
        return self.flag


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    FakePipeline.na = math.inf
    FakePipeline.build_warn = ()
    FakePipeline.replay_warn = staticmethod(lambda field_in: [])
    FakePipeline.built = []
    FakePipeline.caches = []
    F4_CALLS.clear()
    monkeypatch.setattr(imager, "_pipeline_factory", lambda: FakePipeline)
    monkeypatch.setattr(imager, "_resample", lambda: fake_resample)
    monkeypatch.setattr(imager, "_fourier4f", lambda: fake_fourier4f)
    yield
    # no replay pool outlives its test: a dropped iterator is closed when collected, and its pool then stops
    gc.collect()
    for t in [t for t in threading.enumerate() if t.name.startswith("abbe")]:
        t.join(10.0)
        assert not t.is_alive(), f"replay pool thread {t.name} still running after the test"


# --- systems, sources, masks -----------------------------------------------------------------------------


def _system_4f(stop: Aperture | None = None, f1=F, f2=F, gap=None, stop_at=None, glass_on_stop=False):
    """Mask -f1-> PARAXIAL f1 -f1-> STOP -f2-> PARAXIAL f2 -f2-> image (AC-15 layout)."""
    stop = stop or Aperture("circ", 0.0, RHO, RHO, 0.0, 0.0, False)
    first = f1 if stop_at is None else stop_at
    second = (f1 + f2 if gap is None else gap) - first
    surfaces = [
        make_surface(0, thickness=f1),
        paraxial_surface(1, f1, first),
        make_surface(
            2, thickness=second, apertures=(stop,), is_stop=True, glass_name="N-BK7" if glass_on_stop else None
        ),
        make_surface(3, thickness=f2) if glass_on_stop else paraxial_surface(3, f2, f2),
        make_surface(4),
    ]
    return build_system(surfaces, wavelengths_um=(WL,))


def _system_2f2f():
    return build_system(
        [make_surface(0, thickness=200.0), paraxial_surface(1, 100.0, 200.0), make_surface(2)],
        wavelengths_um=(0.55,),
    )


def _kohler(emitter=2.4, distance=F, fwhm=0.0, n_samples=9):
    return LedSource((emitter, emitter), Spectrum(WL, fwhm, n_samples), "lambertian", 1.0, distance, "kohler", F)


def _grid(n=N, dx=L / N):
    return GridSpec(n=n, preview_n=n // 2, n_max=n, auto_promote=False, dx_mm=dx, dy_mm=dx, pad=1)


def _grating(k=10, n=N, periodic=True, amp=0.05, complex_order=False):
    dx = L / n
    x = (np.arange(n) - n // 2) * dx
    if complex_order:
        row = 1.0 + amp * np.exp(2j * np.pi * k / L * x)
    else:
        row = 1.0 + amp * np.cos(2 * np.pi * k / L * x)
    return Mask(t=np.broadcast_to(row, (n, n)).copy(), dx_mm=dx, dy_mm=dx, periodic=periodic)


def _drain(it) -> list:
    return list(it)


def _final(accs) -> np.ndarray:
    return accs[-1].image()


# --- mask plane and 4f layout ----------------------------------------------------------------------------


def test_mask_plane_follows_the_source_object_plane():
    sys4f = _system_4f()
    assert imager.mask_plane_s(sys4f, _kohler(distance=80.0)) == -80.0
    assert imager.mask_plane_s(sys4f, PointSource(WL, (0.1, 0.0), 70.0, 0.1)) == -70.0
    assert imager.mask_plane_s(sys4f, PlaneWaveSource(WL, 3.0)) == -F
    assert imager.mask_plane_s(sys4f, LaserSource(WL, (1.0, 1.0), -5.0, (1.0, 1.0))) == -F


def test_mask_plane_rejects_infinity_and_planes_after_surf1():
    inf_sys = build_system([make_surface(0, thickness=math.inf), paraxial_surface(1, F, F), make_surface(2)])
    with pytest.raises(ValueError, match="infinity"):
        imager.mask_plane_s(inf_sys, PlaneWaveSource(WL, 3.0))
    with pytest.raises(ValueError, match="before the SURF 1"):
        imager.mask_plane_s(_system_4f(), _kohler(distance=-5.0))


def test_fourier4f_layout_detects_the_ac15_telecentric_system():
    assert imager.fourier4f_layout(_system_4f(), -F, 3 * F) == (F, F, RHO)
    assert imager.fourier4f_layout(_system_4f(f2=50.0), -F, F + 50.0 + 50.0) == (F, 50.0, RHO)


@pytest.mark.parametrize(
    ("kwargs", "s_mask", "out_s"),
    [
        ({}, -F, 3 * F + 1e-3),  # defocused image plane
        ({}, -F + 1e-3, 3 * F),  # mask off the front focal plane
        ({"stop": Aperture("circ", 0.0, RHO, RHO, 0.01, 0.0, False)}, -F, 3 * F),  # decentred stop
        ({"stop": Aperture("circ", 0.0, RHO, RHO, 0.0, 0.0, True)}, -F, 3 * F),  # obscuration
        ({"stop": Aperture("circ", 0.2, RHO, RHO, 0.0, 0.0, False)}, -F, 3 * F),  # annulus
        ({"stop": Aperture("rect", 0.0, RHO, RHO, 0.0, 0.0, False)}, -F, 3 * F),  # square stop
        ({"stop_at": F - 1.0}, -F, 3 * F),  # stop off the Fourier plane
        ({"gap": 2 * F + 1.0}, -F, 3 * F + 1.0),  # lenses not f1 + f2 apart
        ({"glass_on_stop": True}, -F, 3 * F),  # glass in the system, one lens
    ],
)
def test_fourier4f_layout_rejects_anything_else(kwargs, s_mask, out_s):
    assert imager.fourier4f_layout(_system_4f(**kwargs), s_mask, out_s) is None


def test_fourier4f_layout_needs_a_stop_and_bare_lenses():
    no_stop = build_system(
        [make_surface(0, thickness=F), paraxial_surface(1, F, 2 * F), paraxial_surface(2, F, F), make_surface(3)]
    )
    assert imager.fourier4f_layout(no_stop, -F, 3 * F) is None
    lens_aperture = build_system(
        [
            make_surface(0, thickness=F),
            paraxial_surface(1, F, F, aperture_radius_mm=5.0),
            make_surface(2, thickness=F, apertures=(Aperture("circ", 0.0, RHO, RHO, 0.0, 0.0, False),)),
            paraxial_surface(3, F, F),
            make_surface(4),
        ]
    )
    assert imager.fourier4f_layout(lens_aperture, -F, 3 * F) is None


# --- source points (C4) ----------------------------------------------------------------------------------


def test_kohler_lattice_is_the_full_ac15_source_square():
    (pts,) = imager.abbe_points(_kohler(), (L, L))
    assert len(pts.weight) == 121**2  # USER DECISION: rectangular emitter, rim included (AC-15: 14,641)
    np.testing.assert_array_equal(pts.nu[0], [0.0, 0.0])
    steps = pts.nu * L
    np.testing.assert_allclose(steps, np.rint(steps), atol=1e-9)  # 1/L spacing
    assert np.max(np.abs(pts.nu)) == pytest.approx(24.0)  # σ NA / λ per axis, corners included
    assert {(24.0, 24.0), (-24.0, 24.0)} <= {tuple(np.round(v, 9)) for v in pts.nu}
    assert len(np.unique(np.rint(steps), axis=0)) == len(steps)
    np.testing.assert_allclose(pts.weight, 1.0 / len(pts.weight))


def test_lattice_spacing_follows_the_window_per_axis():
    (pts,) = imager.abbe_points(_kohler(emitter=0.5), (L, 2 * L))
    steps = pts.nu * np.array([L, 2 * L])
    np.testing.assert_allclose(steps, np.rint(steps), atol=1e-9)
    assert np.min(np.diff(np.unique(pts.nu[:, 0]))) == pytest.approx(1 / L)
    assert np.min(np.diff(np.unique(pts.nu[:, 1]))) == pytest.approx(1 / (2 * L))
    assert np.ptp(pts.nu[:, 1]) == pytest.approx(np.ptp(pts.nu[:, 0]), abs=1.01 / L)  # one square in ν


def test_stratified_subset_has_the_requested_size_spread_and_weights():
    (full,) = imager.abbe_points(_kohler(), (L, L))
    (sub,) = imager.abbe_points(_kohler(), (L, L), n_points=500)
    assert len(sub.weight) == 500
    np.testing.assert_array_equal(sub.nu[0], [0.0, 0.0])
    assert sub.weight.sum() == pytest.approx(1.0)
    from scipy.spatial import cKDTree

    cover = cKDTree(sub.nu * L).query(full.nu * L)[0].max()
    assert cover <= 2.0 * math.sqrt(len(full.weight) / 500)  # every lattice point has a chosen point nearby
    # the first points of the order already span the source square
    assert np.max(np.hypot(*sub.nu[:5].T)) > 20.0


def test_full_lattice_order_puts_the_axis_first_and_spreads_every_prefix():
    (pts,) = imager.abbe_points(_kohler(), (L, L))
    prefix = pts.nu[1:65]
    assert np.all(np.hypot(*prefix.T) > 0.0)
    assert prefix[:, 1].min() < -10.0 < 10.0 < prefix[:, 1].max()


def test_spectrum_samples_split_n_points_and_keep_their_weights():
    led = _kohler(emitter=0.6, fwhm=0.03)
    pts = imager.abbe_points(led, (L, L), n_points=50)
    assert len(pts) == 9
    assert sum(len(p.weight) for p in pts) == 50
    np.testing.assert_allclose([p.weight.sum() for p in pts], 1.0 / 9)
    assert pts[4].wl_um == pytest.approx(WL) and pts[0].wl_um < WL < pts[-1].wl_um
    full = imager.abbe_points(led, (L, L))
    assert [len(p.weight) for p in full] == sorted([len(p.weight) for p in full], reverse=True)  # radius ∝ 1/λ


def test_n_points_larger_than_the_lattice_takes_the_lattice():
    (pts,) = imager.abbe_points(_kohler(emitter=0.2), (L, L), n_points=10_000)
    assert len(pts.weight) == len(imager.abbe_points(_kohler(emitter=0.2), (L, L))[0].weight)
    with pytest.raises(ValueError):
        imager.abbe_points(_kohler(), (L, L), n_points=0)


def test_direct_led_backlight_points_are_emitter_chief_directions_to_the_vertex():
    led = LedSource((0.1, 0.1), Spectrum(0.55, 0.0), "lambertian", 1.0, 200.0)
    (pts,) = imager.abbe_points(led, (2.56, 2.56))
    # half side (0.05/√(0.05² + 200²))/λ = 0.4545 lp/mm against the 1/L = 0.3906 lp/mm lattice: 3 × 3
    assert len(pts.weight) == 9
    a = 0.55e-3 * pts.nu  # direction cosines, n = 1
    g = np.sqrt(1 - (a * a).sum(1))
    xe = -200.0 * a / g[:, None]  # α = −x_e/√(x_e² + y_e² + D²)
    np.testing.assert_allclose(-xe[:, 0] / np.sqrt((xe**2).sum(1) + 200.0**2), a[:, 0], atol=1e-15)
    assert np.max(np.abs(xe)) <= 0.05 * (1 + 1e-12)
    np.testing.assert_allclose(pts.weight / pts.weight[0], 1.0)  # cos^(m−1), m = 1: uniform per cell


def test_direct_backlight_is_koehler_with_f_cond_equal_to_the_distance_to_first_order():
    direct = LedSource((1.25, 0.85), Spectrum(WL, 0.0), "lambertian", 0.0, F)  # rims off the lattice
    kohler = dataclasses.replace(direct, illumination="kohler", f_condenser_mm=F)
    (a,) = imager.abbe_points(direct, (L, L))
    (b,) = imager.abbe_points(kohler, (L, L))
    sa, sb = {tuple(np.rint(v * L).astype(int)) for v in a.nu}, {tuple(np.rint(v * L).astype(int)) for v in b.nu}
    assert sa == sb  # √(x² + D²) vs D only moves the rim by O((x/D)²), less than one lattice step here
    np.testing.assert_allclose(a.weight / a.weight.max(), 1.0, atol=3e-4)  # m = 0: cos³ ≥ 1 − 3·(0.6/100)²
    with pytest.raises(ValueError, match="f_condenser_mm"):
        imager.abbe_points(dataclasses.replace(direct, illumination="kohler"), (L, L))


def test_point_source_is_one_backlight_point():
    src = PointSource(WL, (0.3, -0.4), 100.0, 0.1)
    (pts,) = imager.abbe_points(src, (L, L), n_obj=1.5)
    rho = math.sqrt(0.09 + 0.16 + 1e4)
    np.testing.assert_allclose(pts.nu, [[-1.5 * 0.3 / rho / 5e-4, 1.5 * 0.4 / rho / 5e-4]])
    assert pts.weight.tolist() == [1.0]


def _hopkins_weak_object_T(nu: np.ndarray, pupil: float, source: float) -> np.ndarray:
    """Hopkins weak-object transfer TCC(ν, 0)/TCC(0, 0): uniform SQUARE source of half side ``source``,
    circular pupil (lp/mm)."""
    rows = 20000
    sy = (np.arange(rows) + 0.5) / rows * 2 * pupil - pupil
    a = np.sqrt(np.maximum(pupil**2 - sy**2, 0.0))
    b = np.where(np.abs(sy) <= source, source, 0.0)
    den = np.sum(np.clip(np.minimum(a, b) - np.maximum(-a, -b), 0.0, None))
    out = []
    for v in nu:
        lo = np.maximum.reduce([-a, -v - a, -b])
        hi = np.minimum.reduce([a, -v + a, b])
        out.append(np.sum(np.clip(hi - lo, 0.0, None)) / den)
    return np.asarray(out)


def test_direct_backlight_sigma_to_zero_is_coherent_and_a_larger_emitter_follows_hopkins(monkeypatch):
    """Direct LED behind a periodic weak grating on the 4f system (real fourier4f): σ = e/2/(D·NA)."""
    from optray.imaging.fourier4f import fourier4f_image

    monkeypatch.setattr(imager, "_fourier4f", lambda: fourier4f_image)
    na, n = RHO / F, 256
    ks = np.array([10, 30, 45, 55, 70])  # ν = 4, 12, 18, 22, 28 lp/mm; NA/λ = 20
    nu = ks / L

    def transfer(emitter: float) -> np.ndarray:
        led = LedSource((emitter, emitter), Spectrum(WL, 0.0), "lambertian", 1.0, F)
        out = []
        for k in ks:
            mask = _grating(k=int(k), n=n)
            img = _final(_drain(imager.image_mask(_system_4f(), FakeGlass(), led, mask, 3 * F, _grid(n, L / n), None)))
            spec = np.fft.fft2(img)
            out.append(2 * abs(spec[0, k]) / abs(spec[0, 0]) / 0.1)
        return np.asarray(out)

    coherent = transfer(1e-4)  # σ = 5e-5: the on-axis point only
    np.testing.assert_allclose(coherent, [1, 1, 1, 0, 0], atol=2e-3)  # 1/(1 + 0.05²/2) from the DC term
    sigma = 0.6
    partial = transfer(2 * sigma * na * F)
    expected = _hopkins_weak_object_T(nu, na / (WL * 1e-3), sigma * na / (WL * 1e-3))
    np.testing.assert_allclose(partial, expected, atol=0.02)
    assert partial[2] < 0.9 and partial[3] > 0.1  # finer gratings lose contrast, past NA/λ some passes


def test_kohler_without_condenser_focal_length_is_rejected():
    led = dataclasses.replace(_kohler(), f_condenser_mm=None)
    with pytest.raises(ValueError, match="f_condenser_mm"):
        imager.abbe_points(led, (L, L))


# --- dispatch, progress, cancel --------------------------------------------------------------------------


def test_periodic_mask_on_the_4f_system_uses_fourier4f():
    accs = _drain(imager.image_mask(_system_4f(), FakeGlass(), _kohler(emitter=0.6), _grating(), 3 * F, _grid(), None))
    assert F4_CALLS and not FakePipeline.built
    assert all(isinstance(a, ProgressiveAccumulator) for a in accs)


def test_non_periodic_mask_or_curved_illumination_takes_the_replay_path():
    _drain(
        imager.image_mask(
            _system_4f(), FakeGlass(), _kohler(emitter=0.6), _grating(periodic=False), 3 * F, _grid(), None
        )
    )
    assert not F4_CALLS and FakePipeline.built
    F4_CALLS.clear()
    laser = LaserSource(WL, (0.3, 0.3), -50.0, (1.0, 1.0))  # Gaussian over the window: not flat
    _drain(imager.image_mask(_system_4f(), FakeGlass(), laser, _grating(), 3 * F, _grid(), None))
    assert not F4_CALLS


def test_small_plane_wave_disc_is_not_dispatched_to_fourier4f():
    _drain(imager.image_mask(_system_4f(), FakeGlass(), PlaneWaveSource(WL, L), _grating(), 3 * F, _grid(), None))
    assert not F4_CALLS  # the disc leaves the window corners dark
    _drain(
        imager.image_mask(
            _system_4f(), FakeGlass(), PlaneWaveSource(WL, L * math.sqrt(2)), _grating(), 3 * F, _grid(), None
        )
    )
    assert F4_CALLS


@pytest.mark.parametrize("periodic", [True, False])
def test_preview_comes_first_then_full_accumulators_with_monotonic_progress(periodic):
    FakePipeline.na = RHO / F
    accs = _drain(
        imager.image_mask(
            _system_4f(), FakeGlass(), _kohler(emitter=0.6), _grating(periodic=periodic), 3 * F, _grid(), None
        )
    )
    first, rest = accs[0], accs[1:]
    assert first.is_preview and first.n_total == first.n_done == 1
    assert first.image().shape == (N // 2, N // 2) and first.dx_mm == pytest.approx(2 * L / N)
    assert rest and not any(a.is_preview for a in rest)
    progress = [a.progress for a in rest]
    assert progress == sorted(progress) and rest[-1].n_done == rest[-1].n_total
    (pts,) = imager.abbe_points(_kohler(emitter=0.6), (L, L))
    assert rest[-1].n_total == len(pts.weight)
    assert rest[-1].image().shape == (N, N) and rest[-1].dx_mm == pytest.approx(L / N)


def test_replay_path_uses_one_build_per_tier_and_one_replay_per_point():
    FakePipeline.na = RHO / F
    _drain(
        imager.image_mask(
            _system_4f(), FakeGlass(), _kohler(emitter=0.6), _grating(periodic=False), 3 * F, _grid(), None
        )
    )
    (pts,) = imager.abbe_points(_kohler(emitter=0.6), (L, L))
    preview, full = FakePipeline.caches
    assert preview.is_preview and not full.is_preview
    assert full.replays == len(pts.weight) - 1  # the on-axis point is the build's own at(out_s)
    assert isinstance(full, ReplayableFieldCache)


def test_preview_tier_equal_to_the_full_tier_shares_one_build():
    grid = dataclasses.replace(_grid(), preview_n=N)
    accs = _drain(
        imager.image_mask(_system_4f(), FakeGlass(), _kohler(emitter=0.6), _grating(periodic=False), 3 * F, grid, None)
    )
    assert len(FakePipeline.caches) == 1 and not FakePipeline.caches[0].is_preview
    assert accs[0].is_preview and accs[0].image().shape == (N, N)
    np.testing.assert_allclose(accs[0].image(), _reverse(np.abs(_grating().t) ** 2 * 1.0), rtol=1e-3)


def test_n_points_sets_the_accumulator_total():
    accs = _drain(
        imager.image_mask(
            _system_4f(), FakeGlass(), _kohler(), _grating(periodic=False), 3 * F, _grid(), None, n_points=20
        )
    )
    assert accs[-1].n_total == accs[-1].n_done == 20
    assert FakePipeline.caches[-1].replays == 19


def test_cancel_is_checked_per_batch():
    token = Token()
    it = imager.image_mask(
        _system_4f(), FakeGlass(), _kohler(), _grating(periodic=False), 3 * F, _grid(), token, n_points=40
    )
    assert next(it).is_preview
    next(it)
    token.flag = True
    with pytest.raises(CancelledError):
        next(it)
    # the first batch (on-axis point via at()) plus at most the one batch the pool had queued ahead, never more:
    # only those tasks were ever submitted, so the bound holds whenever the in-flight ones finish
    assert imager.BATCH_POINTS - 1 <= FakePipeline.caches[-1].replays <= 2 * imager.BATCH_POINTS - 1


def test_cancel_before_start_raises_on_the_first_pull():
    token = Token()
    token.flag = True
    it = imager.image_mask(_system_4f(), FakeGlass(), _kohler(), _grating(), 3 * F, _grid(), token)
    with pytest.raises(CancelledError):
        next(it)


def test_bad_inputs_raise_when_called():
    with pytest.raises(ValueError, match="finite"):
        imager.image_mask(
            _system_4f(), FakeGlass(), _kohler(), Mask(np.full((4, 4), np.nan), 0.1, 0.1), 3 * F, _grid(), None
        )
    opaque = Mask(np.zeros((N, N)), L / N, L / N)
    with pytest.raises(ValueError, match="no light"):
        next(imager.image_mask(_system_4f(), FakeGlass(), _kohler(), opaque, 3 * F, _grid(), None))


# --- physics through the fakes ---------------------------------------------------------------------------


@pytest.mark.parametrize("emitter", [0.0, 0.6, 1.2])
def test_replay_path_equals_the_fourier4f_path_on_a_periodic_mask(emitter):
    """Same Abbe sum two ways: tilted inputs through the (fake) pipeline vs shifted pupils in fourier4f.

    128² keeps every tilted order below the replay grid's Nyquist (12 + 12 < 25.6 lp/mm); the 4f path never
    samples the tilt. Both paths take the same 300-point subset."""
    FakePipeline.na = RHO / F
    led = _kohler(emitter=emitter)
    grid = _grid(128, L / 128)
    run = dict(cancel=None, n_points=300)
    a = _final(_drain(imager.image_mask(_system_4f(), FakeGlass(), led, _grating(k=30, n=128), 3 * F, grid, **run)))
    assert F4_CALLS and not FakePipeline.built
    mask = _grating(k=30, n=128, periodic=False)
    b = _final(_drain(imager.image_mask(_system_4f(), FakeGlass(), led, mask, 3 * F, grid, **run)))
    assert FakePipeline.built
    # the replay path keeps the Köhler envelope that the 4f dispatch drops as flat (rule 6)
    np.testing.assert_allclose(b, a, rtol=2 * imager.ILLUMINATION_FLAT_TOL)
    if emitter == 1.2:  # partial coherence is visible: the edge points cut the first order
        coherent = _final(
            _drain(imager.image_mask(_system_4f(), FakeGlass(), _kohler(emitter=0.0), mask, 3 * F, grid, None))
        )
        assert np.ptp(a[64]) < 0.9 * np.ptp(coherent[64])


def test_tilt_sign_follows_d18_on_both_paths():
    """D18: ``exp(−2πi ν x)`` travels toward +x, so the one-sided grating t = 1 + 0.3·exp(+2πi·16x) deflects
    toward −x (ν = −16 lp/mm). A point at +x lights the mask with a wave toward −x (ν = −6): the order
    travels at ν = −22, outside the 20 lp/mm pupil, and the image is flat. A point at −x gives
    ν = 6 − 16 = −10, which passes, and the image is modulated."""
    FakePipeline.na = RHO / F
    x0 = 0.3
    nu = x0 / math.hypot(x0, F) / (WL * 1e-3)
    assert 16.0 - nu < 20.0 < 16.0 + nu
    mask = _grating(k=40, n=256, amp=0.3, complex_order=True)
    imgs = []
    for xs, periodic in ((x0, True), (x0, False), (-x0, True), (-x0, False)):
        src = PointSource(WL, (xs, 0.0), F, 0.1)
        m = dataclasses.replace(mask, periodic=periodic)
        imgs.append(
            _final(_drain(imager.image_mask(_system_4f(), FakeGlass(), src, m, 3 * F, _grid(256, L / 256), None)))
        )
    contrast = [float(np.ptp(i[128]) / (i[128].max() + i[128].min())) for i in imgs]
    # off the 1/L lattice the tilt leaks a little through the periodic fake FFT
    assert contrast[0] == pytest.approx(contrast[1], abs=1e-3) and contrast[0] < 1e-3
    assert contrast[2] == pytest.approx(contrast[3], abs=1e-5) and contrast[2] > 0.5


def test_coherent_cutoff_step_through_the_replay_path():
    FakePipeline.na = RHO / F
    src = PlaneWaveSource(WL, 2 * L)
    c = {}
    for k in (48, 52):  # 19.2 and 20.8 lp/mm against NA/λ = 20 lp/mm
        mask = _grating(k=k, n=256, periodic=False, amp=1.0)
        img = _final(_drain(imager.image_mask(_system_4f(), FakeGlass(), src, mask, 3 * F, _grid(256, L / 256), None)))
        row = img[128, 64:192]
        c[k] = (row.max() - row.min()) / (row.max() + row.min())
    assert c[48] > 0.9 and c[52] < 0.02


def test_4f_image_is_inverted_about_the_centre_pixel_and_scaled_by_m():
    t = np.zeros((N, N))
    t[N // 2 + 5, N // 2 - 9] = 1.0
    t += 1e-3
    mask = Mask(t, L / N, L / N, periodic=True)
    src = PlaneWaveSource(WL, 2 * L)
    img = _final(
        _drain(
            imager.image_mask(
                _system_4f(stop=Aperture("circ", 0.0, 50.0, 50.0, 0.0, 0.0, False)),
                FakeGlass(),
                src,
                mask,
                3 * F,
                _grid(),
                None,
            )
        )
    )
    assert np.unravel_index(np.argmax(img), img.shape) == (N // 2 - 5, N // 2 + 9)
    # f2 = 2 f1: m = −2, the same pixel lands twice as far out on a grid of the same pitch
    sys2 = _system_4f(f2=2 * F, stop=Aperture("circ", 0.0, 50.0, 50.0, 0.0, 0.0, False))
    img2 = _final(_drain(imager.image_mask(sys2, FakeGlass(), src, mask, 5 * F, _grid(), None)))
    assert np.unravel_index(np.argmax(img2), img2.shape) == (N // 2 - 10, N // 2 + 18)


def _f_mask(size_mm: float, n: int = 256) -> Mask:
    dx = size_mm / 100
    ax = (np.arange(n) - n // 2) * dx
    x, y = np.meshgrid(ax, ax)
    u, v = (x - 0.25 * size_mm) / size_mm, (y + 0.2 * size_mm) / size_mm
    stem = (-0.35 <= u) & (u <= -0.15) & (np.abs(v) <= 0.5)
    top = (-0.35 <= u) & (u <= 0.35) & (0.3 <= v) & (v <= 0.5)
    middle = (-0.35 <= u) & (u <= 0.2) & (-0.05 <= v) & (v <= 0.15)
    return Mask((stem | top | middle).astype(float), dx, dx)


def test_direct_led_2f2f_image_is_the_inverted_mask():
    mask = _f_mask(2.0)
    led = LedSource((0.1, 0.1), Spectrum(0.55, 0.0), "lambertian", 1.0, 200.0)
    grid = GridSpec(n=256, auto_promote=False, dx_mm=mask.dx_mm, dy_mm=mask.dy_mm)
    accs = _drain(imager.image_mask(_system_2f2f(), FakeGlass(), led, mask, 200.0, grid, None))
    img = accs[-1].image()
    assert accs[-1].n_total == len(imager.abbe_points(led, (5.12, 5.12))[0].weight) == 25
    field, pilot = FakePipeline.built[-1]
    assert field.s_mm == -200.0 and field.representation == "plane"
    np.testing.assert_allclose(img, _reverse(mask.t), atol=1e-5)  # unlimited pupil: tilts do not change |u|²
    assert pilot.s_waist_mm[0] == pytest.approx(-200.0)


# --- input field ------------------------------------------------------------------------------------------


def test_large_mask_is_coarsened_to_fit_the_tier_window():
    mask = _grating(n=2 * N, periodic=False)
    _drain(imager.image_mask(_system_4f(), FakeGlass(), PlaneWaveSource(WL, 4 * L), mask, 3 * F, _grid(), None))
    preview, full = (f for f, _ in FakePipeline.built)
    assert full.u.shape == (N, N) and full.dx == pytest.approx(2 * mask.dx_mm)  # the window L fits at N
    assert preview.u.shape == (N // 2, N // 2) and preview.dx == pytest.approx(4 * mask.dx_mm)
    mask4 = _grating(n=4 * N, periodic=False)
    FakePipeline.built = []
    _drain(imager.image_mask(_system_4f(), FakeGlass(), PlaneWaveSource(WL, 4 * L), mask4, 3 * F, _grid(), None))
    _, full = (f for f, _ in FakePipeline.built)
    assert full.dx == pytest.approx(L / N)  # 4N samples of L/(4N) at N = 64 -> pitch L/N


def test_mask_close_to_the_lens_is_carried_to_the_input_plane_by_asm():
    sys5 = build_system(
        [make_surface(0, thickness=5.0), paraxial_surface(1, F, F), make_surface(2)], wavelengths_um=(WL,)
    )
    mask = _grating(periodic=False, amp=0.5)
    _drain(imager.image_mask(sys5, FakeGlass(), PlaneWaveSource(WL, 4 * L), mask, F, _grid(), None))
    field, pilot = FakePipeline.built[-1]
    assert field.s_mm == -10.0 and pilot.s_mm == -10.0  # the input plane, 5 mm before the mask
    p_in = float((np.abs(field.u.astype(np.complex128)) ** 2).sum())
    assert p_in == pytest.approx(float((np.abs(mask.t) ** 2).sum()), rel=0.02)
    assert pilot.s_waist_mm[0] == pytest.approx(-5.0)


def test_laser_outside_its_rayleigh_range_enters_as_sphere_quad():
    """A clear mask leaves the TEM00 beam alone: the second-moment pilot gives back the laser's own Q."""
    laser = LaserSource(WL, (0.05, 0.05), 0.0, (1.0, 1.0))  # z_R = 15.7 mm, mask at −100
    mask = Mask(np.ones((128, 128)), L / 128, L / 128)
    _drain(imager.image_mask(_system_4f(), FakeGlass(), laser, mask, 3 * F, _grid(128, L / 128), None))
    field, pilot = FakePipeline.built[-1]
    assert field.representation == "sphere_quad"
    np.testing.assert_allclose(field.ref_Q, pilot.Q)
    q = -F - 0.0 + 1j * math.pi * 0.05**2 / (WL * 1e-3)
    np.testing.assert_allclose(np.diag(pilot.Q), [q, q], rtol=1e-3)
    np.testing.assert_allclose(pilot.s_waist_mm, (0.0, 0.0), atol=0.1)
    # the residual is the Gaussian amplitude (no curvature left) where the beam is
    u = field.u.astype(np.complex128)
    lit = np.abs(u) > 1e-2 * np.abs(u).max()
    assert np.max(np.abs(np.angle(u[lit] / u[64, 64]))) < 1e-2


def test_mask_pilot_follows_the_diffracted_beam_not_a_tem00_of_the_mask_width():
    """A sharp mask spreads far faster than a Gaussian of its width: the pilot's Rayleigh range is the
    second-moment one, W0/θ, with the waist on the mask plane for flat illumination."""
    mask = _f_mask(2.0)
    led = LedSource((0.1, 0.1), Spectrum(0.55, 0.0), "lambertian", 1.0, 200.0)
    grid = GridSpec(n=256, auto_promote=False, dx_mm=mask.dx_mm, dy_mm=mask.dy_mm)
    _drain(imager.image_mask(_system_2f2f(), FakeGlass(), led, mask, 200.0, grid, None, n_points=1))
    field, pilot = FakePipeline.built[-1]
    u = field.u.astype(np.complex128)
    inten = np.abs(u) ** 2
    x = (np.arange(256) - 128) * mask.dx_mm
    w0 = 2 * math.sqrt((inten * x[None, :] ** 2).sum() / inten.sum())
    spec = np.abs(np.fft.fft2(u)) ** 2
    fx = np.fft.fftfreq(256, mask.dx_mm)
    theta = 2 * 0.55e-3 * math.sqrt((spec * fx[None, :] ** 2).sum() / spec.sum())
    np.testing.assert_allclose(pilot.s_waist_mm, (-200.0, -200.0), atol=1e-6)
    assert pilot.zR_mm[0] == pytest.approx(w0 / theta, rel=1e-9)
    assert pilot.zR_mm[0] < 0.2 * math.pi * w0**2 / 0.55e-3  # M² > 5


def test_converging_laser_illumination_phase_grows_with_radius():
    """D18 sign test: a beam focusing 100 mm after the mask (as behind an f = 100 mm lens) has
    phase −k0·OPL with OPL ≈ −r²/2R, so its phase rises off axis."""
    laser = LaserSource(WL, (0.01, 0.01), 0.0, (1.0, 1.0))
    env = imager._envelope(laser, -100.0, WL, 1.0, (65, 65), 0.01, 0.01)
    phase = np.unwrap(np.angle(env[32, 32:]))
    r = np.arange(33) * 0.01
    k0 = 2 * math.pi / (WL * 1e-3)
    z_r = math.pi * 0.01**2 / (WL * 1e-3)
    big_r = -100.0 + z_r**2 / -100.0  # R = z + z_R²/z
    np.testing.assert_allclose(phase - phase[0], -k0 * r**2 / (2 * big_r), rtol=1e-6, atol=1e-9)
    assert phase[-1] > phase[0]


def test_kohler_envelope_is_pattern_over_cos_phi():
    led = dataclasses.replace(_kohler(), pattern_param=2.0)
    env = imager._envelope(led, -F, WL, 1.0, (1, 101), 0.5, 0.5)
    x = (np.arange(101) - 50) * 0.5
    cos = np.sqrt(1 - (x / F) ** 2)
    np.testing.assert_allclose(env[0].real, np.sqrt(cos ** (2 - 1)), rtol=1e-12)  # cos^m / cos


def test_input_plane_protocol_is_satisfied_by_the_fake():
    assert isinstance(FakePipeline(None, None, LaserSource(WL, (1, 1), -20.0, (1, 1)), _grid()), InputFieldPipeline)


# --- P2 caveats: wide pilot, replay warnings ---------------------------------------------------------------


def test_full_build_pilot_spans_every_tilt_and_the_preview_pilot_only_the_axis():
    led = _kohler(emitter=1.2)
    mask = _grating(periodic=False)
    ax = np.abs((np.arange(N) - N // 2) * L / N) < L / 4
    mask = dataclasses.replace(mask, t=mask.t * (ax[:, None] & ax[None, :]))  # sharp edges: M² well above 1
    _drain(imager.image_mask(_system_4f(), FakeGlass(), led, mask, 3 * F, _grid(), None))
    (_, preview), (field, full) = FakePipeline.built
    plane = FakePipeline.caches[1].plane
    (pts,) = imager.abbe_points(led, (L, L))
    axis = imager._moment_pilot(np.asarray(field.u, np.complex128), plane, -F, WL)
    np.testing.assert_allclose(full.Q, imager._moment_pilot(np.asarray(field.u, np.complex128), plane, -F, WL, pts).Q)
    np.testing.assert_allclose(full.s_waist_mm, (-F, -F), atol=1e-9)  # flat light, symmetric tilts
    # same W0, ⟨α²⟩ grows by Σ w α_p²: z_R = W0 / (2 √⟨α²⟩)
    lam = WL * 1e-3
    for k in (0, 1):
        tilt2 = float(pts.weight @ (lam * pts.nu[:, k]) ** 2) / pts.weight.sum()
        growth = (axis.zR_mm[k] / full.zR_mm[k]) ** 2  # ⟨α²⟩_full / ⟨α²⟩_axis
        assert growth == pytest.approx(1.0 + tilt2 / _axis_a2(field, plane, k), rel=1e-6)
        assert growth > 2.0
    assert preview.zR_mm[0] > 2 * full.zR_mm[0]


def _axis_a2(field: Field, plane: InputPlane, k: int) -> float:
    """⟨α²⟩ of the on-axis input along axis k (x = 0, y = 1)."""
    u = np.asarray(field.u, np.complex128)
    spec = np.abs(np.fft.fft2(u)) ** 2
    d = plane.dx_mm if k == 0 else plane.dy_mm
    f = np.fft.fftfreq(u.shape[1 - k], d)
    f2 = f[None, :] ** 2 if k == 0 else f[:, None] ** 2
    return (WL * 1e-3) ** 2 * float((spec * f2).sum() / spec.sum())


def test_a_point_that_breaks_the_frozen_grids_gets_its_own_build_and_a_warning():
    FakePipeline.na = RHO / F
    FakePipeline.build_warn = (("energy_loss", "build"),)

    def warn(field_in):  # the fake flags inputs whose mean tilt is large
        spec = np.abs(np.fft.fft2(np.asarray(field_in.u, np.complex128))) ** 2
        fx = np.fft.fftfreq(field_in.u.shape[1], field_in.dx)
        mean = float((spec * fx[None, :]).sum() / spec.sum())
        return (
            [("nyquist", "replay 입력 기울기"), ("energy_loss", "build")] if abs(mean) > 5.0 else [("energy_loss", "x")]
        )

    FakePipeline.replay_warn = staticmethod(warn)
    led = _kohler(emitter=1.2)  # ν up to 12 lp/mm
    mask = _grating(periodic=False)
    accs = _drain(imager.image_mask(_system_4f(), FakeGlass(), led, mask, 3 * F, _grid(), None))
    (pts,) = imager.abbe_points(led, (L, L))
    n_bad = int(np.count_nonzero(np.abs(pts.nu[:, 0]) > 5.0 + 1e-9))
    assert 0 < n_bad < len(pts.weight)
    assert len(FakePipeline.caches) == 2 + n_bad  # preview, reference, one own build per bad point
    final = accs[-1]
    assert final.n_done == final.n_total == len(pts.weight)
    assert final.n_own_builds == n_bad
    assert [w for w in final.warnings if w[0] == "nyquist"] == [
        ("nyquist", "Abbe 점이 replay 고정 격자를 벗어남 → 그 점만 단독 빌드")
    ]
    assert ("energy_loss", "build") in final.warnings and ("energy_loss", "x") in final.warnings
    assert ("nyquist", "replay 입력 기울기") not in final.warnings  # replaced by the fallback note
    # the fallback builds are exact: the image equals the 4f path's
    ref = _final(_drain(imager.image_mask(_system_4f(), FakeGlass(), led, _grating(), 3 * F, _grid(), None)))
    np.testing.assert_allclose(final.image(), ref, rtol=2 * imager.ILLUMINATION_FLAT_TOL)


def test_preview_carries_the_build_warnings():
    FakePipeline.build_warn = (("nyquist", "초점 표본 부족"),)
    accs = _drain(
        imager.image_mask(
            _system_4f(), FakeGlass(), _kohler(emitter=0.3), _grating(periodic=False), 3 * F, _grid(), None
        )
    )
    assert isinstance(accs[0], imager.MaskImageAccumulator)
    assert accs[0].warnings == [("nyquist", "초점 표본 부족")]
    assert ("nyquist", "초점 표본 부족") in accs[-1].warnings


def test_warnings_that_differ_only_in_numbers_are_one_kind_and_do_not_trigger_a_build():
    FakePipeline.build_warn = (("nyquist", "면 1 a2 잔여 위상이 Nyquist 한계를 넘음 (비 2.40)"),)
    FakePipeline.replay_warn = staticmethod(
        lambda f: [("nyquist", "면 1 a2 잔여 위상이 Nyquist 한계를 넘음 (비 2.71)")]
    )
    accs = _drain(
        imager.image_mask(
            _system_4f(), FakeGlass(), _kohler(emitter=0.6), _grating(periodic=False), 3 * F, _grid(), None
        )
    )
    assert len(FakePipeline.caches) == 2 and accs[-1].n_own_builds == 0
    assert accs[-1].warnings == list(FakePipeline.build_warn)


# --- I5 R2 (radiometry, centring, warnings, preview, cancel, Voronoi) --------------------------------------


def _patch_power_per_direction_cell(m: float, d_alpha: float, n_cells: int) -> np.ndarray:
    """Independent oracle: power a Lambertian (cos^m per steradian) patch emits into each direction-cosine cell
    (i, j), |α − i·dα| ≤ dα/2, |β − j·dα| ≤ dα/2, by brute-force quadrature over the sphere in (θ, φ) with the
    sin θ dθ dφ measure (no Jacobian of the imager's own sampling is used). Cells are indexed −n..n."""
    theta_max = math.asin(min(0.99, math.sqrt(2) * (n_cells + 0.5) * d_alpha))
    nt, nphi = 3000, 3000
    th = (np.arange(nt) + 0.5) / nt * theta_max
    ph = (np.arange(nphi) + 0.5) / nphi * 2 * math.pi
    tt, pp = np.meshgrid(th, ph, indexing="ij")
    w = np.cos(tt) ** m * np.sin(tt) * (theta_max / nt) * (2 * math.pi / nphi)
    a, b = np.sin(tt) * np.cos(pp), np.sin(tt) * np.sin(pp)
    edges = (np.arange(-n_cells, n_cells + 2) - 0.5) * d_alpha
    hist, _, _ = np.histogram2d(a.ravel(), b.ravel(), bins=[edges, edges], weights=w.ravel())
    return hist  # [i + n, j + n]


@pytest.mark.parametrize("m", [1.0, 3.0])
def test_direct_backlight_weights_are_the_emitted_power_per_direction_cosine_cell(m):
    """Each lattice point stands for one direction-cosine cell (dα = λ/(n·L)); its weight must be the power the
    Lambertian emitter sends into that cell: ∝ cos^(m−1) θ, not cos^(m+3) (I5 R2 M3)."""
    lam_um, window, d = 0.5, 0.01, 100.0  # dα = 0.05
    led = LedSource((80.0, 80.0), Spectrum(lam_um, 0.0), "lambertian", m, d)  # x_e/D up to 0.4
    (pts,) = imager.abbe_points(led, (window, window))
    d_alpha = lam_um * 1e-3 / window
    idx = np.rint(pts.nu * window).astype(int)  # lattice steps; α = λ ν (n = 1)
    n_cells = 6
    oracle = _patch_power_per_direction_cell(m, d_alpha, n_cells)
    inner = np.all(np.abs(idx) <= n_cells, axis=1)
    assert inner.sum() >= 150 and np.max(np.hypot(*(idx[inner] * d_alpha).T)) > 0.3
    got = pts.weight[inner] / pts.weight[0]
    want = oracle[idx[inner, 0] + n_cells, idx[inner, 1] + n_cells] / oracle[n_cells, n_cells]
    np.testing.assert_allclose(got, want, rtol=2e-3)


def test_koehler_envelope_is_the_irradiance_of_a_lambertian_emitter_through_a_sine_condition_condenser():
    """Mask irradiance at r = f·sin φ (n = 1) from one emitter point: power per direction-cosine cell divided by
    the cell's mask area f²·dα², i.e. ∝ cos^(m−1) φ (I5 R2 M3). Oracle: the same brute-force sphere quadrature."""
    m, f, d_alpha, n_cells = 2.0, 10.0, 0.05, 6
    led = LedSource((1.0, 1.0), Spectrum(WL, 0.0), "lambertian", m, F, "kohler", f)
    pitch = f * d_alpha  # one mask pixel per direction-cosine cell
    n = 2 * n_cells + 1
    env = imager._envelope(led, -F, WL, 1.0, (n, n), pitch, pitch)
    oracle = _patch_power_per_direction_cell(m, d_alpha, n_cells)  # [ix, iy]
    irradiance = np.abs(env) ** 2  # [iy, ix]
    np.testing.assert_allclose(
        irradiance.T / irradiance[n_cells, n_cells], oracle / oracle[n_cells, n_cells], rtol=2e-3
    )


@pytest.mark.parametrize("factor", [2, 3, 4])
def test_coarsened_mask_keeps_its_centroid(factor):
    """A mask coarsened by an even factor must not move by half a mask pixel (I5 R2 M2)."""
    n, dx = 256, 0.01
    ax = (np.arange(n) - n // 2) * dx
    x, y = np.meshgrid(ax, ax)
    blob = np.exp(-((x - 0.1) ** 2 + (y + 0.05) ** 2) / (2 * 0.15**2))
    mask = Mask(blob, dx, dx)
    out = np.abs(imager._mask_on_grid(mask, blob, (n // factor, n // factor), factor * dx, factor * dx))
    axo = (np.arange(n // factor) - n // factor // 2) * factor * dx
    cx = float((out.sum(0) * axo).sum() / out.sum())
    cy = float((out.sum(1) * axo).sum() / out.sum())
    assert cx == pytest.approx(0.1, abs=0.02 * dx) and cy == pytest.approx(-0.05, abs=0.02 * dx)


def test_warning_kind_keeps_surface_indices():
    assert imager._kind(("nyquist", "면 1 a2 (비 2.40)")) == imager._kind(("nyquist", "면 1 a2 (비 2.71)"))
    assert imager._kind(("nyquist", "면 1 a2 (비 2.40)")) != imager._kind(("nyquist", "면 3 a2 (비 2.40)"))
    FakePipeline.build_warn = (("nyquist", "면 1 a2 잔여 위상 (비 2.40)"),)
    FakePipeline.replay_warn = staticmethod(lambda f: [("nyquist", "면 3 a2 잔여 위상 (비 1.10)")])
    accs = _drain(
        imager.image_mask(
            _system_4f(), FakeGlass(), _kohler(emitter=0.3), _grating(periodic=False), 3 * F, _grid(), None
        )
    )
    assert accs[-1].n_own_builds == accs[-1].n_total - 1  # every tilted point broke surface 3


def test_point_source_preview_and_image_are_the_tilted_point():
    """The single Abbe point of an off-axis PointSource is tilted: the reference build (and the preview) must
    use it, not the straight-through illumination (I5 R2 L4)."""
    FakePipeline.na = RHO / F
    src = PointSource(WL, (0.3, 0.0), F, 0.1)  # ν = −6: the one-sided order (ν = −16) moves to −22, outside
    mask = _grating(k=40, n=256, amp=0.3, complex_order=True, periodic=False)
    grid = dataclasses.replace(_grid(256, L / 256), preview_n=128)
    accs = _drain(imager.image_mask(_system_4f(), FakeGlass(), src, mask, 3 * F, grid, None))
    for acc in (accs[0], accs[-1]):  # an un-tilted input would pass the order (ν = −16) and modulate
        spec = np.fft.fft(acc.image()[acc.image().shape[0] // 2])
        assert 2 * abs(spec[40]) / abs(spec[0]) < 0.02  # 0.55 if un-tilted; the rest is off-lattice tilt leakage
    assert all(c.replays == 0 for c in FakePipeline.caches)  # the one point is each build's own input
    field, _ = FakePipeline.built[0]
    assert np.ptp(np.unwrap(np.angle(np.asarray(field.u[0], np.complex128)))) > 1.0  # the preview input is tilted


def test_cancel_reaches_own_builds_and_2d_fourier4f_batches(monkeypatch):
    token = Token()
    FakePipeline.replay_warn = staticmethod(lambda f: [("nyquist", "replay 입력 기울기")])
    seen = []
    orig = imager._build_input

    def spy(system, glass, tier, u, preview, cancel):
        seen.append(cancel)
        return orig(system, glass, tier, u, preview, cancel)

    monkeypatch.setattr(imager, "_build_input", spy)
    _drain(
        imager.image_mask(
            _system_4f(),
            FakeGlass(),
            _kohler(emitter=0.3),
            _grating(periodic=False),
            3 * F,
            _grid(),
            token,
            n_points=3,
        )
    )
    assert len(seen) == 1 + 1 + 2  # preview, reference, two own builds
    assert all(c is seen[0] for c in seen) and seen[0]._cancel is token  # the job's token wraps the caller's
    # a 2D (not y-invariant) mask goes to fourier4f in small batches so cancel is seen often
    F4_CALLS.clear()
    t = _grating().t * (1 + 0.05 * np.cos(2 * np.pi * 10 / L * ((np.arange(N) - N // 2) * L / N))[:, None])
    _drain(
        imager.image_mask(
            _system_4f(), FakeGlass(), _kohler(), Mask(t, L / N, L / N, periodic=True), 3 * F, _grid(), None
        )
    )
    assert max(F4_CALLS) <= imager.FOURIER4F_BATCH_POINTS_2D < imager.FOURIER4F_BATCH_POINTS
    F4_CALLS.clear()
    _drain(imager.image_mask(_system_4f(), FakeGlass(), _kohler(), _grating(), 3 * F, _grid(), None))
    assert max(F4_CALLS) == imager.FOURIER4F_BATCH_POINTS  # y-invariant: 1D, large batches


def test_voronoi_weights_are_the_lattice_counts_of_the_cells():
    """Each subset weight is the summed weight of the lattice points nearest to that chosen point (uniform weights
    here, so a count); ties may go to either neighbour (I5 R2 L6)."""
    (full,) = imager.abbe_points(_kohler(), (L, L))
    (sub,) = imager.abbe_points(_kohler(), (L, L), n_points=60)
    a, b = np.rint(full.nu * L), np.rint(sub.nu * L)
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    nearest = d2 == d2.min(axis=1, keepdims=True)
    unique = nearest.sum(1) == 1
    lo = np.bincount(np.argmax(nearest[unique], axis=1), minlength=60)
    hi = nearest.sum(0)
    counts = sub.weight * len(full.weight)
    assert np.all(counts >= lo - 1e-9) and np.all(counts <= hi + 1e-9)
    assert np.ptp(counts) > 0.5 * counts.mean()  # cells differ: uniform weights would fail the bounds


def test_a_wavelength_left_without_points_is_reported():
    led = _kohler(emitter=0.6, fwhm=0.03)
    mask = _grating(periodic=False)
    accs = _drain(imager.image_mask(_system_4f(), FakeGlass(), led, mask, 3 * F, _grid(), None, n_points=4))
    assert accs[-1].n_total == 4
    assert any("스펙트럼" in msg for _, msg in accs[-1].warnings)
    accs = _drain(imager.image_mask(_system_4f(), FakeGlass(), led, mask, 3 * F, _grid(), None, n_points=9))
    assert not any("스펙트럼" in msg for _, msg in accs[-1].warnings)


# --- I5 re-review N1 (_split recursion) and _kind of integer-looking floats -------------------------------


@pytest.mark.parametrize("total", [2000, 100_000])
@pytest.mark.parametrize("weights", [[1.0], [1 / 9] * 9, [0.4, 0.25, 0.15, 0.1, 0.05, 0.03, 0.01, 0.007, 0.003]])
def test_split_is_iterative_exact_and_follows_the_weights(total, weights):
    """Independent statement of the rule: one point per λ first, then the rest by largest remainder."""
    w = np.asarray(weights)
    counts = imager._split(total, w)
    assert counts.dtype.kind == "i" and counts.sum() == total and np.all(counts >= 1)
    ideal = 1 + (total - len(w)) * w / w.sum()
    assert np.all(np.abs(counts - ideal) < 1.0)
    # largest remainder: no λ is more than one point from its ideal, and the rounding favours larger remainders
    frac = ideal - np.floor(ideal)
    up = counts > np.floor(ideal)
    assert not up.any() or frac[up].min() >= frac[~up].max(initial=0.0) - 1e-12


def test_split_below_the_number_of_wavelengths_follows_the_weights():
    w = np.array([0.5, 0.3, 0.1, 0.1])
    counts = imager._split(3, w)
    assert counts.sum() == 3 and np.all(np.abs(counts - 3 * w) < 1.0)


@pytest.mark.parametrize("n_points", [2000, 100_000])
@pytest.mark.parametrize("fwhm", [0.0, 0.03])
def test_abbe_points_with_thousands_of_points_keeps_the_exact_count(n_points, fwhm):
    """Repro of I5 re-review N1: n_points = 2000 raised RecursionError (the GUI allows 100k)."""
    led = _kohler(emitter=2.4, fwhm=fwhm)
    full = imager.abbe_points(led, (L, L))
    pts = imager.abbe_points(led, (L, L), n_points=n_points)
    total = sum(len(p.weight) for p in full)
    assert sum(len(p.weight) for p in pts) == min(n_points, total)
    np.testing.assert_allclose([p.weight.sum() for p in pts], [p.weight.sum() for p in full])  # λ weights kept
    for p in pts:
        steps = np.rint(p.nu * L)
        assert len(np.unique(steps, axis=0)) == len(steps)  # distinct lattice points
        np.testing.assert_array_equal(p.nu[0], [0.0, 0.0])


def test_large_subsets_keep_voronoi_weights_and_spread():
    (full,) = imager.abbe_points(_kohler(), (L, L))
    (sub,) = imager.abbe_points(_kohler(), (L, L), n_points=3000)
    from scipy.spatial import cKDTree

    a, b = np.rint(full.nu * L), np.rint(sub.nu * L)
    dist, _ = cKDTree(b).query(a)
    assert dist.max() <= 2.0 * math.sqrt(len(a) / 3000)  # every lattice point has a chosen point nearby
    nearest_d = cKDTree(b).query(a, k=4)[0]
    ties = np.isclose(nearest_d[:, 0], nearest_d[:, 1])
    owner = cKDTree(b).query(a[~ties])[1]
    lo = np.bincount(owner, minlength=3000)
    counts = sub.weight * len(full.weight)
    assert np.all(counts >= lo - 1e-9) and counts.sum() == pytest.approx(len(full.weight))


def test_kind_ignores_every_measured_value_but_keeps_surface_ids():
    """A .3g ratio that happens to print as an integer ("비 3") is the same check as "비 2.4"; a surface id is not
    (I5 re-review LOW)."""
    k = imager._kind
    assert k(("nyquist", "면 1 a2 잔여 위상이 Nyquist 한계를 넘음 (비 2.4)")) == k(
        ("nyquist", "면 1 a2 잔여 위상이 Nyquist 한계를 넘음 (비 3)")
    )
    assert k(("nyquist", "초점 표본 부족: waist 2.5 px/w0 < 4 (창 제한 N 512)")) == k(
        ("nyquist", "초점 표본 부족: waist 3 px/w0 < 4 (창 제한 N 1024)")
    )
    assert k(("nyquist", "면 2..4: Nyquist 비 1.50 → 격자 N 512")) == k(
        ("nyquist", "면 2..4: Nyquist 비 2 → 격자 N 1024")
    )
    assert k(("nyquist", "면 2..4: Nyquist 비 1.50")) != k(("nyquist", "면 2..5: Nyquist 비 1.50"))
    assert k(("nyquist", "면 1 a2 (비 2.4)")) != k(("nyquist", "면 3 a2 (비 2.4)"))
    assert k(("energy_loss", "chief ray failed at surface 3 (x)")) != k(
        ("energy_loss", "chief ray failed at surface 4 (x)")
    )
    FakePipeline.build_warn = (("nyquist", "면 1 a2 잔여 위상 (비 2.4)"),)
    FakePipeline.replay_warn = staticmethod(lambda f: [("nyquist", "면 1 a2 잔여 위상 (비 3)")])
    accs = _drain(
        imager.image_mask(
            _system_4f(), FakeGlass(), _kohler(emitter=0.3), _grating(periodic=False), 3 * F, _grid(), None
        )
    )
    assert accs[-1].n_own_builds == 0


# --- rca-mask C3: coherent fields are resampled band-limited, then squared ----------------------------------


def _analytic_field(x: np.ndarray, y: np.ndarray, nux: float, nuy: float) -> np.ndarray:
    """A smooth band-limited coherent field (band nux, nuy) whose intensity has twice that band."""
    return (
        (1.0 + 0.5 * np.cos(2 * np.pi * nux * x))
        * (1.0 + 0.4 * np.cos(2 * np.pi * nuy * y + 0.3))
        * np.exp(0.5j * np.cos(2 * np.pi * 0.25 * nux * x))
    )


def test_field_intensity_on_a_non_commensurate_grid_matches_the_analytic_intensity():
    """Oracle: |u|² of the analytic field evaluated at the output pixel centres (I5 rca-mask C3)."""
    n_in, d_in, n_out, d_out = 256, 0.01953, 240, 0.020
    nux, nuy = 11.0, 7.0  # field band ≈ 19 lp/mm < both Nyquists (25.6, 25); intensity reaches ≈ 38
    ax_in = (np.arange(n_in) - n_in // 2) * d_in
    u = _analytic_field(ax_in[None, :], ax_in[:, None], nux, nuy) * np.exp(
        -(((ax_in[None, :] ** 2 + ax_in[:, None] ** 2) / 1.6**2) ** 4)
    )
    field = Field(u.astype(np.complex64), d_in, d_in, WL, 1.0, 300.0, "plane", None, None, IDENTITY_FRAME)
    img = imager._field_intensity(field, n_out, d_out, d_out)
    ax = (np.arange(n_out) - n_out // 2) * d_out
    want = (
        np.abs(
            _analytic_field(ax[None, :], ax[:, None], nux, nuy)
            * np.exp(-(((ax[None, :] ** 2 + ax[:, None] ** 2) / 1.6**2) ** 4))
        )
        ** 2
    )
    core = slice(30, -30)  # away from the window edge (finite sinc support)
    err = np.linalg.norm(img[core, core] - want[core, core]) / np.linalg.norm(want[core, core])
    assert err <= 0.005
    # the area-resampled intensity of the same field (the old path) misses the oracle
    old = fake_area_resample(np.abs(u) ** 2, d_in, n_out, d_out)
    assert np.linalg.norm(old[core, core] - want[core, core]) / np.linalg.norm(want[core, core]) > 0.02


def fake_area_resample(img: np.ndarray, d_in: float, n_out: int, d_out: float) -> np.ndarray:
    """Area-overlap (box) intensity resampling, chief at the centre pixel: the kernel C3 replaces."""

    def op(n_o, n_i):
        e_out = (np.arange(n_o + 1) - n_o // 2 - 0.5) * d_out
        e_in = (np.arange(n_i + 1) - n_i // 2 - 0.5) * d_in
        lo = np.maximum(e_out[:-1, None], e_in[None, :-1])
        hi = np.minimum(e_out[1:, None], e_in[None, 1:])
        return np.clip(hi - lo, 0.0, None) / d_out

    a = op(n_out, img.shape[0])
    return a @ img @ a.T


def test_equal_pitch_field_resampling_is_an_exact_crop_or_pad():
    rng = np.random.default_rng(3)
    u = (rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))).astype(np.complex64)
    field = Field(u, 0.01, 0.01, WL, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    np.testing.assert_allclose(
        imager._field_intensity(field, 64, 0.01, 0.01), np.abs(u.astype(np.complex128)) ** 2, rtol=1e-6
    )
    big = imager._field_intensity(field, 80, 0.01, 0.01)
    np.testing.assert_allclose(big[8:72, 8:72], np.abs(u.astype(np.complex128)) ** 2, rtol=1e-6)
    assert np.all(big[:8] == 0) and np.all(big[:, :8] == 0)


def _taper(ax: np.ndarray) -> np.ndarray:
    """Smooth super-Gaussian window (radius 0.9 mm) so the window edge adds no band."""
    return np.exp(-(((ax[None, :] ** 2 + ax[:, None] ** 2) / 0.9**2) ** 4))


def test_replay_path_squares_the_band_limited_field_on_the_output_grid(monkeypatch):
    """Through image_mask: the (fake) pipeline lands every point's field at 19.53 µm; the image on the 20 µm
    GridSpec must be the analytic |u|² there, not an area-resampled intensity."""
    d_in, d_out, n = 0.01953, 0.020, 128
    nux, nuy = 11.0, 7.0

    def analytic(field_in, out_s_mm):
        ax = (np.arange(n) - n // 2) * d_in
        u = _analytic_field(ax[None, :], ax[:, None], nux, nuy) * _taper(ax)
        return Field(u.astype(np.complex64), d_in, d_in, WL, 1.0, out_s_mm, "plane", None, None, IDENTITY_FRAME)

    monkeypatch.setattr(FakeCache, "_image", lambda self, field_in, out_s_mm: analytic(field_in, out_s_mm))
    grid = GridSpec(n=n, preview_n=n // 2, n_max=n, auto_promote=False, dx_mm=d_out, dy_mm=d_out)
    mask = _grating(n=n, periodic=False)
    accs = _drain(imager.image_mask(_system_4f(), FakeGlass(), _kohler(emitter=0.3), mask, 3 * F, grid, None))
    img = accs[-1].image()
    ax = (np.arange(n) - n // 2) * d_out
    want = np.abs(_analytic_field(ax[None, :], ax[:, None], nux, nuy) * _taper(ax)) ** 2
    core = slice(16, -16)
    assert np.linalg.norm(img[core, core] - want[core, core]) / np.linalg.norm(want[core, core]) <= 0.005
    assert accs[-1].dx_mm == d_out and img.shape == (n, n)
    prev = accs[0]  # the preview: n/2 pixels at 2·d_out (band-limited to its own Nyquist)
    assert prev.is_preview and prev.image().shape == (n // 2, n // 2) and prev.dx_mm == pytest.approx(2 * d_out)
    assert np.all(np.isfinite(prev.image())) and prev.image().min() >= 0.0


# --- I5 R3c F8: the band-operator cache is bounded in bytes ---------------------------------------------------


def test_band_operator_cache_stays_under_its_byte_cap_across_many_pitches(monkeypatch):
    one = 256 * 256 * 8  # bytes of one (256, 256) float64 operator
    monkeypatch.setattr(imager, "BAND_CACHE_MAX_BYTES", 3 * one)
    imager._band_cache_clear()
    pitches = [0.01 * (1 + 0.013 * k) for k in range(20)]
    for d_in in pitches:
        op = imager._band_operator(256, 256, 0.01, d_in)
        assert imager._band_cache_bytes() <= 3 * one
    np.testing.assert_array_equal(op, imager._band_operator(256, 256, 0.01, pitches[-1]))  # newest kept, identical
    # an operator bigger than the whole cap is returned but never cached
    big = imager._band_operator(512, 512, 0.01, 0.011)
    assert big.shape == (512, 512) and imager._band_cache_bytes() <= 3 * one
    assert imager.BAND_CACHE_MAX_BYTES <= 3 * one


def test_default_band_cache_cap_holds_a_few_2048_operators_at_most():
    assert imager.BAND_CACHE_MAX_BYTES <= 128 * 2**20  # was lru_cache(16) of up to 33.5 MB each: 537 MB


def test_band_resampled_intensity_is_unchanged_by_the_cache(monkeypatch):
    rng = np.random.default_rng(7)
    u = (rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))).astype(np.complex64)
    field = Field(u, 0.0101, 0.0099, WL, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    imager._band_cache_clear()
    first = imager._field_intensity(field, 60, 0.0103, 0.0104)
    second = imager._field_intensity(field, 60, 0.0103, 0.0104)  # from the cache
    monkeypatch.setattr(imager, "BAND_CACHE_MAX_BYTES", 0)  # no cache at all
    imager._band_cache_clear()
    third = imager._field_intensity(field, 60, 0.0103, 0.0104)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(third, first, rtol=1e-12, atol=1e-12)
    # independent: the complex matmul with explicit sinc operators
    xo, yo = (np.arange(60) - 30) * 0.0103, (np.arange(60) - 30) * 0.0104
    xi, yi = (np.arange(64) - 32) * 0.0101, (np.arange(64) - 32) * 0.0099
    ox = (0.0101 / 0.0103) * np.sinc((xo[:, None] - xi[None, :]) / 0.0103)
    oy = (0.0099 / 0.0104) * np.sinc((yo[:, None] - yi[None, :]) / 0.0104)
    v = oy @ u.astype(np.complex128) @ ox.T
    np.testing.assert_allclose(first, np.abs(v) ** 2, rtol=1e-9, atol=1e-12)


# --- I5 V3c: second guard for the C3 field resample, on the REAL pipeline ------------------------------------


def test_real_pipeline_image_at_a_non_native_output_pitch_matches_fourier4f(monkeypatch):
    """Real wave pipeline + real resample + real fourier4f (no fakes). PARAXIAL 4f with m = −2, a smooth
    band-limited mask (Gaussian envelope × gratings), one plane-wave point. The pipeline lands the image at its
    own native pitch, which is not the 20 µm GridSpec pitch. Squaring the band-limited field gives the
    fourier4f image within 1 % rel L2. Area-resampling the under-sampled intensity instead (the pre-C3 path)
    gives 0.19, so this test fails under it."""
    monkeypatch.setattr(imager, "_pipeline_factory", _REAL_RESOLVERS[0])
    monkeypatch.setattr(imager, "_resample", _REAL_RESOLVERS[1])
    monkeypatch.setattr(imager, "_fourier4f", _REAL_RESOLVERS[2])
    m, n, dx, rho, wl = -2, 256, 0.01, 2.0, 0.5
    f1, f2 = 100.0, 200.0
    stop = make_surface(
        2,
        thickness=f2,
        apertures=(Aperture("circ", 0.0, rho, rho, 0.0, 0.0, False),),
        semi_diameter=rho,
        semi_diameter_auto=False,
        is_stop=True,
    )
    system = build_system(
        [
            make_surface(0, thickness=f1),
            paraxial_surface(1, f1, f1),
            stop,
            paraxial_surface(3, f2, f2),
            make_surface(4),
        ],
        wavelengths_um=(wl,),
    )
    ax = (np.arange(n) - n // 2) * dx
    x, y = np.meshgrid(ax, ax)
    window = n * dx
    t = np.exp(-((x**2 + y**2) / 0.6**2)) * (
        1 + 0.5 * np.cos(2 * np.pi * 51 / window * x) + 0.3 * np.cos(2 * np.pi * 36 / window * y)
    )  # 20 and 14 lp/mm in the mask, inside the 40 lp/mm pupil
    grid = GridSpec(n=n, preview_n=n, n_max=n, auto_promote=False, dx_mm=-m * dx, dy_mm=-m * dx, pad=2)
    src = PlaneWaveSource(wl, 4 * window)
    glass = FakeGlass()
    native: list[float] = []
    orig = imager._Output.field_image

    def spy(self, field, preview):
        native.append(field.dx)
        return orig(self, field, preview)

    monkeypatch.setattr(imager._Output, "field_image", spy)

    def run(periodic: bool) -> np.ndarray:
        mask = Mask(t, dx, dx, periodic=periodic)
        return _final(_drain(imager.image_mask(system, glass, src, mask, f1 + 2 * f2, grid, None)))

    ref = run(True)  # fourier4f (exact for this periodic, flat-lit layout)
    img = run(False)  # wave pipeline build
    assert native and not math.isclose(native[-1], grid.dx_mm, rel_tol=1e-6)  # precondition: pitches differ
    assert np.linalg.norm(img - ref) / np.linalg.norm(ref) <= 0.01


# --- W6 perf: replays on a pool --------------------------------------------------------------------------


def _mixed_warnings(field_in):
    """Per-point replay warnings: a new kind on the most tilted points (own builds), known kinds elsewhere."""
    u = np.asarray(field_in.u)
    tilt = float(np.abs(np.angle(u[0, 1] * np.conj(u[0, 0]))))
    return [("nyquist", "replay 입력 기울기")] if tilt > 0.6 else [("energy_loss", f"replay {tilt:.3f}")]


def test_pooled_replays_equal_the_serial_order(monkeypatch):
    # W6 (prof-mask G): points are replayed on REPLAY_THREADS threads but summed, noted and counted in point
    # order, so one thread or three give the same image bits, the same warnings and the same own builds
    FakePipeline.na = RHO / F
    FakePipeline.replay_warn = staticmethod(_mixed_warnings)
    source = _kohler(emitter=1.2, fwhm=0.02, n_samples=3)

    def run():
        accs = _drain(
            imager.image_mask(
                _system_4f(), FakeGlass(), source, _grating(periodic=False), 3 * F, _grid(), None, n_points=60
            )
        )
        return accs[-1]

    pooled = run()
    monkeypatch.setattr(imager, "REPLAY_THREADS", 1)
    serial = run()
    np.testing.assert_array_equal(pooled.image(), serial.image())
    assert pooled.warnings == serial.warnings and pooled.n_own_builds == serial.n_own_builds > 0


def test_cancel_ends_the_job_while_replays_are_still_in_flight(monkeypatch):
    # mask cancel latency: the iterator does not wait for running replays, and nothing new starts after it.
    # Ordering comes from events the test controls (no sleeps, no polling); HANG_S only turns a hang into a failure.
    FakePipeline.na = RHO / F
    free = imager.BATCH_POINTS - 1  # the first batch's replays run; every later point blocks until released
    (pts,) = imager.abbe_points(_kohler(emitter=1.2), (L, L))
    first_batch = {tuple(nu) for nu in pts.nu[1 : imager.BATCH_POINTS]}  # by point, not by start order (threads race)
    cond, release = threading.Condition(), threading.Event()
    count = {"started": 0, "ended": 0}
    replay_point = imager._replay_point

    def bump(key):
        with cond:
            count[key] += 1
            cond.notify_all()

    def gated(system, glass, cache, tier, nu, *rest):
        bump("started")
        if tuple(nu) not in first_batch:
            assert release.wait(HANG_S)
        try:  # a released point sees the cancel at its own check and raises: it ends either way
            return replay_point(system, glass, cache, tier, nu, *rest)
        finally:
            bump("ended")

    def wait_for(predicate):
        with cond:
            assert cond.wait_for(predicate, HANG_S)

    monkeypatch.setattr(imager, "_replay_point", gated)
    token = Token()
    it = imager.image_mask(
        _system_4f(), FakeGlass(), _kohler(emitter=1.2), _grating(periodic=False), 3 * F, _grid(), token
    )
    assert next(it).is_preview
    assert next(it).n_done == imager.BATCH_POINTS  # the free batch: its replays have all ended
    pool = imager._pool_size()
    wait_for(lambda: count["started"] == free + pool)  # every pool thread now holds a gated replay
    token.flag = True
    with pytest.raises(CancelledError):
        next(it)
    assert count == {"started": free + pool, "ended": free}  # returned while the gated replays still run
    release.set()
    wait_for(lambda: count["ended"] == free + pool)
    assert count["started"] == free + pool  # the queued points never started (the pool was shut down)


def test_tilt_is_the_two_dimensional_exponential():
    x = (np.arange(64) - 32)[None, :] * 0.03
    y = (np.arange(48) - 24)[:, None] * 0.02
    nu = np.array([3.7, -1.9])
    np.testing.assert_allclose(imager._tilt(nu, x, y), np.exp(-2j * math.pi * (nu[0] * x + nu[1] * y)), rtol=1e-13)


def test_point_pool_follows_the_callers_fft_budget_and_never_nests(monkeypatch):
    # wave.fft budget (lead, W6): at most fft_threads() replays at once, every one under a budget of 1
    from optray.wave.fft import fft_threads, fft_threads_scope

    FakePipeline.na = RHO / F
    seen, lock, running = [], threading.Lock(), [0]
    image = FakeCache._image

    def spy(self, field_in, out_s_mm):
        if self.is_preview or field_in is self.field:
            return image(self, field_in, out_s_mm)
        with lock:
            running[0] += 1
            seen.append((fft_threads(), running[0]))  # the budget inside the task, replays running at once
        try:
            return image(self, field_in, out_s_mm)
        finally:
            with lock:
                running[0] -= 1

    monkeypatch.setattr(FakeCache, "_image", spy)
    for budget in (2, 4):
        seen.clear()
        with fft_threads_scope(budget):
            _drain(
                imager.image_mask(
                    _system_4f(),
                    FakeGlass(),
                    _kohler(emitter=1.2),
                    _grating(periodic=False),
                    3 * F,
                    _grid(),
                    None,
                    n_points=40,
                )
            )
        assert seen and {b for b, _ in seen} == {1}
        assert max(r for _, r in seen) <= min(budget, imager.REPLAY_THREADS)


def _mask_on_grid_wave5(mask, t, shape, dx, dy):
    """The wave-5 resampling branch of ``_mask_on_grid`` (real and imaginary parts always mapped): the oracle."""
    from scipy import ndimage

    nym, nxm = t.shape
    src = np.asarray(t, dtype=np.complex128)
    size = (max(1, round(dy / mask.dy_mm)), max(1, round(dx / mask.dx_mm)))
    parts = [src.real, src.imag]
    if size != (1, 1):
        parts = [ndimage.uniform_filter(p, size, mode="constant") for p in parts]
    shift = [0.5 if s % 2 == 0 else 0.0 for s in size]
    x, y = imager._coords(shape, dx, dy)
    coords = np.stack(np.broadcast_arrays(y / mask.dy_mm + nym // 2 + shift[0], x / mask.dx_mm + nxm // 2 + shift[1]))
    re, im = (ndimage.map_coordinates(p, coords, order=1, mode="constant", cval=0.0) for p in parts)
    return re + 1j * im


def test_real_mask_on_a_coarser_grid_maps_only_its_real_part_with_the_same_bits():
    # W6 (AC-19 mask preview): a real mask skips the all-zero imaginary part; values equal the wave-5 path exactly
    n = 512
    dx = 2.0 / n
    ax = (np.arange(n) - n / 2) * dx
    t = ((ax[None, :] ** 2 + ax[:, None] ** 2) < 0.6**2).astype(np.float64)
    t[(np.abs(ax[:, None] - 0.3) < 0.05) & (ax[None, :] > 0.0) & np.ones((n, n), bool)] = 0.0
    for tt in (t, t * np.exp(0.3j * t)):  # real, and complex (both parts mapped as before)
        mask = Mask(t=tt, dx_mm=dx, dy_mm=dx, name="m")
        for shape, d in (((256, 256), 2.0 / 256), ((128, 128), 2.0 / 128), ((300, 200), 0.006)):
            got = imager._mask_on_grid(mask, tt, shape, d, d)
            assert got.dtype == np.complex128
            np.testing.assert_array_equal(got, _mask_on_grid_wave5(mask, tt, shape, d, d))


class _InFlightProbe:
    """Wraps a module's ``_submit`` to count its pool tasks in flight (from submit to the end of the task) around a
    budget drop to ``new``: ``before`` is the most in flight before the drop, ``after`` the most once the old
    budget's tasks drained to ``new``, ``submitted_after`` how many were submitted from then on. The short sleep only
    makes tasks overlap; nothing is ordered by it."""

    def __init__(self, module, monkeypatch, new):
        self.cond, self.inflight, self.new = threading.Condition(), 0, new
        self.dropped = self.drained = False
        self.before = self.after = self.submitted_after = 0
        submit = module._submit

        def counted(pool, fn, *args):
            with self.cond:
                self.inflight += 1
                if self.drained:
                    self.after, self.submitted_after = max(self.after, self.inflight), self.submitted_after + 1
                elif not self.dropped:
                    self.before = max(self.before, self.inflight)

            def task(*a):
                try:
                    threading.Event().wait(0.002)
                    return fn(*a)
                finally:
                    with self.cond:
                        self.inflight -= 1
                        self.drained = self.drained or (self.dropped and self.inflight <= self.new)

            return submit(pool, task, *args)

        monkeypatch.setattr(module, "_submit", counted)

    def drop(self):
        with self.cond:
            self.dropped = True
            self.drained = self.inflight <= self.new


def test_replays_in_flight_follow_a_budget_that_drops_mid_job(monkeypatch):
    # R8 (perf-session's dynamic lanes): the budget is read live at every submit; after a drop from 4 to 2 the job
    # never runs more than 2 tasks once the earlier ones drained, and the image keeps the serial-order bits
    from optray.wave.fft import fft_threads_scope

    FakePipeline.na = RHO / F
    source = _kohler(emitter=1.2, fwhm=0.02, n_samples=3)

    def job():
        return imager.image_mask(
            _system_4f(), FakeGlass(), source, _grating(periodic=False), 3 * F, _grid(), None, n_points=120
        )

    with fft_threads_scope(1):  # the reference: one task at a time, in order
        serial = _final(_drain(job()))
    probe = _InFlightProbe(imager, monkeypatch, 2)
    it = job()
    with fft_threads_scope(4):
        for _ in range(4):  # the preview and three batches under 4
            next(it)
    probe.drop()
    with fft_threads_scope(2):
        rest = list(it)
    assert probe.before <= 4 and probe.submitted_after > 0
    assert probe.after <= 2
    np.testing.assert_array_equal(rest[-1].image(), serial)


def test_band_cache_is_emptied_by_the_fft_layer_clear():
    # I6 R1 M1 follow-up: wave.fft.clear_caches() (a session's close) empties the imager's band-operator LRU too
    from optray.wave.fft import clear_caches

    imager._band_operator(64, 48, 0.01, 0.012)
    assert imager._band_cache_bytes() > 0
    clear_caches()
    assert imager._band_cache_bytes() == 0 and not imager._BAND_CACHE


def test_4f_image_without_a_grid_pitch_shows_the_whole_mask(monkeypatch):
    # W7 wave L1: a 4f mask wider than grid.n samples kept its native pitch |m|·d and was centre-cropped to grid.n
    # (a quarter of the area). Like the build path's _tier, the pitch now coarsens so the whole mask fits, on both
    # tiers; the area resample keeps the image power.
    monkeypatch.setattr(imager, "_resample", _REAL_RESOLVERS[1])
    mask = _grating(k=32, n=N)  # 64 samples, 32 periods, over L
    grid = GridSpec(n=N // 2, preview_n=N // 4, auto_promote=False)  # no pitch: 32 samples for a 64-sample mask
    accs = _drain(imager.image_mask(_system_4f(), FakeGlass(), _kohler(emitter=0.6), mask, 3 * F, grid, None))
    preview, final = accs[0], accs[-1]
    assert F4_CALLS and not FakePipeline.built
    window = L  # |m| = 1: the image window is the mask window
    assert final.dx_mm * grid.n == pytest.approx(window) and final.dy_mm * grid.n == pytest.approx(window)
    assert preview.dx_mm * grid.preview_n == pytest.approx(window)
    (pts,) = imager.abbe_points(_kohler(emitter=0.6), (L, L))
    native = _reverse(
        fake_fourier4f(
            mask.t,
            L / N,
            L / N,
            f1_mm=F,
            f2_mm=F,
            stop_radius_mm=RHO,
            wl_um=WL,
            source_points=-pts.nu,
            weights=pts.weight,
        )
    )
    p_native = native.sum() * (L / N) ** 2
    # nothing cropped: the centred 2:1 area resample of an even grid loses only half an edge column per axis
    # (1/(2·64) each); the old centre crop kept about a quarter
    assert final.image().sum() * final.dx_mm * final.dy_mm == pytest.approx(p_native, rel=2.0 / N)


def test_4f_image_with_a_mask_that_fits_keeps_the_native_pitch():
    # W7 wave L1: a mask of at most grid.n samples keeps |m|·d, so the full tier is unchanged
    accs = _drain(
        imager.image_mask(
            _system_4f(), FakeGlass(), _kohler(emitter=0.6), _grating(), 3 * F, GridSpec(n=N, preview_n=N // 2), None
        )
    )
    assert accs[-1].dx_mm == pytest.approx(L / N) and accs[0].dx_mm == pytest.approx(2 * L / N)
