"""AC-14 (plan l.800): 2f-2f mask imaging gives m = -1, inverted in x and y.

(1) PARAXIAL f = 100, mask at -200, image at +200, asymmetric "F" of 2 mm: m = -1 within 1 %.
(2) LA1131 at the conjugate that ``conjugate()`` (H, H') reports as m = -1, 1 mm mask, same tolerance.

Constants: ``tests/data/ac_constants.toml`` table ``[ac14]``. Magnification is measured from the
intensity centroid (and second moments) of the image against the mask; the F is deliberately
placed off-centre so a sign error in either axis changes the centroid.
"""

from __future__ import annotations

import importlib
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LedSource, Mask, Spectrum
from optray.contracts.wave_types import GridSpec
from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface

_DATA = Path(__file__).resolve().parents[1] / "data"
with (_DATA / "ac_constants.toml").open("rb") as _fh:
    C = tomllib.load(_fh)["ac14"]  # [ac14]

_WL_UM = 0.55
_GLYPH_SHIFT = (0.25, -0.2)  # F bounding-box centre offset, in units of the mask size
_N = 256
_PIXELS_PER_MASK = 100  # dx = mask_size / 100
# Orientation check: correlation of the image with the 180-degree-rotated mask. Thresholds are
# setup choices (not AC tolerances): the paraxial lens is aberration-free, the real LA1131 blurs more.
_MIN_CORR_PARAXIAL = 0.9
_MIN_CORR_LA1131 = 0.8


def _entry(name: str):
    module, attr = ENTRYPOINTS[name].split(":")
    return getattr(importlib.import_module(module), attr)


def _f_mask(size_mm: float) -> Mask:
    """Asymmetric 'F' (height = size_mm), shifted off-centre; amplitude 1 inside, 0 outside."""
    dx = size_mm / _PIXELS_PER_MASK
    ax = (np.arange(_N) - _N // 2) * dx
    x, y = np.meshgrid(ax, ax)  # row index = y
    cx, cy = _GLYPH_SHIFT[0] * size_mm, _GLYPH_SHIFT[1] * size_mm
    u = (x - cx) / size_mm  # glyph coordinates: u in [-0.35, 0.35], v in [-0.5, 0.5]
    v = (y - cy) / size_mm
    stem = (-0.35 <= u) & (u <= -0.15) & (np.abs(v) <= 0.5)
    top = (-0.35 <= u) & (u <= 0.35) & (0.3 <= v) & (v <= 0.5)
    middle = (-0.35 <= u) & (u <= 0.2) & (-0.05 <= v) & (v <= 0.15)
    t = (stem | top | middle).astype(np.float64)
    return Mask(t=t, dx_mm=dx, dy_mm=dx, periodic=False, name="F")


def _coords(n: int, dx: float) -> np.ndarray:
    return (np.arange(n) - n // 2) * dx


def _centroid(img: np.ndarray, dx: float) -> tuple[float, float]:
    w = np.asarray(img, dtype=np.float64)
    ax = _coords(w.shape[0], dx)
    total = w.sum()
    return float((w.sum(axis=0) * ax).sum() / total), float((w.sum(axis=1) * ax).sum() / total)


def _rms_width(img: np.ndarray, dx: float) -> tuple[float, float]:
    w = np.asarray(img, dtype=np.float64)
    ax = _coords(w.shape[0], dx)
    cx, cy = _centroid(w, dx)
    px, py = w.sum(axis=0) / w.sum(), w.sum(axis=1) / w.sum()
    return float(np.sqrt((px * (ax - cx) ** 2).sum())), float(np.sqrt((py * (ax - cy) ** 2).sum()))


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def _paraxial_2f2f():
    f, s_obj = C["f_mm"], C["mask_s_mm"]
    return build_system(
        [
            make_surface(0, thickness=-s_obj),
            paraxial_surface(1, f, C["image_s_mm"]),
            make_surface(2),
        ],
        name="ac14_paraxial",
        wavelengths_um=(_WL_UM,),
    )


def _led_over_mask(distance_mm: float) -> LedSource:
    """Small incoherent-ish emitter lighting the mask (direct illumination, mask at the object plane)."""
    return LedSource(
        emitter_mm=(0.1, 0.1),
        spectrum=Spectrum(center_um=_WL_UM, fwhm_um=0.0),
        pattern="lambertian",
        pattern_param=1.0,
        distance_mm=distance_mm,
    )


def _run_image(system, mask: Mask, distance_mm: float, out_s_mm: float) -> np.ndarray:
    glass = _entry("default_glass_provider")()
    grid = GridSpec(n=_N, auto_promote=False, dx_mm=mask.dx_mm, dy_mm=mask.dy_mm)
    last = None
    for acc in _entry("image_mask")(system, glass, _led_over_mask(distance_mm), mask, out_s_mm, grid, None):
        last = acc
    assert last is not None, "image_mask yielded no accumulator"
    return np.asarray(last.image(), dtype=np.float64)


def _la1131_conjugate():
    """(system, glass, s_obj, s_img, m) for the LA1131 conjugate where conjugate() reports m = -1."""
    from scipy.optimize import brentq

    result = _entry("load_zmx")(_DATA / "zmx" / "LA1131.zmx")
    assert result.ok, result.message
    system = result.system
    glass = _entry("default_glass_provider")()
    conj = _entry("conjugate")

    def m_plus_one(s_obj: float) -> float:
        return conj(system, _WL_UM, glass, s_obj)[1] + 1.0

    s_obj = brentq(m_plus_one, -800.0, -80.0, xtol=1e-9)
    s_img, m = conj(system, _WL_UM, glass, s_obj)
    return system, s_obj, s_img, m


@pytest.fixture(scope="module")
def paraxial_case():
    system = _paraxial_2f2f()
    mask = _f_mask(C["mask_size_mm"])
    img = _run_image(system, mask, -C["mask_s_mm"], C["image_s_mm"])
    return mask, img


@pytest.fixture(scope="module")
def la1131_case():
    system, s_obj, s_img, m = _la1131_conjugate()
    mask = _f_mask(C["la1131_mask_size_mm"])
    img = _run_image(system, mask, -s_obj, s_img)
    return mask, img, m


@pytest.mark.ac("AC-14")
@pytest.mark.wip
def test_paraxial_conjugate_puts_image_at_configured_plane_with_unit_inverted_magnification():
    system = _paraxial_2f2f()
    s_img, m = _entry("conjugate")(system, _WL_UM, _entry("default_glass_provider")(), C["mask_s_mm"])
    assert s_img == pytest.approx(C["image_s_mm"], rel=1e-9)
    assert m == pytest.approx(C["magnification"], rel=1e-9)


@pytest.mark.ac("AC-14")
@pytest.mark.wip
def test_paraxial_image_x_magnification_is_minus_one_within_tolerance(paraxial_case):
    mask, img = paraxial_case
    mx = _centroid(img, mask.dx_mm)[0] / _centroid(mask.t, mask.dx_mm)[0]
    assert mx == pytest.approx(C["magnification"], rel=C["tol_rel"])


@pytest.mark.ac("AC-14")
@pytest.mark.wip
def test_paraxial_image_y_magnification_is_minus_one_within_tolerance(paraxial_case):
    mask, img = paraxial_case
    my = _centroid(img, mask.dx_mm)[1] / _centroid(mask.t, mask.dx_mm)[1]
    assert my == pytest.approx(C["magnification"], rel=C["tol_rel"])


@pytest.mark.ac("AC-14")
@pytest.mark.wip
def test_paraxial_image_size_matches_mask_size_within_tolerance(paraxial_case):
    mask, img = paraxial_case
    wx_i, wy_i = _rms_width(img, mask.dx_mm)
    wx_m, wy_m = _rms_width(mask.t, mask.dx_mm)
    assert wx_i / wx_m == pytest.approx(abs(C["magnification"]), rel=C["tol_rel"])
    assert wy_i / wy_m == pytest.approx(abs(C["magnification"]), rel=C["tol_rel"])


@pytest.mark.ac("AC-14")
@pytest.mark.wip
def test_paraxial_image_matches_mask_rotated_by_180_degrees_better_than_any_other_orientation(paraxial_case):
    mask, img = paraxial_case
    t = mask.t
    rotated = _corr(img, t[::-1, ::-1])
    others = [_corr(img, t), _corr(img, t[::-1, :]), _corr(img, t[:, ::-1])]
    assert rotated > _MIN_CORR_PARAXIAL
    assert rotated > max(others)


@pytest.mark.ac("AC-14")
@pytest.mark.wip
def test_la1131_conjugate_reports_unit_inverted_magnification_at_found_plane():
    _, s_obj, s_img, m = _la1131_conjugate()
    assert m == pytest.approx(C["magnification"], abs=1e-9)
    assert s_obj < 0.0 < s_img


@pytest.mark.ac("AC-14")
@pytest.mark.wip
def test_la1131_image_x_magnification_matches_conjugate_prediction(la1131_case):
    mask, img, m_pred = la1131_case
    mx = _centroid(img, mask.dx_mm)[0] / _centroid(mask.t, mask.dx_mm)[0]
    assert mx == pytest.approx(m_pred, rel=C["tol_rel"])


@pytest.mark.ac("AC-14")
@pytest.mark.wip
def test_la1131_image_y_magnification_matches_conjugate_prediction(la1131_case):
    mask, img, m_pred = la1131_case
    my = _centroid(img, mask.dx_mm)[1] / _centroid(mask.t, mask.dx_mm)[1]
    assert my == pytest.approx(m_pred, rel=C["tol_rel"])


@pytest.mark.ac("AC-14")
@pytest.mark.wip
def test_la1131_image_matches_mask_rotated_by_180_degrees_better_than_any_other_orientation(la1131_case):
    mask, img, _ = la1131_case
    t = mask.t
    rotated = _corr(img, t[::-1, ::-1])
    others = [_corr(img, t), _corr(img, t[::-1, :]), _corr(img, t[:, ::-1])]
    assert rotated > _MIN_CORR_LA1131
    assert rotated > max(others)


@pytest.mark.ac("AC-14")
@pytest.mark.wip
def test_la1131_image_size_matches_mask_size_independently_of_conjugate_prediction(la1131_case):
    # size ratio |m| = 1 measured on the image, independent of the conjugate() value used to place it
    mask, img, _ = la1131_case
    wx_i, wy_i = _rms_width(img, mask.dx_mm)
    wx_m, wy_m = _rms_width(mask.t, mask.dx_mm)
    assert wx_i / wx_m == pytest.approx(abs(C["magnification"]), rel=C["tol_rel"])
    assert wy_i / wy_m == pytest.approx(abs(C["magnification"]), rel=C["tol_rel"])
