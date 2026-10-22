"""AC-15 (plan l.801): cutoff frequency of a paraxial 4f telecentric system.

Layout (K2, R3): PARAXIAL f1 = f2 = 100 mm, STOP of radius rho = 1 mm in the shared Fourier plane
(NA = rho / f = 0.01), m = -1, space invariant. The mask sits in the front focal plane of lens 1,
so with D19 (s = 0 at SURF 1) the mask is at s = -f1 and the image at s = f1 + 2 f2.

- Coherent (lambda = 0.5 um, f_c = NA / lambda = 20 lp/mm, k_c = 50 in the L = 2.5 mm window):
  amplitude gratings t = 0.5 + 0.5 cos from ``grating_mask`` at k in {48, 49, 51, 52}. Michelson
  contrast >= 0.9 below the cutoff and <= 0.02 above it, which fixes f_c to +-2 % (pass +-5 %).
  Full-pipeline cross-check: k = 48 on a non-periodic 2048^2 window, central 48 periods, contrast
  within 0.02 of the periodic Fourier-4f path.
- Incoherent (LED Koehler, f_cond 100 mm, emitter 2.4 mm -> NA_ill 0.012, sigma = 1.2): weak gratings
  t = 1 + 0.05 cos, k = 10..90, N_x = 256. T(nu) = contrast / 0.1 against a Hopkins weak-object TCC
  oracle integrated inside this file (max |dT| <= 0.02); the diffraction-limited MTF fit gives
  f_c = 2 NA / lambda = 40 lp/mm +-5 %. The Abbe sum must use the full 1/L source lattice; the emitter is a
  RECTANGLE (USER DECISION 2026-10-22, as sources.led.make_patches), so the source is the square of half side
  sigma NA / lambda = 24 lp/mm: 121^2 = 14,641 points with the rim. A 2D 256^2 run on a crossed grating
  (3/L lattice, 41^2 = 1,681 points) must agree with the 1D y-invariant reduction.
- The whole AC-15 computation takes <= 30 s.

Constants: ``tests/data/ac_constants.toml`` tables ``[ac15]``, ``[ac15.coherent]``,
``[ac15.incoherent]`` and ``[ac15.cost]``. Images are assumed to be sampled on the ``GridSpec``
passed to ``image_mask`` (same convention as AC-14), with y along axis 0.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LedSource, Mask, PlaneWaveSource, Spectrum
from optray.contracts.wave_types import GridSpec
from optray.contracts.zmx_types import Aperture, build_system, make_surface, paraxial_surface

_DATA = Path(__file__).resolve().parents[1] / "data"
with (_DATA / "ac_constants.toml").open("rb") as _fh:
    C = tomllib.load(_fh)["ac15"]  # [ac15]
COH = C["coherent"]  # [ac15.coherent]
INC = C["incoherent"]  # [ac15.incoherent]
COST = C["cost"]  # [ac15.cost]

pytestmark = [pytest.mark.ac("AC-15"), pytest.mark.slow]

_L_MM = C["window_mm"]
_OUT_S_MM = C["f1_mm"] + 2.0 * C["f2_mm"]  # image plane: back focal plane of lens 2 (D19)
_K_BELOW = [k for k in COH["k_set"] if k < COH["k_cutoff"]]
_K_ABOVE = [k for k in COH["k_set"] if k > COH["k_cutoff"]]
_WEAK_MOD = INC["contrast_normalizer"] / 2.0  # t = 1 + 0.05 cos -> image contrast 0.1 T(nu)
_STAT_DIVISOR = 3  # [ac15.cost] stationarity check uses the 3/L source lattice (window L / 3)

_ELAPSED: dict[str, float] = {}  # seconds per AC-15 computation, summed by the runtime test


def _entry(name: str):
    import importlib

    module, attr = ENTRYPOINTS[name].split(":")
    return getattr(importlib.import_module(module), attr)


def _na() -> float:
    return C["stop_radius_mm"] / C["f1_mm"]


def _system_4f(wl_um: float):
    """Object (mask) -f1-> PARAXIAL f1 -f1-> STOP (rho) -f2-> PARAXIAL f2 -f2-> image."""
    f1, f2, rho = C["f1_mm"], C["f2_mm"], C["stop_radius_mm"]
    stop = make_surface(
        2,
        thickness=f2,
        apertures=(Aperture("circ", 0.0, rho, rho, 0.0, 0.0, False),),
        semi_diameter=rho,
        semi_diameter_auto=False,
        is_stop=True,
    )
    return build_system(
        [
            make_surface(0, thickness=f1),
            paraxial_surface(1, f1, f1),
            stop,
            paraxial_surface(3, f2, f2),
            make_surface(4),
        ],
        name="ac15_4f_telecentric",
        wavelengths_um=(wl_um,),
    )


def _grid(n: int, dx_mm: float, pad: int) -> GridSpec:
    return GridSpec(n=n, preview_n=n, n_max=n, auto_promote=False, dx_mm=dx_mm, dy_mm=dx_mm, pad=pad)


def _run_image(system, glass, source, mask: Mask, grid: GridSpec) -> tuple[np.ndarray, int]:
    """Drain ``image_mask``; return the final intensity (y along axis 0) and the Abbe point count."""
    last = None
    for acc in _entry("image_mask")(system, glass, source, mask, _OUT_S_MM, grid, None):
        last = acc
    assert last is not None, "image_mask yielded no accumulator"
    assert last.n_done == last.n_total, "image_mask stopped before summing every Abbe point"
    assert not last.is_preview, "final accumulator is still a preview"
    img = np.asarray(last.image(), dtype=np.float64)
    assert img.ndim == 2 and img.shape[1] == grid.n, f"image shape {img.shape} is not on the {grid.n}-wide grid"
    assert np.all(np.isfinite(img))
    return img, last.n_total


def _michelson(profile: np.ndarray) -> float:
    return float((profile.max() - profile.min()) / (profile.max() + profile.min()))


def _transfer_x(img: np.ndarray, k: int) -> float:
    """T(nu) of a weak grating with k periods across the image width (fundamental Fourier contrast)."""
    spec = np.fft.fft2(img)
    return float(2.0 * abs(spec[0, k]) / abs(spec[0, 0]) / INC["contrast_normalizer"])


def _transfer_y(img: np.ndarray, k: int) -> float:
    spec = np.fft.fft2(img)
    return float(2.0 * abs(spec[k, 0]) / abs(spec[0, 0]) / INC["contrast_normalizer"])


def _koehler_led() -> LedSource:
    # [ac15.incoherent] emitter_mm, kohler_f_mm, lambda_um; distance synced with the object distance (D12)
    return LedSource(
        emitter_mm=(INC["emitter_mm"], INC["emitter_mm"]),
        spectrum=Spectrum(center_um=INC["lambda_um"], fwhm_um=0.0),
        pattern="lambertian",
        pattern_param=1.0,
        distance_mm=C["f1_mm"],
        illumination="kohler",
        f_condenser_mm=INC["kohler_f_mm"],
    )


def _weak_mask(window_mm: float, n: int, k: int, crossed: bool = False) -> Mask:
    """Periodic weak grating t = (1 + 0.05 cos x [+ 0.05 cos y]) / max, k periods in the window."""
    dx = window_mm / n
    ax = (np.arange(n) - n // 2) * dx
    xx, yy = np.meshgrid(ax, ax)
    nu = k / window_mm
    t = 1.0 + _WEAK_MOD * np.cos(2 * np.pi * nu * xx)
    if crossed:
        t = t + _WEAK_MOD * np.cos(2 * np.pi * nu * yy)
    return Mask(t=t / t.max(), dx_mm=dx, dy_mm=dx, periodic=True, name=f"ac15-weak-k{k}")


def _lattice_count(half_side_over_spacing: float, strict: bool) -> int:
    """Number of square-lattice points (unit spacing) inside a square of the given half side (rectangular emitter)."""
    m = int(np.ceil(half_side_over_spacing))
    i = np.arange(-m, m + 1)
    lim = half_side_over_spacing
    per_axis = np.count_nonzero(np.abs(i) < lim if strict else np.abs(i) <= lim)
    return int(per_axis * per_axis)


def _hopkins_weak_object_T(nu_lpmm: np.ndarray, pupil_radius: float, source_radius: float) -> np.ndarray:
    """Independent oracle: Hopkins weak-object transfer T(nu) = TCC(nu, 0) / TCC(0, 0).

    TCC(nu, 0) = integral of S(s) P(s) P(s + nu x) d^2s with a uniform circular pupil P (radius
    NA / lambda) and a uniform SQUARE source S (half side sigma NA / lambda; rectangular emitter, USER
    DECISION 2026-10-22), all in lp/mm. Each s_y row is the intersection of three s_x intervals, so only
    s_y is integrated numerically. For sigma >= 1 the square covers the whole pupil, so the shape does not
    matter there and T is the incoherent OTF (checked below).
    """
    rows = 20000
    sy = (np.arange(rows) + 0.5) / rows * 2 * pupil_radius - pupil_radius
    dsy = 2 * pupil_radius / rows
    a = np.sqrt(np.maximum(pupil_radius**2 - sy**2, 0.0))
    b = np.where(np.abs(sy) <= source_radius, source_radius, 0.0)  # square source: full width on every row
    den = np.sum(np.clip(np.minimum(a, b) - np.maximum(-a, -b), 0.0, None)) * dsy
    out = []
    for nu in np.atleast_1d(nu_lpmm):
        lo = np.maximum.reduce([-a, -nu - a, -b])
        hi = np.minimum.reduce([a, -nu + a, b])
        out.append(np.sum(np.clip(hi - lo, 0.0, None)) * dsy / den)
    return np.asarray(out)


def _diffraction_mtf(v: np.ndarray) -> np.ndarray:
    v = np.clip(np.abs(v), 0.0, 1.0)
    return (2 / np.pi) * (np.arccos(v) - v * np.sqrt(1 - v * v))


def _check_constants() -> None:
    """The frozen constants must describe one consistent 4f geometry."""
    na = _na()
    assert na == pytest.approx(C["na"], rel=1e-12)
    assert COH["cutoff_lpmm"] == pytest.approx(na / (COH["lambda_um"] * 1e-3), rel=1e-12)
    assert COH["k_cutoff"] == pytest.approx(COH["cutoff_lpmm"] * _L_MM, rel=1e-12)
    assert INC["cutoff_lpmm"] == pytest.approx(2 * na / (INC["lambda_um"] * 1e-3), rel=1e-12)
    assert INC["na_ill"] == pytest.approx(INC["emitter_mm"] / 2 / INC["kohler_f_mm"], rel=1e-12)
    assert INC["sigma"] == pytest.approx(INC["na_ill"] / na, rel=1e-12)
    assert COST["source_spacing_lpmm"] == pytest.approx(1 / _L_MM, rel=1e-12)
    assert COST["source_disc_radius_lpmm"] == pytest.approx(INC["sigma"] * na / (INC["lambda_um"] * 1e-3), rel=1e-12)
    assert COST["source_half_side_lpmm"] == pytest.approx(INC["sigma"] * na / (INC["lambda_um"] * 1e-3), rel=1e-12)
    assert min(COH["k_set"]) >= COH["min_periods"]
    nu = np.asarray(INC["k_set"]) / _L_MM
    assert INC["freq_range_lpmm"][0] <= nu.min() and nu.max() <= INC["freq_range_lpmm"][1]


# --- module fixtures (each computation timed for the 30 s budget) -------------------


@pytest.fixture(scope="module")
def glass():
    _check_constants()
    return _entry("default_glass_provider")()


@pytest.fixture(scope="module")
def coherent_contrast(glass) -> dict[int, float]:
    """Michelson contrast of the periodic Fourier-4f image for every k in [ac15.coherent] k_set."""
    import time

    system = _system_4f(COH["lambda_um"])
    t0 = time.perf_counter()
    out: dict[int, float] = {}
    for k in COH["k_set"]:
        mask = _entry("grating_mask")(k / _L_MM, k, "sin_amp")
        # precondition: periodic t = 0.5 + 0.5 cos with exactly k periods in the L window
        nx = mask.t.shape[1]
        assert mask.periodic
        assert nx * mask.dx_mm == pytest.approx(_L_MM, rel=1e-9)
        spec = np.fft.fft(np.asarray(mask.t).real.mean(axis=0)) / nx
        assert abs(spec[0]) == pytest.approx(0.5, abs=1e-6)
        assert abs(spec[k]) == pytest.approx(0.25, abs=1e-6)
        source = PlaneWaveSource(wl_um=COH["lambda_um"], diameter_mm=_L_MM * np.sqrt(2.0))  # lights the whole cell
        img, _ = _run_image(system, glass, source, mask, _grid(nx, mask.dx_mm, pad=1))
        out[k] = _michelson(img.mean(axis=0))
    _ELAPSED["coherent_periodic"] = time.perf_counter() - t0
    return out


@pytest.fixture(scope="module")
def full_path_contrast(glass) -> float:
    """k = 48 through the surface-by-surface pipeline on a non-periodic 2048^2 window."""
    import time

    n, k = COH["full_path_n"], COH["full_path_k"]
    dx = _L_MM / COST["n_x"]  # same sampling as the periodic N_x = 256 path -> window 8 L
    nu = k / _L_MM
    ax = (np.arange(n) - n // 2) * dx
    t = np.broadcast_to(0.5 + 0.5 * np.cos(2 * np.pi * nu * ax), (n, n)).copy()
    mask = Mask(t=t, dx_mm=dx, dy_mm=dx, periodic=False, name="ac15-full-path-k48")
    source = PlaneWaveSource(wl_um=COH["lambda_um"], diameter_mm=n * dx)
    t0 = time.perf_counter()
    img, _ = _run_image(_system_4f(COH["lambda_um"]), glass, source, mask, _grid(n, dx, pad=2))
    _ELAPSED["full_path"] = time.perf_counter() - t0
    assert img.shape == (n, n)
    half = int(round(COH["full_path_center_periods"] / nu / dx)) // 2  # central 48 periods
    c = n // 2
    return _michelson(img[c - half : c + half, c - half : c + half].mean(axis=0))


@pytest.fixture(scope="module")
def incoherent_case(glass) -> dict[str, object]:
    """Measured T(nu) and Abbe point counts for every k in [ac15.incoherent] k_set (1D, N_x = 256)."""
    import time

    system = _system_4f(INC["lambda_um"])
    n = COST["n_x"]
    t0 = time.perf_counter()
    measured, n_points = {}, {}
    for k in INC["k_set"]:
        mask = _weak_mask(_L_MM, n, k)
        img, n_points[k] = _run_image(system, glass, _koehler_led(), mask, _grid(n, mask.dx_mm, pad=1))
        measured[k] = _transfer_x(img, k)
    _ELAPSED["incoherent_1d"] = time.perf_counter() - t0
    return {"T": measured, "n_points": n_points}


@pytest.fixture(scope="module")
def hopkins_oracle() -> dict[int, float]:
    import time

    t0 = time.perf_counter()
    lam_mm = INC["lambda_um"] * 1e-3
    nu = np.asarray(INC["k_set"]) / _L_MM
    t = _hopkins_weak_object_T(nu, _na() / lam_mm, INC["sigma"] * _na() / lam_mm)
    _ELAPSED["hopkins_oracle"] = time.perf_counter() - t0
    return dict(zip(INC["k_set"], t.tolist(), strict=True))


@pytest.fixture(scope="module")
def stationarity_case(glass) -> dict[str, float]:
    """1D (y-invariant) vs 2D (crossed) weak grating on the L / 3 window -> 3/L source lattice."""
    import time

    window = _L_MM / _STAT_DIVISOR
    # the L / 3 window puts the Abbe lattice at 3/L spacing: 1,681 points in the square source ([ac15.cost])
    assert (
        _lattice_count(COST["source_half_side_lpmm"] * window, strict=False)
        == COST["stationarity_source_points_square"]
    )
    k_full = next(k for k in INC["k_set"] if k % _STAT_DIVISOR == 0)
    k = k_full // _STAT_DIVISOR  # same frequency k_full / L, k periods in the window
    n = COST["stationarity_n"]
    system = _system_4f(INC["lambda_um"])
    t0 = time.perf_counter()
    img_1d, _ = _run_image(system, glass, _koehler_led(), _weak_mask(window, n, k), _grid(n, window / n, pad=1))
    img_2d, _ = _run_image(
        system, glass, _koehler_led(), _weak_mask(window, n, k, crossed=True), _grid(n, window / n, pad=1)
    )
    _ELAPSED["stationarity_2d"] = time.perf_counter() - t0
    assert img_2d.shape == (n, n)
    return {"T_1d": _transfer_x(img_1d, k), "T_2d_x": _transfer_x(img_2d, k), "T_2d_y": _transfer_y(img_2d, k)}


# --- coherent -----------------------------------------------------------------------


@pytest.mark.parametrize("k", _K_BELOW)
def test_coherent_grating_below_cutoff_keeps_contrast(coherent_contrast, k):
    assert coherent_contrast[k] >= COH["min_contrast_below"]  # [ac15.coherent] min_contrast_below


@pytest.mark.parametrize("k", _K_ABOVE)
def test_coherent_grating_above_cutoff_loses_contrast(coherent_contrast, k):
    assert coherent_contrast[k] <= COH["max_contrast_above"]  # [ac15.coherent] max_contrast_above


def test_coherent_contrast_step_brackets_cutoff_na_over_lambda(coherent_contrast):
    passed = [k for k, c in coherent_contrast.items() if c >= COH["min_contrast_below"]]
    stopped = [k for k, c in coherent_contrast.items() if c <= COH["max_contrast_above"]]
    assert passed and stopped
    k_pass, k_stop = max(passed), min(stopped)
    assert k_pass < k_stop, "contrast must step down once, from pass to stop"
    fc_est = 0.5 * (k_pass + k_stop) / _L_MM
    half_width = 0.5 * (k_stop - k_pass) / _L_MM
    assert half_width / COH["cutoff_lpmm"] <= COH["cutoff_resolution_rel"]  # +-2 % resolution
    assert fc_est == pytest.approx(COH["cutoff_lpmm"], rel=C["tol_rel_cutoff_pass"])  # +-5 % pass


def test_full_pipeline_contrast_matches_periodic_fourier_path_at_k48(coherent_contrast, full_path_contrast):
    k = COH["full_path_k"]
    assert abs(full_path_contrast - coherent_contrast[k]) <= COH["tol_full_path_contrast"]


# --- incoherent ---------------------------------------------------------------------


def test_hopkins_oracle_equals_incoherent_mtf_for_sigma_at_least_one(hopkins_oracle):
    # oracle self-check (plan: sigma >= 1 with a circular pupil -> incoherent OTF); 1e-3 is quadrature accuracy
    nu = np.asarray(list(hopkins_oracle)) / _L_MM
    expected = _diffraction_mtf(nu / INC["cutoff_lpmm"])
    np.testing.assert_allclose(np.asarray(list(hopkins_oracle.values())), expected, atol=1e-3)


def test_incoherent_transfer_matches_hopkins_tcc(incoherent_case, hopkins_oracle):
    measured = incoherent_case["T"]
    err = {k: abs(measured[k] - hopkins_oracle[k]) for k in INC["k_set"]}
    assert max(err.values()) <= INC["tol_abs_tcc"], err  # [ac15.incoherent] tol_abs_tcc


def test_incoherent_mtf_fit_gives_cutoff_two_na_over_lambda(incoherent_case):
    from scipy.optimize import minimize_scalar

    ks = INC["k_set"]
    nu = np.asarray(ks) / _L_MM
    t = np.asarray([incoherent_case["T"][k] for k in ks])
    fc0 = INC["cutoff_lpmm"]
    fit = minimize_scalar(
        lambda fc: float(np.sum((t - _diffraction_mtf(nu / fc)) ** 2)),
        bounds=(0.5 * fc0, 1.5 * fc0),
        method="bounded",
        options={"xatol": 1e-6},
    )
    assert fit.success
    assert fit.x == pytest.approx(fc0, rel=INC["tol_rel_cutoff"])  # [ac15.incoherent] tol_rel_cutoff


def _source_lattice_bounds() -> tuple[int, int]:
    """(points strictly inside, points inside or on) the square of half side sigma NA / lambda on the 1/L lattice:
    119^2 = 14,161 and 121^2 = 14,641 (n_source_points) for the [ac15.cost] half side of 60 lattice steps."""
    half_over_spacing = COST["source_half_side_lpmm"] / COST["source_spacing_lpmm"]
    bounds = _lattice_count(half_over_spacing, strict=True), _lattice_count(half_over_spacing, strict=False)
    assert bounds[1] == COST["n_source_points"]
    return bounds


def test_incoherent_abbe_sum_uses_the_full_one_over_L_source_lattice(incoherent_case):
    # [ac15.cost] source_spacing 1/L, square half side sigma NA / lambda: at least the 14,161 strictly inside
    min_points, _ = _source_lattice_bounds()
    assert min(incoherent_case["n_points"].values()) >= min_points


def test_incoherent_abbe_sum_uses_no_points_beyond_the_source_square(incoherent_case):
    # Upper bound: no finer lattice and no points outside the sigma NA / lambda square (at most the 14,641 with the rim)
    _, max_points = _source_lattice_bounds()
    assert max(incoherent_case["n_points"].values()) <= max_points


def test_2d_crossed_grating_matches_1d_reduction_in_x(stationarity_case):
    assert abs(stationarity_case["T_2d_x"] - stationarity_case["T_1d"]) <= INC["tol_abs_tcc"]


def test_2d_crossed_grating_transfer_is_the_same_in_x_and_y(stationarity_case):
    assert abs(stationarity_case["T_2d_y"] - stationarity_case["T_2d_x"]) <= INC["tol_abs_tcc"]


# --- runtime ------------------------------------------------------------------------


@pytest.mark.perf
def test_whole_ac15_computation_finishes_within_budget(
    coherent_contrast, full_path_contrast, incoherent_case, hopkins_oracle, stationarity_case
):
    expected = {"coherent_periodic", "full_path", "incoherent_1d", "hopkins_oracle", "stationarity_2d"}
    assert set(_ELAPSED) == expected
    assert sum(_ELAPSED.values()) <= C["max_test_s"], _ELAPSED  # [ac15] max_test_s
