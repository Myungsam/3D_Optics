"""AC-13: LED coherent limit and the defocus + STOP ``J_eff`` check (plan §5 AC-13, l.799).

The code under test is ``ENTRYPOINTS["led_section"]`` (``LedSectionFn``: isoplanatic convolution
``[emitter mapped by J_eff] ⊗ |U0|²``, M5 A6/RC-5). Every reference is built inside this file:

- Coherent limit: the laser reference is the analytic Gaussian beam (waist ``λ/(πθ)`` at the
  emitter) carried by the ABCD matrix of the PARAXIAL system; the 256-point cross-check sums the
  analytic beams of the individual emitter points.
- ``test_led_defocus_stop``: an independent geometric ray oracle (emitter points × stop pupil,
  ≥ 10⁶ rays, histogram). The plan's diffraction blur (≈ 50 µm) is ≪ the 1.33 mm geometric
  blur, so geometry is the reference (RC-5, §10.4 #1).

Intensities are compared as power-normalised images: ``‖a/Σa − b/Σb‖₂ / ‖b/Σb‖₂`` (the
definition used for the plan's 22.7 % in ``scratchpad/aeff.py``). Array rows are y, columns x,
and pixel i sits at ``(i − n//2)·dx`` (centred like ``Field.u``).

Values come from ``tests/data/ac_constants.toml`` ``[ac13.coherent_limit]`` and
``[ac13.defocus_stop]``. The coherent-limit emitter distance and observation plane are not frozen
there yet (the plan's literal back focal plane has ``A = 0``, so the emitter size cannot change
the result); they are requested in ``ccr/ac13-led-coherent.md`` and read strictly below.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.source_imaging_types import LedSource, Spectrum
from optray.contracts.wave_types import GridSpec
from optray.contracts.zmx_types import LensSystem, build_system, make_surface, paraxial_surface

_CONSTANTS = tomllib.loads((Path(__file__).resolve().parents[1] / "data" / "ac_constants.toml").read_text("utf-8"))
COH = _CONSTANTS["ac13"]["coherent_limit"]  # [ac13.coherent_limit]
DEF = _CONSTANTS["ac13"]["defocus_stop"]  # [ac13.defocus_stop]

pytestmark = [pytest.mark.ac("AC-13"), pytest.mark.wip]

# Numerics of the comparison, not tolerances.
_COH_N = 256  # coherent-limit grid
_COH_WINDOW_BEAM_RADII = 3.0  # window half width = |A|·s_max/2 + this many laser radii w
_DEF_N = 512  # defocus grid
_DEF_WINDOW_MARGIN = 1.2  # window half width = margin · (|A_eff|·emitter diagonal/2 + blur radius)
# Oracle histograms are compared in 16×16-pixel bins (≈ 0.19 mm): with 10⁶ rays the oracle's own
# shot noise is ≈ 0.6 % there, against ≈ 2 % at 8×8 px, which would use most of the 3 % budget.
_DEF_COMPARE_BLOCK = 16
_ORACLE_SEED = 13
_POINT_EMITTER_PER_PX = 0.1  # "point" LED for the A-only control: emitter = 0.1 px

_SECTIONS: dict[tuple, np.ndarray] = {}


# --- helpers -------------------------------------------------------------------------------------


def _load(key: str):
    import importlib

    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _frozen(table: dict, table_name: str, key: str) -> float:
    if key not in table:
        pytest.fail(f"[{table_name}].{key} is not frozen in ac_constants.toml (see ccr/ac13-led-coherent.md)")
    return float(table[key])


def _coords(n: int, d: float) -> np.ndarray:
    return (np.arange(n) - n // 2) * d


def _rel_l2(a: np.ndarray, ref: np.ndarray) -> float:
    assert a.sum() > 0 and ref.sum() > 0
    a = a / a.sum()
    ref = ref / ref.sum()
    return float(np.linalg.norm(a - ref) / np.linalg.norm(ref))


def _block(a: np.ndarray, k: int) -> np.ndarray:
    ny, nx = a.shape
    return a.reshape(ny // k, k, nx // k, k).sum(axis=(1, 3))


def _box_kernel(half_x: float, half_y: float, d: float) -> np.ndarray:
    """Uniform rectangle ``|x| ≤ half_x, |y| ≤ half_y`` with exact pixel-overlap weights, on an
    odd-sized grid so that ``fftconvolve(..., mode="same")`` keeps the centre pixel."""
    m = int(np.ceil(max(half_x, half_y) / d)) + 1
    k = np.arange(-m, m + 1) * d

    def overlap(h: float) -> np.ndarray:
        return np.clip(np.minimum(k + d / 2, h) - np.maximum(k - d / 2, -h), 0.0, None)

    return np.outer(overlap(half_y), overlap(half_x))


def _abcd(*elements: tuple[str, float]) -> np.ndarray:
    """Reduced ABCD in light order: ``("d", t)`` free space, ``("f", f)`` thin lens."""
    m = np.eye(2)
    for kind, v in elements:
        e = np.array([[1.0, v], [0.0, 1.0]]) if kind == "d" else np.array([[1.0, 0.0], [-1.0 / v, 1.0]])
        m = e @ m
    return m


def _led_section(system: LensSystem, led: LedSource, s_mm: float, grid: GridSpec) -> np.ndarray:
    key = (system, led, s_mm, grid)
    if key not in _SECTIONS:
        led_section = _load("led_section")
        glass = _load("default_glass_provider")()
        out = np.asarray(led_section(system, glass, led, s_mm, grid), dtype=np.float64)
        assert out.shape == (grid.n, grid.n)
        _SECTIONS[key] = out
    return _SECTIONS[key]


# --- coherent limit: Gaussian-pattern LED -> laser -----------------------------------------------


def _coh_geometry() -> tuple[float, float]:
    d = _frozen(COH, "ac13.coherent_limit", "led_distance_mm")
    s_obs = _frozen(COH, "ac13.coherent_limit", "observation_s_mm")
    return d, s_obs


def _coh_system() -> LensSystem:
    d, s_obs = _coh_geometry()
    return build_system(
        [
            make_surface(0, thickness=d),
            paraxial_surface(1, COH["f_mm"], s_obs),
            make_surface(2),
        ],
        name="ac13-coherent-limit",
        wavelengths_um=(COH["lambda_um"],),
    )


def _coh_led(size_mm: float) -> LedSource:
    d, _ = _coh_geometry()
    return LedSource(
        emitter_mm=(size_mm, size_mm),
        spectrum=Spectrum(center_um=COH["lambda_um"], fwhm_um=0.0),
        pattern=COH["pattern"],
        pattern_param=COH["theta_mrad"] * 1e-3,
        distance_mm=d,
    )


def _coh_beam() -> tuple[float, float]:
    """(A, w) at the observation plane for the laser of waist ``laser_w0_um`` at the emitter."""
    d, s_obs = _coh_geometry()
    (a, b), (c, dd) = _abcd(("d", d), ("f", COH["f_mm"]), ("d", s_obs))
    lam_mm = COH["lambda_um"] * 1e-3
    w0 = COH["laser_w0_um"] * 1e-3
    q_in = 1j * np.pi * w0**2 / lam_mm  # waist at the emitter
    q = (a * q_in + b) / (c * q_in + dd)
    w = float(np.sqrt(-lam_mm / (np.pi * np.imag(1.0 / q))))
    return float(a), w


def _coh_grid() -> GridSpec:
    a, w = _coh_beam()
    half = abs(a) * max(COH["emitter_sizes_mm"]) / 2 + _COH_WINDOW_BEAM_RADII * w
    dx = half / (_COH_N // 2)
    return GridSpec(n=_COH_N, dx_mm=dx, dy_mm=dx, auto_promote=False)


def _gaussian_spot(grid: GridSpec, w: float, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    x = _coords(grid.n, grid.dx_mm)
    y = _coords(grid.n, grid.dy_mm)
    return np.exp(-2.0 * ((x[None, :] - cx) ** 2 + (y[:, None] - cy) ** 2) / w**2)


def _coh_error(size_mm: float) -> float:
    grid = _coh_grid()
    _, w = _coh_beam()
    led_image = _led_section(_coh_system(), _coh_led(size_mm), _coh_geometry()[1], grid)
    return _rel_l2(led_image, _gaussian_spot(grid, w))


def test_coherent_limit_error_decreases_monotonically_with_emitter_size():
    # [ac13.coherent_limit].emitter_sizes_mm, laser_w0_um
    sizes = sorted(COH["emitter_sizes_mm"], reverse=True)
    errors = [_coh_error(s) for s in sizes]
    assert all(e_small < e_big for e_big, e_small in zip(errors, errors[1:], strict=False)), dict(
        zip(sizes, errors, strict=True)
    )


def test_coherent_limit_smallest_emitter_matches_laser():
    # [ac13.coherent_limit].max_rel_l2_at_smallest (strict "<")
    error = _coh_error(min(COH["emitter_sizes_mm"]))
    assert error < COH["max_rel_l2_at_smallest"], error


def test_coherent_limit_explicit_emitter_sum_agrees_with_convolution():
    # [ac13.coherent_limit].explicit_sum_emitter_mm, explicit_sum_points, tol_rel_l2_explicit_sum
    size = COH["explicit_sum_emitter_mm"]
    k = int(round(np.sqrt(COH["explicit_sum_points"])))
    assert k * k == COH["explicit_sum_points"]
    grid = _coh_grid()
    a, w = _coh_beam()
    # Each point of a Gaussian-pattern emitter is a coherent Gaussian beam (waist λ/(πθ)) aimed
    # along +z: its spot has the laser radius w and sits at A·x_p. Points are summed as intensities.
    pts = ((np.arange(k) + 0.5) / k - 0.5) * size
    explicit = sum(_gaussian_spot(grid, w, a * xp, a * yp) for xp in pts for yp in pts)
    led_image = _led_section(_coh_system(), _coh_led(size), _coh_geometry()[1], grid)
    assert _rel_l2(led_image, explicit) <= COH["tol_rel_l2_explicit_sum"]


# --- test_led_defocus_stop: Lambertian LED, STOP at the lens, defocused plane ---------------------


def _def_system() -> LensSystem:
    return build_system(
        [
            make_surface(0, thickness=DEF["led_to_stop_mm"]),
            paraxial_surface(
                1,
                DEF["f_mm"],
                DEF["image_distance_mm"],
                aperture_radius_mm=DEF["stop_radius_mm"],
                is_stop=True,
            ),
            make_surface(2),
        ],
        name="ac13-defocus-stop",
        wavelengths_um=(DEF["lambda_um"],),
    )


def _def_led(emitter_mm: tuple[float, float]) -> LedSource:
    return LedSource(
        emitter_mm=emitter_mm,
        spectrum=Spectrum(center_um=DEF["lambda_um"], fwhm_um=0.0),
        pattern=DEF["pattern"],
        pattern_param=float(DEF["lambertian_m"]),
        distance_mm=DEF["led_to_stop_mm"],
    )


def _def_grid() -> GridSpec:
    ex, ey = DEF["emitter_mm"]
    half = _DEF_WINDOW_MARGIN * (abs(DEF["A_eff"]) * np.hypot(ex, ey) / 2 + DEF["geometric_blur_radius_mm"])
    half = max(half, _DEF_WINDOW_MARGIN * DEF["stop_radius_mm"])  # the pupil-plane disk must fit too
    dx = float(half / (_DEF_N // 2))
    return GridSpec(n=_DEF_N, dx_mm=dx, dy_mm=dx, auto_promote=False)


def _geometric_oracle(z_mm: float, grid: GridSpec) -> np.ndarray:
    """Ray histogram at ``z_mm`` after the lens: Sobol-sampled emitter points (uniform over the
    emitter) × stop points (uniform over the stop disk), Lambertian weight ``cos^(m+3)θ``
    (``cos^m θ`` intensity × projected solid angle ``cos³θ/L²`` of a stop area element), PARAXIAL
    ray map ``t′ = t − h/f`` in slopes, then free flight. Independent of the code under test."""
    from scipy.stats import qmc

    lead = DEF["led_to_stop_mm"]
    f = DEF["f_mm"]
    rho = DEF["stop_radius_mm"]
    ex, ey = DEF["emitter_mm"]
    m = DEF["lambertian_m"]
    u = qmc.Sobol(d=4, scramble=True, seed=_ORACLE_SEED).random_base2(int(np.ceil(np.log2(DEF["oracle_rays"]))))
    assert len(u) >= DEF["oracle_rays"]
    xe = (u[:, 0] - 0.5) * ex
    ye = (u[:, 1] - 0.5) * ey
    r = rho * np.sqrt(u[:, 2])
    xs = r * np.cos(2 * np.pi * u[:, 3])
    ys = r * np.sin(2 * np.pi * u[:, 3])
    tx = (xs - xe) / lead
    ty = (ys - ye) / lead
    weight = (1.0 / np.sqrt(1.0 + tx**2 + ty**2)) ** (m + 3)
    x_obs = xs + z_mm * (tx - xs / f)
    y_obs = ys + z_mm * (ty - ys / f)
    x = _coords(grid.n, grid.dx_mm)
    y = _coords(grid.n, grid.dy_mm)
    x_edges = np.append(x - grid.dx_mm / 2, x[-1] + grid.dx_mm / 2)
    y_edges = np.append(y - grid.dy_mm / 2, y[-1] + grid.dy_mm / 2)
    hist, _, _ = np.histogram2d(y_obs, x_obs, bins=(y_edges, x_edges), weights=weight)
    return hist


def _def_compare(image: np.ndarray, oracle: np.ndarray) -> float:
    return _rel_l2(_block(image, _DEF_COMPARE_BLOCK), _block(oracle, _DEF_COMPARE_BLOCK))


def test_led_defocus_stop_j_eff_convolution_matches_geometric_oracle():
    # [ac13.defocus_stop].observation_plane_mm, oracle_rays, max_rel_l2_oracle
    grid = _def_grid()
    z = DEF["observation_plane_mm"]
    led_image = _led_section(_def_system(), _def_led(tuple(DEF["emitter_mm"])), z, grid)
    assert _def_compare(led_image, _geometric_oracle(z, grid)) <= DEF["max_rel_l2_oracle"]


def test_led_defocus_stop_a_only_control_differs_from_geometric_oracle():
    # [ac13.defocus_stop].A, min_rel_l2_control (plan value expected_control_rel_l2 = 0.227)
    # Control = the same pipeline with the emitter scaled by the ABCD A instead of J_eff: the
    # implementation's point-emitter image |U0|² convolved with the emitter magnified by |A|.
    grid = _def_grid()
    z = DEF["observation_plane_mm"]
    point = _POINT_EMITTER_PER_PX * grid.dx_mm
    psf = _led_section(_def_system(), _def_led((point, point)), z, grid)
    from scipy.signal import fftconvolve

    ex, ey = DEF["emitter_mm"]
    a = abs(DEF["A"])
    control = fftconvolve(psf, _box_kernel(a * ex / 2, a * ey / 2, grid.dx_mm), mode="same")
    assert _def_compare(control, _geometric_oracle(z, grid)) >= DEF["min_rel_l2_control"]


def test_led_defocus_stop_pupil_plane_section_is_finite():
    # [ac13.defocus_stop].pupil_image_plane_mm: J_eff -> 0 must not divide by det J
    grid = _def_grid()
    led_image = _led_section(_def_system(), _def_led(tuple(DEF["emitter_mm"])), DEF["pupil_image_plane_mm"], grid)
    assert np.all(np.isfinite(led_image))
    assert led_image.sum() > 0


def test_led_defocus_stop_pupil_plane_kernel_is_delta():
    # [ac13.defocus_stop].pupil_image_plane_mm, max_rel_l2_oracle
    # At the stop every emitter point fills the same disk, so the emitter must not blur it: the
    # section equals the oracle's sharp stop disk (a 1×1 mm emitter blur would give ≈ 25 %).
    grid = _def_grid()
    z = DEF["pupil_image_plane_mm"]
    led_image = _led_section(_def_system(), _def_led(tuple(DEF["emitter_mm"])), z, grid)
    assert _def_compare(led_image, _geometric_oracle(z, grid)) <= DEF["max_rel_l2_oracle"]
