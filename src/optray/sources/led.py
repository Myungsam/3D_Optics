"""LED source model: spectrum sampling, isoplanatic patches and the J_eff splat kernel (plan M5, A6/RC-5).

Pure helpers for ``sources/led_section``; no wave code. Units: mm, um, rad. Rows are y, columns x, and
pixel i sits at ``(i - n//2) * d`` (centred like ``Field.u``).
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

from optray.contracts.source_imaging_types import (
    LED_PATCHES_DEFAULT,
    LedPatch,
    LedSource,
    Spectrum,
)

_FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))
_SAMPLES_PER_PIXEL = 2  # kernel sample spacing in output pixels
_MAX_SAMPLES_PER_AXIS = 512


def sample_spectrum(spectrum: Spectrum) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Wavelengths (um) and weights (sum 1) of the Gaussian spectrum.

    Equal-probability quantile bins: ``wl_i = center + sigma * Phi^-1((i + 1/2) / n)``, weight ``1/n``,
    with the offsets rescaled so their rms equals ``sigma`` exactly (variance-preserving).
    ``fwhm_um == 0`` or ``n_samples == 1`` gives the single centre wavelength.
    """
    if spectrum.center_um <= 0 or spectrum.fwhm_um < 0 or spectrum.n_samples < 1:
        raise ValueError(f"invalid spectrum: {spectrum}")
    if spectrum.fwhm_um == 0 or spectrum.n_samples == 1:
        return np.array([spectrum.center_um]), np.array([1.0])
    n = spectrum.n_samples
    sigma = spectrum.fwhm_um / _FWHM_PER_SIGMA
    inv = NormalDist().inv_cdf
    z = np.array([inv((i + 0.5) / n) for i in range(n)])
    z /= math.sqrt(float(np.mean(z**2)))  # bin midpoints understate the spread at small n (~8 % at n = 9)
    wl = spectrum.center_um + sigma * z
    if wl.min() <= 0:
        raise ValueError(f"spectrum reaches non-positive wavelength: {spectrum}")
    return wl, np.full(n, 1.0 / n)


def emission_weight(led: LedSource, tan_x: NDArray[np.float64], tan_y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Relative intensity of the emission pattern toward ray slopes (tan_x, tan_y) from the axis.

    lambertian: ``cos^m(theta)``; gaussian: ``exp(-2 theta^2 / theta0^2)`` with ``theta0 = pattern_param``.

    This is the intensity pattern per unit solid angle only; the integration measure is NOT included.
    Power through a pupil-plane (tan_x, tan_y) cell also carries the projected solid angle cos^3(theta),
    so a pupil-plane sum of ``cos^m`` weights integrates as ``cos^(m+3)``. Callers that integrate apply it.
    """
    t2 = np.asarray(tan_x, dtype=np.float64) ** 2 + np.asarray(tan_y, dtype=np.float64) ** 2
    if led.pattern == "lambertian":
        return (1.0 / np.sqrt(1.0 + t2)) ** led.pattern_param
    if led.pattern == "gaussian":
        if led.pattern_param <= 0:
            raise ValueError("gaussian pattern needs a positive divergence")
        return np.exp(-2.0 * np.arctan(np.sqrt(t2)) ** 2 / led.pattern_param**2)
    raise ValueError(f"unknown emission pattern: {led.pattern!r}")


def make_patches(led: LedSource, patches: tuple[int, int] = LED_PATCHES_DEFAULT) -> list[LedPatch]:
    """Split the emitter into ``patches = (px, py)`` equal rectangles (uniform emitter => equal weights).

    ``j_eff`` is the identity placeholder; ``led_section`` replaces it with the measured Jacobian.
    Order is row-major (y outer, x inner).

    The emitter here is the full RECTANGLE ``emitter_mm``. ``imaging.imager`` (Abbe mask imaging) uses the
    inscribed ellipse instead (AC-15 σ and its Hopkins disc source). The two emitter shapes differ (I5
    review item).
    """
    px, py = patches
    if px < 1 or py < 1:
        raise ValueError(f"patch counts must be >= 1, got {patches}")
    ex, ey = led.emitter_mm
    if ex < 0 or ey < 0:
        raise ValueError(f"emitter size must be non-negative, got {led.emitter_mm}")
    cx = ((np.arange(px) + 0.5) / px - 0.5) * ex
    cy = ((np.arange(py) + 0.5) / py - 0.5) * ey
    w = 1.0 / (px * py)
    return [LedPatch((float(x), float(y)), w, np.eye(2)) for y in cy for x in cx]


def patch_size_mm(led: LedSource, patches: tuple[int, int] = LED_PATCHES_DEFAULT) -> tuple[float, float]:
    """(x, y) size of one patch."""
    return led.emitter_mm[0] / patches[0], led.emitter_mm[1] / patches[1]


def splat_kernel(
    size_mm: tuple[float, float],
    j_eff: NDArray[np.float64],
    n: int,
    dx_mm: float,
    dy_mm: float,
    *,
    return_lost: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], float]:
    """Kernel of a uniform ``size_mm`` emitter mapped forward by ``j_eff``, bilinearly splatted on an
    ``n x n`` grid centred at pixel ``n//2``. Sums to 1 (samples falling off the grid are renormalised).
    With ``return_lost=True`` returns ``(kernel, lost)``: the fraction of splatted weight that fell off
    the grid before renormalisation (0 when the kernel fits).

    No division by det J: ``j_eff -> 0`` collapses every sample onto the centre pixel (a delta).
    """
    j = np.asarray(j_eff, dtype=np.float64)
    if j.shape != (2, 2) or not np.all(np.isfinite(j)):
        raise ValueError("j_eff must be a finite 2x2 matrix")
    sx, sy = size_mm
    # mapped extent per output axis
    ext_x = abs(j[0, 0]) * sx + abs(j[0, 1]) * sy
    ext_y = abs(j[1, 0]) * sx + abs(j[1, 1]) * sy
    m = max(1, min(_MAX_SAMPLES_PER_AXIS, math.ceil(_SAMPLES_PER_PIXEL * max(ext_x / dx_mm, ext_y / dy_mm))))
    xe = ((np.arange(m) + 0.5) / m - 0.5) * sx
    ye = ((np.arange(m) + 0.5) / m - 0.5) * sy
    xg, yg = np.meshgrid(xe, ye)
    px = (j[0, 0] * xg + j[0, 1] * yg).ravel() / dx_mm + n // 2
    py = (j[1, 0] * xg + j[1, 1] * yg).ravel() / dy_mm + n // 2

    ix = np.floor(px).astype(np.int64)
    iy = np.floor(py).astype(np.int64)
    fx = px - ix
    fy = py - iy
    out = np.zeros((n, n), dtype=np.float64)
    for ox, oy, w in (
        (0, 0, (1 - fx) * (1 - fy)),
        (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy),
        (1, 1, fx * fy),
    ):
        cx = ix + ox
        cy = iy + oy
        ok = (cx >= 0) & (cx < n) & (cy >= 0) & (cy < n)
        np.add.at(out, (cy[ok], cx[ok]), w[ok])
    total = out.sum()
    if total <= 0:
        raise ValueError("kernel falls entirely outside the grid")
    kernel = out / total
    if return_lost:
        return kernel, max(0.0, 1.0 - float(total) / px.size)
    return kernel
