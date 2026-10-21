"""Image-plane analysis: contrast, MTF cutoff fit, centroid and magnification (AC-14, AC-15, AC-16).

Conventions match the imaging acceptance tests: an image lives on its ``GridSpec`` with y along axis 0
and x along axis 1, and pixel ``i`` sits at ``(i - n // 2) * d``. All functions are pure and take plain
arrays; ``field_centroid`` and ``mask_intensity`` adapt a ``Field`` / ``Mask`` contract object.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar

from optray.contracts.source_imaging_types import Mask
from optray.contracts.wave_types import Field

__all__ = [
    "coherent_cutoff_bracket",
    "contrast",
    "diffraction_mtf",
    "field_centroid",
    "mtf_cutoff_fit",
    "harmonic_contrast",
    "magnification",
    "mask_intensity",
    "michelson_contrast",
    "pixel_coords",
    "centroid",
    "rms_width",
    "transfer_value",
]


_MAG_ZERO_REL = 1e-9  # reference-centroid |c| below this fraction of the image extent counts as zero


def pixel_coords(n: int, d: float) -> NDArray[np.float64]:
    """Pixel-centre coordinates ``(i - n // 2) * d`` of an ``n``-pixel axis."""
    return (np.arange(n) - n // 2) * float(d)


def _weights(img: ArrayLike) -> NDArray[np.float64]:
    w = np.asarray(img, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError("image must be 2-D")
    return w


def michelson_contrast(profile: ArrayLike) -> float:
    """``(max - min) / (max + min)`` of a 1-D (or any) intensity profile.

    This is the contrast method of the AC-15 coherent grating test (``coherent_contrast`` in
    ``tests/ac/test_ac15_cutoff.py`` applies it to the column-mean profile of the periodic 4f image);
    the incoherent AC-15 weak-grating test uses the fundamental Fourier contrast, ``harmonic_contrast``.
    """
    p = np.asarray(profile, dtype=np.float64)
    hi, lo = float(p.max()), float(p.min())
    if hi + lo <= 0.0:
        raise ValueError("profile max + min must be positive")
    return (hi - lo) / (hi + lo)


def harmonic_contrast(img: ArrayLike, k: int, axis: int = 1) -> float:
    """Fundamental-harmonic contrast ``2 |F[k]| / |F[0]|`` of ``k`` periods across the image.

    ``axis=1`` measures a grating that varies along x (rows are averaged out), ``axis=0`` along y.
    Equals the modulation depth of ``I = I0 (1 + c cos(2 pi k x / L))``.
    """
    w = _weights(img)
    if axis not in (0, 1):
        raise ValueError("axis must be 0 (y) or 1 (x)")
    profile = w.mean(axis=1 - axis)
    spec = np.fft.fft(profile)
    dc = abs(spec[0])
    if dc <= 0.0:
        raise ValueError("image has zero mean")
    if not 0 < k < profile.size // 2:
        raise ValueError("k must satisfy 0 < k < n // 2")
    return float(2.0 * abs(spec[k]) / dc)


def contrast(data: ArrayLike, *, method: str = "michelson", k: int | None = None, axis: int = 1) -> float:
    """Contrast of an intensity profile or image.

    ``method="michelson"``: ``(max - min) / (max + min)`` over ``data``.
    ``method="harmonic"``: fundamental-harmonic contrast of ``k`` periods along ``axis`` (needs ``k``).
    """
    if method == "michelson":
        return michelson_contrast(data)
    if method == "harmonic":
        if k is None:
            raise ValueError("harmonic contrast needs k")
        return harmonic_contrast(data, k, axis)
    raise ValueError(f"unknown contrast method {method!r}")


def transfer_value(img: ArrayLike, k: int, contrast_normalizer: float, axis: int = 1) -> float:
    """Weak-object transfer ``T(nu)``: harmonic contrast over the object's modulation depth."""
    if contrast_normalizer <= 0.0:
        raise ValueError("contrast_normalizer must be positive")
    return harmonic_contrast(img, k, axis) / contrast_normalizer


def diffraction_mtf(v: ArrayLike) -> NDArray[np.float64]:
    """Diffraction-limited incoherent MTF of a circular pupil at ``v = nu / f_c`` (zero for ``v >= 1``)."""
    a = np.clip(np.abs(np.asarray(v, dtype=np.float64)), 0.0, 1.0)
    return (2.0 / np.pi) * (np.arccos(a) - a * np.sqrt(1.0 - a * a))


def mtf_cutoff_fit(
    nu: ArrayLike, transfer: ArrayLike, f_c_guess: float, span: tuple[float, float] = (0.5, 1.5)
) -> float:
    """Least-squares ``f_c`` of ``diffraction_mtf(nu / f_c)`` to measured ``T(nu)``.

    The search is bounded to ``span * f_c_guess``; raises ``ValueError`` if the optimiser fails.
    """
    x = np.asarray(nu, dtype=np.float64)
    t = np.asarray(transfer, dtype=np.float64)
    if x.shape != t.shape or x.ndim != 1 or x.size == 0:
        raise ValueError("nu and transfer must be equal-length 1-D arrays")
    fit = minimize_scalar(
        lambda fc: float(np.sum((t - diffraction_mtf(x / fc)) ** 2)),
        bounds=(span[0] * f_c_guess, span[1] * f_c_guess),
        method="bounded",
        options={"xatol": 1e-6},
    )
    if not fit.success:
        raise ValueError("cutoff fit did not converge")
    return float(fit.x)


def coherent_cutoff_bracket(
    contrast_by_k: Mapping[int, float], window_mm: float, min_below: float, max_above: float
) -> tuple[float, float]:
    """Coherent cutoff estimate from a grating sweep: ``(f_c, half_width)`` in lp/mm.

    ``k_pass`` is the largest k with contrast >= ``min_below``, ``k_stop`` the smallest with contrast
    <= ``max_above``; the contrast must step down once (``k_pass < k_stop``).
    """
    passed = [k for k, c in contrast_by_k.items() if c >= min_below]
    stopped = [k for k, c in contrast_by_k.items() if c <= max_above]
    if not passed or not stopped:
        raise ValueError("sweep does not bracket the cutoff")
    k_pass, k_stop = max(passed), min(stopped)
    if k_pass >= k_stop:
        raise ValueError("contrast does not step down once from pass to stop")
    return 0.5 * (k_pass + k_stop) / window_mm, 0.5 * (k_stop - k_pass) / window_mm


def centroid(img: ArrayLike, dx: float, dy: float | None = None) -> tuple[float, float]:
    """Intensity centroid ``(cx, cy)`` in the units of ``dx`` / ``dy`` (y along axis 0)."""
    w = _weights(img)
    total = w.sum()
    if total == 0.0:
        raise ValueError("image has zero total weight")
    ny, nx = w.shape
    cx = float((w.sum(axis=0) * pixel_coords(nx, dx)).sum() / total)
    cy = float((w.sum(axis=1) * pixel_coords(ny, dx if dy is None else dy)).sum() / total)
    return cx, cy


def rms_width(img: ArrayLike, dx: float, dy: float | None = None) -> tuple[float, float]:
    """Second-moment (rms) widths ``(wx, wy)`` about the centroid."""
    w = _weights(img)
    total = w.sum()
    cx, cy = centroid(w, dx, dy)
    ny, nx = w.shape
    px, py = w.sum(axis=0) / total, w.sum(axis=1) / total
    ax, ay = pixel_coords(nx, dx), pixel_coords(ny, dx if dy is None else dy)
    return float(np.sqrt((px * (ax - cx) ** 2).sum())), float(np.sqrt((py * (ay - cy) ** 2).sum()))


def magnification(
    image: ArrayLike,
    reference: ArrayLike,
    image_pitch: tuple[float, float],
    reference_pitch: tuple[float, float],
) -> tuple[float, float]:
    """Signed centroid magnification ``(mx, my)`` of ``image`` against ``reference``.

    Pitches are ``(dx, dy)``. The reference centroid must be off the origin on both axes, otherwise
    the ratio is undefined and ``ValueError`` is raised; use ``rms_width`` for the unsigned size ratio.
    """
    ix, iy = centroid(image, *image_pitch)
    rx, ry = centroid(reference, *reference_pitch)
    ny, nx = _weights(reference).shape
    # near-zero is relative to the reference extent, so rounding residue on a centred blob is rejected
    if abs(rx) <= _MAG_ZERO_REL * nx * reference_pitch[0] or abs(ry) <= _MAG_ZERO_REL * ny * reference_pitch[1]:
        raise ValueError("reference centroid lies on an axis; magnification is undefined")
    return ix / rx, iy / ry


def mask_intensity(mask: Mask) -> NDArray[np.float64]:
    """Transmitted intensity ``|t|^2`` of a mask."""
    return np.abs(np.asarray(mask.t)) ** 2


def field_centroid(field: Field) -> tuple[float, float]:
    """Intensity centroid ``(cx, cy)`` in mm in the field's own frame (chief ray at pixel ``n // 2``)."""
    return centroid(np.abs(field.u.astype(np.complex128)) ** 2, field.dx, field.dy)
