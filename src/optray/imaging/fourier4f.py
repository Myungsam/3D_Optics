"""Coherent Fourier-4f imaging summed over explicit source points (AC-15 computation path).

Layout: mask in the front focal plane of lens 1 (f1), a circular stop of radius ``stop_radius_mm`` in the shared
Fourier plane, lens 2 (f2), image in its back focal plane. For a source plane wave of spatial frequency ``s``
(lp/mm in the mask plane, ``s = sin(theta) / lambda``) the field in the Fourier plane is ``T(nu - s)`` at
``x_f = lambda f1 nu``, so the image of that point is

    I_s(x) = | IFFT_nu[ T(nu') P(lambda f1 (nu' + s)) ] |^2 / m^2,   nu' = FFT frequency of the mask,

with ``T = FFT(t)``, ``P`` the stop transmittance and ``m = -f2 / f1``. The tilt factor ``exp(2 pi i s x)`` of the
illumination only shifts the pupil, so it never needs to be sampled (no aliasing for any ``s``). Points are
incoherent: ``image = sum_i w_i I_{s_i} / sum_i w_i``.

Contract for the caller (the imager lane):

- ``t`` is treated as exactly periodic over its window (FFT wrap-around). Pad non-periodic masks first.
- The result is on the **mask-plane grid and orientation** (x, y of the mask, not inverted); the physical image
  sample at ``(m x, m y)`` equals ``result[y, x]``, and intensity already includes the ``1 / m^2`` area factor.
- ``source_points`` are explicit ``(N, 2)`` ``(s_x, s_y)`` in lp/mm; ``weights`` default to equal.
- No system tracing: ``f1``, ``f2``, the stop radius and ``wl_um`` are plain numbers (paraxial, NA = rho / f1).
- y-invariant masks (every row equal) are reduced to one row: the 2D stop is evaluated at
  ``(nu_x + s_x, s_y)`` and the rows of the result are identical. ``mode="2d"`` forces the full 2D transform
  (stationarity check); ``mode="1d"`` raises if the mask is not y-invariant.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

_BATCH_ELEMENTS = 1 << 22  # complex samples per batch (~64 MB)


def source_lattice(window_mm: float, radius_lpmm: float) -> np.ndarray:
    """Square lattice of spacing ``1 / window_mm`` lp/mm inside or on the disc of ``radius_lpmm``: ``(N, 2)``.

    This is the Abbe source sampling that makes the incoherent sum exact for a ``window_mm``-periodic mask
    (AC-15: 11,289 points for L = 2.5 mm, radius 24 lp/mm).
    """
    if not (window_mm > 0 and radius_lpmm >= 0):
        raise ValueError("window_mm must be positive and radius_lpmm non-negative")
    r = radius_lpmm * window_mm  # radius in lattice steps
    m = math.ceil(r)
    i, j = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1), indexing="ij")
    inside = i * i + j * j <= r * r * (1.0 + 1e-12)
    return np.stack([i[inside], j[inside]], axis=1) / window_mm


def fourier4f_image(
    t: np.ndarray,
    dx_mm: float,
    dy_mm: float,
    *,
    f1_mm: float,
    f2_mm: float,
    stop_radius_mm: float,
    wl_um: float,
    source_points: np.ndarray,
    weights: np.ndarray | None = None,
    mode: Literal["auto", "1d", "2d"] = "auto",
) -> np.ndarray:
    """Incoherent sum over ``source_points`` of the coherent Fourier-4f image intensity, shape ``t.shape``."""
    t = np.asarray(t)
    if t.ndim != 2 or t.size == 0:
        raise ValueError(f"t must be a non-empty 2D array, got shape {t.shape}")
    if not (dx_mm > 0 and dy_mm > 0 and f1_mm > 0 and f2_mm > 0 and stop_radius_mm > 0 and wl_um > 0):
        raise ValueError("dx, dy, f1, f2, stop radius and wavelength must be positive")
    if mode not in ("auto", "1d", "2d"):
        raise ValueError(f"unknown mode {mode!r}")
    pts = np.atleast_2d(np.asarray(source_points, dtype=np.float64))
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
        raise ValueError(f"source_points must be (N, 2), got {pts.shape}")
    w = np.ones(len(pts)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(pts),) or np.any(w < 0) or not w.sum() > 0:
        raise ValueError("weights must be non-negative, one per source point, with a positive sum")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(pts))):
        raise ValueError("t and source_points must be finite")

    ny, nx = t.shape
    y_invariant = bool(np.all(t == t[:1]))
    if mode == "1d" and not y_invariant:
        raise ValueError("mode='1d' needs a y-invariant mask")
    one_d = y_invariant and mode != "2d"

    # stop transmittance P(lambda f1 nu): |nu| <= rho / (lambda f1), in lp/mm
    nu_c2 = (stop_radius_mm / (wl_um * 1e-3 * f1_mm)) ** 2
    nux = np.fft.fftfreq(nx, dx_mm)
    m2 = (f2_mm / f1_mm) ** 2

    acc = np.zeros((1 if one_d else ny, nx))
    if one_d:
        spec = np.fft.fft(t[0].astype(np.complex128))
        step = max(1, _BATCH_ELEMENTS // nx)
        for a in range(0, len(pts), step):
            sx, sy = pts[a : a + step, 0:1], pts[a : a + step, 1:2]
            p = ((nux[None, :] + sx) ** 2 + sy**2) <= nu_c2
            u = np.fft.ifft(spec[None, :] * p, axis=1)
            acc[0] += w[a : a + step] @ (u.real**2 + u.imag**2)
        acc = np.broadcast_to(acc, (ny, nx))
    else:
        spec = np.fft.fft2(t.astype(np.complex128))
        nuy = np.fft.fftfreq(ny, dy_mm)
        step = max(1, _BATCH_ELEMENTS // (nx * ny))
        for a in range(0, len(pts), step):
            sx = pts[a : a + step, 0, None, None]
            sy = pts[a : a + step, 1, None, None]
            p = ((nux[None, None, :] + sx) ** 2 + (nuy[None, :, None] + sy) ** 2) <= nu_c2
            u = np.fft.ifft2(spec[None] * p, axes=(1, 2))
            acc += np.tensordot(w[a : a + step], u.real**2 + u.imag**2, axes=1)
    return np.array(acc) / (w.sum() * m2)
