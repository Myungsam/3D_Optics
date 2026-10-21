"""Scalar axial Gaussian-beam q propagation, one transverse axis at a time (M3a).

Convention (D18 rev2, D10, Siegman): fields go as exp(+iωt − ikz), Im Q > 0, and
``Q = q_phys / n`` is the *reduced* beam parameter, the same Q that ``PilotState`` stores.
Matrices are reduced 2×2 ABCD for the ray vector ``[y, n·θ]`` (det = 1, free space
``[[1, d/n], [0, 1]]``), so ``Q' = (A·Q + B)/(C·Q + D)`` and free space is ``Q' = Q + d/n``.

The complex curvature is ``1/Q = n/R − i·λ0/(π·w²)``. ``λ0`` is the vacuum wavelength, so the
width follows from ``Im(1/Q)`` without knowing ``n``. A beam with ``M² > 1`` is the embedded
Gaussian (``Q`` built with ``w/M``) scaled back by ``M``: ``w = M·w_emb``.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "beam_radius",
    "curvature_radius",
    "free_space",
    "propagate_q",
    "q_from_waist",
    "thin_lens",
    "waist",
]


def free_space(d_mm: float, n: float = 1.0) -> NDArray[np.float64]:
    """Reduced free-space matrix ``[[1, d/n], [0, 1]]``."""
    return np.array([[1.0, d_mm / n], [0.0, 1.0]])


def thin_lens(f_mm: float) -> NDArray[np.float64]:
    """Reduced thin-lens matrix ``[[1, 0], [−1/f, 1]]``; ``f = 0`` raises ``ValueError``."""
    if f_mm == 0.0:
        raise ValueError("thin lens focal length must be non-zero")
    return np.array([[1.0, 0.0], [-1.0 / f_mm, 1.0]])


def propagate_q(q: complex, matrices: NDArray[np.float64] | Iterable[NDArray[np.float64]]) -> complex:
    """Apply reduced ABCD matrices in order (first element first) to the reduced ``Q``.

    A single 2×2 array is one element; any other iterable is applied left to right. A zero
    denominator ``C·Q + D`` (Q mapped to infinity) raises ``ValueError``.
    """
    mats = [np.asarray(matrices)] if np.ndim(matrices) == 2 else [np.asarray(m) for m in matrices]
    out = complex(q)
    for m in mats:
        if m.shape != (2, 2):
            raise ValueError(f"ABCD matrix must be 2×2, got {m.shape}")
        den = m[1, 0] * out + m[1, 1]
        if den == 0:
            raise ValueError(f"C·Q + D = 0 for Q = {out}: the beam parameter maps to infinity")
        out = (m[0, 0] * out + m[0, 1]) / den
    return complex(out)


def q_from_waist(
    w0_mm: float, wl0_um: float, n: float = 1.0, z_mm: float = 0.0, m2: float = 1.0
) -> complex:
    """Reduced ``Q`` at physical distance ``z_mm`` past the waist (negative = before it).

    ``w0_mm`` is the real (M²-inclusive) waist radius; ``Q = z/n + i·π·(w0/M)²/λ0``.
    """
    _check(wl0_um, n, m2)
    wl0_mm = wl0_um * 1e-3
    return complex(z_mm / n, math.pi * (w0_mm / math.sqrt(m2)) ** 2 / wl0_mm)


def beam_radius(q: complex, wl0_um: float, m2: float = 1.0) -> float:
    """1/e² intensity radius w in mm: ``w² = M²·λ0 / (π·(−Im(1/Q)))``."""
    _check(wl0_um, 1.0, m2)
    im_inv = (1.0 / q).imag
    if im_inv >= 0.0:
        raise ValueError("Im(1/Q) must be negative (Im Q > 0)")
    return math.sqrt(m2 * wl0_um * 1e-3 / (math.pi * -im_inv))


def curvature_radius(q: complex, n: float = 1.0) -> float:
    """Physical wavefront radius R in mm (``inf`` at the waist); ``R = n / Re(1/Q)``."""
    re_inv = (1.0 / q).real
    return math.inf if abs(re_inv) < 1e-300 else n / re_inv


def waist(q: complex, wl0_um: float, n: float = 1.0, m2: float = 1.0) -> tuple[float, float]:
    """``(distance_mm, w0_mm)``: physical distance ahead to the waist (negative = behind) and
    the M²-inclusive waist radius. ``distance = −n·Re Q``, ``w0 = M·sqrt(λ0·Im Q/π)``."""
    _check(wl0_um, n, m2)
    if q.imag <= 0.0:
        raise ValueError("Im Q must be positive")
    w0 = math.sqrt(m2 * wl0_um * 1e-3 * q.imag / math.pi)
    return -n * q.real, w0


def _check(wl0_um: float, n: float, m2: float) -> None:
    if not (wl0_um > 0.0 and n > 0.0 and m2 >= 1.0 - 1e-12):
        raise ValueError(f"need wl0_um > 0, n > 0, m2 >= 1 (got {wl0_um}, {n}, {m2})")
