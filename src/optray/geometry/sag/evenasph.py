"""EVENASPH surface geometry in the surface-local frame (vertex at origin, +z axis).

Sag (Zemax Even Asphere; plan §3.1 ``Surface.parm`` and M2: PARM 1-8 = r²…r¹⁶)::

    z(x, y) = c r² / (1 + sqrt(1 - (1 + k) c² r²)) + Σ_{i=1..8} α_i r^(2i),  α_i = PARM i

Everything is vectorized over ray arrays and works in the local frame; applying
``surface_frames`` is the caller's job. All lengths are mm.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from optray.contracts.zmx_types import Surface

F64 = NDArray[np.float64]


def _alphas(surface: Surface) -> F64:
    a = np.zeros(8)
    for i, v in surface.parm:
        if 1 <= i <= 8:
            a[i - 1] = v
    return a


def _poly_dpoly(surface: Surface, s: F64) -> tuple[F64, F64]:
    """Return (Σ α_i s^i, d/ds of it) for s = r²."""
    a = _alphas(surface)
    poly = np.zeros_like(s)
    dpoly = np.zeros_like(s)
    for i in range(8, 0, -1):  # Horner on s
        poly = (poly + a[i - 1]) * s
        dpoly = dpoly * s + i * a[i - 1]
    return poly, dpoly


def _sag_dzds(surface: Surface, s: F64) -> tuple[F64, F64]:
    """Return (z, dz/d(r²)) for s = r². NaN where the conic root is imaginary."""
    c, k = surface.curv, surface.conic
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.sqrt(1.0 - (1.0 + k) * c * c * s)
        z = c * s / (1.0 + q)
        dz = c / (1.0 + q) + c * s * (1.0 + k) * c * c / (2.0 * q * (1.0 + q) ** 2)
    poly, dpoly = _poly_dpoly(surface, s)
    return z + poly, dz + dpoly


def sag(surface: Surface, x: F64, y: F64) -> tuple[F64, F64, F64]:
    """SagFn (F-geom-1): (z, ∂z/∂x, ∂z/∂y); NaN outside the conic domain."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    z, dz = _sag_dzds(surface, x * x + y * y)
    return z, 2.0 * x * dz, 2.0 * y * dz


def normal(surface: Surface, x: F64, y: F64) -> F64:
    """Unit normal (..., 3) of F = z - sag(x, y), pointing toward +z.

    Built from the implicit gradient: the conic slope is ``c / (2q)`` with
    ``q = sqrt(1 - (1+k) c² r²)``, so ``q·(-∇z, 1) = (-x (c + 2q α'), -y (c + 2q α'), q)``
    (α' = d(Σ α_i r^2i)/d(r²)) stays finite at the rim ``q = 0`` where ∂z/∂x diverges.
    """
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    s = x * x + y * y
    c, k = surface.curv, surface.conic
    with np.errstate(invalid="ignore"):
        q = np.sqrt(1.0 - (1.0 + k) * c * c * s)
    f = c + 2.0 * q * _poly_dpoly(surface, s)[1]
    n = np.stack([-x * f, -y * f, q], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)
