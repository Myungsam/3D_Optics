"""STANDARD (conic) surface geometry in the surface-local frame (vertex at origin, +z axis).

Sag (sphere for k = 0, flat for c = 0)::

    z(x, y) = c r² / (1 + sqrt(1 - (1 + k) c² r²))

``plane_sag`` (z = 0) serves COORDBRK and PARAXIAL (``ENTRYPOINTS``). Everything is vectorized
over ray arrays and works in the local frame; applying ``surface_frames`` is the caller's job.
All lengths are mm.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from optray.contracts.zmx_types import Surface

F64 = NDArray[np.float64]


def sag(surface: Surface, x: F64, y: F64) -> tuple[F64, F64, F64]:
    """SagFn (F-geom-1): (z, ∂z/∂x, ∂z/∂y); NaN outside the conic domain."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    c, k = surface.curv, surface.conic
    s = x * x + y * y
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.sqrt(1.0 - (1.0 + k) * c * c * s)
        z = c * s / (1.0 + q)
        # dz/d(r²) = c / (2 q): algebraically equal to the product-rule form, no cancellation.
        dz = c / (2.0 * q)
        # 0 * inf (a missed ray on the axis plane at q = 0) is NaN by design; keep it quiet.
        return z, 2.0 * x * dz, 2.0 * y * dz


def plane_sag(surface: Surface, x: F64, y: F64) -> tuple[F64, F64, F64]:
    """SagFn for COORDBRK and PARAXIAL: the plane z = 0."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    return np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)


def normal(surface: Surface, x: F64, y: F64) -> F64:
    """Unit normal (..., 3) of F = z - sag(x, y), pointing toward +z.

    From the implicit gradient: ``q·(-∇z, 1) = (-c x, -c y, q)`` with ``q = sqrt(1 - (1+k) c² r²)``,
    so it stays finite at the rim ``q = 0`` where the slope diverges.
    """
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    c, k = surface.curv, surface.conic
    with np.errstate(invalid="ignore"):
        q = np.sqrt(1.0 - (1.0 + k) * c * c * (x * x + y * y))
    n = np.stack([-c * x, -c * y, q], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)
