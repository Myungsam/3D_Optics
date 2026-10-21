"""ODDASPHE sag in the surface-local frame (vertex at origin, +z axis).

Zemax Odd Asphere (``PARM_INDICES_USED["ODDASPHE"]``: PARM 1-8 = r¹ … r⁸)::

    z(x, y) = c r² / (1 + sqrt(1 - (1 + k) c² r²)) + Σ_{i=1..8} β_i r^i,  β_i = PARM i

The r¹ term makes the surface a cone at the vertex: the gradient ``β₁·(x, y)/r`` has no
limit at r = 0. There the r¹ gradient contribution is defined as 0 (the symmetric mean of
the direction-dependent limits); every other term has a zero gradient at r = 0. z itself is
continuous. NaN outside the conic domain (``(1 + k) c² r² > 1``). All lengths are mm.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from optray.contracts.zmx_types import PARM_INDICES_USED, Surface

F64 = NDArray[np.float64]

_N_TERMS = len(PARM_INDICES_USED["ODDASPHE"])


def sag(surface: Surface, x: F64, y: F64) -> tuple[F64, F64, F64]:
    """SagFn (F-geom-1): ``(z, ∂z/∂x, ∂z/∂y)``; NaN outside the conic domain."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    c, k = surface.curv, surface.conic
    beta = surface.parm_dense(_N_TERMS)
    s = x * x + y * y
    r = np.sqrt(s)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.sqrt(1.0 - (1.0 + k) * c * c * s)
        z = c * s / (1.0 + q)
        dz_ds = c / (1.0 + q) + c**3 * (1.0 + k) * s / (2.0 * q * (1.0 + q) ** 2)
        g = 2.0 * dz_ds  # (dz/dx)/x for the conic base
        r_inv = np.where(r > 0.0, 1.0 / np.where(r > 0.0, r, 1.0), 0.0)
        for i in range(1, _N_TERMS + 1):
            b = beta[i - 1]
            if b == 0.0:
                continue
            z = z + b * r**i
            g = g + b * (r_inv if i == 1 else i * r ** (i - 2))
    return z, g * x, g * y
