"""TOROIDAL surface geometry in the surface-local frame (vertex at origin, +z axis).

Zemax Toroidal (plan M2: "y curve + y²…y¹⁴"): the y-z curve
``zy(y) = c y² / (1 + sqrt(1 - (1 + k) c² y²)) + Σ_{i=1..7} α_i y^(2i)`` with ``α_i = PARM i+1``
is rotated about an axis parallel to y at distance ``R = PARM 1`` (rotation radius) from the vertex::

    z(x, y) = R - sgn(R - zy(y)) · sqrt((R - zy(y))² - x²)

``R = 0`` means a cylinder (x-curvature 0): ``z = zy(y)``, independent of x. That is the only
case in the archive (F6); the loader rejects ``R != 0`` (D7), so the ``R != 0`` branch is
reachable only through ``make_surface``. All lengths are mm; NaN where the root is imaginary.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from optray.contracts.zmx_types import Surface

F64 = NDArray[np.float64]


def _y_curve(surface: Surface, y: F64) -> tuple[F64, F64]:
    """Return (zy, dzy/dy); NaN where the conic root is imaginary."""
    c, k = surface.curv, surface.conic
    s = y * y
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.sqrt(1.0 - (1.0 + k) * c * c * s)
        z = c * s / (1.0 + q)
        dz_ds = c / (1.0 + q) + c * s * (1.0 + k) * c * c / (2.0 * q * (1.0 + q) ** 2)
    poly = np.zeros_like(s)
    dpoly = np.zeros_like(s)
    for i in range(7, 0, -1):  # Horner on s = y²; α_i = PARM i+1
        a = dict(surface.parm).get(i + 1, 0.0)
        poly = (poly + a) * s
        dpoly = dpoly * s + i * a
    return z + poly, 2.0 * y * (dz_ds + dpoly)


def sag(surface: Surface, x: F64, y: F64) -> tuple[F64, F64, F64]:
    """SagFn (F-geom-1): (z, ∂z/∂x, ∂z/∂y); NaN outside the domain."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    zy, dzy = _y_curve(surface, y)
    r = dict(surface.parm).get(1, 0.0)
    if r == 0.0:
        return zy, np.zeros_like(zy), dzy
    w = r - zy
    with np.errstate(invalid="ignore", divide="ignore"):
        root = np.sqrt(w * w - x * x)
        sg = np.sign(w)  # element-wise: the sheet follows R - zy if the y curve crosses the axis
        z = r - sg * root
        return z, sg * x / root, np.abs(w) * dzy / root
