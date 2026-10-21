"""Explicit surface apertures (D20): ray pass/fail and anti-aliased field transmission.

Only ``surface.apertures`` clip; ``DIAM`` never does. Coordinates are in the surface local frame (mm).
Several apertures on one surface multiply (a ray must pass all of them).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from optray.contracts.wave_types import APERTURE_SUPERSAMPLE
from optray.contracts.zmx_types import Aperture, Surface


def _normalized(d: NDArray[np.float64], semi: float) -> NDArray[np.float64]:
    """``d / semi``; a zero semi axis degenerates the ellipse to a segment (0 on the axis, inf off it)."""
    if semi > 0.0:
        return d / semi
    return np.where(d == 0.0, 0.0, np.inf)


def _inside(ap: Aperture, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.bool_]:
    """True where the point lies in the aperture's open (transmitting-before-obscuration) shape."""
    if ap.kind != "circ" and ap.r_min != 0.0:
        raise ValueError(f"r_min is only valid for circ apertures, got {ap.kind} with r_min={ap.r_min}")
    u = x - ap.dx
    v = y - ap.dy
    if ap.kind == "circ":
        r2 = u * u + v * v
        return (r2 <= ap.a * ap.a) & (r2 >= ap.r_min * ap.r_min)
    if ap.kind == "rect":
        return (np.abs(u) <= ap.a) & (np.abs(v) <= ap.b)
    return _normalized(u, ap.a) ** 2 + _normalized(v, ap.b) ** 2 <= 1.0  # ellip


def _passes(ap: Aperture, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.bool_]:
    inside = _inside(ap, x, y)
    return ~inside if ap.obscuration else inside


def aperture_pass(surface: Surface, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Boolean ray clipping: True where a ray hitting local ``(x, y)`` survives every aperture."""
    xb, yb = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    ok = np.ones(xb.shape, dtype=bool)
    for ap in surface.apertures:
        ok &= _passes(ap, xb, yb)
    return ok


def aperture_mask(
    surface: Surface,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    dx: float,
    dy: float,
    supersample: int = APERTURE_SUPERSAMPLE,
) -> NDArray[np.float64]:
    """Anti-aliased transmission in [0, 1]: each pixel (centre ``x, y``, pitch ``dx, dy``) is
    averaged over a ``supersample x supersample`` sub-grid of sub-pixel centres. No apertures -> ones."""
    if supersample < 1:
        raise ValueError(f"supersample must be >= 1, got {supersample}")
    xb, yb = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    if not surface.apertures:
        return np.ones(xb.shape, dtype=np.float64)
    offsets = (np.arange(supersample) + 0.5) / supersample - 0.5
    acc = np.zeros(xb.shape, dtype=np.float64)
    for oy in offsets:
        for ox in offsets:
            acc += aperture_pass(surface, xb + ox * dx, yb + oy * dy)
    return acc / (supersample * supersample)
