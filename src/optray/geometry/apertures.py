"""Explicit surface apertures (D20): ray pass/fail and anti-aliased field transmission.

Only ``surface.apertures`` clip; ``DIAM`` never does. Coordinates are in the surface local frame (mm).
Several apertures on one surface multiply (a ray must pass all of them).

``aperture_mask`` runs the sub-pixel grid only where it can change the answer (W6 perf-cache, drain 45-089). For
``circ`` and ``rect`` apertures a pixel whose sub-samples all lie, with a margin, inside every aperture's passing
set takes 1.0, and one whose sub-samples all lie in some aperture's blocking set takes 0.0: exactly the values the
full sub-grid gives there (``s²`` passing sub-tests, or none). The margin, ``SURE_MARGIN_REL`` of the coordinates'
magnitudes, is many orders above the sub-tests' round-off, so only the edge pixels, run on the original sub-grid,
can take another value. A surface with any other aperture kind runs the sub-grid everywhere.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from optray.contracts.wave_types import APERTURE_SUPERSAMPLE
from optray.contracts.zmx_types import Aperture, Surface

SURE_MARGIN_REL = 1e-9  # aperture_mask: interior/exterior margin over the coordinate magnitudes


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
    averaged over a ``supersample x supersample`` sub-grid of sub-pixel centres. No apertures -> ones.
    Pixels clear of every aperture edge skip the sub-grid with the same value (module docstring)."""
    if supersample < 1:
        raise ValueError(f"supersample must be >= 1, got {supersample}")
    xb, yb = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    if not surface.apertures:
        return np.ones(xb.shape, dtype=np.float64)
    if any(ap.kind not in ("circ", "rect") for ap in surface.apertures):
        return _mask_subgrid(surface, xb, yb, dx, dy, supersample)
    half = (supersample - 1) / (2.0 * supersample)  # the farthest sub-pixel centre from the pixel centre
    hx, hy = half * abs(dx), half * abs(dy)
    passes = np.ones(xb.shape, dtype=bool)
    blocked = np.zeros(xb.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        for ap in surface.apertures:
            sure_pass, sure_block = _sure(ap, xb, yb, hx, hy)
            passes &= sure_pass
            blocked |= sure_block
    out = np.where(passes, 1.0, 0.0)
    edge = ~(passes | blocked)
    if edge.any():
        out[edge] = _mask_subgrid(surface, xb[edge], yb[edge], dx, dy, supersample)
    return out


def _sure(
    ap: Aperture, x: NDArray[np.float64], y: NDArray[np.float64], hx: float, hy: float
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """(every sub-sample passes ``ap``, every sub-sample is blocked by it) per pixel, the sub-samples within
    ``±hx, ±hy`` of the pixel centre; both False where it is not sure (an edge pixel, or NaN)."""
    if ap.kind == "rect" and ap.r_min != 0.0:
        raise ValueError(f"r_min is only valid for circ apertures, got {ap.kind} with r_min={ap.r_min}")
    u = x - ap.dx
    v = y - ap.dy
    tol = SURE_MARGIN_REL * (np.abs(x) + np.abs(y) + (abs(ap.dx) + abs(ap.dy) + abs(ap.a) + abs(ap.b) + hx + hy))
    if ap.kind == "circ":
        r = np.hypot(u, v)
        h = math.hypot(hx, hy)
        inside = r + h < ap.a - tol
        outside = r - h > ap.a + tol
        if ap.r_min != 0.0:
            inside &= r - h > ap.r_min + tol
            outside |= r + h < ap.r_min - tol
    else:
        au, av = np.abs(u), np.abs(v)
        inside = (au + hx < ap.a - tol) & (av + hy < ap.b - tol)
        outside = (au - hx > ap.a + tol) | (av - hy > ap.b + tol)
    return (outside, inside) if ap.obscuration else (inside, outside)


def _mask_subgrid(
    surface: Surface,
    xb: NDArray[np.float64],
    yb: NDArray[np.float64],
    dx: float,
    dy: float,
    supersample: int,
) -> NDArray[np.float64]:
    """The full sub-grid average of :func:`aperture_pass` (the reference ``aperture_mask`` path)."""
    offsets = (np.arange(supersample) + 0.5) / supersample - 0.5
    acc = np.zeros(xb.shape, dtype=np.float64)
    for oy in offsets:
        for ox in offsets:
            acc += aperture_pass(surface, xb + ox * dx, yb + oy * dy)
    return acc / (supersample * supersample)
