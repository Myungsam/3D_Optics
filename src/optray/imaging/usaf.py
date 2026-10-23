"""USAF 1951 resolution target as a transmission ``Mask`` (plan M6, AC-15 qualitative use).

Element frequency is the standard ``2**(group + (element - 1)/6)`` lp/mm. Each element is two
triplets (vertical bars, then horizontal bars): 3 bars and 2 spaces, each ``1/(2 f)`` wide, with
square 5 x 5 bar-width extent. Elements of a group stack in y (element 1 on top); groups run
left to right. The target is for GUI demos and qualitative tests, not quantitative MTF (use
gratings for that).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from optray.contracts.source_imaging_types import Mask

ELEMENTS_PER_GROUP = 6


@dataclass(frozen=True)
class UsafElement:
    """One element's geometry in mm, canvas origin at the top-left (x right, y down)."""

    group: int
    element: int
    f_lp_mm: float
    bar_mm: float  # bar (and space) width = 1 / (2 f)
    vertical: tuple[float, float, float, float]  # triplet of vertical bars: x0, x1, y0, y1
    horizontal: tuple[float, float, float, float]  # triplet of horizontal bars


def usaf_frequency(group: int, element: int) -> float:
    """Spatial frequency in lp/mm of a USAF 1951 element (element 1..6)."""
    if not 1 <= element <= ELEMENTS_PER_GROUP:
        raise ValueError(f"USAF element must be 1..6, got {element}")
    return 2.0 ** (group + (element - 1) / ELEMENTS_PER_GROUP)


def usaf_layout(groups: tuple[int, ...] | range, margin_mm: float = 0.0) -> tuple[list[UsafElement], float, float]:
    """Element geometry plus canvas ``(width_mm, height_mm)``, margins included."""
    glist = sorted(set(groups))
    if not glist:
        raise ValueError("at least one USAF group is required")
    elements: list[UsafElement] = []
    x = margin_mm
    height = 0.0
    for g in glist:
        w1 = 1.0 / (2.0 * usaf_frequency(g, 1))
        y = margin_mm
        for e in range(1, ELEMENTS_PER_GROUP + 1):
            f = usaf_frequency(g, e)
            w = 1.0 / (2.0 * f)
            vx = x
            hx = x + 5.0 * w + 2.0 * w
            elements.append(
                UsafElement(
                    g,
                    e,
                    f,
                    w,
                    (vx, vx + 5.0 * w, y, y + 5.0 * w),
                    (hx, hx + 5.0 * w, y, y + 5.0 * w),
                )
            )
            y += 5.0 * w + 2.0 * w
        height = max(height, y - 2.0 * w - margin_mm)  # y carries one trailing inter-element gap
        x += 12.0 * w1 + 4.0 * w1  # group width + inter-group gap
    width = x - 4.0 * (1.0 / (2.0 * usaf_frequency(glist[-1], 1))) - margin_mm
    return elements, width + 2.0 * margin_mm, height + 2.0 * margin_mm


def usaf_mask(
    groups: tuple[int, ...] | range,
    dx_mm: float,
    *,
    margin_mm: float | None = None,
    bars_transmit: bool = False,
    min_px_per_period: float = 4.0,
) -> Mask:
    """Amplitude-transmission USAF target sampled at pixel pitch ``dx_mm`` (square pixels).

    ``bars_transmit=False`` is the usual positive target (opaque bars, clear background, t in
    {0, 1}). Elements with fewer than ``min_px_per_period`` pixels per line pair are left out
    (not resolvable on this grid); at least one element must remain.
    """
    if dx_mm <= 0.0:
        raise ValueError("dx_mm must be positive")
    margin = 2.0 * dx_mm if margin_mm is None else margin_mm
    elements, w_mm, h_mm = usaf_layout(groups, margin)
    nx = max(1, math.ceil(w_mm / dx_mm))
    ny = max(1, math.ceil(h_mm / dx_mm))
    xc = (np.arange(nx) + 0.5) * dx_mm
    yc = (np.arange(ny) + 0.5) * dx_mm
    bar_value, bg_value = (1.0, 0.0) if bars_transmit else (0.0, 1.0)
    t = np.full((ny, nx), bg_value, dtype=np.float64)
    drawn = 0
    for el in elements:
        if 1.0 / (el.f_lp_mm * dx_mm) < min_px_per_period:
            continue
        drawn += 1
        w = el.bar_mm
        x0, x1, y0, y1 = el.vertical
        ys = (yc >= y0) & (yc < y1)
        for k in range(3):
            xs = (xc >= x0 + 2 * k * w) & (xc < x0 + (2 * k + 1) * w)
            t[np.ix_(ys, xs)] = bar_value
        x0, x1, y0, y1 = el.horizontal
        xs = (xc >= x0) & (xc < x1)
        for k in range(3):
            ys = (yc >= y0 + 2 * k * w) & (yc < y0 + (2 * k + 1) * w)
            t[np.ix_(ys, xs)] = bar_value
    if drawn == 0:
        raise ValueError("no USAF element is resolvable at this pixel pitch; use a finer dx_mm")
    return Mask(t=t, dx_mm=dx_mm, dy_mm=dx_mm, periodic=False, name="USAF 1951")
