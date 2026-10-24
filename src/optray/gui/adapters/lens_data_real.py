"""Real lens-data backend (plan M7, §2(e)): ``LensDataView`` from a ``LensSystem``.

Rows come from the surface list and per-surface glass resolution (match badge, n at ``wl_um``);
the paraxial summary comes from ``paraxial.cardinal`` and the e1 element matrices (Mondal
``[y, θ]`` form, det = n_in/n_out) from ``paraxial.mondal``. Both paraxial parts need every glass
index, so an unresolved glass, an out-of-range wavelength or a numerically degenerate system
leaves them NaN/empty and adds a warning instead of raising.

Warnings also explain the non-finite summary values: an afocal axis (EFL = inf, NaN principal
planes, e.g. a plate or a flat fold mirror) and an image at infinity (object at the front focal
point, or at infinity through an afocal system: ``image_s_mm = inf``, ``magnification = NaN``).
The contract row has one radius and the e1 matrices one axis, so both are the y axis; an
anamorphic system (TOROIDAL) gets a warning saying so (x lives only in ``cardinal_x``).
"""

from __future__ import annotations

import math

import numpy as np

from optray.contracts.engine_api import LensDataRow, LensDataView, ParaxialSummary
from optray.contracts.glass_types import GlassProvider, MatchType
from optray.contracts.optics_types import AxisName, Cardinal
from optray.contracts.zmx_types import LensSystem, Surface
from optray.paraxial import mondal
from optray.paraxial.cardinal import cardinal_points, conjugate
from optray.paraxial.reduced import axis_curvature

_NAN_CARDINAL_FIELDS = (math.nan,) * 5

IMAGE_AT_INFINITY_REL = 1e-9
"""An image farther than ``|EFL| / IMAGE_AT_INFINITY_REL`` from H′ is reported at infinity: the object
then lies within about 1e-9 of its own distance from F, below what the paraxial data resolves
(LA1131 exactly at F gives a round-off image at -4.5e17 mm)."""


def _glass_cells(
    surf: Surface, system: LensSystem, glass: GlassProvider, wl_um: float, warnings: list[str]
) -> tuple[str | None, MatchType | None, float | None]:
    """(glass text, match badge, n) of the medium after ``surf``; badge None for air and mirrors (D4)."""
    if surf.is_mirror:
        return "MIRROR", None, None
    if surf.glass_name is None:
        return None, None, None
    fields: tuple[str, ...] = ()
    if surf.model_glass is not None:
        nd, vd = surf.model_glass
        fields = (surf.glass_name, "0", "0", repr(nd), repr(vd))
    res = glass.resolve(surf.glass_name, gcat=system.gcat, glas_fields=fields, surface_index=surf.index)
    warnings.extend(f"SURF {surf.index}: {w}" for w in res.warnings)  # proxy / molded notes (user decision)
    try:
        n: float | None = glass.index(res, wl_um)
    except ValueError as exc:
        warnings.append(f"SURF {surf.index}: {exc}")
        n = None
    return surf.glass_name, res.match_type, n


def _row(surf: Surface, system: LensSystem, glass: GlassProvider, wl_um: float, warnings: list[str]) -> LensDataRow:
    c = surf.curv  # the ZMX radius 1/CURV, as Zemax's lens editor shows it (not the paraxial c + 2·α1, W7 core L4)
    name, match, n = _glass_cells(surf, system, glass, wl_um, warnings)
    return LensDataRow(
        index=surf.index,
        kind=surf.kind,
        radius_mm=math.inf if c == 0.0 else 1.0 / c,
        thickness_mm=surf.thickness,
        glass=name,
        match_type=match,
        n_primary=n,
        semi_diameter_mm=surf.semi_diameter,
        conic=surf.conic,
        is_stop=surf.is_stop,
    )


def _nan_cardinal(axis: AxisName, wl_um: float) -> Cardinal:
    return Cardinal(*_NAN_CARDINAL_FIELDS, axis, wl_um)


def build_lens_data(system: LensSystem, glass: GlassProvider, wl_um: float) -> LensDataView:
    """Surface table, paraxial summary (x and y) and e1 element matrices at ``wl_um``."""
    warnings: list[str] = []
    rows = tuple(_row(s, system, glass, wl_um, warnings) for s in system.surfaces)
    object_mm = system.surfaces[0].thickness

    if any(axis_curvature(s, "x") != axis_curvature(s, "y") for s in system.surfaces):
        warnings.append("anamorphic system: table radii and e1 matrices show the y axis only")

    mats: tuple[tuple[str, np.ndarray], ...] = ()
    image_s, mag = math.nan, math.nan
    try:
        card_x = cardinal_points(system, wl_um, glass, "x")
        card_y = cardinal_points(system, wl_um, glass, "y")
        elements = mondal.element_matrices(system, wl_um, glass, "y")
        afocal = [c.axis for c in (card_x, card_y) if math.isinf(c.efl_mm)]
        if afocal:
            warnings.append(f"afocal ({'/'.join(afocal)} axis): infinite EFL, no focal points or principal planes")
        if math.isinf(object_mm):
            if math.isinf(card_y.efl_mm):
                image_s, mag = math.inf, math.nan
                warnings.append("image at infinity: object at infinity through an afocal system")
            else:
                image_s, mag = card_y.hp_s_mm + card_y.efl_mm, 0.0
        else:
            image_s, mag = conjugate(system, wl_um, glass, -object_mm)
            # afocal: conjugate solves B = 0 directly and stays finite; otherwise compare with H′
            if math.isfinite(card_y.efl_mm) and not (
                abs(image_s - card_y.hp_s_mm) * IMAGE_AT_INFINITY_REL <= abs(card_y.efl_mm)
            ):
                image_s, mag = math.inf, math.nan
                warnings.append("image at infinity: object at the front focal point")
        total = np.eye(2)
        # an infinite image gap (DISZ INFINITY, the ball lenses): the product stops at the last real vertex, as
        # cardinal does; the gap keeps its own ∞ row (W7 core round 2 N1: it was [[−inf, inf], [nan, nan]])
        image_gap_inf = len(system.surfaces) > 2 and math.isinf(system.surfaces[-2].thickness)
        for _, m, _ in elements[:-2] if image_gap_inf else elements:
            total = m @ total
        if image_gap_inf:
            warnings.append("infinite image gap (DISZ INFINITY): system matrix up to the last vertex")
        mats = (*((label, m) for label, m, _ in elements), ("system", total))
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        # unresolved glass, GlassRangeError, infinite gap (ValueError); degenerate system numerics
        warnings.append(f"paraxial data unavailable: {exc}")
        card_x, card_y = _nan_cardinal("x", wl_um), _nan_cardinal("y", wl_um)
        image_s, mag = math.nan, math.nan

    summary = ParaxialSummary(
        wl_um=wl_um,
        cardinal_x=card_x,
        cardinal_y=card_y,
        object_distance_mm=object_mm,
        image_s_mm=image_s,
        magnification=mag,
    )
    return LensDataView(rows=rows, paraxial=summary, element_matrices_e1=mats, warnings=tuple(warnings))
