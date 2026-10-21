"""Real lens-data backend (plan M7, §2(e)): ``LensDataView`` from a ``LensSystem``.

Rows come from the surface list and per-surface glass resolution (match badge, n at ``wl_um``);
the paraxial summary comes from ``paraxial.cardinal`` and the e1 element matrices (Mondal
``[y, θ]`` form, det = n_in/n_out) from ``paraxial.mondal``. Both paraxial parts need every glass
index, so an unresolved glass or an out-of-range wavelength leaves them NaN/empty and adds a
warning instead of raising.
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
    try:
        n: float | None = glass.index(res, wl_um)
    except ValueError as exc:
        warnings.append(f"SURF {surf.index}: {exc}")
        n = None
    return surf.glass_name, res.match_type, n


def _row(
    surf: Surface, system: LensSystem, glass: GlassProvider, wl_um: float, warnings: list[str]
) -> LensDataRow:
    c = axis_curvature(surf, "y")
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

    mats: tuple[tuple[str, np.ndarray], ...] = ()
    image_s, mag = math.nan, math.nan
    try:
        card_x = cardinal_points(system, wl_um, glass, "x")
        card_y = cardinal_points(system, wl_um, glass, "y")
        elements = mondal.element_matrices(system, wl_um, glass, "y")
        if math.isinf(object_mm):
            image_s, mag = card_y.hp_s_mm + card_y.efl_mm, 0.0
        else:
            image_s, mag = conjugate(system, wl_um, glass, -object_mm)
        total = np.eye(2)
        for _, m, _ in elements:
            total = m @ total
        mats = (*((label, m) for label, m, _ in elements), ("system", total))
    except ValueError as exc:  # unresolved glass, GlassRangeError, infinite gap
        warnings.append(f"paraxial data unavailable: {exc}")
        card_x, card_y = _nan_cardinal("x", wl_um), _nan_cardinal("y", wl_um)

    summary = ParaxialSummary(
        wl_um=wl_um,
        cardinal_x=card_x,
        cardinal_y=card_y,
        object_distance_mm=object_mm,
        image_s_mm=image_s,
        magnification=mag,
    )
    return LensDataView(rows=rows, paraxial=summary, element_matrices_e1=mats, warnings=tuple(warnings))
