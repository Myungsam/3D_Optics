"""Where the side view's rays (and the engine's z cursor range) start along s (F-gui-7, F-gui-8).

Qt-free and engine-free so that ``engine.session`` and ``gui.adapters.side_view_real`` share one rule.
"""

from __future__ import annotations

import math

from optray.contracts.source_imaging_types import LaserSource, LedSource, PointSource, Source
from optray.contracts.zmx_types import LensSystem

MIN_LEAD_MM = 10.0
"""Rays of a laser or an infinite object start at least this far before the SURF 1 vertex (F-gui-7)."""


def start_s(system: LensSystem, vs: list[float], source: Source | None) -> float:
    """Unfolded s (D19, mm) at which the rays start, ``vs`` being ``vertex_s_mm(system)``.

    - ``LaserSource``: its waist, but at least ``MIN_LEAD_MM`` before the SURF 1 vertex.
    - ``LedSource`` / ``PointSource``: ``-distance_mm`` (the point itself).
    - no source and a finite object: the object surface vertex ``vs[0]``.
    - otherwise (plane wave, or an object at infinity without source): 20 % of the system length before
      the SURF 1 vertex, but at least ``MIN_LEAD_MM``. The length is that of the last finite vertex: an infinite
      image gap (``DISZ INFINITY``, W7 core M1) puts the image vertex at s = inf.
    """
    if isinstance(source, LaserSource):
        return min(source.waist_s_mm, -MIN_LEAD_MM)
    if isinstance(source, LedSource | PointSource):
        return -source.distance_mm
    if source is None and math.isfinite(system.surfaces[0].thickness):
        return vs[0]
    return min(-0.2 * max(v for v in vs if math.isfinite(v)), -MIN_LEAD_MM)
