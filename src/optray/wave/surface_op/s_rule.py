"""Unfolded-s rule shared by the surface operators (a1 thin, a2 inverse-aim, a3 hybrid).

``chief_hit_s`` labels the chief-ray hits with the unfolded s of D19 at factory time and
``check_out_s`` validates an ``out_s_mm`` against that span. They live here so that a1 does not
depend on a2 (I3 R2 N2); ``inverse_aim`` re-exports them.
"""

from __future__ import annotations

import numpy as np

from optray.contracts.optics_types import TraceResult
from optray.contracts.wave_types import A2_NEWTON_TOL_MM
from optray.contracts.zmx_types import LensSystem
from optray.geometry.frames import surface_frames, vertex_s_mm

__all__ = ["SPAN_TOL_MM", "check_out_s", "chief_hit_s"]

SPAN_TOL_MM = A2_NEWTON_TOL_MM
"""``out_s_mm`` may lie this far outside the traversed span (round-off of the chief-ray path)."""


def chief_hit_s(system: LensSystem, chief: TraceResult, first: int, last: int) -> tuple[list[float], float]:
    """Factory-time s rule: unfolded s (D19) of the chief-ray hits on surfaces
    ``first..last`` (ray 0 of ``chief``) and the slack of the first label.

    The first hit is placed at its vertex s plus its local z (exact for a chief through the vertex),
    the others follow by the signed segment lengths. The slack is that |local z|: the field's own
    ``s_mm`` labels an off-vertex first hit at call time."""
    frame = np.asarray(surface_frames(system)[first].matrix, dtype=np.float64)
    rows = [k - chief.start_surface + 1 for k in range(first, last + 1)]
    pos, dirs = chief.pos[:, 0], chief.dir[:, 0]
    local_z = float((pos[rows[0]] - frame[:3, 3]) @ frame[:3, 2])
    s = [vertex_s_mm(system)[first] + local_z]
    for r0, r1 in zip(rows, rows[1:], strict=False):
        s.append(s[-1] + float((pos[r1] - pos[r0]) @ dirs[r0]))
    return s, abs(local_z)


def check_out_s(s: list[float], out_s_mm: float, slack: float = 0.0) -> None:
    """``ValueError`` unless ``out_s_mm`` lies in ``[s[0], s[-1]]`` widened by ``slack + SPAN_TOL_MM``."""
    if not s[0] - slack - SPAN_TOL_MM <= out_s_mm <= s[-1] + slack + SPAN_TOL_MM:
        raise ValueError(f"out_s_mm {out_s_mm} outside the traversed span [{s[0]}, {s[-1]}]")
