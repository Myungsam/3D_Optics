"""Reduced-angle (e2) paraxial element matrices (M3a, decision (e)).

Ray vector ``[y, n·θ]``; every 2×2 has det = 1:

- refraction/reflection at a vertex curvature ``c``: ``[[1, 0], [−(n′ − n)·c, 1]]``;
- translation over a gap of thickness ``t``: ``[[1, t/n], [0, 1]]``.

Indices are *signed* as in Zemax: a mirror flips the sign (``n′ = −n``), the positive medium
index reported by ``GlassProvider.indices`` is multiplied by the running direction sign, and the
negative DISZ after a mirror then gives a positive ``t/n``. ``s`` is the unfolded path
coordinate (mm), 0 at the SURF 1 vertex (D19), increasing by ``|t|`` per gap. Surface 0 (the
object plane) contributes no element; the image surface and the gap before it are returned
(``paraxial.cardinal`` drops them). That image gap may be infinite (ZMX ``DISZ INFINITY`` before the image
surface, e.g. the Edmund ball lenses; W7 core M1): it is then the translation ``[[1, ±inf], [0, 1]]`` and the image
surface lies at ``s = inf``. Any other infinite gap past surface 0 raises.
"""

from __future__ import annotations

import math

import numpy as np

from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import AxisName, ElementMatrix
from optray.contracts.zmx_types import LensSystem, Surface
from optray.optics.paraxial_element import abcd

_R2_PARM = {"EVENASPH": 1, "ODDASPHE": 2, "TOROIDAL": 2}
"""PARM index of the r² coefficient (TOROIDAL: the y² coefficient α1 of the y profile)."""


def axis_curvature(surface: Surface, axis: AxisName) -> float:
    """Vertex curvature (1/mm) along ``axis``: ``curv`` plus twice the r² polynomial coefficient (EVENASPH PARM 1,
    ODDASPHE PARM 2, TOROIDAL y: PARM 2), the second derivative of the sag at the vertex (W7 core L4, lead decision:
    the paraxial EFL then equals the real-ray EFL; ACL3026 26.40402 → 26.39824 mm). TOROIDAL x is 1/PARM 1 (the
    rotation radius, 0 meaning flat), unaffected by the y polynomial. Shared with ``paraxial.mondal`` so the e1 and
    e2 element lists agree."""
    if surface.kind == "TOROIDAL" and axis == "x":
        radius = dict(surface.parm).get(1, 0.0)
        return 0.0 if radius == 0.0 else 1.0 / radius
    a2 = dict(surface.parm).get(_R2_PARM[surface.kind], 0.0) if surface.kind in _R2_PARM else 0.0
    return surface.curv + 2.0 * a2 if a2 else surface.curv


def _refraction(power: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [-power, 1.0]])


def _translation(reduced_distance: float) -> np.ndarray:
    return np.array([[1.0, reduced_distance], [0.0, 1.0]])


def element_matrices(system: LensSystem, wl_um: float, glass: GlassProvider, axis: AxisName) -> list[ElementMatrix]:
    """``ElementMatricesFn``: ``("S<i>", M, s)`` per surface i ≥ 1 and ``("gap<i>-<i+1>", M, s)``
    per finite gap between surfaces, in propagation order; ``s`` is the surface vertex (or the
    gap start). Raises ``ValueError`` for an infinite gap past surface 0 other than the image gap (module
    docstring) and ``GlassRangeError`` through ``glass.indices``. Multiply right to left (``M = Mₙ ⋯ M₁``) for the
    system matrix."""
    surfaces = system.surfaces
    media = glass.indices(system, wl_um)
    sign = 1.0
    n_in = sign * media[0]
    s = 0.0
    out: list[ElementMatrix] = []
    for i in range(1, len(surfaces)):
        surface = surfaces[i]
        if surface.is_mirror:
            n_out = -n_in
            sign = -sign
        else:
            n_out = sign * media[i]
        if surface.kind == "PARAXIAL":
            matrix = np.asarray(abcd(surface), dtype=np.float64)
        else:
            matrix = _refraction((n_out - n_in) * axis_curvature(surface, axis))
        out.append((f"S{i}", matrix, s))
        n_in = n_out
        if i < len(surfaces) - 1:
            t = surface.thickness
            if math.isinf(t) and i < len(surfaces) - 2:  # only the image gap may be infinite
                raise ValueError(f"infinite thickness after surface {i}")
            out.append((f"gap{i}-{i + 1}", _translation(t / n_in), s))
            s += abs(t)
    return out
