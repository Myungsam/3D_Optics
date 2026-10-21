"""Transverse basis carried along a chief ray (lead decision; shared by ``paraxial/parabasal`` and the
a1/a2 surface operators ``wave/surface_op/{thin,inverse_aim}``).

A transverse basis is a (2, 3) array of rows ``(e_x, e_y)`` in global coordinates, orthonormal and
right-handed about the chief direction d (``e_x × e_y = d``). Across one surface, d → d′:

- refraction, PARAXIAL and COORDBRK: the minimal (Rodrigues) rotation taking d to d′ (identity when
  the direction does not change);
- mirror: ``e_x′ = e_x − 2(e_x·N)N`` with the surface normal ``N ∥ d − d′``.

``e_x′`` is then made orthogonal to d′ (Gram–Schmidt, round-off only) and ``e_y′ = d′ × e_x′``, so the
result is right-handed. A reflection reverses handedness, so at a mirror ``e_y′`` is the negative of
the reflected ``e_y`` (a flat fold maps ``(x, y) → (x, −y)``).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]

__all__ = ["min_rotation", "transport_basis"]


def min_rotation(rows: F64, d: F64, d2: F64) -> F64:
    """Rows (k, 3) rotated by the minimal rotation taking unit ``d`` to unit ``d2`` (Rodrigues,
    ``v′ = c·v + a × v + (a·v)·a/(1 + c)`` with ``a = d × d2``, ``c = d·d2``). ``ValueError`` when d2 = −d
    (the rotation axis is undefined)."""
    a = np.cross(d, d2)
    c = float(d @ d2)
    if 1.0 + c <= 0.0:
        raise ValueError("direction reversal: the minimal rotation is undefined")
    return c * rows + np.cross(a, rows) + np.outer(rows @ a, a) / (1.0 + c)


def transport_basis(basis: F64, d: F64, d2: F64, is_mirror: bool) -> F64:
    """Basis (2, 3) after a surface that turns the unit chief direction ``d`` into ``d2`` (module
    docstring). Only ``basis[0]`` is used; ``e_y′`` follows from right-handedness. ``ValueError`` for a
    grazing reflection (d2 = d at a mirror) or a direction reversal at a refraction."""
    if is_mirror:
        normal = d - d2
        norm = float(np.linalg.norm(normal))
        if norm == 0.0:
            raise ValueError("grazing reflection: the mirror normal is undefined")
        normal = normal / norm
        ex = basis[0] - 2.0 * float(basis[0] @ normal) * normal
    else:
        ex = min_rotation(basis[:1], d, d2)[0]
    ex = ex - float(ex @ d2) * d2
    ex = ex / np.linalg.norm(ex)
    return np.stack([ex, np.cross(d2, ex)])
