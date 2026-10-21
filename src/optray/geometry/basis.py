"""Transverse basis carried along a chief ray (lead decision; shared by ``paraxial/parabasal`` and the
a1/a2 surface operators ``wave/surface_op/{thin,inverse_aim}``).

The start basis for a chief direction d (``initial_basis``) is the minimal rotation taking global +z to d
applied to the global x axis (an on-axis chief keeps the global axes); travelling −z it is a half turn
about x. Near −z the Rodrigues term divides by ``1 + d·z``, so ``e_x`` is re-orthogonalised against d
(Gram–Schmidt) and ``e_y = d × e_x`` keeps the pair orthonormal (fix-i3-paraxial).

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

__all__ = ["HALF_TURN_TOL", "initial_basis", "min_rotation", "transport_basis"]

HALF_TURN_TOL = 1e-12
"""``1 + d·z`` at or below this takes the half-turn start basis."""
_Z = np.array([0.0, 0.0, 1.0])
_GLOBAL_X = np.array([[1.0, 0.0, 0.0]])


def min_rotation(rows: F64, d: F64, d2: F64) -> F64:
    """Rows (k, 3) rotated by the minimal rotation taking unit ``d`` to unit ``d2`` (Rodrigues,
    ``v′ = c·v + a × v + (a·v)·a/(1 + c)`` with ``a = d × d2``, ``c = d·d2``). ``ValueError`` when d2 = −d
    (the rotation axis is undefined)."""
    a = np.cross(d, d2)
    c = float(d @ d2)
    if 1.0 + c <= 0.0:
        raise ValueError("direction reversal: the minimal rotation is undefined")
    return c * rows + np.cross(a, rows) + np.outer(rows @ a, a) / (1.0 + c)


def initial_basis(d: F64) -> F64:
    """Start basis (2, 3) for the unit chief direction ``d`` (module docstring)."""
    if 1.0 + float(d @ _Z) <= HALF_TURN_TOL:  # travelling −z: half turn about x
        ex = _GLOBAL_X[0]
    else:
        ex = min_rotation(_GLOBAL_X, _Z, d)[0]
    ex = ex - float(ex @ d) * d
    ex = ex / np.linalg.norm(ex)
    return np.stack([ex, np.cross(d, ex)])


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
