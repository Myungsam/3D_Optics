"""Mondal (book) ABCD matrices, convention e1 (decision (e)).

Ray vector ``[y, θ]`` (θ is the plain ray angle, not n·θ), so the refraction matrix has
``det = n/n′`` and a chain has ``det = n_in/n_out``. The internal standard is the reduced form
``[y, n·θ]`` (``paraxial/reduced.py``, ``det = 1``); :func:`to_reduced` converts e1 to it:
``M_e2 = diag(1, n_out)·M_e1·diag(1, 1/n_in)``. This module serves the lens-data tab and
cross-checks only. The system chain is ``M = M_n ⋯ M_2 M_1``.

Sign convention of the rest of the project (D18): fields go as exp(+iωt − ikz). Nothing in
this module depends on it, because ray matrices carry no phase.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import AxisName, ElementMatrix
from optray.contracts.zmx_types import PARAXIAL_FOCAL_PARM, LensSystem, Surface


def translation(d: float) -> NDArray[np.float64]:
    """Free-space propagation over ``d`` (book eq. 1.7): ``[[1, d], [0, 1]]``."""
    return np.array([[1.0, d], [0.0, 1.0]])


def refraction(n: float, n_prime: float, radius: float) -> NDArray[np.float64]:
    """Refraction at a spherical surface n -> n′ (book eq. 1.38).

    ``[[1, 0], [−Δn/(n′R), n/n′]]`` with ``Δn = n′ − n``; ``radius = math.inf`` is a plane.
    A mirror is ``n′ = −n``.
    """
    inv_r = 0.0 if math.isinf(radius) else 1.0 / radius
    return np.array([[1.0, 0.0], [-(n_prime - n) * inv_r / n_prime, n / n_prime]])


def thin_lens(f: float) -> NDArray[np.float64]:
    """Thin lens ``[[1, 0], [−1/f, 1]]`` (``f = math.inf`` is the identity)."""
    inv_f = 0.0 if math.isinf(f) else 1.0 / f
    return np.array([[1.0, 0.0], [-inv_f, 1.0]])


def thick_lens(
    n_lens: float, r1: float, r2: float, thickness: float, n_surround: float = 1.0
) -> NDArray[np.float64]:
    """Thick lens as refraction · translation · refraction, ``M = M_2 · T · M_1``."""
    m1 = refraction(n_surround, n_lens, r1)
    m2 = refraction(n_lens, n_surround, r2)
    return m2 @ translation(thickness) @ m1


def to_reduced(M: NDArray[np.float64], n_in: float, n_out: float) -> NDArray[np.float64]:
    """e1 -> e2: ``diag(1, n_out)·M·diag(1, 1/n_in)``; ``det = 1`` when ``det M = n_in/n_out``."""
    return np.diag([1.0, n_out]) @ np.asarray(M, dtype=np.float64) @ np.diag([1.0, 1.0 / n_in])


def _curvature(surface: Surface, axis: AxisName) -> float:
    """Paraxial curvature along ``axis``; TOROIDAL is a cylinder flat in x (finding F6)."""
    if surface.kind == "TOROIDAL" and axis == "x":
        return 0.0
    return surface.curv


def element_matrices(
    system: LensSystem, wl_um: float, glass: GlassProvider, axis: AxisName
) -> list[ElementMatrix]:
    """Unreduced e1 matrices ``(label, 2×2, s_mm)`` from SURF 1 on (``s = 0`` at the SURF 1 vertex, D19).

    Each surface gives its refraction (PARAXIAL: thin lens, COORDBRK: none), followed by the
    translation to the next surface when the gap is finite and the surface is not the last one.
    A mirror flips the sign of the running index; thicknesses are used as stored (negative
    after a mirror), so ``d/n`` stays positive after conversion with :func:`to_reduced`.
    """
    surfaces = system.surfaces
    indices = glass.indices(system, wl_um)
    n_cur = indices[0]
    s = 0.0
    out: list[ElementMatrix] = []
    last = len(surfaces) - 1
    for k in range(1, len(surfaces)):
        surf = surfaces[k]
        n_before = n_cur
        if surf.kind == "PARAXIAL":
            f = dict(surf.parm).get(PARAXIAL_FOCAL_PARM, math.inf)
            out.append((f"S{k} paraxial", thin_lens(f), s))
        elif surf.kind != "COORDBRK":
            n_cur = -n_before if surf.is_mirror else math.copysign(indices[k], n_before)
            c = _curvature(surf, axis)
            radius = math.inf if c == 0.0 else 1.0 / c
            label = f"S{k} mirror" if surf.is_mirror else f"S{k} refraction"
            out.append((label, refraction(n_before, n_cur, radius), s))
        d = surf.thickness
        if k < last and math.isfinite(d):
            out.append((f"T{k}", translation(d), s))
            s += abs(d)
    return out
