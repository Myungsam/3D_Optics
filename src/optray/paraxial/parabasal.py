"""Parabasal 4×4 matrices around a traced chief ray (M3b, ParabasalMatricesFn, PropagateQFn, F-asm-7).

Coordinates are reduced, ``[x, y, n·u_x, n·u_y]`` (e2, det = 1), on tangent planes through the
chief-ray hit point P of each surface: the input plane is normal to the incoming chief direction d,
the output plane to the outgoing d′. ``u`` is the direction-cosine component along the plane's
basis vector and ``n`` the **positive** medium index of ``glass.indices`` (the transported basis
carries the fold, so no signed index is needed). A gap of chief-ray length L in index n is then
``[[I, (L/n)·I], [0, I]]`` (not returned).

Transverse basis transport (plan M3b), rows ``(e_x, e_y)`` of a (2, 3) array, always right-handed
(``e_x × e_y = d``):

- start: the minimal rotation taking global +z to the first chief direction, applied to the global
  x and y axes (an on-axis chief keeps the global axes);
- refraction, PARAXIAL and COORDBRK: the minimal (Rodrigues) rotation taking d to d′; identity when
  the direction does not change;
- mirror (lead decision, shared with ``wave/surface_op`` a1/a2): ``e_x′ = e_x − 2(e_x·N)N`` with the
  surface normal ``N ∥ d − d′`` (Gram–Schmidt against d′ only removes round-off), ``z′ = d′`` and
  ``e_y′ = d′ × e_x′``. A reflection reverses handedness, so ``e_y′`` is the negative of the reflected
  ``e_y``: at a mirror the x block keeps the e2 sign and the y block is negated (a flat fold gives
  ``x → x``, ``y → −y``). Focal distances ``−n′·A/C`` per axis do not depend on this sign.

Each 4×4 is refraction-only and comes from central differences (± each reduced input coordinate,
``eps = (mm, rad)``) of rays started on the input tangent plane and traced through that one surface
with apertures removed (parabasal optics is local; D20 clipping is the field's business). The hit
and new direction are carried along the ray to the output tangent plane. The 8-ray difference at
``eps`` is Richardson-extrapolated with a second set at ``eps/2`` (16 rays, one trace): the true
surface map has third-order terms (e.g. ``x′ = x + c·k·x³/2`` at a sphere, k = (n′ − n)·c/n′) that
leave an O((c·eps)²) error, 2.4e-8 in the symplectic norm ‖MᵀJM − J‖ on 45-089 S1 (R = 4.1 mm) —
above the 1e-8 gate. The extrapolated error is O(eps⁴): symplectic norm ≤ 1e-11 on the fixtures (3.1e-12 at worst; CCR
parabasal).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import PARABASAL_EPS, RayBundle, RayFailure, TraceResult
from optray.contracts.zmx_types import LensSystem
from optray.trace.tracer import trace

F64 = NDArray[np.float64]

_Z = np.array([0.0, 0.0, 1.0])
_GLOBAL_XY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
HALF_TURN_TOL = 1e-12
"""``1 + d·z`` at or below this takes the half-turn start basis."""
_RICHARDSON_SCALES = (1.0, 0.5)
"""Central differences at ``eps`` and ``eps/2``, combined as ``(4·M(eps/2) − M(eps))/3``."""


def _min_rotation(basis: F64, d: F64, d2: F64) -> F64:
    """Rows of ``basis`` rotated by the minimal rotation taking unit ``d`` to unit ``d2`` (Rodrigues,
    ``v′ = c·v + a × v + (a·v)·a/(1 + c)`` with ``a = d × d2``, ``c = d·d2``; needs ``c > −1``)."""
    a = np.cross(d, d2)
    c = float(d @ d2)
    return c * basis + np.cross(a, basis) + np.outer(basis @ a, a) / (1.0 + c)


def _initial_basis(d: F64) -> F64:
    """Start basis for unit ``d``. Near −z the Rodrigues term divides by ``1 + d·z``, so the x row is
    re-orthogonalised against ``d`` (Gram–Schmidt) and ``e_y = d × e_x`` keeps the pair orthonormal."""
    if 1.0 + float(d @ _Z) <= HALF_TURN_TOL:  # travelling −z: half turn about x
        ex = np.array([1.0, 0.0, 0.0])
    else:
        ex = _min_rotation(_GLOBAL_XY, _Z, d)[0]
    ex = ex - float(ex @ d) * d
    ex /= np.linalg.norm(ex)
    return np.stack([ex, np.cross(d, ex)])


def _reflected_basis(basis: F64, d: F64, d2: F64) -> F64:
    normal = d - d2
    norm = float(np.linalg.norm(normal))
    if norm == 0.0:
        raise ValueError("grazing reflection: the mirror normal is undefined")
    normal /= norm
    ex = basis[0] - 2.0 * float(basis[0] @ normal) * normal
    ex -= float(ex @ d2) * d2
    ex /= np.linalg.norm(ex)
    return np.stack([ex, np.cross(d2, ex)])


def _chief_rows(chief: TraceResult) -> tuple[F64, F64]:
    """Chief positions and directions per row, (rows, 3); ``ValueError`` unless one valid ray."""
    if chief.pos.ndim != 3 or chief.pos.shape[1] != 1:
        raise ValueError(f"chief must hold exactly one ray, got {chief.pos.shape[1:-1]}")
    if not bool(chief.valid[0]):
        reason = RayFailure(int(chief.fail_reason[0])).name
        raise ValueError(f"chief ray failed at surface {int(chief.fail_surface[0])} ({reason})")
    return chief.pos[:, 0], chief.dir[:, 0]


def tangent_bases(system: LensSystem, chief: TraceResult) -> list[tuple[F64, F64]]:
    """(input, output) transverse bases, each (2, 3) rows ``(e_x, e_y)`` in global coordinates, of the
    tangent planes of entry j = surface ``chief.start_surface + j`` (module docstring). Entry j's
    output basis is entry j + 1's input basis. These are the axes of ``parabasal_matrices``."""
    _, dirs = _chief_rows(chief)
    basis = _initial_basis(dirs[0])
    out: list[tuple[F64, F64]] = []
    for j in range(dirs.shape[0] - 1):
        d, d2 = dirs[j], dirs[j + 1]
        if system.surfaces[chief.start_surface + j].is_mirror:
            new = _reflected_basis(basis, d, d2)
        else:
            new = _min_rotation(basis, d, d2)
        out.append((basis, new))
        basis = new
    return out


def parabasal_matrices(
    system: LensSystem,
    chief: TraceResult,
    wl_um: float,
    glass: GlassProvider,
    eps: tuple[float, float] = PARABASAL_EPS,
) -> list[F64]:
    """ParabasalMatricesFn: one refraction-only reduced 4×4 per traced surface (module docstring);
    entry j is surface ``chief.start_surface + j``. Raises ``ValueError`` for a failed or multi-ray
    chief, a non-positive ``eps`` or a perturbed ray that fails at its surface."""
    d_pos, d_dir = (float(e) for e in eps)
    if not (math.isfinite(d_pos) and d_pos > 0.0 and 0.0 < d_dir < 1.0):
        raise ValueError(f"eps must be positive (mm, rad < 1), got {eps!r}")
    pos, dirs = _chief_rows(chief)
    media = glass.indices(system, wl_um)
    free = replace(system, surfaces=tuple(replace(s, apertures=()) for s in system.surfaces))
    # one-surface-deep sub-system per entry: row 1 of the trace is surface k, later surfaces are not needed
    first = chief.start_surface
    free_to = {k: replace(free, surfaces=free.surfaces[: k + 1]) for k in range(first, first + len(pos) - 1)}
    out: list[F64] = []
    for j, (b_in, b_out) in enumerate(tangent_bases(system, chief)):
        k = chief.start_surface + j
        p, d_in, d_out = pos[j + 1], dirs[j], dirs[j + 1]
        n_in, n_out = media[max(k - 1, 0)], media[k]
        starts, starts_dir = [], []
        for h in _RICHARDSON_SCALES:
            signs = np.array([h, -h])
            # ray pairs (+, −) for x, y, then n·u_x, n·u_y on the input tangent plane through P
            starts += [p + np.outer(signs, d_pos * b) for b in b_in] + [np.tile(p, (4, 1))]
            cos_dir = math.sqrt(1.0 - (h * d_dir) ** 2)
            starts_dir += [np.tile(d_in, (4, 1))] + [cos_dir * d_in + np.outer(signs, d_dir * b) for b in b_in]
        rays = RayBundle(np.concatenate(starts), np.concatenate(starts_dir), wl_um, surface_index=k)
        res = trace(free_to[k], rays, glass, start_surface=k)
        hit, d2 = res.pos[1], res.dir[1]
        if not np.all(np.isfinite(d2)):
            reason = RayFailure(int(res.fail_reason[~np.isfinite(d2).all(axis=1)][0])).name
            raise ValueError(f"parabasal ray failed at surface {k} ({reason})")
        to_plane = -((hit - p) @ d_out) / (d2 @ d_out)
        land = hit + to_plane[:, None] * d2 - p
        coords = np.concatenate([land @ b_out.T, n_out * (d2 @ b_out.T)], axis=1)  # (16, 4)
        steps = np.array([d_pos, d_pos, n_in * d_dir, n_in * d_dir])
        full, half = (
            (coords[i : i + 8 : 2] - coords[i + 1 : i + 8 : 2]).T / (2.0 * h * steps)
            for i, h in zip((0, 8), _RICHARDSON_SCALES, strict=True)
        )
        out.append((4.0 * half - full) / 3.0)
    return out


def propagate_Q(Q: NDArray[np.complex128], M4: NDArray[np.float64]) -> NDArray[np.complex128]:
    """PropagateQFn: ``Q′ = (A Q + B)(C Q + D)⁻¹`` with the 2×2 blocks of the reduced ``M4``
    (Q = q/n, D10)."""
    q = np.asarray(Q, dtype=np.complex128)
    m = np.asarray(M4, dtype=np.float64)
    if q.shape != (2, 2) or m.shape != (4, 4):
        raise ValueError(f"Q must be (2, 2) and M4 (4, 4), got {q.shape} and {m.shape}")
    a, b, c, d = m[:2, :2], m[:2, 2:], m[2:, :2], m[2:, 2:]
    return (a @ q + b) @ np.linalg.inv(c @ q + d)
