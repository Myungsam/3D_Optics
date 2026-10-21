"""Global surface vertex frames and the unfolded path coordinate s (plan §3.1, M2, F13, D19).

Frame chain (Zemax sequential convention). For surface k with pre-frame ``P_k`` (the
coordinate system arriving at the surface):

- surface frame ``S_k = P_k · B_k · C_k`` where ``B_k`` is the SCBD (``Surface.before``) and
  ``C_k`` the COORDBRK PARM 1–6 break (identity for other kinds). A COORDBRK's frame is the
  coordinate system *after* its break; its DISZ is measured along that frame's z;
- post frame ``Q_k = S_k · A_k``: ``A_k`` is the SCAD (``Surface.after``) when present.
  Without a SCAD the SCBD "after" rule decides (F13, fixed later by the W3 oracle):
  ``"keep"`` → ``A_k = I`` (the SCBD carries on to the next surface),
  ``"restore"`` → ``A_k = B_k⁻¹`` (Zemax "reverse": the coordinate system returns);
- next pre-frame ``P_{k+1} = Q_k · T(0, 0, DISZ_k)``.

MIRROR surfaces do not change the frame: after a mirror Zemax keeps the coordinate system
and the DISZ sign carries the fold (negative thickness goes along −z).

SURF 0 is the object plane, placed only by ``DISZ_0`` and its SCAD (if any): an SCBD on SURF 0
is ignored under both ``scbd_after`` rules (it would move the object plane but not the object-space axis,
which is global +z).

Global origin: ``P_1`` is the identity, so the object-space axis is global +z and SURF 1's
pre-SCBD vertex is the origin (D19 s = 0). SURF 0 is placed upstream by ``DISZ_0`` (the
origin may be ``-inf``). Frames after an infinite intermediate gap are non-finite.

Decenter order (Zemax): ``order = 0`` decenters x, y then tilts about x, y, z;
``order = 1`` tilts about z, y, x then decenters. Tilts are right-handed rotations of the
local axes, so ``+tx`` turns the local z axis toward −y. ``(d, 0)`` followed by
``(−d, 1)`` restores the frame exactly.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from optray.contracts.optics_types import Frame
from optray.contracts.zmx_types import Decenter, LensSystem, Surface

ScbdAfterRule = Literal["keep", "restore"]
SCBD_AFTER_RULES: tuple[ScbdAfterRule, ...] = ("keep", "restore")
DEFAULT_SCBD_AFTER: ScbdAfterRule = "keep"
"""Provisional default; MPD124-M01 (OAP focus) and PS810-A (wedge) geometry favour ``keep``.
The W3 SCBD oracle (``tests/decisions/test_scbd_semantics.py``) fixes the final rule."""

AXIS_ZERO_TOL = 1e-12
"""Axis direction cosines below this are rounding residue (cos 90 deg = 6e-17) when stepping by an infinite DISZ."""

F64 = NDArray[np.float64]
_Rigid = tuple[F64, F64]  # (3×3 rotation, origin): local -> global

_IDENTITY: _Rigid = (np.eye(3), np.zeros(3))


def _rotation(axis: int, deg: float) -> F64:
    """Right-handed rotation of the local axes about local axis ``axis`` (0 = x, 1 = y, 2 = z)."""
    r = np.eye(3)
    if deg == 0.0:
        return r
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r[i, i] = c
    r[i, j] = -s
    r[j, i] = s
    r[j, j] = c
    return r


def _compose(a: _Rigid, b: _Rigid) -> _Rigid:
    """``a · b``: ``b`` is expressed in ``a``'s local coordinates."""
    return a[0] @ b[0], a[0] @ b[1] + a[1]


def _inverse(a: _Rigid) -> _Rigid:
    rt = a[0].T
    return rt, -(rt @ a[1])


def _advance(a: _Rigid, t: float) -> _Rigid:
    """Translate along local z by ``t`` (``t`` may be ±inf: axis components below
    ``AXIS_ZERO_TOL`` count as zero so a rounding residue cannot become ±inf)."""
    z = a[0][:, 2]
    if math.isinf(t):
        z = np.where(np.abs(z) < AXIS_ZERO_TOL, 0.0, z)
    with np.errstate(invalid="ignore"):
        step = np.where(z == 0.0, 0.0, z * t)
    return a[0], a[1] + step


def decenter_transform(d: Decenter) -> _Rigid:
    """Rigid transform of one SCBD/SCAD/COORDBRK break, as (rotation, origin) in the old frame."""
    if d.order not in (0, 1):
        raise ValueError(f"Decenter.order must be 0 or 1, got {d.order}")
    shift: _Rigid = (np.eye(3), np.array([d.dx, d.dy, 0.0]))
    tilt = _rotation(0, d.tx_deg) @ _rotation(1, d.ty_deg) @ _rotation(2, d.tz_deg)
    if d.order == 0:
        return _compose(shift, (tilt, np.zeros(3)))
    tilt = _rotation(2, d.tz_deg) @ _rotation(1, d.ty_deg) @ _rotation(0, d.tx_deg)
    return _compose((tilt, np.zeros(3)), shift)


def coordbrk_decenter(surface: Surface) -> Decenter:
    """COORDBRK PARM 1–6 (dx, dy, tx, ty, tz, order) -> :class:`Decenter`; a non-zero order is 1."""
    dx, dy, tx, ty, tz, order = surface.parm_dense(6)
    return Decenter(dx, dy, tx, ty, tz, 0 if order == 0.0 else 1)


def _surface_and_after(surface: Surface, scbd_after: ScbdAfterRule) -> tuple[_Rigid, _Rigid]:
    """(``B·C`` before-surface transform, ``A`` after-surface transform) of one surface."""
    before = _IDENTITY if surface.before is None else decenter_transform(surface.before)
    at = before
    if surface.kind == "COORDBRK":
        at = _compose(before, decenter_transform(coordbrk_decenter(surface)))
    if surface.after is not None:
        after = decenter_transform(surface.after)
    elif scbd_after == "restore":
        after = _inverse(before)
    else:
        after = _IDENTITY
    return at, after


def _to_frame(a: _Rigid) -> Frame:
    r, o = a
    rows = tuple((float(r[i, 0]), float(r[i, 1]), float(r[i, 2]), float(o[i])) for i in range(3))
    return Frame((rows[0], rows[1], rows[2], (0.0, 0.0, 0.0, 1.0)))


def surface_frames(system: LensSystem, *, scbd_after: ScbdAfterRule = DEFAULT_SCBD_AFTER) -> list[Frame]:
    """Global local→global vertex frame of every surface (see the module docstring).

    ``scbd_after`` selects the post-SCBD rule used when a surface has no SCAD.
    """
    if scbd_after not in SCBD_AFTER_RULES:
        raise ValueError(f"scbd_after must be one of {SCBD_AFTER_RULES}, got {scbd_after!r}")
    surfaces = system.surfaces
    if not surfaces:
        return []
    frames: list[_Rigid] = []

    # SURF 0, backwards from P_1 = I: Q_0 = T(−DISZ_0), S_0 = Q_0 · A_0⁻¹.
    after0 = _IDENTITY if surfaces[0].after is None else decenter_transform(surfaces[0].after)
    frames.append(_compose(_advance(_IDENTITY, -surfaces[0].thickness), _inverse(after0)))

    pre = _IDENTITY
    for surface in surfaces[1:]:
        at, after = _surface_and_after(surface, scbd_after)
        here = _compose(pre, at)
        frames.append(here)
        pre = _advance(_compose(here, after), surface.thickness)
    return [_to_frame(f) for f in frames]


def vertex_s_mm(system: LensSystem) -> list[float]:
    """Unfolded vertex s per surface (D19): ``s[0] = −DISZ_0`` (may be −inf), ``s[1] = 0``,
    ``s[k] = s[k−1] + |DISZ_{k−1}|``."""
    surfaces = system.surfaces
    if not surfaces:
        return []
    s = [-surfaces[0].thickness]
    acc = 0.0
    for k in range(1, len(surfaces)):
        if k > 1:
            acc += abs(surfaces[k - 1].thickness)
        s.append(acc)
    return s
