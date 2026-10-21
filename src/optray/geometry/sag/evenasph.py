"""EVENASPH surface geometry in the surface-local frame (vertex at origin, +z axis).

Sag (Zemax Even Asphere; plan §3.1 ``Surface.parm`` and M2: PARM 1-8 = r²…r¹⁶)::

    z(x, y) = c r² / (1 + sqrt(1 - (1 + k) c² r²)) + Σ_{i=1..8} α_i r^(2i),  α_i = PARM i

Everything is vectorized over ray arrays and works in the local frame; applying
``surface_frames`` is the caller's job. All lengths are mm.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from optray.contracts.optics_types import RayFailure
from optray.contracts.zmx_types import Surface

NEWTON_TOL_MM = 1e-12
NEWTON_MAX_ITER = 30

F64 = NDArray[np.float64]


def _alphas(surface: Surface) -> F64:
    a = np.zeros(8)
    for i, v in surface.parm:
        if 1 <= i <= 8:
            a[i - 1] = v
    return a


def _sag_dzds(surface: Surface, s: F64) -> tuple[F64, F64]:
    """Return (z, dz/d(r²)) for s = r². NaN where the conic root is imaginary."""
    c, k = surface.curv, surface.conic
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.sqrt(1.0 - (1.0 + k) * c * c * s)
        z = c * s / (1.0 + q)
        dz = c / (1.0 + q) + c * s * (1.0 + k) * c * c / (2.0 * q * (1.0 + q) ** 2)
    a = _alphas(surface)
    poly = np.zeros_like(s)
    dpoly = np.zeros_like(s)
    for i in range(8, 0, -1):  # Horner on s
        poly = (poly + a[i - 1]) * s
        dpoly = dpoly * s + i * a[i - 1]
    return z + poly, dz + dpoly


def sag(surface: Surface, x: F64, y: F64) -> F64:
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    return _sag_dzds(surface, x * x + y * y)[0]


def sag_gradient(surface: Surface, x: F64, y: F64) -> tuple[F64, F64]:
    """(∂z/∂x, ∂z/∂y)."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    dz = _sag_dzds(surface, x * x + y * y)[1]
    return 2.0 * x * dz, 2.0 * y * dz


def normal(surface: Surface, x: F64, y: F64) -> F64:
    """Unit normal (..., 3) of F = z - sag(x, y), pointing toward +z."""
    gx, gy = sag_gradient(surface, x, y)
    n = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def intersect(
    surface: Surface, pos: F64, dir: F64, *, tol: float = NEWTON_TOL_MM, max_iter: int = NEWTON_MAX_ITER
) -> tuple[F64, F64, NDArray[np.int8]]:
    """Intersect rays ``pos + t·dir`` (local frame, (N, 3)) with the surface.

    Newton on f(t) = z(t) - sag(x(t), y(t)) starting at the vertex plane z = 0.
    Returns (t, hit points (N, 3), fail codes (N,) of ``RayFailure``). Rays with a
    non-finite iterate or r > semi_diameter at the solution are ``MISSED``; rays
    that do not reach ``tol`` are ``NO_CONVERGENCE``. t/points are NaN on failure.
    """
    pos = np.atleast_2d(np.asarray(pos, float))
    dir = np.atleast_2d(np.asarray(dir, float))
    ox, oy, oz = pos[:, 0], pos[:, 1], pos[:, 2]
    dx, dy, dz = dir[:, 0], dir[:, 1], dir[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        t = -oz / dz
        done = np.zeros(len(t), bool)
        for _ in range(max_iter):
            x, y = ox + t * dx, oy + t * dy
            z, dzds = _sag_dzds(surface, x * x + y * y)
            f = oz + t * dz - z
            fp = dz - 2.0 * dzds * (x * dx + y * dy)
            step = f / fp
            t = np.where(done, t, t - step)
            done |= ~(np.abs(step) > tol)  # NaN steps count as done (flagged below)
            if done.all():
                break
        x, y = ox + t * dx, oy + t * dy
        z = _sag_dzds(surface, x * x + y * y)[0]
        resid = np.abs(oz + t * dz - z)
    fail = np.zeros(len(t), np.int8)
    bad = ~np.isfinite(t) | ~np.isfinite(resid)
    fail[bad] = RayFailure.MISSED
    fail[~bad & (resid > max(tol, 1e-11) * 10)] = RayFailure.NO_CONVERGENCE
    fail[~bad & (fail == 0) & (np.hypot(x, y) > surface.semi_diameter)] = RayFailure.MISSED
    t = np.where(fail == 0, t, np.nan)
    pts = np.stack([x, y, oz + t * dz], axis=-1)
    pts[fail != 0] = np.nan
    return t, pts, fail
