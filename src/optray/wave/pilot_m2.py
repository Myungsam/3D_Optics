"""Routing pilot from the second moments of an element's ray fan (W5 P3; plan §2.3(b) pilot, ISO 11146 moments).

The paraxial (parabasal) pilot routes a well-corrected beam well, but not one that leaves an element with strong
aberration: a 2.5 µm fiber at 46.3 mm into LA1131 (curved side first, filled to r ≈ 11 mm) leaves nearly collimated
with rim rays 33 mrad off, and the paraxial pilot sends its free segment through a 34 µm virtual waist at s = −625 mm
on a beam-following grid that keeps 37 % of the power. :func:`fit_route` replaces that pilot by one
fitted to the beam that the element actually makes, from rays traced through it (never from the field, so it does
not depend on apertures, AC-10).

Inputs: per ray its landing point ``xy`` on the output plane (frame axes, mm), its reduced direction
``u = n·(α, β)`` there and its weight (the input intensity it carries; a ray tube keeps its power).

1. Reference sphere: the curvatures ``c = (1/R_x, 1/R_y)`` along the frame axes of the exact sphere
   (:func:`sphere_cosines`, the ``sphere_exact`` normals) that minimise the largest residual direction
   ``|u − n·(α, β)_ref|`` over the lit rays (weight ≥ ``LIT_WEIGHT`` of the peak, a2's lit amplitude), started from
   the least-squares curvature. The field is sampled against this sphere, so the residual phase gradient is
   ``k0·|δu|`` and its Nyquist ratio on pitch ``d`` is ``k0·max|δu|·d / NYQUIST_GRADIENT_LIMIT``
   (:func:`nyquist_ratio`). LA1131 at w = 5 mm: 5.5 mrad, ratio 0.50 at the 14.6 µm pitch where a2 against its
   paraxial sphere still read 1.95 (2048² cap); the fiber above: 9.7 mrad (33 mrad against a least-squares line).
2. Embedded Gaussian (ISO 11146 second moments): ``Σxx`` the centred position covariance, ``D`` the centred
   covariance of the residual directions plus the spread the beam already had, ``m2_in²·Σxx⁻¹/(4k0²)``
   (``m2_in = 1``: the diffraction of an ideal beam of that size; variances of independent spreads add). Then
   ``Q⁻¹ = n·diag(c) − i·G`` with ``G = Σxx⁻¹ # D`` (matrix geometric mean). In one dimension
   ``G = √D/σx``: the Gaussian with the beam's size and its spread around the reference sphere, M² times
   diffraction (``M² = 2k0·σx·√D``), i.e. the embedded beam ``w = W/M`` with the real Rayleigh range. ``G`` keeps
   the cross terms of an astigmatic, rotated spread; the real part is the reference sphere, so pop4 never moves
   the field off it (its waist is within zR of the sphere centre whenever the plane is POP ``out``).
3. ``m2``: the largest principal ``2k0·√eig(Σxx·D)`` (≥ 1). The pipeline uses the fit only when it exceeds
   ``M2_ROUTE_MIN`` (or the beam already carried an M² from an earlier element); a well-corrected element keeps its
   paraxial pilot unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from optray.contracts.wave_types import NYQUIST_GRADIENT_LIMIT

__all__ = ["LIT_WEIGHT", "M2_ROUTE_MIN", "RouteFit", "fit_route", "nyquist_ratio", "sphere_cosines"]

F64 = NDArray[np.float64]

M2_ROUTE_MIN = 2.0  # embedded M² above which the fitted pilot routes instead of the paraxial one
LIT_WEIGHT = 1e-6  # ray weight (input intensity / peak) counted as lit: amplitude 1e-3, a2's LIT_REL
MINIMAX_XTOL_REL = 1e-6  # Nelder-Mead tolerance on the curvatures, relative to the least-squares curvature


@dataclass(frozen=True)
class RouteFit:
    """Fitted reference sphere and embedded pilot of an element's output beam (module docstring)."""

    curvature: tuple[float, float]  # 1/R_x, 1/R_y of the reference sphere (mm⁻¹, 0 = flat), frame axes
    q: NDArray[np.complex128]  # embedded reduced Q (2×2): Re Q⁻¹ = n·diag(curvature), Im from the moments
    m2: float  # largest principal embedded M²
    residual: float  # max |δu| over the lit rays against the reference sphere (reduced direction, rad)


def sphere_cosines(x: F64, y: F64, c: tuple[float, float]) -> tuple[F64, F64]:
    """Direction cosines of the ``sphere_exact`` normals with curvatures ``c = (1/R_x, 1/R_y)`` at plane points
    (the gradient of the anamorphic F of contract wave_types; a zero curvature is a flat axis)."""
    cx, cy = c
    tx2, ty2 = (x * cx) ** 2, (y * cy) ** 2
    st, sx, sy = np.sqrt(1.0 + tx2 + ty2), np.sqrt(1.0 + tx2), np.sqrt(1.0 + ty2)
    # ½·R_y·x·c_x²·(1/st − 1/sx) of the contract formula without the 1/c_y: (1/st − 1/sx)/c_y = −y²c_y/(st·sx·(sx+st))
    a = 0.5 * x * cx * (1.0 / st + 1.0 / sx) - 0.5 * x * cx * cx * y * y * cy / (st * sx * (sx + st))
    b = 0.5 * y * cy * (1.0 / st + 1.0 / sy) - 0.5 * y * cy * cy * x * x * cx / (st * sy * (sy + st))
    return a, b


def _sqrtm_sym(m: F64) -> F64:
    vals, vecs = np.linalg.eigh(0.5 * (m + m.T))
    return (vecs * np.sqrt(np.clip(vals, 0.0, None))) @ vecs.T


def _geomean(a: F64, b: F64) -> F64:
    """Matrix geometric mean ``a # b = a^½ (a^-½ b a^-½)^½ a^½`` of symmetric positive definite matrices."""
    ra = _sqrtm_sym(a)
    ri = np.linalg.inv(ra)
    g = ra @ _sqrtm_sym(ri @ b @ ri) @ ra
    return 0.5 * (g + g.T)


def fit_route(xy: F64, u: F64, weight: F64, n: float, k0: float, m2_in: float = 1.0) -> RouteFit | None:
    """Reference sphere and embedded pilot of the rays (module docstring); None without two lit rays per axis."""
    lit = weight >= LIT_WEIGHT * float(weight.max(initial=0.0))
    if np.count_nonzero(lit) < 4:
        return None
    x, y, w = xy[lit, 0], xy[lit, 1], weight[lit]
    ux, uy = u[lit, 0], u[lit, 1]
    sxx, syy = float(np.sum(w * x * x)), float(np.sum(w * y * y))
    if not (sxx > 0.0 and syy > 0.0):
        return None
    c0 = np.array([np.sum(w * x * ux) / (n * sxx), np.sum(w * y * uy) / (n * syy)])

    hx, hy = 0.5 * x, 0.5 * y  # sphere_cosines' leading factors, the same operations in the same order (bit for bit)

    seen: dict[bytes, float] = {}

    def worst(c: F64) -> float:
        """``max |u − n·(a, b)|`` with ``(a, b) = sphere_cosines(x, y, c)``, written out so the Nelder-Mead calls share
        its common terms (1 + t_x², 1/s_t, ½·x and ½·y), and kept per point: once the simplex has shrunk to the float
        resolution Nelder-Mead asks for the same few points again (45-089 preview: 1304 calls, 270 distinct points)."""
        key = np.asarray(c, dtype=np.float64).tobytes()
        hit = seen.get(key)
        if hit is not None:
            return hit
        cx, cy = float(c[0]), float(c[1])
        tx2, ty2 = (x * cx) ** 2, (y * cy) ** 2
        px = 1.0 + tx2
        st, sx, sy = np.sqrt(px + ty2), np.sqrt(px), np.sqrt(1.0 + ty2)
        inv_st = 1.0 / st
        hxc, hyc = hx * cx, hy * cy
        a = hxc * (inv_st + 1.0 / sx) - hxc * cx * y * y * cy / (st * sx * (sx + st))
        b = hyc * (inv_st + 1.0 / sy) - hyc * cy * x * x * cx / (st * sy * (sy + st))
        value = seen[key] = float(np.max(np.hypot(ux - n * a, uy - n * b)))
        return value

    scale = max(float(np.max(np.abs(c0))), 1e-12)
    simplex = np.array([c0, c0 + [0.1 * scale, 0.0], c0 + [0.0, 0.1 * scale]])
    opts = {"initial_simplex": simplex, "xatol": MINIMAX_XTOL_REL * scale, "fatol": 0.0, "maxiter": 400}
    best = minimize(worst, c0, method="Nelder-Mead", options=opts)
    c = best.x if best.fun <= worst(c0) else c0
    curv = (float(c[0]), float(c[1]))
    a, b = sphere_cosines(x, y, curv)
    du = np.stack([ux - n * a, uy - n * b], axis=1)
    pos = np.stack([x, y], axis=1)
    tot = float(w.sum())
    mean_x, mean_u = (w @ pos) / tot, (w @ du) / tot
    dx, dd = pos - mean_x, du - mean_u
    cov_x = (dx * w[:, None]).T @ dx / tot
    cov_u = (dd * w[:, None]).T @ dd / tot
    if np.linalg.det(cov_x) <= 0.0:
        return None
    inv_x = np.linalg.inv(cov_x)
    spread = cov_u + (m2_in * m2_in / (4.0 * k0 * k0)) * inv_x
    g = _geomean(inv_x, spread)
    q_inv = n * np.diag(curv) - 1j * g
    eig = np.linalg.eigvals(cov_x @ spread).real
    m2 = 2.0 * k0 * math.sqrt(max(float(eig.max()), 0.0))
    residual = float(np.max(np.hypot(du[:, 0], du[:, 1])))
    return RouteFit(curv, np.linalg.inv(q_inv), m2, residual)


def nyquist_ratio(fit: RouteFit, k0: float, d: float) -> float:
    """Largest residual phase step per pixel of pitch ``d`` against the fitted sphere, over the π/2 limit."""
    return k0 * fit.residual * d / NYQUIST_GRADIENT_LIMIT
