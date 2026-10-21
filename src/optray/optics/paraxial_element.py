"""Ideal thin lens (``kind="PARAXIAL"``, D1): reduced ABCD, ray map and wave surface operator.

Sign convention (D18 rev2): phase = -k0*OPL, and the OPL of the element is ``-rho^2/(2f)``, so the
field transmission is ``exp(+i*k0*rho^2/(2f))``. A converging lens (f > 0) therefore focuses at
+f. ``f = inf`` is a plain plane (identity everywhere).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from optray.contracts.wave_types import Field, PilotState, PropResult
from optray.contracts.zmx_types import PARAXIAL_FOCAL_PARM, Aperture, Surface

__all__ = ["abcd", "deflect", "operator"]


def _focal_length(surface: Surface) -> float:
    if surface.kind != "PARAXIAL":
        raise ValueError(f"surface {surface.index} is {surface.kind}, not PARAXIAL")
    f = dict(surface.parm).get(PARAXIAL_FOCAL_PARM, math.inf)
    if f == 0.0 or math.isnan(f):
        raise ValueError(f"PARAXIAL surface {surface.index} has invalid focal length {f}")
    return float(f)


def abcd(surface: Surface) -> NDArray[np.float64]:
    """Reduced 2x2 ``[[1, 0], [-1/f, 1]]`` (identity for ``f = inf``)."""
    inv_f = 1.0 / _focal_length(surface)
    return np.array([[1.0, 0.0], [-inv_f, 1.0]])


def deflect(
    surface: Surface, pos_local: NDArray[np.float64], dir_local: NDArray[np.float64], n: float
) -> NDArray[np.float64]:
    """Directions after the thin lens, local frame: ``n*t' = n*t - h/f``, then renormalised.

    The slopes are taken along the propagation (Zemax convention, lead decision on R2 M4): for a ray
    travelling local -z, as after a mirror, ``t = d_xy/|dz|``, so f > 0 converges in either direction,
    as in ``paraxial.cardinal`` and the element OPL ``-rho^2/(2f)``. A direction in the lens plane
    (``dz = 0``) has no slope and raises ``ValueError``."""
    inv_f = 1.0 / _focal_length(surface)
    d = np.asarray(dir_local, dtype=np.float64)
    h = np.asarray(pos_local, dtype=np.float64)[:, :2]
    dz = d[:, 2]
    if np.any(dz == 0.0):
        raise ValueError(f"PARAXIAL surface {surface.index}: ray direction parallel to the lens plane")
    # local-z slopes; t' - t = -sign(dz)*h/(n f) is -h/(n f) in the propagation-oriented frame
    t = d[:, :2] / dz[:, None] - h * (np.sign(dz)[:, None] * inv_f / n)
    out = np.empty_like(d)
    out[:, :2] = t
    out[:, 2] = 1.0
    out *= (np.sign(dz) / np.linalg.norm(out, axis=1))[:, None]
    return out


def _edge(coord: NDArray[np.float64], half_width: float, pitch: float) -> NDArray[np.float64]:
    """1 inside ``|coord| <= half_width``, linear one-pixel ramp across the edge, 0 outside."""
    return np.clip((half_width - coord) / pitch + 0.5, 0.0, 1.0)


def _aperture_mask(ap: Aperture, x: NDArray[np.float64], y: NDArray[np.float64], dx: float, dy: float):
    xs, ys = x - ap.dx, y - ap.dy
    pitch = max(dx, dy)
    if ap.kind == "rect":
        inside = _edge(np.abs(xs), ap.a, dx) * _edge(np.abs(ys), ap.b, dy)
    else:
        a, b = ap.a, (ap.b if ap.kind == "ellip" else ap.a)
        # signed distance to the ellipse, first order; exact for circles
        r = np.hypot(xs / a, ys / b)
        scale = np.minimum(a, b)
        inside = np.clip((1.0 - r) * scale / pitch + 0.5, 0.0, 1.0)
        if ap.r_min > 0.0:
            inside = inside * np.clip((np.hypot(xs, ys) - ap.r_min) / pitch + 0.5, 0.0, 1.0)
    return 1.0 - inside if ap.obscuration else inside


class _ParaxialOperator:
    model = "thin"

    def __init__(self, surface: Surface) -> None:
        self._surface = surface
        self._abcd = abcd(surface)
        self._inv_f = 1.0 / _focal_length(surface)
        self.surface_index = surface.index

    def __call__(self, field: Field, pilot: PilotState) -> PropResult:
        if field.representation == "pupil_dc":
            raise ValueError("PARAXIAL operator needs a spatial field, not pupil_dc")
        ny, nx = field.u.shape
        x = ((np.arange(nx) - nx // 2) * field.dx)[None, :]
        y = ((np.arange(ny) - ny // 2) * field.dy)[:, None]
        rho2 = x * x + y * y
        mask = np.ones((ny, nx))
        for ap in self._surface.apertures:
            mask = mask * _aperture_mask(ap, x, y, field.dx, field.dy)

        ref_q = field.ref_Q
        if field.representation == "sphere_quad":
            # fold the lens phase into the reference: Re(Q'^-1) = Re(Q^-1) - 1/f
            assert ref_q is not None
            ref_q = np.linalg.inv(np.linalg.inv(ref_q) - self._inv_f * np.eye(2))
            u = field.u * mask
        else:
            u = field.u * np.exp(1j * field.k0_per_mm * self._inv_f * rho2 / 2.0) * mask
        new_field = replace(field, u=u.astype(np.complex64), ref_Q=ref_q)

        q_in = pilot.Q
        q_out = (self._abcd[0, 0] * q_in + self._abcd[0, 1] * np.eye(2)) @ np.linalg.inv(
            self._abcd[1, 0] * q_in + self._abcd[1, 1] * np.eye(2)
        )
        new_pilot = PilotState(q_out, pilot.s_mm, pilot.n, pilot.wl0_um, pilot.frame)
        return PropResult(field=new_field, pilot=new_pilot)


def operator(surface: Surface) -> _ParaxialOperator:
    """``SurfaceOperator`` of a PARAXIAL surface (planes = surface local z = 0)."""
    return _ParaxialOperator(surface)
