"""Chief-ray aiming (plan §3.1 ``trace/aiming.py``, AimChiefRayFn).

The chief ray is the ray from the object point that hits the STOP surface's local origin.

- Finite object (``SURF 0`` DISZ finite): ``obj_point_mm`` is the global object point (x, y, z). The
  unknown is an aim point in mm on the plane through the stop centre normal to the straight line
  from the object, so the forward-difference step is well scaled at any object distance (an object
  1e9 mm away is a valid stand-in for infinity). The returned ray starts at ``obj_point_mm``; launched
  from D mm away, a unit direction resolves the ray at the lens to about D·eps only.
  A virtual object (behind SURF 1, negative DISZ) gives a ray travelling +z whose line passes through
  the object point; the trace then has a negative path from the object to SURF 1 (R2 L2).
- Object at infinity: ``obj_point_mm`` is read as ``(field_x_deg, field_y_deg, ignored)``, each
  field angle in (−90, 90) deg. The ray direction is fixed, ``∝ (tan hx, tan hy, 1)`` (Zemax field
  angles), and the unknown is the launch position on the global plane ``z = 0`` (the SURF 1
  pre-SCBD vertex plane, D19).

The residual is the traced hit on the stop minus ``target_local``, in the stop's local x, y. It is solved by
damped Newton with a forward-difference Jacobian (one batched ``trace`` call per iteration). Aiming is geometric:
it traces a copy of the system without apertures (R2 M3, lead option 1), so an aperture before (or
at) the stop that vignettes the chief ray does not stop aiming; the caller's trace of the returned ray
reports ``VIGNETTED`` with the surface in ``fail_surface``. Failure raises ``ValueError`` with the
reason; nothing is returned for an unaimed ray.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import RayBundle, RayFailure
from optray.contracts.zmx_types import LensSystem
from optray.geometry.frames import surface_frames
from optray.trace.tracer import trace

F64 = NDArray[np.float64]

AIM_TOL_MM = 1e-9
"""Stop-centre residual accepted (``[operator].newton_tol_mm``)."""
AIM_MAX_ITER = 40
"""Damped Newton iterations (the undamped operator budget of 8 is not enough near rim vignetting)."""
FD_STEP = 1e-6
"""Forward-difference step on the unknowns, mm (aim point or launch position)."""
FIELD_LIMIT_DEG = 90.0
"""Field angles of an object at infinity must satisfy ``|h| < FIELD_LIMIT_DEG`` (tan is pi-periodic)."""
BACKTRACK_HALVINGS = 12
_PERTURB = np.array([[0.0, 0.0], [FD_STEP, 0.0], [0.0, FD_STEP]])


def _orthonormal_pair(d: F64) -> tuple[F64, F64]:
    helper = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(d, helper)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def aim_chief_ray(
    system: LensSystem,
    obj_point_mm: tuple[float, float, float],
    wl_um: float,
    glass: GlassProvider,
    *,
    target_local: tuple[float, float] = (0.0, 0.0),
) -> RayBundle:
    """AimChiefRayFn: one ray (N = 1) from ``obj_point_mm`` through the stop centre.

    ``target_local`` (contract v1.7) is the aim point in the stop's local x, y (default: the vertex); pass the
    stop aperture's decentre for an aperture that is not centred on the vertex.

    Raises ``ValueError`` when the stop has no finite frame, a field angle is outside (−90, 90) deg,
    no ray reaches the stop, the Jacobian is singular, or the residual does not fall below ``AIM_TOL_MM``.
    """
    stop = system.stop_index
    if stop < 1:
        raise ValueError("cannot aim a chief ray: the stop is the object surface")
    m = np.array(surface_frames(system)[stop].matrix)
    if not np.all(np.isfinite(m)):
        raise ValueError(f"cannot aim a chief ray: stop surface {stop} lies after an infinite gap")
    rot, origin = m[:3, :3], m[:3, 3]
    target = np.asarray(target_local, dtype=np.float64)
    if target.shape != (2,) or not np.all(np.isfinite(target)):
        raise ValueError(f"target_local must be two finite numbers (x, y), got {target_local!r}")
    obj = np.asarray(obj_point_mm, dtype=np.float64)
    if obj.shape != (3,) or not np.all(np.isfinite(obj[:2])):
        raise ValueError(f"obj_point_mm must be three numbers (x, y, z), got {obj_point_mm!r}")

    if math.isinf(system.surfaces[0].thickness):
        if not (abs(obj[0]) < FIELD_LIMIT_DEG and abs(obj[1]) < FIELD_LIMIT_DEG):
            raise ValueError(f"field angle must lie in (-90, 90) deg, got ({obj[0]}, {obj[1]})")
        d0 = np.array([math.tan(math.radians(obj[0])), math.tan(math.radians(obj[1])), 1.0])
        d0 /= np.linalg.norm(d0)
        p0 = np.array([origin[0], origin[1], 0.0])
        e1, e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])

        def launch(u: F64) -> tuple[F64, F64]:
            return p0 + u[0] * e1 + u[1] * e2, d0

        start = launch
    else:
        if not np.isfinite(obj[2]):
            raise ValueError(f"finite object needs a finite z, got {obj_point_mm!r}")
        d0 = origin - obj
        norm = np.linalg.norm(d0)
        if norm == 0.0:
            raise ValueError("object point coincides with the stop centre")
        d0 /= norm
        sense = -1.0 if d0[2] < 0.0 else 1.0  # virtual object: still travel +z
        e1, e2 = _orthonormal_pair(d0)

        def launch(u: F64) -> tuple[F64, F64]:
            """Aim point on the stop-centre plane (traced from there: no D·eps loss) and direction."""
            aim = origin + u[0] * e1 + u[1] * e2
            d = aim - obj
            return aim, d * (sense / np.linalg.norm(d))

        def start(u: F64) -> tuple[F64, F64]:
            return obj, launch(u)[1]

    # geometric chief ray: apertures do not take part in aiming (module doc)
    free = replace(system, surfaces=tuple(replace(s, apertures=()) for s in system.surfaces))

    def residual(us: F64) -> tuple[F64, list[RayFailure]]:
        """Stop-local (x, y) per trial u (NaN where the ray never reaches the stop), failure reasons."""
        starts, dirs = zip(*(launch(u) for u in us), strict=True)
        res = trace(free, RayBundle(np.array(starts), np.array(dirs), wl_um, surface_index=0), glass)
        hit = res.pos[stop]  # row k is surface k when start_surface = 1
        local = (hit - origin) @ rot[:, :2] - target
        reasons = [RayFailure(int(r)) for r in res.fail_reason]
        return local, reasons

    # seed Newton at the requested stop point: the aim point is exact for a flat path
    shift = rot[:, :2] @ target
    u = shift[:2].copy() if math.isinf(system.surfaces[0].thickness) else np.array([shift @ e1, shift @ e2])
    local, reasons = residual(u[None, :])
    r = local[0]
    if not np.all(np.isfinite(r)):
        raise ValueError(
            f"no ray from the object point reaches the stop point target_local={tuple(float(t) for t in target)}: "
            f"initial ray {reasons[0].name}"
        )

    for _ in range(AIM_MAX_ITER):
        if float(np.hypot(*r)) <= AIM_TOL_MM:
            break
        local, _reasons = residual(u + _PERTURB)
        jac = (local[1:] - local[0]).T / FD_STEP  # columns: d r / d u_i
        if not np.all(np.isfinite(jac)) or abs(np.linalg.det(jac)) < 1e-14:
            raise ValueError("chief-ray aiming failed: singular or invalid Jacobian at the stop")
        step = np.linalg.solve(jac, -r)
        scale = 1.0
        for _h in range(BACKTRACK_HALVINGS):
            trial = u + scale * step
            t_local, _t = residual(trial[None, :])
            if np.all(np.isfinite(t_local[0])) and np.hypot(*t_local[0]) < np.hypot(*r):
                u, r = trial, t_local[0]
                break
            scale *= 0.5
        else:
            raise ValueError(f"chief-ray aiming stalled with residual {np.hypot(*r):.3e} mm at the stop")
    else:
        if float(np.hypot(*r)) > AIM_TOL_MM:
            raise ValueError(f"chief-ray aiming did not converge: residual {np.hypot(*r):.3e} mm at the stop")

    pos, direction = start(u)
    return RayBundle(pos=pos[None, :].copy(), dir=direction[None, :].copy(), wl_um=wl_um, surface_index=0)
