"""Real side-view backend (plan M7, AC-7 data part, D19): ``SideViewData`` from a ``LensSystem``.

- ``vertex_frames`` are ``geometry.frames.surface_frames``; ``vertex_s_mm`` is the unfolded D19 s.
- Outlines are the sag over the clear aperture (CLAP / SQAP / ELAP half width in the display plane)
  or the semi-diameter, ``OUTLINE_SAMPLES`` points, in the surface's local frame.
- Rays are the aimed chief ray per field plus a pupil fan (``trace.aiming`` + ``trace.tracer``).
  Collimated sources (laser, plane wave, or no source on an object at infinity) give a fan parallel to
  the chief ray; point-like ones (LED, point source, finite object without source) give a fan
  through the stop plane from the object point.
- Display coordinates (D19): a hit on surface ``k >= 1`` is shown at ``s = vertex_s[k] + z_local``
  and ``h = x_local`` or ``y_local`` in that surface's own frame, so folded systems stay unfolded and
  an unfolded system shows global (z, y) / (z, x). The start row (before SURF 1) uses global z, x or y.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from optray.contracts.engine_api import (
    ENTRYPOINTS,
    OUTLINE_SAMPLES,
    BeamEnvelope,
    FanKind,
    Generation,
    SideViewData,
    SideViewPlane,
    SurfaceOutline,
)
from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import Frame, RayBundle
from optray.contracts.source_imaging_types import LaserSource, LedSource, PointSource, Source
from optray.contracts.zmx_types import LensSystem, Surface
from optray.geometry.frames import surface_frames, vertex_s_mm
from optray.trace.aiming import aim_chief_ray
from optray.trace.tracer import trace

F64 = NDArray[np.float64]

FAN_FILL = 0.8
"""Fan radius as a fraction of the entrance-pupil radius (ENPD / 2, else the stop semi-diameter)."""
MIN_LEAD_MM = 10.0
"""Rays of a laser or an infinite object start at least this far before the SURF 1 vertex (F-gui-7)."""
RETARGET_ITER = 12
RETARGET_TOL_MM = 1e-10
RETARGET_STEP_MM = 1e-4
GOLDEN_ANGLE = 2.399963229728653


def _sag_fn(kind: str):
    module, attr = ENTRYPOINTS[f"sag.{kind}"].split(":")
    return getattr(importlib.import_module(module), attr)


def _clear_half_width(surface: Surface, plane: SideViewPlane) -> float:
    """Half extent about the vertex that covers the clear aperture along the display axis (an aperture
    decentred on an OAP counts with its offset); the semi-diameter without one."""
    for ap in surface.apertures:
        if ap.obscuration or ap.a <= 0.0:
            continue
        if ap.kind == "circ":
            return ap.a + abs(ap.dx if plane == "xz" else ap.dy)
        return (ap.a + abs(ap.dx)) if plane == "xz" else (ap.b + abs(ap.dy))
    return surface.semi_diameter


def _stop_target(stop: Surface) -> F64:
    """Local (x, y) of the clear-aperture centre of the stop; the chief ray goes there (an OAP's
    aperture is decentred from the vertex that ``aim_chief_ray`` targets)."""
    for ap in stop.apertures:
        if not ap.obscuration and ap.a > 0.0:
            return np.array([ap.dx, ap.dy])
    return np.zeros(2)


def _retarget(
    system: LensSystem,
    free: LensSystem,
    glass: GlassProvider,
    wl_um: float,
    chief: RayBundle,
    stop_hit: F64,
    target: F64,
    basis: tuple[F64, F64],
    point_like: bool,
) -> F64:
    """Shift ``u`` (3-vector, in the pupil basis) so the chief ray hits the stop at local ``target``:
    the start moves for a collimated ray, the aim point on the stop plane for a point-like one.
    Newton with a forward-difference Jacobian on the geometric (aperture-free) system."""
    stop = system.stop_index
    m = np.array(surface_frames(system)[stop].matrix)
    p0, d0 = chief.pos[0], chief.dir[0]

    def hit(c: F64) -> F64:
        v = c[0] * basis[0] + c[1] * basis[1]
        if point_like:
            d = stop_hit + v - p0
            ray = RayBundle(p0[None, :], (d / np.linalg.norm(d))[None, :], wl_um)
        else:
            ray = RayBundle((p0 + v)[None, :], d0[None, :], wl_um)
        return (trace(free, ray, glass).pos[stop, 0] - m[:3, 3]) @ m[:3, :2] - target

    c = np.zeros(2)
    for _ in range(RETARGET_ITER):
        r = hit(c)
        if not np.all(np.isfinite(r)):
            raise ValueError("cannot aim the chief ray at the stop aperture centre: the ray misses the stop")
        if float(np.hypot(*r)) <= RETARGET_TOL_MM:
            break
        jac = np.stack([hit(c + np.eye(2)[i] * RETARGET_STEP_MM) - r for i in range(2)], axis=1) / RETARGET_STEP_MM
        c = c - np.linalg.solve(jac, r)
    return c[0] * basis[0] + c[1] * basis[1]


def _start_s(system: LensSystem, vs: list[float], source: Source | None) -> float:
    if isinstance(source, LaserSource):
        return min(source.waist_s_mm, -MIN_LEAD_MM)
    if isinstance(source, LedSource | PointSource):
        return -source.distance_mm
    if source is None and math.isfinite(system.surfaces[0].thickness):
        return vs[0]
    return min(-0.2 * vs[-1], -MIN_LEAD_MM)


def _gap_media(system: LensSystem) -> tuple[str | None, ...]:
    """Medium after each surface: its glass; a mirror and a COORDBRK without glass keep the previous one (D4)."""
    out: list[str | None] = []
    cur: str | None = None
    for s in system.surfaces:
        if s.glass_name is not None:
            cur = s.glass_name
        elif not (s.is_mirror or s.kind == "COORDBRK"):
            cur = None
        out.append(cur)
    return tuple(out)


def _pupil_offsets(n_rays: int, fan: FanKind, plane: SideViewPlane, radius: float) -> F64:
    """(n, 2) offsets along the pupil basis (ex, ey); meridional lies along the display axis."""
    off = np.zeros((n_rays, 2))
    if n_rays == 1:
        return off
    if fan == "meridional":
        off[:, 1 if plane == "yz" else 0] = np.linspace(-1.0, 1.0, n_rays) * radius
    else:
        i = np.arange(n_rays)
        rad = radius * np.sqrt((i + 0.5) / n_rays)
        off[:, 0], off[:, 1] = rad * np.cos(i * GOLDEN_ANGLE), rad * np.sin(i * GOLDEN_ANGLE)
    return off


def _outline(surface: Surface, frame: Frame, s_vertex: float, plane: SideViewPlane) -> SurfaceOutline | None:
    sd = _clear_half_width(surface, plane)
    m = np.array(frame.matrix)
    if not (sd > 0.0 and math.isfinite(sd) and np.all(np.isfinite(m))):
        return None
    h = np.linspace(-sd, sd, OUTLINE_SAMPLES)
    x, y = (np.zeros_like(h), h) if plane == "yz" else (h, np.zeros_like(h))
    z = np.asarray(_sag_fn(surface.kind)(surface, x, y)[0], dtype=np.float64)
    loc = np.stack([x, y, z], axis=1)
    glob = loc @ m[:3, :3].T + m[:3, 3]
    return SurfaceOutline(surface.index, glob, np.stack([s_vertex + z, h], axis=1), sd)


def build_side_view(
    system: LensSystem,
    glass: GlassProvider,
    wl_um: float,
    n_rays: int = 11,
    *,
    fields: tuple[tuple[float, float], ...] = ((0.0, 0.0),),
    fan: FanKind = "meridional",
    plane: SideViewPlane = "yz",
    source: Source | None = None,
    envelope: BeamEnvelope | None = None,
    generation: Generation = 0,
) -> SideViewData:
    """Build the side view. ``fields`` are object points in mm (finite object) or field angles in
    degrees (object at infinity), as ``trace.aiming.aim_chief_ray``. Raises ``ValueError`` when a
    chief ray cannot be aimed (no stop, no ray reaches it)."""
    if n_rays < 1:
        raise ValueError("n_rays must be >= 1")
    if not fields:
        raise ValueError("fields must not be empty")
    surfaces = system.surfaces
    n_surf = len(surfaces)
    frames = surface_frames(system)
    mats = [np.array(f.matrix) for f in frames]
    vs = vertex_s_mm(system)
    start_s = _start_s(system, vs, source)
    ax = 1 if plane == "yz" else 0
    infinite = math.isinf(surfaces[0].thickness)
    point_like = isinstance(source, LedSource | PointSource) or (source is None and not infinite)
    stop = system.stop_index
    radius = FAN_FILL * (
        system.enpd_mm / 2.0 if system.enpd_mm and system.enpd_mm > 0.0 else surfaces[stop].semi_diameter
    )
    offsets = _pupil_offsets(n_rays, fan, plane, radius)
    free = replace(system, surfaces=tuple(replace(s, apertures=()) for s in surfaces))  # geometric aiming

    starts, dirs, ray_field = [], [], []
    for fi, (fx, fy) in enumerate(fields):
        if point_like and infinite:  # LED / point source in front of a system built for infinity
            v = mats[stop][:3, 3] - (fx, fy, start_s)
            chief = RayBundle(np.array([[fx, fy, start_s]]), (v / np.linalg.norm(v))[None, :], wl_um)
        else:
            obj = (fx, fy, 0.0) if infinite else (fx, fy, float(mats[0][2, 3]))
            chief = aim_chief_ray(system, obj, wl_um, glass)
        p0, d0 = chief.pos[0], chief.dir[0]
        ex = np.cross([0.0, 1.0, 0.0], d0)
        ex /= np.linalg.norm(ex)
        ey = np.cross(d0, ex)
        shift = offsets[:, :1] * ex + offsets[:, 1:] * ey  # (n, 3)
        target = _stop_target(surfaces[stop])
        stop_hit = trace(free, chief, glass).pos[stop, 0]
        base = (
            _retarget(system, free, glass, wl_um, chief, stop_hit, target, (ex, ey), point_like)
            if target.any()
            else 0.0
        )
        if point_like:
            d = stop_hit + base + shift - p0
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            p = np.tile(p0, (n_rays, 1))
        else:
            d = np.tile(d0, (n_rays, 1))
            p = p0 + base + shift
        t = (start_s - p[:, 2]) / d[:, 2]
        p = p + t[:, None] * d
        p[:, 2] = start_s
        starts.append(p)
        dirs.append(d)
        ray_field += [fi] * n_rays

    res = trace(system, RayBundle(np.concatenate(starts), np.concatenate(dirs), wl_um), glass)
    paths = np.transpose(res.pos, (1, 0, 2))  # (K, n_surf, 3): column 0 start, column k surface k
    sh = np.full(paths.shape[:2] + (2,), np.nan)
    sh[:, 0, 0], sh[:, 0, 1] = paths[:, 0, 2], paths[:, 0, ax]
    for k in range(1, n_surf):
        if not np.all(np.isfinite(mats[k])):
            continue
        loc = (paths[:, k] - mats[k][:3, 3]) @ mats[k][:3, :3]
        sh[:, k, 0], sh[:, k, 1] = vs[k] + loc[:, 2], loc[:, ax]

    outlines = tuple(o for k in range(1, n_surf) if (o := _outline(surfaces[k], frames[k], vs[k], plane)) is not None)
    by_index = {o.index: o for o in outlines}
    media = _gap_media(system)
    polygons = []
    for k in range(1, n_surf - 1):
        if media[k] is None or surfaces[k].is_mirror or k not in by_index or k + 1 not in by_index:
            continue
        a, b = by_index[k].points_sh, by_index[k + 1].points_sh
        polygons.append(np.concatenate([a, b[::-1], a[:1]], axis=0))

    return SideViewData(
        outlines=outlines,
        vertex_frames=tuple(frames),
        vertex_s_mm=tuple(vs),
        ray_paths=paths,
        ray_sh=sh,
        ray_valid=res.valid.copy(),
        ray_field=np.asarray(ray_field, dtype=np.int64),
        ray_fail_surface=res.fail_surface.copy(),
        ray_fail_reason=res.fail_reason.copy(),
        gap_media=media,
        element_polygons=tuple(polygons),
        envelope=envelope,
        s_range=(start_s, vs[-1]),
        generation=generation,
        plane=plane,
    )
