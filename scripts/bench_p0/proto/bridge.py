"""Prototype of the path → ``LensSystem`` bridge and of one arm's run (plan §3.2, §3.3; E1a; lane sheet row p0-bridge).

Later lanes build on this module. ``import common`` first, as every script does: it puts ``proto`` on ``sys.path``.

Quick use::

    import common
    from proto.bridge import BenchSource, BridgeRejected, Detector, Mirror, build_path_system, frame_at, run_arm
    from optray.contracts.source_imaging_types import LaserSource
    from optray.contracts.wave_types import GridSpec

    laser = LaserSource(0.6328, (1.0, 1.0), 0.0, (1.0, 1.0))     # waist_s_mm is recomputed from the geometry
    source = BenchSource(laser, frame_at((0, 0, -50), z=(0, 0, 1), x=(1, 0, 0)))
    elements = [Mirror((0, 0, 0), (0, 1, -1), radius_mm=15.0, part="M1"), Detector((0, 50, 0), (0, -1, 0))]
    path = build_path_system(elements, source)                   # a PathSystem or a BridgeRejected, never an exception
    if isinstance(path, BridgeRejected):
        print(path.code, path.reason)                            # the job goes on without this arm (plan §3.2-8)
    else:
        arm = run_arm(path, GridSpec(n=256, preview_n=256, n_max=512))     # an ArmField or a BridgeRejected
        arm.field                                                # contract Field on the detector plane, frame in bench
        arm.opl_mm                                               # f64 chief OPL from the common phase reference to it

``scene_path.arm_path(scene, arm)`` builds the same thing from ``tests/data/bench_scenes.py`` data.

Path elements (bench mm, given in path order)
    ``ZmxSpan(system, pose, part=, first=1, last=None, reverse=False)``: surfaces of one loaded ZMX. ``pose`` (4×4)
    takes the file's global frame (SURF 1's pre-SCBD vertex at the origin, axis +z) to the bench. ``last=None`` stops
    before the image surface. ``whole_file(system, pose)`` includes the image surface, which is then the detector.
    ``reverse`` walks the same placed surfaces from ``last`` down to ``first``, light travelling local −z.
    ``Mirror(position, normal, radius_mm, part=)``: flat mirror; also a splitter's reflected event. The normal is a
    line. ``Pass(position, normal, radius_mm, part=)``: a splitter's transmitted event (air to air).
    ``IdealLens(position, axis, f_mm, radius_mm, part=)``: PARAXIAL; ``f > 0`` converges in either direction.
    ``Detector(position, normal)``: the last element, unless a ``whole_file`` span ends the path.
    ``radius_mm=None`` means no physical edge. A plate is a synthetic ``LensSystem`` in a ``ZmxSpan``.

Source
    ``BenchSource(source, frame)``. ``frame`` (4×4, see ``frame_at``) has local z along the source axis and its origin
    on the axis at the laser waist, the emitter plane or a plane wave's reference plane. ``source`` is a contract
    ``LaserSource``, ``PointSource`` or ``PlaneWaveSource``; its ``waist_s_mm`` or ``distance_mm`` is ignored and
    recomputed from the geometry. ``PointSource.xy_mm`` stays: the emitter is that far off the axis in ``frame``'s x, y.
    ``emission_half_angle_rad`` (optional) is a Gaussian emitter's 1/e² half angle θ, for rule 6 only.

Result: ``PathSystem``
    ``system`` (``LensSystem``), ``source`` (with the recomputed s), ``T_path`` (4×4, path → bench),
    ``phase_reference``, ``origin`` (per surface of ``system``: role, part, index in its file), ``extents`` (rule 6's
    ledger: R, h, θ, w, whether an aperture went in), ``placement_residual_mm``, ``glass``, ``options``.
    ``path.surface_index(part, file_index=None)``, ``path.to_bench(frame)``, ``path.field_in_bench(field)``.

    The path frame: source axis +z, x and y from ``frame``, origin at the foot on the axis of the first element's
    vertex, so s = 0 there (D19) on every arm that starts at the same element (all arms of a splitter scene). Those arms
    therefore share s0 and the input plane. ``T_path`` differs from the source frame only by that shift along the axis.

Rules (plan §3.2, numbered as there)
    1, 2. ``SURF 0`` → optional ``SURF 1`` anchor on the axis → path surfaces → detector. The anchor goes in when the
       path has no ZMX stop (it is then the stop, rule 7) or when the first element's surface was removed (rule 5), so
       s stays on that element. It is an air plane with no operator and no ``semi_diameter`` (the pipeline's envelope
       rays die outside one). Its thickness is the axial distance to the next vertex, without a rotation.
    3. Inside a forward ``ZmxSpan`` the file's ``thickness``, ``before``, ``after`` are copied, COORDBRK surfaces
       included, so labels equal the original's (F37); only the entry surface's ``before`` is recomposed as
       ``Decenter(dx, dy, Euler(Pᵀ F C⁻¹), order=0)``. Between elements and in a reverse span, ``after`` turns to the
       next vertex and ``thickness = |ΔV|``, so s is the vertex path there. Reverse spans drop COORDBRK, refuse mirrors.
    4. ``glass_name`` follows the path: a reversed surface takes the medium on its other side.
    5. A ``Pass`` without an aperture is removed; with one it is the pipeline's iris operator.
    6. ``BenchOptions.extent_apertures`` (default True): an ``Aperture`` of the physical extent R goes in where
       ``(R − |h|)·cos θ < 5·w``, after any ZMX apertures; ``w`` is the larger pilot 1/e² radius arriving at the
       surface. A point source's pilot in the pipeline is its whole cone (w = a, 3θ·r for an LED), which would put an
       aperture on every part sized at 5 physical w, so with ``emission_half_angle_rad`` the rule starts from
       w = r·tan θ (F36's w is the 1/e² radius). A ZMX surface with an explicit aperture already clips and gets none.
       On a stop with no aperture of its own, a decentred extent goes behind a wide centred aperture that clips nothing,
       because aiming reads the stop's first aperture: without it the chief moved to the extent's centre, 0.50 mm off a
       direct Session (E1h). R of a ZMX surface is its non-auto ``semi_diameter``, else the value of the same glass run.
       **No known extent (the "3w" fallback of plan §3.1's non-sequential table) adds no aperture here:** 3 w is not a
       physical edge (lead decision 2026-11-04). The image surface and transmissive air planes are excluded.
       ``extent_apertures=False`` is for E1a, B′ and AC-50.
    7. The first ``is_stop`` on the path stays the stop, others are cleared; without one the anchor is the stop and
       ``enpd_mm`` carries the beam size: 2·w0, the plane wave's diameter, or for a point source the diameter on the
       first element's plane, ``2·r·tan θ`` with ``emission_half_angle_rad`` and the cone otherwise. A file with no STOP
       as the path's first element keeps SURF 1 as its stop: that is its ``stop_index``, and a direct Session aims there
       (an anchor on the source axis landed 1.76 mm away when SURF 1 decentres, E1h). ``chief_ray(path, wl_um=None)`` is
       the one chief definition: the axis ray for a laser or plane wave, ``aim_chief_ray`` with the pipeline's arguments
       for a point source, as the build does.
       One addition to the plan's rule: an on-axis emitter whose axis ray already passes through the centre of a stop
       along a folded path takes the anchor as its stop. It is the same ray, without aiming's 1e-9 mm residual, which
       on S-L-B came to h = 9.6e-10 mm at the collimator and tripped the ideal lens threshold below.
    8. ``BridgeRejected(code, reason, surface)`` is returned, never raised. ``path_no_chief``: the chief fails, cannot
       be aimed, is blocked by an aperture or misses a part's extent. ``negative_path``: a physical segment has t < 0
       (F10; COORDBRK and plain air planes do not count, their virtual segments are Zemax's own). ``paraxial_oblique``,
       ``reverse_mirror``, ``medium_mismatch``, ``infinite_gap``, ``source_behind``, ``placement``, ``pipeline``. A
       malformed call (no detector last, a pose that is not rigid) raises ``ValueError``: that is a bug, not a path.
    Ideal lens: until p0-e1g's operator patch is installed, a PARAXIAL surface with ``h > 1e-12 mm`` or ``θ > 1e-9 rad``
    gives ``paraxial_oblique``. With the patch, pass ``BenchOptions(allow_oblique_paraxial=True)``.

One arm (plan §3.3)
    ``pipeline(path, grid, surface_model="ray", input_field=None, n_rays=None, s_end_mm=None)``: the ``WavePipeline``.
    ``with_wavelength(path, wl_um)``: the same path at another wavelength, for a run per spectral sample.
    ``laser_input(path, plane)``: TEM00 on the input plane, peak amplitude 1 there, times the Gouy phase of that plane
    (``gouy_phase``), so ``input_field`` keeps Gouy where the analysis segment drops it (F5). On a waist plane it is 0.
    ``emitter_input(path, plane, led, wl_um, xy_mm, na=None)``: ``led_section.point_field`` in the path frame.
    ``run_arm(path, grid, surface_model="ray", preview=False, input_field=None, n_rays=None, cancel=None)`` builds with
    ``input_field`` (a laser's default is ``laser_input``; a point or plane-wave source builds its own unless given
    one) and returns ``ArmField``:

    - ``field``: the Field at the detector plane, frame mapped to the bench (``compose`` works in the bench). Its plane
      is normal to the chief through the chief hit; the detector's own tilt is compose's business (§3.3).
    - ``opl_mm``: chief OPL from the phase reference to the frame origin, ``chief.opl[-1] + n0·(s0 − s_ref)``. This is
      ``OPL_a`` of §3.3 at the source wavelength; ``chief_opl_mm(path, wl_um)`` gives it at any other (dense σ).
    - ``field_path`` (same field, path frame), ``s_mm``, ``chief_gap_mm`` (frame origin vs ``chief_ray``, compose's
      1e-9 check), ``cache`` (``PipelineCache``, path frame), ``input``, ``warnings``.
    - ``arm.replay(field_in)``: ``cache.replay`` to the detector plane, frame mapped to the bench.

    A ``ValueError`` from the build comes back as ``BridgeRejected("pipeline", ...)``; ``CancelledError`` passes.

Limits of this prototype
    One ``gcat`` per system: the union in path order, so a glass name in two catalogs takes the first. M² ≠ 1 is not
    modelled in the coherent build, as in the pipeline. Rays that leave the chief's signature are the extractor's
    business (§3.2-9). An entry surface's order-1 ``before`` (z ≠ 0 in its pre-frame) keeps the surface frame but moves
    the foot, hence s0, by that z.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import Frame, RayBundle, RayFailure, TraceResult
from optray.contracts.source_imaging_types import LaserSource, LedSource, PlaneWaveSource, PointSource
from optray.contracts.wave_types import (
    CancelToken,
    Field,
    GridSpec,
    InputPlane,
    PilotState,
    SurfaceModel,
    WaveWarning,
    pilot_from_waist,
)
from optray.contracts.zmx_types import (
    Aperture,
    Decenter,
    LensSystem,
    Surface,
    build_system,
    make_surface,
    paraxial_surface,
)
from optray.geometry.frames import _rotation, coordbrk_decenter, decenter_transform, surface_frames, vertex_s_mm
from optray.glass.catalog import default_glass_provider
from optray.paraxial.parabasal import parabasal_matrices, propagate_Q
from optray.sources.gsm_pipeline import _gauss_mode
from optray.sources.led_section import point_field
from optray.trace.aiming import AIM_TOL_MM, aim_chief_ray
from optray.trace.tracer import trace
from optray.wave.pipeline import LEAD_FRACTION, LEAD_MM, POINT_MAX_NA, PipelineCache, WavePipeline

F64 = NDArray[np.float64]
BridgeSource = LaserSource | PlaneWaveSource | PointSource

GAP_ZERO_MM = 1e-13  # vertices closer than this coincide: no rotation, thickness 0
NEGATIVE_T_TOL_MM = 1e-9  # a physical segment below −this is a sign error (F10)
PLACEMENT_TOL_MM = 1e-9  # a surface frame this far from where it belongs is a bridge defect, not a result
RULE6_R_OVER_W = 5.0  # plan §3.2-6, F36
PARAXIAL_H_MM = 1e-12  # plan §3.2 "문턱": at or below both, the old PARAXIAL path is exact
PARAXIAL_THETA_RAD = 1e-9
ORTHONORMAL_TOL = 1e-9

_AIR: tuple[str | None, tuple[float, float] | None] = (None, None)


# --- small geometry ------------------------------------------------------------------------------------------------


def rigid(rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0, t: ArrayLike = (0.0, 0.0, 0.0)) -> F64:
    """4×4 local → bench: ``Rx·Ry·Rz``, then the translation ``t``."""
    m = np.eye(4)
    m[:3, :3] = _rotation(0, rx_deg) @ _rotation(1, ry_deg) @ _rotation(2, rz_deg)
    m[:3, 3] = np.asarray(t, dtype=np.float64)
    return m


def frame_at(origin: ArrayLike, z: ArrayLike = (0.0, 0.0, 1.0), x: ArrayLike | None = None) -> F64:
    """4×4 with local z along ``z``, local x along ``x`` made orthogonal to it (any perpendicular if None), y = z×x."""
    zv = np.asarray(z, dtype=np.float64)
    zv = zv / np.linalg.norm(zv)
    if x is None:
        x = (1.0, 0.0, 0.0) if abs(zv[0]) < 0.9 else (0.0, 1.0, 0.0)
    xv = np.asarray(x, dtype=np.float64)
    xv = xv - float(xv @ zv) * zv
    norm = float(np.linalg.norm(xv))
    if norm < 1e-9:
        raise ValueError(f"x {x} is parallel to z {z}")
    xv = xv / norm
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = xv, np.cross(zv, xv), zv, np.asarray(origin, dtype=np.float64)
    return m


def euler_xyz_deg(r: F64) -> tuple[float, float, float]:
    """(a, b, c) in degrees with ``r = Rx(a)·Ry(b)·Rz(c)``, the tilts of ``Decenter`` order 0.

    c and b come from row 0; a then comes from ``r·Rz(c)ᵀ·Ry(b)ᵀ``, so near b = ±90° (a, c degenerate, a surface edge-on
    to the arriving frame) the round trip stays at round-off instead of losing digits."""
    b = math.atan2(r[0, 2], math.hypot(r[0, 0], r[0, 1]))
    c = math.atan2(-r[0, 1], r[0, 0])
    b_deg, c_deg = math.degrees(b), math.degrees(c)
    m = r @ _rotation(2, c_deg).T @ _rotation(1, b_deg).T
    return math.degrees(math.atan2(m[2, 1], m[1, 1])), b_deg, c_deg


def _rigid_inverse(m: F64) -> F64:
    out = np.eye(4)
    out[:3, :3] = m[:3, :3].T
    out[:3, 3] = -(m[:3, :3].T @ m[:3, 3])
    return out


def _translate_z(t: float) -> F64:
    m = np.eye(4)
    m[2, 3] = t
    return m


def _decenter_matrix(d: Decenter | None) -> F64:
    m = np.eye(4)
    if d is not None:
        m[:3, :3], m[:3, 3] = decenter_transform(d)
    return m


def _break_matrix(surface: Surface) -> F64:
    """The COORDBRK break ``C`` of a surface (identity for other kinds)."""
    return _decenter_matrix(coordbrk_decenter(surface)) if surface.kind == "COORDBRK" else np.eye(4)


def _as_frame(m: F64) -> Frame:
    return Frame(tuple(tuple(float(v) for v in row) for row in m))  # type: ignore[arg-type]


def _check_rigid(m: F64, what: str) -> F64:
    m = np.asarray(m, dtype=np.float64)
    if m.shape != (4, 4) or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=ORTHONORMAL_TOL, rtol=0.0):
        raise ValueError(f"{what} must be a rigid 4×4 transform")
    if np.linalg.det(m[:3, :3]) < 0.0:
        raise ValueError(f"{what} must be right-handed")
    return m


@lru_cache(maxsize=1)
def default_glass() -> GlassProvider:
    """The process-wide glass provider of this prototype."""
    return default_glass_provider()


# --- path elements and results -------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ZmxSpan:
    """Surfaces ``first..last`` of a loaded ZMX, placed by ``pose``; see the module docstring."""

    system: LensSystem
    pose: F64
    part: str = ""
    first: int = 1
    last: int | None = None
    reverse: bool = False


def whole_file(system: LensSystem, pose: ArrayLike | None = None, part: str = "") -> ZmxSpan:
    """The whole file, image surface included (that surface is then the detector)."""
    return ZmxSpan(system, np.eye(4) if pose is None else np.asarray(pose), part, 1, len(system.surfaces) - 1)


@dataclass(frozen=True, eq=False)
class Mirror:
    position: ArrayLike
    normal: ArrayLike
    radius_mm: float | None = None
    part: str = ""


@dataclass(frozen=True, eq=False)
class Pass:
    position: ArrayLike
    normal: ArrayLike
    radius_mm: float | None = None
    part: str = ""


@dataclass(frozen=True, eq=False)
class IdealLens:
    position: ArrayLike
    axis: ArrayLike
    f_mm: float
    radius_mm: float | None = None
    part: str = ""


@dataclass(frozen=True, eq=False)
class Detector:
    position: ArrayLike
    normal: ArrayLike
    part: str = "D"


PathElement = ZmxSpan | Mirror | Pass | IdealLens | Detector


@dataclass(frozen=True, eq=False)
class BenchSource:
    """A contract source on the bench; see the module docstring."""

    source: BridgeSource
    frame: F64
    emission_half_angle_rad: float | None = None


@dataclass(frozen=True)
class BenchOptions:
    extent_apertures: bool = True
    allow_oblique_paraxial: bool = False
    name: str = "path"


@dataclass(frozen=True)
class BridgeRejected:
    """Why an arm has no ``PathSystem`` (plan §3.2-8). A result, not an exception: the job goes on without the arm."""

    code: str
    reason: str
    surface: int | None = None


@dataclass(frozen=True)
class PhaseReference:
    """The plane all arms of one source measure OPL from: ``s_mm`` on this path's labels (the source frame's origin
    plane: laser waist, emitter, plane-wave reference)."""

    s_mm: float


@dataclass(frozen=True)
class SurfaceOrigin:
    """Where a surface of the bridged system came from. ``role``: object, anchor, zmx, mirror, pass, ideal, detector."""

    role: str
    part: str = ""
    file_index: int | None = None
    element: int | None = None


@dataclass(frozen=True)
class ExtentRow:
    """One row of rule 6's ledger; ``surface`` indexes the final system (−1 when the surface was removed)."""

    surface: int
    part: str
    file_index: int | None
    r_mm: float
    h_mm: float
    theta_deg: float
    w_mm: float
    added: bool


@dataclass(frozen=True, eq=False)
class PathSystem:
    """Plan §3.2-11; see the module docstring."""

    system: LensSystem
    source: BridgeSource
    T_path: F64
    phase_reference: PhaseReference
    origin: tuple[SurfaceOrigin, ...]
    extents: tuple[ExtentRow, ...]
    placement_residual_mm: float
    glass: GlassProvider
    options: BenchOptions

    def surface_index(self, part: str, file_index: int | None = None) -> int:
        """Index in ``system`` of the first surface of ``part`` (with that index in its file, when given)."""
        for j, o in enumerate(self.origin):
            if o.part == part and (file_index is None or o.file_index == file_index):
                return j
        raise KeyError(f"no surface of part {part!r} with file index {file_index}")

    def to_bench(self, frame: Frame) -> Frame:
        return _as_frame(self.T_path @ np.asarray(frame.matrix, dtype=np.float64))

    def field_in_bench(self, f: Field) -> Field:
        return replace(f, frame=self.to_bench(f.frame))


@dataclass(frozen=True, eq=False)
class ArmField:
    """One arm at its detector plane (plan §3.3); see the module docstring."""

    path: PathSystem
    field: Field
    field_path: Field
    opl_mm: float
    s_mm: float
    chief_gap_mm: float
    cache: PipelineCache
    input: tuple[Field, PilotState] | None
    warnings: tuple[WaveWarning, ...]

    def replay(self, field_in: Field) -> Field:
        """``field_in`` (on ``cache.plane``) through the frozen build to the detector plane, frame in the bench."""
        return self.path.field_in_bench(self.cache.replay(field_in, self.s_mm))


class _Reject(Exception):
    def __init__(self, code: str, reason: str, surface: int | None = None) -> None:
        super().__init__(reason)
        self.rejected = BridgeRejected(code, reason, surface)


@dataclass(frozen=True, eq=False)
class _Raw:
    """A path surface before numbering: its template, where it belongs in the bench, and whether it continues a forward
    span (its ``before`` and the previous surface's ``thickness`` and ``after`` are then the file's)."""

    surface: Surface
    frame: F64
    role: str
    part: str
    element: int
    file_index: int | None = None
    continues: bool = False
    extent: tuple[float, float, float] | None = None  # (R, centre x, centre y) when rule 6 may add an aperture


# --- ZMX spans -----------------------------------------------------------------------------------------------------


def _file_media(system: LensSystem) -> list[tuple[str | None, tuple[float, float] | None]]:
    """(glass_name, model_glass) after each surface of a file: a mirror or COORDBRK carries the medium through."""
    media = []
    current = _AIR
    for s in system.surfaces:
        if not (s.is_mirror or s.kind == "COORDBRK"):
            current = (s.glass_name, s.model_glass)
        media.append(current)
    return media


def _clear_aperture(s: Surface) -> tuple[float, float, float] | None:
    for ap in s.apertures:
        if not ap.obscuration and ap.a > 0.0:
            return (ap.a if ap.kind == "circ" else min(ap.a, ap.b), ap.dx, ap.dy)
    return None


def _zmx_extent(system: LensSystem, media: list, k: int) -> tuple[float, float, float] | None:
    """Physical extent (R, centre) of a ZMX surface without an explicit aperture (plan §3.1): its non-auto
    ``semi_diameter``, else the nearest such value or explicit aperture in the same glass run. None: no known extent."""
    s = system.surfaces[k]
    if s.apertures or s.kind == "COORDBRK":
        return None
    if not s.is_mirror and media[k] == _AIR and media[k - 1] == _AIR:
        return None  # a transmissive air plane: excluded from rule 6
    if s.semi_diameter > 0.0 and not s.semi_diameter_auto:
        return (s.semi_diameter, 0.0, 0.0)
    run = [k]
    j = k
    while j > 1 and media[j - 1] != _AIR:
        j -= 1
        run.append(j)
    j = k
    while j + 1 < len(system.surfaces) - 1 and media[j] != _AIR:
        j += 1
        run.append(j)
    for j in sorted(run, key=lambda i: abs(i - k)):
        other = system.surfaces[j]
        clear = _clear_aperture(other)
        if clear is not None:
            return clear
        if other.semi_diameter > 0.0 and not other.semi_diameter_auto:
            return (other.semi_diameter, 0.0, 0.0)
    return None


def _expand_span(span: ZmxSpan, element: int, medium: tuple) -> tuple[list[_Raw], tuple]:
    """The raws of one ZMX span and the medium after it; ``medium`` is the path's medium before it."""
    system = span.system
    n = len(system.surfaces)
    last = n - 2 if span.last is None else span.last
    if not 1 <= span.first <= last <= n - 1:
        raise ValueError(f"span {span.first}..{last} outside 1..{n - 1} of {system.name!r}")
    pose = _check_rigid(span.pose, f"pose of span {span.part!r}")
    frames = [np.eye(4)] + [pose @ np.asarray(f.matrix, dtype=np.float64) for f in surface_frames(system)[1:]]
    media = _file_media(system)
    raws: list[_Raw] = []
    if not span.reverse:
        if media[span.first - 1] != medium:
            raise _Reject(
                "medium_mismatch", f"{span.part}: 면 {span.first} 앞 매질 {media[span.first - 1]} ≠ 경로 {medium}"
            )
        for k in range(span.first, last + 1):
            if not np.all(np.isfinite(frames[k])):
                raise _Reject("infinite_gap", f"{span.part}: 면 {k} 앞이 무한 간격")
            is_image = k == n - 1
            raws.append(
                _Raw(
                    system.surfaces[k],
                    frames[k],
                    "detector" if is_image else "zmx",
                    span.part,
                    element,
                    k,
                    k > span.first,
                    None if is_image else _zmx_extent(system, media, k),
                )
            )
        return raws, media[last]
    if last == n - 1:
        raise ValueError("a reverse span cannot start at the image surface")
    if media[last] != medium:
        raise _Reject("medium_mismatch", f"{span.part}: 면 {last} 뒤 매질 {media[last]} ≠ 경로 {medium}")
    for k in range(last, span.first - 1, -1):
        s = system.surfaces[k]
        if s.kind == "COORDBRK":
            continue
        if s.is_mirror:
            raise _Reject("reverse_mirror", f"{span.part}: 역방향 구간이 거울 면 {k}을 지난다")
        if not np.all(np.isfinite(frames[k])):
            raise _Reject("infinite_gap", f"{span.part}: 면 {k} 앞이 무한 간격")
        glass_name, model_glass = media[k - 1]
        template = replace(s, glass_name=glass_name, model_glass=model_glass, before=None, after=None, thickness=0.0)
        raws.append(_Raw(template, frames[k], "zmx", span.part, element, k, False, _zmx_extent(system, media, k)))
    return raws, media[span.first - 1]


def _expand(elements: Sequence[PathElement]) -> list[_Raw]:
    if not elements:
        raise ValueError("a path needs at least a detector")
    raws: list[_Raw] = []
    medium = _AIR
    for i, e in enumerate(elements):
        if isinstance(e, ZmxSpan):
            new, medium = _expand_span(e, i, medium)
            raws.extend(new)
            continue
        if medium != _AIR:
            raise _Reject("medium_mismatch", f"요소 {i}: 공기 부품 앞 매질이 {medium}")
        if isinstance(e, Mirror):
            s = make_surface(0, is_mirror=True)
            role, frame = "mirror", frame_at(e.position, e.normal)
        elif isinstance(e, Pass):
            s = make_surface(0)
            role, frame = "pass", frame_at(e.position, e.normal)
        elif isinstance(e, IdealLens):
            s = paraxial_surface(0, e.f_mm, 0.0)
            role, frame = "ideal", frame_at(e.position, e.axis)
        elif isinstance(e, Detector):
            s = make_surface(0)
            role, frame = "detector", frame_at(e.position, e.normal)
        else:
            raise TypeError(f"unknown path element {e!r}")
        extent = None
        if not isinstance(e, Detector) and e.radius_mm is not None:
            s = replace(s, semi_diameter=float(e.radius_mm), semi_diameter_auto=False)
            extent = (float(e.radius_mm), 0.0, 0.0)
        raws.append(_Raw(s, frame, role, e.part, i, None, False, extent))
    if raws[-1].role != "detector":
        raise ValueError("a path must end at a Detector or a whole_file span")
    if any(r.role == "detector" for r in raws[:-1]):
        raise ValueError("a detector can only be the last surface of a path")
    return raws


def _entry_pre(raw: _Raw) -> F64:
    """The frame a surface's ``before`` must reach: its own frame with the COORDBRK break taken off."""
    return raw.frame @ _rigid_inverse(_break_matrix(raw.surface))


# --- assembly (rules 2, 3, 5, 7) ------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Assembled:
    system: LensSystem
    origin: tuple[SurfaceOrigin, ...]
    index_of: tuple[int, ...]  # per raw: its index in ``system``
    residual_mm: float


def _towards(frame: F64, target: F64) -> tuple[Decenter | None, float, F64]:
    """``after`` and ``thickness`` that carry surface frame ``frame`` to vertex ``target``, and the next pre-frame."""
    dv = target - frame[:3, 3]
    t = float(np.linalg.norm(dv))
    if t <= GAP_ZERO_MM:
        return None, 0.0, frame
    loc = frame[:3, :3].T @ (dv / t)
    if loc[0] == 0.0 and loc[1] == 0.0 and loc[2] > 0.0:
        return None, t, frame @ _translate_z(t)
    after = Decenter(
        0.0,
        0.0,
        math.degrees(math.atan2(-loc[1], loc[2])),
        math.degrees(math.atan2(loc[0], math.hypot(loc[1], loc[2]))),
        0.0,
        0,
    )
    return after, t, frame @ _decenter_matrix(after) @ _translate_z(t)


def _assemble(
    raws: Sequence[_Raw],
    t_inv: F64,
    surf0: Surface,
    template: LensSystem | None,
    gcat: tuple[str, ...],
    source: BridgeSource,
    beam_mm: float,
    name: str,
    force_anchor: bool,
) -> _Assembled:
    stop_taken = any(r.surface.is_stop for r in raws)
    anchored = force_anchor or not stop_taken
    surfaces: list[Surface] = [replace(surf0, index=0)]
    origin: list[SurfaceOrigin] = [SurfaceOrigin("object")]
    targets: list[F64 | None] = [None]
    pre = np.eye(4)
    if anchored:
        z_next = float((t_inv @ _entry_pre(raws[0]))[2, 3])
        surfaces.append(make_surface(1, thickness=z_next, is_stop=not stop_taken))
        origin.append(SurfaceOrigin("anchor"))
        targets.append(np.eye(4))
        pre = _translate_z(z_next)
    seen_stop = False
    index_of: list[int] = []
    for i, raw in enumerate(raws):
        frame = t_inv @ raw.frame
        s = raw.surface
        if not raw.continues:
            b = _rigid_inverse(pre) @ frame @ _rigid_inverse(_break_matrix(s))
            if abs(b[2, 3]) > PLACEMENT_TOL_MM:
                raise _Reject("placement", f"요소 {raw.element}: 앞 면에서 꼭짓점까지 z {b[2, 3]:.3e} mm 남음")
            a, bb, c = euler_xyz_deg(b[:3, :3])
            s = replace(s, before=Decenter(float(b[0, 3]), float(b[1, 3]), a, bb, c, 0))
        next_raw = raws[i + 1] if i + 1 < len(raws) else None
        if next_raw is None:
            s = replace(s, thickness=0.0, after=None)
        elif not next_raw.continues:
            after, t, pre = _towards(frame, (t_inv @ _entry_pre(next_raw))[:3, 3])
            s = replace(s, after=after, thickness=t)
        else:
            pre = frame @ _decenter_matrix(s.after) @ _translate_z(s.thickness)
        if s.is_stop and seen_stop:
            s = replace(s, is_stop=False)
        seen_stop = seen_stop or s.is_stop
        index_of.append(len(surfaces))
        surfaces.append(replace(s, index=len(surfaces)))
        origin.append(SurfaceOrigin(raw.role, raw.part, raw.file_index, raw.element))
        targets.append(frame)
    try:
        system = build_system(
            surfaces,
            name=name,
            note="bridge",
            wavelengths_um=template.wavelengths_um if template is not None else (_wavelength(source),),
            primary_wl_index=template.primary_wl_index if template is not None else 0,
            enpd_mm=template.enpd_mm if template is not None and template.enpd_mm else beam_mm,
            gcat=gcat,
            vers=template.vers if template is not None else None,
            source_path=template.source_path if template is not None else Path("<bridge>"),
            encoding=template.encoding if template is not None else "synthetic",
        )
    except ValueError as ex:
        raise _Reject("placement", f"합성 계 오류: {ex}") from ex
    built = surface_frames(system)
    residual = 0.0
    for j, want in enumerate(targets):
        if want is not None:
            residual = max(residual, float(np.max(np.abs(np.asarray(built[j].matrix, dtype=np.float64) - want))))
    if not residual <= PLACEMENT_TOL_MM:
        raise _Reject("placement", f"면 프레임이 목표와 {residual:.3e} mm 다름")
    return _Assembled(system, tuple(origin), tuple(index_of), residual)


def _wavelength(source: BridgeSource) -> float:
    return float(source.wl_um)


def _beam_diameter(source: BridgeSource, emission_half_angle_rad: float | None) -> float:
    """Rule 7's beam size at SURF 1, in ``enpd_mm`` (the side view's fan radius); see the module docstring."""
    if isinstance(source, LaserSource):
        return 2.0 * max(source.w0_mm)
    if isinstance(source, PlaneWaveSource):
        return source.diameter_mm
    half_angle = emission_half_angle_rad
    cone = math.asin(min(source.na, POINT_MAX_NA)) if half_angle is None else half_angle
    return 2.0 * source.distance_mm * math.tan(cone)


# --- chief ray and pilot -------------------------------------------------------------------------------------------


def source_plane_s(system: LensSystem, source: BridgeSource) -> float:
    """The label s0 of the source plane, as ``pipeline._Build._source_s``."""
    if isinstance(source, LaserSource):
        return min(source.waist_s_mm, -LEAD_MM)
    if isinstance(source, PointSource):
        return -source.distance_mm
    return min(-LEAD_FRACTION * vertex_s_mm(system)[-1], -LEAD_MM)


def _free(system: LensSystem) -> LensSystem:
    return replace(system, surfaces=tuple(replace(s, apertures=()) for s in system.surfaces))


def _chief_rays(system: LensSystem, source: BridgeSource, wl_um: float, glass: GlassProvider) -> RayBundle:
    s0 = source_plane_s(system, source)
    if isinstance(source, PointSource):
        stop = system.surfaces[system.stop_index]
        target = next(((ap.dx, ap.dy) for ap in stop.apertures if not ap.obscuration and ap.a > 0.0), (0.0, 0.0))
        obj = replace(system, surfaces=(replace(system.surfaces[0], thickness=-s0), *system.surfaces[1:]))
        return aim_chief_ray(obj, (source.xy_mm[0], source.xy_mm[1], s0), wl_um, glass, target_local=target)
    return RayBundle(np.array([[0.0, 0.0, s0]]), np.array([[0.0, 0.0, 1.0]]), wl_um)


def chief_ray(path: PathSystem, wl_um: float | None = None) -> TraceResult:
    """The one chief definition (plan §3.2-7), apertures removed as in the build; row k is surface k."""
    wl = _wavelength(path.source) if wl_um is None else wl_um
    return trace(_free(path.system), _chief_rays(path.system, path.source, wl, path.glass), path.glass)


def chief_opl_mm(path: PathSystem, wl_um: float | None = None) -> float:
    """``OPL_a`` of §3.3: chief optical path from the phase reference to the last surface's chief hit (f64)."""
    wl = _wavelength(path.source) if wl_um is None else wl_um
    chief = chief_ray(path, wl)
    n0 = float(path.glass.indices(path.system, wl)[0])
    s0 = source_plane_s(path.system, path.source)
    return float(chief.opl[-1, 0]) + n0 * (s0 - path.phase_reference.s_mm)


def _pilot_w_per_surface(
    system: LensSystem,
    source: BridgeSource,
    chief: TraceResult,
    glass: GlassProvider,
    emission_half_angle_rad: float | None = None,
) -> list[float]:
    """Larger pilot 1/e² radius arriving at each surface (index 0 unused), carried by the chief's parabasal blocks."""
    wl = _wavelength(source)
    wl_mm = wl * 1e-3
    media = glass.indices(system, wl)
    free = _free(system)
    mats = parabasal_matrices(free, chief, wl, glass)
    pos, dirs = chief.pos[:, 0], chief.dir[:, 0]
    s0 = source_plane_s(system, source)
    n0 = float(media[0])
    if isinstance(source, LaserSource):
        q = pilot_from_waist(source.w0_mm, (source.waist_s_mm,) * 2, s0, n0, wl, _as_frame(np.eye(4))).Q
    elif isinstance(source, PlaneWaveSource):
        a = 0.5 * source.diameter_mm
        q = pilot_from_waist((a, a), (s0, s0), s0, n0, wl, _as_frame(np.eye(4))).Q
    else:
        r = max(float((pos[1] - pos[0]) @ dirs[0]), GAP_ZERO_MM)
        half_angle = emission_half_angle_rad
        a = r * math.tan(math.asin(min(source.na, POINT_MAX_NA)) if half_angle is None else half_angle)
        q = (np.eye(2) / (n0 / r - 1j * wl_mm / (math.pi * a * a))).astype(np.complex128)
        q = q - (r / n0) * np.eye(2)  # back on the point's plane: the loop below walks the first gap again
    w = [math.nan]
    for k in range(1, len(system.surfaces)):
        q = q + (float((pos[k] - pos[k - 1]) @ dirs[k - 1]) / float(media[k - 1])) * np.eye(2)
        b = -np.linalg.inv(q).imag
        w.append(max(math.sqrt(wl_mm / (math.pi * b[i, i])) if b[i, i] > 0.0 else math.inf for i in (0, 1)))
        q = propagate_Q(q, mats[k - 1])
        q = 0.5 * (q + q.T)
    return w


def _local_hit(chief: TraceResult, j: int, frame: F64) -> tuple[float, float, F64]:
    """Chief hit on surface ``j`` in its local x, y and the arriving direction in local coordinates."""
    loc = (chief.pos[j, 0] - frame[:3, 3]) @ frame[:3, :3]
    return float(loc[0]), float(loc[1]), chief.dir[j - 1, 0] @ frame[:3, :3]


def _incidence_cos(surface: Surface, x: float, y: float, d_local: F64) -> float:
    module, attr = ENTRYPOINTS[f"sag.{surface.kind}"].split(":")
    _, zx, zy = getattr(importlib.import_module(module), attr)(surface, np.array([x]), np.array([y]))
    normal = np.array([-float(np.ravel(zx)[0]), -float(np.ravel(zy)[0]), 1.0])
    return abs(float(d_local @ normal)) / float(np.linalg.norm(normal))


# --- checks (rules 6, 8, ideal lens) --------------------------------------------------------------------------------


def _checked_chief(assembled: _Assembled, source: BridgeSource, glass: GlassProvider) -> TraceResult:
    """The chief of an assembled system after rule 8's checks. COORDBRK and plain air planes do not count as physical
    (their virtual segments are Zemax's own, e.g. ``plate_coordbrk20`` S4); a bench ``Pass`` and the last surface do."""
    system = assembled.system
    wl = _wavelength(source)
    try:
        rays = _chief_rays(system, source, wl, glass)
    except ValueError as ex:
        raise _Reject("path_no_chief", f"주광선 조준 실패: {ex}") from ex
    chief = trace(_free(system), rays, glass)
    if not bool(chief.valid[0]):
        k = int(chief.fail_surface[0])
        raise _Reject("path_no_chief", f"주광선이 면 {k}에서 실패 ({RayFailure(int(chief.fail_reason[0])).name})", k)
    pos, dirs = chief.pos[:, 0], chief.dir[:, 0]
    media = glass.indices(system, wl)
    start, previous = pos[0], dirs[0]
    last = len(system.surfaces) - 1
    for k in range(1, last + 1):
        s = system.surfaces[k]
        plain = s.kind == "COORDBRK" or (
            not s.is_mirror and s.kind != "PARAXIAL" and not s.apertures and media[k - 1] == media[k]
        )
        if plain and k != last and assembled.origin[k].role != "pass":
            continue
        t = float((pos[k] - start) @ previous)
        if t < -NEGATIVE_T_TOL_MM:
            raise _Reject("negative_path", f"면 {k}까지 경로 t = {t:.6g} mm < 0", k)
        start, previous = pos[k], dirs[k]
    real = trace(system, rays, glass)
    if int(real.fail_reason[0]) == RayFailure.VIGNETTED:
        k = int(real.fail_surface[0])
        raise _Reject("path_no_chief", f"면 {k}의 구경이 주광선을 막는다", k)
    return chief


def _axis_ray_reaches_a_far_stop(system: LensSystem, source: BridgeSource, glass: GlassProvider) -> bool:
    """True for an on-axis emitter whose axis ray already passes through the centre of a stop lying off the axis in path
    coordinates (a stop along a folded path). That ray is the chief, and the anchor gives it exactly; ``aim_chief_ray``
    starts from the straight line to the stop, so it could only add its 1e-9 mm residual (S-L-B: h = 9.6e-10 mm at the
    collimator, above the ideal lens threshold) or fail to reach the stop at all."""
    if not isinstance(source, PointSource) or source.xy_mm != (0.0, 0.0):
        return False
    stop = system.stop_index
    m = np.asarray(surface_frames(system)[stop].matrix, dtype=np.float64)
    if math.hypot(m[0, 3], m[1, 3]) <= PARAXIAL_H_MM:
        return False  # aiming starts on the axis anyway
    target = next(
        ((ap.dx, ap.dy) for ap in system.surfaces[stop].apertures if not ap.obscuration and ap.a > 0.0), (0.0, 0.0)
    )
    s0 = source_plane_s(system, source)
    rays = RayBundle(np.array([[0.0, 0.0, s0]]), np.array([[0.0, 0.0, 1.0]]), _wavelength(source))
    hit = trace(_free(system), rays, glass).pos[stop, 0]
    if not np.all(np.isfinite(hit)):
        return False
    local = (hit - m[:3, 3]) @ m[:3, :2] - np.asarray(target)
    return float(np.hypot(*local)) <= AIM_TOL_MM


def _check_paraxial(system: LensSystem, chief: TraceResult, options: BenchOptions) -> None:
    if options.allow_oblique_paraxial:
        return
    frames = [np.asarray(f.matrix, dtype=np.float64) for f in surface_frames(system)]
    for k, s in enumerate(system.surfaces):
        if s.kind != "PARAXIAL":
            continue
        x, y, d = _local_hit(chief, k, frames[k])
        h = math.hypot(x, y)
        theta = math.hypot(float(d[0]), float(d[1]))  # sin θ: exact for the 1e-9 rad threshold
        if h > PARAXIAL_H_MM or theta > PARAXIAL_THETA_RAD:
            text = f"이상 렌즈 면 {k}: h = {h:.3g} mm, θ = {theta:.3g} rad (문턱 {PARAXIAL_H_MM}, {PARAXIAL_THETA_RAD})"
            raise _Reject("paraxial_oblique", text, k)


def _rule6(
    raws: Sequence[_Raw],
    assembled: _Assembled,
    source: BridgeSource,
    chief: TraceResult,
    glass: GlassProvider,
    emission_half_angle_rad: float | None,
):
    """Rule 6 on the system with every raw in it: the raws with the apertures they need, and the ledger rows."""
    system = assembled.system
    frames = [np.asarray(f.matrix, dtype=np.float64) for f in surface_frames(system)]
    try:
        w = _pilot_w_per_surface(system, source, chief, glass, emission_half_angle_rad)
    except ValueError as ex:
        raise _Reject("pipeline", f"pilot 계산 실패: {ex}") from ex
    out: list[_Raw] = []
    rows: list[ExtentRow] = []
    for raw, j in zip(raws, assembled.index_of, strict=True):
        if raw.extent is None:
            out.append(raw)
            continue
        r_mm, cx, cy = raw.extent
        x, y, d = _local_hit(chief, j, frames[j])
        h = math.hypot(x - cx, y - cy)
        if h > r_mm:
            raise _Reject("path_no_chief", f"주광선이 {raw.part}의 범위 밖: h = {h:.6g} > R = {r_mm:.6g} mm", j)
        cos_t = _incidence_cos(raw.surface, x, y, d)
        add = (r_mm - h) * cos_t < RULE6_R_OVER_W * w[j]
        rows.append(
            ExtentRow(j, raw.part, raw.file_index, r_mm, h, math.degrees(math.acos(min(cos_t, 1.0))), w[j], add)
        )
        if add:
            ap = Aperture("circ", 0.0, r_mm, r_mm, cx, cy, False)
            apertures = (*raw.surface.apertures, ap)
            if j == system.stop_index and not raw.surface.apertures and (cx != 0.0 or cy != 0.0):
                # aiming reads the stop's first aperture (pipeline.py:1431): one that clips nothing keeps the vertex
                wide = 2.0 * (r_mm + math.hypot(cx, cy))
                apertures = (Aperture("circ", 0.0, wide, wide, 0.0, 0.0, False), ap)
            raw = replace(raw, surface=replace(raw.surface, apertures=apertures))
        out.append(raw)
    return out, rows


# --- the bridge ----------------------------------------------------------------------------------------------------


def _path_frame(raws: Sequence[_Raw], source: BenchSource) -> tuple[F64, float]:
    """``T_path`` and the distance from the source frame's origin to the foot of the first element's vertex."""
    src = _check_rigid(source.frame, "source frame")
    t0 = float((_entry_pre(raws[0])[:3, 3] - src[:3, 3]) @ src[:3, 2])
    t_path = src.copy()
    t_path[:3, 3] = src[:3, 3] + t0 * src[:3, 2]
    return t_path, t0


def _path_source(source: BridgeSource, t0: float) -> BridgeSource:
    if isinstance(source, LaserSource):
        return replace(source, waist_s_mm=-t0)
    if isinstance(source, PointSource):
        if not t0 > 0.0:
            raise _Reject("source_behind", f"점광원이 첫 요소 뒤 {-t0:.6g} mm에 있다")
        return replace(source, distance_mm=t0)
    if isinstance(source, PlaneWaveSource):
        return source
    raise TypeError(f"the bridge takes laser, point and plane-wave sources, got {source!r}")


def build_path_system(
    elements: Sequence[PathElement],
    source: BenchSource,
    options: BenchOptions = BenchOptions(),  # noqa: B008 - frozen
    *,
    glass: GlassProvider | None = None,
) -> PathSystem | BridgeRejected:
    """The synthetic ``LensSystem`` of one arm (module docstring). A malformed call raises; a path that cannot carry a
    chief ray returns ``BridgeRejected``."""
    glass = default_glass() if glass is None else glass
    try:
        return _build(elements, source, options, glass)
    except _Reject as r:
        return r.rejected


def _build(
    elements: Sequence[PathElement], source: BenchSource, options: BenchOptions, glass: GlassProvider
) -> PathSystem:
    raws = _expand(elements)
    t_path, t0 = _path_frame(raws, source)
    t_inv = _rigid_inverse(t_path)
    path_source = _path_source(source.source, t0)

    spans = [e for e in elements if isinstance(e, ZmxSpan)]
    first = elements[0]
    template = first.system if isinstance(first, ZmxSpan) and first.first == 1 and not first.reverse else None
    surf0 = template.surfaces[0] if template is not None else make_surface(0, thickness=math.inf)
    gcat = tuple(dict.fromkeys(g for span in spans for g in span.system.gcat))
    if template is not None and not any(r.surface.is_stop for r in raws):
        raws[0] = replace(raws[0], surface=replace(raws[0].surface, is_stop=True))  # the file's own stop_index = 1

    beam_mm = _beam_diameter(path_source, source.emission_half_angle_rad)

    def assemble(subset: Sequence[_Raw], force_anchor: bool = False) -> _Assembled:
        return _assemble(subset, t_inv, surf0, template, gcat, path_source, beam_mm, options.name, force_anchor)

    # every raw in: chief, and rule 6 on the surfaces rule 5 may remove (their chief hit needs a row)
    everything = assemble(raws)
    if _axis_ray_reaches_a_far_stop(everything.system, path_source, glass):
        raws = [replace(r, surface=replace(r.surface, is_stop=False)) for r in raws]
        everything = assemble(raws)
    chief = _checked_chief(everything, path_source, glass)
    rows: list[ExtentRow] = []
    if options.extent_apertures:
        raws, rows = _rule6(raws, everything, path_source, chief, glass, source.emission_half_angle_rad)
    kept = [r for r in raws if r.role != "pass" or r.surface.apertures]
    assembled = assemble(kept, force_anchor=kept[0] is not raws[0]) if len(kept) != len(raws) or rows else everything
    chief = _checked_chief(assembled, path_source, glass)
    _check_paraxial(assembled.system, chief, options)

    final = {id(r): j for r, j in zip(kept, assembled.index_of, strict=True)}
    ledger = tuple(replace(row, surface=_final_index(row, raws, everything, final)) for row in rows)
    return PathSystem(
        assembled.system,
        path_source,
        t_path,
        PhaseReference(-t0),
        assembled.origin,
        ledger,
        assembled.residual_mm,
        glass,
        options,
    )


def _final_index(row: ExtentRow, raws: Sequence[_Raw], everything: _Assembled, final: dict[int, int]) -> int:
    for raw, j in zip(raws, everything.index_of, strict=True):
        if j == row.surface:
            return final.get(id(raw), -1)
    return -1


# --- one arm -------------------------------------------------------------------------------------------------------


def gouy_phase(source: LaserSource, s_mm: float, n: float) -> float:
    """TEM00 on-axis Gouy phase at plane ``s_mm``: ``½·Σ_axis atan((s − s_waist)/zR)``, the phase of ``q0/q`` (D18)."""
    z = s_mm - source.waist_s_mm
    return 0.5 * sum(math.atan(z / (math.pi * w * w * n / (source.wl_um * 1e-3))) for w in source.w0_mm)


def with_wavelength(path: PathSystem, wl_um: float) -> PathSystem:
    """The same path at another wavelength: the geometry is unchanged, the media follow ``glass.indices`` there."""
    return replace(path, source=replace(path.source, wl_um=wl_um))


def pipeline(
    path: PathSystem,
    grid: GridSpec,
    surface_model: SurfaceModel = "ray",
    input_field: tuple[Field, PilotState] | None = None,
    n_rays: int | None = None,
    s_end_mm: float | None = None,
) -> WavePipeline:
    """The ``WavePipeline`` of a bridged system, in the path frame."""
    return WavePipeline(
        path.system,
        path.glass,
        path.source,
        grid,
        surface_model,
        input_field=input_field,
        n_rays=n_rays,
        s_end_mm=s_end_mm,
    )


def laser_input(path: PathSystem, plane: InputPlane, *, gouy: bool = True) -> tuple[Field, PilotState]:
    """TEM00 with its Gouy phase on the input plane (plan §3.3, F5). ``gouy=False`` is the negative control."""
    src = path.source
    if not isinstance(src, LaserSource):
        raise TypeError("laser_input needs a laser path")
    pilot = pilot_from_waist(src.w0_mm, (src.waist_s_mm,) * 2, plane.s_mm, plane.n, src.wl_um, plane.frame)
    mode = _gauss_mode(plane, pilot)
    psi = gouy_phase(src, plane.s_mm, plane.n) if gouy else 0.0
    if psi != 0.0:
        mode = replace(
            mode, u=(np.asarray(mode.u, np.complex128) * complex(math.cos(psi), math.sin(psi))).astype(np.complex64)
        )
    return mode, pilot


def emitter_input(
    path: PathSystem,
    plane: InputPlane,
    led: LedSource,
    wl_um: float,
    xy_mm: tuple[float, float] = (0.0, 0.0),
    na: float | None = None,
) -> tuple[Field, PilotState]:
    """One emitter point of an LED on the input plane of a point-source path (``led_section.point_field``), for a build
    or a replay. ``xy_mm`` is in the source frame's x, y; ``led.distance_mm`` is taken from the path."""
    src = path.source
    if not isinstance(src, PointSource):
        raise TypeError("emitter_input needs a point-source path")
    return point_field(plane, replace(led, distance_mm=src.distance_mm), wl_um, xy_mm, na=na)


def run_arm(
    path: PathSystem,
    grid: GridSpec | None = None,
    surface_model: SurfaceModel = "ray",
    *,
    preview: bool = False,
    input_field: tuple[Field, PilotState] | None = None,
    n_rays: int | None = None,
    cancel: CancelToken | None = None,
) -> ArmField | BridgeRejected:
    """Build one arm and read it at the detector plane (module docstring)."""
    grid = GridSpec() if grid is None else grid
    try:
        given = input_field
        if given is None and isinstance(path.source, LaserSource):
            given = laser_input(path, pipeline(path, grid, surface_model, n_rays=n_rays).input_plane(preview))
        cache = pipeline(path, grid, surface_model, given, n_rays).build_cache(cancel, preview)
        s_end = cache.s_range()[1]
        here = cache.at(s_end)
        warnings = tuple(cache.warnings_at(s_end))
    except ValueError as ex:
        return BridgeRejected("pipeline", f"파이프라인 실패: {ex}")
    hit = chief_ray(path).pos[-1, 0]
    gap = float(np.max(np.abs(np.asarray(here.frame.matrix, dtype=np.float64)[:3, 3] - hit)))
    return ArmField(path, path.field_in_bench(here), here, chief_opl_mm(path), s_end, gap, cache, given, warnings)


__all__ = [
    "ArmField",
    "BenchOptions",
    "BenchSource",
    "BridgeRejected",
    "Detector",
    "ExtentRow",
    "IdealLens",
    "Mirror",
    "Pass",
    "PathElement",
    "PathSystem",
    "PhaseReference",
    "SurfaceOrigin",
    "ZmxSpan",
    "build_path_system",
    "chief_opl_mm",
    "chief_ray",
    "default_glass",
    "emitter_input",
    "euler_xyz_deg",
    "frame_at",
    "gouy_phase",
    "laser_input",
    "pipeline",
    "rigid",
    "run_arm",
    "source_plane_s",
    "whole_file",
    "with_wavelength",
]
