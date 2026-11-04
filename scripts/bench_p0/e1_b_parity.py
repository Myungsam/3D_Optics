"""E1b: does the compose frame keep image parity through 1, 2 and 3 flat mirrors? (plan row at line 398, §3.3 at lines
205-235; lane sheet row p0-e1b).

Re-run from a clean checkout, no other input: ``uv run python scripts/bench_p0/e1_b_parity.py``.
``OPTRAY_BENCH_QUICK=1`` is a smoke test: the row and the planted defects on a 128² field, no range families, and the
result goes outside the repo. The whole run takes about three minutes on one slot.

The row: Gaussian w0 = 1 mm, off axis (0.5, 0.3) mm, 45° mirrors tilted about x, gaps 50 mm, radius 15, detector 50 mm
behind the last, ±4 mm. ``bench_scenes.e1b_parity`` fills in what the plan leaves open (G17): 0.6328 µm, waist 50 mm
before M1, staircase +z → +y → +z → +y, detector and field 256². So 1 px = 31.25 µm and the limit 0.1 px is 3.125 µm.
"a1·a2" are the surface models ``thin`` and ``ray`` (``wave_types.py:78-79``), not the architecture options of the
plan's §2.3 that share the names: architecture a2 has no code. ``hybrid`` (a3) also runs, outside the row. The estimator
is the intensity centroid on the detector's pixels from ``compose.evaluate_arm``. The rays come from ``trace_rays``
below, a plain reflection kernel on the scene's numbers that imports nothing from ``optray`` or the bridge.

Why more than the row's scene: ``e1b_parity`` puts the source axis itself at (0.5, 0.3), so the chief carries the offset
and the Gaussian sits centred on the chief. A centred Gaussian has the same centroid in either handedness: that reading
can only see the frame's origin, and a planted flip of the frame goes unnoticed (``row_scene_is_blind_to_a_flip``). So
the row runs in the readings of ``READINGS``, all gating:

- ``scene``: ``e1b_parity`` as written. Mirrors hit off their vertices; beam centred on the chief.
- ``offset``, ``offset_orth``: chief on the vertices, the Gaussian moved inside the input field by (0.5, 0.3) and by the
  perpendicular (−0.3, 0.5). The field's array is now off centre, so a wrong flip shows at 2·|y|, 19.2 px.
- ``both``: the scene's chief and the field offset together.

Three centroids of the ``offset`` kind fix the 2 × 2 map from the source plane to the detector, whose determinant is the
parity (``measure_parity``), and the ``F``-shaped image of ``measure_image`` tests the whole picture: the best of the
eight flips and quarter turns must be the one the rays say.

Range families (``family_*``): what the row does not reach, under the same 0.1 px and outside the verdict. Offset, tilt,
replay, mirror count, gaps, incidence, Michelson arms, tilt axis, source frame and pose, detector tilt and turn, waist,
ellipse, clipping by a mirror's rim, grid, the LED emitter route, and random chains. ``slope`` is the wavefront's mean
direction on the detector against the ray's, in rad, the second half of parity: it is measured where neighbouring pixels
resolve it. ``measure_window_margin`` is the one limit found: a beam off the chief needs room inside the field's window,
which has nothing to do with parity, so it is a table and a control rather than a family.

Not checked: lenses or plates on the path (E1e, E1f, E1a), the ideal lens off axis (E1g), two-arm fringes (E1d), and the
interference term in general. ``compose``'s ``near_caustic`` handling is not reached: no detector here is past a focus.
Its ζ ASM route is reached (``family_waist``), but only its centroid is judged here; ``test_compose`` owns its field.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import permutations, product
from typing import Any
from unittest import mock

import common
import numpy as np
from numpy.typing import ArrayLike, NDArray
from proto import compose as compose_module
from proto.bridge import (
    BenchSource,
    BridgeRejected,
    PathSystem,
    build_path_system,
    emitter_input,
    frame_at,
    laser_input,
    pipeline,
    rigid,
    run_arm,
)
from proto.compose import Arm as ComposeArm
from proto.compose import ArmAtDetector, Detector, evaluate_arm
from proto.scene_path import arm_elements, arm_path, scene_led

import optray.wave.pipeline as pipeline_module
from optray.contracts.optics_types import Frame
from optray.contracts.source_imaging_types import LaserSource
from optray.contracts.wave_types import Field, GridSpec, InputPlane, PilotState, SurfaceModel
from tests.data.bench_scenes import HENE_UM, Arm, Part, Scene, Source, e1b_parity
from tests.data.bench_scenes import Detector as SceneDetector

F64 = NDArray[np.float64]

LIMIT_PX = 0.1  # plan line 398
LIMIT_GAP_MM = 1e-9  # the bridge's chief_gap_mm, compose's check of a frame origin against the chief
LIMIT_AXES = 1e-11  # not in the row: E1a's frame limit (plan line 397) on the frame's axes against the rule
# Each element of the measured map is good to 0.1 px / 0.3 mm = 0.0104 when the row's limit holds, so the product of the
# two determinants is at least about 0.98. It is about −1 for a wrong parity.
LIMIT_DET_PRODUCT = 0.98
OFFSET_MM = (0.5, 0.3)  # plan line 398
OFFSET_ORTH_MM = (-0.3, 0.5)
ROW_MODELS: tuple[SurfaceModel, ...] = ("thin", "ray")  # the plan's a1, a2: wave_types.py:78-79
ALL_MODELS: tuple[SurfaceModel, ...] = (*ROW_MODELS, "hybrid")
MIRROR_COUNTS = (1, 2, 3)
GRID = GridSpec(n=256, preview_n=256, n_max=512)  # G17: field 256²
QUICK_GRID = GridSpec(n=128, preview_n=128, n_max=256)
PITCH_256 = 6.0 / 256.0  # the field's own pitch at w0 = 1 mm: ±3 w over 256 samples
# The same pitch with twice the window.
WIDE_GRID = GridSpec(n=512, preview_n=256, n_max=512, dx_mm=PITCH_256, dy_mm=PITCH_256)
READINGS = {
    "scene": {"on_vertex": False, "offset": (0.0, 0.0)},
    "offset": {"on_vertex": True, "offset": OFFSET_MM},
    "offset_orth": {"on_vertex": True, "offset": OFFSET_ORTH_MM},
    "both": {"on_vertex": False, "offset": OFFSET_MM},
}
ON_VERTEX_WAIST = (0.0, 0.0, -50.0)
FAR_RADIUS = 100.0  # a mirror that clips nothing under rule 6, up to 80° incidence
GENERAL_POSE = rigid(33.0, 47.0, -112.0, (500.0, -400.0, 300.0))  # the bridge's and E1h's general pose
RANDOM_DRAWS = 30
RANDOM_SEED = 20261104
FAMILY_REV = 2  # in the checkpoint key: raise it when the code behind a family changes
# An F has no flip or quarter-turn symmetry. Lobe w = 0.25 mm, spaced 0.6 mm.
F_LOBES = ((-0.6, -0.9), (-0.6, -0.3), (-0.6, 0.3), (-0.6, 0.9), (0.0, 0.9), (0.6, 0.9), (0.0, 0.3))
F_LOBE_W_MM = 0.25
LIMIT_IMAGE_REL_L2 = 5e-3  # not a plan limit: it asks that the right flip fits at least 100× better than the others
SIGN_TEST_F_MM = 100.0  # preamble: "a converging f = 100 mm lens focuses at +100 mm"
SIGN_TEST_GRID = GridSpec(n=1024, preview_n=256, n_max=1024, auto_promote=False)
SIGN_TEST_TOL_MM = 0.5


# ---- the independent ray kernel: numpy and the scene's numbers only ----------------------------------------------


def _unit(v: ArrayLike) -> F64:
    a = np.asarray(v, dtype=np.float64)
    return a / np.linalg.norm(a)


def _reflect(v: F64, normal: F64) -> F64:
    return v - 2.0 * (v @ normal)[..., None] * normal


def source_axes(scene: Scene) -> tuple[F64, F64, F64]:
    """The source frame's x, y, z in the bench: z along the source, x from ``x_axis``, y = z × x."""
    ez = _unit(scene.source.direction)
    x = np.asarray(scene.source.x_axis, dtype=np.float64)
    ex = _unit(x - (x @ ez) * ez)
    return ex, np.cross(ez, ex), ez


def detector_axes(det: SceneDetector) -> tuple[F64, F64, F64]:
    """u, v = normal × u (``bench_scenes.Detector``), normal."""
    normal = _unit(det.normal)
    u = np.asarray(det.u_axis, dtype=np.float64)
    eu = _unit(u - (u @ normal) * normal)
    return eu, np.cross(normal, eu), normal


@dataclass(frozen=True)
class Rays:
    uv: F64  # (n, 2): detector coordinates of each ray's hit, mm
    hit: F64  # (n, 3): the hit in the bench
    direction: F64  # (n, 3): direction at the detector
    length: F64  # (n,): path from the start plane
    alive: NDArray[np.bool_]  # (n,): met every mirror inside its radius


def trace_rays(
    scene: Scene, offsets: ArrayLike, cosines: ArrayLike = (0.0, 0.0), arm: int = 0, *, clip: bool = False
) -> Rays:
    """Rays from the source plane at ``offsets`` (n, 2) in the source frame, with direction cosines ``cosines`` on the
    source's x and y. Flat mirrors by the reflection law, a splitter's ``:T`` passes straight. Lies outside ``optray``
    on purpose: this is what the wave result is compared with."""
    off = np.atleast_2d(np.asarray(offsets, dtype=np.float64))
    cos = np.broadcast_to(np.atleast_2d(np.asarray(cosines, dtype=np.float64)), off.shape)
    ex, ey, ez = source_axes(scene)
    p = np.asarray(scene.source.position, dtype=np.float64) + off[:, 0, None] * ex + off[:, 1, None] * ey
    axial = np.sqrt(1.0 - np.sum(cos * cos, axis=1))
    v = cos[:, 0, None] * ex + cos[:, 1, None] * ey + axial[:, None] * ez
    length = np.zeros(len(off))
    alive = np.ones(len(off), dtype=bool)
    tokens = scene.arms[arm].path
    for token in tokens[:-1]:
        part_id, _, event = token.partition(":")
        if event != "R":
            continue
        part = scene.part(part_id)
        position = np.asarray(part.position, dtype=np.float64)
        normal = _unit(part.normal)
        t = (position - p) @ normal / (v @ normal)
        p = p + t[:, None] * v
        length = length + t
        if clip:
            alive = alive & (np.linalg.norm(p - position, axis=1) <= part.radius_mm)
        v = _reflect(v, normal)
    det = next(d for d in scene.detectors if d.id == tokens[-1])
    eu, ev, normal = detector_axes(det)
    position = np.asarray(det.position, dtype=np.float64)
    t = (position - p) @ normal / (v @ normal)
    hit = p + t[:, None] * v
    rel = hit - position
    return Rays(np.column_stack([rel @ eu, rel @ ev]), hit, v, length + t, alive)


def ray_map(scene: Scene, arm: int = 0) -> F64:
    """2 × 2 map from source-plane offsets to detector coordinates. Its determinant is the rays' parity."""
    uv = trace_rays(scene, [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], arm=arm).uv
    return np.column_stack([uv[1] - uv[0], uv[2] - uv[0]])


def mirror_image_axes(scene: Scene, arm: int = 0) -> F64:
    """The source frame reflected at every mirror, as columns x, y, z: left-handed after an odd count. This is where a
    wave's own x, y go, and the frame by rule differs from it in y exactly when the field's array has to be flipped."""
    x, y, z = source_axes(scene)
    for token in scene.arms[arm].path[:-1]:
        part_id, _, event = token.partition(":")
        if event == "R":
            normal = _unit(scene.part(part_id).normal)
            x, y, z = _reflect(x, normal), _reflect(y, normal), _reflect(z, normal)
    return np.column_stack([x, y, z])


def frame_by_rule(scene: Scene, arm: int = 0) -> F64:
    """The chief's frame at the detector by AGENTS.md's rule, x′ = reflect(x), y′ = z′ × x′, as columns x, y, z."""
    image = mirror_image_axes(scene, arm)
    return np.column_stack([image[:, 0], np.cross(image[:, 2], image[:, 0]), image[:, 2]])


# ---- scenes -------------------------------------------------------------------------------------------------------


def on_vertex(scene: Scene) -> Scene:
    """The scene with its source axis on the row's mirror vertices."""
    return replace(scene, source=replace(scene.source, position=ON_VERTEX_WAIST))


def _perpendicular(normal: F64) -> F64:
    """The detector's u: x, unless x is along the normal."""
    return _unit((1.0, 0.0, 0.0)) if abs(normal[0]) < 0.9 else _unit((0.0, 1.0, 0.0))


def chain_scene(
    normals: Sequence[ArrayLike],
    legs: Sequence[float],
    *,
    start: ArrayLike = ON_VERTEX_WAIST,
    direction: ArrayLike = (0.0, 0.0, 1.0),
    x_axis: ArrayLike = (1.0, 0.0, 0.0),
    w_mm: float = 1.0,
    radius_mm: float = FAR_RADIUS,
    half_width_mm: float = 4.0,
    n_px: int = 256,
) -> Scene:
    """Mirrors placed by walking the axis ray from ``start``: ``legs[i]`` to mirror i, and ``legs[-1]`` from the last to
    the detector, which faces the beam. Rebuilds ``e1b_parity`` from its numbers (``test_e1b``)."""
    p = np.asarray(start, dtype=np.float64)
    d = _unit(direction)
    parts = []
    for i, (normal, leg) in enumerate(zip(normals, legs[:-1], strict=True)):
        n = _unit(normal)
        p = p + leg * d
        parts.append(Part(f"M{i + 1}", "mirror", tuple(p.tolist()), tuple(n.tolist()), radius_mm))
        d = _reflect(d, n)
    p = p + legs[-1] * d
    normal = -d
    detector = SceneDetector(
        "D", tuple(p.tolist()), tuple(normal.tolist()), tuple(_perpendicular(normal).tolist()), half_width_mm, n_px
    )
    tokens = (*(f"M{i + 1}:R" for i in range(len(parts))), "D")
    source = Source(
        "laser", tuple(np.asarray(start, float).tolist()), tuple(_unit(direction).tolist()), x_axis, HENE_UM, w_mm
    )
    return Scene("E1b-chain", {}, tuple(parts), source, (detector,), 256, (Arm("D", tokens, tokens),), ("centroid",))


def staircase(n_mirrors: int, gap_mm: float = 50.0, **kwargs: Any) -> Scene:
    """The row's fold for any count: normals alternate, every gap and the source's 50 mm stay."""
    normals = [(0.0, 1.0, -1.0) if i % 2 == 0 else (0.0, -1.0, 1.0) for i in range(n_mirrors)]
    return chain_scene(normals, [50.0, *([gap_mm] * n_mirrors)], **kwargs)


def _rotated(v: F64, axis: ArrayLike, angle_deg: float) -> F64:
    k = _unit(axis)
    a = math.radians(angle_deg)
    return v * math.cos(a) + np.cross(k, v) * math.sin(a) + k * (k @ v) * (1.0 - math.cos(a))


def turning_normals(count: int, axis: ArrayLike, incidence_deg: float) -> list[F64]:
    """Normals of ``count`` mirrors met at ``incidence_deg``, each turning the +z beam about ``axis`` the same way."""
    d = np.array([0.0, 0.0, 1.0])
    normals = []
    for _ in range(count):
        out = _rotated(d, axis, 180.0 - 2.0 * incidence_deg)
        normals.append(_unit(d - out))
        d = out
    return normals


def with_detector(
    scene: Scene,
    *,
    tilt_deg: float = 0.0,
    tilt_about_v: bool = False,
    turn_deg: float = 0.0,
    flip_normal: bool = False,
    half_width_mm: float | None = None,
    n_px: int | None = None,
) -> Scene:
    """The scene's detector tilted about its u or v through its centre, turned in its plane, or facing the other way."""
    det = scene.detector
    eu, ev, normal = detector_axes(det)
    axis = ev if tilt_about_v else eu
    normal_new, u_new = _rotated(normal, axis, tilt_deg), _rotated(eu, axis, tilt_deg)
    u_new = _rotated(u_new, normal_new, turn_deg)
    if flip_normal:
        normal_new = -normal_new
    changed = replace(
        det,
        normal=tuple(normal_new.tolist()),
        u_axis=tuple(u_new.tolist()),
        half_width_mm=det.half_width_mm if half_width_mm is None else half_width_mm,
        n_px=det.n_px if n_px is None else n_px,
    )
    return replace(scene, detectors=(changed,))


def posed(scene: Scene, pose: F64) -> Scene:
    """The whole scene through the rigid ``pose``."""
    rot, t = pose[:3, :3], pose[:3, 3]

    def point(v: ArrayLike) -> tuple[float, ...]:
        return tuple((rot @ np.asarray(v, dtype=np.float64) + t).tolist())

    def vector(v: ArrayLike) -> tuple[float, ...]:
        return tuple((rot @ np.asarray(v, dtype=np.float64)).tolist())

    parts = tuple(replace(p, position=point(p.position), normal=vector(p.normal)) for p in scene.parts)
    detectors = tuple(
        replace(d, position=point(d.position), normal=vector(d.normal), u_axis=vector(d.u_axis))
        for d in scene.detectors
    )
    s = scene.source
    source = replace(s, position=point(s.position), direction=vector(s.direction), x_axis=vector(s.x_axis))
    return replace(scene, parts=parts, source=source, detectors=detectors)


def michelson_scene() -> Scene:
    """Two arms of a Michelson, normal incidence included. Equal arms, so both land the same image on D."""
    split = _unit((0.0, 1.0, 1.0))
    parts = (
        Part("BS", "splitter", (0.0, 0.0, 0.0), tuple(split.tolist()), 30.0),
        Part("MA", "mirror", (0.0, 0.0, 50.0), (0.0, 0.0, -1.0), 15.0),
        Part("MB", "mirror", (0.0, -50.0, 0.0), (0.0, 1.0, 0.0), 15.0),
    )
    detector = SceneDetector("D", (0.0, 50.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), 4.0, 256)
    source = Source("laser", ON_VERTEX_WAIST, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), HENE_UM, 1.0)
    a = ("BS:T", "MA:R", "BS:R", "D")
    b = ("BS:R", "MB:R", "BS:T", "D")
    return Scene("E1b-mich", {}, parts, source, (detector,), 256, (Arm("D", a, a), Arm("D", b, b)), ("centroid",))


# ---- the wave side ------------------------------------------------------------------------------------------------


def as_frame(m: F64) -> Frame:
    return Frame(tuple(tuple(float(v) for v in row) for row in m))  # type: ignore[arg-type]


def compose_detector(scene: Scene) -> Detector:
    """``bench_scenes.Detector`` as ``compose`` takes it. u, v are its local x, y; the pitch is width over pixels."""
    det = scene.detector
    pitch = 2.0 * det.half_width_mm / det.n_px
    return Detector(as_frame(frame_at(det.position, det.normal, det.u_axis)), det.n_px, det.n_px, pitch, pitch)


def opl_phase(opl_mm: NDArray[np.float64], k0_per_mm: float) -> NDArray[np.complex128]:
    """D18: phase = −k0·OPL. The only place this script makes a phase; ``sign_test`` checks it."""
    return np.exp(-1j * k0_per_mm * opl_mm)


def plane_axes(plane: InputPlane) -> tuple[F64, F64]:
    ny, nx = plane.shape
    return (np.arange(nx) - nx // 2) * plane.dx_mm, (np.arange(ny) - ny // 2) * plane.dy_mm


@dataclass(frozen=True)
class Beam:
    """What enters on the waist plane, in the source frame: a TEM00 moved by ``offset_mm``, tilted to ``cosines``."""

    offset_mm: tuple[float, float] = (0.0, 0.0)
    cosines: tuple[float, float] = (0.0, 0.0)


def _on_waist(path: PathSystem, plane: InputPlane) -> tuple[Field, PilotState]:
    mode, pilot = laser_input(path, plane)
    if abs(plane.s_mm - path.source.waist_s_mm) > 1e-9:
        raise ValueError(f"the input plane s = {plane.s_mm} is not the waist s = {path.source.waist_s_mm}")
    return mode, pilot


def beam_input(path: PathSystem, plane: InputPlane, beam: Beam) -> tuple[Field, PilotState]:
    """``laser_input``'s TEM00, moved and tilted. ``Beam()`` gives its field to complex64 rounding (``test_e1b``)."""
    mode, pilot = _on_waist(path, plane)
    x, y = plane_axes(plane)
    wx, wy = path.source.w0_mm
    u: NDArray[np.complex128] = np.exp(
        -(((x[None, :] - beam.offset_mm[0]) / wx) ** 2) - ((y[:, None] - beam.offset_mm[1]) / wy) ** 2
    ).astype(np.complex128)
    if beam.cosines != (0.0, 0.0):
        u = u * opl_phase(beam.cosines[0] * x[None, :] + beam.cosines[1] * y[:, None], mode.k0_per_mm)
    return replace(mode, u=u.astype(np.complex64)), pilot


def lobes_input(path: PathSystem, plane: InputPlane) -> tuple[Field, PilotState]:
    """The ``F`` of ``F_LOBES`` on the waist plane."""
    mode, pilot = _on_waist(path, plane)
    x, y = plane_axes(plane)
    u = np.zeros(plane.shape, dtype=np.float64)
    for cx, cy in F_LOBES:
        u += np.exp(-(((x[None, :] - cx) ** 2 + (y[:, None] - cy) ** 2) / F_LOBE_W_MM**2))
    return replace(mode, u=u.astype(np.complex64)), pilot


def lobes_analytic(x: F64, y: F64, length_mm: float, k0_per_mm: float) -> NDArray[np.complex128]:
    """The same lobes after free space ``length_mm``: q = z + i·zR and ``(i·zR/q)·exp(−i·k0·r²/(2q))`` (D18)."""
    z_r = k0_per_mm * F_LOBE_W_MM**2 / 2.0
    q = length_mm + 1j * z_r
    out = np.zeros(np.broadcast(x, y).shape, dtype=np.complex128)
    for cx, cy in F_LOBES:
        out += (1j * z_r / q) * np.exp(-1j * k0_per_mm * ((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * q))
    return out


def scene_path_of(scene: Scene, arm: int = 0, w0_mm: tuple[float, float] | None = None) -> PathSystem | BridgeRejected:
    """The arm through the bridge; ``w0_mm`` asks for an elliptical laser, which ``bench_scenes.Source`` cannot hold."""
    if w0_mm is None:
        return arm_path(scene, arm)
    s = scene.source
    source = BenchSource(LaserSource(s.wl_um, w0_mm, 0.0, (1.0, 1.0)), frame_at(s.position, s.direction, s.x_axis))
    return build_path_system(arm_elements(scene, scene.arms[arm]), source)


@dataclass(frozen=True, eq=False)
class Shot:
    """One arm's field at the detector plane, frame in the bench."""

    field: Field
    opl_mm: float
    gap_mm: float
    warnings: tuple[str, ...]


InputMaker = Callable[[PathSystem, InputPlane], tuple[Field, PilotState]]


def shoot(
    scene: Scene,
    model: SurfaceModel,
    make_input: InputMaker,
    *,
    grid: GridSpec = GRID,
    route: str = "build",
    arm: int = 0,
    w0_mm: tuple[float, float] | None = None,
) -> Shot | BridgeRejected:
    """The input through the pipeline: its own ``build``, or ``replay`` on a frozen build of the centred TEM00."""
    path = scene_path_of(scene, arm, w0_mm)
    if isinstance(path, BridgeRejected):
        return path
    if route == "build":
        plane = pipeline(path, grid, model).input_plane(False)
        built = run_arm(path, grid, model, input_field=make_input(path, plane))
        if isinstance(built, BridgeRejected):
            return built
        return Shot(built.field, built.opl_mm, built.chief_gap_mm, tuple(w[0] for w in built.warnings))
    built = run_arm(path, grid, model)
    if isinstance(built, BridgeRejected):
        return built
    field = built.replay(make_input(path, built.cache.plane)[0])
    notes = tuple(w[0] for w in (*built.warnings, *built.cache.replay_warnings()))
    return Shot(field, built.opl_mm, built.chief_gap_mm, notes)


def centroid(intensity: F64, det: Detector) -> tuple[float, float]:
    u_axis, v_axis = det.axes_xy()
    total = float(intensity.sum())
    return float(intensity.sum(axis=0) @ u_axis) / total, float(intensity.sum(axis=1) @ v_axis) / total


def second_moments(intensity: F64, det: Detector) -> F64:
    """Central 2 × 2 moment matrix of the intensity in detector coordinates."""
    u_axis, v_axis = det.axes_xy()
    cu, cv = centroid(intensity, det)
    du, dv = u_axis - cu, v_axis - cv
    total = float(intensity.sum())
    uu = float(intensity.sum(axis=0) @ (du * du)) / total
    vv = float(intensity.sum(axis=1) @ (dv * dv)) / total
    uv = float(dv @ (intensity @ du)) / total
    return np.array([[uu, uv], [uv, vv]])


def phase_slope(at: ArmAtDetector, det: Detector) -> tuple[float, float]:
    """Intensity-weighted mean phase gradient on the detector (rad/mm), from products of neighbouring pixels."""
    u = at.u()
    su = float(np.angle(np.sum(u[:, 1:] * np.conj(u[:, :-1])))) / det.dx
    sv = float(np.angle(np.sum(u[1:, :] * np.conj(u[:-1, :])))) / det.dy
    return su, sv


def field_centroid_in_bench(field: Field) -> F64:
    """The centroid of ``|u|²`` read in the field's own frame and carried to the bench, without ``compose``."""
    m = np.asarray(field.frame.matrix, dtype=np.float64)
    ny, nx = field.u.shape
    x = (np.arange(nx) - nx // 2) * field.dx
    y = (np.arange(ny) - ny // 2) * field.dy
    power = np.abs(field.u.astype(np.complex128)) ** 2
    total = float(power.sum())
    cx, cy = float(power.sum(axis=0) @ x) / total, float(power.sum(axis=1) @ y) / total
    return m[:3, 3] + cx * m[:3, 0] + cy * m[:3, 1]


def measure(
    case: str,
    scene: Scene,
    model: SurfaceModel,
    beam: Beam = Beam(),  # noqa: B008 - frozen
    *,
    grid: GridSpec = GRID,
    route: str = "build",
    arm: int = 0,
    w0_mm: tuple[float, float] | None = None,
    slope: bool = False,
) -> dict[str, Any]:
    """One beam against one ray. ``err_px`` is the row's number; ``field_err_um`` is the pipeline's share of it, without
    ``compose``; the rest are the chief's frame and path against the kernel."""
    record: dict[str, Any] = {"case": case, "model": model, "route": route}

    def make_input(path: PathSystem, plane: InputPlane) -> tuple[Field, PilotState]:
        return beam_input(path, plane, beam)

    shot = shoot(scene, model, make_input, grid=grid, route=route, arm=arm, w0_mm=w0_mm)
    if isinstance(shot, BridgeRejected):
        return {**record, "rejected": shot.code, "reason": shot.reason}
    det = compose_detector(scene)
    at = evaluate_arm(ComposeArm(shot.field, shot.opl_mm), det)
    intensity = at.intensity()
    cu, cv = centroid(intensity, det)
    rays = trace_rays(scene, beam.offset_mm, beam.cosines, arm)
    chief = trace_rays(scene, (0.0, 0.0), arm=arm)
    ru, rv = rays.uv[0]
    m = np.asarray(shot.field.frame.matrix, dtype=np.float64)
    crossing = rays.hit[0] + ((m[:3, 3] - rays.hit[0]) @ m[:3, 2]) / (rays.direction[0] @ m[:3, 2]) * rays.direction[0]
    distance = math.hypot(cu - ru, cv - rv)
    record.update(
        {
            "centroid_mm": [cu, cv],
            "ray_mm": [float(ru), float(rv)],
            "err_um": distance * 1e3,
            "err_px": distance / det.dx,
            "field_err_um": float(np.linalg.norm(field_centroid_in_bench(shot.field) - crossing)) * 1e3,
            "gap_mm": shot.gap_mm,
            "origin_vs_kernel_mm": float(np.linalg.norm(m[:3, 3] - chief.hit[0])),
            "opl_vs_kernel_mm": abs(shot.opl_mm - float(chief.length[0])),
            "axes_vs_rule": float(np.max(np.abs(m[:3, :3] - frame_by_rule(scene, arm)))),
            "axes_vs_mirror_image": float(np.max(np.abs(m[:3, :3] - mirror_image_axes(scene, arm)))),
            "power_at_detector": float(intensity.sum()) * det.dx * det.dy,
            "warnings": list(shot.warnings) + list(at.warnings),
            "representation": shot.field.representation,
            "field_n": shot.field.u.shape[0],
            "field_dx_mm": shot.field.dx,
            "det_pitch_mm": det.dx,
            "zeta_segments": at.n_segments,
        }
    )
    if w0_mm is not None:
        measured = second_moments(intensity, det)
        k0 = shot.field.k0_per_mm
        widths = [w * math.sqrt(1.0 + (float(rays.length[0]) / (k0 * w * w / 2.0)) ** 2) for w in w0_mm]
        jac = ray_map(scene, arm)
        expected = jac @ np.diag([w * w / 4.0 for w in widths]) @ jac.T
        record["moments"] = measured
        record["moments_rays"] = expected
        record["moment_rel"] = float(np.max(np.abs(measured - expected)) / max(w * w / 4.0 for w in widths))
    if slope:
        su, sv = phase_slope(at, det)
        eu, ev, _ = detector_axes(scene.detector)
        k0 = shot.field.k0_per_mm
        record["slope_err_rad"] = max(
            abs(su / k0 + float(rays.direction[0] @ eu)), abs(sv / k0 + float(rays.direction[0] @ ev))
        )
    return record


# ---- the row ------------------------------------------------------------------------------------------------------


def reading_scene(n_mirrors: int, reading: str) -> tuple[Scene, Beam]:
    spec = READINGS[reading]
    scene = e1b_parity(n_mirrors)
    return (on_vertex(scene) if spec["on_vertex"] else scene), Beam(spec["offset"])


def measure_row(grid: GridSpec = GRID, models: Sequence[SurfaceModel] = ALL_MODELS) -> list[dict[str, Any]]:
    rows = []
    for n, reading, model in product(MIRROR_COUNTS, READINGS, models):
        scene, beam = reading_scene(n, reading)
        rows.append({"n": n, "reading": reading, **measure(f"n={n} {reading}", scene, model, beam, grid=grid)})
    return rows


def measure_parity(grid: GridSpec = GRID, models: Sequence[SurfaceModel] = ALL_MODELS) -> list[dict[str, Any]]:
    """The 2 × 2 map from three centroids of the ``offset`` reading, and its determinant, against the rays'."""
    rows = []
    for n, model in product(MIRROR_COUNTS, models):
        scene = on_vertex(e1b_parity(n))
        dx, dy = OFFSET_MM
        points = [measure("", scene, model, Beam(o), grid=grid) for o in ((0.0, 0.0), (dx, 0.0), (0.0, dy))]
        c0, cx, cy = (np.array(p["centroid_mm"]) for p in points)
        measured = np.column_stack([(cx - c0) / dx, (cy - c0) / dy])
        rays = ray_map(scene)
        det_m, det_r = float(np.linalg.det(measured)), float(np.linalg.det(rays))
        rows.append(
            {
                "n": n,
                "model": model,
                "map": measured,
                "map_rays": rays,
                "det": det_m,
                "det_rays": det_r,
                "det_product": det_m * det_r,
                "map_err": float(np.max(np.abs(measured - rays))),
            }
        )
    return rows


def _signed_quarter_turns() -> list[F64]:
    """The eight signed axis permutations: every flip and quarter turn of a square picture."""
    maps = []
    for swap, (a, b) in product(permutations((0, 1)), product((1.0, -1.0), repeat=2)):
        m = np.zeros((2, 2))
        m[0, swap[0]], m[1, swap[1]] = a, b
        maps.append(m)
    return maps


def _name_of_map(m: F64) -> str:
    return f"[[{m[0, 0]:+.0f},{m[0, 1]:+.0f}],[{m[1, 0]:+.0f},{m[1, 1]:+.0f}]]"


def image_scores(intensity: F64, det: Detector, scene: Scene, k0_per_mm: float) -> dict[str, float]:
    """rel L2 of the measured picture against the analytic ``F`` under each flip and quarter turn: picture(uv) =
    F(mapᵀ·uv), about the chief's hit. Absolute: nothing is normalised, so lost power counts."""
    u_axis, v_axis = det.axes_xy()
    chief = trace_rays(scene, (0.0, 0.0))
    du, dv = u_axis[None, :] - chief.uv[0, 0], v_axis[:, None] - chief.uv[0, 1]
    length = float(chief.length[0])
    scores = {}
    for m in _signed_quarter_turns():
        x = m[0, 0] * du + m[1, 0] * dv
        y = m[0, 1] * du + m[1, 1] * dv
        reference = np.abs(lobes_analytic(x, y, length, k0_per_mm)) ** 2
        scores[_name_of_map(m)] = float(np.linalg.norm(intensity - reference) / np.linalg.norm(reference))
    return scores


def measure_image(grid: GridSpec = GRID, models: Sequence[SurfaceModel] = ALL_MODELS) -> list[dict[str, Any]]:
    """The whole picture, not one point: the ``F`` through the mirrors, chief on the vertices."""
    rows = []
    for n, model in product(MIRROR_COUNTS, models):
        rows.append(image_row(n, model, grid))
    return rows


def image_row(n: int, model: SurfaceModel, grid: GridSpec = GRID) -> dict[str, Any]:
    scene = on_vertex(e1b_parity(n))
    shot = shoot(scene, model, lobes_input, grid=grid)
    assert not isinstance(shot, BridgeRejected), shot
    det = compose_detector(scene)
    intensity = evaluate_arm(ComposeArm(shot.field, shot.opl_mm), det).intensity()
    scores = image_scores(intensity, det, scene, shot.field.k0_per_mm)
    ranked = sorted(scores, key=scores.__getitem__)
    return {
        "n": n,
        "model": model,
        "best_map": ranked[0],
        "rays_map": _name_of_map(ray_map(scene)),
        "best_rel_l2": scores[ranked[0]],
        "next_rel_l2": scores[ranked[1]],
        "scores": scores,
    }


# ---- planted defects ----------------------------------------------------------------------------------------------


@contextmanager
def planted_coordinates(change: Callable[[F64, F64], tuple[F64, F64]]) -> Iterator[None]:
    """A defect in the compose frame rule: the detector points' (ξ, η) changed on their way to the field."""
    real = compose_module.frame_coordinates

    def patched(frame: Frame, det: Detector, xs: F64 | None = None, ys: F64 | None = None) -> tuple:
        xi, eta, zeta, cos_theta = real(frame, det, xs, ys)
        return (*change(xi, eta), zeta, cos_theta)

    with mock.patch.object(compose_module, "frame_coordinates", patched):
        yield


def _flip_rows(u: NDArray) -> NDArray:
    """The same flip about the chief's pixel as ``thin.py:106``."""
    n = u.shape[0]
    return u[(2 * (n // 2) - np.arange(n)) % n]


@contextmanager
def planted_array_flip() -> Iterator[None]:
    """A defect in the operators: one more y flip of the array after every surface operator, frame unchanged. On a1 this
    undoes the flip at a mirror, on a2 it adds one. Two mirrors cancel it, so an even count alone would pass."""
    real = pipeline_module._resolve

    def resolve(key: str) -> Callable[..., object]:
        found = real(key)
        if not key.startswith("surface_op."):
            return found

        def factory(*args: Any, **kwargs: Any) -> Callable[..., object]:
            operator = found(*args, **kwargs)

            def call(field: Field, pilot: PilotState) -> Any:
                result = operator(field, pilot)  # type: ignore[operator]
                return replace(result, field=replace(result.field, u=_flip_rows(np.asarray(result.field.u))))

            return call

        return factory

    with mock.patch.object(pipeline_module, "_resolve", resolve):
        yield


def _shifted_frame(field: Field, mm: float) -> Field:
    m = np.asarray(field.frame.matrix, dtype=np.float64).copy()
    m[:3, 3] += mm * m[:3, 0]
    return replace(field, frame=as_frame(m))


def origin_shift_error(px: float, model: SurfaceModel, grid: GridSpec = GRID) -> float:
    """``err_px`` of the row's ``offset`` reading, n = 1, with the field's frame origin moved by ``px`` pixels."""
    scene, beam = reading_scene(1, "offset")

    def make_input(path: PathSystem, plane: InputPlane) -> tuple[Field, PilotState]:
        return beam_input(path, plane, beam)

    shot = shoot(scene, model, make_input, grid=grid)
    assert not isinstance(shot, BridgeRejected), shot
    det = compose_detector(scene)
    moved = _shifted_frame(shot.field, px * det.dx)
    cu, cv = centroid(evaluate_arm(ComposeArm(moved, shot.opl_mm), det).intensity(), det)
    ru, rv = trace_rays(scene, beam.offset_mm).uv[0]
    return math.hypot(cu - ru, cv - rv) / det.dx


def beam_width(field: Field) -> float:
    """D4σ/2 of the larger axis."""
    power = np.abs(field.u.astype(np.complex128)) ** 2
    ny, nx = power.shape
    x = (np.arange(nx) - nx // 2) * field.dx
    y = (np.arange(ny) - ny // 2) * field.dy
    total = float(power.sum())
    cx, cy = float(power.sum(axis=0) @ x) / total, float(power.sum(axis=1) @ y) / total
    sx2 = float(power.sum(axis=0) @ ((x - cx) ** 2)) / total
    sy2 = float(power.sum(axis=1) @ ((y - cy) ** 2)) / total
    return 2.0 * math.sqrt(max(sx2, sy2))


def sign_test(f_mm: float = SIGN_TEST_F_MM) -> dict[str, Any]:
    """Preamble's sign test on this script's ``opl_phase``: the OPL of a converging lens, −r²/(2f), on the waist plane.
    w²(z) is a parabola, so a fit over planes around z = |f| gives the focus. A diverging one has its virtual focus
    behind the lens, and the fit says so."""
    length = 160.0
    scene = chain_scene([], [length], w_mm=1.0)
    path = arm_path(scene, 0)
    assert not isinstance(path, BridgeRejected), path
    plane = pipeline(path, SIGN_TEST_GRID, "ray").input_plane(False)
    mode, pilot = _on_waist(path, plane)
    x, y = plane_axes(plane)
    r2 = x[None, :] ** 2 + y[:, None] ** 2
    lens = opl_phase(-r2 / (2.0 * f_mm), mode.k0_per_mm)
    field_in = replace(mode, u=(np.asarray(mode.u) * lens).astype(np.complex64))
    built = run_arm(path, SIGN_TEST_GRID, "ray", input_field=(field_in, pilot))
    assert not isinstance(built, BridgeRejected), built
    planes = (60.0, 80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0, 140.0)
    widths = [beam_width(built.cache.at(plane.s_mm + z)) for z in planes]
    near = [i for i, z in enumerate(planes) if abs(z - 100.0) <= 40.0]
    a, b, _ = np.polyfit(np.array(planes)[near], np.array(widths)[near] ** 2, 2)
    return {
        "f_mm": f_mm,
        "planes_mm": list(planes),
        "w_mm": widths,
        "focus_mm": float(-b / (2.0 * a)) if a > 0.0 else None,
        "curvature_positive": bool(a > 0.0),
        "w_min_mm": min(widths),
    }


def measure_window_margin(grid: GridSpec = GRID) -> list[dict[str, Any]]:
    """How much room a beam off the chief needs inside the field's ±3 w window: the input is cut at the window's edge,
    which moves its centroid. Along x only, so the margin from the beam's centre to that edge is one number."""
    half = 3.0  # GAUSS_WINDOW_W × w0
    rows = []
    for x, model in product((0.5, 1.0, 1.25, 1.5, 1.75, 2.0), ROW_MODELS):
        record = measure(f"x {x:g}", on_vertex(e1b_parity(1)), model, Beam((x, 0.0)), grid=grid)
        rows.append(
            {
                "offset_x_mm": x,
                "margin_w": half - x,
                "model": model,
                "err_px": record["err_px"],
                "err_um": record["err_um"],
                "warnings": record["warnings"],
            }
        )
    return rows


def negative_controls(grid: GridSpec = GRID) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Each control is a defect planted in the wave side or the reference, or a limit of the estimator shown."""
    out: list[dict[str, Any]] = []
    details: dict[str, Any] = {}

    def control(name: str, expected: str, observed: str, ok: bool) -> None:
        out.append({"name": name, "expected": expected, "observed": observed, "ok": bool(ok)})

    def errors(reading: str, models: Sequence[SurfaceModel] = ROW_MODELS) -> dict[str, float]:
        cells = {}
        for n, model in product(MIRROR_COUNTS, models):
            scene, beam = reading_scene(n, reading)
            cells[f"n={n} {model}"] = measure("", scene, model, beam, grid=grid)["err_px"]
        return cells

    def flip_eta(xi: F64, eta: F64) -> tuple[F64, F64]:
        return xi, -eta

    def swap_axes(xi: F64, eta: F64) -> tuple[F64, F64]:
        return eta, xi

    expected_flip = 2.0 * OFFSET_MM[1] / (8.0 / 256.0)  # 19.2 px
    with planted_coordinates(flip_eta):
        seen = errors("offset")
    details["compose_flip_offset"] = seen
    control(
        "compose 좌표 η 부호 뒤집기: offset 읽기",
        f"모든 경우 {expected_flip:.1f} px 근처, 상한 위",
        f"{min(seen.values()):.2f}~{max(seen.values()):.2f} px",
        all(abs(v - expected_flip) <= 0.5 for v in seen.values()),
    )
    with planted_coordinates(flip_eta):
        seen = errors("scene")
    details["row_scene_is_blind_to_a_flip"] = seen
    control(
        "같은 결함, 장면 그대로의 읽기 (행의 맹점)",
        "상한 아래: 주광선에 중심이 놓인 Gaussian은 뒤집어도 centroid가 같다",
        f"최대 {max(seen.values()):.2e} px",
        all(v < LIMIT_PX for v in seen.values()),
    )
    with planted_coordinates(swap_axes):
        seen = errors("offset")
    details["compose_swap_axes"] = seen
    swap_px = math.sqrt(2.0) * (OFFSET_MM[0] - OFFSET_MM[1]) / (8.0 / 256.0)  # n = 1, 3; other values for n = 2
    control(
        "compose 좌표 ξ, η 맞바꿈: offset 읽기",
        f"상한 위 (n = 1, 3에서 {swap_px:.1f} px)",
        f"최소 {min(seen.values()):.2f} px",
        all(v > LIMIT_PX for v in seen.values()),
    )
    with planted_array_flip():
        seen = errors("offset", ALL_MODELS)
    details["operator_flip_offset"] = seen
    odd = [v for k, v in seen.items() if not k.startswith("n=2")]
    even = [v for k, v in seen.items() if k.startswith("n=2")]
    control(
        "연산자 뒤 y 배열 한 번 더 뒤집기: thin, ray, hybrid",
        f"n = 1, 3은 {expected_flip:.1f} px 근처, n = 2는 두 번 뒤집혀 상한 아래 (짝수만 보면 놓친다)",
        f"n = 1, 3: {min(odd):.2f}~{max(odd):.2f} px, n = 2: 최대 {max(even):.2e} px",
        all(abs(v - expected_flip) <= 0.5 for v in odd) and all(v < LIMIT_PX for v in even),
    )
    with planted_array_flip():
        pictures = [image_row(n, model, grid) for n, model in product((1, 3), ROW_MODELS)]
    details["operator_flip_image"] = pictures
    control(
        "같은 결함, F 그림: 가장 잘 맞는 뒤집기",
        "광선의 지도가 아니라 y를 뒤집은 지도로 고른다",
        "; ".join(f"n={p['n']} {p['model']}: {p['best_map']} (광선 {p['rays_map']})" for p in pictures),
        all(p["best_map"] != p["rays_map"] for p in pictures),
    )
    over, under = origin_shift_error(0.2, "thin", grid), origin_shift_error(0.05, "thin", grid)
    details["origin_shift"] = {"0.2px": over, "0.05px": under}
    control(
        "frame 원점 이동 0.2 px와 0.05 px: 상한 근처의 민감도",
        "0.2 px는 상한 위, 0.05 px는 아래, 둘 다 넣은 값을 읽는다",
        f"{over:.4f} px, {under:.4f} px",
        abs(over - 0.2) <= 0.01 and abs(under - 0.05) <= 0.01,
    )
    no_parity = []
    for n in MIRROR_COUNTS:
        scene, beam = reading_scene(n, "offset")
        record = measure("", scene, "thin", beam, grid=grid)
        c = np.array(record["centroid_mm"])
        no_parity.append(float(np.linalg.norm(c - np.asarray(beam.offset_mm))) / record["det_pitch_mm"])
    details["reference_without_parity"] = no_parity
    control(
        "기준 쪽 결함: 뒤집힘 없는 광선 (u, v) = (x, y)",
        "n = 2에서만 상한 위 (거기서 v = −y)",
        ", ".join(f"n={n}: {v:.2f} px" for n, v in zip(MIRROR_COUNTS, no_parity, strict=True)),
        no_parity[1] > LIMIT_PX and no_parity[0] < LIMIT_PX and no_parity[2] < LIMIT_PX,
    )
    image_axes = []
    for n in MIRROR_COUNTS:
        scene, beam = reading_scene(n, "offset")
        image_axes.append(measure("", scene, "thin", beam, grid=grid)["axes_vs_mirror_image"])
    details["frame_vs_mirror_image"] = image_axes
    control(
        "frame 규칙 쪽 결함: y′ = reflect(y) (왼손 frame)",
        "n = 1, 3에서 y축이 정반대라 2, n = 2는 0: frame 축 기준이 실제로 갈린다",
        ", ".join(f"n={n}: {v:.3f}" for n, v in zip(MIRROR_COUNTS, image_axes, strict=True)),
        abs(image_axes[0] - 2.0) <= 1e-9 and abs(image_axes[2] - 2.0) <= 1e-9 and image_axes[1] <= 1e-9,
    )
    scene_1, _ = reading_scene(1, "offset")
    clipped = measure("", scene_1, "thin", Beam((2.0, 1.2)), grid=grid)
    details["field_window_clips"] = clipped
    control(
        "입력 창 ±3 w가 빔을 자른다: 오프셋 (2.0, 1.2) mm",
        "실제 centroid가 움직여 상한 위 (패리티가 아니라 창의 한계)",
        f"{clipped['err_px']:.2f} px",
        clipped["err_px"] > LIMIT_PX,
    )
    converging, diverging = sign_test(SIGN_TEST_F_MM), sign_test(-SIGN_TEST_F_MM)
    details["sign_test"] = {"f_+100": converging, "f_-100": diverging}
    focus = converging["focus_mm"]
    control(
        "부호 시험: opl_phase로 만든 f = +100 mm 수렴 위상은 +100 mm에 모인다",
        f"초점 100 ± {SIGN_TEST_TOL_MM} mm",
        f"초점 {focus:.2f} mm, 최소 폭 {converging['w_min_mm'] * 1e3:.1f} µm",
        focus is not None and abs(focus - 100.0) <= SIGN_TEST_TOL_MM,
    )
    control(
        "부호 시험의 음성 대조: f = −100 mm는 앞쪽에 모이지 않는다",
        "w²의 초점이 렌즈 뒤 (z < 0)이고 폭이 줄지 않는다",
        f"초점 {diverging['focus_mm']}, 최소 폭 {diverging['w_min_mm']:.3f} mm",
        (diverging["focus_mm"] is None or diverging["focus_mm"] < 0.0) and diverging["w_min_mm"] > 1.0,
    )
    return out, details


# ---- the rule's range ---------------------------------------------------------------------------------------------


def family_offset() -> list[dict[str, Any]]:
    """Small, mid and large offsets in the field. The large ones get twice the window and a detector to match."""
    rows = []
    for offset in ((0.005, 0.003), (0.05, 0.03), (0.5, 0.3), (1.0, -0.6)):
        for n, model in product(MIRROR_COUNTS, ALL_MODELS):
            rows.append(measure(f"n={n} {offset}", on_vertex(e1b_parity(n)), model, Beam(offset)))
    for offset in ((1.5, 0.9), (2.4, -1.4)):
        for n, model in product(MIRROR_COUNTS, ROW_MODELS):
            wide = on_vertex(staircase(n, half_width_mm=8.0, n_px=512))
            rows.append(measure(f"n={n} {offset} wide", wide, model, Beam(offset), grid=WIDE_GRID))
    return rows


def family_tilt() -> list[dict[str, Any]]:
    """The beam's direction off the chief, with and without an offset. Mean phase slope against the ray's direction."""
    rows = []
    for cosines in ((1e-4, 6e-5), (1e-3, 6e-4), (3e-3, -2e-3), (5e-3, 3e-3)):
        for offset, n, model in product(((0.0, 0.0), OFFSET_MM), MIRROR_COUNTS, ROW_MODELS):
            scene = on_vertex(e1b_parity(n))
            rows.append(measure(f"n={n} {offset} {cosines}", scene, model, Beam(offset, cosines), slope=True))
    return rows


def family_replay() -> list[dict[str, Any]]:
    """The route a job uses: a frozen build of the centred beam, another input replayed through it."""
    rows = []
    for beam, n, model in product(
        (Beam(OFFSET_MM), Beam(OFFSET_ORTH_MM), Beam(OFFSET_MM, (1e-3, 6e-4))), MIRROR_COUNTS, ALL_MODELS
    ):
        rows.append(
            measure(f"n={n} {beam.offset_mm} {beam.cosines}", on_vertex(e1b_parity(n)), model, beam, route="replay")
        )
    return rows


def family_count() -> list[dict[str, Any]]:
    """No mirror (the baseline parity) and longer staircases."""
    return [measure(f"n={n}", staircase(n), model, Beam(OFFSET_MM)) for n, model in product((0, 4, 5, 8), ROW_MODELS)]


def family_gap() -> list[dict[str, Any]]:
    rows = []
    for gap, model, chief_off in product((1.0, 10.0, 500.0, 2000.0), ROW_MODELS, (False, True)):
        scene = staircase(3, gap)
        if chief_off:
            scene = replace(scene, source=replace(scene.source, position=(0.5, 0.3, -50.0)))
        rows.append(measure(f"n=3 gap {gap:g} chief_off={chief_off}", scene, model, Beam(OFFSET_MM)))
    return rows


def family_incidence() -> list[dict[str, Any]]:
    rows = []
    for incidence, count, model in product((5.0, 22.5, 60.0, 80.0), (1, 3), ROW_MODELS):
        normals = turning_normals(count, (1.0, 0.0, 0.0), incidence)
        scene = chain_scene(normals, [50.0] * (count + 1))
        rows.append(measure(f"incidence {incidence:g}° n={count}", scene, model, Beam(OFFSET_MM)))
    return rows


def family_michelson() -> list[dict[str, Any]]:
    """Normal incidence and a splitter, both arms. Equal parity on the two arms is what makes fringes straight."""
    scene = michelson_scene()
    return [measure(f"arm {arm}", scene, model, Beam(OFFSET_MM), arm=arm) for arm, model in product((0, 1), ROW_MODELS)]


TWIST_NORMALS = ((0.0, 1.0, 1.0), (1.0, 1.0, 0.0), (1.0, 0.0, 1.0))


def family_axis() -> list[dict[str, Any]]:
    """A mirror tilted about y (x flips, not y's axis), about axes in between, and a chain out of one plane."""
    rows = []
    for axis_deg, model in product((30.0, 60.0, 90.0), ROW_MODELS):
        a = math.radians(axis_deg)
        axis = (math.cos(a), math.sin(a), 0.0)
        for count in (1, 3):
            scene = chain_scene(turning_normals(count, axis, 45.0), [50.0] * (count + 1))
            rows.append(measure(f"axis {axis_deg:g}° n={count}", scene, model, Beam(OFFSET_MM)))
    for model in ROW_MODELS:
        scene = chain_scene(TWIST_NORMALS, [50.0] * 4)
        rows.append(measure("twist n=3", scene, model, Beam(OFFSET_MM)))
        scene = chain_scene([-_unit(n) for n in TWIST_NORMALS], [50.0] * 4)
        rows.append(measure("twist n=3, normals reversed", scene, model, Beam(OFFSET_MM)))
    return rows


def family_frame() -> list[dict[str, Any]]:
    """The source's x axis turned, and the whole bench in a general pose. Detector coordinates ignore a pose."""
    rows = []
    for x_deg, model in product((30.0, 90.0), ROW_MODELS):
        a = math.radians(x_deg)
        scene = staircase(3, x_axis=(math.cos(a), math.sin(a), 0.0))
        rows.append(measure(f"source x {x_deg:g}°", scene, model, Beam(OFFSET_MM)))
    for n, model in product(MIRROR_COUNTS, ROW_MODELS):
        scene = posed(e1b_parity(n), GENERAL_POSE)
        record = measure(f"pose n={n}", scene, model, Beam(OFFSET_MM))
        record["ray_vs_unposed_mm"] = float(
            np.max(np.abs(trace_rays(scene, OFFSET_MM).uv - trace_rays(e1b_parity(n), OFFSET_MM).uv))
        )
        rows.append(record)
    return rows


def family_detector() -> list[dict[str, Any]]:
    """The compose frame rule proper: a detector plane that is not the field's. ``ζ ≠ 0`` from here on."""
    rows = []
    for (tilt, about_v), n, model in product(
        ((math.degrees(2e-3), False), (1.0, False), (10.0, True), (30.0, False), (30.0, True), (60.0, True)),
        (1, 2, 3),
        ROW_MODELS,
    ):
        scene = on_vertex(staircase(n, half_width_mm=8.0, n_px=512))
        scene = with_detector(scene, tilt_deg=tilt, tilt_about_v=about_v)
        rows.append(measure(f"n={n} tilt {tilt:g}° about {'v' if about_v else 'u'}", scene, model, Beam(OFFSET_MM)))
    for (turn, flip), n, model in product(((30.0, False), (90.0, False), (0.0, True)), (1, 2), ROW_MODELS):
        scene = with_detector(on_vertex(e1b_parity(n)), turn_deg=turn, flip_normal=flip)
        rows.append(measure(f"n={n} turn {turn:g}° back side {flip}", scene, model, Beam(OFFSET_MM)))
    for tilt, n, model in product((10.0, 30.0), (1, 2, 3), ROW_MODELS):  # the frame's origin off the detector's centre
        scene = with_detector(e1b_parity(n), tilt_deg=tilt, tilt_about_v=True, turn_deg=20.0)
        rows.append(measure(f"n={n} tilt {tilt:g}° chief off centre", scene, model, Beam(OFFSET_MM)))
    return rows


def family_waist() -> list[dict[str, Any]]:
    """A divergent small waist (``sphere_exact``, ``sphere_quad`` at the detector, also on a tilted one), a large one,
    and a tilted detector inside the Rayleigh range of a small one: a ``plane`` field with a wide spectrum and a large
    ζ, the case where ``evaluate_arm`` takes its ASM route over ζ."""
    rows = []
    for w, half, n_px in ((0.05, 4.0, 256), (0.2, 4.0, 256), (3.0, 12.0, 768)):
        for n, model in product(MIRROR_COUNTS, ROW_MODELS):
            scene = staircase(n, w_mm=w, half_width_mm=half, n_px=n_px)
            rows.append(measure(f"w0 {w:g} n={n}", scene, model, Beam((w, 0.6 * w))))
    for tilt, n, model in product((10.0, 30.0), (1, 2), ROW_MODELS):
        scene = with_detector(staircase(n, w_mm=0.05), tilt_deg=tilt, tilt_about_v=True)
        rows.append(measure(f"w0 0.05 n={n} tilt {tilt:g}°", scene, model, Beam((0.05, 0.03))))
    for tilt, n, model in product((10.0, 30.0, 60.0), (1, 2), ROW_MODELS):
        scene = with_detector(near_waist_scene(n), tilt_deg=tilt, tilt_about_v=True)
        rows.append(measure(f"w0 0.1 n={n} tilt {tilt:g}° inside zR", scene, model, Beam((0.1, 0.06))))
    return rows


def near_waist_scene(n_mirrors: int) -> Scene:
    """w0 = 0.1 mm (zR = 49.6 mm), waist 15 mm before M1, mirrors and detector 1 mm apart: at most 17 mm of path. The
    detector keeps ±4 mm, so its ζ is large, on a 7.8 µm pixel, so 0.1 px is 0.78 µm."""
    normals = [(0.0, 1.0, -1.0), (0.0, -1.0, 1.0)][:n_mirrors]
    legs = [15.0, *([1.0] * n_mirrors)]
    return chain_scene(normals, legs, start=(0.0, 0.0, -15.0), w_mm=0.1, half_width_mm=4.0, n_px=1024)


def family_ellipse() -> list[dict[str, Any]]:
    """An elliptical beam's second moments against the rays' map applied to the source's: the axes, not only a point."""
    w0, beam = (1.0, 0.5), Beam((0.2, 0.1))
    rows = []
    for n, model in product(MIRROR_COUNTS, ROW_MODELS):
        rows.append(measure(f"n={n}", on_vertex(e1b_parity(n)), model, beam, w0_mm=w0))
    for model in ROW_MODELS:
        rows.append(measure("twist n=3", chain_scene(TWIST_NORMALS, [50.0] * 4), model, beam, w0_mm=w0))
    return rows


def clip_reference(scene: Scene, beam: Beam, w_mm: float = 1.0, half_w: float = 4.0, n: int = 801) -> dict[str, Any]:
    """Dense Gaussian-weighted rays through the mirrors' rims: the clipped centroid the wave result should land on. Hard
    edges diffract, but free space keeps a real field's centroid on a straight line (``test_e1b`` for the unclipped)."""
    axis = np.linspace(-half_w * w_mm, half_w * w_mm, n)
    gx, gy = np.meshgrid(axis, axis)
    offsets = np.column_stack([gx.ravel() + beam.offset_mm[0], gy.ravel() + beam.offset_mm[1]])
    weight = np.exp(-2.0 * (gx.ravel() ** 2 + gy.ravel() ** 2) / (w_mm * w_mm))
    rays = trace_rays(scene, offsets, clip=True)
    kept = weight * rays.alive
    total = float(kept.sum())
    return {
        "uv": (kept @ rays.uv) / total,
        "kept": total / float(weight.sum()),
    }


def family_clip() -> list[dict[str, Any]]:
    """A real rim on one mirror (rule 6's aperture, decentred on the beam): after a flip it must clip the right side."""
    rows = []
    base = e1b_parity(3)
    for radius, which, chief_off, model in product((1.5, 2.0), (0, 1, 2), (False, True), ROW_MODELS):
        parts = tuple(replace(p, radius_mm=radius) if i == which else p for i, p in enumerate(base.parts))
        scene = replace(base, parts=parts)
        if not chief_off:
            scene = on_vertex(scene)
        beam = Beam((0.0, 0.0) if chief_off else OFFSET_MM)
        reference = clip_reference(scene, beam)
        record = measure(f"R {radius:g} on M{which + 1} chief_off={chief_off}", scene, model, beam)
        if "rejected" in record:
            rows.append(record)
            continue
        unclipped = np.array(record["ray_mm"])
        pitch = record["det_pitch_mm"]
        c = np.array(record["centroid_mm"])
        record["err_vs_clipped_px"] = float(np.linalg.norm(c - reference["uv"])) / pitch
        record["clip_shift_px"] = float(np.linalg.norm(reference["uv"] - unclipped)) / pitch
        record["kept_rays"] = reference["kept"]
        record["field_err_um"] = None  # it is against the unclipped ray: only clip_shift_px would show there
        rows.append(record)
    return rows


def family_grid() -> list[dict[str, Any]]:
    """Field and detector samples around the row's 256²; the limit stays 0.1 of that detector's pixel."""
    rows = []
    for field_n, n_px, n, model in product((64, 128, 512), (64, 256, 1024), (1, 2, 3), ROW_MODELS):
        grid = GridSpec(n=field_n, preview_n=min(field_n, 256), n_max=max(field_n, 512))
        scene = on_vertex(staircase(n, n_px=n_px))
        rows.append(measure(f"field {field_n} detector {n_px} n={n}", scene, model, Beam(OFFSET_MM), grid=grid))
    return rows


def led_scene(n_mirrors: int) -> Scene:
    """The row's fold with an LED's axis point at the waist's place, θ = 10 mrad: w ≈ 2 mm at the far detector."""
    base = staircase(n_mirrors, half_width_mm=8.0, n_px=512)
    source = Source("led", ON_VERTEX_WAIST, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), HENE_UM, 0.0, 0.01, 1.0, (0.2, 0.2), 0.01)
    return replace(base, source=source)


def family_led() -> list[dict[str, Any]]:
    """An off-axis emitter point replayed through a build of the axis point (``sphere_exact``), as E2's jobs do. Its
    light keeps the axis-parallel mean ray from the emitter (``led_section.paraxial_j``), the ray compared here."""
    rows = []
    for n, model in product(MIRROR_COUNTS, ROW_MODELS):
        scene = led_scene(n)
        path = arm_path(scene, 0)
        record: dict[str, Any] = {"case": f"n={n}", "model": model, "route": "replay"}
        if isinstance(path, BridgeRejected):
            rows.append({**record, "rejected": path.code, "reason": path.reason})
            continue
        led = scene_led(scene, path)
        wl = HENE_UM
        plane = pipeline(path, GRID, model).input_plane(False)
        built = run_arm(path, GRID, model, input_field=emitter_input(path, plane, led, wl, (0.0, 0.0), path.source.na))
        if isinstance(built, BridgeRejected):
            rows.append({**record, "rejected": built.code, "reason": built.reason})
            continue
        moved = emitter_input(path, built.cache.plane, led, wl, OFFSET_MM, path.source.na)[0]
        field = built.replay(moved)
        det = compose_detector(scene)
        at = evaluate_arm(ComposeArm(field, built.opl_mm), det)
        cu, cv = centroid(at.intensity(), det)
        ru, rv = trace_rays(scene, OFFSET_MM).uv[0]
        distance = math.hypot(cu - ru, cv - rv)
        record.update(
            {
                "centroid_mm": [cu, cv],
                "ray_mm": [float(ru), float(rv)],
                "err_um": distance * 1e3,
                "err_px": distance / det.dx,
                "gap_mm": built.chief_gap_mm,
                "representation": field.representation,
                "warnings": [w[0] for w in built.cache.replay_warnings()] + list(at.warnings),
                "det_pitch_mm": det.dx,
            }
        )
        rows.append(record)
    return rows


def random_scene(rng: np.random.Generator) -> tuple[Scene, Beam, int]:
    """Numbers nobody chose: 1 to 5 mirrors at 10° to 75°, any turning axis, any source pose, a chief off the mirrors'
    vertices and the detector's centre, a tilted, turned detector. The first leg stays over 10 mm: a nearer waist is
    behind the pipeline's input plane (``beam_input`` writes a waist)."""
    count = int(rng.integers(1, 6))
    direction = _unit(rng.normal(size=3))
    d = direction
    normals = []
    for _ in range(count):
        axis = rng.normal(size=3)
        axis = _unit(axis - (axis @ d) * d)
        out = _rotated(d, axis, 180.0 - 2.0 * float(rng.uniform(10.0, 75.0)))
        normals.append(_unit(d - out))
        d = out
    legs = [float(rng.uniform(15.0, 150.0)), *(float(v) for v in rng.uniform(5.0, 150.0, count))]
    start = rng.uniform(-100.0, 100.0, 3)
    x_axis = rng.normal(size=3)
    scene = chain_scene(
        normals, legs, start=start, direction=direction, x_axis=tuple(x_axis.tolist()), half_width_mm=6.0, n_px=384
    )
    scene = with_detector(
        scene,
        tilt_deg=float(rng.uniform(-30.0, 30.0)),
        tilt_about_v=bool(rng.integers(2)),
        turn_deg=float(rng.uniform(0.0, 360.0)),
    )
    moved = start + rng.uniform(-0.5, 0.5, 3)  # the source's axis off the mirrors' vertices
    scene = replace(scene, source=replace(scene.source, position=tuple(moved.tolist())))
    beam = Beam(
        (float(rng.uniform(-0.7, 0.7)), float(rng.uniform(-0.7, 0.7))),
        (float(rng.uniform(-3e-4, 3e-4)), float(rng.uniform(-3e-4, 3e-4))),
    )
    return scene, beam, count


def family_random(draws: int = RANDOM_DRAWS) -> list[dict[str, Any]]:
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for i in range(draws):
        scene, beam, count = random_scene(rng)
        for model in ROW_MODELS:
            rows.append(measure(f"draw {i} n={count}", scene, model, beam))
    return rows


FAMILIES: dict[str, Callable[[], list[dict[str, Any]]]] = {
    "offset": family_offset,
    "tilt": family_tilt,
    "replay": family_replay,
    "count": family_count,
    "gap": family_gap,
    "incidence": family_incidence,
    "michelson": family_michelson,
    "axis": family_axis,
    "frame": family_frame,
    "detector": family_detector,
    "waist": family_waist,
    "ellipse": family_ellipse,
    "clip": family_clip,
    "grid": family_grid,
    "led": family_led,
    "random": family_random,
}


def _worst(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    values = [float(r[key]) for r in rows if r.get(key) is not None]
    return max(values) if values else None


def family_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The worst of each number. A clipped row counts against the clipped reference, not the unclipped ray."""
    scored = [r["err_vs_clipped_px"] if "err_vs_clipped_px" in r else r.get("err_px") for r in rows]
    values = [float(v) for v in scored if v is not None]
    worst_at = max((r for r in rows if "rejected" not in r), key=lambda r: r.get("err_vs_clipped_px", r["err_px"]))
    return {
        "cases": len(rows),
        "rejected": [f"{r['case']} {r['model']}: {r['rejected']}" for r in rows if "rejected" in r],
        "worst_err_px": max(values),
        "worst_case": f"{worst_at['case']} {worst_at['model']}",
        "over_limit": [
            f"{r['case']} {r['model']}" for r in rows if r.get("err_vs_clipped_px", r.get("err_px", 0.0)) > LIMIT_PX
        ],
        "worst_gap_mm": _worst(rows, "gap_mm"),
        "worst_origin_mm": _worst(rows, "origin_vs_kernel_mm"),
        "worst_opl_mm": _worst(rows, "opl_vs_kernel_mm"),
        "worst_axes": _worst(rows, "axes_vs_rule"),
        "worst_field_err_um": _worst(rows, "field_err_um"),
        "worst_slope_rad": _worst(rows, "slope_err_rad"),
        "worst_moment_rel": _worst(rows, "moment_rel"),
        "max_zeta_segments": _worst(rows, "zeta_segments"),
        "smallest_clip_shift_px": min((r["clip_shift_px"] for r in rows if "clip_shift_px" in r), default=None),
        "warnings": sorted({w for r in rows for w in r.get("warnings", [])}),
        "representations": sorted({r["representation"] for r in rows if "representation" in r}),
    }


# ---- the result ---------------------------------------------------------------------------------------------------


def row_criteria(
    row: Sequence[dict[str, Any]], parity: Sequence[dict[str, Any]], image: Sequence[dict[str, Any]]
) -> list[common.Criterion]:
    criteria = []
    gating = [r for r in row if r["model"] in ROW_MODELS]
    for r in gating:
        label = {"thin": "a1", "ray": "a2"}[r["model"]]
        if "rejected" in r:
            criteria.append(common.Criterion("centroid vs 광선", r["rejected"], LIMIT_PX, "<=", f"{r['case']} {label}"))
            continue
        criteria.append(
            common.Criterion(
                "centroid vs 광선",
                r["err_px"],
                LIMIT_PX,
                "<=",
                f"{r['case']} {label}",
                "px",
                f"{r['err_um']:.3e} µm; 파이프라인 몫 {r['field_err_um']:.3e} µm",
            )
        )
    done = [r for r in gating if "rejected" not in r]
    criteria.append(
        common.Criterion("frame 원점 vs 주광선", _worst(done, "gap_mm"), LIMIT_GAP_MM, "<=", "행 최악", "mm")
    )
    criteria.append(
        common.Criterion(
            "frame 축 vs 규칙 x′ = reflect(x), y′ = z′ × x′",
            _worst(done, "axes_vs_rule"),
            LIMIT_AXES,
            "<=",
            "행 최악",
            note="계획에 없는 추가 기준. 상한은 E1a의 frame 1e-11",
        )
    )
    criteria.append(
        common.Criterion(
            "주광선 OPL vs 독립 광선",
            _worst(done, "opl_vs_kernel_mm"),
            LIMIT_GAP_MM,
            "<=",
            "행 최악",
            "mm",
            "계획에 없는 추가 기준. 상한은 E1a의 주광선 OPL 1e-9",
        )
    )
    for r in parity:
        if r["model"] in ROW_MODELS:
            criteria.append(
                common.Criterion(
                    "패리티: det(측정)·det(광선)",
                    r["det_product"],
                    LIMIT_DET_PRODUCT,
                    ">=",
                    f"n={r['n']} {r['model']}",
                    note=f"det 측정 {r['det']:+.6f}, 광선 {r['det_rays']:+.0f}. 하한은 행의 0.1 px에서 유도",
                )
            )
    for r in image:
        if r["model"] in ROW_MODELS:
            criteria.append(
                common.Criterion(
                    "F 그림: 가장 잘 맞는 뒤집기 = 광선의 지도",
                    r["best_map"],
                    r["rays_map"],
                    "==",
                    f"n={r['n']} {r['model']}",
                    note=f"rel L2 {r['best_rel_l2']:.2e}, 다음 후보 {r['next_rel_l2']:.2f}. 계획에 없는 추가 기준",
                )
            )
            criteria.append(
                common.Criterion(
                    "F 그림 rel L2",
                    r["best_rel_l2"],
                    LIMIT_IMAGE_REL_L2,
                    "<=",
                    f"n={r['n']} {r['model']}",
                    note="계획에 없는 추가 기준. 다음 후보와의 분리를 본다",
                )
            )
    return criteria


def _range_lines(summaries: dict[str, dict[str, Any]]) -> list[str]:
    lines = []
    for name, s in summaries.items():
        extra = "" if not s["over_limit"] else f", 상한 초과 {len(s['over_limit'])}건"
        rejected = "" if not s["rejected"] else f", 거부 {len(s['rejected'])}건"
        lines.append(f"{name}: {s['cases']}건, 최악 {s['worst_err_px']:.2e} px ({s['worst_case']}){extra}{rejected}")
    return lines


def main() -> None:
    quick = common.quick()
    grid = QUICK_GRID if quick else GRID
    summaries: dict[str, dict[str, Any]] = {}
    families: dict[str, list[dict[str, Any]]] = {}
    with common.cpu_slots(1):
        row = measure_row(grid)
        parity = measure_parity(grid)
        image = measure_image(grid)
        controls, control_details = negative_controls(grid)
        margin = measure_window_margin(grid)
        if not quick:
            ckpt = common.checkpoint("E1b")
            for name, family in FAMILIES.items():
                print(f"family {name} ...", flush=True)
                key = {"family": name, "rev": FAMILY_REV}
                rows = ckpt.get(key)
                families[name] = ckpt.put(key, family()) if rows is None else rows
                summaries[name] = family_summary(families[name])
    criteria = row_criteria(row, parity, image)
    passed = all(c.passed for c in criteria) and all(c["ok"] for c in controls)
    worst = _worst([r for r in row if r["model"] in ROW_MODELS], "err_px")
    hybrid = _worst([r for r in row if r["model"] == "hybrid"], "err_px")
    verdict = "합격" if passed else "사용자 보고"
    dets = {r["n"]: r["det"] for r in parity if r["model"] == "thin"}
    summary = (
        f"거울 1, 2, 3장 a1·a2: centroid vs 광선 최악 {worst:.2e} px (상한 {LIMIT_PX:g}), 패리티 det "
        f"{dets[1]:+.3f}, {dets[2]:+.3f}, {dets[3]:+.3f}가 광선과 일치. "
        "행의 장면은 뒤집힘을 못 보므로 필드 안 오프셋 읽기를 함께 판정했다."
    )
    range_lines = _range_lines(summaries)
    over = {name: s["over_limit"] for name, s in summaries.items() if s["over_limit"] or s["rejected"]}
    roomy = [r["margin_w"] for r in margin if r["err_px"] <= LIMIT_PX]
    tight = [r["margin_w"] for r in margin if r["err_px"] > LIMIT_PX]
    notes = [
        "행의 장면(bench_scenes.e1b_parity)은 광원 축 자체가 (0.5, 0.3)에 있어 Gaussian 중심이 주광선과 같다. "
        "그래서 compose의 η 부호를 뒤집어도 centroid가 그대로이고 (대조 '행의 맹점'), 그 읽기만으로는 "
        "패리티를 말할 수 없다. 필드 안에서 빔을 옮긴 offset, offset_orth, both 읽기도 판정에 넣었다. "
        "계획 상한은 그대로다.",
        "a1·a2는 면 모델 thin, ray로 읽었다 (wave_types.py:78-79). 계획 §2.3의 구조 선택지 a1, a2와 이름만 "
        f"같다. hybrid(a3)도 재서 행 최악 {hybrid:.2e} px이고 판정에는 넣지 않았다.",
        "G17에 따라 파장 0.6328 µm, 허리 M1 앞 50 mm, 필드와 검출면 256²이다. 1 px = 31.25 µm, 상한 3.125 µm다.",
        "패리티가 아닌 한계 하나: 주광선에서 벗어난 빔은 필드 창 안에 여유가 있어야 한다. ±3 w 창에서 빔 중심과 "
        f"창 끝 사이가 {min(roomy):g} w 이상이면 상한 안이고, {max(tight, default=0.0):g} w 이하면 넘는다 "
        "(params.window_margin). 입력이 창 끝에서 잘려 centroid가 실제로 움직인 값이다. "
        "bench_scenes의 FIELD_WINDOW_W = 2.5는 이 여유 안에 있다.",
        "범위 군의 nyquist, grid_promoted, fresnel_invalid 경고는 군별로 params.families에 있다. 이런 경고가 "
        "나온 경우에도 centroid는 상한 안이었다. 경고 자체의 타당성은 이 실험이 보지 않는다.",
        *range_lines,
    ]
    if over:
        notes.append(f"범위 군의 상한 초과·거부 (행 밖, 판정 밖): {over}")
    common.write_result(
        "E1b",
        verdict,
        summary,
        criteria,
        negative_controls=controls,
        checked_range={
            "n_mirrors": {"row": list(MIRROR_COUNTS), "beyond": [0, 4, 5, 8]},
            "readings": list(READINGS),
            "models": {"row": list(ROW_MODELS), "beyond": ["hybrid"]},
            "field_offset_mm": {
                "small": [[0.005, 0.003], [0.05, 0.03]],
                "mid": [list(OFFSET_MM), list(OFFSET_ORTH_MM)],
                "large": [[1.0, -0.6], [1.5, 0.9], [2.4, -1.4]],
            },
            "beam_cosines": {"small": [1e-4, 6e-5], "mid": [1e-3, 6e-4], "large": [[3e-3, -2e-3], [5e-3, 3e-3]]},
            "gap_mm": [1.0, 10.0, 50.0, 500.0, 2000.0],
            "incidence_deg": [0.0, 5.0, 22.5, 45.0, 60.0, 80.0],
            "mirror_tilt_axis_deg_from_x": [0.0, 30.0, 60.0, 90.0],
            "detector_tilt_deg": [math.degrees(2e-3), 1.0, 10.0, 30.0, 60.0],
            "detector_turn_deg": [30.0, 90.0],
            "w0_mm": [0.05, 0.1, 0.2, 1.0, 3.0],
            "field_n": [64, 128, 256, 512],
            "detector_n": [64, 256, 384, 512, 768, 1024],
            "routes": ["build", "replay"],
            "representations": sorted({v for s in summaries.values() for v in s["representations"]}),
            "zeta_asm_segments_max": max((s["max_zeta_segments"] or 0.0 for s in summaries.values()), default=0.0),
            "clip_shift_px_smallest": min(
                (s["smallest_clip_shift_px"] for s in summaries.values() if s["smallest_clip_shift_px"] is not None),
                default=None,
            ),
            "not_checked": [
                "경로 위 렌즈·판 (E1a, E1e, E1f)",
                "비축 이상 렌즈 (E1g)",
                "두 팔 간섭 무늬 (E1d)",
                "초점 너머 검출면 (compose near_caustic)",
                "compose ζ ASM 경로의 필드 자체 (여기서는 centroid만, 필드는 test_compose)",
                "허리가 입력면이 아닌 경우 (광원이 첫 부품 앞 10 mm 안)",
                "무작위 사슬의 hybrid",
            ],
        },
        params={
            "limit_px": LIMIT_PX,
            "det_pitch_mm": 8.0 / 256.0,
            "field_grid": {"n": grid.n, "n_max": grid.n_max},
            "row": row,
            "parity": parity,
            "image": [{k: v for k, v in r.items() if k != "scores"} for r in image],
            "window_margin": margin,
            "families": summaries,
        },
        notes_ko=notes,
    )
    common.write_detail(
        "E1b",
        {"row": row, "parity": parity, "image": image, "controls": control_details, "families": families},
    )
    for c in criteria:
        if not c.passed or c.name != "centroid vs 광선":
            print(f"{'ok  ' if c.passed else 'FAIL'} {c.name} [{c.case}]: {c.value} (limit {c.limit})")
    print(f"worst centroid {worst:.3e} px")
    for r in margin:
        print(f"window margin {r['margin_w']:g} w {r['model']}: {r['err_px']:.3e} px")
    for c in controls:
        print(f"{'ok  ' if c['ok'] else 'FAIL'} control {c['name']}: {c['observed']}")
    for line in range_lines:
        print(line)
    print(f"verdict {verdict}; {common.result_path('E1b')}")


if __name__ == "__main__":
    main()
