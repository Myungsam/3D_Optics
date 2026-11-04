"""E1h: the bridge keeps a ZMX stop, and ``landscape.zmx`` gives the chief ray of a direct ``Session`` (plan row at line
404, rule §3.2-7 at lines 186-190; lane sheet row p0-e1h).

Re-run from a clean checkout, no other input: ``uv run python scripts/bench_p0/e1_h_stop.py``. ``OPTRAY_BENCH_QUICK=1``
is a smoke test: the row, the controls and the findings, no scans.

The row: ``landscape.zmx``, point source at (0, 10) mm, ``[ac16].lambda_um``, object 100 mm before V1. ``[ac16]``'s V1
is the lens vertex, SURF 2; ``PointSource.distance_mm`` counts from SURF 1, the stop, so it is 80 mm. The bridge's chief
against a real ``Session`` opened on the file, at every surface, in the bench: ≤ ``[ac16].tol_chief_vs_oracle_mm``. The
Session is read twice, the centre ray of ``side_view(1)`` and the ``section_at`` frames at each surface's s. Both share
``aim_chief_ray`` and ``trace`` with the bridge, so an independent 2-D Snell oracle (its numbers come from the file's
text and the glass fixture, as in AC-16) checks them all.

Why more than the row: the row alone cannot tell a kept stop from the anchor. Its stop is SURF 1 and its source axis the
lens axis, so rule 7's dummy lands on the same point (``finding_blind_spot``). ``measure_families`` can tell, under the
same limit: the source axis through the emitter or tilted to the stop, a general pose, a mirror and a ``Pass`` before
the stop, the stop on a lens face, a decentred stop aperture, two stops, a reverse span, laser and plane wave, and every
loadable copy in ``tests/data/zmx`` (names from ``MANIFEST.csv``).

Findings are measured on every run and go in ``params.findings``. They lie outside ``landscape.zmx`` and are not this
row's verdict. ``measure_aim_scan`` is the main one: rule 7 sends a point source through ``aim_chief_ray``, whose seed
is the straight line from the emitter to the stop, so with mirrors before the stop it can fail where a chief exists. The
bridge's own addition to rule 7 takes an on-axis emitter out of that when its axis ray passes through the stop's centre;
an off-axis emitter stays in it. ``aim_seeded_on_axis`` is the recovery candidate, a monkeypatch of this script only
(``src/`` does not change in P0).

Three bridge defects this experiment found are fixed (1a2559f) and stay here as passing checks, in
``params.fixed_bridge_defects``: ``measure_fixed`` holds each against a reference that does not use the fix, and
``fixed_controls`` plants each defect back, so the numbers the fixes replaced are measured again on every run.

Not checked: LED sources as such (the bridge takes none, ``emitter_input`` is E2's), a stop on a ``PARAXIAL`` surface,
a reverse span with a COORDBRK in it, ``paraxial_patch`` of p0-e1g.
"""

from __future__ import annotations

import csv
import json
import math
import re
import tomllib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import product
from typing import Any
from unittest import mock

import common
import numpy as np
from numpy.typing import ArrayLike, NDArray
from proto import bridge
from proto.bridge import (
    BenchOptions,
    BenchSource,
    BridgeRejected,
    Detector,
    Mirror,
    Pass,
    PathElement,
    PathSystem,
    ZmxSpan,
    build_path_system,
    chief_opl_mm,
    chief_ray,
    default_glass,
    frame_at,
    rigid,
    run_arm,
    whole_file,
)
from proto.scene_path import arm_path, resolved

import optray.wave.pipeline as pipeline_module
from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import RayBundle, TraceResult
from optray.contracts.source_imaging_types import LaserSource, LedSource, PlaneWaveSource, PointSource, Spectrum
from optray.contracts.wave_types import GridSpec
from optray.contracts.zmx_types import Aperture, LensSystem, build_system, make_surface
from optray.engine.session import Session
from optray.geometry.frames import surface_frames, vertex_s_mm
from optray.gui.adapters.side_view_real import FAN_FILL, build_side_view
from optray.sources.led_section import paraxial_j
from optray.trace.aiming import AIM_MAX_ITER, AIM_TOL_MM, BACKTRACK_HALVINGS, aim_chief_ray
from optray.trace.tracer import trace
from optray.zmx.load import load_zmx
from tests.data.bench_scenes import s_l_b

F64 = NDArray[np.float64]
DirectSource = PointSource | LaserSource | PlaneWaveSource

_DATA = common.REPO / "tests" / "data"
AC16: dict[str, Any] = tomllib.loads((_DATA / "ac_constants.toml").read_text(encoding="utf-8"))["ac16"]
LIMIT_MM = float(AC16["tol_chief_vs_oracle_mm"])  # plan line 404
LIMIT_GAP_MM = 1e-9  # plan §3.2-7, compose's check of a field's frame origin against the chief
LIMIT_U = 1e-6  # plan line 397, E1a's limit for two complex fields that should be the same
WL = float(AC16["lambda_um"])
ZMX_WL = 0.5876  # the file's WAVM: 3.8e-5 µm from [ac16].lambda_um, and the chief can tell
OBJECT_TO_STOP_MM = float(AC16["object_before_v1_mm"] - AC16["stop_before_v1_mm"])
ROW = (0.0, 10.0)  # plan line 404

SCAN = GridSpec(n=64, preview_n=64, n_max=64, auto_promote=False)  # frames do not depend on the grid: see measure_row
FINE = GridSpec(n=256, preview_n=256, n_max=512)
OFF = BenchOptions(extent_apertures=False)
ON = BenchOptions()
GENERAL = rigid(33.0, 47.0, -112.0, (500.0, -400.0, 300.0))
FAN_RAYS = 11
DECENTRE = (0.5, -0.3)  # mm, of the stop aperture in the variant file
GRID_POINTS = tuple((hx, hy) for hx in AC16["object_heights_mm"] for hy in AC16["object_heights_mm"])
SMALL_AND_LARGE = (
    (0.0, 1e-3),
    (1e-3, 0.0),
    (0.0, 1.0),
    (0.0, 20.0),
    (20.0, 0.0),
    (25.0, -25.0),
    (0.0, 30.0),
    (0.0, 40.0),
)
RULE6_MAX_H_MM = 40.0  # beyond it the chief misses the lens's extent under rule 6: see range_limits
BEYOND = (45.0, 50.0, 55.0, 80.0)
FOLD_LEG_MM = 40.0  # stop to mirror and mirror to emitter in the fold family, 80 mm in all like the row
FOLD_POINTS = ((0.0, 10.0), (10.0, 0.0), (-10.0, -10.0), (5.0, -5.0), (0.0, 0.0))
FOLD_NORMAL = (0.0, 1.0, 1.0)

# Mirror normals of ``chain_path``, walked from the stop back to the emitter. Legs and emitters are round bench numbers.
CHAINS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "거울 1장, 입사 45°": (FOLD_NORMAL,),
    "거울 1장, 입사 30°": ((0.0, 0.5, math.sqrt(3.0) / 2.0),),
    "거울 2장, U자": ((0.0, 1.0, 1.0), (0.0, 1.0, -1.0)),
    "거울 2장, 마이컬슨 팔": ((0.0, 1.0, 1.0), (0.0, 1.0, 0.0)),
    "거울 3장, 비틀림": ((0.0, 1.0, 1.0), (1.0, 1.0, 0.0), (1.0, 0.0, 1.0)),
}
CHAIN_LEGS = (10.0, 40.0, 160.0)
# (0, 1e-3): with infinite mirrors, the same geometry as a part dragged 1 µm off the source axis
CHAIN_EMITTERS = ((0.0, 0.0), (0.0, 1e-3), (0.0, 1.0), (1.0, 0.0), (3.0, -4.0))
RANDOM_DRAWS = 50  # per chain, legs in the range of CHAIN_LEGS, emitter within ±5 mm


def to_bench(t: F64, points: F64) -> F64:
    """``points`` (n, 3) through the rigid ``t``."""
    return points @ t[:3, :3].T + t[:3, 3]


def load(name: str) -> LensSystem:
    return load_zmx(common.zmx_path(name), glass=default_glass()).system


def landscape() -> LensSystem:
    return load(AC16["lens_file"])


def emitter_na(hx: float, hy: float, distance: float = OBJECT_TO_STOP_MM) -> float:
    """AC-16's pupil-filling emitter: NA = emitter_na_factor × sin(STOP half-angle seen from the point)."""
    half_angle = math.atan(AC16["stop_radius_mm"] / math.sqrt(distance**2 + hx**2 + hy**2))
    return AC16["emitter_na_factor"] * math.sin(half_angle)


def session_source(hx: float, hy: float, distance: float = OBJECT_TO_STOP_MM) -> PointSource:
    """The emitter as a direct Session takes it."""
    return PointSource(WL, (hx, hy), distance, emitter_na(hx, hy, distance))


def bench_point(xy: tuple[float, float], hx: float, hy: float, wl_um: float = WL) -> PointSource:
    """The emitter (hx, hy) as the bridge takes it, ``xy`` in the source frame; the bridge recomputes the distance."""
    return PointSource(wl_um, xy, 1.0, emitter_na(hx, hy))


def whole(
    system: LensSystem, source: BenchSource, options: BenchOptions = OFF, pose: F64 | None = None
) -> PathSystem | BridgeRejected:
    return build_path_system([whole_file(system, pose)], source, options)


def with_anchor(system: LensSystem, source: BenchSource, options: BenchOptions = OFF) -> PathSystem | BridgeRejected:
    """The file behind a removed ``Pass``, so rule 7's anchor is the stop. Clearing the flag no longer plants that: a
    file with no STOP as the path's first element keeps SURF 1, its stop_index, as a direct Session does."""
    plane = Pass((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None, "P")
    return build_path_system([plane, whole_file(stop_on(system, None))], source, options)


def _checked(path: PathSystem | BridgeRejected) -> PathSystem:
    """The path of a case that must build; a rejection there is a defect of this script's scene."""
    if isinstance(path, BridgeRejected):
        raise RuntimeError(f"unexpected rejection {path.code}: {path.reason}")
    return path


def _roles(path: PathSystem) -> str:
    return "".join(o.role[0] for o in path.origin)


# ---- variants of the file -------------------------------------------------------------------------------------------


def stop_on(system: LensSystem, k: int | None) -> LensSystem:
    """``system`` with the stop flag on surface ``k`` only; ``None``: on no surface (stop_index 1, the invariant)."""
    surfaces = tuple(replace(s, is_stop=s.index == k) for s in system.surfaces)
    return replace(system, surfaces=surfaces, stop_index=1 if k is None else k)


def with_stop_aperture(system: LensSystem, dx: float, dy: float) -> LensSystem:
    """``system`` with its stop's first aperture decentred to (dx, dy)."""
    k = system.stop_index
    surfaces = list(system.surfaces)
    surfaces[k] = replace(surfaces[k], apertures=(replace(surfaces[k].apertures[0], dx=dx, dy=dy),))
    return replace(system, surfaces=tuple(surfaces))


def with_more_glass(system: LensSystem, extra_mm: float) -> LensSystem:
    surfaces = list(system.surfaces)
    surfaces[2] = replace(surfaces[2], thickness=surfaces[2].thickness + extra_mm)
    return replace(system, surfaces=tuple(surfaces))


def two_lens_direct(system: LensSystem, stop: int, gap: float) -> LensSystem:
    """Two copies of the lens and their stops in one forward file, the flag on surface ``stop`` (1 or 4) only."""
    s0, s1, s2, s3, s4 = system.surfaces
    ordered = (s0, s1, s2, replace(s3, thickness=gap), s1, s2, s3, s4)
    surfaces = tuple(replace(s, index=i, is_stop=i == stop) for i, s in enumerate(ordered))
    return replace(system, surfaces=surfaces, stop_index=stop)


def reversed_direct(system: LensSystem, distance: float, after: float) -> LensSystem:
    """The lens walked backwards, by hand as a forward file: its back face, its front face with the curvature's sign
    flipped, then the stop. Written from the prescription, not through the bridge."""
    s1, s2, s3 = system.surfaces[1:4]
    stop = dict(semi_diameter=s1.semi_diameter, semi_diameter_auto=False, apertures=s1.apertures)
    return build_system(
        [
            make_surface(0, thickness=distance),
            make_surface(1, curv=-s3.curv, thickness=s2.thickness, glass_name=s2.glass_name),
            make_surface(2, curv=-s2.curv, thickness=s1.thickness),
            make_surface(3, thickness=after, is_stop=True, **stop),
            make_surface(4),
        ],
        name="landscape walked backwards",
        wavelengths_um=(WL,),
        enpd_mm=system.enpd_mm,
        gcat=system.gcat,
    )


# ---- the independent oracle -----------------------------------------------------------------------------------------


def _fixture_numbers() -> dict[str, float]:
    """Radius and gaps from the file's text, not through the parser."""
    text = common.zmx_path(AC16["lens_file"]).read_text(encoding="ascii")
    blocks = {int(m[1]): m[2] for m in re.finditer(r"SURF (\d+)\n(.*?)(?=\nSURF |\nBLNK)", text, re.S)}

    def number(surface: int, key: str) -> float:
        found = re.search(rf"^\s*{key} (\S+)", blocks[surface], re.M)
        assert found is not None, f"SURF {surface} has no {key}"
        return float(found[1])

    return {
        "r": 1.0 / number(2, "CURV"),
        "object": number(0, "DISZ"),
        "to_lens": number(1, "DISZ"),
        "glass": number(2, "DISZ"),
        "to_image": number(3, "DISZ"),
    }


def _nbk7(wl_um: float) -> float:
    """Sellmeier (formula 2) from the bundled fixture record, not through the glass provider."""
    records = json.loads((_DATA / "glass_fixture.json").read_text(encoding="utf-8"))
    c = next(r["record"]["coefficients"] for r in records if r["record"]["name"] == "N-BK7")
    lam2 = wl_um * wl_um
    return math.sqrt(1.0 + c[0] + sum(c[i] * lam2 / (lam2 - c[i + 1]) for i in range(1, len(c) - 1, 2)))


def _snell(d: tuple[float, float], normal: tuple[float, float], n1: float, n2: float) -> tuple[float, float]:
    """Vector Snell in (y, z); ``normal`` is a unit vector against the incoming ray."""
    cos_i = -(d[0] * normal[0] + d[1] * normal[1])
    r = n1 / n2
    a = r * cos_i - math.sqrt(1.0 - r * r * (1.0 - cos_i * cos_i))
    return (r * d[0] + a * normal[0], r * d[1] + a * normal[1])


def oracle_meridional(
    h_mm: float, wl_um: float = WL, extra_glass_mm: float = 0.0
) -> tuple[list[tuple[float, float]], float]:
    """(y, z) of the chief at surfaces 0..4 for an emitter at height ``h_mm``, and its OPL: a straight line to the stop
    centre, then Snell at the sphere and at the flat back face, in plain floats."""
    g = _fixture_numbers()
    n = _nbk7(wl_um)
    r, z_front = g["r"], g["to_lens"]
    z_back = z_front + g["glass"] + extra_glass_mm
    z_image = z_back + g["to_image"]
    norm = math.hypot(h_mm, g["object"])
    d = (-h_mm / norm, g["object"] / norm)
    z_centre = z_front + r
    b = -z_centre * d[1]
    t = -b - math.sqrt(b * b - (z_centre * z_centre - r * r))
    front = (t * d[0], t * d[1])
    d_glass = _snell(d, (front[0] / r, (front[1] - z_centre) / r), 1.0, n)
    t = (z_back - front[1]) / d_glass[1]
    back = (front[0] + t * d_glass[0], z_back)
    d_out = _snell(d_glass, (0.0, -1.0), n, 1.0)
    t = (z_image - z_back) / d_out[1]
    image = (back[0] + t * d_out[0], z_image)
    opl = (
        norm
        + math.hypot(*front)
        + n * math.hypot(back[0] - front[0], back[1] - front[1])
        + math.hypot(image[0] - back[0], image[1] - back[1])
    )
    return [(h_mm, -g["object"]), (0.0, 0.0), front, back, image], opl


def oracle_points(hx: float, hy: float, wl_um: float = WL, extra_glass_mm: float = 0.0) -> tuple[F64, float]:
    """The meridional oracle on the emitter's azimuth: (5, 3) points and the OPL."""
    r = math.hypot(hx, hy)
    ux, uy = (hx / r, hy / r) if r > 0.0 else (0.0, 1.0)
    points, opl = oracle_meridional(r, wl_um, extra_glass_mm)
    return np.array([(y * ux, y * uy, z) for y, z in points]), opl


# ---- reading a direct Session ---------------------------------------------------------------------------------------


def labels_of(system: LensSystem, pos: F64) -> F64:
    """s of each surface's hit, the pipeline's and the side view's rule: vertex s + local z of the hit. Row 0 is NaN."""
    vs = vertex_s_mm(system)
    frames = surface_frames(system)
    out = np.full(len(system.surfaces), math.nan)
    for k in range(1, len(system.surfaces)):
        m = np.asarray(frames[k].matrix, dtype=np.float64)
        out[k] = vs[k] + float((pos[k] - m[:3, 3]) @ m[:3, 2])
    return out


def planes_chief(system: LensSystem, source: DirectSource) -> TraceResult:
    """The chief as the pipeline traces it, on a file without a bridge. For a Session this only picks the planes to ask
    about (the frames are the read-out); ``measure_aim_scan`` uses it as the reference of a folded path."""
    glass = default_glass()
    if isinstance(source, PointSource):
        stop = system.surfaces[system.stop_index]
        target = next(((ap.dx, ap.dy) for ap in stop.apertures if not ap.obscuration and ap.a > 0.0), (0.0, 0.0))
        d = source.distance_mm
        system = replace(system, surfaces=(replace(system.surfaces[0], thickness=d), *system.surfaces[1:]))
        rays = aim_chief_ray(system, (source.xy_mm[0], source.xy_mm[1], -d), source.wl_um, glass, target_local=target)
    else:
        rays = RayBundle(np.array([[0.0, 0.0, -1.0]]), np.array([[0.0, 0.0, 1.0]]), source.wl_um)
    return trace(replace(system, surfaces=tuple(replace(s, apertures=()) for s in system.surfaces)), rays, glass)


@dataclass(frozen=True, eq=False)
class Direct:
    """What a direct ``Session`` says about one source, in the file's frame. Row k is surface k."""

    side: F64  # the centre ray of side_view(1)
    labels: F64  # s of the chief's hit on each surface, where section_at is asked
    frames: F64  # (n, 4, 4): the section_at frames at those s; row 0 is NaN
    start: F64  # the source point, or the axis point of the phase reference of a laser or plane wave
    opl: float  # Σ n·|Δp| from ``start`` over the frames' origins


def read_direct(session: Session, system: LensSystem, source: DirectSource, start: ArrayLike | None = None) -> Direct:
    """Ask ``session`` for the chief of ``source`` through ``system`` (``section_at`` waits for the build)."""
    if session.system is not system:
        session.set_system(system)
    session.set_source(source)
    if start is None:
        assert isinstance(source, PointSource)
        start = (source.xy_mm[0], source.xy_mm[1], -source.distance_mm)
    chief = planes_chief(system, source)
    if not bool(chief.valid[0]):
        raise ValueError(f"the direct chief fails at surface {int(chief.fail_surface[0])}")
    labels = labels_of(system, chief.pos[:, 0])
    n = len(system.surfaces)
    frames = np.full((n, 4, 4), math.nan)
    for k in range(1, n):
        frames[k] = session.section_at(float(labels[k]), tier="full").frame.matrix
    begin = np.asarray(start, dtype=np.float64)
    points = np.vstack([begin, frames[1:, :3, 3]])
    indices = default_glass().indices(system, source.wl_um)
    opl = sum(float(indices[k]) * float(np.linalg.norm(points[k + 1] - points[k])) for k in range(n - 1))
    return Direct(session.side_view(1).ray_paths[0].copy(), labels, frames, begin, opl)


# ---- comparing ------------------------------------------------------------------------------------------------------


def file_rows(path: PathSystem) -> dict[int, int]:
    """{row of the path: surface of the file} for the surfaces that came from a file."""
    return {j: o.file_index for j, o in enumerate(path.origin) if o.file_index is not None}


def chief_error(
    path: PathSystem | BridgeRejected,
    direct: Direct,
    *,
    pose: F64 | None = None,
    index: dict[int, int] | None = None,
    no_t_path: bool = False,
    image_only: bool = False,
) -> float:
    """Worst distance over the mapped surfaces from the path's chief to the Session's frames and centre ray, in the
    bench; infinite for a rejected path. ``no_t_path`` and ``image_only`` are the estimator's negative controls."""
    if isinstance(path, BridgeRejected):
        return math.inf
    pos = chief_ray(path).pos[:, 0]
    pos = pos if no_t_path else to_bench(path.T_path, pos)
    pose = np.eye(4) if pose is None else pose
    index = file_rows(path) if index is None else index
    frames = pose @ direct.frames
    side = to_bench(pose, direct.side)
    rows = [max(index)] if image_only else list(index)
    distances = []
    for j in rows:
        distances.append(float(np.linalg.norm(pos[j] - frames[index[j], :3, 3])))
        distances.append(float(np.linalg.norm(pos[j] - side[index[j]])))
    return max(distances)


def compare(
    path: PathSystem | BridgeRejected,
    direct: Direct,
    case: str,
    *,
    pose: F64 | None = None,
    index: dict[int, int] | None = None,
    start_bench: ArrayLike | None = None,
    side_is_chief: bool = True,
    point_source: bool = True,
    grid: GridSpec = SCAN,
) -> dict[str, Any]:
    """One bridged path against one Session read-out, in the bench. Distances are worst values over the mapped surfaces.

    ``pos_frames_mm``: chief against ``section_at`` frames. ``pos_side_mm``: against the side view's centre ray, which
    is the chief only with nothing refracting before the stop, else it is ``side_miss_mm`` (``finding_side_view``).
    ``labels_mm``: s after taking off the constant ``label_offset_mm``. ``gap_mm``: ``run_arm``'s frame origin against
    ``chief_ray``; ``arm_frame_mm``: that origin against the Session's at the last surface."""
    if isinstance(path, BridgeRejected):
        return {"case": case, "rejected": path.code, "reason": path.reason}
    chief = chief_ray(path)
    pos = to_bench(path.T_path, chief.pos[:, 0])
    dirs = chief.dir[:, 0] @ path.T_path[:3, :3].T
    pose = np.eye(4) if pose is None else pose
    index = file_rows(path) if index is None else index
    frames = pose @ direct.frames
    side = to_bench(pose, direct.side)
    rows = list(index)
    per_surface = [float(np.linalg.norm(pos[j] - frames[index[j], :3, 3])) for j in rows]
    side_error = max(float(np.linalg.norm(pos[j] - side[index[j]])) for j in rows)
    s_path = labels_of(path.system, chief.pos[:, 0])
    offset = float(s_path[rows[0]] - direct.labels[index[rows[0]]])
    out: dict[str, Any] = {
        "case": case,
        "roles": _roles(path),
        "stop_row": path.system.stop_index,
        "pos_frames_mm": max(per_surface),
        "pos_side_mm": side_error if side_is_chief else None,
        "side_miss_mm": None if side_is_chief else side_error,
        "per_surface_mm": per_surface,
        "dir_frames": max(float(np.linalg.norm(dirs[j] - frames[index[j], :3, 2])) for j in rows),
        "labels_mm": max(abs(float(s_path[j] - direct.labels[index[j]]) - offset) for j in rows),
        "label_offset_mm": offset,
        "opl_mm": abs(chief_opl_mm(path) - direct.opl),
        "added": sum(1 for row in path.extents if row.added),
    }
    if point_source:
        begin = to_bench(pose, direct.start[None])[0] if start_bench is None else np.asarray(start_bench)
        out["start_mm"] = float(np.linalg.norm(pos[0] - begin))
    arm = run_arm(path, grid)
    if isinstance(arm, BridgeRejected):
        out["arm_rejected"] = arm.code
        return out
    out["gap_mm"] = arm.chief_gap_mm
    origin = np.asarray(arm.field.frame.matrix, dtype=np.float64)[:3, 3]
    out["arm_frame_mm"] = float(np.linalg.norm(origin - frames[index[max(index)], :3, 3]))
    return out


def fan_error(path: PathSystem, session: Session, pose: F64 | None = None) -> float:
    """``build_side_view`` on the bridged system against the Session's fan (plan line 186: its radius and aim read the
    stop). Infinite when a ray fails on one side only."""
    pose = np.eye(4) if pose is None else pose
    wl = float(path.source.wl_um)
    ours = to_bench(
        path.T_path, build_side_view(path.system, path.glass, wl, FAN_RAYS, source=path.source).ray_paths.reshape(-1, 3)
    )
    theirs = to_bench(pose, session.side_view(FAN_RAYS).ray_paths.reshape(-1, 3))
    if not np.array_equal(np.isnan(ours), np.isnan(theirs)):
        return math.inf
    return float(np.nanmax(np.abs(ours - theirs)))


def oracle_error(
    path: PathSystem, hx: float, hy: float, wl_um: float = WL, extra_glass_mm: float = 0.0
) -> dict[str, float]:
    """A bridged whole-file path against the oracle: worst position over the surfaces, the image alone, the OPL."""
    points, opl = oracle_points(hx, hy, wl_um, extra_glass_mm)
    pos = to_bench(path.T_path, chief_ray(path).pos[:, 0])
    index = file_rows(path)
    return {
        "pos_mm": max(float(np.linalg.norm(pos[j] - points[k])) for j, k in index.items()),
        "image_mm": float(np.linalg.norm(pos[max(index)] - points[-1])),
        "opl_mm": abs(chief_opl_mm(path) - opl),
    }


# ---- the same emitter and lens, told to the bridge in other words ---------------------------------------------------


def encodings(hx: float, hy: float) -> dict[str, tuple[BenchSource, F64]]:
    """{name: (source, pose of the file in the bench)}. Only ``lens_axis`` puts rule 7's dummy on SURF 1's vertex."""
    d = OBJECT_TO_STOP_MM
    identity = np.eye(4)
    at_emitter = bench_point((0.0, 0.0), hx, hy)
    return {
        "lens_axis": (BenchSource(bench_point((hx, hy), hx, hy), frame_at((0, 0, -d), x=(1, 0, 0))), identity),
        "emitter_axis": (BenchSource(at_emitter, frame_at((hx, hy, -d), x=(1, 0, 0))), identity),
        "to_stop_axis": (BenchSource(at_emitter, frame_at((hx, hy, -d), z=(-hx, -hy, d), x=(1, 0, 0))), identity),
        "general_pose": (
            BenchSource(bench_point((hx, hy), hx, hy), GENERAL @ frame_at((0, 0, -d), x=(1, 0, 0))),
            GENERAL,
        ),
    }


def chain_path(
    system: LensSystem,
    normals: Sequence[ArrayLike],
    legs: Sequence[float],
    to_emitter: float,
    hx: float,
    hy: float,
    options: BenchOptions = OFF,
    *,
    radius_mm: float | None = None,
    wrong_hand: bool = False,
) -> tuple[PathSystem | BridgeRejected, F64, float]:
    """Flat mirrors before the file's stop, placed by walking back from the stop along −z: ``legs[i]`` to mirror i, then
    ``to_emitter`` to the emitter. So the unfolded path is the straight file with the object ``sum(legs) + to_emitter``
    before the stop. Returns the path, the emitter in the bench, and that distance. Each reflection turns the frame's
    hand, and the source frame's y follows its right-handed z × x (``wrong_hand`` forgets that)."""
    p, v = np.zeros(3), np.array([0.0, 0.0, -1.0])
    unfold = np.eye(3)
    mirrors: list[PathElement] = []
    for i, (leg, normal) in enumerate(zip(legs, normals, strict=True)):
        n = np.asarray(normal, dtype=np.float64) / np.linalg.norm(normal)
        p = p + leg * v
        mirrors.insert(0, Mirror(p.copy(), n, radius_mm, f"M{i}"))
        flip = np.eye(3) - 2.0 * np.outer(n, n)
        v = flip @ v
        unfold = flip @ unfold
    origin = p + to_emitter * v
    frame = frame_at(origin, z=-v, x=unfold @ np.array([1.0, 0.0, 0.0]))
    offset = unfold @ np.array([hx, hy, 0.0])
    xy = (float(offset @ frame[:3, 0]), float(offset @ frame[:3, 1]))
    if wrong_hand:
        xy = (hx, hy)
    elements = [*mirrors, whole_file(system, part="L")]
    path = build_path_system(elements, BenchSource(bench_point(xy, hx, hy), frame), options)
    return path, origin + offset, sum(legs) + to_emitter


def fold_path(
    system: LensSystem, hx: float, hy: float, options: BenchOptions = OFF, **kwargs: Any
) -> tuple[PathSystem | BridgeRejected, F64]:
    """The row with a 45° mirror halfway between the emitter and the stop."""
    path, emitter, _ = chain_path(system, (FOLD_NORMAL,), (FOLD_LEG_MM,), FOLD_LEG_MM, hx, hy, options, **kwargs)
    return path, emitter


def two_span_path(system: LensSystem, hx: float, hy: float, gap: float) -> PathSystem | BridgeRejected:
    """The two lenses of ``two_lens_direct`` as two spans; both carry the file's stop, the first must stay."""
    vs = vertex_s_mm(two_lens_direct(system, 1, gap))
    spans = [
        ZmxSpan(system, rigid(), "L1", 1, 3),
        ZmxSpan(system, rigid(t=(0.0, 0.0, vs[4])), "L2", 1, 3),
        Detector((0.0, 0.0, vs[-1]), (0.0, 0.0, 1.0)),
    ]
    source = BenchSource(bench_point((hx, hy), hx, hy), frame_at((0, 0, -OBJECT_TO_STOP_MM), x=(1, 0, 0)))
    return build_path_system(spans, source, OFF)


def reverse_path(
    system: LensSystem, h: float, distance: float, after: float
) -> tuple[PathSystem | BridgeRejected, F64]:
    """The file's surfaces walked from the back, light along −z, its stop now last; and the pose of ``reversed_direct``
    in the bench (the source frame's y is −y there, and so is the pose's)."""
    back = vertex_s_mm(system)[3]
    frame = frame_at((0.0, 0.0, back + distance), z=(0.0, 0.0, -1.0), x=(1.0, 0.0, 0.0))
    source = BenchSource(PointSource(WL, (0.0, h), 1.0, 0.02), frame)
    elements = [ZmxSpan(system, rigid(), "L", 1, 3, reverse=True), Detector((0.0, 0.0, -after), (0.0, 0.0, -1.0))]
    return build_path_system(elements, source, OFF), rigid(180.0, 0.0, 0.0, (0.0, 0.0, back))


# ---- the recovery candidate: a seed that knows about mirrors ---------------------------------------------------------


def aim_seeded_on_axis(
    system: LensSystem,
    obj_point_mm: tuple[float, float, float],
    wl_um: float,
    glass: GlassProvider,
    *,
    target_local: tuple[float, float] = (0.0, 0.0),
) -> RayBundle:
    """``aim_chief_ray``, except with a mirror or an ideal lens before the stop: then Newton on the launch direction
    from the emitter, seeded along +z (the source axis of a path frame, the first leg of any sequential file). The
    straight line from the emitter to the stop means nothing there. Refraction alone keeps the old seed, so a system
    with neither is bit-identical. Same tolerance and step limits as ``aim_chief_ray``; failure is a ``ValueError``."""
    k = system.stop_index
    if not any(s.is_mirror or s.kind == "PARAXIAL" for s in system.surfaces[1:k]):
        return aim_chief_ray(system, obj_point_mm, wl_um, glass, target_local=target_local)
    m = np.asarray(surface_frames(system)[k].matrix, dtype=np.float64)
    rot, origin = m[:3, :3], m[:3, 3]
    target = np.asarray(target_local, dtype=np.float64)
    obj = np.asarray(obj_point_mm, dtype=np.float64)
    free = replace(system, surfaces=tuple(replace(s, apertures=()) for s in system.surfaces))

    def residual(slopes: F64) -> F64:
        dirs = np.column_stack([slopes, np.ones(len(slopes))])
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        rays = RayBundle(np.tile(obj, (len(slopes), 1)), dirs, wl_um, surface_index=0)
        return (trace(free, rays, glass).pos[k] - origin) @ rot[:, :2] - target

    step = 1e-7  # of a slope: about 1e-5 mm at 100 mm
    slope = np.zeros(2)
    r = residual(slope[None, :])[0]
    if not np.all(np.isfinite(r)):
        raise ValueError("no ray along the source axis reaches the stop")
    for _ in range(AIM_MAX_ITER):
        if float(np.hypot(*r)) <= AIM_TOL_MM:
            direction = np.array([slope[0], slope[1], 1.0])
            direction /= np.linalg.norm(direction)
            return RayBundle(obj[None, :].copy(), direction[None, :], wl_um, surface_index=0)
        jacobian = (residual(np.array([slope + (step, 0.0), slope + (0.0, step)])) - r).T / step
        if not np.all(np.isfinite(jacobian)) or abs(np.linalg.det(jacobian)) < 1e-14:
            raise ValueError("aim along the source axis failed: singular or invalid Jacobian at the stop")
        move = np.linalg.solve(jacobian, -r)
        for halving in range(BACKTRACK_HALVINGS):
            trial = slope + move * 0.5**halving
            t = residual(trial[None, :])[0]
            if np.all(np.isfinite(t)) and np.hypot(*t) < np.hypot(*r):
                slope, r = trial, t
                break
        else:
            raise ValueError(f"aim along the source axis stalled with residual {np.hypot(*r):.3e} mm")
    raise ValueError(f"aim along the source axis did not converge: residual {np.hypot(*r):.3e} mm")


@contextmanager
def seeded_on_axis() -> Iterator[None]:
    """The candidate where the bridge and the pipeline call ``aim_chief_ray``. ``planes_chief`` keeps the original."""
    with (
        mock.patch.object(bridge, "aim_chief_ray", aim_seeded_on_axis),
        mock.patch.object(pipeline_module, "aim_chief_ray", aim_seeded_on_axis),
    ):
        yield


# ---- the row --------------------------------------------------------------------------------------------------------


def distortion(image_height_mm: float, h_mm: float) -> dict[str, float]:
    """AC-16's distortion of a chief height against the paraxial image."""
    ideal = abs(AC16["paraxial_magnification"] * h_mm)
    return {
        "image_height_mm": abs(image_height_mm),
        "distortion_um": (ideal - abs(image_height_mm)) * 1e3,
        "distortion_pct": (abs(image_height_mm) - ideal) / ideal * 100.0,
    }


def measure_row(session: Session, system: LensSystem) -> dict[str, Any]:
    """The plan's row, on a Session that opened the file as a user does, on the scan grid and the fine one."""
    hx, hy = ROW
    source = encodings(hx, hy)["lens_axis"][0]
    out: dict[str, Any] = {}
    frames = {}
    for grid_name, grid in (("scan", SCAN), ("fine", FINE)):
        session.set_grid(grid)
        loaded = session.open_lens(common.zmx_path(AC16["lens_file"]))
        assert loaded.ok, loaded.message
        direct = read_direct(session, session.system, session_source(hx, hy))
        frames[grid_name] = direct.frames
        for name, options in (("off", OFF), ("on", ON)):
            path = _checked(whole(system, source, options))
            record = compare(path, direct, f"{grid_name} {name}", grid=grid)
            record["fan_mm"] = fan_error(path, session)
            arm = run_arm(path, grid)
            assert not isinstance(arm, BridgeRejected), arm
            wave = session.section_at(float(direct.labels[-1]), tier="full").wave
            amp = np.abs(arm.field.u).astype(np.float64)  # as build_section
            record["intensity_rel_l2"] = float(np.linalg.norm(amp * amp - wave) / np.linalg.norm(wave))
            out[f"{grid_name}_{name}"] = record
    session.set_grid(SCAN)
    path = _checked(whole(system, source, ON))
    chief = chief_ray(path)
    out["oracle"] = oracle_error(path, hx, hy)
    out["distortion"] = distortion(float(chief.pos[-1, 0, 1]), hy)
    out["grid_independence_mm"] = float(np.nanmax(np.abs(frames["scan"] - frames["fine"])))
    out["chief_at_stop_mm"] = float(np.linalg.norm(chief.pos[path.system.stop_index, 0]))
    out["roles"] = _roles(path)
    out["stop_row"] = path.system.stop_index
    return out


# ---- the rule's range -----------------------------------------------------------------------------------------------


def _emitter_family(session: Session, system: LensSystem) -> list[dict[str, Any]]:
    rows = []
    for hx, hy in (*GRID_POINTS, *SMALL_AND_LARGE):
        direct = read_direct(session, system, session_source(hx, hy))
        for name, (source, pose) in encodings(hx, hy).items():
            path = whole(system, source, OFF, pose)
            record = compare(path, direct, f"({hx:g}, {hy:g}) {name}", pose=pose)
            if name != "general_pose" and not isinstance(path, BridgeRejected):
                record.update({f"oracle_{k}": v for k, v in oracle_error(path, hx, hy).items()})
            if name != "to_stop_axis" and not isinstance(path, BridgeRejected):
                record["fan_mm"] = fan_error(path, session, pose)
            rows.append(record)
        if math.hypot(hx, hy) <= RULE6_MAX_H_MM:
            path = whole(system, encodings(hx, hy)["lens_axis"][0], ON)
            rows.append(compare(path, direct, f"({hx:g}, {hy:g}) lens_axis, rule 6"))
    return rows


def measure_families(session: Session, system: LensSystem) -> dict[str, list[dict[str, Any]]]:
    """Rule 7 where it can fail; one list per family. A rejection stays in its list."""
    session.set_grid(SCAN)
    session.set_system(system)
    families: dict[str, list[dict[str, Any]]] = {"emitter_and_encoding": _emitter_family(session, system)}

    rows = []
    for hx, hy in FOLD_POINTS:
        direct = read_direct(session, system, session_source(hx, hy))
        path, start = fold_path(system, hx, hy)
        rows.append(compare(path, direct, f"({hx:g}, {hy:g})", start_bench=start))
        path, start = fold_path(system, hx, hy, ON, radius_mm=30.0)
        rows.append(compare(path, direct, f"({hx:g}, {hy:g}), mirror R = 30, rule 6", start_bench=start))
    families["fold_mirror_before_stop"] = rows

    hx, hy = ROW
    direct = read_direct(session, system, session_source(hx, hy))
    source = encodings(hx, hy)["lens_axis"][0]
    rows = []
    for name, radius in (("removed Pass, forced anchor", None), ("Pass R = 8, an iris under rule 6", 8.0)):
        elements = [Pass((0.0, 0.0, -40.0), (0.0, 0.0, 1.0), radius, "P"), whole_file(system, part="L")]
        rows.append(compare(build_path_system(elements, source, ON), direct, name))
    families["pass_before_stop"] = rows

    rows = []
    for k, side_is_chief in ((2, True), (3, False)):
        variant = stop_on(system, k)
        direct = read_direct(session, variant, session_source(hx, hy))
        for name, (source, pose) in encodings(hx, hy).items():
            for option_name, options in (("off", OFF), ("rule 6", ON)):
                path = whole(variant, source, options, pose)
                record = compare(
                    path, direct, f"stop on {k}, {name}, {option_name}", pose=pose, side_is_chief=side_is_chief
                )
                rows.append(record)
    families["stop_on_a_lens_face"] = rows

    variant = with_stop_aperture(system, *DECENTRE)
    direct = read_direct(session, variant, session_source(hx, hy))
    rows = [
        compare(whole(variant, source, ON, pose), direct, name, pose=pose)
        for name, (source, pose) in encodings(hx, hy).items()
    ]
    path, start = fold_path(variant, hx, hy, ON)
    rows.append(compare(path, direct, "fold mirror", start_bench=start))
    families["decentred_stop_aperture"] = rows

    rows = []
    for name, variant in (
        ("flag cleared", stop_on(system, None)),
        ("flag cleared, decentred aperture", stop_on(with_stop_aperture(system, *DECENTRE), None)),
        ("decentring COORDBRK first", no_stop_decentred_file()),
    ):
        direct = read_direct(session, variant, session_source(hx, hy))
        for encoding, (source, pose) in encodings(hx, hy).items():
            rows.append(compare(whole(variant, source, ON, pose), direct, f"{name}, {encoding}", pose=pose))
    families["no_stop_file"] = rows

    gap = 30.0
    h2 = (0.0, 2.0)  # at 10 mm the second stop's own aperture blocks the chief: path_no_chief
    variant = two_lens_direct(system, 1, gap)
    direct = read_direct(session, variant, session_source(*h2))
    path = two_span_path(system, *h2, gap)
    same_rows = {j: j for j in range(1, len(variant.surfaces))}
    record = compare(path, direct, "first stays", index=same_rows)
    record["flags"] = [] if isinstance(path, BridgeRejected) else [s.index for s in path.system.surfaces if s.is_stop]
    families["two_stops"] = [record]

    h, distance, after = 5.0, 60.0, 50.0
    variant = reversed_direct(system, distance, after)
    direct = read_direct(session, variant, PointSource(WL, (0.0, h), distance, 0.02))
    path, pose = reverse_path(system, h, distance, after)
    same_rows = {j: j for j in range(1, len(variant.surfaces))}
    families["reverse_span"] = [compare(path, direct, "stop last", pose=pose, index=same_rows, side_is_chief=False)]

    rows = []
    for name, variant in (("plain", system), ("decentred stop aperture", with_stop_aperture(system, *DECENTRE))):
        # the pipeline stays on the axis; v1.1's side view aims at a decentred aperture (finding_side_view)
        plain = name == "plain"
        for kind, source, s_ref in (
            ("laser", LaserSource(WL, (1.0, 1.0), -20.0, (1.0, 1.0)), -20.0),
            ("plane wave", PlaneWaveSource(WL, 4.0), -30.0),
        ):
            direct = read_direct(session, variant, source, (0.0, 0.0, s_ref))
            path = whole(variant, BenchSource(source, frame_at((0, 0, s_ref), x=(1, 0, 0))))
            rows.append(compare(path, direct, f"{kind}, {name}", point_source=False, side_is_chief=plain))
    families["laser_and_plane_wave_on_axis"] = rows
    return families


def manifest_names() -> list[str]:
    """Lens file names from ``MANIFEST.csv``: no folder scan."""
    with (common.ZMX_DIR / "MANIFEST.csv").open(encoding="utf-8", newline="") as fh:
        return [row["file"] for row in csv.DictReader(fh)]


def sweep_copies(session: Session) -> list[dict[str, Any]]:
    """Every loadable copy: one off-axis point source, NA large enough that rule 6 fires, chief against a Session."""
    session.set_grid(SCAN)
    glass = default_glass()
    rows: list[dict[str, Any]] = []
    for name in manifest_names():
        loaded = load_zmx(common.zmx_path(name), glass=glass)
        if not loaded.ok or loaded.system is None:
            rows.append({"file": name, "refused": loaded.message})
            continue
        system = loaded.system
        d0 = system.surfaces[0].thickness
        d = d0 if math.isfinite(d0) and d0 > 0.0 else 100.0
        wl = system.wavelengths_um[system.primary_wl_index]
        source = PointSource(wl, (0.3, 0.5), d, 0.2)
        session.set_system(system)
        session.set_source(source)
        chief = planes_chief(system, source)
        side = session.side_view(1).ray_paths[0]
        indices = glass.indices(system, wl)
        stop = system.stop_index
        powered = sum(1 for k in range(1, stop) if indices[k] != indices[k - 1] or system.surfaces[k].is_mirror)
        row: dict[str, Any] = {
            "file": name,
            "stop": stop,
            "flagged": [s.index for s in system.surfaces if s.is_stop],
            "powered_before_stop": powered,
            "side_vs_chief_mm": float(np.nanmax(np.linalg.norm(side - chief.pos[:, 0], axis=1))),
        }
        bench = BenchSource(replace(source, distance_mm=1.0), frame_at((0, 0, -d), x=(1, 0, 0)))
        for option_name, options in (("off", OFF), ("rule6", ON)):
            path = whole(system, bench, options)
            if isinstance(path, BridgeRejected):
                row[f"{option_name}_rejected"] = f"{path.code}: {path.reason}"
                continue
            pos = to_bench(path.T_path, chief_ray(path).pos[:, 0])
            distances = [float(np.linalg.norm(pos[j] - chief.pos[k, 0])) for j, k in file_rows(path).items()]
            row[f"{option_name}_mm"] = max(distances)
            row[f"{option_name}_roles"] = _roles(path)
            row[f"{option_name}_added"] = sum(1 for r in path.extents if r.added)
        rows.append(row)
    return rows


def range_limits(system: LensSystem) -> list[dict[str, Any]]:
    """Where the chief stops existing, on the direct side and on the bridge's. Rule 8's refusals are the plan's."""
    rows = []
    for h in BEYOND:
        try:
            chief = planes_chief(system, session_source(0.0, h))
            direct = "ok" if bool(chief.valid[0]) else f"fails at surface {int(chief.fail_surface[0])}"
        except ValueError as ex:
            direct = f"aim: {ex}"
        row: dict[str, Any] = {"h_mm": h, "direct": direct}
        bench = encodings(0.0, h)["lens_axis"][0]
        for name, options in (("off", OFF), ("rule6", ON)):
            path = whole(system, bench, options)
            row[name] = f"{path.code}: {path.reason}" if isinstance(path, BridgeRejected) else "ok"
        rows.append(row)
    return rows


ChainCase = tuple[str, tuple, tuple[float, ...], float, float, float]


def _round_chain_cases() -> list[ChainCase]:
    """Round bench numbers, where the straight-line seed can be exactly degenerate."""
    cases = []
    for name, normals in CHAINS.items():
        # three mirrors: the middle leg fixed, or 324 cases of this kind alone
        options = [CHAIN_LEGS] * len(normals) if len(normals) < 3 else [CHAIN_LEGS, (FOLD_LEG_MM,), CHAIN_LEGS]
        for legs, to_emitter, (hx, hy) in product(product(*options), CHAIN_LEGS, CHAIN_EMITTERS):
            cases.append((name, normals, legs, to_emitter, hx, hy))
    return cases


def _random_chain_cases() -> list[ChainCase]:
    """Numbers nobody chose, in the same range: what is left when no case is exactly degenerate."""
    rng = np.random.default_rng(20261104)
    cases = []
    for name, normals in CHAINS.items():
        for _ in range(RANDOM_DRAWS):
            legs = tuple(float(v) for v in rng.uniform(CHAIN_LEGS[0], CHAIN_LEGS[-1], len(normals)))
            to_emitter = float(rng.uniform(CHAIN_LEGS[0], CHAIN_LEGS[-1]))
            hx, hy = (float(v) for v in rng.uniform(-5.0, 5.0, 2))
            cases.append((name, normals, legs, to_emitter, hx, hy))
    return cases


def _scan_once(system: LensSystem, cases: list[ChainCase], arms: bool) -> dict[str, dict[str, Any]]:
    """Every chain against the unfolded file. ``arms``: also run the pipeline, which aims on its own."""
    table: dict[str, dict[str, Any]] = {}
    for name, normals, legs, to_emitter, hx, hy in cases:
        row = table.setdefault(
            name,
            {
                "cases": 0,
                "ok": 0,
                "rejected": {},
                "failed_at_1um": 0,
                "worst_mm": 0.0,
                "worst_gap_mm": 0.0,
                "examples": [],
            },
        )
        row["cases"] += 1
        path, emitter, distance = chain_path(system, normals, legs, to_emitter, hx, hy)
        if isinstance(path, BridgeRejected):
            row["rejected"][path.code] = row["rejected"].get(path.code, 0) + 1
            row["failed_at_1um"] += 1 if (hx, hy) == (0.0, 1e-3) else 0
            if len(row["examples"]) < 3:
                row["examples"].append({"legs": legs, "to_emitter": to_emitter, "xy": [hx, hy], "reason": path.reason})
            continue
        row["ok"] += 1
        reference = planes_chief(system, PointSource(WL, (hx, hy), distance, 0.02)).pos[:, 0]
        pos = to_bench(path.T_path, chief_ray(path).pos[:, 0])
        distances = [float(np.linalg.norm(pos[j] - reference[k])) for j, k in file_rows(path).items()]
        distances.append(float(np.linalg.norm(pos[0] - emitter)))
        row["worst_mm"] = max(row["worst_mm"], *distances)
        if arms:
            arm = run_arm(path, SCAN)
            if isinstance(arm, BridgeRejected):
                row["rejected"][arm.code] = row["rejected"].get(arm.code, 0) + 1
                row["ok"] -= 1
            else:
                row["worst_gap_mm"] = max(row["worst_gap_mm"], arm.chief_gap_mm)
    return table


def measure_aim_scan(system: LensSystem) -> dict[str, Any]:
    """Point source, mirrors before the file's stop: what ``aim_chief_ray`` finds, and what the candidate finds."""
    out: dict[str, Any] = {}
    for kind, cases in (("round", _round_chain_cases()), ("random", _random_chain_cases())):
        today = _scan_once(system, cases, arms=False)
        with seeded_on_axis():
            candidate = _scan_once(system, cases, arms=True)
        out[kind] = {"aim_chief_ray": today, "seeded_on_axis": candidate}
    return out


def _direct_fold(system: LensSystem, tilt_deg: float, to_stop: float, to_emitter: float) -> LensSystem:
    """No bridge: a fold written in the file itself (Zemax recipe: COORDBRK, mirror, COORDBRK, thicknesses negative)."""
    breaks = ((1, 0.0), (2, 0.0), (3, tilt_deg), (4, 0.0), (5, 0.0), (6, 0.0))
    s1, s2, s3, s4 = system.surfaces[1:]
    return build_system(
        [
            make_surface(0, thickness=to_emitter),
            make_surface(1, "COORDBRK", parm=breaks),
            make_surface(2, is_mirror=True),
            make_surface(3, "COORDBRK", parm=breaks, thickness=-to_stop),
            replace(s1, index=4, thickness=-s1.thickness),
            replace(s2, index=5, curv=-s2.curv, thickness=-s2.thickness),
            replace(s3, index=6, thickness=-s3.thickness),
            replace(s4, index=7),
        ],
        name="fold in the file",
        wavelengths_um=(WL,),
        enpd_mm=system.enpd_mm,
        gcat=system.gcat,
    )


def finding_direct_fold(session: Session, system: LensSystem) -> dict[str, Any]:
    """The same failure on a plain v1.1 Session, no bridge in sight: the seed lives in ``trace/aiming.py``. Here the
    straight-line seed, once reflected, runs parallel to the stop's plane and misses it."""
    tilt, to_stop, to_emitter = 30.0, 40.0, 20.0
    file = _direct_fold(system, tilt, to_stop, to_emitter)

    def frame_origin() -> Any:
        session.set_system(file)
        session.set_source(PointSource(WL, (0.0, 0.0), to_emitter, 0.02))
        try:
            frame = session.section_at(1.0, tier="full").frame.matrix
            return np.asarray(frame, dtype=np.float64)[:3, 3].tolist()
        except (RuntimeError, TimeoutError) as ex:
            return str(ex)

    out: dict[str, Any] = {"tilt_deg": tilt, "to_stop_mm": to_stop, "to_emitter_mm": to_emitter}
    out["session"] = frame_origin()
    with seeded_on_axis():
        out["session_with_candidate"] = frame_origin()
    return out


# ---- negative controls ----------------------------------------------------------------------------------------------


def _control(name: str, expected: str, observed: str, ok: bool) -> dict[str, Any]:
    return {"name": name, "expected": expected, "observed": observed, "ok": bool(ok)}


def _caught(name: str, error: float) -> dict[str, Any]:
    return _control(name, f"오차 > {LIMIT_MM:g} mm", f"{error:.3e} mm", error > LIMIT_MM)


def negative_controls(session: Session, system: LensSystem) -> list[dict[str, Any]]:
    """A planted defect per thing the estimators claim to see; every one must be caught."""
    session.set_grid(SCAN)
    session.set_system(system)
    hx, hy = ROW
    direct = read_direct(session, system, session_source(hx, hy))
    lens_axis = encodings(hx, hy)["lens_axis"][0]
    emitter_axis = encodings(hx, hy)["emitter_axis"][0]
    d = OBJECT_TO_STOP_MM
    controls = []

    controls.append(
        _caught(
            "stop을 렌즈 앞면으로 옮김: 측면도 팬", fan_error(_checked(whole(stop_on(system, 2), lens_axis)), session)
        )
    )

    near = read_direct(session, system, session_source(0.0, 2.0))
    path = with_anchor(system, encodings(0.0, 2.0)["emitter_axis"][0])
    controls.append(
        _caught("플래그 없이 제거되는 Pass 뒤: anchor가 stop (발광점 축, h = 2 mm)", chief_error(path, near))
    )

    path = with_anchor(system, emitter_axis)
    code = path.code if isinstance(path, BridgeRejected) else "거부 안 됨"
    name = "플래그 없이 제거되는 Pass 뒤: anchor 주광선이 파일의 구경에 막힘 (발광점 축, h = 10 mm)"
    controls.append(_control(name, "path_no_chief", code, code == "path_no_chief"))

    decentred = with_stop_aperture(system, *DECENTRE)
    target = read_direct(session, decentred, session_source(hx, hy))
    path = with_anchor(decentred, lens_axis)
    controls.append(
        _caught("편심 구경, 플래그 없이 제거되는 Pass 뒤 (렌즈 축, 행의 인코딩)", chief_error(path, target))
    )

    controls.append(_caught("stop을 렌즈 앞면으로 옮김", chief_error(whole(stop_on(system, 2), lens_axis), direct)))

    above, below = 2e-6, 1e-7  # 1.27 mm per mm at worst, 0.15 mm per mm at the image
    path = whole(with_stop_aperture(system, 0.0, above), lens_axis)
    above_all, above_image = chief_error(path, direct), chief_error(path, direct, image_only=True)
    below_all = chief_error(whole(with_stop_aperture(system, 0.0, below), lens_axis), direct)
    controls.append(
        _control(
            "stop 조준점을 상한 근처로 옮김: 전 면 비교는 잡고, 상면만 보면 놓치고, 상한 아래는 통과",
            f"{above:g} mm: 전 면 > {LIMIT_MM:g}, 상면만 ≤ {LIMIT_MM:g}; {below:g} mm: 전 면 ≤ {LIMIT_MM:g}",
            f"{above:g} mm: 전 면 {above_all:.3e}, 상면 {above_image:.3e}; {below:g} mm: 전 면 {below_all:.3e}",
            above_all > LIMIT_MM >= above_image and below_all <= LIMIT_MM,
        )
    )

    far = BenchSource(lens_axis.source, frame_at((0, 0, -AC16["object_before_v1_mm"]), x=(1, 0, 0)))
    controls.append(
        _caught("V1을 SURF 1로 잘못 읽어 물체를 stop 앞 100 mm에 둠", chief_error(whole(system, far), direct))
    )
    moved = BenchSource(lens_axis.source, frame_at((0, 0, -d - 1e-4), x=(1, 0, 0)))
    controls.append(_caught("물체를 1e-4 mm 옮김", chief_error(whole(system, moved), direct)))

    other_wl = BenchSource(bench_point(ROW, hx, hy, ZMX_WL), lens_axis.frame)
    controls.append(
        _caught(f"파일의 WAVM {ZMX_WL} µm를 씀 ([ac16].lambda_um 대신)", chief_error(whole(system, other_wl), direct))
    )

    flipped = BenchSource(bench_point((hx, -hy), hx, hy), lens_axis.frame)
    controls.append(_caught("발광점 y 부호 뒤집기", chief_error(whole(system, flipped), direct)))

    controls.append(
        _caught("T_path를 빼고 비교 (발광점 축)", chief_error(whole(system, emitter_axis), direct, no_t_path=True))
    )

    path, _ = fold_path(system, hx, hy, wrong_hand=True)
    controls.append(_caught("거울 뒤 좌표계 손잡이를 놓침", chief_error(path, direct)))

    thick = _checked(whole(with_more_glass(system, 1e-4), lens_axis))
    controls.append(_caught("유리 1e-4 mm 추가: OPL 비교", abs(chief_opl_mm(thick) - direct.opl)))
    controls.append(_caught("유리 1e-4 mm 추가: s 라벨 비교", compare(thick, direct, "planted")["labels_mm"]))

    gap = 30.0
    second = two_lens_direct(system, 4, gap)
    index = {j: j for j in range(1, len(second.surfaces))}
    error = chief_error(
        two_span_path(system, 0.0, 2.0, gap), read_direct(session, second, session_source(0.0, 2.0)), index=index
    )
    controls.append(_caught("두 stop 중 둘째가 남음", error))

    plain = _checked(whole(system, lens_axis))
    controls.append(_caught(f"오라클을 {ZMX_WL} µm로 계산", oracle_error(plain, hx, hy, wl_um=ZMX_WL)["pos_mm"]))
    controls.append(_caught("오라클에 유리 1e-4 mm 추가", oracle_error(plain, hx, hy, extra_glass_mm=1e-4)["pos_mm"]))

    arm = run_arm(plain, SCAN)
    assert not isinstance(arm, BridgeRejected), arm
    origin = np.asarray(arm.field_path.frame.matrix, dtype=np.float64)[:3, 3]
    gap_error = float(np.max(np.abs(origin - chief_ray(plain, ZMX_WL).pos[-1, 0])))
    name = "frame 원점을 다른 파장의 주광선과 비교 (gap 추정기)"
    controls.append(_control(name, f"오차 > {LIMIT_GAP_MM:g} mm", f"{gap_error:.3e} mm", gap_error > LIMIT_GAP_MM))
    return controls


# ---- findings: measured here, outside the row, for the lead and the owners ------------------------------------------


def finding_blind_spot(session: Session, system: LensSystem) -> dict[str, Any]:
    """The row cannot tell a kept stop from rule 7's dummy: same point, same chief."""
    hx, hy = ROW
    direct = read_direct(session, system, session_source(hx, hy))
    path = _checked(with_anchor(system, encodings(hx, hy)["lens_axis"][0]))
    return {"roles": _roles(path), "error_mm": chief_error(path, direct)}


def finding_side_view(session: Session, system: LensSystem) -> dict[str, Any]:
    """v1.1, ``side_view_real.py:184``: a point-like fan points from the emitter straight at the stop hit, so its centre
    ray is the chief only with nothing refracting or reflecting before the stop. A laser's fan aims at the stop
    aperture's centre (``:174``), the pipeline's chief stays on the axis (``pipeline.py:1435``)."""
    hx, hy = ROW
    direct = read_direct(session, stop_on(system, 3), session_source(hx, hy))
    miss = np.linalg.norm(direct.side[1:] - direct.frames[1:, :3, 3], axis=1)
    path = _checked(fold_path(system, hx, hy)[0])
    stop = path.system.stop_index
    view = build_side_view(path.system, path.glass, WL, 1, source=path.source)
    laser = LaserSource(WL, (1.0, 1.0), -20.0, (1.0, 1.0))
    direct = read_direct(session, with_stop_aperture(system, *DECENTRE), laser, (0.0, 0.0, -20.0))
    return {
        "stop_on_back_face_miss_at_stop_mm": float(miss[2]),
        "stop_on_back_face_worst_mm": float(miss.max()),
        "fold_mirror_miss_at_stop_mm": float(np.linalg.norm(view.ray_paths[0, stop] - chief_ray(path).pos[stop, 0])),
        "laser_decentred_aperture_miss_mm": float(
            np.max(np.linalg.norm(direct.side[1:] - direct.frames[1:, :3, 3], axis=1))
        ),
    }


def finding_paraxial_j(system: LensSystem) -> dict[str, Any]:
    """Plan line 186 counts three uses of the stop. ``led_section.paraxial_j`` (line 400) is a fourth, and any bridged
    system loses that path: its first surface always carries a ``before``, even the identity (line 395)."""
    led = LedSource((1.0, 1.0), Spectrum(WL, 0.0, 1), "lambertian", 1.0, OBJECT_TO_STOP_MM)
    d = OBJECT_TO_STOP_MM
    file = replace(system, surfaces=(replace(system.surfaces[0], thickness=d), *system.surfaces[1:]))
    s_image = vertex_s_mm(system)[-1]
    direct = paraxial_j(file, default_glass(), led, WL, s_image)
    path = _checked(
        whole(system, BenchSource(PointSource(WL, (0.0, 0.0), 1.0, 0.05), frame_at((0, 0, -d), x=(1, 0, 0))))
    )
    bridged = paraxial_j(path.system, default_glass(), led, WL, s_image)
    return {
        "direct_j": None if direct is None else direct.tolist(),
        "bridged_j": None if bridged is None else bridged.tolist(),
        "entry_before": str(path.system.surfaces[1].before),
    }


def finding_s_l_b() -> dict[str, Any]:
    """A plan scene: S-L-B's A arm, its on-axis LED point, collimator, mirrors, then LA1131 with its stop. The aim stops
    at a residual of up to 1e-9 mm, the ideal lens's threshold (plan line 198) is 1e-12 mm: rule 7 as the plan writes it
    is a rejection there. The bridge now gives such an emitter the anchor as stop; the candidate keeps the file's."""
    scene = resolved(s_l_b())
    arm = next(a for a in scene.arms if "L1:P" in a.path and a.detector == "D1")
    out: dict[str, Any] = {"arm": list(arm.path)}

    def attempt(key: str) -> None:
        path = arm_path(scene, arm, OFF)
        if isinstance(path, BridgeRejected):
            out[key] = f"{path.code}: {path.reason}"
            return
        arm_field = run_arm(path, SCAN)
        out[key] = {
            "roles": _roles(path),
            "stop_part": path.origin[path.system.stop_index].part,
            "enpd_mm": path.system.enpd_mm,
            "stop_semi_diameter_mm": path.system.surfaces[path.system.stop_index].semi_diameter,
            "h_at_collimator_mm": float(np.hypot(*chief_ray(path).pos[path.surface_index("COL"), 0][:2])),
            "run_arm": arm_field.code if isinstance(arm_field, BridgeRejected) else "ok",
            "gap_mm": None if isinstance(arm_field, BridgeRejected) else arm_field.chief_gap_mm,
        }

    attempt("bridge_today")
    today = arm_path(scene, arm, OFF)
    if not isinstance(today, BridgeRejected):
        # the anchor is on the collimator's plane and the emitter on the axis: the fan is ±FAN_FILL·a there, a = d·tan θ
        d = float(np.linalg.norm(np.subtract(scene.part("COL").position, scene.source.position)))
        out["fan_width_at_collimator_mm"] = _fan_width(today, today.surface_index("COL"))
        out["fan_width_by_hand_mm"] = 2.0 * FAN_FILL * d * math.tan(scene.source.theta_rad)
    with mock.patch.object(bridge, "_axis_ray_reaches_a_far_stop", lambda *_: False, create=True):
        attempt("rule_7_as_planned")
        with seeded_on_axis():
            attempt("rule_7_as_planned_with_candidate")
    return out


def measure_findings(session: Session, system: LensSystem) -> dict[str, Any]:
    session.set_grid(SCAN)
    session.set_system(system)
    return {
        "row_blind_spot": finding_blind_spot(session, system),
        "aim_fails_on_a_plain_v11_session": finding_direct_fold(session, system),
        "s_l_b_a_arm": finding_s_l_b(),
        "v11_side_view_centre_ray": finding_side_view(session, system),
        "stop_also_used_by_paraxial_j": finding_paraxial_j(system),
    }


# ---- the three bridge defects this experiment found: fixed in 1a2559f, each now a passing check ----------------------


def _stop_in_a_decentred_glass_run() -> LensSystem:
    """LA1131 with no aperture on its stop and a decentred one on the other face of the same glass."""
    la = load("LA1131.zmx")
    surfaces = list(la.surfaces)
    surfaces[1] = replace(surfaces[1], apertures=(), semi_diameter_auto=True)
    decentred = Aperture("circ", 0.0, 5.0, 5.0, 0.5, 0.0, False)
    surfaces[2] = replace(surfaces[2], apertures=(decentred,), semi_diameter_auto=True)
    return replace(la, surfaces=tuple(surfaces))


def _with_stop_apertures(path: PathSystem, apertures: Sequence[Aperture]) -> PathSystem:
    stop = path.system.stop_index
    surfaces = list(path.system.surfaces)
    surfaces[stop] = replace(surfaces[stop], apertures=tuple(apertures))
    return replace(path, system=replace(path.system, surfaces=tuple(surfaces)))


def _with_only_the_extent_on_the_stop(path: PathSystem) -> PathSystem:
    """The defect planted back: the wide centred aperture gone, so the decentred extent is the stop's first."""
    return _with_stop_apertures(path, path.system.surfaces[path.system.stop_index].apertures[1:])


def _field_rel_l2(path: PathSystem, reference: PathSystem) -> float:
    """Worst relative L2 between two paths' complex fields at the detector, on the scan and the fine grid."""
    worst = 0.0
    for grid in (SCAN, FINE):
        ours, theirs = run_arm(path, grid), run_arm(reference, grid)
        assert not isinstance(ours, BridgeRejected) and not isinstance(theirs, BridgeRejected), (ours, theirs)
        a, b = ours.field.u.astype(np.complex128), theirs.field.u.astype(np.complex128)
        worst = max(worst, float(np.linalg.norm(a - b) / np.linalg.norm(b)))
    return worst


def check_rule6_keeps_target(session: Session) -> dict[str, Any]:
    """Rule 6 on a stop with no aperture of its own, its extent decentred. The defect: the new aperture became the
    stop's first, so the pipeline and ``chief_ray`` aimed at its centre where a direct Session aims at the vertex. The
    fix puts a wide centred aperture first, which must clip nothing, so the extent must still clip where it is: ten
    times wider must leave the field alone, and taking the extent away must not."""
    system = _stop_in_a_decentred_glass_run()
    d = 100.0
    out: dict[str, Any] = {"after_mm": 0.0, "off_mm": 0.0, "planted_back_mm": math.inf, "gap_mm": 0.0, "fired": True}
    for hx, hy in ((0.0, 0.0), (0.0, 1.0), (2.0, -1.0)):
        source = PointSource(WL, (hx, hy), d, 0.05)
        direct = read_direct(session, system, source)
        for pose in (np.eye(4), GENERAL):
            bench = BenchSource(replace(source, distance_mm=1.0), pose @ frame_at((0, 0, -d), x=(1, 0, 0)))
            path = _checked(whole(system, bench, ON, pose))
            stop = path.system.surfaces[path.system.stop_index]
            out["fired"] = out["fired"] and len(stop.apertures) == 2
            out["after_mm"] = max(out["after_mm"], chief_error(path, direct, pose=pose))
            out["off_mm"] = max(out["off_mm"], chief_error(whole(system, bench, OFF, pose), direct, pose=pose))
            planted = chief_error(_with_only_the_extent_on_the_stop(path), direct, pose=pose)
            out["planted_back_mm"] = min(out["planted_back_mm"], planted)
            arm = run_arm(path, SCAN)
            out["gap_mm"] = max(out["gap_mm"], math.inf if isinstance(arm, BridgeRejected) else arm.chief_gap_mm)
    bench = BenchSource(PointSource(WL, (0.0, 0.0), 1.0, 0.05), frame_at((0, 0, -d), x=(1, 0, 0)))
    path = _checked(whole(system, bench, ON))
    stop = path.system.stop_index
    out["stop_apertures"] = [(a.a, a.dx, a.dy) for a in path.system.surfaces[stop].apertures]
    # rays parallel to the axis, either side of the extent's edges at x = -4.5 and x = 5.5
    xs = np.array([5.4, -4.4, -4.6, 5.6])
    rays = RayBundle(np.column_stack([xs, np.zeros(4), np.full(4, -d)]), np.tile((0.0, 0.0, 1.0), (4, 1)), WL)
    failed = trace(path.system, rays, default_glass()).fail_surface.tolist()
    out["fail_surface_at_x"] = dict(zip(xs.tolist(), failed, strict=True))
    out["extent_still_clips"] = failed == [-1, -1, stop, stop]
    wide, extent = path.system.surfaces[stop].apertures
    wider = replace(wide, a=10.0 * wide.a, b=10.0 * wide.b)
    out["wide_times_10_rel_l2"] = _field_rel_l2(_with_stop_apertures(path, (wider, extent)), path)
    out["extent_removed_rel_l2"] = _field_rel_l2(_with_stop_apertures(path, (wide,)), path)
    # display only: the side view draws a stop at its widest aperture
    outlines = build_side_view(path.system, path.glass, WL, 3, source=path.source).outlines
    out["side_view_half_width_mm"] = next(o.semi_diameter_mm for o in outlines if o.index == stop)
    return out


def _fan_width(path: PathSystem, row: int) -> float:
    """Width of a three-ray side-view fan on surface ``row``."""
    fan = build_side_view(path.system, path.glass, float(path.source.wl_um), 3, source=path.source).ray_paths
    return float(np.max(np.ptp(fan[:, row], axis=0)))


def fan_width_by_hand(h: float, d: float, after: float, radius: float) -> float:
    """Width ``after`` past the anchor of a fan through ±``radius`` across the chief at the anchor, from an emitter at
    height ``h``, ``d`` before it: straight lines in the unfolded (y, z) plane, in plain floats."""
    norm = math.hypot(h, d)
    dy, dz = -h / norm, d / norm
    ends = [h + (sign * radius * dz - h) * (d + after) / (-sign * radius * dy + d) for sign in (-1.0, 1.0)]
    return abs(ends[1] - ends[0])


def check_anchor_beam_size() -> dict[str, Any]:
    """Rule 7's second clause: an anchor stop carries the beam size for the side view's fan. The defect: a point source
    gave none, ``enpd_mm`` None and radius 0, so the fan had no width. Checked against the cone by hand."""
    d, after, h, na = 50.0, 50.0, 1.0, 0.05
    source = BenchSource(PointSource(WL, (0.0, h), 1.0, na), frame_at((0, 0, -d), x=(1, 0, 0)))
    elements = [Mirror((0.0, 0.0, 0.0), (0.0, 1.0, -1.0), None, "M"), Detector((0.0, after, 0.0), (0.0, -1.0, 0.0))]
    path = _checked(build_path_system(elements, source, OFF))
    last = len(path.system.surfaces) - 1
    width = _fan_width(path, last)
    enpd = 2.0 * d * math.tan(math.asin(na))
    by_hand = fan_width_by_hand(h, d, after, FAN_FILL * enpd / 2.0)
    planted = replace(path, system=replace(path.system, enpd_mm=None))
    return {
        "roles": _roles(path),
        "enpd_mm": path.system.enpd_mm,
        "enpd_by_hand_mm": enpd,
        "fan_width_mm": width,
        "fan_width_by_hand_mm": by_hand,
        "error_mm": abs(width - by_hand),
        "planted_back_fan_width_mm": _fan_width(planted, last),
    }


def no_stop_decentred_file() -> LensSystem:
    """A file with no STOP keyword whose SURF 1 decentres; its stop_index is 1."""
    decentre = ((1, 1.5), (2, -0.7), (3, 0.0), (4, 0.0), (5, 0.0), (6, 0.0))
    lens = landscape().surfaces[2]
    return build_system(
        [
            make_surface(0, thickness=OBJECT_TO_STOP_MM),
            make_surface(1, "COORDBRK", parm=decentre, thickness=5.0),
            make_surface(2, curv=lens.curv, thickness=lens.thickness, glass_name=lens.glass_name),
            make_surface(3, thickness=90.0),
            make_surface(4),
        ],
        enpd_mm=6.0,
        wavelengths_um=(WL,),
    )


def check_no_stop_file(session: Session) -> dict[str, Any]:
    """A direct Session aims at SURF 1's frame in ``no_stop_decentred_file``. The defect: rule 7's dummy sat on the
    source axis instead. A file that opens the path now keeps SURF 1 as its stop; behind a removed ``Pass`` the dummy is
    still the rule, and that is the defect planted back. ``measure_families`` runs the same check in every encoding."""
    d = OBJECT_TO_STOP_MM
    system = no_stop_decentred_file()
    source = PointSource(WL, ROW, d, 0.02)
    direct = read_direct(session, system, source)
    bench = BenchSource(replace(source, distance_mm=1.0), frame_at((0, 0, -d), x=(1, 0, 0)))
    path = _checked(whole(system, bench))
    return {
        "roles": _roles(path),
        "stop_row": path.system.stop_index,
        "error_mm": chief_error(path, direct),
        "planted_back_mm": chief_error(with_anchor(system, bench), direct),
        "session_at_surface_1": direct.frames[1, :3, 3].tolist(),
        "bridge_at_surface_1": chief_ray(path).pos[1, 0].tolist(),
    }


def measure_fixed(session: Session) -> dict[str, Any]:
    session.set_grid(SCAN)
    return {
        "rule6_keeps_stop_target": check_rule6_keeps_target(session),
        "anchor_carries_beam_size": check_anchor_beam_size(),
        "no_stop_file_keeps_surf_1": check_no_stop_file(session),
    }


def fixed_controls(fixed: dict[str, Any]) -> list[dict[str, Any]]:
    """Each fix's defect, planted back: the check must see what it replaced."""
    width = fixed["anchor_carries_beam_size"]["planted_back_fan_width_mm"]
    missed = abs(width - fixed["anchor_carries_beam_size"]["fan_width_by_hand_mm"])
    removed = fixed["rule6_keeps_stop_target"]["extent_removed_rel_l2"]
    return [
        _caught("수정을 되돌림: 편심 범위 구경이 stop의 첫 구경", fixed["rule6_keeps_stop_target"]["planted_back_mm"]),
        _control("범위 구경을 뺌: 필드 비교가 잡음", f"rel L2 > {LIMIT_U:g}", f"{removed:.3e}", removed > LIMIT_U),
        _control(
            "수정을 되돌림: anchor에 빔 크기 없음",
            f"손 계산과 > {LIMIT_MM:g} mm",
            f"팬 폭 {width:g} mm",
            missed > LIMIT_MM,
        ),
        _caught(
            "수정을 되돌림: 제거되는 Pass 뒤라 anchor가 stop", fixed["no_stop_file_keeps_surf_1"]["planted_back_mm"]
        ),
    ]


# ---- result ---------------------------------------------------------------------------------------------------------


def _worst(rows: list[dict[str, Any]], *keys: str) -> float:
    """Worst value of ``keys`` over ``rows`` that have them; rejected rows count elsewhere."""
    return max((float(row[key]) for row in rows for key in keys if row.get(key) is not None), default=0.0)


def _rejected(rows: list[dict[str, Any]]) -> int:
    return sum(1 for row in rows if "rejected" in row or "arm_rejected" in row)


def _crit(
    name: str, value: float, case: str, note: str = "", limit: float = LIMIT_MM, unit: str = "mm"
) -> common.Criterion:
    """``value ≤ limit``. ``write_result`` refuses an infinite value, so a mismatch is stored as 1e30."""
    return common.Criterion(name, value if math.isfinite(value) else 1e30, limit, "<=", case, unit, note)


def row_criteria(row: dict[str, Any]) -> list[common.Criterion]:
    """The plan's row and the checks of the same chief that come with it (AC-16's constants, §3.2-7's gap)."""
    case = f"행: {AC16['lens_file']}, (0, 10) mm"
    records = [row[f"{g}_{o}"] for g in ("scan", "fine") for o in ("off", "on")]
    d = row["distortion"]
    tol_height = AC16["tol_distortion_pp"] / 100.0 * AC16["paraxial_image_height_mm"]
    return [
        _crit(
            "주광선 위치: 브리지 vs Session side_view",
            _worst(records, "pos_side_mm"),
            case,
            "전 면, 규칙 6 끔·켬, 64²·256²",
        ),
        _crit("주광선 위치: 브리지 vs Session section_at", _worst(records, "pos_frames_mm"), case, "전 면"),
        _crit("주광선 위치: 브리지 vs 독립 오라클", row["oracle"]["pos_mm"], case, "전 면, 상수 이름 그대로의 비교"),
        _crit("주광선 OPL: 브리지 vs Session", _worst(records, "opl_mm"), case, "행 상한을 OPL에도 적용"),
        _crit("주광선 OPL: 브리지 vs 독립 오라클", row["oracle"]["opl_mm"], case),
        _crit("s 라벨: 브리지 vs Session", _worst(records, "labels_mm", "label_offset_mm"), case),
        _crit("필드 frame 원점 vs chief_ray", _worst(records, "gap_mm"), case, "plan §3.2-7", LIMIT_GAP_MM),
        _crit("측면도 팬 11광선: 브리지 계 vs Session", _worst(records, "fan_mm"), case, "plan 186의 측면도 사용처"),
        _crit(
            "AC-16 상 높이",
            abs(d["image_height_mm"] - AC16["chief_ray_height_mm"]),
            case,
            "AC-16 시험의 허용치",
            tol_height,
        ),
        _crit(
            "AC-16 왜곡", abs(d["distortion_pct"] - AC16["distortion_pct"]), case, "", AC16["tol_distortion_pp"], "%p"
        ),
    ]


_FAMILY_NAMES = {
    "emitter_and_encoding": "5×5 격자·작은·큰 높이, 인코딩 4종",
    "fold_mirror_before_stop": "stop 앞 접힘 거울",
    "pass_before_stop": "stop 앞 Pass",
    "stop_on_a_lens_face": "stop을 렌즈 면으로",
    "decentred_stop_aperture": "편심 stop 구경",
    "no_stop_file": "STOP 없는 파일, SURF 1이 stop",
    "two_stops": "stop 2개, 첫 면 유지",
    "reverse_span": "역방향 구간의 stop",
    "laser_and_plane_wave_on_axis": "레이저·평면파는 축 광선",
}


def family_criteria(
    families: dict[str, list[dict[str, Any]]], sweep: list[dict[str, Any]], scan: dict[str, Any]
) -> list[common.Criterion]:
    """The same limit over rule 7's range, outside the plan's row. Rejections on the fold are ``scan``'s finding."""
    criteria = []
    for name, rows in families.items():
        worst = _worst(rows, "pos_frames_mm", "pos_side_mm", "start_mm")
        criteria.append(
            _crit(
                f"주광선 위치: {_FAMILY_NAMES[name]}",
                worst,
                name,
                f"행 밖 범위, {len(rows)}건, 거부 {_rejected(rows)}건",
            )
        )
    every = [row for rows in families.values() for row in rows]
    other = [row for name, rows in families.items() if name != "fold_mirror_before_stop" for row in rows]
    criteria += [
        _crit("주광선 OPL: 범위 전체", _worst(every, "opl_mm"), "모든 군", f"{len(every)}건"),
        _crit(
            "필드 frame 원점 vs chief_ray: 범위 전체", _worst(every, "gap_mm"), "모든 군", "plan §3.2-7", LIMIT_GAP_MM
        ),
        _crit("독립 오라클: 범위 전체", _worst(every, "oracle_pos_mm", "oracle_opl_mm"), "emitter_and_encoding"),
        _crit("측면도 팬: 범위 전체", _worst(every, "fan_mm"), "emitter_and_encoding"),
        _crit(
            "거부 건수: 접힘 군 밖",
            _rejected(other),
            "접힘 군 제외",
            "접힘 군의 거부는 findings의 조준 주사",
            0.0,
            "건",
        ),
    ]
    loaded = [row for row in sweep if "refused" not in row]
    worst = 0.0
    for row in loaded:
        keys = ["off_mm", "rule6_mm"] + (["side_vs_chief_mm"] if row["powered_before_stop"] == 0 else [])
        worst = max(worst, *(float(row[k]) for k in keys if k in row))
    rejected = sum(1 for row in loaded for key in row if key.endswith("_rejected"))
    criteria.append(
        _crit("주광선 위치: 로드 가능한 사본 전부", worst, f"{len(loaded)}개 파일", f"규칙 6 끔·켬, 거부 {rejected}건")
    )
    criteria.append(_crit("거부 건수: 사본", rejected, f"{len(loaded)}개 파일", "", 0.0, "건"))
    worst_chain = max(t["worst_mm"] for kind in scan.values() for t in kind["aim_chief_ray"].values())
    criteria.append(
        _crit("주광선 위치: 거울 앞 stop, 조준이 답을 낸 경우", worst_chain, "거울 사슬 주사", "펼친 파일과 비교")
    )
    return criteria


def fixed_criteria(fixed: dict[str, Any], slb: dict[str, Any]) -> list[common.Criterion]:
    """The three fixed bridge defects, each a check that has to keep passing. Their controls are ``fixed_controls``."""
    rule6, anchor = fixed["rule6_keeps_stop_target"], fixed["anchor_carries_beam_size"]
    no_stop = fixed["no_stop_file_keeps_surf_1"]
    lens = "합성 LA1131 변형"
    was = "결함을 되돌리면"
    clip = {str(k): v for k, v in rule6["fail_surface_at_x"].items()}
    return [
        _crit(
            "수정 확인: 규칙 6이 stop 조준점을 옮기지 않음",
            rule6["after_mm"],
            lens,
            f"{was} {rule6['planted_back_mm']:.3f} mm",
        ),
        _crit("수정 확인: 같은 경우 필드 frame 원점 vs chief_ray", rule6["gap_mm"], lens, "plan §3.2-7", LIMIT_GAP_MM),
        common.Criterion(
            "수정 확인: 규칙 6이 켜졌고 범위 구경은 여전히 자름",
            rule6["fired"] and rule6["extent_still_clips"],
            True,
            "==",
            lens,
            "",
            f"실패 면 {clip}",
        ),
        _crit(
            "수정 확인: 넓은 중심 구경은 자르지 않음 (10배로 넓혀도 필드 같음)",
            rule6["wide_times_10_rel_l2"],
            lens,
            f"64²·256², 범위 구경을 빼면 {rule6['extent_removed_rel_l2']:.1e}",
            LIMIT_U,
            "rel L2",
        ),
        _crit(
            "수정 확인: anchor 팬 폭 vs 손 계산",
            anchor["error_mm"],
            "stop 없는 경로, 점광원",
            f"폭 {anchor['fan_width_mm']:.3f} mm, {was} {anchor['planted_back_fan_width_mm']:g} mm",
        ),
        _crit(
            "수정 확인: S-L-B A 팔 팬 폭 vs 손 계산",
            abs(slb["fan_width_at_collimator_mm"] - slb["fan_width_by_hand_mm"]),
            "COL 면",
            f"폭 {slb['fan_width_at_collimator_mm']:.3f} mm",
        ),
        _crit(
            "수정 확인: STOP 없는 파일이 SURF 1을 조준",
            no_stop["error_mm"],
            "편심 COORDBRK SURF 1",
            f"{was} {no_stop['planted_back_mm']:.3f} mm",
        ),
    ]


def _failed(table: dict[str, dict[str, Any]]) -> tuple[int, int]:
    """(failed, cases) of one scan table."""
    return sum(t["cases"] - t["ok"] for t in table.values()), sum(t["cases"] for t in table.values())


def _scan_counts(scan: dict[str, Any]) -> dict[str, str]:
    """ "failed/cases" per kind of scan and aim, and per chain, for the result's first screen."""
    out = {}
    for kind, tables in scan.items():
        for aim, table in tables.items():
            failed, cases = _failed(table)
            out[f"{kind}, {aim}"] = f"{failed}/{cases}"
            for chain, row in table.items():
                out[f"{kind}, {aim}, {chain}"] = f"{row['cases'] - row['ok']}/{row['cases']} {row['rejected']}"
    return out


def _notes(
    findings: dict[str, Any],
    fixed: dict[str, Any],
    limits: list[dict[str, Any]],
    sweep: list[dict[str, Any]],
    scan: dict[str, Any] | None,
    reverse: list[dict[str, Any]],
) -> list[str]:
    side = findings["v11_side_view_centre_ray"]
    rule6 = fixed["rule6_keeps_stop_target"]
    anchor = fixed["anchor_carries_beam_size"]
    no_stop = fixed["no_stop_file_keeps_surf_1"]
    j = findings["stop_also_used_by_paraxial_j"]
    blind = findings["row_blind_spot"]
    fold = findings["aim_fails_on_a_plain_v11_session"]
    slb = findings["s_l_b_a_arm"]
    history = "수정된 브리지 결함 (이력: c831c60의 E1h가 찾았고 1a2559f가 고침, 지금은 통과 기준)"
    notes = [
        "행만으로는 stop 유지를 증명하지 못한다: 제거되는 Pass 뒤에 STOP 없는 파일을 두어 anchor를 stop으로 만들어도 "
        f"오차 {blind['error_mm']:.1e} mm다. landscape의 stop이 SURF 1이고 광원 축이 렌즈 축이라 "
        "anchor가 같은 점에 놓인다. 그래서 인코딩·거울·편심·stop 이동 군을 같은 상한으로 함께 쟀다.",
        f"S-L-B A 팔 (계획 장면, 축 위 LED 점): 계획대로의 규칙 7이면 {slb['rule_7_as_planned']}. 조준 잔차 허용치 "
        "1e-9 mm가 이상 렌즈 문턱 1e-12 mm보다 커서다. 브리지의 규칙 7 추가 (축 광선이 stop 중심을 지나면 "
        f"anchor가 stop)로 오늘은 통과한다: {slb['bridge_today']}. 이때 파일의 stop은 stop이 아니고 anchor가 빔 크기를 "
        f"가져 COL 면의 팬 폭이 {slb['fan_width_at_collimator_mm']:.3f} mm다. "
        f"후보 seed는 파일의 stop을 유지한 채 통과한다: {slb['rule_7_as_planned_with_candidate']}.",
        "v1.1 조준 결함 (src 변경 없음, 보고만): aim_chief_ray의 seed는 발광점에서 stop으로 곧장 가는 직선이라 "
        f"stop 앞에 거울이 있으면 답이 있어도 실패한다. 브리지 없는 직접 Session도 같다: {fold['session']}. "
        f"후보 seed를 넣은 같은 Session의 frame 원점: {fold['session_with_candidate']}.",
        f"{history}: 규칙 6이 자기 구경 없는 stop에 넣은 편심 구경이 조준점이 되어 주광선이 "
        f"{rule6['planted_back_mm']:.3f} mm 옮겨졌다. 지금은 {rule6['after_mm']:.1e} mm다. 넓은 중심 구경을 앞에 두는 "
        "수정이고 범위 구경은 여전히 자른다. 합성 LA1131 변형에서 그 구경을 빼서 이번 실행에서 다시 잰 값이고, "
        f"사본에는 해당 파일이 없다. 넓은 구경은 10배로 넓혀도 필드 rel L2 {rule6['wide_times_10_rel_l2']:.1e}라 "
        "물리에 안 보이지만, 측면도는 그 면을 가장 넓은 구경인 "
        f"{rule6['side_view_half_width_mm']:.1f} mm로 그린다 (표시만).",
        f"{history}: stop 없는 경로의 점광원은 enpd_mm가 없어 측면도 팬 폭이 "
        f"{anchor['planted_back_fan_width_mm']:g} mm였다. 지금은 enpd_mm = {anchor['enpd_mm']:.3f}, 폭 "
        f"{anchor['fan_width_mm']:.3f} mm로 손 계산과 {anchor['error_mm']:.1e} mm 안에서 같다.",
        f"{history}: STOP 없는 파일의 SURF 1이 편심이면 Session은 그 면을, dummy는 광원 축을 조준해 "
        f"{no_stop['planted_back_mm']:.3f} mm 어긋났다. 지금은 파일이 경로의 첫 요소이면 SURF 1이 stop이라 "
        f"{no_stop['error_mm']:.1e} mm다. 다른 요소 뒤에서는 계획대로 dummy가 stop이고, 되돌린 값은 그 경우로 쟀다. "
        "사본에는 해당 파일이 없다 (cyl45는 회전뿐이라 수정 전에도 같았다).",
        "v1.1 측면도 결함 (src 변경 없음, 보고만): 점광원 팬은 발광점에서 stop hit로 곧장 향하므로 "
        "stop 앞에 굴절·반사가 있으면 중심 광선이 주광선이 아니다. "
        f"stop이 렌즈 뒷면이면 stop에서 {side['stop_on_back_face_miss_at_stop_mm']:.3f} mm, "
        f"거울이면 {side['fold_mirror_miss_at_stop_mm']:.1f} mm 빗나간다. 레이저 팬은 stop 구경 중심을 조준해 "
        f"편심 구경에서 {side['laser_decentred_aperture_miss_mm']:.3f} mm 어긋난다. 파동 파이프라인의 주광선은 맞다.",
        "계획 186의 'stop 사용처 세 곳'에 led_section.paraxial_j (:400)가 빠졌다. 브리지 계는 첫 면 before가 "
        f"항상 있어 (:395) 그 경로를 잃는다: 직접 J {j['direct_j']}, 브리지 J {j['bridged_j']}. "
        "led_section_iter의 미리보기 안에서만 쓰이는 값이고 (:531) P0 시제품은 부르지 않으므로 지금 영향은 없다. "
        "브리지 계를 그 함수에 넣게 되면 replay로 가는 시간 문제다.",
    ]
    if scan is not None:
        round_failed, round_cases = _failed(scan["round"]["aim_chief_ray"])
        random_failed, random_cases = _failed(scan["random"]["aim_chief_ray"])
        fixed_round = _failed(scan["round"]["seeded_on_axis"])[0]
        fixed_random = _failed(scan["random"]["seeded_on_axis"])[0]
        at_1um = sum(t["failed_at_1um"] for t in scan["round"]["aim_chief_ray"].values())
        notes.insert(
            2,
            f"거울 앞 stop의 점광원 조준 주사: 둥근 수 {round_cases}건 중 {round_failed}건, 무작위 수 {random_cases}건 "
            f"중 {random_failed}건 실패. 실패는 항상 거부이고, 답을 낸 경우는 펼친 파일과 일치한다. 후보 seed "
            "(광원 축에서 시작하는 Newton, 이 스크립트의 monkeypatch)의 실패는 "
            f"각각 {fixed_round}건, {fixed_random}건이다. 축 위 발광점은 브리지의 규칙 7 추가로 빠져 있어도 "
            f"비축 발광점은 남는다: 둥근 수 실패 중 {at_1um}건은 1 µm 비축이고, 거울이 무한 평면인 이 주사에서 부품을 "
            "1 µm 끈 것과 같은 기하다. 파이프라인도 같은 함수를 부르므로 수정 소유는 trace/aiming.py (M1)다.",
        )
    if reverse:
        notes.append(
            f"역방향 곡면의 s 라벨은 손으로 쓴 순방향 파일과 {reverse[0]['labels_mm']:.3f} mm 다르다 (2·sag: "
            "라벨 규칙이 면의 국소 z를 쓴다). 주광선 위치는 같으므로 물리가 아니라 표시 문제이고, "
            "E1f가 s로 비교할 때 볼 값이다."
        )
    if limits:
        cells = [f"h = {r['h_mm']:g} mm: 직접 {r['direct']}, 규칙 6 끔 {r['off']}, 켬 {r['rule6']}" for r in limits]
        notes.append("주광선 존재 범위: " + "; ".join(cells))
    powered = [r["file"] for r in sweep if r.get("powered_before_stop")]
    refused = [r["file"] for r in sweep if "refused" in r]
    if sweep:
        notes.append(f"사본 중 stop 앞에 굴절·반사가 있는 파일: {powered or '없음'}. 로드 거부 (비교 안 함): {refused}")
    return notes


def main() -> None:
    system = landscape()
    quick = common.quick()
    with common.cpu_slots(1):
        session = Session(glass=default_glass())
        try:
            row = measure_row(session, system)
            controls = negative_controls(session, system)
            findings = measure_findings(session, system)
            fixed = measure_fixed(session)
            families = {} if quick else measure_families(session, system)
            sweep = [] if quick else sweep_copies(session)
            limits = [] if quick else range_limits(system)
            scan = None if quick else measure_aim_scan(system)
        finally:
            session.close()
    controls.extend(fixed_controls(fixed))
    criteria = row_criteria(row) + fixed_criteria(fixed, findings["s_l_b_a_arm"])
    if scan is not None:
        criteria.extend(family_criteria(families, sweep, scan))
    passed = all(c.passed for c in criteria) and all(c["ok"] for c in controls)
    failed, cases = (0, 0) if scan is None else _failed(scan["round"]["aim_chief_ray"])
    rule6, anchor = fixed["rule6_keeps_stop_target"], fixed["anchor_carries_beam_size"]
    no_stop = fixed["no_stop_file_keeps_surf_1"]
    summary = (
        f"landscape.zmx (0, 10) mm: 브리지 주광선 vs Session {criteria[0].value:.1e} mm, 오라클 "
        f"{row['oracle']['pos_mm']:.1e} mm (상한 {LIMIT_MM:g}). 브리지 결함 3건 수정 확인: "
        f"조준 {rule6['planted_back_mm']:.3f}→{rule6['after_mm']:.1e} mm, "
        f"팬 폭 {anchor['planted_back_fan_width_mm']:g}→{anchor['fan_width_mm']:.2f} mm, "
        f"STOP 없는 파일 {no_stop['planted_back_mm']:.3f}→{no_stop['error_mm']:.1e} mm. "
        f"행 밖 보고: stop 앞 거울에서 v1.1 조준이 비축 점광원 둥근 수 {failed}/{cases}건 실패."
    )
    common.write_result(
        "E1h",
        "합격" if passed else "사용자 보고",
        summary,
        criteria,
        negative_controls=controls,
        checked_range={
            "emitter_mm": {
                "small": [list(p) for p in SMALL_AND_LARGE[:2]],
                "mid": list(ROW),
                "grid": list(AC16["object_heights_mm"]),
                "large": [list(p) for p in SMALL_AND_LARGE[3:]],
                "beyond": list(BEYOND),
            },
            "encodings": ["lens_axis", "emitter_axis", "to_stop_axis", "general_pose"],
            "stop_surface": [1, 2, 3],
            "stop_aperture_decentre_mm": [[0.0, 0.0], list(DECENTRE)],
            "no_stop_files": ["플래그 지운 landscape", "플래그 지운 편심 구경", "편심 COORDBRK SURF 1"],
            "before_stop": [
                "없음",
                "거울 1~3장",
                "Pass (제거)",
                "Pass (구경)",
                "역방향 유리면 2개",
                "이상 렌즈 + 거울 5장",
            ],
            "stops_on_path": [0, 1, 2],
            "extent_apertures": [False, True],
            "sources": ["point", "laser", "plane wave"],
            "grid_n": [SCAN.n, FINE.n],
            "chain_legs_mm": list(CHAIN_LEGS),
            "chain_random_draws": RANDOM_DRAWS,
            "not_checked": [
                "LED (브리지가 받지 않음, E2 emitter_input)",
                "PARAXIAL 면의 stop",
                "COORDBRK가 낀 역방향 구간",
                "p0-e1g 패치",
            ],
        },
        params={
            "row": row,
            "findings": findings,
            "fixed_bridge_defects": fixed,
            "lambda_um": WL,
            "object_to_stop_mm": OBJECT_TO_STOP_MM,
            "limit_mm": LIMIT_MM,
            "range_limits": limits,
            "aim_scan_failed_of_cases": {} if scan is None else _scan_counts(scan),
        },
        notes_ko=_notes(findings, fixed, limits, sweep, scan, families.get("reverse_span", [])),
    )
    common.write_detail("E1h", {"families": families, "sweep": sweep, "aim_scan": scan})
    for c in criteria:
        print(f"{'ok  ' if c.passed else 'FAIL'} {c.name} [{c.case}]: {c.value:.3e} (limit {c.limit:g}) {c.note}")
    for c in controls:
        print(f"{'ok  ' if c['ok'] else 'FAIL'} control {c['name']}: {c['observed']}")
    print(f"verdict {'합격' if passed else '사용자 보고'}; {common.result_path('E1h')}")


if __name__ == "__main__":
    main()
