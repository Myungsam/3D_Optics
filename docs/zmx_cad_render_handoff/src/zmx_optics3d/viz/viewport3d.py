"""PyVista 3D 뷰포트: 씬 face 메시·광선·가우시안 빔 튜브 (메인 스레드 전용, 플랜 §4).

- face 메시는 face 로컬 좌표로 한 번 만들고, 자세가 바뀌면 액터 변환 행렬(face_to_global)만 갱신한다.
  compile_scene이 기하 배열을 재사용하면(같은 PackedGeometry 객체) 메시를 다시 만들지 않으므로
  드래그 중에도 갱신이 가볍다.
- 광선은 EventLog 행으로 만든 폴리라인이고, 이탈 광선은 `escape_fn(위치, 방향)`(v1.1: 씬 경계 상자까지) 또는
  escape_length만큼 연장한다. 표시 상한(`max_rays`)은 **전체** 광선에 먼저 적용하고, 광원별(`source_of_ray`) 액터로
  나눠 `LASER_PALETTE` 색으로 그린다. 기구물 흡수 메시에서 끝난 광선(AC-10 (a))은 다른 색의 별도 액터로 그린다.
- 초점 마커(AC-10 (c))는 근축 상점(scene/paraxial.coaxial_image)에 놓는 작은 구다.
- 빔 튜브는 BeamLog의 복소 Q를 구간마다 샘플링해 반경을 준 튜브다. 꼬리는 `tail_mm`이고 0이면 끝점에서 멈춘다.
  설계 가지마다 튜브 하나(`set_beam_groups`, v1.1 한 체계): 색 = 광원 팔레트, 불투명도 = 가지 파워(`analysis.beam_display`).
- STEP 몸체(v0.7 §3.7, AC-10 일부)는 정밀 메시를 몸체 로컬(STEP 파일 좌표)로 한 번 만들고 항목 자세 ∘
  step_transform 행렬만 갱신한다. 같은 StepBody 객체면 메시를 다시 만들지 않는다. 셀 데이터 "solid"·"triangle"이
  면 클릭 보정(§3.5)의 피킹 결과를 몸체·삼각형 번호로 되돌린다.
- 축 화살표(v0.19 §1.3): 광학 사양 축 틀을 STEP 좌표로 그리고(노란 +z 화살표, 빨간 +x·초록 +y 눈금, 측면 원판, 곡률 중심·초점 점,
  OAP 조리개 중심·초점·초점 쪽, 파장판·편광자 각 선) 항목 전역 행렬(pose · step_transform)을 단다. 수준이 low거나 재확인이 필요하면 주황
- 관측면(v0.20 §1.5): 라인 레이저 팬 시트(`set_line_sheets`), 관측면 사각형(`set_observations`). 가지 튜브는
  v1.1부터 관측면과 무관하게 `set_beam_groups`가 그린다.
- VTK 객체는 메인 스레드에서만 다룬다. 계산 결과는 numpy 배열(EventLog·BeamLog)로만 받는다.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pyvista as pv

from zmx_optics3d.geometry.apertures import APERTURE_CIRCULAR, APERTURE_RECT
from zmx_optics3d.geometry.faces import (
    FACE_BICONIC,
    FACE_CYLINDER,
    FACE_MESH,
    FACE_ODD_ASPHERE,
    FACE_SAG,
    FACE_TOROID,
    biconic_eval,
    odd_sag,
    sag_eval,
    toroid_eval,
)
from zmx_optics3d.geometry.mesh_body import StepBody
from zmx_optics3d.scene.compile import P_APERTURE, PackedScene
from zmx_optics3d.scene.component import (
    INTERACT_ABSORB,
    INTERACT_DETECT_ABSORB,
    INTERACT_DETECT_TRANSMIT,
    INTERACT_REFLECT,
    INTERACT_REFRACT,
    INTERACT_SPLIT,
)
from zmx_optics3d.trace.eventlog import EVENT_ABSORB, EVENT_ESCAPE, EVENT_LAUNCH, FACE_EVENTS, BeamLog, EventLog
from zmx_optics3d.trace.gaussian import beam_radii, propagate_q

FACE_STYLE = {
    INTERACT_REFRACT: {"color": "#7fb2e5", "opacity": 0.35},
    INTERACT_REFLECT: {"color": "#c0c4c8", "opacity": 0.9},
    INTERACT_ABSORB: {"color": "#3a3f44", "opacity": 0.9},
    INTERACT_DETECT_ABSORB: {"color": "#2e9e5b", "opacity": 0.85},
    INTERACT_DETECT_TRANSMIT: {"color": "#7ad39a", "opacity": 0.35},
    INTERACT_SPLIT: {"color": "#d4a72c", "opacity": 0.6},
}
RAY_COLOR = "#d62728"
BLOCKED_RAY_COLOR = "#7b3fb8"  # 기구물에 막힌 광선
FOCUS_COLOR = "#00a0b0"
FOCUS_RADIUS_MM = 0.3
BEAM_COLOR = "#f2a900"
# v1.1 광원 팔레트 — 광원 번호(`analysis.beam_paths.palette_index_for`) mod 6. 7번째 광원부터 색이 겹친다
LASER_PALETTE = ("#f2a900", "#1f9ad6", "#2ca02c", "#d62728", "#17becf", "#8c564b")  # 5번째는 청록 — 차단 광선 보라(BLOCKED_RAY_COLOR)와 구별
OVERLAP_COLOR = "#ff0000"  # v0.18: 겹친 채 놓은 몸체의 윤곽
OVERLAP_LINE_WIDTH = 3
BRANCH_BEAM_COLOR = "#ff6f00"  # v0.20 파동 가지 튜브
SHEET_COLOR = "#e45756"  # 라인 레이저 팬 시트
OBSERVATION_COLOR = "#4c78a8"  # 관측면 사각형
BODY_STYLE = {
    "mechanical": {"color": "#45494f", "opacity": 1.0, "specular": 0.4},
    "optical": {"color": "#a9cbe8", "opacity": 0.3},
}
AXIS_COLOR = "#f2c500"  # v0.19 축 화살표
AXIS_WARN_COLOR = "#ff8c00"  # 수준 low·재확인 필요
AXIS_X_COLOR = "#d62728"
AXIS_Y_COLOR = "#2ca02c"
AXIS_MARK_COLOR = "#1f77b4"
AXIS_LENGTH_MM = 20.0
DEFAULT_MAX_RAYS = 400
DEFAULT_ESCAPE_LENGTH = 20.0


def _circle_grid(params: np.ndarray, n_radial: int, n_azimuth: int):
    """원형 조리개 격자 (x, y). 명시 반경(이심 조리개가 쓴다)이 있으면 그걸, 없으면 면의 r_max를 쓴다."""
    radius = params[P_APERTURE + 1] if params[P_APERTURE + 1] > 0.0 else params[10]
    r, phi = np.meshgrid(
        np.linspace(0.0, radius, n_radial), np.linspace(0.0, 2.0 * math.pi, n_azimuth), indexing="ij"
    )
    return params[P_APERTURE + 3] + r * np.cos(phi), params[P_APERTURE + 4] + r * np.sin(phi)


def _box_grid(params: np.ndarray, n_radial: int):
    """사각·타원 조리개의 반축 상자 격자 (x, y)."""
    u = np.linspace(-params[P_APERTURE + 1], params[P_APERTURE + 1], n_radial)
    v = np.linspace(-params[P_APERTURE + 2], params[P_APERTURE + 2], n_radial)
    x, y = np.meshgrid(u, v, indexing="ij")
    return x + params[P_APERTURE + 3], y + params[P_APERTURE + 4]


def local_face_mesh(
    kind: int, params: np.ndarray, n_radial: int = 24, n_azimuth: int = 72, mesh_tri: np.ndarray | None = None
) -> pv.StructuredGrid | pv.PolyData:
    """face 로컬 좌표의 곡면 격자. 조리개가 이심돼 있으면 격자도 함께 옮긴다.

    흡수 메시(`FACE_MESH`)는 격자가 아니라 삼각형 그대로다 — `mesh_tri`(PackedGeometry.mesh_tri)에서
    params의 [tri0, n_tri] 구간을 잘라 쓴다.
    """
    if kind == FACE_MESH:
        tri0, count = int(params[0]), int(params[1])
        points = np.ascontiguousarray(mesh_tri[tri0 : tri0 + count].reshape(-1, 3))
        cells = np.column_stack([np.full(count, 3), np.arange(3 * count).reshape(-1, 3)])
        return pv.PolyData(points, faces=cells.ravel())
    if kind == FACE_SAG:
        coeffs = np.ascontiguousarray(params[2:10])
        x, y = _box_grid(params, n_radial) if params[P_APERTURE] == APERTURE_RECT else _circle_grid(params, n_radial, n_azimuth)
        z = np.array([[sag_eval(float(a), float(b), params[0], params[1], coeffs)[1] for a, b in zip(row_x, row_y)] for row_x, row_y in zip(x, y)])
        return pv.StructuredGrid(x, y, z)
    if kind == FACE_TOROID:  # 회전대칭이 아니라 바이코닉과 같은 격자를 쓴다
        circular = params[P_APERTURE] == APERTURE_CIRCULAR
        x, y = _circle_grid(params, n_radial, n_azimuth) if circular else _box_grid(params, n_radial)
        z = np.array(
            [
                [toroid_eval(float(a), float(b), params[0], params[1], params[2])[1] for a, b in zip(row_x, row_y)]
                for row_x, row_y in zip(x, y)
            ]
        )
        return pv.StructuredGrid(x, y, z)
    if kind == FACE_ODD_ASPHERE:  # 회전대칭이라 SAG와 같은 격자를 쓰고 평가기만 다르다
        coeffs = np.ascontiguousarray(params[2:10])
        x, y = _box_grid(params, n_radial) if params[P_APERTURE] == APERTURE_RECT else _circle_grid(params, n_radial, n_azimuth)
        z = np.array(
            [
                [odd_sag(float(a), float(b), params[0], params[1], coeffs)[1] for a, b in zip(row_x, row_y)]
                for row_x, row_y in zip(x, y)
            ]
        )
        return pv.StructuredGrid(x, y, z)
    if kind == FACE_BICONIC:
        # 사각·타원 조리개는 반축 상자를 격자로 훑는다
        circular = params[P_APERTURE] == APERTURE_CIRCULAR
        x, y = _circle_grid(params, n_radial, n_azimuth) if circular else _box_grid(params, n_radial)
        z = np.array(
            [
                [biconic_eval(float(a), float(b), params[0], params[1], params[2], params[3])[1] for a, b in zip(row_x, row_y)]
                for row_x, row_y in zip(x, y)
            ]
        )
        return pv.StructuredGrid(x, y, z)
    phi = np.linspace(0.0, 2.0 * math.pi, n_azimuth)
    if kind == FACE_CYLINDER:
        angle, z = np.meshgrid(phi, np.linspace(params[1], params[2], 2), indexing="ij")
        return pv.StructuredGrid(params[0] * np.cos(angle), params[0] * np.sin(angle), z)
    r, angle = np.meshgrid(np.linspace(params[1], params[2], 4), phi, indexing="ij")
    return pv.StructuredGrid(r * np.cos(angle), r * np.sin(angle), np.full_like(r, params[0]))


def blocked_ray_ids(log: EventLog | None, faces) -> np.ndarray:
    """faces(흡수 메시 face 번호들)에서 흡수로 끝난 광선 번호 (오름차순)."""
    faces = np.asarray(tuple(faces), dtype=np.int64)
    if log is None or len(log) == 0 or faces.size == 0:
        return np.zeros(0, dtype=np.int64)
    rows = log.rows
    mask = (rows["event_type"] == EVENT_ABSORB) & np.isin(rows["face_id"], faces)
    return np.unique(rows["ray_id"][mask]).astype(np.int64)


def palette_color(index: int) -> str:
    """광원 팔레트 번호 → 색 (mod 6). 음수(광원 모름)는 RAY_COLOR."""
    return LASER_PALETTE[int(index) % len(LASER_PALETTE)] if index >= 0 else RAY_COLOR


def ray_polylines(
    log: EventLog, max_rays: int = DEFAULT_MAX_RAYS, escape_length: float = DEFAULT_ESCAPE_LENGTH, ray_ids: np.ndarray | None = None,
    escape_fn=None,
) -> pv.PolyData | None:
    """EventLog 행으로 만든 광선 폴리라인 (full·sampled 기록). ray_ids를 주면 그 광선들만 그린다.

    이탈 광선은 `escape_fn(위치, 방향)`이 있으면 그 길이(씬 경계 상자까지), 없으면 escape_length만큼 연장한다."""
    if log is None or len(log) == 0:
        return None
    ray_ids = np.unique(log.rows["ray_id"]) if ray_ids is None else np.asarray(ray_ids)
    if ray_ids.size > max_rays:
        ray_ids = ray_ids[np.linspace(0, ray_ids.size - 1, max_rays).astype(int)]
    points, lines = [], []
    for ray_id in ray_ids:
        rows = log.ray_rows(int(ray_id))
        types = log.rows["event_type"][rows]
        path = [log.rows["pos"][row] for row, kind in zip(rows, types) if kind == EVENT_LAUNCH or kind in FACE_EVENTS]
        if types[-1] == EVENT_ESCAPE:
            last = rows[-1]
            pos, direction = log.rows["pos"][last], log.rows["direction"][last]
            length = escape_length if escape_fn is None else float(escape_fn(pos, direction))
            path.append(pos + length * direction)
        if len(path) < 2:
            continue
        start = sum(len(part) for part in points)
        points.append(np.array(path))
        lines.append([len(path), *range(start, start + len(path))])
    if not points:
        return None
    return pv.PolyData(np.vstack(points), lines=np.concatenate(lines))


def beam_centreline(beamlog: BeamLog, samples_per_segment: int = 12, tail_mm: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """빔 튜브 중심선 표본: (점 (N, 3), 1/e² 반경 (N,)). 구간마다 `samples_per_segment`개, 마지막 행 뒤 꼬리는 `tail_mm`.

    꼬리 0이거나 기구물에 막힌 BeamLog면 끝점 하나만 넣고 멈춘다(12점 퇴화 없음)."""
    points, radii = [], []
    for k in range(len(beamlog)):
        medium = float(beamlog.medium_index[k])
        last = k + 1 == len(beamlog)
        if last and (beamlog.blocked is not None or not tail_mm > 0.0):  # 막혔거나 꼬리 0 — 끝점에서 멈춤
            widths, _ = beam_radii(beamlog.q[k], beamlog.wavelength_um, medium, beamlog.m2)
            points.append(beamlog.position[k])
            radii.append(float(np.max(widths)))
            break
        if not last:
            length = float((beamlog.position[k + 1] - beamlog.position[k]) @ beamlog.direction[k])
        else:
            length = float(tail_mm)
        for s in np.linspace(0.0, length, samples_per_segment):
            widths, _ = beam_radii(propagate_q(beamlog.q[k], float(s)), beamlog.wavelength_um, medium, beamlog.m2)
            points.append(beamlog.position[k] + s * beamlog.direction[k])
            radii.append(float(np.max(widths)))
    return np.array(points, dtype=np.float64).reshape(-1, 3), np.array(radii, dtype=np.float64)


def beam_tube(beamlog: BeamLog, samples_per_segment: int = 12, sides: int = 24, tail_mm: float = 20.0) -> pv.PolyData | None:
    """BeamLog 복소 Q로 반경을 준 빔 튜브(`beam_centreline`). 빔 없이 만든 BeamLog(q가 NaN)면 None.

    마지막 행 뒤 꼬리는 `tail_mm`이다(v1.1: 이탈은 경계 상자까지, 검출·차단·잘림은 0 — 끝점에서 멈춤).
    점이 둘 미만이면(발사 행뿐인데 꼬리 0) None."""
    if beamlog is None or len(beamlog) == 0 or not np.all(np.isfinite(beamlog.q[0])):
        return None
    points, radii = beam_centreline(beamlog, samples_per_segment, tail_mm)
    if len(points) < 2:
        return None
    tube = pv.PolyData(points, lines=np.array([len(points), *range(len(points))]))
    tube["radius"] = radii
    return tube.tube(scalars="radius", absolute=True, n_sides=sides)


def axis_meshes(frame, markers: dict, length: float = AXIS_LENGTH_MM, warn: bool = False) -> list[tuple[str, pv.PolyData, dict]]:
    """축 틀 표시 메시(STEP 좌표): (이름, 메시, 스타일) 목록. `markers`는 `scene.axis_estimate.axis_markers`."""
    origin = np.asarray(frame.origin, dtype=np.float64)
    z = np.asarray(frame.direction, dtype=np.float64)
    z = z / np.linalg.norm(z)
    x = np.asarray(frame.x_ref, dtype=np.float64)
    x = x - (x @ z) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    color = AXIS_WARN_COLOR if warn else AXIS_COLOR
    out = [
        ("arrow", pv.Arrow(start=origin, direction=z, scale=length), {"color": color}),
        ("x_tick", pv.Line(origin, origin + 0.35 * length * x), {"color": AXIS_X_COLOR, "line_width": 3}),
        ("y_tick", pv.Line(origin, origin + 0.35 * length * y), {"color": AXIS_Y_COLOR, "line_width": 3}),
    ]
    if "disc" in markers:
        centre, normal, radius = markers["disc"]
        out.append(("disc", pv.Disc(center=centre, inner=0.0, outer=radius, normal=normal, c_res=36), {"color": color, "opacity": 0.35}))
    for key in ("dot", "aperture_centre", "focus"):
        if key in markers:
            out.append((key, pv.Sphere(radius=0.04 * length, center=markers[key]), {"color": AXIS_COLOR if key == "aperture_centre" else AXIS_MARK_COLOR}))
    if "focus_side" in markers and "aperture_centre" in markers:
        out.append(("focus_side", pv.Arrow(start=markers["aperture_centre"], direction=markers["focus_side"], scale=0.5 * length),
                    {"color": AXIS_MARK_COLOR}))
    if "angle_line" in markers:
        line = np.asarray(markers["angle_line"], dtype=np.float64)
        out.append(("angle_line", pv.Line(origin - 0.5 * length * line, origin + 0.5 * length * line), {"color": AXIS_MARK_COLOR, "line_width": 3}))
    return out


def body_mesh_key(body: StepBody) -> tuple:
    """PolyData 캐시 키: (sha256, 메시 설정 키, lod) — 부품마다 다른 `mesh_settings`·거친/정밀 메시를 섞지 않는다."""
    settings = json.dumps(body.mesh_meta.get("settings"), sort_keys=True)
    return body.sha256, settings, body.lod


def body_polydata(body: StepBody) -> pv.PolyData:
    """StepBody 정밀 메시들을 한 PolyData로 (STEP 파일 좌표). 셀 데이터 "solid"·"triangle" = 몸체·삼각형 번호."""
    points, faces, solid_ids, tri_ids, offset = [], [], [], [], 0
    for index, solid in enumerate(body.solids):
        mesh = solid.mesh_fine
        points.append(np.asarray(mesh.vertices, dtype=np.float64))
        faces.append(np.asarray(mesh.triangles, dtype=np.int64) + offset)
        solid_ids.append(np.full(len(mesh.triangles), index, dtype=np.int32))
        tri_ids.append(np.arange(len(mesh.triangles), dtype=np.int32))
        offset += len(mesh.vertices)
    poly = pv.PolyData.from_regular_faces(np.vstack(points), np.vstack(faces))
    poly.cell_data["solid"] = np.concatenate(solid_ids)
    poly.cell_data["triangle"] = np.concatenate(tri_ids)
    return poly


class SceneView:
    """플로터 하나에 씬·광선·빔을 올리고 갱신한다. 자세만 바뀌면 액터 변환 행렬만 고친다."""

    def __init__(self, plotter, max_rays: int = DEFAULT_MAX_RAYS, escape_length: float = DEFAULT_ESCAPE_LENGTH):
        self.plotter = plotter
        self.max_rays = max_rays
        self.escape_length = escape_length
        self._geometry = None
        self._face_actors: list = []
        self._face_ids: list[int] = []  # face 액터마다 packed face 번호 (흡수 메시는 빠진다)
        self._ray_actors: list = []  # 광원별 자유 광선 액터
        self._blocked_actor = None
        self._focus_actor = None
        self.focus_point: np.ndarray | None = None
        self.last_pick_point: np.ndarray | None = None  # 마지막 pick_body가 맞춘 전역 점
        self._bodies: dict[str, tuple[StepBody, object]] = {}  # 항목 이름 → (몸체, 액터)
        self._overlap_actors: dict[str, tuple[StepBody, object]] = {}  # 겹침 표시 항목 → (윤곽을 만든 몸체, 빨간 윤곽 액터)
        self._body_meshes: dict[tuple, pv.PolyData] = {}  # (sha256, 메시 설정 키, lod) → PolyData (같은 STEP·설정 공유)
        self._axis_actors: dict[str, object] = {}  # 축 화살표 표시 이름 → 액터(v0.19)
        self._branch_actors: list = []  # v1.1 설계 가지 튜브 (묶음 순서대로 평탄하게)
        self._sheet_actors: list = []  # 라인 레이저 팬 시트
        self._observation_actors: dict[str, object] = {}  # 관측면 이름 → 사각형 외곽 액터

    def set_scene(self, packed: PackedScene) -> bool:
        """씬을 반영한다. 기하가 그대로면 변환 행렬만 갱신하고 False, 메시를 다시 만들었으면 True.

        흡수 메시 face(`FACE_MESH`)는 그리지 않는다 — 같은 STEP 몸체를 `set_bodies`의 몸체 액터가 이미 그린다
        (두 번 그리면 z-fighting과 정밀 메시 두 벌의 비용).
        """
        rebuilt = packed.geometry is not self._geometry
        if rebuilt:
            for actor in self._face_actors:
                self.plotter.remove_actor(actor, render=False)
            self._face_actors = []
            self._face_ids = []
            for face in range(packed.face_count):
                kind = int(packed.geometry.face_kind[face])
                if kind == FACE_MESH:
                    continue
                style = FACE_STYLE.get(int(packed.geometry.interaction[face]), FACE_STYLE[INTERACT_ABSORB])
                mesh = local_face_mesh(kind, packed.geometry.face_params[face], mesh_tri=packed.geometry.mesh_tri)
                self._face_actors.append(self.plotter.add_mesh(mesh, smooth_shading=True, render=False, **style))
                self._face_ids.append(face)
            self._geometry = packed.geometry
        for actor, face in zip(self._face_actors, self._face_ids):
            actor.user_matrix = np.array(packed.face_to_global[face], dtype=np.float64)
        return rebuilt

    def set_rays(self, log: EventLog | None, blocked_faces=(), source_of_ray=None, escape_fn=None) -> None:
        """광선을 그린다(None이면 지운다). 표시 상한 `max_rays`는 **전체** 광선에 먼저 적용한다(고른 간격 표본).

        blocked_faces(흡수 메시 face 번호)에서 끝난 광선은 BLOCKED_RAY_COLOR 액터 하나로, 나머지는
        `source_of_ray`(ray_id → 팔레트 번호, `BeamDisplay.source_of_ray`)로 광원마다 `LASER_PALETTE` 색 액터로 그린다.
        `source_of_ray`가 None이면 RAY_COLOR 액터 하나다. 이탈 광선 길이는 `escape_fn(위치, 방향)`(없으면 escape_length).
        """
        for actor in self._ray_actors:
            self.plotter.remove_actor(actor, render=False)
        self._ray_actors = []
        self._blocked_actor = self._replace(self._blocked_actor, None)
        if log is None or len(log) == 0:
            return
        ids = np.unique(log.rows["ray_id"])
        if ids.size > self.max_rays:
            ids = ids[np.linspace(0, ids.size - 1, self.max_rays).astype(int)]
        blocked_all = blocked_ray_ids(log, blocked_faces)
        blocked = np.intersect1d(ids, blocked_all)
        free = np.setdiff1d(ids, blocked_all)
        if source_of_ray is None:
            parts = [(RAY_COLOR, free)]
        else:
            mapping = np.asarray(source_of_ray, dtype=np.int64)
            index = np.full(free.size, -1, dtype=np.int64)
            inside = free < mapping.size
            index[inside] = mapping[free[inside]]
            parts = [(palette_color(value), free[index == value]) for value in np.unique(index)]
        for color, subset in parts:
            mesh = ray_polylines(log, subset.size, self.escape_length, subset, escape_fn) if subset.size else None
            if mesh is not None:
                self._ray_actors.append(self.plotter.add_mesh(mesh, render=False, color=color, line_width=1.5))
        mesh = ray_polylines(log, blocked.size, self.escape_length, blocked, escape_fn) if blocked.size else None
        self._blocked_actor = self._replace(None, mesh, color=BLOCKED_RAY_COLOR, line_width=1.5)

    @property
    def blocked_ray_actor(self):
        return self._blocked_actor

    @property
    def ray_actors(self) -> tuple:
        """광선 액터 전부: 광원별 자유 광선 액터들, 그 뒤에 (있으면) 차단 광선 액터."""
        return tuple(self._ray_actors) + (() if self._blocked_actor is None else (self._blocked_actor,))

    def set_focus(self, point, radius: float = FOCUS_RADIUS_MM) -> None:
        """근축 상점 마커(구). None이면 지운다."""
        self.focus_point = None if point is None else np.array(point, dtype=np.float64)
        mesh = None if point is None else pv.Sphere(radius=radius, center=self.focus_point)
        self._focus_actor = self._replace(self._focus_actor, mesh, color=FOCUS_COLOR)

    @property
    def focus_actor(self):
        return self._focus_actor

    def set_beam_groups(self, groups) -> None:
        """설계 가지마다 빔 튜브 하나 (v1.1, `analysis.beam_display.BeamGroup` 목록). 빈 목록이면 지운다.

        색 = `LASER_PALETTE[묶음 팔레트 번호 mod 6]`, 불투명도 = 항목 opacity, 꼬리 = 항목 tail_mm."""
        for actor in self._branch_actors:
            self.plotter.remove_actor(actor, render=False)
        self._branch_actors = []
        for group in groups:
            color = palette_color(group.palette_index)
            for item in group.items:
                tube = beam_tube(item.log, tail_mm=item.tail_mm)
                if tube is not None:
                    self._branch_actors.append(self.plotter.add_mesh(tube, render=False, color=color, opacity=item.opacity))

    def set_line_sheets(self, sheets) -> None:
        """라인 레이저 팬 시트: (꼭짓점 (3,), 끝점들 (K, 3)) 목록 — 꼭짓점에서 끝점 순서로 잇는 삼각형 부채."""
        for actor in self._sheet_actors:
            self.plotter.remove_actor(actor, render=False)
        self._sheet_actors = []
        for apex, ends in sheets:
            ends = np.asarray(ends, dtype=np.float64)
            if ends.shape[0] < 2:
                continue
            points = np.vstack([np.asarray(apex, dtype=np.float64)[None, :], ends])
            faces = np.concatenate([[3, 0, k, k + 1] for k in range(1, ends.shape[0])])
            self._sheet_actors.append(self.plotter.add_mesh(pv.PolyData(points, faces=faces), render=False, color=SHEET_COLOR,
                                                            opacity=0.25))

    def set_observations(self, planes: dict) -> None:
        """관측면 사각형 외곽: 이름 → (4×4 행렬, 폭, 높이). 없어진 면은 지운다."""
        for name in [n for n in self._observation_actors if n not in planes]:
            self.plotter.remove_actor(self._observation_actors.pop(name), render=False)
        for name, (matrix, width, height) in planes.items():
            corners = np.array([[-0.5 * width, -0.5 * height, 0.0], [0.5 * width, -0.5 * height, 0.0],
                                [0.5 * width, 0.5 * height, 0.0], [-0.5 * width, 0.5 * height, 0.0]])
            outline = pv.PolyData(corners, lines=np.array([5, 0, 1, 2, 3, 0]))
            actor = self._replace(self._observation_actors.get(name), outline, color=OBSERVATION_COLOR, line_width=2)
            actor.user_matrix = np.asarray(matrix, dtype=np.float64)
            self._observation_actors[name] = actor

    @property
    def branch_actors(self) -> tuple:
        return tuple(self._branch_actors)

    @property
    def sheet_actors(self) -> tuple:
        return tuple(self._sheet_actors)

    @property
    def observation_actors(self) -> dict:
        return dict(self._observation_actors)

    def set_bodies(self, entries: dict) -> None:
        """STEP 몸체 액터를 맞춘다. entries: 항목 이름 → (StepBody, 4×4 행렬(STEP → 전역), 종류 "mechanical"|"optical")."""
        for name in [n for n in self._bodies if n not in entries or entries[n][0] is not self._bodies[n][0]]:
            self.plotter.remove_actor(self._bodies.pop(name)[1], render=False)
        for name, (body, matrix, kind) in entries.items():
            if name not in self._bodies:
                key = body_mesh_key(body)
                mesh = self._body_meshes.get(key)
                if mesh is None:
                    mesh = self._body_meshes[key] = body_polydata(body)
                actor = self.plotter.add_mesh(mesh, smooth_shading=False, render=False, name=f"body:{name}", **BODY_STYLE.get(kind, BODY_STYLE["mechanical"]))
                self._bodies[name] = (body, actor)
            self._bodies[name][1].user_matrix = np.asarray(matrix, dtype=np.float64)
        used = {body_mesh_key(body) for body, _ in self._bodies.values()}
        for key in [k for k in self._body_meshes if k[2] == "coarse" and k not in used]:
            del self._body_meshes[key]  # 정밀 메시로 바뀐 거친 메시(쓰는 액터가 없으면) — 다른 것은 v0.17처럼 남긴다

    def set_body_matrix(self, name: str, matrix) -> None:
        self._bodies[name][1].user_matrix = np.asarray(matrix, dtype=np.float64)
        if name in self._overlap_actors:
            self._overlap_actors[name][1].user_matrix = np.asarray(matrix, dtype=np.float64)

    def set_overlap_marks(self, names) -> None:
        """겹친 채 놓은 항목마다 몸체 경계 상자의 빨간 윤곽(몸체 액터와 같은 변환). 목록에 없거나 몸체가 바뀐 항목의 윤곽은 지운다.
        STEP 몸체가 없는 항목(ZMX 렌즈만)은 윤곽이 없다 — 경고 도크 줄이 알린다."""
        names = set(names)
        for name in [n for n, (body, _) in self._overlap_actors.items()
                     if n not in names or n not in self._bodies or self._bodies[n][0] is not body]:
            self.plotter.remove_actor(self._overlap_actors.pop(name)[1], render=False)
        for name in names & set(self._bodies):
            body, actor = self._bodies[name]
            if name not in self._overlap_actors:
                outline = actor.mapper.dataset.outline()
                mark = self.plotter.add_mesh(outline, color=OVERLAP_COLOR, line_width=OVERLAP_LINE_WIDTH, render=False, name=f"overlap:{name}")
                self._overlap_actors[name] = (body, mark)
            self._overlap_actors[name][1].user_matrix = np.asarray(actor.user_matrix, dtype=np.float64)

    def set_axis_arrow(self, frame, markers: dict | None = None, matrix=None, warn: bool = False) -> None:
        """축 화살표를 그린다(하나만). frame이 None이면 지운다. matrix는 STEP → 전역 4×4."""
        for actor in self._axis_actors.values():
            self.plotter.remove_actor(actor, render=False)
        self._axis_actors = {}
        if frame is None:
            return
        for key, mesh, style in axis_meshes(frame, markers or {}, warn=warn):
            self._axis_actors[key] = self.plotter.add_mesh(mesh, render=False, **style)
        self.set_axis_matrix(matrix)

    def set_axis_matrix(self, matrix) -> None:
        if matrix is None:
            return
        for actor in self._axis_actors.values():
            actor.user_matrix = np.asarray(matrix, dtype=np.float64)

    @property
    def axis_actors(self) -> dict:
        return dict(self._axis_actors)

    def overlap_actor(self, name: str):
        entry = self._overlap_actors.get(name)
        return None if entry is None else entry[1]

    def body_actor(self, name: str):
        entry = self._bodies.get(name)
        return None if entry is None else entry[1]

    @property
    def body_names(self) -> tuple[str, ...]:
        return tuple(self._bodies)

    def pick_body(self, x: int, y: int) -> tuple[str, int, int] | None:
        """화면 좌표(픽셀, VTK 규약: 왼쪽 아래 원점) → (항목 이름, 몸체 번호, 정밀 삼각형 번호). 몸체가 없으면 None."""
        import vtk

        picker = vtk.vtkCellPicker()
        picker.SetTolerance(1e-4)
        picker.PickFromListOn()
        for _, actor in self._bodies.values():
            picker.AddPickList(actor)
        if not picker.Pick(x, y, 0, self.plotter.renderer) or picker.GetCellId() < 0:
            return None
        self.last_pick_point = np.array(picker.GetPickPosition(), dtype=np.float64)
        actor = picker.GetActor()
        for name, (_, candidate) in self._bodies.items():
            if candidate is actor:
                mesh = candidate.mapper.dataset
                cell = picker.GetCellId()
                return name, int(mesh.cell_data["solid"][cell]), int(mesh.cell_data["triangle"][cell])
        return None

    def clear(self) -> None:
        self.set_rays(None)
        self.set_beam_groups([])
        self.set_focus(None)
        self.set_bodies({})
        self.set_overlap_marks(())
        self.set_axis_arrow(None)
        self.set_line_sheets(())
        self.set_observations({})
        for actor in self._face_actors:
            self.plotter.remove_actor(actor, render=False)
        self._face_actors = []
        self._face_ids = []
        self._geometry = None

    @property
    def actors(self) -> tuple:
        """(face 액터 튜플, 광선 액터 튜플, 가지 튜브 액터 튜플) — 읽기 전용 조회."""
        return tuple(self._face_actors), self.ray_actors, self.branch_actors

    def _replace(self, actor, mesh, **style):
        if actor is not None:
            self.plotter.remove_actor(actor, render=False)
        return None if mesh is None else self.plotter.add_mesh(mesh, render=False, **style)
