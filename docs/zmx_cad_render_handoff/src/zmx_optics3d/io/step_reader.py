"""STEP 읽기 (v0.7 플랜 §3.1). OCP(cadquery-ocp)를 import하는 **유일한** 모듈이다.

`read_step(path, mesh)`는 OCC 객체가 없는 `StepBody`(`geometry/mesh_body.py`)를 돌려준다.

- 확장자 `.step`·`.stp`(대소문자 무관)만 STEP이다. `.sldprt`는 "CAD 형식 미지원(OCP 불가)"으로 거부한다
- 길이 단위는 OCC 기본 변환(세션 단위 mm)을 따른다. 파일 단위 이름은 `FileUnits`로 읽어
  `StepBody.unit_scale`(파일 단위 1 = 몇 mm)에 기록한다 — 인치 파일이면 25.4
- **삼각화 = δ_lin + δ_ang + 몸체별 삼각형 예산**. 예산을 넘으면 단계 k마다 (δ_lin×4^k,
  min(δ_ang×2^k, 0.5))로 **함께** 키운다(M0: δ_lin만 키우면 PH50_M 멈춤나사가 2812 s). 시작 단계는
  값싼 두 탐침 단계의 삼각형 수 비로 외삽해 고른다(`scripts/m0_triangle_table.py`에서 이식).
  실제로 쓴 δ_lin·δ_ang·단계를 `mesh_meta`에 기록한다
- 메시는 면별 삼각화를 모아 공유 정점을 병합하고(거리 `MERGE_TOL_MM` 안), 역방향 면은 감김을 뒤집어
  바깥 방향으로 맞춘다. `tri_face`로 삼각형 → B-rep 면 번호를 남긴다
- **얇은 조각(sliver)**: 면마다 UV 표본에서 재료 안쪽으로 정확한 B-rep 광선을 쏘아 마주 보는 면까지
  거리가 `SLIVER_MM` 미만이면 기록한다. 나사산 끝(run-out) 같은 조각이라 차단 사유가 아니고
  가져오기 리포트의 INFO다(`import_problems`)
- **메시 캐시**: `<cache_dir>/<sha256>-<MeshSettings.key()>.npz`(pickle 없음). sha256은 **지연 계산** —
  `<cache_dir>/index.json`의 (경로, mtime_ns, size)가 같으면 해시를 생략한다
- **거친 메시 먼저** (v0.18): 삼각화는 거친 단계(`coarse_pass`: 모든 몸체의 거친 메시 + B-rep 면 기록)와 정밀 단계
  (`fine_pass`: 정밀 메시 + 얇은 벽)로 나뉜다 — 한 번에 부른 `read_step`과 배열이 같다. 메시 자식(`app/mesh_child.py`)은 거친
  단계 뒤 **거친 캐시** `<sha256>-c<거친 수준 키>-v<CACHE_VERSION>.coarse.npz`(압축 없음, 거친 수준에만 매인다)를 먼저 쓴다.
  `read_step_coarse`가 그것을 잠정 몸체(`StepBody.lod == "coarse"`)로 읽는다
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
import warnings
import zipfile
from pathlib import Path

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_SurfaceType
from OCP.GProp import GProp_GProps
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Pnt2d, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.OCP.collections import Sequence_TCollection_AsciiString
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_ON, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from scipy.spatial import cKDTree

from zmx_optics3d.geometry.mesh_body import MeshLevel, MeshSettings, StepBody, StepFace, StepSolid
from zmx_optics3d.geometry.solids import TriangleMesh

STEP_SUFFIXES = (".step", ".stp")
UNSUPPORTED_CAD_SUFFIXES = {".sldprt": "CAD 형식 미지원(OCP 불가)"}
CACHE_VERSION = 1

LADDER_LIN = 4.0  # 한 단계마다 δ_lin ×4
LADDER_ANG = 2.0  # 한 단계마다 δ_ang ×2 (상한 ANG_CAP)
ANG_CAP = 0.5
PROBE_STEP = 3  # 예측용 탐침 단계
MAX_STEP = 12

MERGE_TOL_MM = 1e-7  # 면 사이 공유 정점 병합 거리
MAX_FACE_SAMPLES = 256  # StepFace.samples 상한(거친 메시 정점을 고르게 솎는다)
SLIVER_MM = 0.05  # 간섭 부분 스텝(§3.6)보다 얇으면 얇은 조각으로 기록
SLIVER_GRID = 4  # 면마다 UV 표본 SLIVER_GRID×SLIVER_GRID
SLIVER_LISTED = 3  # 몸체마다 기록하는 가장 얇은 표본 수
_RAY_T_MIN = 1e-4

_KIND = {
    GeomAbs_SurfaceType.GeomAbs_Plane: "plane",
    GeomAbs_SurfaceType.GeomAbs_Cylinder: "cylinder",
    GeomAbs_SurfaceType.GeomAbs_Sphere: "sphere",
    GeomAbs_SurfaceType.GeomAbs_Cone: "cone",
    GeomAbs_SurfaceType.GeomAbs_Torus: "torus",
    GeomAbs_SurfaceType.GeomAbs_BSplineSurface: "bspline",
    GeomAbs_SurfaceType.GeomAbs_BezierSurface: "bspline",
}
_UNIT_MM = {
    "millimetre": 1.0,
    "millimeter": 1.0,
    "mm": 1.0,
    "metre": 1000.0,
    "meter": 1000.0,
    "m": 1000.0,
    "centimetre": 10.0,
    "centimeter": 10.0,
    "cm": 10.0,
    "micrometre": 1e-3,
    "micrometer": 1e-3,
    "inch": 25.4,
    "in": 25.4,
    "foot": 304.8,
    "ft": 304.8,
}


class StepReadError(RuntimeError):
    """STEP 파일을 읽거나 변환하지 못했다."""


class UnsupportedCadFormat(StepReadError):
    """STEP이 아닌 CAD 형식(예: SolidWorks .sldprt)."""


class StepCacheWarning(UserWarning):
    """sha256 색인·메시 캐시 읽기·쓰기 실패 — 캐시를 무시하고 계속한다(가져오기를 막지 않는다)."""


def is_step_file(path) -> bool:
    return Path(path).suffix.lower() in STEP_SUFFIXES


def unsupported_reason(path) -> str | None:
    """목록에 표시만 하고 가져오기를 거부할 CAD 형식이면 그 사유."""
    return UNSUPPORTED_CAD_SUFFIXES.get(Path(path).suffix.lower())


def mesh_settings_from(settings_mesh) -> MeshSettings:
    """`io.settings.MeshSettings`(설정 파일) → `geometry.mesh_body.MeshSettings`."""

    def level(src) -> MeshLevel:
        return MeshLevel(src.linear_deflection_mm, src.angular_deflection_rad, src.triangle_budget)

    return MeshSettings(level(settings_mesh.fine), level(settings_mesh.coarse))


# --- 지연 sha256 ---------------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _index_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _read_index(cache_dir: Path) -> dict:
    try:
        data = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) and data.get("version") == CACHE_VERSION else {}


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def lazy_sha256(path, cache_dir=None) -> str:
    """파일 sha256. `cache_dir`의 색인에서 (경로, mtime_ns, size)가 같으면 다시 해시하지 않는다.

    색인은 순전히 최적화라 쓰기 실패(Windows에서 다른 프로세스가 잠금 등)는 sha256 계산 자체를
    막지 않는다 — 경고만 내고 다음에 다시 계산한다.
    """
    path = Path(path)
    if cache_dir is None:
        return _sha256_file(path)
    cache_dir = Path(cache_dir)
    stat = path.stat()
    index = _read_index(cache_dir)
    files = index.get("files", {})
    key = _index_key(path)
    entry = files.get(key)
    if entry and entry.get("mtime_ns") == stat.st_mtime_ns and entry.get("size") == stat.st_size:
        return entry["sha256"]
    sha = _sha256_file(path)
    files[key] = {"mtime_ns": stat.st_mtime_ns, "size": stat.st_size, "sha256": sha}
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(cache_dir / "index.json", {"version": CACHE_VERSION, "files": files})
    except OSError as exc:
        warnings.warn(f"sha256 색인을 쓰지 못했습니다(다음에도 다시 계산함): {exc!r}", StepCacheWarning, stacklevel=2)
    return sha


# --- OCC → 배열 ----------------------------------------------------------------------------------


def _iterate(shape, kind):
    explorer = TopExp_Explorer(shape, kind)
    while explorer.More():
        yield explorer.Current()
        explorer.Next()


def _faces(solid) -> list:
    return [TopoDS.Face(face) for face in _iterate(solid, TopAbs_FACE)]


def _load_shape(path: Path):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise StepReadError(f"STEP 읽기 실패: {path}")
    if reader.TransferRoots() < 1:
        raise StepReadError(f"STEP에 변환할 형상이 없다: {path}")
    lengths, angles, solid_angles = (Sequence_TCollection_AsciiString() for _ in range(3))
    reader.FileUnits(lengths, angles, solid_angles)
    names = [lengths.Value(i).ToCString() for i in range(1, lengths.Length() + 1)]
    return reader.OneShape(), names


def _unit_scale(names: list[str]) -> float:
    """파일 단위 → mm 배율. 하나로 정해지면 그 값, 이름이 없으면(OCC 기본 mm) 1.0.

    이름이 있는데도 모르거나 섞였으면(드묾) **NaN을 만들지 않고** mm(1.0)으로 본다 — 좌표는 이미
    OCC 세션 단위(mm)로 읽혔으니 안전한 기본값이다. `_unit_ambiguous`가 이 경우를 알려줘
    `import_problems`가 INFO 대신 WARNING을 낸다.
    """
    scales = {_UNIT_MM.get(name.strip().lower()) for name in names}
    scales.discard(None)
    return scales.pop() if len(scales) == 1 else 1.0


def _unit_ambiguous(names: list[str]) -> bool:
    """단위 이름이 있는데도 하나로 정해지지 않았으면(모르거나 섞였으면) True."""
    scales = {_UNIT_MM.get(name.strip().lower()) for name in names}
    scales.discard(None)
    return bool(names) and len(scales) != 1


def _ladder(level: MeshLevel, step: int) -> tuple[float, float]:
    return (
        level.linear_deflection_mm * LADDER_LIN**step,
        min(level.angular_deflection_rad * LADDER_ANG**step, max(ANG_CAP, level.angular_deflection_rad)),
    )


def _triangle_count(faces) -> int:
    total = 0
    for face in faces:
        triangulation = BRep_Tool.Triangulation_s(face, TopLoc_Location())
        if triangulation is not None:
            total += triangulation.NbTriangles()
    return total


def _mesh_at(solid, faces, linear: float, angular: float) -> int:
    BRepTools.Clean_s(solid)
    BRepMesh_IncrementalMesh(solid, linear, False, angular, True)
    return _triangle_count(faces)


def _mesh_within_budget(solid, faces, level: MeshLevel) -> dict:
    """몸체를 예산 안에 드는 가장 정밀한 단계로 삼각화하고 {δ_lin, δ_ang, step, triangles}를 돌려준다.

    탐침 두 단계(PROBE_STEP, 그 바로 아래)의 삼각형 수 비 r(단계당 증가율, [1, 8]로 제한)로 외삽해
    실패할 게 뻔한 느린 정밀 시도를 건너뛴다. 끝나면 몸체에 남은 삼각화가 고른 단계의 것이다.
    """
    counts = {PROBE_STEP: _mesh_at(solid, faces, *_ladder(level, PROBE_STEP))}
    counts[PROBE_STEP - 1] = _mesh_at(solid, faces, *_ladder(level, PROBE_STEP - 1))
    rate = min(max(counts[PROBE_STEP - 1] / max(counts[PROBE_STEP], 1), 1.0), 8.0)
    step = 0
    while step < PROBE_STEP and counts[PROBE_STEP - 1] * rate ** (PROBE_STEP - 1 - step) > level.triangle_budget:
        step += 1
    while True:
        linear, angular = _ladder(level, step)
        count = counts[step] if step in counts else _mesh_at(solid, faces, linear, angular)
        if count <= level.triangle_budget or step >= MAX_STEP:
            if step in counts:
                _mesh_at(solid, faces, linear, angular)
            return {
                "linear_deflection_mm": float(linear),
                "angular_deflection_rad": float(angular),
                "step": int(step),
                "triangles": int(count),
            }
        step += 1


def _collect_mesh(faces) -> tuple[TriangleMesh, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """현재 삼각화 → (병합된 메시, tri_face, 면별 (정점, 바깥으로 감긴 삼각형))."""
    vertex_blocks, triangle_blocks, owner_blocks, face_nodes = [], [], [], []
    offset = 0
    for index, face in enumerate(faces):
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if triangulation is None or triangulation.NbTriangles() == 0:
            face_nodes.append((np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)))
            continue
        transform = location.Transformation()
        nodes = np.empty((triangulation.NbNodes(), 3))
        for i in range(triangulation.NbNodes()):
            point = triangulation.Node(i + 1).Transformed(transform)
            nodes[i] = (point.X(), point.Y(), point.Z())
        tris = np.empty((triangulation.NbTriangles(), 3), dtype=np.int64)
        for i in range(triangulation.NbTriangles()):
            tris[i] = triangulation.Triangle(i + 1).Get()
        tris -= 1
        if face.Orientation() == TopAbs_REVERSED:
            tris = tris[:, [0, 2, 1]]
        vertex_blocks.append(nodes)
        triangle_blocks.append(tris + offset)
        owner_blocks.append(np.full(len(tris), index, dtype=np.int32))
        face_nodes.append((nodes, tris))
        offset += len(nodes)
    if not vertex_blocks:
        return TriangleMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)), np.zeros(0, np.int32), face_nodes
    vertices = np.vstack(vertex_blocks)
    triangles = np.vstack(triangle_blocks)
    owners = np.concatenate(owner_blocks)
    vertices, triangles = _merge_vertices(vertices, triangles)
    keep = (triangles[:, 0] != triangles[:, 1]) & (triangles[:, 1] != triangles[:, 2]) & (triangles[:, 2] != triangles[:, 0])
    return TriangleMesh(vertices, triangles[keep]), owners[keep], face_nodes


def _merge_vertices(vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`MERGE_TOL_MM` 안의 정점을 가장 작은 번호로 합친다(면 경계·이음매)."""
    pairs = cKDTree(vertices).query_pairs(MERGE_TOL_MM, output_type="ndarray")
    parent = np.arange(len(vertices))
    if len(pairs):

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b in pairs:
            ra, rb = root(a), root(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        for i in range(len(parent)):
            parent[i] = root(i)
    used, remap = np.unique(parent, return_inverse=True)
    return vertices[used], remap[triangles]


def _unit(vector) -> tuple[float, float, float]:
    v = np.asarray(vector, dtype=float)
    return tuple(float(x) for x in v / np.linalg.norm(v))


def _xyz(item) -> tuple[float, float, float]:
    return (float(item.X()), float(item.Y()), float(item.Z()))


def _area_normals(nodes: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """삼각형별 (면적 가중 바깥 법선, 무게중심). 감김이 면 방향을 이미 반영한다."""
    v0, v1, v2 = (nodes[tris[:, i]] for i in range(3))
    return np.cross(v1 - v0, v2 - v0), (v0 + v1 + v2) / 3.0


def _axis_sense(nodes, tris, origin, axis) -> float:
    """+1: 바깥 법선이 축에서 멀어진다(외경·보스), −1: 축 쪽(보어·구멍), 0: 삼각화 없음."""
    if len(tris) == 0:
        return 0.0
    normals, centres = _area_normals(nodes, tris)
    radial = centres - origin
    radial -= np.outer(radial @ axis, axis)
    return 1.0 if float(np.einsum("ij,ij->", normals, radial)) >= 0.0 else -1.0


def _face_record(face, nodes: np.ndarray, tris: np.ndarray) -> StepFace:
    adaptor = BRepAdaptor_Surface(face)
    kind = _KIND.get(adaptor.GetType(), "other")
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    area = float(props.Mass())
    params: dict = {}
    if kind == "plane":
        normal = np.array(_xyz(adaptor.Plane().Axis().Direction()))
        if len(tris):
            # 평면 축 방향은 좌표계 손잡이에 따라 바깥쪽이 아닐 수 있어 삼각형 감김으로 부호를 정한다
            normal = normal if float(_area_normals(nodes, tris)[0].sum(axis=0) @ normal) >= 0.0 else -normal
        elif face.Orientation() == TopAbs_REVERSED:
            normal = -normal
        params = {"origin": _xyz(props.CentreOfMass()), "normal": _unit(normal)}
    elif kind == "sphere":
        sphere = adaptor.Sphere()
        params = {"center": _xyz(sphere.Location()), "radius": float(sphere.Radius())}
    elif kind in ("cylinder", "cone"):
        surface = adaptor.Cylinder() if kind == "cylinder" else adaptor.Cone()
        origin = np.array(_xyz(surface.Axis().Location()))
        axis = np.array(_unit(_xyz(surface.Axis().Direction())))
        t = (nodes - origin) @ axis if len(nodes) else np.zeros(1)
        params = {
            "origin": tuple(float(x) for x in origin),
            "axis": tuple(float(x) for x in axis),
            "radius": float(surface.Radius() if kind == "cylinder" else surface.RefRadius()),
            "sense": _axis_sense(nodes, tris, origin, axis),
            "t_range": (float(t.min()), float(t.max())),
        }
        if kind == "cone":
            params["semi_angle"] = float(surface.SemiAngle())
    elif kind == "torus":
        torus = adaptor.Torus()
        origin = np.array(_xyz(torus.Location()))
        axis = np.array(_unit(_xyz(torus.Axis().Direction())))
        params = {
            "center": tuple(float(x) for x in origin),
            "axis": tuple(float(x) for x in axis),
            "major_radius": float(torus.MajorRadius()),
            "minor_radius": float(torus.MinorRadius()),
            "sense": _axis_sense(nodes, tris, origin, axis),
        }
    if len(nodes) > MAX_FACE_SAMPLES:
        nodes = nodes[np.linspace(0, len(nodes) - 1, MAX_FACE_SAMPLES).round().astype(int)]
    return StepFace(kind, params, area, np.ascontiguousarray(nodes, dtype=float))


def _slivers(solid, faces) -> tuple[float, list[dict]]:
    """(마주 보는 면까지 최소 두께, 두께 < SLIVER_MM 표본 중 가장 얇은 것들).

    첫 교점이 출발 면 자신이거나 모서리를 공유하는 이웃 면이면 쐐기(예각 모서리)라 벽으로 치지 않는다
    (`scripts/m0_triangle_table.py`와 같은 규칙, 표본 격자만 성기다).
    """
    index = {hash(face): i for i, face in enumerate(faces)}
    edge_faces: dict[int, set[int]] = {}
    for i, face in enumerate(faces):
        for edge in _iterate(face, TopAbs_EDGE):
            edge_faces.setdefault(hash(edge), set()).add(i)
    neighbours = [set() for _ in faces]
    for members in edge_faces.values():
        for i in members:
            neighbours[i] |= members - {i}
    intersector = IntCurvesFace_ShapeIntersector()
    intersector.Load(solid, 1e-7)
    walls = []
    for i, face in enumerate(faces):
        umin, umax, vmin, vmax = BRepTools.UVBounds_s(face)
        prop = BRepGProp_Face(face)
        for a in range(SLIVER_GRID):
            u = umin + (a + 0.5) / SLIVER_GRID * (umax - umin)
            for b in range(SLIVER_GRID):
                v = vmin + (b + 0.5) / SLIVER_GRID * (vmax - vmin)
                if BRepClass_FaceClassifier(face, gp_Pnt2d(u, v), 1e-7).State() not in (TopAbs_IN, TopAbs_ON):
                    continue
                point, normal = gp_Pnt(), gp_Vec()
                prop.Normal(u, v, point, normal)
                if normal.Magnitude() < 1e-12:
                    continue
                intersector.Perform(gp_Lin(point, gp_Dir(-normal.X(), -normal.Y(), -normal.Z())), _RAY_T_MIN, 1e4)
                if not intersector.IsDone() or intersector.NbPnt() == 0:
                    continue
                k = min(range(1, intersector.NbPnt() + 1), key=intersector.WParameter)
                hit = index.get(hash(intersector.Face(k)))
                if hit == i or hit in neighbours[i]:
                    continue
                walls.append({"t_mm": float(intersector.WParameter(k)), "face": i, "hit_face": hit, "point": _xyz(point)})
    if not walls:
        return math.nan, []
    walls.sort(key=lambda s: (s["t_mm"], s["face"]))
    return walls[0]["t_mm"], [s for s in walls if s["t_mm"] < SLIVER_MM][:SLIVER_LISTED]


def coarse_pass(shape, mesh: MeshSettings) -> list[tuple]:
    """모든 몸체의 거친 메시와 B-rep 면 기록: 몸체마다 (solid, faces, 거친 기록, 거친 메시, tri_face_coarse, 면 기록)."""
    out = []
    for solid in list(_iterate(shape, TopAbs_SOLID)) or [shape]:
        faces = _faces(solid)
        coarse_meta = _mesh_within_budget(solid, faces, mesh.coarse)
        mesh_coarse, tri_face_coarse, coarse_meshes = _collect_mesh(faces)
        records = tuple(_face_record(face, *mesh) for face, mesh in zip(faces, coarse_meshes))
        out.append((solid, faces, coarse_meta, mesh_coarse, tri_face_coarse, records))
    return out


def fine_pass(coarse, mesh: MeshSettings, check_walls: bool) -> tuple[list[StepSolid], list[dict], list[dict]]:
    """`coarse_pass` 결과에 몸체마다 정밀 메시(+ 얇은 벽)를 더한다. 몸체마다 정밀 삼각화 직후에 모으므로 공유 TShape도 단일 경로와 같다."""
    out, solid_meta, slivers = [], [], []
    for number, (solid, faces, coarse_meta, mesh_coarse, tri_face_coarse, records) in enumerate(coarse):
        fine_meta = _mesh_within_budget(solid, faces, mesh.fine)
        mesh_fine, tri_face, _ = _collect_mesh(faces)
        meta = {"fine": fine_meta, "coarse": coarse_meta, "faces": len(faces)}
        if check_walls:
            min_wall, thin = _slivers(solid, faces)
            meta["min_wall_mm"] = None if math.isnan(min_wall) else min_wall
            slivers.extend({"solid": number, **s} for s in thin)
        out.append(StepSolid(mesh_fine, mesh_coarse, records, tri_face, tri_face_coarse))
        solid_meta.append(meta)
    return out, solid_meta, slivers


def _convert(shape, mesh: MeshSettings, check_walls: bool) -> tuple[list[StepSolid], list[dict], list[dict]]:
    return fine_pass(coarse_pass(shape, mesh), mesh, check_walls)


# --- 캐시 ----------------------------------------------------------------------------------------


def _cache_file(cache_dir: Path, sha: str, mesh: MeshSettings) -> Path:
    return cache_dir / f"{sha}-{mesh.key()}.npz"


def coarse_cache_file(cache_dir, sha: str, mesh: MeshSettings) -> Path:
    """거친 캐시 경로 — 거친 수준에만 매여 정밀 설정을 바꿔도 다시 쓴다."""
    level = json.dumps(mesh.as_dict()["coarse"], sort_keys=True, separators=(",", ":"))
    return Path(cache_dir) / f"{sha}-c{hashlib.sha256(level.encode('utf-8')).hexdigest()[:16]}-v{CACHE_VERSION}.coarse.npz"


def full_cache_file(cache_dir, sha: str, mesh: MeshSettings) -> Path:
    return _cache_file(Path(cache_dir), sha, mesh)


def _write_npz(target: Path, arrays: dict, *, compressed: bool) -> None:
    """임시 파일(`<stem>.<pid>-<uuid>.tmp.npz`) + `os.replace`. 실패는 경고만 하고 이어 간다(`_save_cache` 설명)."""
    tmp = target.with_name(f"{target.stem}.{os.getpid()}-{uuid.uuid4().hex}.tmp.npz")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
        os.replace(tmp, target)
    except OSError as exc:
        warnings.warn(
            f"메시 캐시를 쓰지 못해 캐시 없이 계속합니다: {target.name} ({exc!r})", StepCacheWarning, stacklevel=3
        )
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def save_coarse_cache(target: Path, coarse, unit_names: list[str]) -> None:
    """`coarse_pass` 결과 → 거친 캐시(압축 없음 — 부모가 곧바로 읽는다)."""
    arrays, faces_meta = {}, []
    for s, (_, _, _, mesh_coarse, tri_face_coarse, records) in enumerate(coarse):
        arrays[f"s{s}_v"] = mesh_coarse.vertices
        arrays[f"s{s}_t"] = mesh_coarse.triangles
        arrays[f"s{s}_tri_face"] = tri_face_coarse
        counts = np.array([len(face.samples) for face in records], dtype=np.int64)
        arrays[f"s{s}_sample_counts"] = counts
        arrays[f"s{s}_samples"] = np.vstack([face.samples for face in records]) if counts.sum() else np.zeros((0, 3))
        faces_meta.append([{"kind": f.kind, "params": f.params, "area": f.area} for f in records])
    header = {"version": CACHE_VERSION, "solids": [entry[2] for entry in coarse], "faces": faces_meta, "unit_names": unit_names}
    arrays["header"] = np.array(json.dumps(header, sort_keys=True))
    _write_npz(target, arrays, compressed=False)


def _save_cache(target: Path, solids: list[StepSolid], meta: dict) -> None:
    """메시 캐시를 임시 파일 + `os.replace`로 원자적으로 쓴다.

    캐시는 최적화라 쓰기 실패(Windows에서 다른 프로그램·AV·인덱서가 잠금)는 절대 가져오기를
    막지 않는다 — 경고만 내고 메모리에 있는 결과(이미 삼각화된 solids)는 그대로 쓰인다.
    """
    arrays = {}
    faces_meta = []
    for s, solid in enumerate(solids):
        arrays[f"s{s}_fine_v"] = solid.mesh_fine.vertices
        arrays[f"s{s}_fine_t"] = solid.mesh_fine.triangles
        arrays[f"s{s}_coarse_v"] = solid.mesh_coarse.vertices
        arrays[f"s{s}_coarse_t"] = solid.mesh_coarse.triangles
        arrays[f"s{s}_tri_face"] = solid.tri_face
        arrays[f"s{s}_tri_face_coarse"] = solid.tri_face_coarse
        counts = np.array([len(face.samples) for face in solid.faces], dtype=np.int64)
        arrays[f"s{s}_sample_counts"] = counts
        arrays[f"s{s}_samples"] = (
            np.vstack([face.samples for face in solid.faces]) if counts.sum() else np.zeros((0, 3))
        )
        faces_meta.append([{"kind": f.kind, "params": f.params, "area": f.area} for f in solid.faces])
    header = {"version": CACHE_VERSION, "meta": meta, "faces": faces_meta}
    arrays["header"] = np.array(json.dumps(header, sort_keys=True))
    _write_npz(target, arrays, compressed=True)


def _params_from_json(params: dict) -> dict:
    return {key: tuple(value) if isinstance(value, list) else value for key, value in params.items()}


def _load_cache(target: Path) -> tuple[list[StepSolid], dict] | None:
    """캐시 파일을 읽는다. 손상됐으면(잘린 npz, 빈 파일, 스키마 불일치) 미스로 본다.

    잘못된 캐시 파일을 지워, 다시 삼각화한 결과가 다음 `_save_cache`에서 바로 자리를 대신하게 한다
    (지우기 자체가 실패해도 — Windows 파일 잠금 — `os.replace`가 그 자리를 덮어써 결국 낫는다).
    """
    try:
        with np.load(target, allow_pickle=False) as data:
            header = json.loads(str(data["header"]))
            if header.get("version") != CACHE_VERSION:
                return None
            solids = []
            for s, faces_meta in enumerate(header["faces"]):
                counts = data[f"s{s}_sample_counts"]
                samples = np.split(data[f"s{s}_samples"], np.cumsum(counts)[:-1]) if len(counts) else []
                faces = tuple(
                    StepFace(f["kind"], _params_from_json(f["params"]), f["area"], np.ascontiguousarray(block))
                    for f, block in zip(faces_meta, samples)
                )
                solids.append(
                    StepSolid(
                        TriangleMesh(data[f"s{s}_fine_v"], data[f"s{s}_fine_t"]),
                        TriangleMesh(data[f"s{s}_coarse_v"], data[f"s{s}_coarse_t"]),
                        faces,
                        data[f"s{s}_tri_face"],
                        data[f"s{s}_tri_face_coarse"],
                    )
                )
            return solids, header["meta"]
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        warnings.warn(f"메시 캐시가 손상되어 다시 만듭니다: {target.name} ({exc!r})", StepCacheWarning, stacklevel=2)
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        return None


# --- 공개 API ------------------------------------------------------------------------------------


def _checked_step(path) -> Path:
    path = Path(path)
    reason = unsupported_reason(path)
    if reason:
        raise UnsupportedCadFormat(f"{reason}: {path.name}")
    if not is_step_file(path):
        raise StepReadError(f"STEP 확장자(.step·.stp)가 아니다: {path.name}")
    if not path.is_file():
        raise StepReadError(f"파일이 없다: {path}")
    return path


def read_step(path, mesh: MeshSettings | None = None, *, cache_dir=None, check_walls: bool = True) -> StepBody:
    """STEP 파일 → `StepBody`(mm, STEP 파일 좌표계).

    `cache_dir`(보통 설정의 `mesh_cache_dir`)를 주면 메시 캐시를 쓰고, `mesh_meta["cache"]`에
    "hit"·"miss"를 남긴다(캐시에는 저장하지 않는 값). None이면 캐시 없이 매번 삼각화한다.
    """
    path = _checked_step(path)
    mesh = mesh or MeshSettings()
    sha = lazy_sha256(path, cache_dir)
    target = _cache_file(Path(cache_dir), sha, mesh) if cache_dir is not None else None
    if target is not None and target.is_file():
        loaded = _load_cache(target)
        if loaded is not None and (loaded[1].get("walls_checked") or not check_walls):
            solids, meta = loaded
            return StepBody(tuple(solids), str(path), sha, meta["unit_scale"], {**meta, "cache": "hit"})
    shape, unit_names = _load_shape(path)
    solids, solid_meta, slivers = _convert(shape, mesh, check_walls)
    meta = full_meta(mesh, solid_meta, slivers, check_walls, unit_names)
    if target is not None:
        _save_cache(target, solids, meta)
    meta = json.loads(json.dumps(meta))  # 캐시 적중과 같은 평범한 JSON 형(튜플 → 리스트)
    return StepBody(tuple(solids), str(path), sha, meta["unit_scale"], {**meta, "cache": "miss" if target else "off"})


def full_meta(mesh: MeshSettings, solid_meta, slivers, check_walls: bool, unit_names) -> dict:
    """`read_step`의 `mesh_meta`(캐시에 저장하는 값) — 메시 자식의 정밀 단계도 같은 것을 쓴다."""
    return {
        "settings": mesh.as_dict(),
        "solids": solid_meta,
        "slivers": slivers,
        "walls_checked": check_walls,
        "unit_names": unit_names,
        "unit_scale": _unit_scale(unit_names),
        "unit_ambiguous": _unit_ambiguous(unit_names),
    }


def read_step_staged(path, mesh: MeshSettings, cache_dir, *, between=None) -> None:
    """메시 자식의 두 단계(`app/mesh_child.py`): STEP을 한 번 읽어 거친 단계 → 거친 캐시(없을 때만) → `between()`(자식이
    우선순위를 낮추고 차례를 기다린다) → 정밀 단계 + 얇은 벽 → 전체 캐시. 전체 캐시는 `read_step`과 같은 바이트 배열이다."""
    path = _checked_step(path)
    sha = lazy_sha256(path, cache_dir)
    shape, unit_names = _load_shape(path)
    coarse = coarse_pass(shape, mesh)
    target = coarse_cache_file(cache_dir, sha, mesh)
    if not target.is_file():
        save_coarse_cache(target, coarse, unit_names)
    if between is not None:
        between()
    solids, solid_meta, slivers = fine_pass(coarse, mesh, True)
    _save_cache(_cache_file(Path(cache_dir), sha, mesh), solids, full_meta(mesh, solid_meta, slivers, True, unit_names))


def read_step_coarse(path, mesh: MeshSettings, cache_dir) -> StepBody:
    """거친 캐시 → 잠정 몸체(`lod="coarse"`). 정밀 칸(`mesh_fine`·`tri_face`)에도 거친 메시, 몸체 기록의 "fine"도 거친 기록
    (흡수 메시 ε = 거친 δ), 얇은 벽은 검사 전(`walls_checked=False`). 캐시가 없거나 깨졌으면 `StepReadError`."""
    path = Path(path)
    sha = lazy_sha256(path, cache_dir)
    target = coarse_cache_file(cache_dir, sha, mesh)
    try:
        with np.load(target, allow_pickle=False) as data:
            header = json.loads(str(data["header"]))
            if header.get("version") != CACHE_VERSION:
                raise StepReadError(f"거친 메시 캐시 판이 다르다: {target.name}")
            solids = []
            for s, faces_meta in enumerate(header["faces"]):
                counts = data[f"s{s}_sample_counts"]
                samples = np.split(data[f"s{s}_samples"], np.cumsum(counts)[:-1]) if len(counts) else []
                faces = tuple(
                    StepFace(f["kind"], _params_from_json(f["params"]), f["area"], np.ascontiguousarray(block))
                    for f, block in zip(faces_meta, samples)
                )
                coarse = TriangleMesh(data[f"s{s}_v"], data[f"s{s}_t"])
                tri_face = data[f"s{s}_tri_face"]
                solids.append(StepSolid(coarse, coarse, faces, tri_face, tri_face))
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        raise StepReadError(f"거친 메시 캐시를 읽지 못했다: {target.name} ({exc!r})") from exc
    meta = full_meta(mesh, [{"fine": m, "coarse": m, "faces": len(f)} for m, f in zip(header["solids"], header["faces"])], [], False,
                     header["unit_names"])
    meta = json.loads(json.dumps(meta))
    return StepBody(tuple(solids), str(path), sha, meta["unit_scale"], {**meta, "cache": "coarse"}, lod="coarse")


def mesh_cached(path, mesh: MeshSettings | None, cache_dir) -> bool:
    """`read_step(path, mesh, cache_dir=cache_dir)`가 캐시 적중할 파일이 이미 있는가(내용 검사는 하지 않는다).

    백그라운드 가져오기(`app/background_import.py`)가 OCP 삼각화를 별도 프로세스로 보낼지 정하는 데 쓴다.
    """
    if cache_dir is None:
        return False
    try:
        sha = lazy_sha256(path, cache_dir)
    except OSError:
        return False
    return _cache_file(Path(cache_dir), sha, mesh or MeshSettings()).is_file()


def import_problems(body: StepBody) -> tuple:
    """가져오기 리포트에 넣을 줄: 단위 변환·모호한 단위(WARNING), 예산 초과로 키운 δ,
    얇은 조각(나사산 끝 등, 같은 면 쌍은 하나로 묶는다). 거친 몸체(`lod="coarse"`)는 없음 — 정밀 메시로 바뀔 때 낸다."""
    from zmx_optics3d.io.import_report import SEVERITY_INFO, SEVERITY_WARNING, ImportProblem  # (M2)

    if body.lod == "coarse":
        return ()
    problems = []
    names = body.mesh_meta.get("unit_names", ())
    listed = ", ".join(names) or "?"
    if body.mesh_meta.get("unit_ambiguous"):
        problems.append(
            ImportProblem(SEVERITY_WARNING, f"파일 길이 단위를 알 수 없거나 섞여 있음({listed}) — mm으로 가정합니다(×1)")
        )
    elif body.unit_scale != 1.0:
        problems.append(ImportProblem(SEVERITY_INFO, f"파일 길이 단위 {listed} → mm 변환(×{body.unit_scale:g})"))
    for number, solid in enumerate(body.mesh_meta.get("solids", ())):
        for level in ("fine", "coarse"):
            used = solid[level]
            if used["step"]:
                problems.append(
                    ImportProblem(
                        SEVERITY_INFO,
                        f"몸체 {number + 1} {'정밀' if level == 'fine' else '거친'} 메시가 예산을 넘어 "
                        f"δ_lin {used['linear_deflection_mm']:g} mm·δ_ang {used['angular_deflection_rad']:g} rad로 "
                        f"삼각화했습니다(삼각형 {used['triangles']:,})",
                    )
                )
    seen_walls: set[tuple[int, int, int]] = set()
    for sliver in body.mesh_meta.get("slivers", ()):
        wall = (sliver["solid"], sliver["face"], sliver["hit_face"])
        if wall in seen_walls:  # 같은 면 쌍의 여러 UV 표본 — 가장 얇은(첫) 것만 알린다
            continue
        seen_walls.add(wall)
        x, y, z = sliver["point"]
        problems.append(
            ImportProblem(
                SEVERITY_INFO,
                f"몸체 {sliver['solid'] + 1} 얇은 조각 {sliver['t_mm']:.4f} mm(< {SLIVER_MM} mm, 나사산 끝 등) "
                f"면 {sliver['face']} → 면 {sliver['hit_face']}, 점 ({x:.3f}, {y:.3f}, {z:.3f}) — 간섭 검사에서 통과될 수 있음",
            )
        )
    return tuple(problems)
