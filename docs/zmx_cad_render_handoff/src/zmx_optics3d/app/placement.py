"""부품 배치 흐름 (v0.7 플랜 §3.5–§3.7, F3): 가져오기 → 빔 경로 정렬 → 장착부 스냅 제안 → 간섭 없는 드래그.

Qt·VTK 없이 씬·조립(`scene.assembly.Assembly`)·간섭 가드(`geometry.collision.CollisionGuard`)만 다룬다.
`app/main_window.py`가 선택기·뷰포트·기즈모·상태 표시줄을 여기에 잇는다.

부품 불러오기(`load_part`, v0.18 "부품 가져오기" 창의 계약)
- 입력은 `PartFiles`(ZMX·STEP·PDF 칸, 창에서 고른 그대로 쓴다 — 비운 STEP 칸이면 같은 폴더에 STEP이 있어도 ZMX만) 또는 경로
  (`suggest_files`로 v0.17 `part_files`와 같은 짝을 찾고 PDF 칸은 늘 비운다 — 라이브러리·실데이터·스크립트 호출은 v0.17 결과 그대로).
  PDF는 `spec["pdf"] = {"path"}`로 경로만 싣고 읽지 않는다. PDF만 있으면 `PlacementError`
- `body=`는 미리 읽은 `StepBody`(거친 메시 먼저 — 백그라운드 가져오기), `coarse=True`면 그 몸체가 잠정(`lod="coarse"`)이다:
  교차검증 문제 줄은 정밀 메시로 바꿀 때 내고, ZMX+STEP 정렬은 잠정이며, 거친 메시로 정렬하지 못하면(v0.17이면 항등) STEP을
  붙이지 않고 ZMX만으로 놓는다(`alignment_pending` — 정밀 메시로 바꿀 때 정렬해 붙인다)
- ZMX → 광학 부품(추적은 ZMX 면만). STEP이 있으면 **렌더 전용** 몸체(`Component.body`)로 붙인다
- STEP만 있으면 기구물(`spec["kind"] = "mechanical"`). 몸체 정밀 메시 전체가 흡수 face 하나(`FACE_MESH`,
  `scene.mechanical.absorber_faces`)로 추적에 들어가 광선을 막는다(v0.7 M2 §3.2). 부품 로컬 = STEP 파일 좌표
- `.sldprt`는 "CAD 형식 미지원(OCP 불가)"으로 거부. 메시 캐시(설정의 `mesh_cache_dir`)를 쓰므로 두 번째부터는 빠르다
- 렌즈 외경: ZMX `MEMA`(`Surface.mechanical_semi_diameter`) → 없으면 `DIAM`("DIAM 대체") → 없으면 STEP 림
  원통(§3.5 C4)
- 광학 부품 STEP의 부품 로컬 변환(`step_transform`)은 `scene/step_align.py`의 정렬이다(첫 면 정점 = 원점, +z =
  광축, 축 둘레는 STEP x축 투영). 교차검증 편차·정렬 실패는 가져오기 리포트 WARNING이고 부품은 그대로 추가된다.
  ZMX 면 열과 못 맞추면 STEP만으로 정렬하고(`align_step`), 그것도 안 되면(림·광학면 없음) 항등 변환이다

놓기(`drop`)
1. 렌즈(몸체 `solids`가 있는 광학 부품)를 현재 광선 경로 가까이(`beam_snap_mm`) 놓으면 가장 가까운 광선 구간에
   광축(+z)을 맞추고 렌즈 가운데를 그 구간 위 발(foot)에 둔다. 그 밖의 부품은 몸체 중심을 놓은 점에 둔다
2. 근처(`seat_near_mm`) 기구물의 장착부를 찾는다: 자동 검출 후보와 저장된 seat(`_meta/seats`)를 **모두 지금
   렌즈 외경으로 다시 판정**한다(틈새 창 0 ≤ c ≤ 1.6 mm, 안착 턱 안쪽 반경 < R_lens — `saved_seat_candidate`).
   바로 스냅하는 것은 모호하지 않은 자동 검출(c ≤ 0.5 mm)과, 사용자가 **같은 외경** 렌즈로 확인한 저장 seat
   (`confirmed_for_od_mm`)뿐이다. 0.5 < c ≤ 1.6 mm, 턱 없는 원통 끝, 다른 외경으로 확인한 seat, 모호한 검출은
   "…확인 필요" 제안(`pending`)만 남기고 `confirm_snap()` 뒤에만 장착한다(확인하면 그 외경으로 seat를 저장).
   seats 파일이 있는데 못 읽으면 덮어쓰지 않는다 — 손상이면 옆으로 옮기고 새로 쓰며, 입출력 오류면 저장하지
   않은 참조로 스냅하고 알린다(`_seat_ref`, `notices`)
3. 스냅 자세가 제3의 몸체와 간섭하면 스냅을 풀고 정렬한 자세(스냅 전)로 되돌린다. v0.18: 놓은 부품이 다른 몸체와
   간섭(표면 교차 또는 한쪽이 다른 쪽 안에 통째로 듦, 정밀 메시)해도 **놓은 자리에 그대로 둔다** — 밀지도 지우지도 않고
   `DropOutcome.overlapping`에 상대를 남긴다(창이 빨간 윤곽으로 표시한다). 수치 입력(`place_typed`)은 v0.17 그대로 가장 가까운
   간섭 없는 자세로 옮기거나(±x·±y·±z, `max_push_mm` 안) 원래 자세로 되돌린다

드래그(`drag`·`carry`·`release`)
- 기즈모가 준 목표 자세 → `CollisionGuard.propose`(거친 메시, 스냅 쌍 면제) → 허용 자세만 `Scene.set_pose`
- 프레임 예산을 넘으면 남은 이동이 이월되고(`carry`를 다음 프레임에 부른다), 250 ms 안에 못 따라잡으면
  목표를 버리고 `speed_limited`(상태 표시줄 "드래그 속도 제한")
- 놓을 때 `release`가 정밀 메시로 드래그 경로를 다시 쓸어 침투를 없앤다
- 스냅된 자식을 끌면 스냅이 풀린다. 부모를 끌면 스냅 자손 전체가 강체 무리로 같은 부분 스텝 일정에서
  검사되고(`CollisionGuard.propose(group=…)`), 자식 자세는 `Assembly`가 따라 옮긴다
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from zmx_optics3d.geometry.collision import CATCH_UP_S, FRAME_BUDGET_S, N_BISECT, STEP_MM, CollisionBody, CollisionGuard, MoveResult
from zmx_optics3d.geometry.mesh_body import StepBody
from zmx_optics3d.geometry.pose import Pose
from zmx_optics3d.geometry.solids import TriangleMesh
from zmx_optics3d.io.import_report import ImportReport, cross_check_problems, import_zmx
from zmx_optics3d.io.scene_io import SEAT_REF, attach_body
from zmx_optics3d.io.step_reader import StepReadError, is_step_file, read_step, unsupported_reason
from zmx_optics3d.io.zmx_parser import ZmxParseError, parse_zmx
from zmx_optics3d.scene.assembly import Assembly, SnapConstraint
from zmx_optics3d.scene.component import Component
from zmx_optics3d.scene.mechanical import (
    CLEARANCE_TOL_MM,
    POSITION_TOL_MM,
    STATUS_AUTO,
    STATUS_CONFIRM,
    STATUS_CONFIRMED,
    SeatCandidate,
    SeatsUnreadable,
    SeatWindows,
    find_seat_candidates,
    load_seats,
    quarantine_seats,
    read_seats,
    save_seats,
    seat_from_face_click,
)
from zmx_optics3d.scene.prescription import Prescription
from zmx_optics3d.scene.step_align import STATUS_FAIL, AlignmentError, CrossCheckResult, CrossCheckTolerances, align_and_compare, align_step
from zmx_optics3d.scene.scene import GEOMETRY_CHANGED, POSE_CHANGED, Scene, SceneEvent
from zmx_optics3d.trace.eventlog import EVENT_ESCAPE, EVENT_LAUNCH, FACE_EVENTS, EventLog

ZMX_SUFFIXES = (".zmx",)
PDF_SUFFIXES = (".pdf",)
KIND_MECHANICAL = "mechanical"
BEAM_SNAP_MM = 15.0  # 놓은 점이 광선 구간에서 이만큼 안이면 광축을 맞춘다
SEAT_NEAR_MM = 30.0  # 렌즈 중심과 장착부 원점이 이만큼 안이면 스냅을 제안한다
MAX_PUSH_MM = 100.0  # 수치 입력이 겹침을 풀려고 옮기는 최대 거리
PUSH_STEP_MM = 1.0
AXIS_LENGTH_MM = 500.0  # 추적 결과가 없을 때 쓰는 광원 축 구간 길이
ESCAPE_LENGTH_MM = 200.0  # 이탈 광선 구간 연장
LENS_MESH_COARSE = (12, 48)  # LensSolid.mesh(n_radial, n_azimuth) — STEP 몸체가 없는 렌즈의 간섭 메시
LENS_MESH_FINE = (32, 160)
AMBIGUOUS_SEAT_MM = 1.0  # 틈새가 같은 자동 후보 둘이 렌즈에서 이만큼 안으로 비슷한 거리면 어느 쪽인지 모호하다
SAME_OD_MM = 1e-6  # 확인한 seat를 다시 묻지 않고 쓰는 외경 일치 허용치
SEATS_UNREADABLE_MESSAGE = "장착부 파일을 읽을 수 없어 저장하지 않았습니다"
SEATS_UNSAVED_MESSAGE = "장착부 파일을 저장하지 못했습니다"


class PlacementError(ValueError):
    """가져올 수 없는 부품(형식 미지원·파일 없음·변환 실패)."""


# ── 부품 불러오기 ─────────────────────────────────────────────────────────────


def _files_in(folder: Path) -> list[Path]:
    try:
        return sorted(p for p in folder.iterdir() if p.is_file())
    except OSError:
        return []


@dataclass(frozen=True)
class PartFiles:
    """부품 하나의 파일 칸. `guessed`는 같은 이름이 아니라 "폴더에 하나뿐인 파일"로 채운 칸 이름("zmx"·"step")."""

    zmx: Path | None = None
    step: Path | None = None
    pdf: Path | None = None
    guessed: frozenset[str] = frozenset()


def _pick(options: list[Path], stems) -> tuple[Path | None, bool]:
    """(고른 파일, 추정 여부). 같은 이름(stem, 대소문자 무시)이 먼저, 없으면 폴더에 하나뿐인 파일(추정)."""
    stems = {stem.lower() for stem in stems if stem}
    same = [p for p in options if p.stem.lower() in stems]
    if same:
        return same[0], False
    return (options[0], True) if len(options) == 1 else (None, False)


def suggest_files(path, seed: PartFiles | None = None) -> PartFiles:
    """끌어 온·고른 경로 → 파일 칸 제안. 폴더면 그 안에서, 파일이면 같은 폴더에서 찾고 **빈 칸만** 채운다(`seed`의 칸은 그대로).

    ZMX·STEP 칸은 v0.17 `part_files` 그대로다(같은 이름, 없으면 폴더에 하나뿐인 파일 — 이 경우 `guessed`, 여럿이면 빈 칸,
    폴더는 폴더 이름으로 찾는다). PDF 칸은 같은 이름(끌어 온 파일·폴더, 추정이 아닌 칸)일 때만 채운다(대체 없음). 지원하지 않는 CAD 형식은 `PlacementError`.
    """
    path = Path(path)
    reason = None if path.is_dir() else unsupported_reason(path)
    if reason:
        raise PlacementError(f"{reason}: {path.name}")
    seed = seed or PartFiles()
    folder = path if path.is_dir() else path.parent
    files = _files_in(folder)
    zmxs = [p for p in files if p.suffix.lower() in ZMX_SUFFIXES]
    steps = [p for p in files if is_step_file(p)]
    pdfs = [p for p in files if p.suffix.lower() in PDF_SUFFIXES]
    slots = {"zmx": seed.zmx, "step": seed.step, "pdf": seed.pdf}
    guessed = set(seed.guessed)
    if not path.is_dir():
        kind = "zmx" if path.suffix.lower() in ZMX_SUFFIXES else "step" if is_step_file(path) else "pdf" if path.suffix.lower() in PDF_SUFFIXES else None
        if kind is None:
            raise PlacementError(f"ZMX·STEP·PDF 파일이 아니다: {path.name}")
        if slots[kind] is None:
            slots[kind] = path
    stem = path.name if path.is_dir() else path.stem
    if slots["zmx"] is None:
        slots["zmx"], guess = _pick(zmxs, [stem] if path.is_dir() or slots["step"] is None else [slots["step"].stem])
        guessed |= {"zmx"} if guess else set()
    if slots["step"] is None:
        slots["step"], guess = _pick(steps, [slots["zmx"].stem if slots["zmx"] is not None else stem])
        guessed |= {"step"} if guess else set()
    if slots["pdf"] is None:
        known = {slots[k].stem.lower() for k in ("zmx", "step") if slots[k] is not None and k not in guessed}  # 추정 칸의 이름은 쓰지 않는다
        same = [p for p in pdfs if p.stem.lower() in known | {stem.lower()}]
        slots["pdf"] = same[0] if len(same) == 1 else None
    return PartFiles(slots["zmx"], slots["step"], slots["pdf"], frozenset(guessed & {k for k, v in slots.items() if v is not None}))


def mema_diameter(zmx) -> float | None:
    """ZMX `MEMA`(기계 반경, 파서가 mm로 환산)의 최댓값 × 2 (mm). 없으면 None. `zmx`는 경로 또는 `Prescription`."""
    if not isinstance(zmx, Prescription):
        try:
            zmx = parse_zmx(zmx)
        except (ZmxParseError, OSError, UnicodeError):
            return None
    best = max((s.mechanical_semi_diameter for s in zmx.surfaces if s.mechanical_semi_diameter), default=0.0)
    return 2.0 * best if best > 0.0 else None


def _outer_cylinders(body: StepBody):
    for solid in body.solids:
        for face in solid.faces:
            if face.kind == "cylinder" and face.params.get("sense", 0.0) > 0.0:
                yield face


def step_rim_diameter(body: StepBody) -> float | None:
    radii = [float(face.params["radius"]) for face in _outer_cylinders(body)]
    return 2.0 * max(radii) if radii else None


def lens_diameter(component: Component, zmx=None) -> tuple[float | None, str]:
    """(렌즈 외경 mm, 출처). 출처는 "MEMA" · "DIAM 대체" · "STEP 림" · "없음". `zmx`는 경로 또는 `Prescription`."""
    if zmx is not None:
        mema = mema_diameter(zmx)
        if mema is not None:
            return mema, "MEMA"
    if component.solids:
        return 2.0 * max(solid.radius for solid in component.solids), "DIAM 대체"
    if component.body is not None:
        rim = step_rim_diameter(component.body)
        if rim is not None:
            return rim, "STEP 림"
    return None, "없음"


def _lens_meshes(component: Component, n_radial: int, n_azimuth: int) -> list[TriangleMesh]:
    offsets = component.solid_z_offsets or (0.0,) * len(component.solids)
    meshes = []
    for solid, z in zip(component.solids, offsets):
        mesh = solid.mesh(n_radial=n_radial, n_azimuth=n_azimuth)
        meshes.append(TriangleMesh(mesh.vertices + np.array([0.0, 0.0, z]), mesh.triangles))
    return meshes


def merge_meshes(meshes) -> TriangleMesh:
    vertices, triangles, offset = [], [], 0
    for mesh in meshes:
        vertices.append(np.asarray(mesh.vertices, dtype=np.float64))
        triangles.append(np.asarray(mesh.triangles, dtype=np.int64) + offset)
        offset += len(mesh.vertices)
    if not vertices:
        return TriangleMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    return TriangleMesh(np.vstack(vertices), np.vstack(triangles))


def _axis_basis(z) -> np.ndarray:
    """+z가 주어진 방향인 정규직교 회전(열 = x, y, z). x는 전역 x(또는 y)의 투영으로 결정적으로 고른다."""
    z = np.asarray(z, dtype=np.float64)
    z = z / np.linalg.norm(z)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = ref - (ref @ z) * z
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


ALIGN_FAILED_NOTE = "STEP 정렬 실패 — 외형을 STEP 파일 좌표 그대로 둡니다"


def optical_step_transform(body: StepBody, rx: Prescription, tolerances: CrossCheckTolerances | None = None, part: str | None = None) -> tuple[np.ndarray, CrossCheckResult, list[str]]:
    """광학 부품 STEP → (부품 로컬 4×4, 교차검증 결과, 안내 줄). 모듈 설명의 규칙(정렬 실패 시 STEP만으로, 그다음 항등)."""
    result = align_and_compare(rx, body, tolerances, part=part)
    if result.status != STATUS_FAIL:
        return result.transform, result, []
    try:
        alignment = align_step(body, max_sag_residual_um=result.tolerances.sag_residual_um)
    except (AlignmentError, ValueError, np.linalg.LinAlgError):
        return np.eye(4), result, [ALIGN_FAILED_NOTE]
    return alignment.transform, result, ["ZMX 면 열과 맞추지 못해 STEP 광학면만으로 정렬했습니다"]


def step_transform_of(component: Component) -> np.ndarray:
    value = component.spec.get("step_transform")
    return np.eye(4) if value is None else np.asarray(value, dtype=np.float64).reshape(4, 4)


def body_meshes(component: Component, fine: bool) -> TriangleMesh | None:
    """부품 로컬 좌표의 간섭·렌더 메시. STEP 몸체(step_transform 적용)가 우선, 없으면 렌즈 몸체 회전체."""
    if component.body is not None:
        m = step_transform_of(component)
        merged = merge_meshes(solid.mesh_fine if fine else solid.mesh_coarse for solid in component.body.solids)
        return TriangleMesh(merged.vertices @ m[:3, :3].T + m[:3, 3], merged.triangles)
    if component.solids:
        return merge_meshes(_lens_meshes(component, *(LENS_MESH_FINE if fine else LENS_MESH_COARSE)))
    return None


def collision_body(component: Component) -> CollisionBody | None:
    """거친 BVH(드래그)와 정밀 BVH(놓을 때 재검사). 거친 몸체(`lod="coarse"`)는 정밀 칸도 거친 메시라 거친 BVH만 만든다."""
    coarse = body_meshes(component, fine=False)
    if coarse is None or len(coarse.triangles) == 0:
        return None
    if component.body is not None and component.body.lod == "coarse":
        return CollisionBody.from_meshes(coarse)
    return CollisionBody.from_meshes(coarse, body_meshes(component, fine=True))


def local_bounds(component: Component) -> tuple[np.ndarray, np.ndarray] | None:
    mesh = body_meshes(component, fine=False)
    if mesh is None or len(mesh.vertices) == 0:
        return None
    return mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)


@dataclass
class LoadedPart:
    component: Component
    zmx: Path | None
    step: Path | None
    report: ImportReport | None = None
    lens_diameter: float | None = None
    diameter_source: str = "없음"
    notes: list[str] = field(default_factory=list)
    cross_check: CrossCheckResult | None = None
    alignment_pending: bool = False  # 거친 메시로 정렬하지 못해 STEP을 아직 붙이지 않았다(정밀 메시 뒤 정렬)


def load_part(
    files,
    *,
    catalog=None,
    mesh=None,
    cache_dir=None,
    tolerances: CrossCheckTolerances | None = None,
    step_error: str | None = None,
    body: StepBody | None = None,
    coarse: bool = False,
) -> LoadedPart:
    """`PartFiles` 또는 경로를 부품으로 만든다 (모듈 설명의 규칙). `tolerances`는 교차검증 허용오차(설정값).

    `step_error`: 이미 STEP 읽기에 실패했다(백그라운드 가져오기의 삼각화 자식 실패) — STEP을 다시 읽지 않는다.
    ZMX가 있으면 STEP을 빼고 렌즈만 만들며 안내 줄을 남기고, STEP만 있으면 `PlacementError`.
    """
    if isinstance(files, PartFiles):
        zmx, step, pdf = files.zmx, files.step, files.pdf
        if zmx is None and step is None:
            raise PlacementError("PDF는 ZMX 또는 STEP과 함께만 가져올 수 있습니다" if pdf is not None else "ZMX·STEP 파일이 없다")
    else:
        path = Path(files)
        if path.is_file() and path.suffix.lower() in PDF_SUFFIXES:
            raise PlacementError(f"ZMX·STEP 파일이 아니다: {path.name}")
        suggested = suggest_files(path)
        zmx, step, pdf = suggested.zmx, suggested.step, None  # 경로 호출은 PDF를 붙이지 않는다(v0.17 결과 그대로)
        if zmx is None and step is None:
            raise PlacementError(f"ZMX·STEP 파일이 없다: {path}")
    extra = {} if pdf is None else {"pdf": {"path": str(pdf)}}
    if step is not None and step_error is None and body is None:
        try:
            body = read_step(step, mesh, cache_dir=cache_dir)
        except StepReadError as error:
            step_error = str(error)
    if step_error is not None and zmx is None:
        raise PlacementError(step_error)
    if zmx is not None:
        report = import_zmx(zmx, catalog)
        if report.component is None:
            messages = "; ".join(problem.message for problem in report.problems)
            raise PlacementError(f"ZMX를 부품으로 만들지 못했다: {zmx.name} ({messages})")
        component = report.component
        notes = [] if step_error is None else [f"STEP 외형 {step.name}: 읽지 못해 생략 ({step_error})"]
        cross_check = None
        pending = False
        if body is not None:
            transform, cross_check, align_notes = optical_step_transform(body, report.prescription, tolerances, part=report.name)
            pending = coarse and ALIGN_FAILED_NOTE in align_notes
            if pending:  # 거친 메시로는 정렬 못 함 — STEP은 정밀 메시로 바꿀 때 정렬해 붙인다
                component = replace(component, spec={**component.spec, "step": {"path": str(step), "sha256": body.sha256}})
                notes.append(f"STEP 외형 {step.name}: 정렬 대기(정밀 메시 뒤 붙입니다)")
            else:
                spec = {**component.spec, "step": {"path": str(step), "sha256": body.sha256}, "step_transform": transform.tolist()}
                component = replace(component, body=body, spec=spec)
                notes.append(f"STEP 외형 {step.name}: 렌더 전용(추적은 ZMX 면)")
                notes.extend(align_notes)
            if not coarse:  # 거친 메시의 교차검증 문제는 정밀 메시로 바꿀 때 낸다
                report = replace(report, problems=report.problems + cross_check_problems(cross_check))
        if extra:
            component = replace(component, spec={**component.spec, **extra})
        diameter, source = lens_diameter(component, report.prescription)
        if source == "DIAM 대체":
            notes.append("MEMA 없음 — DIAM 대체로 렌즈 외경을 잡았습니다")
        return LoadedPart(component, zmx, step if body is not None else None, report, diameter, source, notes, cross_check, pending)
    spec = {"kind": KIND_MECHANICAL, "step": {"path": str(step), "sha256": body.sha256}, **extra}
    component = attach_body(Component(step.stem, faces=(), spec=spec), body)
    return LoadedPart(component, None, step, None, None, "없음", [f"기구물 {step.name}: 흡수 메시로 광선을 막습니다"])


# ── 광선 구간 ─────────────────────────────────────────────────────────────────


def source_axis_segments(scene: Scene, length: float = AXIS_LENGTH_MM) -> list[tuple[np.ndarray, np.ndarray]]:
    """추적 결과가 없을 때: 광원마다 로컬 +z 축 구간."""
    segments = []
    for source in scene.active_sources():
        start = np.asarray(source.pose.translation, dtype=np.float64)
        direction = source.pose.vector_to_global((0.0, 0.0, 1.0))
        segments.append((start, start + length * direction))
    return segments


def central_ray_segments(log: EventLog | None, scene: Scene, escape_length: float = ESCAPE_LENGTH_MM) -> list[tuple[np.ndarray, np.ndarray]]:
    """현재 광선 경로: 광원 축에 가장 가까이 발사된 광선(빔 중심)의 구간들. 결과가 없으면 광원 축."""
    if log is None or len(log) == 0 or not scene.active_sources():
        return source_axis_segments(scene)
    rows = log.rows
    launches = np.flatnonzero(rows["event_type"] == EVENT_LAUNCH)
    if launches.size == 0:
        return source_axis_segments(scene)
    source = scene.active_sources()[0].pose
    axis = source.vector_to_global((0.0, 0.0, 1.0))
    rel = rows["pos"][launches] - source.translation
    radial = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
    ray_id = int(rows["ray_id"][launches[int(np.argmin(radial))]])
    ray_rows = log.ray_rows(ray_id)
    types = rows["event_type"][ray_rows]
    path = [rows["pos"][row] for row, kind in zip(ray_rows, types) if kind == EVENT_LAUNCH or kind in FACE_EVENTS]
    if types[-1] == EVENT_ESCAPE:
        last = ray_rows[-1]
        path.append(rows["pos"][last] + escape_length * rows["direction"][last])
    return [(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)) for a, b in zip(path, path[1:]) if np.linalg.norm(b - a) > 0.0]


def nearest_segment(point, segments) -> tuple[float, np.ndarray, np.ndarray] | None:
    """(거리, 구간 위 발, 단위 방향). 구간이 없으면 None."""
    point = np.asarray(point, dtype=np.float64)
    best = None
    for a, b in segments:
        d = b - a
        length2 = float(d @ d)
        if length2 == 0.0:
            continue
        s = min(1.0, max(0.0, float((point - a) @ d) / length2))
        foot = a + s * d
        distance = float(np.linalg.norm(point - foot))
        if best is None or distance < best[0]:
            best = (distance, foot, d / math.sqrt(length2))
    return best


# ── 저장된 장착부 재판정 ────────────────────────────────────────────────────────


def _seat_annulus(body: StepBody, seat) -> tuple[float, float] | None:
    """seat 안착 평면(`seat_face`)의 seat 축 둘레 (안쪽 반경, 바깥 반경). 평면이 없거나 못 찾으면 None."""
    if seat.seat_face is None or not 0 <= seat.solid < len(body.solids):
        return None
    faces = body.solids[seat.solid].faces
    if not 0 <= seat.seat_face < len(faces) or len(faces[seat.seat_face].samples) == 0:
        return None
    axis = np.asarray(seat.axis_dir, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    rel = np.asarray(faces[seat.seat_face].samples, dtype=np.float64) - np.asarray(seat.axis_origin, dtype=np.float64)
    rho = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
    return float(rho.min()), float(rho.max())


def saved_seat_candidate(body: StepBody, seat, lens_diameter: float, windows=None) -> SeatCandidate | None:
    """`_meta/seats`에 저장된 seat를 **지금 렌즈**로 다시 판정한다 (저장 당시 렌즈와 외경이 다를 수 있다).

    - 틈새 c = 보어 − 외경이 0 ≤ c ≤ 후보 창(1.6 mm) 밖이면 후보가 아니다
    - 안착 평면의 안쪽 반경 < R_lens여야 한다(턱이면 R_lens ≤ 바깥 반경도) — 아니면 렌즈가 턱에 닿지 않는다
    - 사용자가 **이 외경의 렌즈로** 확인한 seat(`source = "user"`, `confirmed_for_od_mm` = 외경, |Δ| ≤ 1e-6 mm)만
      다시 묻지 않고 장착한다. 그 밖(다른 외경, 자동 검출 seat인데 지금 검출에는 없는 것)은 확인 필요
    """
    windows = windows or SeatWindows()
    clearance = seat.clearance_mm(lens_diameter)
    if clearance < -CLEARANCE_TOL_MM or clearance > windows.candidate_window_mm + CLEARANCE_TOL_MM:
        return None
    radius = lens_diameter / 2.0
    annulus = _seat_annulus(body, seat)
    if annulus is not None:
        r_in, r_out = annulus
        if not r_in < radius or (seat.seat_kind == "shoulder" and radius > r_out + POSITION_TOL_MM):
            return None
    elif seat.seat_face is not None:
        return None  # 저장된 안착면을 이 STEP에서 찾지 못했다
    confirmed_od = seat.confirmed_for_od_mm
    if seat.source == "user" and confirmed_od is not None and abs(confirmed_od - lens_diameter) <= SAME_OD_MM:
        return SeatCandidate(seat, clearance, STATUS_CONFIRMED, f"확인한 장착부 재사용: 틈새 {clearance:.3f} mm")
    return SeatCandidate(seat, clearance, STATUS_CONFIRM, f"저장된 장착부 재사용: 틈새 {clearance:.3f} mm, 확인 필요")


def overlap_notice(others) -> str:
    return f"겹침 — {', '.join(others)}와 겹친 채 놓았습니다(빨간 윤곽). 옮기면 표시가 사라집니다"


def user_confirmed(seat, lens_diameter: float):
    """사용자가 외경 lens_diameter 렌즈로 확인한 seat (`source = "user"`, `confirmed_for_od_mm`)."""
    return replace(seat, source="user", confirmed_for_od_mm=float(lens_diameter))


# ── 배치 제어 ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SnapOffer:
    """렌즈 하나에 대한 스냅 제안. `candidate.mountable`이 아니면 사용자 확인이 필요하다."""

    lens: str
    mount: str
    candidate: SeatCandidate
    saved: bool = False  # `_meta/seats`에 이미 있던 seat(재사용)

    @property
    def clearance_mm(self) -> float:
        return float(self.candidate.clearance_mm)

    @property
    def message(self) -> str:
        text = self.candidate.warning or f"틈새 {self.clearance_mm:.3f} mm"
        return f"{self.lens} → {self.mount}: {text}"


@dataclass
class DropOutcome:
    name: str
    pose: Pose | None
    aligned: bool = False
    snapped: SnapConstraint | None = None
    offer: SnapOffer | None = None
    overlapping: tuple[str, ...] = ()  # 놓은 자세에서 간섭하는 다른 몸체(포함 관계 포함) — 부품은 그대로 둔다
    messages: list[str] = field(default_factory=list)


class PlacementController:
    """씬 하나의 배치 상태(조립·간섭 가드·스냅 제안·드래그). `close()`로 씬 구독을 끊는다."""

    def __init__(
        self,
        scene: Scene,
        *,
        meta_dir=None,
        windows=None,
        collision=None,
        clock=time.perf_counter,
        beam_snap_mm: float = BEAM_SNAP_MM,
        seat_near_mm: float = SEAT_NEAR_MM,
        max_push_mm: float = MAX_PUSH_MM,
        notify=None,
    ):
        self.scene = scene
        self.notify = notify  # 사용자에게 알릴 문구를 받는 호출 가능 객체(선택) — 없으면 `notices`에만 쌓는다
        self.meta_dir = None if meta_dir is None else Path(meta_dir)
        self.windows = windows
        self.beam_snap_mm = beam_snap_mm
        self.seat_near_mm = seat_near_mm
        self.max_push_mm = max_push_mm
        self.assembly = Assembly(scene)
        self.guard = CollisionGuard(
            step=collision.substep_mm if collision else STEP_MM,
            n_bisect=collision.max_bisections if collision else N_BISECT,
            budget_s=collision.frame_budget_ms / 1e3 if collision else FRAME_BUDGET_S,
            catch_up_s=collision.catch_up_ms / 1e3 if collision else CATCH_UP_S,
            clock=clock,
            exempt_pairs=self.assembly.is_exempt,  # 스냅 쌍은 조립체가 단일 출처
        )
        self.lens_diameters: dict[str, tuple[float | None, str]] = {}
        self.pending: SnapOffer | None = None
        self.dragging: str | None = None
        self._bodies: dict[str, tuple[Component, CollisionBody | None]] = {}
        # id(Component) → (그 부품, 백그라운드에서 만든 간섭 몸체). 부품을 쥐고 있어 id가 재사용되지 않고, 꺼낼 때 `is`로 확인한다 (M3 리뷰 L5)
        self._prebuilt: dict[int, tuple[Component, CollisionBody | None]] = {}
        # 꺼진 부품의 간섭 몸체(이름 → (그 부품, 몸체)). 가드에는 없고, 다시 켜면 부품이 같을 때 다시 만들지 않고 쓴다
        self._parked: dict[str, tuple[Component, CollisionBody | None]] = {}
        self._memory_seats = 0
        self.seat_errors: list[str] = []  # 읽지 못한 `_meta/seats` 파일(건너뜀)
        self.notices: list[str] = []  # 사용자에게 알릴 문구(seats 파일 문제 등)
        self.unsaved_seat_refs: set[str] = set()  # `_meta/seats`에 저장하지 못한 seat 참조(메모리에만 있다)
        self._drag_group: list[str] = []
        self._unsubscribe = scene.subscribe(self._on_scene_event)
        self.sync()

    def close(self) -> None:
        self._prebuilt.clear()
        self._parked.clear()
        self.assembly.close()
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None

    # --- 씬 동기화 ---

    def sync(self) -> None:
        """씬 항목 ↔ 가드 몸체·면제 쌍을 맞춘다(항목 추가·제거·불러오기·활성 변경 뒤).

        가드에는 활성 부품만 있다. 꺼진 부품의 몸체는 `_parked`에 두었다가 다시 켤 때(부품이 같으면) 그대로 쓰고, 지운 부품의
        것은 버린다. 다시 넣을 때는 늘 지금 자세(`item.pose`)로 넣는다.
        """
        items = {item.name: item for item in self.scene.all_items()}
        names = {name for name, item in items.items() if item.enabled}
        # 1. 가드에서 빠질 몸체: 꺼졌고 부품이 같으면 보관, 아니면(삭제·교체) 버린다
        for name in list(self._bodies):
            component, body = self._bodies[name]
            item = items.get(name)
            if name in names and item.component is component:
                continue
            if body is not None:
                self.guard.remove_body(name)
            del self._bodies[name]
            if item is not None and not item.enabled and item.component is component:
                self._parked[name] = (component, body)
        # 2. 보관 정리: 지운 이름은 버리고, 꺼진 이름마다 부품이 바뀌었으면 옛 보관을 버린 뒤 넘겨받은 몸체(`provide_body`)를 맡는다
        #    — 넘겨준 쪽의 `discard_body`보다 먼저(이 sync는 replace_component의 GEOMETRY 이벤트 안에서 돈다)
        for name in [name for name in self._parked if name not in items]:
            del self._parked[name]
        for name, item in items.items():
            if item.enabled:
                continue
            parked = self._parked.get(name)
            if parked is not None and parked[0] is not item.component:
                del self._parked[name]
            prebuilt = self._prebuilt.get(id(item.component))
            if prebuilt is not None and prebuilt[0] is item.component:
                del self._prebuilt[id(item.component)]
                self._parked[name] = prebuilt
        # 3. 활성 부품 중 몸체가 없는 것: 보관 → 넘겨받은 몸체 → 새로 만들기 순
        for item in self.scene.active_items():
            if item.name not in self._bodies:
                parked = self._parked.pop(item.name, None)
                if parked is not None and parked[0] is item.component:
                    body = parked[1]
                else:
                    prebuilt = self._prebuilt.pop(id(item.component), None)
                    body = prebuilt[1] if prebuilt is not None and prebuilt[0] is item.component else collision_body(item.component)
                self._bodies[item.name] = (item.component, body)
                if body is not None:
                    self.guard.add_body(item.name, body, item.pose)
        # 가져올 때 읽은 렌즈 지름은 지울 때만 버린다(끄고 켜도 같은 값 — 스냅 후보가 바뀌지 않게)
        self.lens_diameters = {name: value for name, value in self.lens_diameters.items() if name in items}
        if self.pending is not None and not {self.pending.lens, self.pending.mount} <= names:
            self.pending = None  # 대기 스냅 제안의 렌즈·마운트가 꺼지면 삭제와 같이 버린다

    def provide_body(self, component: Component, body: CollisionBody | None) -> None:
        """이 부품이 씬에 들어올 때 쓸 간섭 몸체(백그라운드 가져오기가 미리 만든 BVH) — sync가 다시 만들지 않는다."""
        self._prebuilt[id(component)] = (component, body)

    def discard_body(self, component: Component) -> None:
        """`provide_body`로 맡긴 몸체를 버린다(씬에 넣지 못했거나 이미 쓴 경우 — 남은 항목 정리)."""
        entry = self._prebuilt.get(id(component))
        if entry is not None and entry[0] is component:
            del self._prebuilt[id(component)]

    def _on_scene_event(self, event: SceneEvent) -> None:
        if event.kind == GEOMETRY_CHANGED:
            self.sync()
        elif event.kind == POSE_CHANGED and event.item != self.dragging and self.has_body(event.item):
            self.guard.set_pose(event.item, self.scene.item(event.item).pose)

    def has_body(self, name: str) -> bool:
        entry = self._bodies.get(name)
        return entry is not None and entry[1] is not None

    def lens_diameter(self, name: str) -> tuple[float | None, str]:
        if name not in self.lens_diameters:
            component = self.scene.item(name).component
            optical = component.spec.get("optical_spec")
            if optical is not None and optical.values.get("diameter_mm") is not None and optical.type in ("singlet", "doublet"):
                self.lens_diameters[name] = (float(optical.values["diameter_mm"]), "사양")  # v0.19 사양 렌즈
                return self.lens_diameters[name]
            zmx = component.spec.get("zmx")
            self.lens_diameters[name] = lens_diameter(component, zmx if zmx and Path(zmx).is_file() else None)
        return self.lens_diameters[name]

    def register_seats_for_constraints(self) -> list[str]:
        """불러온 씬의 스냅 구속이 가리키는 seat(`<sha>#<번호>`)를 `_meta/seats`에서 찾아 등록하고 다시 적용한다.

        찾지 못한 seat_ref 목록을 돌려준다(그 구속은 자세를 고치지 않는다).
        """
        missing = []
        for constraint in self.scene.constraints:
            sha, _, index = constraint.seat_ref.partition("#")
            valid = SEAT_REF.match(constraint.seat_ref) is not None and index.isdigit()  # 경로 조각이 되기 전에 거른다(리뷰 L2)
            seats = load_seats(self.meta_dir, sha) if self.meta_dir is not None and valid else ()
            if index.isdigit() and int(index) < len(seats):
                self.assembly.register_seat(constraint.seat_ref, seats[int(index)])
            else:
                missing.append(constraint.seat_ref)
        self.assembly.refresh()
        return missing

    # --- 놓기 ---

    def world_center(self, name: str) -> np.ndarray:
        item = self.scene.item(name)
        bounds = local_bounds(item.component)
        center = np.zeros(3) if bounds is None else 0.5 * (bounds[0] + bounds[1])
        return item.pose.point_to_global(center)

    def drop(self, name: str, point=None, segments=()) -> DropOutcome:
        """방금 씬에 넣은 항목을 놓은 점에 배치한다(정렬 → 스냅 → 겹침 표시). 모듈 설명 참고."""
        item = self.scene.item(name)
        component = item.component
        outcome = DropOutcome(name, item.pose)
        bounds = local_bounds(component)
        center_local = np.zeros(3) if bounds is None else 0.5 * (bounds[0] + bounds[1])
        point = np.asarray(point if point is not None else item.pose.point_to_global(center_local), dtype=np.float64)
        pose = Pose(item.pose.rotation, point - item.pose.rotation @ center_local)
        if component.solids:
            nearest = nearest_segment(point, segments)
            if nearest is not None and nearest[0] <= self.beam_snap_mm:
                _, foot, direction = nearest
                rotation = _axis_basis(direction)
                pose = Pose(rotation, foot - rotation @ np.array([0.0, 0.0, center_local[2]]))
                outcome.aligned = True
                outcome.messages.append(f"광축을 광선 구간에 맞춤 (거리 {nearest[0]:.2f} mm)")
        self.scene.set_pose(name, pose)
        aligned = pose  # 스냅 전 자세 — 간섭하는 스냅을 풀면 여기로 돌아온다(`unsnap`은 자세를 되돌리지 않는다)

        if component.solids:
            offer = self.find_snap(name)
            if offer is not None and offer.candidate.mountable:
                noticed = len(self.notices)
                outcome.snapped = self.snap(offer)
                outcome.messages.append(f"스냅: {offer.message}")
                outcome.messages += self.notices[noticed:]  # 드롭 요약 알림이 notify 문구를 덮어도 남도록
            elif offer is not None:
                self.pending = offer
                outcome.offer = offer
                outcome.messages.append(f"스냅 제안: {offer.message}")
        if outcome.snapped is not None and self.has_body(name) and (blockers := self.guard.overlapping(name)):
            # 스냅 자세가 제3의 몸체와 간섭(표면 교차·포함)하면 스냅을 풀고 정렬한 자세로 되돌린다
            self.assembly.unsnap(name)
            self.scene.set_pose(name, aligned)
            outcome.snapped = None
            outcome.messages.append(f"스냅 자세가 {', '.join(map(str, blockers))}와 간섭 — 스냅을 취소했습니다")

        if outcome.snapped is None and self.has_body(name):
            outcome.overlapping = tuple(map(str, self.guard.overlapping(name, fine=True)))
            if outcome.overlapping:
                outcome.messages.append(overlap_notice(outcome.overlapping))
        outcome.pose = self.scene.item(name).pose
        return outcome

    def place_typed(self, name: str, pose: Pose) -> str | None:
        """수치 입력 자세를 넣는다. 다른 몸체와 간섭(표면 교차·포함)하면 가장 가까운 비간섭 자세로 옮기고,
        `max_push_mm` 안에 없으면 원래 자세로 되돌린다. 알릴 문구(간섭이 없으면 None)를 돌려준다."""
        before = self.scene.item(name).pose
        self.scene.set_pose(name, pose)
        blockers = self.guard.overlapping(name) if self.has_body(name) else []
        if not blockers:
            return None
        names = ", ".join(map(str, blockers))
        moved = self.resolve_overlap(name)
        if moved is None:
            self.scene.set_pose(name, before)
            return f"수치 입력 자세가 {names}와 간섭 — 겹치지 않는 자세를 {self.max_push_mm:g} mm 안에서 찾지 못해 되돌렸습니다"
        return f"수치 입력 자세가 {names}와 간섭 — {moved:g} mm 옮김"

    def resolve_overlap(self, name: str) -> float | None:
        """겹치면 ±x·±y·±z 중 가장 가까운 겹치지 않는 자세로 옮긴다. 옮긴 거리(0이면 그대로), 못 찾으면 None."""
        if not self.has_body(name) or not self.guard.overlapping(name):
            return 0.0
        pose = self.scene.item(name).pose
        directions = np.vstack([np.eye(3), -np.eye(3)])
        distance = PUSH_STEP_MM
        while distance <= self.max_push_mm + 1e-9:
            for direction in directions:
                candidate = Pose(pose.rotation, pose.translation + distance * direction)
                if not self.guard.overlapping(name, candidate):
                    self.scene.set_pose(name, candidate)
                    return distance
            distance += PUSH_STEP_MM
        return None

    # --- 스냅 ---

    def _seat_world(self, mount: str, seat) -> np.ndarray:
        item = self.scene.item(mount)
        m = step_transform_of(item.component)
        return item.pose.point_to_global(m[:3, :3] @ np.asarray(seat.axis_origin, dtype=np.float64) + m[:3, 3])

    def _saved_seats(self, sha: str) -> tuple:
        """저장된 seat. 읽지 못하면(손상·입출력 오류) 건너뛰고 `seat_errors`에 남긴다 — 읽기 전용(제안)에만 쓴다."""
        if self.meta_dir is None:
            return ()
        try:
            return read_seats(self.meta_dir, sha)
        except SeatsUnreadable as error:
            self.seat_errors.append(f"_meta/seats/{sha}.json 무시: {error.error!r}")
            return ()

    def _notice(self, text: str) -> None:
        self.notices.append(text)
        if self.notify is not None:
            self.notify(text)

    def _unsaved_ref(self, sha: str, text: str) -> str:
        """`_meta/seats`에 저장하지 못한 seat의 메모리 참조(`<sha>#unsaved<n>`) — 알리고 표시해 둔다."""
        self._memory_seats += 1
        ref = f"{sha}#unsaved{self._memory_seats}"
        self.unsaved_seat_refs.add(ref)
        self._notice(text)
        return ref

    def find_snap(self, lens: str) -> SnapOffer | None:
        """렌즈 근처 기구물의 장착부 중 가장 앞 후보 (사용자 seat → c 오름차순 → 거리).

        자동 검출 후보와 저장된 seat 모두 **지금 렌즈 외경**으로 틈새 창·안착 턱 반경을 다시 판정한다
        (`saved_seat_candidate`). 자동 후보라도 틈새가 같은 다른 자동 후보가 비슷한 거리에 있으면 모호하므로
        확인을 받는다.
        """
        diameter, _ = self.lens_diameter(lens)
        if diameter is None:
            return None
        center = self.world_center(lens)
        options = []
        for item in self.scene.active_items():
            body = item.component.body
            if item.name == lens or body is None or item.component.spec.get("kind") != KIND_MECHANICAL:
                continue
            saved = self._saved_seats(body.sha256)
            detected = find_seat_candidates(body, diameter, self.windows).candidates
            candidates = [(c.seat in saved, c) for c in detected]
            detected_seats = [c.seat for c in detected]
            for seat in saved:
                if seat not in detected_seats and (candidate := saved_seat_candidate(body, seat, diameter, self.windows)) is not None:
                    candidates.append((True, candidate))
            for was_saved, candidate in candidates:
                distance = float(np.linalg.norm(self._seat_world(item.name, candidate.seat) - center))
                if distance <= self.seat_near_mm:
                    user = candidate.seat.source == "user"
                    rank = (0 if user else 1, round(candidate.clearance_mm, 9), round(distance, 9), item.name)
                    options.append((rank, distance, SnapOffer(lens, item.name, candidate, was_saved)))
        if not options:
            return None
        rank, distance, best = min(options, key=lambda option: option[0])
        if best.candidate.status == STATUS_AUTO and best.candidate.seat.source != "user":
            rivals = [
                offer
                for _, d, offer in options
                if offer is not best
                and offer.candidate.status == STATUS_AUTO
                and abs(offer.clearance_mm - best.clearance_mm) <= CLEARANCE_TOL_MM
                and abs(d - distance) <= AMBIGUOUS_SEAT_MM
            ]
            if rivals:
                warning = f"비슷한 거리의 장착부 {len(rivals) + 1}곳 — 틈새 {best.clearance_mm:.3f} mm, 확인 필요"
                best = replace(best, candidate=replace(best.candidate, status=STATUS_CONFIRM, warning=warning))
        return best

    def _seat_ref(self, sha: str, seat) -> str:
        """seat를 `_meta/seats`에 (없으면 덧붙여) 저장하고 `<sha>#<번호>`를 돌려준다. meta_dir가 없으면 메모리 이름.

        파일이 있는데 못 읽으면 덮어쓰지 않는다(저장된 seat·씬의 번호 참조를 지킨다):
        - 내용이 깨졌으면(JSON·스키마) `*.corrupt-<시각>`으로 옆에 옮기고 새로 쓴다(알림)
        - 입출력 오류(OneDrive 오프라인·잠금)거나 옮기지 못하면 쓰지 않고, 스냅은 메모리 참조
          (`<sha>#unsaved<n>`, `unsaved_seat_refs`)로 진행하며 알린다. 저장에 실패해도 같다
        """
        if self.meta_dir is None:
            self._memory_seats += 1
            return f"{sha}#mem{self._memory_seats}"
        try:
            seats = list(read_seats(self.meta_dir, sha))
        except SeatsUnreadable as error:
            moved = quarantine_seats(error.path) if error.corrupt else None
            if moved is None:
                return self._unsaved_ref(sha, f"{SEATS_UNREADABLE_MESSAGE} ({error.path.name}: {error.error})")
            self._notice(f"손상된 장착부 파일을 {moved.name}(으)로 옮기고 새로 만들었습니다")
            seats = []
        if seat in seats:
            return f"{sha}#{seats.index(seat)}"
        seats.append(seat)
        if not save_seats(self.meta_dir, sha, seats):
            return self._unsaved_ref(sha, f"{SEATS_UNSAVED_MESSAGE} — 이 스냅의 장착부는 이번 세션에만 있습니다")
        return f"{sha}#{len(seats) - 1}"

    def snap(self, offer: SnapOffer) -> SnapConstraint:
        """제안대로 스냅한다. 확인이 필요한 후보는 `confirm_snap`을 거쳐야 한다."""
        if not offer.candidate.mountable:
            raise ValueError(f"확인이 필요한 장착부다: {offer.message}")
        seat = offer.candidate.seat
        ref = self._seat_ref(seat.step_sha256, seat)
        self.assembly.register_seat(ref, seat)
        if self.assembly.constraint_of(offer.lens) is not None:
            self.assembly.unsnap(offer.lens)
        # 렌즈의 지금 +z와 가장 가까운 방향으로 앉힌다(빔 방향을 뒤집지 않는다)
        z_now = self.scene.item(offer.lens).pose.vector_to_global((0.0, 0.0, 1.0))
        choices = []
        for flip in (False, True):
            trial = SnapConstraint(offer.lens, offer.mount, ref, flip, offer.clearance_mm)
            choices.append((-float(self.assembly.child_pose(trial).vector_to_global((0.0, 0.0, 1.0)) @ z_now), flip))
        flip = min(choices)[1]
        constraint = self.assembly.snap(offer.lens, offer.mount, ref, flip=flip, clearance_mm=offer.clearance_mm)
        if self.pending is not None and self.pending.lens == offer.lens:
            self.pending = None
        return constraint

    def confirm_snap(self) -> SnapConstraint | None:
        """대기 중인 제안(0.5 < c ≤ 1.6 mm)을 사용자가 받아들였다. seat는 이 렌즈 외경으로 확인한 것으로 저장된다."""
        if self.pending is None:
            return None
        offer = self.pending
        diameter, _ = self.lens_diameter(offer.lens)
        candidate = offer.candidate.confirm()
        if diameter is not None:
            candidate = replace(candidate, seat=user_confirmed(candidate.seat, diameter))
        return self.snap(SnapOffer(offer.lens, offer.mount, candidate, offer.saved))

    def dismiss_snap(self) -> None:
        self.pending = None

    def face_click(self, lens: str, mount: str, solid: int, triangle: int, coarse: bool = False) -> SnapConstraint:
        """면 클릭 보정: 클릭한 삼각형의 B-rep 면으로 seat를 다시 계산해(`source = "user"`) 스냅한다."""
        diameter, _ = self.lens_diameter(lens)
        if diameter is None:
            raise ValueError(f"{lens}: 렌즈 외경을 모른다")
        body = self.scene.item(mount).component.body
        if body is None:
            raise ValueError(f"{mount}: STEP 몸체가 없다")
        candidate = seat_from_face_click(body, solid, triangle, diameter, coarse=coarse, windows=self.windows)
        candidate = replace(candidate, seat=user_confirmed(candidate.seat, diameter))
        return self.snap(SnapOffer(lens, mount, candidate))

    # --- 드래그 ---

    def snapped_descendants(self, name: str) -> list[str]:
        """name을 따라 움직이는 스냅 자손(장착부가 등록된 구속만, 간섭 몸체가 있는 것만) — 드래그 강체 무리."""
        seats = self.assembly._seats
        found, frontier = [], [name]
        while frontier:
            parent = frontier.pop()
            for constraint in self.scene.constraints:
                child = constraint.child
                if constraint.parent == parent and constraint.seat_ref in seats and child != name and child not in found:
                    found.append(child)
                    frontier.append(child)
        return [child for child in found if self.has_body(child)]

    def drag(self, name: str, target: Pose) -> MoveResult:
        """기즈모 한 프레임: 목표 자세를 간섭 없는 자세로 바꿔 씬에 반영한다."""
        if self.dragging != name:
            self.dragging = name
            if self.assembly.constraint_of(name) is not None:
                self.assembly.unsnap(name)
            self._drag_group = self.snapped_descendants(name)
        if not self.has_body(name):
            self.scene.set_pose(name, target)
            return MoveResult(target, reached=True)
        result = self.guard.propose(name, target, group=self._drag_group)
        self.scene.set_pose(name, result.pose)
        return result

    def carry(self, name: str) -> MoveResult:
        """이월 중인 목표를 이번 프레임에 계속 쫓는다(커서가 멈춰 있어도 타이머가 부른다)."""
        if not self.has_body(name) or self.dragging != name:
            return MoveResult(self.scene.item(name).pose, reached=True)
        result = self.guard.propose(name)
        self.scene.set_pose(name, result.pose)
        return result

    def release(self, name: str) -> MoveResult:
        """드래그를 끝낸다: 정밀 메시 재검사 자세로 놓는다."""
        if not self.has_body(name):
            self.dragging = None
            return MoveResult(self.scene.item(name).pose, reached=True)
        result = self.guard.release(name)
        self.scene.set_pose(name, result.pose)
        self.dragging = None
        self._drag_group = []
        return result
