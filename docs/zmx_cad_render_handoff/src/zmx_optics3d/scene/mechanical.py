"""기구물 장착부(seat) 검출·순위·확인·면 클릭 보정과 `_meta/seats` 저장 (v0.7 플랜 §3.5).

좌표는 모두 **STEP 파일 좌표계**(mm)라 씬과 무관하게 재사용한다. 입력은 `io/step_reader.py`가 만든
`StepBody`뿐이고, 설정·경로(`snap` 창, `library_root/_meta`)는 인자로 받는다(L2는 io를 import하지 않는다).

지름 틈새 c = 보어 지름 − 렌즈 외경
- 규약(`scene/assembly.py`가 읽는 값): `axis_origin`은 안착면 위 축 점, `axis_dir`은 **안착면 → 렌즈가 놓이는 쪽**,
  둘 다 STEP 파일 좌표. 씬 JSON의 seat 참조는 `"<step_sha256>#<seat 번호>"`(`load_seats` 순서)
- 0 ≤ c ≤ `candidate_window_mm`(기본 1.6 mm)인 보어를 후보로 찾고 c 오름차순으로 순위를 매긴다.
  SM1 나사부 원통(지름 ≈ 26.3 mm)은 Ø25.4 렌즈에 c ≈ 0.9 mm라 0.5 mm 창이면 놓친다
- c ≤ `max_diametral_clearance_mm`(기본 0.5 mm)이고 안착 턱이 있으면 **자동 장착**(`status = "auto"`)
- 0.5 < c ≤ 1.6 mm이면 "틈새 c mm, 확인 필요" 경고와 함께 제시만 한다(`"confirm"`) — `confirm()`한
  뒤에만 장착할 수 있다
- c < 0(외경 > 보어)은 장착 불가 — 후보가 아니라 `rejected`에 사유와 함께 남긴다
- 안착면: 보어 축에 수직이고 안쪽 반경 < R_lens ≤ 바깥 반경인 평면(안착 턱). 보어 끝에서 렌즈가
  축을 따라 처음 부딪히는 턱(보어 끝에서 `SEAT_MAX_GAP_MM` 안). 턱이 없으면 원통 끝면(낮은 t 쪽)을 쓰고
  확인이 필요하다 — 면 클릭(`seat_from_face_click`)으로 보정한다

보어는 안쪽을 향한(`sense = −1`) 원통 면이다. 반으로 나뉜 원통 면처럼 같은 축·같은 반경 면은 하나로
합친다. `MountSeat.axis_dir`는 안착면에서 보어 안쪽(렌즈가 놓이는 쪽)을 향하고, `seat_normal`은
안착면의 재료 바깥 법선이다.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
import warnings
import weakref
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from zmx_optics3d.geometry.mesh_body import StepBody, StepFace
from zmx_optics3d.geometry.mesh_bvh import MeshFace
from zmx_optics3d.geometry.solids import TriangleMesh
from zmx_optics3d.scene.component import INTERACT_ABSORB, ComponentFace

SOURCES = ("auto", "user")
SEAT_KINDS = ("shoulder", "end", "face")
STATUS_AUTO = "auto"
STATUS_CONFIRM = "confirm"
STATUS_CONFIRMED = "confirmed"
SEATS_SCHEMA_VERSION = 1

PARALLEL_TOL = 1e-6  # |cos| 차
POSITION_TOL_MM = 1e-3  # 동축·평면 위치 판정
RADIUS_TOL_MM = 1e-4  # 같은 반경 원통 병합
CLEARANCE_TOL_MM = 1e-9  # 창 경계(0.5, 1.6 mm) 비교
SEAT_MAX_GAP_MM = 3.0  # 보어 끝에서 안착 턱까지 최대 축 거리(나사 끝 홈 등)
# 조정 가능한 기본값이다 — 호출자가 `find_seat_candidates`·`seat_from_face_click`의
# `max_shoulder_gap_mm` 인자로 재정의할 수 있다(설정의 `snap.max_shoulder_gap_mm`; 이 모듈은
# io를 import하지 않으므로 값은 인자로만 받는다).
MAX_ANGULAR_GAP = math.pi / 2  # 평면 표본이 축을 둘러싸는지(각 틈 최대)


class SeatsIOWarning(UserWarning):
    """`_meta/seats` 읽기·쓰기 실패 — 손상된 파일은 무시하고, 쓰기 실패는 이전 상태를 남긴다."""


class SeatsUnreadable(Exception):
    """`_meta/seats` 파일이 있는데 읽지 못했다.

    `corrupt`면 내용이 깨졌다(JSON·스키마 오류 — 옆으로 옮기고 새로 써도 된다). 아니면 입출력 오류
    (OneDrive 오프라인 자리표시자·잠금 등 일시적일 수 있다 — 덮어쓰면 저장된 seat를 모두 잃는다).
    """

    def __init__(self, path, error: Exception, corrupt: bool):
        super().__init__(f"{path}: {error!r}")
        self.path = Path(path)
        self.error = error
        self.corrupt = corrupt


@dataclass(frozen=True)
class SeatWindows:
    """스냅 틈새 창(mm). 설정의 `snap`(`io.settings.SnapSettings`)을 그대로 넘겨도 된다."""

    max_diametral_clearance_mm: float = 0.5
    candidate_window_mm: float = 1.6


@dataclass(frozen=True)
class MountSeat:
    """장착부 하나 (STEP 파일 좌표계).

    `solid`·`bore_faces`·`seat_face`는 그 STEP의 몸체·면 번호(`StepSolid.faces` 색인),
    `seat_face`가 None이면 평면 없이 원통 끝을 쓴 것이다.
    """

    axis_origin: tuple[float, float, float]
    axis_dir: tuple[float, float, float]
    seat_normal: tuple[float, float, float]
    bore_diameter: float
    source: str
    step_sha256: str
    solid: int = 0
    bore_faces: tuple[int, ...] = ()
    seat_face: int | None = None
    seat_kind: str = "shoulder"
    # 사용자가 이 외경(mm)의 렌즈에 대해 확인했으면 그 값 — 같은 외경의 렌즈는 다시 묻지 않고 재사용할
    # 수 있다(호출자 책임). 예전 저장 파일에는 이 필드가 없다 — 없으면 None(재확인 필요로 본다).
    confirmed_for_od_mm: float | None = None

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"source는 {SOURCES} 중 하나여야 한다: {self.source!r}")
        if self.seat_kind not in SEAT_KINDS:
            raise ValueError(f"seat_kind는 {SEAT_KINDS} 중 하나여야 한다: {self.seat_kind!r}")

    def clearance_mm(self, lens_diameter: float) -> float:
        return float(self.bore_diameter - lens_diameter)

    def to_dict(self) -> dict:
        return {
            "axis_origin": list(self.axis_origin),
            "axis_dir": list(self.axis_dir),
            "seat_normal": list(self.seat_normal),
            "bore_diameter": self.bore_diameter,
            "source": self.source,
            "step_sha256": self.step_sha256,
            "solid": self.solid,
            "bore_faces": list(self.bore_faces),
            "seat_face": self.seat_face,
            "seat_kind": self.seat_kind,
            "confirmed_for_od_mm": self.confirmed_for_od_mm,
        }

    @classmethod
    def from_dict(cls, data: dict) -> MountSeat:
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"MountSeat: 모르는 필드 {unknown}")
        return cls(
            axis_origin=_vec(data["axis_origin"]),
            axis_dir=_vec(data["axis_dir"]),
            seat_normal=_vec(data["seat_normal"]),
            bore_diameter=float(data["bore_diameter"]),
            source=data["source"],
            step_sha256=data["step_sha256"],
            solid=int(data.get("solid", 0)),
            bore_faces=tuple(int(i) for i in data.get("bore_faces", ())),
            seat_face=None if data.get("seat_face") is None else int(data["seat_face"]),
            seat_kind=data.get("seat_kind", "shoulder"),
            confirmed_for_od_mm=None if data.get("confirmed_for_od_mm") is None else float(data["confirmed_for_od_mm"]),
        )


@dataclass(frozen=True)
class SeatCandidate:
    """렌즈 하나에 대한 장착부 후보. `status`가 auto·confirmed일 때만 장착할 수 있다."""

    seat: MountSeat
    clearance_mm: float
    status: str
    warning: str | None = None

    @property
    def mountable(self) -> bool:
        return self.status in (STATUS_AUTO, STATUS_CONFIRMED)

    def confirm(self) -> SeatCandidate:
        """사용자 확인 — 경고 문구는 틈새 표시용으로 남긴다."""
        return replace(self, status=STATUS_CONFIRMED)


@dataclass(frozen=True)
class RejectedBore:
    solid: int
    bore_faces: tuple[int, ...]
    bore_diameter: float
    clearance_mm: float
    reason: str


@dataclass(frozen=True)
class SeatSearch:
    candidates: tuple[SeatCandidate, ...]  # c 오름차순
    rejected: tuple[RejectedBore, ...]

    def auto(self) -> SeatCandidate | None:
        """자동 장착할 후보(가장 작은 c). 없으면 None — 확인이나 면 클릭이 필요하다."""
        return next((c for c in self.candidates if c.status == STATUS_AUTO), None)


@dataclass(frozen=True)
class _Bore:
    solid: int
    faces: tuple[int, ...]
    origin: np.ndarray  # 축 위 원점에 가장 가까운 점
    axis: np.ndarray  # 부호 정규화한 단위벡터
    radius: float
    t0: float
    t1: float


def _vec(values) -> tuple[float, float, float]:
    x, y, z = (float(v) for v in values)
    return (x, y, z)


def _canonical_axis(origin, axis) -> tuple[np.ndarray, np.ndarray, float]:
    """(축 위 원점에 가장 가까운 점, 첫 성분이 양인 방향, 원래 origin의 새 t)."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    for component in axis:
        if abs(component) > PARALLEL_TOL:
            if component < 0:
                axis = -axis
            break
    origin = np.asarray(origin, dtype=float)
    foot = origin - (origin @ axis) * axis
    return foot, axis, float((origin - foot) @ axis)


def _bores(body: StepBody) -> list[_Bore]:
    bores: list[_Bore] = []
    for s, solid in enumerate(body.solids):
        for index, face in enumerate(solid.faces):
            if face.kind != "cylinder" or face.params.get("sense", 0.0) >= 0.0:
                continue
            origin, axis, shift = _canonical_axis(face.params["origin"], face.params["axis"])
            flip = 1.0 if np.dot(axis, face.params["axis"]) > 0 else -1.0
            ta, tb = (shift + flip * t for t in face.params["t_range"])
            t0, t1 = min(ta, tb), max(ta, tb)
            radius = float(face.params["radius"])
            for k, bore in enumerate(bores):
                if (
                    bore.solid == s
                    and abs(bore.radius - radius) <= RADIUS_TOL_MM
                    and abs(abs(float(bore.axis @ axis)) - 1.0) <= PARALLEL_TOL
                    and np.linalg.norm(bore.origin - origin) <= POSITION_TOL_MM
                    and t0 <= bore.t1 + POSITION_TOL_MM
                    and t1 >= bore.t0 - POSITION_TOL_MM
                ):
                    bores[k] = replace(bore, faces=bore.faces + (index,), t0=min(bore.t0, t0), t1=max(bore.t1, t1))
                    break
            else:
                bores.append(_Bore(s, (index,), origin, axis, radius, t0, t1))
    return bores


def _plane_on_axis(face: StepFace, origin: np.ndarray, axis: np.ndarray):
    """축에 수직이고 축을 둘러싼 평면이면 (t, n·axis, r_in, r_out), 아니면 None."""
    if face.kind != "plane" or len(face.samples) == 0:
        return None
    normal = np.asarray(face.params["normal"], dtype=float)
    cos = float(normal @ axis)
    if abs(abs(cos) - 1.0) > PARALLEL_TOL:
        return None
    rel = face.samples - origin
    t = float(np.median(rel @ axis))
    radial = rel - np.outer(rel @ axis, axis)
    rho = np.linalg.norm(radial, axis=1)
    if rho.max() <= POSITION_TOL_MM:
        return None
    u = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    ring = rho > POSITION_TOL_MM
    angles = np.sort(np.arctan2(radial[ring] @ w, radial[ring] @ u))
    gaps = np.diff(np.concatenate([angles, angles[:1] + 2 * math.pi]))
    if gaps.max() > MAX_ANGULAR_GAP:
        return None
    return t, cos, float(rho.min()), float(rho.max())


def _shoulders(
    body: StepBody, bore: _Bore, lens_radius: float, max_gap_mm: float = SEAT_MAX_GAP_MM
) -> list[tuple[float, int, float]]:
    """보어 양 끝에서 렌즈가 처음 닿는 턱: [(t, 면 번호, 보어 안쪽 방향 부호 ±1)].

    `max_gap_mm`(기본 `SEAT_MAX_GAP_MM`)은 보어 끝에서 턱까지 허용하는 최대 축 거리다.
    """
    lower, upper = None, None
    for index, face in enumerate(body.solids[bore.solid].faces):
        plane = _plane_on_axis(face, bore.origin, bore.axis)
        if plane is None:
            continue
        t, cos, r_in, r_out = plane
        if not (r_in < lens_radius <= r_out + POSITION_TOL_MM):
            continue
        # 턱은 보어 쪽(렌즈가 오는 쪽)을 향해야 한다: 아래 끝이면 +축, 위 끝이면 −축
        if cos > 0 and bore.t0 - max_gap_mm <= t <= bore.t0 + POSITION_TOL_MM:
            if lower is None or t > lower[0]:
                lower = (t, index, 1.0)
        elif cos < 0 and bore.t1 - POSITION_TOL_MM <= t <= bore.t1 + max_gap_mm:
            if upper is None or t < upper[0]:
                upper = (t, index, -1.0)
    return [s for s in (lower, upper) if s is not None]


def _classify(clearance: float, windows) -> str | None:
    if clearance < -CLEARANCE_TOL_MM:
        return None
    if clearance <= windows.max_diametral_clearance_mm + CLEARANCE_TOL_MM:
        return STATUS_AUTO
    if clearance <= windows.candidate_window_mm + CLEARANCE_TOL_MM:
        return STATUS_CONFIRM
    return None


def _confirm_warning(clearance: float) -> str:
    return f"틈새 {clearance:.3f} mm, 확인 필요"


def _seat(body: StepBody, bore: _Bore, t: float, sign: float, normal, face, kind: str, source: str) -> MountSeat:
    return MountSeat(
        axis_origin=_vec(bore.origin + t * bore.axis),
        axis_dir=_vec(sign * bore.axis),
        seat_normal=_vec(normal),
        bore_diameter=2.0 * bore.radius,
        source=source,
        step_sha256=body.sha256,
        solid=bore.solid,
        bore_faces=bore.faces,
        seat_face=face,
        seat_kind=kind,
    )


def _candidates_for_bore(
    body: StepBody, bore: _Bore, lens_diameter: float, status: str, max_shoulder_gap_mm: float = SEAT_MAX_GAP_MM
) -> list[SeatCandidate]:
    clearance = 2.0 * bore.radius - lens_diameter
    faces = body.solids[bore.solid].faces
    out = []
    for t, index, sign in _shoulders(body, bore, lens_diameter / 2.0, max_shoulder_gap_mm):
        seat = _seat(body, bore, t, sign, faces[index].params["normal"], index, "shoulder", "auto")
        warning = _confirm_warning(clearance) if status == STATUS_CONFIRM else None
        out.append(SeatCandidate(seat, clearance, status, warning))
    if not out:
        seat = _seat(body, bore, bore.t0, 1.0, bore.axis, None, "end", "auto")
        warning = f"안착 턱 없음 — 원통 끝면 사용, {_confirm_warning(clearance)}(면 클릭으로 보정 가능)"
        out.append(SeatCandidate(seat, clearance, STATUS_CONFIRM, warning))
    return out


def find_seat_candidates(
    body: StepBody, lens_diameter: float, windows=None, max_shoulder_gap_mm: float = SEAT_MAX_GAP_MM
) -> SeatSearch:
    """렌즈 외경 `lens_diameter`(mm, 보통 ZMX MEMA·DIAM의 2배)에 맞는 장착부 후보를 찾는다.

    `max_shoulder_gap_mm`은 `SEAT_MAX_GAP_MM`의 조정 가능한 기본값 대신 쓸 값(설정의
    `snap.max_shoulder_gap_mm`)이다.
    """
    windows = windows or SeatWindows()
    candidates, rejected = [], []
    for bore in _bores(body):
        clearance = 2.0 * bore.radius - lens_diameter
        status = _classify(clearance, windows)
        if status is None:
            if -windows.candidate_window_mm <= clearance < -CLEARANCE_TOL_MM:
                rejected.append(RejectedBore(bore.solid, bore.faces, 2.0 * bore.radius, clearance, "외경 > 보어 — 장착 불가"))
            continue
        candidates.extend(_candidates_for_bore(body, bore, lens_diameter, status, max_shoulder_gap_mm))
    kind_order = {"shoulder": 0, "face": 1, "end": 2}
    candidates.sort(
        key=lambda c: (round(c.clearance_mm, 9), kind_order[c.seat.seat_kind], c.seat.solid, c.seat.bore_faces, c.seat.axis_origin)
    )
    return SeatSearch(tuple(candidates), tuple(rejected))


def seat_from_face_click(
    body: StepBody,
    solid: int,
    triangle: int,
    lens_diameter: float,
    *,
    coarse: bool = False,
    windows=None,
    max_shoulder_gap_mm: float = SEAT_MAX_GAP_MM,
) -> SeatCandidate:
    """면 클릭 보정: 피킹한 삼각형 → `tri_face` → 그 면으로 seat를 다시 계산한다(`source = "user"`).

    - 보어 원통을 클릭하면 그 보어로 검출을 다시 해 가장 앞 후보를 쓴다
    - 축에 수직인 평면을 클릭하면 그 평면을 안착면으로 삼고, 그 평면을 지나는 동축 보어 중 c ≥ 0이
      가장 작은 것을 쓴다(사용자가 고른 것이라 창 밖이어도 받되 틈새를 표시한다)
    사용자가 직접 골랐으므로 결과는 `confirmed`다. 외경 > 보어면 `ValueError`.
    """
    part = body.solids[solid]
    tri_face = part.tri_face_coarse if coarse else part.tri_face
    if tri_face is None:
        raise ValueError("거친 메시 tri_face가 없다")
    index = int(tri_face[triangle])
    face = part.faces[index]
    bores = [b for b in _bores(body) if b.solid == solid]
    if face.kind == "cylinder":
        bore = next((b for b in bores if index in b.faces), None)
        if bore is None:
            raise ValueError("보어(안쪽을 향한 원통)가 아닌 원통 면이다")
        clearance = 2.0 * bore.radius - lens_diameter
        if clearance < -CLEARANCE_TOL_MM:
            raise ValueError(f"외경 > 보어 — 장착 불가 (틈새 {clearance:.3f} mm)")
        best = _candidates_for_bore(body, bore, lens_diameter, STATUS_CONFIRM, max_shoulder_gap_mm)[0]
        return SeatCandidate(replace(best.seat, source="user"), clearance, STATUS_CONFIRMED, _confirm_warning(clearance))
    if face.kind != "plane":
        raise ValueError(f"안착면으로 쓸 수 없는 면 종류: {face.kind}")
    options = []
    for bore in bores:
        plane = _plane_on_axis(face, bore.origin, bore.axis)
        clearance = 2.0 * bore.radius - lens_diameter
        if plane is None or clearance < -CLEARANCE_TOL_MM:
            continue
        t = plane[0]
        middle = 0.5 * (bore.t0 + bore.t1)
        sign = 1.0 if middle >= t else -1.0
        options.append((round(clearance, 9), abs(t - middle), bore.faces, bore, t, sign, clearance))
    if not options:
        raise ValueError("클릭한 평면을 지나는 동축 보어(외경 ≤ 보어)가 없다")
    *_, bore, t, sign, clearance = min(options, key=lambda o: o[:3])
    seat = _seat(body, bore, t, sign, face.params["normal"], index, "face", "user")
    return SeatCandidate(seat, clearance, STATUS_CONFIRMED, _confirm_warning(clearance))


# --- _meta/seats ---------------------------------------------------------------------------------


def seats_path(meta_dir, step_sha256: str) -> Path:
    """`<library_root>/_meta/seats/<sha256>.json`."""
    return Path(meta_dir) / "seats" / f"{step_sha256}.json"


def seats_to_json(step_sha256: str, seats) -> str:
    """결정적 JSON(키 정렬, 들여쓰기 2, LF, float repr 왕복). 같은 입력이면 바이트가 같다."""
    for seat in seats:
        if seat.step_sha256 != step_sha256:
            raise ValueError(f"다른 STEP의 seat다: {seat.step_sha256} ≠ {step_sha256}")
    data = {
        "schema_version": SEATS_SCHEMA_VERSION,
        "step_sha256": step_sha256,
        "seats": [seat.to_dict() for seat in seats],
    }
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def save_seats(meta_dir, step_sha256: str, seats) -> bool:
    """`_meta/seats/<sha256>.json`을 임시 파일 + `os.replace`로 원자적으로 쓴다. 썼으면 True.

    폴더를 못 만들거나 임시 파일을 못 쓰거나, OneDrive 동기화·AV 스캐너가 대상 파일을 잠가
    `os.replace`가 실패해도(Windows) 예외를 올리지 않는다 — 경고만 내고 False, 이전 파일은 그대로
    남는다(호출자의 드래그·드롭을 막지 않는다).
    """
    path = seats_path(meta_dir, step_sha256)
    try:
        write_text_atomic(path, seats_to_json(step_sha256, seats))
    except OSError as exc:
        warnings.warn(f"{path}: 저장하지 못했습니다(이전 상태가 남습니다): {exc!r}", SeatsIOWarning, stacklevel=2)
        return False
    return True


def write_text_atomic(path, text: str) -> None:
    """`_meta` JSON을 임시 파일 + `os.replace`로 원자적으로 쓴다(LF). 실패하면 임시 파일을 지우고 `OSError`를
    다시 올린다 — 이전 파일은 그대로 남는다."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_seats(meta_dir, step_sha256: str) -> tuple[MountSeat, ...]:
    """저장된 seat 목록. 파일이 없으면 빈 튜플, 있는데 읽지 못하면 `SeatsUnreadable`.

    "없음"과 "못 읽음"을 가른다 — 못 읽은 파일을 빈 목록으로 보고 덮어쓰면 저장된 seat가 모두 사라지고
    씬의 `<sha>#<번호>` 참조가 엉뚱한 seat를 가리킨다. 파일을 고치는 호출자(seat 추가)는 이것을 쓴다.
    """
    path = seats_path(meta_dir, step_sha256)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return ()
    except OSError as exc:
        raise SeatsUnreadable(path, exc, corrupt=False) from exc
    try:
        data = json.loads(raw.decode("utf-8"))
        if data.get("schema_version") != SEATS_SCHEMA_VERSION or data.get("step_sha256") != step_sha256:
            raise ValueError(f"{path}: schema_version·step_sha256이 맞지 않는다")
        return tuple(MountSeat.from_dict(item) for item in data["seats"])
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SeatsUnreadable(path, exc, corrupt=True) from exc


def load_seats(meta_dir, step_sha256: str) -> tuple[MountSeat, ...]:
    """읽기 전용 호출자용 `read_seats`: 읽지 못하면(손상·입출력 오류) 경고만 내고 빈 튜플 — 한 마운트의
    나쁜 seat 파일이 다른 마운트의 드롭까지 막지 않는다. 이 결과로 파일을 덮어쓰면 안 된다."""
    try:
        return read_seats(meta_dir, step_sha256)
    except SeatsUnreadable as exc:
        warnings.warn(f"{exc.path}: 저장된 장착부를 읽지 못해 무시합니다: {exc.error!r}", SeatsIOWarning, stacklevel=2)
        return ()


def quarantine_seats(path) -> Path | None:
    """손상된 seats 파일을 `<이름>.corrupt-<YYYYmmdd-HHMMSS>`로 옆에 옮긴다. 옮긴 경로, 못 옮기면 None(경고)."""
    path = Path(path)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = path.with_name(f"{path.name}.corrupt-{stamp}")
    if target.exists():
        target = path.with_name(f"{path.name}.corrupt-{stamp}-{uuid.uuid4().hex[:8]}")
    try:
        os.replace(path, target)
    except OSError as exc:
        warnings.warn(f"{path}: 손상된 장착부 파일을 옮기지 못했습니다: {exc!r}", SeatsIOWarning, stacklevel=2)
        return None
    return target


# 같은 StepBody(같은 객체)의 흡수 MeshFace는 한 번만 만든다 — BVH 빌드가 몸체당 수십만 삼각형이다.
# 약한 참조라 몸체가 사라지면 함께 사라진다.
# UI 스레드와 작업 스레드(공차·추적 잡)가 같은 몸체를 동시에 요청해도 한 번만 만들도록 잠금 안에서 확인·생성한다.
_ABSORBERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_ABSORBERS_LOCK = threading.Lock()


def absorber_mesh_face(body: StepBody) -> MeshFace:
    """몸체의 정밀 메시 전부(STEP 파일 좌표)를 한 흡수 메시로. ε = 실제로 쓴 가장 큰 정밀 δ_lin. 스레드 안전."""
    with _ABSORBERS_LOCK:
        cached = _ABSORBERS.get(body)
        if cached is None:
            cached = _ABSORBERS[body] = _build_absorber(body)
        return cached


def _build_absorber(body: StepBody) -> MeshFace:
    epsilon = body.fine_linear_deflection_mm()
    if not math.isfinite(epsilon):
        raise ValueError(f"{body.source_path}: mesh_meta에 정밀 δ_lin 기록이 없어 흡수 메시 ε을 정할 수 없음")
    vertices, triangles, offset = [], [], 0
    for solid in body.solids:
        vertices.append(solid.mesh_fine.vertices)
        triangles.append(solid.mesh_fine.triangles + offset)
        offset += len(solid.mesh_fine.vertices)
    return MeshFace(TriangleMesh(np.concatenate(vertices), np.concatenate(triangles)), float(epsilon))


def absorber_faces(body: StepBody, step_transform=None) -> tuple[ComponentFace, ...]:
    """기구물 부품의 face 목록: 몸체 전체를 흡수 face `"body"` 하나로 (플랜 v0.7 §3.2, M2).

    `step_transform`(STEP 파일 → 부품 로컬 4×4, 없으면 I)은 메시를 옮기지 않고 face 오프셋
    (rotation·xy_offset·z_offset)으로 싣는다 — 그래서 같은 몸체를 쓰는 항목들이 BVH 한 벌을 공유한다.
    """
    m = np.eye(4) if step_transform is None else np.asarray(step_transform, dtype=np.float64).reshape(4, 4)
    rotation = None if np.array_equal(m[:3, :3], np.eye(3)) else tuple(float(v) for v in m[:3, :3].ravel())
    return (
        ComponentFace(
            "body", absorber_mesh_face(body), float(m[2, 3]), None, None, INTERACT_ABSORB,
            rotation=rotation, xy_offset=(float(m[0, 3]), float(m[1, 3])),
        ),
    )
