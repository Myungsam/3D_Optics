"""조립 구속: 렌즈(자식)를 마운트(부모)의 장착부에 스냅 (v0.7 플랜 §3.5).

`Pose`에는 부모가 없다. 그래서 구속은 `Scene.constraints`에 평범한 기록(`SnapConstraint`)으로 두고,
`Assembly`가 씬 자세 이벤트를 구독해 부모가 움직이면 `Scene.set_pose`로 자식 자세를 다시 쓴다.

자식 자세 = 부모 자세 ∘ 장착부 좌표계 ∘ (flip이면 x축 둘레 180°) ∘ 렌즈 안착 오프셋

- 장착부 좌표계(부모 부품 로컬): 원점 = 장착부 축과 안착면의 교점, +z = 축 방향(안착면에서 렌즈
  쪽). 장착부 기록은 STEP 파일 좌표계라(`MountSeat`) 부모 `spec["step_transform"]`(STEP → 부품
  로컬 4×4, 없으면 항등)으로 옮긴다. 축 둘레 회전은 부모 로컬 x축의 투영으로 결정적으로 고정한다
- 렌즈 안착 오프셋: 안착면에 닿는 렌즈 림 가장자리의 축방향 극점(`LensSolid.front_z`·`back_z`를
  림 반경에서 잰 값)을 z = 0에 놓는다. flip이 아니면 앞쪽 최저점, flip이면 뒤쪽 최고점이다.
  렌즈 몸체가 없는 부품은 로컬 원점을 그대로 놓는다

장착부는 이름(`seat_ref`, 예: "<step_sha256>#<seat 번호>")으로 찾는다. `axis_origin`·`axis_dir`
속성을 가진 객체(scene.mechanical.MountSeat)면 되고, 이 모듈은 그 형을 import하지 않는다.
스냅된 (자식, 부모) 쌍은 간섭 검사에서 제외한다(`is_exempt`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from zmx_optics3d.geometry.pose import Pose
from zmx_optics3d.scene.component import Component
from zmx_optics3d.scene.scene import GEOMETRY_CHANGED, POSE_CHANGED, Scene, SceneEvent

SNAP = "snap"
# x축 둘레 180° — rotation_x(π)는 sin π ≈ 1.2e-16이 섞이므로 정확한 값을 쓴다
_FLIP = Pose(np.diag([1.0, -1.0, -1.0]), np.zeros(3))


@dataclass(frozen=True)
class SnapConstraint:
    child: str
    parent: str
    seat_ref: str
    flip: bool = False
    clearance_mm: float | None = None  # 지름 틈새(보어 − 렌즈 외경), 표시용

    def __post_init__(self):
        if self.child == self.parent:
            raise ValueError(f"자기 자신에 스냅할 수 없음: {self.child!r}")


def _unit(vector) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(v)
    if not norm > 0.0:
        raise ValueError("장착부 축 방향이 영벡터")
    return v / norm


def seat_frame(seat, step_transform=None) -> Pose:
    """장착부(STEP 좌표) → 부모 부품 로컬의 장착부 좌표계."""
    m = np.eye(4) if step_transform is None else np.asarray(step_transform, dtype=np.float64).reshape(4, 4)
    origin = m[:3, :3] @ np.asarray(seat.axis_origin, dtype=np.float64) + m[:3, 3]
    z = _unit(m[:3, :3] @ _unit(seat.axis_dir))
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = ref - (ref @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return Pose(np.column_stack((x, y, z)), origin)


def seating_offset(component: Component, flip: bool) -> float:
    """안착면에 닿는 렌즈 가장자리의 부품 로컬 z. 렌즈 몸체가 없으면 0."""
    if not component.solids:
        return 0.0
    offsets = component.solid_z_offsets or (0.0,) * len(component.solids)
    if flip:
        return max(z + s.back_z(s.radius) for s, z in zip(component.solids, offsets))
    return min(z + s.front_z(s.radius) for s, z in zip(component.solids, offsets))


class Assembly:
    """씬의 스냅 구속을 유지한다. `close()`로 구독을 끊는다."""

    def __init__(self, scene: Scene, seats: Mapping[str, object] | None = None):
        self.scene = scene
        self._seats: dict[str, object] = dict(seats or {})
        self._applying: set[str] = set()  # 재진입 방지 — 순환 구속을 RecursionError 대신 깨끗이 거부
        self._unsubscribe: Callable[[], None] | None = scene.subscribe(self._on_event)

    def close(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None

    def register_seat(self, seat_ref: str, seat) -> None:
        self._seats[seat_ref] = seat

    def seats(self) -> dict[str, object]:
        """등록된 seat_ref → 장착부(복사본). 공차 사양 만들기가 장착부 좌표계를 쓰려고 읽는다."""
        return dict(self._seats)

    def constraints(self) -> list[SnapConstraint]:
        return list(self.scene.constraints)

    def constraint_of(self, child: str) -> SnapConstraint | None:
        return next((c for c in self.scene.constraints if c.child == child), None)

    def snap(self, child: str, parent: str, seat_ref: str, flip: bool = False, clearance_mm: float | None = None) -> SnapConstraint:
        """자식을 부모 장착부에 붙이고 자세를 바로 갱신한다. 자식은 부모를 하나만 가진다."""
        self.scene.item(child), self.scene.item(parent)  # 없는 항목이면 KeyError
        if seat_ref not in self._seats:
            raise KeyError(f"등록되지 않은 장착부: {seat_ref!r}")
        constraint = SnapConstraint(child, parent, seat_ref, flip, clearance_mm)
        if self.constraint_of(child) is not None:
            raise ValueError(f"{child!r}은 이미 스냅되어 있음")
        ancestor = parent
        while (up := self.constraint_of(ancestor)) is not None:
            if up.parent == child:
                raise ValueError(f"순환 스냅: {child!r} → {parent!r}")
            ancestor = up.parent
        self.scene.constraints.append(constraint)
        self._apply(constraint)
        return constraint

    def unsnap(self, child: str) -> None:
        self.scene.constraints[:] = [c for c in self.scene.constraints if c.child != child]

    def child_pose(self, constraint: SnapConstraint, component: Component | None = None) -> Pose:
        """자식 자세. `component`를 주면 씬의 자식 대신 그 부품으로 안착 오프셋을 잰다(v0.19 지정 미리 보기)."""
        parent = self.scene.item(constraint.parent)
        child = component if component is not None else self.scene.item(constraint.child).component
        seat = seat_frame(self._seats[constraint.seat_ref], parent.component.spec.get("step_transform"))
        placed = seat.compose(_FLIP) if constraint.flip else seat
        z0 = seating_offset(child, constraint.flip)
        return parent.pose.compose(placed.compose(Pose(np.eye(3), (0.0, 0.0, -z0))))

    def is_exempt(self, a: str, b: str) -> bool:
        return frozenset((a, b)) in self.exempt_pairs()

    def exempt_pairs(self) -> frozenset[frozenset[str]]:
        return frozenset(frozenset((c.child, c.parent)) for c in self.scene.constraints)

    def refresh(self) -> None:
        """장착부를 아는 구속 전부를 다시 적용한다(씬을 불러온 뒤 장착부를 등록하고 부른다)."""
        for constraint in list(self.scene.constraints):
            if constraint.seat_ref in self._seats:
                self._apply(constraint)

    def _apply(self, constraint: SnapConstraint) -> None:
        """자식 자세를 갱신한다.

        이미 적용 중인 자식을 다시 적용하려 하면(POSE_CHANGED 사슬이 스스로에게 돌아옴, 즉 순환)
        `refresh`가 RecursionError로 죽는 대신 깨끗이 실패한다 — `io.scene_io._validate_v2`가
        불러오기 시점에 순환을 이미 거부하지만, 이 재진입 방지는 `Assembly.snap`을 거치지 않고
        `scene.constraints`를 직접 건드린 경우를 위한 방어선이다.
        """
        if constraint.child in self._applying:
            raise ValueError(f"순환 스냅(적용 중 재진입): {constraint.child!r}")
        self._applying.add(constraint.child)
        try:
            self.scene.set_pose(constraint.child, self.child_pose(constraint))
        finally:
            self._applying.discard(constraint.child)

    def _on_event(self, event: SceneEvent) -> None:
        if event.kind == GEOMETRY_CHANGED:
            names = {item.name for item in self.scene.all_items()}  # 원본 — 꺼진 끝점의 구속은 지우지 않는다(연쇄 없음)
            self.scene.constraints[:] = [c for c in self.scene.constraints if c.child in names and c.parent in names]
        elif event.kind == POSE_CHANGED:
            # 자식 set_pose도 이벤트를 내므로 손자 구속은 재귀로 따라온다(순환은 snap에서 거부)
            # 장착부가 아직 등록되지 않은 구속(불러온 직후)은 건너뛴다 — refresh()가 나중에 맞춘다
            for constraint in [c for c in self.scene.constraints if c.parent == event.item and c.seat_ref in self._seats]:
                self._apply(constraint)
