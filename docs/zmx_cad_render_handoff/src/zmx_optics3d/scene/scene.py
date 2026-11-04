"""씬 그래프: 이름 붙은 항목(부품)·광원과 전역 자세.

항목 추가·제거는 기하 변경, 자세 설정은 자세 변경, 광원 추가·제거·자세 설정은 광원 변경 이벤트다.
컴파일러는 같은 씬(uid)이고 기하 리비전이 같으면 기하 배열을 재사용하고 자세 배열만 다시 만든다.
광원은 PackedScene에 들어가지 않으므로 기하·자세 리비전을 바꾸지 않는다. 스냅샷은 새 uid를 받는다.

constraints는 조립 구속(scene.assembly.SnapConstraint) 목록이다. 씬은 내용을 해석하지 않고 들고만
있다 — 저장(io.scene_io)과 스냅샷이 함께 옮기고, 자세 갱신은 scene.assembly.Assembly가 맡는다.

관측면(v0.20)은 이름 붙은 `ObservationPlane`과 자세다. 사용자 항목이 아니라 PackedScene에 들어가지 않고, 컴파일 기하·자세
리비전을 바꾸지 않는다. 대신 광원 변경은 `source_revision`, 관측면 변경은 `observation_revision`을 올린다(결과의 낡음
판정과 관측 계산 캐시 키에 쓴다). 스냅샷은 관측면과 두 카운터도 옮긴다.

광원은 sources 패키지 객체처럼 spectrum() → (λ_air[], 가중치[])와 ray_arrays(pose) → 배열 묶음
메서드를 제공해야 한다(플랜 §4.1). 단색 광원도 예외가 아니라 길이 1 배열로 답한다.

활성 규칙(v1.2): 항목·광원·관측면은 `enabled` 플래그를 가진다(기본 켜짐). `items()`·`sources()`·`observations()`·
`wavelengths()`는 **활성 항목만** 삽입 순서로 돌려준다 — 계산 계층은 이 기본 접근자를 쓰므로 꺼진 항목은 지운 씬과
같은 열거(같은 번호·파장 축)를 얻는다. `active_*()`는 같은 결과의 별칭(앱 계층이 의도를 드러내려고 쓴다)이고, 원본
전체는 `all_*()`, 이름 존재는 `has_name(kind, name)`로 읽는다. 이름 조회(`item()` 등)·제거·자세 설정·교체는 꺼진
항목에도 그대로 동작한다. 구속은 `constraints`가 원본(조립·저장)이고 `active_constraints()`는 양 끝이 모두 활성인 것만
(분석용)이다. 켜고 끄기는 `set_enabled`이고, 부모를 꺼도 자식 자세·구속은 그대로다(연쇄 없음).

이름 혼동 주의: `BeamDisplay.enabled`(analysis/beam_display.py)는 "튜브 표시" 여부이고, 씬 JSON의
`optical_spec.active`·`optical_spec_inactive`(io/scene_io.py)는 "광학 사양 지정 여부"다 — 둘 다 이 활성 플래그와 무관하다.
"""

from __future__ import annotations

import copy
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from zmx_optics3d.geometry.pose import Pose
from zmx_optics3d.scene.component import Component
from zmx_optics3d.scene.observation import ObservationPlane

GEOMETRY_CHANGED = "geometry"
POSE_CHANGED = "pose"
SOURCE_CHANGED = "source"
OBSERVATION_CHANGED = "observation"

# set_enabled·has_name의 종류 이름
ENABLE_PART = "part"
ENABLE_SOURCE = "source"
ENABLE_PLANE = "plane"


@dataclass(frozen=True)
class SceneEvent:
    kind: str
    item: str
    geometry_revision: int
    pose_revision: int


@dataclass
class SceneItem:
    name: str
    component: Component
    pose: Pose
    enabled: bool = True


@dataclass
class ObservationItem:
    name: str
    plane: ObservationPlane
    pose: Pose
    enabled: bool = True


@dataclass
class SourceItem:
    name: str
    source: object
    pose: Pose
    laser_ref: dict | None = None  # 레이저 사양 참조 {vendor, part, wavelength_um} (씬 JSON v2)
    enabled: bool = True


class Scene:
    def __init__(self):
        self.uid = uuid.uuid4().hex
        self._items: dict[str, SceneItem] = {}
        self._sources: dict[str, SourceItem] = {}
        self._observations: dict[str, ObservationItem] = {}
        self._listeners: list[Callable[[SceneEvent], None]] = []
        self.constraints: list = []
        self.geometry_revision = 0
        self.pose_revision = 0
        self.source_revision = 0
        self.observation_revision = 0

    def subscribe(self, callback: Callable[[SceneEvent], None]) -> Callable[[], None]:
        self._listeners.append(callback)
        return lambda: self._listeners.remove(callback)

    def _emit(self, kind: str, item: str) -> None:
        event = SceneEvent(kind, item, self.geometry_revision, self.pose_revision)
        for callback in list(self._listeners):
            callback(event)

    def add(self, name: str, component: Component, pose: Pose | None = None, *, enabled: bool = True) -> None:
        if name in self._items:
            raise ValueError(f"이미 있는 항목: {name!r}")
        self._items[name] = SceneItem(name, component, pose or Pose.identity(), enabled)
        self.geometry_revision += 1
        self._emit(GEOMETRY_CHANGED, name)

    def remove(self, name: str) -> None:
        del self._items[name]
        self.geometry_revision += 1
        self._emit(GEOMETRY_CHANGED, name)

    def replace_component(self, name: str, component: Component) -> None:
        """항목의 부품을 바꾼다(자세 유지). 기하 변경 이벤트다 — 예: 정밀 메시로 바꾼 몸체(v0.18)."""
        self._items[name].component = component
        self.geometry_revision += 1
        self._emit(GEOMETRY_CHANGED, name)

    def set_pose(self, name: str, pose: Pose) -> None:
        self._items[name].pose = pose
        self.pose_revision += 1
        self._emit(POSE_CHANGED, name)

    def item(self, name: str) -> SceneItem:
        return self._items[name]

    def items(self) -> list[SceneItem]:
        """활성 항목만, 삽입 순서."""
        return [i for i in self._items.values() if i.enabled]

    def active_items(self) -> list[SceneItem]:
        """`items()`와 같다(앱 계층용 명시 이름)."""
        return self.items()

    def all_items(self) -> list[SceneItem]:
        """꺼진 것까지 전부, 삽입 순서."""
        return list(self._items.values())

    def add_source(self, name: str, source: object, pose: Pose | None = None, laser_ref: dict | None = None,
                   *, enabled: bool = True) -> None:
        if name in self._sources:
            raise ValueError(f"이미 있는 광원: {name!r}")
        if not (callable(getattr(source, "spectrum", None)) and callable(getattr(source, "ray_arrays", None))):
            raise TypeError("광원은 spectrum() → (λ_air[], 가중치[])와 ray_arrays(pose) 메서드를 제공해야 함")
        self._sources[name] = SourceItem(name, source, pose or Pose.identity(), laser_ref, enabled)
        self.source_revision += 1
        self._emit(SOURCE_CHANGED, name)

    def remove_source(self, name: str) -> None:
        del self._sources[name]
        self.source_revision += 1
        self._emit(SOURCE_CHANGED, name)

    def set_source_pose(self, name: str, pose: Pose) -> None:
        self._sources[name].pose = pose
        self.source_revision += 1
        self._emit(SOURCE_CHANGED, name)

    def replace_source(self, name: str, source: object) -> None:
        """광원 파라미터를 바꾼다(자세·laser_ref 유지). 광원 변경 이벤트다."""
        if not (callable(getattr(source, "spectrum", None)) and callable(getattr(source, "ray_arrays", None))):
            raise TypeError("광원은 spectrum() → (λ_air[], 가중치[])와 ray_arrays(pose) 메서드를 제공해야 함")
        self._sources[name].source = source
        self.source_revision += 1
        self._emit(SOURCE_CHANGED, name)

    def source(self, name: str) -> SourceItem:
        return self._sources[name]

    def sources(self) -> list[SourceItem]:
        """활성 광원만, 삽입 순서."""
        return [s for s in self._sources.values() if s.enabled]

    def active_sources(self) -> list[SourceItem]:
        """`sources()`와 같다(앱 계층용 명시 이름)."""
        return self.sources()

    def all_sources(self) -> list[SourceItem]:
        """꺼진 것까지 전부, 삽입 순서."""
        return list(self._sources.values())

    def add_observation(self, name: str, plane: ObservationPlane, pose: Pose | None = None, *, enabled: bool = True) -> None:
        if name in self._observations:
            raise ValueError(f"이미 있는 관측면: {name!r}")
        if not isinstance(plane, ObservationPlane):
            raise TypeError("관측면은 ObservationPlane")
        self._observations[name] = ObservationItem(name, plane, pose or Pose.identity(), enabled)
        self.observation_revision += 1
        self._emit(OBSERVATION_CHANGED, name)

    def remove_observation(self, name: str) -> None:
        del self._observations[name]
        self.observation_revision += 1
        self._emit(OBSERVATION_CHANGED, name)

    def set_observation_pose(self, name: str, pose: Pose) -> None:
        self._observations[name].pose = pose
        self.observation_revision += 1
        self._emit(OBSERVATION_CHANGED, name)

    def replace_observation(self, name: str, plane: ObservationPlane) -> None:
        if not isinstance(plane, ObservationPlane):
            raise TypeError("관측면은 ObservationPlane")
        self._observations[name].plane = plane
        self.observation_revision += 1
        self._emit(OBSERVATION_CHANGED, name)

    def observation(self, name: str) -> ObservationItem:
        return self._observations[name]

    def observations(self) -> list[ObservationItem]:
        """활성 관측면만, 삽입 순서."""
        return [o for o in self._observations.values() if o.enabled]

    def active_observations(self) -> list[ObservationItem]:
        """`observations()`와 같다(앱 계층용 명시 이름)."""
        return self.observations()

    def all_observations(self) -> list[ObservationItem]:
        """꺼진 것까지 전부, 삽입 순서."""
        return list(self._observations.values())

    def _table(self, kind: str) -> dict:
        if kind == ENABLE_PART:
            return self._items
        if kind == ENABLE_SOURCE:
            return self._sources
        if kind == ENABLE_PLANE:
            return self._observations
        raise ValueError(f"알 수 없는 종류: {kind!r}")

    def has_name(self, kind: str, name: str) -> bool:
        """꺼진 것까지 포함해 그 종류에 이름이 있는지. 모르는 종류면 ValueError."""
        return name in self._table(kind)

    def active_constraints(self) -> list:
        """자식·부모가 모두 있고 활성인 구속만, 순서 유지(분석용). 원본은 `constraints`."""
        def on(name: str) -> bool:
            item = self._items.get(name)
            return item is not None and item.enabled
        return [c for c in self.constraints if on(c.child) and on(c.parent)]

    def set_enabled(self, changes: Iterable[tuple[str, str, bool]]) -> frozenset[str]:
        """(종류, 이름, 켬) 목록을 한꺼번에 적용하고 바뀐 종류 집합을 돌려준다.

        먼저 전부 검사한다 — 모르는 종류는 ValueError, 없는 이름은 KeyError, bool이 아닌 값은 TypeError이고 이때는 아무것도
        바꾸지 않는다.
        값이 실제로 바뀌는 것만 적용하고, 바뀐 종류마다 리비전(부품 geometry, 광원 source, 관측면 observation)을
        한 번 올린 뒤, 모든 적용이 끝나고 종류마다 이벤트를 한 번(GEOMETRY → SOURCE → OBSERVATION 순) 낸다.
        이벤트 item은 그 종류에서 하나만 바뀌었으면 그 이름, 여럿이면 "". 아무것도 안 바뀌면 이벤트도 없다.
        """
        resolved = []
        for kind, name, enabled in list(changes):
            table = self._table(kind)
            if name not in table:
                raise KeyError(name)
            if not isinstance(enabled, bool):
                raise TypeError(f"켬/끔 값은 bool이어야 함: {enabled!r}")
            resolved.append((kind, table[name], enabled))
        before = {(kind, entry.name): entry.enabled for kind, entry, _ in resolved}
        for _, entry, enabled in resolved:
            entry.enabled = enabled
        changed: dict[str, list[str]] = {}
        for kind, entry, _ in resolved:
            if entry.enabled != before[(kind, entry.name)] and entry.name not in changed.get(kind, ()):
                changed.setdefault(kind, []).append(entry.name)
        kinds = ((ENABLE_PART, "geometry_revision", GEOMETRY_CHANGED), (ENABLE_SOURCE, "source_revision", SOURCE_CHANGED),
                 (ENABLE_PLANE, "observation_revision", OBSERVATION_CHANGED))
        for kind, revision, _ in kinds:
            if kind in changed:
                setattr(self, revision, getattr(self, revision) + 1)
        for kind, _, event in kinds:
            if kind in changed:
                names = changed[kind]
                self._emit(event, names[0] if len(names) == 1 else "")
        return frozenset(changed)

    def wavelengths(self) -> list[float]:
        """활성 광원 스펙트럼의 파장(공기 중 µm)을 중복 없이 오름차순으로.

        단색 광원은 선이 하나뿐이라 예전과 값이 같다. 여기서 모은 float64 값이 그대로
        `compile_scene`의 파장 축이 되고, `RayBatch.from_scene`이 같은 값으로 번호를 찾는다.
        """
        values: set[float] = set()
        for item in self.sources():
            lambdas, _ = item.source.spectrum()
            values.update(float(lam) for lam in lambdas)
        return sorted(values)

    def snapshot(self, share_components: bool = False) -> Scene:
        """구독자를 제외한 복사(새 uid). 공차·최적화가 편집 중인 씬과 독립적으로 쓴다.

        기본은 깊은 복사다. `share_components`면 항목·광원 목록과 자세·구속만 새로 만들고 부품·광원 객체(STEP 메시·BVH
        포함)는 공유한다 — 부품·Pose는 바꾸지 않고 갈아 끼우는 값이라 자세 편집은 원본에 닿지 않는다. 큰 STEP 조립을
        UI 스레드에서 넘길 때 쓴다(v0.8 리뷰 V4).
        """
        clone = Scene()
        if share_components:
            clone._items = {name: SceneItem(i.name, i.component, i.pose, i.enabled) for name, i in self._items.items()}
            clone._sources = {name: SourceItem(s.name, s.source, s.pose, None if s.laser_ref is None else dict(s.laser_ref),
                                               s.enabled)
                              for name, s in self._sources.items()}
        else:
            clone._items = copy.deepcopy(self._items)
            clone._sources = copy.deepcopy(self._sources)
        clone._observations = {name: ObservationItem(o.name, o.plane, o.pose, o.enabled)
                               for name, o in self._observations.items()}
        clone.constraints = list(self.constraints)
        clone.geometry_revision = self.geometry_revision
        clone.pose_revision = self.pose_revision
        clone.source_revision = self.source_revision
        clone.observation_revision = self.observation_revision
        return clone
