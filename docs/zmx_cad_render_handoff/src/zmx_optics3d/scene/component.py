"""부품 기하: face 목록과 렌더용 솔리드.

좌표는 부품 로컬이다(첫 광학면 정점 = 원점, +z = ZMX 광축). 각 face는 법선 반대쪽(minus)과
법선 쪽(plus) 매질 이름을 가진다. Sag·Annulus face의 법선은 +z, Cylinder(림)는 바깥쪽이다.
매질 이름이 None이면 공기다.

face 로컬 → 부품 로컬 변환은 X = R·x + (0, 0, z_offset)이다. rotation이 None이면 R = I다.
Component.spec은 씬 저장용 재구성 정보다: {"zmx": 경로} 또는 {"element": 키, "params": {...}},
그리고 선택 항목 "coatings": {face 이름: 코팅 이름}. v0.7부터 STEP 참조("step"·"step_transform" 등,
io/scene_io.py 머리말)도 여기 실린다.

Component.body는 STEP 몸체(StepBody, 렌더·간섭 전용)다. 패킹 대상이 아니고 비교에서도 빠진다 —
광학 부품은 faces가 ZMX 유래 그대로다. 기구물은 v0.7 M2부터 몸체 메시를 흡수 face
(`MeshFace`, `FACE_MESH`, 상호작용은 INTERACT_ABSORB만)로 싣는다 — `scene.mechanical.absorber_faces`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from zmx_optics3d.geometry.faces import (
    FACE_ANNULUS,
    FACE_BICONIC,
    FACE_CYLINDER,
    FACE_ODD_ASPHERE,
    FACE_SAG,
    FACE_MESH,
    FACE_TOROID,
    AnnulusFace,
    BiconicFace,
    CylinderFace,
    OddAsphereFace,
    SagFace,
    ToroidFace,
)
from zmx_optics3d.geometry.mesh_bvh import MeshFace
from zmx_optics3d.geometry.solids import LensSolid

if TYPE_CHECKING:
    from zmx_optics3d.geometry.mesh_body import StepBody

INTERACT_REFRACT = 1  # 굴절 + Fresnel 분기(코팅이 있으면 코팅 R(λ))
INTERACT_REFLECT = 2  # 이상 거울(완전 도체: r_s = −1, r_p = +1)
INTERACT_ABSORB = 3  # 흡수(렌즈 림·평탄환·조리개·빔 덤프)
INTERACT_DETECT_ABSORB = 4  # 흡수형 검출면: 기록 후 종료
INTERACT_DETECT_TRANSMIT = 5  # 투과형 검출면: 기록만 하고 그대로 진행, 원장에서 제외
INTERACT_SPLIT = 6  # 두께 0 무편광 빔 스플리터, interaction_params[0] = 파워 반사율
# 평면 반사 회절격자. interaction_params = (홈 밀도 [1/mm], 차수 m, 회절 효율, 예비)
# 홈은 face 로컬 y축과 나란하고 분산은 face 로컬 x 방향이다(§1.2 격자 위상 2πm·x/d).
INTERACT_GRATING = 7
# 두께 0 선편광자. interaction_params = (투과축 각 [rad], 소광비(직교축 파워 누설), 예비, 예비)
INTERACT_POLARIZER = 8
# 두께 0 파장판(위상지연자). interaction_params = (빠른축 각 [rad], 위상지연 δ [rad], 예비, 예비)
# 축 각은 face 로컬 x축에서 잰다(격자의 홈 수직 방향과 같은 기준).
INTERACT_WAVEPLATE = 9
# 두께 0 편광 빔 스플리터. interaction_params = (s 파워 반사율, p 파워 반사율, 예비, 예비)
# s·p는 **입사면 기준**이라 소자 축이 없다(편광자·파장판과 다른 점이다).
INTERACT_PBS = 10
# 평면 투과 회절격자. interaction_params는 INTERACT_GRATING과 같다(홈 밀도, 차수, 효율, 예비).
# 반사형과 달리 **양쪽 매질이 다를 수 있고**, 회절 광선이 면을 지나 반대편으로 나간다.
# 가지 0 = m차 회절 투과, 가지 1 = 0차 투과다. 계면 Fresnel 반사는 다루지 않는다 —
# 반사형이 투과를 다루지 않는 것과 같은 수준의 근사이고, 면당 가지 2개 불변식을 지킨다.
INTERACT_GRATING_TRANSMIT = 11

N_INTERACTION_PARAMS = 4

# 코팅 종류(컴파일된 coating_kind 배열의 값).
# 표는 파장별 스칼라 R이라 입사각·편광 축이 없다. 다층막은 층을 그대로 실어 보내
# 커널이 광선마다 TMM을 푼다 — 그래야 입사각과 편광이 실제로 반영된다.
COATING_TABLE = 0
COATING_STACK = 1


@dataclass(frozen=True)
class ComponentFace:
    name: str
    face: SagFace | BiconicFace | OddAsphereFace | ToroidFace | CylinderFace | AnnulusFace | MeshFace
    z_offset: float
    minus_medium: str | None
    plus_medium: str | None
    interaction: int
    solid: int = -1
    rotation: tuple[float, ...] | None = None  # 3×3 행 우선 9개
    interaction_params: tuple[float, ...] = ()
    rect_aperture: tuple[float, float] | None = None  # (반폭, 반높이), Sag·Biconic face 전용
    coating: str | None = None  # 코팅 이름(compile_scene의 coatings에서 찾음), None = 무코팅
    ellipse_aperture: tuple[float, float] | None = None  # (반축 x, 반축 y), Sag·Biconic face 전용
    # face 로컬 원점의 부품 좌표 x·y 어긋남. z는 z_offset이 맡는다(위치상 여기 있는 것은
    # dataclass 기본값 규칙 때문이고, 의미는 z_offset과 한 쌍이다). COORDBRK XDEC·YDEC가 쓴다.
    xy_offset: tuple[float, float] = (0.0, 0.0)
    # 이 면이 조리개(ZMX STOP)인지. 근축 출사동이 조리개의 상이라 scene.paraxial이 읽는다.
    # 처방 변환(seq_to_3d)이 채우고, 직접 만든 요소(elements)는 표시하지 않는다.
    is_stop: bool = False
    # 조리개 중심을 face 정점에서 옮긴 양 (x, y) mm. OAP처럼 모면의 일부만 쓰는 배치가 쓴다.
    # xy_offset과 다르다 — 이건 면(정점·sag)은 그대로 두고 통과 영역만 옮긴다.
    aperture_offset: tuple[float, float] = (0.0, 0.0)
    # 원형 유효경 반경 mm. None이면 face의 semi_aperture(외접 원)가 곧 통과 경계다.
    # 이심이 있으면 반드시 함께 준다 — 이심된 원이 semi_aperture 안에 들어가야 한다.
    circular_aperture: float | None = None
    # 격자 편광별 회절 효율 표: (λ_air 노드 µm 오름차순, eff_s, eff_p). None이면 표가 없고
    # interaction_params의 스칼라 효율을 두 편광에 같이 쓴다. face가 들고 있는 이유는 컴파일이
    # face 목록만 훑기 때문이다 — 요소 객체는 Component.spec에만 남아 face에서 닿지 않는다.
    # 코팅처럼 이름으로 공유하지 않는다: 효율 곡선은 그 격자 하나의 성질이다.
    grating_efficiency: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]] | None = None

    def __post_init__(self):
        if self.rotation is not None and len(self.rotation) != 9:
            raise ValueError(f"{self.name}: rotation은 3×3 행렬 9개 값")
        if len(self.interaction_params) > N_INTERACTION_PARAMS:
            raise ValueError(f"{self.name}: 상호작용 파라미터는 최대 {N_INTERACTION_PARAMS}개")
        shaped = (self.rect_aperture, self.ellipse_aperture)
        curved = SagFace | BiconicFace | OddAsphereFace | ToroidFace
        if any(a is not None for a in shaped) and not isinstance(self.face, curved):
            raise ValueError(f"{self.name}: 사각·타원 조리개는 곡면 face(Sag·Biconic·OddAsphere·Toroid)에만 쓸 수 있음")
        if all(a is not None for a in shaped):
            raise ValueError(f"{self.name}: 사각 조리개와 타원 조리개를 함께 쓸 수 없음")
        if self.coating is not None and self.interaction != INTERACT_REFRACT:
            raise ValueError(f"{self.name}: 코팅은 굴절면에만 지정할 수 있음")
        # 메시는 삼각화 현이라 법선·곡률이 광학 품질이 아니다 — 광선을 끝내는 흡수만 허용한다
        if isinstance(self.face, MeshFace) and self.interaction != INTERACT_ABSORB:
            raise ValueError(f"{self.name}: 메시 face는 흡수(INTERACT_ABSORB)만 쓸 수 있음")

    @property
    def kind(self) -> int:
        if isinstance(self.face, SagFace):
            return FACE_SAG
        if isinstance(self.face, BiconicFace):
            return FACE_BICONIC
        if isinstance(self.face, OddAsphereFace):
            return FACE_ODD_ASPHERE
        if isinstance(self.face, ToroidFace):
            return FACE_TOROID
        if isinstance(self.face, CylinderFace):
            return FACE_CYLINDER
        if isinstance(self.face, AnnulusFace):
            return FACE_ANNULUS
        if isinstance(self.face, MeshFace):
            return FACE_MESH
        raise TypeError(f"알 수 없는 face 종류: {type(self.face).__name__}")


@dataclass(frozen=True)
class Component:
    name: str
    faces: tuple[ComponentFace, ...]
    solids: tuple[LensSolid, ...] = ()
    solid_z_offsets: tuple[float, ...] = ()
    description: str = ""
    glass_models: tuple[tuple[str, float | None, float | None], ...] = ()  # (유리 이름, ZMX 모델 nd, vd)
    spec: dict = field(default_factory=dict, compare=False)
    body: StepBody | None = field(default=None, compare=False, repr=False)

    def face(self, name: str) -> ComponentFace:
        for face in self.faces:
            if face.name == name:
                return face
        raise KeyError(f"{self.name}: face {name!r} 없음")

    def with_coatings(self, coatings: Mapping[str, str | None]) -> Component:
        """face 이름별 코팅을 지정한 새 부품. 값이 None이면 무코팅으로 되돌린다."""
        unknown = set(coatings) - {face.name for face in self.faces}
        if unknown:
            raise KeyError(f"{self.name}: 없는 face {sorted(unknown)}")
        faces = tuple(replace(face, coating=coatings[face.name]) if face.name in coatings else face for face in self.faces)
        merged = {**self.spec.get("coatings", {}), **coatings}
        spec = {**self.spec, "coatings": {name: coating for name, coating in merged.items() if coating is not None}}
        return replace(self, faces=faces, spec=spec)
