"""STEP 몸체의 OCC 없는 표현 (v0.7 플랜 §3.1).

`io/step_reader.py`(L3, OCP를 import하는 유일한 모듈)가 STEP을 읽어 이 dataclass로 바꿔 넘긴다.
여기에는 OCC 객체가 없다 — numpy 배열과 평범한 float·튜플만 담는다.

- 좌표·길이 단위는 mm, **STEP 파일 좌표계**(부품 로컬 변환은 호출자가 따로 든다)
- `StepSolid.tri_face[i]` = 정밀 메시 삼각형 i가 속한 B-rep 면 번호(`faces` 색인) — 면 클릭 보정(§3.5)
- `StepFace.params`는 면 종류별 해석 파라미터(아래 `FACE_PARAM_KEYS`). 방향이 있는 벡터는 단위벡터,
  원통·원뿔·원환의 `sense`는 +1이면 바깥 법선이 축에서 멀어지는 쪽(보스·외경), −1이면 축 쪽(보어·구멍)
- 평면 `normal`은 면 방향(orientation)을 반영한 **재료 바깥쪽** 법선

이 모듈은 렌더 라이브러리를 쓰지 않는다.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from zmx_optics3d.geometry.solids import TriangleMesh

FACE_KINDS = ("plane", "sphere", "cylinder", "cone", "torus", "bspline", "other")
FACE_PARAM_KEYS = {
    "plane": ("origin", "normal"),
    "sphere": ("center", "radius"),
    "cylinder": ("origin", "axis", "radius", "sense", "t_range"),
    "cone": ("origin", "axis", "radius", "semi_angle", "sense", "t_range"),
    "torus": ("center", "axis", "major_radius", "minor_radius", "sense"),
    "bspline": (),
    "other": (),
}


@dataclass(frozen=True)
class MeshLevel:
    """삼각화 선형 편차 δ_lin(mm)·각도 편차 δ_ang(rad)와 몸체별 삼각형 예산."""

    linear_deflection_mm: float
    angular_deflection_rad: float
    triangle_budget: int


@dataclass(frozen=True)
class MeshSettings:
    """정밀(추적·놓을 때 재검사)·거친(드래그 간섭 전용) 삼각화 설정. 기본값은 §3.1."""

    fine: MeshLevel = MeshLevel(0.002, 0.05, 300_000)
    coarse: MeshLevel = MeshLevel(0.2, 0.5, 20_000)

    def as_dict(self) -> dict:
        return {
            name: {
                "linear_deflection_mm": float(level.linear_deflection_mm),
                "angular_deflection_rad": float(level.angular_deflection_rad),
                "triangle_budget": int(level.triangle_budget),
            }
            for name, level in (("fine", self.fine), ("coarse", self.coarse))
        }

    def key(self) -> str:
        """메시 캐시 파일 이름에 쓰는 결정적 해시(16 hex)."""
        text = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, eq=False)
class StepFace:
    """B-rep 면 하나. `samples`는 면 위(경계 안쪽) 점 (K, 3) mm."""

    kind: str
    params: dict
    area: float
    samples: np.ndarray

    def __post_init__(self):
        if self.kind not in FACE_KINDS:
            raise ValueError(f"면 종류는 {FACE_KINDS} 중 하나여야 한다: {self.kind!r}")


@dataclass(frozen=True, eq=False)
class StepSolid:
    """몸체(solid) 하나의 정밀·거친 메시와 B-rep 면 목록."""

    mesh_fine: TriangleMesh
    mesh_coarse: TriangleMesh
    faces: tuple[StepFace, ...]
    tri_face: np.ndarray  # (T_fine,) int32 — 정밀 메시 삼각형 → faces 색인
    tri_face_coarse: np.ndarray | None = None  # (T_coarse,) int32, 없으면 None

    def __post_init__(self):
        if len(self.tri_face) != len(self.mesh_fine.triangles):
            raise ValueError("tri_face 길이가 정밀 메시 삼각형 수와 다르다")
        if self.tri_face_coarse is not None and len(self.tri_face_coarse) != len(self.mesh_coarse.triangles):
            raise ValueError("tri_face_coarse 길이가 거친 메시 삼각형 수와 다르다")

    def face_of_triangle(self, triangle: int) -> StepFace:
        return self.faces[int(self.tri_face[triangle])]

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """정밀 메시 정점의 축 정렬 경계 (min(3), max(3))."""
        vertices = self.mesh_fine.vertices
        return vertices.min(axis=0), vertices.max(axis=0)


@dataclass(frozen=True, eq=False)
class StepBody:
    """STEP 파일 하나.

    - `unit_scale`: 파일 길이 단위 1이 몇 mm인지(mm 파일 1.0, 인치 파일 25.4)
    - `mesh_meta`: 삼각화 기록. `{"settings": MeshSettings.as_dict(), "solids": [{"fine": {...},
      "coarse": {...}}, ...], "slivers": [...]}` — 각 수준은 실제로 쓴 `linear_deflection_mm`·
      `angular_deflection_rad`·`step`(예산 초과 단계, 0이면 설정 그대로)·`triangles`
    - `lod`: "fine"(보통) 또는 "coarse"(v0.18 거친 메시 먼저 — `io.step_reader.read_step_coarse`: 정밀 칸에도 거친 메시가
      들어 있고 얇은 벽 검사 전이다. 정밀 메시가 오면 바뀐다)
    """

    solids: tuple[StepSolid, ...]
    source_path: str
    sha256: str
    unit_scale: float
    mesh_meta: dict = field(default_factory=dict)
    lod: str = "fine"

    def fine_linear_deflection_mm(self) -> float:
        """몸체들 중 실제로 쓴 가장 큰 정밀 δ_lin — `FACE_MESH` ε(§3.2)과 비네팅 오차 상계에 쓴다."""
        used = [solid["fine"]["linear_deflection_mm"] for solid in self.mesh_meta.get("solids", ())]
        return max(used) if used else float("nan")

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lows, highs = zip(*(solid.bounds() for solid in self.solids))
        return np.min(lows, axis=0), np.max(highs, axis=0)
