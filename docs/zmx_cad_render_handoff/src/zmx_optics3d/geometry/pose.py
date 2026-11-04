"""6DOF 자세: 회전행렬 + 평행이동, 피벗 회전, 부모-자식 합성.

로컬 점 x의 전역 좌표는 X = R·x + t다. 오일러 각은 전역 X → Y → Z 순서의 외재 회전으로
R = Rz·Ry·Rx다. 부품 자세의 원점은 첫 광학면(앞면) 정점이다(플랜 §1.2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def rotation_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotation_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True, eq=False)
class Pose:
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self):
        rotation = np.array(self.rotation, dtype=np.float64).reshape(3, 3)
        translation = np.array(self.translation, dtype=np.float64).reshape(3)
        rotation.setflags(write=False)
        translation.setflags(write=False)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)

    @staticmethod
    def identity() -> Pose:
        return Pose(np.eye(3), np.zeros(3))

    @staticmethod
    def from_euler_xyz(
        rx: float = 0.0,
        ry: float = 0.0,
        rz: float = 0.0,
        translation=(0.0, 0.0, 0.0),
        pivot=(0.0, 0.0, 0.0),
        degrees: bool = True,
    ) -> Pose:
        """피벗 둘레로 회전한 뒤 평행이동: X = R·(x − p) + p + t."""
        scale = math.pi / 180.0 if degrees else 1.0
        rotation = rotation_z(rz * scale) @ rotation_y(ry * scale) @ rotation_x(rx * scale)
        pivot = np.asarray(pivot, dtype=np.float64)
        offset = pivot + np.asarray(translation, dtype=np.float64) - rotation @ pivot
        return Pose(rotation, offset)

    def matrix(self) -> np.ndarray:
        """로컬 → 전역 4×4 동차 변환."""
        m = np.eye(4)
        m[:3, :3] = self.rotation
        m[:3, 3] = self.translation
        return m

    def inverse(self) -> Pose:
        rt = self.rotation.T
        return Pose(rt, -(rt @ self.translation))

    def inverse_matrix(self) -> np.ndarray:
        """전역 → 로컬 4×4 동차 변환 (Rᵀ, −Rᵀt를 해석적으로 사용)."""
        return self.inverse().matrix()

    def compose(self, child: Pose) -> Pose:
        """부모(self) 좌표계 안에 놓인 자식 자세를 전역 자세로 합성."""
        return Pose(self.rotation @ child.rotation, self.rotation @ child.translation + self.translation)

    def point_to_global(self, point) -> np.ndarray:
        return self.rotation @ np.asarray(point, dtype=np.float64) + self.translation

    def point_to_local(self, point) -> np.ndarray:
        return self.rotation.T @ (np.asarray(point, dtype=np.float64) - self.translation)

    def vector_to_global(self, vector) -> np.ndarray:
        return self.rotation @ np.asarray(vector, dtype=np.float64)

    def vector_to_local(self, vector) -> np.ndarray:
        return self.rotation.T @ np.asarray(vector, dtype=np.float64)


def euler_xyz_degrees(pose: Pose) -> tuple[float, float, float]:
    """R = Rz·Ry·Rx를 되돌린 (rx, ry, rz) 각도(°) — from_euler_xyz의 역연산.

    이 조립에서 R₂₀ = −sin(ry), R₂₁ = cos(ry)·sin(rx), R₂₂ = cos(ry)·cos(rx),
    R₁₀ = sin(rz)·cos(ry), R₀₀ = cos(rz)·cos(ry)다.
    짐벌 락(|R₂₀| ≈ 1)에서는 rx와 rz가 한 자유도로 겹치므로 rz = 0으로 두고 rx만 남긴다.
    임계값 1e-12는 cos(ry) ≲ 1.4e-6에 해당한다. 그 안쪽 자세는 rz가 rx로 접히므로 각도를 되짚어
    다시 조립한 회전이 원본과 최대 3e-6까지 벌어진다(오일러 표현 자체의 축퇴, 바깥은 1e-11 수준).
    """
    rotation = pose.rotation
    sin_ry = max(-1.0, min(1.0, -rotation[2, 0]))
    ry = math.asin(sin_ry)
    if abs(rotation[2, 0]) < 1.0 - 1e-12:
        rx = math.atan2(rotation[2, 1], rotation[2, 2])
        rz = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        rx = math.atan2(sin_ry * rotation[0, 1], rotation[1, 1])
        rz = 0.0
    return tuple(math.degrees(angle) for angle in (rx, ry, rz))
