"""합성 흡수 메시 (v0.7 M2 `FACE_MESH` 테스트 공용). `zmx_optics3d`의 메시 생성기를 쓰지 않고 numpy로 만든다."""

from __future__ import annotations

import math

import numpy as np

from zmx_optics3d.geometry.solids import TriangleMesh


def plate(half_x: float, half_y: float, z: float = 0.0) -> TriangleMesh:
    """z 평면 위 사각 판 [−half_x, half_x] × [−half_y, half_y] (삼각형 2개, 법선 +z)."""
    vertices = np.array([[-half_x, -half_y, z], [half_x, -half_y, z], [half_x, half_y, z], [-half_x, half_y, z]])
    return TriangleMesh(vertices, np.array([[0, 1, 2], [0, 2, 3]]))


def tube(radius: float, z0: float, z1: float, segments: int, rings: int = 1) -> TriangleMesh:
    """z축 열린 원통 옆면. 정점이 반경 위에 있으므로 현은 원 안쪽으로 최대 r(1 − cos(π/segments)) 들어온다."""
    phi = 2.0 * math.pi * np.arange(segments) / segments
    zs = np.linspace(z0, z1, rings + 1)
    vertices = np.array([(radius * math.cos(p), radius * math.sin(p), z) for z in zs for p in phi])
    triangles = []
    for ring in range(rings):
        for j in range(segments):
            a, b = ring * segments + j, ring * segments + (j + 1) % segments
            c, d = a + segments, b + segments
            triangles += [(a, b, d), (a, d, c)]
    return TriangleMesh(vertices, np.array(triangles, dtype=np.int64))


def chord_sagitta(radius: float, segments: int) -> float:
    return radius * (1.0 - math.cos(math.pi / segments))


def segments_for(radius: float, sagitta: float) -> int:
    """현 깊이가 sagitta 이하가 되는 최소 분할 수."""
    return math.ceil(math.pi / math.acos(1.0 - sagitta / radius))
