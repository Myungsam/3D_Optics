"""닫힌 렌즈 몸체와 렌더용 삼각형 메시(numpy 배열).

렌즈 몸체는 앞 Sag face(정점 z = 0), 뒤 Sag face(정점 z = thickness), 옆면,
그리고 앞/뒤 유효경이 옆면보다 작을 때의 평탄환(Annulus)으로 닫힌다.

**옆면은 조리개 모양을 따른다.**
- 원형 조리개 → 원기둥 하나(`CylinderFace`)
- 사각 조리개(ZMX `SQAP`) → 평면 네 장. 사각 유효경 부품에 원기둥 림을 두면 모서리까지 감싸는
  외접 원기둥이 되어(60×30 mm → 반경 33.54 mm) 실제로 없는 유리가 사방에 3.5 mm씩 붙는다.
  유리 안에서 옆으로 나가는 광선이 x = 30이 아니라 x = 33.54에서 걸렸다.

옆면 평면의 한계: 굴절력이 y에 있는 실린드리컬 렌즈에서 **±y 벽은 정확하다**(그 선 위에서 sag가
x에 무관해 가장자리가 평평하다). **±x 벽은 가장자리가 sag 곡선을 따르므로** 평면 한 장으로는
정확히 닫지 못하고, 앞면 최저 sag ~ 뒷면 최고 sag 범위를 덮는 보수적 평면을 쓴다. 그래서 유리
밖 얇은 조각이 아직 흡수될 수 있다(외접 원기둥의 3.5 mm보다는 훨씬 작다). 정확히 하려면
sag 곡선으로 경계를 정하는 새 face 종류가 필요하다.

가장자리 두께는 **조리개 경계 위를 실제로 훑어** 가장 얇은 곳으로 잰다. 예전에는 `sag(r, 0)`,
즉 x축만 봤는데 ZMX `TOROIDAL` 경로는 굴절력이 y에 있어(`BiconicFace(cx=0, cy=CURV)`) 평평한
축을 재고 있었다 — y에서 가장자리 두께가 −4.77 mm인 렌즈가 통과했다.

이 모듈은 렌더 라이브러리를 쓰지 않는다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from zmx_optics3d.geometry.faces import AnnulusFace, BiconicFace, CylinderFace, OddAsphereFace, SagFace, ToroidFace
from zmx_optics3d.geometry.pose import Pose, rotation_x, rotation_y

# 옆면 평면의 z 범위를 정할 때 벽을 따라 훑는 표본 수(양 끝과 가운데를 포함한 홀수).
WALL_SAMPLES = 9


@dataclass(frozen=True)
class TriangleMesh:
    vertices: np.ndarray  # (V, 3) float64
    triangles: np.ndarray  # (T, 3) int64, 바깥 방향으로 감긴다

    def edge_use_counts(self) -> np.ndarray:
        """무방향 모서리마다 그 모서리를 쓰는 삼각형 수."""
        edges = np.concatenate(
            [self.triangles[:, [0, 1]], self.triangles[:, [1, 2]], self.triangles[:, [2, 0]]]
        )
        edges.sort(axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        return counts

    def is_watertight(self) -> bool:
        return bool(np.all(self.edge_use_counts() == 2))

    def signed_volume(self) -> float:
        v0, v1, v2 = (self.vertices[self.triangles[:, i]] for i in range(3))
        return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


@dataclass(frozen=True)
class SolidFace:
    """몸체를 이루는 face 하나.

    pose는 몸체 로컬(앞면 정점이 원점, +z가 광축) 기준 배치다. 옆면 평면은 회전이 들어간다.
    rect_aperture가 있으면 그 face의 통과 영역은 face 로컬 (x, y)의 사각형이다.
    """

    name: str
    face: object
    pose: Pose
    rect_aperture: tuple[float, float] | None = None


def revolve_profile(profile: np.ndarray, n_azimuth: int) -> TriangleMesh:
    """(r, z) 프로파일을 z축 둘레로 회전. 첫 점과 마지막 점은 축 위(r = 0)여야 한다."""
    profile = np.asarray(profile, dtype=np.float64)
    if profile[0, 0] != 0.0 or profile[-1, 0] != 0.0:
        raise ValueError("프로파일의 양 끝은 축 위(r = 0)여야 한다")
    if np.any(profile[1:-1, 0] <= 0.0):
        raise ValueError("프로파일 내부 점은 r > 0이어야 한다")
    if n_azimuth < 3:
        raise ValueError("n_azimuth는 3 이상")

    phi = 2.0 * math.pi * np.arange(n_azimuth) / n_azimuth
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    vertices = []
    rings = []
    count = 0
    for r, z in profile:
        if r == 0.0:
            vertices.append(np.array([[0.0, 0.0, z]]))
            rings.append(np.full(n_azimuth, count))
            count += 1
        else:
            vertices.append(np.column_stack([r * cos_phi, r * sin_phi, np.full(n_azimuth, z)]))
            rings.append(count + np.arange(n_azimuth))
            count += n_azimuth

    triangles = []
    k = np.arange(n_azimuth)
    k_next = (k + 1) % n_azimuth
    for a, b in zip(rings[:-1], rings[1:]):
        first = np.column_stack([a[k], a[k_next], b[k_next]])
        second = np.column_stack([a[k], b[k_next], b[k]])
        for tri in (first, second):
            degenerate = (tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 0] == tri[:, 2])
            triangles.append(tri[~degenerate])

    mesh = TriangleMesh(np.vstack(vertices), np.vstack(triangles).astype(np.int64))
    if mesh.signed_volume() < 0.0:
        mesh = TriangleMesh(mesh.vertices, mesh.triangles[:, [0, 2, 1]].copy())
    return mesh


@dataclass(frozen=True, eq=False)
class LensSolid:
    """렌즈 몸체. 길이는 mm, 앞면 정점이 원점, +z가 광축.

    앞·뒤 면은 회전대칭 Sag이거나 바이코닉·토로이달이다. `rect`를 주면 사각 유효경 몸체가 되어
    옆면이 평면 네 장이 된다(ZMX `SQAP`). 회전 프로파일(`profile`·`mesh`)은 회전대칭 몸체
    전용이라 바이코닉이나 사각 몸체면 거부한다.
    """

    front: SagFace | BiconicFace | OddAsphereFace | ToroidFace
    back: SagFace | BiconicFace | OddAsphereFace | ToroidFace
    thickness: float
    rim_radius: float | None = None
    rect: tuple[float, float] | None = None

    def __post_init__(self):
        radius = max(self.front.semi_aperture, self.back.semi_aperture)
        if self.rect is not None:
            if self.rim_radius is not None:
                raise ValueError("사각 몸체에는 rim_radius를 함께 줄 수 없다")
            half_x, half_y = (float(v) for v in self.rect)
            if not (half_x > 0.0 and half_y > 0.0):
                raise ValueError(f"사각 유효경 반폭은 양수여야 함: {self.rect}")
            object.__setattr__(self, "rect", (half_x, half_y))
            radius = math.hypot(half_x, half_y)
        elif self.rim_radius is not None:
            if self.rim_radius < radius:
                raise ValueError("림 반경은 앞/뒤 유효경보다 작을 수 없다")
            radius = self.rim_radius
        object.__setattr__(self, "_rim_radius", float(radius))
        if self.edge_thickness() < 0.0:
            raise ValueError(f"가장자리 두께가 음수: {self.edge_thickness():.6f} mm")

    @property
    def radius(self) -> float:
        """외접 반경. 사각 몸체에서는 모서리까지의 거리다."""
        return self._rim_radius

    # --- sag 조회 -------------------------------------------------------------

    @staticmethod
    def _sag_at(face, x: float, y: float) -> float:
        """유효경 밖은 가장자리 값으로 평탄하게 본다(반지름 방향으로 당겨서 평가)."""
        r = math.hypot(x, y)
        if r > face.semi_aperture > 0.0:
            scale = face.semi_aperture / r
            x, y = x * scale, y * scale
        return face.sag(x, y)

    def front_z(self, r: float) -> float:
        return self._sag_at(self.front, r, 0.0)

    def back_z(self, r: float) -> float:
        return self.thickness + self._sag_at(self.back, r, 0.0)

    def _gap(self, x: float, y: float) -> float:
        return (self.thickness + self._sag_at(self.back, x, y)) - self._sag_at(self.front, x, y)

    def _z_span(self, points) -> tuple[float, float]:
        """표본 점들에서 앞면 최저 z와 뒷면 최고 z."""
        lows = [self._sag_at(self.front, x, y) for x, y in points]
        highs = [self.thickness + self._sag_at(self.back, x, y) for x, y in points]
        return min(lows), max(highs)

    def _boundary_points(self) -> list[tuple[float, float]]:
        """조리개 경계 위의 표본.

        바이코닉·토로이달은 극값이 축 위에 있으므로 축 끝점이면 충분하고, 사각은 모서리까지 본다.
        회전대칭 면에서는 어느 점이나 같은 값이라 예전의 `sag(r, 0)`과 정확히 일치한다.
        """
        if self.rect is not None:
            half_x, half_y = self.rect
            return [
                (half_x, 0.0), (-half_x, 0.0), (0.0, half_y), (0.0, -half_y),
                (half_x, half_y), (half_x, -half_y), (-half_x, half_y), (-half_x, -half_y),
            ]
        r = self.radius
        return [(r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)]

    def edge_thickness(self) -> float:
        """조리개 경계에서 가장 얇은 곳의 두께.

        x축만 재면 굴절력이 y에 있는 실린드리컬 면(ZMX TOROIDAL)에서 평평한 축을 재게 된다.
        """
        return min(self._gap(x, y) for x, y in self._boundary_points())

    # --- face 조립 ------------------------------------------------------------

    def _wall_faces(self) -> list[SolidFace]:
        """사각 몸체의 옆면 평면 네 장. 법선은 바깥쪽이다."""
        half_x, half_y = self.rect
        walls: list[SolidFace] = []
        for name, sign, along_x in (("rim_x+", 1.0, True), ("rim_x-", -1.0, True), ("rim_y+", 1.0, False), ("rim_y-", -1.0, False)):
            if along_x:
                # x = ±half_x 벽: y를 따라 훑는다(가장자리가 sag를 따라 휘므로 보수적으로 덮는다)
                samples = [(sign * half_x, t) for t in np.linspace(-half_y, half_y, WALL_SAMPLES)]
            else:
                samples = [(t, sign * half_y) for t in np.linspace(-half_x, half_x, WALL_SAMPLES)]
            z0, z1 = self._z_span(samples)
            if z1 <= z0:
                continue
            half_z = 0.5 * (z1 - z0)
            centre_z = 0.5 * (z0 + z1)
            if along_x:
                # 로컬 +z → 부품 ±x. 로컬 x는 부품 ∓z, 로컬 y는 부품 +y다.
                rotation = rotation_y(sign * 0.5 * math.pi)
                translation = (sign * half_x, 0.0, centre_z)
                aperture = (half_z, half_y)
            else:
                # 로컬 +z → 부품 ±y. 로컬 x는 부품 +x, 로컬 y는 부품 ∓z다.
                rotation = rotation_x(-sign * 0.5 * math.pi)
                translation = (0.0, sign * half_y, centre_z)
                aperture = (half_x, half_z)
            plane = SagFace(0.0, semi_aperture=math.hypot(*aperture))
            walls.append(SolidFace(name, plane, Pose(rotation, translation), aperture))
        return walls

    def faces(self) -> list[SolidFace]:
        """몸체를 닫는 face 목록. 평탄환은 유효경이 외접 반경보다 작을 때만 포함한다."""
        result = [
            SolidFace("front", self.front, Pose.identity()),
            SolidFace("back", self.back, Pose.from_euler_xyz(translation=(0.0, 0.0, self.thickness))),
        ]
        if self.rect is not None:
            # 사각 몸체는 앞뒤 면이 단면을 통째로 덮으므로 평탄환이 없다.
            result.extend(self._wall_faces())
            return result

        z_front_edge, z_back_edge = self._z_span(self._boundary_points())
        if self.front.semi_aperture < self.radius:
            result.append(SolidFace("front_annulus", AnnulusFace(z_front_edge, self.front.semi_aperture, self.radius), Pose.identity()))
        if self.back.semi_aperture < self.radius:
            result.append(SolidFace("back_annulus", AnnulusFace(z_back_edge, self.back.semi_aperture, self.radius), Pose.identity()))
        if z_back_edge > z_front_edge:
            result.append(SolidFace("rim", CylinderFace(self.radius, z_front_edge, z_back_edge), Pose.identity()))
        return result

    # --- 회전대칭 몸체 전용 렌더 메시 ------------------------------------------

    def profile(self, n_radial: int = 64) -> np.ndarray:
        """앞 정점 → 앞면 → 앞 평탄환 → 림 → 뒤 평탄환 → 뒷면 → 뒤 정점의 (r, z).

        회전대칭 몸체 전용이다. 바이코닉 면을 회전시키거나 사각 몸체를 회전시키면 실제와 다른
        형상이 나오므로 거부한다(렌더는 몸체 프로파일이 아니라 face별 메시 `viz.local_face_mesh`를 쓴다).
        """
        if self.rect is not None:
            raise TypeError("회전 프로파일은 사각 몸체에 정의되지 않는다 (face별 메시를 쓴다)")
        if not (isinstance(self.front, SagFace) and isinstance(self.back, SagFace)):
            raise TypeError("회전 프로파일은 회전대칭 Sag 몸체에만 정의된다 (바이코닉은 face별 메시를 쓴다)")
        points: list[tuple[float, float]] = []

        def add(r: float, z: float) -> None:
            if not points or points[-1] != (r, z):
                points.append((r, z))

        for r in np.linspace(0.0, self.front.semi_aperture, n_radial + 1):
            add(float(r), self.front.sag(float(r), 0.0))
        add(self.radius, self.front_z(self.radius))
        add(self.radius, self.back_z(self.radius))
        for r in np.linspace(self.back.semi_aperture, 0.0, n_radial + 1):
            add(float(r), self.thickness + self.back.sag(float(r), 0.0))
        return np.array(points)

    def mesh(self, n_radial: int = 64, n_azimuth: int = 256) -> TriangleMesh:
        return revolve_profile(self.profile(n_radial), n_azimuth)
