"""STEP ↔ ZMX 정렬·교차검증과 STEP 전용 처방 복원 (v0.7 플랜 §3.3·§3.4, AC-4·AC-5).

io(L3)가 가져오기 때 경고를 내야 하는데 analysis(L4)를 import할 수 없으므로 비교 로직은 여기(L2)에 둔다.
scene은 io를 import할 수 없으므로 허용오차(`CrossCheckTolerances`)와 비구면 잔차 임계값은 **인자로** 받는다
(`io/settings.py`가 설정 파일에서 채워 넘긴다).

정렬(`align_step`)
1. **축** = 가장 넓은 바깥 원통(림)의 축. 반경이 같은 조각이 여럿이면(Thorlabs는 림을 잘게 쪼갠다) 가장 넓은 조각
2. **광학면 후보**: 중심이 축 가까이 있는 구면, 법선이 축과 나란한 평면, 축을 감싸는 B-spline 면.
   - 같은 구면·평면은 하나로 합친다 — 접합면이 두 몸체에 중복되고 (F15) 한 몸체 안에서도 반쪽 두 장으로 쪼개질
     수 있다. 면적은 몸체 안에서 더하고 몸체끼리는 최댓값을 쓴다. 합치는 허용오차는 부품 크기에 비례한다:
     tol = `MERGE_MM` + `MERGE_REL`·L (구면은 L 대신 max(L, |R|)), L = 후보 면 표본 전체의 경계 상자 대각선.
     CAD 내보내기의 좌표 잡음이 크기에 비례하기 때문이다(예: L = 30 mm → 3.0e-4 mm). 서로 다른 광학면이 반경·중심
     모두 이만큼 가까울 수는 없다
   - 구면·평면은 합친 면적이 정점 ~ 최대 반경 캡 면적의 `MIN_COVERAGE` 이상일 때만 광학면이다(가장자리 평탄환·
     베벨은 축을 덮지 않는다)
   - B-spline 면은 `geometry/asphere_fit.py`로 (r, z)를 피팅한다(정밀 메시 정점 사용). 축 가까이까지 덮고 둘레를
     빈틈없이 감싸야 광학면이다
3. **축 기울기** = 구면 중심 직선 피팅(중심 둘 이상)과 림 축의 각, 광학 평면 법선과 림 축의 각 중 큰 값(mrad).
   중심 잡음 σ = `CENTRE_NOISE_REL`·S(S = max(2·최대 반지름, 유한 |R| 최댓값))가 만드는 가짜 기울기 ≈ σ/퍼짐이므로,
   중심 퍼짐(평균에서 최대 거리)이 σ / `TILT_NOISE_RAD` 이하면(거의 동심인 면들) 중심 직선을 쓰지 않는다
4. **면 순서·방향**: 축 위 정점 좌표로 정렬하고, ZMX 곡률·두께 열과 정방향·역방향을 모두 맞춰 잔차가 작은 쪽.
   ZMX가 없으면(복원) `direction` 인자, 없으면 림 축 방향을 결정적으로 쓴다(가장 큰 성분이 양수)
5. **변환**: STEP → 부품 로컬 4×4(첫 면 정점 = 원점, +z = 광축, `scene/component.py` 머리말). 축 둘레 회전은
   STEP x축(축과 거의 나란하면 y축)의 투영을 로컬 +x로 두어 결정적으로 고정한다

비교(`align_and_compare`): 곡률 반경 ±max(상대, 절대), 면 사이 두께, 지름(ZMX `MEMA` — 없으면 `DIAM` "DIAM 대체"),
축 기울기, (B-spline 면이면) ZMX sag 대비 최대 편차. 결과 `CrossCheckResult.status`는 ok·warn·fail_to_align이고
경고여도 부품은 씬에 추가할 수 있다(`io/import_report.cross_check_problems`가 WARNING으로 옮긴다).

복원(`recover_prescription`): 같은 정렬로 면 열을 만들고 `Prescription`으로 바꾼다. 재질은 사용자가 요소마다 준다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from zmx_optics3d.geometry.asphere_fit import DEFAULT_MAX_RESIDUAL_UM, AsphereFit, even_asphere_sag, fit_even_asphere
from zmx_optics3d.scene.prescription import GlassSpec, Prescription, Surface

if TYPE_CHECKING:
    from zmx_optics3d.geometry.mesh_body import StepBody

STATUS_OK = "ok"
STATUS_WARN = "warn"
STATUS_FAIL = "fail_to_align"

DIAMETER_MEMA = "MEMA"
DIAMETER_DIAM = "DIAM 대체"
#: 축 기울기를 잴 수 없을 때 교차검증 `message`에 남기는 말 (axis_tilt 항목은 만들지 않는다 — 0은 통과로 읽힌다)
TILT_UNMEASURABLE = "축 기울기 측정 불가 — 구면 중심이 잡음 안에 모이고 평면이 없다(검사하지 않음)"

MERGE_MM = 1e-6  # 같은 구면·평면으로 합치는 거리의 절대 항(F14/F15: 접합면 중복)
MERGE_REL = 1e-5  # 합치는 거리의 크기 비례 항(모듈 docstring 2)
CENTRE_NOISE_REL = 1e-6  # 구면 중심 잡음 σ의 크기 비례 계수(모듈 docstring 3)
MIN_COVERAGE = 0.9  # 광학면 = 합친 면적 ≥ 정점~최대 반경 캡 면적의 이 비율
PLANE_PARALLEL_COS = 0.999  # 광학 평면 후보: |법선·축| ≥ 이 값(≈ 45 mrad)
CENTRE_OFF_AXIS_REL = 0.02  # 구면 후보: 중심이 축에서 max(이 비율 × R, CENTRE_OFF_AXIS_MM) 안
CENTRE_OFF_AXIS_MM = 0.1
BSPLINE_NEAR_AXIS = 0.2  # B-spline 광학면: 표본 최소 반경 ≤ 이 비율 × 최대 반경
BSPLINE_MAX_GAP_RAD = math.pi / 2  # B-spline 광학면: 둘레 방향 표본 빈틈 상한
BSPLINE_MERGE_MM = 1e-4  # B-spline 조각을 한 면으로 합치는 정점 거리(피팅값이라 구면보다 느슨하다)
BSPLINE_MERGE_CURVATURE_REL = 1e-3
TILT_NOISE_RAD = 5e-5  # 중심 잡음이 만드는 가짜 기울기 상한(기본 허용 0.1 mrad의 절반) — 넘으면 중심 직선을 쓰지 않는다


class AlignmentError(ValueError):
    """STEP에서 렌즈 축·광학면을 찾지 못했거나 ZMX 면 열과 맞출 수 없다."""


@dataclass(frozen=True)
class CrossCheckTolerances:
    """교차검증 허용오차(§3.3, §7). 곡률 반경은 max(상대 × |R|, 절대)."""

    radius_rel: float = 0.001
    radius_abs_mm: float = 0.01
    center_thickness_mm: float = 0.05
    diameter_mm: float = 0.05
    axis_tilt_mrad: float = 0.1
    sag_residual_um: float = DEFAULT_MAX_RESIDUAL_UM

    def radius_limit(self, radius: float) -> float:
        return max(self.radius_rel * abs(radius), self.radius_abs_mm) if math.isfinite(radius) else self.radius_abs_mm


@dataclass(frozen=True)
class AlignedSurface:
    """부품 로컬로 정렬한 STEP 광학면 하나. `z` = 정점, `radius` = 로컬 +z 기준 부호 있는 곡률 반경(평면 inf)."""

    kind: str  # "sphere" · "plane" · "asphere"
    z: float
    radius: float
    semi_diameter: float
    solids: frozenset[int]
    conic: float = 0.0
    coeffs: tuple[float, ...] = ()  # SagFace.coeffs 순서(비구면만)
    fit: AsphereFit | None = None
    points: np.ndarray | None = field(default=None, repr=False)  # 부품 로컬 (N, 3) — 비구면 sag 비교용

    @property
    def curvature(self) -> float:
        return 0.0 if not math.isfinite(self.radius) else 1.0 / self.radius


@dataclass(frozen=True)
class StepAlignment:
    """STEP → 부품 로컬 정렬. `transform`은 STEP 점 p를 `R·p + t`로 옮기는 4×4."""

    transform: np.ndarray
    axis_origin: np.ndarray  # STEP 좌표, 첫 면 정점
    axis_direction: np.ndarray  # STEP 좌표, 로컬 +z
    rim_radius: float
    surfaces: tuple[AlignedSurface, ...]
    axis_tilt_mrad: float | None  # None = 측정 불가(_axis_tilt_mrad)
    reversed: bool  # 로컬 +z가 림 원통 축 방향의 반대인가

    def gaps(self) -> list[float]:
        return [b.z - a.z for a, b in zip(self.surfaces[:-1], self.surfaces[1:])]


@dataclass(frozen=True)
class CrossCheckDelta:
    """비교 항목 하나. `delta` = STEP − ZMX, `limit` = 허용 |delta|."""

    item: str
    step: float
    zmx: float
    delta: float
    limit: float
    unit: str = "mm"

    @property
    def ok(self) -> bool:
        return abs(self.delta) <= self.limit

    @property
    def ratio(self) -> float:
        """|delta| / limit — 1을 넘으면 경고."""
        return abs(self.delta) / self.limit if self.limit > 0.0 else math.inf

    def message(self) -> str:
        return (
            f"{self.item}: STEP {self.step:.6g} {self.unit} vs ZMX {self.zmx:.6g} {self.unit} "
            f"(차 {self.delta:+.4g}, 허용 ±{self.limit:.4g})"
        )


@dataclass(frozen=True)
class CrossCheckResult:
    """STEP ↔ ZMX 교차검증 결과. `status` ∈ {ok, warn, fail_to_align}. 경고여도 부품은 추가할 수 있다."""

    part: str
    status: str
    deltas: tuple[CrossCheckDelta, ...]
    tolerances: CrossCheckTolerances
    transform: np.ndarray | None
    message: str = ""
    diameter_source: str = ""
    alignment: StepAlignment | None = field(default=None, repr=False)

    @property
    def failed(self) -> tuple[CrossCheckDelta, ...]:
        return tuple(delta for delta in self.deltas if not delta.ok)

    def worst(self) -> CrossCheckDelta | None:
        return max(self.deltas, key=lambda delta: delta.ratio, default=None)

    def warnings(self) -> list[str]:
        """사용자에게 보일 경고 줄(ok면 빈 목록)."""
        if self.status == STATUS_FAIL:
            return [f"STEP↔ZMX 정렬 실패: {self.message}"]
        return [f"STEP↔ZMX 편차 {delta.message()}" for delta in self.failed]


@dataclass(frozen=True)
class Recovery:
    """STEP 전용 부품에서 복원한 처방."""

    prescription: Prescription
    alignment: StepAlignment
    notes: tuple[str, ...] = ()


# ── STEP 광학면 찾기 ────────────────────────────────────────────────────────────


@dataclass
class _Candidate:
    kind: str
    solid: int
    area: float
    points: np.ndarray
    centre: np.ndarray | None = None  # 구면
    radius: float = math.inf  # 구면
    t: float = 0.0  # 평면: 축 위치
    normal: np.ndarray | None = None  # 평면
    fit: AsphereFit | None = None  # B-spline


def _face_points(solid, index: int, face) -> np.ndarray:
    """면 위 점: 정밀 메시에서 그 면 삼각형의 정점(없으면 `samples`)."""
    mask = np.asarray(solid.tri_face) == index
    if mask.any():
        used = np.unique(np.asarray(solid.mesh_fine.triangles)[mask])
        return np.asarray(solid.mesh_fine.vertices, dtype=np.float64)[used]
    return np.asarray(face.samples, dtype=np.float64)


def _rim(body: StepBody) -> tuple[np.ndarray, np.ndarray, float]:
    rims = [
        face
        for solid in body.solids
        for face in solid.faces
        if face.kind == "cylinder" and face.params.get("sense", 0.0) > 0.0
    ]
    if not rims:
        raise AlignmentError("림(바깥 원통)이 없다")
    widest = max(float(face.params["radius"]) for face in rims)
    rim = max((face for face in rims if float(face.params["radius"]) >= widest - MERGE_MM), key=lambda face: face.area)
    axis = np.asarray(rim.params["axis"], dtype=np.float64)
    return np.asarray(rim.params["origin"], dtype=np.float64), axis / np.linalg.norm(axis), widest


def _radial(points: np.ndarray, origin: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """점들의 (축 좌표 t, 축에서의 거리 r)."""
    rel = points - origin
    t = rel @ axis
    return t, np.linalg.norm(rel - np.outer(t, axis), axis=1)


def _azimuth_gap(points: np.ndarray, origin: np.ndarray, axis: np.ndarray) -> float:
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    ex = helper - (helper @ axis) * axis
    ex /= np.linalg.norm(ex)
    ey = np.cross(axis, ex)
    rel = points - origin
    _, r = _radial(points, origin, axis)
    rel = rel[r > 1e-9]
    if len(rel) == 0:
        return 2.0 * math.pi
    angles = np.sort(np.arctan2(rel @ ey, rel @ ex))
    gaps = np.diff(np.concatenate((angles, [angles[0] + 2.0 * math.pi])))
    return float(gaps.max())


def _candidates(body: StepBody, origin, axis, max_sag_residual_um: float) -> list[_Candidate]:
    found = []
    for s, solid in enumerate(body.solids):
        for i, face in enumerate(solid.faces):
            if face.kind == "sphere":
                centre = np.asarray(face.params["center"], dtype=np.float64)
                radius = float(face.params["radius"])
                _, off = _radial(centre[None, :], origin, axis)
                if off[0] <= max(CENTRE_OFF_AXIS_REL * radius, CENTRE_OFF_AXIS_MM):
                    found.append(_Candidate("sphere", s, face.area, _face_points(solid, i, face), centre=centre, radius=radius))
            elif face.kind == "plane":
                normal = np.asarray(face.params["normal"], dtype=np.float64)
                if abs(float(normal @ axis)) >= PLANE_PARALLEL_COS:
                    t = float((np.asarray(face.params["origin"], dtype=np.float64) - origin) @ axis)
                    found.append(_Candidate("plane", s, face.area, _face_points(solid, i, face), t=t, normal=normal))
            elif face.kind == "bspline":
                points = _face_points(solid, i, face)
                t, r = _radial(points, origin, axis)
                if len(points) < 12 or r.max() <= 0.0 or r.min() > BSPLINE_NEAR_AXIS * r.max():
                    continue
                try:
                    fit = fit_even_asphere(r, t, max_residual_um=max_sag_residual_um)
                except ValueError:
                    continue
                found.append(_Candidate("asphere", s, face.area, points, fit=fit))
    return found


def _merge_tolerance(size: float) -> float:
    return MERGE_MM + MERGE_REL * size


def _same(a: _Candidate, b: _Candidate, part_size: float) -> bool:
    if a.kind != b.kind:
        return False
    if a.kind == "sphere":
        tol = _merge_tolerance(max(part_size, abs(a.radius), abs(b.radius)))
        return abs(a.radius - b.radius) <= tol and float(np.linalg.norm(a.centre - b.centre)) <= tol
    if a.kind == "plane":
        return abs(a.t - b.t) <= _merge_tolerance(part_size) and abs(float(a.normal @ b.normal)) >= 1.0 - 1e-12
    scale = max(abs(a.fit.curvature), abs(b.fit.curvature), 1e-12)
    return abs(a.fit.z0 - b.fit.z0) <= BSPLINE_MERGE_MM and abs(a.fit.curvature - b.fit.curvature) <= BSPLINE_MERGE_CURVATURE_REL * scale


def _group(candidates: list[_Candidate]) -> list[list[_Candidate]]:
    part_size = 0.0
    if candidates:
        points = np.vstack([c.points for c in candidates])
        part_size = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    groups: list[list[_Candidate]] = []
    for candidate in candidates:
        for group in groups:
            if _same(group[0], candidate, part_size):
                group.append(candidate)
                break
        else:
            groups.append([candidate])
    return groups


@dataclass(frozen=True)
class _AxisSurface:
    """림 축 좌표(t, +axis 기준)의 광학면."""

    kind: str
    t: float
    radius: float  # +axis 기준 부호 있는 반경
    semi_diameter: float
    solids: frozenset[int]
    points: np.ndarray
    centre: np.ndarray | None = None
    normal: np.ndarray | None = None
    fit: AsphereFit | None = None


def _optical(group: list[_Candidate], origin, axis, max_sag_residual_um: float) -> _AxisSurface | None:
    points = np.vstack([c.points for c in group])
    t, r = _radial(points, origin, axis)
    r_max = float(r.max()) if len(r) else 0.0
    solids = frozenset(c.solid for c in group)
    area = max(sum(c.area for c in group if c.solid == s) for s in solids)
    head = group[0]
    if head.kind == "asphere":
        if _azimuth_gap(points, origin, axis) > BSPLINE_MAX_GAP_RAD:
            return None
        fit = fit_even_asphere(r, t, max_residual_um=max_sag_residual_um) if len(group) > 1 else head.fit
        return _AxisSurface("asphere", fit.z0, fit.radius, r_max, solids, points, fit=fit)
    if head.kind == "plane":
        if area < MIN_COVERAGE * math.pi * r_max**2:
            return None
        return _AxisSurface("plane", head.t, math.inf, r_max, solids, points, normal=head.normal)
    radius = head.radius
    if r_max >= radius:
        return None  # 반구 이상 — 렌즈 광학면이 아니다(볼 렌즈 등은 범위 밖)
    cap = 2.0 * math.pi * radius * (radius - math.sqrt(radius * radius - r_max * r_max))
    if area < MIN_COVERAGE * cap:
        return None
    t_centre = float((head.centre - origin) @ axis)
    side = 1.0 if float(np.mean(t - t_centre)) >= 0.0 else -1.0
    vertex = t_centre + side * radius
    return _AxisSurface("sphere", vertex, t_centre - vertex, r_max, solids, points, centre=head.centre)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    """두 방향(부호 무관) 사이 각 rad. acos는 0 근처에서 √ε ≈ 1.5e-8 rad로 뭉개지므로 atan2를 쓴다."""
    return math.atan2(float(np.linalg.norm(np.cross(a, b))), abs(float(a @ b)))


def _axis_tilt_mrad(surfaces: list[_AxisSurface], axis: np.ndarray) -> float | None:
    """림 축과 광학 축(구면 중심 직선·평면 법선)의 최대 각 mrad. 잴 것이 없으면(중심 퍼짐이 잡음 이하, 평면 없음) None."""
    angles = []
    centres = np.array([s.centre for s in surfaces if s.centre is not None])
    if len(centres) >= 2:
        size = max([2.0 * s.semi_diameter for s in surfaces] + [abs(s.radius) for s in surfaces if math.isfinite(s.radius)])
        spread = centres - centres.mean(axis=0)
        if float(np.linalg.norm(spread, axis=1).max()) > CENTRE_NOISE_REL * size / TILT_NOISE_RAD:
            direction = np.linalg.svd(spread, full_matrices=False)[2][0]
            angles.append(_angle(direction, axis))
    for s in surfaces:
        if s.normal is not None:
            angles.append(_angle(s.normal, axis))
    return 1e3 * max(angles) if angles else None


def _step_surfaces(body: StepBody, max_sag_residual_um: float):
    origin, axis, rim_radius = _rim(body)
    groups = _group(_candidates(body, origin, axis, max_sag_residual_um))
    surfaces = [s for s in (_optical(g, origin, axis, max_sag_residual_um) for g in groups) if s is not None]
    if not surfaces:
        raise AlignmentError("축 위 광학면(구면·평면·B-spline)을 찾지 못했다")
    surfaces.sort(key=lambda s: s.t)
    return origin, axis, rim_radius, surfaces, _axis_tilt_mrad(surfaces, axis)


# ── 방향·변환 ─────────────────────────────────────────────────────────────────


def _roll_basis(z: np.ndarray) -> np.ndarray:
    """행 = 로컬 x, y, z (STEP 좌표). 로컬 x = STEP x축(축과 거의 나란하면 y축)을 축에 수직으로 투영."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = helper - (helper @ z) * z
    x /= np.linalg.norm(x)
    return np.vstack((x, np.cross(z, x), z))


def _default_sign(axis: np.ndarray) -> float:
    return 1.0 if axis[int(np.argmax(np.abs(axis)))] > 0.0 else -1.0


def _orient(origin, axis, rim_radius, surfaces: list[_AxisSurface], tilt: float, sign: float) -> StepAlignment:
    ordered = surfaces if sign > 0 else surfaces[::-1]
    z_axis = sign * axis
    t0 = ordered[0].t
    vertex = origin + t0 * axis
    rotation = _roll_basis(z_axis)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ vertex
    aligned = []
    for s in ordered:
        local = s.points @ rotation.T + transform[:3, 3]
        conic, coeffs = 0.0, ()
        if s.fit is not None:
            conic = s.fit.conic
            coeffs = tuple(sign * a for a in s.fit.coeffs)
        aligned.append(
            AlignedSurface(
                kind=s.kind,
                z=sign * (s.t - t0),
                radius=sign * s.radius,
                semi_diameter=s.semi_diameter,
                solids=s.solids,
                conic=conic,
                coeffs=coeffs,
                fit=s.fit,
                points=local,
            )
        )
    return StepAlignment(transform, vertex, z_axis, rim_radius, tuple(aligned), tilt, sign < 0)


def align_step(
    body: StepBody,
    curvatures=None,
    gaps=None,
    *,
    direction: float | None = None,
    max_sag_residual_um: float = DEFAULT_MAX_RESIDUAL_UM,
) -> StepAlignment:
    """STEP 렌즈 몸체 → `StepAlignment`.

    `curvatures`(ZMX 광학면 곡률 열, 1/mm)와 `gaps`(면 사이 두께 열)를 주면 정방향·역방향 중 잔차가 작은 쪽을
    고른다(면 수가 다르면 `AlignmentError`). 없으면 `direction`(+1: 림 원통 축 방향, −1: 반대), 그것도 없으면
    림 축의 가장 큰 성분이 양수인 쪽이다.
    """
    origin, axis, rim_radius, surfaces, tilt = _step_surfaces(body, max_sag_residual_um)
    if curvatures is None:
        sign = float(direction) if direction is not None else _default_sign(axis)
        return _orient(origin, axis, rim_radius, surfaces, tilt, 1.0 if sign >= 0 else -1.0)
    curvatures = list(curvatures)
    if len(curvatures) != len(surfaces):
        raise AlignmentError(f"광학면 수가 다르다: STEP {len(surfaces)} · ZMX {len(curvatures)}")
    options = []
    for sign in (1.0, -1.0):
        aligned = _orient(origin, axis, rim_radius, surfaces, tilt, sign)
        cost = sum(abs(s.curvature - c) * max(s.semi_diameter, 1.0) ** 2 for s, c in zip(aligned.surfaces, curvatures))
        if gaps is not None:
            cost += sum(abs(a - b) for a, b in zip(aligned.gaps(), gaps))
        options.append((cost, -sign, aligned))
    return min(options, key=lambda option: option[:2])[2]


# ── ZMX 면 열 ────────────────────────────────────────────────────────────────


def _medium(surface: Surface) -> str | None:
    return None if surface.glass is None or surface.glass.is_mirror else surface.glass.name


def zmx_optical_surfaces(rx: Prescription) -> tuple[list[Surface], list[float]]:
    """(매질이 바뀌는 광학면 열, 이웃 광학면 사이 두께 열). 회전대칭 단일 축 렌즈가 아니면 `AlignmentError`."""
    surfaces = rx.surfaces
    for s in surfaces:
        if s.type not in ("STANDARD", "EVENASPH"):
            raise AlignmentError(f"SURF {s.index}: TYPE {s.type}은 교차검증 범위 밖(STANDARD·EVENASPH만)")
        if s.glass is not None and s.glass.is_mirror:
            raise AlignmentError(f"SURF {s.index}: 거울은 교차검증 범위 밖")
    after = [_medium(s) for s in surfaces]
    optical = [i for i in range(1, len(surfaces)) if after[i - 1] != after[i]]
    if not optical:
        raise AlignmentError("ZMX에 매질이 바뀌는 면이 없다")
    gaps = [float(sum(surfaces[j].thickness for j in range(a, b))) for a, b in zip(optical[:-1], optical[1:])]
    return [surfaces[i] for i in optical], gaps


def _zmx_diameter(optical: list[Surface]) -> tuple[float, str]:
    mema = [s.mechanical_semi_diameter for s in optical if s.mechanical_semi_diameter]
    if mema:
        return 2.0 * max(mema), DIAMETER_MEMA
    return 2.0 * max(s.semi_diameter for s in optical), DIAMETER_DIAM


def _zmx_sag(surface: Surface, r: np.ndarray) -> np.ndarray:
    coeffs = tuple(surface.parm(n) for n in range(1, 9)) if surface.type == "EVENASPH" else ()
    return even_asphere_sag(r, surface.curvature, surface.conic, coeffs)


def align_and_compare(rx: Prescription, body: StepBody, tol: CrossCheckTolerances | None = None, *, part: str | None = None) -> CrossCheckResult:
    """ZMX 처방과 STEP 몸체를 정렬해 비교한다. 예외를 던지지 않는다 — 정렬 실패는 `fail_to_align`."""
    tol = tol or CrossCheckTolerances()
    part = part or rx.name
    try:
        optical, gaps = zmx_optical_surfaces(rx)
        alignment = align_step(body, [s.curvature for s in optical], gaps, max_sag_residual_um=tol.sag_residual_um)
    except (AlignmentError, ValueError, np.linalg.LinAlgError) as error:
        return CrossCheckResult(part, STATUS_FAIL, (), tol, None, str(error))

    deltas = []
    for n, (step, zmx) in enumerate(zip(alignment.surfaces, optical), start=1):
        zmx_radius = math.inf if zmx.curvature == 0.0 else 1.0 / zmx.curvature
        if math.isinf(step.radius) and math.isinf(zmx_radius):
            delta = 0.0
        elif math.isinf(step.radius) or math.isinf(zmx_radius):
            delta = math.inf
        else:
            delta = step.radius - zmx_radius
        deltas.append(CrossCheckDelta(f"R{n}(S{zmx.index})", step.radius, zmx_radius, delta, tol.radius_limit(zmx_radius)))
        if step.kind == "asphere":
            _, r = _radial(step.points, np.zeros(3), np.array([0.0, 0.0, 1.0]))
            error = np.abs(step.points[:, 2] - step.z - _zmx_sag(zmx, r))
            worst = float(np.nanmax(np.where(np.isfinite(error), error, np.inf))) * 1e3
            deltas.append(CrossCheckDelta(f"sag{n}(S{zmx.index})", worst, 0.0, worst, tol.sag_residual_um, "µm"))
    for n, (step_gap, zmx_gap, zmx) in enumerate(zip(alignment.gaps(), gaps, optical), start=1):
        deltas.append(CrossCheckDelta(f"T{n}(S{zmx.index})", step_gap, zmx_gap, step_gap - zmx_gap, tol.center_thickness_mm))
    zmx_diameter, source = _zmx_diameter(optical)
    step_diameter = 2.0 * alignment.rim_radius
    deltas.append(CrossCheckDelta("diameter", step_diameter, zmx_diameter, step_diameter - zmx_diameter, tol.diameter_mm))
    notes = [] if source == DIAMETER_MEMA else ["MEMA 없음 — 지름을 DIAM과 비교(DIAM 대체)"]
    if alignment.axis_tilt_mrad is None:
        notes.append(TILT_UNMEASURABLE)
    else:
        tilt = alignment.axis_tilt_mrad
        deltas.append(CrossCheckDelta("axis_tilt", tilt, 0.0, tilt, tol.axis_tilt_mrad, "mrad"))
    status = STATUS_OK if all(delta.ok for delta in deltas) else STATUS_WARN
    message = " · ".join(notes)
    return CrossCheckResult(part, status, tuple(deltas), tol, alignment.transform, message, source, alignment)


# ── STEP 전용 복원 ────────────────────────────────────────────────────────────


def element_count(alignment: StepAlignment) -> int:
    """유리 요소 수 = 같은 몸체를 공유하는 이웃 광학면 쌍의 수."""
    return sum(1 for a, b in zip(alignment.surfaces[:-1], alignment.surfaces[1:]) if a.solids & b.solids)


def recover_prescription(
    body: StepBody,
    materials,
    *,
    name: str = "",
    direction: float | None = None,
    max_sag_residual_um: float = DEFAULT_MAX_RESIDUAL_UM,
) -> Recovery:
    """ZMX 없는 렌즈 STEP → `Recovery`(처방 + 정렬). `materials`는 요소(로컬 +z 순서)마다 유리 이름.

    구면·평면은 해석 값 그대로, B-spline 면은 EVENASPH(R, k = 0 고정, A4…A16)로 피팅한다(`geometry/asphere_fit`). 피팅 잔차가 임계값을 넘으면
    `notes`에 남긴다(처방은 그래도 만든다). `mechanical_semi_diameter` = 림 반경, `semi_diameter` = 면 최대 반경.
    """
    alignment = align_step(body, direction=direction, max_sag_residual_um=max_sag_residual_um)
    materials = [materials] if isinstance(materials, str) else list(materials)
    count = element_count(alignment)
    if len(materials) != count:
        raise ValueError(f"재질 수가 요소 수와 다르다: 요소 {count} · 재질 {len(materials)}")
    notes = []
    surfaces = [Surface(index=0, thickness=0.0)]
    pending = iter(materials)
    gaps = alignment.gaps() + [0.0]
    for n, (step, gap) in enumerate(zip(alignment.surfaces, gaps), start=1):
        glass = None
        if n < len(alignment.surfaces) and step.solids & alignment.surfaces[n].solids:
            glass = GlassSpec(next(pending))
        surface = Surface(
            index=n,
            type="EVENASPH" if step.kind == "asphere" else "STANDARD",
            curvature=step.curvature,
            conic=step.conic,
            thickness=float(gap),
            semi_diameter=step.semi_diameter,
            glass=glass,
            mechanical_semi_diameter=alignment.rim_radius,
            comment=f"STEP {step.kind}",
        )
        if step.kind == "asphere":
            surface.parms = {k: float(a) for k, a in enumerate(step.coeffs, start=1)}
            if not step.fit.converged:
                notes.append(f"S{n} {step.fit.message}")
            elif not step.fit.ok:
                notes.append(
                    f"S{n} 비구면 피팅 잔차 {step.fit.max_residual_um:.3g} µm > 임계값 {step.fit.threshold_um:.3g} µm"
                )
        surfaces.append(surface)
    surfaces.append(Surface(index=len(surfaces), thickness=0.0))
    rx = Prescription(name=name, unit="MM", length_scale_to_mm=1.0, surfaces=surfaces, source=None)
    return Recovery(rx, alignment, tuple(notes))
