"""드래그 간섭 차단 — BVH-BVH 겹침, 부분 스텝, 이분, 프레임 예산 (L0, 플랜 §3.6).

겹침(`bvh_overlap`)은 **표면 교차**다(삼각형끼리 닿거나 뚫음). 한 몸체가 다른 몸체 안에 통째로
들어간 상태(포함)는 표면이 만나지 않으므로 따로 `contains`(닫힌 메시 광선 홀짝)로 본다. 부분 스텝이
벽을 건너뛰지 못하므로 드래그로는 포함에 들어갈 수 없어, 부분 스텝 검사는 표면 교차만 쓰고
놓기·수치 입력·스냅 같은 순간 이동 검사(`overlapping`)가 포함까지 본다.

부분 스텝(터널링 방지): 자세 A → B 이동을 피벗 p 둘레 회전(slerp) + p의 직선 이동으로 보간한다.
몸체 점의 경로 길이는 D = |Δp| + |Δθ|·r_max(p) 이하이므로(r_max = p에서 메시 정점까지 최대 거리)
n = ⌈D / step⌉ 등분하면 한 부분 스텝의 점 변위가 step(0.05 mm) 이하다. 첫 간섭 부분 스텝 직전
(마지막 비간섭 부분 스텝)에서 멈추면 침투·틈 모두 step 이하이고, 이분(최대 4회)은 선택적 다듬기다.

프레임 예산: 한 프레임의 질의 시간 n·t_query + n_bisect·t_query가 budget_s(20 ms)를 넘지 않게
도달 가능한 부분 스텝까지만 움직이고 나머지는 다음 프레임으로 넘긴다(이월). 이월이 catch_up_s
(250 ms)를 넘게 이어지면 남은 이동을 버리고 `speed_limited`로 알린다.

규약:
- 스냅된 쌍은 `exempt(a, b)`로 검사에서 뺀다.
- 잡은 순간(첫 propose) 이미 겹친(표면 교차·포함) 쌍은 떨어질 때까지 검사하지 않는다 — 겹친 채
  놓인 부품을 끌어 빼낼 수 있어야 한다. 한 번 떨어지면 다시 검사한다(도로 넣거나 더 깊이 못 넣는다).
- 강체 무리(스냅된 자손)는 잡은 몸체와 같은 부분 스텝 일정으로 함께 검사한다.
- 놓을 때(`release`) 정밀 메시로 드래그 경로를 같은 부분 스텝 규칙으로 재검사한다. 거친 메시의
  현(chord)이 참 곡면보다 0.2 mm까지 안쪽이라 거친 메시만으로는 침투 ≤0.05 mm를 보장하지 못한다.
  재검사는 표면 교차뿐 아니라 포함도 없는 경유 자세에서만 시작한다 — 놓은 몸체가 다른 몸체 안에
  들어간 채 끝나지 않는다(못 찾으면 잡은 자세로 되돌리고 `restored`·`still_overlapping`·경고로 알린다).
- 포함 검사는 바깥 몸체 메시가 닫혀 있을 때(`CollisionBody.closed`)만 한다 — 열린 메시는 광선 홀짝이
  틀리므로 건너뛰고 INFO 로그를 한 번 남긴다. 드래그 중 포함 검사 시간도 프레임 예산에 넣는다.
"""

from __future__ import annotations

import logging
import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from zmx_optics3d.geometry.mesh_bvh import MeshBVH, build_mesh_bvh, ray_hits_node
from zmx_optics3d.geometry.pose import Pose
from zmx_optics3d.geometry.solids import TriangleMesh
from zmx_optics3d.jitconfig import kernel

log = logging.getLogger(__name__)

STEP_MM = 0.05
N_BISECT = 4
FRAME_BUDGET_S = 0.020
CATCH_UP_S = 0.25
# 박스 쌍 검사 여유(mm) — 좌표 변환 반올림으로 닿는 삼각형 쌍을 가지치지 않게 한다.
_BOX_PAD = 1e-9
# 동시 하강 스택. 한 번 꺼낼 때 최대 2개를 쌓으므로 깊이 합 + 1을 넘지 않는다.
_OVERLAP_STACK = 256


# ---------------------------------------------------------------------------
# 삼각형-삼각형 (분리축)
# ---------------------------------------------------------------------------


@kernel
def _separated(ax, ay, az, p, q):
    """축 (ax, ay, az) 위에서 두 삼각형 p, q(각 9칸)의 투영 구간이 떨어져 있는지 (닿으면 겹침)."""
    p0 = ax * p[0] + ay * p[1] + az * p[2]
    p1 = ax * p[3] + ay * p[4] + az * p[5]
    p2 = ax * p[6] + ay * p[7] + az * p[8]
    q0 = ax * q[0] + ay * q[1] + az * q[2]
    q1 = ax * q[3] + ay * q[4] + az * q[5]
    q2 = ax * q[6] + ay * q[7] + az * q[8]
    return max(p0, p1, p2) < min(q0, q1, q2) or max(q0, q1, q2) < min(p0, p1, p2)


@kernel
def tri_tri_overlap(p, q):
    """두 삼각형(각 (x0, y0, z0, …, z2) 9칸)이 닫힌 집합으로서 만나는지.

    분리축 정리: 두 법선, 모서리 쌍의 외적 9개, 평면 안 모서리 법선 6개(동일 평면 경우).
    어느 축에서든 투영이 떨어지면 분리, 아니면 교차다. 법선 축을 먼저 봐서 대부분 일찍 끝난다.
    퇴화 축(영벡터)은 투영이 모두 0이라 분리로 판정되지 않는다.
    """
    ex0 = p[3] - p[0]
    ey0 = p[4] - p[1]
    ez0 = p[5] - p[2]
    ex1 = p[6] - p[3]
    ey1 = p[7] - p[4]
    ez1 = p[8] - p[5]
    ex2 = p[0] - p[6]
    ey2 = p[1] - p[7]
    ez2 = p[2] - p[8]
    fx0 = q[3] - q[0]
    fy0 = q[4] - q[1]
    fz0 = q[5] - q[2]
    fx1 = q[6] - q[3]
    fy1 = q[7] - q[4]
    fz1 = q[8] - q[5]
    fx2 = q[0] - q[6]
    fy2 = q[1] - q[7]
    fz2 = q[2] - q[8]

    nx = ey0 * ez1 - ez0 * ey1
    ny = ez0 * ex1 - ex0 * ez1
    nz = ex0 * ey1 - ey0 * ex1
    if _separated(nx, ny, nz, p, q):
        return False
    mx = fy0 * fz1 - fz0 * fy1
    my = fz0 * fx1 - fx0 * fz1
    mz = fx0 * fy1 - fy0 * fx1
    if _separated(mx, my, mz, p, q):
        return False

    for i in range(3):
        if i == 0:
            ex, ey, ez = ex0, ey0, ez0
        elif i == 1:
            ex, ey, ez = ex1, ey1, ez1
        else:
            ex, ey, ez = ex2, ey2, ez2
        for j in range(3):
            if j == 0:
                fx, fy, fz = fx0, fy0, fz0
            elif j == 1:
                fx, fy, fz = fx1, fy1, fz1
            else:
                fx, fy, fz = fx2, fy2, fz2
            if _separated(ey * fz - ez * fy, ez * fx - ex * fz, ex * fy - ey * fx, p, q):
                return False
        # 평면 안 모서리 법선 (동일 평면일 때 필요한 축)
        if _separated(ny * ez - nz * ey, nz * ex - nx * ez, nx * ey - ny * ex, p, q):
            return False
    for j in range(3):
        if j == 0:
            fx, fy, fz = fx0, fy0, fz0
        elif j == 1:
            fx, fy, fz = fx1, fy1, fz1
        else:
            fx, fy, fz = fx2, fy2, fz2
        if _separated(my * fz - mz * fy, mz * fx - mx * fz, mx * fy - my * fx, p, q):
            return False
    return True


# ---------------------------------------------------------------------------
# BVH-BVH 동시 하강
# ---------------------------------------------------------------------------


@kernel
def _boxes_overlap(bounds_a, ia, bounds_b, ib, rot, trans, abs_rot):
    """A 좌표계의 박스 A와, (rot, trans)로 A 좌표계에 놓인 박스 B가 겹칠 수 있는지.

    분리축 6개(A의 세 축, B의 세 축)만 본다 — 보수적(겹침을 놓치지 않음).
    """
    ca0 = 0.5 * (bounds_a[ia, 0] + bounds_a[ia, 1])
    ca1 = 0.5 * (bounds_a[ia, 2] + bounds_a[ia, 3])
    ca2 = 0.5 * (bounds_a[ia, 4] + bounds_a[ia, 5])
    ha0 = 0.5 * (bounds_a[ia, 1] - bounds_a[ia, 0]) + _BOX_PAD
    ha1 = 0.5 * (bounds_a[ia, 3] - bounds_a[ia, 2]) + _BOX_PAD
    ha2 = 0.5 * (bounds_a[ia, 5] - bounds_a[ia, 4]) + _BOX_PAD
    cb0 = 0.5 * (bounds_b[ib, 0] + bounds_b[ib, 1])
    cb1 = 0.5 * (bounds_b[ib, 2] + bounds_b[ib, 3])
    cb2 = 0.5 * (bounds_b[ib, 4] + bounds_b[ib, 5])
    hb0 = 0.5 * (bounds_b[ib, 1] - bounds_b[ib, 0]) + _BOX_PAD
    hb1 = 0.5 * (bounds_b[ib, 3] - bounds_b[ib, 2]) + _BOX_PAD
    hb2 = 0.5 * (bounds_b[ib, 5] - bounds_b[ib, 4]) + _BOX_PAD
    # A 좌표계에서 B 중심 − A 중심
    d0 = rot[0, 0] * cb0 + rot[0, 1] * cb1 + rot[0, 2] * cb2 + trans[0] - ca0
    d1 = rot[1, 0] * cb0 + rot[1, 1] * cb1 + rot[1, 2] * cb2 + trans[1] - ca1
    d2 = rot[2, 0] * cb0 + rot[2, 1] * cb1 + rot[2, 2] * cb2 + trans[2] - ca2
    if abs(d0) > ha0 + abs_rot[0, 0] * hb0 + abs_rot[0, 1] * hb1 + abs_rot[0, 2] * hb2:
        return False
    if abs(d1) > ha1 + abs_rot[1, 0] * hb0 + abs_rot[1, 1] * hb1 + abs_rot[1, 2] * hb2:
        return False
    if abs(d2) > ha2 + abs_rot[2, 0] * hb0 + abs_rot[2, 1] * hb1 + abs_rot[2, 2] * hb2:
        return False
    for j in range(3):
        proj = abs(d0 * rot[0, j] + d1 * rot[1, j] + d2 * rot[2, j])
        hb = hb0 if j == 0 else (hb1 if j == 1 else hb2)
        if proj > hb + ha0 * abs_rot[0, j] + ha1 * abs_rot[1, j] + ha2 * abs_rot[2, j]:
            return False
    return True


@kernel
def _box_size(bounds, i):
    return (bounds[i, 1] - bounds[i, 0]) + (bounds[i, 3] - bounds[i, 2]) + (bounds[i, 5] - bounds[i, 4])


@kernel
def bvh_overlap_arrays(tri_a, bounds_a, meta_a, tri_b, bounds_b, meta_b, rot, trans):
    """메시 A(자기 좌표계)와 (rot, trans)로 A 좌표계에 놓인 메시 B의 표면이 만나는지.

    두 BVH를 동시에 하강한다. 둘 다 잎이면 삼각형 쌍 검사, 아니면 박스가 큰 쪽(잎이 아닌 쪽)을 나눈다.
    오른쪽 자식 = escape[왼쪽 자식].
    """
    if meta_a.shape[0] == 0 or meta_b.shape[0] == 0:
        return False
    abs_rot = np.abs(rot)
    stack = np.empty((_OVERLAP_STACK, 2), dtype=np.int64)
    qb = np.empty(9)
    stack[0, 0] = 0
    stack[0, 1] = 0
    sp = 1
    while sp > 0:
        sp -= 1
        ia = stack[sp, 0]
        ib = stack[sp, 1]
        if not _boxes_overlap(bounds_a, ia, bounds_b, ib, rot, trans, abs_rot):
            continue
        count_a = meta_a[ia, 2]
        count_b = meta_b[ib, 2]
        if count_a > 0 and count_b > 0:
            first_a = meta_a[ia, 1]
            first_b = meta_b[ib, 1]
            for kb in range(first_b, first_b + count_b):
                for v in range(3):
                    x = tri_b[kb, 3 * v]
                    y = tri_b[kb, 3 * v + 1]
                    z = tri_b[kb, 3 * v + 2]
                    qb[3 * v] = rot[0, 0] * x + rot[0, 1] * y + rot[0, 2] * z + trans[0]
                    qb[3 * v + 1] = rot[1, 0] * x + rot[1, 1] * y + rot[1, 2] * z + trans[1]
                    qb[3 * v + 2] = rot[2, 0] * x + rot[2, 1] * y + rot[2, 2] * z + trans[2]
                for ka in range(first_a, first_a + count_a):
                    if tri_tri_overlap(tri_a[ka], qb):
                        return True
            continue
        if count_b > 0 or (count_a == 0 and _box_size(bounds_a, ia) >= _box_size(bounds_b, ib)):
            left = ia + 1
            stack[sp, 0] = meta_a[left, 0]
            stack[sp, 1] = ib
            stack[sp + 1, 0] = left
            stack[sp + 1, 1] = ib
        else:
            left = ib + 1
            stack[sp, 0] = ia
            stack[sp, 1] = meta_b[left, 0]
            stack[sp + 1, 0] = ia
            stack[sp + 1, 1] = left
        sp += 2
    return False


def bvh_overlap(bvh_a: MeshBVH, pose_a: Pose, bvh_b: MeshBVH, pose_b: Pose) -> bool:
    """전역 자세 pose_a·pose_b에 놓인 두 메시의 표면이 만나는지."""
    rt = pose_a.rotation.T
    rot = np.ascontiguousarray(rt @ pose_b.rotation)
    trans = np.ascontiguousarray(rt @ (pose_b.translation - pose_a.translation))
    return bool(
        bvh_overlap_arrays(
            bvh_a.tri, bvh_a.node_bounds, bvh_a.node_meta, bvh_b.tri, bvh_b.node_bounds, bvh_b.node_meta, rot, trans
        )
    )


# ---------------------------------------------------------------------------
# 포함 (점-닫힌 메시 안, 광선 홀짝)
# ---------------------------------------------------------------------------

# 광선이 삼각형 모서리·꼭짓점·면 안을 스치면(무게중심 좌표나 기울기가 이 여유 안이면) 홀짝이 모호하다.
_EDGE_EPS = 1e-9
_PARALLEL_EPS = 1e-12
_PARITY_TRIES = 8
_PARITY_SEED = 20260927


@kernel
def ray_crossings(ox, oy, oz, dx, dy, dz, tri, node_bounds, node_meta):
    """메시 로컬 반직선 (t > 0)이 지나는 삼각형 수. 모서리·꼭짓점·면 스침이면 −1(방향을 바꿔 다시)."""
    n_nodes = node_meta.shape[0]
    count = 0
    i = 0
    while i < n_nodes:
        if not ray_hits_node(ox, oy, oz, dx, dy, dz, node_bounds, i, 0.0, math.inf):
            i = node_meta[i, 0]
            continue
        n_tri = node_meta[i, 2]
        if n_tri > 0:
            first = node_meta[i, 1]
            for k in range(first, first + n_tri):
                e1x = tri[k, 3] - tri[k, 0]
                e1y = tri[k, 4] - tri[k, 1]
                e1z = tri[k, 5] - tri[k, 2]
                e2x = tri[k, 6] - tri[k, 0]
                e2y = tri[k, 7] - tri[k, 1]
                e2z = tri[k, 8] - tri[k, 2]
                px = dy * e2z - dz * e2y
                py = dz * e2x - dx * e2z
                pz = dx * e2y - dy * e2x
                det = e1x * px + e1y * py + e1z * pz
                scale = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z) * math.sqrt(e2x * e2x + e2y * e2y + e2z * e2z)
                sx = ox - tri[k, 0]
                sy = oy - tri[k, 1]
                sz = oz - tri[k, 2]
                if abs(det) <= _PARALLEL_EPS * scale:
                    # 광선이 삼각형 평면과 나란하다: 평면 위에 있으면 모호, 아니면 만나지 않는다
                    nx = e1y * e2z - e1z * e2y
                    ny = e1z * e2x - e1x * e2z
                    nz = e1x * e2y - e1y * e2x
                    if abs(sx * nx + sy * ny + sz * nz) <= _EDGE_EPS * scale:
                        return -1
                    continue
                inv = 1.0 / det
                u = (sx * px + sy * py + sz * pz) * inv
                if u < -_EDGE_EPS or u > 1.0 + _EDGE_EPS:
                    continue
                qx = sy * e1z - sz * e1y
                qy = sz * e1x - sx * e1z
                qz = sx * e1y - sy * e1x
                v = (dx * qx + dy * qy + dz * qz) * inv
                if v < -_EDGE_EPS or u + v > 1.0 + _EDGE_EPS:
                    continue
                t = (e2x * qx + e2y * qy + e2z * qz) * inv
                if t < -_EDGE_EPS:
                    continue
                if u <= _EDGE_EPS or v <= _EDGE_EPS or u + v >= 1.0 - _EDGE_EPS or t <= _EDGE_EPS:
                    return -1  # 모서리·꼭짓점을 지나거나 시작점이 표면 위
                count += 1
        i += 1
    return count


def point_in_mesh(bvh: MeshBVH, point) -> bool:
    """점(메시 로컬)이 닫힌 메시 안인지 — 광선 홀짝. 모서리에 걸리면 흔든 방향으로 다시 쏜다.

    방향은 고정 시드로 뽑아 결정적이다. 모든 방향이 모호하면(사실상 표면 위의 점) 안으로 본다 — 간섭
    판정에서 표면 위는 닿음이므로 보수적인 쪽이다.
    """
    if bvh.n_nodes == 0:
        return False
    x, y, z = (float(v) for v in np.asarray(point, dtype=np.float64).reshape(3))
    b = bvh.node_bounds[0]
    if not (b[0] <= x <= b[1] and b[2] <= y <= b[3] and b[4] <= z <= b[5]):
        return False
    rng = np.random.default_rng(_PARITY_SEED)
    for _ in range(_PARITY_TRIES):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        count = ray_crossings(x, y, z, d[0], d[1], d[2], bvh.tri, bvh.node_bounds, bvh.node_meta)
        if count >= 0:
            return count % 2 == 1
    return True


def is_closed_mesh(bvh: MeshBVH) -> bool:
    """메시가 닫혔는지: 같은 자리 정점을 합친 뒤 모든 모서리를 삼각형 둘이 쓴다(광선 홀짝의 전제).

    STEP 테셀레이션은 면마다 정점을 따로 두므로 좌표로 합친다(격자 = 좌표 크기의 1e-9배, 최소 1e-9 mm).
    한 점으로 뭉개진 삼각형은 뺀다.
    """
    if bvh.n_triangles == 0:
        return False
    points = bvh.tri.reshape(-1, 3)
    tol = 1e-9 * max(1.0, float(np.abs(points).max()))
    grid = np.ascontiguousarray(np.round(points / tol).astype(np.int64))
    _, ids = np.unique(grid.view(np.dtype((np.void, 24))).ravel(), return_inverse=True)  # 행 단위 unique(빠른 1차원)
    tris = ids.reshape(-1, 3).astype(np.int64)
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])]
    if len(tris) == 0:
        return False
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges[:, 0] * (int(ids.max()) + 1) + edges[:, 1], return_counts=True)
    return bool(np.all(counts == 2))


def _probe_points(points: np.ndarray) -> np.ndarray:
    """포함 검사에 쓸 몸체 점: 첫 정점 + 각 축 극점(여러 껍질 중 하나만 안에 든 경우도 잡는다)."""
    if len(points) == 0:
        return points
    index = {0, *points.argmin(axis=0).tolist(), *points.argmax(axis=0).tolist()}
    return points[sorted(index)]


def _world_box(bvh: MeshBVH, pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    b = bvh.node_bounds[0]
    corners = np.array([[b[i], b[2 + j], b[4 + k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    world = corners @ pose.rotation.T + pose.translation
    return world.min(axis=0), world.max(axis=0)


def contains(bvh_outer: MeshBVH, pose_outer: Pose, points_inner: np.ndarray, pose_inner: Pose) -> bool:
    """inner 몸체(로컬 점 points_inner)의 일부가 표면 교차 없이 outer 닫힌 몸체 안에 들었는지.

    표면이 만나지 않는다는 전제에서 부른다(그러면 한 점이 안이면 그 껍질이 통째로 안이다).
    """
    probes = _probe_points(np.asarray(points_inner, dtype=np.float64))
    if len(probes) == 0 or bvh_outer.n_nodes == 0:
        return False
    world = probes @ pose_inner.rotation.T + pose_inner.translation
    lo, hi = _world_box(bvh_outer, pose_outer)
    inside_box = np.all((world >= lo) & (world <= hi), axis=1)
    if not inside_box.any():
        return False
    local = (world[inside_box] - pose_outer.translation) @ pose_outer.rotation
    return any(point_in_mesh(bvh_outer, p) for p in local)


def bodies_interfere(bvh_a: MeshBVH, points_a, pose_a: Pose, bvh_b: MeshBVH, points_b, pose_b: Pose) -> bool:
    """표면이 만나거나, 한 몸체가 다른 몸체 안에 (일부라도) 통째로 들어 있으면 간섭."""
    if bvh_overlap(bvh_a, pose_a, bvh_b, pose_b):
        return True
    return contains(bvh_b, pose_b, points_a, pose_a) or contains(bvh_a, pose_a, points_b, pose_b)


# ---------------------------------------------------------------------------
# 자세 보간
# ---------------------------------------------------------------------------


def _quaternion(rotation: np.ndarray) -> np.ndarray:
    """회전행렬 → 단위 사원수 (w, x, y, z), w ≥ 0 (Shepperd)."""
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(1.0 + trace)
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return q if q[0] >= 0.0 else -q


def _axis_angle(rotation: np.ndarray) -> tuple[np.ndarray, float]:
    """회전행렬 → (단위 축, 각 [0, π])."""
    q = _quaternion(rotation)
    sin_half = float(np.linalg.norm(q[1:]))
    angle = 2.0 * math.atan2(sin_half, q[0])
    if sin_half == 0.0:
        return np.array([0.0, 0.0, 1.0]), 0.0
    return q[1:] / sin_half, angle


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues: 단위 축 둘레 angle 회전."""
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


@dataclass(frozen=True, eq=False)
class Motion:
    """start → end 이동. 몸체 로컬 피벗 pivot이 직선으로 움직이고 몸체는 그 둘레로 slerp 회전한다."""

    start: Pose
    end: Pose
    pivot: np.ndarray  # 몸체 로컬 좌표

    def __post_init__(self):
        object.__setattr__(self, "pivot", np.asarray(self.pivot, dtype=np.float64).reshape(3))
        axis, angle = _axis_angle(self.end.rotation @ self.start.rotation.T)
        object.__setattr__(self, "_axis", axis)
        object.__setattr__(self, "angle", angle)
        p0 = self.start.point_to_global(self.pivot)
        object.__setattr__(self, "_p0", p0)
        object.__setattr__(self, "_dp", self.end.point_to_global(self.pivot) - p0)

    @property
    def pivot_travel(self) -> float:
        return float(np.linalg.norm(self._dp))

    def displacement_bound(self, points: np.ndarray) -> float:
        """points(몸체 로컬) 중 어느 점도 이 이동에서 이보다 긴 경로를 가지 않는다: |Δp| + |Δθ|·r_max."""
        r_max = float(np.sqrt(((points - self.pivot) ** 2).sum(axis=1).max())) if len(points) else 0.0
        return self.pivot_travel + self.angle * r_max

    def pose_at(self, s: float) -> Pose:
        if s <= 0.0:
            return self.start
        if s >= 1.0:
            return self.end
        rotation = _rotation(self._axis, s * self.angle) @ self.start.rotation
        pivot_world = self._p0 + s * self._dp
        return Pose(rotation, pivot_world - rotation @ self.pivot)


def substep_count(displacement_bound: float, step: float = STEP_MM) -> int:
    """부분 스텝 수 n = ⌈D / step⌉ (최소 1)."""
    return max(1, math.ceil(displacement_bound / step))


# ---------------------------------------------------------------------------
# 몸체와 가드
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CollisionBody:
    """간섭 검사용 몸체: 드래그 중에 쓰는 거친 메시와 놓을 때 쓰는 정밀 메시(선택)의 BVH."""

    coarse: MeshBVH
    coarse_points: np.ndarray
    fine: MeshBVH | None = None
    fine_points: np.ndarray | None = None
    center: np.ndarray = field(init=False)  # 몸체 로컬 경계 구 중심
    radius: float = field(init=False)
    closed: bool = field(init=False)  # 포함 검사에 쓰는 메시(정밀, 없으면 거친)가 닫혔는지

    def __post_init__(self):
        points = self.coarse_points if self.fine_points is None else np.vstack([self.coarse_points, self.fine_points])
        if len(points) == 0:
            center, radius = np.zeros(3), 0.0
        else:
            center = 0.5 * (points.min(axis=0) + points.max(axis=0))
            radius = float(np.sqrt(((points - center) ** 2).sum(axis=1).max()))
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "closed", is_closed_mesh(self.level(True)[0]))

    @staticmethod
    def from_meshes(coarse: TriangleMesh, fine: TriangleMesh | None = None) -> CollisionBody:
        return CollisionBody(
            build_mesh_bvh(coarse),
            np.asarray(coarse.vertices, dtype=np.float64),
            None if fine is None else build_mesh_bvh(fine),
            None if fine is None else np.asarray(fine.vertices, dtype=np.float64),
        )

    def level(self, fine: bool) -> tuple[MeshBVH, np.ndarray]:
        if fine and self.fine is not None:
            return self.fine, self.fine_points
        return self.coarse, self.coarse_points


@dataclass(frozen=True)
class MoveResult:
    pose: Pose
    reached: bool  # 목표 자세에 도달
    blocked_by: object = None  # 간섭으로 멈췄으면 상대 몸체 키
    carried: bool = False  # 프레임 예산이 모자라 남은 이동을 다음 프레임으로 넘김
    speed_limited: bool = False  # 이월이 catch_up_s를 넘어 남은 이동을 버림
    queries: int = 0  # 부분 스텝·이분 겹침 질의 수
    elapsed_s: float = 0.0
    still_overlapping: tuple = ()  # release: 놓은 자세에서 간섭(표면 교차·포함)하는 상대
    restored: bool = False  # release: 간섭 없는 자세를 찾지 못해 잡은 자세로 되돌림(경고도 낸다)


class CollisionWarning(UserWarning):
    """놓기가 간섭 없는 자세를 찾지 못해 잡은 자세로 되돌렸다."""


@dataclass
class _Drag:
    pivot: np.ndarray | None  # 이번 드래그의 몸체 로컬 피벗 (None이면 경계 구 중심)
    ignored: set  # 잡을 때 이미 겹친 (움직이는 몸체, 상대) 쌍 (거친 메시) — 한 번 떨어지면 빠진다
    segments: list  # 실제로 움직인 Motion 목록 (놓을 때 정밀 재검사 경로)
    group: dict = field(default_factory=dict)  # 함께 움직이는 몸체 → 잡은 몸체 로컬 기준 상대 자세
    target: Pose | None = None  # 이월 중인 목표
    lag_since: float | None = None
    cleared: set = field(default_factory=set)  # ignored에서 떨어져 나간 쌍 (놓을 때도 다시 면제하지 않는다)
    points: dict = field(default_factory=dict)  # fine → 무리 전체 정점 (잡은 몸체 로컬)
    clear_cost: float = 0.0  # 프레임 끝 떨어짐 검사(포함 검사 포함) 시간 추정 — 부분 스텝 예산에서 뺀다


class CollisionGuard:
    """드래그 자세 제안을 간섭 없는 자세로 바꾼다.

    `propose(key, target)`을 프레임마다 부르고, 드래그가 끝나면 `release(key)`를 부른다.
    `budget_s=None`이면 프레임 예산 없이 끝까지 쓸어 간다(테스트·일괄 처리용).

    `exempt_pairs`는 스냅된 쌍의 출처다: `(a, b) -> bool` 호출 가능 객체(예: 조립체의 `is_exempt`)나
    쌍 모음(`{frozenset((a, b)), …}` 또는 `[(a, b), …]`). 이 모듈은 scene을 모르므로 조립체는 호출
    가능 객체로만 들어온다. `exempt()`로 더한 쌍은 그와 합쳐진다.

    강체 무리: 드래그 시작 때 `propose(key, target, group=[…])`로 함께 움직일 몸체(스냅된 자손)를
    주면 무리 전체가 key와 같은 부분 스텝 일정으로 움직이고, 구성원마다 무리 밖 몸체와 검사된다
    (구성원끼리는 검사하지 않고, 구성원–바깥 쌍의 면제는 그대로 적용된다).

    잡을 때 이미 겹친 쌍(표면 교차 또는 포함)은 빼낼 수 있게 면제하되, 드래그 중 한 번이라도 떨어지면
    면제를 거둔다 — 다시 들어가거나 더 깊이 넣을 수 없다. 끝까지 떨어지지 않았으면 `release`가
    `still_overlapping`으로 알린다.
    """

    def __init__(
        self,
        *,
        step: float = STEP_MM,
        n_bisect: int = N_BISECT,
        refine: bool = True,
        budget_s: float | None = FRAME_BUDGET_S,
        catch_up_s: float = CATCH_UP_S,
        clock=time.perf_counter,
        exempt_pairs=None,
    ):
        if step <= 0.0:
            raise ValueError("step은 양수")
        self.step = step
        self.n_bisect = n_bisect
        self.refine = refine
        self.budget_s = budget_s
        self.catch_up_s = catch_up_s
        self.clock = clock
        self._bodies: dict = {}
        self._poses: dict = {}
        self._exempt: set = set()
        self._exempt_fn = None
        if callable(exempt_pairs):
            self._exempt_fn = exempt_pairs
        elif exempt_pairs is not None:
            self._exempt = {frozenset(pair) for pair in exempt_pairs}
        self._drags: dict = {}
        self._query_estimate = 0.0
        self._open_logged: set = set()

    # --- 씬 ---

    def add_body(self, key, body: CollisionBody, pose: Pose) -> None:
        if key in self._bodies:
            raise KeyError(f"이미 있는 몸체: {key!r}")
        self._bodies[key] = body
        self._poses[key] = pose

    def remove_body(self, key) -> None:
        del self._bodies[key]
        del self._poses[key]
        self._drags.pop(key, None)
        self._exempt = {pair for pair in self._exempt if key not in pair}

    def pose(self, key) -> Pose:
        return self._poses[key]

    def set_pose(self, key, pose: Pose) -> None:
        """검사 없이 자세를 바꾼다(스냅·수치 입력). 진행 중인 드래그는 끝난다."""
        self._poses[key] = pose
        self._drags.pop(key, None)

    def exempt(self, a, b) -> None:
        """스냅된 쌍: 서로 간섭 검사하지 않는다."""
        self._exempt.add(frozenset((a, b)))

    def unexempt(self, a, b) -> None:
        self._exempt.discard(frozenset((a, b)))

    def is_exempt(self, a, b) -> bool:
        if frozenset((a, b)) in self._exempt:
            return True
        return self._exempt_fn is not None and bool(self._exempt_fn(a, b))

    def overlapping(self, key, pose: Pose | None = None, fine: bool = False, containment: bool = True) -> list:
        """key가 pose(기본: 현재 자세)에 있을 때 간섭하는 다른 몸체 (면제 쌍 제외).

        간섭 = 표면이 만남, 또는 containment면 한쪽이 다른 쪽 안에 통째로 든 것(놓기·수치 입력·스냅 검사).
        """
        pose = self._poses[key] if pose is None else pose
        others = [k for k in self._bodies if k != key and not self.is_exempt(key, k)]
        return [k for k in others if self._interferes(key, pose, k, fine, containment)]

    # --- 드래그 ---

    def propose(self, key, target: Pose | None = None, pivot=None, group=()) -> MoveResult:
        """이번 프레임에 key를 target 쪽으로 옮긴다. target=None이면 이월 중인 목표를 계속 쫓는다.

        pivot은 전역 좌표 회전 중심, group은 함께 움직일 몸체 키들(둘 다 드래그 시작 때만 쓰인다).
        돌려준 자세가 새 현재 자세다(무리 구성원 자세도 같이 옮긴다).
        """
        t0 = self.clock()
        start = self._poses[key]
        drag = self._drags.get(key)
        if drag is None:
            local_pivot = None if pivot is None else start.point_to_local(pivot)
            members = {m: start.inverse().compose(self._poses[m]) for m in group if m != key and m in self._bodies}
            drag = _Drag(local_pivot, set(), [], members)
            drag.ignored = {
                (m, other)
                for m, m_pose in self._movers(key, start, drag)
                for other in self._outsiders(key, m, drag)
                if self._interferes(m, m_pose, other, False, True)
            }
            # 잡을 때 검사는 모든 상대를 봤으므로 프레임마다 떨어졌는지 보는 검사 비용의 상계다
            drag.clear_cost = self.clock() - t0 if drag.ignored else 0.0
            self._drags[key] = drag
        if target is not None:
            drag.target = target
        if drag.target is None:
            return MoveResult(start, reached=True, elapsed_s=self.clock() - t0)

        # 프레임 끝의 떨어짐 검사(포함 검사 포함)도 예산 안에 들도록 그 몫을 부분 스텝 예산에서 뺀다
        deadline = None if self.budget_s is None else t0 + self.budget_s - (drag.clear_cost if drag.ignored else 0.0)
        motion = Motion(start, drag.target, self._pivot(key, drag))
        pose, s_done, hit, queries, out_of_time = self._sweep(key, drag, motion, drag.ignored, False, deadline)
        if s_done > 0.0:
            drag.segments.append(Motion(start, pose, motion.pivot))
        self._move_group(key, drag, pose)
        if drag.ignored:
            c0 = self.clock()
            self._clear_ignored(key, drag, pose)
            spent = self.clock() - c0
            drag.clear_cost = max(spent, 0.8 * drag.clear_cost + 0.2 * spent)
        now = self.clock()

        reached = hit is None and not out_of_time
        carried = speed_limited = False
        if out_of_time:
            if drag.lag_since is None:
                drag.lag_since = t0
            if now - drag.lag_since >= self.catch_up_s:
                speed_limited = True
                drag.target = None
                drag.lag_since = None
            else:
                carried = True
        else:
            drag.lag_since = None
            drag.target = None
        return MoveResult(pose, reached, hit, carried, speed_limited, queries, now - t0)

    def release(self, key) -> MoveResult:
        """드래그를 끝낸다. 정밀 메시가 있으면 드래그 경로를 정밀 메시로 다시 쓸어 침투를 없앤다.

        경로 끝에서부터 거꾸로 정밀 메시가 **표면 교차도 포함도 없는** 가장 늦은 경유 자세를 찾고,
        거기서부터 다시 부분 스텝으로 전진해 마지막 비간섭 자세에 놓는다. 잡을 때부터 간섭했고 드래그 중
        떨어진 적 없는 쌍만 계속 면제한다(떨어진 쌍은 다시 검사 — 도로 안에 놓이지 않는다).
        그런 경유 자세가 없으면(잡은 자세부터 포함돼 있던 경우) 경로를 거꾸로 부분 스텝으로 훑어 간섭 없는
        가장 늦은 자세에 놓고, 그것도 없으면 잡은 자세로 되돌리며 `restored`와 경고로 알린다.
        놓은 자세에서 간섭하는 상대는 모두 `still_overlapping`에 담는다.
        """
        t0 = self.clock()
        drag = self._drags.pop(key, None)
        current = self._poses[key]
        if drag is None:
            return MoveResult(current, reached=True, elapsed_s=self.clock() - t0)
        has_fine = any(self._bodies[m].fine is not None for m, _ in self._movers(key, current, drag))
        if not has_fine or not drag.segments:
            still = self._still_overlapping(key, drag, current, drag.ignored, False)
            return MoveResult(current, reached=True, elapsed_s=self.clock() - t0, still_overlapping=still)

        segments = drag.segments
        grab = segments[0].start
        grab_poses = dict(self._movers(key, grab, drag))
        all_pairs = [(m, other) for m in grab_poses for other in self._outsiders(key, m, drag)]
        ignored = {
            (m, other)
            for m, other in all_pairs
            if (m, other) not in drag.cleared and self._interferes(m, grab_poses[m], other, True, True)
        }
        pairs = [pair for pair in all_pairs if pair not in ignored]
        queries = 0
        first = None
        for index in range(len(segments) - 1, -1, -1):
            queries += 1
            if self._first_hit(key, drag, segments[index].start, pairs, True, containment=True) is None:
                first = index
                break

        hit = None
        restored = False
        if first is not None:
            pose = segments[first].start
            for segment in segments[first:]:
                motion = Motion(pose, segment.end, segment.pivot)
                pose, _, hit, n, _ = self._sweep(key, drag, motion, ignored, True, None)
                queries += n
                if hit is not None:
                    break
        else:
            pose, n = self._last_clear_pose(key, drag, segments, pairs)
            queries += n
            if pose is None:
                pose, restored = grab, True
        self._move_group(key, drag, pose)
        still = self._still_overlapping(key, drag, pose, all_pairs, True)
        if restored:
            warnings.warn(
                f"{key}: 간섭 없는 자세를 찾지 못해 잡은 자세로 되돌렸습니다 (간섭: {', '.join(map(str, still))})",
                CollisionWarning,
                stacklevel=2,
            )
        return MoveResult(
            pose,
            hit is None and not restored,
            hit,
            queries=queries,
            elapsed_s=self.clock() - t0,
            still_overlapping=still,
            restored=restored,
        )

    # --- 내부 ---

    def _pivot(self, key, drag: _Drag) -> np.ndarray:
        return self._bodies[key].center if drag.pivot is None else drag.pivot

    def _pair_overlap(self, key, pose: Pose, other, fine: bool) -> bool:
        bvh_a, _ = self._bodies[key].level(fine)
        bvh_b, _ = self._bodies[other].level(fine)
        return bvh_overlap(bvh_a, pose, bvh_b, self._poses[other])

    def _pair_contains(self, key, pose: Pose, other) -> bool:
        """표면이 만나지 않을 때: 한쪽이 다른 쪽 안에 들었는지 (정밀 메시가 있으면 그것으로).

        바깥이 될 몸체의 메시가 닫혀 있지 않으면 광선 홀짝이 틀리므로 그 방향은 보지 않는다.
        """
        body_a, body_b = self._bodies[key], self._bodies[other]
        bvh_a, points_a = body_a.level(True)
        bvh_b, points_b = body_b.level(True)
        pose_b = self._poses[other]
        if self._closed(other) and contains(bvh_b, pose_b, points_a, pose):
            return True
        return self._closed(key) and contains(bvh_a, pose, points_b, pose_b)

    def _closed(self, key) -> bool:
        closed = self._bodies[key].closed
        if not closed and key not in self._open_logged:
            self._open_logged.add(key)
            log.info("%s: 메시가 닫혀 있지 않아 포함(안에 통째로 듦) 검사를 건너뜁니다", key)
        return closed

    def _interferes(self, key, pose: Pose, other, fine: bool, containment: bool) -> bool:
        if self._pair_overlap(key, pose, other, fine):
            return True
        return containment and self._pair_contains(key, pose, other)

    def _movers(self, key, pose: Pose, drag: _Drag):
        """(몸체, 자세): key가 pose일 때 무리 구성원 전부."""
        yield key, pose
        for member, relative in drag.group.items():
            yield member, pose.compose(relative)

    def _outsiders(self, key, member, drag: _Drag) -> list:
        """member가 검사할 무리 밖 상대 (면제 쌍 제외)."""
        return [k for k in self._bodies if k != key and k not in drag.group and not self.is_exempt(member, k)]

    def _move_group(self, key, drag: _Drag, pose: Pose) -> None:
        for member, member_pose in self._movers(key, pose, drag):
            self._poses[member] = member_pose

    def _clear_ignored(self, key, drag: _Drag, pose: Pose) -> None:
        """잡을 때 겹쳤던 쌍 중 이제 떨어진 것은 면제를 거둔다."""
        if not drag.ignored:
            return
        poses = dict(self._movers(key, pose, drag))
        clear = {(m, other) for m, other in drag.ignored if not self._interferes(m, poses[m], other, False, True)}
        drag.ignored -= clear
        drag.cleared |= clear

    def _still_overlapping(self, key, drag: _Drag, pose: Pose, pairs, fine: bool) -> tuple:
        poses = dict(self._movers(key, pose, drag))
        hits = {other for m, other in pairs if m in poses and self._interferes(m, poses[m], other, fine, True)}
        return tuple(sorted(hits, key=str))

    def _group_points(self, key, drag: _Drag, fine: bool) -> np.ndarray:
        """무리 전체 정점 (key 로컬) — 부분 스텝 수의 변위 상계에 쓴다."""
        points = drag.points.get(fine)
        if points is None:
            parts = [self._bodies[key].level(fine)[1]]
            for member, relative in drag.group.items():
                local = self._bodies[member].level(fine)[1]
                parts.append(local @ relative.rotation.T + relative.translation)
            points = drag.points[fine] = np.vstack(parts)
        return points

    def _candidates(self, key, drag: _Drag, motion: Motion, ignored: set) -> list:
        """이 이동 동안 경계 구가 닿을 수 있는 (구성원, 상대) 쌍만 남긴다 (광역 단계)."""
        result = []
        for member, relative in [(key, None), *drag.group.items()]:
            body = self._bodies[member]
            center_local = body.center if relative is None else relative.point_to_global(body.center)
            center0 = motion.start.point_to_global(center_local)
            sweep = motion.pivot_travel + motion.angle * float(np.linalg.norm(center_local - motion.pivot))
            for other in self._outsiders(key, member, drag):
                if (member, other) in ignored:
                    continue
                other_body = self._bodies[other]
                center = self._poses[other].point_to_global(other_body.center)
                if np.linalg.norm(center - center0) <= body.radius + other_body.radius + sweep:
                    result.append((member, other))
        return result

    def _first_hit(self, key, drag: _Drag, pose: Pose, pairs, fine: bool, containment: bool = False):
        poses = {}
        for member, other in pairs:
            member_pose = poses.get(member)
            if member_pose is None:
                member_pose = poses[member] = pose if member == key else pose.compose(drag.group[member])
            if self._interferes(member, member_pose, other, fine, containment):
                return other
        return None

    def _last_clear_pose(self, key, drag: _Drag, segments, pairs):
        """경로를 끝에서 거꾸로 부분 스텝으로 훑어 정밀 메시가 간섭(표면·포함)하지 않는 가장 늦은 자세.

        반환: (자세 또는 None, 질의 수). 잡은 자세는 보지 않는다(간섭한다고 이미 판정된 뒤에 부른다).
        """
        points = self._group_points(key, drag, True)
        queries = 0
        for segment in reversed(segments):
            back = Motion(segment.end, segment.start, segment.pivot)
            n = substep_count(back.displacement_bound(points), self.step)
            for i in range(n):
                pose = back.pose_at(i / n)
                queries += 1
                if self._first_hit(key, drag, pose, pairs, True, containment=True) is None:
                    return pose, queries
        return None, queries

    def _sweep(self, key, drag: _Drag, motion: Motion, ignored: set, fine: bool, deadline):
        """motion을 부분 스텝으로 따라가며 첫 간섭 직전에서 멈춘다 (무리 전체가 같은 일정으로).

        반환: (자세, 도달한 보간 비율 s, 부딪친 상대 또는 None, 질의 수, 예산 초과 여부).
        """
        points = self._group_points(key, drag, fine)
        n = substep_count(motion.displacement_bound(points), self.step)
        candidates = self._candidates(key, drag, motion, ignored)
        if not candidates:
            return motion.end, 1.0, None, 0, False

        reserve = self.n_bisect if self.refine else 0
        queries = 0
        s_clear = 0.0
        pose_clear = motion.start
        for i in range(1, n + 1):
            if deadline is not None and queries > 0:
                now = self.clock()
                if now + self._query_estimate * (1 + reserve) > deadline:
                    return pose_clear, s_clear, None, queries, True
            s = i / n
            pose = motion.pose_at(s)
            q0 = self.clock()
            hit = self._first_hit(key, drag, pose, candidates, fine)
            self._note_query(self.clock() - q0)
            queries += 1
            if hit is None:
                s_clear, pose_clear = s, pose
                continue
            if self.refine:
                s_hit = s
                for _ in range(self.n_bisect):
                    mid = 0.5 * (s_clear + s_hit)
                    mid_pose = motion.pose_at(mid)
                    queries += 1
                    if self._first_hit(key, drag, mid_pose, candidates, fine) is None:
                        s_clear, pose_clear = mid, mid_pose
                    else:
                        s_hit = mid
            return pose_clear, s_clear, hit, queries, False
        return motion.end, 1.0, None, queries, False

    def _note_query(self, seconds: float) -> None:
        # 최근 질의 시간의 지수 평균과 이번 값 중 큰 쪽 — 예산 판단은 보수적으로
        self._query_estimate = max(seconds, 0.8 * self._query_estimate + 0.2 * seconds)
