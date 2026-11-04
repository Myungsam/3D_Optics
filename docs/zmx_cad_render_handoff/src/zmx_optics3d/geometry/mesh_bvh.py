"""삼각형 메시 BVH — 빌더와 스택 없는 광선 질의 (L0, 플랜 §3.2).

노드는 **깊이 우선(전위) 순서**로 놓인다. 그래서 내부 노드 i의 왼쪽 자식은 i + 1이고,
`escape[i]`는 i의 부분 트리 바로 다음 노드 번호다(잎이면 i + 1). 오른쪽 자식은 escape[i + 1]이다.
순회는 스택·할당 없이

    i = 0
    while i < n_nodes:
        박스 적중이면 (잎: 삼각형 검사) i += 1, 아니면 i = escape[i]

로 끝난다 — Numba 커널과 CUDA 장치 함수에서 그대로 쓸 수 있다.

배열(길이 mm, 메시 로컬 좌표):
- `tri` (T, 9) float64 — 잎 순서로 재배열한 삼각형 정점 (x0, y0, z0, x1, …, z2)
- `tri_index` (T,) int64 — 재배열된 삼각형의 원래 번호
- `node_bounds` (N, 6) float64 — [xmin, xmax, ymin, ymax, zmin, zmax] (face `aabb_local`과 같은 배치)
- `node_meta` (N, 3) int32 — [escape, first_tri, tri_count]. tri_count > 0이면 잎, 0이면 내부 노드.
  escape·first_tri는 **이 BVH 안의 번호**다. 여러 메시를 한 배열로 이을 때는 질의 쪽에서
  node0·tri0을 더한다(`intersect_mesh`의 인자).

분할은 중심점 경계 상자의 가장 긴 축에서 중앙값(개수 절반)이다. 개수만으로 나누므로 깊이는
⌈log2(T / leaf_size)⌉ + 1을 넘지 않는다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from zmx_optics3d.geometry.solids import TriangleMesh
from zmx_optics3d.jitconfig import kernel

LEAF_SIZE = 4
# 빌더 작업 스택 크기. 중앙값 분할이라 깊이는 log2(T)를 넘지 않는다(T < 2^60).
_BUILD_STACK = 64
# 박스 검사의 여유(mm) — 경계 위 교점을 반올림으로 놓치지 않게 한다 (trace ray_hits_box와 같은 값).
BOX_PAD = 1e-9


@dataclass(frozen=True, eq=False)
class MeshBVH:
    tri: np.ndarray
    tri_index: np.ndarray
    node_bounds: np.ndarray
    node_meta: np.ndarray

    @property
    def n_nodes(self) -> int:
        return int(self.node_meta.shape[0])

    @property
    def n_triangles(self) -> int:
        return int(self.tri.shape[0])

    def depth(self) -> int:
        """뿌리에서 가장 깊은 잎까지의 노드 수 (빈 BVH는 0)."""
        if self.n_nodes == 0:
            return 0
        depth = np.zeros(self.n_nodes, dtype=np.int64)
        depth[0] = 1
        for i in range(self.n_nodes):
            if self.node_meta[i, 2] == 0:
                left = i + 1
                right = self.node_meta[left, 0]
                depth[left] = depth[right] = depth[i] + 1
        return int(depth.max())


@kernel
def _build_nodes(tri, leaf_size):
    n_tri = tri.shape[0]
    lo = np.empty((n_tri, 3))
    hi = np.empty((n_tri, 3))
    centroid = np.empty((n_tri, 3))
    for k in range(n_tri):
        for axis in range(3):
            a = tri[k, axis]
            b = tri[k, 3 + axis]
            c = tri[k, 6 + axis]
            lo[k, axis] = min(a, b, c)
            hi[k, axis] = max(a, b, c)
            centroid[k, axis] = (a + b + c) / 3.0

    max_nodes = max(1, 2 * n_tri - 1)
    bounds = np.empty((max_nodes, 6))
    meta = np.zeros((max_nodes, 3), dtype=np.int32)
    order = np.arange(n_tri)
    stack = np.empty((_BUILD_STACK, 2), dtype=np.int64)
    stack[0, 0] = 0
    stack[0, 1] = n_tri
    sp = 1
    n_nodes = 0
    while sp > 0:
        sp -= 1
        start = stack[sp, 0]
        end = stack[sp, 1]
        node = n_nodes
        n_nodes += 1

        for axis in range(3):
            bounds[node, 2 * axis] = np.inf
            bounds[node, 2 * axis + 1] = -np.inf
        for j in range(start, end):
            k = order[j]
            for axis in range(3):
                bounds[node, 2 * axis] = min(bounds[node, 2 * axis], lo[k, axis])
                bounds[node, 2 * axis + 1] = max(bounds[node, 2 * axis + 1], hi[k, axis])

        meta[node, 1] = start
        if end - start <= leaf_size:
            meta[node, 2] = end - start
            continue

        # 중심점 경계 상자의 가장 긴 축에서 개수 절반으로 나눈다 (안정 정렬 → 결정적)
        best_axis = 0
        best_extent = -1.0
        for axis in range(3):
            c_lo = np.inf
            c_hi = -np.inf
            for j in range(start, end):
                c = centroid[order[j], axis]
                c_lo = min(c_lo, c)
                c_hi = max(c_hi, c)
            if c_hi - c_lo > best_extent:
                best_extent = c_hi - c_lo
                best_axis = axis
        segment = order[start:end].copy()
        keys = np.empty(end - start)
        for j in range(end - start):
            keys[j] = centroid[segment[j], best_axis]
        sorted_idx = np.argsort(keys, kind="mergesort")
        for j in range(end - start):
            order[start + j] = segment[sorted_idx[j]]

        mid = start + (end - start) // 2
        # 오른쪽을 먼저 쌓아 왼쪽이 먼저 꺼내지게 한다 → 전위 순서, 왼쪽 자식 = node + 1
        stack[sp, 0] = mid
        stack[sp, 1] = end
        stack[sp + 1, 0] = start
        stack[sp + 1, 1] = mid
        sp += 2

    # 역순으로 부분 트리 크기를 모아 escape = i + 크기
    size = np.empty(n_nodes, dtype=np.int64)
    for i in range(n_nodes - 1, -1, -1):
        if meta[i, 2] > 0:
            size[i] = 1
        else:
            left = i + 1
            size[i] = 1 + size[left] + size[left + size[left]]
        meta[i, 0] = i + size[i]
    return order, bounds[:n_nodes].copy(), meta[:n_nodes].copy()


def build_bvh(vertices, triangles, leaf_size: int = LEAF_SIZE) -> MeshBVH:
    """정점 (V, 3)·삼각형 (T, 3) → MeshBVH. 삼각형이 없으면 노드 0개."""
    vertices = np.ascontiguousarray(vertices, dtype=np.float64).reshape(-1, 3)
    triangles = np.ascontiguousarray(triangles, dtype=np.int64).reshape(-1, 3)
    if leaf_size < 1:
        raise ValueError("leaf_size는 1 이상")
    tri = np.ascontiguousarray(vertices[triangles].reshape(-1, 9))
    if tri.shape[0] == 0:
        return MeshBVH(
            np.empty((0, 9)), np.empty(0, dtype=np.int64), np.empty((0, 6)), np.empty((0, 3), dtype=np.int32)
        )
    order, bounds, meta = _build_nodes(tri, leaf_size)
    return MeshBVH(np.ascontiguousarray(tri[order]), order.astype(np.int64), bounds, meta)


def build_mesh_bvh(mesh: TriangleMesh, leaf_size: int = LEAF_SIZE) -> MeshBVH:
    return build_bvh(mesh.vertices, mesh.triangles, leaf_size)


@dataclass(frozen=True, eq=False)
class MeshFace:
    """기구물 흡수 메시 face (`FACE_MESH`, 플랜 §3.2). 좌표는 face 로컬 = 부품 로컬(mm)이다.

    `chord_tolerance`는 삼각화 선형 편차 δ_lin(실제로 쓴 값)이다. 현(chord)은 참 곡면보다 최대
    δ_lin 안쪽(법선 방향)으로 들어오므로, 광학면과 메시가 거의 같은 자리에서 맞으면 메시가 광학면보다
    **법선 거리 ε = δ_lin 넘게 앞일** 때만 이긴다(`trace.kernels.intersect.nearest_face`의 동점 규칙). BVH는 생성 시 한 번
    만든다 — 같은 MeshFace를 여러 항목이 공유하면 컴파일도 BVH 한 벌을 공유한다.
    """

    mesh: TriangleMesh
    chord_tolerance: float

    def __post_init__(self):
        if not (math.isfinite(self.chord_tolerance) and self.chord_tolerance >= 0.0):
            raise ValueError(f"chord_tolerance는 유한한 0 이상 값: {self.chord_tolerance!r}")
        bvh = build_mesh_bvh(self.mesh)
        if bvh.n_triangles == 0:
            raise ValueError("삼각형이 없는 메시는 흡수 face가 될 수 없음")
        object.__setattr__(self, "_bvh", bvh)

    @property
    def bvh(self) -> MeshBVH:
        return self._bvh

    def bounds(self) -> np.ndarray:
        """face 로컬 AABB [xmin, xmax, ymin, ymax, zmin, zmax] (BVH 뿌리 노드)."""
        return self._bvh.node_bounds[0].copy()


@kernel
def ray_hits_node(ox, oy, oz, dx, dy, dz, bounds, node, t_min, t_max):
    """광선 구간 [t_min, t_max]가 노드 박스(여유 BOX_PAD)와 겹치는지 (slab 검사)."""
    lo = t_min
    hi = t_max
    for axis in range(3):
        bmin = bounds[node, 2 * axis] - BOX_PAD
        bmax = bounds[node, 2 * axis + 1] + BOX_PAD
        if axis == 0:
            o, d = ox, dx
        elif axis == 1:
            o, d = oy, dy
        else:
            o, d = oz, dz
        if abs(d) < 1e-300:
            if o < bmin or o > bmax:
                return False
        else:
            t0 = (bmin - o) / d
            t1 = (bmax - o) / d
            if t0 > t1:
                t0, t1 = t1, t0
            lo = max(lo, t0)
            hi = min(hi, t1)
            if lo > hi:
                return False
    return True


@kernel
def ray_triangle(ox, oy, oz, dx, dy, dz, tri, k):
    """Möller–Trumbore: 광선과 삼각형 tri[k]의 교점 t (양면, 경계 포함). 없으면 inf."""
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
    if det == 0.0:
        return math.inf
    inv = 1.0 / det
    sx = ox - tri[k, 0]
    sy = oy - tri[k, 1]
    sz = oz - tri[k, 2]
    u = (sx * px + sy * py + sz * pz) * inv
    if u < 0.0 or u > 1.0:
        return math.inf
    qx = sy * e1z - sz * e1y
    qy = sz * e1x - sx * e1z
    qz = sx * e1y - sy * e1x
    v = (dx * qx + dy * qy + dz * qz) * inv
    if v < 0.0 or u + v > 1.0:
        return math.inf
    return (e2x * qx + e2y * qy + e2z * qz) * inv


@kernel
def triangle_normal(tri, k):
    """삼각형 tri[k]의 단위 법선 (e1 × e2 방향 — 바깥으로 감긴 메시면 바깥쪽).

    Möller–Trumbore가 적중으로 낸 삼각형은 det ≠ 0이라 e1 × e2 ≠ 0이다.
    """
    e1x = tri[k, 3] - tri[k, 0]
    e1y = tri[k, 4] - tri[k, 1]
    e1z = tri[k, 5] - tri[k, 2]
    e2x = tri[k, 6] - tri[k, 0]
    e2y = tri[k, 7] - tri[k, 1]
    e2z = tri[k, 8] - tri[k, 2]
    nx = e1y * e2z - e1z * e2y
    ny = e1z * e2x - e1x * e2z
    nz = e1x * e2y - e1y * e2x
    inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
    return nx * inv, ny * inv, nz * inv


@kernel
def intersect_mesh(ox, oy, oz, dx, dy, dz, tri, node_bounds, node_meta, tri0, node0, n_nodes, t_min, t_max):
    """메시 로컬 광선의 최근접 교점 (t, 삼각형 번호). t_min < t < t_max만 받고, 없으면 (inf, -1).

    tri0·node0은 여러 메시를 이어 붙인 배열에서 이 메시의 시작 칸이다. 돌려주는 삼각형 번호는
    tri0 기준 상대 번호(재배열 순서)다. 스택·할당이 없다.
    """
    best_t = t_max
    best = -1
    i = 0
    while i < n_nodes:
        node = node0 + i
        if ray_hits_node(ox, oy, oz, dx, dy, dz, node_bounds, node, t_min, best_t):
            count = node_meta[node, 2]
            if count > 0:
                first = tri0 + node_meta[node, 1]
                for k in range(first, first + count):
                    t = ray_triangle(ox, oy, oz, dx, dy, dz, tri, k)
                    if t_min < t < best_t:
                        best_t = t
                        best = k - tri0
            i += 1
        else:
            i = node_meta[node, 0]
    if best < 0:
        return math.inf, -1
    return best_t, best
