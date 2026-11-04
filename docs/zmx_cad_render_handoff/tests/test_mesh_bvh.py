"""geometry/mesh_bvh: 빌더 구조, escape 링크 순회, BVH 광선 질의 = 무차별 (플랜 §3.2, §5 M1)."""

import math

import numpy as np
import pytest

from zmx_optics3d.geometry.mesh_bvh import LEAF_SIZE, build_bvh, build_mesh_bvh, intersect_mesh
from zmx_optics3d.geometry.solids import revolve_profile

pytestmark = pytest.mark.analytic


def _stepped_cylinder():
    # 오목한 계단 원통 (턱이 있는 튜브 모양)
    return revolve_profile(np.array([[0, 0], [6, 0], [6, 3], [3, 3], [3, 8], [0, 8]], dtype=float), 48)


def _soup(rng, count=600):
    centers = rng.uniform(-10.0, 10.0, (count, 1, 3))
    vertices = (centers + rng.normal(scale=1.5, size=(count, 3, 3))).reshape(-1, 3)
    return vertices, np.arange(3 * count).reshape(-1, 3)


def _leaves(bvh):
    return [i for i in range(bvh.n_nodes) if bvh.node_meta[i, 2] > 0]


def _brute_force(origins, directions, tri, t_min, t_max):
    """Möller–Trumbore를 광선×삼각형 전부에 numpy로 (커널과 같은 식·순서)."""
    v0, v1, v2 = tri[:, 0:3], tri[:, 3:6], tri[:, 6:9]
    e1, e2 = v1 - v0, v2 - v0
    best = np.full(len(origins), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for r, (o, d) in enumerate(zip(origins, directions)):
            px = d[1] * e2[:, 2] - d[2] * e2[:, 1]
            py = d[2] * e2[:, 0] - d[0] * e2[:, 2]
            pz = d[0] * e2[:, 1] - d[1] * e2[:, 0]
            det = e1[:, 0] * px + e1[:, 1] * py + e1[:, 2] * pz
            inv = 1.0 / det
            s = o - v0
            u = (s[:, 0] * px + s[:, 1] * py + s[:, 2] * pz) * inv
            qx = s[:, 1] * e1[:, 2] - s[:, 2] * e1[:, 1]
            qy = s[:, 2] * e1[:, 0] - s[:, 0] * e1[:, 2]
            qz = s[:, 0] * e1[:, 1] - s[:, 1] * e1[:, 0]
            v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv
            t = (e2[:, 0] * qx + e2[:, 1] * qy + e2[:, 2] * qz) * inv
            ok = (det != 0.0) & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (u + v <= 1.0) & (t > t_min) & (t < t_max)
            if ok.any():
                best[r] = t[ok].min()
    return best


def _random_rays(rng, count, radius=15.0):
    origins = rng.uniform(-radius, radius, (count, 3))
    targets = rng.uniform(-radius / 2, radius / 2, (count, 3))
    directions = targets - origins
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    # 축에 평행한 광선도 섞는다 (slab 검사의 d = 0 분기)
    directions[: count // 20] = np.eye(3)[rng.integers(0, 3, count // 20)]
    return origins, directions


def test_every_triangle_lands_in_exactly_one_leaf():
    mesh = _stepped_cylinder()
    bvh = build_mesh_bvh(mesh)
    covered = np.zeros(bvh.n_triangles, dtype=int)
    for i in _leaves(bvh):
        first, count = bvh.node_meta[i, 1], bvh.node_meta[i, 2]
        assert 1 <= count <= LEAF_SIZE
        covered[first : first + count] += 1
    assert np.all(covered == 1)
    assert sorted(bvh.tri_index) == list(range(len(mesh.triangles)))
    np.testing.assert_array_equal(bvh.tri, mesh.vertices[mesh.triangles[bvh.tri_index]].reshape(-1, 9))
    assert bvh.n_nodes == 2 * len(_leaves(bvh)) - 1
    assert bvh.depth() <= math.ceil(math.log2(bvh.n_triangles / LEAF_SIZE)) + 2


def test_node_bounds_contain_their_subtree():
    vertices, triangles = _soup(np.random.default_rng(3))
    bvh = build_bvh(vertices, triangles)
    for i in range(bvh.n_nodes):
        escape, first, count = bvh.node_meta[i]
        box = bvh.node_bounds[i]
        if count > 0:
            points = bvh.tri[first : first + count].reshape(-1, 3)
            assert np.all(points >= box[0::2]) and np.all(points <= box[1::2])
        else:
            for child in (i + 1, bvh.node_meta[i + 1, 0]):
                assert child < escape
                assert np.all(bvh.node_bounds[child, 0::2] >= box[0::2])
                assert np.all(bvh.node_bounds[child, 1::2] <= box[1::2])


def test_escape_traversal_visits_each_leaf_once():
    vertices, triangles = _soup(np.random.default_rng(4))
    bvh = build_bvh(vertices, triangles)
    meta = bvh.node_meta

    # 모든 박스가 적중이면 모든 노드를 번호 순서대로 한 번씩 지난다
    visited, i = [], 0
    while i < bvh.n_nodes:
        visited.append(i)
        i += 1
    assert visited == list(range(bvh.n_nodes))

    # 무작위 적중 판정: 각 잎은 최대 한 번, 조상이 모두 적중한 잎만 방문
    rng = np.random.default_rng(5)
    for _ in range(50):
        hit = rng.random(bvh.n_nodes) < 0.7
        visits = np.zeros(bvh.n_nodes, dtype=int)
        i = 0
        while i < bvh.n_nodes:
            if hit[i]:
                if meta[i, 2] > 0:
                    visits[i] += 1
                i += 1
            else:
                i = meta[i, 0]
        expected = np.zeros(bvh.n_nodes, dtype=bool)
        reachable = np.zeros(bvh.n_nodes, dtype=bool)
        reachable[0] = True
        for n in range(bvh.n_nodes):
            if meta[n, 2] == 0 and reachable[n] and hit[n]:
                reachable[n + 1] = reachable[meta[n + 1, 0]] = True
            if meta[n, 2] > 0:
                expected[n] = reachable[n] and hit[n]
        assert visits.max() <= 1
        np.testing.assert_array_equal(visits.astype(bool), expected)


def test_bvh_rays_match_brute_force():
    rng = np.random.default_rng(6)
    vertices, triangles = _soup(rng)
    bvh = build_bvh(vertices, triangles)
    origins, directions = _random_rays(rng, 10_000)
    t_bvh = np.array(
        [
            intersect_mesh(*o, *d, bvh.tri, bvh.node_bounds, bvh.node_meta, 0, 0, bvh.n_nodes, 0.0, np.inf)[0]
            for o, d in zip(origins, directions)
        ]
    )
    t_ref = _brute_force(origins, directions, bvh.tri, 0.0, np.inf)
    hits = np.isfinite(t_ref)
    assert 0.2 < hits.mean() < 0.95
    np.testing.assert_array_equal(np.isfinite(t_bvh), hits)
    assert np.max(np.abs(t_bvh[hits] - t_ref[hits])) <= 1e-12


def test_closed_mesh_hit_index_and_window():
    mesh = _stepped_cylinder()
    bvh = build_mesh_bvh(mesh)
    args = (bvh.tri, bvh.node_bounds, bvh.node_meta, 0, 0, bvh.n_nodes)
    # 축 위 광선: 바닥 z = 0에서 들어가 윗면 z = 8에서 나간다
    t, k = intersect_mesh(0.1, 0.2, -5.0, 0.0, 0.0, 1.0, *args, 0.0, np.inf)
    assert t == pytest.approx(5.0, abs=1e-12)
    assert np.allclose(bvh.tri[k].reshape(3, 3)[:, 2], 0.0)
    t, _ = intersect_mesh(0.1, 0.2, -5.0, 0.0, 0.0, 1.0, *args, 5.0 + 1e-9, np.inf)
    assert t == pytest.approx(13.0, abs=1e-12)
    assert intersect_mesh(0.1, 0.2, -5.0, 0.0, 0.0, 1.0, *args, 0.0, 4.9) == (math.inf, -1)
    assert intersect_mesh(0.1, 0.2, -5.0, 0.0, 0.0, -1.0, *args, 0.0, np.inf) == (math.inf, -1)


def test_concatenated_arrays_with_offsets():
    rng = np.random.default_rng(7)
    a = build_mesh_bvh(_stepped_cylinder())
    b = build_bvh(*_soup(rng, 200))
    tri = np.vstack([a.tri, b.tri])
    bounds = np.vstack([a.node_bounds, b.node_bounds])
    meta = np.vstack([a.node_meta, b.node_meta])
    origins, directions = _random_rays(rng, 500)
    for o, d in zip(origins, directions):
        alone = intersect_mesh(*o, *d, b.tri, b.node_bounds, b.node_meta, 0, 0, b.n_nodes, 0.0, np.inf)
        packed = intersect_mesh(*o, *d, tri, bounds, meta, a.n_triangles, a.n_nodes, b.n_nodes, 0.0, np.inf)
        assert packed == alone


def test_empty_and_deterministic_build():
    empty = build_bvh(np.empty((0, 3)), np.empty((0, 3), dtype=int))
    assert empty.n_nodes == 0 and empty.depth() == 0
    assert intersect_mesh(
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, empty.tri, empty.node_bounds, empty.node_meta, 0, 0, 0, 0.0, np.inf
    ) == (math.inf, -1)

    vertices, triangles = _soup(np.random.default_rng(8))
    first, second = build_bvh(vertices, triangles), build_bvh(vertices, triangles)
    for name in ("tri", "tri_index", "node_bounds", "node_meta"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    assert first.node_meta.dtype == np.int32 and first.tri.shape[1] == 9


def test_single_triangle_is_one_leaf():
    bvh = build_bvh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    assert bvh.n_nodes == 1
    assert tuple(bvh.node_meta[0]) == (1, 0, 1)
    t, k = intersect_mesh(0.2, 0.2, 1.0, 0.0, 0.0, -1.0, bvh.tri, bvh.node_bounds, bvh.node_meta, 0, 0, 1, 0.0, 9.0)
    assert (t, k) == (1.0, 0)
