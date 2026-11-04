"""geometry/collision: 삼각형·BVH 겹침(fcl oracle), 부분 스텝, 접촉 정지, 터널링, 회전, 스냅 예외, 예산 (플랜 §3.6)."""

import math

import numpy as np
import pytest

from zmx_optics3d.geometry.collision import (
    STEP_MM,
    CollisionBody,
    CollisionGuard,
    Motion,
    bodies_interfere,
    bvh_overlap,
    contains,
    point_in_mesh,
    ray_crossings,
    substep_count,
    tri_tri_overlap,
)
from zmx_optics3d.geometry.mesh_bvh import build_mesh_bvh
from zmx_optics3d.geometry.pose import Pose, rotation_z
from zmx_optics3d.geometry.solids import TriangleMesh, revolve_profile

pytestmark = pytest.mark.analytic

BISECT_BOUND = STEP_MM / 2**4


def box_mesh(lo, hi, n=3) -> TriangleMesh:
    """축 정렬 상자 [lo, hi], 각 면을 n×n 격자로 나눈 닫힌 메시."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    grid = np.linspace(0.0, 1.0, n + 1)
    vertices, triangles = [], []
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        for side in (0.0, 1.0):
            base = len(vertices)
            for gi in grid:
                for gj in grid:
                    f = np.zeros(3)
                    f[axis], f[u], f[v] = side, gi, gj
                    vertices.append(lo + f * (hi - lo))
            for i in range(n):
                for j in range(n):
                    a = base + i * (n + 1) + j
                    b, c, d = a + 1, a + n + 1, a + n + 2
                    triangles += [(a, c, d), (a, d, b)]
    return TriangleMesh(np.array(vertices), np.array(triangles, dtype=np.int64))


def stepped_cylinder(n_azimuth=48) -> TriangleMesh:
    return revolve_profile(np.array([[0, 0], [6, 0], [6, 3], [3, 3], [3, 8], [0, 8]], dtype=float), n_azimuth)


def random_rotation(rng) -> np.ndarray:
    w, x, y, z = (q := rng.normal(size=4)) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def at(x=0.0, y=0.0, z=0.0) -> Pose:
    return Pose(np.eye(3), (x, y, z))


def _fcl_model(fcl, mesh):
    model = fcl.BVHModel()
    model.beginModel(len(mesh.vertices), len(mesh.triangles))
    model.addSubModel(mesh.vertices, mesh.triangles.astype(np.int32))
    model.endModel()
    return model


def _fcl_collide(fcl, model_a, pose_a, model_b, pose_b) -> bool:
    obj_a = fcl.CollisionObject(model_a, fcl.Transform(pose_a.rotation, pose_a.translation))
    obj_b = fcl.CollisionObject(model_b, fcl.Transform(pose_b.rotation, pose_b.translation))
    result = fcl.CollisionResult()
    fcl.collide(obj_a, obj_b, fcl.CollisionRequest(), result)
    return bool(result.is_collision)


def _guard(**bodies):
    guard = CollisionGuard(budget_s=None)
    for key, (mesh, pose) in bodies.items():
        guard.add_body(key, CollisionBody.from_meshes(mesh), pose)
    return guard


# --- 삼각형 ---


def test_tri_tri_cases():
    base = np.array([0, 0, 0, 4, 0, 0, 0, 4, 0], dtype=float)
    crossing = np.array([1, 1, -1, 1, 1, 1, 3, -1, 0], dtype=float)
    above = base + np.tile([0.0, 0.0, 0.5], 3)
    coplanar_overlap = np.array([1, 1, 0, 5, 1, 0, 1, 5, 0], dtype=float)
    coplanar_apart = np.array([3, 3, 0, 6, 3, 0, 3, 6, 0], dtype=float)
    touching_vertex = np.array([1, 1, 0, 1, 1, 3, 2, 2, 3], dtype=float)
    edge_through = np.array([-1, 1, -1, -1, 1, 1, 5, 1, 0], dtype=float)
    assert tri_tri_overlap(base, crossing) and tri_tri_overlap(crossing, base)
    assert not tri_tri_overlap(base, above)
    assert tri_tri_overlap(base, coplanar_overlap)
    assert not tri_tri_overlap(base, coplanar_apart)
    assert tri_tri_overlap(base, touching_vertex)
    assert tri_tri_overlap(base, edge_through)


def test_tri_tri_matches_fcl_on_random_pairs(fcl):
    rng = np.random.default_rng(11)
    mismatches, hits = 0, 0
    for _ in range(500):
        p, q = rng.uniform(-1, 1, 9), rng.uniform(-1, 1, 9) + rng.uniform(-0.4, 0.4, 3).repeat(3).reshape(3, 3).T.ravel()
        mp = _fcl_model(fcl, TriangleMesh(p.reshape(3, 3), np.array([[0, 1, 2]])))
        mq = _fcl_model(fcl, TriangleMesh(q.reshape(3, 3), np.array([[0, 1, 2]])))
        expected = _fcl_collide(fcl, mp, Pose.identity(), mq, Pose.identity())
        hits += expected
        mismatches += tri_tri_overlap(p, q) != expected
    assert mismatches == 0
    assert 50 < hits < 450


# --- BVH 겹침: fcl oracle ---


@pytest.mark.parametrize("spread", [8.0, 4.0])
def test_bvh_overlap_matches_fcl_on_500_random_pose_pairs(fcl, spread):
    """무작위 자세 쌍 500개(넓게·접촉 근처) — 겹침 판정 불일치 0."""
    rng = np.random.default_rng(12 if spread > 5 else 13)
    mesh_a, mesh_b = box_mesh([-5, -3, -2], [5, 3, 2]), stepped_cylinder()
    bvh_a, bvh_b = build_mesh_bvh(mesh_a), build_mesh_bvh(mesh_b)
    model_a, model_b = _fcl_model(fcl, mesh_a), _fcl_model(fcl, mesh_b)
    mismatches, hits = 0, 0
    for _ in range(500):
        pose_a = Pose(random_rotation(rng), rng.uniform(-spread, spread, 3))
        pose_b = Pose(random_rotation(rng), rng.uniform(-spread, spread, 3))
        expected = _fcl_collide(fcl, model_a, pose_a, model_b, pose_b)
        hits += expected
        mismatches += bvh_overlap(bvh_a, pose_a, bvh_b, pose_b) != expected
    assert mismatches == 0
    assert 50 < hits < 480


def test_bvh_overlap_is_symmetric_and_surface_only():
    rng = np.random.default_rng(14)
    a, b = build_mesh_bvh(box_mesh([-5, -3, -2], [5, 3, 2])), build_mesh_bvh(stepped_cylinder())
    for _ in range(200):
        pose_a = Pose(random_rotation(rng), rng.uniform(-8, 8, 3))
        pose_b = Pose(random_rotation(rng), rng.uniform(-8, 8, 3))
        assert bvh_overlap(a, pose_a, b, pose_b) == bvh_overlap(b, pose_b, a, pose_a)
    # 작은 상자가 큰 상자 안에 통째로 있으면 표면이 만나지 않는다
    small = build_mesh_bvh(box_mesh([-1, -1, -1], [1, 1, 1]))
    assert not bvh_overlap(a, Pose.identity(), small, Pose.identity())
    assert bvh_overlap(a, Pose.identity(), small, at(x=4.5))


# --- 부분 스텝 ---


def test_substeps_bound_point_displacement():
    rng = np.random.default_rng(15)
    points = rng.uniform(-20, 20, (400, 3))
    axis = np.array([1.0, 2.0, 2.0]) / 3.0
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    angle = math.radians(30.0)
    rot = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k
    start = Pose(random_rotation(rng), (1.0, -2.0, 3.0))
    end = Pose(rot @ start.rotation, (6.0, 2.0, 0.0))
    motion = Motion(start, end, pivot=(1.0, 2.0, 3.0))
    assert motion.angle == pytest.approx(angle, abs=1e-12)

    bound = motion.displacement_bound(points)
    n = substep_count(bound)
    assert n == math.ceil(bound / STEP_MM)
    poses = [motion.pose_at(i / n) for i in range(n + 1)]
    assert poses[0] is start and poses[-1] is end
    world = [p.rotation @ points.T + p.translation[:, None] for p in poses]
    steps = [np.linalg.norm(b - a, axis=0).max() for a, b in zip(world[:-1], world[1:])]
    assert max(steps) <= STEP_MM
    assert sum(steps) <= bound + 1e-9
    # 피벗은 직선으로 움직인다
    mid = motion.pose_at(0.5).point_to_global(motion.pivot)
    np.testing.assert_allclose(mid, 0.5 * (start.point_to_global(motion.pivot) + end.point_to_global(motion.pivot)))


# --- 접촉 정지 ---


@pytest.mark.parametrize("refine, bound", [(False, STEP_MM), (True, BISECT_BOUND)])
def test_box_stops_at_plate_contact(refine, bound):
    guard = _guard(box=(box_mesh([-2, -2, -2], [2, 2, 2]), at()), plate=(box_mesh([10, -8, -8], [12, 8, 8]), at()))
    guard.refine = refine
    result = guard.propose("box", at(x=5.3, y=0.4))
    assert result.reached and result.blocked_by is None
    result = guard.propose("box", at(x=9.0, y=1.0))
    assert not result.reached and result.blocked_by == "plate"
    gap = 10.0 - (result.pose.translation[0] + 2.0)
    assert 0.0 <= gap <= bound
    assert not guard.overlapping("box")


def test_cylinder_stops_at_analytic_contact():
    """반경 5 원통(φ = 0에 정점)이 x = 20 판으로 가면 중심 x = 15 직전에서 멈춘다."""
    tube = revolve_profile(np.array([[0, 0], [5, 0], [5, 10], [0, 10]], dtype=float), 64)
    guard = _guard(tube=(tube, at()), plate=(box_mesh([20, -10, -5], [21, 10, 15]), at()))
    result = guard.propose("tube", at(x=30.0))
    assert result.blocked_by == "plate"
    x = result.pose.translation[0]
    assert 15.0 - BISECT_BOUND <= x <= 15.0


def test_fast_frame_move_does_not_tunnel_through_thin_plate():
    """0.5 mm 판을 한 프레임 20 mm 이동으로 가로질러도 판 앞에서 멈춘다."""
    plate = box_mesh([10.0, -10, -10], [10.5, 10, 10])
    guard = _guard(box=(box_mesh([-2, -2, -2], [2, 2, 2]), at()), plate=(plate, at()))
    target = at(x=20.0)
    # 끝 자세만 보면 판을 이미 지나 겹치지 않는다 — 부분 스텝이 없으면 통과했을 이동
    assert not bvh_overlap(guard._bodies["box"].coarse, target, build_mesh_bvh(plate), at())
    result = guard.propose("box", target)
    assert result.blocked_by == "plate"
    assert 10.0 - STEP_MM <= result.pose.translation[0] + 2.0 <= 10.0

    # 실제 프레임 예산(20 ms)으로 여러 프레임에 나눠도 판을 넘지 않는다
    budgeted = CollisionGuard()
    budgeted.add_body("box", CollisionBody.from_meshes(box_mesh([-2, -2, -2], [2, 2, 2])), at())
    budgeted.add_body("plate", CollisionBody.from_meshes(plate), at())
    result = budgeted.propose("box", target)
    for _ in range(200):
        if not result.carried:
            break
        result = budgeted.propose("box")
    assert result.pose.translation[0] + 2.0 <= 10.0


def test_rotation_contact_stops_at_angle():
    """피벗에서 50 mm 떨어진 팔 끝이 회전으로 벽(y = 20)에 닿으면 그 각도 직전에서 멈춘다."""
    arm = box_mesh([0, -2, -2], [50, 2, 2], n=6)
    wall = box_mesh([30, 20, -10], [60, 25, 10])
    guard = _guard(arm=(arm, Pose.identity()), wall=(wall, Pose.identity()))
    result = guard.propose("arm", Pose(rotation_z(math.radians(40.0)), (0, 0, 0)), pivot=(0.0, 0.0, 0.0))
    assert result.blocked_by == "wall"
    np.testing.assert_allclose(result.pose.translation, 0.0, atol=1e-12)
    theta = math.atan2(result.pose.rotation[1, 0], result.pose.rotation[0, 0])
    contact = 2 * math.atan((50 - math.sqrt(50**2 + 2**2 - 20**2)) / (20 + 2))  # 50 sinθ + 2 cosθ = 20
    assert 0.0 < theta < contact
    tip_y = 50 * math.sin(theta) + 2 * math.cos(theta)
    assert 20.0 - BISECT_BOUND <= tip_y <= 20.0


# --- 예외·규약 ---


def test_snapped_pair_exemption():
    lens = box_mesh([-2, -2, -2], [2, 2, 2])
    mount = box_mesh([5, -6, -6], [7, 6, 6])
    guard = _guard(lens=(lens, at()), mount=(mount, at()))
    guard.exempt("lens", "mount")
    assert guard.is_exempt("mount", "lens")
    result = guard.propose("lens", at(x=6.0))
    assert result.reached and guard.pose("lens").translation[0] == 6.0
    guard.release("lens")

    guard.set_pose("lens", at())
    guard.unexempt("lens", "mount")
    assert guard.propose("lens", at(x=6.0)).blocked_by == "mount"


@pytest.mark.parametrize("kind", ["set", "callable"])
def test_exempt_pairs_parameter(kind):
    """조립체 스냅 쌍은 생성자 인자(쌍 집합 또는 (a, b) -> bool)로 들어온다."""
    pairs = {frozenset(("lens", "mount"))}
    source = pairs if kind == "set" else (lambda a, b: frozenset((a, b)) in pairs)
    guard = CollisionGuard(budget_s=None, exempt_pairs=source)
    guard.add_body("lens", CollisionBody.from_meshes(box_mesh([-2, -2, -2], [2, 2, 2])), at())
    guard.add_body("mount", CollisionBody.from_meshes(box_mesh([5, -6, -6], [7, 6, 6])), at())
    guard.add_body("post", CollisionBody.from_meshes(box_mesh([12, -6, -6], [14, 6, 6])), at())
    assert guard.is_exempt("mount", "lens") and not guard.is_exempt("lens", "post")
    result = guard.propose("lens", at(x=20.0))
    assert result.blocked_by == "post"  # mount는 통과, post에서 멈춘다
    assert 10.0 - BISECT_BOUND <= result.pose.translation[0] <= 10.0
    if kind == "callable":
        pairs.clear()  # 호출 가능 객체는 매번 물어보므로 조립체 변경이 바로 반영된다
        assert not guard.is_exempt("lens", "mount")


def test_pair_overlapping_at_grab_is_ignored_but_others_block():
    guard = _guard(
        a=(box_mesh([-2, -2, -2], [2, 2, 2]), at()),
        stuck=(box_mesh([1, -1, -1], [3, 1, 1]), at()),
        wall=(box_mesh([-12, -8, -8], [-10, 8, 8]), at()),
    )
    assert guard.overlapping("a") == ["stuck"]
    result = guard.propose("a", at(x=-20.0))
    assert result.blocked_by == "wall"
    assert -8.0 <= result.pose.translation[0] <= -8.0 + BISECT_BOUND


def test_release_rechecks_path_with_fine_mesh():
    """거친 메시(반폭 2)로 판 앞에 멈춘 뒤 놓으면 정밀 메시(반폭 2.15)가 판에 박히지 않게 되돌린다."""
    coarse, fine = box_mesh([-2, -2, -2], [2, 2, 2]), box_mesh([-2.15, -2.15, -2.15], [2.15, 2.15, 2.15], n=5)
    guard = CollisionGuard(budget_s=None)
    guard.add_body("part", CollisionBody.from_meshes(coarse, fine), at())
    guard.add_body("plate", CollisionBody.from_meshes(box_mesh([10, -8, -8], [11, 8, 8])), at())
    for x in (3.0, 6.0, 9.0, 12.0, 15.0):
        result = guard.propose("part", at(x=x))
    assert result.blocked_by == "plate"
    assert guard.overlapping("part", fine=True) == ["plate"]  # 거친 메시만으로는 0.15 mm 박힌다

    released = guard.release("part")
    assert released.blocked_by == "plate"
    x = released.pose.translation[0]
    assert 0.0 <= 10.0 - (x + 2.15) <= BISECT_BOUND
    assert guard.overlapping("part", fine=True) == []
    # 정밀 메시가 없는 몸체는 놓아도 자세가 그대로다
    guard.add_body("coarse_only", CollisionBody.from_meshes(coarse), at(y=-30.0))
    moved = guard.propose("coarse_only", at(x=9.5, y=-30.0)).pose
    assert guard.release("coarse_only").pose is moved


class _FakeClock:
    def __init__(self, tick):
        self.now, self.tick = 0.0, tick

    def __call__(self):
        self.now += self.tick
        return self.now


def test_frame_budget_carries_over_and_caps_catch_up():
    clock = _FakeClock(0.001)
    guard = CollisionGuard(clock=clock)
    guard.add_body("box", CollisionBody.from_meshes(box_mesh([-2, -2, -2], [2, 2, 2])), at())
    guard.add_body("far", CollisionBody.from_meshes(box_mesh([60, -8, -8], [62, 8, 8])), at())

    first = guard.propose("box", at(x=50.0))
    assert first.carried and not first.reached and first.blocked_by is None
    assert 0.0 < first.pose.translation[0] < 50.0
    assert first.elapsed_s <= guard.budget_s + 0.005

    frames = [first]
    while frames[-1].carried:
        frames.append(guard.propose("box"))
        assert frames[-1].elapsed_s <= guard.budget_s + 0.005
    last = frames[-1]
    assert last.speed_limited and not last.reached
    xs = [f.pose.translation[0] for f in frames]
    assert all(b > a for a, b in zip(xs[:-1], xs[1:]))
    assert xs[-1] < 50.0
    # 이월 시작부터 버릴 때까지 시계 시간 ≈ catch_up_s (프레임 하나 오차)
    assert len(frames) * guard.budget_s >= guard.catch_up_s - guard.budget_s
    # 버린 뒤에는 쫓을 목표가 없다
    assert guard.propose("box").reached and guard.pose("box") is last.pose


# --- 포함 (닫힌 메시 안) ---


def shell_mesh(outer, inner) -> TriangleMesh:
    """속이 빈 상자: 바깥 [-outer, outer]³ + 안쪽 벽 [-inner, inner]³ (닫힌 두 껍질)."""
    a, b = box_mesh([-outer] * 3, [outer] * 3), box_mesh([-inner] * 3, [inner] * 3)
    return TriangleMesh(np.vstack([a.vertices, b.vertices]), np.vstack([a.triangles, b.triangles + len(a.vertices)]))


def test_ray_crossings_flags_edge_hits_and_point_in_mesh_retries():
    bvh = build_mesh_bvh(box_mesh([-1, -1, -1], [1, 1, 1]))
    args = (bvh.tri, bvh.node_bounds, bvh.node_meta)
    diagonal = np.ones(3) / math.sqrt(3.0)
    assert ray_crossings(0.0, 0.0, 0.0, *diagonal, *args) == -1  # 꼭짓점으로
    assert ray_crossings(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, *args) == -1  # 격자 모서리로
    assert ray_crossings(0.0, 0.1, 0.2, 1.0, 0.0, 0.0, *args) == 1
    assert ray_crossings(-3.0, 0.1, 0.2, 1.0, 0.0, 0.0, *args) == 2
    # 모서리 방향으로 쏘면 모호하지만 흔든 방향으로 다시 쏴서 답한다
    assert point_in_mesh(bvh, (0.0, 0.0, 0.0)) and point_in_mesh(bvh, (0.99, 0.99, 0.99))
    assert not point_in_mesh(bvh, (1.01, 0.0, 0.0)) and not point_in_mesh(bvh, (0.0, 0.0, -5.0))
    shell = build_mesh_bvh(shell_mesh(5.0, 3.0))  # 빈 속은 몸체 밖이다
    assert not point_in_mesh(shell, (0.0, 0.0, 0.0)) and point_in_mesh(shell, (4.0, 0.2, -0.3))


def test_small_cube_inside_closed_box_is_detected_but_touching_and_outside_are_unchanged():
    big, small = box_mesh([-10, -10, -10], [10, 10, 10]), box_mesh([-1, -1, -1], [1, 1, 1])
    big_bvh, small_bvh = build_mesh_bvh(big), build_mesh_bvh(small)
    assert not bvh_overlap(big_bvh, at(), small_bvh, at(x=3.0))  # 표면은 만나지 않는다
    assert contains(big_bvh, at(), small.vertices, at(x=3.0))
    assert not contains(small_bvh, at(x=3.0), big.vertices, at())
    assert bodies_interfere(small_bvh, small.vertices, at(x=3.0), big_bvh, big.vertices, at())
    assert bodies_interfere(big_bvh, big.vertices, at(), small_bvh, small.vertices, at(x=3.0))  # 대칭
    assert not bodies_interfere(small_bvh, small.vertices, at(x=12.0), big_bvh, big.vertices, at())  # 밖
    assert bodies_interfere(small_bvh, small.vertices, at(x=11.0), big_bvh, big.vertices, at())  # 닿음(표면)
    # 속이 빈 상자의 빈 속에 든 상자는 간섭이 아니다(구멍 안 = 몸체 밖)
    shell = shell_mesh(5.0, 3.0)
    assert not bodies_interfere(small_bvh, small.vertices, at(), build_mesh_bvh(shell), shell.vertices, at())

    guard = _guard(big=(big, at()), small=(small, at(x=3.0)), far=(small, at(x=30.0)))
    assert guard.overlapping("small") == ["big"] and guard.overlapping("big") == ["small"]
    assert guard.overlapping("small", containment=False) == []  # 표면 교차만 보면 놓친다
    assert guard.overlapping("far") == []
    guard.exempt("big", "small")
    assert guard.overlapping("small") == []  # 스냅 면제는 포함에도 적용된다


# --- 강체 무리 · 잡을 때 겹친 쌍 ---


def test_dragging_a_mount_stops_when_its_snapped_lens_hits_a_post():
    """부모(마운트)를 끌면 스냅된 자식(렌즈)도 같은 부분 스텝으로 검사된다: 렌즈가 포스트에 닿으면 멈춘다."""
    lens = box_mesh([-2, -2, -2], [2, 2, 2])
    mount = box_mesh([-6, -6, -8], [6, 6, -2])  # 렌즈 아래(z < −2)의 판, 렌즈와 면 접촉(스냅 쌍)
    post = box_mesh([-1, -1, -1], [1, 1, 1])  # 렌즈 높이(|z| ≤ 1)에만 있어 마운트(z ≤ −2) 혼자는 지나간다

    def guard():
        g = _guard(mount=(mount, at()), lens=(lens, at()), post=(post, at(y=20.0)))
        g.exempt("mount", "lens")
        return g

    alone = guard()
    assert alone.propose("mount", at(y=20.0)).reached  # 무리 없이: 마운트는 포스트 밑을 지나간다

    g = guard()
    result = g.propose("mount", at(y=20.0), group=["lens"])
    assert result.blocked_by == "post"
    y = result.pose.translation[1]
    assert g.pose("lens").translation[1] == pytest.approx(y)  # 렌즈가 마운트와 함께 움직였다
    # 렌즈(y 반폭 2)의 앞면이 포스트(y 20−1)에 닿기 직전: 틈 0..이분 경계
    assert 0.0 <= (20.0 - 1.0) - (y + 2.0) <= BISECT_BOUND + 1e-9
    assert g.overlapping("lens") == []
    released = g.release("mount")
    assert released.pose.translation[1] == pytest.approx(y) and g.overlapping("lens") == []


def test_pair_overlapping_at_grab_is_rechecked_once_clear():
    """잡을 때 겹친 쌍은 빼낼 수 있지만, 한 번 떨어지면 다시 들어갈 수 없다(더 깊이 넣기 금지)."""
    guard = _guard(a=(box_mesh([-2, -2, -2], [2, 2, 2]), at()), stuck=(box_mesh([1, -1, -1], [3, 1, 1]), at()))
    assert guard.overlapping("a") == ["stuck"]
    out = guard.propose("a", at(x=-5.0))  # 빼낸다: 면제
    assert out.reached and guard.overlapping("a") == []
    back = guard.propose("a", at(x=2.0))  # 도로 넣는다: 이제 막힌다
    assert back.blocked_by == "stuck"
    assert 0.0 <= 1.0 - (back.pose.translation[0] + 2.0) <= BISECT_BOUND
    assert guard.release("a").still_overlapping == ()


def test_overlap_kept_through_the_whole_drag_is_flagged_on_release():
    guard = _guard(a=(box_mesh([-2, -2, -2], [2, 2, 2]), at()), stuck=(box_mesh([1, -1, -1], [3, 1, 1]), at()))
    result = guard.propose("a", at(x=0.5))  # 겹친 채 더 넣는다(면제 중)
    assert result.reached
    assert guard.release("a").still_overlapping == ("stuck",)
    # 포함된 채 잡아도 빼낼 수 있다(포함 쌍도 잡을 때 면제)
    inner = _guard(big=(box_mesh([-10, -10, -10], [10, 10, 10]), at()), small=(box_mesh([-1, -1, -1], [1, 1, 1]), at()))
    assert inner.overlapping("small") == ["big"]
    moved = inner.propose("small", at(x=20.0))
    assert moved.reached and inner.overlapping("small") == []
    assert inner.release("small").still_overlapping == ()


# --- 놓기: 포함에서 빼낸 뒤 (N1) · 열린 메시 · 포함 검사 예산 ---


def _fine_guard(**bodies):
    """정밀 메시까지 있는 가드: 이름=(거친, 정밀, 자세)."""
    guard = CollisionGuard(budget_s=None)
    for key, (coarse, fine, pose) in bodies.items():
        guard.add_body(key, CollisionBody.from_meshes(coarse, fine), pose)
    return guard


def test_part_pulled_out_of_a_container_in_the_last_frame_is_not_released_back_inside():
    """N1: 포함된 채 잡아 마지막 프레임에 벽을 건너 빼낸 뒤 놓아도 도로 안에 놓이지 않는다."""
    big, small = box_mesh([-50] * 3, [50] * 3), box_mesh([-2] * 3, [2] * 3)
    guard = _fine_guard(big=(big, big, at()), small=(small, small, at()))
    assert guard.overlapping("small") == ["big"]
    assert guard.propose("small", at(x=40.0)).reached  # 아직 안
    assert guard.overlapping("small") == ["big"]
    assert guard.propose("small", at(x=80.0)).reached  # 이 프레임에 벽을 건너 밖으로
    released = guard.release("small")
    assert guard.overlapping("small", fine=True) == [] and guard.overlapping("small") == []
    assert released.pose.translation[0] >= 52.0  # 밖(벽 x = 50 너머)
    assert released.still_overlapping == () and not released.restored

    # 빼낸 뒤 한 프레임 더 움직이면 그 경유 자세부터 정밀 재검사한다
    guard = _fine_guard(big=(big, big, at()), small=(small, small, at()))
    for x in (40.0, 80.0, 90.0):
        guard.propose("small", at(x=x))
    released = guard.release("small")
    assert released.reached and released.pose.translation[0] == pytest.approx(90.0)
    assert guard.overlapping("small", fine=True) == []


def test_release_that_finds_no_clear_pose_restores_the_grab_pose_and_warns():
    """N1: 빼낸 끝 자세에서 정밀 메시가 판에 박히고, 경로 어디서도 정밀 메시가 벽·판과 떨어지지 않으면
    (거친 반폭 2, 정밀 반폭 3, 벽 x=50, 판 x=55.5) 잡은 자세로 되돌리고 알린다 — 조용히 두지 않는다."""
    big = box_mesh([-50] * 3, [50] * 3)
    plate = box_mesh([55.5, -20, -20], [60, 20, 20])
    coarse, fine = box_mesh([-2] * 3, [2] * 3), box_mesh([-3] * 3, [3] * 3, n=4)
    guard = _fine_guard(big=(big, big, at()), plate=(plate, plate, at()), small=(coarse, fine, at()))
    moved = guard.propose("small", at(x=70.0))
    assert moved.blocked_by == "plate"
    assert guard.overlapping("small", containment=False) == []  # 거친 메시로는 벽을 빠져나와 판 앞에 섰다
    with pytest.warns(UserWarning, match="잡은 자세"):
        released = guard.release("small")
    assert released.restored and not released.reached
    assert released.pose.translation == pytest.approx((0.0, 0.0, 0.0))
    assert released.still_overlapping == ("big",)
    assert guard.pose("small").translation == pytest.approx((0.0, 0.0, 0.0))

    # 경로 중간에 정밀 메시가 떨어진 자세가 있으면(판이 멀면) 되돌리지 않고 그중 가장 늦은 자세에 놓는다
    far_plate = box_mesh([56.5, -20, -20], [60, 20, 20])
    guard = _fine_guard(big=(big, big, at()), plate=(far_plate, far_plate, at()), small=(coarse, fine, at()))
    guard.propose("small", at(x=70.0))
    released = guard.release("small")
    assert not released.restored and released.still_overlapping == ()
    assert guard.overlapping("small", fine=True) == []
    assert 53.0 < released.pose.translation[0] <= 53.5 + 1e-9


def _open_box(lo, hi) -> TriangleMesh:
    """윗면(+z)이 없는 상자 — 닫히지 않은 메시."""
    mesh = box_mesh(lo, hi, n=1)
    top = mesh.vertices[mesh.triangles].min(axis=1)[:, 2] >= hi[2] - 1e-12
    return TriangleMesh(mesh.vertices, mesh.triangles[~top])


def test_containment_is_only_checked_against_closed_meshes(caplog):
    """N3: 열린 메시는 광선 홀짝이 틀리므로 그 몸체 안의 포함 검사를 건너뛰고 INFO를 한 번 남긴다."""
    import logging

    assert CollisionBody.from_meshes(box_mesh([-1] * 3, [1] * 3)).closed  # 면마다 정점이 따로여도 닫힘
    assert CollisionBody.from_meshes(stepped_cylinder()).closed
    assert not CollisionBody.from_meshes(_open_box([-10] * 3, [10] * 3)).closed
    shell = shell_mesh(5.0, 3.0)
    assert CollisionBody.from_meshes(shell).closed  # 닫힌 껍질 둘

    guard = _guard(cup=(_open_box([-10] * 3, [10] * 3), at()), small=(box_mesh([-1] * 3, [1] * 3), at(x=3.0)))
    with caplog.at_level(logging.INFO, logger="zmx_optics3d.geometry.collision"):
        assert guard.overlapping("small") == []
        assert guard.overlapping("small") == []
    assert sum("cup" in r.getMessage() for r in caplog.records) == 1


def test_containment_checks_count_against_the_frame_budget():
    """N4: 잡을 때 포함된 쌍이 떨어졌는지 보는 검사(포함 검사)가 비싸도 프레임이 예산을 넘지 않는다."""
    clock = _FakeClock(0.001)
    guard = CollisionGuard(clock=clock)
    guard.add_body("big", CollisionBody.from_meshes(box_mesh([-100] * 3, [100] * 3)), at())
    guard.add_body("small", CollisionBody.from_meshes(box_mesh([-2] * 3, [2] * 3)), at())
    guard.add_body("rail", CollisionBody.from_meshes(box_mesh([-10, 5, -5], [60, 6, 5])), at())  # 경로 옆(후보)
    original = guard._pair_contains

    def slow_contains(key, pose, other):
        clock.now += 0.012  # 포함 검사 한 번 12 ms
        return original(key, pose, other)

    guard._pair_contains = slow_contains
    frames = [guard.propose("small", at(x=50.0))]
    while frames[-1].carried:
        frames.append(guard.propose("small"))
    assert len(frames) > 2
    assert guard.overlapping("small", containment=False) == []
    # 잡는 첫 프레임은 모든 상대를 한 번 봐야 하므로 빼고, 그 뒤 프레임은 예산(+ 질의 하나) 안이다
    for frame in frames[1:]:
        assert frame.elapsed_s <= guard.budget_s + 0.002
