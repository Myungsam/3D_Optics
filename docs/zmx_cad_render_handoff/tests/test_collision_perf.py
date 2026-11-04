"""간섭 검사 프레임 예산: 합성 기구물 대체 씬에서 드래그 60프레임의 총 간섭 시간 p95 ≤20 ms (플랜 §3.6, §7)."""

import math

import numpy as np
import pytest

from test_collision import box_mesh
from zmx_optics3d.geometry.collision import FRAME_BUDGET_S, CollisionBody, CollisionGuard
from zmx_optics3d.geometry.pose import Pose, rotation_z
from zmx_optics3d.geometry.solids import revolve_profile

FRAMES = 60


def drag_frame_times(guard: CollisionGuard, key, targets) -> tuple[np.ndarray, list]:
    """targets를 프레임마다 제안하고 프레임별 간섭 시간(초)과 결과를 돌려준다."""
    results = [guard.propose(key, target) for target in targets]
    guard.release(key)
    return np.array([r.elapsed_s for r in results]), results


def sweep_targets(start: Pose, frames=FRAMES, reach=45.0, swing=25.0, turn_deg=1.5):
    """레일(y = 0) 쪽으로 다가가며 좌우로 흔들고 돌리는 커서 경로 — 자유 이동·접촉·차단이 섞인다."""
    targets = []
    for k in range(1, frames + 1):
        x = start.translation[0] + swing * math.sin(k / 6.0)
        y = start.translation[1] - reach * k / frames
        targets.append(Pose(rotation_z(math.radians(turn_deg * k)) @ start.rotation, (x, y, start.translation[2])))
    return targets


def _tube_mount(outer, height, n_profile=20, n_azimuth=96):
    # 턱이 여럿 있는 회전체 — 렌즈 튜브·링 마운트 크기의 거친 메시(수천 삼각형)
    z = np.linspace(0.0, height, n_profile)
    r = outer * (0.85 + 0.15 * (np.arange(n_profile) % 2))
    profile = np.vstack([[0.0, 0.0], np.column_stack([r, z]), [0.0, height]])
    return revolve_profile(profile, n_azimuth)


def synthetic_scene(budget_s=FRAME_BUDGET_S):
    guard = CollisionGuard(budget_s=budget_s)
    rail = [
        _tube_mount(15.0, 30.0),
        box_mesh([-20, -20, 0], [20, 20, 9], n=16),
        _tube_mount(13.0, 10.0),
        box_mesh([-6, -25, -6], [6, 25, 6], n=14),
        _tube_mount(12.7, 50.0),
        box_mesh([-25, -5, -25], [25, 5, 25], n=16),
    ]
    for i, mesh in enumerate(rail):
        guard.add_body(f"m{i}", CollisionBody.from_meshes(mesh), Pose(np.eye(3), (-100.0 + 40.0 * i, 0.0, 0.0)))
    start = Pose(np.eye(3), (-20.0, 60.0, 5.0))
    guard.add_body("drag", CollisionBody.from_meshes(box_mesh([-15, -15, -5], [15, 15, 5], n=14)), start)
    return guard, start


@pytest.mark.slow
def test_synthetic_scene_frame_collision_time_p95():
    warm, start = synthetic_scene(budget_s=None)
    drag_frame_times(warm, "drag", sweep_targets(start)[:10])  # JIT 워밍업

    guard, start = synthetic_scene()
    n_tri = sum(b.coarse.n_triangles for b in guard._bodies.values())
    times, results = drag_frame_times(guard, "drag", sweep_targets(start))

    # 스치기: 가장 높은 상자(y = 25)와 0.3 mm 틈을 두고 레일을 따라 프레임당 30 mm(부분 스텝 600개, 근접 질의)
    guard.set_pose("drag", Pose(np.eye(3), (-160.0, 40.3, 5.0)))
    graze = [Pose(np.eye(3), (-160.0 + 30.0 * k, 40.3, 5.0)) for k in range(1, 10)]
    graze_times, graze_results = drag_frame_times(guard, "drag", graze)
    times = np.concatenate([times, graze_times])
    results = results + graze_results

    p95 = float(np.percentile(times, 95))
    blocked = sum(r.blocked_by is not None for r in results)
    carried = sum(r.carried or r.speed_limited for r in results)
    print(
        f"\n합성 씬 {len(guard._bodies)}몸체 {n_tri}삼각형, {len(times)}프레임: p95 {p95 * 1e3:.2f} ms, "
        f"최대 {times.max() * 1e3:.2f} ms, 차단 {blocked}, 이월 {carried}"
    )
    assert p95 <= FRAME_BUDGET_S
    assert blocked > 0  # 접촉을 실제로 지났다
    assert all(r.blocked_by is None for r in graze_results)  # 스치기는 막히지 않는다
    assert sum(r.queries for r in graze_results) >= 3000  # 근접 부분 스텝을 실제로 질의했다
    assert not guard.overlapping("drag")
