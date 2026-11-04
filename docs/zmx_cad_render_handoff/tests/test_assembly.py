"""조립 구속(스냅) — v0.7 플랜 §3.5, §5 M1 test_assembly.

장착부는 `axis_origin`·`axis_dir`만 보는 덕 타이핑이라(scene.mechanical.MountSeat를 import하지
않는다) 여기서는 SimpleNamespace로 만든다. 부모 STEP 좌표 → 부품 로컬 변환(step_transform)과
부모 자세를 둘 다 일부러 비스듬하게 두어, 변환 순서가 틀리면 1e-9 기준에서 바로 드러나게 한다.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from zmx_optics3d.geometry.pose import Pose
from zmx_optics3d.io.scene_io import scene_from_dict, scene_to_dict
from zmx_optics3d.io.zmx_parser import parse_zmx
from zmx_optics3d.scene.assembly import Assembly, SnapConstraint, seat_frame, seating_offset
from zmx_optics3d.scene.component import Component
from zmx_optics3d.scene.scene import Scene
from zmx_optics3d.scene.seq_to_3d import prescription_to_component

SHA = "ab" * 32
SEAT_REF = f"{SHA}#0"
STEP_TRANSFORM = Pose.from_euler_xyz(rx=20.0, ry=-35.0, rz=10.0, translation=(3.0, -4.0, 7.5)).matrix()
SEAT = SimpleNamespace(axis_origin=(1.5, -2.0, 4.0), axis_dir=(0.3, -0.2, 1.0))


@pytest.fixture(scope="module")
def lens(data_dir):
    # 평볼록: 앞면 가장자리 sag ≠ 0이라 안착 오프셋이 정점(0)과 다르다
    return prescription_to_component(parse_zmx(data_dir / "zmx" / "LA4464-UV-ML-Zemax-ZMX.zmx"))


def _mount() -> Component:
    return Component("mount", faces=(), spec={"kind": "mechanical", "step": {"path": "m.step", "sha256": SHA}, "step_transform": STEP_TRANSFORM.tolist()})


def _scene(lens) -> tuple[Scene, Assembly]:
    scene = Scene()
    scene.add("mount", _mount(), Pose.from_euler_xyz(rx=-12.0, ry=48.0, rz=33.0, translation=(10.0, 20.0, -5.0)))
    scene.add("lens", lens, Pose.from_euler_xyz(rx=90.0, translation=(100.0, 0.0, 0.0)))
    return scene, Assembly(scene, {SEAT_REF: SEAT})


def _seat_global(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    """장착부 원점·축을 교과서 식으로 직접 전역화(Assembly 코드를 거치지 않는 대조값)."""
    mount = scene.item("mount").pose
    r, t = STEP_TRANSFORM[:3, :3], STEP_TRANSFORM[:3, 3]
    axis = np.asarray(SEAT.axis_dir) / np.linalg.norm(SEAT.axis_dir)
    return mount.point_to_global(r @ np.asarray(SEAT.axis_origin) + t), mount.vector_to_global(r @ axis)


def _contact_points(component: Component, back: bool) -> list[np.ndarray]:
    """렌즈 림 가장자리 원 위의 표본(앞면 또는 뒷면) — 전부 안착면 위에 있어야 한다."""
    solid, z0 = component.solids[0], component.solid_z_offsets[0]
    r = solid.radius
    z = z0 + (solid.back_z(r) if back else solid.front_z(r))
    return [np.array([r * math.cos(a), r * math.sin(a), z]) for a in np.linspace(0.0, 2.0 * math.pi, 7)]


def _angle(a, b) -> float:
    return math.atan2(np.linalg.norm(np.cross(a, b)), float(np.dot(a, b)))


@pytest.mark.analytic
@pytest.mark.parametrize("flip", [False, True])
def test_snap_aligns_axis_and_seats_rim_on_the_seat_plane(lens, flip):
    scene, assembly = _scene(lens)
    constraint = assembly.snap("lens", "mount", SEAT_REF, flip=flip, clearance_mm=0.4)
    origin, axis = _seat_global(scene)
    pose = scene.item("lens").pose

    optical_axis = pose.vector_to_global((0.0, 0.0, 1.0))
    assert _angle(optical_axis, -axis if flip else axis) <= 1e-9
    # 광축이 장착부 축 위에 있다(로컬 원점의 축 수직 거리)
    offset = pose.translation - origin
    assert np.linalg.norm(offset - np.dot(offset, axis) * axis) <= 1e-9
    # 림 가장자리가 안착면 위에 있고, 렌즈 나머지는 안착면의 렌즈 쪽(+축)에 있다
    for point in _contact_points(lens, back=flip):
        assert abs(np.dot(pose.point_to_global(point) - origin, axis)) <= 1e-9
    far = _contact_points(lens, back=not flip)[0]
    assert np.dot(pose.point_to_global(far) - origin, axis) > 1.0
    assert constraint == SnapConstraint("lens", "mount", SEAT_REF, flip, 0.4)
    assert scene.constraints == [constraint]


@pytest.mark.analytic
def test_seating_offset_uses_the_rim_edge_not_the_vertex(lens):
    solid = lens.solids[0]
    assert seating_offset(lens, flip=False) == pytest.approx(solid.front_z(solid.radius), abs=0.0)
    assert seating_offset(lens, flip=False) != 0.0  # 평볼록 앞면 가장자리
    assert seating_offset(lens, flip=True) == lens.solid_z_offsets[0] + solid.back_z(solid.radius)
    assert seating_offset(_mount(), flip=False) == 0.0  # 렌즈 몸체가 없으면 로컬 원점
    frame = seat_frame(SEAT)  # 변환 없음: 축 둘레 회전이 결정적이고 정규직교
    assert np.allclose(frame.rotation.T @ frame.rotation, np.eye(3), atol=1e-15)
    assert np.linalg.det(frame.rotation) == pytest.approx(1.0, abs=1e-15)


@pytest.mark.analytic
def test_child_follows_mount_moves_and_unsnap_stops_following(lens):
    scene, assembly = _scene(lens)
    assembly.snap("lens", "mount", SEAT_REF)
    relative = scene.item("mount").pose.inverse().compose(scene.item("lens").pose)

    for pose in (Pose.from_euler_xyz(rz=90.0, translation=(-50.0, 0.0, 12.0)), Pose.from_euler_xyz(rx=170.0, ry=-5.0)):
        scene.set_pose("mount", pose)
        now = scene.item("mount").pose.inverse().compose(scene.item("lens").pose)
        assert np.max(np.abs(now.matrix() - relative.matrix())) <= 1e-12
        origin, axis = _seat_global(scene)
        for point in _contact_points(lens, back=False):
            assert abs(np.dot(scene.item("lens").pose.point_to_global(point) - origin, axis)) <= 1e-9

    held = scene.item("lens").pose
    assembly.unsnap("lens")
    scene.set_pose("mount", Pose.identity())
    assert scene.item("lens").pose is held and scene.constraints == []


@pytest.mark.analytic
def test_chains_follow_and_invalid_snaps_are_rejected(lens):
    scene, assembly = _scene(lens)
    scene.add("post", _mount(), Pose.identity())
    assembly.snap("mount", "post", SEAT_REF)
    assembly.snap("lens", "mount", SEAT_REF)
    scene.set_pose("post", Pose.from_euler_xyz(ry=30.0, translation=(0.0, 5.0, 0.0)))
    assert np.allclose(scene.item("mount").pose.matrix(), assembly.child_pose(assembly.constraint_of("mount")).matrix(), atol=0.0)
    assert np.allclose(scene.item("lens").pose.matrix(), assembly.child_pose(assembly.constraint_of("lens")).matrix(), atol=0.0)

    with pytest.raises(ValueError):
        assembly.snap("lens", "post", SEAT_REF)  # 자식은 부모 하나
    with pytest.raises(ValueError):
        assembly.snap("post", "lens", SEAT_REF)  # 순환
    with pytest.raises(ValueError):
        SnapConstraint("post", "post", SEAT_REF)
    with pytest.raises(KeyError):
        assembly.snap("post", "mount", "unknown#9")
    with pytest.raises(KeyError):
        assembly.snap("ghost", "mount", SEAT_REF)
    assert len(scene.constraints) == 2


@pytest.mark.analytic
def test_snapped_pairs_are_exempt_and_constraints_track_the_scene(lens):
    scene, assembly = _scene(lens)
    scene.add("other", _mount(), Pose.identity())
    assembly.snap("lens", "mount", SEAT_REF)
    assert assembly.is_exempt("lens", "mount") and assembly.is_exempt("mount", "lens")
    assert not assembly.is_exempt("lens", "other")
    assert assembly.exempt_pairs() == frozenset({frozenset({"lens", "mount"})})

    clone = scene.snapshot()
    assert clone.constraints == scene.constraints and clone.constraints is not scene.constraints
    scene.remove("mount")  # 부모가 사라지면 구속도 사라진다
    assert scene.constraints == [] and len(clone.constraints) == 1
    assembly.close()
    scene.add("mount", _mount(), Pose.identity())  # 구독이 끊겨도 오류 없이 동작
    assert scene.constraints == []


@pytest.mark.analytic
def test_bypassing_snap_to_create_a_cycle_raises_cleanly_not_recursionerror(lens):
    """M3 방어선: io.scene_io._validate_v2가 순환을 불러오기 시점에 거부하지만, snap()을 거치지
    않고 scene.constraints를 직접 건드린 경우를 위해 Assembly._apply도 재진입을 막는다."""
    scene, assembly = _scene(lens)
    scene.add("post", _mount(), Pose.identity())
    scene.constraints.append(SnapConstraint("mount", "post", SEAT_REF))
    scene.constraints.append(SnapConstraint("post", "mount", SEAT_REF))  # snap()을 우회한 순환
    with pytest.raises(ValueError):
        assembly.refresh()


@pytest.mark.analytic
def test_loaded_constraints_apply_after_seats_are_registered(lens, tmp_path):
    scene, assembly = _scene(lens)
    assembly.snap("lens", "mount", SEAT_REF, flip=True, clearance_mm=0.4)
    expected = scene.item("lens").pose
    data = scene_to_dict(scene, tmp_path)

    loaded, _ = scene_from_dict(data, tmp_path)
    assert loaded.constraints == scene.constraints
    loaded.set_pose("lens", Pose.identity())  # 저장된 자세를 흐트러뜨린 뒤
    reloaded = Assembly(loaded)
    loaded.set_pose("mount", loaded.item("mount").pose)  # 장착부 모름 → 건너뜀(오류 없음)
    assert np.array_equal(loaded.item("lens").pose.matrix(), np.eye(4))
    reloaded.register_seat(SEAT_REF, SEAT)
    reloaded.refresh()
    assert np.max(np.abs(loaded.item("lens").pose.matrix() - expected.matrix())) <= 1e-15
