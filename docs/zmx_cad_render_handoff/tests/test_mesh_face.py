"""`FACE_MESH` 흡수 face (플랜 v0.7 §3.2, §5 M2): 흡수·원장, 컴파일 배치, 동점 규칙(광학면 우선)."""

import math

import numpy as np
import pytest

import mesh_shapes
from zmx_optics3d.geometry.faces import FACE_MESH, SagFace
from zmx_optics3d.geometry.mesh_body import StepBody, StepSolid
from zmx_optics3d.geometry.mesh_bvh import MeshFace
from zmx_optics3d.geometry.pose import Pose
from zmx_optics3d.geometry.solids import TriangleMesh
from zmx_optics3d.scene.compile import compile_scene
from zmx_optics3d.scene.component import INTERACT_ABSORB, INTERACT_REFLECT, Component, ComponentFace
from zmx_optics3d.scene.detector import Detector
from zmx_optics3d.scene.elements import Window
from zmx_optics3d.scene.mechanical import absorber_faces, absorber_mesh_face
from zmx_optics3d.scene.scene import Scene
from zmx_optics3d.trace.eventlog import EVENT_ABSORB, EVENT_DETECT
from zmx_optics3d.trace.kernels.intersect import NO_TIE_FACE, nearest_face, nearest_mesh
from zmx_optics3d.trace.rays import RayBatch
from zmx_optics3d.trace.scene_args import face_kernel_args
from zmx_optics3d.trace.traverse import trace

pytestmark = pytest.mark.analytic

LEDGER_RESIDUAL = 1e-12
BORE_DELTA = 0.01  # 동점 회귀용 보어 메시 δ_lin — 일부러 거칠게 (플랜 §5 M2 A5)


def _mechanical(name, mesh, epsilon, **face_kwargs):
    return Component(name, (ComponentFace("body", MeshFace(mesh, epsilon), 0.0, None, None, INTERACT_ABSORB, **face_kwargs),))


def _event_faces(packed, log):
    rows = np.flatnonzero(np.isin(log.rows["event_type"], (EVENT_ABSORB, EVENT_DETECT)))
    names = [packed.geometry.face_names[f] for f in log.rows["face_id"][rows]]
    return rows, names


# ---------------------------------------------------------------- 흡수·원장


def test_plate_absorbs_the_rays_it_blocks_and_the_ledger_closes():
    scene = Scene()
    scene.add("plate", _mechanical("plate", mesh_shapes.plate(2.0, 1.5, 5.0), 0.002))
    scene.add("cam", Detector(30.0, 30.0).component("cam"), Pose.from_euler_xyz(translation=(0.0, 0.0, 20.0)))
    packed = compile_scene(scene, [0.8])
    rng = np.random.default_rng(1)
    xy = rng.uniform(-4.0, 4.0, size=(400, 2))
    xy = xy[(np.abs(np.abs(xy[:, 0]) - 2.0) > 1e-3) & (np.abs(np.abs(xy[:, 1]) - 1.5) > 1e-3)]  # 가장자리 밖
    power = rng.uniform(0.1, 2.0, size=len(xy))
    rays = RayBatch.create(np.column_stack([xy, np.zeros(len(xy))]), (0.0, 0.0, 1.0), power=power)
    log = trace(packed, rays)

    blocked = (np.abs(xy[:, 0]) < 2.0) & (np.abs(xy[:, 1]) < 1.5)
    assert 50 < blocked.sum() < len(xy) - 50
    plate = packed.geometry.face_index("plate/body")
    absorbed_rows = np.flatnonzero((log.rows["face_id"] == plate))
    assert np.all(log.rows["event_type"][absorbed_rows] == EVENT_ABSORB)
    assert np.allclose(log.rows["pos"][absorbed_rows, 2], 5.0, rtol=0.0, atol=1e-12)
    assert log.face_absorbed[plate] == pytest.approx(math.fsum(power[blocked]), rel=1e-14)
    assert log.face_absorbed[packed.geometry.face_index("cam/sensor")] == pytest.approx(math.fsum(power[~blocked]), rel=1e-14)
    assert abs(log.ledger.residual) <= LEDGER_RESIDUAL


def test_tube_vignetting_matches_the_analytic_wall_crossing():
    """기울어진 평행광이 튜브(반경 5, 길이 40) 벽에 닿는지 해석적으로 가른 것 = 메시 흡수."""
    radius, length, theta = 5.0, 40.0, math.radians(4.0)
    segments = mesh_shapes.segments_for(radius, 1e-4)
    scene = Scene()
    scene.add("tube", _mechanical("tube", mesh_shapes.tube(radius, 0.0, length, segments, rings=4), 1e-4))
    scene.add("cam", Detector(80.0, 80.0).component("cam"), Pose.from_euler_xyz(translation=(0.0, 0.0, length + 1.0)))
    packed = compile_scene(scene, [0.8])
    rng = np.random.default_rng(2)
    r0 = 4.9 * np.sqrt(rng.uniform(size=3000))
    phi = rng.uniform(0.0, 2.0 * math.pi, size=r0.size)
    x0, y0 = r0 * np.cos(phi), r0 * np.sin(phi)
    d = np.array([math.sin(theta), 0.0, math.cos(theta)])
    # 벽까지 경로 길이 s: (x0 + s·dx)² + y0² = R² 의 양의 근. z = s·dz < L이면 막힌다
    s_wall = (-x0 * d[0] + np.sqrt((x0 * d[0]) ** 2 + (radius**2 - x0**2 - y0**2) * d[0] ** 2)) / d[0] ** 2
    z_wall = s_wall * d[2]
    keep = np.abs(z_wall - length) > 0.05  # 현 깊이 1e-4 mm보다 훨씬 큰 여유
    x0, y0, z_wall = x0[keep], y0[keep], z_wall[keep]
    power = rng.uniform(0.5, 1.5, size=x0.size)
    rays = RayBatch.create(np.column_stack([x0, y0, np.full(x0.size, 1e-3)]), d, power=power)
    log = trace(packed, rays)

    blocked = z_wall < length
    assert 200 < blocked.sum() < x0.size - 200
    tube = packed.geometry.face_index("tube/body")
    assert log.face_absorbed[tube] == pytest.approx(math.fsum(power[blocked]), rel=1e-13)
    hits = log.rows["pos"][log.rows["face_id"] == tube]
    assert np.all(np.abs(np.hypot(hits[:, 0], hits[:, 1]) - radius) <= mesh_shapes.chord_sagitta(radius, segments) + 1e-12)
    assert abs(log.ledger.residual) <= LEDGER_RESIDUAL


def test_mesh_normal_is_the_triangle_normal_in_global_frame():
    scene = Scene()
    pose = Pose.from_euler_xyz(rx=20.0, ry=-10.0, translation=(0.3, -0.2, 7.0))
    scene.add("plate", _mechanical("plate", mesh_shapes.plate(3.0, 3.0), 0.0), pose)
    packed = compile_scene(scene, [0.8])
    face, t, nx, ny, nz = nearest_face(*face_kernel_args(packed), 0.3, -0.2, 0.0, 0.0, 0.0, 1.0, 1e-9)
    assert face == 0 and math.isfinite(t)
    assert np.allclose((nx, ny, nz), pose.matrix()[:3, :3] @ (0.0, 0.0, 1.0), rtol=0.0, atol=1e-15)


# ---------------------------------------------------------------- 기술자·컴파일


def test_mesh_face_accepts_only_absorption_and_valid_meshes():
    mesh = mesh_shapes.plate(1.0, 1.0)
    with pytest.raises(ValueError, match="흡수"):
        ComponentFace("body", MeshFace(mesh, 0.01), 0.0, None, None, INTERACT_REFLECT)
    with pytest.raises(ValueError, match="사각"):
        ComponentFace("body", MeshFace(mesh, 0.01), 0.0, None, None, INTERACT_ABSORB, rect_aperture=(1.0, 1.0))
    for bad in (-1e-3, math.nan, math.inf):
        with pytest.raises(ValueError, match="chord_tolerance"):
            MeshFace(mesh, bad)
    with pytest.raises(ValueError, match="삼각형"):
        MeshFace(TriangleMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)), 0.01)
    assert ComponentFace("body", MeshFace(mesh, 0.01), 0.0, None, None, INTERACT_ABSORB).kind == FACE_MESH


def test_compile_joins_mesh_blocks_and_shares_one_bvh_per_mesh_face():
    shared = MeshFace(mesh_shapes.tube(5.0, 0.0, 10.0, 32), 0.004)
    other = MeshFace(mesh_shapes.plate(2.0, 2.0), 0.02)
    scene = Scene()
    scene.add("a", Component("a", (ComponentFace("body", shared, 0.0, None, None, INTERACT_ABSORB),)))
    scene.add("lens", Window(5.0, 2.0, "F_SILICA").component("lens"), Pose.from_euler_xyz(translation=(0.0, 0.0, 20.0)))
    scene.add("b", Component("b", (ComponentFace("body", other, 0.0, None, None, INTERACT_ABSORB),)))
    scene.add("c", Component("c", (ComponentFace("body", shared, 0.0, None, None, INTERACT_ABSORB),)))
    g = compile_scene(scene, [0.8]).geometry

    blocks = {name: g.face_params[g.face_index(name)] for name in ("a/body", "b/body", "c/body")}
    assert tuple(blocks["a/body"][:5]) == (0, shared.bvh.n_triangles, 0, shared.bvh.n_nodes, 0.004)
    assert tuple(blocks["b/body"][:5]) == (shared.bvh.n_triangles, 2, shared.bvh.n_nodes, other.bvh.n_nodes, 0.02)
    assert np.array_equal(blocks["c/body"], blocks["a/body"])  # 같은 BVH는 한 벌만 싣는다
    assert g.mesh_tri.shape == (shared.bvh.n_triangles + 2, 9)
    assert g.bvh_bounds.shape == (shared.bvh.n_nodes + other.bvh.n_nodes, 6) and g.bvh_meta.dtype == np.int32
    assert np.array_equal(g.aabb_local[g.face_index("b/body")], [-2.0, 2.0, -2.0, 2.0, 0.0, 0.0])
    for array in (g.mesh_tri, g.bvh_bounds, g.bvh_meta):
        assert not array.flags.writeable and array.flags.c_contiguous


def test_scene_without_meshes_packs_empty_mesh_arrays():
    scene = Scene()
    scene.add("lens", Window(5.0, 2.0, "F_SILICA").component("lens"))
    g = compile_scene(scene, [0.8]).geometry
    assert g.mesh_tri.shape == (0, 9) and g.bvh_bounds.shape == (0, 6) and g.bvh_meta.shape == (0, 3)


def _synthetic_body(mesh_a, mesh_b, delta):
    solids = tuple(StepSolid(m, m, (), np.zeros(len(m.triangles), dtype=np.int32)) for m in (mesh_a, mesh_b))
    meta = {"solids": [{"fine": {"linear_deflection_mm": d}} for d in delta]}
    return StepBody(solids, "synthetic.step", "0" * 64, 1.0, meta)


def test_absorber_faces_merge_solids_and_carry_the_step_transform():
    body = _synthetic_body(mesh_shapes.plate(1.0, 1.0, 0.0), mesh_shapes.plate(1.0, 1.0, 3.0), (0.002, 0.008))
    face = absorber_mesh_face(body)
    assert face is absorber_mesh_face(body)  # 몸체당 한 번만 만든다
    assert face.chord_tolerance == 0.008 and face.bvh.n_triangles == 4

    rotation = Pose.from_euler_xyz(ry=90.0).matrix()
    step_transform = rotation.copy()
    step_transform[:3, 3] = (10.0, 0.5, -2.0)
    (cf,) = absorber_faces(body, step_transform)
    assert cf.name == "body" and cf.interaction == INTERACT_ABSORB and cf.face is face
    moved = np.concatenate([s.mesh_fine.vertices for s in body.solids]) @ step_transform[:3, :3].T + step_transform[:3, 3]
    triangles = np.concatenate([body.solids[0].mesh_fine.triangles, body.solids[1].mesh_fine.triangles + 4])

    def hits(component):
        scene = Scene()
        scene.add("m", component)
        packed = compile_scene(scene, [0.8])
        return [nearest_face(*face_kernel_args(packed), -5.0, y, z, 1.0, 0.0, 0.0, 1e-9)[:2] for y, z in ((0.5, -2.3), (0.2, -1.1))]

    via_offset = hits(Component("m", (cf,)))
    via_vertices = hits(_mechanical("m", TriangleMesh(moved, triangles), 0.008))
    assert [f for f, _ in via_offset] == [0, 0]
    assert np.allclose([t for _, t in via_offset], [t for _, t in via_vertices], rtol=0.0, atol=1e-12)
    # ry = 90°: 판 z = 0 → x = 10 (앞), 판 z = 3 → x = 13 (뒤에 가려짐)
    assert np.allclose([t for _, t in via_offset], [15.0, 15.0], rtol=0.0, atol=1e-12)

    with pytest.raises(ValueError, match="δ_lin"):
        absorber_mesh_face(StepBody(body.solids, "no_meta.step", "1" * 64, 1.0, {}))


# ---------------------------------------------------------------- 동점 규칙 (A5)


def _seated_lens_scene(mount_first: bool, epsilon: float = BORE_DELTA, far_epsilon: float | None = None):
    """Ø10 윈도우를 틈 0으로 보어(반경 = 림 반경, 현 깊이 ≤ δ_lin = 0.01 mm)에 안착한 씬."""
    lens = Window(5.0, 3.0, "F_SILICA").component("lens")
    rim_radius = lens.face("rim").face.radius
    segments = mesh_shapes.segments_for(rim_radius, BORE_DELTA)
    assert mesh_shapes.chord_sagitta(rim_radius, segments) > 0.9 * BORE_DELTA  # 일부러 거칠다
    mount = _mechanical("mount", mesh_shapes.tube(rim_radius, -2.0, 6.0, segments, rings=2), epsilon)
    scene = Scene()
    entries = [("mount", mount), ("lens", lens)]
    for name, component in entries if mount_first else entries[::-1]:
        scene.add(name, component)
    if far_epsilon is not None:  # ε가 다른 먼 메시 — 판정에 끼지 않아야 한다
        scene.add("far", _mechanical("far", mesh_shapes.plate(1.0, 1.0, 0.0), far_epsilon), Pose.from_euler_xyz(translation=(0.0, 0.0, 500.0)))
    return compile_scene(scene, [0.8]), rim_radius


def _radial_rays(z: float, count: int = 180):
    phi = 2.0 * math.pi * (np.arange(count) + 0.37) / count
    d = np.column_stack([np.cos(phi), np.sin(phi), np.full(count, 0.1)])
    return RayBatch.create(np.tile((0.0, 0.0, z), (count, 1)), d / np.linalg.norm(d, axis=1, keepdims=True))


def test_zero_gap_seated_lens_attributes_rim_rays_to_the_lens_rim():
    packed, rim_radius = _seated_lens_scene(mount_first=True)
    log = trace(packed, _radial_rays(1.5))
    rows, names = _event_faces(packed, log)
    assert len(rows) == 180 and set(names) == {"lens/rim"}
    assert np.allclose(np.hypot(*log.rows["pos"][rows, :2].T), rim_radius, rtol=0.0, atol=1e-9)
    assert log.face_absorbed[packed.geometry.face_index("mount/body")] == 0.0
    assert abs(log.ledger.residual) <= LEDGER_RESIDUAL

    # 규칙이 실제로 일하고 있다: ε = 0이면 안쪽으로 들어온 현이 먼저 맞아 마운트가 가져간다
    packed_no_rule, _ = _seated_lens_scene(mount_first=True, epsilon=0.0)
    _, names_no_rule = _event_faces(packed_no_rule, trace(packed_no_rule, _radial_rays(1.5)))
    assert names_no_rule.count("mount/body") > 90

    # 렌즈가 없는 높이(z = 4.5)에서는 마운트가 흡수한다
    beyond = trace(packed, _radial_rays(4.5))
    assert set(_event_faces(packed, beyond)[1]) == {"mount/body"}


@pytest.mark.parametrize("far_epsilon", [None, 0.5])
def test_face_order_reversal_gives_identical_attribution_and_t(far_epsilon):
    results = []
    for mount_first in (True, False):
        packed, _ = _seated_lens_scene(mount_first, far_epsilon=far_epsilon)
        for z in (1.5, 4.5, -1.0):
            log = trace(packed, _radial_rays(z))
            rows, names = _event_faces(packed, log)
            results.append((z, names, log.rows["pos"][rows].copy(), log.rows["opl"][rows].copy()))
    half = len(results) // 2
    for (z, names_a, pos_a, opl_a), (_, names_b, pos_b, opl_b) in zip(results[:half], results[half:]):
        assert names_a == names_b, z
        assert np.array_equal(pos_a, pos_b) and np.array_equal(opl_a, opl_b), z


def test_optical_face_within_epsilon_behind_a_mesh_is_not_pruned():
    """메시가 face 순서상 먼저 와서 t_mesh를 잡은 뒤에도 ε 안쪽 광학면을 찾는다 (광학 face 경계는 t_opt 그대로)."""
    mirror = Component("mirror", (ComponentFace("M", SagFace(0.0, semi_aperture=3.0), 0.0, None, None, INTERACT_REFLECT),))
    for mesh_z, expect in ((-0.004, "mirror/M"), (-0.02, "shield/body")):
        for order in ((0, 1), (1, 0)):
            scene = Scene()
            entries = [("shield", _mechanical("shield", mesh_shapes.plate(3.0, 3.0, mesh_z), 0.01)), ("mirror", mirror)]
            for k in order:
                scene.add(*entries[k])
            packed = compile_scene(scene, [0.8])
            face, t, *_ = nearest_face(*face_kernel_args(packed), 0.5, 0.5, -10.0, 0.0, 0.0, 1.0, 1e-9)
            assert packed.geometry.face_names[face] == expect, (mesh_z, order)
            assert t == pytest.approx(10.0 + (0.0 if expect == "mirror/M" else mesh_z), abs=1e-12)


def _grazing_rays(rim_radius: float, tan_theta: float, count: int = 360):
    """축에서 조금 기울어(tanθ) 바깥으로 가며 `lens/S1`(z = 0)의 림 바로 안쪽 r = R − 0.004에 닿는 광선.

    보어 벽 법선은 반경 방향이라 |d·n| ≈ sinθ ≪ 1이다 — 현(법선 깊이 ≤ δ)이 광선을 따라 δ/sinθ만큼 먼저
    맞는다. t 차이로 ε를 재면 마운트가 가져가던 배치다(리뷰 M2-M1).
    """
    phi = 2.0 * math.pi * (np.arange(count) + 0.37) / count
    d = np.column_stack([tan_theta * np.cos(phi), tan_theta * np.sin(phi), np.ones(count)])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    land = np.column_stack([(rim_radius - 0.004) * np.cos(phi), (rim_radius - 0.004) * np.sin(phi), np.zeros(count)])
    return RayBatch.create(land - (1.0 / d[:, 2])[:, None] * d, d)  # z = −1에서 출발 (보어 안)


def _s1_rows(packed, log):
    rows = np.flatnonzero(log.rows["face_id"] == packed.geometry.face_index("lens/S1"))
    return log.rows["pos"][rows], log.rows["event_type"][rows]


@pytest.mark.parametrize("tan_theta", [0.1, 0.02])
def test_near_axial_rays_into_a_zero_gap_bore_enter_the_lens_face(tan_theta):
    """ε_mesh는 법선 거리다: 스치듯 맞은 보어 현이 렌즈면보다 t로 δ/sinθ 앞이어도 렌즈면이 이긴다."""
    lens_only = Scene()
    lens_only.add("lens", Window(5.0, 3.0, "F_SILICA").component("lens"))
    reference = compile_scene(lens_only, [0.8])
    ref_pos, ref_types = _s1_rows(reference, trace(reference, _grazing_rays(5.0, tan_theta)))
    assert ref_pos.shape[0] >= 360  # 광선마다 S1 행이 있다 (분기 행 포함)

    for mount_first in (True, False):
        packed, rim_radius = _seated_lens_scene(mount_first)
        rays = _grazing_rays(rim_radius, tan_theta)
        first = [
            packed.geometry.face_names[nearest_face(*face_kernel_args(packed), *rays.origin[i], *rays.direction[i], 1e-9)[0]]
            for i in range(rays.origin.shape[0])
        ]
        assert first == ["lens/S1"] * 360, mount_first  # 옛 규칙(t 공간 ε): tanθ 0.1 → 250, 0.02 → 270이 마운트
        pos, types = _s1_rows(packed, trace(packed, rays))
        assert np.array_equal(pos, ref_pos) and np.array_equal(types, ref_types), mount_first


def test_oblique_mesh_tie_is_decided_in_normal_distance():
    """판(법선 +z)이 거울 앞 Δz에 있고 광선이 α만큼 기울면 t 차이는 Δz/cosα, 법선 거리는 Δz다."""
    mirror = Component("mirror", (ComponentFace("M", SagFace(0.0, semi_aperture=3.0), 0.0, None, None, INTERACT_REFLECT),))
    cos_a = 0.5
    d = (math.sqrt(1.0 - cos_a**2), 0.0, cos_a)
    # Δz = 0.008: t 차이 0.016 > ε지만 법선 거리 0.008 < ε → 거울. Δz = 0.012: 법선 거리 > ε → 판
    for gap, expect in ((0.008, "mirror/M"), (0.012, "shield/body")):
        scene = Scene()
        scene.add("shield", _mechanical("shield", mesh_shapes.plate(3.0, 3.0, -gap), 0.01))
        scene.add("mirror", mirror)
        packed = compile_scene(scene, [0.8])
        origin = (-10.0 * d[0] / d[2], 0.3, -10.0)  # z = 0에서 (0, 0.3)에 닿는다
        face, t, *_ = nearest_face(*face_kernel_args(packed), *origin, *d, 1e-9)
        assert packed.geometry.face_names[face] == expect, gap
        assert t == pytest.approx((10.0 - (0.0 if expect == "mirror/M" else gap)) / cos_a, abs=1e-12)


def _grazing_chord_scene(plate_z: float | None, tube_first: bool):
    """보어 튜브(R 5, δ 0.01) + 정면 판(z = plate_z) + 거울(z 20). 판이 None이면 튜브와 거울만."""
    radius = 5.0
    segments = mesh_shapes.segments_for(radius, BORE_DELTA)
    mirror = Component("mirror", (ComponentFace("M", SagFace(0.0, semi_aperture=8.0), 0.0, None, None, INTERACT_REFLECT),))
    entries = [("tube", _mechanical("tube", mesh_shapes.tube(radius, 0.0, 30.0, segments), BORE_DELTA))]
    if plate_z is not None:
        entries.append(("plate", _mechanical("plate", mesh_shapes.plate(8.0, 8.0, plate_z), BORE_DELTA)))
    scene = Scene()
    for name, component in entries if tube_first else entries[::-1]:
        scene.add(name, component)
    scene.add("mirror", mirror, Pose.from_euler_xyz(translation=(0.0, 0.0, 20.0)))
    return compile_scene(scene, [0.8]), radius, segments


def _chord_crossing_rays(radius, segments, alpha=1e-4, count=2000):
    """현 다각형 바로 안쪽(z 0.5)에서 α만큼 바깥으로 기울어 z ∈ (1, 9)에서 현을 스치듯 넘는 광선."""
    rng = np.random.default_rng(7)
    j = rng.integers(0, segments, size=count)
    phi = 2.0 * math.pi * (j + 0.5) / segments  # 현의 가운데 방향 (현까지 거리 R cos(π/N))
    s = rng.uniform(0.5, 8.5, size=count)
    r0 = radius * math.cos(math.pi / segments) - alpha * s
    origin = np.column_stack([r0 * np.cos(phi), r0 * np.sin(phi), np.full(count, 0.5)])
    direction = np.column_stack([alpha * np.cos(phi), alpha * np.sin(phi), np.full(count, math.sqrt(1.0 - alpha**2))])
    return RayBatch.create(origin, direction)


def _first_faces(packed, rays):
    return [
        packed.geometry.face_names[nearest_face(*face_kernel_args(packed), *rays.origin[i], *rays.direction[i], 1e-9)[0]]
        for i in range(rays.origin.shape[0])
    ]


@pytest.mark.parametrize("tube_first", [True, False])
def test_grazing_chord_that_loses_the_tie_does_not_hide_a_face_on_plate(tube_first):
    """리뷰 R1 탐침: 현 교점이 거울에 져도(법선 거리 20·α < δ) 그 너머 판(거울보다 10 앞)이 흡수한다.

    옛 커널은 진 현 교점의 t로 메시 경계를 잘라 판을 질의하지 않았다 — 2000개 중 600개가 거울에 닿았다.
    """
    packed, radius, segments = _grazing_chord_scene(10.0, tube_first)
    rays = _chord_crossing_rays(radius, segments)
    assert set(_first_faces(packed, rays)) == {"plate/body"}
    log = trace(packed, rays)
    assert np.count_nonzero(log.rows["face_id"] == packed.geometry.face_index("mirror/M")) == 0
    assert log.face_absorbed[packed.geometry.face_index("plate/body")] == pytest.approx(math.fsum(rays.power), rel=1e-14)
    assert abs(log.ledger.residual) <= LEDGER_RESIDUAL


@pytest.mark.parametrize("tube_first", [True, False])
@pytest.mark.parametrize("plate_z", [None, 25.0])
def test_grazing_chord_that_loses_the_tie_still_lets_the_optical_face_win(plate_z, tube_first):
    """재질의가 동점 규칙을 바꾸지 않는다: 현 너머 t_opt 앞에 다른 메시가 없으면(판이 없거나 거울 뒤) 거울이 이긴다."""
    packed, radius, segments = _grazing_chord_scene(plate_z, tube_first)
    rays = _chord_crossing_rays(radius, segments)
    assert set(_first_faces(packed, rays)) == {"mirror/M"}
    # 규칙이 실제로 일하고 있다: 최근접 메시 교점은 거울보다 앞의 튜브 현이다
    lead = [
        nearest_mesh(*face_kernel_args(packed), *rays.origin[i], *rays.direction[i], 1e-9, math.inf, NO_TIE_FACE)
        for i in range(0, rays.origin.shape[0], 50)
    ]
    assert all(packed.geometry.face_names[f] == "tube/body" and t < 10.0 for f, t, *_ in lead)


ALPHA = 2.0**-12  # 스침 판의 기울기 — 2의 거듭제곱이라 교점 t가 정확히 10이 된다


def _touching_parts_scene(grazing_first: bool):
    """맞닿은 두 부품(M3 리뷰 L11): 스침 판 A(x = α(z − 10))와 정면 판 B(z = 10)가 광선 위 같은 점에서 만난다 + 거울(z 20)."""
    a = TriangleMesh(np.array([[-8 * ALPHA, -4.0, 2.0], [-8 * ALPHA, 4.0, 2.0], [8 * ALPHA, 0.0, 18.0]]), np.array([[0, 1, 2]]))
    mirror = Component("mirror", (ComponentFace("M", SagFace(0.0, semi_aperture=8.0), 0.0, None, None, INTERACT_REFLECT),))
    entries = [("grazing", _mechanical("grazing", a, BORE_DELTA)), ("front", _mechanical("front", mesh_shapes.plate(8.0, 8.0, 10.0), BORE_DELTA))]
    scene = Scene()
    for name, component in entries if grazing_first else entries[::-1]:
        scene.add(name, component)
    scene.add("mirror", mirror, Pose.from_euler_xyz(translation=(0.0, 0.0, 20.0)))
    return compile_scene(scene, [0.8])


@pytest.mark.parametrize("grazing_first", [True, False])
def test_requery_sees_a_touching_part_at_exactly_the_same_t(grazing_first):
    """스침 판 A가 거울에 진(법선 거리 10·α < δ) 바로 그 t에 정면 판 B가 있으면 B가 흡수한다.

    옛 재질의는 t_lo < t로 진 교점과 같은 t를 모두 버려 A가 앞 번호일 때 거울이 이겼다(흡수체 누설).
    """
    packed = _touching_parts_scene(grazing_first)
    args = face_kernel_args(packed)
    origin, direction = (0.0, 0.5, 0.0), (0.0, 0.0, 1.0)
    first, t_first, *_ = nearest_mesh(*args, *origin, *direction, 1e-9, math.inf, NO_TIE_FACE)
    assert t_first == 10.0 and packed.geometry.face_names[first] == ("grazing/body" if grazing_first else "front/body")
    face, t, *_ = nearest_face(*args, *origin, *direction, 1e-9)
    assert packed.geometry.face_names[face] == "front/body" and t == 10.0
    log = trace(packed, RayBatch.create(np.array([origin]), direction))
    assert log.face_absorbed[packed.geometry.face_index("front/body")] == pytest.approx(1.0, rel=1e-14)
    assert np.count_nonzero(log.rows["face_id"] == packed.geometry.face_index("mirror/M")) == 0


def test_requery_never_returns_the_lost_hit_or_an_earlier_face_at_the_same_t():
    """(t, face) 순서가 엄격히 는다: after_face 이하 face는 같은 t를 받지 않는다(무한 반복 없음)."""
    packed = _touching_parts_scene(True)
    args = face_kernel_args(packed)
    grazing, front = packed.geometry.face_index("grazing/body"), packed.geometry.face_index("front/body")
    assert grazing < front
    assert nearest_mesh(*args, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 10.0, math.inf, grazing)[0] == front
    assert nearest_mesh(*args, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 10.0, math.inf, front)[0] == -1
    assert nearest_mesh(*args, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 10.0, math.inf, NO_TIE_FACE)[0] == -1


def test_previous_float_is_the_next_float_down():
    from zmx_optics3d.trace.kernels.intersect import previous_float

    rng = np.random.default_rng(11)
    values = np.concatenate([2.0 ** np.arange(-40, 40), rng.uniform(1e-9, 1e9, 20000), [1.0 + 2.0**-52, 2.0 - 2.0**-52, 10.0]])
    assert all(previous_float(v) == math.nextafter(v, -math.inf) for v in values)


def test_absorber_mesh_face_builds_once_under_concurrent_requests(monkeypatch):
    """UI 스레드와 작업 스레드가 같은 몸체를 동시에 요청해도 흡수 메시는 한 번만 만든다(_ABSORBERS 경쟁)."""
    import threading
    import time

    from zmx_optics3d.scene import mechanical

    body = _synthetic_body(mesh_shapes.plate(1.0, 1.0, 0.0), mesh_shapes.plate(1.0, 1.0, 3.0), (0.002, 0.002))
    build, calls = mechanical._build_absorber, []

    def slow_build(b):
        calls.append(b)
        time.sleep(0.05)  # 경쟁 창을 넓힌다
        return build(b)

    monkeypatch.setattr(mechanical, "_build_absorber", slow_build)
    start, results = threading.Barrier(4), []

    def worker():
        start.wait()
        results.append(absorber_mesh_face(body))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1 and len(results) == 4 and all(r is results[0] for r in results)
