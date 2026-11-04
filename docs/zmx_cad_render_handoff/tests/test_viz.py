import numpy as np
import pytest
import pyvista as pv

import v110_fixtures as v110

from zmx_optics3d.analysis.spot import detector_hits, irradiance_map, spot_statistics
from zmx_optics3d.analysis.wavefront import wavefront
from zmx_optics3d.geometry.pose import Pose
from zmx_optics3d.geometry.faces import SagFace
from zmx_optics3d.scene.compile import compile_scene
from zmx_optics3d.scene.component import INTERACT_ABSORB, Component, ComponentFace
from zmx_optics3d.scene.detector import Detector
from zmx_optics3d.scene.scene import Scene
from zmx_optics3d.tools.benchmarks import build_benchmark, trace_benchmark
from zmx_optics3d.trace.gaussian import GaussianBeam, beam_replay
from zmx_optics3d.trace.rays import RayBatch
from zmx_optics3d.trace.traverse import trace
from zmx_optics3d.viz.panels import beam_width_panel, irradiance_panel, spot_panel, wavefront_panel
from zmx_optics3d.viz.viewport3d import SceneView, beam_centreline, beam_tube, local_face_mesh, ray_polylines

BEAM_PATH = ("lens/S1", "lens/S2", "detector/sensor")


@pytest.fixture(scope="module")
def b1(data_dir):
    benchmark = build_benchmark("B1", data_dir / "zmx")
    packed, rays, log = trace_benchmark(benchmark)
    return benchmark, packed, rays, log


@pytest.mark.slow
def test_scene_view_keeps_meshes_when_only_the_pose_changes(b1):
    benchmark, packed, _, log = b1
    plotter = pv.Plotter(off_screen=True, window_size=(400, 300))
    try:
        view = SceneView(plotter)
        assert view.set_scene(packed) is True  # 처음에는 메시를 만든다
        faces, ray_actors, branch_actors = view.actors  # v1.1: (face, 광선, 가지 튜브) 액터 튜플 셋
        assert len(faces) == packed.face_count and ray_actors == () and branch_actors == ()

        scene = benchmark.scene
        scene.set_pose("lens", Pose.from_euler_xyz(rx=1.5, translation=(0.2, 0.0, 0.0)))
        moved = compile_scene(scene, scene.wavelengths(), previous=packed)
        assert view.set_scene(moved) is False  # 기하 재사용 → 액터 유지
        assert view.actors[0] == faces
        assert np.allclose(np.asarray(faces[0].user_matrix), moved.face_to_global[0])

        view.set_rays(log)
        assert len(view.actors[1]) == 1
        view.clear()
        assert view.actors == ((), (), ())
    finally:
        plotter.close()


@pytest.mark.slow
def test_local_face_mesh_follows_a_decentred_aperture():
    """이심된 조리개는 메시도 함께 옮겨야 한다 — 안 그러면 뷰포트가 없는 자리에 면을 그린다.

    OAP(MPD129-G01 배치)는 모면 r_max가 76.2인데 실제로 쓰는 구경은 (0, 50.8)에 놓인 반경 12.7
    원이다. 중심 기준으로 그리면 반경 76.2짜리 원반이 되어 실물과 전혀 다른 그림이 된다.
    """
    face = ComponentFace(
        "m", SagFace(0.0, semi_aperture=76.2), 0.0, None, None, INTERACT_ABSORB,
        aperture_offset=(0.0, 50.8), circular_aperture=12.7,
    )
    scene = Scene()
    scene.add("oap", Component(name="oap", faces=(face,)))
    geometry = compile_scene(scene, [0.55]).geometry

    # 방위각을 홀수 개로 준다. 격자는 linspace(0, 2π, n_azimuth)라 간격이 2π/(n−1)이고,
    # n이 짝수면 φ = π가 표본에 없어 cos이 −1에 닿지 못한다(72개면 xmin이 −12.688로 0.012 모자란다).
    # 73개면 간격이 2π/72라 축 방향 네 점이 정확히 잡혀 경계상자가 곧 조리개 범위가 된다.
    mesh = local_face_mesh(int(geometry.face_kind[0]), geometry.face_params[0], n_azimuth=73)
    xmin, xmax, ymin, ymax = mesh.bounds[:4]
    assert (xmin, xmax) == pytest.approx((-12.7, 12.7), abs=1e-9)
    assert (ymin, ymax) == pytest.approx((38.1, 63.5), abs=1e-9)  # 50.8 ± 12.7


@pytest.mark.slow
def test_ray_polylines_and_beam_tube(b1):
    _, packed, _, log = b1
    lines = ray_polylines(log, max_rays=25)
    assert lines is not None and lines.n_cells == 25 and lines.n_points > 50

    beamlog = beam_replay(packed, (0.0, 0.0, -10.0), (0.0, 0.0, 1.0), BEAM_PATH, GaussianBeam(2.0))
    tube = beam_tube(beamlog, samples_per_segment=8)
    assert tube is not None and tube.n_points > 0
    end = float(beamlog.position[-1][2])
    # v1.1: 꼬리 = tail_mm 그대로 (2·z_R로 늘이지 않는다), 꼬리 0이면 끝점 하나
    assert beam_tube(beamlog, tail_mm=12.0).bounds[5] == pytest.approx(end + 12.0, abs=1e-6)
    assert beam_tube(beamlog, tail_mm=0.0).bounds[5] == pytest.approx(end, abs=1e-6)
    points, _ = beam_centreline(beamlog, samples_per_segment=8, tail_mm=0.0)
    assert len(points) == 8 * (len(beamlog) - 1) + 1 and np.allclose(points[-1], beamlog.position[-1])
    assert beam_tube(beam_replay(packed, (0.0, 0.0, -10.0), (0.0, 0.0, 1.0), BEAM_PATH)) is None  # 빔 없으면 튜브도 없다


@pytest.mark.slow
def test_analysis_panels_render(b1, tmp_path):
    benchmark, packed, rays, log = b1
    detector = Detector(**benchmark.scene.item("detector").component.spec["params"])
    hits = detector_hits(log, packed, "detector/sensor")
    beamlog = beam_replay(packed, (0.0, 0.0, -10.0), (0.0, 0.0, 1.0), BEAM_PATH, GaussianBeam(2.0))

    figures = {
        "irradiance": irradiance_panel(irradiance_map(hits, detector)),
        "spot": spot_panel(hits, spot_statistics(hits)),
        "wavefront": wavefront_panel(wavefront(log, rays, packed, "detector/sensor")),
        "beam": beam_width_panel(beamlog, samples_per_segment=8),
    }
    for name, figure in figures.items():
        assert figure.axes and figure.axes[0].get_title()
        path = tmp_path / f"{name}.png"
        figure.savefig(path)
        assert path.stat().st_size > 5_000


# ── v1.1 빔 튜브 한 체계·광원 색·이탈 꼬리 (플랜 render-v110 §3.5, AC-2·7b·7c·8·9) ──────────────────


def _display(scene, packed=None):
    from zmx_optics3d.analysis.beam_display import BeamDisplay

    packed = packed or v110.packed_of(scene)
    display = BeamDisplay()
    display.rediscover(packed, scene)
    display.replay(packed, scene)
    return packed, display


def _hex(actor) -> str:
    return pv.Color(actor.prop.color).hex_rgb


@pytest.mark.slow
def test_tube_radius_after_the_lens_follows_w_of_z_and_is_smallest_near_focus():
    """AC-2: S-A(D = 2 mm) 렌즈 뒤 튜브 반경 = 해석 w(z) = w₀·√(1 + ((z − z₀)/z_R)²) (상대 1e-6), 최소는 근축 초점 근처."""
    from zmx_optics3d.trace.gaussian import waists

    _, display = _display(v110.s_a(2.0))
    (group,) = display.groups()
    (item,) = group.items
    log = item.log
    k = len(log) - 2  # S2 뒤 구간 (S2 → 검출면)
    points, radii = beam_centreline(log, samples_per_segment=201, tail_mm=item.tail_mm)
    segment = slice(201 * k, 201 * (k + 1))
    z = points[segment, 2]
    (distance, w0), _ = waists(log.q[k], log.wavelength_um)
    z_r = np.pi * w0**2 / (log.wavelength_um * 1e-3)
    z0 = float(log.position[k][2]) + distance
    analytic = w0 * np.sqrt(1.0 + ((z - z0) / z_r) ** 2)
    assert radii[segment] == pytest.approx(analytic, rel=1e-6)
    assert float(z[np.argmin(radii[segment])]) == pytest.approx(16.55, abs=0.2)  # 근축 초점 z ≈ 16.55
    assert item.tail_mm == 0.0 and points[-1] == pytest.approx((0.0, 0.0, v110.Z_DETECTOR))


@pytest.mark.slow
def test_escape_tails_reach_the_scene_bounds_and_grow_when_a_part_moves():
    """AC-7c: S-D 이탈 튜브·이탈 광선 끝 = 경계 상자 (±1e-6), 렌즈를 +z로 옮기면 늘어난다."""
    from zmx_optics3d.analysis.beam_display import display_bounds
    from zmx_optics3d.analysis.beam_paths import escape_length_for

    scene = v110.s_d()
    ends = []
    packed = None
    for lens_z in (0.0, 10.0):
        scene.set_pose("lens", Pose.from_euler_xyz(translation=(0.0, 0.0, lens_z)))
        packed, display = _display(scene, v110.packed_of(scene, previous=packed))
        (group,) = display.groups()
        (item,) = group.items
        lo, hi = display_bounds(packed, scene)
        tube = beam_tube(item.log, tail_mm=item.tail_mm)
        assert tube.bounds[5] == pytest.approx(hi[2], abs=1e-6)
        rays = RayBatch.from_scene(scene, packed)
        log = trace(packed, rays, split_policy="main_only")
        lines = ray_polylines(log, max_rays=1000, escape_fn=lambda p, d: escape_length_for((lo, hi), p, d))
        assert float(lines.points[:, 2].max()) == pytest.approx(hi[2], abs=1e-6)
        ends.append(hi[2])
    assert ends[1] > ends[0]


@pytest.mark.slow
def test_beam_groups_get_one_actor_per_branch_with_palette_colour_and_power_opacity():
    """AC-7b: S-B 가지 2 → 액터 2(색 = 팔레트 0, 불투명도 = 식). 레이저 둘 → 묶음 색 0·1."""
    from zmx_optics3d.viz.viewport3d import LASER_PALETTE

    plotter = pv.Plotter(off_screen=True, window_size=(300, 200))
    try:
        view = SceneView(plotter)
        _, display = _display(v110.s_b())
        groups = display.groups()
        view.set_beam_groups(groups)
        assert len(view.branch_actors) == 2 and view.actors[2] == view.branch_actors
        expected = sorted(item.opacity for item in groups[0].items)
        assert sorted(actor.prop.opacity for actor in view.branch_actors) == pytest.approx(expected)
        assert expected == pytest.approx([0.35 * 0.5 * 0.932001201, 0.175 + 0.15], abs=1e-6)  # T(0.466) · 기준 R(0.5)
        assert {_hex(actor) for actor in view.branch_actors} == {pv.Color(LASER_PALETTE[0]).hex_rgb}

        _, display = _display(v110.two_lasers())
        view.set_beam_groups(display.groups())
        assert [_hex(actor) for actor in view.branch_actors] == [pv.Color(LASER_PALETTE[i]).hex_rgb for i in (0, 1)]
        view.set_beam_groups([])
        assert view.branch_actors == ()
    finally:
        plotter.close()


@pytest.mark.slow
def test_rays_are_coloured_per_source_and_capped_globally():
    """AC-8·AC-9: 광선 액터는 광원마다 팔레트 색, 표시 상한은 전체 광선에 먼저 — 상한 100이면 n_cells 합 ≤ 100."""
    from zmx_optics3d.viz.viewport3d import LASER_PALETTE, RAY_COLOR

    scene = v110.two_lasers()
    packed, display = _display(scene)
    rays = RayBatch.from_scene(scene, packed)
    log = trace(packed, rays, split_policy="main_only")
    plotter = pv.Plotter(off_screen=True, window_size=(300, 200))
    try:
        view = SceneView(plotter)
        view.set_rays(log, source_of_ray=display.source_of_ray(log, rays))
        assert [_hex(actor) for actor in view.ray_actors] == [pv.Color(LASER_PALETTE[i]).hex_rgb for i in (0, 1)]
        assert len(rays) == 434  # 광원마다 217
        assert sum(actor.mapper.dataset.n_cells for actor in view.ray_actors) == 400  # 기본 상한은 전체에 한 번
        view.max_rays = 100
        view.set_rays(log, source_of_ray=display.source_of_ray(log, rays))
        assert sum(actor.mapper.dataset.n_cells for actor in view.ray_actors) == 100
        view.set_rays(log)  # 광원 색 없음 → 단일 RAY_COLOR 액터
        assert [_hex(actor) for actor in view.ray_actors] == [pv.Color(RAY_COLOR).hex_rgb]
        view.set_rays(None)
        assert view.ray_actors == () and view.blocked_ray_actor is None
    finally:
        plotter.close()


@pytest.mark.slow
def test_beam_width_panel_tail_follows_the_tube_rule(b1):
    """CP-1 LOW-8: `tail_mm`을 주면 패널 꼬리가 정확히 그 길이(0이면 꼬리 없음), None이면 v1.0 규칙(≥ 20 mm)."""
    _, packed, _, _ = b1
    beamlog = beam_replay(packed, (0.0, 0.0, -10.0), (0.0, 0.0, 1.0), BEAM_PATH, GaussianBeam(2.0))
    path = float(np.sum(np.linalg.norm(np.diff(beamlog.position, axis=0), axis=1)))

    def end(**kwargs):
        return float(beam_width_panel(beamlog, **kwargs).axes[0].lines[0].get_xdata().max())

    assert end(tail_mm=0.0) == pytest.approx(path, abs=1e-9)
    assert end(tail_mm=12.0) == pytest.approx(path + 12.0, abs=1e-9)
    assert end() >= path + 20.0


def test_laser_palette_is_distinct_from_the_blocked_ray_colour():
    """최종 리뷰 L5: 팔레트 6색은 서로 다르고, 차단 광선 보라(BLOCKED_RAY_COLOR)와 RGB 거리 80 이상 떨어져 있다."""
    from zmx_optics3d.viz.viewport3d import BLOCKED_RAY_COLOR, LASER_PALETTE

    def rgb(color):
        return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)

    assert len(set(LASER_PALETTE)) == 6
    assert min(float(np.linalg.norm(rgb(c) - rgb(BLOCKED_RAY_COLOR))) for c in LASER_PALETTE) > 80.0
