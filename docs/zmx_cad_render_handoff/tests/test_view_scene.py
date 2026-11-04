import matplotlib.image as mpimg
import pytest

from zmx_optics3d.tools.benchmarks import KEYS
from zmx_optics3d.tools.view_scene import main, render_benchmark

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.mark.slow
def test_view_scene_renders_all_benchmark_scenes(tmp_path, data_dir):
    paths = [render_benchmark(key, tmp_path, data_dir / "zmx") for key in KEYS]
    assert [path.name for path in paths] == [f"{key}.png" for key in KEYS]
    for path in paths:
        assert path.read_bytes()[:8] == PNG_SIGNATURE
        assert mpimg.imread(path).std() > 0.01  # 빈 화면이 아니다


@pytest.mark.slow
def test_view_scene_command_line(tmp_path, data_dir):
    outputs = main(["--benchmark", "B4", "--out-dir", str(tmp_path), "--zmx-dir", str(data_dir / "zmx")])
    assert [path.name for path in outputs] == ["B4.png"] and outputs[0].exists()


def _cw_scene_json(tmp_path, diameter):
    import v110_fixtures as fx

    from zmx_optics3d.io.scene_io import save_scene

    path = tmp_path / f"cw_{diameter:g}.json"
    save_scene(fx.s_a(diameter), path)
    return path


@pytest.mark.slow
def test_render_draws_cw_tubes_with_a_fixed_camera(tmp_path):
    """v1.1 §3.8: CW 씬 → BeamDisplay 튜브(가지 ≥ 1), 고정 카메라는 튜브를 뺀 씬 경계라 빔 지름이 달라도 같다."""
    from zmx_optics3d.io.scene_io import load_scene
    from zmx_optics3d.tools.benchmarks import Benchmark, trace_benchmark
    from zmx_optics3d.tools.view_scene import render

    infos = []
    for diameter in (2.0, 12.0):
        path = _cw_scene_json(tmp_path, diameter)
        scene, coatings = load_scene(path)
        packed, rays, log = trace_benchmark(Benchmark(path.stem, str(path), scene, {}, coatings))
        info = render(scene, packed, log, tmp_path / f"{path.stem}.png", camera="iso", rays=rays, window_size=(400, 300))
        assert info.group_count == 1 and info.branch_count >= 1
        assert info.path.read_bytes()[:8] == PNG_SIGNATURE
        infos.append(info)
    assert infos[0].camera == infos[1].camera

    outputs = main(["--scene", str(_cw_scene_json(tmp_path, 2.0)), "--out", str(tmp_path / "cli.png"), "--camera", "iso"])
    assert outputs == [tmp_path / "cli.png"] and outputs[0].is_file()


@pytest.mark.slow
def test_benchmark_renders_have_no_tubes(tmp_path, data_dir):
    """평행광 벤치마크(CollimatedBeam)는 튜브 대상이 아니다 — 튜브 0개."""
    from zmx_optics3d.tools.benchmarks import build_benchmark, trace_benchmark
    from zmx_optics3d.tools.view_scene import render

    benchmark = build_benchmark("B1", data_dir / "zmx")
    packed, rays, log = trace_benchmark(benchmark)
    info = render(benchmark.scene, packed, log, tmp_path / "b1.png", rays=rays, window_size=(400, 300))
    assert (info.group_count, info.branch_count, info.camera) == (0, 0, None)


@pytest.mark.slow
@pytest.mark.parametrize("policy", ["split", "main_only"])
def test_scene_split_policy_controls_back_reflected_rays(tmp_path, policy):
    """`--split-policy`: main_only(앱 창과 같음)이면 광선·튜브가 광원(z = −10) 뒤로 그려지지 않는다. split(기본)이면 렌즈의
    Fresnel 역반사가 이탈 광선으로 광원 뒤 경계 상자까지 그려진다."""
    import v110_fixtures as fx

    from zmx_optics3d.analysis.beam_display import BeamDisplay, display_bounds
    from zmx_optics3d.analysis.beam_paths import escape_length_for
    from zmx_optics3d.io.scene_io import load_scene
    from zmx_optics3d.tools.benchmarks import Benchmark, trace_benchmark
    from zmx_optics3d.viz.viewport3d import beam_centreline, ray_polylines

    path = _cw_scene_json(tmp_path, 2.0)
    outputs = main(["--scene", str(path), "--out", str(tmp_path / f"{policy}.png"), "--camera", "iso", "--split-policy", policy])
    assert outputs == [tmp_path / f"{policy}.png"] and outputs[0].is_file()

    scene, coatings = load_scene(path)  # main()과 같은 추적
    packed, _, log = trace_benchmark(Benchmark(path.stem, str(path), scene, {"split_policy": policy}, coatings))
    bounds = display_bounds(packed, scene)
    lines = ray_polylines(log, max_rays=10**6, escape_fn=lambda p, d: escape_length_for(bounds, p, d))
    display = BeamDisplay()
    display.rediscover(packed, scene)
    display.replay(packed, scene)
    tubes = [beam_centreline(item.log, tail_mm=item.tail_mm)[0] for group in display.groups() for item in group.items]
    assert tubes and min(float(points[:, 2].min()) for points in tubes) >= fx.Z_SOURCE - 1e-6
    lowest = float(lines.points[:, 2].min())
    if policy == "main_only":
        assert lowest >= fx.Z_SOURCE - 1e-6
    else:
        assert lowest == pytest.approx(bounds[0][2], abs=1e-6)  # 역반사가 광원 뒤 경계 상자까지
