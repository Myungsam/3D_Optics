"""거친 메시 먼저 → 정밀 메시로 바꿔 끼우기 (v0.18 AC-M1·AC-M2·AC-M3).

메시 자식은 진짜(`app/mesh_child.py`)이거나 대역(`tests/mesh_child_double.py` — 정밀 단계를 sentinel로 붙잡는다)이다.
STEP·ZMX는 모두 합성(OCP로 쓴 상자·렌즈, `lens_steps`의 32-299 모양)이다.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import lens_steps as L
from test_app import box_shape, placement_window
from test_background_import import child_double, children_gone  # noqa: F401  (대역 픽스처)
from test_mount_seat import write_step
from zmx_optics3d.app.placement import PartFiles
from zmx_optics3d.geometry.pose import Pose

E = L.EDMUND_32299
LENS = "SYN32299"
TIMEOUT_MS = 120_000


def lens_files(folder: Path, name: str = LENS) -> PartFiles:
    folder.mkdir(parents=True, exist_ok=True)
    zmx = folder / f"{name}.zmx"
    zmx.write_text(L.zmx_text(E["radii"], E["thicknesses"], E["glasses"], E["diam"], E["rim"], name=name), encoding="utf-8")
    return PartFiles(zmx, L.write_step(L.lens(E["radii"], E["thicknesses"], E["rim"]), folder / f"{name}.stp"), None)


def plate_files(folder: Path, name: str = "PLATE", lo=(-20, -20, 40), hi=(20, 20, 45)) -> PartFiles:
    folder.mkdir(parents=True, exist_ok=True)
    return PartFiles(None, write_step(box_shape(lo, hi), folder / f"{name}.step"), None)


def imported(qtbot, window, files, point=(0.0, 0.0, 0.0)):
    window.import_parts_in_background([files], np.asarray(point, dtype=float), [])
    qtbot.waitUntil(lambda: not window.pending_imports, timeout=TIMEOUT_MS)
    return window.last_import


def wait_fine(qtbot, window):
    qtbot.waitUntil(lambda: not window.coarse_items and not window.refines, timeout=TIMEOUT_MS)


def leftovers(window):
    cache = Path(window.settings.mesh_cache_dir)
    return sorted(p.name for p in cache.iterdir() if p.name.endswith((".tmp.npz", ".go", ".pid"))) if cache.is_dir() else []


def all_children_gone(window):
    """띄운 자식이 모두 끝났다 — 실행기(`Popen`)와, 자식이 `<token>.pid`에 적은 실제 인터프리터 둘 다(AC-M2(h))."""
    return children_gone(window.mesh_children)


def test_coarse_part_is_placed_selectable_and_movable_before_the_fine_mesh(qtbot, tmp_path, ocp, child_double):
    """AC-M1(a) (기본 게이트, 대역 자식): 정밀 단계가 붙잡혀 있는 동안 부품은 이미 씬에 있고 선택되어 있으며, 드래그와 수치 입력으로
    옮겨진다. 놓아 주면 바꿔 끼우고 자세·선택은 그대로다. (기즈모는 뷰포트가 있는 gui 시험 `test_swap_*`가 본다.)"""
    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        imported(qtbot, window, plate_files(window.settings.library_path / "PLATE"))
        assert window.coarse_items == {"PLATE": window.coarse_items["PLATE"]} and window.refines
        assert window.scene.item("PLATE").component.body.lod == "coarse" and window.selected_item() == "PLATE"
        assert window.mesh_children.alive(window.coarse_items["PLATE"])  # 대역이 정밀 단계를 붙잡고 있다
        window.drag_item("PLATE", Pose.from_euler_xyz(translation=(5.0, 0.0, 0.0)))
        window.release_item("PLATE")
        assert window.scene.item("PLATE").pose.translation[0] == pytest.approx(5.0, abs=1e-9)
        window.pose_boxes["ty"].setValue(7.0)  # 수치 입력(on_pose_edited → place_typed)
        pose = window.scene.item("PLATE").pose
        assert pose.translation[1] == pytest.approx(7.0, abs=1e-9)
        assert "PLATE" in window.refine_label.text() and not window.refine_cancel_button.isHidden()

        child_double.release()
        wait_fine(qtbot, window)
        assert window.scene.item("PLATE").component.body.lod == "fine" and window.selected_item() == "PLATE"
        assert np.array_equal(window.scene.item("PLATE").pose.matrix(), pose.matrix())
        assert window.refine_cancel_button.isHidden() and all_children_gone(window)
    finally:
        window.close()


@pytest.mark.gui
def test_coarse_placement_comes_before_the_refine_result_with_the_real_child(qtbot, tmp_path, ocp, monkeypatch):
    """AC-M1(b): 진짜 단계 자식 — 거친 몸체로 놓기가 정밀 결과보다 먼저 기록된다(시간 경쟁 없이 순서만 본다). 정밀 단계가 몇 초
    걸리는 큰 토러스를 쓴다 — 아주 작은 부품은 부모가 거친 캐시를 보기 전에 자식이 끝나 v0.17 길(전체 캐시)로 들어온다."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus

    window = placement_window(qtbot, tmp_path, viewport=False)
    events = []
    register, swap = window._register_coarse, window.swap_refined
    monkeypatch.setattr(window, "_register_coarse", lambda name, prepared: (
        events.append(("coarse", window.scene.item(name).component.body.lod)), register(name, prepared))[1])
    monkeypatch.setattr(window, "swap_refined", lambda refined: (events.append(("refine", refined.body.lod)), swap(refined))[1])
    try:
        folder = window.settings.library_path / "TORUS"
        folder.mkdir(parents=True)
        imported(qtbot, window, PartFiles(None, write_step(BRepPrimAPI_MakeTorus(100.0, 20.0).Shape(), folder / "TORUS.step"), None))
        wait_fine(qtbot, window)
        assert events == [("coarse", "coarse"), ("refine", "fine")]
        assert window.mesh_children.spawned[0].args[3] == "--staged" and all_children_gone(window)
    finally:
        window.close()


@pytest.mark.gui
def test_swap_keeps_pose_selection_gizmo_and_edits_and_equals_the_sync_add_part(qtbot, tmp_path, ocp, child_double):
    """AC-M2(a)(b): 바꾼 뒤 lod·액터 메시(정밀 PolyData)·자세·선택·기즈모, 거친 동안 단 코팅·검출면 표시가 남고, 부품은
    동기 `add_part`와 같다(면, 흡수 ε, step_transform 1e-9, 교차검증, 정밀 간섭 몸체, 합성 광선 추적 EventLog)."""
    from zmx_optics3d.materials.coatings import ideal_ar
    from zmx_optics3d.scene.compile import compile_scene
    from zmx_optics3d.scene.component import INTERACT_DETECT_TRANSMIT
    from zmx_optics3d.sources.laser_cw import CollimatedBeam
    from zmx_optics3d.trace.rays import RayBatch
    from zmx_optics3d.trace.traverse import trace
    from zmx_optics3d.viz.viewport3d import body_mesh_key, body_polydata

    window = placement_window(qtbot, tmp_path)
    try:
        lib = window.settings.library_path
        lens, plate = lens_files(lib / LENS), plate_files(lib / "PLATE")
        imported(qtbot, window, plate, (0.0, 0.0, 50.0))
        imported(qtbot, window, lens)
        assert set(window.coarse_items) == {"PLATE", LENS} and window.provisional_alignment == {LENS}
        window.coatings["AR"] = ideal_ar("AR")
        component = window.scene.item(LENS).component.with_coatings({"S1": "AR"})
        faces = tuple(replace(f, interaction=INTERACT_DETECT_TRANSMIT) if f.name == "S3" else f for f in component.faces)
        window.scene.replace_component(LENS, replace(component, faces=faces))  # 거친 동안 고친 것
        window.select_item(LENS)
        before = window.scene.item(LENS).pose.matrix()

        child_double.release()
        wait_fine(qtbot, window)
        lens_item, plate_item = window.scene.item(LENS), window.scene.item("PLATE")
        assert lens_item.component.body.lod == plate_item.component.body.lod == "fine"
        assert np.array_equal(lens_item.pose.matrix(), before) and window.selected_item() == LENS and window.gizmo.name == LENS
        assert lens_item.component.face("S1").coating == "AR" and lens_item.component.face("S3").interaction == INTERACT_DETECT_TRANSMIT
        actor = window.view.body_actor("PLATE")
        assert np.array_equal(np.asarray(actor.mapper.dataset.points), np.asarray(body_polydata(plate_item.component.body).points))
        assert not [key for key in window.view._body_meshes if key[2] == "coarse"]
        assert body_mesh_key(plate_item.component.body)[2] == "fine" and not window.provisional_alignment

        (tmp_path / "ref").mkdir()
        reference = placement_window(qtbot, tmp_path / "ref", viewport=False)
        try:
            for files, item in ((plate, plate_item), (lens, lens_item)):  # 씬 순서(면 번호)를 같게
                reference.add_part(files.zmx or files.step)
                reference.scene.set_pose(item.name, item.pose)
            ref_lens, ref_plate = reference.scene.item(LENS).component, reference.scene.item("PLATE").component
            ref_lens = replace(ref_lens.with_coatings({"S1": "AR"}),
                               faces=tuple(replace(f, interaction=INTERACT_DETECT_TRANSMIT) if f.name == "S3" else f for f in
                                           ref_lens.with_coatings({"S1": "AR"}).faces))
            reference.scene.replace_component(LENS, ref_lens)
            assert np.allclose(lens_item.component.spec["step_transform"], ref_lens.spec["step_transform"], atol=1e-9)
            assert {k: v for k, v in lens_item.component.spec.items() if k != "step_transform"} == \
                {k: v for k, v in ref_lens.spec.items() if k != "step_transform"}
            assert plate_item.component.spec == ref_plate.spec
            assert [repr(f) for f in plate_item.component.faces] == [repr(f) for f in ref_plate.faces]
            assert plate_item.component.faces[0].face.chord_tolerance == ref_plate.faces[0].face.chord_tolerance  # 흡수 ε = 정밀 δ
            assert window.cross_checks[LENS].status == reference.cross_checks[LENS].status
            assert [d.delta for d in window.cross_checks[LENS].deltas] == pytest.approx([d.delta for d in reference.cross_checks[LENS].deltas],
                                                                                       abs=1e-9)
            assert window.placement._bodies["PLATE"][1].fine is not None  # 정밀 간섭 몸체(놓을 때 재검사)
            logs = []
            for scene in (window.scene, reference.scene):
                scene.add_source("beam", CollimatedBeam(8.0, 0.6328, rings=6), Pose.from_euler_xyz(translation=(0.0, 0.0, -20.0)))
                packed = compile_scene(scene, scene.wavelengths(), window.catalog, None, window.coatings)
                logs.append(trace(packed, RayBatch.from_scene(scene, packed)))
            for key in ("event_type", "face_id", "pos", "direction"):
                assert np.array_equal(logs[0].rows[key], logs[1].rows[key]), key
        finally:
            reference.close()
    finally:
        window.close()


@pytest.mark.gui
def test_cancel_refine_keeps_the_coarse_part_and_refine_again_uses_one_fine_only_child(qtbot, tmp_path, ocp, child_double):
    """AC-M2(d)(j): "정밀 메시 취소" → 자식은 죽고 거친 몸체·거친 캐시는 남고 임시·stderr 파일은 없다. 다시 가져오면 기다리지 않고
    캐시의 거친 몸체가 놓인다. "정밀 메시 다시 만들기"는 거친 항목에만 켜지고, 누르면 `--fine-only` 자식 하나 → 바꿔 끼우기(자세·선택 유지).
    두 번 빨리 눌러도 자식 하나, 차례를 기다리거나 도는 동안은 꺼진다."""
    from zmx_optics3d.app.main_window import REFINE_ACTION
    from zmx_optics3d.io.step_reader import coarse_cache_file, mesh_settings_from

    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        files = plate_files(window.settings.library_path / "PLATE")
        imported(qtbot, window, files)
        key = window.coarse_items["PLATE"]
        assert window.refine_action_state("PLATE") == (False, "정밀 메시를 만드는 중입니다")
        child = window.mesh_children.child(key)
        window.cancel_refine()
        qtbot.waitUntil(lambda: not window.refines, timeout=TIMEOUT_MS)
        assert all_children_gone(window) and not child.stderr_path.exists() and not leftovers(window)
        assert window.scene.item("PLATE").component.body.lod == "coarse" and "PLATE" in window.coarse_items
        assert coarse_cache_file(window.settings.mesh_cache_dir, key[0], mesh_settings_from(window.settings.mesh)).is_file()
        spawned = len(window.mesh_children.spawned)
        imported(qtbot, window, files, (100.0, 0.0, 0.0))  # 캐시의 거친 몸체 — 자식 없이 놓이고 정밀 작업이 --fine-only를 띄운다
        assert window.scene.item("PLATE#2").component.body is window.scene.item("PLATE").component.body
        qtbot.waitUntil(lambda: len(window.mesh_children.spawned) == spawned + 1, timeout=TIMEOUT_MS)
        assert window.mesh_children.spawned[-1].args[3] == "--fine-only"
        window.cancel_refine()
        qtbot.waitUntil(lambda: not window.refines, timeout=TIMEOUT_MS)

        menu = window.part_context_menu("PLATE")
        action, spec_action = menu.actions()  # v0.19: "광학 사양…"이 뒤에 붙는다
        assert action.text() == REFINE_ACTION and action.isEnabled() and spec_action.text() == "광학 사양…"
        spawned = len(window.mesh_children.spawned)
        window.select_item("PLATE")
        pose = window.scene.item("PLATE").pose.matrix()
        action.trigger()
        window.refine_again("PLATE")  # 두 번 빨리 — 이미 작업이 있다
        assert not window.part_context_menu("PLATE").actions()[0].isEnabled()
        qtbot.waitUntil(lambda: len(window.mesh_children.spawned) == spawned + 1, timeout=TIMEOUT_MS)
        child_double.release()
        wait_fine(qtbot, window)
        assert len(window.mesh_children.spawned) == spawned + 1 and window.mesh_children.spawned[-1].args[3] == "--fine-only"
        assert np.array_equal(window.scene.item("PLATE").pose.matrix(), pose) and window.selected_item() == "PLATE"
        assert window.scene.item("PLATE#2").component.body.lod == "fine"  # 같은 키의 다른 항목도 바뀐다
        enabled, reason = window.refine_action_state("PLATE")
        assert not enabled and reason == "정밀 메시입니다"
    finally:
        window.close()


@pytest.mark.gui
def test_refine_queued_behind_another_key_disables_refine_again(qtbot, tmp_path, ocp, child_double):
    """AC-M2(j): 다른 키가 정밀 차례를 쥐고 있어 자기 자식이 차례를 기다리는 동안 "다시 만들기"는 꺼져 있다."""
    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        lib = window.settings.library_path
        imported(qtbot, window, plate_files(lib / "A", "A"))
        imported(qtbot, window, plate_files(lib / "B", "B", (40, 40, 0), (50, 50, 5)), (100.0, 0.0, 0.0))
        assert window.mesh_children.fine_state(window.coarse_items["B"]) == "queued"
        assert window.refine_action_state("B")[0] is False
        child_double.release()
        wait_fine(qtbot, window)
    finally:
        window.close()


@pytest.mark.gui
def test_two_imports_of_one_step_share_one_child_and_both_swap(qtbot, tmp_path, ocp, child_double):
    """AC-M2(f): 같은 STEP의 따로 낸 두 가져오기 — 자식 하나·거친 몸체 하나, 둘 다 바뀐다. 첫 가져오기를 취소해도 자식은 산다."""
    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        files = plate_files(window.settings.library_path / "PLATE")
        first = window.import_parts_in_background([files], np.zeros(3), [])
        assert window.imports.runner.wait_idle(60.0)
        second = window.import_parts_in_background([files], np.array([100.0, 0.0, 0.0]), [])
        assert window.imports.runner.wait_idle(60.0)
        window.imports.cancel(first)  # 결과가 큐에 있는 동안 취소 — 그 결과는 버려진다
        qtbot.waitUntil(lambda: not window.pending_imports, timeout=TIMEOUT_MS)
        assert len(window.mesh_children.spawned) == 1 and window.mesh_children.alive(window.coarse_items["PLATE"])
        assert [i.name for i in window.scene.items()] == ["PLATE"] and second == window.last_import.job_id
        imported(qtbot, window, files, (0.0, 100.0, 0.0))
        assert window.scene.item("PLATE#2").component.body is window.scene.item("PLATE").component.body  # 하나뿐인 거친 몸체
        assert len(window.mesh_children.spawned) == 1
        child_double.release()
        wait_fine(qtbot, window)
        assert {window.scene.item(n).component.body.lod for n in ("PLATE", "PLATE#2")} == {"fine"}
    finally:
        window.close()


@pytest.mark.gui
def test_fine_failure_keeps_the_coarse_part(qtbot, tmp_path, ocp, child_double, monkeypatch):
    """AC-M2(g): 정밀 단계 실패 → "정밀 메시 실패 — 거친 메시 유지", 부품은 거친 메시로 남는다."""
    from mesh_child_double import FAIL_MESSAGE

    from zmx_optics3d.app.main_window import REFINE_FAILED_MESSAGE

    monkeypatch.setenv("ZMX_DOUBLE_FAIL", "1")
    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        imported(qtbot, window, plate_files(window.settings.library_path / "PLATE"))
        child_double.release()
        qtbot.waitUntil(lambda: not window.refines, timeout=TIMEOUT_MS)
        assert REFINE_FAILED_MESSAGE in window.notice.text() and FAIL_MESSAGE in window.notice.text()
        assert window.scene.item("PLATE").component.body.lod == "coarse" and "PLATE" in window.coarse_items
        assert all_children_gone(window) and not leftovers(window)
    finally:
        window.close()


@pytest.mark.gui
@pytest.mark.parametrize("when", ["coarse", "fine"])
def test_replacing_the_scene_or_closing_leaves_no_child_or_file(qtbot, tmp_path, ocp, child_double, when):
    """AC-M2(e)(h): 거친 단계(자식이 정밀 차례를 기다림)·정밀 단계(정밀 작업이 자식을 기다림)에서 씬을 바꾸거나 창을 닫으면 띄운 자식이
    모두 끝나 있고 임시·stderr·go·pid 파일이 없다. 늦게 온 정밀 결과는 오류 없이 버린다. 거친 파일이 생긴 뒤 취소한 가져오기도 같다."""
    from zmx_optics3d.scene.scene import Scene

    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        lib = window.settings.library_path
        files = plate_files(lib / "PLATE")
        if when == "coarse":
            job = window.import_parts_in_background([files], np.zeros(3), [])
            assert window.imports.runner.wait_idle(60.0)  # 거친 파일까지 끝났지만 결과는 아직 꺼내지 않았다
            window.imports.cancel(job)
            window.imports.poll()
            assert all_children_gone(window) and not window.scene.items()
            imported(qtbot, window, files)
        else:
            imported(qtbot, window, files)
            qtbot.waitUntil(lambda: window.mesh_children.fine_state(window.coarse_items["PLATE"]) == "running", timeout=TIMEOUT_MS)
        stderr_files = [c.stderr_path for c in window.mesh_children._children.values()]
        window._set_scene(Scene())
        assert all_children_gone(window) and not leftovers(window) and not any(p.exists() for p in stderr_files)
        qtbot.wait(200)  # 늦게 온 정밀 작업 결과 — 지난 씬이라 버린다
        assert not window.coarse_items and not window.refines and not window.scene.items()

        imported(qtbot, window, plate_files(lib / "OTHER", "OTHER"))
        window.close()
        assert all_children_gone(window) and not leftovers(window)
    finally:
        window.close()


@pytest.mark.gui
def test_refine_during_a_drag_is_applied_after_release_at_the_released_pose(qtbot, tmp_path, ocp, child_double):
    """AC-M2(i): 드래그 중에 정밀 결과가 오면 놓은 뒤에 놓은 자세로 바꿔 끼운다."""
    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        imported(qtbot, window, plate_files(window.settings.library_path / "PLATE"))
        window.drag_item("PLATE", Pose.from_euler_xyz(translation=(3.0, 0.0, 0.0)))
        child_double.release()
        qtbot.waitUntil(lambda: not window.refines, timeout=TIMEOUT_MS)
        assert "PLATE" in window.deferred_swaps and window.scene.item("PLATE").component.body.lod == "coarse"
        window.drag_item("PLATE", Pose.from_euler_xyz(translation=(6.0, 0.0, 0.0)))
        window.release_item("PLATE")
        item = window.scene.item("PLATE")
        assert item.component.body.lod == "fine" and item.pose.translation[0] == pytest.approx(6.0, abs=1e-9)
        assert not window.deferred_swaps and not window.coarse_items
    finally:
        window.close()


@pytest.mark.gui
def test_coarse_phase_contract_blocks_analyses_labels_traces_and_guards_saving(qtbot, tmp_path, ocp, child_double):
    """AC-M3: 거친 메시가 있으면 공차·배분·보정·추천·라이브러리 사양·조합 비교는 작업 없이 알리고, 추적 결과·경고에 "(거친 메시: …)"
    (차단 비율 값에도). STEP만인 거친 부품은 저장되고(바꾼 뒤와 같은 바이트), ZMX+STEP이 거친 동안은 저장하지 않는다."""
    from zmx_optics3d.app.panels import COARSE_TAG, WARN_COARSE
    from zmx_optics3d.sources.laser_cw import CollimatedBeam

    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        lib = window.settings.library_path
        imported(qtbot, window, plate_files(lib / "PLATE", lo=(-20, -20, 40), hi=(0, 20, 45)))
        window.scene.add_source("beam", CollimatedBeam(10.0, 0.6328, rings=6), Pose.identity())
        coarse_save = tmp_path / "coarse.json"
        assert window.save_scene_as(coarse_save)  # STEP만: 거친 동안에도 저장
        for run in (window.run_tolerance_analysis, window.run_tolerance_allocation, window.run_tolerance_compensation,
                    window.run_compensator_recommendation, lambda: window.compare_lasers([])):
            assert run() is None and "거친 메시 부품이 있어 정밀 메시 완료 후 다시 실행하세요: PLATE" in window.notice.text()
        assert window.build_tolerance_spec_from_library() == []
        assert window.tolerance_job is window.allocation_job is window.compensation_job is window.recommend_job is window.combo_job is None
        with qtbot.waitSignal(window.worker.finished, timeout=60_000):
            window.retrace()
        assert window.results.coarse_label.text() == "(거친 메시: PLATE)" and window.results.coarse_label.isVisibleTo(window.results)
        assert window.results.blocked_table.topLevelItem(0).text(1).endswith(COARSE_TAG)
        assert [e for e in window.warning_panel.entries if e.kind == WARN_COARSE]

        imported(qtbot, window, lens_files(lib / LENS), (0.0, 0.0, 100.0))
        assert not window.save_scene_as(tmp_path / "refused.json") and not (tmp_path / "refused.json").exists()
        assert window.notice.text() == f"정밀 메시 대기 중 — 정렬이 끝난 뒤 저장하세요: {LENS}"

        child_double.release()
        wait_fine(qtbot, window)
        with qtbot.waitSignal(window.worker.finished, timeout=60_000):
            window.retrace()
        assert not window.results.coarse_label.isVisibleTo(window.results)
        assert not window.results.blocked_table.topLevelItem(0).text(1).endswith(COARSE_TAG)
        assert not [e for e in window.warning_panel.entries if e.kind == WARN_COARSE]
        assert window.save_scene_as(tmp_path / "fine.json")
        saved = json.loads((tmp_path / "fine.json").read_text(encoding="utf-8"))
        (tmp_path / "ref").mkdir()
        reference = placement_window(qtbot, tmp_path / "ref", viewport=False)
        try:
            reference.add_part(lib / LENS / f"{LENS}.zmx")
            lens_entry = next(i for i in saved["items"] if i["name"] == LENS)
            assert np.allclose(lens_entry["step_transform"], reference.scene.item(LENS).component.spec["step_transform"], atol=1e-9)
        finally:
            reference.close()
        coarse_items = json.loads(coarse_save.read_text(encoding="utf-8"))["items"]
        assert coarse_items == [i for i in saved["items"] if i["name"] == "PLATE"]  # STEP만인 부품: 바꾸기 전후 같은 저장 내용
    finally:
        window.close()


@pytest.mark.gui
def test_coarse_alignment_failure_hides_the_step_until_the_swap_aligns_it(qtbot, tmp_path, ocp, child_double, monkeypatch):
    """AC-M3 (합성): 거친 몸체로 정렬하지 못하면(v0.17이면 항등) STEP을 숨기고 "(정렬 대기)", 바꿀 때 정밀 몸체로 정렬해 붙인다.
    해석 곡면 렌즈는 삼각형 48개 거친 메시로도 정렬된다(step 0 탐침) — 그래서 거친 몸체에서만 실패하도록 정렬 함수를 바꾼다."""
    from zmx_optics3d.app import placement

    real = placement.optical_step_transform

    def coarse_fails(body, rx, tolerances=None, part=None):
        transform, result, notes = real(body, rx, tolerances, part)
        return (np.eye(4), result, [placement.ALIGN_FAILED_NOTE]) if body.lod == "coarse" else (transform, result, notes)

    monkeypatch.setattr(placement, "optical_step_transform", coarse_fails)
    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        imported(qtbot, window, lens_files(window.settings.library_path / LENS))
        item = window.scene.item(LENS)
        assert item.component.body is None and "step_transform" not in item.component.spec and LENS in window.alignment_waiting
        row = next(window.tree.topLevelItem(r) for r in range(window.tree.topLevelItemCount()) if window.tree.topLevelItem(r).text(0) == LENS)
        assert row.text(1).endswith("(정렬 대기)")
        assert window.placement.has_body(LENS)  # 간섭은 ZMX 렌즈 몸체로
        child_double.release()
        wait_fine(qtbot, window)
        item = window.scene.item(LENS)
        assert item.component.body is not None and item.component.body.lod == "fine" and "step_transform" in item.component.spec
        assert not window.alignment_waiting and window.cross_checks[LENS].status == "ok"
    finally:
        window.close()


def _coarse_ring_and_lens(qtbot, tmp_path, bore_d=26.4):
    """거친 링 마운트(대역 자식이 정밀 단계를 붙잡음) + 근처에 놓은 AC254-100(c = 1.0 mm → 확인이 필요한 스냅 제안)."""
    from test_app import library_part, ring_mount_shape
    from zmx_optics3d.tools.benchmarks import build_benchmark

    data = Path(__file__).parent / "data" / "zmx"
    window = placement_window(qtbot, tmp_path, viewport=False, catalog=build_benchmark("B6", data).catalog)
    ring = library_part(window.settings, "thorlabs/Optomechanics/Lens_Mounts/RING", ring_mount_shape(bore_d))
    imported(qtbot, window, PartFiles(None, ring, None), (0.0, 0.0, 5.0))
    assert window.scene.item("RING").component.body.lod == "coarse"
    lens = library_part(window.settings, "thorlabs/Optics/Achromats/AC254-100-A", source=data / "AC254-100-A-Zemax(ZMX).zmx")
    outcome = window.add_part(lens, point=(0.0, 0.0, 12.0), segments=[])
    return window, outcome.name


@pytest.mark.gui
def test_refine_is_deferred_while_a_pending_snap_offer_involves_the_item(qtbot, tmp_path, ocp, child_double):
    """AC-M2(i): 대기 스냅 제안이 거친 마운트를 가리키는 동안 정밀 결과는 미뤄지고, 제안을 확인하면(스냅) 바꿔 끼우고 구속을 다시 적용한다."""
    window, lens = _coarse_ring_and_lens(qtbot, tmp_path)
    try:
        offer = window.placement.pending
        assert offer is not None and offer.mount == "RING" and offer.lens == lens
        child_double.release()
        qtbot.waitUntil(lambda: not window.refines, timeout=TIMEOUT_MS)
        assert "RING" in window.deferred_swaps and window.scene.item("RING").component.body.lod == "coarse"
        constraint = window.confirm_snap()
        assert constraint is not None and window.scene.constraints == [constraint]
        assert window.scene.item("RING").component.body.lod == "fine" and not window.deferred_swaps
        expected = window.placement.assembly.child_pose(constraint)  # 정밀 몸체로 다시 적용한 자세
        assert np.allclose(window.scene.item(lens).pose.matrix(), expected.matrix(), atol=1e-9)
    finally:
        window.close()


@pytest.mark.gui
def test_refine_is_deferred_while_a_face_click_targets_the_item(qtbot, tmp_path, ocp, child_double):
    """AC-M2(i): 면 클릭 보정이 거친 마운트를 대상으로 하는 동안 정밀 결과는 미뤄지고, 면을 클릭해 보정이 끝나면 바꿔 끼운다."""
    from zmx_optics3d.scene.mechanical import find_seat_candidates

    window, lens = _coarse_ring_and_lens(qtbot, tmp_path)
    try:
        window.placement.dismiss_snap()
        assert window.start_face_click(lens, "RING") and window.face_click_target == (lens, "RING")
        child_double.release()
        qtbot.waitUntil(lambda: not window.refines, timeout=TIMEOUT_MS)
        assert "RING" in window.deferred_swaps and window.scene.item("RING").component.body.lod == "coarse"
        body = window.scene.item("RING").component.body
        seat = find_seat_candidates(body, 25.4, window.settings.snap).candidates[0].seat
        triangle = int(np.flatnonzero(np.asarray(body.solids[seat.solid].tri_face) == seat.seat_face)[0])
        constraint = window.on_body_clicked("RING", seat.solid, triangle)
        assert constraint is not None and window.face_click_target is None
        assert window.scene.item("RING").component.body.lod == "fine" and not window.deferred_swaps
        assert window.scene.constraints == [constraint]
    finally:
        window.close()


@pytest.mark.gui
def test_identical_step_copies_keep_their_own_paths_after_the_swap_and_save(qtbot, tmp_path, ocp, child_double):
    """리뷰 1: 바이트가 같은 STEP 두 사본(다른 폴더)은 거친 몸체·정밀 작업을 같이 쓰지만, 바꾼 뒤와 저장한 씬에서 각 항목은 자기가
    고른 파일 경로를 그대로 가진다(ZMX+STEP 렌즈와 STEP만인 기구물 모두)."""
    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        lib = window.settings.library_path
        import shutil

        def copied(files, folder):  # STEP 쓰기는 머리에 시각을 적는다 — 같은 바이트 사본은 복사로 만든다
            folder.mkdir(parents=True)
            return PartFiles(*(None if f is None else Path(shutil.copy(f, folder / f.name)) for f in (files.zmx, files.step, files.pdf)))

        lenses = [lens_files(lib / "copy_a" / LENS)]
        lenses.append(copied(lenses[0], lib / "copy_b" / LENS))
        plates = [plate_files(lib / "copy_a" / "PLATE")]
        plates.append(copied(plates[0], lib / "copy_b" / "PLATE"))
        assert lenses[0].step.read_bytes() == lenses[1].step.read_bytes()
        for files, x in zip([*lenses, *plates], (0.0, 100.0, 200.0, 300.0)):
            imported(qtbot, window, files, (x, 0.0, 0.0))
        names = [LENS, f"{LENS}#2", "PLATE", "PLATE#2"]
        assert window.scene.item(names[0]).component.body is window.scene.item(names[1]).component.body  # 같은 거친 몸체
        child_double.release()
        wait_fine(qtbot, window)
        expected = [lenses[0].step, lenses[1].step, plates[0].step, plates[1].step]
        for name, step in zip(names, expected):
            spec = window.scene.item(name).component.spec
            assert spec["step"]["path"] == str(step) and window.scene.item(name).component.body.lod == "fine", name
        assert window.save_scene_as(tmp_path / "copies.json")
        saved = {i["name"]: i["step"]["path"] for i in json.loads((tmp_path / "copies.json").read_text(encoding="utf-8"))["items"]}
        for name, step in zip(names, expected):
            assert (tmp_path / saved[name]).resolve() == step.resolve(), name
    finally:
        window.close()


@pytest.mark.gui
def test_registry_maps_are_empty_after_the_last_swap_and_after_a_scene_switch(qtbot, tmp_path, ocp, child_double):
    """리뷰 4: 키의 마지막 거친 항목을 바꾸면 그 키의 거친 몸체·끝난 자식 기록을 놓고, 씬을 바꾸면 모두 놓는다."""
    from zmx_optics3d.scene.scene import Scene

    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        registry = window.mesh_children
        imported(qtbot, window, plate_files(window.settings.library_path / "PLATE"))
        assert registry.interned_keys and registry.recorded_keys
        child_double.release()
        wait_fine(qtbot, window)
        assert registry.interned_keys == () and registry.recorded_keys == ()

        # 두 번째 자식의 정밀 단계도 다시 붙잡는다 — 풀어 둔 채면 작은 상자의 정밀 메시가 부모가 거친 캐시를 보기 전에 끝나거나
        # (v0.17 길, 거친 몸체 없음) 단언 전에 바꿔 끼워져 기록이 비어 시험이 흔들린다(v0.19 원인 확인, 제품 코드는 그대로)
        child_double.sentinel.unlink()
        imported(qtbot, window, plate_files(window.settings.library_path / "OTHER", "OTHER", (40, 40, 0), (50, 50, 5)))
        assert registry.interned_keys and registry.recorded_keys
        window._set_scene(Scene())
        assert registry.interned_keys == () and registry.recorded_keys == () and all_children_gone(window)
    finally:
        window.close()
