"""부품 가져오기: 백그라운드 가져오기 (v0.7 M3, AC-2 · M1 리뷰 M6 이월 — v0.18에 test_catalog_panel에서 옮김)."""

import time
from pathlib import Path

import numpy as np
import pytest
from qtpy.QtCore import QTimer

from test_app import box_shape, library_part, placement_window
from test_catalog_index import singlet_zmx, write

UI_BLOCK_BOUND_S = 1.0  # 가져오는 동안 UI 이벤트 루프가 이만큼 넘게 멈추면 실패
IMPORT_TIMEOUT_MS = 180_000


def heavy_step(settings, name="TORUS1"):
    """메시 캐시에 없는 큰 토러스(정밀 삼각형 ~12만, 한 프로세스에서 삼각화 ≈ 2 s — OCP가 그동안 GIL을 쥔다)."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus

    return library_part(settings, f"thorlabs/Optomechanics/Rings/{name}", BRepPrimAPI_MakeTorus(100.0, 20.0).Shape())


class LoopWatch:
    """메인 스레드 타이머 간격 — 가장 긴 간격이 UI가 멈춘 가장 긴 시간이다."""

    def __init__(self, interval_ms=10):
        self.gaps = []
        self.last = time.perf_counter()
        self.timer = QTimer()
        self.timer.setInterval(interval_ms)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    def _tick(self):
        now = time.perf_counter()
        self.gaps.append(now - self.last)
        self.last = now

    def stop(self):
        self.timer.stop()
        return max(self.gaps, default=0.0)


@pytest.mark.gui
def test_background_import_shows_progress_and_never_blocks_the_ui(qtbot, tmp_path, ocp):
    """첫 STEP 가져오기(캐시 미스): 진행 막대·단계 문구가 뜨고, 그동안 UI 루프가 1 s 넘게 멈추지 않는다."""
    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        step = heavy_step(window.settings)
        progress = []
        window.imports.progress.connect(lambda event: progress.append(event.text))
        watch = LoopWatch()
        started = time.perf_counter()
        window.import_parts_in_background([step.parent])
        assert not window.import_progress.isHidden() and not window.import_cancel_button.isHidden()
        qtbot.waitUntil(lambda: not window.pending_imports, timeout=IMPORT_TIMEOUT_MS)
        elapsed = time.perf_counter() - started
        assert "TORUS1" in [item.name for item in window.scene.items()], window.notice.text()
        assert any("STEP 삼각화" in text for text in progress) and any("간섭 BVH" in text for text in progress), progress
        assert window.placement.has_body("TORUS1")  # 미리 만든 간섭 몸체가 가드에 들어갔다
        # v0.18: 먼저 거친 메시로 놓이고, 자식이 정밀 메시를 만들면 바꿔 끼운다 — 그동안에도 UI는 멈추지 않는다
        assert window.scene.item("TORUS1").component.body.lod == "coarse"
        qtbot.waitUntil(lambda: not window.coarse_items and not window.refines, timeout=IMPORT_TIMEOUT_MS)
        worst = watch.stop()
        assert worst < UI_BLOCK_BOUND_S, f"UI가 {worst:.2f} s 멈춤 (거친 메시 {elapsed:.1f} s, 정밀 메시까지)"
        body = window.scene.item("TORUS1").component.body
        assert body.lod == "fine" and body.mesh_meta["cache"] == "hit"  # 자식이 채운 전체 캐시로 읽었다
        print(f"background import {elapsed:.2f} s, worst UI gap {worst * 1e3:.0f} ms")
    finally:
        window.close()


@pytest.mark.gui
def test_new_scene_while_an_import_is_pending_never_receives_its_parts(qtbot, tmp_path):
    """가져오기가 끝나 결과가 폴링을 기다리는 동안 씬을 바꾼다 → 새 씬에 그 부품이 들어가지 않는다 (리뷰 M1)."""
    from zmx_optics3d.scene.scene import Scene

    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        lens = write(window.settings.library_path / "edmundoptics" / "Optics" / "Lenses" / "PCX50" / "PCX50.zmx", singlet_zmx(23.0, 0, 4.0, name="PCX50"))
        window.import_parts_in_background([lens.parent])
        assert window.imports.runner.wait_idle(60.0)  # 결과는 큐에 있고, 메인 루프를 돌리지 않았으니 아직 폴링 전
        window._set_scene(Scene())
        assert not window.pending_imports and window.import_progress.isHidden()
        window.imports.poll()
        assert list(window.scene.items()) == []
        assert not window.placement.has_body("PCX50")
    finally:
        window.close()


@pytest.mark.gui
def test_cancelled_import_leaves_the_scene_unchanged(qtbot, tmp_path, ocp):
    """삼각화 도중 "가져오기 취소" → 결과는 버려지고 씬·간섭 가드는 그대로, 진행 막대는 사라진다."""
    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        before = [item.name for item in window.scene.items()]
        step = heavy_step(window.settings, "TORUS2")
        stages = []
        window.imports.progress.connect(lambda event: stages.append(event.text))
        window.import_parts_in_background([step])
        qtbot.waitUntil(lambda: any("STEP 삼각화" in text for text in stages), timeout=60_000)
        window.import_cancel_button.click()
        qtbot.waitUntil(lambda: not window.pending_imports, timeout=60_000)
        assert window.last_import.cancelled and window.last_import.value is None
        assert [item.name for item in window.scene.items()] == before
        assert not window.placement.has_body("TORUS2")
        assert window.import_progress.isHidden()
        assert "취소" in window.notice.text()
        cache = Path(window.settings.mesh_cache_dir)
        # 자식을 죽여 전체 캐시는 없고 임시 파일도 없다(거친 캐시는 남을 수 있다 — v0.18)
        assert not [p for p in cache.glob("*.npz") if not p.name.endswith(".coarse.npz")]
        from test_background_import import children_gone

        assert children_gone(window.mesh_children)
    finally:
        window.close()


# ── v0.18 "부품 가져오기" 창과 load_part 계약 (AC-D1·AC-D2·AC-D3) ─────────────────────


def _touch(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.mark.analytic
def test_suggest_files_pairs_like_v017_and_suggests_a_pdf_only_on_the_same_stem(tmp_path):
    from zmx_optics3d.app.placement import PartFiles, PlacementError, suggest_files

    same = tmp_path / "same"
    zmx, step, pdf = _touch(same / "LA1.zmx"), _touch(same / "la1.STP"), _touch(same / "La1.pdf")
    _touch(same / "other.pdf")
    assert suggest_files(zmx) == PartFiles(zmx, step, pdf)  # 같은 이름(대소문자 무시, .stp)
    assert suggest_files(step) == PartFiles(zmx, step, pdf)
    assert suggest_files(same) == PartFiles(zmx, step, pdf, frozenset({"zmx"}))  # 폴더: 하나뿐인 ZMX(추정), STEP·PDF는 같은 이름 STEP을 따른다

    lone = tmp_path / "lone"
    zmx, step = _touch(lone / "A.zmx"), _touch(lone / "B.step")
    _touch(lone / "B.pdf")
    assert suggest_files(zmx) == PartFiles(zmx, step, None, frozenset({"step"}))  # 하나뿐인 STEP = 추정, PDF는 대체 없음
    assert suggest_files(step) == PartFiles(zmx, step, lone / "B.pdf", frozenset({"zmx"}))

    many = tmp_path / "many"
    zmx = _touch(many / "X.zmx")
    _touch(many / "a.step")
    _touch(many / "b.step")
    assert suggest_files(zmx) == PartFiles(zmx, None, None)  # 후보 여럿 → 빈 칸

    folder = tmp_path / "PCX50"
    zmx, step = _touch(folder / "PCX50.zmx"), _touch(folder / "PCX50.step")
    _touch(folder / "README.zmx")
    assert suggest_files(folder) == PartFiles(zmx, step, None)  # 폴더 이름으로 찾는다

    elsewhere = _touch(tmp_path / "far" / "PCX50.step")
    assert suggest_files(zmx, PartFiles(None, elsewhere, None)) == PartFiles(zmx, elsewhere, None)  # 빈 칸만 채운다
    with pytest.raises(PlacementError, match="CAD 형식 미지원"):
        suggest_files(_touch(tmp_path / "sw" / "SW1.sldprt"))


@pytest.mark.analytic
def test_load_part_honours_the_part_files_and_paths_never_attach_a_pdf(tmp_path, ocp):
    from test_mount_seat import write_step

    from test_app import box_shape
    from zmx_optics3d.app.placement import PartFiles, PlacementError, load_part
    from zmx_optics3d.geometry.mesh_body import MeshSettings

    folder = tmp_path / "PCX50"
    zmx = write(folder / "PCX50.zmx", singlet_zmx(23.0, 0, 4.0, name="PCX50"))
    step = write_step(box_shape((-5, -5, 0), (5, 5, 4)), folder / "PCX50.step")
    pdf = _touch(folder / "PCX50.pdf", b"%PDF-1.4 synthetic")
    kwargs = {"mesh": MeshSettings(), "cache_dir": tmp_path / "cache"}

    zmx_only = load_part(PartFiles(zmx, None, None), **kwargs)  # 비운 STEP 칸: 같은 폴더의 STEP이 있어도 ZMX만
    assert zmx_only.component.body is None and zmx_only.step is None and "step" not in zmx_only.component.spec
    by_path = load_part(zmx, **kwargs)
    assert by_path.component.body is not None and "pdf" not in by_path.component.spec  # 경로: v0.17 짝, PDF 없음
    with_pdf = load_part(PartFiles(zmx, step, pdf), **kwargs)
    assert with_pdf.component.spec["pdf"] == {"path": str(pdf)}
    assert {k: v for k, v in with_pdf.component.spec.items() if k != "pdf"} == by_path.component.spec
    (tmp_path / "far").mkdir()
    far = write_step(box_shape((0, 0, 0), (3, 3, 3)), tmp_path / "far" / "MOUNT.step")
    mech = load_part(PartFiles(None, far, pdf), **kwargs)  # 다른 폴더의 STEP도 그대로
    assert mech.component.spec == {"kind": "mechanical", "step": {"path": str(far), "sha256": mech.component.body.sha256},
                                   "pdf": {"path": str(pdf)}}
    with pytest.raises(PlacementError, match="PDF는 ZMX 또는 STEP과 함께만"):
        load_part(PartFiles(None, None, pdf), **kwargs)
    with pytest.raises(PlacementError, match="ZMX·STEP 파일이 아니다"):
        load_part(pdf, **kwargs)


@pytest.mark.gui
def test_dialog_ok_needs_zmx_or_step_and_shows_guesses_and_clears(qtbot, tmp_path):
    from zmx_optics3d.app.import_dialog import GUESSED_LABEL, PDF_ONLY_MESSAGE, PartImportDialog
    from zmx_optics3d.app.placement import PartFiles

    folder = tmp_path / "lone"
    zmx, step, pdf = _touch(folder / "A.zmx"), _touch(folder / "B.step"), _touch(folder / "A.pdf")
    dialog = PartImportDialog()
    qtbot.addWidget(dialog)
    assert not dialog.ok_button.isEnabled()
    dialog.set_slot("pdf", pdf)
    assert not dialog.ok_button.isEnabled() and PDF_ONLY_MESSAGE in dialog.message.text()
    dialog.choose("zmx", zmx)  # 빈 STEP 칸을 하나뿐인 STEP으로 채운다(추정), PDF 칸은 그대로
    assert dialog.files() == PartFiles(zmx, step, pdf, frozenset({"step"}))
    assert dialog.guess_labels["step"].text() == GUESSED_LABEL and dialog.ok_button.isEnabled()
    dialog.clear_slot("step")  # "비우기"
    assert dialog.files() == PartFiles(zmx, None, pdf) and dialog.guess_labels["step"].text() == ""
    dialog.choose("zmx", zmx)  # 다른 칸을 다시 골라도 비운 칸은 다시 제안하지 않는다
    assert dialog.files() == PartFiles(zmx, None, pdf)
    dialog.set_slot("zmx", tmp_path / "missing.zmx")
    assert not dialog.ok_button.isEnabled() and "파일이 없습니다" in dialog.message.text()
    dialog.set_slot("zmx", _touch(tmp_path / "SW1.sldprt"))
    assert not dialog.ok_button.isEnabled() and "CAD 형식 미지원" in dialog.message.text()


def drop_files(window, paths):
    """탐색기 끌어 놓기 흉내: DragEnter → Drop(파일 URL)."""
    from qtpy.QtCore import QMimeData, QPoint, Qt, QUrl
    from qtpy.QtGui import QDragEnterEvent, QDropEvent
    from qtpy.QtWidgets import QApplication

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    center = QPoint(window.drop_target.width() // 2, window.drop_target.height() // 2)
    # Qt는 DragEnter를 받아들인 위젯(QDragManager 현재 대상)에만 Drop을 보낸다 — 실제 끌기와 같은 순서
    enter = QDragEnterEvent(center, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(window.drop_target, enter)
    assert enter.isAccepted()
    QApplication.sendEvent(window.drop_target, QDropEvent(center, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))


@pytest.mark.gui
def test_file_drop_opens_the_seeded_dialog_and_ok_places_the_part_at_the_drop_point(qtbot, tmp_path, ocp, monkeypatch):
    """AC-D1·AC-D3: 파일 URL 끌어 놓기 → 형식별로 칸을 채운 창, 같은 형식 둘이면 창 없이 알림. 확인하면 놓은 점에 놓이고,
    PDF는 경로만 실린다 — 가져오는 동안 PDF 글 추출·pypdf·PDF 파일 열기가 한 번도 없다."""
    import builtins
    import io

    import pypdf

    from test_mount_seat import write_step

    from zmx_optics3d.app.placement import PartFiles
    from zmx_optics3d.io import pdf_text

    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        lib = window.settings.library_path
        (lib / "BOX10").mkdir(parents=True)
        step = write_step(box_shape((0, 0, 0), (10, 10, 10)), lib / "BOX10" / "BOX10.step")
        pdf = _touch(lib / "BOX10" / "BOX10.pdf", b"%PDF-1.4 synthetic")
        other = _touch(lib / "BOX10" / "OTHER.step")

        drop_files(window, [step, other])
        assert window.import_dialog is None and "한 번에 부품 하나" in window.notice.text()
        point = np.array([1.0, 2.0, 3.0])
        monkeypatch.setattr(window, "_drop_point", lambda position: (point, []))
        drop_files(window, [pdf])  # PDF를 끌어 놓아도 같은 이름 STEP을 제안한다
        dialog = window.import_dialog
        assert dialog is not None and dialog.isVisible() and dialog.files() == PartFiles(None, step, pdf)

        calls = []
        monkeypatch.setattr(pdf_text, "extract_text", lambda *a, **k: calls.append("extract_text"))
        monkeypatch.setattr(pypdf, "PdfReader", lambda *a, **k: calls.append("PdfReader"))
        real_open = io.open  # builtins.open과 같은 함수 — pathlib(Path.open·read_bytes)은 io.open을 부른다

        def spying_open(file, *args, **kwargs):
            if str(file).lower().endswith(".pdf"):
                calls.append(str(file))
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", spying_open)
        monkeypatch.setattr(io, "open", spying_open)
        dialog.ok_button.click()
        qtbot.waitUntil(lambda: not window.pending_imports, timeout=120_000)
        assert calls == []
        pdf.read_bytes()  # 대조: 스파이가 pathlib 길도 잡는다
        assert calls == [str(pdf)]
        monkeypatch.setattr(builtins, "open", real_open)
        monkeypatch.setattr(io, "open", real_open)
        component = window.scene.item("BOX10").component
        assert component.spec["pdf"] == {"path": str(pdf)} and component.spec["kind"] == "mechanical"
        assert window.placement.world_center("BOX10") == pytest.approx(point, abs=1e-9)
    finally:
        window.close()


@pytest.mark.gui
def test_dialog_parts_equal_the_v017_add_part_and_the_step_only_part_absorbs(qtbot, tmp_path, ocp):
    """AC-D2: 창으로 들인 ZMX+STEP(광학, STEP은 렌더 전용)·STEP만(흡수 기구물)은 v0.17 `add_part`와 같다(spec의 pdf만 다르다)."""
    from test_mount_seat import write_step

    from zmx_optics3d.app.placement import PartFiles
    from zmx_optics3d.io.import_report import import_zmx
    from zmx_optics3d.scene.component import INTERACT_ABSORB

    window = placement_window(qtbot, tmp_path, viewport=False)
    try:
        lib = window.settings.library_path
        zmx = write(lib / "PCX50" / "PCX50.zmx", singlet_zmx(23.0, 0, 4.0, name="PCX50"))
        lens_step = write_step(box_shape((-5, -5, 0), (5, 5, 4)), lib / "PCX50" / "PCX50.step")
        pdf = _touch(lib / "PCX50" / "PCX50.pdf")
        (lib / "PLATE").mkdir()
        mount = write_step(box_shape((-20, -20, 40), (20, 20, 45)), lib / "PLATE" / "PLATE.step")
        for files in (PartFiles(zmx, lens_step, pdf), PartFiles(None, mount, None)):
            window.open_import_dialog(files).ok_button.click()
            qtbot.waitUntil(lambda: not window.pending_imports, timeout=120_000)
            # v0.18: 거친 메시로 먼저 놓일 수 있다 — 동기 add_part와 견주는 것은 정밀 메시로 바꾼 뒤다
            qtbot.waitUntil(lambda: not window.coarse_items and not window.refines, timeout=120_000)
        lens, plate = window.scene.item("PCX50").component, window.scene.item("PLATE").component
        assert [repr(f) for f in lens.faces] == [repr(f) for f in import_zmx(zmx, window.catalog).component.faces]
        assert lens.body is not None and lens.spec["pdf"] == {"path": str(pdf)}
        assert [f.interaction for f in plate.faces] == [INTERACT_ABSORB]

        (tmp_path / "ref").mkdir()
        reference = placement_window(qtbot, tmp_path / "ref", viewport=False)
        try:
            reference.add_part(zmx)
            reference.add_part(mount)
            for name, ours in (("PCX50", lens), ("PLATE", plate)):
                theirs = reference.scene.item(name).component
                assert {k: v for k, v in ours.spec.items() if k != "pdf"} == theirs.spec
                assert [repr(f) for f in ours.faces] == [repr(f) for f in theirs.faces]
        finally:
            reference.close()
    finally:
        window.close()
