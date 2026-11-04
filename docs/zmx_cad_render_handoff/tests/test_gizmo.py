"""viz/gizmo: 위젯 드래그 가로채기 자가 점검과 사후 검증 대체 경로 (M1 리뷰 M4)."""

import logging

import numpy as np
import pytest
import pyvista as pv
from test_app import two_box_scene, x_extent

from zmx_optics3d.viz import gizmo as gizmo_module

pytestmark = pytest.mark.gui


def spy_propose(window):
    calls = []
    guard = window.placement.guard
    original = guard.propose

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    guard.propose = spy
    return calls


def test_widget_drag_is_intercepted_and_reaches_propose(qtbot, tmp_path, ocp):
    """자가 점검이 가로채기를 확인하고, 위젯 콜백으로 끈 프로그램 드래그가 CollisionGuard.propose를 부른다."""
    window = two_box_scene(qtbot, tmp_path, gap=10.0)
    try:
        window.resize(1000, 700)
        window.show()
        qtbot.waitExposed(window)
        window.select_item("BOXA")
        gizmo = window.gizmo
        assert gizmo.intercepts is True
        assert window.placement.dragging is None  # 자가 점검은 씬·가드를 건드리지 않는다
        calls = spy_propose(window)
        start = window.scene.item("BOXA").pose.translation.copy()

        widget = gizmo.widget
        interactor = window._plotter.iren.interactor
        width, height = window._plotter.ren_win.GetSize()
        interactor.SetEventPosition(width // 2, height // 2)
        widget._selected_actor = widget._arrows[0]  # x 화살표를 잡았다
        widget._press_callback(interactor, "LeftButtonPressEvent")
        interactor.SetEventPosition(width // 2 + width // 4, height // 2 + height // 8)
        widget._move_callback(interactor, "MouseMoveEvent")
        assert calls and calls[0][0] == "BOXA"
        moved = window.scene.item("BOXA").pose.translation
        assert not np.array_equal(moved, start)
        assert np.allclose(gizmo.matrix, window.scene.item("BOXA").pose.matrix())  # 손잡이 = 허용 자세
        widget._release_callback(interactor, "LeftButtonReleaseEvent")
        assert window.placement.dragging is None
    finally:
        window.close()


def test_failed_interception_falls_back_to_blocking_on_release(qtbot, tmp_path, ocp, monkeypatch, caplog):
    """가로채기가 안 되는 pyvista라면 경고를 남기고, 놓을 때 위젯 최종 행렬을 쓸어 접촉에서 멈춘 자세로 되돌린다."""
    monkeypatch.setattr(gizmo_module._Handle, "user_matrix", pv.Actor.user_matrix)  # 훅을 우회하는 쓰기
    window = two_box_scene(qtbot, tmp_path, gap=10.0)
    try:
        window.resize(1000, 700)
        window.show()
        qtbot.waitExposed(window)
        with caplog.at_level(logging.WARNING, logger=gizmo_module.__name__):
            window.select_item("BOXA")
        gizmo = window.gizmo
        assert gizmo.intercepts is False
        assert any("사후 간섭 검증" in record.getMessage() for record in caplog.records)
        calls = spy_propose(window)

        # 위젯이 훅 없이 손잡이를 B를 뚫고 30 mm 옮겼다(가로채기 실패) → 놓기
        target = gizmo.matrix.copy()
        target[0, 3] += 30.0
        pv.Actor.user_matrix.fset(gizmo._handle, target)
        widget = gizmo.widget
        widget._release_callback(window._plotter.iren.interactor, "LeftButtonReleaseEvent")

        assert calls and calls[0][0] == "BOXA"  # 조용히 건너뛰지 않았다
        _, a_hi = x_extent(window, "BOXA")
        b_lo, _ = x_extent(window, "BOXB")
        assert 0.0 <= b_lo - a_hi <= 0.05, f"틈 {b_lo - a_hi:.4f} mm"
        assert not window.placement.guard.overlapping("BOXA", fine=True)
        assert np.allclose(gizmo.matrix, window.scene.item("BOXA").pose.matrix())  # 손잡이도 허용 자세로
    finally:
        window.close()
