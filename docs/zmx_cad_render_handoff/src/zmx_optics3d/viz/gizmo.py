"""자세 기즈모: PyVista affine 변환 위젯으로 선택한 항목을 끌고 돌린다 (v0.7 플랜 §3.7, 메인 스레드 전용).

위젯은 손잡이 액터(선택 항목의 경계 상자 윤곽, 항목 로컬 좌표)에 붙는다. 드래그 중 위젯이 손잡이의
`user_matrix`에 쓰는 행렬이 **목표 자세**(항목 로컬 → 전역)다. 손잡이가 그 쓰기를 가로채 `on_drag(이름, 목표)`
→ 허용 자세를 받아 그것만 받아들인다. 위젯은 프레임마다 누른 순간의 행렬 + 누적 커서 이동으로 목표를 다시
만들므로, 막힌 동안 커서가 더 가도 목표는 커서를 따르고 몸체는 접촉에서 멈춘다.

pyvista 0.49 `AffineWidget3D`의 interact_callback은 **이전 프레임** 행렬을 넘기므로 쓰지 않는다.
놓으면(release_callback) `on_release(이름)`이 돌려준 최종 자세(정밀 메시 재검사)로 손잡이를 옮기고 위젯을 새
원점에 다시 만든다. `drag_to`·`release`는 마우스 없이 같은 경로를 밟는 공개 API다(테스트·스크립트).

가로채기는 pyvista 내부(`_move_callback`이 파이썬 속성으로 `user_matrix`를 쓴다)에 기대므로 pyproject가
테스트한 부 버전(0.49)으로 고정하고, 위젯을 처음 만들 때 **자가 점검**한다: 위젯의 이동 콜백을 누른 상태로 한 번
돌려 훅이 불리는지 본다(`intercepts`). 불리지 않으면 경고를 남기고 **사후 검증**으로 바꾼다 — 놓을 때 위젯이
만든 최종 행렬을 `on_drag`로 한 번 쓸어(접촉에서 멈춤) 허용 자세만 받고, 손잡이를 그 자세로 되돌린다.
검사를 조용히 건너뛰는 경로는 없다.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import pyvista as pv

log = logging.getLogger(__name__)

HANDLE_COLOR = "#ff7f0e"
WIDGET_SCALE = 0.35


class _Handle(pv.Actor):
    """user_matrix 쓰기를 기즈모 훅으로 거르는 액터."""

    _gizmo_hook = None  # 클래스 속성으로 선언해 둬야 pyvista가 인스턴스 속성 설정을 허용한다

    @property
    def user_matrix(self):
        return pv.Actor.user_matrix.fget(self)

    @user_matrix.setter
    def user_matrix(self, value):
        hook = self._gizmo_hook
        if hook is not None and value is not None:
            value = hook(np.array(value, dtype=np.float64))
        pv.Actor.user_matrix.fset(self, value)


class PoseGizmo:
    """선택 항목 하나에 붙는 이동·회전 기즈모."""

    def __init__(
        self,
        plotter,
        on_drag: Callable[[str, np.ndarray], np.ndarray],
        on_release: Callable[[str], np.ndarray],
        scale: float = WIDGET_SCALE,
    ):
        self.plotter = plotter
        self.on_drag = on_drag
        self.on_release = on_release
        self.scale = scale
        self.name: str | None = None
        self._handle: _Handle | None = None
        self._widget = None
        self._moved = False  # 이번 누름에서 드래그 프레임이 있었는지(위젯은 아무 곳 클릭에도 release를 부른다)
        self._allowed: np.ndarray | None = None  # 마지막으로 받아들인 손잡이 행렬
        self.intercepts: bool | None = None  # 위젯 드래그가 훅을 거치는지 (첫 위젯에서 자가 점검, False면 사후 검증)

    @property
    def attached(self) -> bool:
        return self._handle is not None

    @property
    def matrix(self) -> np.ndarray | None:
        return None if self._handle is None else np.array(self._handle.user_matrix)

    @property
    def widget(self):
        return self._widget

    def attach(self, name: str, bounds, matrix) -> None:
        """항목 로컬 경계 (lo(3), hi(3))의 윤곽 상자를 손잡이로 삼아 위젯을 붙인다."""
        self.detach()
        lo, hi = (np.asarray(b, dtype=np.float64) for b in bounds)
        pad = 0.02 * max(float(np.max(hi - lo)), 1.0)
        box = pv.Box(bounds=(lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad, lo[2] - pad, hi[2] + pad)).outline()
        handle = _Handle(mapper=pv.DataSetMapper(box))
        handle.prop.color = HANDLE_COLOR
        handle.prop.line_width = 2.0
        self.plotter.add_actor(handle, render=False, reset_camera=False)
        self._handle = handle
        self.name = name
        self._set_silently(matrix)
        self._make_widget()

    def detach(self) -> None:
        if self._widget is not None:
            self._widget.remove()
            self._widget = None
        if self._handle is not None:
            self.plotter.remove_actor(self._handle, render=False)
            self._handle = None
        self.name = None

    def set_matrix(self, matrix) -> None:
        """밖에서 자세가 바뀌었다(수치 입력·스냅·이월). 손잡이를 옮기고 위젯 원점을 다시 잡는다."""
        if self._handle is None:
            return
        self._set_silently(matrix)
        self._make_widget()

    def follow(self, matrix) -> None:
        """드래그 중 이월 프레임: 위젯은 그대로 두고 손잡이만 옮긴다."""
        if self._handle is not None:
            self._set_silently(matrix)

    def drag_to(self, matrix) -> np.ndarray:
        """위젯 드래그 한 프레임과 같은 경로: 목표 행렬 → on_drag → 허용 행렬."""
        if self._handle is None:
            raise RuntimeError("기즈모가 붙어 있지 않다")
        self._handle.user_matrix = np.asarray(matrix, dtype=np.float64)
        return self.matrix

    def release(self) -> np.ndarray:
        """드래그 끝: on_release의 최종 자세로 손잡이를 옮기고 위젯을 새 원점에 다시 만든다."""
        if self._handle is None:
            raise RuntimeError("기즈모가 붙어 있지 않다")
        self._moved = False
        final = np.asarray(self.on_release(self.name), dtype=np.float64)
        self.set_matrix(final)
        return final

    def _widget_released(self) -> None:
        if not self.intercepts and self._handle is not None:
            # 사후 검증: 위젯이 훅을 거치지 않고 쓴 행렬을 목표로 한 번 쓸어 허용 자세만 받는다
            target = np.array(pv.Actor.user_matrix.fget(self._handle), dtype=np.float64)
            if self._allowed is None or not np.array_equal(target, self._allowed):
                self._set_silently(self._hook(target))
        if self._moved:
            self.release()

    # --- 내부 ---

    def _hook(self, matrix: np.ndarray) -> np.ndarray:
        self._moved = True
        allowed = np.asarray(self.on_drag(self.name, matrix), dtype=np.float64)
        self._allowed = allowed.copy()
        return allowed

    def _set_silently(self, matrix) -> None:
        self._handle._gizmo_hook = None
        self._handle.user_matrix = np.asarray(matrix, dtype=np.float64)
        self._handle._gizmo_hook = self._hook
        self._allowed = np.array(self._handle.user_matrix, dtype=np.float64)

    def _self_test(self) -> bool:
        """위젯의 이동 콜백을 누른 상태로 한 번 돌려(커서 이동 0) 손잡이 훅이 불리는지 본다. 씬은 건드리지 않는다."""
        widget, handle = self._widget, self._handle
        fired = []

        def probe(matrix):
            fired.append(matrix)
            return matrix

        saved = (widget._pressing_down, widget._selected_actor, widget._init_position)
        handle._gizmo_hook = probe
        try:
            interactor = self.plotter.iren.interactor
            # 커서 좌표 변환은 창 크기에 기대므로(숨은 창이면 0으로 나눔) 이동 0을 돌려주게 잠시 바꾼다
            widget._get_world_coord_trans = lambda _interactor: np.zeros(3)
            widget._selected_actor = widget._arrows[0]
            widget._init_position = np.zeros(3)
            widget._pressing_down = True
            widget._move_callback(interactor, "MouseMoveEvent")
        except Exception as error:  # pyvista 내부가 바뀌었다 — 가로채기를 믿지 않는다
            log.warning("기즈모 자가 점검 실패(%s: %s)", type(error).__name__, error)
            fired.clear()
        finally:
            widget.__dict__.pop("_get_world_coord_trans", None)
            widget._pressing_down, widget._selected_actor, widget._init_position = saved
            handle._gizmo_hook = self._hook
        return bool(fired)

    def _make_widget(self) -> None:
        if self._widget is not None:
            self._widget.remove()
        origin = tuple(float(v) for v in self._handle.center)
        self._handle._gizmo_hook = None  # 위젯 초기화가 user_matrix를 읽고 쓰는 동안은 거르지 않는다
        self._widget = self.plotter.add_affine_transform_widget(
            self._handle,
            origin=origin,
            scale=self.scale,
            release_callback=lambda _matrix: self._widget_released(),
        )
        self._handle._gizmo_hook = self._hook
        if self.intercepts is None:
            self.intercepts = self._self_test()
            if not self.intercepts:
                log.warning(
                    "pyvista %s AffineWidget3D 드래그가 user_matrix 가로채기를 거치지 않는다 — 놓을 때 사후 간섭 검증으로 바꾼다",
                    pv.__version__,
                )
