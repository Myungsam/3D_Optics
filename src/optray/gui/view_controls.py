"""Range and grid controls above the side view: the end of the z range and the cache grid size.

The spec lets the user set the output plane and the z range ("출력면과 z 범위도 사용자가 조절한다") and lists
the grid size in the layout. Both are session setters; after one succeeds ``changed`` fires and the owner
(``main_window``) refreshes every panel through its single refresh path. A session error is shown in the
message label, never raised.
"""

from __future__ import annotations

import logging

from PySide6 import QtCore, QtWidgets

from optray.contracts.engine_api import SessionProtocol
from optray.contracts.wave_types import GRID_N_DEFAULT, GRID_N_PREVIEW, GridSpec

GRID_SIZES: tuple[int, ...] = (256, 512, 1024, 2048)
_SLOW_TIP = "2048은 매우 느립니다 (캐시 한 번에 수십 초, 메모리 사용 큼)"
_Z_RANGE = 1.0e6
_SAME_MM = 5e-4  # the spin shows three decimals
_log = logging.getLogger(__name__)


class ViewControls(QtWidgets.QWidget):
    changed = QtCore.Signal()  # a setter succeeded; the session generation moved

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._session: SessionProtocol | None = None
        self._applied_n = GRID_N_DEFAULT
        self._applied_promote = True
        self._pinned: float | None = None  # the end the session was last told (manual mode), else None

        self.z_end = QtWidgets.QDoubleSpinBox()
        self.z_end.setRange(-_Z_RANGE, _Z_RANGE)
        self.z_end.setDecimals(3)
        self.z_end.setSingleStep(1.0)
        self.z_end.setKeyboardTracking(False)
        self.z_end.setAccessibleName("z end (mm)")
        self.z_end.setToolTip("z 범위의 끝 (V1 기준 s, mm). 자동이면 마지막 면 또는 광원의 근축 상점 뒤까지")
        self.z_end.setEnabled(False)
        self.z_auto = QtWidgets.QCheckBox("자동")
        self.z_auto.setChecked(True)
        self.z_auto.setAccessibleName("z end automatic")

        self.grid_n = QtWidgets.QComboBox()
        for n in GRID_SIZES:
            self.grid_n.addItem(str(n), n)
        self.grid_n.setCurrentIndex(self.grid_n.findData(GRID_N_DEFAULT))
        self.grid_n.setItemData(self.grid_n.findData(2048), _SLOW_TIP, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.grid_n.setAccessibleName("Grid size")
        self.auto_promote = QtWidgets.QCheckBox("자동 확대")
        self.auto_promote.setChecked(True)
        self.auto_promote.setToolTip("나이퀴스트 위반 시 격자를 두 배로 늘림 (최대 2048)")
        self.message = QtWidgets.QLabel()
        self.message.setAccessibleName("View controls message")
        self.message.setStyleSheet("color: #d1243f;")

        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(6, 2, 6, 2)
        for w in (
            QtWidgets.QLabel("z 끝 (mm)"),
            self.z_end,
            self.z_auto,
            QtWidgets.QLabel("격자 크기"),
            self.grid_n,
            self.auto_promote,
            self.message,
        ):
            lay.addWidget(w)
        lay.addStretch(1)

        self.z_auto.toggled.connect(self._on_auto_toggled)
        self.z_end.editingFinished.connect(self._on_z_committed)
        self.grid_n.currentIndexChanged.connect(lambda _i: self._apply_grid())
        self.auto_promote.toggled.connect(lambda _c: self._apply_grid())

    # -- session ----------------------------------------------------------------------
    def set_session(self, session: SessionProtocol) -> None:
        """Attach the session. A different session starts from the defaults (auto end, 512, auto-promote)."""
        if session is not self._session:
            self._session = session
            self._set_auto(True)
            self._pinned = None
            self._set_grid_widgets(GRID_N_DEFAULT, True)
            self._applied_n, self._applied_promote = GRID_N_DEFAULT, True
            self.message.clear()
        self.refresh()

    def refresh(self, reset_auto: bool = False) -> None:
        """Follow the session. ``reset_auto`` (a lens was opened: the session restored its automatic end)
        switches back to auto without calling the session. A manual end is left as the user typed it."""
        if reset_auto:
            self._set_auto(True)
            self._pinned = None
        has_lens = self._has_lens()
        for w in (self.z_auto, self.grid_n, self.auto_promote):
            w.setEnabled(has_lens)
        self.z_end.setEnabled(has_lens and not self.z_auto.isChecked())
        if not has_lens:
            return  # "no lens yet" is a normal state, not an error
        if not self.z_auto.isChecked() and self._pinned is not None:
            end = self._session_end()
            if end is not None and abs(end - self._pinned) > _SAME_MM:
                # the session no longer has the end we pinned (a lens or system change restored auto, or another
                # caller set one): show what it has and say so
                old, self._pinned = self._pinned, None
                self._set_auto(True)
                self.message.setText(f"z 끝이 자동으로 바뀌었습니다: {old:.3f} → {end:.3f} mm")
        if self.z_auto.isChecked():
            self._show_session_end()

    def _has_lens(self) -> bool:
        session = self._session
        return session is not None and getattr(session, "system", True) is not None

    # -- z end -----------------------------------------------------------------------------
    def _on_auto_toggled(self, checked: bool) -> None:
        self.z_end.setEnabled(not checked)
        if checked:
            self._apply_s_end(None)

    def _on_z_committed(self) -> None:
        session = self._session
        if session is None or self.z_auto.isChecked():
            return
        value = self.z_end.value()
        try:
            if abs(session.s_range()[1] - value) < _SAME_MM:
                return  # focus-out without an edit
        except Exception:  # noqa: BLE001 - the setter below reports the real problem
            pass
        self._apply_s_end(value)

    def _apply_s_end(self, value: float | None) -> None:
        session = self._session
        if session is None:
            return
        try:
            session.set_s_end(value)
        except Exception as exc:  # noqa: BLE001 - shown, never raised (ValueError for an end before the start)
            self.message.setText(f"z 끝 설정 실패: {exc}")
            self._show_session_end()
            return
        self.message.clear()
        self._pinned = value
        if value is None:
            self._show_session_end()
        self.changed.emit()

    def _session_end(self) -> float | None:
        session = self._session
        if session is None or not self._has_lens():
            return None
        try:
            return float(session.s_range()[1])
        except ValueError:
            return None  # no lens yet (a session that does not expose ``system``)
        except Exception:  # noqa: BLE001
            _log.exception("s_range unavailable")
            return None

    def _show_session_end(self) -> None:
        end = self._session_end()
        if end is None:
            return
        self.z_end.blockSignals(True)
        self.z_end.setValue(end)
        self.z_end.blockSignals(False)

    def _set_auto(self, auto: bool) -> None:
        self.z_auto.blockSignals(True)
        self.z_auto.setChecked(auto)
        self.z_auto.blockSignals(False)
        self.z_end.setEnabled(not auto)

    # -- grid -----------------------------------------------------------------------------------
    def _apply_grid(self) -> None:
        session = self._session
        if session is None:
            return
        n, promote = self.grid_n.currentData(), self.auto_promote.isChecked()
        try:
            session.set_grid(GridSpec(n=n, preview_n=min(GRID_N_PREVIEW, n), auto_promote=promote))
        except Exception as exc:  # noqa: BLE001
            self.message.setText(f"격자 설정 실패: {exc}")
            self._set_grid_widgets(self._applied_n, self._applied_promote)
            return
        self._applied_n, self._applied_promote = n, promote
        self.message.clear()
        self.changed.emit()

    def _set_grid_widgets(self, n: int, promote: bool) -> None:
        for w in (self.grid_n, self.auto_promote):
            w.blockSignals(True)
        self.grid_n.setCurrentIndex(self.grid_n.findData(n))
        self.auto_promote.setChecked(promote)
        for w in (self.grid_n, self.auto_promote):
            w.blockSignals(False)
