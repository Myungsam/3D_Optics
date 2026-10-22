"""x/y intensity profiles through the chief-ray pixel of a section (plan M7, AC-23), contract v1.

Consumes only ``SectionResult`` from ``optray.contracts.engine_api``. Two stacked plots (x cut, y cut)
overlay the wave result (solid) on the ideal ABCD/Gaussian result (dashed). The widget follows the
shared z cursor: ``set_current_s`` fetches ``session.section_at(s)`` and redraws. It has no cursor of
its own, so ``current_s_changed`` is part of the SPanel contract but is never emitted by the user.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from optray.contracts.engine_api import SectionResult, SessionProtocol

_POLL_MS = 150  # re-fetch cadence while only a preview (or a stale generation) is on screen
_SERVABLE = ("preview_ready", "building_full", "ready")
"""Cache states in which ``section_at`` returns at once; otherwise the panel shows the state and polls (it
never blocks the GUI thread on a build)."""
_THEMES = {
    "dark": dict(bg="#14171c", fg="#c9d1d9", wave="#f2a65a", ideal="#7dd3fc", warn="#fde68a"),
    "light": dict(bg="#fbfbfa", fg="#24292f", wave="#c2570c", ideal="#0369a1", warn="#a16207"),
}


def _is_dark(widget: QtWidgets.QWidget) -> bool:
    return widget.palette().color(QtGui.QPalette.ColorRole.Window).lightness() < 128


def chief_cuts(
    image: np.ndarray, dx_mm: float, dy_mm: float
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """((x, I(x)), (y, I(y))) through the chief-ray pixel, the pixel at index n // 2 (coordinate 0).

    The pixel axis is ``(i - n/2) * d``, the same convention the section grids use."""
    ny, nx = image.shape
    iy, ix = ny // 2, nx // 2
    x = (np.arange(nx) - nx / 2) * dx_mm
    y = (np.arange(ny) - ny / 2) * dy_mm
    return (x, np.asarray(image[iy, :], float)), (y, np.asarray(image[:, ix], float))


class ProfileView(QtWidgets.QWidget):
    current_s_changed = QtCore.Signal(float)  # part of SPanel; this view has no draggable cursor

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._session: SessionProtocol | None = None
        self._result: SectionResult | None = None
        self._generation = -1
        self._s = 0.0
        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.setInterval(_POLL_MS)
        self._poll_timer.timeout.connect(self.refresh)
        self._plots = {"x": pg.PlotWidget(), "y": pg.PlotWidget()}
        self._wave: dict[str, pg.PlotDataItem] = {}
        self._ideal: dict[str, pg.PlotDataItem] = {}
        self._status = QtWidgets.QLabel("")
        self._status.setWordWrap(True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        for axis, plot in self._plots.items():
            plot.setLabel("bottom", f"{axis} (mm)")
            plot.setLabel("left", f"I({axis}) (a.u.)")
            plot.showGrid(x=True, y=True, alpha=0.15)
            plot.setMenuEnabled(False)
            plot.addLegend(offset=(-8, 8))
            self._ideal[axis] = plot.plot([], [], name="ideal (ABCD)")
            self._wave[axis] = plot.plot([], [], name="wave")
            layout.addWidget(plot, 1)
        layout.addWidget(self._status)
        self._apply_theme()

    # -- theme ------------------------------------------------------------
    def _apply_theme(self) -> None:
        t = _THEMES["dark" if _is_dark(self) else "light"]
        self._theme = t
        for axis, plot in self._plots.items():
            plot.setBackground(t["bg"])
            for ax in ("bottom", "left"):
                a = plot.getAxis(ax)
                a.setPen(pg.mkPen(t["fg"]))
                a.setTextPen(pg.mkPen(t["fg"]))
            self._wave[axis].setPen(pg.mkPen(t["wave"], width=2))
            self._ideal[axis].setPen(pg.mkPen(t["ideal"], width=2, style=QtCore.Qt.PenStyle.DashLine))
        self._status.setStyleSheet(f"color: {t['fg']};")

    def changeEvent(self, e: QtCore.QEvent) -> None:  # noqa: N802
        if e.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, "_status"):
            self._apply_theme()
        super().changeEvent(e)

    # -- public API -----------------------------------------------------------
    def set_result(self, result: SectionResult | None) -> bool:
        """Redraw. Returns False and keeps the picture when ``result`` is older than the last accepted."""
        if result is not None and result.generation < self._generation:
            return False
        self._result = result
        if result is None:
            for axis in self._plots:
                self._wave[axis].setData([], [])
                self._ideal[axis].setData([], [])
            self._status.setText("")
            return True
        self._generation = result.generation
        wx, wy = chief_cuts(result.wave, result.dx_mm, result.dy_mm)
        ix, iy = chief_cuts(result.ideal, result.dx_mm, result.dy_mm)
        for axis, w, i in (("x", wx, ix), ("y", wy, iy)):
            self._wave[axis].setData(*w)
            self._ideal[axis].setData(*i)
            self._plots[axis].autoRange()
        self._status.setText(self._status_text(result))
        return True

    @staticmethod
    def _status_text(r: SectionResult) -> str:
        parts = [
            f"s = {r.s_mm:.3f} mm" + (" (preview)" if r.is_preview else ""),
            f"w_wave = ({r.radius_wave_mm[0]:.4g}, {r.radius_wave_mm[1]:.4g}) mm",
            f"w_ideal = ({r.radius_ideal_mm[0]:.4g}, {r.radius_ideal_mm[1]:.4g}) mm",
        ]
        parts += [msg for _code, msg in r.warnings]
        return "  |  ".join(parts)

    def result(self) -> SectionResult | None:
        return self._result

    def curves(self, axis: str) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """((wave x, y), (ideal x, y)) currently plotted on ``axis`` ('x' or 'y')."""
        w, i = self._wave[axis].getData(), self._ideal[axis].getData()
        empty = np.empty(0)
        return (
            (np.asarray(w[0]) if w[0] is not None else empty, np.asarray(w[1]) if w[1] is not None else empty),
            (np.asarray(i[0]) if i[0] is not None else empty, np.asarray(i[1]) if i[1] is not None else empty),
        )

    def set_session(self, session: SessionProtocol) -> None:
        """Attach (or replace) the session and redraw the section at the current s."""
        self._session = session
        self._generation = -1  # a replacement session may count generations from scratch
        self.refresh()

    def refresh(self) -> None:
        """Re-fetch the section at ``current_s``; results older than ``session.generation`` are dropped."""
        session = self._session
        if session is None:
            return
        if session.system is None:
            self._poll_timer.stop()
            self.set_result(None)
            return
        status = session.cache_status()
        if status.generation != session.generation or status.state not in _SERVABLE:
            building = status.state.startswith("building") or status.generation != session.generation
            self._status.setText(
                "Building section…" if building else f"Profile unavailable: {status.state}: {status.message}"
            )
            self._poll_timer.start()  # recover when the cache of this generation is servable
            return
        try:
            result = session.section_at(self._s)
        except (TimeoutError, RuntimeError) as exc:  # the cache moved on meanwhile: show it, keep polling
            self._status.setText(f"Profile unavailable: {exc}")
            self._poll_timer.start()
            return
        except Exception as exc:  # noqa: BLE001 - the panel must survive engine errors (e.g. dark field)
            self._poll_timer.stop()
            self._status.setText(f"Profile unavailable: {exc}")
            return
        stale = result.generation < session.generation
        if not stale:
            self._s = float(result.s_mm)  # the session clamped it to s_range (F-gui-14)
            self.set_result(result)
        # keep polling while only a preview or an outdated result is available, like SectionView
        if stale or result.is_preview:
            if not self._poll_timer.isActive():
                self._poll_timer.start()
        else:
            self._poll_timer.stop()

    @property
    def current_s(self) -> float:
        return self._s

    def set_current_s(self, s_mm: float) -> None:
        """Move to ``s_mm`` (clamped to the session's s_range) and redraw, without emitting."""
        s = float(s_mm)
        session = self._session
        if session is not None:
            try:
                lo, hi = session.s_range()
                s = min(max(s, lo), hi)
            except Exception as exc:  # noqa: BLE001
                self._status.setText(f"Profile unavailable: {exc}")
                return
        self._s = s
        self.refresh()
