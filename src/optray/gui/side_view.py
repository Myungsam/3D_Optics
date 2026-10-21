"""Side-view widget with a draggable z cursor (plan M7, AC-7 rendering, AC-23), contract v1.

Consumes only ``SideViewData`` from ``optray.contracts.engine_api``. Everything is drawn in the
display coordinates (s, h): s is the unfolded path coordinate (D19, s = 0 at the SURF 1 vertex)
and h the transverse coordinate in the chosen plane (F-gui-4). The cursor lives directly on s.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from optray.contracts.engine_api import SessionProtocol, SideViewData

# Per-field ray colours: distinguishable on both backgrounds.
_THEMES = {
    "dark": dict(
        bg="#14171c", fg="#c9d1d9", outline="#7aa2f7", env="#9aa5b1", glass="#4a7fb5", cursor="#ff5d73", fail="#ff5d73",
        fields=["#f2a65a", "#6ee7b7", "#c4a7ff", "#fde68a", "#f0abfc", "#7dd3fc"],
    ),
    "light": dict(
        bg="#fbfbfa", fg="#24292f", outline="#1f4e9c", env="#57606a", glass="#9cc3ea", cursor="#d1243f", fail="#d1243f",
        fields=["#c2570c", "#0f766e", "#6d28d9", "#a16207", "#be185d", "#0369a1"],
    ),
}


def _is_dark(widget: QtWidgets.QWidget) -> bool:
    return widget.palette().color(QtGui.QPalette.ColorRole.Window).lightness() < 128


def _polygon_item(poly: np.ndarray, brush: QtGui.QColor, pen: QtGui.QPen) -> QtWidgets.QGraphicsPathItem:
    path = QtGui.QPainterPath(QtCore.QPointF(float(poly[0, 0]), float(poly[0, 1])))
    for x, y in poly[1:]:
        path.lineTo(float(x), float(y))
    path.closeSubpath()
    item = QtWidgets.QGraphicsPathItem(path)
    item.setBrush(QtGui.QBrush(brush))
    item.setPen(pen)
    return item


class SideView(pg.PlotWidget):
    current_s_changed = QtCore.Signal(float)  # user moved the cursor; s in mm (unfolded path coordinate, D19)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._session: SessionProtocol | None = None
        self._data: SideViewData | None = None
        self._generation = -1
        self._s_range = (0.0, 1.0)
        self._s = 0.0
        self._items: list[QtWidgets.QGraphicsItem] = []
        self._ray_items: list[pg.PlotCurveItem] = []
        self._n_outlines = self._n_polygons = 0
        self._fail_item = pg.ScatterPlotItem(symbol="x", size=9)
        self._cursor = pg.InfiniteLine(angle=90, movable=True)
        self._cursor.sigPositionChanged.connect(self._on_line_moved)
        self.setLabel("bottom", "s (mm)")
        self.setLabel("left", "y (mm)")
        self.showGrid(x=True, y=True, alpha=0.15)
        self.setMenuEnabled(False)
        self.addItem(self._fail_item)
        self.addItem(self._cursor)
        self._apply_theme()

    # -- theme ------------------------------------------------------------
    def _apply_theme(self) -> None:
        t = _THEMES["dark" if _is_dark(self) else "light"]
        self._theme = t
        self.setBackground(t["bg"])
        for ax in ("bottom", "left"):
            a = self.getAxis(ax)
            a.setPen(pg.mkPen(t["fg"]))
            a.setTextPen(pg.mkPen(t["fg"]))
        self._fail_item.setPen(pg.mkPen(t["fail"], width=2))
        self._cursor.setPen(pg.mkPen(t["cursor"], width=2))
        self._cursor.setHoverPen(pg.mkPen(t["cursor"], width=4))

    def changeEvent(self, e: QtCore.QEvent) -> None:  # noqa: N802
        # PlotWidget fires changeEvent from inside its own __init__, before our attributes exist.
        if e.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, "_fail_item"):
            self._apply_theme()
            if self._data is not None:
                self._generation = -1
                self.set_data(self._data)
        super().changeEvent(e)

    # -- public API -----------------------------------------------------------
    def set_data(self, data: SideViewData | None) -> bool:
        """Redraw. Returns False and keeps the picture when ``data`` is older than the last accepted."""
        if data is not None and data.generation < self._generation:
            return False
        for it in self._items:
            self.removeItem(it)
        self._items.clear()
        self._ray_items.clear()
        self._fail_item.setData([], [])
        self._data = data
        self._n_outlines = self._n_polygons = 0
        if data is None:
            self._set_s_range((0.0, 1.0))
            return True
        self._generation = data.generation
        self.setLabel("left", f"{'x' if data.plane == 'xz' else 'y'} (mm)")
        self._set_s_range(data.s_range)
        t = self._theme
        glass = QtGui.QColor(t["glass"])
        glass.setAlpha(85)
        for poly in data.element_polygons:
            if len(poly) >= 3:
                self._add(_polygon_item(np.asarray(poly, float), glass, pg.mkPen(None)))
                self._n_polygons += 1
        for o in data.outlines:
            self._add(pg.PlotCurveItem(o.points_sh[:, 0], o.points_sh[:, 1], pen=pg.mkPen(t["outline"], width=1.5)))
            self._n_outlines += 1
        self._draw_envelope(data)
        self._draw_rays(data)
        self.autoRange()
        return True

    def _add(self, item: QtWidgets.QGraphicsItem) -> None:
        self.addItem(item)
        self._items.append(item)

    def _draw_envelope(self, data: SideViewData) -> None:
        e = data.envelope
        if e is None or len(e.s_mm) < 2:
            return
        w = np.asarray(e.w_x_mm if data.plane == "xz" else e.w_y_mm)
        col = QtGui.QColor(self._theme["env"])
        pen = pg.mkPen(col, width=1, style=QtCore.Qt.PenStyle.DashLine)
        up, dn = pg.PlotCurveItem(e.s_mm, w, pen=pen), pg.PlotCurveItem(e.s_mm, -w, pen=pen)
        col.setAlpha(34)
        for it in (up, dn, pg.FillBetweenItem(up, dn, brush=pg.mkBrush(col))):
            self._add(it)

    def _draw_rays(self, data: SideViewData) -> None:
        sh = data.ray_sh
        if sh.size == 0:
            return
        pal = self._theme["fields"]
        fields = np.asarray(data.ray_field)
        sep = np.full((sh.shape[0], 1), np.nan)
        xs, ys = np.concatenate([sh[..., 0], sep], 1), np.concatenate([sh[..., 1], sep], 1)
        # one batched curve per field (NaN-separated) keeps redraw cheap; do not add one item per ray
        for f in np.unique(fields):
            m = fields == f
            pen = pg.mkPen(pal[int(f) % len(pal)], width=1)
            c = pg.PlotCurveItem(xs[m].ravel(), ys[m].ravel(), connect="finite", pen=pen)
            self._add(c)
            self._ray_items.append(c)
        pts = []
        for r in np.flatnonzero(np.asarray(data.ray_fail_surface) >= 0):
            fin = np.flatnonzero(np.isfinite(sh[r]).all(1))
            if fin.size:
                pts.append(sh[r, fin[-1]])
        if pts:
            a = np.asarray(pts)
            self._fail_item.setData(a[:, 0], a[:, 1])

    def item_counts(self) -> dict[str, int]:
        d = self._data
        return dict(
            outlines=self._n_outlines,
            polygons=self._n_polygons,
            ray_batches=len(self._ray_items),
            envelope=sum(isinstance(i, pg.FillBetweenItem) for i in self._items) * 3 if d else 0,
            fail_markers=len(self._fail_item.getData()[0]),
        )

    def set_session(self, session: SessionProtocol) -> None:
        """Attach (or replace) the session and redraw from ``session.side_view()``."""
        self._session = session
        self._generation = -1  # a replacement session may count generations from scratch
        self.refresh()

    def refresh(self) -> None:
        """Re-fetch the side view; results older than ``session.generation`` are dropped."""
        session = self._session
        if session is None:
            return
        if session.system is None:
            self.set_data(None)
            return
        try:
            data = session.side_view()
        except Exception as exc:  # noqa: BLE001 - the panel must survive engine errors
            self.setTitle(f"Side view unavailable: {exc}", color=self._theme["fg"])
            return
        self.setTitle(None)
        if data.generation >= session.generation:
            self.set_data(data)

    @property
    def current_s(self) -> float:
        return self._s

    def set_current_s(self, s_mm: float) -> None:
        """Move the cursor (clamped to s_range) without emitting ``current_s_changed``."""
        self._s = self._clamped(s_mm)
        self._move_line(self._s)

    # -- internals ----------------------------------------------------------------
    def _move_line(self, s: float) -> None:
        self._cursor.blockSignals(True)
        self._cursor.setValue(s)
        self._cursor.blockSignals(False)

    def _set_s_range(self, rng: tuple[float, float]) -> None:
        lo, hi = (float(rng[0]), float(rng[1]))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            lo, hi = 0.0, 1.0
        self._s_range = (lo, hi)
        self._cursor.setBounds(self._s_range)  # also keeps mouse drags inside s_range
        self.set_current_s(self._s)

    def _clamped(self, s: float) -> float:
        return min(max(s, self._s_range[0]), self._s_range[1])

    def _on_line_moved(self) -> None:
        self._s = self._clamped(float(self._cursor.value()))
        self.current_s_changed.emit(self._s)
