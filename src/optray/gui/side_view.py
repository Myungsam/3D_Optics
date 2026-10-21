"""Side-view (y-z) widget with a draggable z cursor (plan M7, AC-7 rendering, AC-23).

Consumes only ``SideViewData`` from ``optray.contracts.engine_api``. Plots global y vs z;
the cursor lives on the unfolded path coordinate s and is mapped to plot z through the
vertex table (``vertex_s_mm`` <-> ``vertex_frames`` origin z).
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from optray.contracts.engine_api import SideViewData

_THEMES = {
    "dark": dict(bg="#14171c", fg="#c9d1d9", outline="#7aa2f7", ray="#f2a65a", env="#f2a65a", glass="#4a7fb5", cursor="#ff5d73"),
    "light": dict(bg="#fbfbfa", fg="#24292f", outline="#1f4e9c", ray="#c2570c", env="#c2570c", glass="#9cc3ea", cursor="#d1243f"),
}


def _is_dark(widget: QtWidgets.QWidget) -> bool:
    return widget.palette().color(QtGui.QPalette.ColorRole.Window).lightness() < 128


class SideView(pg.PlotWidget):
    cursorMoved = QtCore.Signal(float)  # s in mm (unfolded path coordinate)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._data: SideViewData | None = None
        self._glass_gaps: tuple[bool, ...] = ()
        self._s_range = (0.0, 1.0)
        self._s = 0.0
        self._clamp = True
        self._s_z = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))  # (s knots, z knots)
        self._items: list[pg.GraphicsObject] = []
        self._ray_item = pg.PlotCurveItem()
        self._cursor = pg.InfiniteLine(angle=90, movable=True)
        self._cursor.sigPositionChanged.connect(self._on_line_moved)
        self.setLabel("bottom", "z (mm)")
        self.setLabel("left", "y (mm)")
        self.showGrid(x=True, y=True, alpha=0.15)
        self.setMenuEnabled(False)
        self.addItem(self._ray_item)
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
        self._ray_item.setPen(pg.mkPen(t["ray"], width=1))
        self._cursor.setPen(pg.mkPen(t["cursor"], width=2))
        self._cursor.setHoverPen(pg.mkPen(t["cursor"], width=4))

    def changeEvent(self, e: QtCore.QEvent) -> None:  # noqa: N802
        if e.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, "_ray_item"):
            self._apply_theme()
            if self._data is not None:
                self.set_data(self._data, self._glass_gaps)
        super().changeEvent(e)

    # -- s <-> z ------------------------------------------------------------
    def _s_to_z(self, s: float) -> float:
        ks, kz = self._s_z
        if s < ks[0]:
            return float(kz[0] + (s - ks[0]))
        if s > ks[-1]:
            return float(kz[-1] + (s - ks[-1]))
        return float(np.interp(s, ks, kz))

    def _z_to_s(self, z: float) -> float:
        ks, kz = self._s_z
        if np.any(np.diff(kz) <= 0):  # folded system: z is not monotone in s, identity fallback
            return z
        if z < kz[0]:
            return float(ks[0] + (z - kz[0]))
        if z > kz[-1]:
            return float(ks[-1] + (z - kz[-1]))
        return float(np.interp(z, kz, ks))

    # -- public API -----------------------------------------------------------
    def set_data(self, data: SideViewData | None, glass_gaps: tuple[bool, ...] = ()) -> None:
        """Redraw. ``glass_gaps[i]`` True fills between outline i and i+1 (glass flags are not in the contract)."""
        for it in self._items:
            self.removeItem(it)
        self._items.clear()
        self._data, self._glass_gaps = data, tuple(glass_gaps)
        if data is None or len(data.outlines) == 0:
            self._ray_item.setData([], [])
            self._set_s_range(data.s_range if data is not None else (0.0, 1.0))
            return
        t = self._theme
        self._s_z = self._knots(data)
        self._set_s_range(data.s_range)
        curves = []
        for o in data.outlines:
            c = pg.PlotCurveItem(o.points[:, 2], o.points[:, 1], pen=pg.mkPen(t["outline"], width=1.5))
            self.addItem(c)
            self._items.append(c)
            curves.append(c)
        glass = QtGui.QColor(t["glass"])
        glass.setAlpha(85)
        for i, on in enumerate(self._glass_gaps):
            if on and i + 1 < len(curves):
                f = pg.FillBetweenItem(curves[i], curves[i + 1], brush=pg.mkBrush(glass))
                self.addItem(f)
                self._items.append(f)
        self._draw_rays(data)
        self.autoRange()

    def _draw_rays(self, data: SideViewData) -> None:
        paths, valid = data.ray_paths, data.ray_valid
        if paths.size == 0:
            self._ray_item.setData([], [])
            return
        z, y = paths[..., 2].copy(), paths[..., 1].copy()
        z[~valid] = np.nan
        y[~valid] = np.nan
        k = z.shape[0]
        sep = np.full((k, 1), np.nan)
        self._ray_item.setData(np.concatenate([z, sep], 1).ravel(), np.concatenate([y, sep], 1).ravel(), connect="finite")
        if not valid.any():
            return
        with np.errstate(all="ignore"):
            lo, hi, zc = np.nanmin(y[valid], 0), np.nanmax(y[valid], 0), np.nanmean(z[valid], 0)
        ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(zc)
        if ok.sum() < 2:
            return
        env = QtGui.QColor(self._theme["env"])
        pen = pg.mkPen(env, width=1, style=QtCore.Qt.PenStyle.DashLine)
        a, b = pg.PlotCurveItem(zc[ok], lo[ok], pen=pen), pg.PlotCurveItem(zc[ok], hi[ok], pen=pen)
        env.setAlpha(34)
        fill = pg.FillBetweenItem(a, b, brush=pg.mkBrush(env))
        for it in (a, b, fill):
            self.addItem(it)
            self._items.append(it)

    def item_counts(self) -> dict[str, int]:
        """Plotted items by kind."""
        curves = sum(isinstance(i, pg.PlotCurveItem) for i in self._items)
        n_out = len(self._data.outlines) if self._data else 0
        xd = self._ray_item.xData
        return dict(
            outlines=n_out,
            ray_batch=int(xd is not None and len(xd) > 0),
            envelope=curves - n_out,
            fills=sum(isinstance(i, pg.FillBetweenItem) for i in self._items),
        )

    def set_cursor_s(self, s_mm: float, *, emit: bool = False) -> None:
        s = self._clamped(s_mm)
        self._s = s
        self._move_line(s)
        if emit:
            self.cursorMoved.emit(s)

    def cursor_s(self) -> float:
        return self._s

    def set_clamp(self, clamp: bool) -> None:
        self._clamp = clamp

    # -- internals ----------------------------------------------------------------
    @staticmethod
    def _knots(data: SideViewData) -> tuple[np.ndarray, np.ndarray]:
        s = np.asarray(data.vertex_s_mm, float)
        z = np.array([f.matrix[2][3] for f in data.vertex_frames], float)
        n = min(len(s), len(z))
        if n < 2:
            return np.array([0.0, 1.0]), np.array([0.0, 1.0])
        order = np.argsort(s[:n])
        return s[:n][order], z[:n][order]

    def _move_line(self, s: float) -> None:
        self._cursor.blockSignals(True)
        self._cursor.setValue(self._s_to_z(s))
        self._cursor.blockSignals(False)

    def _set_s_range(self, rng: tuple[float, float]) -> None:
        self._s_range = (float(rng[0]), float(rng[1]))
        self.set_cursor_s(self._s)

    def _clamped(self, s: float) -> float:
        lo, hi = self._s_range
        return min(max(s, lo), hi) if self._clamp else s

    def _on_line_moved(self) -> None:
        self._s = self._clamped(self._z_to_s(float(self._cursor.value())))
        self._move_line(self._s)
        self.cursorMoved.emit(self._s)
