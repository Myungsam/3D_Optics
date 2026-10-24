"""Side-view widget with a draggable z cursor (plan M7, AC-7 rendering, AC-23), contract v1.

Consumes only ``SideViewData`` from ``optray.contracts.engine_api``. Everything is drawn in the
display coordinates (s, h): s is the unfolded path coordinate (D19, s = 0 at the SURF 1 vertex)
and h the transverse coordinate in the chosen plane (F-gui-4). The cursor lives directly on s.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from optray.contracts.engine_api import FanKind, SessionProtocol, SideViewData

DEFAULT_N_RAYS = 11
DEFAULT_FIELDS: tuple[tuple[float, float], ...] = ((0.0, 0.0),)
MAX_N_RAYS = 201
_FIELDS_TIP = "Fields as 'x, y; x, y': object-plane mm for a finite object, degrees at infinity"
_FANS: tuple[tuple[str, FanKind], ...] = (("Meridional", "meridional"), ("Spiral", "full"))

# Per-field ray colours: distinguishable on both backgrounds.
_THEMES = {
    "dark": dict(
        bg="#14171c",
        fg="#c9d1d9",
        outline="#7aa2f7",
        env="#9aa5b1",
        glass="#4a7fb5",
        cursor="#ff5d73",
        fail="#ff5d73",
        fields=["#f2a65a", "#6ee7b7", "#c4a7ff", "#fde68a", "#f0abfc", "#7dd3fc"],
    ),
    "light": dict(
        bg="#fbfbfa",
        fg="#24292f",
        outline="#1f4e9c",
        env="#57606a",
        glass="#9cc3ea",
        cursor="#d1243f",
        fail="#d1243f",
        fields=["#c2570c", "#0f766e", "#6d28d9", "#a16207", "#be185d", "#0369a1"],
    ),
}


def _is_dark(widget: QtWidgets.QWidget) -> bool:
    return widget.palette().color(QtGui.QPalette.ColorRole.Window).lightness() < 128


def _extend_to_end(sh: np.ndarray, valid: np.ndarray, s_end: float) -> np.ndarray:
    """``sh`` with one more column: each valid ray continued straight to ``s = s_end``.

    The continuation follows the last segment of positive length (the image surface can coincide with the
    previous one). Pure drawing geometry: rays that failed, or whose last segment does not advance in s, stay NaN.
    """
    out = np.full((sh.shape[0], 1, 2), np.nan)
    last = sh[:, -1]
    for r in np.flatnonzero(valid & np.isfinite(last).all(axis=1) & (last[:, 0] < s_end)):
        for j in range(sh.shape[1] - 2, -1, -1):
            seg = last[r] - sh[r, j]
            if np.isfinite(seg).all() and seg[0] > 1e-9:
                out[r, 0] = last[r] + seg * ((s_end - last[r, 0]) / seg[0])
                break
    return np.concatenate([sh, out], axis=1)


def _polygon_item(poly: np.ndarray, brush: QtGui.QColor, pen: QtGui.QPen) -> QtWidgets.QGraphicsPathItem:
    path = QtGui.QPainterPath(QtCore.QPointF(float(poly[0, 0]), float(poly[0, 1])))
    for x, y in poly[1:]:
        path.lineTo(float(x), float(y))
    path.closeSubpath()
    item = QtWidgets.QGraphicsPathItem(path)
    item.setBrush(QtGui.QBrush(brush))
    item.setPen(pen)
    return item


def parse_fields(text: str) -> tuple[tuple[float, float], ...]:
    """``"0,0; 0,5"`` -> ``((0.0, 0.0), (0.0, 5.0))``. Pairs are ``;`` separated, x and y by ``,`` or space.
    Raises ``ValueError`` on empty text, a malformed pair or a non-finite number."""
    out: list[tuple[float, float]] = []
    for part in text.replace("\n", ";").split(";"):
        if not part.strip():
            continue
        nums = part.replace(",", " ").split()
        if len(nums) != 2:
            raise ValueError(f"field needs 'x, y', got {part.strip()!r}")
        x, y = float(nums[0]), float(nums[1])
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError(f"field must be finite, got {part.strip()!r}")
        out.append((x, y))
    if not out:
        raise ValueError("at least one field is required")
    return tuple(out)


class _Controls(QtWidgets.QFrame):
    """Ray-fan controls overlaid on the plot: fan kind, ray count, field list."""

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("sideViewControls")
        self.setAutoFillBackground(True)
        self.fan = QtWidgets.QComboBox()
        for label, kind in _FANS:
            self.fan.addItem(label, kind)
        self.fan.setAccessibleName("Ray fan")
        self.n_rays = QtWidgets.QSpinBox()
        self.n_rays.setRange(1, MAX_N_RAYS)
        self.n_rays.setValue(DEFAULT_N_RAYS)
        self.n_rays.setAccessibleName("Number of rays")
        self.fields = QtWidgets.QLineEdit("0, 0")
        self.fields.setAccessibleName("Field list")
        self.fields.setToolTip(_FIELDS_TIP)
        self.fields.setMinimumWidth(130)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(6, 3, 6, 3)
        for label, widget in (("Fan", self.fan), ("Rays", self.n_rays), ("Fields", self.fields)):
            lay.addWidget(QtWidgets.QLabel(label))
            lay.addWidget(widget)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)
        self._sync_odd_rule()
        self.fan.currentIndexChanged.connect(lambda _i: self._sync_odd_rule())
        self.n_rays.valueChanged.connect(self._enforce_odd)

    @property
    def fan_kind(self) -> FanKind:
        return self.fan.currentData()

    @property
    def odd_only(self) -> bool:
        return self.fan_kind == "meridional"

    def _sync_odd_rule(self) -> None:
        # the meridional fan always contains the chief ray, so its count is odd (v1.7); the spiral fan takes any count
        self.n_rays.setSingleStep(2 if self.odd_only else 1)
        self._enforce_odd(self.n_rays.value())

    def _enforce_odd(self, value: int) -> None:
        if self.odd_only and value % 2 == 0:
            self.n_rays.setValue(value + 1 if value < MAX_N_RAYS else value - 1)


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
        self._fields = DEFAULT_FIELDS
        self._cursor = pg.InfiniteLine(angle=90, movable=True)
        self._cursor.sigPositionChanged.connect(self._on_line_moved)
        self.setLabel("bottom", "s (mm)")
        self.setLabel("left", "y (mm)")
        self.showGrid(x=True, y=True, alpha=0.15)
        self.setMenuEnabled(False)
        self.addItem(self._fail_item)
        self.addItem(self._cursor)
        self.controls = _Controls(self)
        self.controls.fan.currentIndexChanged.connect(lambda _i: self.refresh())
        # an even meridional count is corrected to odd inside valueChanged (a nested emission refreshes); skip it here
        self.controls.n_rays.valueChanged.connect(
            lambda v: None if (self.controls.odd_only and v % 2 == 0) else self.refresh()
        )
        self.controls.fields.editingFinished.connect(self._on_fields_edited)
        self._apply_theme()
        self._place_controls()

    # -- ray-fan settings -----------------------------------------------------
    @property
    def fan(self) -> FanKind:
        return self.controls.fan_kind

    @property
    def n_rays(self) -> int:
        return self.controls.n_rays.value()

    @property
    def fields(self) -> tuple[tuple[float, float], ...]:
        return self._fields

    def _on_fields_edited(self) -> None:
        edit = self.controls.fields
        try:
            fields = parse_fields(edit.text())
        except ValueError as exc:
            edit.setStyleSheet(f"QLineEdit {{ border: 1px solid {self._theme['fail']}; }}")
            edit.setToolTip(f"Invalid field list: {exc}")
            return
        edit.setStyleSheet("")
        edit.setToolTip(_FIELDS_TIP)
        if fields != self._fields:
            self._fields = fields
            self.refresh()

    def _place_controls(self) -> None:
        self.controls.adjustSize()
        self.controls.move(8, 8)
        self.controls.raise_()

    def resizeEvent(self, e: QtGui.QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(e)
        if hasattr(self, "controls"):  # fired from inside PlotWidget.__init__ as well
            self._place_controls()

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
        drawn = _extend_to_end(sh, np.asarray(data.ray_valid, bool), float(data.s_range[1]))
        sep = np.full((drawn.shape[0], 1), np.nan)
        xs, ys = np.concatenate([drawn[..., 0], sep], 1), np.concatenate([drawn[..., 1], sep], 1)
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
            data = session.side_view(self.n_rays, **self._fan_kwargs())
        except Exception as exc:  # noqa: BLE001 - the panel must survive engine errors
            self.setTitle(f"Side view unavailable: {exc}", color=self._theme["fg"])
            return
        self.setTitle(None)
        if data.generation >= session.generation:
            self.set_data(data)

    def _fan_kwargs(self) -> dict[str, object]:
        # only non-default settings are passed, so a session that predates the fan options still works
        kwargs: dict[str, object] = {}
        if self._fields != DEFAULT_FIELDS:
            kwargs["fields"] = self._fields
        if self.fan != "meridional":
            kwargs["fan"] = self.fan
        return kwargs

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
