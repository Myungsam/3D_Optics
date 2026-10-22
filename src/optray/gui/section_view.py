"""Section view: the wave and ideal (ABCD/Gaussian q) intensity sections side by side (AC-11 GUI, AC-23), contract v1.

Consumes only ``SessionProtocol.section_at`` / ``SectionResult`` from ``optray.contracts.engine_api``.
The panel owns one z-cursor value ``current_s`` (D19, s = 0 at the SURF 1 vertex). ``set_current_s``
never emits; fetches are coalesced on the event loop so a drag costs one ``section_at`` per tick.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from optray.contracts.engine_api import SectionResult, SessionProtocol

_POLL_MS = 150  # re-fetch cadence while only a preview (or a stale generation) is on screen
_SERVABLE = ("preview_ready", "building_full", "ready")
"""Cache states in which ``section_at`` returns at once; otherwise the panel shows the state and polls (it
never blocks the GUI thread on a build)."""

_THEMES = {
    "dark": dict(bg="#14171c", fg="#c9d1d9", warn="#f2a65a", err="#ff5d73", glass=(74, 127, 181, 90), cmap="inferno"),
    "light": dict(bg="#fbfbfa", fg="#24292f", warn="#a16207", err="#d1243f", glass=(31, 78, 156, 70), cmap="viridis"),
}


def _is_dark(widget: QtWidgets.QWidget) -> bool:
    return widget.palette().color(QtGui.QPalette.ColorRole.Window).lightness() < 128


def _fmt_radius(r: object) -> str:
    """``(wx, wy)`` -> "wx x wy mm"; a missing / non-finite radius (dark field, ValueError upstream) shows a dash."""
    try:
        vals = [float(v) for v in r]  # type: ignore[union-attr]
    except (TypeError, ValueError):
        return "—"
    if len(vals) != 2:
        return "—"
    parts = [f"{v:.4g}" if math.isfinite(v) else "—" for v in vals]
    return f"{parts[0]} × {parts[1]} mm"


class SectionView(QtWidgets.QWidget):
    current_s_changed = QtCore.Signal(float)  # user moved the cursor; s in mm (unused here, the cursor is external)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._session: SessionProtocol | None = None
        self._s = 0.0
        self._s_range: tuple[float, float] | None = None  # known only once a session reports it
        self._result: SectionResult | None = None
        self._shown_generation = -1

        self._layout_widget = pg.GraphicsLayoutWidget()
        self._plots: dict[str, pg.PlotItem] = {}
        self._images: dict[str, pg.ImageItem] = {}
        self._overlays: dict[str, pg.ImageItem] = {}
        for col, key, title in ((0, "wave", "Wave"), (1, "ideal", "Ideal (ABCD / Gaussian q)")):
            plot = self._layout_widget.addPlot(row=0, col=col, title=title)
            plot.setAspectLocked(True)
            plot.setMenuEnabled(False)
            plot.setLabel("bottom", "x (mm)")
            plot.setLabel("left", "y (mm)")
            image = pg.ImageItem(axisOrder="row-major")
            overlay = pg.ImageItem(axisOrder="row-major")
            overlay.setZValue(10)
            plot.addItem(image)
            plot.addItem(overlay)
            self._plots[key], self._images[key], self._overlays[key] = plot, image, overlay
        self._plots["ideal"].setXLink(self._plots["wave"])
        self._plots["ideal"].setYLink(self._plots["wave"])

        self._header = QtWidgets.QLabel()
        self._header.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._header.setWordWrap(True)
        self._notes = QtWidgets.QLabel()
        self._notes.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._notes.setWordWrap(True)
        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addWidget(self._header)
        box.addWidget(self._layout_widget, 1)
        box.addWidget(self._notes)

        self._fetch_timer = QtCore.QTimer(self)
        self._fetch_timer.setSingleShot(True)
        self._fetch_timer.setInterval(0)
        self._fetch_timer.timeout.connect(self.refresh)
        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.setInterval(_POLL_MS)
        self._poll_timer.timeout.connect(self.refresh)

        self._apply_theme()
        self._set_message("No session")

    # -- theme --------------------------------------------------------------------
    def _apply_theme(self) -> None:
        t = _THEMES["dark" if _is_dark(self) else "light"]
        self._theme = t
        self._layout_widget.setBackground(t["bg"])
        cmap = pg.colormap.get(t["cmap"])
        for key, plot in self._plots.items():
            plot.setTitle(plot.titleLabel.text, color=t["fg"])
            for ax in ("bottom", "left"):
                a = plot.getAxis(ax)
                a.setPen(pg.mkPen(t["fg"]))
                a.setTextPen(pg.mkPen(t["fg"]))
            self._images[key].setColorMap(cmap)
        self._header.setStyleSheet(f"color: {t['fg']};")
        self._notes.setStyleSheet(f"color: {t['warn']};")

    def changeEvent(self, e: QtCore.QEvent) -> None:  # noqa: N802
        if e.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, "_notes"):
            self._apply_theme()
            if self._result is not None:
                self._draw(self._result)
        super().changeEvent(e)

    # -- SPanel API -----------------------------------------------------------------
    @property
    def current_s(self) -> float:
        return self._s

    def set_current_s(self, s_mm: float) -> None:
        """Move the cursor (clamped to the session's s range) and schedule a section fetch; never emits."""
        self._s = self._clamped(float(s_mm))
        self._fetch_timer.start()

    def set_session(self, session: SessionProtocol) -> None:
        """Attach (or replace) the session and fetch the section at the current s."""
        self._session = session
        self._shown_generation = -1  # a replacement session may count generations from scratch
        self._result = None
        self.refresh()

    # -- fetching -----------------------------------------------------------------
    def refresh(self) -> None:
        """Fetch the wave/ideal pair at ``current_s``; results older than ``session.generation`` are dropped."""
        self._fetch_timer.stop()
        session = self._session
        if session is None:
            return
        if session.system is None:
            self._poll_timer.stop()
            self._result = None
            self._clear_images()
            self._set_message("No lens loaded")
            return
        status = session.cache_status()
        if status.generation != session.generation or status.state not in _SERVABLE:
            building = status.state.startswith("building") or status.generation != session.generation
            text = "Building section…" if building else f"Section unavailable: {status.state}: {status.message}"
            self._set_message(text, error=not building)
            self._poll_timer.start()  # recover when the cache of this generation is servable
            return
        try:
            lo, hi = session.s_range()
            if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
                self._s_range = (float(lo), float(hi))
                self._s = self._clamped(self._s)
            result = session.section_at(self._s)
        except (TimeoutError, RuntimeError) as exc:  # the cache moved on meanwhile: show it, keep polling
            self._set_message(f"Section unavailable: {exc}", error=True)
            self._poll_timer.start()
            return
        except Exception as exc:  # noqa: BLE001 - the panel must survive engine errors (e.g. dark field)
            self._poll_timer.stop()
            self._set_message(f"Section unavailable: {exc}", error=True)
            return
        stale = result.generation < session.generation
        if result.generation >= self._shown_generation and not stale:
            self._shown_generation = result.generation
            self._result = result
            self._draw(result)
        # keep polling while only a preview or an outdated result is available
        if stale or result.is_preview:
            if not self._poll_timer.isActive():
                self._poll_timer.start()
        else:
            self._poll_timer.stop()

    # -- drawing ------------------------------------------------------------------
    def _clamped(self, s: float) -> float:
        if self._s_range is None:
            return s
        lo, hi = self._s_range
        return min(max(s, lo), hi)

    def _clear_images(self) -> None:
        for img in (*self._images.values(), *self._overlays.values()):
            img.clear()

    def _set_message(self, text: str, *, error: bool = False) -> None:
        self._header.setText(text)
        self._notes.setText("")
        t = self._theme
        self._header.setStyleSheet(f"color: {t['err'] if error else t['fg']};")

    def _draw(self, res: SectionResult) -> None:
        wave = np.asarray(res.wave, dtype=float)
        ideal = np.asarray(res.ideal, dtype=float)
        ny, nx = wave.shape
        # pixel i is centred at (i - n/2) * d (grid convention, same as ProfileView.chief_cuts), so the
        # image rectangle starts half a pixel before the first centre
        rect = QtCore.QRectF(
            -(0.5 * nx + 0.5) * res.dx_mm, -(0.5 * ny + 0.5) * res.dy_mm, nx * res.dx_mm, ny * res.dy_mm
        )
        fin = [a[np.isfinite(a)] for a in (wave, ideal)]
        vmax = max((float(a.max()) for a in fin if a.size), default=1.0)
        levels = (0.0, vmax if vmax > 0 else 1.0)  # shared levels keep the pair comparable
        mask = np.asarray(res.medium_mask, dtype=bool)
        tint = np.zeros((*mask.shape, 4), dtype=np.uint8)
        tint[mask] = self._theme["glass"]
        for key, arr in (("wave", wave), ("ideal", ideal)):
            img = self._images[key]
            img.setImage(arr, levels=levels)
            img.setRect(rect)
            ov = self._overlays[key]
            ov.setImage(tint, levels=(0, 255))
            ov.setRect(rect)
            ov.setVisible(bool(mask.any()))
        self._plots["wave"].autoRange()
        t = self._theme
        tier = "preview" if res.is_preview else "full"
        self._header.setStyleSheet(f"color: {t['fg']};")
        self._header.setText(
            f"s = {res.s_mm:.4g} mm · {tier} ({nx}×{ny})   "
            f"w wave {_fmt_radius(res.radius_wave_mm)}   w ideal {_fmt_radius(res.radius_ideal_mm)}"
        )
        self._notes.setText("  ".join(msg for _code, msg in res.warnings))
