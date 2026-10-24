"""Section view: the wave and ideal (ABCD/Gaussian q) intensity sections side by side (AC-11 GUI, AC-23), contract v1.

Consumes ``SessionProtocol.section_at`` / ``SectionResult`` from ``optray.contracts.engine_api``.
The panel owns one z-cursor value ``current_s`` (D19, s = 0 at the SURF 1 vertex). ``set_current_s``
never emits; fetches are coalesced on the event loop so a drag costs one ``section_at`` per tick.

Laser: the panel never blocks the GUI thread. It calls ``section_at`` only while ``cache_status()`` of the
current generation is servable (``preview_ready``, ``building_full``, ``ready``, and ``failed`` /
``cancelled``, where the session still serves the preview or raises at once, R3a M1) and polls while a
build runs or only a preview is shown. Results older than ``session.generation`` are dropped. An ``idle``
cache is shown neutrally without polling. A badge marks a preview section; warnings go to the notes.

LED (R3a L3): with an LED source the panel asks the attached ``LedFeed`` (``attach_led_feed``) for the
section at the cursor and draws what the feed delivers; the ideal panel shows "no ABCD reference for LED".
Without a feed it shows the session's idle reason neutrally and does not poll.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from optray.contracts.engine_api import ProgressUpdate, SectionResult, SessionProtocol
from optray.contracts.source_imaging_types import LedSource
from optray.gui.led_feed import NO_ABCD_FOR_LED

_POLL_MS = 150  # re-fetch cadence while only a preview (or a stale generation) is on screen
_SERVABLE = ("preview_ready", "building_full", "ready", "failed", "cancelled")
"""Cache states in which ``section_at`` returns at once (after a failed/cancelled full build: the preview, or
``RuntimeError``); otherwise the panel shows the state and polls (it never blocks the GUI thread on a build)."""
_TERMINAL = ("failed", "cancelled")
_TITLES = {"wave": "Wave", "ideal": "Ideal (ABCD / Gaussian q)"}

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
        self._note = ""  # status note drawn with _result (e.g. "full section failed: ..."), kept for redraws
        self._message: tuple[str, bool] | None = None  # (text, error) while a status message is shown
        self._shown_generation = -1
        self._feed = None  # gui.led_feed.LedFeed, duck-typed (request, result, section_updated, progress_updated)

        self._layout_widget = pg.GraphicsLayoutWidget()
        self._plots: dict[str, pg.PlotItem] = {}
        self._images: dict[str, pg.ImageItem] = {}
        self._overlays: dict[str, pg.ImageItem] = {}
        for col, (key, title) in enumerate(_TITLES.items()):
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
        self._badge = QtWidgets.QLabel()  # "preview" while the section is a preview tier
        self._badge.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._badge.hide()
        self._notes = QtWidgets.QLabel()
        self._notes.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._notes.setWordWrap(True)
        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        top = QtWidgets.QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self._header, 1)
        top.addWidget(self._badge, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        box.addLayout(top)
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
        self._badge.setStyleSheet(
            f"color: {t['warn']}; border: 1px solid {t['warn']}; border-radius: 3px; padding: 0 4px;"
        )

    def changeEvent(self, e: QtCore.QEvent) -> None:  # noqa: N802
        if e.type() == QtCore.QEvent.Type.PaletteChange and hasattr(self, "_notes"):
            self._apply_theme()
            message = self._message  # the redraw below must not replace a message shown over the old picture
            if self._result is not None:
                self._draw(self._result, led=self._led_mode(), note=self._note)
            if message is not None:
                self._set_message(message[0], error=message[1])
        super().changeEvent(e)

    # -- SPanel API -----------------------------------------------------------------
    @property
    def current_s(self) -> float:
        return self._s

    def set_current_s(self, s_mm: float) -> None:
        """Move the cursor (clamped to the session's current s range) and schedule a section fetch; never emits."""
        self._s = float(s_mm)
        if self._session is not None:
            try:  # the range, not a cached copy: set_s_end (v1.14) may have moved the end since the last fetch
                self._update_s_range(self._session)
            except Exception:  # noqa: BLE001 - the fetch reports it
                pass
        self._s = self._clamped(self._s)
        self._fetch_timer.start()

    def set_session(self, session: SessionProtocol) -> None:
        """Attach (or replace) the session and fetch the section at the current s."""
        self._session = session
        self._shown_generation = -1  # a replacement session may count generations from scratch
        self._result = None
        self.refresh()

    def attach_led_feed(self, feed: object) -> None:
        """Take LED sections from ``feed`` (``gui.led_feed.LedFeed``); ``main_window`` passes its one feed."""
        if feed is self._feed:
            return
        if self._feed is not None:
            self._feed.section_updated.disconnect(self._on_led_section)
            self._feed.progress_updated.disconnect(self._on_led_progress)
        self._feed = feed
        feed.section_updated.connect(self._on_led_section)  # type: ignore[attr-defined]
        feed.progress_updated.connect(self._on_led_progress)  # type: ignore[attr-defined]
        if self._led_mode():
            self._fetch_timer.start()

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
        if self._led_mode():
            self._poll_timer.stop()  # LED sections come from the feed, never from the cache
            self._refresh_led(session)
            return
        try:  # v1.14: the z end is user-settable, so the cursor follows the range even while a cache builds
            self._update_s_range(session)
        except Exception:  # noqa: BLE001 - the section_at path below reports it
            pass
        status = session.cache_status()
        current = status.generation == session.generation
        if current and status.state == "idle":  # nothing is built until a setter runs
            self._poll_timer.stop()
            self._set_message(f"No section: {status.message}" if status.message else "No section")
            return
        if not current or status.state not in _SERVABLE:
            building = status.state.startswith("building") or not current
            text = "Building section…" if building else f"Section unavailable: {status.state}: {status.message}"
            self._set_message(text, error=not building)
            self._poll_timer.start()  # recover when the cache of this generation is servable
            return
        terminal = status.state in _TERMINAL
        try:
            self._update_s_range(session)
            result = session.section_at(self._s)
        except (TimeoutError, RuntimeError) as exc:  # the cache moved on meanwhile, or ended without a preview
            self._set_message(f"Section unavailable: {exc}", error=True)
            if terminal:
                self._poll_timer.stop()
            else:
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
            self._draw(result, note=f"full section {status.state}: {status.message}" if terminal else "")
        # keep polling while only a preview or an outdated result is available; a terminal state ends it
        if not terminal and (stale or result.is_preview):
            if not self._poll_timer.isActive():
                self._poll_timer.start()
        else:
            self._poll_timer.stop()

    def _update_s_range(self, session: SessionProtocol) -> None:
        lo, hi = session.s_range()
        if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
            self._s_range = (float(lo), float(hi))
            self._s = self._clamped(self._s)

    # -- LED ------------------------------------------------------------------------
    def _led_mode(self) -> bool:
        return isinstance(getattr(self._session, "source", None), LedSource)

    def _refresh_led(self, session: SessionProtocol) -> None:
        feed = self._feed
        if feed is None:  # R3a L3: the reason, neutrally; nothing will arrive, so no polling
            status = session.cache_status()
            reason = status.message if status.state == "idle" and status.message else "LED source"
            self._set_message(f"No section: {reason}")
            return
        try:
            self._update_s_range(session)
        except Exception as exc:  # noqa: BLE001
            self._set_message(f"Section unavailable: {exc}", error=True)
            return
        feed.request(self._s)  # type: ignore[attr-defined]
        res = feed.result()  # type: ignore[attr-defined]
        if res is not None and res.generation == session.generation:
            self._on_led_section(res)
        elif self._result is None or self._result.generation != session.generation:
            self._result = None
            self._clear_images()
            self._set_message("Computing LED section…")

    def _on_led_section(self, res: SectionResult) -> None:
        session = self._session
        if session is None or not self._led_mode() or res.generation < session.generation or res is self._result:
            return
        self._shown_generation = res.generation
        self._result = res
        self._draw(res, led=True)

    def _on_led_progress(self, upd: ProgressUpdate) -> None:
        session = self._session
        if session is None or not self._led_mode() or upd.generation < session.generation or not upd.done:
            return
        if upd.failed:
            self._set_message(f"LED section failed: {upd.message}", error=True)
        elif upd.cancelled:
            self._set_message("LED section cancelled")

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
        self._message = (text, error)
        self._header.setText(text)
        self._notes.setText("")
        self._badge.hide()
        t = self._theme
        self._header.setStyleSheet(f"color: {t['err'] if error else t['fg']};")

    def _draw(self, res: SectionResult, *, led: bool = False, note: str = "") -> None:
        self._note = note
        self._message = None
        wave = np.asarray(res.wave, dtype=float)
        ideal = np.asarray(res.ideal, dtype=float)
        ny, nx = wave.shape
        # pixel i is centred at (i - n/2) * d (grid convention, same as ProfileView.chief_cuts), so the
        # image rectangle starts half a pixel before the first centre
        rect = QtCore.QRectF(
            -(0.5 * nx + 0.5) * res.dx_mm, -(0.5 * ny + 0.5) * res.dy_mm, nx * res.dx_mm, ny * res.dy_mm
        )
        fin = [a[np.isfinite(a)] for a in ((wave,) if led else (wave, ideal))]
        vmax = max((float(a.max()) for a in fin if a.size), default=1.0)
        levels = (0.0, vmax if vmax > 0 else 1.0)  # shared levels keep the pair comparable
        mask = np.asarray(res.medium_mask, dtype=bool)
        tint = np.zeros((*mask.shape, 4), dtype=np.uint8)
        tint[mask] = self._theme["glass"]
        for key, arr in (("wave", wave), ("ideal", ideal)):
            img, ov = self._images[key], self._overlays[key]
            if led and key == "ideal":  # no ABCD reference for an LED: the panel stays empty
                img.clear()
                ov.clear()
                continue
            img.setImage(arr, levels=levels)
            img.setRect(rect)
            ov.setImage(tint, levels=(0, 255))
            ov.setRect(rect)
            ov.setVisible(bool(mask.any()))
        self._plots["wave"].autoRange()
        t = self._theme
        self._plots["ideal"].setTitle(f"Ideal: {NO_ABCD_FOR_LED}" if led else _TITLES["ideal"], color=t["fg"])
        tier = "preview" if res.is_preview else "full"
        self._header.setStyleSheet(f"color: {t['fg']};")
        if led:
            self._header.setText(
                f"s = {res.s_mm:.4g} mm · LED {tier} ({nx}×{ny})   w {_fmt_radius(res.radius_wave_mm)}"
            )
        else:
            self._header.setText(
                f"s = {res.s_mm:.4g} mm · {tier} ({nx}×{ny})   "
                f"w wave {_fmt_radius(res.radius_wave_mm)}   w ideal {_fmt_radius(res.radius_ideal_mm)}"
            )
        self._badge.setText("LED preview" if led else "preview")
        self._badge.setVisible(res.is_preview)
        notes = ([note] if note else []) + list(dict.fromkeys(msg for _code, msg in res.warnings))
        self._notes.setText("  ".join(notes))
