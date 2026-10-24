"""Single-screen main window: side view centred, section/profile views beside it, mask and lens-data
tabs, source panel and lens browser as docks. Panels come from injected factories (no sibling imports);
the shared z cursor is forwarded between the S panels here (``SPanel`` contract, AC-23)."""

from __future__ import annotations

import importlib
import inspect
import logging
from collections.abc import Mapping
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from optray.contracts.engine_api import S_PANELS, PanelFactory, SessionPanel, SessionProtocol
from optray.gui.status_panel import StatusPanel
from optray.gui.view_controls import ViewControls

# a source edit must not reset the editor itself, the lens list or the mask tab's display. set_source still
# supersedes (cancels) a running mask job; the tab shows the cancelled update and keeps the partial image. The
# tab follows generation changes itself (MaskTab.refresh_image_plane), so its auto out_s is not stale.
_SOURCE_PUSH_SKIP = frozenset({"source_panel", "lens_browser", "mask_tab"})
_log = logging.getLogger(__name__)
POLL_INTERVAL_MS = 100
_LED_FEED = "optray.gui.led_feed:LedFeed"  # added by the gui-sections lane; absent until then
_PROGRESS_SIGNAL = "progress_updated"  # optional Signal(ProgressUpdate) on the LED feed and on panels
_TAB_TITLES = {"mask_tab": "Mask imaging", "lens_data_tab": "Lens data"}
_DOCKS = (
    ("lens_browser", "Lens browser", QtCore.Qt.DockWidgetArea.LeftDockWidgetArea),
    ("source_panel", "Source", QtCore.Qt.DockWidgetArea.RightDockWidgetArea),
)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(
        self,
        session: SessionProtocol | None = None,
        panels: Mapping[str, PanelFactory] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Optical Ray Simulation")
        self._session: SessionProtocol | None = None
        self.panels: dict[str, SessionPanel] = {}
        factories = dict(panels or {})
        for name, factory in factories.items():
            self.panels[name] = factory(parent=self)

        self.view_controls = ViewControls(self)
        self.view_controls.changed.connect(self._on_view_controls_changed)
        self.status_panel = StatusPanel(self)
        self.statusBar().addPermanentWidget(self.status_panel, 1)
        self.led_feed = self._make_led_feed()
        self._last_generation: int | None = None

        tabs = QtWidgets.QTabWidget(self)
        tabs.addTab(self._build_simulation_page(), "Simulation")
        for name, title in _TAB_TITLES.items():
            if name in self.panels:
                tabs.addTab(self._widget(name), title)
        self.tabs = tabs
        self.setCentralWidget(tabs)

        for name, title, area in _DOCKS:
            if name in self.panels:
                dock = QtWidgets.QDockWidget(title, self)
                dock.setObjectName(f"dock_{name}")
                dock.setWidget(self._widget(name))
                self.addDockWidget(area, dock)

        for name in S_PANELS:
            if name in self.panels:
                self.panels[name].current_s_changed.connect(lambda s, src=name: self._forward_s(src, float(s)))
        # nothing else tells the panels that the session state changed under them (lens opened, source set)
        for name, signal_name, slot in (
            ("lens_browser", "lens_opened", self._on_lens_opened),
            ("source_panel", "source_pushed", lambda _src: self._refresh_all(skip=_SOURCE_PUSH_SKIP)),
        ):
            signal = getattr(self.panels.get(name), signal_name, None)
            if signal is not None:
                signal.connect(slot)

        self._wire_led_feed()
        # the status strip and the lens-data refresh poll cheap getters; nothing here waits for the engine
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(POLL_INTERVAL_MS)
        self._timer.timeout.connect(self._poll)
        self._timer.start()

        # the lens-data tab explains a rejected load (reason text); older tabs without the slot are skipped
        show = getattr(self.panels.get("lens_data_tab"), "show_load_result", None)
        opened = getattr(self.panels.get("lens_browser"), "lens_opened", None)
        if callable(show) and opened is not None:
            opened.connect(show)

        if session is not None:
            self.set_session(session)

    def _make_led_feed(self) -> Any | None:
        """One shared ``LedFeed`` when the module exists; ``None`` (a no-op) before gui-sections lands."""
        mod, attr = _LED_FEED.split(":")
        try:
            cls = getattr(importlib.import_module(mod), attr)
        except (ImportError, AttributeError):
            return None
        try:
            return cls(parent=self) if "parent" in inspect.signature(cls).parameters else cls()
        except Exception:  # noqa: BLE001 - the LED path is optional; the laser path must still start
            _log.exception("LedFeed could not be created")
            return None

    def _wire_led_feed(self) -> None:
        feed = self.led_feed
        if feed is not None:
            for panel in self.panels.values():
                attach = getattr(panel, "attach_led_feed", None)
                if callable(attach):
                    attach(feed)
        for source in (feed, *self.panels.values()):
            signal = getattr(source, _PROGRESS_SIGNAL, None)
            if hasattr(signal, "connect"):
                signal.connect(self.status_panel.report_progress)

    def _poll(self) -> None:
        session = self._session
        if session is None:
            return
        self.status_panel.poll()
        if session.generation != self._last_generation:
            # a setter ran outside the window's own paths: the same refresh as a source push
            self._refresh_all(skip=_SOURCE_PUSH_SKIP)

    def _on_view_controls_changed(self) -> None:
        self._refresh_all(skip=_SOURCE_PUSH_SKIP)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        """Stop the poll, panel and feed timers and the LED/mask jobs; the session itself belongs to the owner."""
        for timer in self.findChildren(QtCore.QTimer):
            timer.stop()
        session = self._session
        if session is not None:
            for kind in ("led", "mask"):
                try:
                    session.cancel(None, kind)
                except Exception:  # noqa: BLE001 - closing must not raise
                    _log.exception("cancel(%s) failed on close", kind)
        super().closeEvent(event)

    def _widget(self, name: str) -> QtWidgets.QWidget:
        w = self.panels[name]
        assert isinstance(w, QtWidgets.QWidget), f"panel {name} is not a QWidget"
        return w

    def _build_simulation_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.view_controls)
        side = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        if "side_view" in self.panels:
            side.addWidget(self._widget("side_view"))
        lower = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        for name in ("section_view", "profile_view"):
            if name in self.panels:
                lower.addWidget(self._widget(name))
        if lower.count():
            side.addWidget(lower)
        column.addWidget(side, 1)
        return page

    @property
    def session(self) -> SessionProtocol | None:
        return self._session

    def set_session(self, session: SessionProtocol) -> None:
        self._session = session
        self._refresh_all()

    def _refresh_all(self, skip: frozenset[str] = frozenset()) -> None:
        """Re-attach the current session to every panel (each re-fetches), then restart everyone at the
        side view's s. One failing panel must not leave the others without a session."""
        session = self._session
        if session is None:
            return
        self._last_generation = session.generation
        feed_set = getattr(self.led_feed, "set_session", None)
        if callable(feed_set):
            try:
                feed_set(session)
            except Exception:  # noqa: BLE001
                _log.exception("LedFeed failed to attach the session")
        self.status_panel.set_session(session)
        self.view_controls.set_session(session)
        for name, panel in self.panels.items():
            if name in skip:
                continue
            try:
                panel.set_session(session)
            except Exception:  # noqa: BLE001 - isolate panels from each other's engine errors
                _log.exception("panel %s failed to attach the session", name)
        if "side_view" in self.panels:  # the side view owns the cursor; start everyone at its s
            self._forward_s("side_view", self.panels["side_view"].current_s)

    def _on_lens_opened(self, result: object) -> None:
        if getattr(result, "ok", False):
            self.view_controls.refresh(reset_auto=True)  # open_lens restored the automatic z end
            self._refresh_all()

    def _forward_s(self, source: str, s_mm: float) -> None:
        for name in S_PANELS:
            if name != source and name in self.panels:
                try:
                    self.panels[name].set_current_s(s_mm)
                except Exception:  # noqa: BLE001
                    _log.exception("panel %s failed to move to s = %s", name, s_mm)
