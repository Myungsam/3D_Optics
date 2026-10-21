"""Single-screen main window: side view centred, section/profile views beside it, mask and lens-data
tabs, source panel and lens browser as docks. Panels come from injected factories (no sibling imports);
the shared z cursor is forwarded between the S panels here (``SPanel`` contract, AC-23)."""
from __future__ import annotations

import logging
from collections.abc import Mapping

from PySide6 import QtCore, QtWidgets

from optray.contracts.engine_api import S_PANELS, PanelFactory, SessionPanel, SessionProtocol

# a source edit must not reset the editor itself, the lens list or a running mask job
_SOURCE_PUSH_SKIP = frozenset({"source_panel", "lens_browser", "mask_tab"})
_log = logging.getLogger(__name__)
_TAB_TITLES = {"mask_tab": "Mask imaging", "lens_data_tab": "Lens data"}
_DOCKS = (("lens_browser", "Lens browser", QtCore.Qt.DockWidgetArea.LeftDockWidgetArea),
          ("source_panel", "Source", QtCore.Qt.DockWidgetArea.RightDockWidgetArea))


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

        if session is not None:
            self.set_session(session)

    def _widget(self, name: str) -> QtWidgets.QWidget:
        w = self.panels[name]
        assert isinstance(w, QtWidgets.QWidget), f"panel {name} is not a QWidget"
        return w

    def _build_simulation_page(self) -> QtWidgets.QWidget:
        side = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        if "side_view" in self.panels:
            side.addWidget(self._widget("side_view"))
        lower = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        for name in ("section_view", "profile_view"):
            if name in self.panels:
                lower.addWidget(self._widget(name))
        if lower.count():
            side.addWidget(lower)
        return side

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
            self._refresh_all()

    def _forward_s(self, source: str, s_mm: float) -> None:
        for name in S_PANELS:
            if name != source and name in self.panels:
                try:
                    self.panels[name].set_current_s(s_mm)
                except Exception:  # noqa: BLE001
                    _log.exception("panel %s failed to move to s = %s", name, s_mm)
