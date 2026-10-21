"""MainWindow tests (pytest-qt, offscreen) with fake panels and MockSession."""
from __future__ import annotations

from functools import partial

import pytest
from PySide6 import QtCore, QtWidgets

from optray.contracts.engine_api import S_PANELS
from optray.engine.mock import MockSession
from optray.gui.main_window import MainWindow


class FakeSPanel(QtWidgets.QWidget):
    current_s_changed = QtCore.Signal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._s = 0.0
        self.sessions: list[object] = []

    def set_session(self, session) -> None:
        self.sessions.append(session)

    @property
    def current_s(self) -> float:
        return self._s

    def set_current_s(self, s_mm: float) -> None:
        self._s = s_mm

    def user_moves(self, s: float) -> None:
        self._s = s
        self.current_s_changed.emit(s)


class FakePanel(QtWidgets.QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.sessions: list[object] = []

    def set_session(self, session) -> None:
        self.sessions.append(session)


def _factories() -> dict:
    f = {name: partial(FakeSPanel) for name in S_PANELS}
    for name in ("source_panel", "lens_browser", "mask_tab", "lens_data_tab"):
        f[name] = partial(FakePanel)
    return f


@pytest.fixture
def window(qtbot):
    session = MockSession(step_s=0)
    w = MainWindow(session, _factories())
    qtbot.addWidget(w)
    w.show()
    yield w
    session.close()


def test_hosts_each_panel_once(window):
    for name in S_PANELS:
        assert len(window.findChildren(type(window.panels[name]))) >= 1
        assert window.panels[name].parent() is not None


def test_session_reaches_every_panel(window):
    for panel in window.panels.values():
        assert panel.sessions == [window.session]


def test_set_session_replaces_session(window):
    other = MockSession(step_s=0)
    window.set_session(other)
    assert window.session is other
    assert all(p.sessions[-1] is other for p in window.panels.values())
    other.close()


@pytest.mark.parametrize("src", S_PANELS)
def test_cursor_forwarded_to_other_s_panels(window, src):
    window.panels[src].user_moves(12.5)
    assert all(window.panels[n].current_s == 12.5 for n in S_PANELS)


def test_tabs_and_docks(window):
    titles = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert titles == ["Simulation", "Mask imaging", "Lens data"]
    assert {d.objectName() for d in window.findChildren(QtWidgets.QDockWidget)} == {
        "dock_lens_browser", "dock_source_panel"}


def test_missing_panels_tolerated(qtbot):
    w = MainWindow(MockSession(step_s=0), {"side_view": partial(FakeSPanel)})
    qtbot.addWidget(w)
    w.panels["side_view"].user_moves(3.0)
    assert w.panels["side_view"].current_s == 3.0


def test_no_session_ok(qtbot):
    w = MainWindow(panels=_factories())
    qtbot.addWidget(w)
    assert w.session is None


def test_app_factories_build_real_side_view(qtbot):
    from optray.gui.app import build_factories
    from optray.gui.side_view import SideView

    f = build_factories({"side_view": {"bogus": 1}})
    w = MainWindow(MockSession(step_s=0), {"side_view": f["side_view"]})
    qtbot.addWidget(w)
    assert isinstance(w.panels["side_view"], SideView)
