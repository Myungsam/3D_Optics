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
        "dock_lens_browser",
        "dock_source_panel",
    }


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


class _FakeIndex:
    """Stands in for the archive LensIndex: ``search`` is all the browser uses."""

    def __init__(self, entries=()) -> None:
        self.entries = list(entries)

    def search(self, term: str, limit: int = 50) -> list:
        return self.entries[:limit]


def test_default_extras_builds_all_seven_factories(qtbot):
    """Review R7 H1/M2: the extras app.main binds must satisfy every panel constructor."""
    from optray.gui.app import _PANEL_NAMES, build_factories, default_extras

    extras = default_extras(_FakeIndex())
    assert extras["lens_browser"]["lens_index"].search("x") == []  # an index instance, not the opener function
    assert callable(extras["mask_tab"]["load_mask"])
    assert len(extras["source_panel"]["presets"]) > 0
    factories = build_factories(extras)
    assert set(factories) == set(_PANEL_NAMES) and len(factories) == 7
    for name, factory in factories.items():
        panel = factory(parent=None)
        qtbot.addWidget(panel)
        assert panel is not None, name
    w = MainWindow(MockSession(step_s=0), factories)
    qtbot.addWidget(w)
    assert set(w.panels) == set(_PANEL_NAMES)
    assert w.panels["source_panel"].preset.count() > 1  # preset combo is populated (M2)
    assert w.panels["mask_tab"]._load_mask is extras["mask_tab"]["load_mask"]


def _real_window(qtbot, session, entries=()):
    from optray.gui.app import build_factories

    extras = {"lens_browser": {"lens_index": _FakeIndex(entries)}}
    w = MainWindow(session, build_factories(extras))
    qtbot.addWidget(w)
    return w


def test_opening_a_lens_refreshes_every_panel(qtbot):
    """Review R7 H2: opening a lens from the browser must redraw side view and lens data."""
    from pathlib import Path

    from optray.contracts.engine_api import ManifestEntry

    entry = ManifestEntry("thorlabs", "LA1131", "lens", Path("LA1131.zmx"))
    session = MockSession(step_s=0)
    session._system = None  # MockSession starts with a lens; this test begins without one
    w = _real_window(qtbot, session, [entry])
    side, data_tab, browser = w.panels["side_view"], w.panels["lens_data_tab"], w.panels["lens_browser"]
    assert side._data is None and data_tab.view is None
    browser._list.itemActivated.emit(browser._list.item(0))
    assert session.system is not None
    assert side._data is not None and side._data.generation == session.generation
    assert data_tab.view is not None
    assert w.panels["profile_view"].result() is not None
    session.close()


def test_pushing_a_source_refreshes_plot_panels(qtbot):
    session = MockSession(step_s=0)
    session.open_lens(__import__("pathlib").Path("x.zmx"))
    w = _real_window(qtbot, session)
    before = w.panels["side_view"]._data.generation
    w.panels["source_panel"].laser_m2.setValue(2.0)  # edit -> set_source -> source_pushed
    assert session.generation > before
    assert w.panels["side_view"]._data.generation == session.generation
    assert w.panels["profile_view"].result().generation == session.generation
    assert w.panels["source_panel"].laser_m2.value() == 2.0  # the editor itself is left alone
    session.close()


class _BrokenSectionSession(MockSession):
    def section_at(self, s_mm, *, tier="auto"):
        raise ValueError("dark field")


def test_engine_error_in_one_panel_does_not_block_the_others(qtbot):
    """Review R7 M1: a failing section fetch must not leave later panels without a session."""
    session = _BrokenSectionSession(step_s=0)
    session.open_lens(__import__("pathlib").Path("x.zmx"))
    w = _real_window(qtbot, session)
    assert w.panels["lens_data_tab"].view is not None
    assert w.panels["mask_tab"]._session is session
    assert w.panels["lens_browser"]._session is session
    assert "dark field" in w.panels["profile_view"]._status.text()
    session.close()


class _RaisingPanel(FakeSPanel):
    def set_session(self, session) -> None:
        raise RuntimeError("boom")


def test_set_session_isolates_failing_panel(qtbot):
    w = MainWindow(panels={**_factories(), "side_view": partial(_RaisingPanel)})
    qtbot.addWidget(w)
    s = MockSession(step_s=0)
    w.set_session(s)
    assert w.panels["lens_data_tab"].sessions == [s]
    s.close()


def test_status_panel_follows_session(window):
    assert window.status_panel.parent() is not None
    assert "Cache:" in window.status_panel.cache_label.text()


def test_generation_change_refreshes_lens_data_through_the_shared_path(qtbot):
    session = MockSession(step_s=0)
    w = MainWindow(session, _factories())
    qtbot.addWidget(w)
    tab = w.panels["lens_data_tab"]
    base = len(tab.sessions)
    w._poll()
    assert len(tab.sessions) == base  # same generation: nothing to do
    session.set_object_distance(123.0)
    w._poll()
    assert len(tab.sessions) == base + 1  # the lens-data tab re-attaches (and so refreshes) like every panel
    w._poll()
    assert len(tab.sessions) == base + 1
    session.close()


def test_window_creates_led_feed_and_attaches_it_to_both_views(qtbot):
    from optray.gui.app import build_factories
    from optray.gui.led_feed import LedFeed

    class Spy(LedFeed):
        sessions: list = []

        def set_session(self, session) -> None:
            Spy.sessions.append(session)
            super().set_session(session)

    import optray.gui.led_feed as mod

    orig = mod.LedFeed
    mod.LedFeed = Spy
    try:
        session = MockSession(step_s=0)
        w = MainWindow(session, build_factories({"lens_browser": {"lens_index": _FakeIndex()}}))
        qtbot.addWidget(w)
    finally:
        mod.LedFeed = orig
    assert isinstance(w.led_feed, LedFeed)
    assert w.panels["section_view"]._feed is w.led_feed
    assert w.panels["profile_view"]._feed is w.led_feed
    assert Spy.sessions == [session]
    w.set_session(session)  # a refresh hands the session to the feed again
    assert Spy.sessions == [session, session]
    session.close()


def test_led_feed_is_created_once_and_attached(qtbot, monkeypatch):
    import sys
    import types

    from optray.contracts.engine_api import ProgressUpdate
    from optray.gui import main_window as mw

    class Feed(QtCore.QObject):
        progress_updated = QtCore.Signal(object)

        def __init__(self, parent=None) -> None:
            super().__init__(parent)
            self.session = None

        def set_session(self, session) -> None:
            self.session = session

    class Viewer(FakeSPanel):
        feeds: list = []

        def attach_led_feed(self, feed) -> None:
            self.feeds.append(feed)

    mod = types.ModuleType("optray.gui.led_feed")
    mod.LedFeed = Feed
    monkeypatch.setitem(sys.modules, "optray.gui.led_feed", mod)
    f = _factories()
    f["section_view"] = partial(Viewer)
    f["profile_view"] = partial(Viewer)
    session = MockSession(step_s=0)
    w = mw.MainWindow(session, f)
    qtbot.addWidget(w)
    assert isinstance(w.led_feed, Feed) and w.led_feed.session is session
    assert Viewer.feeds == [w.led_feed, w.led_feed]
    w.led_feed.progress_updated.emit(ProgressUpdate("led", session.generation, 0.5, 1, 2, None, 1.0, 1.0, True, False))
    qtbot.waitUntil(lambda: "LED section" in w.status_panel.job_label.text(), timeout=2000)
    session.close()


def test_lens_opened_reaches_show_load_result_when_tab_has_it(qtbot):
    class Browser(FakePanel):
        lens_opened = QtCore.Signal(object)

    class Tab(FakePanel):
        def __init__(self, parent=None) -> None:
            super().__init__(parent)
            self.results: list = []

        def show_load_result(self, result) -> None:
            self.results.append(result)

    f = _factories()
    f["lens_browser"] = partial(Browser)
    f["lens_data_tab"] = partial(Tab)
    w = MainWindow(MockSession(step_s=0), f)
    qtbot.addWidget(w)
    rejected = object()  # not ok: the window must not refresh, but the tab still gets the result
    w.panels["lens_browser"].lens_opened.emit(rejected)
    assert w.panels["lens_data_tab"].results == [rejected]


def test_lens_opened_without_show_load_result_is_tolerated(qtbot):
    class Browser(FakePanel):
        lens_opened = QtCore.Signal(object)

    f = _factories()
    f["lens_browser"] = partial(Browser)
    w = MainWindow(MockSession(step_s=0), f)
    qtbot.addWidget(w)
    w.panels["lens_browser"].lens_opened.emit(object())


def test_close_stops_every_timer_and_cancels_led_and_mask_jobs(qtbot):
    from optray.gui.app import build_factories

    cancels: list = []

    class Recording(MockSession):
        def cancel(self, generation=None, kind=None) -> None:
            cancels.append((generation, kind))
            super().cancel(generation, kind)

    session = Recording(step_s=0)
    try:
        w = MainWindow(session, build_factories({"lens_browser": {"lens_index": _FakeIndex()}}))
        qtbot.addWidget(w)
        w.show()
        timers = w.findChildren(QtCore.QTimer)
        assert len(timers) > 1 and w._timer.isActive()
        for t in timers:
            t.start()  # make sure every panel timer is running when the window closes
        w.close()
        assert [t for t in timers if t.isActive()] == []
        assert (None, "led") in cancels and (None, "mask") in cancels
        assert not any(kind == "cache" for _, kind in cancels)
    finally:
        session.close()
