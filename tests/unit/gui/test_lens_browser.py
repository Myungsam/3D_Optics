"""LensBrowser panel tests (pytest-qt, offscreen). The index is a fake; no archive import."""

from __future__ import annotations

import functools
import time
from pathlib import Path

import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest

from optray.contracts.engine_api import LensIndex, ManifestEntry, SessionPanel
from optray.contracts.zmx_types import LoadResult
from optray.engine.mock import MockSession
from optray.gui.lens_browser import LensBrowser

ENTRIES = [
    ManifestEntry("thorlabs", "LA1131", "Plano-convex", Path("/d/thorlabs/LA1131.zmx")),
    ManifestEntry("thorlabs", "LA1134", "Plano-convex", Path("/d/thorlabs/LA1134.zmx")),
    ManifestEntry("edmundoptics", "45-089", "Achromat", Path("/d/edmund/45-089.zmx")),
]


class FakeIndex:
    def __init__(self, entries=ENTRIES) -> None:
        self.entries = list(entries)
        self.calls: list[tuple[str, int]] = []

    def search(self, term: str, limit: int = 50) -> list[ManifestEntry]:
        self.calls.append((term, limit))
        t = term.lower()
        return [e for e in self.entries if t in e.part.lower()][:limit]


class FailingSession(MockSession):
    def open_lens(self, path: Path) -> LoadResult:
        return LoadResult(ok=False, system=None, message="boom")


@pytest.fixture
def make(qtbot):
    def factory(index=None, session=None, **kw):
        panel = functools.partial(LensBrowser, lens_index=index or FakeIndex(), **kw)(parent=None)
        qtbot.addWidget(panel)
        panel.set_session(session or MockSession())
        return panel

    return factory


def _parts(panel):
    lst = panel.findChild(QtWidgets.QListWidget)
    return [lst.item(i).text().split()[0] for i in range(lst.count())]


def test_is_session_panel(make):
    assert isinstance(make(), SessionPanel)
    assert isinstance(FakeIndex(), LensIndex)


def test_single_edit_and_list(make):
    p = make()
    assert len(p.findChildren(QtWidgets.QLineEdit)) == 1
    assert len(p.findChildren(QtWidgets.QListWidget)) == 1


def test_initial_list_shows_all_entries(make):
    assert _parts(make()) == ["LA1131", "LA1134", "45-089"]


def test_typing_filters(make):
    p = make()
    p.findChild(QtWidgets.QLineEdit).setText("la113")
    assert _parts(p) == ["LA1131", "LA1134"]
    p.findChild(QtWidgets.QLineEdit).setText("45-")
    assert _parts(p) == ["45-089"]


def test_no_match_clears_list_and_says_so(make):
    p = make()
    p.findChild(QtWidgets.QLineEdit).setText("zzz")
    assert _parts(p) == []
    assert "No matching" in p.findChild(QtWidgets.QLabel).text()


def test_result_limit_is_passed(make):
    idx = FakeIndex()
    make(idx, result_limit=2)
    assert idx.calls[-1] == ("", 2)


def test_term_is_stripped(make):
    idx = FakeIndex()
    p = make(idx)
    p.findChild(QtWidgets.QLineEdit).setText("  LA1131 ")
    assert idx.calls[-1][0] == "LA1131"


def test_activate_opens_lens_in_session(make, qtbot):
    s = MockSession()
    p = make(session=s)
    lst = p.findChild(QtWidgets.QListWidget)
    gen0 = s.generation
    with qtbot.waitSignal(p.lens_opened) as sig:
        lst.itemActivated.emit(lst.item(2))
    assert s.generation > gen0
    assert s.system.name == "45-089"
    assert isinstance(sig.args[0], LoadResult) and sig.args[0].ok
    assert "Opened 45-089" in p.findChild(QtWidgets.QLabel).text()


def test_enter_key_activates(make):
    s = MockSession()
    p = make(session=s)
    p.show()
    lst = p.findChild(QtWidgets.QListWidget)
    lst.setCurrentRow(0)
    lst.setFocus()
    gen0 = s.generation
    QTest.keyClick(lst, QtCore.Qt.Key.Key_Return)
    assert s.generation > gen0


def test_failed_open_shows_message(make, qtbot):
    p = make(session=FailingSession())
    lst = p.findChild(QtWidgets.QListWidget)
    with qtbot.waitSignal(p.lens_opened) as sig:
        lst.itemActivated.emit(lst.item(0))
    assert not sig.args[0].ok
    assert "boom" in p.findChild(QtWidgets.QLabel).text()


def test_activate_without_session_does_not_crash(qtbot):
    p = LensBrowser(lens_index=FakeIndex())
    qtbot.addWidget(p)
    lst = p.findChild(QtWidgets.QListWidget)
    lst.itemActivated.emit(lst.item(0))
    assert "No session" in p.findChild(QtWidgets.QLabel).text()


def test_set_session_replaces_session(make):
    a, b = MockSession(), MockSession()
    p = make(session=a)
    p.set_session(b)
    lst = p.findChild(QtWidgets.QListWidget)
    gb = b.generation
    lst.itemActivated.emit(lst.item(0))
    assert b.generation > gb and b.system.name == "LA1131"


def _large_index_search(make):
    big = [ManifestEntry("thorlabs", f"P{i:05d}", "c", Path(f"/d/{i}.zmx")) for i in range(6500)]
    p = make(FakeIndex(big))
    edit = p.findChild(QtWidgets.QLineEdit)
    t0 = time.perf_counter()
    edit.setText("P0649")
    return time.perf_counter() - t0, _parts(p)


def test_search_of_large_index_lists_the_matches(make):
    _, parts = _large_index_search(make)
    assert len(parts) == 10


@pytest.mark.perf  # wall-clock assert: opt-in with --perf
def test_search_of_large_index_is_fast(make):
    elapsed, _ = _large_index_search(make)
    assert elapsed < 0.5


def test_unopenable_index_shows_its_reason(qtbot):
    from optray.gui.app import _EmptyIndex

    browser = LensBrowser(lens_index=_EmptyIndex("FileNotFoundError: manifest.csv"))
    qtbot.addWidget(browser)
    assert browser._status.text() == "렌즈 목록을 열 수 없음: FileNotFoundError: manifest.csv"
    browser._edit.setText("LA1131")
    assert "manifest.csv" in browser._status.text()


def test_default_extras_with_missing_archive_carries_the_error(qtbot, monkeypatch):
    from optray.gui import app

    def boom(_root):
        raise FileNotFoundError("no manifest")

    real = app._resolve
    monkeypatch.setattr(app, "_resolve", lambda key: boom if key == "lens_index" else real(key))
    extras = app.default_extras()
    assert "no manifest" in extras["lens_browser"]["lens_index"].error
