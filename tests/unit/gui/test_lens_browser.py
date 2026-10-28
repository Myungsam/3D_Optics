"""LensBrowser panel tests (pytest-qt, offscreen): a list of hand-picked ZMX files. The file dialog is
an injected picker; the session is MockSession (or a subclass that fails for chosen paths)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest

from optray.contracts.engine_api import SessionPanel
from optray.contracts.zmx_types import LoadResult, RejectReason
from optray.engine.mock import MockSession
from optray.gui.lens_browser import LensBrowser

_ROLE = QtCore.Qt.ItemDataRole.UserRole


class FailingSession(MockSession):
    """Rejects every path whose stem is in ``bad`` (like ``Session.open_lens``: the old lens stays)."""

    def __init__(self, bad=("BAD",), **kw) -> None:
        super().__init__(**kw)
        self.bad = set(bad)
        self.opened: list[Path] = []

    def open_lens(self, path: Path) -> LoadResult:
        self.opened.append(Path(path))
        if Path(path).stem in self.bad:
            return LoadResult(ok=False, system=None, message="boom", reason=RejectReason.IO_ERROR)
        return super().open_lens(path)


class Picker:
    """Stands in for the file dialog: returns the queued picks in turn and records the start folders."""

    def __init__(self, *picks) -> None:
        self.picks = [list(p) for p in picks]
        self.calls: list[tuple[object, Path | None]] = []

    def __call__(self, parent, start_dir):
        self.calls.append((parent, start_dir))
        return self.picks.pop(0) if self.picks else []


@pytest.fixture
def make(qtbot):
    def factory(session=None, attach=True, **kw):
        panel = LensBrowser(parent=None, **kw)
        qtbot.addWidget(panel)
        if attach:
            panel.set_session(session if session is not None else MockSession(step_s=0))
        return panel

    return factory


def _list(panel) -> QtWidgets.QListWidget:
    return panel.findChild(QtWidgets.QListWidget)


def _texts(panel) -> list[str]:
    lst = _list(panel)
    return [lst.item(i).text() for i in range(lst.count())]


def _button(panel, name) -> QtWidgets.QPushButton:
    return next(b for b in panel.findChildren(QtWidgets.QPushButton) if b.accessibleName() == name)


def _status(panel) -> str:
    return panel.findChild(QtWidgets.QLabel).text()


def test_is_session_panel(make):
    assert isinstance(make(), SessionPanel)


def test_widgets_add_list_remove_status_and_no_search_box(make):
    p = make()
    assert p.findChildren(QtWidgets.QLineEdit) == []
    assert len(p.findChildren(QtWidgets.QListWidget)) == 1
    assert _list(p).accessibleName() == "Loaded lenses"
    assert _button(p, "Add ZMX files").text() == "ZMX 파일 추가…"
    assert _button(p, "Remove from list").text() == "목록에서 제거"
    assert _list(p).count() == 0


def test_add_files_opens_lists_and_selects(make, tmp_path):
    s = MockSession(step_s=0)
    p = make(s)
    path = tmp_path / "LA1131.zmx"
    gen0 = s.generation
    results = p.add_files([path])
    assert [r.ok for r in results] == [True]
    assert s.generation > gen0 and s.system.name == "LA1131"
    assert _texts(p) == ["LA1131"]
    item = _list(p).item(0)
    assert item.data(_ROLE) == path.resolve()
    assert item.toolTip() == str(path.resolve())
    assert _list(p).currentItem() is item
    assert _status(p) == "Opened LA1131 (1 warning(s))"  # MockSession reports one warning


def test_item_text_carries_the_zmx_system_name(make, tmp_path):
    class Named(MockSession):
        def open_lens(self, path):
            r = super().open_lens(path)
            return LoadResult(ok=True, system=replace(r.system, name="N-BK7 Plano-Convex Lens"), message=r.message)

    p = make(Named(step_s=0))
    p.add_files([tmp_path / "LA1131.zmx"])
    assert _texts(p) == ["LA1131    N-BK7 Plano-Convex Lens"]
    assert _status(p) == "Opened LA1131"


def test_add_button_adds_picked_files_in_order(make, tmp_path):
    s = FailingSession(step_s=0)
    picks = [tmp_path / "LA1131.zmx", tmp_path / "45-089.zmx", tmp_path / "AL100200G.zmx"]
    picker = Picker(picks)
    p = make(s, pick_files=picker)
    QTest.mouseClick(_button(p, "Add ZMX files"), QtCore.Qt.MouseButton.LeftButton)
    assert picker.calls == [(p, None)]
    assert s.opened == picks
    assert _texts(p) == ["LA1131", "45-089", "AL100200G"]
    assert _list(p).currentRow() == 2 and s.system.name == "AL100200G"  # the last ok file ends up current
    assert _status(p).startswith("Opened 3 lens(es)")


def test_cancelled_pick_changes_nothing(make):
    picker = Picker([])
    p = make(pick_files=picker)
    before = _status(p)
    _button(p, "Add ZMX files").click()
    assert len(picker.calls) == 1 and _list(p).count() == 0 and _status(p) == before


def test_next_dialog_starts_in_the_folder_of_the_last_pick(make, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    picker = Picker([a / "LA1131.zmx", b / "45-089.zmx"], [a / "AL100200G.zmx"])
    p = make(pick_files=picker, start_dir=tmp_path)
    _button(p, "Add ZMX files").click()
    _button(p, "Add ZMX files").click()
    _button(p, "Add ZMX files").click()  # an empty (cancelled) pick keeps the folder
    assert [c[1] for c in picker.calls] == [tmp_path, b, a]


def test_duplicate_is_not_listed_twice_but_reopened_and_selected(make, tmp_path, qtbot):
    s = MockSession(step_s=0)
    p = make(s)
    la = tmp_path / "LA1131.zmx"
    p.add_files([la, tmp_path / "45-089.zmx"])
    gen = s.generation
    with qtbot.waitSignal(p.lens_opened) as sig:
        results = p.add_files([tmp_path / "x" / ".." / "LA1131.zmx"])  # same file, other spelling
    assert sig.args[0].ok and [r.ok for r in results] == [True]
    assert _texts(p) == ["LA1131", "45-089"]
    assert _list(p).currentRow() == 0
    assert s.generation > gen and s.system.name == "LA1131"


def test_failed_file_is_not_listed_but_signal_and_status_say_why(make, tmp_path, qtbot):
    s = FailingSession(step_s=0)
    p = make(s)
    p.add_files([tmp_path / "LA1131.zmx"])
    with qtbot.waitSignal(p.lens_opened) as sig:
        results = p.add_files([tmp_path / "BAD.zmx"])
    assert not sig.args[0].ok and sig.args[0].message == "boom"
    assert [r.ok for r in results] == [False]
    assert _texts(p) == ["LA1131"]
    assert s.system.name == "LA1131"  # the session kept the previous lens
    assert _status(p) == "Cannot open BAD: boom"


def test_several_files_emit_once_with_the_final_lens_and_summarise(make, tmp_path):
    s = FailingSession(bad=("BAD", "WORSE"), step_s=0)
    p = make(s)
    emitted: list[LoadResult] = []
    p.lens_opened.connect(emitted.append)
    picks = [tmp_path / "LA1131.zmx", tmp_path / "BAD.zmx", tmp_path / "45-089.zmx", tmp_path / "WORSE.zmx"]
    results = p.add_files(picks)
    assert [r.ok for r in results] == [True, False, True, False]
    assert len(emitted) == 1 and emitted[0].ok and emitted[0].system.name == "45-089"  # one refresh per batch
    assert _texts(p) == ["LA1131", "45-089"]
    assert _list(p).currentRow() == 1 and s.system.name == "45-089"
    text = _status(p)
    assert text.startswith("Opened 2 lens(es)") and "2 failed" in text
    assert "Cannot open BAD: boom" in text and "WORSE" not in text  # the first failure reason only
    assert "2 warning(s)" in text


def test_remove_button_follows_the_selection_and_removes_only_from_the_list(make, tmp_path):
    s = MockSession(step_s=0)
    p = make(s)
    remove = _button(p, "Remove from list")
    assert not remove.isEnabled()
    p.add_files([tmp_path / "LA1131.zmx", tmp_path / "45-089.zmx", tmp_path / "AL100200G.zmx"])
    assert remove.isEnabled()  # the last added item is selected
    lst = _list(p)
    lst.clearSelection()
    assert not remove.isEnabled()
    lst.item(0).setSelected(True)
    lst.item(2).setSelected(True)
    gen, system = s.generation, s.system
    remove.click()
    assert _texts(p) == ["45-089"]
    assert s.generation == gen and s.system is system  # the session lens is untouched
    lst.clearSelection()
    assert not remove.isEnabled()


def test_activating_an_item_reopens_it_from_disk(make, tmp_path, qtbot):
    s = FailingSession(step_s=0)
    p = make(s)
    la, ach = tmp_path / "LA1131.zmx", tmp_path / "45-089.zmx"
    p.add_files([la, ach])
    lst = _list(p)
    with qtbot.waitSignal(p.lens_opened) as sig:
        lst.itemActivated.emit(lst.item(0))
    assert sig.args[0].ok and s.system.name == "LA1131"
    assert s.opened[-1] == la.resolve()
    assert _status(p).startswith("Opened LA1131")


def test_enter_key_activates(make, tmp_path):
    s = MockSession(step_s=0)
    p = make(s)
    p.add_files([tmp_path / "LA1131.zmx", tmp_path / "45-089.zmx"])
    p.show()
    lst = _list(p)
    lst.setCurrentRow(0)
    lst.setFocus()
    QTest.keyClick(lst, QtCore.Qt.Key.Key_Return)
    assert s.system.name == "LA1131"


def test_activation_failure_keeps_the_item_and_reports(make, tmp_path, qtbot):
    s = FailingSession(step_s=0)
    p = make(s)
    p.add_files([tmp_path / "LA1131.zmx", tmp_path / "45-089.zmx"])
    s.bad.add("LA1131")  # e.g. the file was deleted since
    lst = _list(p)
    with qtbot.waitSignal(p.lens_opened) as sig:
        lst.itemActivated.emit(lst.item(0))
    assert not sig.args[0].ok
    assert _texts(p) == ["LA1131", "45-089"]
    assert s.system.name == "45-089"
    assert _status(p) == "Cannot open LA1131: boom"
    assert lst.currentRow() == 1  # the highlight stays on the lens the session holds


def test_failed_reopen_of_a_listed_file_keeps_the_highlight_on_the_open_lens(make, tmp_path):
    s = FailingSession(step_s=0)
    p = make(s)
    p.add_files([tmp_path / "LA1131.zmx", tmp_path / "45-089.zmx"])
    s.bad.add("LA1131")
    p.add_files([tmp_path / "AL100200G.zmx", tmp_path / "LA1131.zmx"])
    assert s.system.name == "AL100200G"
    assert _list(p).currentItem().text() == "AL100200G"


def test_without_session_nothing_is_added(make, tmp_path):
    picker = Picker([tmp_path / "LA1131.zmx"])
    p = make(attach=False, pick_files=picker)
    emitted: list = []
    p.lens_opened.connect(emitted.append)
    assert p.add_files([tmp_path / "LA1131.zmx"]) == []
    assert _status(p) == "No session attached"
    _button(p, "Add ZMX files").click()
    assert picker.calls == [] and _list(p).count() == 0 and emitted == []


def test_set_session_replaces_session(make, tmp_path):
    a, b = MockSession(step_s=0), MockSession(step_s=0)
    p = make(a)
    p.add_files([tmp_path / "LA1131.zmx"])
    p.set_session(b)
    gb = b.generation
    _list(p).itemActivated.emit(_list(p).item(0))
    assert b.generation > gb and b.system.name == "LA1131"


def test_default_picker_is_the_multi_select_file_dialog(make, tmp_path, monkeypatch):
    calls: list[tuple] = []

    def fake_dialog(parent, caption, folder, filters):
        calls.append((parent, caption, folder, filters))
        return [str(tmp_path / "LA1131.zmx")], filters

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileNames", staticmethod(fake_dialog))
    p = make(start_dir=tmp_path)
    _button(p, "Add ZMX files").click()
    assert calls == [(p, "ZMX 파일 열기", str(tmp_path), "Zemax lens (*.zmx *.ZMX);;All files (*)")]
    assert _texts(p) == ["LA1131"]


def test_default_extras_binds_the_data_root_as_dialog_start(qtbot, monkeypatch, tmp_path):
    from optray.gui import app

    monkeypatch.setenv("OPTRAY_DATA_ROOT", str(tmp_path))
    extras = app.default_extras()
    assert extras["lens_browser"] == {"start_dir": tmp_path.resolve()}
    browser = app.build_factories(extras)["lens_browser"](parent=None)
    qtbot.addWidget(browser)
    assert isinstance(browser, LensBrowser)
    assert browser._start_dir == tmp_path.resolve()
