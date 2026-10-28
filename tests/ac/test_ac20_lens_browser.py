"""AC-20 (user decision 2026-10-28, replaces the plan L806 manifest index): the user picks ZMX files by hand;
each loads into the session and is listed; a rejected file is not listed.

The real session (``ENTRYPOINTS["session"]``) and the lens browser panel (``ENTRYPOINTS["gui.lens_browser"]``)
with an injected picker in place of the file dialog, over the fixture copies in tests/data/zmx. A listed lens,
activated again, makes the side view drawable.

Constants: tests/data/ac_constants.toml [ac20] (fixture_dir, ok_files, reject_files).
"""

from __future__ import annotations

import importlib
import math
import tomllib
from pathlib import Path

import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.zmx_types import LoadResult

_TESTS = Path(__file__).resolve().parents[1]
AC20 = tomllib.loads((_TESTS / "data" / "ac_constants.toml").read_text("utf-8"))["ac20"]
FIXTURES = _TESTS.parent / AC20["fixture_dir"]
OK_FILES: list[str] = AC20["ok_files"]
REJECT_FILES: list[str] = AC20["reject_files"]


def _resolve(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _qt():
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return QtWidgets, app


@pytest.fixture
def session():
    s = _resolve("session")()
    try:
        yield s
    finally:
        s.close()


def _browser(session, picks):
    """The panel as ``build_factories`` makes it, with the file dialog replaced by ``picks`` (one call)."""
    QtWidgets, app = _qt()
    queue = [list(picks)]
    panel = _resolve("gui.lens_browser")(parent=None, pick_files=lambda _parent, _start: queue.pop(0))
    panel.set_session(session)
    emitted: list[LoadResult] = []
    panel.lens_opened.connect(emitted.append)
    add = next(b for b in panel.findChildren(QtWidgets.QPushButton) if b.accessibleName() == "Add ZMX files")
    lst = panel.findChild(QtWidgets.QListWidget)
    assert lst is not None and lst.accessibleName() == "Loaded lenses"
    add.click()
    app.processEvents()
    return app, panel, lst, emitted


def _listed(lst) -> list[Path]:
    from PySide6 import QtCore

    return [Path(lst.item(i).data(QtCore.Qt.ItemDataRole.UserRole)) for i in range(lst.count())]


def _same_file(a, b) -> bool:
    return Path(a).resolve() == Path(b).resolve()


@pytest.mark.ac("AC-20")
@pytest.mark.gui
def test_picked_files_load_in_order_and_only_loaded_ones_are_listed(session):
    picks = [FIXTURES / n for n in OK_FILES + REJECT_FILES]
    _, panel, lst, emitted = _browser(session, picks)
    assert [r.ok for r in emitted] == [True] * len(OK_FILES) + [False] * len(REJECT_FILES)  # one signal per file
    assert all(r.message for r in emitted if not r.ok)  # a rejection says why
    assert [p.resolve() for p in _listed(lst)] == [(FIXTURES / n).resolve() for n in OK_FILES]
    for i, name in enumerate(OK_FILES):
        assert lst.item(i).text().startswith(Path(name).stem)
    # the rejected file came last: the session keeps the last lens that loaded, and it is the current item
    assert _same_file(session.system.source_path, FIXTURES / OK_FILES[-1])
    assert lst.currentRow() == len(OK_FILES) - 1


@pytest.mark.ac("AC-20")
@pytest.mark.gui
@pytest.mark.parametrize("name", REJECT_FILES)
def test_rejected_file_alone_is_not_listed_and_session_is_unchanged(session, name):
    _, panel, lst, emitted = _browser(session, [FIXTURES / name])
    assert len(emitted) == 1 and not emitted[0].ok
    assert lst.count() == 0
    assert session.system is None
    QtWidgets, _ = _qt()
    assert panel.findChild(QtWidgets.QLabel).text() == f"Cannot open {Path(name).stem}: {emitted[0].message}"


@pytest.mark.ac("AC-20")
@pytest.mark.gui
@pytest.mark.parametrize("name", OK_FILES)
def test_listed_lens_opens_again_and_side_view_is_drawable(session, name):
    app, panel, lst, emitted = _browser(session, [FIXTURES / n for n in OK_FILES])
    row = [p.resolve() for p in _listed(lst)].index((FIXTURES / name).resolve())
    lst.setCurrentRow(row)
    lst.itemActivated.emit(lst.item(row))
    app.processEvents()
    assert emitted[-1].ok
    # open_lens does not promise a generation bump (engine_api), so identity is checked instead
    assert _same_file(session.system.source_path, FIXTURES / name)
    data = session.side_view()
    assert len(data.outlines) >= 2
    assert data.ray_valid.any()
    lo, hi = session.s_range()
    assert math.isfinite(lo) and math.isfinite(hi) and hi > lo
    assert data.generation == session.generation
