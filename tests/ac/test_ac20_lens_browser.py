"""AC-20 (plan L806): lens index over both vendor manifests and the lens browser panel.

Data part: the index holds 6,500 entries that all exist, "LA1131" / "45-089" are found in
<= 50 ms, and the selected path loads.  GUI part: search -> select -> ok -> side view drawn.

Constants: tests/data/ac_constants.toml [ac20] (n_index_rows, search_terms, max_search_ms).
"""
from __future__ import annotations

import functools
import importlib
import math
import time
import tomllib
from pathlib import Path

import pytest

from optray.contracts.engine_api import ENTRYPOINTS, LensIndex, ManifestEntry, SessionProtocol
from optray.contracts.zmx_types import LoadResult

_CONSTANTS = tomllib.loads((Path(__file__).resolve().parents[1] / "data" / "ac_constants.toml").read_text("utf-8"))
AC20 = _CONSTANTS["ac20"]
N_ROWS: int = AC20["n_index_rows"]
TERMS: list[str] = AC20["search_terms"]
MAX_MS: float = AC20["max_search_ms"]
_ALL = N_ROWS + 100  # search limit large enough to return every entry plus slack


def _resolve(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


@pytest.fixture(scope="module")
def index(data_root) -> LensIndex:
    return _resolve("lens_index")(data_root)


def _all_entries(index: LensIndex) -> list[ManifestEntry]:
    # An empty term matches every entry (assumption recorded in the ac20 CCR).
    return index.search("", limit=_ALL)


@pytest.mark.ac("AC-20")
@pytest.mark.wip
def test_index_has_6500_unique_entries(index):
    entries = _all_entries(index)
    assert len(entries) == N_ROWS  # [ac20].n_index_rows
    assert len({e.zmx_path for e in entries}) == N_ROWS


@pytest.mark.ac("AC-20")
@pytest.mark.wip
def test_every_index_entry_file_exists(index):
    missing = [str(e.zmx_path) for e in _all_entries(index) if not Path(e.zmx_path).exists()]
    assert missing == [], f"{len(missing)} index entries point to missing files, first: {missing[:3]}"


@pytest.mark.ac("AC-20")
@pytest.mark.wip
def test_index_entry_paths_are_absolute_under_data_root(index, data_root):
    root = Path(data_root).resolve()
    bad = [
        str(e.zmx_path)
        for e in _all_entries(index)
        if not Path(e.zmx_path).is_absolute() or root not in Path(e.zmx_path).resolve().parents
    ]
    assert bad == [], bad[:3]


@pytest.mark.ac("AC-20")
@pytest.mark.wip
@pytest.mark.parametrize("term", TERMS)
def test_search_finds_a_row_for_term(index, term):
    hits = index.search(term)
    assert hits, f"no row for {term!r}"
    assert any(term.lower() in e.part.lower() for e in hits)


@pytest.mark.ac("AC-20")
@pytest.mark.wip
@pytest.mark.parametrize("term", TERMS)
def test_search_completes_within_limit(index, term):
    times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        index.search(term)
        times_ms.append((time.perf_counter() - t0) * 1e3)
    assert max(times_ms) <= MAX_MS, f"{term!r}: {times_ms} ms > {MAX_MS} ms"  # [ac20].max_search_ms


@pytest.mark.ac("AC-20")
@pytest.mark.wip
def test_search_for_unknown_term_returns_empty(index):
    assert index.search("zz-no-such-part-zz") == []


@pytest.mark.ac("AC-20")
@pytest.mark.wip
@pytest.mark.parametrize("term", TERMS)
def test_selected_path_exists_and_loads(index, term):
    entry = next(e for e in index.search(term) if term.lower() in e.part.lower())
    assert Path(entry.zmx_path).is_file()
    result = _resolve("load_zmx")(Path(entry.zmx_path))
    assert isinstance(result, LoadResult)
    assert result.ok, result.message
    assert result.system is not None


# --- GUI part (moves to W6) -------------------------------------------------------------------
# Assumptions about the panel (CCR ac20-lens-browser): the lens index is bound as the keyword
# ``lens_index``; the panel contains one QLineEdit (search), one QListWidget (results) and emits
# ``itemActivated`` on the list to open the selected lens into the session.


def _qt():
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return QtWidgets, app


def _make_browser(index, session):
    QtWidgets, app = _qt()
    factory = functools.partial(_resolve("gui.lens_browser"), lens_index=index)
    panel = factory(parent=None)
    panel.set_session(session)
    return QtWidgets, app, panel


def _search_and_open(QtWidgets, app, panel, index, term) -> ManifestEntry:
    """Search, activate the first result, and return the index entry that item stands for.

    The item must show the part number of exactly one entry among ``index.search(term)``; that entry
    is what the session is then expected to have opened (MED-4).
    """
    edit = panel.findChild(QtWidgets.QLineEdit)
    results = panel.findChild(QtWidgets.QListWidget)
    assert edit is not None and results is not None
    edit.setText(term)
    deadline = time.perf_counter() + 2.0
    while results.count() == 0 and time.perf_counter() < deadline:
        app.processEvents()
    assert results.count() > 0, f"no search result shown for {term!r}"
    item = results.item(0)
    shown = [e for e in index.search(term, limit=_ALL) if e.part.lower() in item.text().lower()]
    assert shown, f"activated item {item.text()!r} matches no index entry for {term!r}"
    results.setCurrentItem(item)
    results.itemActivated.emit(item)
    app.processEvents()
    return shown[0]


def _same_file(a, b) -> bool:
    return Path(a).resolve() == Path(b).resolve()


@pytest.mark.ac("AC-20")
@pytest.mark.wip
@pytest.mark.gui
@pytest.mark.parametrize("term", TERMS)
def test_browser_search_select_opens_lens_into_session(index, term):
    session: SessionProtocol = _resolve("session")()
    try:
        QtWidgets, app, panel = _make_browser(index, session)
        expected = _search_and_open(QtWidgets, app, panel, index, term)
        # open_lens does not promise a generation bump (engine_api), so identity is checked instead
        assert session.system is not None
        assert _same_file(session.system.source_path, expected.zmx_path)
    finally:
        session.close()


@pytest.mark.ac("AC-20")
@pytest.mark.wip
@pytest.mark.gui
@pytest.mark.parametrize("term", TERMS)
def test_browser_open_makes_side_view_drawable(index, term):
    session = _resolve("session")()
    try:
        QtWidgets, app, panel = _make_browser(index, session)
        expected = _search_and_open(QtWidgets, app, panel, index, term)
        assert _same_file(session.system.source_path, expected.zmx_path)
        data = session.side_view()
        assert len(data.outlines) >= 2
        assert data.ray_valid.any()
        lo, hi = session.s_range()
        assert math.isfinite(lo) and math.isfinite(hi) and hi > lo
        assert data.generation == session.generation
    finally:
        session.close()
