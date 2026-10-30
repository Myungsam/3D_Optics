"""Lens browser panel (plan M7, AC-20 GUI part; user decision 2026-10-28: manual ZMX selection).

The user picks ZMX files by hand ("ZMX 파일 추가…", multi-select). Each file is opened into the session
and, when it loads, appended to the "Loaded lenses" list; a rejected file is not listed. Activating an
item (double click / Enter) re-reads that file into the session. The file dialog is injectable
(``pick_files``) so tests never open one; ``start_dir`` is only the folder the first dialog starts in
(nothing is scanned).

With ``list_file`` (user decision 2026-10-30) the list is remembered between runs: every change is
written there as JSON, and the next start lists the same files again without opening any of them. A
file that has gone missing since (or cannot be checked) is listed with a "(파일 없음)" marker. An
unreadable, malformed or unknown-version list file starts an empty list and is moved to ``*.bad`` before
the first save, so it is never silently overwritten; a failed write is logged and never interrupts the
panel. Several app windows share one file: the last one to save wins.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from optray.contracts.engine_api import SessionProtocol
from optray.contracts.zmx_types import LoadResult

PickFiles = Callable[[QtWidgets.QWidget, Path | None], Sequence[Path]]
_PATH_ROLE = QtCore.Qt.ItemDataRole.UserRole
_LABEL_ROLE = QtCore.Qt.ItemDataRole.UserRole + 1  # label without the missing-file marker (what is saved)
_LIST_VERSION = 1
_MISSING = "  (파일 없음)"
_log = logging.getLogger(__name__)


def _pick_with_dialog(parent: QtWidgets.QWidget, start_dir: Path | None) -> list[Path]:
    names, _ = QtWidgets.QFileDialog.getOpenFileNames(
        parent,
        "ZMX 파일 열기",
        str(start_dir or ""),
        "Zemax lens (*.zmx *.zip);;All files (*)",  # Windows filters ignore case; a ZIP holds the lens ZMX
    )
    return [Path(n) for n in names]


def _label(path: Path, result: LoadResult) -> str:
    name = result.system.name.strip() if result.system is not None else ""
    return f"{path.stem}    {name}" if name and name != path.stem else path.stem


def _warned(text: str, n_warnings: int) -> str:
    return f"{text} ({n_warnings} warning(s))" if n_warnings else text


def _failure(path: Path, result: LoadResult) -> str:
    return f"Cannot open {path.stem}: {result.message}"


class LensBrowser(QtWidgets.QWidget):
    lens_opened = QtCore.Signal(object)  # LoadResult of every open attempt (ok or not)

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        pick_files: PickFiles | None = None,
        start_dir: Path | None = None,
        list_file: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._pick = pick_files or _pick_with_dialog
        self._start_dir = start_dir
        self._list_file = Path(list_file) if list_file is not None else None
        self._keep_aside = False  # the list file could not be used: move it to *.bad before the first save
        self._session: SessionProtocol | None = None
        self._open_item: QtWidgets.QListWidgetItem | None = None  # item of the lens last opened from here

        self._add = QtWidgets.QPushButton("ZMX 파일 추가…")
        self._add.setAccessibleName("Add ZMX files")
        self._list = QtWidgets.QListWidget()
        self._list.setAccessibleName("Loaded lenses")
        self._list.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self._remove = QtWidgets.QPushButton("목록에서 제거")
        self._remove.setAccessibleName("Remove from list")
        self._remove.setEnabled(False)
        self._status = QtWidgets.QLabel()
        self._status.setWordWrap(True)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._add)
        layout.addWidget(self._list, 1)
        layout.addWidget(self._remove)
        layout.addWidget(self._status)

        self._add.clicked.connect(self._on_add)
        self._remove.clicked.connect(self._on_remove)
        self._list.itemSelectionChanged.connect(lambda: self._remove.setEnabled(bool(self._list.selectedItems())))
        self._list.itemActivated.connect(self._on_activated)
        self._restore()

    def set_session(self, session: SessionProtocol) -> None:
        self._session = session

    def add_files(self, paths: Iterable[Path]) -> list[LoadResult]:
        """Open each file into the session in order. A file that loads is listed once (a file already
        listed is re-opened and selected instead); a rejected one is not listed. ``lens_opened`` is
        emitted for every attempt; with several files the last one that loads ends up current."""
        if self._session is None:
            self._status.setText("No session attached")
            return []
        attempts: list[tuple[Path, LoadResult]] = []
        for raw in paths:
            path = Path(raw)
            item = self._find(path.resolve())
            result = self._session.open_lens(path if item is None else item.data(_PATH_ROLE))
            if result.ok:
                if item is None:
                    item = self._new_item(path.resolve())
                self._set_label(item, _label(path, result))
                self._open_item = item
            attempts.append((path, result))
        if attempts:
            self._save()
            self._show_open_item()
            self._report(attempts)
            # one refresh per batch: the result that decides the final state (the last ok one, else the last)
            ok = [r for _, r in attempts if r.ok]
            self.lens_opened.emit(ok[-1] if ok else attempts[-1][1])
        return [result for _, result in attempts]

    def _show_open_item(self) -> None:
        """Highlight the item of the lens the session holds (a failed open keeps the previous lens)."""
        if self._open_item is not None and self._list.row(self._open_item) >= 0:
            self._list.setCurrentItem(self._open_item)
        else:
            self._list.setCurrentItem(None)
            self._list.clearSelection()

    def _new_item(self, resolved: Path) -> QtWidgets.QListWidgetItem:
        item = QtWidgets.QListWidgetItem()
        item.setData(_PATH_ROLE, resolved)
        item.setToolTip(str(resolved))
        self._list.addItem(item)
        return item

    def _set_label(self, item: QtWidgets.QListWidgetItem, label: str, *, missing: bool = False) -> None:
        item.setData(_LABEL_ROLE, label)
        item.setText(label + _MISSING if missing else label)
        if missing:
            item.setForeground(self.palette().brush(QtGui.QPalette.ColorGroup.Disabled, QtGui.QPalette.ColorRole.Text))
        else:
            item.setData(QtCore.Qt.ItemDataRole.ForegroundRole, None)

    def _restore(self) -> None:
        if self._list_file is None:
            return
        try:
            data = json.loads(self._list_file.read_text(encoding="utf-8-sig"))  # tolerate a BOM (Notepad)
        except FileNotFoundError:
            return
        except (OSError, ValueError, RecursionError):
            self._unusable("is unreadable", exc_info=True)
            return
        if not isinstance(data, dict) or data.get("version") != _LIST_VERSION:
            self._unusable("has an unknown format or version")
            return
        entries = data.get("items")
        if not isinstance(entries, list):
            self._unusable("has no item list")
            return
        for entry in entries:
            raw = entry.get("path") if isinstance(entry, dict) else None
            if not isinstance(raw, str) or not raw:
                continue
            path = Path(raw).absolute()
            if self._find(path) is not None:
                continue
            try:
                missing = not path.is_file()
            except (OSError, ValueError):  # e.g. a folder or share that now denies access
                missing = True
            label = entry.get("label")
            self._set_label(
                self._new_item(path), label if isinstance(label, str) and label else path.stem, missing=missing
            )

    def _unusable(self, why: str, *, exc_info: bool = False) -> None:
        """Start empty, and keep the file aside before the first save overwrites it."""
        _log.warning("lens list %s %s; starting with an empty list", self._list_file, why, exc_info=exc_info)
        self._keep_aside = True

    def _save(self) -> None:
        if self._list_file is None:
            return
        if self._keep_aside:  # a list that could not be read is never silently lost
            self._keep_aside = False
            try:
                os.replace(self._list_file, self._list_file.with_name(self._list_file.name + ".bad"))
            except FileNotFoundError:
                pass
            except OSError:
                _log.warning("could not keep %s aside", self._list_file, exc_info=True)
        items = [self._list.item(row) for row in range(self._list.count())]
        data = {
            "version": _LIST_VERSION,
            "items": [{"path": str(i.data(_PATH_ROLE)), "label": i.data(_LABEL_ROLE)} for i in items],
        }
        tmp = self._list_file.with_name(self._list_file.name + ".tmp")
        try:
            self._list_file.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self._list_file)  # readers see the old list or the new one, never a partial write
        except OSError:
            _log.warning("could not save the lens list to %s", self._list_file, exc_info=True)
            tmp.unlink(missing_ok=True)

    def _find(self, resolved: Path) -> QtWidgets.QListWidgetItem | None:
        for row in range(self._list.count()):
            item = self._list.item(row)
            if item.data(_PATH_ROLE) == resolved:
                return item
        return None

    def _report(self, attempts: list[tuple[Path, LoadResult]]) -> None:
        if len(attempts) == 1:
            path, result = attempts[0]
            ok_text = _warned(f"Opened {path.stem}", len(result.warnings))
            self._status.setText(ok_text if result.ok else _failure(path, result))
            return
        ok = [r for _, r in attempts if r.ok]
        failed = [(p, r) for p, r in attempts if not r.ok]
        text = _warned(f"Opened {len(ok)} lens(es)", sum(len(r.warnings) for r in ok))
        if failed:
            text += f", {len(failed)} failed; {_failure(*failed[0])}"
        self._status.setText(text)

    def _on_add(self) -> None:
        if self._session is None:
            self._status.setText("No session attached")
            return
        paths = [Path(p) for p in self._pick(self, self._start_dir)]
        if not paths:
            return
        self._start_dir = paths[-1].parent
        self.add_files(paths)

    def _on_remove(self) -> None:
        for row in sorted((self._list.row(i) for i in self._list.selectedItems()), reverse=True):
            if self._list.takeItem(row) is self._open_item:
                self._open_item = None
        self._save()

    def _on_activated(self, item: QtWidgets.QListWidgetItem) -> None:
        path = item.data(_PATH_ROLE)
        if path is None:
            return
        if self._session is None:
            self._status.setText("No session attached")
            return
        result: LoadResult = self._session.open_lens(path)
        if result.ok:
            self._set_label(item, _label(path, result))
            self._open_item = item
            self._save()
        self._show_open_item()
        self._report([(path, result)])
        self.lens_opened.emit(result)
