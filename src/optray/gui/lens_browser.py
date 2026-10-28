"""Lens browser panel (plan M7, AC-20 GUI part; user decision 2026-10-28: manual ZMX selection).

The user picks ZMX files by hand ("ZMX 파일 추가…", multi-select). Each file is opened into the session
and, when it loads, appended to the "Loaded lenses" list; a rejected file is not listed. Activating an
item (double click / Enter) re-reads that file into the session. The list lives for the app session only.
The file dialog is injectable (``pick_files``) so tests never open one; ``start_dir`` is only the folder
the first dialog starts in (nothing is scanned).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from optray.contracts.engine_api import SessionProtocol
from optray.contracts.zmx_types import LoadResult

PickFiles = Callable[[QtWidgets.QWidget, Path | None], Sequence[Path]]
_PATH_ROLE = QtCore.Qt.ItemDataRole.UserRole


def _pick_with_dialog(parent: QtWidgets.QWidget, start_dir: Path | None) -> list[Path]:
    names, _ = QtWidgets.QFileDialog.getOpenFileNames(
        parent, "ZMX 파일 열기", str(start_dir or ""), "Zemax lens (*.zmx *.ZMX);;All files (*)"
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
    ) -> None:
        super().__init__(parent)
        self._pick = pick_files or _pick_with_dialog
        self._start_dir = start_dir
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
                    item = QtWidgets.QListWidgetItem()
                    item.setData(_PATH_ROLE, path.resolve())
                    item.setToolTip(str(path.resolve()))
                    self._list.addItem(item)
                item.setText(_label(path, result))
                self._open_item = item
            attempts.append((path, result))
        if attempts:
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

    def _on_activated(self, item: QtWidgets.QListWidgetItem) -> None:
        path = item.data(_PATH_ROLE)
        if path is None:
            return
        if self._session is None:
            self._status.setText("No session attached")
            return
        result: LoadResult = self._session.open_lens(path)
        if result.ok:
            item.setText(_label(path, result))
            self._open_item = item
        self._show_open_item()
        self._report([(path, result)])
        self.lens_opened.emit(result)
