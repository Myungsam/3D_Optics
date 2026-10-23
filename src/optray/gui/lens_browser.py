"""Lens browser panel (plan M7, AC-20 GUI part), contract v1.

A search box over an injected :class:`LensIndex` plus a result list; activating a result
(double click / Enter) calls ``session.open_lens`` with the entry's ZMX path. The index is bound
with ``functools.partial(LensBrowser, lens_index=index)`` (the panel never imports the archive).
"""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from optray.contracts.engine_api import LensIndex, ManifestEntry, SessionProtocol
from optray.contracts.zmx_types import LoadResult

RESULT_LIMIT = 200
_ENTRY_ROLE = QtCore.Qt.ItemDataRole.UserRole


def _label(entry: ManifestEntry) -> str:
    return f"{entry.part}    {entry.vendor} / {entry.category}" if entry.category else f"{entry.part}    {entry.vendor}"


class LensBrowser(QtWidgets.QWidget):
    lens_opened = QtCore.Signal(object)  # LoadResult of the last open attempt (ok or not)

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        lens_index: LensIndex,
        result_limit: int = RESULT_LIMIT,
    ) -> None:
        super().__init__(parent)
        self._index = lens_index
        self._limit = result_limit
        self._session: SessionProtocol | None = None

        self._edit = QtWidgets.QLineEdit()
        self._edit.setPlaceholderText("Part number or keyword (e.g. LA1131)")
        self._edit.setClearButtonEnabled(True)
        self._edit.setAccessibleName("Lens search")
        self._list = QtWidgets.QListWidget()
        self._list.setAccessibleName("Lens search results")
        self._status = QtWidgets.QLabel()
        self._status.setWordWrap(True)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._edit)
        layout.addWidget(self._list, 1)
        layout.addWidget(self._status)

        self._edit.textChanged.connect(self._refresh)
        self._list.itemActivated.connect(self._on_activated)
        self._refresh(self._edit.text())

    def set_session(self, session: SessionProtocol) -> None:
        self._session = session

    def _refresh(self, term: str) -> None:
        hits = self._index.search(term.strip(), limit=self._limit)
        self._list.clear()
        for entry in hits:
            item = QtWidgets.QListWidgetItem(_label(entry))
            item.setData(_ENTRY_ROLE, entry)
            item.setToolTip(str(entry.zmx_path))
            self._list.addItem(item)
        if hits:
            more = " (limit reached, refine the search)" if len(hits) >= self._limit else ""
            self._status.setText(f"{len(hits)} result(s){more}")
        else:
            error = getattr(self._index, "error", "")  # an index that could not be opened says why
            self._status.setText(f"렌즈 목록을 열 수 없음: {error}" if error else "No matching lens")

    def _on_activated(self, item: QtWidgets.QListWidgetItem) -> None:
        entry = item.data(_ENTRY_ROLE)
        if entry is None:
            return
        if self._session is None:
            self._status.setText("No session attached")
            return
        result: LoadResult = self._session.open_lens(entry.zmx_path)
        if result.ok:
            text = f"Opened {entry.part}"
            if result.warnings:
                text += f" ({len(result.warnings)} warning(s))"
        else:
            text = f"Cannot open {entry.part}: {result.message}"
        self._status.setText(text)
        self.lens_opened.emit(result)
