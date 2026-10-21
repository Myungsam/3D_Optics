"""Real lens-browser backend (plan M7, AC-20): archive index + ZMX open, for ``Session.open_lens``.

``LensBrowserBackend`` pairs a :class:`LensIndex` (built from ``archive.manifest.open_lens_index``) with
the ``load_zmx`` entry point, which is resolved lazily on first open so this module imports without
``zmx.load``. It keeps the path of the last successfully opened entry.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path

from optray.config import data_root
from optray.contracts.engine_api import ENTRYPOINTS, LensIndex, ManifestEntry
from optray.contracts.zmx_types import LoadResult

LoadFn = Callable[[Path], LoadResult]


def _resolve(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


class LensBrowserBackend:
    def __init__(self, lens_index: LensIndex | None = None, load_fn: LoadFn | None = None) -> None:
        self._index = lens_index if lens_index is not None else _resolve("lens_index")(data_root())
        self._load_fn = load_fn
        self._opened_path: Path | None = None

    @property
    def index(self) -> LensIndex:
        return self._index

    @property
    def opened_path(self) -> Path | None:
        """Path of the last entry that opened ok (``None`` before any success)."""
        return self._opened_path

    def search(self, term: str, limit: int = 50) -> list[ManifestEntry]:
        return self._index.search(term, limit=limit)

    def open_lens(self, path: Path) -> LoadResult:
        if self._load_fn is None:
            self._load_fn = _resolve("load_zmx")
        result = self._load_fn(Path(path))
        if result.ok:
            self._opened_path = Path(path)
        return result

    def open_entry(self, entry: ManifestEntry) -> LoadResult:
        return self.open_lens(entry.zmx_path)
