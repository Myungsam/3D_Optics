"""Application entry point: builds the real session and panel factories (lazy imports) and shows the window."""

from __future__ import annotations

import importlib
import inspect
import logging
import sys
from collections.abc import Sequence
from functools import partial
from typing import Any

from optray.config import data_root
from optray.contracts.engine_api import ENTRYPOINTS, LensIndex, PanelName

_log = logging.getLogger(__name__)
_PANEL_NAMES: tuple[PanelName, ...] = (
    "side_view",
    "section_view",
    "profile_view",
    "source_panel",
    "lens_browser",
    "mask_tab",
    "lens_data_tab",
)


def _resolve(key: str) -> Any:
    mod, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(mod), attr)


def build_factories(extras: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """``{panel name: PanelFactory}``. ``extras[name]`` holds keyword dependencies bound with ``partial``;
    only those the panel class actually accepts are passed. Panel classes are imported lazily on first call."""
    extras = extras or {}

    def make(name: str, parent: Any = None) -> Any:
        cls = _resolve(f"gui.{name}")
        accepted = inspect.signature(cls).parameters
        bound = {k: v for k, v in extras.get(name, {}).items() if k in accepted}
        return cls(parent=parent, **bound)

    return {name: partial(make, name) for name in _PANEL_NAMES}


class _EmptyIndex:
    """Stands in for the archive index when it cannot be opened, so the window still starts. The lens browser
    shows ``error`` instead of a bare "No matching lens"."""

    def __init__(self, error: str = "") -> None:
        self.error = error

    def search(self, term: str, limit: int = 50) -> list[Any]:
        return []


def default_extras(lens_index: LensIndex | None = None) -> dict[str, dict[str, Any]]:
    """Keyword dependencies of the panels, bound by ``build_factories``. ``lens_index`` defaults to the
    archive index built from the configured data root (``open_lens_index``)."""
    if lens_index is None:
        try:
            lens_index = _resolve("lens_index")(data_root())
        except Exception as exc:  # noqa: BLE001 - a missing archive must not stop the app from starting
            _log.exception("lens index unavailable; the lens browser will list nothing")
            lens_index = _EmptyIndex(f"{type(exc).__name__}: {exc}")
    return {
        "lens_browser": {"lens_index": lens_index},
        "source_panel": {"presets": _resolve("sources.presets")()},
        "mask_tab": {"load_mask": _resolve("load_mask")},
    }


def main(argv: Sequence[str] | None = None) -> int:
    from PySide6 import QtWidgets

    from optray.gui.main_window import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(list(sys.argv if argv is None else argv))
    session = _resolve("session")()
    try:
        window = MainWindow(session, build_factories(default_extras()))
        window.resize(1400, 900)
        window.show()
        return app.exec()
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
