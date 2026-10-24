"""``python -m optray`` entry module: importing it must not start the GUI."""

from __future__ import annotations

import importlib

from optray.gui import app


def test_main_module_imports_without_running_main(monkeypatch):
    calls = []
    monkeypatch.setattr(app, "main", lambda *a, **k: calls.append(a))
    mod = importlib.import_module("optray.__main__")
    importlib.reload(mod)
    assert calls == []
    assert mod.main is app.main
