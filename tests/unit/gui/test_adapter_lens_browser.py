"""Unit tests for the real lens-browser backend (fake index / fake load fn + real manifest)."""

from __future__ import annotations

from pathlib import Path

from optray.contracts.engine_api import ManifestEntry
from optray.contracts.zmx_types import LoadResult
from optray.gui.adapters.lens_browser_real import LensBrowserBackend


class _FakeIndex:
    def __init__(self, entries):
        self.entries = entries
        self.calls = []

    def search(self, term, limit=50):
        self.calls.append((term, limit))
        return [e for e in self.entries if term.lower() in e.part.lower()][:limit]


def _entry(part, path="/x/a.zmx"):
    return ManifestEntry("thorlabs", part, "cat", Path(path))


def test_search_delegates_to_index():
    index = _FakeIndex([_entry("LA1131"), _entry("LB1000")])
    backend = LensBrowserBackend(index, load_fn=lambda p: None)
    assert [e.part for e in backend.search("la1", limit=7)] == ["LA1131"]
    assert index.calls == [("la1", 7)]
    assert backend.index is index


def test_open_ok_keeps_path_and_returns_result():
    seen = []
    ok = LoadResult(ok=True, system=None, message="ok")

    def load(p):
        seen.append(p)
        return ok

    backend = LensBrowserBackend(_FakeIndex([]), load_fn=load)
    assert backend.opened_path is None
    entry = _entry("LA1131", "/x/la.zmx")
    assert backend.open_entry(entry) is ok
    assert seen == [Path("/x/la.zmx")]
    assert backend.opened_path == Path("/x/la.zmx")


def test_failed_open_keeps_previous_path():
    results = iter([LoadResult(ok=True, system=None, message="ok"), LoadResult(ok=False, system=None, message="no")])
    backend = LensBrowserBackend(_FakeIndex([]), load_fn=lambda p: next(results))
    backend.open_lens(Path("/x/good.zmx"))
    bad = backend.open_lens(Path("/x/bad.zmx"))
    assert not bad.ok
    assert backend.opened_path == Path("/x/good.zmx")


def test_load_fn_resolved_lazily_from_entrypoints(monkeypatch):
    from optray.gui.adapters import lens_browser_real as mod

    resolved = []
    ok = LoadResult(ok=True, system=None, message="ok")

    def fake_resolve(key):
        resolved.append(key)
        return lambda p: ok

    monkeypatch.setattr(mod, "_resolve", fake_resolve)
    backend = LensBrowserBackend(_FakeIndex([]))
    assert resolved == []
    assert backend.open_lens(Path("/x/a.zmx")) is ok
    backend.open_lens(Path("/x/b.zmx"))
    assert resolved == ["load_zmx"]


def test_real_manifest_index(data_root):
    backend = LensBrowserBackend()
    entries = backend.search("", limit=7000)
    assert len(entries) == 6500
    hits = backend.search("LA1131")
    assert any("la1131" in e.part.lower() for e in hits)
    assert all(Path(e.zmx_path).is_absolute() for e in hits)
