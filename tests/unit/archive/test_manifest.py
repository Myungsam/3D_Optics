import time
from pathlib import Path

import pytest

from optray.archive.manifest import LensIndexImpl, _rebase, open_lens_index
from optray.contracts.engine_api import LensIndex, ManifestEntry
from optray.util.paths import exists


def test_entry_count_and_protocol(data_root):
    idx = open_lens_index(data_root)
    assert isinstance(idx, LensIndex)
    assert len(idx) == 6500
    assert len({str(e.zmx_path).lower() for e in idx}) == 6500


def test_known_parts_found(data_root):
    idx = open_lens_index(data_root)
    la = [e for e in idx.search("LA1131") if e.part == "LA1131"]
    assert la and la[0].vendor == "thorlabs"
    assert exists(la[0].zmx_path)
    ed = [e for e in idx.search("45-089") if e.part == "45-089"]
    assert ed and ed[0].vendor == "edmundoptics"
    assert exists(ed[0].zmx_path)


def test_edmund_paths_rebased(data_root):
    idx = open_lens_index(data_root)
    eds = [e for e in idx if e.vendor == "edmundoptics"]
    assert len(eds) == 816
    base = str(data_root / "edmundoptics").lower()
    for e in eds:
        assert isinstance(e, ManifestEntry)
        assert str(e.zmx_path).lower().startswith(base)
        assert "knu_ulsil" not in str(e.zmx_path).lower()
    assert all(exists(e.zmx_path) for e in eds[:50])


def test_dedup_edmund_duplicates(data_root):
    idx = open_lens_index(data_root)
    for part in ("33-917", "33-918", "33-919"):
        hits = [e for e in idx.search(part) if e.part == part]
        assert len(hits) == 1


def test_search_semantics(data_root):
    idx = open_lens_index(data_root)
    assert [e.zmx_path for e in idx.search("la1131")] == [e.zmx_path for e in idx.search("LA1131")]
    assert len(idx.search("lens", limit=5)) == 5
    assert idx.search("zzzz_no_such_part_zzzz") == []
    cat = next(e for e in idx if e.category).category
    assert any(e.category == cat for e in idx.search(cat.lower(), limit=500))


@pytest.mark.perf  # wall-clock assert (duplicates the AC-20 budget); opt-in with --perf
def test_search_under_50ms(data_root):
    idx = open_lens_index(data_root)
    worst = 0.0
    for term in ("la", "lens", "achromatic", "45-089", "zzz", "a"):
        t0 = time.perf_counter()
        idx.search(term)
        worst = max(worst, time.perf_counter() - t0)
    assert worst < 0.05


# --- R1 L6 -------------------------------------------------------------------------


def _entries(*parts: str) -> list[ManifestEntry]:
    return [ManifestEntry("thorlabs", p, "cat", Path(f"/x/{p}.zmx")) for p in parts]


def test_search_ranks_exact_then_prefix_then_substring():
    idx = LensIndexImpl(_entries("XLA10", "LA100", "LA10", "LA1000", "ZLA10Q"))
    assert [e.part for e in idx.search("la10")] == ["LA10", "LA100", "LA1000", "XLA10", "ZLA10Q"]
    assert [e.part for e in idx.search("la10", limit=2)] == ["LA10", "LA100"]


def test_rebase_never_discards_base_on_foreign_drive_path(tmp_path):
    base = tmp_path / "edmundoptics"
    marked = _rebase(base, "edmundoptics", r"D:\other\edmundoptics\Optics\L\1-1\1-1.zmx", r"Optics\L")
    assert marked == base / "Optics" / "L" / "1-1" / "1-1.zmx"
    unmarked = _rebase(base, "edmundoptics", r"D:\elsewhere\1-1\1-1.zmx", r"Optics\L")
    assert unmarked == base / "Optics" / "L" / "1-1" / "1-1.zmx"
    assert _rebase(base, "thorlabs", r"Cat\P\P.zmx", "Cat") == base / "Cat" / "P" / "P.zmx"
