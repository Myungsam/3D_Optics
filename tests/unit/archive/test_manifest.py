import time

from optray.archive.manifest import open_lens_index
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


def test_search_under_50ms(data_root):
    idx = open_lens_index(data_root)
    worst = 0.0
    for term in ("la", "lens", "achromatic", "45-089", "zzz", "a"):
        t0 = time.perf_counter()
        idx.search(term)
        worst = max(worst, time.perf_counter() - t0)
    assert worst < 0.05
