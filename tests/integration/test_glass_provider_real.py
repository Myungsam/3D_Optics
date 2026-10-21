"""default_glass_provider() over the committed data/glass (parts + aliases.toml)."""

import json
import math
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from optray.contracts.glass_types import GlassRangeError
from optray.glass.catalog import PROXY_WARNING, _load_records, _load_supplement, default_glass_provider

GLASS_DIR = Path(__file__).parents[2] / "data" / "glass"
EXPECTED_MATCH = {
    "N-BK7": "exact",
    "F_SILICA": "alias",
    "C79-80": "proxy",
    "CAF2": "alias",
    "D-ZK3M": "proxy",
    "N-SF6HT": "exact",
    "BK7": "alias",
    "N-BAF10": "exact",
    "ZNSE": "alias",
}
LAMBDA_D = 0.5875618
# Alias names that intentionally equal a catalog name case-insensitively (the alias wins, step 3 before 4).
ALIAS_COLLISION_ALLOWLIST = {"CAF2", "QUARTZ-E"}


@pytest.fixture(scope="module")
def prov():
    return default_glass_provider(GLASS_DIR)


@pytest.fixture(scope="module")
def records():
    return _load_records(GLASS_DIR / "parts")


@pytest.fixture(scope="module")
def aliases():
    return tomllib.loads((GLASS_DIR / "aliases.toml").read_text(encoding="utf-8"))["alias"]


def test_every_parts_file_has_wrapper_shape():
    files = sorted((GLASS_DIR / "parts").glob("*.json"))
    assert len(files) >= 7
    for path in files:
        rows = json.loads(path.read_text(encoding="utf-8"))
        assert rows, path.name
        for row in rows:
            assert set(row) == {"record", "provenance"}, path.name
            assert set(row["provenance"]) == {"db_commit", "db_path", "license"}, path.name


def test_loads_and_has_no_duplicate_catalog_name(records):
    assert len(records) > 1500
    dups = [k for k, n in Counter((r.catalog, r.name) for r in records).items() if n > 1]
    assert not dups, dups[:10]
    assert len({r.db_path for r in records}) == len(records)


@pytest.mark.parametrize("name", EXPECTED_MATCH)
def test_top_zmx_names_resolve(prov, name):
    res = prov.resolve(name)
    assert res.record is not None, (name, res.match_type, res.provenance)
    assert res.match_type == EXPECTED_MATCH[name], (name, res.match_type)
    n = prov.index(res, LAMBDA_D)
    assert 1.4 < n < 2.7, (name, n)


def test_nbk7_index(prov):
    assert prov.index(prov.resolve("N-BK7"), LAMBDA_D) == pytest.approx(1.5168, abs=1e-4)


def test_alias_targets_exist(records, aliases):
    paths = {r.db_path for r in records} | {r.db_path for r in _load_supplement(GLASS_DIR)}
    for a in aliases:
        if a.get("wildcard") and "{base}" in a.get("target_db_path", ""):
            continue
        if a.get("target_db_path"):
            assert a["target_db_path"] in paths, a["name"]


def test_extraordinary_records_only_by_explicit_name(prov, records, aliases):
    extra = {r.name.upper(): r for r in records if r.birefringent and r.name.lower().endswith("-e")}
    assert extra
    names = {r.name for r in records} | {a["name"] for a in aliases if not a.get("wildcard")}
    for name in sorted(names):
        res = prov.resolve(name)
        if res.record is not None and res.record.name.upper() in extra:
            assert name == res.record.name, (name, res.record.name)  # exact, case-sensitive
            assert not res.ordinary_only, name
    for a in aliases:  # no alias may point at an -e record
        assert Path(a.get("target_db_path", "x.yml")).stem.lower() not in {
            Path(r.db_path).stem.lower() for r in extra.values()
        }, a["name"]


def test_alias_names_do_not_collide_with_catalog_names(records, aliases):
    """aliases.toml header A9: step 3 and step 4 both compare upper-cased names."""
    catalog_names = {r.name.upper() for r in records}
    collisions = {
        a["name"].upper()
        for a in aliases
        if not a.get("wildcard") and a["name"].upper() in catalog_names
    }
    assert collisions == ALIAS_COLLISION_ALLOWLIST


@pytest.mark.parametrize("name", ["CaCO3-e", "LaF3-e", "MgF2-Dodge-e"])
def test_extraordinary_only_by_exact_db_name(prov, name):
    for variant in (name.upper(), name.lower(), name.replace("-e", "_e")):
        res = prov.resolve(variant)
        assert res.record is None or not res.record.name.lower().endswith(("-e", "_e")), variant
    res = prov.resolve(name)
    assert res.record is not None and res.record.name == name
    assert res.match_type == "exact" and not res.ordinary_only
    assert any("이상광(e)" in w for w in res.warnings), res.warnings
    assert "복굴절: o만" not in res.warnings


def test_quartz_e_alias_is_proxy(prov):
    res = prov.resolve("QUARTZ-E")
    assert res.match_type == "proxy"
    assert res.record.name == "quartz-o"
    assert res.ordinary_only


def test_eco550_resolves_via_supplement(prov):
    res = prov.resolve("ECO550")
    assert res.record is not None
    assert res.step.name in ("SUPPLEMENT", "CATALOG_EXACT")
    assert prov.index(res, LAMBDA_D) == pytest.approx(1.603, abs=1e-3)


def test_unresolved_supplement_entries_are_not_records(prov):
    assert prov.resolve("ECO550_E").record is None or prov.resolve("ECO550_E").match_type != "exact"


# User decision 2026-10-22: these ZMX names resolve as proxies (warning badge); PTFE stays unresolved.
# (ZMX name, target db_path, target record name, wavelength um). VIG06 -> IG6 is IR-only (1.0-12.0 um).
USER_PROXIES = [
    ("BAFN11", "specs/hoya/optical/BAF11.yml", "BAF11", LAMBDA_D),
    ("SK5", "specs/schott/optical/N-SK5.yml", "N-SK5", LAMBDA_D),
    ("FD10", "specs/hoya/optical/E-FD10.yml", "E-FD10", LAMBDA_D),
    ("ECO550_E", "supplement/LIGHTPATH/ECO550", "ECO550", LAMBDA_D),
    ("ECO550M", "supplement/LIGHTPATH/ECO550", "ECO550", LAMBDA_D),
    ("VIG06", "specs/vitron/infrared/IG6.yml", "IG6", 10.0),
]


@pytest.mark.parametrize("name,db_path,target,wl", USER_PROXIES)
def test_user_decision_proxies_resolve_with_warning(prov, name, db_path, target, wl):
    res = prov.resolve(name)
    assert res.match_type == "proxy", (name, res.match_type, res.provenance)
    assert res.step.name == "EXACT_ALIAS"
    assert res.record.db_path == db_path and res.record.name == target
    assert PROXY_WARNING.format(name=name, target=target) in res.warnings
    n = prov.index(res, wl)
    assert math.isfinite(n) and 1.4 < n < 3.0, (name, n)


def test_vig06_proxy_is_ir_only(prov):
    res = prov.resolve("VIG06")
    assert res.record.wl_range_um == (1.0, 12.0)
    with pytest.raises(GlassRangeError):
        prov.index(res, LAMBDA_D)


def test_ptfe_stays_unresolved(prov):
    res = prov.resolve("PTFE")
    assert (res.match_type, res.record) == ("missing", None)


def test_baf2_gcat_infrared_picks_crystran(prov):
    assert prov.resolve("BAF2", gcat=("INFRARED",)).record.catalog == "CRYSTRAN"
    assert prov.resolve("BAF2", gcat=("CDGM",)).record.catalog == "CDGM"
