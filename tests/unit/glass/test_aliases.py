import csv
import fnmatch
import importlib.util
import tomllib
from pathlib import Path

import pytest
import yaml

from optray.contracts.glass_types import AliasEntry

ROOT = Path(__file__).parents[3]
SPECIAL_NAMES = {"MIRROR", "___BLANK"}


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def doc() -> dict:
    with open(ROOT / "data" / "glass" / "aliases.toml", "rb") as f:
        return tomllib.load(f)


@pytest.fixture(scope="module")
def entries(doc) -> list[AliasEntry]:
    return [AliasEntry(**row) for row in doc["alias"]]


@pytest.fixture(scope="module")
def db_data() -> Path:
    fetch = _load_script("fetch_glass_db")
    target = fetch.default_target()
    if not fetch.is_valid_cache(target):
        pytest.fail(f"유리 DB 캐시가 없다: {target} - scripts/fetch_glass_db.py를 먼저 실행한다")
    return target / "database" / "data"


@pytest.fixture(scope="module")
def catalog_stems(db_data) -> set[str]:
    """specs/<제조사>/<구분>/<이름>.yml 의 이름(대소문자 유지). 카탈로그 정확 일치 대상."""
    return {p.stem for p in (db_data / "specs").glob("*/*/*.yml") if p.name != "about.yml"}


@pytest.fixture(scope="module")
def zmx_names() -> list[str]:
    path = _load_script("glass_name_coverage").reports_dir() / "glass_names.csv"
    if not path.is_file():
        pytest.fail(f"GLAS 이름 보고서가 없다: {path} - scripts/glass_name_coverage.py를 먼저 실행한다")
    with open(path, encoding="utf-8", newline="") as f:
        return [row["glas_name"] for row in csv.DictReader(f)]


def test_schema(doc, entries):
    assert set(doc) == {"alias", "missing"}
    assert len(entries) >= 30
    for e in entries:
        assert e.match_type in ("alias", "proxy")
        assert e.name and e.target_db_path and e.provenance.strip()
        assert isinstance(e.wildcard, bool) and isinstance(e.molded, bool)
    for row in doc["alias"]:
        assert set(row) <= {"name", "target_db_path", "match_type", "provenance", "wildcard", "molded"}
    for row in doc["missing"]:
        assert set(row) == {"name", "reason"}


def test_names_unique(entries, doc):
    names = [e.name for e in entries]
    assert len(names) == len(set(names))
    missing = [m["name"] for m in doc["missing"]]
    assert len(missing) == len(set(missing))
    assert not set(missing) & set(names)


def test_wildcard_rows(entries):
    wild = [e for e in entries if e.wildcard]
    assert {e.name for e in wild} >= {"*_MOLD", "*_M"}
    for e in wild:
        assert "*" in e.name
        assert e.target_db_path == "{base}"
        assert e.match_type == "proxy" and e.molded
    for e in entries:
        if not e.wildcard:
            assert "*" not in e.name and "{" not in e.target_db_path


def test_targets_exist(entries, db_data):
    with open(ROOT / "data" / "glass" / "supplement.yaml", encoding="utf-8") as f:
        supplement_paths = {e["db_path"] for e in yaml.safe_load(f)["entries"]}
    for e in entries:
        if e.wildcard:
            continue
        if e.target_db_path.startswith("supplement/"):  # proxy onto a supplement record (2026-10-22)
            assert e.target_db_path in supplement_paths, f"{e.name} -> {e.target_db_path}"
            continue
        assert (db_data / e.target_db_path).is_file(), f"{e.name} -> {e.target_db_path}"


def test_no_alias_shadows_exact_catalog_name(entries, catalog_stems):
    clash = [e.name for e in entries if not e.wildcard and e.name in catalog_stems]
    assert clash == []


def test_molded_flag_consistent(entries):
    for e in entries:
        if e.wildcard:
            continue
        has_suffix = any(fnmatch.fnmatchcase(e.name, e_w.name) for e_w in entries if e_w.wildcard)
        assert e.molded == has_suffix, e.name


def test_known_mappings(entries):
    by = {e.name: e for e in entries if not e.wildcard}
    assert by["F_SILICA"].target_db_path == "main/SiO2/nk/Malitson.yml"
    assert by["CAF2"].target_db_path == "main/CaF2/nk/Malitson.yml"
    assert by["ZNSE"].target_db_path.startswith("main/ZnSe/")
    assert by["C79-80"].match_type == "proxy"
    assert by["D-ZK3M"].target_db_path == "specs/cdgm/optical/D-ZK3.yml"
    assert by["D-ZLAF52LA_M"].target_db_path == by["D-ZLAF52LAM"].target_db_path
    assert by["BD2"].target_db_path.endswith("BD-2.yml")
    assert by["QUARTZ"].target_db_path == by["QUARTZ-E"].target_db_path
    assert by["QUARTZ-E"].target_db_path.endswith("quartz-o.yml")
    assert by["BAFN10"].target_db_path.endswith("N-BAF10.yml")
    assert by["NOA61"].target_db_path.startswith("other/optical adhesives/NOA-61/")
    assert by["ACRYLIC"].target_db_path.startswith("organic/")


def test_zmx_glas_names_all_accounted(entries, doc, catalog_stems, zmx_names):
    assert len(zmx_names) == 113
    alias_names = {e.name for e in entries if not e.wildcard}
    missing_names = {m["name"] for m in doc["missing"]}
    unaccounted = [
        n
        for n in zmx_names
        if n not in SPECIAL_NAMES and n not in catalog_stems and n not in alias_names and n not in missing_names
    ]
    assert unaccounted == []
    # 미해결 이름은 alias 하지 않으며 실제 보고서에 있는 이름이다.
    assert missing_names <= set(zmx_names)
    assert not missing_names & catalog_stems
    assert missing_names == {"ECO550", "SLW-1.8", "PTFE"}  # 6 became proxies (user decision 2026-10-22)
