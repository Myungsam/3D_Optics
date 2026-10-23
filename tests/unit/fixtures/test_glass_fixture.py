"""tests/data/glass_fixture.json 무결성: 스키마, 출처 커밋, 기준 렌즈 유리 커버리지, 설계 파장 평가."""

import json
import tomllib
from dataclasses import fields
from pathlib import Path

import pytest

from optray.contracts.glass_types import GlassRecord
from optray.contracts.zmx_types import DecodedText
from optray.glass.formulas import refractive_index
from optray.zmx.lexer import lex

DATA = Path(__file__).resolve().parents[2] / "data"
ZMX_DIR = DATA / "zmx"
AC04 = tomllib.loads((DATA / "ac_constants.toml").read_text(encoding="utf-8"))["ac04"]
ENTRIES = json.loads((DATA / "glass_fixture.json").read_text(encoding="utf-8"))
BY_NAME = {e["record"]["name"]: e for e in ENTRIES}

# ZMX GLAS name -> fixture record name (alias/proxy choices follow plan §2.3(d) step 3).
ZMX_TO_RECORD = {
    "N-BK7": "N-BK7",
    "BK7": "N-BK7",
    "N-BAF10": "N-BAF10",
    "N-SF10": "N-SF10",
    "F_SILICA": "SiO2",
    "C79-80": "SiO2",
}
# GLAS names that never need a dispersion record: MIRROR is not a glass (D4); SLW-1.8 is the GRIN
# material of GRIN2306A, which is a reject fixture.
NO_RECORD = {"MIRROR", "SLW-1.8"}
# AC-4 / R4 proxy set, as record names.
REQUIRED_RECORDS = {
    "N-BK7",
    "N-SF10",
    "N-BAF10",
    "N-SF6HT",
    "D-ZK3",
    "SiO2",
    "CaF2",
    "SiO2-Ghosh-o",
    "ZnSe-Connolly",
    "ZnSe-Querry",
}


def _record(name: str) -> GlassRecord:
    d = BY_NAME[name]["record"]
    return GlassRecord(
        **{
            **d,
            "coefficients": tuple(d["coefficients"]),
            "wl_range_um": tuple(d["wl_range_um"]),
            "tabulated": tuple(tuple(r) for r in d["tabulated"]),
        }
    )


def _lens_glass_names() -> set[str]:
    names: set[str] = set()
    for p in sorted(ZMX_DIR.glob("*.zmx")):
        raw = p.read_bytes()
        if raw.startswith((b"PK", b"\xec\x03\x00\x00")) or not raw:
            continue
        if raw.startswith(b"\xff\xfe"):
            text = raw.decode("utf-16")
        elif raw.startswith(b"\xef\xbb\xbf"):
            text = raw[3:].decode("utf-8")
        else:
            text = raw.decode("latin-1")
        doc = lex(DecodedText(text, "ascii"))
        for block in doc.surfaces:
            names.update(t.fields[0] for t in block.tokens if t.keyword == "GLAS" and t.fields)
    return names


def test_unique_names():
    assert len(BY_NAME) == len(ENTRIES)


@pytest.mark.parametrize("name", sorted(BY_NAME))
def test_schema(name):
    e = BY_NAME[name]
    assert set(e) == {"record", "provenance"}
    assert set(e["record"]) == {f.name for f in fields(GlassRecord)}
    rec = _record(name)
    assert rec.formula.startswith(("formula ", "tabulated"))
    lo, hi = rec.wl_range_um
    assert 0 < lo < hi
    if rec.formula.startswith("tabulated"):
        assert rec.tabulated and not rec.coefficients
        assert (rec.tabulated[0][0], rec.tabulated[-1][0]) == (lo, hi)
    else:
        assert rec.coefficients and not rec.tabulated


@pytest.mark.parametrize("name", sorted(BY_NAME))
def test_provenance(name):
    p = BY_NAME[name]["provenance"]
    assert p["db_commit"] == AC04["db_commit"]
    assert p["db_path"] == "database/data/" + BY_NAME[name]["record"]["db_path"]
    assert p["license"] == "CC0-1.0"


def test_required_records_present():
    assert REQUIRED_RECORDS <= set(BY_NAME)


def test_covers_every_fixture_lens_glass():
    used = _lens_glass_names()
    assert used, "no GLAS lines found in tests/data/zmx"
    unmapped = used - set(ZMX_TO_RECORD) - NO_RECORD
    assert not unmapped, f"fixture lens glass without fixture record: {sorted(unmapped)}"
    assert {ZMX_TO_RECORD[g] for g in used if g in ZMX_TO_RECORD} <= set(BY_NAME)


@pytest.mark.parametrize("name", sorted(BY_NAME))
def test_evaluates_at_design_wavelength(name):
    rec = _record(name)
    lo, hi = rec.wl_range_um
    wl = AC04["lambda_d_um"] if lo <= AC04["lambda_d_um"] <= hi else 0.5 * (lo + hi)
    n = float(refractive_index(rec, wl))
    assert 1.0 < n < 5.0


def test_quartz_is_ordinary_ray_flagged():
    assert BY_NAME["SiO2-Ghosh-o"]["record"]["birefringent"] is True
