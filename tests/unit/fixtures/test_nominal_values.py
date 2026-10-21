"""tests/data/nominal_values.csv 스키마와 PDF 추출 회귀 테스트 (AC-6 입력 데이터)."""

from __future__ import annotations

import csv
import importlib.util
import sys
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = ROOT / "tests" / "data" / "nominal_values.csv"
COLUMNS = [
    "part", "vendor", "quantity", "value_mm", "ref_lambda_um",
    "kind", "tol_rel_mfr", "source", "note",
]
QUANTITIES = {"efl", "bfl", "wd"}
KINDS = {"nominal", "self_consistency", "nominal_ref"}

_spec = importlib.util.spec_from_file_location(
    "extract_nominal_from_pdf", ROOT / "scripts" / "extract_nominal_from_pdf.py")
extract = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = extract
_spec.loader.exec_module(extract)

_data_root = os.environ.get("OPTRAY_DATA_ROOT")
needs_data = pytest.mark.skipif(
    not _data_root or not Path(_data_root).exists(), reason="OPTRAY_DATA_ROOT 없음")


@pytest.fixture(scope="module")
def rows() -> list[dict[str, str]]:
    with open(CSV_PATH, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == COLUMNS
        return list(reader)


def test_schema_and_values(rows):
    assert len(rows) >= 10
    for r in rows:
        assert r["part"] and r["vendor"] in {"thorlabs", "edmundoptics"}
        assert r["quantity"] in QUANTITIES, r
        assert r["kind"] in KINDS, r
        assert float(r["value_mm"]) > 0, r
        assert r["source"], r
        if r["tol_rel_mfr"]:
            assert 0 < float(r["tol_rel_mfr"]) < 0.1, r


def test_all_ref_lambda_present(rows):
    for r in rows:
        assert 0.2 < float(r["ref_lambda_um"]) < 20, r


def test_required_parts(rows):
    keys = {(r["part"], r["quantity"], r["kind"]) for r in rows}
    for key in [
        ("LA1131", "efl", "nominal"), ("LA1131", "bfl", "nominal"),
        ("AL100200G", "efl", "nominal"), ("AL100200G", "wd", "nominal_ref"),
        ("AL100200G", "wd", "self_consistency"),
        ("AL75150G", "efl", "nominal"),
        ("45-089", "efl", "nominal"), ("45-089", "bfl", "self_consistency"),
    ]:
        assert key in keys


def test_a6_discrepancy_recorded(rows):
    notes = [r["note"] for r in rows if r["part"] == "AL100200G" and r["quantity"] == "efl"]
    assert any("6.696119e-13" in n and "6.9611893658e-13" in n for n in notes)


def test_parse_text_garbled_sign():
    text = ("DESIGN WAVELENGTH: 587.6nm1.\nFOCAL LENGTH: f=49.8mm �� 1%2.\n"
            "BACK FOCAL LENGTH(REF): bf=46.3mm3.\n")
    nom = extract.parse_text(text)
    assert nom.ref_lambda_um == pytest.approx(0.5876)
    assert (nom.efl_mm, nom.efl_tol_rel, nom.bfl_mm) == (49.8, 0.01, 46.3)


@needs_data
@pytest.mark.parametrize("part, lam, efl, bfl, wd", [
    ("LA1131", 0.5876, 49.8, 46.3, None),
    ("AL100200G", 0.532, 200.0, None, 187.5),
])
def test_extraction_regression(part, lam, efl, bfl, wd):
    found = extract.pdf_path_for(part, Path(_data_root))
    assert found is not None
    nom = extract.parse_text(extract.pdf_text(found[0]))
    assert nom.ref_lambda_um == pytest.approx(lam)
    assert nom.efl_mm == efl and nom.efl_tol_rel == 0.01
    assert nom.bfl_mm == bfl and nom.wd_mm == wd


@needs_data
def test_csv_matches_pdfs(rows):
    """CSV의 PDF 출처 행은 현재 추출 결과와 같아야 한다."""
    for r in rows:
        if not r["source"].endswith(".pdf"):
            continue
        nom = extract.parse_text(extract.pdf_text(Path(_data_root) / r["source"]))
        got = {"efl": nom.efl_mm, "bfl": nom.bfl_mm, "wd": nom.wd_mm}[r["quantity"]]
        assert got == float(r["value_mm"]), r["part"]
        assert nom.ref_lambda_um == pytest.approx(float(r["ref_lambda_um"])), r["part"]
