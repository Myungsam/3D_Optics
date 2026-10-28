"""tests/data/nominal_values.csv 스키마 테스트 (AC-6 입력 데이터).

PDF 추출 회귀 테스트는 벤더 아카이브(PDF)와 함께 삭제했다 (사용자 결정 2026-10-28). CSV 값은 그때 추출한 기록이다.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = ROOT / "tests" / "data" / "nominal_values.csv"
COLUMNS = [
    "part",
    "vendor",
    "quantity",
    "value_mm",
    "ref_lambda_um",
    "kind",
    "tol_rel_mfr",
    "source",
    "note",
]
QUANTITIES = {"efl", "bfl", "wd"}
KINDS = {"nominal", "self_consistency", "nominal_ref"}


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
        ("LA1131", "efl", "nominal"),
        ("LA1131", "bfl", "nominal"),
        ("AL100200G", "efl", "nominal"),
        ("AL100200G", "wd", "nominal_ref"),
        ("AL100200G", "wd", "self_consistency"),
        ("AL75150G", "efl", "nominal"),
        ("45-089", "efl", "nominal"),
        ("45-089", "bfl", "self_consistency"),
    ]:
        assert key in keys


def test_a6_discrepancy_recorded(rows):
    notes = [r["note"] for r in rows if r["part"] == "AL100200G" and r["quantity"] == "efl"]
    assert any("6.696119e-13" in n and "6.9611893658e-13" in n for n in notes)
