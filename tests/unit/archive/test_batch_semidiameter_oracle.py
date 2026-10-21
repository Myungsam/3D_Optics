"""Unit tests of the aggregation logic in scripts/batch_semidiameter_oracle.py (no tracing)."""

from __future__ import annotations

import csv
import importlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
tool = importlib.import_module("batch_semidiameter_oracle")


def _row(part, within, vendor="thorlabs", surf=3):
    return {"part": part, "vendor": vendor, "path": f"{part}.zmx", "surf": surf, "kind": "STANDARD",
            "auto_diam_mm": 1.0, "traced_mm": 1.0, "ratio": 1.0, "within": within}


def test_within_tolerance_is_relative_with_an_absolute_floor():
    assert tool.within_tolerance(12.4316, 12.4316 * 1.0049)
    assert not tool.within_tolerance(12.4316, 12.4316 * 1.0051)
    assert tool.within_tolerance(12.4316, 12.4316 * 0.9951)
    assert not tool.within_tolerance(12.4316, 12.4316 * 0.9949)
    assert tool.within_tolerance(1.97e-14, 8e-15)  # a focused image: both ~0, below the floor
    assert not tool.within_tolerance(1.97e-14, 1e-3)


def test_summarize_counts_surfaces_and_files():
    rows = [_row("A", True), _row("A", True, surf=4), _row("B", True), _row("B", False, surf=4),
            _row("C", False, vendor="edmundoptics")]
    out = tool.summarize(rows, ["finite object", "load rejected", "finite object"])
    assert out["n_files"] == 3
    assert out["n_surfaces"] == 5
    assert out["n_within"] == 3
    assert out["fraction"] == pytest.approx(3 / 5)
    assert out["n_files_all_within"] == 1
    assert out["fraction_files"] == pytest.approx(1 / 3)
    assert out["fraction_by_vendor"] == {"edmundoptics": 0.0, "thorlabs": 0.75}
    assert out["excluded"] == {"finite object": 2, "load rejected": 1}
    assert out["target"] == 0.95


def test_summarize_empty_is_nan_not_an_error():
    out = tool.summarize([], [])
    assert out["n_surfaces"] == 0
    assert math.isnan(out["fraction"])
    assert math.isnan(out["fraction_files"])


def _doc(**lines):
    def header_first(keyword):
        fields = lines.get(keyword)
        return None if fields is None else SimpleNamespace(fields=tuple(fields))

    return SimpleNamespace(header_first=header_first)


def test_single_axis_field_detection():
    assert tool.is_single_axis_field(_doc(FTYP="0 0 1 1 0 0 1".split(), XFLN=["0"] * 12, YFLN=["0"] * 12))
    assert tool.is_single_axis_field(_doc())  # no field lines: on axis
    # only the first FTYP-count entries are active fields; trailing slots are placeholders
    assert tool.is_single_axis_field(_doc(FTYP="0 0 1 3".split(), XFLN=["0", "5"], YFLN=["0", "7"]))
    assert not tool.is_single_axis_field(_doc(FTYP="0 0 2 1".split(), XFLN=["0", "5"], YFLN=["0", "0"]))
    assert not tool.is_single_axis_field(_doc(FTYP="0 0 1 1".split(), XFLN=["0"], YFLN=["3.5"]))
    assert not tool.is_single_axis_field(_doc(XFLN=["0", "0.5"], YFLN=["0"]))  # no FTYP: all listed entries


def test_write_report_columns_and_rows(tmp_path):
    rows = [_row("A", True), _row("B", False)]
    out = tool.write_report(rows, tmp_path / "batch")
    assert out.name == "semidiameter_report.csv"
    with out.open(encoding="utf-8", newline="") as fh:
        read = list(csv.DictReader(fh))
    assert list(read[0]) == tool.COLUMNS
    assert [r["part"] for r in read] == ["A", "B"]
    assert [r["within"] for r in read] == ["True", "False"]


def test_evaluate_file_on_a_fixture_lens_matches_its_auto_diam():
    rows, reason = tool.evaluate_file(("thorlabs", "LA1131", ROOT / "tests" / "data" / "zmx" / "LA1131.zmx"))
    assert reason is None
    assert [r["surf"] for r in rows] == [3]  # only the image surface has an auto DIAM
    assert rows[0]["within"]
    assert rows[0]["ratio"] == pytest.approx(1.0, abs=1e-6)


def test_evaluate_file_excludes_with_a_reason():
    zmx = ROOT / "tests" / "data" / "zmx"
    assert tool.evaluate_file(("t", "x", zmx / "reject_empty.zmx")) == ([], "load rejected")
