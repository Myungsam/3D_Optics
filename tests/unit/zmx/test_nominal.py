"""zmx/nominal.py: NAME/NOTE parsing, name-mismatch warning, CSV lookup (AC-6 inputs)."""
from __future__ import annotations

import warnings

import pytest

from optray import config
from optray.zmx.nominal import (
    NameMismatchWarning,
    check_name_mismatch,
    lookup_nominal,
    name_mismatch_warn_rel,
    parse_name_focal_length,
    parse_note_lens,
)

BOM_LE, BOM_BE = bytes([0xFF, 0xFE]), bytes([0xFE, 0xFF])
AL_NAME = ("AL75150G-A, Aspheric Singlet, Diffraction Limited at 532nm, "
           "λ = 0.5320 μm, f = 150.0000 mm, Plano-Convex, Uncoated, Unmounted")


def test_al100200g_name_states_150():
    assert parse_name_focal_length(AL_NAME) == 150.0


def test_name_without_f_is_none():
    assert parse_name_focal_length("LA1131 Plano-Convex - N-BK7") is None
    assert parse_name_focal_length("45089 Achromatic Lens") is None


def test_efl_keyword_and_no_false_positive_on_words():
    assert parse_name_focal_length("Doublet, EFL = 6 mm") == 6.0
    assert parse_name_focal_length("Coated, half = 3 mm") is None


def test_al100200g_mismatch_warning_against_200():
    assert name_mismatch_warn_rel() == 0.05
    with pytest.warns(NameMismatchWarning, match="150"):
        msg = check_name_mismatch(AL_NAME, 200.0)
    assert msg is not None and "200" in msg


def test_consistent_name_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_name_mismatch(AL_NAME, 150.0) is None
        assert check_name_mismatch(AL_NAME, 150.0 * 1.049) is None
        assert check_name_mismatch("LA1131 Plano-Convex - N-BK7", 49.8) is None


def test_just_over_tolerance_warns():
    with pytest.warns(NameMismatchWarning):
        check_name_mismatch(AL_NAME, 150.0 * 1.06)


def test_45_089_note_is_6mm():
    note = lexer_note("45-089")
    lens = parse_note_lens(note)
    assert lens is not None
    assert (lens.kind, lens.diameter_mm, lens.efl_mm) == ("ACH", 3.0, 6.0)
    assert parse_note_lens("0 LENS ACH 3 X 6 MGF2 TS\nsecond line").efl_mm == 6.0
    assert parse_note_lens("FOR INFORMATION ONLY") is None


def test_la1131_csv_lookup():
    nv = lookup_nominal("LA1131")
    assert nv is not None
    assert nv.value_mm == 49.8
    assert nv.ref_lambda_um == 0.5876
    assert nv.kind == "nominal"
    assert nv.tol_rel_mfr == 0.01


def test_csv_lookup_other_parts_and_missing():
    assert lookup_nominal("AL100200G").ref_lambda_um == 0.532
    assert lookup_nominal("45-089").value_mm == 6.0
    assert lookup_nominal("LA1131", "bfl").value_mm == 46.3
    assert lookup_nominal("NOPE") is None
    assert lookup_nominal("45-089", "bfl") is None  # only self_consistency row


def lexer_note(part: str) -> str:
    """NOTE text of a fixture ZMX, joined with newlines (as parse_header does)."""
    raw = (config.repo_root() / "tests" / "data" / "zmx" / f"{part}.zmx").read_bytes()
    text = raw.decode("utf-16" if raw[:2] in (BOM_LE, BOM_BE) else "utf-8-sig")
    notes = [ln[5:] for ln in text.splitlines() if ln.startswith("NOTE ")]
    return chr(10).join(notes)
