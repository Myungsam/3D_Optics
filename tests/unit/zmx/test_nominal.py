"""zmx/nominal.py: NAME/NOTE parsing, name-mismatch warning, CSV lookup (AC-6 inputs)."""
from __future__ import annotations

import warnings

import pytest

from optray import config
from optray.zmx.nominal import (
    NameMismatchWarning,
    check_name_mismatch,
    lookup_nominal,
    name_mismatch_message,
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


# --- R1 MED-1 / MED-2 -------------------------------------------------------------

NEG_NAME = "Plano-Concave, f = -50.0 mm, N-BK7"


def test_signed_focal_length_parsed():
    assert parse_name_focal_length(NEG_NAME) == -50.0
    assert parse_name_focal_length("Lens, f = +25 mm") == 25.0
    assert parse_name_focal_length("Lens, f = \u221212.5 mm") == -12.5


def test_diverging_name_compares_magnitudes():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_name_mismatch(NEG_NAME, -50.0) is None
        assert check_name_mismatch(NEG_NAME, 50.0) is None  # sign is not judged
        assert check_name_mismatch("Concave f = 50 mm", -50.0) is None  # sign-less NAME
    with pytest.warns(NameMismatchWarning):
        assert check_name_mismatch("Concave f = 50 mm", -75.0) is not None


@pytest.mark.parametrize("efl", [0.0, float("inf"), float("-inf"), float("nan")])
def test_degenerate_efl_returns_none(efl):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_name_mismatch(AL_NAME, efl) is None


def test_message_is_contract_template_and_default_tol_is_contract_constant():
    from optray.contracts.zmx_types import NAME_MISMATCH_WARN_REL, NAME_MISMATCH_WARNING

    assert name_mismatch_warn_rel() == NAME_MISMATCH_WARN_REL  # toml and contract agree
    with pytest.warns(NameMismatchWarning):
        msg = check_name_mismatch(AL_NAME, 200.0)
    assert msg == NAME_MISMATCH_WARNING.format(stated=150.0, efl=200.0, rel=0.25)


def test_name_mismatch_message_is_pure_and_check_wraps_it():
    # i2-r1 LOW-3: the rule without a Python warning (the loader's channel is LoadResult.warnings)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        msg = name_mismatch_message(AL_NAME, 200.0)
        assert name_mismatch_message(AL_NAME, 150.0) is None
        assert name_mismatch_message("no focal length", 200.0) is None
        assert name_mismatch_message(AL_NAME, float("nan")) is None
    with pytest.warns(NameMismatchWarning):
        assert check_name_mismatch(AL_NAME, 200.0) == msg


def test_check_name_mismatch_does_not_read_tests_data(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "repo_root", lambda: tmp_path)  # no tests/data there
    with pytest.warns(NameMismatchWarning):
        assert check_name_mismatch(AL_NAME, 200.0) is not None


def test_lookup_nominal_cached_per_path(tmp_path):
    csv_path = tmp_path / "n.csv"
    header = "part,quantity,value_mm,ref_lambda_um,kind,tol_rel_mfr\n"
    csv_path.write_text(header + "P1,efl,10.0,0.5876,nominal,0.01\n", encoding="utf-8")
    first = lookup_nominal("P1", csv_path=csv_path)
    assert first is not None and first.value_mm == 10.0 and first.tol_rel_mfr == 0.01
    csv_path.unlink()  # a second call is served from the cache
    assert lookup_nominal("P1", csv_path=csv_path) is first
