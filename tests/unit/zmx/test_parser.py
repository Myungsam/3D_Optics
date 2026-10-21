"""Header parser tests on the fixtures in tests/data/zmx (lexed with the frozen ``lex``)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from optray.contracts.zmx_types import (
    MULTI_CONFIG_WARNING,
    DecodedText,
    RejectReason,
    UnsupportedZmx,
    ZmxDocument,
)
from optray.zmx.decode import decode as decode_bytes
from optray.zmx.lexer import lex
from optray.zmx.parser import parse_header

DATA = Path(__file__).resolve().parents[2] / "data" / "zmx"


def load(name: str) -> ZmxDocument:
    path = DATA / f"{name}.zmx"
    return lex(decode_bytes(path.read_bytes(), path))


def doc_from(text: str) -> ZmxDocument:
    return lex(DecodedText(text, "test"))


MINIMAL = "UNIT MM\nWAVM 1 0.5876 1\nPWAV 1\nSURF 0\n  DISZ INFINITY\nSURF 1\n  DISZ 1\n"


def test_la1131_active_wavelengths_from_ftyp() -> None:
    h = parse_header(load("LA1131"))
    assert h.wavelengths_um == pytest.approx((0.4861, 0.5876, 0.6563))
    assert h.primary_wl_index == 1
    assert h.mode == "SEQ" and h.unit == "MM"
    assert h.enpd_mm == pytest.approx(22.86)
    assert h.gcat == ("SCHOTT", "INFRARED", "MISC")
    assert h.name.startswith("LA1131")
    assert h.note.startswith("FOR INFORMATION ONLY")
    assert math.isinf(h.object_thickness)
    assert h.warnings == ()


def test_al100200g_24_wavm_rows_one_active() -> None:
    doc = load("AL100200G")
    assert len(doc.header_all("WAVM")) == 24
    h = parse_header(doc)
    assert h.wavelengths_um == pytest.approx((0.532,))
    assert h.primary_wl_index == 0
    assert h.enpd_mm == pytest.approx(85.0)


def test_legacy_ftyp_two_fields_uses_wavm_count() -> None:
    h = parse_header(load("22-155"))
    assert h.wavelengths_um == pytest.approx((0.5876,))
    assert h.primary_wl_index == 0
    assert h.vers is None
    assert h.enpd_mm == pytest.approx(6.0)


def test_legacy_ftyp_drops_placeholder_rows() -> None:
    text = "FTYP 0 0\nWAVM 1 0.4861 1\nWAVM 2 0.5876 1\nWAVM 3 0.55 1\nWAVM 4 0.55 1\nSURF 0\nDISZ 1\nSURF 1\nDISZ 1\n"
    assert parse_header(doc_from(text)).wavelengths_um == pytest.approx((0.4861, 0.5876))


def test_45_089_single_wavelength() -> None:
    h = parse_header(load("45-089"))
    assert h.wavelengths_um == pytest.approx((0.5876,))
    assert h.gcat[:2] == ("SCHOTT", "OHARA")


def test_missing_mode_means_seq() -> None:
    doc = load("LA1116-AB")
    assert doc.header_first("MODE") is None
    h = parse_header(doc)
    assert h.mode == "SEQ"
    assert h.primary_wl_index == 1


def test_nsc_rejected() -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_header(load("BSF2550"))
    assert exc.value.reason is RejectReason.MODE_NSC
    assert exc.value.message == "미지원: MODE NSC"


def test_non_mm_unit_rejected() -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_header(doc_from(MINIMAL.replace("UNIT MM", "UNIT IN")))
    assert exc.value.reason is RejectReason.UNSUPPORTED_UNIT
    assert exc.value.message == "미지원: UNIT IN"


def test_no_surfaces_rejected() -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_header(doc_from("UNIT MM\nWAVM 1 0.5 1\n"))
    assert exc.value.reason is RejectReason.NO_SURFACES


def test_unknown_mode_malformed() -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_header(doc_from("MODE XYZ\n" + MINIMAL))
    assert exc.value.reason is RejectReason.MALFORMED


def test_missing_wavm_malformed() -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_header(doc_from("SURF 0\nDISZ 1\nSURF 1\nDISZ 1\n"))
    assert exc.value.reason is RejectReason.MALFORMED


def test_bad_wavm_number_malformed_with_line() -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_header(doc_from("WAVM 1 abc 1\nSURF 0\nDISZ 1\nSURF 1\nDISZ 1\n"))
    assert exc.value.reason is RejectReason.MALFORMED
    assert exc.value.message == "미지원: 형식 오류 (줄 1)"


def test_pwav_out_of_range_malformed() -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_header(doc_from(MINIMAL.replace("PWAV 1", "PWAV 3")))
    assert exc.value.reason is RejectReason.MALFORMED


def test_duplicate_mode_uses_first() -> None:
    h = parse_header(doc_from("MODE SEQ\nMODE NSC\n" + MINIMAL))
    assert h.mode == "SEQ"


def test_duplicate_vers_uses_first() -> None:
    h = parse_header(doc_from("VERS 1 2 3\nVERS 9\n" + MINIMAL))
    assert h.vers == "1 2 3"


def test_multi_config_warning() -> None:
    h = parse_header(doc_from(MINIMAL + "MNUM 2 1\n"))
    assert h.warnings == (MULTI_CONFIG_WARNING,)
    assert parse_header(doc_from(MINIMAL + "MNUM 1 1\n")).warnings == ()


def test_defaults_without_enpd_gcat_name() -> None:
    h = parse_header(doc_from(MINIMAL))
    assert h.enpd_mm is None and h.gcat == () and h.name == "" and h.note == ""
    assert h.object_thickness == math.inf


def test_finite_object_thickness() -> None:
    text = MINIMAL.replace("DISZ INFINITY", "DISZ 100.5")
    assert parse_header(doc_from(text)).object_thickness == pytest.approx(100.5)


# --- R1 L4 -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "header",
    [
        "WAVM 1 0 1\n",
        "WAVM 1 -0.55 1\n",
        "WAVM 1 INFINITY 1\n",
        "WAVM 1 1e999 1\n",
        "WAVM 1 0.55 1\nPWAV 1.5\n",
        "WAVM 1 0.55 1\nPWAV INFINITY\n",
        "WAVM 1 0.55 1\nENPD -4\n",
        "WAVM 1 0.55 1\nENPD INFINITY\n",
    ],
)
def test_bad_header_numbers_malformed(header: str) -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_header(doc_from(header + "SURF 0\nDISZ 1\nSURF 1\nDISZ 1\n"))
    assert exc.value.reason is RejectReason.MALFORMED


def test_inactive_zero_wavelength_slot_accepted() -> None:
    header = "FTYP 0 0 1 0 0 0\nWAVM 1 0.55 1\nWAVM 2 0 1\n"
    h = parse_header(doc_from(header + "SURF 0\nDISZ 1\nSURF 1\nDISZ 1\n"))
    assert h.wavelengths_um == (0.55,)


def test_enpd_zero_means_unset() -> None:
    h = parse_header(doc_from("WAVM 1 0.55 1\nENPD 0\nSURF 0\nDISZ 1\nSURF 1\nDISZ 1\n"))
    assert h.enpd_mm is None
