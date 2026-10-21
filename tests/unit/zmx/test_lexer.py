"""Lexer tests on the fixtures in tests/data/zmx (decode by BOM in a local helper)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from optray.contracts.zmx_types import (
    SURFACE_KEYWORDS_ALL,
    DecodedText,
    RejectReason,
    SurfaceBlock,
    UnsupportedZmx,
    ZmxDocument,
    parse_number,
)
from optray.zmx.lexer import lex, lex_line

DATA = Path(__file__).resolve().parents[2] / "data" / "zmx"


def decode(name: str) -> DecodedText:
    raw = (DATA / f"{name}.zmx").read_bytes()
    if raw.startswith(b"\xff\xfe"):
        return DecodedText(raw.decode("utf-16"), "utf-16-le-bom")
    if raw.startswith(b"\xef\xbb\xbf"):
        return DecodedText(raw[3:].decode("utf-8"), "utf-8-bom")
    return DecodedText(raw.decode("latin-1"), "ascii")


def load(name: str) -> ZmxDocument:
    return lex(decode(name))


def kw(block: SurfaceBlock, keyword: str):
    return [t for t in block.tokens if t.keyword == keyword]


def one(block: SurfaceBlock, keyword: str):
    found = kw(block, keyword)
    assert len(found) == 1, (block.index, keyword, found)
    return found[0]


def header(doc: ZmxDocument, keyword: str):
    return [t for t in doc.header if t.keyword == keyword]


def floats(tok):
    return [parse_number(f) for f in tok.numeric_fields]


# --- helpers -------------------------------------------------------------------


def test_lex_line_basics():
    t = lex_line('  curv 1.5E-2 0 0 0 0 ""', 7)
    assert (t.keyword, t.fields, t.line_no, t.indented) == ("CURV", ("1.5E-2", "0", "0", "0", "0", '""'), 7, True)
    assert lex_line("   \t", 1) is None
    assert lex_line("", 1) is None
    assert lex_line("stop", 3).indented is False


def test_lex_line_quoted_string_kept_whole():
    t = lex_line('COFN QF "COATING THOR.DAT" X', 1)
    assert t.fields == ("QF", '"COATING THOR.DAT"', "X")
    assert t.text == 'QF "COATING THOR.DAT" X'


def test_lex_line_text_is_verbatim_rest_of_line():
    t = lex_line("  NAME   LA1131  Plano-Convex - N-BK7  ", 1)
    assert t.text == "LA1131  Plano-Convex - N-BK7"
    assert lex_line("STOP", 1).text == ""
    assert lex_line("NOTE 0 A  B", 1).text == "0 A  B"


def test_numeric_fields_skip_quoted():
    t = lex_line('  DIAM 12.7 1 0 0 1 ""', 1)
    assert t.numeric_fields == ("12.7", "1", "0", "0", "1")
    assert parse_number("INFINITY") == math.inf


def test_line_endings_and_line_numbers():
    text = "VERS 1\r\nMODE SEQ\n\nSURF 0\r  DISZ 1\n"
    doc = lex(DecodedText(text, "ascii"))
    assert [t.line_no for t in doc.header] == [1, 2]
    assert doc.surfaces[0].start_line == 4
    assert doc.surfaces[0].tokens[0].line_no == 5


def test_empty_text():
    doc = lex(DecodedText("", "ascii"))
    assert doc.header == () and doc.surfaces == () and doc.trailer == ()


def test_malformed_surf_raises():
    for text, line in (("VERS 1\nSURF x\n", 2), ("VERS 1\n\nSURF\n", 3)):
        with pytest.raises(UnsupportedZmx) as exc:
            lex(DecodedText(text, "ascii"))
        assert exc.value.reason is RejectReason.MALFORMED
        assert exc.value.message == f"미지원: 형식 오류 (줄 {line})"


# --- LA1131 (ascii, new format) -------------------------------------------------


def test_la1131_structure():
    doc = load("LA1131")
    assert not doc.legacy_format
    assert [s.index for s in doc.surfaces] == [0, 1, 2, 3]
    assert doc.header_first("MODE").fields == ("SEQ",)
    assert header(doc, "NAME")[0].fields[0] == "LA1131"
    assert header(doc, "ENPD")[0].fields == ("2.286E+1",)
    assert header(doc, "GCAT")[0].fields == ("SCHOTT", "INFRARED", "MISC")
    assert header(doc, "FTYP")[0].fields[3] == "3"
    assert header(doc, "PWAV")[0].fields == ("2",)
    wavm = header(doc, "WAVM")
    assert len(wavm) == 24
    assert floats(wavm[1]) == [2.0, 0.5876, 1.0]
    assert len(header(doc, "NOTE")) == 2
    assert len(header(doc, "COFN")) == 2
    assert header(doc, "COFN")[0].fields[1] == '"COATINGTHOR.DAT"'


def test_la1131_surface_values():
    doc = load("LA1131")
    s0, s1, s2, s3 = doc.surfaces
    assert math.isinf(floats(one(s0, "DISZ"))[0])
    assert floats(one(s1, "CURV"))[0] == pytest.approx(0.03883495145631069700)
    assert floats(one(s1, "DISZ")) == [5.34]
    assert one(s1, "GLAS").fields[0] == "N-BK7"
    assert one(s1, "COMM").fields == ("LA1131",)
    assert kw(s1, "STOP") and not kw(s2, "STOP")
    assert one(s1, "TYPE").fields == ("STANDARD",)
    assert floats(one(s1, "DIAM"))[:2] == [12.7, 1.0]
    assert one(s1, "FLAP").fields == ("0", "1.27E+1", "0")
    assert floats(one(s2, "DISZ"))[0] == pytest.approx(44.20486329487)
    assert floats(one(s3, "DIAM"))[:2] == [pytest.approx(0.3584516158236), 0.0]
    assert all(t.indented for s in doc.surfaces for t in s.tokens)
    assert s1.start_line > header(doc, "COFN")[-1].line_no


def test_la1131_trailer():
    doc = load("LA1131")
    assert [t.keyword for t in doc.trailer] == ["BLNK", "TOL", "MNUM", "MOFF"]
    assert not any(t.indented for t in doc.trailer)
    assert doc.trailer[0].fields == ()
    assert doc.trailer[3].fields[2] == '""'


# --- AL100200G (utf-16, EVENASPH) -------------------------------------------------


def test_al100200g():
    doc = load("AL100200G")
    assert not doc.legacy_format
    assert len(doc.surfaces) == 4
    types = [one(s, "TYPE").fields[0] for s in doc.surfaces]
    assert types == ["STANDARD", "EVENASPH", "STANDARD", "STANDARD"]
    s1 = doc.surfaces[1]
    assert floats(one(s1, "CURV"))[0] == pytest.approx(9.625146704e-3)
    parms = {int(p.fields[0]): parse_number(p.fields[1]) for p in kw(s1, "PARM")}
    assert parms[3] == pytest.approx(6.9611893658e-13)
    assert set(parms) <= set(range(1, 9))
    assert floats(one(doc.surfaces[2], "DISZ"))[0] == pytest.approx(187.4963, abs=1e-3)
    assert floats(one(doc.surfaces[2], "DIAM"))[:2] == [pytest.approx(41.0568, abs=1e-3), 0.0]
    assert header(doc, "FTYP")[0].fields[3] == "1"
    assert "AL75150G-A" in " ".join(header(doc, "NAME")[0].fields)


# --- 45-089 (Edmund achromat, utf-16) -----------------------------------------------


def test_45_089():
    doc = load("45-089")
    assert not doc.legacy_format
    assert sum(1 for s in doc.surfaces if kw(s, "GLAS")) == 2
    assert len(doc.surfaces) >= 4
    assert all(len(kw(s, "CURV")) <= 1 for s in doc.surfaces)
    assert sum(1 for s in doc.surfaces if kw(s, "STOP")) == 1
    assert doc.trailer == ()  # Edmund files end right after the last surface
    assert [one(s, "GLAS").fields[0] for s in doc.surfaces if kw(s, "GLAS")] == ["N-BAF10", "N-SF10"]
    assert floats(one(doc.surfaces[3], "DISZ"))[0] == pytest.approx(4.3455217039572123)
    assert kw(doc.surfaces[1], "COAT")[0].fields == ("EO_MGF2(550nm)",)


# --- MPD124-M01 (SCBD, COORDBRK, MIRROR) ---------------------------------------------


def test_mpd124_scbd_and_coordbrk():
    doc = load("MPD124-M01")
    assert [s.index for s in doc.surfaces] == [0, 1, 2, 3, 4]
    s2 = doc.surfaces[2]
    scbd = one(s2, "SCBD")
    assert len(scbd.fields) == 8
    assert floats(scbd) == [1.0, 0.0, 0.0, 0.0, pytest.approx(-35.92102448428), 0.0, 0.0, 0.0]
    assert one(s2, "GLAS").fields[0] == "MIRROR"
    assert floats(one(s2, "DISZ"))[0] == pytest.approx(-43.360512242138306)
    assert floats(one(s2, "CONI")) == [-1.0]
    assert floats(one(s2, "OBDC"))[1] == pytest.approx(35.92102448428)
    assert floats(one(s2, "CLAP")) == [0.0, pytest.approx(12.7), 0.0]
    assert kw(s2, "STOP")
    s3 = doc.surfaces[3]
    assert one(s3, "TYPE").fields == ("COORDBRK",)
    parm = {int(p.fields[0]): parse_number(p.fields[1]) for p in kw(s3, "PARM")}
    assert parm == {1: 0.0, 2: 0.0, 3: -45.0, 4: 0.0, 5: 0.0, 6: 0.0}
    assert math.isinf(floats(one(doc.surfaces[0], "DISZ"))[0])
    assert floats(one(doc.surfaces[4], "DIAM"))[0] == pytest.approx(1.9657681844874746e-14)


def test_mpd124_blank_line_inside_block_and_valueless_keyword():
    doc = load("MPD124-M01")
    s0 = doc.surfaces[0]
    fimp = one(s0, "FIMP")
    assert fimp.fields == ()
    # the blank line after FIMP must neither terminate the block nor produce a token
    assert kw(s0, "POPS")
    nxt = s0.tokens[s0.tokens.index(fimp) + 1]
    assert nxt.line_no == fimp.line_no + 2


# --- 22-155 (legacy) ------------------------------------------------------------------


def test_legacy_22_155():
    doc = load("22-155")
    assert doc.legacy_format
    assert header(doc, "MODE") == [] and header(doc, "VERS") == []
    assert header(doc, "XFLD")[0].fields == ("0",)
    assert header(doc, "FWGT")[0].fields == ("1",)
    assert header(doc, "FTYP")[0].fields == ("0", "0")
    assert floats(header(doc, "WAVM")[0]) == [1.0, 0.5876]
    assert header(doc, "NAME")[0].fields == ("22155",)
    assert [s.index for s in doc.surfaces] == [0, 1, 2, 3]
    s1 = doc.surfaces[1]
    # lowercase keyword is upper-cased; unindented lines still belong to the block
    assert not any(t.indented for t in s1.tokens)
    assert [t.keyword for t in s1.tokens] == ["STOP", "COMM", "CURV", "DISZ", "GLAS", "COAT", "DIAM", "OEMA", "CLAP"]
    assert floats(one(s1, "CURV"))[0] == pytest.approx(9.38967136150235e-2)
    assert one(s1, "GLAS").fields == ("C79-80",)
    assert floats(one(doc.surfaces[2], "CURV"))[0] == pytest.approx(-9.38967136150235e-2)
    assert doc.trailer == ()
    assert doc.surfaces[3].tokens[-1].keyword == "DISZ"


def test_legacy_terminators_end_block():
    text = "NAME x\nSURF 0\nCURV 0\nDISZ 1\nSURF 1\nCURV 1\nblnk\nTOL TOFF 0\nMNUM 1 1\n"
    doc = lex(DecodedText(text, "ascii"))
    assert doc.legacy_format
    assert [s.index for s in doc.surfaces] == [0, 1]
    assert [t.keyword for t in doc.surfaces[1].tokens] == ["CURV"]
    assert [t.keyword for t in doc.trailer] == ["BLNK", "TOL", "MNUM"]


# --- LA1116-AB (new format, no MODE, duplicate VERS) ------------------------------------


def test_legacy_is_indent_only_not_vers():
    # VERS present but nothing indented -> legacy; no VERS but indented -> not legacy
    assert lex(DecodedText("VERS 1\nSURF 0\nCURV 0\n", "ascii")).legacy_format
    assert not lex(DecodedText("NAME x\nSURF 0\n  CURV 0\n", "ascii")).legacy_format


def test_tole_is_not_a_legacy_terminator():
    doc = lex(DecodedText("SURF 0\nCURV 0\nTOLE 1 2\nDISZ 1\nBLNK\n", "ascii"))
    assert [t.keyword for t in doc.surfaces[0].tokens] == ["CURV", "TOLE", "DISZ"]
    assert [t.keyword for t in doc.trailer] == ["BLNK"]


def test_la1116_ab_no_mode():
    doc = load("LA1116-AB")
    assert not doc.legacy_format
    assert header(doc, "MODE") == []
    assert len(header(doc, "VERS")) == 2  # duplicated in the file; lexer does not dedupe
    assert [s.index for s in doc.surfaces] == [0, 1, 2, 3]
    s1 = doc.surfaces[1]
    assert one(s1, "SSID").fields == ("1",)
    assert one(s1, "COAT").fields == ("THORABLO",)
    assert one(s1, "GLAS").fields[0] == "N-BK7"
    assert floats(one(s1, "CURV"))[0] == pytest.approx(0.19417475728155340)
    assert floats(one(s1, "DISZ")) == [2.46]
    assert kw(s1, "STOP")
    assert floats(header(doc, "WAVM")[1])[1] == pytest.approx(0.588)
    assert header(doc, "PWAV")[0].fields == ("2",)
    assert header(doc, "XAIM")[0].fields == ("0",)
    assert [t.keyword for t in doc.trailer] == ["BLNK", "TOL", "MNUM", "MOFF"]


# --- unknown keyword preservation, synthetic fixtures --------------------------------------


def test_unknown_surface_keyword_preserved():
    doc = load("reject_unknown_keyword")
    s2 = doc.surfaces[2]
    foo = one(s2, "FOOO")
    assert foo.keyword not in SURFACE_KEYWORDS_ALL
    assert any(parse_number(f) != 0 for f in foo.fields)
    assert kw(s2, "CURV") and kw(s2, "DISZ")


def test_unknown_header_surface_and_trailer_keywords_preserved():
    text = "VERS 1\nQQQQ 1 2\nSURF 0\n  CURV 0\n  WWWW 3\nZZZZ 9\n"
    doc = lex(DecodedText(text, "ascii"))
    assert header(doc, "QQQQ")[0].fields == ("1", "2")
    assert [t.keyword for t in doc.surfaces[0].tokens] == ["CURV", "WWWW"]
    assert [t.keyword for t in doc.trailer] == ["ZZZZ"]


def test_scbd_reject_fixtures_are_lexed():
    f0 = one(load("reject_scbd_f0").surfaces[2], "SCBD")
    f2 = one(load("reject_scbd_f2").surfaces[2], "SCBD")
    assert floats(f0)[0] == 2.0
    assert floats(f2)[2] == 1.0


@pytest.mark.parametrize("name", ["plate_scbd20", "plate_coordbrk20", "mirror_fold", "cyl45", "landscape"])
def test_synthetic_lenses_lex(name):
    doc = load(name)
    assert len(doc.surfaces) >= 3
    assert [s.index for s in doc.surfaces] == list(range(len(doc.surfaces)))


def test_plate_scbd20_has_scbd_tilt():
    doc = load("plate_scbd20")
    scbds = [floats(t) for s in doc.surfaces for t in kw(s, "SCBD")]
    assert [v[5] for v in scbds] == [20.0, 0.0]  # tilt x on the front surface, second SCBD is a no-op


def test_ps810_scbd_tilt():
    doc = load("PS810-A")
    tilts = sorted(abs(floats(t)[5]) for s in doc.surfaces for t in kw(s, "SCBD"))
    assert tilts and tilts[-1] == pytest.approx(3.883, abs=1e-3)


def test_toroidal_and_oddasphe_fixtures():
    cyl = load("45-940")
    assert any(t.fields == ("TOROIDAL",) for s in cyl.surfaces for t in kw(s, "TYPE"))
    axi = load("AX2510-A")
    assert any(t.fields == ("ODDASPHE",) for s in axi.surfaces for t in kw(s, "TYPE"))


@pytest.mark.parametrize("name", ["enc_ascii_lf", "enc_utf8bom_crlf", "enc_utf16le_bom"])
def test_encoding_variants_lex_identically(name):
    def sig(d):
        return (
            [(t.keyword, t.fields) for t in d.header],
            [(s.index, [(t.keyword, t.fields) for t in s.tokens]) for s in d.surfaces],
            [(t.keyword, t.fields) for t in d.trailer],
        )

    assert sig(load(name)) == sig(load("enc_ascii_crlf"))


def test_nsc_header_still_lexes():
    # MODE NSC is a parser decision; the lexer must not reject.
    doc = load("BSF2550")
    assert doc.header_first("MODE").fields == ("NSC",)
