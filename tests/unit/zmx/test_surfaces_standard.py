"""STANDARD parse_kind and kind-independent parse_common on fixtures and synthetic blocks."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from optray.contracts.zmx_types import (
    BLANK_GLASS,
    Aperture,
    DecodedText,
    RejectReason,
    SurfaceBlock,
    UnsupportedZmx,
)
from optray.zmx.decode import decode as decode_bytes
from optray.zmx.lexer import lex
from optray.zmx.surfaces.standard import parse_common, parse_kind

DATA = Path(__file__).resolve().parents[2] / "data" / "zmx"


def decode(name: str) -> DecodedText:
    path = DATA / f"{name}.zmx"
    return decode_bytes(path.read_bytes(), path)


def surf(name: str, n: int) -> SurfaceBlock:
    return lex(decode(name)).surfaces[n]


def block(*lines: str) -> SurfaceBlock:
    text = "SURF 1\n" + "".join(f"  {line}\n" for line in lines)
    return lex(DecodedText(text, "ascii")).surfaces[0]


def test_la1131_surface1():
    b = surf("LA1131", 1)
    g = parse_kind(b)
    assert (g.kind, g.curv, g.conic, g.parm, g.xdat) == ("STANDARD", 3.883495145631069700e-02, 0.0, (), ())
    c = parse_common(b)
    assert c.thickness == 5.34
    assert (c.glass_name, c.is_mirror, c.model_glass) == ("N-BK7", False, None)
    assert c.semi_diameter == 12.7 and c.semi_diameter_auto is False
    assert c.is_stop is True
    assert c.apertures == (Aperture("circ", 0.0, 12.7, 12.7, 0.0, 0.0, False),)
    assert c.warnings == ()


def test_la1131_other_surfaces():
    c0 = parse_common(surf("LA1131", 0))
    assert math.isinf(c0.thickness) and c0.thickness > 0
    assert c0.glass_name is None and c0.semi_diameter == 0.0 and c0.semi_diameter_auto is True
    assert not c0.is_stop and c0.apertures == ()
    c2 = parse_common(surf("LA1131", 2))
    assert c2.thickness == 4.420486329487e1 and c2.glass_name is None and not c2.is_stop
    c3 = parse_common(surf("LA1131", 3))
    assert c3.thickness == 0.0 and c3.semi_diameter == 3.584516158236e-1 and c3.semi_diameter_auto is True
    assert parse_kind(surf("LA1131", 2)).curv == 0.0


def test_45_089_doublet():
    expected = [
        (2.421307506053269887e-01, 1.97, "N-BAF10", True),
        (-4.237288135593220151e-01, 1.03, "N-SF10", False),
        (-4.608294930875579676e-02, 4.3455217039572123, None, True),
    ]
    for n, (curv, disz, glass, is_clap) in enumerate(expected, start=1):
        b = surf("45-089", n)
        c = parse_common(b)
        assert parse_kind(b).curv == curv
        assert c.thickness == disz and c.glass_name == glass
        assert c.semi_diameter == 1.25 and c.semi_diameter_auto is False
        assert c.apertures == (Aperture("circ", 0.0, 1.25, 1.25, 0.0, 0.0, False),)
        assert c.warnings == ()
        del is_clap
    assert parse_common(surf("45-089", 1)).is_stop
    assert math.isinf(parse_common(surf("45-089", 0)).thickness)


def test_al100200g_aspheric_surface_through_standard_common():
    b = surf("AL100200G", 1)
    c = parse_common(b)
    assert c.thickness == 19.0 and c.glass_name == "N-BK7" and c.model_glass is None
    assert c.semi_diameter == 50.0 and c.semi_diameter_auto is False and c.is_stop
    assert c.apertures == (Aperture("circ", 0.0, 50.0, 50.0, 0.0, 0.0, False),)
    c2 = parse_common(surf("AL100200G", 2))
    assert c2.thickness == 187.49632606588858
    assert c2.semi_diameter == 41.056844101546353 and c2.semi_diameter_auto is True


def test_parm_xdat_verbatim_and_sorted():
    g = parse_kind(block("CURV 0.01", "CONI -1", "PARM 3 2.5", "PARM 1 0", "PARM 3 4.5", "XDAT 2 7"))
    assert g.conic == -1.0 and g.parm == ((1, 0.0), (3, 4.5)) and g.xdat == ((2, 7.0),)


def test_parse_kind_without_type_is_standard_and_other_type_rejected():
    assert parse_kind(block("CURV 0.5")).kind == "STANDARD"
    with pytest.raises(UnsupportedZmx) as e:
        parse_kind(block("TYPE EVENASPH", "CURV 0.5"))
    assert e.value.reason is RejectReason.UNSUPPORTED_TYPE


def test_mirror():
    c = parse_common(block("GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0"))
    assert c.is_mirror is True and c.glass_name is None and c.model_glass is None


def test_blank_glass_model_fields():
    c = parse_common(block("GLAS ___BLANK 1 0 1.62 55.5 0 0 0 0 0 0"))
    assert c.glass_name == BLANK_GLASS and c.model_glass == (1.62, 55.5) and not c.is_mirror


def test_named_glass_model_fallback_rules():
    assert parse_common(block("GLAS N-BK7 0 0 1.5 4.0E+1 0 0")).model_glass is None  # placeholder
    assert parse_common(block("GLAS N-BK7 0 0 0 0 0 0")).model_glass is None  # nd <= 1
    assert parse_common(block("GLAS MYGLASS 0 0 1.7 30 0 0")).model_glass == (1.7, 30.0)
    assert parse_common(block("GLAS N-BK7")).model_glass is None


def test_glas_pickup_keeps_the_written_name_without_model_glass():
    # "GLAS name 2 <from> ..." (pickup solve): the loader takes the medium of SURF <from>; the
    # written nd/vd are not a model glass and a short ___BLANK pickup is not malformed
    for line in ("GLAS ___BLANK 2 6 1.5 40 0 0 0 0 0 0", "GLAS ___BLANK 2 6", "GLAS SILICA 2 2 1.4585 67.8 0 0"):
        c = parse_common(block(line))
        assert (c.glass_name, c.model_glass, c.is_mirror) == (line.split()[1], None, False), line
    assert parse_common(block("GLAS MIRROR 2 2")).is_mirror is True


def test_glas_without_name_is_malformed():
    with pytest.raises(UnsupportedZmx) as e:
        parse_common(block("GLAS"))
    assert e.value.reason is RejectReason.MALFORMED


def test_aperture_keywords():
    c = parse_common(
        block(
            "CLAP 0.5 3 0",
            "FLAP 0 4 0",
            "SQAP 5 1.5 0",
            "SQAP 1 1 1",
            "ELAP 2 1 0",
            "OBSC 0 0.25 0",
        )
    )
    assert c.apertures == (
        Aperture("circ", 0.5, 3.0, 3.0, 0.0, 0.0, False),
        Aperture("circ", 0.0, 4.0, 4.0, 0.0, 0.0, False),
        Aperture("rect", 0.0, 5.0, 1.5, 0.0, 0.0, False),
        Aperture("rect", 0.0, 1.0, 1.0, 0.0, 0.0, True),
        Aperture("ellip", 0.0, 2.0, 1.0, 0.0, 0.0, False),
        Aperture("circ", 0.0, 0.25, 0.25, 0.0, 0.0, True),
    )


def test_obdc_decenters_apertures_regardless_of_order():
    expected = (Aperture("circ", 0.0, 12.7, 12.7, 0.0, 35.92102448428, False),)
    for lines in (("CLAP 0 12.7 0", "OBDC 0 3.592102448428E+01"), ("OBDC 0 3.592102448428E+01", "CLAP 0 12.7 0")):
        assert parse_common(block(*lines)).apertures == expected


def test_mpd124_obdc_fixture():
    for b in lex(decode("MPD124-M01")).surfaces:
        c = parse_common(b)
        if any(a.dy for a in c.apertures):
            assert c.apertures[0].dx == 0.0 and c.apertures[0].dy == 3.592102448428e1
            break
    else:
        pytest.fail("no OBDC surface found in MPD124-M01")


def test_sqap_fixture():
    found = [a for b in lex(decode("45-940")).surfaces for a in parse_common(b).apertures if a.kind == "rect"]
    assert found and set(found) == {Aperture("rect", 0.0, 5.0, 1.5, 0.0, 0.0, False)}


def test_stored_solves_and_ignored_keywords_are_accepted():
    c = parse_common(
        block(
            "PKUP 1 1 1", "PZUP 1 1 1", "PPAR 2 1", "EDGE 5.0 0", "VPAR 2", "VDSZ 0 0", "TOLE 0 0",
            "COMM hello", "COAT EO_MGF2(550nm)", "HIDE 0 0", "MIRR 2 0", "POPS 0 1", "SLAB 3",
            "FIMP", "MEMA 1 0", "OEMA 1 0", "MAZH 0 0", "SSID 4", "SCBD 1 0 0 0 0 0 0 0", "TYPE STANDARD",
        )
    )  # fmt: skip
    assert c.warnings == () and c.thickness == 0.0 and c.apertures == ()


def test_unknown_keyword_nonzero_rejected():
    with pytest.raises(UnsupportedZmx) as e:
        parse_common(block("DISZ 1", "FOOO 1 0 0"))
    assert e.value.reason is RejectReason.UNSUPPORTED_KEYWORD
    assert e.value.message == "미지원: 키워드 FOOO (SURF 1)"
    assert e.value.surface_index == 1


def test_unknown_keyword_all_zero_warns():
    c = parse_common(block("FOOO 0 0.0 0"))
    assert c.warnings == ("무시: 키워드 FOOO (SURF 1)",)


def test_reject_unknown_keyword_fixture():
    doc = lex(decode("reject_unknown_keyword"))
    for b in doc.surfaces[:2]:
        parse_common(b)
    with pytest.raises(UnsupportedZmx) as e:
        parse_common(doc.surfaces[2])
    assert e.value.reason is RejectReason.UNSUPPORTED_KEYWORD
    assert e.value.message == "미지원: 키워드 FOOO (SURF 2)"


def test_malformed_number():
    with pytest.raises(UnsupportedZmx) as e:
        parse_common(block("DISZ abc"))
    assert e.value.reason is RejectReason.MALFORMED
    assert "줄 2" in e.value.message


def test_infinity_thickness_and_defaults():
    c = parse_common(block("DISZ INFINITY"))
    assert math.isinf(c.thickness)
    d = parse_common(block("CURV 0"))
    assert (d.thickness, d.glass_name, d.semi_diameter, d.semi_diameter_auto, d.is_stop) == (
        0.0,
        None,
        0.0,
        True,
        False,
    )


# --- R1 L2 / L5 --------------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    ["PARM INFINITY 1", "PARM 1.5 1", "PARM -1 1", "PARM 2 INFINITY", "XDAT INFINITY 1", "CURV 1e999", "CONI INFINITY"],
)
def test_non_finite_or_bad_index_malformed(line):
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(block(line))
    assert exc.value.reason is RejectReason.MALFORMED
