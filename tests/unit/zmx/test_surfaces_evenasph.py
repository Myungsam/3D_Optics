"""EVENASPH parse_kind on AL100200G S1 and synthetic blocks."""

from __future__ import annotations

from pathlib import Path

import pytest

from optray.contracts.zmx_types import (
    PARM_INDICES_USED,
    DecodedText,
    RejectReason,
    SurfaceBlock,
    UnsupportedZmx,
)
from optray.zmx.decode import decode as decode_bytes
from optray.zmx.lexer import lex
from optray.zmx.surfaces.evenasph import parse_kind

DATA = Path(__file__).resolve().parents[2] / "data" / "zmx"


def surf1(name: str = "AL100200G") -> SurfaceBlock:
    path = DATA / f"{name}.zmx"
    doc = lex(decode_bytes(path.read_bytes(), path))
    return next(b for b in doc.surfaces if b.index == 1)


def synthetic(*lines: str) -> SurfaceBlock:
    text = "VERS 1\nSURF 1\n" + "".join(f"  {ln}\n" for ln in lines)
    return lex(DecodedText(text, "utf-8")).surfaces[0]


def test_al100200g_s1():
    g = parse_kind(surf1())
    parm = dict(g.parm)
    assert g.kind == "EVENASPH"
    assert g.conic == -1.0
    assert g.curv == pytest.approx(9.625146704175739643e-03, rel=1e-15)
    assert parm[2] == 4.7161598299657301e-08
    assert parm[3] == 6.9611893658457779e-13
    assert sorted(parm) == list(range(1, 9))
    assert all(parm[i] == 0.0 for i in (1, 4, 5, 6, 7, 8))
    assert g.xdat == ()


def test_parm_sorted_and_verbatim_including_unused_indices():
    g = parse_kind(synthetic("PARM 9 1e-3", "PARM 0 2.5", "PARM 2 3e-8", "PARM 1 0"))
    assert [i for i, _ in g.parm] == [0, 1, 2, 9]
    used = PARM_INDICES_USED["EVENASPH"]
    assert 0 not in used and 9 not in used
    assert dict(g.parm)[0] == 2.5 and dict(g.parm)[9] == 1e-3


def test_defaults_and_fortran_exponent():
    g = parse_kind(synthetic("PARM 1 1.5D-4"))
    assert g.curv == 0.0 and g.conic == 0.0
    assert dict(g.parm)[1] == 1.5e-4


def test_xdat_stored():
    g = parse_kind(synthetic("XDAT 1 0", "XDAT 2 4.5"))
    assert g.xdat == ((1, 0.0), (2, 4.5))


@pytest.mark.parametrize("line", ["PARM 1 abc", "PARM 1", "CURV x", "CONI", "XDAT q 1"])
def test_malformed(line):
    with pytest.raises(UnsupportedZmx) as e:
        parse_kind(synthetic(line))
    assert e.value.reason is RejectReason.MALFORMED


# --- R1 L1 / L2 / L5 ---------------------------------------------------------------


def test_malformed_message_is_contract_template():
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(synthetic("CURV abc"))
    assert exc.value.reason is RejectReason.MALFORMED
    assert exc.value.message == "\ubbf8\uc9c0\uc6d0: \ud615\uc2dd \uc624\ub958 (\uc904 3)"


@pytest.mark.parametrize(
    "line",
    ["PARM INFINITY 1", "PARM 1.5 1", "PARM -1 1", "PARM 2 INFINITY", "XDAT INFINITY 1", "CURV 1e999", "CONI INFINITY"],
)
def test_non_finite_or_bad_index_malformed(line):
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(synthetic(line))
    assert exc.value.reason is RejectReason.MALFORMED


def test_other_type_rejected():
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(synthetic("TYPE STANDARD"))
    assert exc.value.reason is RejectReason.MALFORMED
