"""ODDASPHE parse_kind tests; fixture AX2510-A is ANSI-CRLF (decoded with cp1252)."""

from __future__ import annotations

from pathlib import Path

import pytest

from optray.contracts.zmx_types import (
    PARM_INDICES_USED,
    RejectReason,
    SurfaceBlock,
    Token,
    UnsupportedZmx,
)
from optray.zmx.decode import decode as decode_bytes
from optray.zmx.lexer import lex
from optray.zmx.surfaces.oddasphe import parse_kind

DATA = Path(__file__).resolve().parents[2] / "data" / "zmx"


def ax2510_blocks() -> tuple[SurfaceBlock, ...]:
    path = DATA / "AX2510-A.zmx"
    return lex(decode_bytes(path.read_bytes(), path)).surfaces


def block(*lines: str) -> SurfaceBlock:
    toks = []
    for n, line in enumerate(lines, start=1):
        parts = line.split()
        toks.append(Token(parts[0].upper(), tuple(parts[1:]), n, True, " ".join(parts[1:])))
    return SurfaceBlock(index=2, tokens=tuple(toks), start_line=0)


def test_ax2510_surface2_coefficients() -> None:
    surf2 = next(b for b in ax2510_blocks() if b.index == 2)
    geo = parse_kind(surf2)
    assert geo.kind == "ODDASPHE"
    assert geo.curv == 0.0
    assert geo.conic == 0.0
    assert geo.parm == (
        (1, -1.763269807085e-1),
        (2, 0.0),
        (3, 0.0),
        (4, 0.0),
        (5, 0.0),
        (6, 0.0),
        (7, 0.0),
        (8, 0.0),
    )
    assert geo.xdat == ()


def test_ax2510_coefficients_match_lexed_tokens() -> None:
    surf2 = next(b for b in ax2510_blocks() if b.index == 2)
    lexed = {int(t.fields[0]): float(t.fields[1]) for t in surf2.tokens if t.keyword == "PARM"}
    assert dict(parse_kind(surf2).parm) == lexed


def test_parm_used_range_is_one_to_eight() -> None:
    assert PARM_INDICES_USED["ODDASPHE"] == tuple(range(1, 9))


def test_curv_conic_and_unsorted_parm() -> None:
    geo = parse_kind(block("TYPE ODDASPHE", 'CURV 0.02 0 0 0 0 ""', "CONI -0.5", "PARM 3 1e-3", "PARM 1 2.5D-2"))
    assert geo.curv == 0.02
    assert geo.conic == -0.5
    assert geo.parm == ((1, 0.025), (3, 1e-3))


def test_parm_zero_and_beyond_eight_kept_verbatim() -> None:
    geo = parse_kind(block("TYPE ODDASPHE", "PARM 0 3", "PARM 9 4"))
    assert geo.parm == ((0, 3.0), (9, 4.0))


def test_duplicate_parm_last_wins() -> None:
    assert parse_kind(block("TYPE ODDASPHE", "PARM 2 1", "PARM 2 5")).parm == ((2, 5.0),)


def test_missing_keywords_default_to_zero() -> None:
    geo = parse_kind(block("TYPE ODDASPHE"))
    assert (geo.curv, geo.conic, geo.parm, geo.xdat) == (0.0, 0.0, (), ())


def test_xdat_collected() -> None:
    assert parse_kind(block("TYPE ODDASPHE", "XDAT 1 2")).xdat == ((1, 2.0),)


@pytest.mark.parametrize(
    "bad",
    ["PARM 1", "PARM x 1", "PARM -1 1", "PARM 1 abc", "PARM 1 nan", "CURV abc", "CONI", "XDAT 1", "TYPE STANDARD"],
)
def test_malformed_rejected(bad: str) -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(block(bad))
    assert exc.value.reason is RejectReason.MALFORMED
    assert "줄 1" in exc.value.message
    assert exc.value.surface_index == 2


# --- R1 L2 / L5 --------------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    ["PARM INFINITY 1", "PARM 1.5 1", "PARM -1 1", "PARM 2 INFINITY", "XDAT INFINITY 1", "CURV 1e999", "CONI INFINITY"],
)
def test_non_finite_or_bad_index_malformed(line: str) -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(block(line))
    assert exc.value.reason is RejectReason.MALFORMED


def test_integral_float_index_accepted() -> None:
    assert dict(parse_kind(block("PARM 2.0 1e-3")).parm) == {2: 1e-3}
