"""TOROIDAL parse_kind: fixtures 45-940 and cyl45, synthetic reject paths (D7)."""

from __future__ import annotations

from pathlib import Path

import pytest

from optray.contracts.zmx_types import (
    DecodedText,
    RejectReason,
    SurfaceBlock,
    UnsupportedZmx,
)
from optray.zmx.decode import decode as decode_bytes
from optray.zmx.lexer import lex
from optray.zmx.surfaces.toroidal import parse_kind

DATA = Path(__file__).resolve().parents[2] / "data" / "zmx"


def decode(name: str) -> DecodedText:
    path = DATA / f"{name}.zmx"
    return decode_bytes(path.read_bytes(), path)


def toroidal_blocks(name: str) -> list[SurfaceBlock]:
    doc = lex(decode(name))
    return [b for b in doc.surfaces if any(t.keyword == "TYPE" and t.fields[0] == "TOROIDAL" for t in b.tokens)]


def synth(*lines: str, index: int = 3) -> SurfaceBlock:
    body = "\n".join(f"  {ln}" for ln in lines)
    text = f"VERS 120928 0 30221\nMODE SEQ\nSURF {index}\n  TYPE TOROIDAL\n{body}\n"
    doc = lex(DecodedText(text, "ascii"))
    return doc.surfaces[0]


def test_fixture_45_940_parses():
    blocks = toroidal_blocks("45-940")
    assert blocks
    for block in blocks:
        geo = parse_kind(block)
        assert geo.kind == "TOROIDAL"
        assert dict(geo.xdat)[1] == 0.0
        assert dict(geo.parm).get(1, 0.0) == 0.0


def test_fixture_cyl45_parses():
    (block,) = toroidal_blocks("cyl45")
    geo = parse_kind(block)
    assert geo.kind == "TOROIDAL"
    assert geo.curv == pytest.approx(0.02)
    assert geo.conic == 0.0
    assert geo.parm == tuple((i, 0.0) for i in range(0, 9))
    assert geo.xdat == ()


def test_parm_and_xdat_verbatim_sorted():
    block = synth(
        'CURV 0.01 0 0 0 0 ""',
        "CONI -1.5",
        "PARM 3 1e-5",
        "PARM 0 0",
        "PARM 2 2e-4",
        'XDAT 2 100 0 0 1 0 0 ""',
        'XDAT 1 0 0 0 1 0 0 ""',
        "XDAT 3 7",
    )
    geo = parse_kind(block)
    assert geo.curv == 0.01
    assert geo.conic == -1.5
    assert geo.parm == ((0, 0.0), (2, 2e-4), (3, 1e-5))
    # XDAT 1 == 0 -> Zernike terms inactive, nonzero XDAT 3 is not a reject
    assert geo.xdat == ((1, 0.0), (2, 100.0), (3, 7.0))


def test_zernike_reject():
    block = synth("CURV 0.01", "XDAT 1 1", "XDAT 2 100", "XDAT 3 0.5", index=5)
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(block)
    assert exc.value.reason is RejectReason.TOROIDAL_PARAM
    assert exc.value.message == "미지원: TOROIDAL Zernike 항 (SURF 5)"
    assert exc.value.surface_index == 5


def test_zernike_count_with_zero_coefficients_accepted():
    geo = parse_kind(synth("XDAT 1 3", "XDAT 2 100", "XDAT 3 0", "XDAT 4 0"))
    assert dict(geo.xdat)[1] == 3.0


def test_rotation_radius_reject():
    block = synth("CURV 0.01", "PARM 1 50", index=2)
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(block)
    assert exc.value.reason is RejectReason.TOROIDAL_PARAM
    assert exc.value.message == "미지원: TOROIDAL 회전 반경 (SURF 2)"


def test_zernike_checked_before_rotation_radius():
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(synth("PARM 1 50", "XDAT 1 1", "XDAT 3 1"))
    assert "Zernike 항" in exc.value.message


def test_malformed_number():
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(synth("CURV abc"))
    assert exc.value.reason is RejectReason.MALFORMED
    assert "줄 5" in exc.value.message


def test_wrong_type_is_malformed():
    text = "VERS 120928 0 30221\nSURF 1\n  TYPE STANDARD\n  CURV 0\n"
    block = lex(DecodedText(text, "ascii")).surfaces[0]
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(block)
    assert exc.value.reason is RejectReason.MALFORMED


# --- R1 L2 / L5 --------------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    ["PARM INFINITY 1", "PARM 1.5 1", "PARM -1 1", "PARM 2 INFINITY", "XDAT INFINITY 1", "CURV 1e999", "CONI INFINITY"],
)
def test_non_finite_or_bad_index_malformed(line):
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(synth(line))
    assert exc.value.reason is RejectReason.MALFORMED
