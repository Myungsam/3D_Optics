"""COORDBRK parse_kind / coordbrk_decenter and SCBD/SCAD parse_decenters on the fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from optray.contracts.zmx_types import (
    REJECT_MESSAGES,
    Decenter,
    DecodedText,
    RejectReason,
    SurfaceBlock,
    UnsupportedZmx,
)
from optray.zmx.decode import decode as decode_bytes
from optray.zmx.lexer import lex
from optray.zmx.surfaces.coordbrk_scbd import coordbrk_decenter, parse_decenters, parse_kind

DATA = Path(__file__).resolve().parents[2] / "data" / "zmx"


def blocks(name: str) -> dict[int, SurfaceBlock]:
    path = DATA / f"{name}.zmx"
    return {b.index: b for b in lex(decode_bytes(path.read_bytes(), path)).surfaces}


def block_of(text: str, index: int = 2) -> SurfaceBlock:
    doc = lex(DecodedText(f"SURF {index}\n{text}\n", "test"))
    return doc.surfaces[0]


def test_mpd124_decenter_y() -> None:
    found = [parse_decenters(b) for b in blocks("MPD124-M01").values()]
    nonzero = [before for before, _ in found if before is not None and before.dy != 0]
    assert nonzero == [Decenter(0.0, -35.92102448428, 0.0, 0.0, 0.0, 0)]
    assert all(after is None for _, after in found)


def test_ps810_tilts() -> None:
    tilts = [b.tx_deg for b in (parse_decenters(x)[0] for x in blocks("PS810-A").values()) if b]
    assert sorted(t for t in tilts if t) == [-3.883, 3.883]


def test_plate_scbd20() -> None:
    before, after = parse_decenters(blocks("plate_scbd20")[1])
    assert before == Decenter(0.0, 0.0, 20.0, 0.0, 0.0, 0)
    assert after is None


def test_plate_coordbrk20() -> None:
    decs = [coordbrk_decenter(parse_kind(b)) for b in blocks("plate_coordbrk20").values() if b.index in (1, 4)]
    assert decs == [Decenter(0.0, 0.0, 20.0, 0.0, 0.0, 0), Decenter(0.0, 0.0, -20.0, 0.0, 0.0, 1)]


def test_parse_kind_coordbrk_geometry() -> None:
    geo = parse_kind(blocks("plate_coordbrk20")[1])
    assert geo.kind == "COORDBRK"
    assert geo.curv == 0.0 and geo.conic == 0.0
    assert geo.parm == tuple((i, v) for i, v in zip(range(1, 7), (0, 0, 20, 0, 0, 0), strict=True))


@pytest.mark.parametrize("name", ["reject_scbd_f0", "reject_scbd_f2"])
def test_reject_fixtures(name: str) -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_decenters(blocks(name)[2])
    assert exc.value.reason is RejectReason.SCBD_FLAGS
    assert exc.value.message == "미지원: SCBD 플래그 (SURF 2)"
    assert exc.value.surface_index == 2


@pytest.mark.parametrize(
    "line", ["SCBD 1 2 0 0 0 0 0 0", "SCBD 1 0.5 0 0 0 0 0 0", "SCAD 1 0 1 0 0 0 0 0", "SCAD 0 0 0 0 0 0 0 0"]
)
def test_reject_flags_inline(line: str) -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_decenters(block_of("  " + line))
    assert exc.value.reason is RejectReason.SCBD_FLAGS
    assert exc.value.message == "미지원: SCBD 플래그 (SURF 2)"


def test_scad_and_order_one() -> None:
    before, after = parse_decenters(block_of("  SCBD 1 1 0 1 2 3 4 5\n  SCAD 1 0 0 -1 -2 -3 -4 -5"))
    assert before == Decenter(1, 2, 3, 4, 5, 1)
    assert after == Decenter(-1, -2, -3, -4, -5, 0)


def test_absent_and_malformed() -> None:
    assert parse_decenters(block_of("  DISZ 5")) == (None, None)
    with pytest.raises(UnsupportedZmx) as exc:
        parse_decenters(block_of("  SCBD 1 0 0"))
    assert exc.value.reason is RejectReason.MALFORMED
    with pytest.raises(UnsupportedZmx) as exc:
        parse_decenters(block_of("  SCBD 1 0 0 0 x 0 0 0"))
    assert exc.value.reason is RejectReason.MALFORMED


def test_coordbrk_bad_order_rejected() -> None:
    """W7 core L6: a COORDBRK order (PARM 6) outside {0, 1} is MALFORMED at its PARM line, not the SCBD message (the
    surface has no SCBD line)."""
    for value in ("2", "0.5"):
        with pytest.raises(UnsupportedZmx) as exc:
            parse_kind(block_of(f"  TYPE COORDBRK\n  PARM 6 {value}"))
        assert exc.value.reason is RejectReason.MALFORMED
        assert exc.value.message == REJECT_MESSAGES[RejectReason.MALFORMED].format(line=3)


def test_coordbrk_missing_parms_default_zero() -> None:
    geo = parse_kind(block_of("  TYPE COORDBRK\n  PARM 4 7.5"))
    assert coordbrk_decenter(geo) == Decenter(0.0, 0.0, 0.0, 7.5, 0.0, 0)


# --- R1 L2 / L5 --------------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    ["PARM INFINITY 1", "PARM 1.5 1", "PARM -1 1", "PARM 2 INFINITY", "XDAT INFINITY 1", "CURV 1e999", "CONI INFINITY"],
)
def test_coordbrk_non_finite_or_bad_index_malformed(line: str) -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(block_of(f"TYPE COORDBRK\n{line}"))
    assert exc.value.reason is RejectReason.MALFORMED


def test_coordbrk_other_type_rejected() -> None:
    with pytest.raises(UnsupportedZmx) as exc:
        parse_kind(block_of("TYPE STANDARD"))
    assert exc.value.reason is RejectReason.MALFORMED
