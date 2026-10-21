"""ODDASPHE kind parser: TYPE, CURV, CONI, PARM, XDAT of one ``SURF`` block (M2 l.474).

PARM 1..8 are the odd-asphere coefficients beta_1..beta_8 of r^1..r^8 (``PARM_INDICES_USED``).
``parm`` keeps every PARM line verbatim (F-geom-4), including index 0 and indices > 8; a later
duplicate line overrides an earlier one. Consumers read the used range with ``Surface.parm_dense(8)``.
"""

from __future__ import annotations

from optray.contracts.zmx_types import (
    REJECT_MESSAGES,
    RejectReason,
    SurfaceBlock,
    SurfaceGeometry,
    Token,
    UnsupportedZmx,
)
from optray.zmx.surfaces.numeric import finite_number, index_number

KIND = "ODDASPHE"


def _malformed(tok: Token, surf: int) -> UnsupportedZmx:
    return UnsupportedZmx(
        RejectReason.MALFORMED,
        REJECT_MESSAGES[RejectReason.MALFORMED].format(line=tok.line_no),
        surf,
    )


def _number(tok: Token, field: str, surf: int) -> float:
    try:
        return finite_number(field)
    except ValueError:
        raise _malformed(tok, surf) from None


def _first_number(tok: Token, surf: int) -> float:
    fields = tok.numeric_fields
    if not fields:
        raise _malformed(tok, surf)
    return _number(tok, fields[0], surf)


def _indexed(tok: Token, surf: int) -> tuple[int, float]:
    """``PARM i value`` / ``XDAT i value`` -> ``(i, value)``; ``i`` must be a non-negative integer."""
    fields = tok.numeric_fields
    if len(fields) < 2:
        raise _malformed(tok, surf)
    try:
        index = index_number(fields[0])
    except ValueError:
        raise _malformed(tok, surf) from None
    return index, _number(tok, fields[1], surf)


def parse_kind(block: SurfaceBlock) -> SurfaceGeometry:
    """Parse the ODDASPHE-specific keywords. Raises ``UnsupportedZmx(MALFORMED)`` on a bad number,
    a PARM/XDAT line without ``index value``, or a ``TYPE`` other than ODDASPHE."""
    surf = block.index
    curv = 0.0
    conic = 0.0
    parm: dict[int, float] = {}
    xdat: dict[int, float] = {}
    for tok in block.tokens:
        if tok.keyword == "TYPE":
            if not tok.fields or tok.fields[0].upper() != KIND:
                raise _malformed(tok, surf)
        elif tok.keyword == "CURV":
            curv = _first_number(tok, surf)
        elif tok.keyword == "CONI":
            conic = _first_number(tok, surf)
        elif tok.keyword == "PARM":
            i, v = _indexed(tok, surf)
            parm[i] = v
        elif tok.keyword == "XDAT":
            i, v = _indexed(tok, surf)
            xdat[i] = v
    return SurfaceGeometry(
        kind=KIND,
        curv=curv,
        conic=conic,
        parm=tuple(sorted(parm.items())),
        xdat=tuple(sorted(xdat.items())),
    )
