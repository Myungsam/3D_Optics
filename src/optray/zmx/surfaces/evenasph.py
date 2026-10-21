"""EVENASPH kind-specific parse: CURV, CONI, PARM, XDAT (``SurfaceKindParseFn``).

PARM lines are stored verbatim (F-geom-4), including PARM 0 and indices the kind does not
use (``PARM_INDICES_USED["EVENASPH"]`` = 1..8, r²..r¹⁶). ``SurfaceGeometry`` has no warning
channel, so the ``PARM_IGNORED_WARNING`` for non-zero unused indices is emitted by the
loader; this module never rejects on them.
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


def _malformed(block: SurfaceBlock, token: Token) -> UnsupportedZmx:
    message = REJECT_MESSAGES[RejectReason.MALFORMED].format(line=token.line_no)
    return UnsupportedZmx(RejectReason.MALFORMED, message, block.index)


def _number(block: SurfaceBlock, token: Token, field: int) -> float:
    try:
        return finite_number(token.fields[field])
    except (IndexError, ValueError):
        raise _malformed(block, token) from None


def _indexed(block: SurfaceBlock, token: Token) -> tuple[int, float]:
    """``PARM i v`` / ``XDAT i v`` -> ``(i, v)``."""
    try:
        i = index_number(token.fields[0])
    except (IndexError, ValueError):
        raise _malformed(block, token) from None
    return i, _number(block, token, 1)


def parse_kind(block: SurfaceBlock) -> SurfaceGeometry:
    curv = 0.0
    conic = 0.0
    parm: dict[int, float] = {}
    xdat: dict[int, float] = {}
    for token in block.tokens:
        if token.keyword == "TYPE":
            if not token.fields or token.fields[0].upper() != "EVENASPH":
                raise _malformed(block, token)
        elif token.keyword == "CURV":
            curv = _number(block, token, 0)
        elif token.keyword == "CONI":
            conic = _number(block, token, 0)
        elif token.keyword == "PARM":
            i, v = _indexed(block, token)
            parm[i] = v
        elif token.keyword == "XDAT":
            i, v = _indexed(block, token)
            xdat[i] = v
    return SurfaceGeometry(
        kind="EVENASPH",
        curv=curv,
        conic=conic,
        parm=tuple(sorted(parm.items())),
        xdat=tuple(sorted(xdat.items())),
    )
