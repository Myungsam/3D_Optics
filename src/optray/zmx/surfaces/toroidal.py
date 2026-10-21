"""TOROIDAL surface geometry: TYPE, CURV, CONI, PARM, XDAT (D7, F-geom-4).

PARM 1 = radius of rotation (must be 0), PARM 2..8 = y², y⁴, … y¹⁴ coefficients.
XDAT 1 = Zernike term count, XDAT 2 = normalisation radius, XDAT 3.. = Zernike coefficients.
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

_ZERNIKE_COEF_FIRST = 3


def _malformed(block: SurfaceBlock, tok: Token) -> UnsupportedZmx:
    message = REJECT_MESSAGES[RejectReason.MALFORMED].format(line=tok.line_no)
    return UnsupportedZmx(RejectReason.MALFORMED, message, block.index)


def _number(block: SurfaceBlock, tok: Token, field: int) -> float:
    fields = tok.numeric_fields
    try:
        return finite_number(fields[field])
    except (ValueError, IndexError):
        raise _malformed(block, tok) from None


def _indexed(block: SurfaceBlock, keyword: str) -> tuple[tuple[int, float], ...]:
    """Every ``keyword i value`` line verbatim as sorted (i, value); a repeated i keeps the last."""
    found: dict[int, float] = {}
    for tok in block.tokens:
        if tok.keyword != keyword:
            continue
        try:
            index = index_number(tok.numeric_fields[0])
        except (ValueError, IndexError):
            raise _malformed(block, tok) from None
        found[index] = _number(block, tok, 1)
    return tuple(sorted(found.items()))


def _scalar(block: SurfaceBlock, keyword: str) -> float:
    value = 0.0
    for tok in block.tokens:
        if tok.keyword == keyword:
            value = _number(block, tok, 0)
    return value


def _reject(block: SurfaceBlock, what: str) -> UnsupportedZmx:
    message = REJECT_MESSAGES[RejectReason.TOROIDAL_PARAM].format(what=what, surf=block.index)
    return UnsupportedZmx(RejectReason.TOROIDAL_PARAM, message, block.index)


def parse_kind(block: SurfaceBlock) -> SurfaceGeometry:
    for tok in block.tokens:
        if tok.keyword == "TYPE" and (not tok.fields or tok.fields[0].upper() != "TOROIDAL"):
            raise _malformed(block, tok)

    parm = _indexed(block, "PARM")
    xdat = _indexed(block, "XDAT")

    xd = dict(xdat)
    if xd.get(1, 0.0) > 0 and any(v != 0.0 for i, v in xdat if i >= _ZERNIKE_COEF_FIRST):
        raise _reject(block, "Zernike 항")
    if dict(parm).get(1, 0.0) != 0.0:
        raise _reject(block, "회전 반경")

    return SurfaceGeometry(
        kind="TOROIDAL",
        curv=_scalar(block, "CURV"),
        conic=_scalar(block, "CONI"),
        parm=parm,
        xdat=xdat,
    )
