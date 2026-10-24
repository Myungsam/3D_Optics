"""COORDBRK surfaces and SCBD/SCAD decenters (plan §3.2 SCBD row, F13, R6, AC-2(7)).

``SCBD <f0> <order> <f2> <dx> <dy> <tx> <ty> <tz>`` (SCAD identical): f0 must be
``SCBD_REQUIRED_F0``, f2 must be ``SCBD_REQUIRED_F2`` and order one of
``SCBD_ALLOWED_ORDER``; anything else is ``RejectReason.SCBD_FLAGS``. COORDBRK PARM 1-6 are
dx, dy, tx, ty, tz, order.
"""

from __future__ import annotations

from optray.contracts.zmx_types import (
    REJECT_MESSAGES,
    SCBD_ALLOWED_ORDER,
    SCBD_REQUIRED_F0,
    SCBD_REQUIRED_F2,
    Decenter,
    RejectReason,
    SurfaceBlock,
    SurfaceGeometry,
    Token,
    UnsupportedZmx,
)
from optray.zmx.surfaces.numeric import finite_number, index_number

_DECENTER_KEYWORDS = ("SCBD", "SCAD")


def _malformed(token: Token) -> UnsupportedZmx:
    msg = REJECT_MESSAGES[RejectReason.MALFORMED].format(line=token.line_no)
    return UnsupportedZmx(RejectReason.MALFORMED, msg)


def _numbers(token: Token, count: int) -> tuple[float, ...]:
    fields = token.numeric_fields
    if len(fields) < count:
        raise _malformed(token)
    try:
        return tuple(finite_number(f) for f in fields[:count])
    except ValueError:
        raise _malformed(token) from None


def _scbd_flags(surf: int) -> UnsupportedZmx:
    msg = REJECT_MESSAGES[RejectReason.SCBD_FLAGS].format(surf=surf)
    return UnsupportedZmx(RejectReason.SCBD_FLAGS, msg, surf)


def _order_flag(value: float, surf: int) -> int:
    order = int(value)
    if order != value or order not in SCBD_ALLOWED_ORDER:
        raise _scbd_flags(surf)
    return order


def _parse_decenter(token: Token, surf: int) -> Decenter:
    f0, order, f2, dx, dy, tx, ty, tz = _numbers(token, 8)
    if f0 != SCBD_REQUIRED_F0 or f2 != SCBD_REQUIRED_F2:
        raise _scbd_flags(surf)
    return Decenter(dx, dy, tx, ty, tz, _order_flag(order, surf))


def parse_decenters(block: SurfaceBlock) -> tuple[Decenter | None, Decenter | None]:
    """(SCBD before, SCAD after) of one surface block; ``None`` when the line is absent.
    The last line wins if a keyword repeats."""
    found: dict[str, Decenter] = {}
    for token in block.tokens:
        if token.keyword in _DECENTER_KEYWORDS:
            found[token.keyword] = _parse_decenter(token, block.index)
    return found.get("SCBD"), found.get("SCAD")


def parse_kind(block: SurfaceBlock) -> SurfaceGeometry:
    """TYPE COORDBRK block -> geometry: CURV and CONI are 0, PARM/XDAT verbatim (sorted). An order (PARM 6)
    outside ``SCBD_ALLOWED_ORDER`` is ``MALFORMED`` at its PARM line (W7 core L6: not the SCBD message)."""
    parm: dict[int, float] = {}
    xdat: dict[int, float] = {}
    order_token: Token | None = None
    curv = conic = 0.0
    for token in block.tokens:
        if token.keyword == "TYPE":
            if not token.fields or token.fields[0].upper() != "COORDBRK":
                raise _malformed(token)
        elif token.keyword == "CURV":
            curv = _numbers(token, 1)[0]
        elif token.keyword == "CONI":
            conic = _numbers(token, 1)[0]
        elif token.keyword in ("PARM", "XDAT"):
            _, value = _numbers(token, 2)
            try:
                idx = index_number(token.numeric_fields[0])
            except ValueError:
                raise _malformed(token) from None
            (parm if token.keyword == "PARM" else xdat)[idx] = value
            if token.keyword == "PARM" and idx == 6:
                order_token = token
    order = parm.get(6, 0.0)
    if order_token is not None and (int(order) != order or int(order) not in SCBD_ALLOWED_ORDER):
        raise _malformed(order_token)
    return SurfaceGeometry(
        kind="COORDBRK",
        curv=curv,
        conic=conic,
        parm=tuple(sorted(parm.items())),
        xdat=tuple(sorted(xdat.items())),
    )


def coordbrk_decenter(geometry: SurfaceGeometry) -> Decenter:
    """COORDBRK PARM 1-6 (dx, dy, tx, ty, tz, order) -> :class:`Decenter`."""
    dx, dy, tx, ty, tz, order = (dict(geometry.parm).get(i, 0.0) for i in range(1, 7))
    return Decenter(dx, dy, tx, ty, tz, int(order))
