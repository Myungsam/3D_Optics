"""STANDARD surface parser and the kind-independent keyword handling (plan §3.2, W1 registry C3).

``parse_common`` reads every keyword of a surface block that does not depend on the surface
kind (DISZ, GLAS, STOP, DIAM, aperture keywords, stored solves, ignored and unknown keywords).
``parse_kind`` reads the geometry of a STANDARD block (TYPE, CURV, CONI, PARM, XDAT).

Stored solves and pickups (PKUP, PZUP, PPAR, EDGE, VPAR, VDSZ, TOLE) keep their stored value;
the recomputation check against ``PICKUP_TOLERANCE`` needs other surfaces, so it belongs to the
loader that sees the whole system, not to this single-block parser.
"""

from __future__ import annotations

import dataclasses

from optray.contracts.zmx_types import (
    BLANK_GLASS,
    MIRROR_GLASS,
    MODEL_GLASS_PLACEHOLDER_ND_VD,
    REJECT_MESSAGES,
    SURFACE_KEYWORDS_ALL,
    Aperture,
    CommonSurfaceFields,
    RejectReason,
    SurfaceBlock,
    SurfaceGeometry,
    Token,
    UnsupportedZmx,
    parse_number,
)
from optray.zmx.surfaces.numeric import finite_number, index_number

IGNORED_UNKNOWN_KEYWORD_WARNING = "무시: 키워드 {keyword} (SURF {surf})"
"""An unlisted surface keyword whose numeric fields are all zero (plan §3.2)."""
GLAS_PICKUP_SOLVE = "2"
"""``GLAS name 2 <from> ...``: glass pickup solve (archive: 12 lines, F810*-405 and PS875/879/883-A)."""


def _malformed(tok: Token) -> UnsupportedZmx:
    return UnsupportedZmx(RejectReason.MALFORMED, REJECT_MESSAGES[RejectReason.MALFORMED].format(line=tok.line_no))


def _num(tok: Token, i: int) -> float:
    try:
        return parse_number(tok.fields[i])
    except (IndexError, ValueError):
        raise _malformed(tok) from None


def _finite(tok: Token, i: int) -> float:
    try:
        return finite_number(tok.fields[i])
    except (IndexError, ValueError):
        raise _malformed(tok) from None


def _num_or(tok: Token, i: int, default: float) -> float:
    return _num(tok, i) if i < len(tok.fields) else default


def _glass(tok: Token) -> tuple[str | None, bool, tuple[float, float] | None]:
    """``GLAS name f1 f2 nd vd ...`` -> (glass_name, is_mirror, model_glass).

    ``f1 = 2`` is a pickup of the medium of SURF ``f2``: the name is kept as written and the
    loader, which sees the whole system, replaces the medium (written nd/vd are not a model glass).
    """
    if not tok.fields:
        raise _malformed(tok)
    name = tok.fields[0].strip('"')
    if name.upper() == MIRROR_GLASS:
        return None, True, None
    if len(tok.fields) > 1 and tok.fields[1] == GLAS_PICKUP_SOLVE:
        return name, False, None
    if len(tok.fields) < 5:
        if name.upper() == BLANK_GLASS:
            raise _malformed(tok)
        return name, False, None
    nd, vd = _num(tok, 3), _num(tok, 4)
    if name.upper() == BLANK_GLASS:
        return BLANK_GLASS, False, (nd, vd)
    if nd > 1.0 and vd > 0.0 and (nd, vd) != MODEL_GLASS_PLACEHOLDER_ND_VD:
        return name, False, (nd, vd)
    return name, False, None


def _aperture(tok: Token) -> Aperture:
    kw = tok.keyword
    f0, f1 = _num(tok, 0), _num(tok, 1)
    if kw == "FLAP":
        return Aperture("circ", 0.0, f1, f1, 0.0, 0.0, False)
    if kw in ("CLAP", "OBSC"):
        return Aperture("circ", f0, f1, f1, 0.0, 0.0, kw == "OBSC")
    kind = "rect" if kw == "SQAP" else "ellip"
    return Aperture(kind, 0.0, f0, f1, 0.0, 0.0, _num_or(tok, 2, 0.0) == 1.0)


def _unknown_keyword(tok: Token, surf: int) -> str | None:
    """Reject when any numeric field is non-zero (an unparseable one counts as non-zero)."""
    for field in tok.numeric_fields:
        try:
            nonzero = parse_number(field) != 0.0
        except ValueError:
            nonzero = True
        if nonzero:
            msg = REJECT_MESSAGES[RejectReason.UNSUPPORTED_KEYWORD].format(keyword=tok.keyword, surf=surf)
            raise UnsupportedZmx(RejectReason.UNSUPPORTED_KEYWORD, msg, surf)
    return IGNORED_UNKNOWN_KEYWORD_WARNING.format(keyword=tok.keyword, surf=surf)


def parse_common(block: SurfaceBlock) -> CommonSurfaceFields:
    """Kind-independent fields of one SURF block. Later duplicates win except apertures, which accumulate."""
    thickness = 0.0
    glass_name: str | None = None
    is_mirror = False
    model_glass: tuple[float, float] | None = None
    semi_diameter = 0.0
    semi_diameter_auto = True
    apertures: list[Aperture] = []
    obdc: tuple[float, float] | None = None
    is_stop = False
    warnings: list[str] = []

    for tok in block.tokens:
        kw = tok.keyword
        if kw == "DISZ":
            thickness = _num(tok, 0)
        elif kw == "GLAS":
            glass_name, is_mirror, model_glass = _glass(tok)
        elif kw == "STOP":
            is_stop = True
        elif kw == "DIAM":
            semi_diameter = _num(tok, 0)
            semi_diameter_auto = _num_or(tok, 1, 0.0) == 0.0
        elif kw in ("CLAP", "FLAP", "SQAP", "ELAP", "OBSC"):
            apertures.append(_aperture(tok))
        elif kw == "OBDC":
            obdc = (_num(tok, 0), _num(tok, 1))
        elif kw in SURFACE_KEYWORDS_ALL:
            continue  # kind keywords, stored solves, display keywords
        else:
            warning = _unknown_keyword(tok, block.index)
            if warning is not None:
                warnings.append(warning)

    if obdc is not None:
        apertures = [dataclasses.replace(a, dx=obdc[0], dy=obdc[1]) for a in apertures]
    return CommonSurfaceFields(
        thickness=thickness,
        glass_name=glass_name,
        is_mirror=is_mirror,
        model_glass=model_glass,
        semi_diameter=semi_diameter,
        semi_diameter_auto=semi_diameter_auto,
        apertures=tuple(apertures),
        is_stop=is_stop,
        warnings=tuple(warnings),
    )


def _indexed(block: SurfaceBlock, keyword: str) -> tuple[tuple[int, float], ...]:
    values: dict[int, float] = {}
    for tok in block.tokens:
        if tok.keyword == keyword:
            try:
                index = index_number(tok.fields[0])
            except (IndexError, ValueError):
                raise _malformed(tok) from None
            values[index] = _finite(tok, 1)
    return tuple(sorted(values.items()))


def parse_kind(block: SurfaceBlock) -> SurfaceGeometry:
    """STANDARD geometry: CURV, CONI, and PARM/XDAT verbatim (the loader warns on non-zero PARM)."""
    curv = conic = 0.0
    for tok in block.tokens:
        if tok.keyword == "TYPE":
            if not tok.fields or tok.fields[0].upper() != "STANDARD":
                name = tok.fields[0] if tok.fields else ""
                msg = REJECT_MESSAGES[RejectReason.UNSUPPORTED_TYPE].format(type_name=name, surf=block.index)
                raise UnsupportedZmx(RejectReason.UNSUPPORTED_TYPE, msg, block.index)
        elif tok.keyword == "CURV":
            curv = _finite(tok, 0)
        elif tok.keyword == "CONI":
            conic = _finite(tok, 0)
    return SurfaceGeometry(
        kind="STANDARD",
        curv=curv,
        conic=conic,
        parm=_indexed(block, "PARM"),
        xdat=_indexed(block, "XDAT"),
    )
