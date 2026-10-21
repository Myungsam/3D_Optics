"""File-level ZMX header parsing (M1): MODE, UNIT, NAME, NOTE, ENPD, WAVM, PWAV, FTYP, GCAT, MNUM.

Surface blocks are parsed by ``zmx/surfaces/*``; this module only reads the tokens before the
first SURF, SURF 0's DISZ, and the trailer's MNUM.
"""

from __future__ import annotations

import math

from optray.contracts.zmx_types import (
    MULTI_CONFIG_WARNING,
    REJECT_MESSAGES,
    RejectReason,
    Token,
    UnsupportedZmx,
    ZmxDocument,
    ZmxHeader,
    parse_number,
)

_PLACEHOLDER_WL_UM = 0.55
"""Zemax pads the 24 WAVM slots with 0.55 um rows; they are never active (F14)."""


def _malformed(line_no: int) -> UnsupportedZmx:
    return UnsupportedZmx(RejectReason.MALFORMED, REJECT_MESSAGES[RejectReason.MALFORMED].format(line=line_no))


def _number(tok: Token, text: str) -> float:
    try:
        return parse_number(text)
    except ValueError:
        raise _malformed(tok.line_no) from None


def _field(tok: Token, i: int) -> str:
    if i >= len(tok.fields):
        raise _malformed(tok.line_no)
    return tok.fields[i]


def _active_count(doc: ZmxDocument, n_wavm: int) -> int:
    ftyp = doc.header_first("FTYP")
    if ftyp is not None and len(ftyp.fields) >= 4:
        try:
            return max(1, min(int(parse_number(ftyp.fields[3])), n_wavm))
        except ValueError:
            raise _malformed(ftyp.line_no) from None
    return n_wavm


def _wavelengths(doc: ZmxDocument) -> tuple[float, ...]:
    rows = doc.header_all("WAVM")
    if not rows:
        raise _malformed(1)
    wl = [_number(t, _field(t, 1)) for t in rows]
    ftyp = doc.header_first("FTYP")
    if ftyp is not None and len(ftyp.fields) >= 4:
        active = wl[: _active_count(doc, len(wl))]
    else:
        # Legacy FTYP without a count field: all rows except trailing placeholders.
        while len(wl) > 1 and wl[-1] == _PLACEHOLDER_WL_UM:
            wl.pop()
        active = wl
    # Inactive slots may hold 0; only active wavelengths must be positive and finite.
    for t, value in zip(rows, active, strict=False):
        if not (math.isfinite(value) and value > 0.0):
            raise _malformed(t.line_no)
    return tuple(active)


def _note(doc: ZmxDocument) -> str:
    lines = []
    for tok in doc.header_all("NOTE"):
        text = tok.text
        head, _, rest = text.partition(" ")
        lines.append(rest.strip() if head.isdigit() else text)
    return "\n".join(lines)


def _object_thickness(doc: ZmxDocument) -> float:
    block = next((b for b in doc.surfaces if b.index == 0), doc.surfaces[0])
    for tok in block.tokens:
        if tok.keyword == "DISZ":
            return _number(tok, _field(tok, 0))
    return 0.0


def parse_header(doc: ZmxDocument) -> ZmxHeader:
    """Parse the file-level fields of ``doc``.

    Raises ``UnsupportedZmx``: MODE_NSC, UNSUPPORTED_UNIT, MALFORMED (bad number, no WAVM, PWAV out
    of range, unknown MODE) and NO_SURFACES.
    """
    mode_tok = doc.header_first("MODE")
    mode = mode_tok.fields[0].upper() if mode_tok and mode_tok.fields else "SEQ"
    if mode == "NSC":
        raise UnsupportedZmx(RejectReason.MODE_NSC, REJECT_MESSAGES[RejectReason.MODE_NSC])
    if mode != "SEQ":
        raise _malformed(mode_tok.line_no)  # type: ignore[union-attr]

    unit_tok = doc.header_first("UNIT")
    unit = unit_tok.fields[0].upper() if unit_tok and unit_tok.fields else "MM"
    if unit != "MM":
        msg = REJECT_MESSAGES[RejectReason.UNSUPPORTED_UNIT].format(unit=unit)
        raise UnsupportedZmx(RejectReason.UNSUPPORTED_UNIT, msg)

    if not doc.surfaces:
        raise UnsupportedZmx(RejectReason.NO_SURFACES, REJECT_MESSAGES[RejectReason.NO_SURFACES])

    wavelengths = _wavelengths(doc)
    pwav = doc.header_first("PWAV")
    primary = 0
    if pwav is not None:
        pwav_value = _number(pwav, _field(pwav, 0))
        if not math.isfinite(pwav_value) or pwav_value != int(pwav_value):
            raise _malformed(pwav.line_no)
        primary = int(pwav_value) - 1
        if not 0 <= primary < len(wavelengths):
            raise _malformed(pwav.line_no)

    enpd_tok = doc.header_first("ENPD")
    enpd = _number(enpd_tok, _field(enpd_tok, 0)) if enpd_tok else None
    if enpd is not None and not (math.isfinite(enpd) and enpd >= 0.0):
        raise _malformed(enpd_tok.line_no)  # type: ignore[union-attr]
    if enpd == 0.0:
        enpd = None  # Zemax writes ENPD 0 when the entrance pupil is not set (28 archive files)

    gcat_tok = doc.header_first("GCAT")
    name_tok = doc.header_first("NAME")
    vers_tok = doc.header_first("VERS")

    warnings: list[str] = []
    mnum = next((t for t in doc.trailer if t.keyword == "MNUM"), None)
    if mnum is not None and mnum.fields:
        if _number(mnum, mnum.fields[0]) > 1:
            warnings.append(MULTI_CONFIG_WARNING)

    return ZmxHeader(
        name=name_tok.text if name_tok else "",
        note=_note(doc),
        mode="SEQ",
        unit="MM",
        wavelengths_um=wavelengths,
        primary_wl_index=primary,
        enpd_mm=enpd,
        gcat=gcat_tok.fields if gcat_tok else (),
        vers=vers_tok.text if vers_tok else None,
        object_thickness=_object_thickness(doc),
        warnings=tuple(warnings),
    )
