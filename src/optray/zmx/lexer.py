"""ZMX lexer: decoded text -> :class:`ZmxDocument` (plan §3.2, M1; pure, no file I/O).

Splits lines into upper-cased keyword + raw fields, groups ``SURF n`` blocks and the
merit/tolerance trailer. Keywords are not validated here: unknown ones are kept so the
parser can apply the whitelist/reject rule.
"""

from __future__ import annotations

import math
import re

from optray.contracts.zmx_types import (
    LEGACY_BLOCK_TERMINATORS,
    DecodedText,
    SurfaceBlock,
    Token,
    ZmxDocument,
)

_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_FIELD = re.compile(r'"[^"]*"|\S+')


def lex_line(line: str, line_no: int) -> Token | None:
    """Tokenize one line; blank lines give ``None``. Quoted fields keep their quotes."""
    parts = _FIELD.findall(line)
    if not parts:
        return None
    return Token(
        keyword=parts[0].upper(),
        fields=tuple(parts[1:]),
        line_no=line_no,
        indented=line[0] in " \t",
    )


def to_float(field: str) -> float:
    """Parse a numeric field: ``INFINITY`` (any case, optional sign) -> ``±inf``; Fortran ``D`` exponents allowed."""
    text = field.strip()
    if text.upper() in ("INFINITY", "+INFINITY"):
        return math.inf
    if text.upper() == "-INFINITY":
        return -math.inf
    return float(text.replace("D", "E").replace("d", "e"))


def unquote(field: str) -> str:
    """Strip one pair of surrounding double quotes."""
    if len(field) >= 2 and field[0] == '"' and field[-1] == '"':
        return field[1:-1]
    return field


def lex(decoded: DecodedText) -> ZmxDocument:
    """Lex decoded ZMX text. Raises ``ValueError`` on a ``SURF`` line without an integer index."""
    tokens: list[Token] = []
    for line_no, line in enumerate(_LINE_BREAK.split(decoded.text), start=1):
        tok = lex_line(line, line_no)
        if tok is not None:
            tokens.append(tok)

    first_surf = next((i for i, t in enumerate(tokens) if t.keyword == "SURF"), len(tokens))
    has_vers = any(t.keyword == "VERS" for t in tokens[:first_surf])
    has_indent = any(t.indented for t in tokens[first_surf:])
    legacy = not has_vers and not has_indent

    header = tuple(tokens[:first_surf])
    surfaces: list[SurfaceBlock] = []
    trailer_start = len(tokens)
    cur_index: int | None = None
    cur_start = 0
    cur_tokens: list[Token] = []

    def close() -> None:
        if cur_index is not None:
            surfaces.append(SurfaceBlock(cur_index, tuple(cur_tokens), cur_start))

    for i in range(first_surf, len(tokens)):
        t = tokens[i]
        if t.keyword == "SURF" and not t.indented:
            close()
            try:
                cur_index = int(t.fields[0])
            except (IndexError, ValueError):
                raise ValueError(f"line {t.line_no}: malformed SURF line") from None
            cur_start = t.line_no
            cur_tokens = []
            continue
        ends_block = (t.keyword in LEGACY_BLOCK_TERMINATORS) if legacy else not t.indented
        if ends_block:
            trailer_start = i
            break
        cur_tokens.append(t)
    close()

    return ZmxDocument(
        header=header,
        surfaces=tuple(surfaces),
        trailer=tuple(tokens[trailer_start:]),
        legacy_format=legacy,
    )
