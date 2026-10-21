"""Byte-level ZMX decoding: container detection (EC03 -> ZIP -> BOM) to :class:`DecodedText`.

No lexing or parsing happens here. For a ZIP the inner ``.zmx`` is decoded only; the MODE NSC
verdict and the ZIP warnings belong to the loader (``DecodedText.container == "zip"``,
``inner_name``; :func:`zip_zmx_members` tells it whether several members matched).
"""

from __future__ import annotations

import io
import zipfile
import zlib
from pathlib import Path

from optray.contracts.zmx_types import (
    REJECT_MESSAGES,
    ZIP_MAGIC,
    ZOS_BINARY_MAGIC,
    DecodedText,
    RejectReason,
    UnsupportedZmx,
)

_UTF16_LE_BOM = b"\xff\xfe"
_UTF8_BOM = b"\xef\xbb\xbf"
_ZIP_READ_ERRORS = (zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error, OSError, EOFError)
_TEXT_CONTROLS = frozenset(b"\t\n\v\f\r")


def _reject(reason: RejectReason, **fmt: object) -> UnsupportedZmx:
    return UnsupportedZmx(reason, REJECT_MESSAGES[reason].format(**fmt))


def zip_zmx_members(data: bytes) -> list[str]:
    """Inner ``.zmx`` member names (case-insensitive), sorted case-insensitively; [] if not a ZIP."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = [i.filename for i in zf.infolist() if not i.is_dir() and i.filename.lower().endswith(".zmx")]
    except zipfile.BadZipFile:
        return []
    return sorted(names, key=lambda n: (n.lower(), n))


def _is_binary(data: bytes) -> bool:
    return any(b < 0x20 and b not in _TEXT_CONTROLS for b in data)


def _decode_zip(data: bytes, path: Path | str) -> DecodedText:
    members = zip_zmx_members(data)
    if not members:
        raise _reject(RejectReason.ZIP_NO_ZMX)
    inner_name = members[0]
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            inner = zf.read(inner_name)
    except _ZIP_READ_ERRORS:  # corrupt, encrypted or unsupported-compression member
        raise _reject(RejectReason.ZIP_NO_ZMX) from None
    if inner[:2] == ZIP_MAGIC:
        raise _reject(RejectReason.ZIP_NO_ZMX)  # no nested archives
    decoded = _decode(inner, f"{path}!{inner_name}", allow_zip=False)
    return DecodedText(decoded.text, decoded.encoding, container="zip", inner_name=inner_name)


def _decode(data: bytes, path: Path | str, allow_zip: bool) -> DecodedText:
    if not data:
        raise _reject(RejectReason.NO_SURFACES)
    if data[:4] == ZOS_BINARY_MAGIC:
        raise _reject(RejectReason.ZOS_BINARY)
    if allow_zip and data[:2] == ZIP_MAGIC:
        return _decode_zip(data, path)
    if data[:2] == _UTF16_LE_BOM:
        return DecodedText(data[2:].decode("utf-16-le", errors="replace"), "utf-16-le-bom")
    if data[:3] == _UTF8_BOM:
        body = data[3:]
        if _is_binary(body):
            raise _reject(RejectReason.UNKNOWN_BINARY, header_hex=data[:4].hex().upper())
        return DecodedText(body.decode("utf-8", errors="replace"), "utf-8-bom")
    if _is_binary(data):
        raise _reject(RejectReason.UNKNOWN_BINARY, header_hex=data[:4].hex().upper())
    if data.isascii():
        return DecodedText(data.decode("ascii"), "ascii")
    try:
        return DecodedText(data.decode("utf-8"), "utf-8")  # BOM-less UTF-8; strict, else legacy
    except UnicodeDecodeError:
        return DecodedText(data.decode("cp1252", errors="replace"), "cp1252")


def decode(data: bytes, path: Path | str) -> DecodedText:
    """Decode ZMX file bytes. Order: EC 03 00 00 reject, ZIP, BOM, other binary reject.

    ``path`` is used for diagnostics only. Raises :class:`UnsupportedZmx` with a message equal to
    ``REJECT_MESSAGES[reason]`` (formatted).
    """
    return _decode(data, path, allow_zip=True)
