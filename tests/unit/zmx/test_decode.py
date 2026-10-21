"""Decode tests on the fixtures in tests/data/zmx (AC-2 3-5,8; AC-3)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from optray.contracts.zmx_types import REJECT_MESSAGES, RejectReason, UnsupportedZmx
from optray.zmx.decode import decode, zip_zmx_members

DATA = Path(__file__).resolve().parents[2] / "data" / "zmx"
ENC = ("enc_ascii_crlf", "enc_ascii_lf", "enc_utf8bom_crlf", "enc_utf16le_bom")


def _run(name: str):
    path = DATA / f"{name}.zmx"
    return decode(path.read_bytes(), path)


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for n, b in members.items():
            zf.writestr(n, b)
    return buf.getvalue()


def test_zos_binary_rejected_before_bom() -> None:
    with pytest.raises(UnsupportedZmx) as ei:
        _run("RC04SMA-P01")
    assert ei.value.reason is RejectReason.ZOS_BINARY
    assert ei.value.message == REJECT_MESSAGES[RejectReason.ZOS_BINARY]


def test_zos_magic_wins_over_utf16_bom_and_zip() -> None:
    for tail in (b"\xff\xfe", b"PK"):
        with pytest.raises(UnsupportedZmx) as ei:
            decode(b"\xec\x03\x00\x00" + tail, "x.zmx")
        assert ei.value.reason is RejectReason.ZOS_BINARY


def test_unknown_binary() -> None:
    with pytest.raises(UnsupportedZmx) as ei:
        _run("reject_unknown_binary")
    assert ei.value.reason is RejectReason.UNKNOWN_BINARY
    assert ei.value.message == "미지원: 이진/알 수 없는 ZMX 형식 (헤더 DEADBEEF)"


def test_empty() -> None:
    with pytest.raises(UnsupportedZmx) as ei:
        _run("reject_empty")
    assert ei.value.reason is RejectReason.NO_SURFACES
    assert ei.value.message == "미지원: SURF 없음"


def test_zip_without_zmx() -> None:
    with pytest.raises(UnsupportedZmx) as ei:
        _run("zip_no_zmx")
    assert ei.value.reason is RejectReason.ZIP_NO_ZMX
    assert ei.value.message == "미지원: ZIP 컨테이너 (렌즈 ZMX 없음)"


def test_zip_uppercase_inner_zmx_is_decoded() -> None:
    d = _run("zip_nsc_zmx")
    assert d.container == "zip"
    assert d.inner_name == "example.ZMX"
    assert "MODE NSC" in d.text


def test_zip_multiple_inner_first_by_name() -> None:
    data = _zip({"b.zmx": b"VERS 1\nNAME b\n", "A.ZMX": b"VERS 1\nNAME a\n", "c.txt": b"x"})
    assert zip_zmx_members(data) == ["A.ZMX", "b.zmx"]
    d = decode(data, "m.zmx")
    assert d.inner_name == "A.ZMX"
    assert "NAME a" in d.text


def test_zip_inner_binary_rejected() -> None:
    data = _zip({"x.zmx": b"\xec\x03\x00\x00abc"})
    with pytest.raises(UnsupportedZmx) as ei:
        decode(data, "m.zmx")
    assert ei.value.reason is RejectReason.ZOS_BINARY


def test_corrupt_zip_has_no_members() -> None:
    assert zip_zmx_members(b"PKnot a zip") == []
    with pytest.raises(UnsupportedZmx) as ei:
        decode(b"PKnot a zip", "m.zmx")
    assert ei.value.reason is RejectReason.ZIP_NO_ZMX


@pytest.mark.parametrize(
    ("name", "encoding"),
    [
        ("enc_ascii_crlf", "ascii"),
        ("enc_ascii_lf", "ascii"),
        ("enc_utf8bom_crlf", "utf-8-bom"),
        ("enc_utf16le_bom", "utf-16-le-bom"),
    ],
)
def test_encoding_labels(name: str, encoding: str) -> None:
    d = _run(name)
    assert d.encoding == encoding
    assert d.container == "plain"
    assert not d.text.startswith("﻿")
    assert "�" not in d.text


def test_enc_set_decodes_to_identical_text() -> None:
    texts = {n: _run(n).text.replace("\r\n", "\n") for n in ENC}
    assert len(set(texts.values())) == 1
    assert texts["enc_ascii_crlf"].startswith("VERS")
    # CRLF vs LF variants differ only by line endings
    assert _run("enc_ascii_crlf").text != _run("enc_ascii_lf").text


def test_real_lenses_decode() -> None:
    assert _run("AL100200G").encoding == "utf-16-le-bom"
    assert _run("LA1131").encoding == "ascii"
    assert "SURF" in _run("22-155").text


def test_cp1252_fallback_and_replace() -> None:
    d = decode(b"NAME caf\xe9\n", "x.zmx")
    assert d.encoding == "cp1252"
    assert d.text == "NAME café\n"
    d = decode(b"NAME \x81\n", "x.zmx")  # undefined in cp1252 -> U+FFFD, no exception
    assert "�" in d.text


# --- R1 MED-3 / L3 / L7 ------------------------------------------------------------


def _zip_deflated(name: str, payload: bytes) -> bytearray:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, payload)
    return bytearray(buf.getvalue())


def test_corrupt_zip_member_rejected() -> None:
    raw = _zip_deflated("x.zmx", b"VERS 1\nNAME x\n" * 200)
    start = raw.index(b"x.zmx") + len("x.zmx")
    raw[start + 4 : start + 12] = b"\xff" * 8  # corrupt the deflate stream
    with pytest.raises(UnsupportedZmx) as ei:
        decode(bytes(raw), "m.zmx")
    assert ei.value.reason is RejectReason.ZIP_NO_ZMX


def test_encrypted_zip_member_rejected() -> None:
    raw = _zip_deflated("x.zmx", b"VERS 1\n")
    for sig, off in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        raw[raw.index(sig) + off] |= 0x01  # general-purpose bit 0: encrypted
    with pytest.raises(UnsupportedZmx) as ei:
        decode(bytes(raw), "m.zmx")
    assert ei.value.reason is RejectReason.ZIP_NO_ZMX


def test_unsupported_compression_member_rejected() -> None:
    raw = _zip_deflated("x.zmx", b"VERS 1\n")
    for sig, off in ((b"PK\x03\x04", 8), (b"PK\x01\x02", 10)):
        i = raw.index(sig) + off
        raw[i : i + 2] = (99).to_bytes(2, "little")  # compression method 99, unsupported
    with pytest.raises(UnsupportedZmx) as ei:
        decode(bytes(raw), "m.zmx")
    assert ei.value.reason is RejectReason.ZIP_NO_ZMX


def test_utf8_without_bom_is_utf8_not_cp1252() -> None:
    d = decode("NAME caf\u00e9 \u03bb\n".encode(), "x.zmx")
    assert d.encoding == "utf-8"
    assert d.text == "NAME caf\u00e9 \u03bb\n"


def test_invalid_utf8_still_falls_back_to_cp1252() -> None:
    assert decode(b"NAME caf\xe9 \xe8\n", "x.zmx").encoding == "cp1252"


def test_bom_detection_precedes_utf8_attempt() -> None:
    assert decode(b"\xef\xbb\xbfNAME x\n", "x.zmx").encoding == "utf-8-bom"
    assert decode(b"\xff\xfe" + "NAME x\n".encode("utf-16-le"), "x.zmx").encoding == "utf-16-le-bom"


def test_zip_inner_utf16_decodes() -> None:
    inner = b"\xff\xfe" + "VERS 1\nNAME z\n".encode("utf-16-le")
    d = decode(_zip({"z.zmx": inner}), "m.zmx")
    assert d.container == "zip" and d.encoding == "utf-16-le-bom" and "NAME z" in d.text


def test_nested_zip_rejected() -> None:
    inner = _zip({"a.zmx": b"VERS 1\n"})
    with pytest.raises(UnsupportedZmx) as ei:
        decode(_zip({"b.zmx": inner}), "m.zmx")
    assert ei.value.reason is RejectReason.ZIP_NO_ZMX
