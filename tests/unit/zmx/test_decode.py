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
