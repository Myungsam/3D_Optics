"""AC-2: every reject path returns the exact REJECT_MESSAGES text and never raises (plan l.778)."""

from __future__ import annotations

import csv
import importlib
import re
import tomllib
from pathlib import Path

import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.zmx_types import REJECT_MESSAGES, RejectReason

_TESTS = Path(__file__).resolve().parents[1]
_FIXTURES = _TESTS / "data" / "zmx"

with open(_TESTS / "data" / "ac_constants.toml", "rb") as _f:
    _AC = tomllib.load(_f)["ac02"]
_CASES = _AC["cases"]  # [ac02.cases]

pytestmark = [pytest.mark.ac("AC-2")]  # wip removed at I2


def _resolve(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _load(path: Path):
    return _resolve("load_zmx")(path)


def _fixture(name: str) -> Path:
    path = _FIXTURES / name
    assert path.is_file(), f"missing fixture {path}"
    return path


def _vendor_zmx(data_root: Path, part: str) -> Path:
    """Resolve a Thorlabs part through download_manifest.csv (never scan the vendor tree)."""
    manifest = data_root / "thorlabs" / "download_manifest.csv"
    with open(manifest, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["PartNumber"] == part and row["ZmxPath"]:
                rel = row["ZmxPath"].replace("\\", "/")
                path = data_root / "thorlabs" / rel
                assert path.is_file(), f"manifest path missing on disk: {path}"
                return path
    pytest.fail(f"{part} not found in thorlabs manifest with a ZmxPath")


def _assert_rejected(result, reason: RejectReason, message: str) -> None:
    assert result.ok is False
    assert result.system is None
    assert result.reason == reason
    assert result.message == message


# --- (1) GRINSUR9 -----------------------------------------------------------------


def test_grinsur9_rejected_with_actual_surf_number():
    result = _load(_fixture(_CASES["grinsur9_file"]))  # ac02.cases.grinsur9_file
    assert result.ok is False
    assert result.reason == RejectReason.UNSUPPORTED_TYPE
    assert re.fullmatch(_CASES["grinsur9_regex"], result.message)  # ac02.cases.grinsur9_regex


def test_grinsur9_surf_number_is_a_surf_that_has_type_grinsur9_in_the_file():
    path = _fixture(_CASES["grinsur9_file"])
    result = _load(path)
    number = int(re.search(r"SURF (\d+)\)$", result.message).group(1))
    raw = path.read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", "replace")
    blocks = re.split(r"^\s*SURF\s+", text, flags=re.MULTILINE)[1:]
    block = next(b for b in blocks if b.split(None, 1)[0] == str(number))
    assert re.search(r"^\s*TYPE\s+GRINSUR9\b", block, flags=re.MULTILINE)


# --- (2) NSC ----------------------------------------------------------------------


def test_nsc_file_rejected_with_mode_nsc_message():
    result = _load(_fixture(_CASES["nsc_file"]))  # ac02.cases.nsc_file
    _assert_rejected(result, RejectReason.MODE_NSC, _CASES["nsc_message"])


# --- (3) ZIP without ZMX ----------------------------------------------------------


def test_zip_without_zmx_fixture_rejected():
    result = _load(_fixture("zip_no_zmx.zmx"))
    _assert_rejected(result, RejectReason.ZIP_NO_ZMX, _CASES["zip_no_zmx_message"])


def test_zip_without_zmx_message_matches_reject_messages_table():
    assert _CASES["zip_no_zmx_message"] == REJECT_MESSAGES[RejectReason.ZIP_NO_ZMX]


def test_all_six_zip_no_zmx_archive_parts_rejected_identically(data_root):
    parts = _AC["zip_no_zmx_parts"]  # ac02.zip_no_zmx_parts
    assert len(parts) == _AC["n_zip_no_zmx"]
    for part in parts:
        result = _load(_vendor_zmx(data_root, part))
        _assert_rejected(result, RejectReason.ZIP_NO_ZMX, _CASES["zip_no_zmx_message"])


# --- (4) ZIP with inner NSC (upper-case .ZMX) -------------------------------------


def test_zip_with_inner_nsc_zmx_fixture_rejected():
    result = _load(_fixture("zip_nsc_zmx.zmx"))
    _assert_rejected(result, RejectReason.ZIP_INNER, _CASES["zip_inner_nsc_message"])


def test_zip_inner_message_is_zip_inner_template_with_mode_nsc_detail():
    expected = REJECT_MESSAGES[RejectReason.ZIP_INNER].format(detail="MODE NSC")
    assert expected == _CASES["zip_inner_nsc_message"]


def test_all_six_zip_inner_nsc_archive_parts_rejected_identically(data_root):
    parts = _AC["zip_inner_nsc_parts"]  # ac02.zip_inner_nsc_parts
    assert len(parts) == _AC["n_zip_inner_nsc"]
    for part in parts:
        result = _load(_vendor_zmx(data_root, part))
        _assert_rejected(result, RejectReason.ZIP_INNER, _CASES["zip_inner_nsc_message"])


# --- (5) Binary -------------------------------------------------------------------


def test_ec03_binary_rejected_as_zos_container():
    result = _load(_fixture(_CASES["binary_ec03_file"]))  # ac02.cases.binary_ec03_file
    _assert_rejected(result, RejectReason.ZOS_BINARY, _CASES["binary_ec03_message"])


def test_ec03_fixture_header_is_the_ec03_magic():
    head = _fixture(_CASES["binary_ec03_file"]).read_bytes()[:4]
    assert head.hex().upper() == _AC["ec03_header_hex"]


def test_all_thirteen_ec03_archive_parts_rejected_with_same_message(data_root):
    parts = _AC["binary_ec03_parts"]  # ac02.binary_ec03_parts
    assert len(parts) == _AC["n_binary_ec03"]
    for part in parts:
        path = _vendor_zmx(data_root, part)
        assert path.read_bytes()[:4].hex().upper() == _AC["ec03_header_hex"]
        _assert_rejected(_load(path), RejectReason.ZOS_BINARY, _CASES["binary_ec03_message"])


def test_ec03_detected_before_bom_sniffing(kor_tmp_path):
    # A file that starts with the EC03 magic but is followed by a UTF-16 BOM-like tail must still be
    # classified as the ZOS container, not decoded as text.
    path = kor_tmp_path / "ec03_then_bom.zmx"
    path.write_bytes(bytes.fromhex(_AC["ec03_header_hex"]) + b"\xff\xfeS\x00U\x00R\x00F\x00 \x001\x00\r\x00\n\x00")
    _assert_rejected(_load(path), RejectReason.ZOS_BINARY, _CASES["binary_ec03_message"])


def test_unknown_binary_header_rejected_with_header_hex_in_message():
    path = _fixture("reject_unknown_binary.zmx")
    header_hex = path.read_bytes()[:4].hex().upper()
    expected = _CASES["binary_unknown_message_template"].replace("xxxxxxxx", header_hex)  # ac02.cases
    assert len(header_hex) == 8
    _assert_rejected(_load(path), RejectReason.UNKNOWN_BINARY, expected)


def test_unknown_binary_template_matches_reject_messages_table():
    expected = REJECT_MESSAGES[RejectReason.UNKNOWN_BINARY].format(header_hex="xxxxxxxx")
    assert expected == _CASES["binary_unknown_message_template"]


# --- (6) Unknown keyword ----------------------------------------------------------


def test_unknown_keyword_with_nonzero_value_rejected():
    result = _load(_fixture("reject_unknown_keyword.zmx"))
    _assert_rejected(result, RejectReason.UNSUPPORTED_KEYWORD, _CASES["unknown_keyword_message"])


def test_unknown_keyword_with_all_zero_values_loads_ok():
    # Zemax writes default-valued keywords; only a non-zero unknown keyword is a reject (plan l.778 case 6)
    result = _load(_fixture("unknown_kw_zero.zmx"))
    assert result.ok is True, result.message
    assert result.system is not None
    assert result.reason is None


# --- (7) SCBD flags ---------------------------------------------------------------


def test_scbd_f2_set_rejected_with_surf_number():
    result = _load(_fixture("reject_scbd_f2.zmx"))
    expected = REJECT_MESSAGES[RejectReason.SCBD_FLAGS].format(surf=2)
    assert _CASES["scbd_flag_message_template"] == "미지원: SCBD 플래그 (SURF n)"  # ac02.cases template
    assert expected == _CASES["scbd_flag_message_template"].replace("n", "2")
    _assert_rejected(result, RejectReason.SCBD_FLAGS, expected)


def test_scbd_f0_not_one_rejected_with_surf_number():
    result = _load(_fixture("reject_scbd_f0.zmx"))
    _assert_rejected(result, RejectReason.SCBD_FLAGS, REJECT_MESSAGES[RejectReason.SCBD_FLAGS].format(surf=2))


# --- (8) Empty file ---------------------------------------------------------------


def test_zero_byte_file_rejected_with_no_surf_message():
    path = _fixture("reject_empty.zmx")
    assert path.stat().st_size == 0
    _assert_rejected(_load(path), RejectReason.NO_SURFACES, _CASES["empty_file_message"])


# --- Named gate test + never-raises ------------------------------------------------

_REJECT_FIXTURES = (
    "GRIN2306A.zmx",
    "BSF2550.zmx",
    "zip_no_zmx.zmx",
    "zip_nsc_zmx.zmx",
    "RC04SMA-P01.zmx",
    "reject_unknown_binary.zmx",
    "reject_unknown_keyword.zmx",
    "reject_scbd_f0.zmx",
    "reject_scbd_f2.zmx",
    "reject_empty.zmx",
)


def test_reject():
    """All reject paths: exact REJECT_MESSAGES text, ok=False, reason set, system None."""
    expected = {
        "BSF2550.zmx": (RejectReason.MODE_NSC, _CASES["nsc_message"]),
        "zip_no_zmx.zmx": (RejectReason.ZIP_NO_ZMX, _CASES["zip_no_zmx_message"]),
        "zip_nsc_zmx.zmx": (RejectReason.ZIP_INNER, _CASES["zip_inner_nsc_message"]),
        "RC04SMA-P01.zmx": (RejectReason.ZOS_BINARY, _CASES["binary_ec03_message"]),
        "reject_unknown_keyword.zmx": (RejectReason.UNSUPPORTED_KEYWORD, _CASES["unknown_keyword_message"]),
        "reject_scbd_f0.zmx": (RejectReason.SCBD_FLAGS, REJECT_MESSAGES[RejectReason.SCBD_FLAGS].format(surf=2)),
        "reject_scbd_f2.zmx": (RejectReason.SCBD_FLAGS, REJECT_MESSAGES[RejectReason.SCBD_FLAGS].format(surf=2)),
        "reject_empty.zmx": (RejectReason.NO_SURFACES, _CASES["empty_file_message"]),
    }
    for name, (reason, message) in expected.items():
        _assert_rejected(_load(_fixture(name)), reason, message)
    grin = _load(_fixture("GRIN2306A.zmx"))
    assert grin.reason == RejectReason.UNSUPPORTED_TYPE
    assert re.fullmatch(_CASES["grinsur9_regex"], grin.message)
    unknown = _fixture("reject_unknown_binary.zmx")
    header_hex = unknown.read_bytes()[:4].hex().upper()
    _assert_rejected(
        _load(unknown),
        RejectReason.UNKNOWN_BINARY,
        REJECT_MESSAGES[RejectReason.UNKNOWN_BINARY].format(header_hex=header_hex),
    )


@pytest.mark.parametrize("name", _REJECT_FIXTURES)
def test_reject_fixture_returns_failed_result_without_raising(name):
    result = _load(_fixture(name))  # an uncaught exception fails the test
    assert result.ok is False
    assert isinstance(result.reason, RejectReason)
    assert result.message.startswith("미지원: ")


def test_reject_works_for_korean_directory_path(kor_tmp_path):
    src = _fixture("BSF2550.zmx")
    dst = kor_tmp_path / "BSF2550.zmx"
    dst.write_bytes(src.read_bytes())
    _assert_rejected(_load(dst), RejectReason.MODE_NSC, _CASES["nsc_message"])
