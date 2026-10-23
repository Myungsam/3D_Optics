"""tests/data/zmx 고정 데이터 무결성: MANIFEST.csv 행마다 파일, sha256, 인코딩/매직을 확인한다."""

import csv
import hashlib
import os
import zipfile
from pathlib import Path

import pytest

ZMX_DIR = Path(__file__).resolve().parents[2] / "data" / "zmx"
MANIFEST = ZMX_DIR / "MANIFEST.csv"
COLUMNS = ["file", "source_path", "vendor", "part", "encoding", "purpose", "sha256", "size"]
ENCODINGS = {
    "ascii-crlf",
    "ascii-lf",
    "ansi-crlf",
    "utf-8-bom",
    "utf-16le-bom",
    "zip",
    "ec03-binary",
    "binary-unknown",
    "empty",
}


def _rows():
    with open(MANIFEST, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _classify(b: bytes) -> str:
    if b == b"":
        return "empty"
    if b[:4] == b"\xec\x03\x00\x00":
        return "ec03-binary"
    if b[:2] == b"PK":
        return "zip"
    if b[:2] == b"\xff\xfe":
        return "utf-16le-bom"
    if b[:3] == b"\xef\xbb\xbf":
        return "utf-8-bom"
    if b"\x00" in b:
        return "binary-unknown"
    t = b.decode("latin-1")
    kind = "ascii" if all(c < 128 for c in b) else "ansi"
    if "\r\n" in t and "\n" not in t.replace("\r\n", ""):
        return kind + "-crlf"
    if "\r" not in t:
        return kind + "-lf"
    return kind + "-mixed"


def _text(row) -> str:
    b = (ZMX_DIR / row["file"]).read_bytes()
    enc = row["encoding"]
    if enc == "utf-16le-bom":
        return b[2:].decode("utf-16-le")
    if enc == "utf-8-bom":
        return b[3:].decode("utf-8")
    return b.decode("latin-1")


ROWS = _rows()
BY_FILE = {r["file"]: r for r in ROWS}


def test_manifest_header():
    with open(MANIFEST, encoding="utf-8", newline="") as f:
        assert next(csv.reader(f)) == COLUMNS


def test_manifest_covers_directory_exactly():
    on_disk = {p.name for p in ZMX_DIR.iterdir() if p.name not in {"MANIFEST.csv", ".gitattributes"}}
    assert on_disk == set(BY_FILE)
    assert len(BY_FILE) == len(ROWS)


@pytest.mark.parametrize("row", ROWS, ids=[r["file"] for r in ROWS])
def test_row_file_sha_size_encoding(row):
    path = ZMX_DIR / row["file"]
    assert path.is_file()
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == row["sha256"]
    assert len(data) == int(row["size"])
    assert row["encoding"] in ENCODINGS
    assert _classify(data) == row["encoding"]
    assert row["purpose"]
    assert row["vendor"] in {"thorlabs", "edmundoptics", "synthetic"}
    assert (row["vendor"] == "synthetic") == (row["source_path"] == "synthetic")


def test_vendor_rows_match_data_root():
    from optray import config

    root = config.data_root()
    assert (root / "thorlabs").is_dir(), f"vendor data root missing: {root}"
    for row in ROWS:
        if row["source_path"] == "synthetic":
            continue
        src = Path(os.path.abspath(Path(root) / row["source_path"]))
        # 일부 경로는 260자를 넘으므로 확장 경로 접두사를 쓴다
        src = Path("\\\\?\\" + str(src)) if os.name == "nt" else src
        assert hashlib.sha256(src.read_bytes()).hexdigest() == row["sha256"], row["file"]


@pytest.mark.parametrize(
    "name, magic",
    [
        ("RC04SMA-P01.zmx", b"\xec\x03\x00\x00"),
        ("reject_unknown_binary.zmx", b"\xde\xad\xbe\xef"),
        ("zip_no_zmx.zmx", b"PK"),
        ("zip_nsc_zmx.zmx", b"PK"),
        ("AL100200G.zmx", b"\xff\xfe"),
        ("BSF2550.zmx", b"\xff\xfe"),
        ("enc_utf16le_bom.zmx", b"\xff\xfe"),
        ("enc_utf8bom_crlf.zmx", b"\xef\xbb\xbf"),
    ],
)
def test_magic(name, magic):
    assert (ZMX_DIR / name).read_bytes().startswith(magic)


def test_expected_encodings():
    exp = {
        "LA1131.zmx": "ascii-crlf",  # F17: UTF-16이 아니다
        "AL100200G.zmx": "utf-16le-bom",
        "45-089.zmx": "utf-16le-bom",
        "22-155.zmx": "ascii-crlf",
        "GRIN2306A.zmx": "ansi-crlf",
        "reject_empty.zmx": "empty",
    }
    for name, enc in exp.items():
        assert BY_FILE[name]["encoding"] == enc, name


def test_zip_members():
    with zipfile.ZipFile(ZMX_DIR / "zip_no_zmx.zmx") as z:
        assert not [n for n in z.namelist() if n.lower().endswith(".zmx")]
    with zipfile.ZipFile(ZMX_DIR / "zip_nsc_zmx.zmx") as z:
        inner = [n for n in z.namelist() if n.lower().endswith(".zmx")]
        assert inner and all(n.endswith(".ZMX") for n in inner)
        assert b"MODE NSC" in z.read(inner[0])


@pytest.mark.parametrize(
    "name, needles",
    [
        ("LA1131.zmx", ["MODE SEQ", "FTYP 0 0 1 3", "PWAV 2"]),
        ("AL100200G.zmx", ["EVENASPH", "FTYP 0 0 1 1"]),
        ("45-089.zmx", ["LENS ACH 3 X 6"]),
        ("MPD124-M01.zmx", ["COORDBRK", "SCBD 1 0 0", "GLAS MIRROR"]),
        ("PS810-A.zmx", ["SCBD 1 0 0"]),
        ("45-940.zmx", ["TOROIDAL"]),
        ("AX2510-A.zmx", ["ODDASPHE"]),
        ("GRIN2306A.zmx", ["GRINSUR9"]),
        ("BSF2550.zmx", ["MODE NSC"]),
        ("mirror_fold.zmx", ["COORDBRK", "GLAS MIRROR"]),
        ("plate.zmx", ["GLAS N-BK7", "DISZ 10"]),
        ("plate_coordbrk20.zmx", ["COORDBRK", "PARM 3 20"]),
        ("plate_scbd20.zmx", ["SCBD 1 0 0 0 0 20 0 0"]),
        ("cyl45.zmx", ["TOROIDAL", "COORDBRK", "PARM 5 45"]),
        ("landscape.zmx", ["STOP", "DISZ 80", "DISZ 20"]),
        ("reject_unknown_keyword.zmx", ["FOOO 1 0 0"]),
        ("reject_scbd_f0.zmx", ["SCBD 2 0 0"]),
        ("reject_scbd_f2.zmx", ["SCBD 1 0 1"]),
    ],
)
def test_content_markers(name, needles):
    text = _text(BY_FILE[name])
    for n in needles:
        assert n in text, (name, n)


def test_legacy_files_have_no_mode_line():
    for name in ("22-155.zmx", "LA1116-AB.zmx"):
        assert "MODE " not in _text(BY_FILE[name]), name
    assert "stop" in _text(BY_FILE["22-155.zmx"])  # 구형: 소문자 키워드


def test_encoding_set_is_same_lens():
    """AC-3: 네 인코딩이 같은 텍스트(줄바꿈 정규화 후)를 담는다."""
    texts = {
        n: _text(BY_FILE[n]).replace("\r\n", "\n")
        for n in ("enc_ascii_crlf.zmx", "enc_ascii_lf.zmx", "enc_utf8bom_crlf.zmx", "enc_utf16le_bom.zmx")
    }
    assert len(set(texts.values())) == 1
    assert "\r\n" in _text(BY_FILE["enc_utf16le_bom.zmx"])
    assert "\r" not in _text(BY_FILE["enc_ascii_lf.zmx"])


def test_total_size_small():
    assert sum(int(r["size"]) for r in ROWS) < 400_000
