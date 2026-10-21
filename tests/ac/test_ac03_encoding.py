"""AC-3: the same lens saved in different encodings loads to an equal LensSystem (plan l.779).

Equality ignores ``source_path`` and ``encoding`` (``field(compare=False)``) and ``hash()`` matches.
Tolerances/sources come from ``tests/data/ac_constants.toml`` ``[ac03]``.

NAME handling (architect risk 4, F-lexer-12): the AL100200G NAME holds U+03BB and U+03BC, so a plain
ASCII re-save cannot be lossless and NAME takes part in ``LensSystem`` equality. Neither the plan nor
ac_constants prescribes a rule for this, so the test follows F-lexer-12: UTF-16 -> UTF-8-BOM is
lossless and is compared against the untouched fixture; the ASCII variant has its NAME transliterated
to pure ASCII and is compared against the same transliterated text saved as UTF-16 LE BOM.
"""

from __future__ import annotations

import dataclasses
import importlib
import tomllib
from pathlib import Path

import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.zmx_types import LensSystem

pytestmark = [pytest.mark.ac("AC-3")]  # wip removed at I2

ZMX_DIR = Path(__file__).resolve().parents[1] / "data" / "zmx"
with (Path(__file__).resolve().parents[1] / "data" / "ac_constants.toml").open("rb") as _fh:
    AC03 = tomllib.load(_fh)["ac03"]  # [ac03]

EOLS = {"CRLF": "\r\n", "LF": "\n"}
EOL_NAMES = tuple(AC03["line_ending_variants"])  # [ac03].line_ending_variants
ENC_SET = ("enc_ascii_lf", "enc_utf8bom_crlf", "enc_utf16le_bom")  # compared with enc_ascii_crlf
# [ac06.AL100200G].surf1_curv_per_mm is quoted to 10 significant digits, so compare to 1e-9 relative
CURV_REL_TOL = 1e-9
TRANSLITERATE = {"λ": "lambda", "μ": "u", "µ": "u"}


def _stem(name: str) -> str:
    return name.removesuffix(".zmx")


UTF16_SRC = _stem(AC03["utf16_source_file"])  # AL100200G
ASCII_SRC = _stem(AC03["ascii_crlf_source_file"])  # LA1131
LEGACY_SRC = _stem(AC03["legacy_ascii_source_file"])  # 22-155


def _load(path: Path):
    mod, attr = ENTRYPOINTS["load_zmx"].split(":")
    result = getattr(importlib.import_module(mod), attr)(path)
    assert result.ok, result.message
    return result.system


def _decode(raw: bytes) -> str:
    if raw[:2] == b"\xff\xfe":
        return raw.decode("utf-16")
    if raw[:3] == b"\xef\xbb\xbf":
        return raw.decode("utf-8-sig")
    return raw.decode("latin-1")


def _fixture_text(stem: str) -> str:
    return _decode((ZMX_DIR / f"{stem}.zmx").read_bytes())


def _ascii_safe(text: str) -> str:
    for ch, repl in TRANSLITERATE.items():
        text = text.replace(ch, repl)
    assert text.isascii()
    return text


def _encode(text: str, encoding: str, eol: str) -> bytes:
    body = text.replace("\r\n", "\n").replace("\n", EOLS[eol])
    if encoding == "utf-16le-bom":
        return b"\xff\xfe" + body.encode("utf-16-le")
    if encoding == "utf-8-bom":
        return b"\xef\xbb\xbf" + body.encode("utf-8")
    if encoding == "ascii":
        return body.encode("ascii")
    raise AssertionError(encoding)


def _save(directory: Path, stem: str, text: str, encoding: str, eol: str) -> Path:
    path = directory / f"{stem}_{encoding}_{eol}.zmx"
    path.write_bytes(_encode(text, encoding, eol))
    return path


# (source stem, target encoding, eol, name transliterated to ASCII?)
CASES = [(UTF16_SRC, enc, eol, enc == "ascii") for enc in ("ascii", "utf-8-bom") for eol in EOL_NAMES]
CASES += [(ASCII_SRC, "utf-16le-bom", eol, False) for eol in EOL_NAMES]
CASES += [(LEGACY_SRC, "utf-16le-bom", eol, False) for eol in EOL_NAMES]
CASE_IDS = [f"{s}-{e}-{o}" for s, e, o, _ in CASES]


def _resaved_and_reference(kor_tmp_path: Path, stem: str, encoding: str, eol: str, ascii_name: bool):
    text = _fixture_text(stem)
    if ascii_name:
        text = _ascii_safe(text)
        reference = _load(_save(kor_tmp_path, stem + "_ref", text, "utf-16le-bom", "CRLF"))
    else:
        reference = _load(ZMX_DIR / f"{stem}.zmx")
    return _load(_save(kor_tmp_path, stem, text, encoding, eol)), reference


@pytest.mark.parametrize("stem,encoding,eol,ascii_name", CASES, ids=CASE_IDS)
def test_resaved_variant_equals_reference_lens(kor_tmp_path, stem, encoding, eol, ascii_name):
    variant, reference = _resaved_and_reference(kor_tmp_path, stem, encoding, eol, ascii_name)
    assert variant == reference


@pytest.mark.parametrize("stem,encoding,eol,ascii_name", CASES, ids=CASE_IDS)
def test_resaved_variant_hash_equals_reference_hash(kor_tmp_path, stem, encoding, eol, ascii_name):
    variant, reference = _resaved_and_reference(kor_tmp_path, stem, encoding, eol, ascii_name)
    assert hash(variant) == hash(reference)


@pytest.mark.parametrize("name", ENC_SET)
def test_enc_set_variant_equals_ascii_crlf_lens(name):
    assert _load(ZMX_DIR / f"{name}.zmx") == _load(ZMX_DIR / "enc_ascii_crlf.zmx")


@pytest.mark.parametrize("name", ENC_SET)
def test_enc_set_variant_hash_equals_ascii_crlf_hash(name):
    assert hash(_load(ZMX_DIR / f"{name}.zmx")) == hash(_load(ZMX_DIR / "enc_ascii_crlf.zmx"))


def test_enc_set_files_carry_four_distinct_byte_encodings_or_line_endings():
    names = ("enc_ascii_crlf", *ENC_SET)
    raws = [(ZMX_DIR / f"{n}.zmx").read_bytes() for n in names]
    assert len(set(raws)) == 4
    assert raws[2][:3] == b"\xef\xbb\xbf" and raws[3][:2] == b"\xff\xfe"
    assert b"\r\n" in raws[0] and b"\r\n" not in raws[1]


def test_enc_set_sources_differ_but_systems_compare_equal():
    a = _load(ZMX_DIR / "enc_ascii_crlf.zmx")
    b = _load(ZMX_DIR / "enc_utf16le_bom.zmx")
    assert a.source_path != b.source_path and a.encoding != b.encoding and a == b


def test_equality_excludes_source_path_and_encoding_only_via_compare_false():
    compare_off = {f.name for f in dataclasses.fields(LensSystem) if not f.compare}
    assert compare_off == set(AC03["equality_excludes"])  # [ac03].equality_excludes


def test_al100200g_name_is_non_ascii_so_ascii_resave_needs_transliteration():
    # Premise of the architect-risk-4 handling above; fails loudly if the fixture ever changes.
    name_line = next(ln for ln in _fixture_text(UTF16_SRC).splitlines() if ln.startswith("NAME"))
    assert not name_line.isascii()
    assert _ascii_safe(name_line).isascii()


def test_utf8_bom_resave_of_al100200g_keeps_non_ascii_name_unchanged(kor_tmp_path):
    variant = _load(_save(kor_tmp_path, UTF16_SRC, _fixture_text(UTF16_SRC), "utf-8-bom", "CRLF"))
    assert variant.name == _load(ZMX_DIR / f"{UTF16_SRC}.zmx").name


def test_ascii_resave_of_al100200g_differs_from_original_only_in_name(kor_tmp_path):
    original = _load(ZMX_DIR / f"{UTF16_SRC}.zmx")
    ascii_variant = _load(_save(kor_tmp_path, UTF16_SRC, _ascii_safe(_fixture_text(UTF16_SRC)), "ascii", "CRLF"))
    same_name = dataclasses.replace(ascii_variant, name=original.name)
    assert same_name == original


def test_resaved_variants_keep_surface_count_and_wavelengths(kor_tmp_path):
    variant, reference = _resaved_and_reference(kor_tmp_path, LEGACY_SRC, "utf-16le-bom", "CRLF", False)
    assert (len(variant.surfaces), variant.wavelengths_um) == (len(reference.surfaces), reference.wavelengths_um)


def test_al100200g_decoded_literals_anchor_the_loader():
    # Equality between encodings alone could hold for two equally wrong decodes: pin the decoded content
    # to the fixture text itself (surface count, active wavelength) and to [ac06.AL100200G].surf1_curv_per_mm.
    text = _fixture_text(UTF16_SRC)
    n_surf_blocks = sum(1 for ln in text.splitlines() if ln.startswith("SURF "))
    first_wavm = next(ln.split() for ln in text.splitlines() if ln.startswith("WAVM 1 "))
    system = _load(ZMX_DIR / f"{UTF16_SRC}.zmx")
    assert len(system.surfaces) == n_surf_blocks
    assert system.wavelengths_um == pytest.approx((float(first_wavm[2]),))
    surf1 = next(sf for sf in system.surfaces if sf.index == 1)
    expected_curv = tomllib.loads((ZMX_DIR.parent / "ac_constants.toml").read_text("utf-8"))["ac06"]["AL100200G"]
    assert surf1.curv == pytest.approx(expected_curv["surf1_curv_per_mm"], rel=CURV_REL_TOL)
