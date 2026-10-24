"""load_zmx tests on tests/data/zmx fixtures, synthetic ZMX text and glass_fixture.json (never raises)."""

from __future__ import annotations

import dataclasses
import io
import json
import re
import warnings
import zipfile
from pathlib import Path

import pytest

from optray.contracts.glass_types import GlassRangeError, GlassRecord
from optray.contracts.zmx_types import (
    MULTI_CONFIG_WARNING,
    NAME_MISMATCH_WARNING,
    PARM_IGNORED_WARNING,
    PICKUP_MISMATCH_WARNING,
    REJECT_MESSAGES,
    ZIP_INNER_USED_WARNING,
    ZIP_MULTIPLE_INNER_WARNING,
    LensSystem,
    RejectReason,
)
from optray.glass.catalog import GlassCatalog
from optray.paraxial.cardinal import cardinal_points
from optray.zmx import load as load_module
from optray.zmx.load import load_zmx
from optray.zmx.nominal import NameMismatchWarning, check_name_mismatch

DATA = Path(__file__).resolve().parents[2] / "data"
ZMX = DATA / "zmx"


def _fixture_records() -> list[GlassRecord]:
    rows = json.loads((DATA / "glass_fixture.json").read_text(encoding="utf-8"))
    return [
        GlassRecord(
            **{
                **r["record"],
                "coefficients": tuple(r["record"]["coefficients"]),
                "wl_range_um": tuple(r["record"]["wl_range_um"]),
                "tabulated": tuple(tuple(p) for p in r["record"]["tabulated"]),
            }
        )
        for r in rows
    ]


class SpyGlass:
    """GlassCatalog over glass_fixture.json that records ``resolve`` calls."""

    def __init__(self, records: list[GlassRecord] | None = None) -> None:
        recs = _fixture_records() if records is None else records
        self.inner = GlassCatalog(lambda: recs)
        self.calls: list[tuple[str, tuple[str, ...], tuple[str, ...], int | None]] = []

    def resolve(self, glass_name, *, gcat=(), glas_fields=(), surface_index=None):
        self.calls.append((glass_name, tuple(gcat), tuple(glas_fields), surface_index))
        return self.inner.resolve(glass_name, gcat=gcat, glas_fields=glas_fields, surface_index=surface_index)

    def index(self, resolution, wl_um):
        return self.inner.index(resolution, wl_um)

    def indices(self, system, wl_um):
        return self.inner.indices(system, wl_um)


@pytest.fixture
def glass() -> SpyGlass:
    return SpyGlass()


HEADER = "VERS 140101 1 0\nMODE SEQ\nNAME {name}\nUNIT MM X W X CM MR CPMM\nGCAT SCHOTT\nWAVM 1 0.5876 1\nPWAV 1\n"
OBJECT = 'SURF 0\n  TYPE STANDARD\n  CURV 0.0 0 0 0 0 ""\n  DISZ INFINITY\n'
LENS = (
    'SURF 1\n  STOP\n  CURV 0.02 0 0 0 0 ""\n  DISZ 5\n  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0\n  DIAM 10 1 0 0 1 ""\n'
    'SURF 2\n  CURV -0.02 0 0 0 0 ""\n  DISZ 40\n  DIAM 10 1 0 0 1 ""\n'
    'SURF 3\n  CURV 0.0 0 0 0 0 ""\n  DISZ 0\n'
)


def _text(lens: str = LENS, *, name: str = "synthetic biconvex", trailer: str = "") -> str:
    return HEADER.format(name=name) + OBJECT + lens + trailer


def _write(directory: Path, text: str, name: str = "lens.zmx") -> Path:
    path = directory / name
    path.write_bytes(text.replace("\n", "\r\n").encode("ascii"))
    return path


def _zip(directory: Path, members: dict[str, bytes], name: str = "archive.zmx") -> Path:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for member, data in members.items():
            zf.writestr(member, data)
    path = directory / name
    path.write_bytes(buf.getvalue())
    return path


def _reject_message(reason: RejectReason, **fmt: object) -> str:
    return REJECT_MESSAGES[reason].format(**fmt)


# --- fixtures that load -------------------------------------------------------------


def test_la1131_loads_with_every_field(glass):
    path = ZMX / "LA1131.zmx"
    result = load_zmx(path, glass=glass)
    assert result.ok and result.reason is None and result.message == ""
    system = result.system
    assert isinstance(system, LensSystem)
    assert [s.index for s in system.surfaces] == [0, 1, 2, 3]
    assert [s.kind for s in system.surfaces] == ["STANDARD"] * 4
    assert system.surfaces[1].glass_name == "N-BK7" and system.surfaces[2].glass_name is None
    assert system.wavelengths_um == pytest.approx((0.4861, 0.5876, 0.6563))
    assert system.primary_wl_index == 1
    assert system.gcat == ("SCHOTT", "INFRARED", "MISC")
    assert system.source_path == path and system.encoding == "ascii"
    assert system.name.startswith("LA1131")


def test_la1131_resolves_glass_once_with_gcat_glas_fields_and_surface(glass):
    load_zmx(ZMX / "LA1131.zmx", glass=glass)
    assert len(glass.calls) == 1
    name, gcat, fields, surf = glass.calls[0]
    assert (name, gcat, surf) == ("N-BK7", ("SCHOTT", "INFRARED", "MISC"), 1)
    assert fields == ()  # no model glass: the same arguments GlassCatalog.indices passes


def test_model_glass_resolves_with_the_same_fields_as_indices(kor_tmp_path, glass):
    # the loader check, the batch report and GlassCatalog.indices see one (name, gcat, glas_fields) (i2-r1 MED-1)
    lens = LENS.replace("GLAS N-BK7 0 0 1.5 40", "GLAS NOSUCHGLASS 0 0 1.6 50")
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.ok, result.message
    surface = result.system.surfaces[1]
    assert load_module.surface_glas_fields(surface) == ("NOSUCHGLASS", "0", "0", "1.6", "50.0")
    assert glass.calls == [("NOSUCHGLASS", ("SCHOTT",), load_module.surface_glas_fields(surface), 1)]
    assert load_module.surface_glas_fields(load_zmx(ZMX / "LA1131.zmx", glass=glass).system.surfaces[1]) == ()


def test_mirror_is_never_resolved(glass):
    result = load_zmx(ZMX / "MPD124-M01.zmx", glass=glass)
    assert result.ok, result.message
    assert any(s.is_mirror and s.glass_name is None for s in result.system.surfaces)
    assert all(call[0].upper() != "MIRROR" for call in glass.calls)


def test_scbd_decenter_lands_in_surface_before(glass):
    result = load_zmx(ZMX / "plate_scbd20.zmx", glass=glass)
    assert result.ok, result.message
    before = [(s.index, s.before.tx_deg) for s in result.system.surfaces if s.before is not None]
    assert before == [(1, 20.0), (2, 0.0)]  # SCBD lines at SURF 1 and SURF 2; no SCAD
    assert all(s.after is None for s in result.system.surfaces)


def test_kinds_are_dispatched_to_their_parsers(glass):
    kinds = {
        "AL100200G": "EVENASPH",
        "AX2510-A": "ODDASPHE",
        "45-940": "TOROIDAL",
        "plate_coordbrk20": "COORDBRK",
    }
    for stem, kind in kinds.items():
        result = load_zmx(ZMX / f"{stem}.zmx", glass=SpyGlass())
        if not result.ok:  # F_SILICA / BK7 need aliases the fixture provider lacks
            assert result.reason == RejectReason.GLASS_UNRESOLVED, (stem, result.message)
            continue
        assert kind in {s.kind for s in result.system.surfaces}, stem


def test_kinds_dispatch_with_default_provider():
    for stem, kind in {"AX2510-A": "ODDASPHE", "45-940": "TOROIDAL"}.items():
        result = load_zmx(ZMX / f"{stem}.zmx")
        assert result.ok, (stem, result.message)
        assert kind in {s.kind for s in result.system.surfaces}


def test_encoding_variants_compare_and_hash_equal(glass):
    ref = load_zmx(ZMX / "enc_ascii_crlf.zmx", glass=glass).system
    for stem in ("enc_ascii_lf", "enc_utf8bom_crlf", "enc_utf16le_bom"):
        other = load_zmx(ZMX / f"{stem}.zmx", glass=glass).system
        assert other == ref and hash(other) == hash(ref)
        assert other.source_path != ref.source_path


def test_korean_directory_and_str_path(kor_tmp_path, glass):
    path = _write(kor_tmp_path, _text())
    result = load_zmx(str(path), glass=glass)  # type: ignore[arg-type]
    assert result.ok, result.message
    assert result.system.source_path == path


def test_missing_type_line_is_standard_and_stop_sets_stop_index(kor_tmp_path, glass):
    lens = LENS.replace("SURF 1\n  STOP\n", "SURF 1\n").replace("SURF 2\n", "SURF 2\n  STOP\n")
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.ok, result.message
    assert result.system.stop_index == 2
    assert all(s.kind == "STANDARD" for s in result.system.surfaces)


# --- rejects --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,reason,fmt",
    [
        ("BSF2550.zmx", RejectReason.MODE_NSC, {}),
        ("RC04SMA-P01.zmx", RejectReason.ZOS_BINARY, {}),
        ("zip_no_zmx.zmx", RejectReason.ZIP_NO_ZMX, {}),
        ("zip_nsc_zmx.zmx", RejectReason.ZIP_INNER, {"detail": "MODE NSC"}),
        ("reject_empty.zmx", RejectReason.NO_SURFACES, {}),
        ("reject_unknown_keyword.zmx", RejectReason.UNSUPPORTED_KEYWORD, {"keyword": "FOOO", "surf": 2}),
        ("reject_scbd_f0.zmx", RejectReason.SCBD_FLAGS, {"surf": 2}),
        ("reject_scbd_f2.zmx", RejectReason.SCBD_FLAGS, {"surf": 2}),
        ("reject_unknown_binary.zmx", RejectReason.UNKNOWN_BINARY, {"header_hex": "DEADBEEF"}),
        ("GRIN2306A.zmx", RejectReason.UNSUPPORTED_TYPE, {"type_name": "GRINSUR9", "surf": 1}),
    ],
)
def test_reject_fixtures_give_exact_template(name, reason, fmt, glass):
    result = load_zmx(ZMX / name, glass=glass)
    assert (result.ok, result.system, result.reason) == (False, None, reason)
    assert result.message == _reject_message(reason, **fmt)
    assert result.warnings == ()


def test_type_is_checked_on_every_block_before_other_keywords(kor_tmp_path, glass):
    lens = LENS.replace("  DISZ 5\n", "  DISZ 5\n  FOOO 3\n").replace("SURF 2\n", "SURF 2\n  TYPE BIRE__IN\n")
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.reason == RejectReason.UNSUPPORTED_TYPE
    assert result.message == _reject_message(RejectReason.UNSUPPORTED_TYPE, type_name="BIRE__IN", surf=2)


def test_type_without_a_name_is_malformed(kor_tmp_path, glass):
    text = _text(LENS.replace("SURF 2\n", "SURF 2\n  TYPE\n"))
    result = load_zmx(_write(kor_tmp_path, text), glass=glass)
    assert (result.ok, result.reason) == (False, RejectReason.MALFORMED)
    assert result.message == _reject_message(RejectReason.MALFORMED, line=text.splitlines().index("  TYPE") + 1)


def test_unsupported_unit(kor_tmp_path, glass):
    text = _text().replace("UNIT MM", "UNIT IN")
    result = load_zmx(_write(kor_tmp_path, text), glass=glass)
    assert result.message == _reject_message(RejectReason.UNSUPPORTED_UNIT, unit="IN")


def test_unresolved_glass_rejects_with_name_and_surface(kor_tmp_path, glass):
    lens = LENS.replace("GLAS N-BK7 0 0 1.5 40", "GLAS NOSUCHGLASS 0 0 1.5 40")
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert (result.ok, result.reason) == (False, RejectReason.GLASS_UNRESOLVED)
    assert result.message == _reject_message(RejectReason.GLASS_UNRESOLVED, name="NOSUCHGLASS", surf=1)


def test_glas_line_nd_vd_gives_model_glass_with_warning(kor_tmp_path, glass):
    lens = LENS.replace("GLAS N-BK7 0 0 1.5 40", "GLAS NOSUCHGLASS 0 0 1.6 50")
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.ok, result.message
    assert result.system.surfaces[1].model_glass == (1.6, 50.0)
    assert any(w.startswith("모델 유리: NOSUCHGLASS") for w in result.warnings)


def test_blank_glass_with_nd_zero_is_unresolved(kor_tmp_path, glass):
    lens = LENS.replace("GLAS N-BK7 0 0 1.5 40", "GLAS ___BLANK 1 0 0 0")
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.message == _reject_message(RejectReason.GLASS_UNRESOLVED, name="___BLANK", surf=1)


def test_surface_numbering_gap_is_malformed_at_that_surf_line(kor_tmp_path, glass):
    text = _text(LENS.replace("SURF 3\n", "SURF 5\n"))
    line = text.splitlines().index("SURF 5") + 1
    result = load_zmx(_write(kor_tmp_path, text), glass=glass)
    assert result.message == _reject_message(RejectReason.MALFORMED, line=line)


def test_two_stop_surfaces_are_malformed(kor_tmp_path, glass):
    lens = LENS.replace("SURF 2\n", "SURF 2\n  STOP\n")
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.reason == RejectReason.MALFORMED


def _template_regex(reason: RejectReason) -> str:
    """REJECT_MESSAGES template with each ``{field}`` as ``.+`` (D17: compare by fullmatch)."""
    return re.sub(r"\\{\w+\\}", ".+", re.escape(REJECT_MESSAGES[reason]))


def test_missing_file_and_directory_are_io_errors(kor_tmp_path, glass):
    for path in (kor_tmp_path / "absent.zmx", kor_tmp_path):
        result = load_zmx(path, glass=glass)
        assert (result.ok, result.reason, result.system) == (False, RejectReason.IO_ERROR, None)
        assert re.fullmatch(_template_regex(RejectReason.IO_ERROR), result.message), result.message
        assert "\n" not in result.message
        assert not result.message.startswith("미지원")
    absent = load_zmx(kor_tmp_path / "absent.zmx", glass=glass)
    assert absent.message.startswith("파일 읽기 실패: FileNotFoundError: ")


def test_unreadable_file_is_io_error(kor_tmp_path, glass, monkeypatch):
    path = _write(kor_tmp_path, _text())

    def denied(self):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "read_bytes", denied)
    result = load_zmx(path, glass=glass)
    assert result.reason == RejectReason.IO_ERROR
    assert result.message == _reject_message(
        RejectReason.IO_ERROR, detail="PermissionError: [Errno 13] Permission denied"
    )


def test_internal_error_never_raises(kor_tmp_path):
    class Broken(SpyGlass):
        def resolve(self, *args, **kwargs):
            raise RuntimeError("boom\n  second line")

    result = load_zmx(_write(kor_tmp_path, _text()), glass=Broken())
    assert (result.ok, result.reason, result.system) == (False, RejectReason.INTERNAL_ERROR, None)
    assert result.message == _reject_message(RejectReason.INTERNAL_ERROR, detail="RuntimeError: boom second line")
    assert re.fullmatch(_template_regex(RejectReason.INTERNAL_ERROR), result.message)


def test_internal_error_in_parsing_is_not_an_io_error(kor_tmp_path, glass, monkeypatch):
    def broken_lex(decoded):
        raise KeyError("x")

    monkeypatch.setattr(load_module, "lex", broken_lex)
    result = load_zmx(_write(kor_tmp_path, _text()), glass=glass)
    assert result.reason == RejectReason.INTERNAL_ERROR
    assert result.message == _reject_message(RejectReason.INTERNAL_ERROR, detail="KeyError: 'x'")


# --- ZIP (D6) -------------------------------------------------------------------------


def test_zip_with_valid_inner_loads_with_used_warning(kor_tmp_path, glass):
    path = _zip(kor_tmp_path, {"lens/inner.ZMX": (ZMX / "LA1131.zmx").read_bytes(), "readme.txt": b"x"})
    result = load_zmx(path, glass=glass)
    assert result.ok, result.message
    assert result.warnings == (ZIP_INNER_USED_WARNING.format(inner_name="lens/inner.ZMX"),)
    assert result.system == load_zmx(ZMX / "LA1131.zmx", glass=glass).system


def test_zip_with_several_inner_uses_first_by_name_and_warns(kor_tmp_path, glass):
    good = (ZMX / "LA1131.zmx").read_bytes()
    path = _zip(kor_tmp_path, {"b.zmx": b"garbage \x00", "A.zmx": good})
    result = load_zmx(path, glass=glass)
    assert result.ok, result.message
    assert result.warnings == (
        ZIP_INNER_USED_WARNING.format(inner_name="A.zmx"),
        ZIP_MULTIPLE_INNER_WARNING.format(inner="A.zmx"),
    )


@pytest.mark.parametrize(
    "inner,detail",
    [
        ("unit", "UNIT IN"),
        ("glass", "유리 미해결: NOSUCHGLASS (SURF 1)"),
        ("ec03", "바이너리 ZOS 계열 컨테이너 (텍스트 ZMX 아님)"),
        ("empty", "SURF 없음"),
    ],
)
def test_zip_inner_reject_is_wrapped_without_prefix(kor_tmp_path, glass, inner, detail):
    data = {
        "unit": _text().replace("UNIT MM", "UNIT IN").encode("ascii"),
        "glass": _text(LENS.replace("N-BK7", "NOSUCHGLASS")).encode("ascii"),
        "ec03": b"\xec\x03\x00\x00rest",
        "empty": b"",
    }[inner]
    result = load_zmx(_zip(kor_tmp_path, {"x.zmx": data}), glass=glass)
    assert (result.ok, result.reason) == (False, RejectReason.ZIP_INNER)
    assert result.message == _reject_message(RejectReason.ZIP_INNER, detail=detail)


# --- warnings ---------------------------------------------------------------------------


def test_multi_config_trailer_warns(kor_tmp_path, glass):
    result = load_zmx(_write(kor_tmp_path, _text(trailer="MNUM 3 1\n")), glass=glass)
    assert result.ok, result.message
    assert MULTI_CONFIG_WARNING in result.warnings


def test_parm_on_unused_index_warns_only_when_nonzero(kor_tmp_path, glass):
    lens = LENS.replace("  DISZ 5\n", "  DISZ 5\n  PARM 0 0\n  PARM 1 0.5\n  PARM 2 0\n")
    lens = lens.replace(
        'SURF 2\n  CURV -0.02 0 0 0 0 ""\n',
        'SURF 2\n  TYPE EVENASPH\n  CURV -0.02 0 0 0 0 ""\n  PARM 0 1\n  PARM 2 1e-6\n  PARM 9 2\n',
    )
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.ok, result.message
    parm_warnings = [w for w in result.warnings if w.startswith("무시: PARM")]
    assert parm_warnings == [
        PARM_IGNORED_WARNING.format(i=1, n=1),
        PARM_IGNORED_WARNING.format(i=0, n=2),
        PARM_IGNORED_WARNING.format(i=9, n=2),
    ]
    assert result.system.surfaces[1].parm == ((0, 0.0), (1, 0.5), (2, 0.0))  # kept verbatim


def test_consistent_pickups_give_no_warning(kor_tmp_path, glass):
    lens = (
        LENS.replace("  DISZ 5\n", "  DISZ 5\n  CONI -1\n")
        .replace("CURV -0.02 0 0 0 0", "CURV -0.02 4 1 -1 0")
        .replace("  DISZ 40\n", "  DISZ 40\n  CONI 1\n  PKUP 1 -1 0\n")
        .replace('SURF 3\n  CURV 0.0 0 0 0 0 ""\n  DISZ 0\n', "SURF 3\n  DISZ 0\n  PZUP 1 0 0 0\n")
    )
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.ok, result.message
    assert not [w for w in result.warnings if w.startswith("픽업")]


def test_inconsistent_pickups_warn_and_keep_stored_values(kor_tmp_path, glass):
    lens = (
        LENS.replace("CURV -0.02 0 0 0 0", "CURV -0.03 4 1 -1 0")
        .replace("  DISZ 40\n", "  DISZ 40\n  CONI 2\n  PKUP 1 1 0.5\n  PZUP 1 2 0 0\n")
        .replace("SURF 3\n", "SURF 3\n  TYPE EVENASPH\n  PARM 2 0.25\n  PPAR 2 2 1 0 3\n")
        .replace("SURF 2\n", "SURF 2\n  TYPE EVENASPH\n  PARM 3 0.5\n")
    )
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.ok, result.message
    picks = [w for w in result.warnings if w.startswith("픽업")]
    assert picks == [
        PICKUP_MISMATCH_WARNING.format(what="CURV", surf=2, stored=-0.03, computed=-0.02),
        PICKUP_MISMATCH_WARNING.format(what="CONI", surf=2, stored=2.0, computed=0.5),
        PICKUP_MISMATCH_WARNING.format(what="DISZ", surf=2, stored=40.0, computed=10.0),
        PICKUP_MISMATCH_WARNING.format(what="PARM 2", surf=3, stored=0.25, computed=0.5),  # SURF 2 PARM 3
    ]
    s2 = result.system.surfaces[2]
    assert (s2.curv, s2.conic, s2.thickness) == (-0.03, 2.0, 40.0)


def test_unreadable_pickup_line_is_skipped(kor_tmp_path, glass):
    lens = LENS.replace("  DISZ 40\n", "  DISZ 40\n  PKUP 9 1 0\n  PZUP x\n")
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.ok, result.message
    assert not [w for w in result.warnings if w.startswith("픽업")]


def test_infinite_pickup_value_does_not_warn(kor_tmp_path, glass):
    # inf == inf is consistent; 0 * inf + offset is NaN and cannot be checked (i2-r1 LOW-1)
    lens = LENS.replace("  DISZ 40\n", "  DISZ 40\n  PZUP 0 0 40 0\n").replace(
        'SURF 3\n  CURV 0.0 0 0 0 0 ""\n  DISZ 0\n', "SURF 3\n  DISZ INFINITY\n  PZUP 0 1 0 0\n"
    )
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.ok, result.message
    assert not [w for w in result.warnings if w.startswith("픽업")]


# --- GLAS pickup solve (GLAS <name> 2 <from>, i2-r1 HIGH-1) ---------------------------------

IMAGE = 'SURF 3\n  CURV 0.0 0 0 0 0 ""\n  DISZ 0\n'


def _pickup_lens(*glas: str) -> str:
    """LENS (SURF 1 N-BK7, SURF 2 air) plus one surface per ``glas`` line (SURF 3, 4, ...) and an image."""
    extra = "".join(f"SURF {3 + i}\n  DISZ 4\n  GLAS {g}\n" for i, g in enumerate(glas))
    return LENS.replace(IMAGE, extra + IMAGE.replace("SURF 3", f"SURF {3 + len(glas)}"))


def _line_of(text: str, needle: str) -> int:
    return next(i for i, line in enumerate(text.splitlines(), 1) if needle in line)


def _medium(surface) -> tuple:
    return surface.glass_name, surface.model_glass, surface.is_mirror


def test_glas_pickup_of_air_is_air_without_model_glass(kor_tmp_path, glass):
    result = load_zmx(_write(kor_tmp_path, _text(_pickup_lens("___BLANK 2 2 1.5 40 0 0 0 0 0 0"))), glass=glass)
    assert result.ok, result.message
    assert _medium(result.system.surfaces[3]) == (None, None, False)
    assert not [w for w in result.warnings if w.startswith("모델 유리")]
    # Zemax writes ___BLANK for a pickup of air: agreement, so no mismatch warning (I2 R1 re-review N2)
    assert not [w for w in result.warnings if w.startswith("픽업")]
    assert [c[0] for c in glass.calls] == ["N-BK7"]  # the air pickup is never resolved


def test_glas_pickup_from_a_coordbrk_takes_the_medium_before_it(kor_tmp_path, glass):
    # SURF 3 N-BK7, SURF 4 COORDBRK (keeps N-BK7), SURF 5 picks up SURF 4 -> N-BK7 (I2 R1 re-review N1)
    lens = _pickup_lens("N-BK7 0 0", "", "___BLANK 2 4").replace(
        "SURF 4\n  DISZ 4\n  GLAS \n", "SURF 4\n  TYPE COORDBRK\n  DISZ 4\n"
    )
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.ok, result.message
    assert result.system.surfaces[4].kind == "COORDBRK"
    assert _medium(result.system.surfaces[5]) == ("N-BK7", None, False)


def test_glas_pickup_of_same_glass_takes_source_medium_without_warning(kor_tmp_path, glass):
    # F810*-405 shape: "SILICA 2 2 <nd> <vd>"; the written nd/vd do not become a model glass
    result = load_zmx(_write(kor_tmp_path, _text(_pickup_lens("N-BK7 2 1 1.4585 67.8 0 0 0 0 0 0"))), glass=glass)
    assert result.ok, result.message
    assert _medium(result.system.surfaces[3]) == _medium(result.system.surfaces[1]) == ("N-BK7", None, False)
    assert not [w for w in result.warnings if w.startswith(("픽업", "모델 유리"))]


def test_glas_pickup_copies_a_model_glass_source(kor_tmp_path, glass):
    lens = _pickup_lens("___BLANK 2 1 1.5 40 0 0 0 0 0 0").replace("GLAS N-BK7 0 0 1.5 40", "GLAS ___BLANK 1 0 1.6 50")
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.ok, result.message
    assert _medium(result.system.surfaces[3]) == ("___BLANK", (1.6, 50.0), False)
    assert not [w for w in result.warnings if w.startswith("픽업")]


def test_glas_pickup_follows_chains(kor_tmp_path, glass):
    # SURF 4 <- SURF 3 <- SURF 1 (N-BK7); SURF 6 <- SURF 5 <- SURF 2 (air)
    lens = _pickup_lens("___BLANK 2 1", "N-BK7 2 3", "N-BK7 2 2", "N-BK7 2 5")
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.ok, result.message
    media = [_medium(s) for s in result.system.surfaces[3:7]]
    assert media == [("N-BK7", None, False)] * 2 + [(None, None, False)] * 2
    picks = [w for w in result.warnings if w.startswith("픽업")]
    assert picks == [
        load_module.GLAS_PICKUP_MISMATCH_WARNING.format(surf=s, stored=st, computed=c)
        for s, st, c in (
            (3, "___BLANK", "N-BK7"),
            (5, "N-BK7", load_module.AIR_MEDIUM),
            (6, "N-BK7", load_module.AIR_MEDIUM),
        )
    ]


def test_glas_pickup_of_a_mirror_is_a_mirror(kor_tmp_path, glass):
    lens = _pickup_lens("MIRROR 2 2").replace("  DISZ 40\n", "  DISZ 40\n  GLAS MIRROR 0 0\n")
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=glass)
    assert result.ok, result.message
    assert _medium(result.system.surfaces[3]) == (None, None, True)


@pytest.mark.parametrize(
    "glas",
    [
        ("N-BK7 2 4", "N-BK7 2 3"),  # cycle 3 -> 4 -> 3
        ("N-BK7 2 3",),  # picks itself
        ("N-BK7 2 9",),  # no SURF 9
        ("N-BK7 2 x",),  # unreadable source
        ("N-BK7 2",),  # no source field
    ],
)
def test_bad_glas_pickup_is_malformed_at_the_first_bad_line(kor_tmp_path, glass, glas):
    text = _text(_pickup_lens(*glas))
    result = load_zmx(_write(kor_tmp_path, text), glass=glass)
    assert (result.ok, result.reason) == (False, RejectReason.MALFORMED)
    assert result.message == _reject_message(RejectReason.MALFORMED, line=_line_of(text, f"GLAS {glas[0]}"))


def _archive_system(data_root, part: str):
    from optray.archive.manifest import open_lens_index

    entry = next(e for e in open_lens_index(data_root).search(part) if e.part == part)
    result = load_zmx(entry.zmx_path)
    assert result.ok, result.message
    return result


@pytest.mark.parametrize("part", ["PS875-A", "PS879-A", "PS883-A"])
def test_anamorphic_prism_pair_dummy_pickups_are_air(data_root, part):
    # SURF 8/16/18 "GLAS ___BLANK 2 <from> 1.5 40" pick up air (SURF 6/14, or SURF 16 itself a pickup of air)
    result = _archive_system(data_root, part)
    system = result.system
    for i in (8, 16, 18):
        assert _medium(system.surfaces[i]) == (None, None, False), (part, i)
    assert system.surfaces[4].glass_name == system.surfaces[12].glass_name == "N-KZFS8"
    n = _default_provider().indices(system, system.wavelengths_um[system.primary_wl_index])
    assert (n[8], n[16], n[18]) == (1.0, 1.0, 1.0)
    assert not [w for w in result.warnings if w.startswith(("모델 유리", "픽업"))]


@pytest.mark.parametrize("part", ["F810APC-405", "F810FC-405", "F810SMA-405"])
def test_silica_pickups_keep_the_source_glass(data_root, part):
    # SURF 4 "GLAS SILICA 2 2 1.4584... 67.795..." picks up SURF 2 SILICA: same medium, no warning
    result = _archive_system(data_root, part)
    system = result.system
    assert _medium(system.surfaces[4]) == _medium(system.surfaces[2]) == ("SILICA", None, False)
    n = _default_provider().indices(system, system.wavelengths_um[system.primary_wl_index])
    assert n[4] == n[2] > 1.0
    assert not [w for w in result.warnings if w.startswith("픽업")]


def _default_provider():
    from optray.glass.catalog import default_glass_provider

    return default_glass_provider()


def test_glass_resolution_warnings_are_reported_once(kor_tmp_path):
    proxy = "대체 재료(proxy): N-BK7 → N-BK7"

    class ProxyGlass(SpyGlass):
        def resolve(self, glass_name, **kw):
            res = super().resolve(glass_name, **kw)
            return dataclasses.replace(res, match_type="proxy", warnings=(proxy,))

    lens = LENS.replace('SURF 2\n  CURV -0.02 0 0 0 0 ""\n  DISZ 40\n', "SURF 2\n  DISZ 3\n  GLAS N-BK7\n")
    lens = lens.replace("SURF 3\n", "SURF 3\n  CURV -0.01\n  DISZ 40\nSURF 4\n")
    result = load_zmx(_write(kor_tmp_path, _text(lens)), glass=ProxyGlass())
    assert result.ok, result.message
    assert result.warnings.count(proxy) == 1


# --- NAME mismatch (contract v1.3) ------------------------------------------------------


def _no_python_warning(fn):
    """Run ``fn`` and assert it emitted no ``NameMismatchWarning`` (LoadResult.warnings is the channel)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    assert not [w for w in caught if issubclass(w.category, NameMismatchWarning)]
    return result


def test_al100200g_name_mismatch_warning_text(glass):
    result = _no_python_warning(lambda: load_zmx(ZMX / "AL100200G.zmx", glass=glass))
    assert result.ok, result.message
    efl = cardinal_points(result.system, 0.532, glass, "y").efl_mm
    expected = NAME_MISMATCH_WARNING.format(stated=150.0, efl=efl, rel=abs(150.0 - efl) / efl)
    assert [w for w in result.warnings if w.startswith("NAME")] == [expected]
    with pytest.warns(NameMismatchWarning):  # same rule as nominal.check_name_mismatch (AC-6 tooling)
        assert check_name_mismatch(result.system.name, efl) == expected


def test_al75150g_name_matches_so_no_warning(glass):
    result = load_zmx(ZMX / "AL75150G.zmx", glass=glass)
    assert result.ok and not [w for w in result.warnings if w.startswith("NAME")]


def test_name_warning_survives_warnings_as_errors(glass):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = load_zmx(ZMX / "AL100200G.zmx", glass=glass)
    assert result.ok and len([w for w in result.warnings if w.startswith("NAME")]) == 1


def test_name_without_focal_length_skips_the_efl(kor_tmp_path):
    class CountingIndices(SpyGlass):
        n_indices = 0

        def indices(self, system, wl_um):
            self.n_indices += 1
            return super().indices(system, wl_um)

    spy = CountingIndices()
    result = load_zmx(_write(kor_tmp_path, _text(name="no focal length here")), glass=spy)
    assert result.ok and result.warnings == ()
    assert spy.n_indices == 0


def test_uncomputable_efl_skips_the_name_check(kor_tmp_path):
    class OutOfRange(SpyGlass):
        def indices(self, system, wl_um):
            raise GlassRangeError("N-BK7", wl_um, (0.3, 0.4))

    result = load_zmx(_write(kor_tmp_path, _text(name="lens f = 10 mm")), glass=OutOfRange())
    assert result.ok and result.warnings == ()


def test_unexpected_error_in_the_efl_is_not_hidden(kor_tmp_path):
    # i2-r1 LOW-4: only "EFL cannot be computed" errors skip the NAME check; a TypeError is a bug
    class Broken(SpyGlass):
        def indices(self, system, wl_um):
            raise TypeError("regression")

    result = load_zmx(_write(kor_tmp_path, _text(name="lens f = 10 mm")), glass=Broken())
    assert (result.ok, result.reason) == (False, RejectReason.INTERNAL_ERROR)
    assert result.message == _reject_message(RejectReason.INTERNAL_ERROR, detail="TypeError: regression")


def test_loader_uses_the_single_nominal_name_rule(kor_tmp_path, glass, monkeypatch):
    # i2-r1 LOW-3: one rule, nominal.name_mismatch_message; the loader does not keep a copy
    seen = []

    def fake(name, efl):
        seen.append((name, efl))
        return "rule"

    monkeypatch.setattr(load_module.nominal, "name_mismatch_message", fake)
    result = load_zmx(_write(kor_tmp_path, _text(name="lens f = 10 mm")), glass=glass)
    efl = cardinal_points(result.system, 0.5876, glass, "y").efl_mm
    assert result.warnings == ("rule",)
    assert seen == [("lens f = 10 mm", efl)]


def test_synthetic_name_mismatch_uses_primary_wavelength(kor_tmp_path, glass):
    path = _write(kor_tmp_path, _text(name="lens f = 10 mm"))
    result = _no_python_warning(lambda: load_zmx(path, glass=glass))
    efl = cardinal_points(result.system, 0.5876, glass, "y").efl_mm
    assert result.warnings == (NAME_MISMATCH_WARNING.format(stated=10.0, efl=efl, rel=abs(10.0 - efl) / efl),)


def test_a_path_past_the_windows_path_limit_loads(kor_tmp_path, glass):
    """W7 core L5: ``load_zmx`` reads through ``util.paths.long_path`` (this PC has LongPathsEnabled = 0), so a part
    deeper than MAX_PATH loads like any other."""
    from optray.util.paths import long_path

    deep = kor_tmp_path
    while len(str(deep)) < 280:
        deep = deep / "Aspheric_Condenser_Lenses_UVFS_Mounted"
    long_path(deep).mkdir(parents=True)
    path = deep / "LA4306-YAG-ML.zmx"
    long_path(path).write_bytes(_text().replace("\n", "\r\n").encode("ascii"))
    assert len(str(path)) > 260
    result = load_zmx(path, glass=glass)
    assert result.ok, result.message
