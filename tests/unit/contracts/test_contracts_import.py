"""Contract v1 tests: imports, hashability, enum completeness, plan §3.1 signatures, I0 decisions."""

import dataclasses
import importlib
import inspect
import math
import re
import typing
from pathlib import Path

import numpy as np
import pytest

from optray.contracts import engine_api as ea
from optray.contracts import glass_types as gt
from optray.contracts import optics_types as ot
from optray.contracts import source_imaging_types as st
from optray.contracts import wave_types as wt
from optray.contracts import zmx_types as zt

MODULES = [
    "optray.contracts",
    "optray.contracts.zmx_types",
    "optray.contracts.glass_types",
    "optray.contracts.optics_types",
    "optray.contracts.wave_types",
    "optray.contracts.source_imaging_types",
    "optray.contracts.engine_api",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports_and_hints_resolve(name):
    mod = importlib.import_module(name)
    for obj in vars(mod).values():
        if isinstance(obj, type) and obj.__module__ == mod.__name__:
            typing.get_type_hints(obj)
            call = obj.__dict__.get("__call__")
            if call is not None:
                typing.get_type_hints(call)


def test_contracts_init_is_empty():
    init = Path(importlib.import_module("optray.contracts").__file__)
    assert init.read_text(encoding="utf-8").strip() == ""


def test_every_module_cites_plan_and_v1():
    for name in MODULES[1:]:
        doc = importlib.import_module(name).__doc__
        assert doc and "§" in doc and "contract v1" in doc, name


def test_sign_convention_documented():
    for mod in (wt, ot):
        assert "−k0·OPL" in mod.__doc__ and "exp(−ikz)" in mod.__doc__
    assert "exp(−i·k_z·Δs)" in wt.__doc__ and "exp(−i·k0/2 · rᵀ Q⁻¹ r)" in wt.__doc__


# --- hashable value types --------------------------------------------------------


def _surface(index=1, **kw):
    base = {
        "parm": ((1, 0.0),),
        "thickness": 5.0,
        "semi_diameter": 5.0,
        "semi_diameter_auto": False,
        "apertures": (zt.Aperture("circ", 0.0, 5.0, 5.0, 0.0, 0.0, False),),
        "before": zt.Decenter(0.0, 1.0, 0.0, 0.0, 0.0, 0),
    }
    base.update(kw)
    return zt.make_surface(index, **base)


def _system(path="a.zmx", encoding="ascii"):
    return zt.LensSystem(
        name="L",
        note="",
        surfaces=(_surface(0, thickness=math.inf), _surface(1)),
        stop_index=1,
        wavelengths_um=(0.5876,),
        primary_wl_index=0,
        enpd_mm=10.0,
        gcat=("SCHOTT",),
        source_path=Path(path),
        encoding=encoding,
        vers=None,
    )


_TOKEN = zt.Token("CURV", ("0.1", '""'), 3, True, '0.1 ""')

FROZEN_VALUE_TYPES = [
    zt.DecodedText("x", "ascii"),
    _TOKEN,
    zt.SurfaceBlock(1, (_TOKEN,), 2),
    zt.ZmxDocument((), (), (), False),
    zt.Decenter(0, 0, 0, 0, 0, 0),
    zt.Aperture("rect", 0, 1, 2, 0, 0, True),
    _surface(),
    _system(),
    zt.LoadResult(True, _system(), "ok"),
    zt.ZmxHeader("n", "", "SEQ", "MM", (0.5876,), 0, 10.0, ("SCHOTT",), None, math.inf, ()),
    zt.SurfaceGeometry("EVENASPH", 0.01, -1.0, ((1, 0.0),), ()),
    zt.CommonSurfaceFields(5.0, "N-BK7", False, None, 5.0, True, (), False, ()),
    gt.GlassRecord("N-BK7", "SCHOTT", "specs/schott/optical/N-BK7.yml", "formula 2", (0.0, 1.0), (0.3, 2.5)),
    gt.GlassResolution("N-BK7", "exact", gt.ResolutionStep.CATALOG_EXACT, None, "p"),
    gt.AliasEntry("F_SILICA", "main/SiO2/nk/Malitson.yml", "alias", "same material", False),
    ot.IDENTITY_FRAME,
    ot.Cardinal(1, 1, 1, 0, 0, "y", 0.5876),
    wt.Medium(1.5, "N-BK7"),
    wt.GridSpec(),
    st.Spectrum(0.53, 0.03),
    st.LaserSource(1.03, (2.5, 2.5), -20.0, (1.2, 1.2)),
    st.LedSource((1, 1), st.Spectrum(0.53, 0.03), "lambertian", 1.0, 60.0, "kohler", 100.0),
    st.PlaneWaveSource(0.532, 85.0),
    st.PointSource(0.5876, (0.0, 10.0), 100.0, 0.05),
    st.SourcePreset("CB3", st.LaserSource(1.03, (2.5, 2.5), 0.0, (1.2, 1.2)), "specs.csv"),
    st.Mode(0, 1, 0.5, (1.0, 1.0)),
    ea.CacheStatus(1, "ready"),
    ea.SourceDefaults(0.5876, math.inf, 22.86),
    ea.LensDataRow(1, "STANDARD", 25.8, 5.3, "N-BK7", "exact", 1.5168, 12.7, 0.0, True),
    ea.ManifestEntry("thorlabs", "LA1131", "Lenses", Path("x/LA1131.zmx")),
]


@pytest.mark.parametrize("obj", FROZEN_VALUE_TYPES, ids=lambda o: type(o).__name__)
def test_frozen_value_types_hash(obj):
    assert dataclasses.is_dataclass(obj)
    assert type(obj).__dataclass_params__.frozen
    assert hash(obj) == hash(dataclasses.replace(obj))
    assert obj == dataclasses.replace(obj)
    first = dataclasses.fields(obj)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obj, first, getattr(obj, first))


def test_lens_system_eq_ignores_path_and_encoding():
    a, b = _system("a.zmx", "ascii"), _system("b.zmx", "utf-16-le-bom")
    assert a == b and hash(a) == hash(b)
    assert a != dataclasses.replace(a, name="other")


# --- zmx helpers (D1, F-lexer, F-geom) -------------------------------------------------


def test_token_text_and_numeric_fields():
    assert _TOKEN.numeric_fields == ("0.1",)
    assert [f.name for f in dataclasses.fields(zt.Token)] == ["keyword", "fields", "line_no", "indented", "text"]


def test_header_first_and_all():
    w1 = zt.Token("WAVM", ("1", "0.48"), 2, False, "1 0.48")
    w2 = zt.Token("WAVM", ("2", "0.58"), 3, False, "2 0.58")
    v1 = zt.Token("VERS", ("1",), 1, False, "1")
    v2 = zt.Token("VERS", ("2",), 4, False, "2")
    doc = zt.ZmxDocument((v1, w1, w2, v2), (), (), False)
    assert doc.header_first("vers") is v1
    assert doc.header_first("MODE") is None
    assert doc.header_all("WAVM") == (w1, w2)


@pytest.mark.parametrize(
    "text, value",
    [
        ("1.5", 1.5),
        ('"2"', 2.0),
        ("-3e-2", -0.03),
        ("1.5D-3", 1.5e-3),
        ("2d2", 200.0),
        (".5", 0.5),
        ("INFINITY", math.inf),
        ("-Infinity", -math.inf),
        ("+inf", math.inf),
        ("  7 ", 7.0),
    ],
)
def test_parse_number(text, value):
    assert zt.parse_number(text) == value


@pytest.mark.parametrize("text", ["", '""', "abc", "nan", "1_000", "1.2.3", "0x10"])
def test_parse_number_rejects(text):
    with pytest.raises(ValueError):
        zt.parse_number(text)


def test_parm_dense():
    s = zt.make_surface(1, "EVENASPH", parm=((0, 9.0), (2, 1e-5), (4, 2e-9)))
    assert s.parm_dense(4) == (0.0, 1e-5, 0.0, 2e-9)
    assert s.parm_dense(0) == ()


def test_make_surface_defaults():
    s = zt.make_surface(3)
    assert (s.index, s.kind, s.curv, s.conic, s.parm, s.xdat, s.thickness) == (3, "STANDARD", 0.0, 0.0, (), (), 0.0)
    assert (s.glass_name, s.is_mirror, s.model_glass) == (None, False, None)
    assert (s.semi_diameter, s.semi_diameter_auto, s.apertures) == (0.0, True, ())
    assert (s.before, s.after, s.is_stop) == (None, None, False)
    assert zt.make_surface(2, "EVENASPH", curv=0.1).curv == 0.1
    with pytest.raises(TypeError):
        zt.make_surface(1, bogus=1)


def test_paraxial_surface():
    p = zt.paraxial_surface(1, 100.0, 100.0)
    assert (p.kind, p.parm, p.thickness, p.apertures, p.is_stop) == ("PARAXIAL", ((1, 100.0),), 100.0, (), False)
    q = zt.paraxial_surface(2, 50.0, 0.0, aperture_radius_mm=5.0, is_stop=True)
    assert q.apertures == (zt.Aperture("circ", 0.0, 5.0, 5.0, 0.0, 0.0, False),)
    assert q.is_stop and q.semi_diameter == 5.0


def _paraxial_system(**kw):
    surfaces = [zt.make_surface(0, thickness=math.inf), zt.paraxial_surface(1, 100.0, 100.0), zt.make_surface(2)]
    return zt.build_system(surfaces, **kw)


def test_build_system_defaults():
    sys_ = _paraxial_system()
    assert sys_.name == "synthetic" and sys_.note == "" and sys_.stop_index == 1
    assert sys_.wavelengths_um == (0.5875618,) and sys_.primary_wl_index == 0
    assert sys_.enpd_mm is None and sys_.gcat == () and sys_.vers is None
    assert sys_.source_path == Path("<synthetic>") and sys_.encoding == "synthetic"
    assert [s.index for s in sys_.surfaces] == [0, 1, 2]
    assert sys_ == _paraxial_system() and hash(sys_) == hash(_paraxial_system())


def test_build_system_stop_rules():
    surfaces = [zt.make_surface(0), zt.make_surface(1), zt.make_surface(2, is_stop=True), zt.make_surface(3)]
    assert zt.build_system(surfaces).stop_index == 2
    assert zt.build_system(surfaces, stop_index=2).stop_index == 2
    with pytest.raises(ValueError):
        zt.build_system(surfaces, stop_index=1)
    two = [zt.make_surface(0), zt.make_surface(1, is_stop=True), zt.make_surface(2, is_stop=True)]
    with pytest.raises(ValueError):
        zt.build_system(two)
    with pytest.raises(ValueError):
        zt.build_system([zt.make_surface(0), zt.make_surface(1)], stop_index=0)
    with pytest.raises(ValueError):
        zt.build_system([zt.make_surface(0)])  # default stop 1 does not exist


@pytest.mark.parametrize("indices", [[1, 2], [0, 2], [0, 1, 1], [1, 0]])
def test_build_system_rejects_bad_indices(indices):
    with pytest.raises(ValueError):
        zt.build_system([zt.make_surface(i) for i in indices])


def test_build_system_rejects_bad_wavelength_index():
    with pytest.raises(ValueError):
        _paraxial_system(primary_wl_index=1)


@pytest.mark.parametrize(
    "surfaces",
    [
        [zt.make_surface(0, glass_name="N-BK7"), zt.paraxial_surface(1, 100.0, 1.0), zt.make_surface(2)],
        [
            zt.make_surface(0),
            dataclasses.replace(zt.paraxial_surface(1, 100.0, 1.0), glass_name="N-BK7"),
            zt.make_surface(2),
        ],
        [
            zt.make_surface(0),
            dataclasses.replace(zt.paraxial_surface(1, 100.0, 1.0), is_mirror=True),
            zt.make_surface(2),
        ],
        [zt.paraxial_surface(0, 100.0, 1.0), zt.make_surface(1)],
    ],
    ids=["glass_before", "glass_after", "mirror", "object_surface"],
)
def test_build_system_paraxial_needs_air(surfaces):
    with pytest.raises(ValueError):
        zt.build_system(surfaces)


# --- enum / literal completeness --------------------------------------------------


def test_surface_kinds():
    assert set(typing.get_args(zt.SurfaceKind)) == {
        "STANDARD",
        "EVENASPH",
        "ODDASPHE",
        "COORDBRK",
        "TOROIDAL",
        "PARAXIAL",
    }
    assert set(zt.ZMX_SURFACE_KINDS) | set(zt.INTERNAL_SURFACE_KINDS) == set(typing.get_args(zt.SurfaceKind))
    assert "PARAXIAL" not in zt.ZMX_SURFACE_KINDS
    assert set(zt.PARM_INDICES_USED) == set(typing.get_args(zt.SurfaceKind))
    assert zt.MIRROR_GLASS == "MIRROR"


def test_representation_and_wave_literals():
    assert set(typing.get_args(wt.Representation)) == {"plane", "sphere_exact", "sphere_quad", "pupil_dc"}
    assert set(typing.get_args(wt.SurfaceModel)) == {"ray", "hybrid", "thin"}
    assert set(typing.get_args(wt.PopCase)) == {"in_in", "in_out", "out_in", "out_out"}
    keys = typing.get_args(wt.DiagnosticKey)
    assert len(keys) == 15 and len(set(keys)) == 15
    assert "map_energy_ratio" in keys  # v1.12
    asm_keys = {"band_limit_fx_per_mm", "band_limit_fy_per_mm", "nyquist_fx_per_mm", "nyquist_fy_per_mm", "pad"}
    assert asm_keys <= set(keys)
    assert "s_clamped" in typing.get_args(wt.WarningCode) and len(typing.get_args(wt.WarningCode)) == 13
    assert {"energy_loss", "pop_case_mismatch"} <= set(typing.get_args(wt.WarningCode))  # v1.2
    assert "m2_not_modelled" in typing.get_args(wt.WarningCode)  # v1.11


def test_match_type_and_resolution_steps():
    assert set(typing.get_args(gt.MatchType)) == {"exact", "alias", "proxy", "model", "missing"}
    assert [s.value for s in gt.ResolutionStep] == list(range(1, 9))
    formulas = typing.get_args(gt.DispersionFormula)
    assert "tabulated n2" not in formulas and "tabulated k" not in formulas and "conrady" in formulas


def test_reject_reasons_have_messages():
    assert set(zt.REJECT_MESSAGES) == set(zt.RejectReason)
    assert not hasattr(zt.RejectReason, "TOROIDAL_ZERNIKE")
    for required in (
        "ZOS_BINARY",
        "ZIP_NO_ZMX",
        "ZIP_INNER",
        "MODE_NSC",
        "UNSUPPORTED_TYPE",
        "UNSUPPORTED_UNIT",
        "UNSUPPORTED_KEYWORD",
        "GLASS_UNRESOLVED",
        "SCBD_FLAGS",
        "NO_SURFACES",
        "TOROIDAL_PARAM",
        "MALFORMED",
    ):
        assert hasattr(zt.RejectReason, required)


def test_reject_messages_match_ac2():
    m = zt.REJECT_MESSAGES
    R = zt.RejectReason
    assert m[R.UNSUPPORTED_TYPE].format(type_name="GRINSUR9", surf=3) == "미지원: TYPE GRINSUR9 (SURF 3)"
    grin = m[R.UNSUPPORTED_TYPE].format(type_name="GRINSUR9", surf=12)
    assert re.fullmatch(r"미지원: TYPE GRINSUR9 \(SURF \d+\)", grin)
    assert m[R.MODE_NSC] == "미지원: MODE NSC"
    assert m[R.ZIP_NO_ZMX] == "미지원: ZIP 컨테이너 (렌즈 ZMX 없음)"
    assert m[R.ZIP_INNER].format(detail="MODE NSC") == "미지원: ZIP 내부 ZMX — MODE NSC"
    assert m[R.ZOS_BINARY] == "미지원: 바이너리 ZOS 계열 컨테이너 (텍스트 ZMX 아님)"
    header_hex = zt.ZOS_BINARY_MAGIC[:4].hex().upper()
    assert header_hex == "EC030000"
    assert m[R.UNKNOWN_BINARY].format(header_hex="DEADBEEF") == "미지원: 이진/알 수 없는 ZMX 형식 (헤더 DEADBEEF)"
    assert m[R.UNSUPPORTED_KEYWORD].format(keyword="FOOO", surf=2) == "미지원: 키워드 FOOO (SURF 2)"
    assert m[R.SCBD_FLAGS].format(surf=4) == "미지원: SCBD 플래그 (SURF 4)"
    assert m[R.NO_SURFACES] == "미지원: SURF 없음"
    assert m[R.GLASS_UNRESOLVED].format(name="ECO550", surf=1) == "유리 미해결: ECO550 (SURF 1)"
    assert m[R.TOROIDAL_PARAM].format(what="Zernike 항", surf=2) == "미지원: TOROIDAL Zernike 항 (SURF 2)"
    assert m[R.TOROIDAL_PARAM].format(what="회전 반경", surf=2) == "미지원: TOROIDAL 회전 반경 (SURF 2)"
    assert m[R.UNSUPPORTED_UNIT].format(unit="IN") == "미지원: UNIT IN"
    assert m[R.MALFORMED].format(line=17) == "미지원: 형식 오류 (줄 17)"


def test_message_punctuation_d17():
    allowed = {"—", "–", "µ"}
    texts = [
        *zt.REJECT_MESSAGES.values(),
        gt.GLASS_RANGE_MESSAGE,
        zt.ZIP_INNER_USED_WARNING,
        zt.MULTI_CONFIG_WARNING,
        zt.PARM_IGNORED_WARNING,
        zt.ZIP_MULTIPLE_INNER_WARNING,
        ea.S_CLAMPED_WARNING,
    ]
    for text in texts:
        for ch in text:
            if ord(ch) < 128 or "가" <= ch <= "힣":  # ASCII or Hangul syllables
                continue
            assert ch in allowed, (text, hex(ord(ch)))
    assert "μ" not in gt.GLASS_RANGE_MESSAGE


def test_warning_templates():
    assert zt.ZIP_INNER_USED_WARNING.format(inner_name="A.ZMX") == "ZIP 내부 ZMX 사용: A.ZMX"
    assert zt.MULTI_CONFIG_WARNING == "다중 구성 파일: 저장된 구성만 사용"
    assert zt.PARM_IGNORED_WARNING.format(i=0, n=3) == "무시: PARM 0 (SURF 3)"
    assert zt.ZIP_MULTIPLE_INNER_WARNING.format(inner="a.ZMX") == "ZIP 내부 ZMX 여러 개: a.ZMX 사용 (첫 번째, 이름순)"


def test_generation_monotonic_documented():
    doc = inspect.getdoc(ea.SessionProtocol.generation)
    assert "strictly increasing" in doc and "open_lens" in doc and "never resets" in doc


def test_error_types():
    e = zt.UnsupportedZmx(zt.RejectReason.MODE_NSC, "미지원: MODE NSC")
    assert e.reason is zt.RejectReason.MODE_NSC and e.surface_index is None and str(e) == "미지원: MODE NSC"
    g = gt.GlassRangeError("N-BK7", 3.0, (0.3, 2.5))
    assert isinstance(g, ValueError)
    assert str(g) == "N-BK7 유효 범위 0.3–2.5 µm 밖: 3.0 µm"


def test_keyword_whitelist_matches_f12():
    f12 = {
        "CURV",
        "DISZ",
        "DIAM",
        "TYPE",
        "HIDE",
        "MIRR",
        "POPS",
        "SLAB",
        "PARM",
        "FIMP",
        "MEMA",
        "FLAP",
        "COAT",
        "COMM",
        "GLAS",
        "SSID",
        "STOP",
        "XDAT",
        "OEMA",
        "CLAP",
        "SQAP",
        "CONI",
        "MAZH",
        "SCBD",
        "OBDC",
        "PPAR",
        "EDGE",
        "VDSZ",
        "PKUP",
        "TOLE",
        "PZUP",
        "VPAR",
        "OBSC",
        "ELAP",
    }
    assert len(f12) == 34
    assert zt.SURFACE_KEYWORDS_ALL == f12 | {"SCAD"}
    groups = [
        zt.SURFACE_KEYWORDS_GEOMETRY,
        zt.SURFACE_KEYWORDS_APERTURE,
        zt.SURFACE_KEYWORDS_STORED_SOLVE,
        zt.SURFACE_KEYWORDS_IGNORED,
    ]
    assert sum(len(g) for g in groups) == len(zt.SURFACE_KEYWORDS_ALL)  # disjoint
    assert zt.LEGACY_BLOCK_TERMINATORS == {"BLNK", "TOL", "MNUM", "MOFF", "CONF"}
    assert not zt.LEGACY_BLOCK_TERMINATORS & zt.SURFACE_KEYWORDS_ALL


def test_constants():
    assert ot.PARABASAL_EPS == (1e-3, 1e-5)
    assert (ot.INTERSECT_TOL_MM, ot.INTERSECT_MAX_ITER) == (1e-12, 30)
    assert zt.ZOS_BINARY_MAGIC == bytes.fromhex("ec030000")
    assert (wt.A2_GRID, wt.A2_NEWTON_MAX_ITER, wt.A2_NEWTON_TOL_MM, wt.A2_FD_STEP_MM) == (128, 8, 1e-9, 1e-4)
    assert (wt.GRID_N_PREVIEW, wt.GRID_N_DEFAULT, wt.GRID_N_MAX) == (256, 512, 2048)
    assert wt.GridSpec().pad == 2
    assert st.GSM_POWER_CUT == 0.999 and wt.ISO11146_WINDOW == 3.0
    assert ea.OUTLINE_SAMPLES == 65 and ea.OUTLINE_SAMPLES % 2 == 1
    assert gt.MODEL_GLASS_WL_RANGE_UM == (0.3, 2.5) and gt.MODEL_GLASS_CATALOG == "MODEL"


def test_glass_record_catalog_after_name():
    names = [f.name for f in dataclasses.fields(gt.GlassRecord)]
    assert names[:3] == ["name", "catalog", "db_path"]
    assert [f.name for f in dataclasses.fields(gt.AliasEntry)] == [
        "name",
        "target_db_path",
        "match_type",
        "provenance",
        "wildcard",
        "molded",
    ]
    assert dataclasses.asdict(FROZEN_VALUE_TYPES[12])["catalog"] == "SCHOTT"


# --- Field and PilotState (D8, F-asm-5/11/13) -----------------------------------------


def _field(**kw):
    base = {
        "u": np.zeros((4, 4), np.complex64),
        "dx": 0.01,
        "dy": 0.01,
        "wl0_um": 0.6328,
        "n": 1.0,
        "s_mm": 0.0,
        "representation": "plane",
        "ref_Q": None,
        "ref_R": None,
        "frame": ot.IDENTITY_FRAME,
    }
    base.update(kw)
    return wt.Field(**base)


def test_field_valid_and_readonly():
    f = _field()
    assert type(f).__dataclass_params__.frozen
    assert not f.u.flags.writeable
    with pytest.raises(ValueError):
        f.u[0, 0] = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        f.s_mm = 1.0  # type: ignore[misc]
    q = _field(representation="sphere_quad", ref_Q=1j * np.eye(2))
    assert q.ref_Q.dtype == np.complex128 and not q.ref_Q.flags.writeable
    _field(representation="sphere_exact", ref_R=(100.0, -50.0))
    _field(representation="pupil_dc", ref_R=(-100.0, -100.0))
    assert math.isclose(f.wl0_mm, 6.328e-4) and math.isclose(f.k0_per_mm, 2 * math.pi / 6.328e-4)
    hash(f)


@pytest.mark.parametrize(
    "kw",
    [
        {"u": np.zeros(4, np.complex64)},
        {"u": np.zeros((4, 4), np.complex128)},
        {"u": [[0j]]},
        {"dx": 0.0},
        {"dy": -1.0},
        {"wl0_um": math.nan},
        {"n": math.inf},
        {"ref_Q": np.eye(2)},
        {"ref_R": (1.0, 1.0)},
        {"representation": "sphere_quad"},
        {"representation": "sphere_quad", "ref_Q": np.eye(3)},
        {"representation": "sphere_quad", "ref_Q": np.eye(2), "ref_R": (1.0, 1.0)},
        {"representation": "sphere_exact"},
        {"representation": "sphere_exact", "ref_R": (1.0, 1.0), "ref_Q": np.eye(2)},
        {"representation": "pupil_dc"},
        {"representation": "bogus"},
    ],
)
def test_field_validation_rejects(kw):
    with pytest.raises(ValueError):
        _field(**kw)


def test_pilot_state_fields_and_readonly():
    assert [f.name for f in dataclasses.fields(wt.PilotState)] == ["Q", "s_mm", "n", "wl0_um", "frame"]
    q = 1j * np.eye(2)
    p = wt.PilotState(q, 0.0, 1.0, 0.6328, ot.IDENTITY_FRAME)
    assert type(p).__dataclass_params__.frozen
    hash(p)
    assert not p.Q.flags.writeable and q.flags.writeable  # stored as a copy
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.s_mm = 1.0  # type: ignore[misc]
    with pytest.raises(ValueError):
        wt.PilotState(np.eye(3), 0.0, 1.0, 0.6328, ot.IDENTITY_FRAME)
    with pytest.raises(ValueError):
        wt.PilotState(q, 0.0, 0.0, 0.6328, ot.IDENTITY_FRAME)


def test_pilot_from_waist_round_trip():
    p = wt.pilot_from_waist((1.0, 0.5), (-20.0, 5.0), 10.0, 1.5, 0.6328, ot.IDENTITY_FRAME)
    zr = tuple(math.pi * w * w * 1.5 / 6.328e-4 for w in (1.0, 0.5))
    assert p.axes_angle_rad == 0.0
    np.testing.assert_allclose(p.s_waist_mm, (-20.0, 5.0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(p.zR_mm, zr, rtol=1e-12)
    expected_q = np.diag([(10.0 + 20.0) / 1.5 + 1j * zr[0] / 1.5, (10.0 - 5.0) / 1.5 + 1j * zr[1] / 1.5])
    np.testing.assert_allclose(p.Q, expected_q)
    assert math.isclose(p.k0_per_mm, 2 * math.pi / 6.328e-4)


def test_pilot_astigmatic_rotated_30deg():
    base = wt.pilot_from_waist((0.02, 0.05), (3.0, -2.0), 1.0, 1.0, 0.6328, ot.IDENTITY_FRAME)
    th = math.radians(30.0)
    r = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    p = wt.PilotState(r @ base.Q @ r.T, 1.0, 1.0, 0.6328, ot.IDENTITY_FRAME)
    assert math.isclose(p.axes_angle_rad, th, rel_tol=1e-12)
    np.testing.assert_allclose(p.s_waist_mm, base.s_waist_mm, rtol=0, atol=1e-12)
    np.testing.assert_allclose(p.zR_mm, base.zR_mm, rtol=1e-12)


def test_pilot_at_waist_uses_imaginary_part():
    base = wt.pilot_from_waist((0.02, 0.05), (1.0, 1.0), 1.0, 1.0, 0.6328, ot.IDENTITY_FRAME)
    th = math.radians(-20.0)
    r = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    p = wt.PilotState(r @ base.Q @ r.T, 1.0, 1.0, 0.6328, ot.IDENTITY_FRAME)
    assert math.isclose(p.axes_angle_rad, th, rel_tol=1e-9)
    np.testing.assert_allclose(p.zR_mm, base.zR_mm, rtol=1e-12)


def test_array_containers_construct():
    f = _field()
    pilot = wt.pilot_from_waist((1.0, 1.0), (0.0, 0.0), 0.0, 1.0, 0.6328, ot.IDENTITY_FRAME)
    r = wt.PropResult(f, pilot, warnings=(("nyquist", "Nyquist 위반"),))
    assert r.extras == {} and r.diagnostics == {}
    ot.RayBundle(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), 0.5876)
    st.Mask(np.ones((4, 4)), 0.01, 0.01)
    st.LedPatch((0.0, 0.0), 1.0, np.eye(2))
    ea.BeamEnvelope(np.zeros(512), np.ones(512), np.ones(512))


# --- Protocol signatures (plan §3.1) ------------------------------------------------


def _params(proto, method="__call__"):
    sig = inspect.signature(getattr(proto, method))
    return [(p.name, p.kind, p.default) for p in sig.parameters.values() if p.name != "self"]


E = inspect.Parameter.empty
PK = inspect.Parameter.POSITIONAL_OR_KEYWORD
KO = inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize(
    "proto, method, expected",
    [
        (wt.Propagator, "__call__", [("field", PK, E), ("pilot", PK, E), ("ds", PK, E), ("medium", PK, E)]),
        (zt.LoadZmxFn, "__call__", [("path", PK, E), ("glass", KO, None)]),
        (zt.HeaderParseFn, "__call__", [("doc", PK, E)]),
        (zt.SurfaceKindParseFn, "__call__", [("block", PK, E)]),
        (zt.CommonSurfaceParseFn, "__call__", [("block", PK, E)]),
        (zt.DecenterParseFn, "__call__", [("block", PK, E)]),
        (zt.CoordbrkDecenterFn, "__call__", [("geometry", PK, E)]),
        (ot.SagFn, "__call__", [("surface", PK, E), ("x", PK, E), ("y", PK, E)]),
        (
            ot.ParaxialElementFn,
            "__call__",
            [("surface", PK, E), ("pos_local", PK, E), ("dir_local", PK, E), ("n", PK, E)],
        ),
        (ot.SurfaceFramesFn, "__call__", [("system", PK, E)]),
        (
            ot.ApertureMaskFn,
            "__call__",
            [("surface", PK, E), ("x", PK, E), ("y", PK, E), ("dx", PK, E), ("dy", PK, E), ("supersample", PK, 4)],
        ),
        (ot.TraceFn, "__call__", [("system", PK, E), ("rays", PK, E), ("glass", PK, E), ("start_surface", KO, 1)]),
        (
            ot.AimChiefRayFn,
            "__call__",
            [
                ("system", PK, E),
                ("obj_point_mm", PK, E),
                ("wl_um", PK, E),
                ("glass", PK, E),
                ("target_local", KO, (0.0, 0.0)),
            ],
        ),
        (ot.ElementMatricesFn, "__call__", [("system", PK, E), ("wl_um", PK, E), ("glass", PK, E), ("axis", PK, E)]),
        (ot.CardinalPointsFn, "__call__", [("system", PK, E), ("wl_um", PK, E), ("glass", PK, E), ("axis", PK, "y")]),
        (ot.ConjugateFn, "__call__", [("system", PK, E), ("wl_um", PK, E), ("glass", PK, E), ("s_obj_mm", PK, E)]),
        (
            ot.ParabasalMatricesFn,
            "__call__",
            [("system", PK, E), ("chief", PK, E), ("wl_um", PK, E), ("glass", PK, E), ("eps", PK, (1e-3, 1e-5))],
        ),
        (ot.PropagateQFn, "__call__", [("Q", PK, E), ("M4", PK, E)]),
        (ot.ParaxialAbcdFn, "__call__", [("surface", PK, E)]),
        (ot.ToReducedFn, "__call__", [("M", PK, E), ("n_in", PK, E), ("n_out", PK, E)]),
        (wt.ParaxialOperatorFn, "__call__", [("surface", PK, E)]),
        (ea.SessionPanel, "set_session", [("session", PK, E)]),
        (ea.SPanel, "set_current_s", [("s_mm", PK, E)]),
        (ea.PanelFactory, "__call__", [("parent", PK, None)]),
        (gt.ModelGlassFn, "__call__", [("nd", PK, E), ("vd", PK, E)]),
        (gt.IndexFormulaFn, "__call__", [("record", PK, E), ("wl_um", PK, E)]),
        (wt.WavePipeline, "build_cache", [("cancel", PK, None), ("preview", PK, False)]),
        (wt.SecondMomentRadiusFn, "__call__", [("field", PK, E), ("iso11146_window", KO, 3.0)]),
        (st.GsmModesFn, "__call__", [("laser", PK, E), ("power_cut", PK, 0.999)]),
        (
            st.LedSectionFn,
            "__call__",
            [
                ("system", PK, E),
                ("glass", PK, E),
                ("led", PK, E),
                ("s_mm", PK, E),
                ("grid", PK, E),
                ("patches", PK, (3, 3)),
                ("s_end_mm", KO, None),  # v1.14
            ],
        ),
        (
            st.ImageMaskFn,
            "__call__",
            [
                ("system", PK, E),
                ("glass", PK, E),
                ("source", PK, E),
                ("mask", PK, E),
                ("out_s_mm", PK, E),
                ("grid", PK, E),
                ("cancel", PK, E),
                ("n_points", KO, None),
            ],
        ),  # v1.9 C4
        (
            st.LedSectionIterFn,
            "__call__",  # v1.9 C5
            [
                ("system", PK, E),
                ("glass", PK, E),
                ("led", PK, E),
                ("s_mm", PK, E),
                ("grid", PK, E),
                ("patches", PK, (3, 3)),
                ("cancel", KO, None),
                ("s_end_mm", KO, None),  # v1.14
            ],
        ),
        (st.GratingMaskFn, "__call__", [("freq_lpmm", PK, E), ("n_periods", PK, E), ("profile", PK, E)]),
        (st.LoadMaskFn, "__call__", [("path", PK, E), ("width_mm", PK, E)]),
        (
            ea.WavePipelineFactory,
            "__call__",
            [
                ("system", PK, E),
                ("glass", PK, E),
                ("source", PK, E),
                ("grid", PK, E),
                ("surface_model", PK, "ray"),
                ("input_field", KO, None),
            ],
        ),  # v1.9 C1
        (wt.InputFieldPipeline, "input_plane", [("preview", PK, False)]),  # v1.9 C1
        (wt.ReplayableFieldCache, "replay", [("field_in", PK, E), ("out_s_mm", PK, E)]),  # v1.9 C2
        (ea.LensIndex, "search", [("term", PK, E), ("limit", PK, 50)]),
        (ea.OpenLensIndexFn, "__call__", [("data_root", PK, E)]),
        (ea.SessionProtocol, "section_at", [("s_mm", PK, E), ("tier", KO, "auto")]),
        (ea.SessionProtocol, "cancel", [("generation", PK, None), ("kind", PK, None)]),  # v1.12 kind-scoped
        (wt.FieldCache, "at", [("s_mm", PK, E), ("cancel", KO, None)]),  # v1.12 per-query cancel
        (wt.FieldCache, "warnings_at", [("s_mm", PK, E), ("cancel", KO, None)]),  # v1.12
        (
            ea.SessionProtocol,
            "side_view",
            [("n_rays", PK, 11), ("fields", KO, ((0.0, 0.0),)), ("fan", KO, "meridional"), ("plane", KO, "yz")],
        ),
    ],
    ids=lambda v: getattr(v, "__name__", None) if isinstance(v, type) else None,
)
def test_protocol_signatures(proto, method, expected):
    assert _params(proto, method) == expected


def test_build_system_signature():
    sig = inspect.signature(zt.build_system)
    params = {p.name: (p.kind, p.default) for p in sig.parameters.values()}
    assert params == {
        "surfaces": (PK, E),
        "name": (KO, "synthetic"),
        "note": (KO, ""),
        "wavelengths_um": (KO, (0.5875618,)),
        "primary_wl_index": (KO, 0),
        "stop_index": (KO, None),
        "enpd_mm": (KO, None),
        "gcat": (KO, ()),
        "vers": (KO, None),
        "source_path": (KO, Path("<synthetic>")),
        "encoding": (KO, "synthetic"),
    }


def test_surface_operator_factory_has_jacobian_seed():
    params = {n: (k, d) for n, k, d in _params(wt.SurfaceOperatorFactory)}
    assert params["jacobian_seed"] == (KO, None)
    assert params["n_rays"] == (KO, None)  # v1.7: ray grid by tier


def test_field_cache_methods():
    for name in ("medium_mask", "ideal_at"):
        assert [p[0] for p in _params(wt.FieldCache, name)] == ["s_mm"]
    assert [p[0] for p in _params(wt.FieldCache, "at")] == ["s_mm", "cancel"]  # v1.12


def test_field_and_source_fields():
    assert [f.name for f in dataclasses.fields(wt.Field)] == [
        "u",
        "dx",
        "dy",
        "wl0_um",
        "n",
        "s_mm",
        "representation",
        "ref_Q",
        "ref_R",
        "frame",
    ]
    assert [f.name for f in dataclasses.fields(wt.PropResult)][:3] == ["field", "pilot", "extras"]
    assert [f.name for f in dataclasses.fields(st.LaserSource)] == ["wl_um", "w0_mm", "waist_s_mm", "m2"]


def test_side_view_data_fields():
    names = {f.name for f in dataclasses.fields(ea.SideViewData)}
    assert {
        "gap_media",
        "element_polygons",
        "plane",
        "ray_sh",
        "envelope",
        "ray_field",
        "ray_fail_surface",
        "ray_fail_reason",
        "generation",
    } <= names
    assert {f.name for f in dataclasses.fields(ea.SurfaceOutline)} == {
        "index",
        "points",
        "points_sh",
        "semi_diameter_mm",
    }
    assert [f.name for f in dataclasses.fields(ea.BeamEnvelope)] == ["s_mm", "w_x_mm", "w_y_mm"]


def test_session_protocol_surface():
    expected = {
        "system",
        "source",
        "generation",
        "open_lens",
        "set_system",
        "zmx_defaults",
        "set_source",
        "set_object_distance",
        "set_grid",
        "set_surface_model",
        "set_s_end",  # v1.14
        "rebuild_cache",
        "cache_status",
        "s_range",
        "section_at",
        "side_view",
        "lens_data",
        "paraxial",
        "start_led_section",
        "start_mask_imaging",
        "cancel",
        "close",
    }
    members = {n for n in vars(ea.SessionProtocol) if not n.startswith("_")}
    assert members == expected


def test_runtime_checkable_propagator():
    class Dummy:
        def __call__(self, field, pilot, ds, medium):
            return None

    assert isinstance(Dummy(), wt.Propagator)


def test_entrypoints():
    required = {
        "load_zmx",
        "default_glass_provider",
        "trace",
        "aim_chief_ray",
        "surface_frames",
        "aperture_mask",
        "element_matrices",
        "element_matrices_e1",
        "cardinal_points",
        "conjugate",
        "parabasal_matrices",
        "propagate_Q",
        "second_moment_radius",
        "gsm_modes",
        "led_section",
        "image_mask",
        "grating_mask",
        "load_mask",
        "wave_pipeline",
        "session",
        "lens_index",
        "mondal_to_reduced",
        "paraxial_element.abcd",
        "paraxial_element.deflect",
        "paraxial_element.operator",
        *(f"zmx.surface.{k}" for k in zt.ZMX_SURFACE_KINDS),
        "zmx.parse_header",
        "zmx.parse_common",
        *(f"gui.{name}" for name in typing.get_args(ea.PanelName)),
        "gui.main_window",
        *(f"sag.{k}" for k in typing.get_args(zt.SurfaceKind)),
        *(f"propagator.{p}" for p in ("asm", "fresnel1", "fresnel2", "debye", "concentric", "pop4")),
        *(f"surface_op.{m}" for m in typing.get_args(wt.SurfaceModel)),
    }
    assert required <= set(ea.ENTRYPOINTS)
    for target in ea.ENTRYPOINTS.values():
        assert re.fullmatch(r"optray(\.[a-z0-9_]+)+:[A-Za-z_][A-Za-z0-9_]*", target), target
        assert not target.startswith("optray.contracts")


def test_registry_pinned_names():
    e = ea.ENTRYPOINTS
    assert e["element_matrices"] == "optray.paraxial.reduced:element_matrices"
    assert e["element_matrices_e1"] == "optray.paraxial.mondal:element_matrices"
    assert e["mondal_to_reduced"] == "optray.paraxial.mondal:to_reduced"
    assert e["zmx.parse_common"] == "optray.zmx.surfaces.standard:parse_common"
    assert e["zmx.surface.COORDBRK"] == "optray.zmx.surfaces.coordbrk_scbd:parse_kind"
    for part in ("abcd", "deflect", "operator"):
        assert e[f"paraxial_element.{part}"] == f"optray.optics.paraxial_element:{part}"


def test_panel_protocols():
    assert set(ea.S_PANELS) <= set(typing.get_args(ea.PanelName))
    assert len(typing.get_args(ea.PanelName)) == 7

    class Sig:
        def connect(self, slot):
            return None

        def emit(self, *args):
            return None

    class Panel:
        current_s_changed = Sig()

        def __init__(self):
            self._s = 0.0

        def set_session(self, session):
            return None

        @property
        def current_s(self):
            return self._s

        def set_current_s(self, s_mm):
            self._s = s_mm

    class Plain:
        def set_session(self, session):
            return None

    assert isinstance(Panel(), ea.SPanel) and isinstance(Panel(), ea.SessionPanel)
    assert isinstance(Plain(), ea.SessionPanel) and not isinstance(Plain(), ea.SPanel)


def test_progress_update_reports_the_computed_s_with_a_none_default():
    # v1.13 (I6 re-verify N1): the s a job actually computes (after the session's clamp); None by default
    names = [f.name for f in dataclasses.fields(ea.ProgressUpdate)]
    assert names[-1] == "s_mm" and names.index("warnings") == len(names) - 2
    update = ea.ProgressUpdate("led", 1, 0.0, 0, 1, None, 1.0, 1.0, True, False)
    assert update.s_mm is None


def test_set_s_end_takes_an_optional_end():
    # v1.14 (W7 plan audit M-1): None restores the automatic, finite end
    assert [p[0] for p in _params(ea.SessionProtocol, "set_s_end")] == ["s_end_mm"]
    assert "None" in str(inspect.signature(ea.SessionProtocol.set_s_end).parameters["s_end_mm"].annotation)
