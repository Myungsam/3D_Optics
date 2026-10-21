"""Contract v0 smoke tests: imports, hashability, enum completeness, plan §3.1 signatures."""

import dataclasses
import importlib
import inspect
import math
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


def test_every_module_cites_plan():
    for name in MODULES[1:]:
        doc = importlib.import_module(name).__doc__
        assert doc and "§" in doc, name


# --- hashable value types --------------------------------------------------------


def _surface(index=1, **kw):
    base = dict(
        index=index,
        kind="STANDARD",
        curv=0.0,
        conic=0.0,
        parm=(),
        xdat=(),
        thickness=5.0,
        glass_name=None,
        is_mirror=False,
        model_glass=None,
        semi_diameter=5.0,
        semi_diameter_auto=False,
        apertures=(zt.Aperture("circ", 0.0, 5.0, 5.0, 0.0, 0.0, False),),
        before=zt.Decenter(0.0, 1.0, 0.0, 0.0, 0.0, 0),
        after=None,
        is_stop=False,
    )
    base.update(kw)
    return zt.Surface(**base)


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


FROZEN_VALUE_TYPES = [
    zt.DecodedText("x", "ascii"),
    zt.Token("CURV", ("0.1",), 3, True),
    zt.SurfaceBlock(1, (zt.Token("CURV", ("0.1",), 3, True),), 2),
    zt.ZmxDocument((), (), (), False),
    zt.Decenter(0, 0, 0, 0, 0, 0),
    zt.Aperture("rect", 0, 1, 2, 0, 0, True),
    _surface(),
    _system(),
    zt.LoadResult(True, _system(), "ok"),
    gt.GlassRecord("N-BK7", "specs/schott/optical/N-BK7.yml", "formula 2", (1.0,), (0.3, 2.5)),
    gt.GlassResolution("N-BK7", "exact", gt.ResolutionStep.CATALOG_EXACT, None, "p"),
    ot.IDENTITY_FRAME,
    ot.Cardinal(1, 1, 1, 0, 0, "y", 0.5876),
    wt.Medium(1.5, "N-BK7"),
    wt.GridSpec(),
    st.Spectrum(0.53, 0.03),
    st.LaserSource(1.03, (2.5, 2.5), -20.0, (1.2, 1.2)),
    st.LedSource((1, 1), st.Spectrum(0.53, 0.03), "lambertian", 1.0, 60.0, "kohler", 100.0),
    st.PlaneWaveSource(0.532, 85.0),
    st.PointSource(0.5876, (0.0, 10.0), 100.0, 0.05),
    st.Mode(0, 1, 0.5, (1.0, 1.0)),
    ea.CacheStatus(1, "ready"),
    ea.SourceDefaults(0.5876, math.inf, 22.86),
    ea.LensDataRow(1, "STANDARD", 25.8, 5.3, "N-BK7", "exact", 1.5168, 12.7, 0.0, True),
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


def test_pilot_state_frozen_identity_hash():
    p = wt.PilotState(np.eye(2, dtype=complex), 0.0, (1.0, 1.0), ot.IDENTITY_FRAME)
    assert type(p).__dataclass_params__.frozen
    hash(p)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.s_waist_mm = 1.0  # type: ignore[misc]


def test_array_containers_construct():
    frame = ot.IDENTITY_FRAME
    f = wt.Field(np.zeros((4, 4), np.complex64), 0.01, 0.01, 0.6328, 1.0, 0.0, "plane", None, None, frame)
    pilot = wt.PilotState(np.eye(2, dtype=complex), 0.0, (1.0, 1.0), frame)
    r = wt.PropResult(f, pilot)
    assert r.extras == {} and r.diagnostics == {} and r.warnings == ()
    ot.RayBundle(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), 0.5876)
    st.Mask(np.ones((4, 4)), 0.01, 0.01)
    st.LedPatch((0.0, 0.0), 1.0, np.eye(2))


# --- enum / literal completeness --------------------------------------------------


def test_surface_kinds():
    assert set(typing.get_args(zt.SurfaceKind)) == {
        "STANDARD", "EVENASPH", "ODDASPHE", "COORDBRK", "TOROIDAL", "PARAXIAL",
    }
    assert set(zt.ZMX_SURFACE_KINDS) | set(zt.INTERNAL_SURFACE_KINDS) == set(typing.get_args(zt.SurfaceKind))
    assert "PARAXIAL" not in zt.ZMX_SURFACE_KINDS
    assert zt.MIRROR_GLASS == "MIRROR"


def test_representation_and_wave_literals():
    assert set(typing.get_args(wt.Representation)) == {"plane", "sphere_exact", "sphere_quad", "pupil_dc"}
    assert set(typing.get_args(wt.SurfaceModel)) == {"ray", "hybrid", "thin"}
    assert set(typing.get_args(wt.PopCase)) == {"in_in", "in_out", "out_in", "out_out"}


def test_match_type_and_resolution_steps():
    assert set(typing.get_args(gt.MatchType)) == {"exact", "alias", "proxy", "model", "missing"}
    assert [s.value for s in gt.ResolutionStep] == list(range(1, 9))


def test_reject_reasons_have_messages():
    assert set(zt.REJECT_MESSAGES) == set(zt.RejectReason)
    for required in ("ZOS_BINARY", "ZIP_NO_ZMX", "ZIP_INNER", "MODE_NSC", "UNSUPPORTED_TYPE",
                     "UNSUPPORTED_KEYWORD", "GLASS_UNRESOLVED", "SCBD_FLAGS", "NO_SURFACES"):
        assert hasattr(zt.RejectReason, required)


def test_reject_messages_match_ac2():
    m = zt.REJECT_MESSAGES
    R = zt.RejectReason
    assert m[R.UNSUPPORTED_TYPE].format(type_name="GRINSUR9", surf=3) == "미지원: TYPE GRINSUR9 (SURF 3)"
    assert m[R.MODE_NSC] == "미지원: MODE NSC"
    assert m[R.ZIP_NO_ZMX] == "미지원: ZIP 컨테이너 (렌즈 ZMX 없음)"
    assert m[R.ZIP_INNER].format(detail="MODE NSC") == "미지원: ZIP 내부 ZMX — MODE NSC"
    assert m[R.ZOS_BINARY] == "미지원: 바이너리 ZOS 계열 컨테이너 (텍스트 ZMX 아님)"
    assert m[R.UNKNOWN_BINARY].format(header_hex="deadbeef") == "미지원: 이진/알 수 없는 ZMX 형식 (헤더 deadbeef)"
    assert m[R.UNSUPPORTED_KEYWORD].format(keyword="FOOO", surf=2) == "미지원: 키워드 FOOO (SURF 2)"
    assert m[R.SCBD_FLAGS].format(surf=4) == "미지원: SCBD 플래그 (SURF 4)"
    assert m[R.NO_SURFACES] == "미지원: SURF 없음"
    assert m[R.GLASS_UNRESOLVED].format(name="ECO550", surf=1) == "유리 미해결: ECO550 (SURF 1)"


def test_error_types():
    e = zt.UnsupportedZmx(zt.RejectReason.MODE_NSC, "미지원: MODE NSC")
    assert e.reason is zt.RejectReason.MODE_NSC and e.surface_index is None and str(e) == "미지원: MODE NSC"
    g = gt.GlassRangeError("N-BK7", 3.0, (0.3, 2.5))
    assert isinstance(g, ValueError)
    assert str(g) == "N-BK7 유효 범위 0.3–2.5 µm 밖: 3.0 µm"


def test_keyword_whitelist_matches_f12():
    f12 = {
        "CURV", "DISZ", "DIAM", "TYPE", "HIDE", "MIRR", "POPS", "SLAB", "PARM", "FIMP", "MEMA", "FLAP",
        "COAT", "COMM", "GLAS", "SSID", "STOP", "XDAT", "OEMA", "CLAP", "SQAP", "CONI", "MAZH", "SCBD",
        "OBDC", "PPAR", "EDGE", "VDSZ", "PKUP", "TOLE", "PZUP", "VPAR", "OBSC", "ELAP",
    }
    assert len(f12) == 34
    assert zt.SURFACE_KEYWORDS_ALL == f12 | {"SCAD"}
    groups = [zt.SURFACE_KEYWORDS_GEOMETRY, zt.SURFACE_KEYWORDS_APERTURE,
              zt.SURFACE_KEYWORDS_STORED_SOLVE, zt.SURFACE_KEYWORDS_IGNORED]
    assert sum(len(g) for g in groups) == len(zt.SURFACE_KEYWORDS_ALL)  # disjoint
    assert zt.LEGACY_BLOCK_TERMINATORS == {"BLNK", "TOL", "TOLE", "MNUM", "MOFF", "CONF"}


def test_constants():
    assert ot.PARABASAL_EPS == (1e-3, 1e-5)
    assert zt.ZOS_BINARY_MAGIC == bytes.fromhex("ec030000")
    assert (wt.A2_GRID, wt.A2_NEWTON_MAX_ITER, wt.A2_NEWTON_TOL_MM, wt.A2_FD_STEP_MM) == (128, 8, 1e-9, 1e-4)
    assert (wt.GRID_N_PREVIEW, wt.GRID_N_DEFAULT, wt.GRID_N_MAX) == (256, 512, 2048)
    assert st.GSM_POWER_CUT == 0.999 and wt.ISO11146_WINDOW == 3.0


def test_build_system_is_stub():
    with pytest.raises(NotImplementedError):
        zt.build_system([_surface()])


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
        (zt.LoadZmxFn, "__call__", [("path", PK, E)]),
        (ot.SurfaceFramesFn, "__call__", [("system", PK, E)]),
        (ot.ApertureMaskFn, "__call__",
         [("surface", PK, E), ("x", PK, E), ("y", PK, E), ("dx", PK, E), ("dy", PK, E), ("supersample", PK, 4)]),
        (ot.TraceFn, "__call__", [("system", PK, E), ("rays", PK, E), ("glass", PK, E), ("start_surface", KO, 1)]),
        (ot.AimChiefRayFn, "__call__",
         [("system", PK, E), ("obj_point_mm", PK, E), ("wl_um", PK, E), ("glass", PK, E)]),
        (ot.ElementMatricesFn, "__call__", [("system", PK, E), ("wl_um", PK, E), ("glass", PK, E), ("axis", PK, E)]),
        (ot.CardinalPointsFn, "__call__",
         [("system", PK, E), ("wl_um", PK, E), ("glass", PK, E), ("axis", PK, "y")]),
        (ot.ConjugateFn, "__call__", [("system", PK, E), ("wl_um", PK, E), ("glass", PK, E), ("s_obj_mm", PK, E)]),
        (ot.ParabasalMatricesFn, "__call__",
         [("system", PK, E), ("chief", PK, E), ("wl_um", PK, E), ("glass", PK, E), ("eps", PK, (1e-3, 1e-5))]),
        (ot.PropagateQFn, "__call__", [("Q", PK, E), ("M4", PK, E)]),
        (wt.WavePipeline, "build_cache", [("cancel", PK, None), ("preview", PK, False)]),
        (wt.SecondMomentRadiusFn, "__call__", [("field", PK, E), ("iso11146_window", KO, 3.0)]),
        (st.GsmModesFn, "__call__", [("laser", PK, E), ("power_cut", PK, 0.999)]),
        (st.LedSectionFn, "__call__",
         [("system", PK, E), ("glass", PK, E), ("led", PK, E), ("s_mm", PK, E), ("grid", PK, E),
          ("patches", PK, (3, 3))]),
        (st.ImageMaskFn, "__call__",
         [("system", PK, E), ("glass", PK, E), ("source", PK, E), ("mask", PK, E), ("out_s_mm", PK, E),
          ("grid", PK, E), ("cancel", PK, E)]),
        (st.GratingMaskFn, "__call__", [("freq_lpmm", PK, E), ("n_periods", PK, E), ("profile", PK, E)]),
        (ea.WavePipelineFactory, "__call__",
         [("system", PK, E), ("glass", PK, E), ("source", PK, E), ("grid", PK, E), ("surface_model", PK, "ray")]),
    ],
    ids=lambda v: getattr(v, "__name__", None) if isinstance(v, type) else None,
)
def test_protocol_signatures(proto, method, expected):
    assert _params(proto, method) == expected


def test_surface_operator_factory_has_jacobian_seed():
    params = dict((n, (k, d)) for n, k, d in _params(wt.SurfaceOperatorFactory))
    assert params["jacobian_seed"] == (KO, None)
    assert params["n_rays"] == (KO, 128)


def test_field_cache_methods():
    for name in ("at", "medium_mask", "ideal_at"):
        assert [p[0] for p in _params(wt.FieldCache, name)] == ["s_mm"]


def test_field_and_pilot_fields():
    assert [f.name for f in dataclasses.fields(wt.Field)] == [
        "u", "dx", "dy", "wl0_um", "n", "s_mm", "representation", "ref_Q", "ref_R", "frame",
    ]
    assert [f.name for f in dataclasses.fields(wt.PilotState)] == ["Q", "s_waist_mm", "zR_mm", "frame"]
    assert [f.name for f in dataclasses.fields(wt.PropResult)][:3] == ["field", "pilot", "extras"]
    assert [f.name for f in dataclasses.fields(st.LaserSource)] == ["wl_um", "w0_mm", "waist_s_mm", "m2"]


def test_session_protocol_surface():
    expected = {
        "system", "source", "generation", "open_lens", "set_system", "zmx_defaults", "set_source",
        "set_object_distance", "set_grid", "set_surface_model", "rebuild_cache", "cache_status",
        "s_range", "section_at", "side_view", "lens_data", "paraxial", "start_led_section",
        "start_mask_imaging", "cancel", "close",
    }
    members = {n for n in vars(ea.SessionProtocol) if not n.startswith("_")}
    assert members == expected


def test_runtime_checkable_propagator():
    class Dummy:
        def __call__(self, field, pilot, ds, medium):
            return None

    assert isinstance(Dummy(), wt.Propagator)
