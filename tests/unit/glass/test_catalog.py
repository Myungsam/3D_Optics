import pytest

from optray.contracts.glass_types import (
    AliasEntry,
    GlassProvider,
    GlassRangeError,
    GlassRecord,
    ResolutionStep,
)
from optray.contracts.zmx_types import build_system, make_surface


def rec(name, catalog, n0=1.5, wl=(0.3, 2.5), birefringent=False, db_path=None):
    return GlassRecord(
        name=name,
        catalog=catalog,
        db_path=db_path or f"specs/{catalog.lower()}/optical/{name}.yml",
        formula="conrady",
        coefficients=(n0, 0.0, 0.0),
        wl_range_um=wl,
        birefringent=birefringent,
    )


RECORDS = [
    rec("N-BK7", "SCHOTT", 1.5168),
    rec("N-BK7", "OHARA", 1.5100),
    rec("D-ZK3", "CDGM", 1.58),
    rec("D-ZK3M", "CDGM", 1.59),
    rec("SIO2", "MAIN", 1.458, db_path="main/SiO2/nk/Malitson.yml"),
    rec("CAF2", "MAIN", 1.43, db_path="main/CaF2/nk/Malitson.yml"),
    rec("CaCO3-e", "CRYSTRAN", 1.48, birefringent=True),
    rec("CaCO3-o", "CRYSTRAN", 1.66, birefringent=True),
    rec("LaF3-e", "CRYSTRAN", 1.60, birefringent=True),
    rec("MgF2-Dodge-e", "MAIN", 1.39, birefringent=True),
    rec("QUARTZ-O", "CRYSTRAN", 1.544, birefringent=True, db_path="specs/crystran/quartz-o.yml"),
    rec("H-LAK54", "CDGM", 1.65),
    rec("N-BAF10", "SCHOTT", 1.67, wl=(0.35, 2.5)),
]
SUPPLEMENT = [rec("ECO550", "SUPPLEMENT", 1.49, db_path="supplement/ECO550")]
ALIASES = [
    AliasEntry("F_SILICA", "main/SiO2/nk/Malitson.yml", "alias", "Malitson", False),
    AliasEntry("C79-80", "main/SiO2/nk/Malitson.yml", "proxy", "Corning 7980 absent", False),
    AliasEntry("QUARTZ", "specs/crystran/quartz-o.yml", "alias", "ordinary", False),
    AliasEntry("QUARTZ-E", "specs/crystran/quartz-o.yml", "proxy", "ordinary", False),
    AliasEntry("GHOST", "main/NOPE.yml", "alias", "target missing", False),
    AliasEntry("*_MOLD", "", "proxy", "molded -> base", True, molded=True),
    AliasEntry("D-*M", "", "proxy", "molded -> base", True, molded=True),
]


def make():
    from optray.glass.catalog import GlassCatalog

    return GlassCatalog(lambda: RECORDS, ALIASES, supplement=SUPPLEMENT)


def test_is_glass_provider():
    assert isinstance(make(), GlassProvider)


def test_loader_is_lazy_and_called_once():
    from optray.glass.catalog import GlassCatalog

    calls = []
    cat = GlassCatalog(lambda: calls.append(1) or RECORDS)
    assert calls == []
    cat.resolve("N-BK7")
    cat.resolve("N-BK7")
    assert calls == [1]


def test_step1_mirror():
    r = make().resolve("MIRROR")
    assert (r.step, r.match_type, r.record) == (ResolutionStep.MIRROR, "exact", None)


def test_mirror_index_raises_value_error():
    cat = make()
    with pytest.raises(ValueError):
        cat.index(cat.resolve("MIRROR"), 0.5876)


def test_step2_blank_model():
    r = make().resolve("___BLANK", glas_fields=["___BLANK", "1", "0", "1.7", "35"])
    assert r.step == ResolutionStep.BLANK_MODEL
    assert r.match_type == "model"
    assert r.model_nd_vd == (1.7, 35.0)
    assert r.record.formula == "conrady"
    assert any("모델 유리" in w for w in r.warnings)


def test_step2_blank_without_nd_is_missing():
    cat = make()
    assert cat.resolve("___BLANK", glas_fields=["___BLANK", "1", "0", "0", "0"]).match_type == "missing"
    assert cat.resolve("___BLANK").match_type == "missing"


def test_step3_exact_alias():
    r = make().resolve("F_SILICA")
    assert (r.step, r.match_type) == (ResolutionStep.EXACT_ALIAS, "alias")
    assert r.record.db_path == "main/SiO2/nk/Malitson.yml"
    assert "Malitson" in r.provenance
    assert r.warnings == ()


def test_step3_proxy_alias_warns_once():
    r = make().resolve("C79-80")
    assert r.match_type == "proxy"
    assert len(r.warnings) == 1


def test_step3_alias_with_missing_target_falls_through():
    r = make().resolve("GHOST")
    assert r.step == ResolutionStep.UNRESOLVED


def test_birefringent_quartz_ordinary_only():
    r = make().resolve("QUARTZ")
    assert r.match_type == "alias"
    assert r.ordinary_only
    assert "복굴절: o만" in r.warnings
    e = make().resolve("QUARTZ-E")
    assert "이상광 무시" in e.warnings


@pytest.mark.parametrize("name", ["CaCO3-e", "LaF3-e", "MgF2-Dodge-e"])
def test_extraordinary_record_only_by_exact_db_name(name):
    cat = make()
    for variant in (name.upper(), name.lower(), name.replace("-e", "_e")):
        r = cat.resolve(variant)
        assert r.record is None, variant  # never auto-selected by step 4
    r = cat.resolve(name)
    assert r.record.name == name
    assert r.match_type == "exact" and r.step == ResolutionStep.CATALOG_EXACT
    assert not r.ordinary_only
    assert "복굴절: o만" not in r.warnings
    assert any("이상광(e)" in w for w in r.warnings)


def test_ordinary_sibling_of_extraordinary_still_resolves():
    r = make().resolve("CaCO3-o")
    assert r.record.name == "CaCO3-o" and r.ordinary_only


def test_quartz_e_alias_is_proxy_with_ordinary_warnings():
    r = make().resolve("QUARTZ-E")
    assert r.match_type == "proxy"
    assert "이상광 무시" in r.warnings and "복굴절: o만" in r.warnings


def test_wildcard_base_resolves_by_name_not_path():
    from optray.glass.catalog import GlassCatalog

    # target_db_path is ignored for wildcard rows: even a bogus value resolves the base by name
    aliases = [AliasEntry("*_MOLD", "{base}.yml", "proxy", "molded -> base", True, molded=True)]
    r = GlassCatalog(lambda: RECORDS, aliases).resolve("D-ZK3_MOLD")
    assert r.step == ResolutionStep.SUFFIX_ALIAS and r.record.name == "D-ZK3"


def test_step4_catalog_exact_follows_gcat_order():
    cat = make()
    assert cat.resolve("N-BK7", gcat=["OHARA", "SCHOTT"]).record.catalog == "OHARA"
    assert cat.resolve("N-BK7", gcat=["SCHOTT", "OHARA"]).record.catalog == "SCHOTT"


def test_step4_falls_back_to_whole_catalog_and_is_case_insensitive():
    r = make().resolve("n-bk7", gcat=["HOYA"])
    assert r.step == ResolutionStep.CATALOG_EXACT
    assert r.match_type == "exact"
    assert r.record.catalog == "OHARA"  # deterministic: sorted catalog name


def test_exact_beats_wildcard_d_zk3m():
    r = make().resolve("D-ZK3M")
    assert r.step == ResolutionStep.CATALOG_EXACT
    assert r.record.name == "D-ZK3M"
    assert not r.molded


def test_step5_supplement_exact():
    r = make().resolve("ECO550")
    assert r.step == ResolutionStep.SUPPLEMENT
    assert r.match_type == "exact"
    assert "supplement" in r.provenance


def test_catalog_beats_supplement():
    from optray.glass.catalog import GlassCatalog

    cat = GlassCatalog(lambda: RECORDS, supplement=[rec("N-BK7", "SUPPLEMENT", 9.0, db_path="s/x")])
    assert cat.resolve("N-BK7").step == ResolutionStep.CATALOG_EXACT


def test_step3_alias_may_target_a_supplement_record():
    from optray.glass.catalog import GlassCatalog

    alias = AliasEntry("ECO550_E", "supplement/ECO550", "proxy", "ECO550 variant", False)
    cat = GlassCatalog(lambda: RECORDS, [alias], supplement=SUPPLEMENT)
    r = cat.resolve("ECO550_E")
    assert (r.step, r.match_type, r.record) == (ResolutionStep.EXACT_ALIAS, "proxy", SUPPLEMENT[0])
    assert r.warnings == ("대체 재료(proxy): ECO550_E → ECO550",)
    assert cat.resolve("supplement/ECO550").match_type == "missing"  # db_path is not a name
    # by_name is unchanged: the supplement record is still found by name at step 5, not step 4
    assert cat.resolve("ECO550").step == ResolutionStep.SUPPLEMENT
    assert cat.resolve("N-BK7").step == ResolutionStep.CATALOG_EXACT
    # a catalog record keeps its db_path slot (setdefault): parts records win a path clash
    clash = rec("ECO550", "SUPPLEMENT", 9.0, db_path=RECORDS[0].db_path)
    cat = GlassCatalog(lambda: RECORDS, [AliasEntry("X1", RECORDS[0].db_path, "alias", "p", False)], supplement=[clash])
    assert cat.resolve("X1").record == RECORDS[0]


def test_step6_suffix_mold_to_base():
    r = make().resolve("H-LAK54_MOLD")
    assert r.step == ResolutionStep.SUFFIX_ALIAS
    assert r.match_type == "proxy"
    assert r.molded
    assert r.record.name == "H-LAK54"
    assert len(r.warnings) == 2


def test_step6_d_prefix_m_suffix_to_base():
    r = make().resolve("D-ZLAF52LAM")  # no base D-ZLAF52LA in records -> unresolved
    assert r.step == ResolutionStep.UNRESOLVED
    from optray.glass.catalog import GlassCatalog

    cat = GlassCatalog(lambda: [*RECORDS, rec("D-ZLAF52LA", "CDGM")], ALIASES)
    r = cat.resolve("D-ZLAF52LAM")
    assert r.step == ResolutionStep.SUFFIX_ALIAS
    assert r.record.name == "D-ZLAF52LA"


def test_step6_target_template():
    from optray.glass.catalog import GlassCatalog

    alias = AliasEntry("*_MOLD", "specs/cdgm/optical/{base}.yml", "proxy", "tpl", True, molded=True)
    r = GlassCatalog(lambda: RECORDS, [alias]).resolve("H-LAK54_MOLD")
    assert r.record.name == "H-LAK54"


def test_step7_glas_line_model():
    r = make().resolve("VIG06", glas_fields=["VIG06", "0", "0", "2.7947", "20.5"], surface_index=3)
    assert r.step == ResolutionStep.GLAS_LINE_MODEL
    assert r.match_type == "model"
    assert r.model_nd_vd == (2.7947, 20.5)


@pytest.mark.parametrize(
    "fields",
    [
        ["X", "0", "0", "1.5", "40"],  # default placeholder
        ["X", "0", "0", "0", "0"],
        ["X", "0", "0", "2.0", "0"],
        ["X", "0", "0", "0.9", "30"],
        ["X", "0", "0", "abc", "30"],
        [],
    ],
)
def test_step7_rejects_untrusted_nd_vd(fields):
    r = make().resolve("X", glas_fields=fields)
    assert r.match_type == "missing"


def test_step8_missing():
    r = make().resolve("SK5", surface_index=7)
    assert (r.step, r.match_type, r.record) == (ResolutionStep.UNRESOLVED, "missing", None)
    assert "SK5" in r.provenance and "SURF 7" in r.provenance


def test_injected_model_glass_fn_is_used():
    from optray.glass.catalog import GlassCatalog

    sentinel = rec("SENTINEL", "MODEL")
    seen = []
    cat = GlassCatalog(lambda: [], model_glass_fn=lambda nd, vd: seen.append((nd, vd)) or sentinel)
    r = cat.resolve("___BLANK", glas_fields=["___BLANK", "1", "0", "1.6", "50"])
    assert r.record is sentinel and seen == [(1.6, 50.0)]


def test_index_and_range_error():
    cat = make()
    r = cat.resolve("N-BAF10")
    assert cat.index(r, 0.5876) == pytest.approx(1.67)
    with pytest.raises(GlassRangeError):
        cat.index(r, 0.3)
    with pytest.raises(GlassRangeError):
        cat.index(r, 3.0)


def test_index_missing_raises_value_error():
    cat = make()
    with pytest.raises(ValueError):
        cat.index(cat.resolve("SK5"), 0.55)


def _system(*surfaces, gcat=()):
    return build_system([make_surface(i, **s) for i, s in enumerate(surfaces)], gcat=gcat)


def test_indices_air_glass_and_mirror_d4():
    sys_ = _system(
        {},
        {"glass_name": "N-BAF10"},
        {"glass_name": None},
        {"glass_name": "N-BAF10"},
        {"glass_name": None, "is_mirror": True},  # medium before = N-BAF10, positive
        {"glass_name": None},
    )
    n = make().indices(sys_, 0.55)
    assert n == (1.0, 1.67, 1.0, 1.67, 1.67, 1.0)


def test_indices_coordbrk_keeps_the_previous_medium():
    # Q1 (lead decision, Zemax): a coordinate break does not change the medium
    sys_ = _system(
        {},
        {"glass_name": "N-BAF10"},
        {"kind": "COORDBRK"},
        {"glass_name": None},
        {"kind": "COORDBRK"},
        {"glass_name": None},
    )
    assert make().indices(sys_, 0.55) == (1.0, 1.67, 1.67, 1.0, 1.0, 1.0)


def test_indices_coordbrk_first_after_object_is_air():
    sys_ = _system({}, {"kind": "COORDBRK"}, {})
    assert make().indices(sys_, 0.55) == (1.0, 1.0, 1.0)


def test_indices_mirror_first_surface_is_air():
    sys_ = _system({"is_mirror": True}, {})
    assert make().indices(sys_, 0.55) == (1.0, 1.0)


def test_indices_uses_gcat_and_model_glass():
    sys_ = _system(
        {},
        {"glass_name": "N-BK7"},
        {"glass_name": "___BLANK", "model_glass": (1.7, 35.0)},
        gcat=("OHARA",),
    )
    n = make().indices(sys_, 0.5875618)
    assert n[1] == pytest.approx(1.51)
    assert n[2] == pytest.approx(1.7, abs=1e-6)


def test_indices_range_error_and_unresolved():
    cat = make()
    with pytest.raises(GlassRangeError):
        cat.indices(_system({}, {"glass_name": "N-BAF10"}), 0.3)
    with pytest.raises(ValueError):
        cat.indices(_system({}, {"glass_name": "SK5"}), 0.55)


def test_default_glass_provider_without_data(tmp_path):
    from optray.glass.catalog import default_glass_provider

    prov = default_glass_provider(tmp_path)
    assert prov.resolve("N-BK7").match_type == "missing"
    assert prov.resolve("MIRROR").step == ResolutionStep.MIRROR


def test_default_glass_provider_reads_parts_and_aliases(tmp_path):
    import dataclasses
    import json

    from optray.glass.catalog import default_glass_provider

    (tmp_path / "parts").mkdir()
    (tmp_path / "parts" / "schott.json").write_text(
        json.dumps([{"record": dataclasses.asdict(RECORDS[0]), "provenance": {}}]), encoding="utf-8"
    )
    (tmp_path / "aliases.toml").write_text(
        '[[alias]]\nname = "BK7"\ntarget_db_path = "specs/schott/optical/N-BK7.yml"\n'
        'match_type = "alias"\nprovenance = "old name"\nwildcard = false\n',
        encoding="utf-8",
    )
    prov = default_glass_provider(tmp_path)
    assert prov.resolve("N-BK7").match_type == "exact"
    assert prov.resolve("BK7").match_type == "alias"


def test_default_glass_provider_rejects_bare_record(tmp_path):
    import dataclasses
    import json

    from optray.glass.catalog import default_glass_provider

    (tmp_path / "parts").mkdir()
    (tmp_path / "parts" / "bare.json").write_text(
        json.dumps([dataclasses.asdict(RECORDS[0])]), encoding="utf-8"
    )
    prov = default_glass_provider(tmp_path)
    with pytest.raises(ValueError, match="bare.json"):
        prov.resolve("N-BK7")


def _gcat_catalog():
    from optray.glass.catalog import GlassCatalog

    return GlassCatalog(
        lambda: [
            rec("BAF2", "CDGM", db_path="specs/cdgm/optical/BAF2.yml"),
            rec("BAF2", "CRYSTRAN", db_path="specs/crystran/optical/BAF2.yml"),
            rec("BAF2", "MAIN", db_path="main/BaF2/nk/Malitson.yml"),
            rec("F4", "SCHOTT", db_path="specs/schott/optical/F4.yml"),
            rec("F4", "CDGM", db_path="specs/cdgm/optical/F4.yml"),
            rec("F4", "LZOS", db_path="specs/lzos/optical/F4.yml"),
            rec("ZNS", "OTHER", db_path="specs/other/ZNS.yml"),
            rec("ZNS", "SCHOTT", db_path="specs/schott/ZNS.yml"),
        ]
    )


@pytest.mark.parametrize(
    ("name", "gcat", "catalog"),
    [
        ("BAF2", ("INFRARED",), "CRYSTRAN"),
        ("BAF2", ("CDGM",), "CDGM"),
        ("BAF2", ("MISC",), "MAIN"),
        ("BAF2", (), "MAIN"),  # fallback prefers MAIN over the alphabetical first (CDGM)
        ("BAF2", ("UNKNOWN",), "MAIN"),
        ("F4", ("CDGM", "SCHOTT-ROHS"), "CDGM"),
        ("F4", ("SCHOTT-ROHS", "CDGM"), "SCHOTT"),
        ("F4", ("SCHOTT_2000",), "SCHOTT"),
        ("F4", ("SCHOTT-FOO", "LZOS"), "SCHOTT"),
        ("ZNS", ("MISC",), "OTHER"),
    ],
)
def test_gcat_token_map(name, gcat, catalog):
    assert _gcat_catalog().resolve(name, gcat=gcat).record.catalog == catalog
