"""AC-4: glass refractive index and name resolution (plan §5 AC-4, l.780).

Everything goes through the GlassProvider built via ``ENTRYPOINTS["default_glass_provider"]``.
Tolerances and reference values come from ``tests/data/ac_constants.toml`` ``[ac04]``.

Plan l.780 also asks for ``resolution_report.csv`` unresolved = 0. That M1 report is now produced by
``scripts/batch_load_archive.py`` (gate I2). After the user decision of 2026-10-22 (six names became
proxy aliases) one name stays unresolved: PTFE, in 5 Thorlabs THz lenses, so AC-1
``test_no_glass_resolution_errors`` checks ``n_glass_resolution_errors = 5`` over the whole archive.
"""

from __future__ import annotations

import importlib
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS
from optray.contracts.glass_types import GLASS_DB_COMMIT, GLASS_RANGE_MESSAGE, GlassRangeError

_CONSTANTS = tomllib.loads((Path(__file__).resolve().parents[1] / "data" / "ac_constants.toml").read_text("utf-8"))
AC04 = _CONSTANTS["ac04"]
TOL = AC04["tol_abs_index"]  # [ac04].tol_abs_index
LAMBDA_D = AC04["lambda_d_um"]  # [ac04].lambda_d_um
LAMBDA_F = AC04["lambda_F_um"]  # [ac04].lambda_F_um
LAMBDA_C = AC04["lambda_C_um"]  # [ac04].lambda_C_um
CATALOG = AC04["catalog_values"]  # [ac04.catalog_values]
MATCH = AC04["match_type"]  # [ac04.match_type]

pytestmark = [pytest.mark.ac("AC-4")]  # wip removed at I2


def _load(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _provider():
    return _load("default_glass_provider")()


def _index(provider, name: str, wl_um: float) -> float:
    return provider.index(provider.resolve(name), wl_um)


# The pinned dispersion data: tests/data/glass_fixture.json is extracted from the raw YAML at
# GLASS_DB_COMMIT, independently of the provider under test (F-glass-9). The alias targets below are
# the DB entries the plan names for each Zemax name (aliases.toml targets, plan l.218-233).
_FIXTURE_PATH = Path(__file__).resolve().parents[1] / "data" / "glass_fixture.json"
_FIXTURE = {e["record"]["name"]: e for e in json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))}
_PINNED_ENTRY = {"F_SILICA": "SiO2", "CAF2": "CaF2", "ZNSE": "ZnSe-Connolly"}  # Zemax name -> fixture record name


def _oracle_index(entry: dict, wl_um: float) -> float:
    """Independent evaluation of the pinned YAML dispersion formula (refractiveindex.info definitions)."""
    rec = entry["record"]
    c = rec["coefficients"]
    lam2 = wl_um**2
    if rec["formula"] == "formula 1":  # Sellmeier: n^2 = 1 + c0 + sum c_i l^2 / (l^2 - c_{i+1}^2)
        n2 = 1.0 + c[0] + sum(c[i] * lam2 / (lam2 - c[i + 1] ** 2) for i in range(1, len(c) - 1, 2))
    elif rec["formula"] == "formula 2":  # Sellmeier-2: denominators are c_{i+1} (not squared)
        n2 = 1.0 + c[0] + sum(c[i] * lam2 / (lam2 - c[i + 1]) for i in range(1, len(c) - 1, 2))
    else:  # pragma: no cover - the AC-4 crystals use formula 1/2
        raise AssertionError(f"oracle has no implementation for {rec['formula']}")
    return float(np.sqrt(n2))


# --- SCHOTT catalog values (hard-coded manufacturer values) -----------------------------------


def test_n_bk7_nd_matches_catalog_value():
    # [ac04.catalog_values].N-BK7_nd
    assert abs(_index(_provider(), "N-BK7", LAMBDA_D) - CATALOG["N-BK7_nd"]) <= TOL


def test_n_bk7_nf_matches_catalog_value():
    # [ac04.catalog_values].N-BK7_nF
    assert abs(_index(_provider(), "N-BK7", LAMBDA_F) - CATALOG["N-BK7_nF"]) <= TOL


def test_n_bk7_nc_matches_catalog_value():
    # [ac04.catalog_values].N-BK7_nC
    assert abs(_index(_provider(), "N-BK7", LAMBDA_C) - CATALOG["N-BK7_nC"]) <= TOL


def test_n_sf10_nd_matches_catalog_value():
    # [ac04.catalog_values].N-SF10_nd
    assert abs(_index(_provider(), "N-SF10", LAMBDA_D) - CATALOG["N-SF10_nd"]) <= TOL


def test_n_baf10_nd_matches_catalog_value():
    # [ac04.catalog_values].N-BAF10_nd
    assert abs(_index(_provider(), "N-BAF10", LAMBDA_D) - CATALOG["N-BAF10_nd"]) <= TOL


# --- crystals / specials against the DB's own formula or table (A8) ---------------------------


def test_db_self_value_glasses_are_all_pinned():
    assert set(AC04["db_self_values"]["glasses"]) == set(_PINNED_ENTRY)


@pytest.mark.parametrize("name", AC04["db_self_values"]["glasses"])  # [ac04.db_self_values].glasses
def test_db_self_value_glass_resolves_to_pinned_db_file_and_coefficients(name):
    entry = _FIXTURE[_PINNED_ENTRY[name]]
    record = _provider().resolve(name).record
    assert record is not None
    assert record.db_path == entry["record"]["db_path"]
    assert list(record.coefficients) == entry["record"]["coefficients"]


@pytest.mark.parametrize("name", AC04["db_self_values"]["glasses"])
def test_db_self_value_glass_matches_independent_formula_at_nd(name):
    provider = _provider()
    expected = _oracle_index(_FIXTURE[_PINNED_ENTRY[name]], LAMBDA_D)
    assert abs(_index(provider, name, LAMBDA_D) - expected) <= TOL


@pytest.mark.parametrize("name", AC04["db_self_values"]["glasses"])
def test_db_self_value_glass_matches_independent_formula_at_mid_range(name):
    provider = _provider()
    entry = _FIXTURE[_PINNED_ENTRY[name]]
    lo, hi = entry["record"]["wl_range_um"]
    wl = 0.5 * (lo + hi)
    assert abs(_index(provider, name, wl) - _oracle_index(entry, wl)) <= TOL


# --- match_type reporting ---------------------------------------------------------------------


def test_n_bk7_match_type_is_exact():
    # [ac04.match_type].N-BK7
    assert _provider().resolve("N-BK7").match_type == MATCH["N-BK7"]


def test_f_silica_match_type_is_alias():
    # [ac04.match_type].F_SILICA
    assert _provider().resolve("F_SILICA").match_type == MATCH["F_SILICA"]


def test_c79_80_match_type_is_proxy():
    # [ac04.match_type].C79-80
    assert _provider().resolve("C79-80").match_type == MATCH["C79-80"]


def test_c79_80_proxy_emits_exactly_one_warning():
    # [ac04.match_type].n_proxy_warnings_C79-80
    resolution = _provider().resolve("C79-80")
    assert len(resolution.warnings) == MATCH["n_proxy_warnings_C79-80"]


def test_quartz_match_type_is_alias():
    # [ac04.match_type].QUARTZ
    assert _provider().resolve("QUARTZ").match_type == MATCH["QUARTZ"]


def test_quartz_warns_birefringent_ordinary_only():
    # [ac04.match_type].quartz_warning
    resolution = _provider().resolve("QUARTZ")
    assert any(MATCH["quartz_warning"] in w for w in resolution.warnings)


def test_quartz_marks_ordinary_index_only():
    assert _provider().resolve("QUARTZ").ordinary_only is True


def test_exact_match_has_no_warnings():
    assert _provider().resolve("N-BK7").warnings == ()


# --- range error ------------------------------------------------------------------------------


def test_n_bk7_at_3um_raises_glass_range_error():
    provider = _provider()
    resolution = provider.resolve(AC04["range_error_glass"])
    with pytest.raises(GlassRangeError):
        provider.index(resolution, AC04["range_error_lambda_um"])


def test_n_bk7_range_error_message_matches_contract_text():
    provider = _provider()
    resolution = provider.resolve(AC04["range_error_glass"])
    lo, hi = AC04["nbk7_valid_range_um"]  # [ac04].nbk7_valid_range_um
    expected = GLASS_RANGE_MESSAGE.format(
        name=AC04["range_error_glass"], wl_min=lo, wl_max=hi, wl=AC04["range_error_lambda_um"]
    )
    with pytest.raises(GlassRangeError) as excinfo:
        provider.index(resolution, AC04["range_error_lambda_um"])
    assert str(excinfo.value) == expected


def test_n_bk7_valid_range_matches_constants():
    record = _provider().resolve("N-BK7").record
    assert record is not None
    assert list(record.wl_range_um) == AC04["nbk7_valid_range_um"]


def test_n_bk7_range_edge_values_do_not_raise():
    provider = _provider()
    resolution = provider.resolve("N-BK7")
    lo, hi = AC04["nbk7_valid_range_um"]
    assert provider.index(resolution, lo) > 1.0
    assert provider.index(resolution, hi) > 1.0


# --- DB commit pin ----------------------------------------------------------------------------


def test_contract_db_commit_matches_constants():
    # [ac04].db_commit
    assert GLASS_DB_COMMIT == AC04["db_commit"]


def test_n_bk7_record_db_path_is_in_pinned_specs_layout():
    # [ac04].db_path_example is "database/" + record.db_path
    record = _provider().resolve("N-BK7").record
    assert record is not None
    assert "database/data/" + record.db_path == AC04["db_path_example"]


def test_n_bk7_provenance_cites_db_path():
    resolution = _provider().resolve("N-BK7")
    assert resolution.record is not None
    assert resolution.record.db_path in resolution.provenance
