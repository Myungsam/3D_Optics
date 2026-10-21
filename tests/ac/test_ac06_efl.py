"""AC-6: paraxial EFL / BFL of real lenses against nominal and self-consistency values.

Plan section 5, AC-6 (l.782) and "공칭값의 출처" (l.811-815). Tolerances and reference values come
from ``tests/data/ac_constants.toml`` [ac06*]; the nominal rows from ``tests/data/nominal_values.csv``.
Every row is evaluated at its own ``ref_lambda_um``.
"""
from __future__ import annotations

import csv
import importlib
import re
import tomllib
from pathlib import Path

import pytest

from optray.contracts.engine_api import ENTRYPOINTS

pytestmark = [pytest.mark.ac("AC-6"), pytest.mark.wip]

_TESTS = Path(__file__).resolve().parents[1]
_ZMX_DIR = _TESTS / "data" / "zmx"
_CONSTANTS = tomllib.loads((_TESTS / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
_AC06 = _CONSTANTS["ac06"]
_PARTS = tuple(k for k, v in _AC06.items() if isinstance(v, dict))  # [ac06.<part>] tables
_NAME_F = re.compile(r"\bf\s*=\s*([0-9.]+)\s*mm", re.IGNORECASE)


def _rows() -> list[dict[str, str]]:
    with (_TESTS / "data" / "nominal_values.csv").open(encoding="utf-8", newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["part"] in _PARTS]


_ROWS = _rows()
_ROW_PARAMS = [pytest.param(r, id=f"{r['part']}-{r['quantity']}-{r['kind']}") for r in _ROWS]


def _resolve(key: str):
    module, attr = ENTRYPOINTS[key].split(":")
    return getattr(importlib.import_module(module), attr)


def _load(part: str):
    result = _resolve("load_zmx")(_ZMX_DIR / f"{part}.zmx")
    assert result.ok, result.message
    return result


def _cardinal(part: str, wl_um: float):
    system = _load(part).system
    glass = _resolve("default_glass_provider")()
    return _resolve("cardinal_points")(system, wl_um, glass, "y")


def _tolerance(kind: str) -> float:
    # [ac06] tol_rel_nominal for nominal / nominal_ref, tol_rel_self_consistency for DISZ-derived rows
    return _AC06["tol_rel_self_consistency"] if kind == "self_consistency" else _AC06["tol_rel_nominal"]


def _computed(card, quantity: str) -> float:
    # WD is vertex-to-focus (nominal_values.csv note), the same distance as the back focal length
    return card.efl_mm if quantity == "efl" else card.bfl_mm


@pytest.mark.parametrize("row", _ROW_PARAMS)
def test_computed_value_matches_nominal_row_within_tolerance(row):
    wl = float(row["ref_lambda_um"])
    expected = float(row["value_mm"])
    computed = _computed(_cardinal(row["part"], wl), row["quantity"])
    assert computed == pytest.approx(expected, rel=_tolerance(row["kind"]))


def test_csv_rows_cover_every_ac06_part_and_kind():
    assert {r["part"] for r in _ROWS} == set(_PARTS)
    assert {r["kind"] for r in _ROWS} == {"nominal", "nominal_ref", "self_consistency"}


@pytest.mark.parametrize("part", _PARTS)
def test_csv_reference_wavelength_matches_constants_table(part):
    wls = {float(r["ref_lambda_um"]) for r in _ROWS if r["part"] == part}
    assert wls == {_AC06[part]["ref_wl_um"]}


def test_la1131_efl_and_bfl_at_d_line():
    t = _AC06["LA1131"]
    card = _cardinal("LA1131", t["ref_wl_um"])
    assert card.efl_mm == pytest.approx(t["efl_mm"], rel=_AC06["tol_rel_nominal"])
    assert card.bfl_mm == pytest.approx(t["bfl_mm"], rel=_AC06["tol_rel_nominal"])


def test_la1131_matches_numerics_reference_values():
    t = _AC06["LA1131"]
    card = _cardinal("LA1131", t["ref_wl_um"])
    assert card.efl_mm == pytest.approx(t["expected_efl_mm"], rel=_AC06["tol_rel_self_consistency"])
    assert card.bfl_mm == pytest.approx(t["expected_bfl_mm"], rel=_AC06["tol_rel_self_consistency"])


def test_al100200g_efl_at_532nm():
    t = _AC06["AL100200G"]
    card = _cardinal("AL100200G", t["ref_wl_um"])
    assert card.efl_mm == pytest.approx(t["efl_mm"], rel=_AC06["tol_rel_nominal"])


def test_al100200g_working_distance_matches_vertex_to_focus_within_nominal_tolerance():
    t = _AC06["AL100200G"]
    card = _cardinal("AL100200G", t["ref_wl_um"])
    assert card.bfl_mm == pytest.approx(t["wd_mm"], rel=_AC06["tol_rel_nominal"])


def test_al100200g_bfl_equals_last_disz_within_self_consistency_tolerance():
    t = _AC06["AL100200G"]
    card = _cardinal("AL100200G", t["ref_wl_um"])
    assert card.bfl_mm == pytest.approx(t["surf2_disz_mm"], rel=_AC06["tol_rel_self_consistency"])


def test_al100200g_matches_numerics_reference_values():
    t = _AC06["AL100200G"]
    card = _cardinal("AL100200G", t["ref_wl_um"])
    assert card.efl_mm == pytest.approx(t["expected_efl_mm"], rel=_AC06["tol_rel_self_consistency"])
    assert card.bfl_mm == pytest.approx(t["expected_bfl_mm"], rel=_AC06["tol_rel_self_consistency"])


def test_al75150g_efl_at_532nm():
    t = _AC06["AL75150G"]
    card = _cardinal("AL75150G", t["ref_wl_um"])
    assert card.efl_mm == pytest.approx(t["efl_mm"], rel=_AC06["tol_rel_nominal"])


def test_45_089_efl_at_d_line():
    t = _AC06["45-089"]
    card = _cardinal("45-089", t["ref_wl_um"])
    assert card.efl_mm == pytest.approx(t["efl_mm"], rel=_AC06["tol_rel_nominal"])
    assert card.efl_mm == pytest.approx(t["expected_efl_mm"], rel=_AC06["tol_rel_self_consistency"])


def test_45_089_bfl_equals_last_disz_within_self_consistency_tolerance():
    t = _AC06["45-089"]
    card = _cardinal("45-089", t["ref_wl_um"])
    assert card.bfl_mm == pytest.approx(t["bfl_mm"], rel=_AC06["tol_rel_self_consistency"])


@pytest.mark.parametrize("part", _PARTS)
def test_cardinal_result_reports_requested_wavelength_and_y_axis(part):
    wl = _AC06[part]["ref_wl_um"]
    card = _cardinal(part, wl)
    assert card.wl_um == pytest.approx(wl, rel=1e-12)
    assert card.axis == "y"


def _name_mismatch_warnings(part: str) -> list[str]:
    """Independent oracle: NAME ``f = ... mm`` is used for warnings only (plan l.811)."""
    t = _AC06[part]
    system = _load(part).system
    match = _NAME_F.search(system.name)
    if match is None:
        return []
    name_f = float(match.group(1))
    efl = _cardinal(part, t["ref_wl_um"]).efl_mm
    if abs(name_f - efl) / efl > _AC06["name_mismatch_warn_rel"]:
        return [f"{part}: NAME f = {name_f} mm vs computed EFL {efl:.3f} mm"]
    return []


def test_name_mismatch_warning():
    t = _AC06["AL100200G"]
    system = _load("AL100200G").system
    # the ZMX NAME carries the copy error f = 150 (constants: name_f_mm)
    assert float(_NAME_F.search(system.name).group(1)) == pytest.approx(t["name_f_mm"])
    assert len(_name_mismatch_warnings("AL100200G")) == t["n_name_mismatch_warnings"]


def test_name_matching_regression_lens_produces_no_warning():
    assert _name_mismatch_warnings("AL75150G") == []
