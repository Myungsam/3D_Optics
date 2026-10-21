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
from optray.contracts.zmx_types import NAME_MISMATCH_WARNING

pytestmark = [pytest.mark.ac("AC-6"), pytest.mark.wip]

_TESTS = Path(__file__).resolve().parents[1]
_ZMX_DIR = _TESTS / "data" / "zmx"
_CONSTANTS = tomllib.loads((_TESTS / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
_AC06 = _CONSTANTS["ac06"]
_PARTS = tuple(k for k, v in _AC06.items() if isinstance(v, dict))  # [ac06.<part>] tables
_NAME_F = re.compile(r"\bf\s*=\s*([0-9.]+)\s*mm", re.IGNORECASE)
# NAME_MISMATCH_WARNING (contract v1.3) as a regex; {stated:g}/{efl:g} are floats, {rel:.1%} a percentage
_NUM = r"[-+]?[0-9.]+(?:e[-+]?[0-9]+)?"
_NAME_MISMATCH_RE = re.compile(
    re.escape(NAME_MISMATCH_WARNING)
    .replace(re.escape("{stated:g}"), _NUM)
    .replace(re.escape("{efl:g}"), _NUM)
    .replace(re.escape("{rel:.1%}"), r"[0-9.]+%")
)
# The requested wavelength is echoed back unchanged, so equality up to float round-off is the contract
_WL_ECHO_REL = 1e-12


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
    assert {r["kind"] for r in _ROWS} == set(_AC06["kinds"])  # [ac06].kinds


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
    assert card.wl_um == pytest.approx(wl, rel=_WL_ECHO_REL)
    assert card.axis == "y"


def _name_mismatch_warnings(part: str) -> list[str]:
    """The NAME-mismatch warnings ``load_zmx`` itself reports (contract v1.3, plan l.811)."""
    return [w for w in _load(part).warnings if _NAME_MISMATCH_RE.fullmatch(w)]


def test_name_mismatch_premise_al100200g_name_carries_the_copy_error():
    # Premise check only: the NAME regex is NOT the oracle for the warning count below
    t = _AC06["AL100200G"]
    system = _load("AL100200G").system
    assert float(_NAME_F.search(system.name).group(1)) == pytest.approx(t["name_f_mm"])


def test_name_mismatch_warning_template_regex_accepts_formatted_text():
    text = NAME_MISMATCH_WARNING.format(stated=150.0, efl=200.0, rel=0.25)
    assert _NAME_MISMATCH_RE.fullmatch(text)


def test_name_mismatch_warning_reported_by_load_zmx_for_copy_error_lens():
    t = _AC06["AL100200G"]
    assert len(_name_mismatch_warnings("AL100200G")) == t["n_name_mismatch_warnings"]


def test_name_mismatch_warning_mentions_stated_and_computed_efl():
    (warning,) = _name_mismatch_warnings("AL100200G")
    efl = _cardinal("AL100200G", _AC06["AL100200G"]["ref_wl_um"]).efl_mm
    stated = _AC06["AL100200G"]["name_f_mm"]
    # the contract does not say which focal length the percentage is relative to: accept either
    candidates = {
        NAME_MISMATCH_WARNING.format(stated=stated, efl=efl, rel=abs(stated - efl) / abs(ref)) for ref in (efl, stated)
    }
    assert warning in candidates


def test_name_matching_regression_lens_produces_no_warning():
    # AL75150G: NAME f = 150 matches the paraxial EFL, so load_zmx reports zero NAME warnings
    assert _name_mismatch_warnings("AL75150G") == []
