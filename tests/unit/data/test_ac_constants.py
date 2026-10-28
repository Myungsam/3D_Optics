"""Structural checks for the frozen AC constants file (tests/data/ac_constants.toml)."""

import math
import tomllib
from pathlib import Path

import pytest

AC_CONSTANTS = Path(__file__).resolve().parents[2] / "data" / "ac_constants.toml"


def _load() -> dict:
    with AC_CONSTANTS.open("rb") as f:
        return tomllib.load(f)


def _walk_tables(table: dict, path: str = ""):
    yield path, table
    for key, value in table.items():
        if isinstance(value, dict):
            yield from _walk_tables(value, f"{path}.{key}" if path else key)


def test_parses_with_tomllib():
    data = _load()
    assert isinstance(data, dict) and data


@pytest.mark.parametrize("n", range(1, 24))
def test_every_ac_has_table(n):
    data = _load()
    key = f"ac{n:02d}"
    assert isinstance(data.get(key), dict), f"missing table [{key}]"


def test_retired_ac_tables_hold_only_a_source_and_the_retired_record():
    """An AC retired by a user decision keeps its table as a record (``source`` + ``retired``), no constants."""
    data = _load()
    retired = {key: table for key, table in data.items() if key.startswith("ac") and "retired" in table}
    assert set(retired) == {f"ac{n:02d}" for n in data["ac21"]["retired_acs"]}
    for key, table in retired.items():
        assert set(table) == {"source", "retired"}, f"[{key}] keeps constants of a retired AC: {sorted(table)}"
        assert isinstance(table["retired"], str) and table["retired"].strip(), f"[{key}].retired is empty"


@pytest.mark.parametrize("name", ["decisions", "operator", "_open"])
def test_auxiliary_tables_present(name):
    assert isinstance(_load().get(name), dict)


def test_every_tolerance_positive():
    checked = 0
    for path, table in _walk_tables(_load()):
        for key, value in table.items():
            if not key.startswith("tol"):
                continue
            assert isinstance(value, (int, float)) and not isinstance(value, bool), f"{path}.{key} is not numeric"
            assert math.isfinite(value) and value > 0, f"{path}.{key} = {value!r} must be > 0"
            checked += 1
    assert checked > 0


def test_every_table_has_source():
    for path, table in _walk_tables(_load()):
        if not path:
            continue
        source = table.get("source")
        assert isinstance(source, str) and source.strip(), f"[{path}] has no source string"
