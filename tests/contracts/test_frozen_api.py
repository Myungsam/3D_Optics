"""Frozen contract API check (AC-21: no skips; a missing snapshot is a failure)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_tool():
    spec = importlib.util.spec_from_file_location("contracts_snapshot", ROOT / "scripts" / "contracts_snapshot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.wip
def test_contracts_match_frozen_snapshot():
    tool = _load_tool()
    snap_path = ROOT / "tests" / "contracts" / "api_snapshot.json"
    if not snap_path.is_file():
        pytest.fail("snapshot not frozen — run scripts/contracts_snapshot.py --write at I0")
    frozen = snap_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    current = tool.render(tool.build_snapshot())
    assert current == frozen, "contract drift:\n" + tool.diff(frozen, current)
