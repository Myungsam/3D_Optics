"""OHARA 변환 결과(data/glass/parts/ohara.json)의 스키마, S-LAH64 nd, 재실행 바이트 동일성을 확인한다.

원본 캐시가 없으면 건너뛰지 않고 실패한다 (AC-21).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import get_args

import pytest
import yaml

from optray.contracts.glass_types import GLASS_DB_COMMIT, DispersionFormula

_ROOT = Path(__file__).parents[3]
_SCRIPT = _ROOT / "scripts" / "glassdb" / "ohara.py"
_PARTS = _ROOT / "data" / "glass" / "parts" / "ohara.json"
_CONSTANTS = _ROOT / "tests" / "data" / "ac_constants.toml"

_SPEC = importlib.util.spec_from_file_location("glassdb_ohara", _SCRIPT)
ohara = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ohara)

_AC04 = tomllib.loads(_CONSTANTS.read_text(encoding="utf-8"))["ac04"]
_TOL_ABS_INDEX = _AC04["tol_abs_index"]
_LAMBDA_D_UM = _AC04["lambda_d_um"]

RECORD_KEYS = {"name", "catalog", "db_path", "formula", "coefficients", "wl_range_um", "tabulated", "birefringent"}


@pytest.fixture(scope="module")
def records() -> list[dict]:
    if not _PARTS.is_file():
        pytest.fail(f"변환 결과가 없다: {_PARTS} (scripts/glassdb/ohara.py를 먼저 실행한다)")
    return json.loads(_PARTS.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def raw_root() -> Path:
    raw = ohara.default_raw()
    if not (raw / "database" / "data" / "specs" / "ohara").is_dir():
        pytest.fail(f"OHARA 원본 캐시가 없다: {raw} (scripts/fetch_glass_db.py를 먼저 실행한다)")
    return raw


def _sellmeier2_n(coefficients: list[float], wl_um: float) -> float:
    """refractiveindex.info formula 2: n^2 = 1 + c0 + c1 λ²/(λ²−c2) + c3 λ²/(λ²−c4) + c5 λ²/(λ²−c6)."""
    c = coefficients
    lam2 = wl_um * wl_um
    n2 = 1.0 + c[0] + c[1] * lam2 / (lam2 - c[2]) + c[3] * lam2 / (lam2 - c[4]) + c[5] * lam2 / (lam2 - c[6])
    return n2**0.5


def test_schema(records):
    assert records
    names = [item["record"]["name"] for item in records]
    assert names == sorted(names)
    assert len(set(names)) == len(names)
    for item in records:
        assert set(item) == {"record", "provenance"}
        rec = item["record"]
        assert set(rec) == RECORD_KEYS
        assert rec["catalog"] == "OHARA"
        assert rec["formula"] in get_args(DispersionFormula)
        assert rec["formula"] != "conrady"
        lo, hi = rec["wl_range_um"]
        assert 0 < lo < hi
        assert rec["birefringent"] is False
        if rec["formula"].startswith("formula "):
            assert rec["coefficients"]
            assert rec["tabulated"] == []
        else:
            assert rec["coefficients"] == []
            assert rec["tabulated"]
            assert rec["tabulated"][0][0] == lo
            assert rec["tabulated"][-1][0] == hi
        assert item["provenance"] == {
            "db_commit": GLASS_DB_COMMIT,
            "db_path": f"database/data/{rec['db_path']}",
            "license": "CC0-1.0",
        }


def test_s_lah64_present_and_nd_matches_yaml(records, raw_root):
    matches = [item["record"] for item in records if item["record"]["name"] == "S-LAH64"]
    assert len(matches) == 1
    rec = matches[0]
    assert rec["formula"] == "formula 2"
    yaml_path = raw_root / "database" / "data" / "specs" / "ohara" / "optical" / "S-LAH64.yml"
    nd_yaml = float(yaml.safe_load(yaml_path.read_text(encoding="utf-8"))["PROPERTIES"]["nd"])
    nd_formula = _sellmeier2_n(rec["coefficients"], _LAMBDA_D_UM)
    assert abs(nd_formula - nd_yaml) <= _TOL_ABS_INDEX


def test_rerun_is_byte_identical(raw_root, tmp_path):
    outputs = []
    for i in range(2):
        out = tmp_path / f"run{i}.json"
        proc = subprocess.run(
            [sys.executable, str(_SCRIPT), "--raw", str(raw_root), "--out", str(out)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]
    assert outputs[0] == _PARTS.read_bytes()
