"""CDGM DB conversion: scripts/glassdb/cdgm.py -> data/glass/parts/cdgm.json."""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import get_args

import pytest
import yaml

from optray.contracts.glass_types import GLASS_DB_COMMIT, DispersionFormula

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "glassdb" / "cdgm.py"
PARTS = REPO_ROOT / "data" / "glass" / "parts" / "cdgm.json"
ND_TOL = 1e-5
RECORD_KEYS = {"name", "catalog", "db_path", "formula", "coefficients", "wl_range_um", "tabulated", "birefringent"}
PROVENANCE_KEYS = {"db_commit", "db_path", "license"}


def raw_root() -> Path:
    """Raw DB cache root (the directory that contains database/), same default as the script."""
    env = os.environ.get("OPTRAY_GLASSDB_RAW")
    if env:
        return Path(env)
    local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local) / "optray" / "glassdb-raw" / GLASS_DB_COMMIT[:8]


def sellmeier2(coefficients: list[float], wl_um: float) -> float:
    """Independent evaluation of refractiveindex.info formula 2: n^2 = 1 + c0 + sum c[2i-1] l^2 / (l^2 - c[2i])."""
    lam2 = wl_um * wl_um
    n2 = 1.0 + coefficients[0]
    for b, c in zip(coefficients[1::2], coefficients[2::2], strict=True):
        n2 += b * lam2 / (lam2 - c)
    return n2**0.5


def run_script(out: Path) -> bytes:
    subprocess.run([sys.executable, str(SCRIPT), "--out", str(out)], check=True, capture_output=True)
    return out.read_bytes()


@pytest.fixture(scope="module")
def entries() -> list[dict]:
    return json.loads(PARTS.read_text(encoding="utf-8"))


def test_schema(entries):
    assert entries, "parts/cdgm.json has no records"
    names = [e["record"]["name"] for e in entries]
    assert names == sorted(names)
    assert len(set(names)) == len(names)
    formulas = set(get_args(DispersionFormula))
    for e in entries:
        assert set(e) == {"record", "provenance"}
        rec = e["record"]
        assert set(rec) == RECORD_KEYS
        assert rec["catalog"] == "CDGM"
        assert rec["db_path"] == f"specs/cdgm/optical/{rec['name']}.yml"
        assert rec["formula"] in formulas
        assert rec["birefringent"] is False
        lo, hi = rec["wl_range_um"]
        assert 0 < lo < hi
        if rec["formula"].startswith("formula "):
            assert rec["coefficients"] and not rec["tabulated"]
            assert all(isinstance(c, float) for c in rec["coefficients"])
        else:
            assert not rec["coefficients"] and rec["tabulated"]
            assert rec["tabulated"][0][0] == lo and rec["tabulated"][-1][0] == hi
        prov = e["provenance"]
        assert set(prov) == PROVENANCE_KEYS
        assert prov["db_commit"] == GLASS_DB_COMMIT
        assert prov["db_path"] == f"database/data/specs/cdgm/optical/{rec['name']}.yml"
        assert prov["license"] == "CC0-1.0"


@pytest.mark.parametrize("name", ["D-ZK3", "H-K9L", "H-LAK54"])
def test_required_glasses_present(entries, name):
    assert name in {e["record"]["name"] for e in entries}


def test_dzk3_nd_matches_independent_evaluation(entries):
    rec = next(e["record"] for e in entries if e["record"]["name"] == "D-ZK3")
    raw_yml = raw_root() / "database" / "data" / "specs" / "cdgm" / "optical" / "D-ZK3.yml"
    nd_db = yaml.safe_load(raw_yml.read_text(encoding="utf-8"))["PROPERTIES"]["nd"]
    consts = tomllib.loads((REPO_ROOT / "tests" / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
    nd = sellmeier2(rec["coefficients"], consts["ac04"]["lambda_d_um"])
    assert abs(nd - nd_db) < ND_TOL


def test_rerun_is_byte_identical(tmp_path):
    first = run_script(tmp_path / "first.json")
    second = run_script(tmp_path / "second.json")
    assert first == second
    assert first == PARTS.read_bytes()
