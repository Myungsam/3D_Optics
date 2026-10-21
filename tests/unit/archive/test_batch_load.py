"""Unit tests of scripts/batch_load_archive.py with a fake load function and fixture files."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from optray.contracts.glass_types import ResolutionStep
from optray.contracts.zmx_types import RejectReason

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("batch_load_archive", ROOT / "scripts" / "batch_load_archive.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

FIXTURES = ROOT / "tests" / "data" / "zmx"


def _system(*glasses, encoding="ascii"):
    surfaces = tuple(SimpleNamespace(index=i + 1, glass_name=g, is_mirror=False) for i, g in enumerate(glasses))
    return SimpleNamespace(surfaces=surfaces, gcat=("SCHOTT",), encoding=encoding)


def _fake_load(path):
    name = Path(path).stem
    if name == "BSF2550":
        return SimpleNamespace(ok=False, system=None, message="미지원: MODE NSC", warnings=(),
                               reason=RejectReason.MODE_NSC)
    if name == "GRIN2306A":
        raise RuntimeError("boom")
    glasses = {"LA1131": ("N-BK7", None), "45-089": ("N-BK7", "N-SF6HT")}.get(name, ("F_SILICA",))
    return SimpleNamespace(ok=True, system=_system(*glasses, encoding="utf-16-le-bom"),
                           message="", warnings=("w",) * (name == "45-089"), reason=None)


def _fake_resolve(name, gcat=(), surface_index=None):
    step, match = (ResolutionStep.CATALOG_EXACT, "exact") if name != "F_SILICA" else (ResolutionStep.EXACT_ALIAS, "alias")
    return SimpleNamespace(step=step, match_type=match)


TASKS = [
    ("thorlabs", "LA1131", FIXTURES / "LA1131.zmx"),
    ("edmundoptics", "45-089", FIXTURES / "45-089.zmx"),
    ("thorlabs", "BSF2550", FIXTURES / "BSF2550.zmx"),
    ("thorlabs", "GRIN2306A", FIXTURES / "GRIN2306A.zmx"),
    ("thorlabs", "AL100200G", FIXTURES / "AL100200G.zmx"),
]


def _run(tmp_path, tasks=TASKS):
    return tool.run_batch(tasks, tmp_path, load_fn=_fake_load, resolve_fn=_fake_resolve)


def _read(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_load_report_columns_and_sorting(tmp_path):
    _run(tmp_path)
    rows = _read(tmp_path / "load_report.csv")
    assert list(rows[0]) == ["part", "vendor", "path", "ok", "reason", "message", "warnings", "encoding"]
    keys = [(r["vendor"], r["part"], r["path"]) for r in rows]
    assert keys == sorted(keys)
    assert len(rows) == len(TASKS)


def test_output_independent_of_input_order(tmp_path):
    _run(tmp_path / "a", TASKS)
    _run(tmp_path / "b", list(reversed(TASKS)))
    for name in ("load_report.csv", "resolution_report.csv"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_counts_aggregation(tmp_path):
    summary = _run(tmp_path)
    assert summary["n_rows"] == 5
    assert summary["n_ok"] == 3
    assert summary["n_rejected"] == 2
    assert summary["n_exceptions"] == 1
    assert summary["reasons"] == {"exception": 1, "mode_nsc": 1}


def test_exception_in_load_is_recorded(tmp_path):
    _run(tmp_path)
    row = next(r for r in _read(tmp_path / "load_report.csv") if r["part"] == "GRIN2306A")
    assert row["ok"] == "False"
    assert row["reason"] == "exception"
    assert "boom" in row["message"]


def test_reject_and_ok_fields(tmp_path):
    _run(tmp_path)
    rows = {r["part"]: r for r in _read(tmp_path / "load_report.csv")}
    assert rows["BSF2550"]["reason"] == "mode_nsc"
    assert rows["BSF2550"]["message"] == "미지원: MODE NSC"
    assert rows["BSF2550"]["encoding"] == ""
    assert rows["45-089"]["ok"] == "True"
    assert rows["45-089"]["warnings"] == "1"
    assert rows["45-089"]["encoding"] == "utf-16-le-bom"


def test_resolution_report(tmp_path):
    _run(tmp_path)
    rows = _read(tmp_path / "resolution_report.csv")
    assert list(rows[0]) == ["glass_name", "step", "match_type", "n_files", "files"]
    by_name = {r["glass_name"]: r for r in rows}
    assert [r["glass_name"] for r in rows] == sorted(by_name)
    assert by_name["N-BK7"]["n_files"] == "2"
    assert by_name["N-BK7"]["files"] == "edmundoptics/45-089;thorlabs/LA1131"
    assert by_name["N-BK7"]["step"] == "CATALOG_EXACT"
    assert by_name["F_SILICA"]["match_type"] == "alias"
    assert by_name["F_SILICA"]["files"] == "thorlabs/AL100200G"
    assert "N-SF6HT" in by_name


def test_limit_via_main_arguments(tmp_path, monkeypatch):
    seen = []

    def fake_run(tasks, out, **kw):
        seen.append((list(tasks), out, kw["jobs"]))
        return {"n_rows": len(seen[0][0])}

    monkeypatch.setattr(tool, "run_batch", fake_run)
    assert tool.main(["--limit", "3", "--out", str(tmp_path), "--jobs", "2"]) == 0
    tasks, out, jobs = seen[0]
    assert len(tasks) == 3 and out == tmp_path and jobs == 2
    assert tasks == sorted(tasks, key=lambda t: (t[0], t[1], str(t[2])))
