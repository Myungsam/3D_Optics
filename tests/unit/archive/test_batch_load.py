"""Unit tests of scripts/batch_load_archive.py with a fake load function and fixture files."""

from __future__ import annotations

import csv
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

from optray.contracts.glass_types import ResolutionStep
from optray.contracts.zmx_types import REJECT_MESSAGES, RejectReason

ROOT = Path(__file__).resolve().parents[3]
# a regular import (scripts/ on sys.path, inherited by spawned workers) so the jobs > 1 pool can pickle _worker
sys.path.insert(0, str(ROOT / "scripts"))
tool = importlib.import_module("batch_load_archive")

FIXTURES = ROOT / "tests" / "data" / "zmx"


def _system(*glasses, encoding="ascii"):
    """``glasses``: names, or (name, (nd, vd)) for a model glass."""
    surfaces = tuple(
        SimpleNamespace(index=i + 1, glass_name=g[0], model_glass=g[1], is_mirror=False)
        if isinstance(g, tuple)
        else SimpleNamespace(index=i + 1, glass_name=g, model_glass=None, is_mirror=False)
        for i, g in enumerate(glasses)
    )
    return SimpleNamespace(surfaces=surfaces, gcat=("SCHOTT",), encoding=encoding)


def _fake_load(path):
    name = Path(path).stem
    if name == "BSF2550":
        return SimpleNamespace(
            ok=False, system=None, message="미지원: MODE NSC", warnings=(), reason=RejectReason.MODE_NSC
        )
    if name == "GRIN2306A":
        raise RuntimeError("boom")
    glasses = {"LA1131": ("N-BK7", None), "45-089": ("N-BK7", "N-SF6HT")}.get(name, ("F_SILICA",))
    return SimpleNamespace(
        ok=True,
        system=_system(*glasses, encoding="utf-16-le-bom"),
        message="",
        warnings=("w",) * (name == "45-089"),
        reason=None,
    )


RESOLVE_CALLS: list[tuple] = []


def _fake_resolve(name, gcat=(), glas_fields=(), surface_index=None):
    RESOLVE_CALLS.append((name, tuple(gcat), tuple(glas_fields), surface_index))
    if name == "___BLANK":  # like GlassCatalog: a model glass needs the nd/vd fields
        if glas_fields:
            return SimpleNamespace(step=ResolutionStep.BLANK_MODEL, match_type="exact")
        return SimpleNamespace(step=ResolutionStep.UNRESOLVED, match_type="missing")
    step, match = (
        (ResolutionStep.CATALOG_EXACT, "exact") if name != "F_SILICA" else (ResolutionStep.EXACT_ALIAS, "alias")
    )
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
    assert list(rows[0]) == ["glass_name", "model_nd_vd", "step", "match_type", "n_files", "files", "glas_fields"]
    by_name = {r["glass_name"]: r for r in rows}
    assert [r["glass_name"] for r in rows] == sorted(by_name)
    assert by_name["N-BK7"]["n_files"] == "2"
    assert by_name["N-BK7"]["files"] == "edmundoptics/45-089;thorlabs/LA1131"
    assert by_name["N-BK7"]["step"] == "CATALOG_EXACT"
    assert by_name["F_SILICA"]["match_type"] == "alias"
    assert by_name["F_SILICA"]["files"] == "thorlabs/AL100200G"
    assert "N-SF6HT" in by_name
    assert "N-BK7 0 0 0 0 0 0 0 0 0 0" in by_name["N-BK7"]["glas_fields"].split(tool.GLAS_FIELDS_SEPARATOR)


def _model_glass_load(path):
    nd_vd = {"A": (1.6, 50.0), "B": (1.7, 30.0)}[Path(path).stem]
    return SimpleNamespace(ok=True, system=_system(("___BLANK", nd_vd)), message="", warnings=(), reason=None)


def test_model_glass_resolves_like_the_loader_and_keeps_its_nd_vd(tmp_path):
    # i2-r1 MED-1: ___BLANK model glass of an ok file is BLANK_MODEL, not missing; nd/vd variants do not merge
    for stem, nd_vd in (("A", "1.6 50"), ("B", "1.7 30")):
        (tmp_path / f"{stem}.zmx").write_text(f"SURF 0\nSURF 1\n  GLAS ___BLANK 1 0 {nd_vd}\nSURF 2\n", "ascii")
    RESOLVE_CALLS.clear()
    tasks = [("thorlabs", stem, tmp_path / f"{stem}.zmx") for stem in ("A", "B")]
    tool.run_batch(tasks, tmp_path / "out", load_fn=_model_glass_load, resolve_fn=_fake_resolve)
    assert RESOLVE_CALLS == [  # the loader's glas_fields (zmx.load.surface_glas_fields)
        ("___BLANK", ("SCHOTT",), ("___BLANK", "0", "0", "1.6", "50.0"), 1),
        ("___BLANK", ("SCHOTT",), ("___BLANK", "0", "0", "1.7", "30.0"), 1),
    ]
    rows = _read(tmp_path / "out" / "resolution_report.csv")
    got = [(r["glass_name"], r["model_nd_vd"], r["step"], r["match_type"], r["files"], r["glas_fields"]) for r in rows]
    assert got == [
        ("___BLANK", "1.6 50.0", "BLANK_MODEL", "exact", "thorlabs/A", "___BLANK 1 0 1.6 50"),
        ("___BLANK", "1.7 30.0", "BLANK_MODEL", "exact", "thorlabs/B", "___BLANK 1 0 1.7 30"),
    ]


def test_glass_unresolved_rejects_are_the_unresolved_rows(tmp_path):
    # plan l.780: the report's unresolved names are those of the GLASS_UNRESOLVED rejects (ok files have none)
    (tmp_path / "LAT075.zmx").write_text("SURF 0\nSURF 1\n  GLAS PTFE 0 0 1.5 40\nSURF 2\n", "ascii")
    message = REJECT_MESSAGES[RejectReason.GLASS_UNRESOLVED].format(name="PTFE", surf=1)

    def load(path):
        if Path(path).stem == "LAT075":
            return SimpleNamespace(
                ok=False, system=None, message=message, warnings=(), reason=RejectReason.GLASS_UNRESOLVED
            )
        return _fake_load(path)

    tool.run_batch(
        [*TASKS, ("thorlabs", "LAT075", tmp_path / "LAT075.zmx")],
        tmp_path / "out",
        load_fn=load,
        resolve_fn=_fake_resolve,
    )
    unresolved = [r for r in _read(tmp_path / "out" / "resolution_report.csv") if r["step"] == "UNRESOLVED"]
    assert [(r["glass_name"], r["match_type"], r["files"], r["glas_fields"]) for r in unresolved] == [
        ("PTFE", "missing", "thorlabs/LAT075", "PTFE 0 0 1.5 40")
    ]


def test_summary_counts_io_and_internal_errors(tmp_path):
    # i2-r1 LOW-5: load_zmx never raises, so loader failures show up as reasons, not exceptions
    def load(path):
        reason = {"LA1131": RejectReason.IO_ERROR, "45-089": RejectReason.INTERNAL_ERROR}.get(Path(path).stem)
        if reason is None:
            return _fake_load(path)
        return SimpleNamespace(ok=False, system=None, message="x", warnings=(), reason=reason)

    summary = tool.run_batch(TASKS, tmp_path, load_fn=load, resolve_fn=_fake_resolve)
    assert (summary["n_io_error"], summary["n_internal_error"], summary["n_exceptions"]) == (1, 1, 1)


def test_process_pool_gives_the_same_bytes_as_one_job(tmp_path):
    # i2-r1 LOW-7: the jobs > 1 path (_worker, ProcessPoolExecutor, real loader) over the fixture files
    one = tool.run_batch(TASKS, tmp_path / "one", jobs=1)
    two = tool.run_batch(TASKS, tmp_path / "two", jobs=2)
    assert one == two and one["n_rows"] == len(TASKS) and one["n_exceptions"] == 0
    for name in ("load_report.csv", "resolution_report.csv"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()


def test_limit_via_main_arguments(tmp_path, monkeypatch):
    # the manifest is faked: no vendor data is read (i2-r1 LOW-7)
    from optray import config
    from optray.archive import manifest
    from optray.contracts.engine_api import ManifestEntry

    seen = []

    def fake_run(tasks, out, **kw):
        seen.append((list(tasks), out, kw["jobs"]))
        return {"n_rows": len(seen[0][0])}

    entries = [ManifestEntry(vendor, part, "", path) for vendor, part, path in reversed(TASKS)]
    monkeypatch.setattr(config, "data_root", lambda: tmp_path / "no vendor data")
    monkeypatch.setattr(manifest, "open_lens_index", lambda root: entries)
    monkeypatch.setattr(tool, "run_batch", fake_run)
    assert tool.main(["--limit", "3", "--out", str(tmp_path), "--jobs", "2"]) == 0
    tasks, out, jobs = seen[0]
    assert len(tasks) == 3 and out == tmp_path and jobs == 2
    assert tasks == sorted(tasks, key=lambda t: (t[0], t[1], str(t[2])))
    assert tasks == [t for t in sorted(TASKS, key=lambda t: (t[0], t[1], str(t[2])))][:3]
