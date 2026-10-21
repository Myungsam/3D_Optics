"""Decision R4: quantify the EFL error of lenses whose glass resolves through a proxy (plan R4 l.826).

The proxy glasses are listed in ac_constants ``[decisions.proxy_efl].proxy_glasses`` (C79-80,
D-ZK3M, ZNSE; plan §2.3(d) maps them to SiO2 Malitson, CDGM D-ZK3 and main ZnSe). Parts are chosen
from the ``efl``/``nominal`` rows of ``tests/data/nominal_values.csv`` (PDF drawing values, R10):
each row's ZMX is located through the vendor ``download_manifest.csv`` and selected when one of its
GLAS names is a proxy glass. For every selected part the paraxial EFL is computed at the row's
``ref_lambda_um`` and compared with the nominal value.

The ±``tol_rel_report`` verdict is **report-only** (plan R4, constants ``source``): a breach is
written to the result CSV (``within_tol = False``) and never fails or xfails a test. For the same
reason the module carries no AC marker, only ``wip`` (released by the integration lane at I2, D2).
The tests fail when the report cannot be produced: a proxy glass with no nominal part, a part that
does not load or resolve, or a non-finite EFL.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

from optray.contracts.engine_api import ENTRYPOINTS

pytestmark = [pytest.mark.wip]

_TESTS = Path(__file__).resolve().parents[1]
_CONST = tomllib.loads((_TESTS / "data" / "ac_constants.toml").read_text(encoding="utf-8"))
_PROXY = _CONST["decisions"]["proxy_efl"]
TOL_REL_REPORT = _PROXY["tol_rel_report"]  # [decisions.proxy_efl].tol_rel_report, report-only
PROXY_GLASSES = tuple(_PROXY["proxy_glasses"])  # [decisions.proxy_efl].proxy_glasses
NOMINAL_CSV = _TESTS / "data" / "nominal_values.csv"

REPORT_COLUMNS = (
    "part",
    "vendor",
    "proxy_glasses",
    "match_types",
    "provenance",
    "ref_lambda_um",
    "zmx_primary_wl_um",
    "nominal_efl_mm",
    "computed_efl_mm",
    "rel_dev",
    "tol_rel_report",
    "within_tol",
    "error",
    "zmx_path",
)


# --- helpers ----------------------------------------------------------------------------------


def _entry(key):
    import importlib

    module, _, name = ENTRYPOINTS[key].partition(":")
    return getattr(importlib.import_module(module), name)


def _nominal_efl_rows():
    import csv

    with NOMINAL_CSV.open(encoding="utf-8", newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["quantity"] == "efl" and r["kind"] == "nominal"]


def _manifest_zmx_paths(data_root, vendor):
    """``PartNumber -> ZMX path`` from the vendor manifest; the first non-empty ``ZmxPath`` wins.

    Thorlabs paths are relative to ``thorlabs/``; Edmund paths may carry an absolute prefix up to
    ``\\edmundoptics\\``, which is stripped (same rule as ``scripts/glass_name_coverage.py``).
    """
    import csv

    marker = "\\edmundoptics\\"
    out = {}
    with (data_root / vendor / "download_manifest.csv").open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            rel = row["ZmxPath"].strip()
            if not rel or row["PartNumber"] in out:
                continue
            idx = rel.lower().find(marker)
            if idx >= 0:
                rel = rel[idx + len(marker):]
            out[row["PartNumber"]] = data_root / vendor / Path(rel.replace("\\", "/"))
    return out


def _read_bytes(path):
    import os

    s = str(path.resolve())
    if os.name == "nt" and len(s) >= 240 and not s.startswith("\\\\?\\"):
        s = "\\\\?\\" + s  # MAX_PATH guard (plan R7)
    with open(s, "rb") as fh:
        return fh.read()


def _glas_names(path):
    """GLAS names of a ZMX file, decoded by BOM (AGENTS.md: UTF-16 LE + BOM or ASCII/UTF-8)."""
    raw = _read_bytes(path)
    if raw[:3] == b"\xef\xbb\xbf":
        text = raw[3:].decode("utf-8", "replace")
    elif raw[:2] == b"\xff\xfe":
        text = raw[2:].decode("utf-16-le", "replace")
    else:
        text = raw.decode("utf-8", "replace")
    names = []
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) >= 2 and tokens[0] == "GLAS":
            names.append(tokens[1])
    return names


def _select(data_root):
    """Nominal EFL rows whose ZMX (found through the manifest) uses a proxy glass."""
    wanted = {g.upper() for g in PROXY_GLASSES}
    manifests = {}
    selected = []
    for row in _nominal_efl_rows():
        vendor = row["vendor"]
        if vendor not in manifests:
            manifests[vendor] = _manifest_zmx_paths(data_root, vendor)
        path = manifests[vendor].get(row["part"])
        assert path is not None, f"{row['part']}: no ZmxPath in {vendor}/download_manifest.csv"
        used = sorted({g for g in _glas_names(path) if g.upper() in wanted})
        if used:
            selected.append((row, path, used))
    return selected


def _evaluate(row, path, used):
    """One report row. Any failure is recorded in ``error`` so the other parts still report."""
    out = {
        "part": row["part"],
        "vendor": row["vendor"],
        "proxy_glasses": " ".join(used),
        "match_types": "",
        "provenance": "",
        "ref_lambda_um": float(row["ref_lambda_um"]),
        "zmx_primary_wl_um": float("nan"),
        "nominal_efl_mm": float(row["value_mm"]),
        "computed_efl_mm": float("nan"),
        "rel_dev": float("nan"),
        "tol_rel_report": TOL_REL_REPORT,
        "within_tol": False,
        "error": "",
        "zmx_path": str(path),
    }
    try:
        result = _entry("load_zmx")(path)
        if not result.ok:
            out["error"] = f"load_zmx: {result.message}"
            return out
        system = result.system
        out["zmx_primary_wl_um"] = system.wavelengths_um[system.primary_wl_index]
        glass = _entry("default_glass_provider")()
        wanted = {g.upper() for g in used}
        resolutions = {}
        for s in system.surfaces:
            if s.glass_name is not None and s.glass_name.upper() in wanted and s.glass_name not in resolutions:
                resolutions[s.glass_name] = glass.resolve(s.glass_name, gcat=system.gcat, surface_index=s.index)
        out["match_types"] = " ".join(f"{k}:{v.match_type}" for k, v in sorted(resolutions.items()))
        out["provenance"] = " | ".join(f"{k}:{v.provenance}" for k, v in sorted(resolutions.items()))
        card = _entry("cardinal_points")(system, out["ref_lambda_um"], glass, "y")
        efl = float(card.efl_mm)
        out["computed_efl_mm"] = efl
        out["rel_dev"] = efl / out["nominal_efl_mm"] - 1.0
        out["within_tol"] = bool(abs(out["rel_dev"]) <= TOL_REL_REPORT)
    except Exception as exc:  # noqa: BLE001 - report every failure per part, tests assert on it
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _write_report(rows, path):
    import csv

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


@pytest.fixture(scope="module")
def proxy_report(data_root, tmp_path_factory):
    """(report rows, CSV path). The CSV is the R4 deliverable; its location is printed."""
    rows = [_evaluate(row, path, used) for row, path, used in _select(data_root)]
    csv_path = tmp_path_factory.mktemp("proxy_efl") / "proxy_efl_report.csv"
    _write_report(rows, csv_path)
    print(f"\nproxy EFL report: {csv_path}")
    for r in rows:
        print(
            f"  {r['part']:<12} {r['proxy_glasses']:<8} λ={r['ref_lambda_um']:<7g} "
            f"nominal={r['nominal_efl_mm']:<8g} computed={r['computed_efl_mm']:<10.5g} "
            f"dev={r['rel_dev']:+.4%} within±{TOL_REL_REPORT:g}={r['within_tol']} {r['error']}"
        )
    return rows, csv_path


# --- tests ------------------------------------------------------------------------------------


def test_every_proxy_glass_in_constants_has_at_least_one_nominal_part(proxy_report):
    rows, _ = proxy_report
    covered = {g.upper() for r in rows for g in r["proxy_glasses"].split()}
    missing = sorted(g for g in PROXY_GLASSES if g.upper() not in covered)
    assert not missing, f"no efl/nominal row in nominal_values.csv uses proxy glass {missing}"


def test_every_selected_part_loads_and_yields_an_efl(proxy_report):
    rows, _ = proxy_report
    failed = {r["part"]: r["error"] for r in rows if r["error"]}
    assert not failed, failed


def test_computed_efl_is_finite_with_the_sign_of_the_nominal(proxy_report):
    rows, _ = proxy_report
    bad = {
        r["part"]: r["computed_efl_mm"]
        for r in rows
        if not np.isfinite(r["computed_efl_mm"]) or np.sign(r["computed_efl_mm"]) != np.sign(r["nominal_efl_mm"])
    }
    assert not bad, bad


def test_proxy_glass_resolves_to_a_dispersion_record(proxy_report):
    rows, _ = proxy_report
    unresolved = {r["part"]: r["match_types"] for r in rows if not r["match_types"] or ":missing" in r["match_types"]}
    assert not unresolved, unresolved


def test_report_csv_has_one_row_per_selected_part_with_the_report_columns(proxy_report):
    import csv

    rows, csv_path = proxy_report
    with csv_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames) == REPORT_COLUMNS
        back = list(reader)
    assert [b["part"] for b in back] == [r["part"] for r in rows]


def test_report_verdict_uses_the_report_only_tolerance_from_constants(proxy_report):
    """``within_tol`` is |computed/nominal − 1| ≤ tol_rel_report; a breach stays in the CSV only."""
    import csv

    _, csv_path = proxy_report
    with csv_path.open(encoding="utf-8", newline="") as fh:
        back = [b for b in csv.DictReader(fh) if not b["error"]]
    assert back, "no part produced an EFL"
    for b in back:
        dev = float(b["computed_efl_mm"]) / float(b["nominal_efl_mm"]) - 1.0
        assert float(b["rel_dev"]) == dev  # csv writes repr(float), which round-trips exactly
        assert float(b["tol_rel_report"]) == TOL_REL_REPORT
        assert (b["within_tol"] == "True") == (abs(dev) <= TOL_REL_REPORT)
