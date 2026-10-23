"""Unit tests of the aggregation logic in scripts/batch_semidiameter_oracle.py (no tracing)."""

from __future__ import annotations

import csv
import importlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
RATIO_ABS = 1e-6  # LA1131: the traced image-surface height equals the stored DIAM to a millionth
CYLINDER_PART = "LJ1095L1-A"  # Thorlabs cylinder lens (TOROIDAL): no power in x, auto DIAM = +/-y marginal
DIAM_DECIMALS = 4  # the stored DIAM has 13 digits; the R1 review checked 4 decimals
sys.path.insert(0, str(ROOT / "scripts"))
tool = importlib.import_module("batch_semidiameter_oracle")


def _row(part, within, vendor="thorlabs", surf=3):
    return {
        "part": part,
        "vendor": vendor,
        "path": f"{part}.zmx",
        "surf": surf,
        "kind": "STANDARD",
        "auto_diam_mm": 1.0,
        "traced_mm": 1.0,
        "ratio": 1.0,
        "within": within,
        "ring_mm": 1.0,
        "ring_radius_mm": 1.0,
        "ring_complete": True,
        "clipped": False,
        "vers": "120928",
    }


def test_within_tolerance_is_relative_with_an_absolute_floor():
    assert tool.within_tolerance(12.4316, 12.4316 * 1.0049)
    assert not tool.within_tolerance(12.4316, 12.4316 * 1.0051)
    assert tool.within_tolerance(12.4316, 12.4316 * 0.9951)
    assert not tool.within_tolerance(12.4316, 12.4316 * 0.9949)
    assert tool.within_tolerance(1.97e-14, 8e-15)  # a focused image: both ~0, below the floor
    assert not tool.within_tolerance(1.97e-14, 1e-3)


def test_summarize_counts_surfaces_and_files():
    rows = [
        _row("A", True),
        _row("A", True, surf=4),
        _row("B", True),
        _row("B", False, surf=4),
        _row("C", False, vendor="edmundoptics"),
    ]
    out = tool.summarize(rows, ["finite object", "load rejected", "finite object"])
    assert out["n_files"] == 3
    assert out["n_surfaces"] == 5
    assert out["n_within"] == 3
    assert out["fraction"] == pytest.approx(3 / 5)
    assert out["n_files_all_within"] == 1
    assert out["fraction_files"] == pytest.approx(1 / 3)
    assert out["fraction_by_vendor"] == {"edmundoptics": 0.0, "thorlabs": 0.75}
    assert out["excluded"] == {"finite object": 2, "load rejected": 1}
    assert out["target"] == 0.95


def test_summarize_empty_is_nan_not_an_error():
    out = tool.summarize([], [])
    assert out["n_surfaces"] == 0
    assert math.isnan(out["fraction"])
    assert math.isnan(out["fraction_files"])


def _doc(**lines):
    def header_first(keyword):
        fields = lines.get(keyword)
        return None if fields is None else SimpleNamespace(fields=tuple(fields))

    return SimpleNamespace(header_first=header_first)


def test_single_axis_field_detection():
    assert tool.is_single_axis_field(_doc(FTYP="0 0 1 1 0 0 1".split(), XFLN=["0"] * 12, YFLN=["0"] * 12))
    assert tool.is_single_axis_field(_doc())  # no field lines: on axis
    # only the first FTYP-count entries are active fields; trailing slots are placeholders
    assert tool.is_single_axis_field(_doc(FTYP="0 0 1 3".split(), XFLN=["0", "5"], YFLN=["0", "7"]))
    assert not tool.is_single_axis_field(_doc(FTYP="0 0 2 1".split(), XFLN=["0", "5"], YFLN=["0", "0"]))
    assert not tool.is_single_axis_field(_doc(FTYP="0 0 1 1".split(), XFLN=["0"], YFLN=["3.5"]))
    assert not tool.is_single_axis_field(_doc(XFLN=["0", "0.5"], YFLN=["0"]))  # no FTYP: all listed entries


def test_write_report_columns_and_rows(tmp_path):
    rows = [_row("A", True), _row("B", False)]
    out = tool.write_report(rows, tmp_path / "batch")
    assert out.name == "semidiameter_report.csv"
    with out.open(encoding="utf-8", newline="") as fh:
        read = list(csv.DictReader(fh))
    assert list(read[0]) == tool.COLUMNS
    assert [r["part"] for r in read] == ["A", "B"]
    assert [r["within"] for r in read] == ["True", "False"]


def test_evaluate_file_on_a_fixture_lens_matches_its_auto_diam():
    rows, reason = tool.evaluate_file(("thorlabs", "LA1131", ROOT / "tests" / "data" / "zmx" / "LA1131.zmx"))
    assert reason is None
    assert [r["surf"] for r in rows] == [3]  # only the image surface has an auto DIAM
    assert rows[0]["within"]
    assert rows[0]["ratio"] == pytest.approx(1.0, abs=RATIO_ABS)


def test_evaluate_file_excludes_with_a_reason():
    zmx = ROOT / "tests" / "data" / "zmx"
    assert tool.evaluate_file(("t", "x", zmx / "reject_empty.zmx")) == ([], "load rejected")


def test_cylinder_lens_auto_diam_is_the_y_marginal_height_not_the_ring_maximum(data_root):
    from optray.archive.manifest import open_lens_index

    entry = next(e for e in open_lens_index(data_root).search(CYLINDER_PART, limit=5) if e.part == CYLINDER_PART)
    rows, reason = tool.evaluate_file((entry.vendor, entry.part, entry.zmx_path))
    assert reason is None
    image = rows[-1]
    assert image["traced_mm"] == pytest.approx(image["auto_diam_mm"], abs=10.0**-DIAM_DECIMALS)
    assert image["within"]
    # the full ring picks up the unfocused x extent of the line focus (the old metric)
    assert image["ring_mm"] > 5.0 * image["auto_diam_mm"]
    assert not image["clipped"]
    assert image["ring_radius_mm"] > 0.0


def _stub_trace(monkeypatch, reasons_by_radius, row=tool.RING_RAYS):
    """Replace the pupil trace: ``reasons_by_radius(radius)`` -> the RayFailure of bundle row ``row`` (default: the
    first fan ray; OK = all pass)."""
    from types import SimpleNamespace

    import numpy as np

    from optray.contracts.optics_types import RayFailure

    def fake(system, bundle, glass, **_):
        n = len(bundle.pos)
        reason = reasons_by_radius(float(np.max(np.abs(bundle.pos))))
        fail = np.zeros(n, dtype=int)
        fail[row] = int(reason)
        return SimpleNamespace(valid=fail == int(RayFailure.OK), fail_reason=fail)

    import optray.trace.tracer as tracer

    monkeypatch.setattr(tracer, "trace", fake)


def test_pupil_shrinks_only_on_vignetting(monkeypatch):
    from types import SimpleNamespace

    from optray.contracts.optics_types import RayFailure

    system = SimpleNamespace(enpd_mm=10.0, wavelengths_um=(0.55,), primary_wl_index=0)
    _stub_trace(monkeypatch, lambda r: RayFailure.VIGNETTED if r > 3.0 else RayFailure.OK)
    assert tool.marginal_radius(system, None) == pytest.approx(3.0, rel=1e-3)
    _stub_trace(monkeypatch, lambda r: RayFailure.TIR if r > 3.0 else RayFailure.OK)
    with pytest.raises(tool.PupilExcluded, match="missed/TIR"):
        tool.marginal_radius(system, None)
    _stub_trace(monkeypatch, lambda r: RayFailure.VIGNETTED)
    assert tool.marginal_radius(system, None) is None


def test_a_vignetted_ring_ray_does_not_clip_or_exclude_when_the_fan_passes(monkeypatch):
    from optray.contracts.optics_types import RayFailure

    system = SimpleNamespace(enpd_mm=10.0, wavelengths_um=(0.55,), primary_wl_index=0)
    _stub_trace(monkeypatch, lambda r: RayFailure.VIGNETTED, row=0)
    assert tool.marginal_radius(system, None) == 5.0
    _stub_trace(monkeypatch, lambda r: RayFailure.TIR, row=0)
    assert tool.marginal_radius(system, None) == 5.0
    _stub_trace(monkeypatch, lambda r: RayFailure.VIGNETTED if r > 3.0 else RayFailure.OK, row=tool.RING_RAYS + 1)
    assert tool.marginal_radius(system, None) == pytest.approx(3.0, rel=1e-3)


def test_report_rows_carry_the_zmx_version():
    rows, _ = tool.evaluate_file(("thorlabs", "LA1131", ROOT / "tests" / "data" / "zmx" / "LA1131.zmx"))
    assert "vers" in tool.COLUMNS and "vers" in rows[0]


def test_a_partial_ring_is_flagged_not_silently_reported(monkeypatch):
    """I4 R2 #10: when ring rays fail at a surface, ``ring_mm`` is the maximum of the surviving part, so the
    row says so with ``ring_complete`` = False; the fan still decides ``traced_mm``."""
    from dataclasses import replace

    import optray.trace.tracer as tracer
    from optray.glass.catalog import default_glass_provider
    from optray.zmx.load import load_zmx

    glass = default_glass_provider()
    system = load_zmx(ROOT / "tests" / "data" / "zmx" / "LA1131.zmx", glass=glass).system
    real = tracer.trace
    broken = {"surface": None}

    def partial_ring(system, rays, glass, **kw):
        res = real(system, rays, glass, **kw)
        pos = np.array(res.pos)
        if broken["surface"] is not None:
            pos[broken["surface"], : tool.RING_RAYS // 2] = np.nan  # half the ring misses that surface
        return replace(res, pos=pos)

    monkeypatch.setattr(tracer, "trace", partial_ring)
    full, _ = tool.marginal_heights(system, glass)
    assert all(complete for _, _, complete in full.values())
    broken["surface"] = 2
    part, _ = tool.marginal_heights(system, glass)
    assert part[2][2] is False and part[1][2] is True
    assert part[2][0] == full[2][0]  # the fan is untouched
