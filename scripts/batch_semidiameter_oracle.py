"""F15 diagnostic: Zemax auto DIAM (``semi_diameter_auto``) against our traced marginal ray height.

Over every manifest ZMX that loads ok, has an object at infinity and only on-axis field points,
trace a ring of rays parallel to the global z axis (the marginal rays) of radius ENPD/2, or the widest ring
the apertures pass, and compare the largest radial height on each auto-DIAM surface (in that surface's
local frame) with its DIAM value.
Reports the fraction within ``WITHIN_REL`` (target >= 95 %, not an AC) to ``semidiameter_report.csv``
(default ``%LOCALAPPDATA%/optray/batch``), one row per compared surface, and prints a summary.
Files are taken from the manifest CSVs only (no folder scans).

A DIAM of exactly 0 means Zemax stored no value (many Edmund files): not compared.
Columns: part, vendor, path, surf, kind, auto_diam_mm, traced_mm, ratio, within.
Excluded files (rejected, off-axis or several fields, finite object, no ENPD, ray ring blocked, error)
are counted by reason in the summary and carry no rows.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tomllib
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPORT_NAME = "semidiameter_report.csv"
COLUMNS = ["part", "vendor", "path", "surf", "kind", "auto_diam_mm", "traced_mm", "ratio", "within"]
_CONST = tomllib.loads(
    (Path(__file__).resolve().parents[1] / "tests" / "data" / "ac_constants.toml").read_text(encoding="utf-8")
)["decisions"]["scbd_semantics"]
WITHIN_REL = _CONST["semidiameter_diag_tol_rel"]
"""Relative agreement counted as a match."""
ABS_FLOOR_MM = 1e-6
"""Absolute agreement counted as a match (auto DIAM of a perfectly focused image is ~1e-14 mm)."""
TARGET_FRACTION = _CONST["semidiameter_diag_target_fraction"]
RING_RAYS = 360
MIN_VALID_FRACTION = 0.9
"""A ring with fewer surviving rays at another wavelength is vignetted by explicit apertures: file excluded."""
BISECT_FLOOR = 1e-3
BISECT_ITER = 16
"""A clipped ENPD ring shrinks (relative floor, iterations) to the widest ring the apertures pass."""

def within_tolerance(auto_mm: float, traced_mm: float) -> bool:
    return abs(traced_mm - auto_mm) <= max(WITHIN_REL * abs(auto_mm), ABS_FLOOR_MM)


def is_single_axis_field(doc) -> bool:
    """True when every active field point of the lexed header is (0, 0) (XFLN/YFLN missing = on axis)."""
    ftyp = doc.header_first("FTYP")
    xfln, yfln = doc.header_first("XFLN"), doc.header_first("YFLN")
    columns = [t.fields if t is not None else () for t in (xfln, yfln)]
    n = int(float(ftyp.fields[2])) if ftyp is not None and len(ftyp.fields) >= 3 else max(map(len, columns), default=0)
    return all(float(v) == 0.0 for col in columns for v in col[:n])


def summarize(rows: Iterable[dict], excluded: Iterable[str]) -> dict:
    """Aggregate report rows (dicts with ``part`` and ``within``) and exclusion reasons."""
    rows = list(rows)
    per_file: dict[str, bool] = {}
    for r in rows:
        per_file[r["part"]] = per_file.get(r["part"], True) and bool(r["within"])
    n_within = sum(1 for r in rows if r["within"])
    by_vendor: dict[str, list[bool]] = {}
    for r in rows:
        by_vendor.setdefault(r["vendor"], []).append(bool(r["within"]))
    n_files_ok = sum(per_file.values())
    return {
        "n_files": len(per_file),
        "n_surfaces": len(rows),
        "n_within": n_within,
        "fraction": n_within / len(rows) if rows else math.nan,
        "n_files_all_within": n_files_ok,
        "fraction_files": n_files_ok / len(per_file) if per_file else math.nan,
        "fraction_by_vendor": {v: sum(w) / len(w) for v, w in sorted(by_vendor.items())},
        "target": TARGET_FRACTION,
        "excluded": dict(sorted(Counter(excluded).items())),
    }


def _ring(radius: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 2.0 * math.pi, RING_RAYS, endpoint=False)
    pos = np.stack([radius * np.cos(t), radius * np.sin(t), np.zeros_like(t)], axis=1)
    return pos, np.tile([0.0, 0.0, 1.0], (RING_RAYS, 1))


def marginal_radius(system, glass) -> float | None:
    """Largest ring radius <= ENPD/2 whose rays all survive the explicit apertures (primary wavelength),
    by bisection when the ENPD ring itself is clipped; None if even the smallest ring is blocked."""
    from optray.contracts.optics_types import RayBundle
    from optray.trace.tracer import trace

    wl_um = system.wavelengths_um[system.primary_wl_index]

    def passes(radius: float) -> bool:
        pos, dirs = _ring(radius)
        return bool(trace(system, RayBundle(pos, dirs, wl_um), glass).valid.all())

    hi = system.enpd_mm / 2.0
    if passes(hi):
        return hi
    lo = hi * BISECT_FLOOR
    if not passes(lo):
        return None
    for _ in range(BISECT_ITER):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if passes(mid) else (lo, mid)
    return lo


def marginal_heights(system, glass) -> dict[int, float] | None:
    """Surface index -> largest radial ray height (local frame) of the marginal ring over all active
    wavelengths (Zemax takes the maximum over them), or None if the ring is blocked."""
    from optray.contracts.optics_types import RayBundle
    from optray.geometry.frames import surface_frames
    from optray.trace.tracer import trace

    radius = marginal_radius(system, glass)
    if radius is None:
        return None
    pos, dirs = _ring(radius)
    frames = surface_frames(system)
    heights: dict[int, float] = {}
    for wl_um in system.wavelengths_um:
        res = trace(system, RayBundle(pos, dirs, wl_um), glass)
        if res.valid.sum() < MIN_VALID_FRACTION * RING_RAYS:
            return None
        for k in range(1, len(system.surfaces)):
            m = np.array(frames[k].matrix)
            hit = res.pos[k]
            if not np.all(np.isfinite(m)) or not np.any(np.isfinite(hit[:, 0])):
                continue
            local = (hit - m[:3, 3]) @ m[:3, :2]
            heights[k] = max(heights.get(k, 0.0), float(np.nanmax(np.hypot(local[:, 0], local[:, 1]))))
    return heights


def evaluate_file(task: tuple[str, str, Path]) -> tuple[list[dict], str | None]:
    """(report rows, exclusion reason) of one manifest entry ``(vendor, part, zmx_path)``."""
    vendor, part, path = task
    try:
        from optray.zmx.decode import decode
        from optray.zmx.lexer import lex
        from optray.zmx.load import _default_glass, load_zmx

        result = load_zmx(path)
        if not result.ok:
            return [], "load rejected"
        system = result.system
        if not is_single_axis_field(lex(decode(Path(path).read_bytes(), Path(path)))):
            return [], "off-axis field"
        if not math.isinf(system.surfaces[0].thickness):
            return [], "finite object"
        if not system.enpd_mm or system.enpd_mm <= 0.0:
            return [], "no ENPD"
        heights = marginal_heights(system, _default_glass())
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop a 6,000-file batch
        return [], f"error: {type(exc).__name__}"
    if heights is None:
        return [], "ring vignetted"
    rows = []
    for s in system.surfaces[1:]:
        if not s.semi_diameter_auto or s.semi_diameter <= 0.0 or s.kind == "COORDBRK" or s.index not in heights:
            continue
        traced = heights[s.index]
        rows.append({
            "part": part, "vendor": vendor, "path": str(path), "surf": s.index, "kind": s.kind,
            "auto_diam_mm": s.semi_diameter, "traced_mm": traced,
            "ratio": traced / s.semi_diameter,
            "within": within_tolerance(s.semi_diameter, traced),
        })
    return rows, None


def write_report(rows: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / REPORT_NAME
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out


def run(tasks: list[tuple[str, str, Path]], out_dir: Path, jobs: int = 1) -> dict:
    tasks = sorted(tasks, key=lambda t: (t[0], t[1], str(t[2])))
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(evaluate_file, tasks, chunksize=16))
    else:
        results = [evaluate_file(t) for t in tasks]
    rows = [r for file_rows, _ in results for r in file_rows]
    summary = summarize(rows, (reason for _, reason in results if reason))
    summary["n_entries"] = len(tasks)
    summary["report"] = str(write_report(rows, out_dir))
    return summary


def main(argv: list[str] | None = None) -> int:
    from optray import config
    from optray.archive.manifest import open_lens_index

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=None, help="process only the first N sorted entries")
    ap.add_argument("--out", type=Path, default=config.output_dir() / "batch")
    ap.add_argument("--jobs", type=int, default=1, help="process pool size")
    args = ap.parse_args(argv)

    entries = sorted(open_lens_index(config.data_root()), key=lambda e: (e.vendor, e.part, str(e.zmx_path)))
    if args.limit is not None:
        entries = entries[: args.limit]
    summary = run([(e.vendor, e.part, e.zmx_path) for e in entries], args.out, jobs=args.jobs)
    for key, value in summary.items():
        print(f"{key}: {value}")
    verdict = "meets" if summary["fraction"] >= TARGET_FRACTION else "below"
    print(f"{verdict} the {TARGET_FRACTION:.0%} target (diagnostic, not an AC)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
