"""F15 diagnostic: Zemax auto DIAM (``semi_diameter_auto``) against our traced marginal ray height.

Over every manifest ZMX that loads ok, has an object at infinity and only on-axis field points,
trace the two edge-of-pupil rays Px = 0, Py = +/-1 (parallel to the global z axis, centred on it, radius
ENPD/2) and compare the largest radial height on each auto-DIAM surface (in that surface's local
frame) with its DIAM value. Zemax stores the +/-y marginal height, not a full-ring maximum: a cylinder
lens has no power in x, so its ring maximum is the unfocused x extent. A 360-ray ring of the same radius
is traced alongside and its maximum is written as the extra column ``ring_mm`` (a diagnostic: only the fan
rays decide clipping and exclusion; ``vers`` is the ZMX VERS, to split fan and ring rules by version).
If the explicit apertures clip the pupil (VIGNETTED), the radius shrinks to the widest pupil they pass and
``ring_radius_mm`` records it; any other ray failure (missed, TIR, no convergence), at any wavelength,
excludes the file.
Reports the fraction within ``WITHIN_REL`` (target >= 95 %, not an AC) to ``semidiameter_report.csv``
(default ``%LOCALAPPDATA%/optray/batch``), one row per compared surface, and prints a summary.
Files are taken from the manifest CSVs only (no folder scans).

A DIAM of exactly 0 means Zemax stored no value (many Edmund files): not compared.
Columns: part, vendor, path, surf, kind, auto_diam_mm, traced_mm, ratio, within, ring_mm, ring_radius_mm,
ring_complete, clipped, vers (``ring_radius_mm`` is the pupil radius used; ``ring_complete`` is False when a ring
ray failed at that surface, so ``ring_mm`` is the maximum of the surviving part; ``clipped`` when the radius
is below ENPD/2).
Excluded files (rejected, off-axis or several fields, finite object, no ENPD, pupil blocked, ray failure, error)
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
COLUMNS = [
    "part",
    "vendor",
    "path",
    "surf",
    "kind",
    "auto_diam_mm",
    "traced_mm",
    "ratio",
    "within",
    "ring_mm",
    "ring_radius_mm",
    "ring_complete",
    "clipped",
    "vers",
]
_CONST = tomllib.loads(
    (Path(__file__).resolve().parents[1] / "tests" / "data" / "ac_constants.toml").read_text(encoding="utf-8")
)["decisions"]["scbd_semantics"]
WITHIN_REL = _CONST["semidiameter_diag_tol_rel"]
"""Relative agreement counted as a match."""
ABS_FLOOR_MM = 1e-6
"""Absolute agreement counted as a match (auto DIAM of a perfectly focused image is ~1e-14 mm)."""
TARGET_FRACTION = _CONST["semidiameter_diag_target_fraction"]
RING_RAYS = 360
FAN_Y_ROWS = slice(RING_RAYS, RING_RAYS + 2)
"""Rows of the traced bundle holding the Py = +/-1 marginal rays (after the ring)."""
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


class PupilExcluded(Exception):
    """A pupil trace failed for a reason other than an explicit aperture; ``str`` is the exclusion reason."""


def _pupil(radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Ring of RING_RAYS rays at ``radius`` followed by the Py = +/-1 rays (0, +/-radius), all along +z."""
    t = np.linspace(0.0, 2.0 * math.pi, RING_RAYS, endpoint=False)
    ring = np.stack([radius * np.cos(t), radius * np.sin(t), np.zeros_like(t)], axis=1)
    fan = np.array([[0.0, radius, 0.0], [0.0, -radius, 0.0]])
    pos = np.concatenate([ring, fan])
    return pos, np.tile([0.0, 0.0, 1.0], (len(pos), 1))


def _trace_pupil(system, glass, radius: float, wl_um: float):
    """Trace the pupil bundle; ``None`` when an explicit aperture blocks a fan ray, else the TraceResult.
    Raises PupilExcluded for any other failure (a shrunk pupil would not cure a missed or TIR ray)."""
    from optray.contracts.optics_types import RayBundle, RayFailure
    from optray.trace.tracer import trace

    pos, dirs = _pupil(radius)
    res = trace(system, RayBundle(pos, dirs, wl_um), glass)
    fan = ~res.valid[FAN_Y_ROWS]  # the fan rays decide; a failed ring ray only affects the ring diagnostic
    reasons = {RayFailure(int(r)) for r in res.fail_reason[FAN_Y_ROWS][fan]}
    if reasons - {RayFailure.VIGNETTED}:
        raise PupilExcluded("ray failure (missed/TIR)")
    return None if reasons else res


def marginal_radius(system, glass) -> float | None:
    """Largest pupil radius <= ENPD/2 whose two fan rays (Py = +/-1) survive the explicit apertures (primary
    wavelength), by bisection when the ENPD pupil itself is clipped; None if even the smallest pupil is blocked."""
    wl_um = system.wavelengths_um[system.primary_wl_index]
    hi = system.enpd_mm / 2.0
    if _trace_pupil(system, glass, hi, wl_um) is not None:
        return hi
    lo = hi * BISECT_FLOOR
    if _trace_pupil(system, glass, lo, wl_um) is None:
        return None
    for _ in range(BISECT_ITER):
        mid = 0.5 * (lo + hi)
        if _trace_pupil(system, glass, mid, wl_um) is not None:
            lo = mid
        else:
            hi = mid
    return lo


def marginal_heights(system, glass) -> tuple[dict[int, tuple[float, float, bool]], float] | None:
    """(surface index -> (fan_mm, ring_mm, ring_complete), pupil radius), or None if the pupil is blocked.

    ``fan_mm`` is the largest local radial height of the Py = +/-1 rays and ``ring_mm`` that of the full
    ring, each maximised over all active wavelengths (Zemax takes the maximum over them). ``ring_complete`` is
    False when a ring ray missed that surface at any wavelength (``ring_mm`` is then the surviving maximum).
    A fan ray that fails at any wavelength excludes the file (PupilExcluded; a vignetted one reads "pupil
    vignetted"); failed ring rays never do.
    """
    from optray.geometry.frames import surface_frames

    radius = marginal_radius(system, glass)
    if radius is None:
        return None
    frames = surface_frames(system)
    heights: dict[int, tuple[float, float, bool]] = {}
    for wl_um in system.wavelengths_um:
        res = _trace_pupil(system, glass, radius, wl_um)
        if res is None:
            raise PupilExcluded("pupil vignetted at another wavelength")
        for k in range(1, len(system.surfaces)):
            m = np.array(frames[k].matrix)
            hit = res.pos[k]
            if not np.all(np.isfinite(m)) or not np.any(np.isfinite(hit[:, 0])):
                continue
            local = (hit - m[:3, 3]) @ m[:3, :2]
            radial = np.hypot(local[:, 0], local[:, 1])
            ring_radial = radial[:RING_RAYS]
            fan = float(np.nanmax(radial[FAN_Y_ROWS]))
            ring = float(np.nanmax(ring_radial)) if np.any(np.isfinite(ring_radial)) else 0.0
            complete = bool(np.all(np.isfinite(ring_radial)))
            old_fan, old_ring, old_complete = heights.get(k, (0.0, 0.0, True))
            heights[k] = (max(old_fan, fan), max(old_ring, ring), old_complete and complete)
    return heights, radius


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
        found = marginal_heights(system, _default_glass())
    except PupilExcluded as exc:
        return [], str(exc)
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop a 6,000-file batch
        return [], f"error: {type(exc).__name__}"
    if found is None:
        return [], "pupil vignetted"
    heights, radius = found
    clipped = radius < system.enpd_mm / 2.0
    rows = []
    for s in system.surfaces[1:]:
        if not s.semi_diameter_auto or s.semi_diameter <= 0.0 or s.kind == "COORDBRK" or s.index not in heights:
            continue
        traced, ring, ring_complete = heights[s.index]
        rows.append(
            {
                "part": part,
                "vendor": vendor,
                "path": str(path),
                "surf": s.index,
                "kind": s.kind,
                "auto_diam_mm": s.semi_diameter,
                "traced_mm": traced,
                "ratio": traced / s.semi_diameter,
                "within": within_tolerance(s.semi_diameter, traced),
                "ring_mm": ring,
                "ring_radius_mm": radius,
                "ring_complete": ring_complete,
                "clipped": clipped,
                "vers": system.vers,
            }
        )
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
