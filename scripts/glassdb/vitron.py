"""Convert the refractiveindex.info VITRON IR chalcogenide specs into ``data/glass/parts/vitron.json``.

Input: ``database/data/specs/vitron/infrared/*.yml`` (IG2..IG6) under the read-only raw cache
(``$OPTRAY_GLASSDB_RAW``, default ``%LOCALAPPDATA%/optray/glassdb-raw/c5c2f188``).

Rules (I0 decisions F-glass-1..5):
- Per file, the first DATA entry whose type is ``formula 1..9``, ``tabulated n`` or
  ``tabulated nk`` is used. ``tabulated k`` and ``tabulated n2`` are skipped.
  A second usable entry is dropped with a warning on stderr.
- ``tabulated`` wavelength range = (first, last) table wavelength; ``tabulated nk`` keeps n only.
- ``coefficients`` are the raw YAML list, leading c0 included.
- A file with no usable entry is left out of the output.

Catalog token: ``VITRON`` (ZMX VIG06 reaches IG6 through a proxy alias in aliases.toml).

Output: a JSON list sorted by glass name, each item ``{"record": GlassRecord fields,
"provenance": {...}}``. The bytes are deterministic for a given raw cache.

Usage: ``python scripts/glassdb/vitron.py [--raw DIR] [--out FILE]``
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

GLASS_DB_COMMIT = "c5c2f188e848453def5970e347399d653df2ffc2"
CATALOG = "VITRON"
LICENSE_ID = "CC0-1.0"
FORMULA_TYPES = tuple(f"formula {i}" for i in range(1, 10))
TABULATED_TYPES = ("tabulated n", "tabulated nk")
SPECS_SUBDIR = Path("database") / "data" / "specs" / "vitron" / "infrared"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data" / "glass" / "parts" / "vitron.json"


def default_raw() -> Path:
    env = os.environ.get("OPTRAY_GLASSDB_RAW")
    if env:
        return Path(env)
    return Path(os.environ["LOCALAPPDATA"]) / "optray" / "glassdb-raw" / GLASS_DB_COMMIT[:8]


def convert(yml: Path) -> tuple[dict | None, list[str]]:
    """Return (item or None when no usable entry, warnings) for one spec file."""
    doc = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
    usable = [e for e in doc.get("DATA") or [] if e.get("type") in FORMULA_TYPES + TABULATED_TYPES]
    warnings = []
    if not usable:
        return None, [f"{yml.name}: no usable entry (formula / tabulated n / tabulated nk)"]
    entry = usable[0]
    if len(usable) > 1:
        warnings.append(f"{yml.name}: {len(usable) - 1} extra usable entr(ies) ignored")

    if entry["type"] in FORMULA_TYPES:
        lo, hi = (float(x) for x in str(entry["wavelength_range"]).split())
        coefficients = [float(x) for x in str(entry["coefficients"]).split()]
        tabulated = []
    else:
        rows = [line.split() for line in str(entry["data"]).splitlines() if line.strip()]
        tabulated = [[float(r[0]), float(r[1])] for r in rows]
        lo, hi = tabulated[0][0], tabulated[-1][0]
        if any(b[0] <= a[0] for a, b in zip(tabulated, tabulated[1:], strict=False)):
            raise ValueError(f"{yml.name}: tabulated wavelengths are not increasing")
        coefficients = []

    item = {
        "record": {
            "name": yml.stem,
            "catalog": CATALOG,
            "db_path": f"specs/vitron/infrared/{yml.name}",
            "formula": entry["type"],
            "coefficients": coefficients,
            "wl_range_um": [lo, hi],
            "tabulated": tabulated,
            "birefringent": False,
        },
        "provenance": {
            "db_commit": GLASS_DB_COMMIT,
            "db_path": f"database/data/specs/vitron/infrared/{yml.name}",
            "license": LICENSE_ID,
        },
    }
    return item, warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=None, help="raw DB cache root")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON path")
    args = parser.parse_args(argv)

    raw = args.raw or default_raw()
    infrared = raw / SPECS_SUBDIR
    if not infrared.is_dir():
        print(f"error: VITRON specs not found: {infrared}", file=sys.stderr)
        return 1

    items = []
    for yml in sorted(infrared.glob("*.yml"), key=lambda p: p.stem):
        item, warnings = convert(yml)
        for message in warnings:
            print(f"warning: {message}", file=sys.stderr)
        if item is not None:
            items.append(item)

    text = json.dumps(items, indent=2, ensure_ascii=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(text.encode("utf-8"))
    print(f"wrote {len(items)} glasses to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
