"""Convert the CDGM part of the refractiveindex.info DB into data/glass/parts/cdgm.json.

Reads ``database/data/specs/cdgm/optical/*.yml`` under the raw cache and writes a JSON list of
``{"record": GlassRecord fields, "provenance": {...}}`` objects, sorted by glass name.

DATA entry rules (F-glass-1..5): the first entry whose type is ``formula N``, ``tabulated n`` or
``tabulated nk`` is used (``tabulated nk`` keeps the n column only). ``tabulated k`` and
``tabulated n2`` are not refractive-index data and are skipped. A glass with no usable entry is
left out of the output. Coefficients are the raw YAML values, with no re-indexing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

CATALOG = "CDGM"
DB_COMMIT = "c5c2f188e848453def5970e347399d653df2ffc2"
LICENSE = "CC0-1.0"
SPECS_SUBDIR = Path("database/data/specs/cdgm/optical")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "data" / "glass" / "parts" / "cdgm.json"


def default_raw_root() -> Path:
    """Directory that contains ``database/``. ``OPTRAY_GLASSDB_RAW`` overrides the default."""
    env = os.environ.get("OPTRAY_GLASSDB_RAW")
    if env:
        return Path(env)
    local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local) / "optray" / "glassdb-raw" / DB_COMMIT[:8]


def usable(entry: dict) -> bool:
    kind = entry.get("type", "")
    return kind.startswith("formula ") or kind in ("tabulated n", "tabulated nk")


def build_record(name: str, file_name: str, entry: dict) -> dict:
    """Return ``dataclasses.asdict``-ordered GlassRecord fields for one DATA entry."""
    if entry["type"].startswith("formula "):
        lo, hi = (float(x) for x in entry["wavelength_range"].split())
        coefficients = [float(x) for x in entry["coefficients"].split()]
        tabulated = []
    else:
        # Tabulated: wl_range_um is (first, last) table wavelength, no extrapolation (F-glass-2).
        rows = []
        for line in entry["data"].splitlines():
            fields = line.split()
            if fields:
                rows.append([float(fields[0]), float(fields[1])])
        lo, hi = rows[0][0], rows[-1][0]
        coefficients = []
        tabulated = rows
    return {
        "name": name,
        "catalog": CATALOG,
        "db_path": f"specs/cdgm/optical/{file_name}",
        "formula": entry["type"],
        "coefficients": coefficients,
        "wl_range_um": [lo, hi],
        "tabulated": tabulated,
        "birefringent": False,
    }


def convert(specs: Path, warnings: list[str]) -> list[dict]:
    entries = []
    for path in sorted(specs.glob("*.yml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        found = [e for e in data.get("DATA") or [] if usable(e)]
        if not found:
            continue
        if len(found) > 1:
            warnings.append(f"{path.name}: {len(found)} usable DATA entries, using first ({found[0]['type']})")
        name = path.stem
        record = build_record(name, path.name, found[0])
        entries.append(
            {
                "record": record,
                "provenance": {
                    "db_commit": DB_COMMIT,
                    "db_path": f"database/data/specs/cdgm/optical/{path.name}",
                    "license": LICENSE,
                },
            }
        )
    return sorted(entries, key=lambda e: e["record"]["name"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert CDGM refractiveindex.info specs to parts/cdgm.json.")
    parser.add_argument("--raw", type=Path, default=None, help="directory that contains database/")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    raw = args.raw or default_raw_root()
    specs = raw / SPECS_SUBDIR
    if not specs.is_dir():
        raise SystemExit(f"CDGM specs not found: {specs}")

    warnings: list[str] = []
    entries = convert(specs, warnings)
    for message in warnings:
        print(f"warning: {message}", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(entries, indent=2, ensure_ascii=False) + "\n"
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"wrote {len(entries)} CDGM records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
