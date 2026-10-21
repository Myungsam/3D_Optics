"""Lens index over the Thorlabs / Edmund Optics download manifests (reads the CSVs only)."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from optray.contracts.engine_api import ManifestEntry
from optray.util.paths import long_path

_EDMUND_MARKER = re.compile(r"^.*[\\/]edmundoptics[\\/]", re.IGNORECASE)


class LensIndexImpl:
    """In-memory index; ``search`` is a substring scan over precomputed lowercase keys."""

    def __init__(self, entries: list[ManifestEntry]) -> None:
        self._entries = entries
        self._keys = [f"{e.part}\n{e.category}".lower() for e in entries]

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def search(self, term: str, limit: int = 50) -> list[ManifestEntry]:
        needle = term.strip().lower()
        out: list[ManifestEntry] = []
        if limit <= 0:
            return out
        for entry, key in zip(self._entries, self._keys, strict=True):
            if needle in key:
                out.append(entry)
                if len(out) >= limit:
                    break
        return out


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    with long_path(csv_path).open(encoding="utf-8-sig", newline="") as fh:
        return [r for r in csv.DictReader(fh) if (r.get("ZmxPath") or "").strip()]


def _thorlabs_entries(root: Path) -> list[ManifestEntry]:
    base = root / "thorlabs"
    return [
        ManifestEntry(
            "thorlabs",
            r["PartNumber"].strip(),
            r["CategoryPath"].strip(),
            base / r["ZmxPath"].strip().replace("\\", "/"),
        )
        for r in _read_rows(base / "download_manifest.csv")
    ]


def _edmund_entries(root: Path) -> list[ManifestEntry]:
    base = root / "edmundoptics"
    entries = []
    for r in _read_rows(base / "download_manifest.csv"):
        rel = _EDMUND_MARKER.sub("", r["ZmxPath"].strip()).replace("\\", "/")
        entries.append(
            ManifestEntry(
                "edmundoptics",
                r["PartNumber"].strip(),
                r["RelativePath"].strip(),
                base / rel,
            )
        )
    return entries


def open_lens_index(data_root: Path) -> LensIndexImpl:
    """Build the index from ``data_root``'s manifests; duplicate ZMX paths keep the first row."""
    root = Path(data_root)
    seen: set[str] = set()
    unique: list[ManifestEntry] = []
    for entry in _thorlabs_entries(root) + _edmund_entries(root):
        key = str(entry.zmx_path).lower()
        if key not in seen:
            seen.add(key)
            unique.append(entry)
    return LensIndexImpl(unique)
