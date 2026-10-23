"""Lens index over the Thorlabs / Edmund Optics download manifests (reads the CSVs only)."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from optray.contracts.engine_api import ManifestEntry
from optray.util.paths import long_path

_DRIVE = re.compile(r"^(?:[A-Za-z]:|[\\/])")


def _rebase(base: Path, vendor: str, raw: str, fallback_dir: str) -> Path:
    """``raw`` ZmxPath under ``base``. A path recorded on another machine (drive letter or root)
    is cut at the vendor folder; without that marker it falls back to ``fallback_dir`` plus the
    last two components (part folder, file), so ``/`` never discards ``base``."""
    rel = raw.strip().replace("\\", "/")
    if _DRIVE.match(rel):
        marked = re.sub(rf"^.*/{vendor}/", "", rel, flags=re.IGNORECASE)
        if marked != rel:
            rel = marked
        else:
            rel = "/".join([fallback_dir.replace("\\", "/"), *rel.split("/")[-2:]])
    return base / rel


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
        if limit <= 0:
            return []
        # Rank 0 exact part, 1 part prefix, 2 other substring hit; stable within a rank.
        buckets: tuple[list[ManifestEntry], list[ManifestEntry], list[ManifestEntry]] = ([], [], [])
        for entry, key in zip(self._entries, self._keys, strict=True):
            if needle not in key:
                continue
            part = key.partition("\n")[0]
            rank = 0 if part == needle else 1 if part.startswith(needle) else 2
            buckets[rank].append(entry)
        return [*buckets[0], *buckets[1], *buckets[2]][:limit]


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
            _rebase(base, "thorlabs", r["ZmxPath"], r["CategoryPath"]),
        )
        for r in _read_rows(base / "download_manifest.csv")
    ]


def _edmund_entries(root: Path) -> list[ManifestEntry]:
    base = root / "edmundoptics"
    entries = []
    for r in _read_rows(base / "download_manifest.csv"):
        entries.append(
            ManifestEntry(
                "edmundoptics",
                r["PartNumber"].strip(),
                r["RelativePath"].strip(),
                _rebase(base, "edmundoptics", r["ZmxPath"], r["RelativePath"].strip()),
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
