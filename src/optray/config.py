"""Runtime locations: data root and output/cache directory."""

from __future__ import annotations

import os
from pathlib import Path

ENV_DATA_ROOT = "OPTRAY_DATA_ROOT"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    return _REPO_ROOT


def data_root() -> Path:
    """User data folder (the GUI's ZMX file-dialog start folder; nothing is scanned).

    Uses OPTRAY_DATA_ROOT when set, otherwise the repository root.
    """
    env = os.environ.get(ENV_DATA_ROOT)
    return Path(env).resolve() if env else _REPO_ROOT


def output_dir() -> Path:
    """Output/cache dir under %LOCALAPPDATA%/optray (kept off OneDrive)."""
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".local" / "share"
    return root / "optray"
