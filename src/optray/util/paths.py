"""Long-path-safe Path helpers (the project path may contain non-ASCII characters and long vendor paths)."""

from __future__ import annotations

import os
from pathlib import Path

_LONG_PREFIX = "\\\\?\\"
_UNC_LONG_PREFIX = "\\\\?\\UNC\\"
_MAX_PLAIN = 240  # Windows MAX_PATH is 260; leave room for file names


def long_path(path: str | os.PathLike[str]) -> Path:
    """Return an absolute Path usable beyond the Windows 260-char limit.

    On non-Windows or short paths the absolute path is returned unchanged.
    """
    p = Path(os.path.abspath(os.fspath(path)))
    if os.name != "nt":
        return p
    s = str(p)
    if len(s) < _MAX_PLAIN or s.startswith(_LONG_PREFIX):
        return p
    if s.startswith("\\\\"):
        return Path(_UNC_LONG_PREFIX + s[2:])
    return Path(_LONG_PREFIX + s)


def read_text(path: str | os.PathLike[str]) -> str:
    return long_path(path).read_text(encoding="utf-8")


def read_bytes(path: str | os.PathLike[str]) -> bytes:
    return long_path(path).read_bytes()


def exists(path: str | os.PathLike[str]) -> bool:
    return long_path(path).exists()
