"""pytest plugin: abort if ``optray`` is imported from outside this lane's worktree."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def pytest_sessionstart(session: pytest.Session) -> None:
    worktree = os.environ.get("OPTRAY_WORKTREE")
    if not worktree:
        return  # main checkout: no lane isolation to enforce
    try:
        import optray
    except ImportError as exc:
        pytest.exit(f"worktree_guard: cannot import optray ({exc})", returncode=3)
    src = (Path(worktree) / "src").resolve()
    loaded = Path(optray.__file__).resolve()
    if not loaded.is_relative_to(src):
        pytest.exit(
            f"worktree_guard: optray imported from {loaded}, expected inside {src}. "
            "Set UV_PROJECT_ENVIRONMENT to <worktree>/.venv and run `uv sync` (see scripts/team/launch_lane.ps1).",
            returncode=3,
        )
