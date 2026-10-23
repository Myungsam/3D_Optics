"""pytest plugin: hold pytest slots for the whole session (xdist controller only).

A controller takes as many slots as it has xdist workers (``-n 0``/none -> 1).
Workers (PYTEST_XDIST_WORKER set) take nothing, so ``-n 6`` cannot deadlock by
asking for controller + 6 workers. ``OPTRAY_NO_SLOTS=1`` opts out entirely.
"""

from __future__ import annotations

import contextlib
import os

import pytest

from tests._infra import locks

_stack: contextlib.ExitStack | None = None


def _requested_slots(config: pytest.Config) -> int:
    n = getattr(config.option, "numprocesses", None)
    if isinstance(n, str):  # "auto"/"logical" if xdist has not resolved it yet
        try:
            from xdist.plugin import parse_numprocesses

            n = parse_numprocesses(n)
        except Exception:
            n = os.cpu_count() or 1
    return max(1, int(n or 0))


def pytest_sessionstart(session: pytest.Session) -> None:
    global _stack
    if os.environ.get("PYTEST_XDIST_WORKER") or os.environ.get("OPTRAY_NO_SLOTS") == "1":
        return
    n = _requested_slots(session.config)
    if n > locks.N_SLOTS:
        pytest.exit(f"semaphore: -n resolves to {n} workers but only {locks.N_SLOTS} pytest slots exist", returncode=3)
    stack = contextlib.ExitStack()
    try:
        locks.wait_while_perf_pending()
        stack.enter_context(locks.acquire_slots(n))
    except locks.LockTimeout as exc:
        pytest.exit(f"semaphore: {exc}", returncode=3)
    _stack = stack


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    global _stack
    if _stack is not None:
        _stack.close()
        _stack = None
