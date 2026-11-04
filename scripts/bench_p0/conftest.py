"""pytest setup of ``uv run pytest scripts/bench_p0/tests -n 1``: the lane guards of ``tests/conftest.py``.

This conftest is loaded only when the run names a path under ``scripts/bench_p0``, which pytest treats as an initial
conftest, so ``pytest_plugins`` is allowed here. ``scripts/bench_p0/tests`` must stay without ``__init__.py``: with one,
its modules would be named ``tests.*`` and clash with the repo's ``tests`` package. The plugin list and the slot it
holds are checked by ``tests/test_common.py``.
"""

from __future__ import annotations

pytest_plugins = ["tests._infra.worktree_guard", "tests._infra.semaphore"]
