"""The only conftest: markers, options, shared fixtures, infra plugins."""
from __future__ import annotations

import importlib.util

import pytest

from optray import config

# Infra plugins are owned by lane w0-ci; load each only if present.
pytest_plugins = [
    name
    for name in ("tests._infra.worktree_guard", "tests._infra.semaphore")
    if importlib.util.find_spec(name) is not None
]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--archive", action="store_true", help="run archive-wide tests (-m archive)")
    parser.addoption("--perf", action="store_true", help="run performance tests (-m perf)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for flag in ("archive", "perf"):
        if config.getoption(f"--{flag}"):
            continue
        skip = pytest.mark.skip(reason=f"needs --{flag}")
        for item in items:
            if flag in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def data_root():
    root = config.data_root()
    if not root.is_dir():
        pytest.skip(f"data root not found: {root}")
    return root


@pytest.fixture
def kor_tmp_path(tmp_path):
    d = tmp_path / "한글_경로 테스트"
    d.mkdir()
    return d
