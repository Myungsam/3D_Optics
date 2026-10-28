"""The only conftest: markers, options, shared fixtures, infra plugins."""

from __future__ import annotations

import pytest

pytest_plugins = ["tests._infra.worktree_guard", "tests._infra.semaphore"]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--perf", action="store_true", help="run performance tests (-m perf)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for flag in ("perf",):
        if config.getoption(f"--{flag}"):
            continue
        skip = pytest.mark.skip(reason=f"needs --{flag}")
        for item in items:
            # item.keywords also holds parent directory names (tests/perf/), so match the marker only.
            if item.get_closest_marker(flag) is not None:
                item.add_marker(skip)


@pytest.fixture
def kor_tmp_path(tmp_path):
    d = tmp_path / "한글_경로 테스트"
    d.mkdir()
    return d
