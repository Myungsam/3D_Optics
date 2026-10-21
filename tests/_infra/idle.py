"""CPU quiet check before perf measurements (plan 4A.1 item 8)."""
from __future__ import annotations

import time

import psutil


class NoisyMachineError(RuntimeError):
    """CPU idle stayed below the threshold until the retry budget ran out."""


def assert_cpu_idle(min_idle: float = 0.90, window_s: float = 5, retry_until_s: float = 600) -> float:
    """Wait until CPU idle >= ``min_idle`` over a ``window_s`` window; return idle_pct (0-100)."""
    deadline = time.monotonic() + retry_until_s
    while True:
        idle_pct = 100.0 - psutil.cpu_percent(interval=window_s)
        if idle_pct >= min_idle * 100:
            return idle_pct
        if time.monotonic() >= deadline:
            raise NoisyMachineError(
                f"noisy: CPU idle {idle_pct:.1f}% < {min_idle * 100:.0f}% for {retry_until_s:g}s"
            )
