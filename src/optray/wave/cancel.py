"""Cancel polls inside a wave build (I6 R2: a cancelled 1024² build must end within ``CANCEL_DEADLINE_S``).

The build (``wave/pipeline``) runs inside :func:`scope` with its ``CancelToken``; the long callees (surface operators,
pop4 legs, the Debye / concentric / two-step Fresnel propagators) call :func:`poll` at their loop boundaries, which
raises ``concurrent.futures.CancelledError`` once the scoped token is set. A poll reads the token and nothing else, so
results are unchanged. The scope is per thread: tasks on a thread pool do not see it (polls sit in the calling
thread's loops only), and a call outside any scope never raises. A single FFT or array step is not interrupted.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager

from optray.contracts.wave_types import CancelToken

__all__ = ["poll", "scope"]

_local = threading.local()


@contextmanager
def scope(token: CancelToken | None) -> Iterator[None]:
    """Poll ``token`` in this thread's :func:`poll` calls for the block (None: no token); nests."""
    before = getattr(_local, "token", None)
    _local.token = token
    try:
        yield
    finally:
        _local.token = before


def poll() -> None:
    """Raise ``CancelledError`` when this thread's scoped token is set; no-op without one."""
    token = getattr(_local, "token", None)
    if token is not None and token.is_cancelled():
        raise CancelledError("wave build cancelled")
