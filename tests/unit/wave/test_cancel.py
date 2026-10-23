"""wave/cancel: the per-thread cancel scope that long wave callees poll (I6 R2)."""

import threading
from concurrent.futures import CancelledError

import pytest

from optray.wave import cancel


class _Token:
    def __init__(self, cancelled=False):
        self.cancelled = cancelled
        self.polls = 0

    def is_cancelled(self):
        self.polls += 1
        return self.cancelled


def test_poll_outside_a_scope_or_with_no_token_never_raises():
    cancel.poll()
    with cancel.scope(None):
        cancel.poll()


def test_poll_raises_once_the_scoped_token_is_set_and_reads_it_each_time():
    token = _Token()
    with cancel.scope(token):
        cancel.poll()
        token.cancelled = True
        with pytest.raises(CancelledError):
            cancel.poll()
    assert token.polls == 2
    cancel.poll()  # the scope ended


def test_scopes_nest_and_restore():
    outer, inner = _Token(), _Token(cancelled=True)
    with cancel.scope(outer):
        with cancel.scope(inner), pytest.raises(CancelledError):
            cancel.poll()
        cancel.poll()
    assert outer.polls == 1 and inner.polls == 1


def test_the_scope_is_per_thread():
    """A pool task or another thread does not see the caller's token (polls belong in the calling thread's loops)."""
    token, seen = _Token(cancelled=True), []

    def other():
        try:
            cancel.poll()
            seen.append("clear")
        except CancelledError:
            seen.append("raised")

    with cancel.scope(token):
        worker = threading.Thread(target=other)
        worker.start()
        worker.join()
    assert seen == ["clear"] and token.polls == 0
