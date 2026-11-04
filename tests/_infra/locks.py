"""Cross-process locks shared by every lane (plan 4A.1 items 7-8).

All locks live in one absolute directory outside the worktrees. Each lock is a
1-byte exclusive lock at offset 0 of a file, taken non-blocking and polled by us
(``msvcrt.LK_LOCK`` retries only 10 x 1 s, so it is never used). The OS drops the
lock when the handle closes, so a crashed process leaves no stale lock.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Iterator
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl

N_SLOTS = 6
POLL_S = 0.2
DEFAULT_TIMEOUT_S = 3600.0


class LockTimeout(TimeoutError):
    """A lock or flag was not obtained/cleared within the timeout."""


def lock_dir() -> Path:
    """Lock directory (``OPTRAY_LOCK_DIR`` overrides, used by tests)."""
    override = os.environ.get("OPTRAY_LOCK_DIR")
    if override:
        path = Path(override)
    else:
        base = os.environ.get("LOCALAPPDATA")
        if not base:
            raise RuntimeError("LOCALAPPDATA is not set; set OPTRAY_LOCK_DIR to choose a lock directory")
        path = Path(base) / "optray" / "locks"
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_timeout() -> float:
    return float(os.environ.get("OPTRAY_LOCK_TIMEOUT", DEFAULT_TIMEOUT_S))


class FileLock:
    """Exclusive 1-byte lock on ``lock_dir()/name``."""

    def __init__(self, name: str) -> None:
        self.path = lock_dir() / name
        self._fd: int | None = None

    @property
    def held(self) -> bool:
        return self._fd is not None

    def try_acquire(self) -> bool:
        if self._fd is not None:
            raise RuntimeError(f"{self.path.name} already held by this object")
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT)
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            if os.name == "nt":
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self._fd = fd
        return True

    def acquire(self, timeout: float | None = None) -> None:
        timeout = default_timeout() if timeout is None else timeout
        deadline = time.monotonic() + timeout
        while not self.try_acquire():
            if time.monotonic() >= deadline:
                raise LockTimeout(f"timed out after {timeout:g}s waiting for {self.path}")
            time.sleep(POLL_S)

    def release(self) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            if os.name == "nt":
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass  # closing the handle releases the lock anyway
        finally:
            os.close(fd)

    def __enter__(self) -> FileLock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def slot_lock(index: int) -> FileLock:
    if not 0 <= index < N_SLOTS:
        raise ValueError(f"slot index must be in 0..{N_SLOTS - 1}, got {index}")
    return FileLock(f"pytest-slot-{index}.lock")


def archive_lock() -> FileLock:
    return FileLock("archive.lock")


def gpu_lock() -> FileLock:
    return FileLock("gpu.lock")


# ---- flags (perf-pending, drain) -------------------------------------------


def _pid_alive(pid: int) -> bool:
    try:
        import psutil
    except ImportError:
        return True  # cannot tell; assume alive rather than steal the gate
    return psutil.pid_exists(pid)


def _flag_active(path: Path) -> bool:
    """True if the flag exists and its writer (pid in the file) is still alive."""
    try:
        text = path.read_text().strip()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if text.isdigit() and not _pid_alive(int(text)):
        with contextlib.suppress(OSError):
            path.unlink()
        return False
    return True


def perf_flag_path() -> Path:
    return lock_dir() / "perf-pending.flag"


def drain_flag_path() -> Path:
    return lock_dir() / "drain.flag"


def perf_pending() -> bool:
    return _flag_active(perf_flag_path())


def drain_pending() -> bool:
    return _flag_active(drain_flag_path())


def wait_while_perf_pending(timeout: float | None = None) -> None:
    """Block while a perf measurement is waiting for or holding the machine."""
    timeout = default_timeout() if timeout is None else timeout
    deadline = time.monotonic() + timeout
    while perf_pending():
        if time.monotonic() >= deadline:
            raise LockTimeout(f"timed out after {timeout:g}s waiting for {perf_flag_path()} to clear")
        time.sleep(POLL_S)


# ---- slot groups ------------------------------------------------------------


def _acquire_any_slot(deadline: float) -> FileLock:
    while True:
        for i in range(N_SLOTS):
            lock = slot_lock(i)
            if lock.try_acquire():
                return lock
        if time.monotonic() >= deadline:
            raise LockTimeout("timed out waiting for a free pytest slot")
        time.sleep(POLL_S)


def _take_slots(n: int, timeout: float) -> list[FileLock]:
    deadline = time.monotonic() + timeout
    taken: list[FileLock] = []
    try:
        if n == 1:
            taken.append(_acquire_any_slot(deadline))  # any free slot; fixed slot 0 would serialize everyone
        else:
            for i in range(n):  # ascending order => no circular wait
                lock = slot_lock(i)
                lock.acquire(max(0.0, deadline - time.monotonic()))
                taken.append(lock)
    except BaseException:
        for lock in reversed(taken):
            lock.release()
        raise
    return taken


@contextlib.contextmanager
def acquire_slots(n: int, timeout: float | None = None) -> Iterator[list[int]]:
    """Hold ``n`` pytest slots (ascending order for n > 1); yields the slot indices."""
    if not 1 <= n <= N_SLOTS:
        raise ValueError(f"requested {n} pytest slots, but only {N_SLOTS} exist")
    timeout = default_timeout() if timeout is None else timeout
    taken = _take_slots(n, timeout)
    try:
        yield [int(lock.path.stem.rsplit("-", 1)[1]) for lock in taken]
    finally:
        for lock in reversed(taken):
            lock.release()


@contextlib.contextmanager
def acquire_perf_exclusive(timeout: float | None = None) -> Iterator[None]:
    """flag -> archive.lock -> slots 0..5 -> yield -> release all -> delete flag (only if it still holds our pid).

    Not usable from an xdist worker: the controller holds slots for the whole run, so the wait would last until
    ``timeout``. The perf fixtures fail fast under xdist (``-n 0`` is required)."""
    timeout = default_timeout() if timeout is None else timeout
    deadline = time.monotonic() + timeout
    flag = perf_flag_path()
    flag.write_text(str(os.getpid()))
    held: list[FileLock] = []
    try:
        for lock in [archive_lock(), *(slot_lock(i) for i in range(N_SLOTS))]:
            lock.acquire(max(0.0, deadline - time.monotonic()))
            held.append(lock)
        yield
    finally:
        for lock in reversed(held):
            lock.release()
        with contextlib.suppress(OSError):
            if flag.read_text().strip() == str(os.getpid()):  # a second perf runner may have rewritten it
                flag.unlink()
