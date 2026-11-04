from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests._infra import locks

REPO_ROOT = Path(__file__).resolve().parents[3]

# Child process: hold the requested slots until stdin gets a line.
_HOLDER = """
import sys
from tests._infra import locks
with locks.acquire_slots(int(sys.argv[1]), timeout=30) as idx:
    print("held", *idx, flush=True)
    sys.stdin.readline()
"""
_TRY_SLOT = """
import sys
from tests._infra import locks
try:
    locks.slot_lock(int(sys.argv[1])).acquire(timeout=float(sys.argv[2]))
except locks.LockTimeout:
    sys.exit(3)
"""


@pytest.fixture(autouse=True)
def lock_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTRAY_LOCK_DIR", str(tmp_path))
    monkeypatch.setenv("OPTRAY_LOCK_TIMEOUT", "30")
    return tmp_path


class Holder:
    def __init__(self, n: int = 1) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _HOLDER, str(n)],
            cwd=REPO_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        parts = self.proc.stdout.readline().split()
        assert parts and parts[0] == "held", "holder failed to start"
        self.slots = [int(p) for p in parts[1:]]

    def release(self) -> None:
        self.proc.stdin.write("\n")
        self.proc.stdin.flush()
        self.proc.wait(timeout=10)


def try_slot_in_subprocess(index: int, timeout: float) -> int:
    return subprocess.run([sys.executable, "-c", _TRY_SLOT, str(index), str(timeout)], cwd=REPO_ROOT).returncode


def test_two_processes_contend_for_same_slot():
    holder = Holder(1)
    slot = holder.slots[0]
    try:
        assert try_slot_in_subprocess(slot, 0.6) == 3  # blocked while held
    finally:
        holder.release()
    assert try_slot_in_subprocess(slot, 5) == 0  # free after the holder exits


def test_single_slot_request_takes_any_free_slot():
    holder = Holder(1)
    try:
        with locks.acquire_slots(1, timeout=5) as idx:
            assert idx != holder.slots
    finally:
        holder.release()


def test_acquire_slots_ascending_and_released_on_failure():
    with locks.acquire_slots(3) as idx:
        assert idx == [0, 1, 2]
    blocker = locks.slot_lock(1)
    blocker.acquire(timeout=1)
    try:
        with pytest.raises(locks.LockTimeout):
            with locks.acquire_slots(3, timeout=0.8):
                pass
        # slot 0 was taken first, then given back when slot 1 timed out
        probe = locks.slot_lock(0)
        assert probe.try_acquire()
        probe.release()
    finally:
        blocker.release()


def test_acquire_slots_rejects_more_than_available():
    with pytest.raises(ValueError):
        with locks.acquire_slots(locks.N_SLOTS + 1):
            pass


def test_perf_exclusive_waits_for_held_slot():
    holder = Holder(1)
    done = threading.Event()

    def perf():
        with locks.acquire_perf_exclusive(timeout=20):
            assert not locks.archive_lock().try_acquire()  # we hold it
            done.set()

    t = threading.Thread(target=perf)
    t.start()
    try:
        time.sleep(1.0)
        assert not done.is_set()
        assert locks.perf_pending()
    finally:
        holder.release()
    t.join(timeout=20)
    assert done.is_set()
    assert not locks.perf_pending()


def test_perf_pending_blocks_new_session():
    locks.perf_flag_path().write_text(str(__import__("os").getpid()))
    with pytest.raises(locks.LockTimeout):
        locks.wait_while_perf_pending(timeout=0.6)
    locks.perf_flag_path().unlink()
    locks.wait_while_perf_pending(timeout=0.6)


def test_stale_perf_flag_is_ignored():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    locks.perf_flag_path().write_text(str(proc.pid))
    assert not locks.perf_pending()
    assert not locks.perf_flag_path().exists()


def test_no_deadlock_between_perf_and_six_slot_holders():
    holders = [Holder(1) for _ in range(locks.N_SLOTS)]
    assert sorted(s for h in holders for s in h.slots) == list(range(locks.N_SLOTS))
    perf_done = threading.Event()
    late_session = threading.Event()

    def perf():
        with locks.acquire_perf_exclusive(timeout=30):
            perf_done.set()

    def new_session():
        locks.wait_while_perf_pending(timeout=30)
        with locks.acquire_slots(1, timeout=30):
            assert perf_done.is_set()  # only got in after perf finished
            late_session.set()

    t_perf = threading.Thread(target=perf)
    t_perf.start()
    time.sleep(0.5)  # let the flag appear
    t_new = threading.Thread(target=new_session)
    t_new.start()
    time.sleep(0.5)
    assert not perf_done.is_set() and not late_session.is_set()
    for h in holders:
        h.release()
    t_perf.join(timeout=30)
    t_new.join(timeout=30)
    assert perf_done.is_set() and late_session.is_set()


def test_perf_exclusive_leaves_a_flag_overwritten_by_another_runner():
    """A second perf runner rewrites the flag with its pid; the first one's exit must not clear it."""
    other = str(os.getppid())  # a live pid that is not ours
    with locks.acquire_perf_exclusive(timeout=20):
        locks.perf_flag_path().write_text(other)
    try:
        assert locks.perf_flag_path().read_text() == other
        assert locks.perf_pending()
    finally:
        locks.perf_flag_path().unlink()


def test_perf_exclusive_removes_its_own_flag():
    with locks.acquire_perf_exclusive(timeout=20):
        assert locks.perf_flag_path().read_text() == str(os.getpid())
    assert not locks.perf_flag_path().exists()


def test_gpu_lock_is_one_file_shared_between_processes(lock_dir):
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from tests._infra import locks\n"
            "with locks.gpu_lock():\n"
            "    print('held', flush=True)\n"
            "    sys.stdin.readline()\n",
        ],
        cwd=REPO_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout.readline().strip() == "held"
    assert locks.gpu_lock().path == lock_dir.resolve() / "gpu.lock"
    try:
        with pytest.raises(locks.LockTimeout):
            locks.gpu_lock().acquire(timeout=0.6)  # blocked while the other process holds it
    finally:
        holder.stdin.write("\n")
        holder.stdin.flush()
        holder.wait(timeout=10)
    probe = locks.gpu_lock()
    assert probe.try_acquire()  # free once the holder exits
    probe.release()


def test_gpu_lock_is_independent_of_slots_and_perf():
    gpu = locks.gpu_lock()
    assert gpu.try_acquire()
    try:
        with locks.acquire_slots(locks.N_SLOTS, timeout=1):  # no slot is the GPU lock
            pass
        with locks.acquire_perf_exclusive(timeout=5):  # perf waits for the GPU only when a caller also asks for it
            pass
    finally:
        gpu.release()
