"""Shared FFT layer of the wave propagators (W6 perf-fft, plan R3/R8).

- ``workers()``: the ``scipy.fft.set_workers`` context of the calling thread (the scheduler sets it per lane,
  F-asm-8), capped at ``MAX_WORKERS`` so two lanes stay within 8 cores (R8). ``fft2``/``ifft2`` pass it on.
- ``padded_shape``: zero padding for a linear convolution, rounded up to ``scipy.fft.next_fast_len``; ``pad = 1``
  keeps the circular grid unchanged.
- ``kernel_cache``: process-wide, thread-safe LRU of transfer kernels bounded in bytes. Keys come from
  ``kernel_key`` = (kind, padded shape, dx, dy, λ0, dz, medium index, *extra): a kernel is reused only on an
  exact match, so a hit returns the same values a fresh build would. Stored arrays are read-only.

No pyfftw or other new dependency (W6 binding decision); precision follows the input (complex64 fields stay
complex64, contract ``FIELD_DTYPE``).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import NamedTuple, TypeVar

import numpy as np
import scipy.fft as sfft

from optray.contracts.wave_types import Medium

MAX_WORKERS = 4
"""R8: at most 4 FFT threads per call (2 scheduler lanes × 4 ≤ 8 cores)."""

KERNEL_CACHE_BYTES = 256 * 2**20
"""Budget of ``kernel_cache``: 8 kernels of a 2048² complex64 padded grid (n = 1024, pad 2)."""

T = TypeVar("T")


def workers() -> int:
    """FFT worker count for this thread: the caller's ``set_workers`` context, at most ``MAX_WORKERS``."""
    return max(1, min(sfft.get_workers(), MAX_WORKERS))


def fft2(x: np.ndarray, *, overwrite_x: bool = False) -> np.ndarray:
    return sfft.fft2(x, overwrite_x=overwrite_x, workers=workers())


def ifft2(x: np.ndarray, *, overwrite_x: bool = False) -> np.ndarray:
    return sfft.ifft2(x, overwrite_x=overwrite_x, workers=workers())


def padded_shape(shape: tuple[int, int], pad: int) -> tuple[int, int]:
    """FFT grid for ``shape``: unchanged for ``pad = 1`` (circular), else ``next_fast_len(pad·n)`` per axis."""
    if pad < 1:
        raise ValueError(f"pad must be >= 1, got {pad}")
    if pad == 1:
        return (int(shape[0]), int(shape[1]))
    return (sfft.next_fast_len(pad * int(shape[0])), sfft.next_fast_len(pad * int(shape[1])))


def kernel_key(
    kind: str,
    shape: tuple[int, int],
    dx: float,
    dy: float,
    wl0_mm: float,
    dz: float,
    medium: Medium,
    *extra: Hashable,
) -> tuple:
    """Cache key of a transfer kernel. The medium enters by its index only (``glass_name`` feeds warnings)."""
    return (
        kind,
        (int(shape[0]), int(shape[1])),
        float(dx),
        float(dy),
        float(wl0_mm),
        float(dz),
        float(medium.n),
        *extra,
    )


class CacheInfo(NamedTuple):
    hits: int
    misses: int
    entries: int
    nbytes: int


def _freeze(value):
    """Mark every ndarray in ``value`` (an array or a tuple) read-only; return its total size in bytes."""
    items = value if isinstance(value, tuple) else (value,)
    nbytes = 0
    for item in items:
        if isinstance(item, np.ndarray):
            item.flags.writeable = False
            nbytes += item.nbytes
    return nbytes


class KernelCache:
    """Thread-safe LRU of built kernels, bounded by the total ``nbytes`` of their arrays.

    ``get`` builds outside the lock; when two threads build the same key, the first stored value wins and both
    return it. An entry larger than ``max_bytes`` is returned without being stored.
    """

    def __init__(self, max_bytes: int = KERNEL_CACHE_BYTES) -> None:
        self.max_bytes = int(max_bytes)
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple, tuple[object, int]] = OrderedDict()
        self._nbytes = 0
        self._hits = 0
        self._misses = 0

    def get(self, key: tuple, build: Callable[[], T]) -> T:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                return entry[0]  # type: ignore[return-value]
            self._misses += 1
        value = build()
        nbytes = _freeze(value)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:  # another thread stored it meanwhile
                self._entries.move_to_end(key)
                return entry[0]  # type: ignore[return-value]
            if nbytes > self.max_bytes:
                return value
            while self._entries and self._nbytes + nbytes > self.max_bytes:
                _, (_, old) = self._entries.popitem(last=False)
                self._nbytes -= old
            self._entries[key] = (value, nbytes)
            self._nbytes += nbytes
        return value

    def info(self) -> CacheInfo:
        with self._lock:
            return CacheInfo(self._hits, self._misses, len(self._entries), self._nbytes)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._nbytes = self._hits = self._misses = 0


kernel_cache = KernelCache()
"""Process-wide transfer-kernel cache shared by all propagators and both scheduler lanes."""
