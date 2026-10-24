"""Shared FFT layer of the wave propagators (W6 perf-fft, plan R3/R8).

- Threads, not FFT workers (R8 = threads). On this build (scipy 1.18.1 duccfft, Windows) ``scipy.fft``'s ``workers``
  gives no speedup at any value, while Python threads do: numpy and duccfft release the GIL (W6 workers study).
  ``workers()`` still caps the ``set_workers`` context at ``MAX_WORKERS``; that is harmless and changes nothing.
- One thread budget, owned here: ``fft_threads()`` is the number of threads the calling thread may use for split
  work. It is 1 inside a pool worker, ``fft_threads_scope(n)`` overrides it per thread, and the default is
  ``FFT_THREADS_DEFAULT`` (4). A caller that runs its own worker pool (patch or mode pools) runs each task under
  ``fft_threads_scope(1)``, so pools never nest (3 patch threads × 4 FFT threads would be 12 > 8 cores).
  ``thread_map`` runs work on one process-wide pool within that budget. ``fft2``/``ifft2`` split a large batch
  (leading axes) over it; a batch element is the same ``fft2`` call, so the bits are identical. A single field is
  never split: a rows-then-columns split differs from ``fft2`` by round-off for some shapes and for every
  normalised or inverse transform at sizes other than powers of two (W6 study), so it fails the bit-identity gate.
- ``kernel_cache``: process-wide, thread-safe LRU of transfer kernels bounded in bytes. Keys come from
  ``kernel_key`` = (kind, padded shape, dx, dy, λ0, dz, medium index, *extra): a kernel is reused only on an
  exact match, so a hit returns the same values a fresh build would. Stored arrays are read-only.
  ``clear_caches()`` empties it and the caches propagators register with ``on_clear_caches`` (I6 R1 M3).
- Quadrant kernels: a kernel that depends on f_x², f_y² only is built on FFT bins 0..n//2 per axis
  (``freq_quadrant``) and applied through mirrored views (``apply_quadrant``); bin k ≥ n//2 + 1 takes the value
  of bin n − k, which has the same f² exactly.
- ``to_wrapped`` / ``from_wrapped``: centred array ↔ FFT (wrapped) order with zero padding or cropping, equal to
  ``ifftshift(centred_resize(u))`` and ``centred_resize(fftshift(x))`` without the intermediate copies.

No pyfftw or other new dependency (W6 binding decision); precision follows the input (complex64 fields stay
complex64, contract ``FIELD_DTYPE``).
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import NamedTuple, TypeVar

import numpy as np
import scipy.fft as sfft

from optray.contracts.wave_types import Medium

MAX_WORKERS = 4
"""Cap of the scipy.fft ``workers`` value (no effect on this build; see the module docstring)."""

FFT_THREADS_DEFAULT = 4
"""R8: the thread budget of a thread outside any pool (2 scheduler lanes × 4 ≤ 8 cores)."""

BATCH_SPLIT_MIN_ELEMENTS = 4 * 1024 * 1024
"""``fft2``/``ifft2`` split a batch over threads from this many elements on (≈ 1.3× at 4 × 1024², loaded machine;
below ≈ 512² × 8 the split costs more than it saves)."""

KERNEL_CACHE_BYTES = 256 * 2**20
"""Budget of ``kernel_cache``: 8 kernels of a 2048² complex64 padded grid (n = 1024, pad 2)."""

T = TypeVar("T")


def workers(requested: int | None = None) -> int:
    """FFT worker count: ``requested`` (a propagator option) or else the caller's ``set_workers`` context,
    at most ``MAX_WORKERS``."""
    n = sfft.get_workers() if requested is None else int(requested)
    return max(1, min(n, MAX_WORKERS))


_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()
_local = threading.local()  # .in_pool: running a pool task; .override: fft_threads_scope value


def fft_threads() -> int:
    """Threads the calling thread may use for split work: 1 inside a pool worker, else the innermost
    ``fft_threads_scope`` value, else ``FFT_THREADS_DEFAULT``."""
    if getattr(_local, "in_pool", False):
        return 1
    override = getattr(_local, "override", None)
    return FFT_THREADS_DEFAULT if override is None else override


@contextmanager
def fft_threads_scope(n: int):
    """Set this thread's budget to ``n`` (≥ 1) for the block; nests. A caller's own pool runs its tasks under
    ``fft_threads_scope(1)``."""
    n = int(n)
    if n < 1:
        raise ValueError(f"fft threads must be >= 1, got {n}")
    before = getattr(_local, "override", None)
    _local.override = n
    try:
        yield
    finally:
        _local.override = before


def _shared_pool() -> ThreadPoolExecutor:
    global _pool
    with _pool_lock:
        if _pool is None:  # once per process; the budget, not the pool size, limits a call
            _pool = ThreadPoolExecutor(max(FFT_THREADS_DEFAULT, os.cpu_count() or 1), thread_name_prefix="optray-fft")
        return _pool


def thread_map[X, R](fn: Callable[[X], R], items: Iterable[X]) -> list[R]:
    """``[fn(x) for x in items]`` in order on at most ``fft_threads()`` threads of the shared pool; exceptions
    propagate. Serial (in the caller) for one thread or fewer than two items; a task sees ``fft_threads() == 1``."""
    todo = list(items)
    k = min(fft_threads(), len(todo))
    if k < 2:
        return [fn(x) for x in todo]
    edges = [len(todo) * i // k for i in range(k + 1)]
    chunks = [todo[a:b] for a, b in zip(edges, edges[1:], strict=False)]

    def run(chunk: list[X]) -> list[R]:
        _local.in_pool = True
        try:
            return [fn(x) for x in chunk]
        finally:
            _local.in_pool = False

    return [r for part in _shared_pool().map(run, chunks) for r in part]


def map_rows(n_rows: int, fill: Callable[[slice], None]) -> None:
    """``fill(r)`` for row blocks ``r`` covering ``range(n_rows)``, one block per thread of :func:`thread_map`. For
    elementwise array builds (kernels, chirps): no sample's ops depend on its block, so the array is the one a single
    whole-array call gives, bit for bit (W6 drain #4: cold kernels of the first mask preview)."""
    k = max(1, min(fft_threads(), n_rows))
    edges = [n_rows * i // k for i in range(k + 1)]
    thread_map(lambda e: fill(slice(*e)), list(zip(edges, edges[1:], strict=False)))


def _batched(fn, x: np.ndarray, overwrite_x: bool) -> np.ndarray:
    """``fn`` over the last two axes; a batch of at least ``BATCH_SPLIT_MIN_ELEMENTS`` is split over the leading
    axis on ``thread_map`` (each part is the same ``fn`` call, so the result is bit-identical)."""
    x = np.asarray(x)
    k = fft_threads()
    if x.ndim < 3 or x.size < BATCH_SPLIT_MIN_ELEMENTS or k < 2 or x.shape[0] < 2:
        return fn(x, axes=(-2, -1), overwrite_x=overwrite_x, workers=workers())
    parts = min(k, x.shape[0])
    edges = [x.shape[0] * i // parts for i in range(parts + 1)]
    pieces = thread_map(
        lambda e: fn(x[e[0] : e[1]], axes=(-2, -1), overwrite_x=overwrite_x, workers=1),
        list(zip(edges, edges[1:], strict=False)),
    )
    return np.concatenate(pieces, axis=0)


def fft2(x: np.ndarray, *, overwrite_x: bool = False) -> np.ndarray:
    return _batched(sfft.fft2, x, overwrite_x)


def ifft2(x: np.ndarray, *, overwrite_x: bool = False) -> np.ndarray:
    return _batched(sfft.ifft2, x, overwrite_x)


def fast_pad_cells(n: int, pad: int) -> int:
    """Smallest even cell count ``m ≥ n`` whose padded FFT length ``pad·m`` is fast (``scipy.fft.next_fast_len``;
    factors 2, 3, 5, 7, 11). For a pipeline window that is free to grow by a few cells (Fresnel focus padding):
    1564 at pad 2 is a 3128 = 2³·17·23 FFT, 1568 a 3136 = 2⁶·7² one (≈ 95 → 70 ms, prof-led)."""
    if pad < 1:
        raise ValueError(f"pad must be >= 1, got {pad}")
    m = max(int(n), 1)
    m += m % 2
    while sfft.next_fast_len(pad * m) != pad * m:
        m += 2
    return m


def kernel_key(
    kind: str,
    shape: tuple[int, int],
    dx: float,
    dy: float,
    wl0_mm: float,
    dz: float,
    medium: Medium | float,
    *extra: Hashable,
) -> tuple:
    """Cache key of a transfer kernel. The medium enters by its index only (``glass_name`` feeds warnings);
    a bare float is taken as the index."""
    return (
        kind,
        (int(shape[0]), int(shape[1])),
        float(dx),
        float(dy),
        float(wl0_mm),
        float(dz),
        float(getattr(medium, "n", medium)),
        *extra,
    )


def freq_quadrant(n: int, d: float) -> np.ndarray:
    """|f| (cycles per unit of ``d``) of FFT bins 0..n//2 of an ``n``-point grid."""
    return np.abs(sfft.fftfreq(n, d)[: n // 2 + 1])


def _mirrored(quadrant: np.ndarray, shape: tuple[int, int]):
    """(target slices, quadrant view) pairs that cover the full FFT-ordered ``shape`` grid."""
    ny, nx = shape
    hy, hx = quadrant.shape
    rows = ((slice(0, hy), slice(None)), (slice(hy, ny), slice(ny - hy, 0, -1)))
    cols = ((slice(0, hx), slice(None)), (slice(hx, nx), slice(nx - hx, 0, -1)))
    for ty, qy in rows:
        for tx, qx in cols:
            yield (ty, tx), quadrant[qy, qx]


def unfold_quadrant(quadrant: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Full FFT-ordered ``shape`` grid from its quadrant of bins 0..n//2."""
    out = np.empty(shape, quadrant.dtype)
    for target, view in _mirrored(quadrant, shape):
        out[target] = view
    return out


def apply_quadrant(spec: np.ndarray, quadrant: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """``spec *= H`` in place, or ``out = spec·H`` with ``spec`` unchanged (the same products), with ``H`` given by
    its quadrant; no full-grid copy of ``H``. Returns the product array."""
    dst = spec if out is None else out
    for target, view in _mirrored(quadrant, spec.shape):
        np.multiply(spec[target], view, out=dst[target])
    return dst


def _wrap_slices(n: int, n_new: int) -> tuple[tuple[slice, slice], tuple[slice, slice]]:
    """(centred, wrapped) slice pairs: centred sample n//2 + t ↔ wrapped sample t mod n_new, for the
    min(n, n_new) samples t ∈ [−(m//2), m − m//2) kept by a centred resize."""
    m, c = min(n, n_new), n // 2
    return (slice(c, c + m - m // 2), slice(0, m - m // 2)), (slice(c - m // 2, c), slice(n_new - m // 2, n_new))


def _axes(ndim: int, axes) -> tuple[int, ...]:
    return tuple(range(ndim)) if axes is None else tuple(a % ndim for a in axes)


def _check_shape(have: tuple[int, ...], want: tuple[int, ...], axes: tuple[int, ...]) -> None:
    if len(want) != len(have) or any(want[i] != have[i] for i in range(len(have)) if i not in axes):
        raise ValueError(f"shape {want} must match {have} outside axes {axes}")


def _copy_wrapped(src: np.ndarray, dst: np.ndarray, axes: tuple[int, ...], to_wrapped: bool) -> None:
    pairs = [((slice(None), slice(None)),)] * src.ndim
    for ax in axes:
        n_c = src.shape[ax] if to_wrapped else dst.shape[ax]
        n_w = dst.shape[ax] if to_wrapped else src.shape[ax]
        pairs[ax] = _wrap_slices(n_c, n_w)
    for combo in np.ndindex(*(len(p) for p in pairs)):
        c_idx = tuple(pairs[ax][i][0] for ax, i in enumerate(combo))
        w_idx = tuple(pairs[ax][i][1] for ax, i in enumerate(combo))
        if to_wrapped:
            dst[w_idx] = src[c_idx]
        else:
            dst[c_idx] = src[w_idx]


def to_wrapped(u: np.ndarray, shape: tuple[int, ...], axes=None, dtype=None) -> np.ndarray:
    """``ifftshift(centred_resize(u, shape), axes)``: centre pixel n//2 → index 0, zero padded or cropped
    along ``axes`` (all by default); the other axes keep their length and order."""
    ax = _axes(u.ndim, axes)
    _check_shape(u.shape, shape, ax)
    out = np.zeros(shape, u.dtype if dtype is None else dtype)
    _copy_wrapped(u, out, ax, True)
    return out


def from_wrapped(x: np.ndarray, shape: tuple[int, ...], axes=None) -> np.ndarray:
    """``centred_resize(fftshift(x, axes), shape)``: the inverse mapping of ``to_wrapped``."""
    ax = _axes(x.ndim, axes)
    _check_shape(x.shape, shape, ax)
    out = np.zeros(shape, x.dtype)
    _copy_wrapped(x, out, ax, False)
    return out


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

_clear_hooks: list[Callable[[], None]] = []


def on_clear_caches(hook: Callable[[], None]) -> Callable[[], None]:
    """Register a propagator's own cache-emptying function with :func:`clear_caches` (usable as a decorator)."""
    _clear_hooks.append(hook)
    return hook


def clear_caches() -> None:
    """Empty every cache of the FFT layer: ``kernel_cache`` and the caches propagators registered with
    :func:`on_clear_caches` (concentric's input cache and free product buffers, ASM's ds-independent kernel parts).
    For a session's ``close()`` and cache drops (I6 R1 M3); later calls rebuild what they need, bit-identically."""
    kernel_cache.clear()
    for hook in list(_clear_hooks):
        hook()
