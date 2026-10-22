"""Shared FFT layer of the wave propagators (W6 perf-fft, plan R3/R8).

- ``workers()``: the ``scipy.fft.set_workers`` context of the calling thread (the scheduler sets it per lane,
  F-asm-8), capped at ``MAX_WORKERS`` so two lanes stay within 8 cores (R8). ``fft2``/``ifft2`` pass it on.
- ``kernel_cache``: process-wide, thread-safe LRU of transfer kernels bounded in bytes. Keys come from
  ``kernel_key`` = (kind, padded shape, dx, dy, λ0, dz, medium index, *extra): a kernel is reused only on an
  exact match, so a hit returns the same values a fresh build would. Stored arrays are read-only.
- Quadrant kernels: a kernel that depends on f_x², f_y² only is built on FFT bins 0..n//2 per axis
  (``freq_quadrant``) and applied through mirrored views (``apply_quadrant``); bin k ≥ n//2 + 1 takes the value
  of bin n − k, which has the same f² exactly.
- ``thread_map``: a shared pool of ``MAX_WORKERS`` threads for numpy work split into independent blocks. On this
  machine ``scipy.fft``'s ``workers`` gives no speedup while Python threads do (numpy and duccfft release the GIL;
  W6 workers study), so a caller that splits work exactly (a max over row blocks, a batch over a leading axis) gets
  the same bits faster. A call from inside a pool thread runs serially (no nested waits on the pool).
- ``to_wrapped`` / ``from_wrapped``: centred array ↔ FFT (wrapped) order with zero padding or cropping, equal to
  ``ifftshift(centred_resize(u))`` and ``centred_resize(fftshift(x))`` without the intermediate copies.

No pyfftw or other new dependency (W6 binding decision); precision follows the input (complex64 fields stay
complex64, contract ``FIELD_DTYPE``).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple, TypeVar

import numpy as np
import scipy.fft as sfft

from optray.contracts.wave_types import Medium

MAX_WORKERS = 4
"""R8: at most 4 FFT threads per call (2 scheduler lanes × 4 ≤ 8 cores)."""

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
_in_pool = threading.local()


def thread_map[X, R](fn: Callable[[X], R], items: Iterable[X]) -> list[R]:
    """``[fn(x) for x in items]`` on the shared pool of ``MAX_WORKERS`` threads, in order; exceptions propagate.
    Serial for fewer than two items or when called from a pool thread."""
    global _pool
    todo = list(items)
    if len(todo) < 2 or getattr(_in_pool, "active", False):
        return [fn(x) for x in todo]
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(MAX_WORKERS, thread_name_prefix="optray-fft")
        pool = _pool

    def run(x: X) -> R:
        _in_pool.active = True
        try:
            return fn(x)
        finally:
            _in_pool.active = False

    return list(pool.map(run, todo))


def fft2(x: np.ndarray, *, overwrite_x: bool = False) -> np.ndarray:
    return sfft.fft2(x, overwrite_x=overwrite_x, workers=workers())


def ifft2(x: np.ndarray, *, overwrite_x: bool = False) -> np.ndarray:
    return sfft.ifft2(x, overwrite_x=overwrite_x, workers=workers())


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


def apply_quadrant(spec: np.ndarray, quadrant: np.ndarray) -> None:
    """``spec *= H`` in place, with ``H`` given by its quadrant; no full-grid copy of ``H``."""
    for target, view in _mirrored(quadrant, spec.shape):
        spec[target] *= view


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
