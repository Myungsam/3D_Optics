"""Shared FFT layer (wave/fft.py, W6 perf-fft): worker cap (R8), the transfer-kernel cache and the quadrant and
wrapped-order helpers."""

import threading

import numpy as np
import pytest
import scipy.fft as sfft

from optray.contracts.wave_types import Medium
from optray.wave import fft as wfft
from optray.wave.fft import MAX_WORKERS, KernelCache, kernel_key, workers

AIR = Medium(1.0, None)
BASE = dict(kind="asm", shape=(1024, 1024), dx=0.02, dy=0.02, wl0_mm=632.8e-6, dz=100.0, medium=AIR)


def _key(**changes):
    args = {**BASE, **changes}
    return kernel_key(args.pop("kind"), **args)


def _counting_builder(log, nbytes=64):
    def build():
        log.append(1)
        return np.zeros(nbytes // 8, np.complex64)

    return build


def test_workers_follow_the_set_workers_context_capped_at_four():
    assert MAX_WORKERS == 4
    assert workers() == sfft.get_workers() == 1
    with sfft.set_workers(2):
        assert workers() == 2
    with sfft.set_workers(6):  # scheduler interactive lane asks for 6; R8 caps the FFT at 4
        assert workers() == 4


def test_fft_wrappers_pass_the_capped_worker_count(monkeypatch):
    seen = []

    def spy(name):
        real = getattr(sfft, name)

        def call(x, *args, **kwargs):
            seen.append((name, kwargs.get("workers")))
            return real(x, *args, **kwargs)

        return call

    for name in ("fft2", "ifft2"):
        monkeypatch.setattr(wfft.sfft, name, spy(name))
    a = np.arange(16, dtype=np.complex64).reshape(4, 4)
    with sfft.set_workers(8):
        out = wfft.ifft2(wfft.fft2(a))
    assert seen == [("fft2", 4), ("ifft2", 4)]
    np.testing.assert_allclose(out, a, atol=1e-5)
    assert out.dtype == np.complex64


def test_same_key_hits_and_returns_the_same_read_only_object():
    cache, log = KernelCache(max_bytes=1 << 20), []
    a = cache.get(_key(), _counting_builder(log))
    b = cache.get(_key(), _counting_builder(log))
    assert a is b and len(log) == 1
    assert not a.flags.writeable
    info = cache.info()
    assert (info.hits, info.misses, info.entries, info.nbytes) == (1, 1, 1, a.nbytes)


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "fresnel"},
        {"shape": (1024, 2048)},
        {"shape": (2048, 1024)},
        {"dx": 0.0200001},
        {"dy": 0.01},
        {"wl0_mm": 532e-6},
        {"dz": 100.0001},
        {"dz": -100.0},
        {"medium": Medium(1.5168, "N-BK7")},
    ],
    ids=lambda c: next(iter(c)) + "=" + str(next(iter(c.values()))),
)
def test_every_key_component_separates_kernels(change):
    cache, log = KernelCache(max_bytes=1 << 20), []
    a = cache.get(_key(), _counting_builder(log))
    b = cache.get(_key(**change), _counting_builder(log))
    assert a is not b and len(log) == 2
    assert _key() != _key(**change)


def test_medium_is_keyed_by_index_only():
    # The glass name feeds warnings only (contract Medium); equal index means an equal kernel.
    assert _key(medium=Medium(1.5, "N-BK7")) == _key(medium=Medium(1.5, None))
    assert _key(medium=Medium(1.5, None)) != _key(medium=Medium(1.5 + 1e-12, None))


def test_extra_key_parts_separate_kernels():
    assert kernel_key("asm", (8, 8), 1.0, 1.0, 1e-3, 5.0, AIR, True) != kernel_key(
        "asm", (8, 8), 1.0, 1.0, 1e-3, 5.0, AIR, False
    )


def test_key_normalises_numeric_types():
    k1 = kernel_key("asm", (np.int64(8), 8), np.float32(0.5), 0.5, 1e-3, 5, AIR)
    k2 = kernel_key("asm", (8, 8), 0.5, 0.5, 1e-3, 5.0, AIR)
    assert k1 == k2 and hash(k1) == hash(k2)


def test_tuple_values_are_frozen_and_counted():
    cache = KernelCache(max_bytes=1 << 20)
    h = np.ones((4, 4), np.complex64)
    value = cache.get(_key(), lambda: (h, 1.5, 2.5))
    assert value[1:] == (1.5, 2.5) and not value[0].flags.writeable
    assert cache.info().nbytes == h.nbytes


def test_byte_budget_evicts_least_recently_used():
    cache, log = KernelCache(max_bytes=3 * 64), []
    for dz in (1.0, 2.0, 3.0):
        cache.get(_key(dz=dz), _counting_builder(log))
    cache.get(_key(dz=1.0), _counting_builder(log))  # 1.0 is now most recent; 2.0 is the LRU entry
    cache.get(_key(dz=4.0), _counting_builder(log))
    assert len(log) == 4 and cache.info().entries == 3 and cache.info().nbytes == 3 * 64
    cache.get(_key(dz=1.0), _counting_builder(log))
    cache.get(_key(dz=3.0), _counting_builder(log))
    assert len(log) == 4
    cache.get(_key(dz=2.0), _counting_builder(log))  # evicted: rebuilt
    assert len(log) == 5


def test_entry_larger_than_the_budget_is_returned_but_not_stored():
    cache, log = KernelCache(max_bytes=32), []
    a = cache.get(_key(), _counting_builder(log, nbytes=64))
    assert a.shape == (8,) and cache.info().entries == 0
    cache.get(_key(), _counting_builder(log, nbytes=64))
    assert len(log) == 2


def test_clear_drops_entries_and_counters():
    cache = KernelCache(max_bytes=1 << 20)
    cache.get(_key(), _counting_builder([]))
    cache.clear()
    assert cache.info() == (0, 0, 0, 0)


def test_concurrent_gets_return_one_stored_object():
    cache, log, out = KernelCache(max_bytes=1 << 20), [], []
    barrier = threading.Barrier(4)

    def worker():
        barrier.wait()
        out.append(cache.get(_key(), _counting_builder(log)))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stored = cache.get(_key(), _counting_builder(log))
    assert all(o is stored for o in out)
    assert cache.info().entries == 1


def test_module_cache_has_a_finite_budget():
    assert 0 < wfft.kernel_cache.max_bytes <= 512 * 2**20


def test_requested_workers_are_capped_too():
    assert workers(2) == 2 and workers(16) == MAX_WORKERS and workers(0) == 1
    with sfft.set_workers(3):
        assert workers(None) == 3 and workers(1) == 1


def test_kernel_key_takes_a_bare_index():
    assert _key(medium=1.5) == _key(medium=Medium(1.5, "N-BK7"))


def _centred_resize(u, shape):
    out = np.zeros(shape, u.dtype)
    src, dst = [], []
    for n, m_new in zip(u.shape, shape, strict=True):
        m = min(n, m_new)
        src.append(slice(n // 2 - m // 2, n // 2 - m // 2 + m))
        dst.append(slice(m_new // 2 - m // 2, m_new // 2 - m // 2 + m))
    out[tuple(dst)] = u[tuple(src)]
    return out


@pytest.mark.parametrize("shape", [(8, 8), (7, 9), (8, 5)])
@pytest.mark.parametrize("new", [(16, 16), (15, 20), (5, 3), (8, 8), (7, 9), (11, 4)])
def test_wrapped_order_equals_shift_of_the_centred_resize(shape, new):
    rng = np.random.default_rng(0)
    u = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    np.testing.assert_array_equal(wfft.to_wrapped(u, new), np.fft.ifftshift(_centred_resize(u, new)))
    x = (rng.standard_normal(new) + 1j * rng.standard_normal(new)).astype(np.complex128)
    np.testing.assert_array_equal(wfft.from_wrapped(x, shape), _centred_resize(np.fft.fftshift(x), shape))


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_wrapped_order_along_one_axis(axis):
    u = np.arange(6 * 9, dtype=np.float64).reshape(6, 9)
    new = list(u.shape)
    new[axis] = 20
    want = np.fft.ifftshift(_centred_resize(u, tuple(new)), axes=axis)
    np.testing.assert_array_equal(wfft.to_wrapped(u, tuple(new), axes=(axis,)), want)
    np.testing.assert_array_equal(wfft.from_wrapped(want, u.shape, axes=(axis,)), u)
    assert wfft.to_wrapped(u, tuple(new), axes=(axis,), dtype=np.complex128).dtype == np.complex128
    with pytest.raises(ValueError, match="outside axes"):
        wfft.to_wrapped(u, (20, 20), axes=(axis,))


@pytest.mark.parametrize("shape", [(16, 16), (15, 20), (1, 2), (2, 1), (3, 3)])
def test_quadrant_helpers_rebuild_an_even_function_of_f(shape):
    fy, fx = sfft.fftfreq(shape[0], 0.3), sfft.fftfreq(shape[1], 0.7)
    full = np.exp(1j * (fy[:, None] ** 2 + 2 * fx[None, :] ** 2))
    qy, qx = wfft.freq_quadrant(shape[0], 0.3), wfft.freq_quadrant(shape[1], 0.7)
    quad = np.exp(1j * (qy[:, None] ** 2 + 2 * qx[None, :] ** 2))
    np.testing.assert_array_equal(wfft.unfold_quadrant(quad, shape), full)
    spec = np.arange(shape[0] * shape[1], dtype=np.complex128).reshape(shape)
    want = spec * full
    wfft.apply_quadrant(spec, quad)
    np.testing.assert_array_equal(spec, want)


def test_thread_map_keeps_order_and_runs_nested_calls_serially():
    seen = []

    def inner(x):
        seen.append(threading.current_thread().name)
        return x * 2

    def outer(x):
        return sum(wfft.thread_map(inner, range(x)))  # nested: must not wait on the shared pool

    assert wfft.thread_map(lambda x: x + 1, range(10)) == list(range(1, 11))
    assert wfft.thread_map(outer, [3, 4, 5, 6]) == [6, 12, 20, 30]
    assert wfft.thread_map(lambda x: x, []) == []


def test_thread_map_propagates_errors():
    def boom(x):
        if x == 2:
            raise RuntimeError("boom")
        return x

    with pytest.raises(RuntimeError, match="boom"):
        wfft.thread_map(boom, range(5))


# --- thread budget (W6: one budget owned by wave.fft, R8 = threads) ---------------------------------------------


def test_fft_threads_default_scope_and_pool_workers():
    assert wfft.fft_threads() == wfft.FFT_THREADS_DEFAULT <= 4
    with wfft.fft_threads_scope(2):
        assert wfft.fft_threads() == 2
        with wfft.fft_threads_scope(1):
            assert wfft.fft_threads() == 1
        assert wfft.fft_threads() == 2
    assert wfft.fft_threads() == wfft.FFT_THREADS_DEFAULT
    inside = wfft.thread_map(lambda _: wfft.fft_threads(), range(4))
    assert inside == [1, 1, 1, 1]  # a pool worker never opens a second level of threads
    with pytest.raises(ValueError, match="threads"):
        with wfft.fft_threads_scope(0):
            pass


def test_thread_map_respects_the_budget_and_reuses_one_pool():
    def names(n_items):
        return set(wfft.thread_map(lambda _: threading.current_thread().name, range(n_items)))

    with wfft.fft_threads_scope(1):
        assert names(8) == {threading.current_thread().name}  # serial in the caller
    with wfft.fft_threads_scope(2):
        assert len(names(8)) <= 2
    pool = wfft._pool
    names(8)
    assert wfft._pool is pool  # created once per process


@pytest.mark.parametrize("fn", ["fft2", "ifft2"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_batched_fft_split_over_the_leading_axis_is_bit_identical(monkeypatch, fn, dtype):
    rng = np.random.default_rng(9)
    x = (rng.standard_normal((6, 48, 40)) + 1j * rng.standard_normal((6, 48, 40))).astype(dtype)
    want = getattr(sfft, fn)(x, axes=(-2, -1))
    monkeypatch.setattr(wfft, "BATCH_SPLIT_MIN_ELEMENTS", 1)  # force the split on a small batch
    calls = []
    real = getattr(sfft, fn)
    monkeypatch.setattr(sfft, fn, lambda a, *args, **kw: calls.append(a.shape) or real(a, *args, **kw))
    got = getattr(wfft, fn)(x)
    np.testing.assert_array_equal(got, want)
    assert got.dtype == want.dtype and len(calls) > 1  # really split
    assert getattr(wfft, fn)(x[0]).shape == (48, 40)  # a single field keeps one fft2 call


def _is_fast(m):
    return sfft.next_fast_len(m) == m


@pytest.mark.parametrize("pad", [1, 2])
@pytest.mark.parametrize("n", [1, 2, 3, 255, 512, 513, 1563, 1564, 1566, 2047, 4093])
def test_fast_pad_cells_is_the_smallest_even_fast_count(n, pad):
    m = wfft.fast_pad_cells(n, pad)
    assert m >= n and m % 2 == 0 and _is_fast(pad * m)
    assert all(not (k % 2 == 0 and _is_fast(pad * k)) for k in range(n, m))  # nothing smaller qualifies


def test_fast_pad_cells_examples():
    assert wfft.fast_pad_cells(1564, 2) == 1568  # 3128 = 2³·17·23 → 3136 = 2⁶·7²
    assert wfft.fast_pad_cells(1566, 2) == 1568
    assert wfft.fast_pad_cells(512, 2) == 512
    with pytest.raises(ValueError, match="pad"):
        wfft.fast_pad_cells(10, 0)


def test_apply_quadrant_out_of_place_keeps_the_spectrum_and_the_same_products():
    rng = np.random.default_rng(4)
    shape = (12, 9)
    spec = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    quad = np.exp(1j * rng.uniform(0.0, 6.0, (7, 5)))
    keep = spec.copy()
    out = wfft.apply_quadrant(spec, quad, out=np.empty_like(spec))
    np.testing.assert_array_equal(spec, keep)
    inplace = keep.copy()
    assert wfft.apply_quadrant(inplace, quad) is inplace
    np.testing.assert_array_equal(out, inplace)
