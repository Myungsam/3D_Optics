"""Shared FFT layer (wave/fft.py, W6 perf-fft): worker cap (R8), next_fast_len padding and the transfer-kernel cache."""

import threading

import numpy as np
import pytest
import scipy.fft as sfft

from optray.contracts.wave_types import Medium
from optray.wave import fft as wfft
from optray.wave.fft import MAX_WORKERS, KernelCache, kernel_key, padded_shape, workers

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


@pytest.mark.parametrize("shape", [(512, 512), (300, 257), (1, 7)])
def test_pad_one_keeps_the_circular_shape(shape):
    assert padded_shape(shape, 1) == shape


@pytest.mark.parametrize(
    ("shape", "expected"), [((512, 512), (1024, 1024)), ((300, 257), (600, 525)), ((13, 7), (27, 14))]
)
def test_linear_padding_rounds_up_to_next_fast_len(shape, expected):
    assert padded_shape(shape, 2) == expected
    assert expected == tuple(sfft.next_fast_len(2 * n) for n in shape)


def test_padded_shape_rejects_bad_pad():
    with pytest.raises(ValueError, match="pad"):
        padded_shape((8, 8), 0)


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
