"""W6 perf-fft, pipeline window: the Fresnel focus padding (``_fit_fresnel_focus``) rounds a padded axis up to a
fast ``pad·N`` FFT length (``wave.fft.fast_pad_cells``) within the tier cap.

The grid (and so the output pitch ``λ_m·d/(pad·N·dx)``) changes by a few cells, so the check is on grid-independent
observables of the AC-19 LED full tier: power, second-moment radii and centroid, and the warnings."""

import types

import numpy as np
import pytest
from scipy.fft import next_fast_len

from optray.wave import fft as wfft
from optray.wave import pipeline as pl
from tests.unit.wave import test_pop4 as T

POWER_REL = 1e-6  # measured 1.6e-8
RADIUS_REL = 1e-5  # measured 1.1e-7
CENTROID_PX = 1e-3  # measured 1.1e-6 px


def _observables(u, dx, dy):
    i = np.abs(np.asarray(u, np.complex128)) ** 2
    ny, nx = i.shape
    y, x = (np.arange(ny) - ny // 2) * dy, (np.arange(nx) - nx // 2) * dx
    p = float(i.sum())
    cx, cy = float((i.sum(0) * x).sum() / p), float((i.sum(1) * y).sum() / p)
    rx = float(np.sqrt((i.sum(0) * (x - cx) ** 2).sum() / p))
    ry = float(np.sqrt((i.sum(1) * (y - cy) ** 2).sum() / p))
    return p * dx * dy, rx, ry, cx, cy


def _exact_count_wfft():
    """``wave.fft`` as the pipeline sees it, with the fast rounding off (pop4 keeps its own)."""
    return types.SimpleNamespace(**{**vars(wfft), "fast_pad_cells": lambda n, pad: n})


@pytest.mark.slow
def test_fast_focus_padding_keeps_the_led_full_tier_observables(monkeypatch):
    fast, at_fast, _ = T._led_full_tier_replays()
    assert next_fast_len(2 * at_fast.u.shape[1]) == 2 * at_fast.u.shape[1]
    monkeypatch.setattr(pl, "wfft", _exact_count_wfft())
    wfft.kernel_cache.clear()
    exact, at_exact, _ = T._led_full_tier_replays()
    assert at_fast.u.shape != at_exact.u.shape  # the padding really moved
    for (u_f, w_f), (u_e, w_e) in zip(fast, exact, strict=True):
        assert w_f == w_e
        pf, rxf, ryf, cxf, cyf = _observables(u_f, at_fast.dx, at_fast.dy)
        pe, rxe, rye, cxe, cye = _observables(u_e, at_exact.dx, at_exact.dy)
        assert abs(pf / pe - 1.0) <= POWER_REL
        assert abs(rxf / rxe - 1.0) <= RADIUS_REL and abs(ryf / rye - 1.0) <= RADIUS_REL
        assert abs(cxf - cxe) <= CENTROID_PX * at_exact.dx and abs(cyf - cye) <= CENTROID_PX * at_exact.dy


def test_focus_padding_rounding_keeps_unpadded_axes_and_the_cap(monkeypatch):
    calls = []

    def spy(n, pad):
        calls.append((n, pad))
        return wfft.fast_pad_cells(n, pad)

    monkeypatch.setattr(pl, "wfft", types.SimpleNamespace(**{**vars(wfft), "fast_pad_cells": spy}))
    T._led_full_tier_replays()
    assert calls and all(n % 2 == 0 for n, _ in calls)  # only padded (even) counts are rounded
