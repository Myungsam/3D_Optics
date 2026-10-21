"""Periodic sinusoidal grating masks (AC-15)."""

from __future__ import annotations

import math

import numpy as np

from optray.contracts.source_imaging_types import GratingProfile, Mask

N_SAMPLES_MIN = 256  # samples across the window (AC-15 N_x)
SAMPLES_PER_PERIOD_MIN = 8


def grating_mask(freq_lpmm: float, n_periods: int, profile: GratingProfile) -> Mask:
    """Square periodic mask whose window is exactly ``n_periods`` periods of ``freq_lpmm``.

    ``sin_amp``: amplitude t = 0.5 + 0.5 cos(2 pi nu x) (mean 0.5, first harmonic 0.25).
    ``sin_int``: intensity 0.5 + 0.5 cos, so amplitude t = sqrt(0.5 + 0.5 cos).
    The sample count is a whole number of samples with exactly ``n_periods`` periods in it, so the
    mask is exactly periodic (``periodic=True``) and centred like ``Field.u`` (x = (i - n/2) dx).
    """
    if not (math.isfinite(freq_lpmm) and freq_lpmm > 0):
        raise ValueError(f"freq_lpmm must be positive and finite, got {freq_lpmm}")
    if int(n_periods) != n_periods or n_periods < 1:
        raise ValueError(f"n_periods must be a positive integer, got {n_periods}")
    if profile not in ("sin_amp", "sin_int"):
        raise ValueError(f"unknown grating profile {profile!r}")
    k = int(n_periods)
    n = max(N_SAMPLES_MIN, SAMPLES_PER_PERIOD_MIN * k)
    n += n % 2
    width_mm = k / freq_lpmm
    dx = width_mm / n
    # phase from the integer index so the window closes exactly on k periods
    phase = 2.0 * np.pi * k * (np.arange(n) - n // 2) / n
    amp = 0.5 + 0.5 * np.cos(phase)
    row = amp if profile == "sin_amp" else np.sqrt(amp)
    t = np.broadcast_to(row, (n, n)).copy()
    return Mask(t=t, dx_mm=dx, dy_mm=dx, periodic=True, name=f"grating-{profile}-{freq_lpmm:g}lpmm-k{k}")
