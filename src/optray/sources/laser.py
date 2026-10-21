"""Laser source model: truncated Gaussian Schell-model (GSM) mode expansion (plan M5, A7/R6).

Per axis the GSM beam is an incoherent sum of Hermite-Gaussian modes with geometric weights
``p_n ∝ β^n`` and a common basis width ``w_b = w0/√M²``.  The true ``β = (M²−1)/(M²+1)`` fixes the
number of modes K (smallest K with ``1 − β^K ≥ power_cut``); β is then re-solved for the truncated sum so
that ``M²_eff = Σ (2n+1) p_n = M²``.  2D modes are the product of the two axes.
"""

from __future__ import annotations

import math

from optray.contracts.source_imaging_types import GSM_POWER_CUT, LaserSource, Mode


def _axis_mode_count(m2: float, power_cut: float) -> int:
    """Smallest K with ``1 − β^K ≥ power_cut`` for the true β of ``m2``."""
    beta = (m2 - 1.0) / (m2 + 1.0)
    if beta <= 0.0:
        return 1
    k = 1
    while 1.0 - beta**k < power_cut:
        k += 1
    return k


def _axis_weights(m2: float, k: int) -> list[float]:
    """Normalised weights ``p_n ∝ β'^n`` (n < k) whose ``Σ (2n+1) p_n`` equals ``m2``."""
    if k == 1:
        return [1.0]

    def m2_eff(b: float) -> float:
        p = [b**n for n in range(k)]
        return sum((2 * n + 1) * w for n, w in enumerate(p)) / sum(p)

    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if m2_eff(mid) < m2:
            lo = mid
        else:
            hi = mid
    beta = 0.5 * (lo + hi)
    p = [beta**n for n in range(k)]
    total = sum(p)
    return [w / total for w in p]


def gsm_modes(laser: LaserSource, power_cut: float = GSM_POWER_CUT) -> list[Mode]:
    """Truncated GSM modes of ``laser`` (implements ``GsmModesFn``); weights sum to 1."""
    if min(laser.m2) < 1.0:
        raise ValueError(f"M² must be >= 1, got {laser.m2}")
    if not 0.0 < power_cut < 1.0:
        raise ValueError(f"power_cut must be in (0, 1), got {power_cut}")
    w_b = (laser.w0_mm[0] / math.sqrt(laser.m2[0]), laser.w0_mm[1] / math.sqrt(laser.m2[1]))
    px = _axis_weights(laser.m2[0], _axis_mode_count(laser.m2[0], power_cut))
    py = _axis_weights(laser.m2[1], _axis_mode_count(laser.m2[1], power_cut))
    return [Mode(m=m, n=n, weight=wx * wy, w_b_mm=w_b) for m, wx in enumerate(px) for n, wy in enumerate(py)]
