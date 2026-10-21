"""Laser source model: truncated Gaussian Schell-model (GSM) mode expansion (plan M5, A7/R6).

Per axis the GSM beam is an incoherent sum of Hermite-Gaussian modes with geometric weights
``p_n ∝ β^n`` and a common basis width ``w_b = w0/√M²``.  The true ``β = (M²−1)/(M²+1)`` fixes the
number of modes K (smallest K with ``1 − β^K ≥ power_cut``); β is then re-solved for the truncated sum so
that ``M²_eff = Σ (2n+1) p_n = M²``.  2D modes are the product of the two axes.
"""

from __future__ import annotations

import math

import numpy as np

from optray.contracts.source_imaging_types import GSM_POWER_CUT, LaserSource, Mode

# Hard cap on the 2D mode count of an unrestricted ``gsm_modes`` call. The interactive path handles
# MAX_REALTIME_MODES = 16; 1024 (a 32 x 32 grid, M² ~ 5) is ~64x that and still a bounded amount of
# wave work. Beyond it the caller must say what to keep via ``max_modes``.
MAX_GSM_MODES = 1024
# Per-axis limit when ``max_modes`` is given: the weights are still solved over the full axis (an O(K)
# array), so K itself must stay bounded (K ~ 3.5 M² at the default power cut, i.e. M² ~ 3e4).
_MAX_AXIS_MODES = 100_000


def _axis_mode_count(m2: float, power_cut: float) -> int:
    """Smallest K with ``1 − β^K ≥ power_cut`` for the true β of ``m2`` (closed form, no K-step loop)."""
    beta = (m2 - 1.0) / (m2 + 1.0)
    if beta <= 0.0:
        return 1
    k = max(1, math.ceil(math.log(1.0 - power_cut) / math.log1p(-2.0 / (m2 + 1.0))))
    while k > 1 and 1.0 - beta ** (k - 1) >= power_cut:  # float rounding of the closed form
        k -= 1
    while 1.0 - beta**k < power_cut:
        k += 1
    return k


def _axis_weights(m2: float, k: int) -> list[float]:
    """Normalised weights ``p_n ∝ β'^n`` (n < k) whose ``Σ (2n+1) p_n`` equals ``m2``."""
    if k == 1:
        return [1.0]
    n = np.arange(k)
    odd = 2.0 * n + 1.0

    def m2_eff(b: float) -> float:
        p = b**n
        return float(np.dot(odd, p) / p.sum())

    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if m2_eff(mid) < m2:
            lo = mid
        else:
            hi = mid
    p = (0.5 * (lo + hi)) ** n
    return (p / p.sum()).tolist()


def gsm_modes_truncated(
    laser: LaserSource, power_cut: float = GSM_POWER_CUT, *, max_modes: int | None = None
) -> tuple[list[Mode], float]:
    """``gsm_modes`` plus the fraction of the (``power_cut``-truncated) GSM power the returned modes retain.

    Without ``max_modes`` the fraction is 1.0 and ``ValueError`` is raised when Kx·Ky would exceed
    ``MAX_GSM_MODES``. With ``max_modes`` the highest-weight modes are kept (descending weight, ties in
    (m, n) order), their weights are renormalised to sum 1 and the pre-renormalisation sum is returned.
    """
    for name, pair in (("M²", laser.m2), ("w0_mm", laser.w0_mm)):
        if not all(math.isfinite(v) for v in pair):
            raise ValueError(f"{name} must be finite, got {pair}")
    if min(laser.m2) < 1.0:
        raise ValueError(f"M² must be >= 1, got {laser.m2}")
    if min(laser.w0_mm) <= 0.0:
        raise ValueError(f"w0_mm must be positive, got {laser.w0_mm}")
    if not 0.0 < power_cut < 1.0:
        raise ValueError(f"power_cut must be in (0, 1), got {power_cut}")
    if max_modes is not None and max_modes < 1:
        raise ValueError(f"max_modes must be >= 1, got {max_modes}")
    kx = _axis_mode_count(laser.m2[0], power_cut)
    ky = _axis_mode_count(laser.m2[1], power_cut)
    if max_modes is None and kx * ky > MAX_GSM_MODES:
        raise ValueError(
            f"M² {laser.m2} needs {kx} x {ky} = {kx * ky} GSM modes (> {MAX_GSM_MODES}); pass max_modes to truncate"
        )
    if max(kx, ky) > _MAX_AXIS_MODES:
        raise ValueError(f"M² {laser.m2} needs {max(kx, ky)} modes per axis (> {_MAX_AXIS_MODES}); not supported")
    w_b = (laser.w0_mm[0] / math.sqrt(laser.m2[0]), laser.w0_mm[1] / math.sqrt(laser.m2[1]))
    px = _axis_weights(laser.m2[0], kx)
    py = _axis_weights(laser.m2[1], ky)
    if max_modes is None:
        modes = [Mode(m=m, n=n, weight=wx * wy, w_b_mm=w_b) for m, wx in enumerate(px) for n, wy in enumerate(py)]
        return modes, 1.0
    # weights fall with each index, so the top ``max_modes`` lie within index < max_modes on both axes
    cand = [(wx * wy, m, n) for m, wx in enumerate(px[:max_modes]) for n, wy in enumerate(py[:max_modes])]
    cand.sort(key=lambda c: -c[0])  # stable: ties keep (m, n) order
    kept = cand[:max_modes]
    retained = math.fsum(c[0] for c in kept)
    return [Mode(m=m, n=n, weight=w / retained, w_b_mm=w_b) for w, m, n in kept], retained


def gsm_modes(laser: LaserSource, power_cut: float = GSM_POWER_CUT, *, max_modes: int | None = None) -> list[Mode]:
    """Truncated GSM modes of ``laser`` (implements ``GsmModesFn``); weights sum to 1.

    ``max_modes`` (keyword-only extension of the contract signature) keeps only the highest-weight modes,
    renormalised; use ``gsm_modes_truncated`` for the retained power fraction. Without it, a call needing
    more than ``MAX_GSM_MODES`` raises ``ValueError``.
    """
    return gsm_modes_truncated(laser, power_cut, max_modes=max_modes)[0]
