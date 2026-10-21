"""refractiveindex.info dispersion formulas 1-9 and tabulated n (plan §2.3(d)).

Pure numpy. Wavelengths in µm, vectorized. Outside ``record.wl_range_um`` a
``GlassRangeError`` is raised (no extrapolation, AC-4).
"""

from __future__ import annotations

import numpy as np

from optray.contracts.glass_types import GlassRangeError, GlassRecord


def _pairs(c: np.ndarray, start: int) -> list[tuple[float, float]]:
    return [(c[i], c[i + 1]) for i in range(start, len(c) - 1, 2)]


def _sellmeier(c, wl, squared: bool):
    wl2 = wl**2
    n2m1 = c[0] + 0.0 * wl
    for amp, pole in _pairs(c, 1):
        n2m1 = n2m1 + amp * wl2 / (wl2 - (pole**2 if squared else pole))
    return np.sqrt(n2m1 + 1.0)


def _formula_3(c, wl):
    n2 = c[0] + 0.0 * wl
    for amp, power in _pairs(c, 1):
        n2 = n2 + amp * wl**power
    return np.sqrt(n2)


def _formula_4(c, wl):
    wl2 = wl**2
    n2 = c[0] + c[1] * wl ** c[2] / (wl2 - c[3] ** c[4])
    if len(c) > 5:
        n2 = n2 + c[5] * wl ** c[6] / (wl2 - c[7] ** c[8])
    for amp, power in _pairs(c, 9):
        n2 = n2 + amp * wl**power
    return np.sqrt(n2)


def _formula_5(c, wl):
    n = c[0] + 0.0 * wl
    for amp, power in _pairs(c, 1):
        n = n + amp * wl**power
    return n


def _formula_6(c, wl):
    nm1 = c[0] + 0.0 * wl
    for amp, pole in _pairs(c, 1):
        nm1 = nm1 + amp / (pole - wl**-2)
    return nm1 + 1.0


def _formula_7(c, wl):
    wl2 = wl**2
    u = 1.0 / (wl2 - 0.028)
    return c[0] + c[1] * u + c[2] * u**2 + c[3] * wl2 + c[4] * wl2**2 + c[5] * wl2**3


def _formula_8(c, wl):
    wl2 = wl**2
    lhs = c[0] + c[1] * wl2 / (wl2 - c[2]) + c[3] * wl2  # (n²-1)/(n²+2)
    return np.sqrt((1.0 + 2.0 * lhs) / (1.0 - lhs))


def _formula_9(c, wl):
    wl2 = wl**2
    d = wl - c[4]
    return np.sqrt(c[0] + c[1] / (wl2 - c[2]) + c[3] * d / (d**2 + c[5]))


def _conrady(c, wl):
    return c[0] + c[1] / wl + c[2] / wl**3.5


_FORMULAS = {
    "conrady": _conrady,
    "formula 1": lambda c, wl: _sellmeier(c, wl, squared=True),
    "formula 2": lambda c, wl: _sellmeier(c, wl, squared=False),
    "formula 3": _formula_3,
    "formula 4": _formula_4,
    "formula 5": _formula_5,
    "formula 6": _formula_6,
    "formula 7": _formula_7,
    "formula 8": _formula_8,
    "formula 9": _formula_9,
}


def refractive_index(record: GlassRecord, wl_um):
    """Real index n(λ) of ``record``; scalar in, float out; array in, array out."""
    wl = np.asarray(wl_um, dtype=float)
    lo, hi = record.wl_range_um
    outside = (wl < lo) | (wl > hi) | ~np.isfinite(wl)
    if outside.any():
        raise GlassRangeError(
            record.name, float(wl[outside].flat[0]), record.wl_range_um
        )

    if record.formula in _FORMULAS:
        with np.errstate(all="ignore"):  # poles / negative n^2 are reported below with the glass name
            n = _FORMULAS[record.formula](np.asarray(record.coefficients, dtype=float), wl)
    elif record.formula in ("tabulated n", "tabulated nk"):
        table = np.asarray(record.tabulated, dtype=float)
        n = np.interp(wl, table[:, 0], table[:, 1])
    else:
        raise ValueError(f"{record.name}: 지원하지 않는 분산식 {record.formula!r}")
    if not np.isfinite(n).all():
        bad = float(wl[~np.isfinite(n)].flat[0])
        raise ValueError(f"{record.name}: 굴절률이 유한하지 않다 (wl={bad:g} um, {record.formula})")
    return float(n) if n.ndim == 0 else n
