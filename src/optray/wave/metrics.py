"""Beam-section metrics (plan §3.1 ``wave/metrics.py``; AC-8, 9, 10, 11, 15, 16).

Every function takes either a :class:`Field` (intensity ``|u|²``, pitch from the field) or
a 2-D intensity array with explicit ``dx``/``dy``. Coordinates follow the field
convention: ``I[iy, ix]`` with the frame origin (chief ray) at pixel ``(ny // 2, nx // 2)``,
so ``x = (ix − nx // 2)·dx``. Lengths come back in the units of ``dx``/``dy`` (mm, or
direction cosines for a ``pupil_dc`` field).

ISO 11146 second moments (:func:`iso11146_moments`)
---------------------------------------------------
1. The noise floor (baseline) starts as the median of the outer frame of the image; the
   noise σ is the frame's MAD·1.4826.
2. Bootstrap centroid and σ from ``max(I − b − 3σ_noise, 0)``.
3. Iterate: rectangular window centred on the centroid with full widths
   ``iso11146_window × D4σ`` (half width 3w for the default 3); the baseline becomes the
   median of the pixels outside the window (the frame median while fewer than
   ``FLOOR_MIN_PIXELS`` lie outside), which equals the mean for symmetric noise but is not
   pulled up by localized stray light; centroid and σ are the moments of ``I − b`` inside
   the window, negative values included so zero-mean noise does not bias them. Stop when
   the window's pixel set repeats.

The radius is ``w = 2σ`` per axis (D4σ/2), equal to the 1/e² radius of a Gaussian.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

from optray.contracts.wave_types import ISO11146_WINDOW, Field

FLOOR_FRAME_FRACTION = 1.0 / 16.0  # width of the outer frame used for the initial floor
FLOOR_MIN_PIXELS = 64  # fewer outside-window pixels -> keep the frame estimate
BOOTSTRAP_NOISE_SIGMAS = 3.0
MAX_ITER = 100
MAD_TO_SIGMA = 1.4826
AIRY_CORE_LEVEL = 0.5  # core centroid threshold and "past the peak" level of the profile
AIRY_STEP_PX = 0.25  # radial sampling step of the azimuthal profile
AIRY_N_ANGLES = 360


class BeamMoments(NamedTuple):
    """ISO 11146 result: centroid, radii w = 2σ, the subtracted floor, iterations used."""

    xc: float
    yc: float
    wx: float
    wy: float
    baseline: float
    n_iter: int


def _as_intensity(
    data: Field | ArrayLike, dx: float | None, dy: float | None
) -> tuple[NDArray[np.float64], float, float]:
    if isinstance(data, Field):
        u = data.u.astype(np.complex128)
        return u.real**2 + u.imag**2, data.dx, data.dy
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"intensity must be 2-D, got shape {arr.shape}")
    if dx is None:
        raise ValueError("dx is required for an intensity array")
    dy = dx if dy is None else dy
    for name, v in (("dx", dx), ("dy", dy)):
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} must be finite and > 0, got {v!r}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("intensity contains NaN or Inf")
    return arr, float(dx), float(dy)


def _axes(shape: tuple[int, int], dx: float, dy: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ny, nx = shape
    return (np.arange(nx) - nx // 2) * dx, (np.arange(ny) - ny // 2) * dy


def _frame_floor(i: NDArray[np.float64]) -> tuple[float, float]:
    """Median and MAD-based σ of the outer frame of the image."""
    ny, nx = i.shape
    m = max(1, int(min(ny, nx) * FLOOR_FRAME_FRACTION))
    frame = np.concatenate([i[:m].ravel(), i[-m:].ravel(), i[m:-m, :m].ravel(), i[m:-m, -m:].ravel()])
    med = float(np.median(frame))
    return med, MAD_TO_SIGMA * float(np.median(np.abs(frame - med)))


def _moments(
    s: NDArray[np.float64], x: NDArray[np.float64], y: NDArray[np.float64]
) -> tuple[float, float, float, float]:
    """Centroid and σ (x, y) of the weight ``s`` on axes ``x``, ``y``; ValueError if undefined."""
    px, py = s.sum(axis=0), s.sum(axis=1)
    p = float(px.sum())
    if not p > 0.0:
        raise ValueError("no signal above the noise floor")
    xc, yc = float(px @ x) / p, float(py @ y) / p
    vx, vy = float(px @ (x - xc) ** 2) / p, float(py @ (y - yc) ** 2) / p
    if not (vx >= 0.0 and vy >= 0.0):
        raise ValueError("second moment is negative (signal below the noise floor)")
    return xc, yc, math.sqrt(vx), math.sqrt(vy)


def _window(c: float, half: float, axis: NDArray[np.float64]) -> tuple[int, int]:
    """Index range [lo, hi) of the samples of ``axis`` within ``c ± half``."""
    return int(np.searchsorted(axis, c - half, side="left")), int(np.searchsorted(axis, c + half, side="right"))


def iso11146_moments(
    data: Field | ArrayLike,
    dx: float | None = None,
    dy: float | None = None,
    *,
    iso11146_window: float = ISO11146_WINDOW,
) -> BeamMoments:
    """ISO 11146 centroid and second-moment radii with noise-floor removal (module docstring)."""
    if not (math.isfinite(iso11146_window) and iso11146_window > 0.0):
        raise ValueError(f"iso11146_window must be finite and > 0, got {iso11146_window!r}")
    i, dx, dy = _as_intensity(data, dx, dy)
    x, y = _axes(i.shape, dx, dy)
    frame_b, noise = _frame_floor(i)
    b = frame_b
    xc, yc, sx, sy = _moments(np.clip(i - b - BOOTSTRAP_NOISE_SIGMAS * noise, 0.0, None), x, y)
    seen: set[tuple[int, int, int, int]] = set()
    n_iter = 0
    while n_iter < MAX_ITER:
        n_iter += 1
        # full width iso11146_window·D4σ = iso11146_window·4σ -> half width 2·window·σ
        x0, x1 = _window(xc, 2.0 * iso11146_window * sx, x)
        y0, y1 = _window(yc, 2.0 * iso11146_window * sy, y)
        key = (x0, x1, y0, y1)
        if key in seen:
            break
        seen.add(key)
        outside = np.ones(i.shape, dtype=bool)
        outside[y0:y1, x0:x1] = False
        b = float(np.median(i[outside])) if np.count_nonzero(outside) >= FLOOR_MIN_PIXELS else frame_b
        xc, yc, sx, sy = _moments(i[y0:y1, x0:x1] - b, x[x0:x1], y[y0:y1])
    return BeamMoments(xc, yc, 2.0 * sx, 2.0 * sy, b, n_iter)


def second_moment_radius(field: Field, *, iso11146_window: float = ISO11146_WINDOW) -> tuple[float, float]:
    """``SecondMomentRadiusFn``: ISO 11146 (x, y) radius w = 2σ in mm (``dα`` for pupil_dc).

    Raises ValueError when no signal is left above the noise floor.
    """
    m = iso11146_moments(field, iso11146_window=iso11146_window)
    return m.wx, m.wy


def centroid(
    data: Field | ArrayLike,
    dx: float | None = None,
    dy: float | None = None,
    *,
    iso11146_window: float = ISO11146_WINDOW,
) -> tuple[float, float]:
    """ISO 11146 windowed, floor-subtracted centroid (x, y) in frame coordinates."""
    m = iso11146_moments(data, dx, dy, iso11146_window=iso11146_window)
    return m.xc, m.yc


def total_power(data: Field | ArrayLike, dx: float | None = None, dy: float | None = None) -> float:
    """P = Σ I·dx·dy (AC-10); for a Field I = |u|²."""
    i, dx, dy = _as_intensity(data, dx, dy)
    return float(i.sum()) * dx * dy


def _crossing(p: NDArray[np.float64], k: int, step: int, level: float) -> float:
    """Fractional index where ``p`` first drops below ``level`` walking from ``k`` by ``step``.

    Interpolates ln p, which is exact for a Gaussian profile.
    """
    j = k
    while 0 <= j + step < p.size and p[j + step] >= level:
        j += step
    if not 0 <= j + step < p.size:
        raise ValueError("profile does not fall to the 1/e² level inside the grid")
    a, c = p[j], p[j + step]
    if c <= 0.0:
        t = (a - level) / (a - c)
    else:
        t = (math.log(a) - math.log(level)) / (math.log(a) - math.log(c))
    return j + step * t


def _peak(p: NDArray[np.float64], k: int) -> float:
    """Peak value from a parabola through ln p at ``k − 1, k, k + 1`` (exact for a Gaussian)."""
    if 0 < k < p.size - 1 and np.all(p[k - 1 : k + 2] > 0.0):
        lm, l0, lp = np.log(p[k - 1 : k + 2])
        den = lm - 2.0 * l0 + lp
        if den < 0.0:
            return math.exp(l0 - (lp - lm) ** 2 / (8.0 * den))
    return float(p[k])


def radius_1e2(data: Field | ArrayLike, dx: float | None = None, dy: float | None = None) -> tuple[float, float]:
    """1/e² radius (x, y): half the full width at 1/e² of the peak on cuts through the peak pixel."""
    i, dx, dy = _as_intensity(data, dx, dy)
    ky, kx = np.unravel_index(int(np.argmax(i)), i.shape)
    out = []
    for p, k, d in ((i[ky, :], int(kx), dx), (i[:, kx], int(ky), dy)):
        level = _peak(p, k) * math.exp(-2.0)
        out.append(0.5 * (_crossing(p, k, 1, level) - _crossing(p, k, -1, level)) * d)
    return out[0], out[1]


def airy_first_zero(
    data: Field | ArrayLike,
    dx: float | None = None,
    dy: float | None = None,
    *,
    center: tuple[float, float] | None = None,
    r_max: float | None = None,
) -> float:
    """Radius of the first minimum of the azimuthally averaged profile (Airy r₁, AC-9).

    The profile is sampled with cubic interpolation on ``AIRY_N_ANGLES`` spokes every
    ``AIRY_STEP_PX`` pixel and the minimum is refined with a parabola. ``center`` (frame
    coordinates) defaults to the centroid of ``max(I − I_max/2, 0)``, i.e. of the core.
    ``r_max`` defaults to the distance from the centre to the nearest grid edge.
    """
    i, dx, dy = _as_intensity(data, dx, dy)
    ny, nx = i.shape
    x, y = _axes(i.shape, dx, dy)
    if center is None:
        core = np.clip(i - AIRY_CORE_LEVEL * float(i.max()), 0.0, None)
        p = float(core.sum())
        if not p > 0.0:
            raise ValueError("no signal")
        center = (float(core.sum(axis=0) @ x) / p, float(core.sum(axis=1) @ y) / p)
    cx, cy = center[0] / dx + nx // 2, center[1] / dy + ny // 2  # pixel coordinates
    edge = min(cx * dx, (nx - 1 - cx) * dx, cy * dy, (ny - 1 - cy) * dy)
    r_max = edge if r_max is None else min(r_max, edge)
    h = AIRY_STEP_PX * min(dx, dy)
    r = np.arange(0.0, r_max, h)
    if r.size < 4:
        raise ValueError("grid too small around the centre")
    th = np.arange(AIRY_N_ANGLES) * (2.0 * math.pi / AIRY_N_ANGLES)
    px = cx + np.outer(np.cos(th), r) / dx
    py = cy + np.outer(np.sin(th), r) / dy
    prof = ndimage.map_coordinates(i, [py.ravel(), px.ravel()], order=3, mode="nearest").reshape(px.shape).mean(axis=0)
    below = np.nonzero(prof < AIRY_CORE_LEVEL * prof[0])[0]
    if below.size == 0:
        raise ValueError("profile does not fall below half of its peak")
    for k in range(max(int(below[0]), 1), r.size - 1):
        if prof[k] <= prof[k - 1] and prof[k] < prof[k + 1]:
            den = prof[k - 1] - 2.0 * prof[k] + prof[k + 1]
            return float(r[k] + 0.5 * h * (prof[k - 1] - prof[k + 1]) / den)
    raise ValueError("no minimum of the radial profile inside r_max")


def contrast(profile: ArrayLike, *, harmonic: int | None = None) -> float:
    """Fringe contrast of an intensity profile.

    ``harmonic=None``: Michelson (I_max − I_min)/(I_max + I_min) over all samples.
    ``harmonic=k``: the profile is taken as periodic along its last axis (rows of a 2-D
    array are averaged) and the contrast is 2|c_k|/c_0 of its DFT, i.e. b/a for
    ``a + b·cos(2πk·x/L + φ)`` (AC-15 weak-object grating).
    """
    p = np.asarray(profile, dtype=np.float64)
    if harmonic is None:
        hi, lo = float(p.max()), float(p.min())
        if not hi + lo > 0.0:
            raise ValueError("profile has no positive intensity")
        return (hi - lo) / (hi + lo)
    if p.ndim == 2:
        p = p.mean(axis=0)
    if p.ndim != 1:
        raise ValueError("harmonic contrast needs a 1-D or 2-D profile")
    if not 0 < harmonic < (p.size + 1) // 2:
        raise ValueError(f"harmonic must be in 1..{(p.size - 1) // 2}, got {harmonic}")
    c = np.fft.rfft(p)
    if not c[0].real > 0.0:
        raise ValueError("profile has no positive mean")
    return float(2.0 * abs(c[harmonic]) / c[0].real)


def rms_wavefront(
    w: ArrayLike,
    weights: ArrayLike | None = None,
    *,
    remove_tilt: bool = False,
    dx: float = 1.0,
    dy: float = 1.0,
) -> float:
    """Weighted RMS of a wavefront (or wavefront difference) after removing piston.

    ``weights`` is a boolean pupil mask or non-negative weights (e.g. intensity); None is
    uniform. Only finite samples with positive weight count. ``remove_tilt`` also removes
    the weighted least-squares plane in ``x``, ``y`` (pitch ``dx``, ``dy``). The result is
    in the units of ``w`` (waves, rad, mm); unwrapping phase is the caller's job.
    """
    w = np.asarray(w, dtype=np.float64)
    wt = np.ones_like(w) if weights is None else np.broadcast_to(np.asarray(weights, dtype=np.float64), w.shape)
    if np.any(wt < 0.0):
        raise ValueError("weights must be non-negative")
    ok = np.isfinite(w) & (wt > 0.0)
    if not np.any(ok):
        raise ValueError("no samples with positive weight")
    v, a = w[ok], wt[ok]
    if remove_tilt:
        if w.ndim != 2:
            raise ValueError("remove_tilt needs a 2-D wavefront")
        x, y = _axes(w.shape, dx, dy)
        xx, yy = np.meshgrid(x, y)
        basis = np.stack([np.ones_like(v), xx[ok], yy[ok]], axis=1)
        sw = np.sqrt(a)
        coef = np.linalg.lstsq(basis * sw[:, None], v * sw, rcond=None)[0]
        v = v - basis @ coef
    else:
        v = v - float(a @ v) / float(a.sum())
    return math.sqrt(float(a @ v**2) / float(a.sum()))
