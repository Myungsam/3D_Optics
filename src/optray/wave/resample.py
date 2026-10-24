"""Chief-centred, power-preserving resampling onto a :class:`GridSpec` (CCR C3; AC-16).

``ENTRYPOINTS["resample_to_grid"]`` = :func:`resample_to_grid`. The source and target grids are
both centred on the chief ray at pixel ``(ny // 2, nx // 2)``, so source sample ``j`` sits at
``(j − nx // 2)·dx_s`` and target sample ``i`` at ``(i − n // 2)·dx_t``; the chief stays on the
centre pixel and no sub-pixel shift is introduced.

Each axis is resampled by its own dense linear operator (separable, so ``dx ≠ dy`` is free):

- target finer (``dx_t < dx_s``), Fields: band-limited (Whittaker–Shannon / Fourier) interpolation,
  ``R[i, j] = sinc((x_i − x_j)/dx_s)``; at equal pitch this is the identity (crop / zero-pad);
- target coarser: area weighting, ``R[i, j] = overlap(pixel i, pixel j)/dx_t``.

Power ``Σ|u|²·dx·dy`` is preserved up to what the target window crops. A :class:`Field` that
meets a coarser axis is rebuilt from the area-mean amplitude and the area-mean intensity
(``u_out = ū·sqrt(Ī)/|ū|``), because averaging a complex amplitude alone loses the power of any
phase slope inside a target pixel. When only one axis coarsens (an anamorphic target), that axis is resampled and
rebuilt first, then the finer axis by its band-limited operator alone (W7 L2). Intensity arrays (and the
intensity used in that rebuild) always use the area kernel, which neither overshoots a hard edge nor changes power;
an intensity array comes back as an intensity array.

``tier="full"`` targets ``grid.n`` samples per axis at ``grid.dx_mm``/``dy_mm`` (``None`` keeps
the source pitch). ``"preview"`` targets ``grid.preview_n`` and, where the grid pitch is set,
scales it by ``n/preview_n`` so the ``grid.n`` window is kept. An intensity array carries no
pitch, so ``src_dx_mm``/``src_dy_mm`` are required for it.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from optray.contracts.wave_types import Field, GridSpec

_PITCH_RTOL = 1e-9  # pitches equal within this are "the same" (identity operator)


def _axis_operator(n_out: int, n_in: int, d_out: float, d_in: float, *, area: bool = False) -> NDArray[np.float64]:
    """``(n_out, n_in)`` operator for one axis; both axes of samples centred on index ``n // 2``.

    ``area=True`` forces the area-overlap kernel (intensities: no overshoot, exact power)."""
    x_out = (np.arange(n_out) - n_out // 2) * d_out
    x_in = (np.arange(n_in) - n_in // 2) * d_in
    if not area and d_out <= d_in * (1 + _PITCH_RTOL):
        return np.sinc((x_out[:, None] - x_in[None, :]) / d_in)
    lo = np.maximum(x_out[:, None] - 0.5 * d_out, x_in[None, :] - 0.5 * d_in)
    hi = np.minimum(x_out[:, None] + 0.5 * d_out, x_in[None, :] + 0.5 * d_in)
    return np.clip(hi - lo, 0.0, None) / d_out


def _target(grid: GridSpec, tier: Literal["preview", "full"], dx_s: float, dy_s: float) -> tuple[int, float, float]:
    n = grid.preview_n if tier == "preview" else grid.n
    scale = grid.n / n if tier == "preview" else 1.0  # preview keeps the grid.n window
    dx = dx_s if grid.dx_mm is None else grid.dx_mm * scale
    dy = dy_s if grid.dy_mm is None else grid.dy_mm * scale
    return n, dx, dy


def _apply(ry: NDArray, rx: NDArray, a: NDArray) -> NDArray:
    return ry @ a @ rx.T


def resample_to_grid(
    data: Field | ArrayLike,
    grid: GridSpec,
    *,
    tier: Literal["preview", "full"] = "full",
    src_dx_mm: float | None = None,
    src_dy_mm: float | None = None,
) -> Field | NDArray[np.float64]:
    """Resample ``data`` onto ``grid`` (square ``n × n``), chief-centred and power-preserving.

    ``data`` is a :class:`Field` (returned as a Field with the same ``s_mm``, ``frame``, ``n``,
    ``representation`` and references; ``src_dx_mm``/``src_dy_mm`` ignored) or a 2-D intensity
    array, whose source pitch ``src_dx_mm``/``src_dy_mm`` is required (``ValueError`` otherwise)
    and which returns an intensity array.
    """
    src = data
    is_field = isinstance(src, Field)
    if is_field:
        u = src.u
        dx_s, dy_s = src.dx, src.dy
    else:
        u = np.asarray(src)
        if u.ndim != 2:
            raise ValueError("an intensity input must be 2-D")
        if src_dx_mm is None or src_dy_mm is None or src_dx_mm <= 0 or src_dy_mm <= 0:
            raise ValueError("an intensity input needs positive src_dx_mm and src_dy_mm")
        dx_s, dy_s = float(src_dx_mm), float(src_dy_mm)
    ny, nx = u.shape
    n, dx_t, dy_t = _target(grid, tier, dx_s, dy_s)
    if not is_field:
        ay = _axis_operator(n, ny, dy_t, dy_s, area=True)
        ax = _axis_operator(n, nx, dx_t, dx_s, area=True)
        return _apply(ay, ax, u.astype(np.float64))

    ry = _axis_operator(n, ny, dy_t, dy_s)
    rx = _axis_operator(n, nx, dx_t, dx_s)

    coarse_x, coarse_y = dx_t > dx_s * (1 + _PITCH_RTOL), dy_t > dy_s * (1 + _PITCH_RTOL)
    ry32, rx32 = ry.astype(np.float32), rx.astype(np.float32)
    if coarse_x != coarse_y:  # one axis finer, one coarser: one axis at a time (W7 L2)
        out = _mixed(u, ry32, rx32, n, ny, nx, dy_t, dy_s, dx_t, dx_s, coarse_y)
        return dataclasses.replace(src, u=np.ascontiguousarray(out, dtype=np.complex64), dx=dx_t, dy=dy_t)
    out = _apply(ry32, rx32, u)
    if coarse_x:
        ay = _axis_operator(n, ny, dy_t, dy_s, area=True).astype(np.float32)
        ax = _axis_operator(n, nx, dx_t, dx_s, area=True).astype(np.float32)
        out = _rebuild(out, _apply(ay, ax, (np.abs(u) ** 2).astype(np.float32)))
    return dataclasses.replace(src, u=np.ascontiguousarray(out, dtype=np.complex64), dx=dx_t, dy=dy_t)


def _rebuild(out: NDArray, inten: NDArray) -> NDArray:
    """``out`` with its magnitude replaced by ``sqrt(inten)`` (the area-mean intensity), phase kept."""
    mag = np.abs(out)
    scale = np.divide(np.sqrt(inten), mag, out=np.zeros_like(mag), where=mag > 0)
    return np.where(mag > 0, out * scale, np.sqrt(inten).astype(out.dtype))


def _mixed(
    u: NDArray,
    ry32: NDArray,
    rx32: NDArray,
    n: int,
    ny: int,
    nx: int,
    dy_t: float,
    dy_s: float,
    dx_t: float,
    dx_s: float,
    coarse_y: bool,
) -> NDArray:
    """An anamorphic resample (one axis coarser, one finer) one axis at a time: the coarser axis first, its amplitude
    rebuilt from that axis' area-mean intensity, then the finer axis by its band-limited operator alone, so the finer
    axis keeps the Whittaker-Shannon interpolation (W7 L2: a 2-D area rebuild blended it into a staircase)."""
    inten = (np.abs(u) ** 2).astype(np.float32)
    if coarse_y:
        ay = _axis_operator(n, ny, dy_t, dy_s, area=True).astype(np.float32)
        mid = _rebuild(ry32 @ u, ay @ inten)
        return mid @ rx32.T
    ax = _axis_operator(n, nx, dx_t, dx_s, area=True).astype(np.float32)
    mid = _rebuild(u @ rx32.T, inten @ ax.T)
    return ry32 @ mid
