"""Independent oracles for the wave tests (numpy only, no optray propagator or metric).

- :func:`sphere_phase`: the exact spherical wavefront, D18 sign (phase = −k·OPL; R < 0 converges to s − R).
- :func:`exact_asm`: band-limited angular spectrum, H = exp(−i·(k_z − k)·Δs) on the FFT grid (D18 rev2); exact for a
  field that is band-limited on its grid and stays inside its (periodic) window.
- :func:`encircled_energy`, :func:`second_moment_radii`: intensity metrics on a sampled plane.
"""

import math

import numpy as np


def grid_coords(shape, dx, dy):
    """Centred sample coordinates (mm) of an ``(ny, nx)`` grid: ``x`` row vector, ``y`` column vector."""
    ny, nx = shape
    return (np.arange(nx) - nx // 2)[None, :] * dx, (np.arange(ny) - ny // 2)[:, None] * dy


def sphere_phase(x, y, radius_mm, k_per_mm):
    """Exact sphere of radius ``R`` through the plane's origin: φ = −k·R·(√(1 + r²/R²) − 1). Paraxially
    φ ≈ −k·r²/(2R), so R < 0 is exp(+i·k·r²/(2|R|)), a wave converging to the centre |R| downstream (D18)."""
    t2 = (x * x + y * y) / (radius_mm * radius_mm)
    return -k_per_mm * radius_mm * t2 / (np.sqrt(1.0 + t2) + 1.0)


def exact_asm(u, d_mm, wl_medium_mm, ds_mm):
    """``u`` (square pitch ``d_mm``) propagated by ``ds_mm`` with the exact angular spectrum; evanescent waves dropped."""
    k = 2.0 * math.pi / wl_medium_mm
    ny, nx = u.shape
    fx, fy = np.fft.fftfreq(nx, d_mm)[None, :], np.fft.fftfreq(ny, d_mm)[:, None]
    kz = np.sqrt(np.maximum(k * k - (2.0 * math.pi) ** 2 * (fx * fx + fy * fy), 0.0))
    spec = np.fft.fft2(np.fft.ifftshift(np.asarray(u, np.complex128)))
    return np.fft.fftshift(np.fft.ifft2(spec * np.exp(-1j * (kz - k) * ds_mm)))


def disc_on_sphere_focus(a_mm, radius_mm, wl_um, ds_mm, n_grid, d_mm):
    """Intensity of a uniform disc of radius ``a`` on the exact sphere ``R`` after ``ds`` in air (exact ASM on an
    ``n_grid``² grid of pitch ``d_mm``; the caller sizes the window to hold the disc and its spread)."""
    x, y = grid_coords((n_grid, n_grid), d_mm, d_mm)
    k = 2.0 * math.pi / (wl_um * 1e-3)
    u = (x * x + y * y <= a_mm * a_mm) * np.exp(1j * sphere_phase(x, y, radius_mm, k))
    return np.abs(exact_asm(u, d_mm, wl_um * 1e-3, ds_mm)) ** 2


def encircled_energy(intensity, dx, dy, radii):
    """Fraction of the plane's power inside each radius about the grid centre (pixel centres)."""
    x, y = grid_coords(intensity.shape, dx, dy)
    r = np.hypot(x, y).ravel()
    order = np.argsort(r, kind="stable")
    cum = np.cumsum(np.asarray(intensity, np.float64).ravel()[order])
    idx = np.searchsorted(r[order], np.asarray(radii, np.float64), side="right")
    return np.where(idx > 0, cum[np.maximum(idx - 1, 0)], 0.0) / cum[-1]


def second_moment_radii(intensity, dx, dy):
    """(w_x, w_y): twice the centred standard deviation of each marginal (D4σ/2, ISO 11146)."""
    inten = np.asarray(intensity, np.float64)
    x, y = grid_coords(inten.shape, dx, dy)
    total = inten.sum()
    px, py = inten.sum(axis=0) / total, inten.sum(axis=1) / total
    x, y = x.ravel(), y.ravel()
    mx, my = float((px * x).sum()), float((py * y).sum())
    return 2.0 * math.sqrt(float((px * (x - mx) ** 2).sum())), 2.0 * math.sqrt(float((py * (y - my) ** 2).sum()))
