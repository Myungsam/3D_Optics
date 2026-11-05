"""Verifier p0-v-cyl: the Rayleigh-Sommerfeld reference for a hard-edged disc (E1c, plan line 399).

Imports numpy and scipy only. ``rs_disc`` is a true double sum over the disc from boundary data on one plane, with no
Fresnel, Debye or ASM step, so it can judge any route that leaves that plane. What it claims and doesn't:

- Given the boundary data on a plane, it is the exact scalar field of the half-space behind that plane (the Rayleigh-
  Sommerfeld integral of the first kind). The uniform disc's exact on-axis formula checks it to round-off.
- For a perfect sphere and for an ideal lens the boundary data is exact too, hard edge included.
- For AL100200G the boundary data on the flat back comes from :class:`AsphereExit`: meridional rays through the real
  EVENASPH front, written here from the surface data. That is the same physics as v1.1's a2 map (ray map, no diffraction
  inside the glass), computed independently. So on AL100200G this reference can say "the route from the exit plane to
  the focus and past it is right or wrong, for the a2 boundary data". It can't say what the true field inside the 19 mm
  of glass is. An edge wave born at the front face would, in a full wave calculation, leave the rim of the exit plane
  slightly blurred (over sqrt(lambda t) ~ 0.1 mm of 41 mm) rather than sharp. Vector effects at NA 0.21 are out too.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline

MM_PER_UM = 1e-3


class DiscPlane:
    """Rotationally symmetric boundary data on one plane: ``amp(rho) * exp(1j * phase(rho))`` for ``rho < a``, zero
    outside. ``dphase`` is the phase's radial derivative, used to place the quadrature."""

    def __init__(self, a: float, amp, phase, dphase, k: float) -> None:
        self.a, self.amp, self.phase, self.dphase, self.k = a, amp, phase, dphase, k


def _panels(edges) -> tuple:
    nodes, weights = np.polynomial.legendre.leggauss(16)
    mid = 0.5 * (edges[1:] + edges[:-1])
    half = 0.5 * (edges[1:] - edges[:-1])
    return (mid[:, None] + half[:, None] * nodes).ravel(), (half[:, None] * weights).ravel()


def rs_disc(plane: DiscPlane, x, z: float, *, block: int = 64, derivative: bool = False):
    """The Rayleigh-Sommerfeld integral of the first kind at the points (x, 0, z), z measured from the plane::

        U(P) = (1/2 pi) int int U0(Q) (z/r) (ik + 1/r) exp(-ikr)/r dA

    The radial sum is 16-point Gauss-Legendre on panels placed so the phase moves 12 rad per panel at most, and the hard
    edge is a panel end. The azimuth sum is the midpoint rule on (0, pi), spectrally accurate on a periodic even
    integrand once the node count passes 2 k rho x / r. Both counts come from the phase. Cost per point is about the
    product of the phase ranges, so widen the plane slowly: a plane 5 mm past an f = 200 mm focus with NA 0.2 costs ~1e7
    terms per point at the beam's edge."""
    x = np.atleast_1d(np.asarray(x, np.float64))
    k = plane.k
    grid = np.linspace(0.0, plane.a, 4001)
    out = np.zeros(x.size, np.complex128)
    for ix, xi in enumerate(x):
        r0 = np.sqrt(z * z + grid * grid + xi * xi)
        rate = np.abs(plane.dphase(grid) + k * grid / r0) + k * abs(xi) / r0
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(grid))])
        n_panels = max(4, int(math.ceil(cum[-1] / 12.0)))
        edges = np.interp(np.linspace(0.0, cum[-1], n_panels + 1), cum, grid)
        edges[0], edges[-1] = 0.0, plane.a
        rho, w = _panels(edges)
        u0 = plane.amp(rho) * np.exp(1j * plane.phase(rho)) * rho * w
        total = 0.0j
        for start in range(0, rho.size, block * 16):
            i = slice(start, start + block * 16)
            rr = rho[i]
            a2 = z * z + rr * rr + xi * xi
            b = 2.0 * rr * xi
            n_phi = 1 if xi == 0.0 else int(2.0 * k * float(b.max()) / (2.0 * math.sqrt(float(a2.min())))) + 40
            cosp = np.cos(np.pi * (np.arange(n_phi) + 0.5) / n_phi)
            r = np.sqrt(a2[:, None] - b[:, None] * cosp[None, :])
            term = (z / r) * (1j * k + 1.0 / r) * np.exp(-1j * k * r) / r
            total += (u0[i] * term.sum(axis=1)).sum() * (2.0 * np.pi / n_phi)
        out[ix] = total / (2.0 * np.pi)
    return out


def uniform_axis_exact(a: float, z: float, k: float) -> complex:
    """The exact on-axis RS field of a uniform plane wave through a disc: exp(-ikz) - (z/R) exp(-ikR)."""
    big_r = math.hypot(a, z)
    return complex(np.exp(-1j * k * z) - (z / big_r) * np.exp(-1j * k * big_r))


def plane_uniform(a: float, k: float) -> DiscPlane:
    return DiscPlane(a, lambda r: np.ones_like(r), lambda r: np.zeros_like(r), lambda r: np.zeros_like(r), k)


def plane_sphere(a: float, f: float, k: float, *, amp=None) -> DiscPlane:
    """A converging exact sphere to the point at distance ``f``: phase = -k0*OPL = +k (sqrt(rho^2 + f^2) - f)."""
    return DiscPlane(
        a,
        (lambda r: np.ones_like(r)) if amp is None else amp,
        lambda r: k * (np.sqrt(r * r + f * f) - f),
        lambda r: k * r / np.sqrt(r * r + f * f),
        k,
    )


def plane_paraxial(a: float, f: float, k: float, *, amp=None) -> DiscPlane:
    """The PARAXIAL lens's parabolic wavefront, phase = +k rho^2 / 2f (preamble)."""
    return DiscPlane(
        a,
        (lambda r: np.ones_like(r)) if amp is None else amp,
        lambda r: 0.5 * k * r * r / f,
        lambda r: k * r / f,
        k,
    )


class AsphereExit:
    """A plano-convex EVENASPH singlet (front vertex at s = 0, flat back at s = t) by meridional rays: the boundary data
    just past the flat back for an axial plane wave of unit flux in a disc of radius ``h_max`` on the front.
    ``amp_model``: ``flux`` makes |u|^2 the flux density through the plane (v1.1's a2 rule), ``scalar`` makes
    n cos(theta) |U|^2 that flux. ``amp_in`` is the input amplitude against the ray height (a Gaussian, a taper).
    ``alphas``: pairs (power, coefficient), the EVENASPH terms alpha * r^power."""

    def __init__(self, curv, conic, alphas, t, n, h_max, k, *, amp_model="flux", n_rays=8001, amp_in=None) -> None:
        h = np.linspace(0.0, h_max, n_rays)
        r2 = h * h
        root = np.sqrt(1.0 - (1.0 + conic) * curv * curv * r2)
        sag = curv * r2 / (1.0 + root)
        slope = curv * h / root
        for power, alpha in alphas:
            sag = sag + alpha * h**power
            slope = slope + power * alpha * h ** (power - 1)
        norm = np.sqrt(1.0 + slope * slope)
        nr, nz = -slope / norm, 1.0 / norm  # the normal, toward the glass
        cos1 = nz
        cos2 = np.sqrt(1.0 - (1.0 - cos1 * cos1) / (n * n))
        eta = 1.0 / n
        dr = (cos2 - eta * cos1) * nr  # Snell: d = eta i + (cos2 - eta cos1) N, i = (0, 1)
        dz = eta + (cos2 - eta * cos1) * nz
        path = (t - sag) / dz
        rho = h + path * dr
        self.h, self.rho, self.opl, self.sin_air = h, rho, sag + n * path, n * dr
        self.k, self.t, self.h_max, self.amp_model = k, t, h_max, amp_model
        self.opl_spline = CubicSpline(self.rho, self.opl)
        self.dopl = self.opl_spline.derivative()
        self.h_of_rho = CubicSpline(self.rho, self.h)
        self.dh = self.h_of_rho.derivative()
        self.sin_of_rho = CubicSpline(self.rho, self.sin_air)
        self.amp_in = (lambda hh: np.ones_like(hh)) if amp_in is None else amp_in

    def amp(self, r):
        hh = self.h_of_rho(r)
        d0 = float(self.dh(0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(r > 1e-12, hh / r * self.dh(r), d0 * d0)
        a = self.amp_in(hh) * np.sqrt(np.abs(ratio))
        if self.amp_model == "scalar":
            a = a / np.sqrt(np.sqrt(np.maximum(1.0 - self.sin_of_rho(r) ** 2, 1e-12)))
        return a

    def plane(self) -> DiscPlane:
        k = self.k
        return DiscPlane(
            float(self.rho[-1]), self.amp, lambda r: -k * self.opl_spline(r), lambda r: -k * self.dopl(r), k
        )


def al100200g_exit(wl_um: float, n: float, h_max: float = 42.5, **kw) -> AsphereExit:
    """AL100200G's real surfaces, typed from tests/data/zmx/AL100200G.zmx: front EVENASPH, 19 mm of glass, flat back."""
    k = 2.0 * math.pi / (wl_um * MM_PER_UM)
    alphas = [(4, 4.7161598299657301e-08), (6, 6.9611893658457779e-13)]
    return AsphereExit(9.625146704175739643e-03, -1.0, alphas, 19.0, n, h_max, k, **kw)
