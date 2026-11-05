"""Verifier p0-v-cyl: independent wave references for E1i (cylinder) and E1c (disc); plan lines 399, 405 and F38.

Imports numpy and scipy only: no ``optray``, no ``proto``, no experiment script. Every scene is built from its stated
numbers. Sign (preamble, D18): fields go as exp(+iwt - ikz), phase = -k0*OPL. Three references live here.

``flat_axis``
    The cylinder's flat axis. A TOROIDAL surface with rotation radius 0 is translation invariant along it, so k_x is
    conserved exactly through both faces and that axis sees only two index steps: a dense 1-D angular spectrum with
    k_z = sqrt((n k0)^2 - k_x^2) and the analytic Gaussian with the reduced distance.

``kirchhoff_*``
    The curved axis of a cylinder as a true 2-D problem in (y, z), scalar: Green's identity over a surface with
    G = (i/4) H0^(2)(k r), the local plane-wave rule on each interface (tangential wave number continuous, Snell for
    the normal one, flux n cos(theta) |U|^2 conserved or a Fresnel t), and direct summation, one sample at a time, with
    no FFT and no thin-element step. A smooth taper keeps the sum within ``delta`` rad of each sample's own direction;
    the sampling only has to follow the phase of the product inside that window (convergence is measured). It is
    physical optics: right for a smooth wave on a surface with radius >> lambda, wrong in a caustic on the surface and
    for a hard edge's near field.

``rod_*``
    A circular rod lens in air (45-940's shape) has an exact 2-D solution: the Debye p = 1 term of the Mie series, TE or
    TM, with the exact interface coefficients in the cylindrical-wave basis and a true Gaussian beam by plane-wave
    decomposition. No ray, no sampled interface. This one is the check on ``kirchhoff_*`` too.

The hard-edged disc of E1c is in ``p0-v-cyl_disc.py``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import special

MM_PER_UM = 1e-3


def n_bk7(wl_um: float) -> float:
    """N-BK7 and BK7 (Schott Sellmeier), typed from the catalogue rather than read from ``optray``."""
    l2 = wl_um * wl_um
    s = 1.03961212 * l2 / (l2 - 0.00600069867)
    s += 0.231792344 * l2 / (l2 - 0.0200179144)
    s += 1.01046945 * l2 / (l2 - 103.560653)
    return math.sqrt(1.0 + s)


def moments(y, intensity) -> tuple[float, float]:
    """(centroid, w = 2 sigma) of a marginal on a uniform grid."""
    total = float(np.sum(intensity))
    c = float(np.sum(y * intensity)) / total
    return c, 2.0 * math.sqrt(float(np.sum((y - c) ** 2 * intensity)) / total)


# ---------------------------------------------------------------------------------------------------------- flat axis


def flat_axis_analytic(w0_mm: float, wl_um: float, reduced_mm: float) -> float:
    """Gaussian radius after a reduced distance (zR in vacuum units: the physical distance / n)."""
    z_r = math.pi * w0_mm**2 / (wl_um * MM_PER_UM)
    return w0_mm * math.hypot(1.0, reduced_mm / z_r)


def flat_axis(w0_mm: float, wl_um: float, legs: list[tuple[float, float]], *, n_grid: int = 2**14) -> float:
    """Dense 1-D angular spectrum through ``legs`` [(n, length_mm)]: the 2-sigma radius at the end."""
    half = 12.0 * w0_mm
    dx = 2.0 * half / n_grid
    x = (np.arange(n_grid) - n_grid // 2) * dx
    u = np.exp(-((x / w0_mm) ** 2)).astype(np.complex128)
    kx = 2.0 * math.pi * np.fft.fftfreq(n_grid, dx)
    k0 = 2.0 * math.pi / (wl_um * MM_PER_UM)
    spec = np.fft.fft(np.fft.ifftshift(u))
    for n, length in legs:
        kz = np.sqrt(np.maximum((n * k0) ** 2 - kx**2, 0.0))
        spec = spec * np.exp(-1j * (kz - n * k0) * length)  # the carrier only adds a constant
    out = np.fft.fftshift(np.fft.ifft(spec))
    return moments(x, np.abs(out) ** 2)[1]


# ---------------------------------------------------------------------------------------------------------- Kirchhoff


class Sheet:
    """Samples of one side of a surface: position, unit normal toward the side the wave leaves on, arc step, field and
    local unit wave direction."""

    def __init__(self, y, z, ny, nz, dl, u=None, dy=None, dz=None) -> None:
        self.y, self.z, self.ny, self.nz, self.dl = y, z, ny, nz, dl
        self.u, self.dy, self.dz = u, dy, dz


def sheet_plane(z0: float, half: float, n_samples: int) -> Sheet:
    y = np.linspace(-half, half, n_samples)
    return Sheet(y, np.full_like(y, z0), np.zeros_like(y), np.ones_like(y), np.full_like(y, y[1] - y[0]))


def sheet_conic(z_vertex: float, radius: float, half: float, n_samples: int) -> Sheet:
    """A spherical profile, sag = R - sign(R) sqrt(R^2 - y^2); normal toward +z. Uniform in y."""
    y = np.linspace(-half, half, n_samples)
    c = 1.0 / radius
    root = np.sqrt(1.0 - (c * y) ** 2)
    z = z_vertex + c * y * y / (1.0 + root)
    slope = c * y / root
    norm = np.hypot(slope, 1.0)
    return Sheet(y, z, -slope / norm, 1.0 / norm, norm * (y[1] - y[0]))


def sheet_rod(a: float, *, front: bool, psi_max: float, n_samples: int, z_vertex: float = 0.0) -> Sheet:
    """A rod of radius ``a`` with its front vertex at ``z_vertex``. Normal toward the side the wave leaves on: into the
    rod on the front face, out of it on the back face. Uniform in angle about the rod's axis."""
    psi = np.linspace(-psi_max, psi_max, n_samples)
    y = a * np.sin(psi)
    if front:
        z = z_vertex + a * (1.0 - np.cos(psi))
        ny, nz = -np.sin(psi), np.cos(psi)
    else:
        z = z_vertex + a * (1.0 + np.cos(psi))
        ny, nz = np.sin(psi), np.cos(psi)
    return Sheet(y, z, ny, nz, np.full_like(psi, a * (psi[1] - psi[0])))


def gaussian_on(sheet: Sheet, w0: float, z_waist: float, k: float) -> None:
    """A paraxial 1-D Gaussian (waist at ``z_waist``, unit peak there) and its direction on the sheet."""
    z_r = 0.5 * k * w0 * w0
    q = (sheet.z - z_waist) + 1j * z_r
    q0 = 1j * z_r
    sheet.u = np.sqrt(q0 / q) * np.exp(-1j * k * (sheet.z - z_waist) - 0.5j * k * sheet.y**2 / q)
    dy = sheet.y * np.real(1.0 / q)
    dz = 1.0 + 0.5 * sheet.y**2 * np.real(-1.0 / q**2)
    norm = np.hypot(dy, dz)
    sheet.dy, sheet.dz = dy / norm, dz / norm


def refract(sheet: Sheet, n1: float, n2: float, *, model: str = "flux") -> None:
    """In place: the field and direction just past the interface. Tangential wave number continuous. ``flux`` conserves
    n cos(theta) |U|^2 (v1.1's rule); ``te`` and ``tm`` use the Fresnel t."""
    tau_y, tau_z = sheet.nz, -sheet.ny  # the tangent
    cos1 = sheet.dy * sheet.ny + sheet.dz * sheet.nz
    sin1 = sheet.dy * tau_y + sheet.dz * tau_z
    sin2 = n1 / n2 * sin1
    cos2 = np.sqrt(np.maximum(1.0 - sin2 * sin2, 0.0))
    sheet.dy = cos2 * sheet.ny + sin2 * tau_y
    sheet.dz = cos2 * sheet.nz + sin2 * tau_z
    if model == "flux":
        t = np.sqrt(n1 * cos1 / (n2 * np.maximum(cos2, 1e-12)))
    elif model == "te":
        t = 2.0 * n1 * cos1 / (n1 * cos1 + n2 * cos2)
    elif model == "tm":
        t = 2.0 * n1 * cos1 / (n2 * cos1 + n1 * cos2)
    else:
        raise ValueError(model)
    sheet.u = sheet.u * t


def _taper(cos_dir, delta: float):
    """1 inside delta/2 of the sample's direction, raised cosine to 0 at delta, as a function of the angle."""
    ang = np.sqrt(np.maximum(2.0 * (1.0 - cos_dir), 0.0))
    t = np.clip((ang - 0.5 * delta) / (0.5 * delta), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * t))


def propagate(sheet: Sheet, py, pz, nk: float, *, delta: float = 0.2, chunk: int = 64, want_grad: bool = True):
    """Green's identity from ``sheet`` to the points (py, pz) in a medium of wave number ``nk``. Returns (U, dU/dy,
    dU/dz). The Hankel functions use their asymptotic form with the 1/x term: kr >= 1000 here, the error is ~1e-6."""
    py, pz = np.atleast_1d(py), np.atleast_1d(pz)
    u = np.zeros(py.size, np.complex128)
    gy = np.zeros(py.size, np.complex128)
    gz = np.zeros(py.size, np.complex128)
    cos_d = sheet.dy * sheet.ny + sheet.dz * sheet.nz
    for start in range(0, py.size, chunk):
        i = slice(start, start + chunk)
        ry = py[i][:, None] - sheet.y[None, :]
        rz = pz[i][:, None] - sheet.z[None, :]
        r = np.hypot(ry, rz)
        x = nk * r
        common = np.sqrt(2.0 / (np.pi * x)) * np.exp(-1j * (x - 0.25 * np.pi))
        h0 = common * (1.0 + 0.125j / x)
        h1 = 1j * common * (1.0 - 0.375j / x)
        cos_chi = (ry * sheet.ny + rz * sheet.nz) / r
        kernel = 0.25 * nk * (h0 * cos_d - 1j * h1 * cos_chi)
        term = kernel * sheet.u * sheet.dl * _taper((ry * sheet.dy + rz * sheet.dz) / r, delta)
        u[i] = term.sum(axis=1)
        if want_grad:
            gy[i] = (-1j * nk * (ry / r) * term).sum(axis=1)
            gz[i] = (-1j * nk * (rz / r) * term).sum(axis=1)
    return u, gy, gz


def arrive(sheet: Sheet, source: Sheet, nk: float, *, delta: float = 0.2) -> None:
    """Fill ``sheet`` with the wave from ``source``: the field and the local wave direction read from the gradient."""
    u, gy, gz = propagate(source, sheet.y, sheet.z, nk, delta=delta)
    sheet.u = u
    with np.errstate(divide="ignore", invalid="ignore"):
        dy = -np.imag(gy / u) / nk
        dz = -np.imag(gz / u) / nk
    bad = ~(np.isfinite(dy) & np.isfinite(dz)) | (u == 0)
    dy[bad], dz[bad] = 0.0, 1.0
    norm = np.hypot(dy, dz)
    sheet.dy, sheet.dz = dy / norm, dz / norm


def flux_marginal(sheet: Sheet, y, z: float, n: float, k0: float, *, delta: float = 0.2):
    """(|U|^2, S_z) on the plane z at points y; S_z = n cos(theta) |U|^2 from the wave's own gradient."""
    nk = n * k0
    u, _, gz = propagate(sheet, y, np.full_like(y, z), nk, delta=delta)
    return np.abs(u) ** 2, -np.imag(np.conj(u) * gz) / k0


def cylinder_scene(wl_um: float, w0: float, s_waist: float, radius: float, thickness: float, n: float, *, half=None):
    """The curved axis of a plano-convex cylinder (vertex at s = 0, flat face at s = thickness): the two sheets, past
    each face. The sum window is 0.08 rad around each sample's direction (about 5 Fresnel zones at 3 mm)."""
    k0 = 2.0 * math.pi / (wl_um * MM_PER_UM)
    half = 3.2 * w0 if half is None else half
    delta = 0.08
    n_samples = int(2.0 * half / (math.pi / (n * k0 * delta) / 3.0)) | 1  # three samples per pi of the product's phase
    front = sheet_conic(0.0, radius, half, n_samples)
    gaussian_on(front, w0, s_waist, k0)
    refract(front, 1.0, n)
    back = sheet_plane(thickness, half, n_samples)
    arrive(back, front, n * k0, delta=delta)
    refract(back, n, 1.0)
    return front, back


def rod_scene(wl_um: float, w0: float, s_waist: float, a: float, n: float, *, model="flux"):
    """A rod (front vertex at s = 0) by Kirchhoff: (sheet past the front face, sheet past the back face). The sheets
    cover the beam to 3.2 w0 or to 88 % of the rod, whichever is less."""
    k0 = 2.0 * math.pi / (wl_um * MM_PER_UM)
    psi_max = math.asin(min(3.2 * w0 / a, 0.88))
    delta = 0.1
    arc = 2.0 * a * psi_max
    front = sheet_rod(a, front=True, psi_max=psi_max, n_samples=int(arc / (math.pi / (n * k0 * delta) / 3.0)) | 1)
    gaussian_on(front, w0, s_waist, k0)
    refract(front, 1.0, n, model=model)
    psi_back = math.asin(min(1.0, math.sin(2.0 * psi_max - math.asin(math.sin(psi_max) / n)) + 0.02))
    back = sheet_rod(a, front=False, psi_max=psi_back, n_samples=int(2.0 * a * psi_back / 4e-4) | 1)
    arrive(back, front, n * k0, delta=delta)
    refract(back, n, 1.0, model=model)
    return front, back


# ---------------------------------------------------------------------------------------------------------- rod, Mie


class RodDebye:
    """The Debye p = 1 term of a rod's Mie series for a true Gaussian beam, TE or TM (front vertex at s = 0)."""

    def __init__(
        self,
        wl_um: float,
        w0: float,
        s_waist: float,
        a: float,
        n: float,
        *,
        polarization: str = "te",
        fresnel: bool = True,
    ) -> None:
        k = 2.0 * math.pi / (wl_um * MM_PER_UM)
        self.k, self.n, self.a = k, n, a
        x = k * a
        m_max = int(x + 30.0 * x ** (1.0 / 3.0))
        m = np.arange(0, m_max + 1, dtype=np.float64)
        nx = n * x
        j_o, y_o = special.jv(m, x), special.yv(m, x)
        jp_o, yp_o = special.jvp(m, x), special.yvp(m, x)
        j_i, y_i = special.jv(m, nx), special.yv(m, nx)
        jp_i, yp_i = special.jvp(m, nx), special.yvp(m, nx)
        h1_i, h1p_i = j_i + 1j * y_i, jp_i + 1j * yp_i
        h2_o, h2p_o = j_o - 1j * y_o, jp_o - 1j * yp_o
        wron = 4j / (np.pi * x)
        ratio = n if polarization == "te" else 1.0 / n
        d = ratio * h1p_i * h2_o - h1_i * h2p_o
        t21 = wron / d
        t12 = t21 if polarization == "te" else t21 / (n * n)
        both = t21 * t12
        ok = np.isfinite(both)
        both = np.where(ok, both, 0.0)
        t21 = np.where(ok, t21, 0.0)
        if not fresnel:
            # the tunnelling tail above m = x carries nothing physical: keep its small |T| rather than blow it up
            mag = np.abs(both)
            both = np.where(m <= x, both / np.where(mag > 0.0, mag, 1.0), both)
            mag = np.abs(t21)
            t21 = np.where(m <= x, t21 / np.where(mag > 0.0, mag, 1.0), t21)
        # the beam: g_m = int dk_y/2pi A(k_y) exp(+i k_z z_w) exp(-i m alpha), z_w from the rod's centre
        z_w = s_waist - a
        ky = np.linspace(-7.0 / w0, 7.0 / w0, 1025)
        dky = ky[1] - ky[0]
        spec = w0 * math.sqrt(math.pi) * np.exp(-((ky * w0) ** 2) / 4.0)
        kz = np.sqrt(k * k - ky * ky)
        alpha = np.arcsin(ky / k)
        spec = spec * np.exp(1j * kz * z_w) * dky / (2.0 * np.pi)
        half_g = np.zeros(m_max + 1, np.complex128)
        for start in range(0, m_max + 1, 2048):
            block = np.arange(start, min(start + 2048, m_max + 1))
            half_g[block] = (spec[None, :] * np.exp(-1j * block[:, None] * alpha[None, :])).sum(axis=1)
        g = np.concatenate([half_g[:0:-1], half_g])  # a centred beam: g_-m = g_m
        self.m_max = m_max
        self.g = g
        self.c_out = 0.5 * g * np.concatenate([both[:0:-1], both])
        # TE: T_-m = T_m. The interior term of the regular wave J_m
        self.c_in = g * np.concatenate([t21[:0:-1], t21])
        self.n_alpha = 1 << int(math.ceil(math.log2(4 * (2 * m_max + 1))))

    def _spectrum(self, c):
        n_a = self.n_alpha
        buf = np.zeros(n_a, np.complex128)
        ms = np.arange(-self.m_max, self.m_max + 1)
        buf[ms % n_a] = c
        return n_a * np.fft.ifft(buf)

    def outside(self, y, s: float, *, alpha_max: float = 0.5 * np.pi, chunk: int = 32):
        """(U, dU/dz) on the plane s behind the rod."""
        f = self._spectrum(self.c_out)
        alpha = 2.0 * np.pi * np.arange(self.n_alpha) / self.n_alpha
        alpha = np.where(alpha > np.pi, alpha - 2.0 * np.pi, alpha)
        keep = np.abs(alpha) < alpha_max
        keep &= np.abs(f) > 1e-9 * np.abs(f).max()
        f, alpha = f[keep], alpha[keep]
        z = s - self.a
        d_a = 2.0 * np.pi / self.n_alpha
        carrier = f * np.exp(-1j * self.k * z * np.cos(alpha)) * d_a / np.pi
        sa, ca = np.sin(alpha), np.cos(alpha)
        y = np.atleast_1d(y)
        u = np.zeros(y.size, np.complex128)
        dz = np.zeros(y.size, np.complex128)
        for start in range(0, y.size, chunk):
            i = slice(start, start + chunk)
            e = carrier[None, :] * np.exp(-1j * self.k * y[i][:, None] * sa[None, :])
            u[i] = e.sum(axis=1)
            dz[i] = (e * (-1j * self.k * ca[None, :])).sum(axis=1)
        return u, dz

    def inside(self, y, s: float, *, chunk: int = 32):
        """(U, dU/dz) on the plane s inside the rod, for |y| within the circle."""
        f = self._spectrum(self.c_in)
        alpha = 2.0 * np.pi * np.arange(self.n_alpha) / self.n_alpha
        keep = np.abs(f) > 1e-9 * np.abs(f).max()
        f, alpha = f[keep], alpha[keep]
        z = s - self.a
        nk = self.n * self.k
        d_a = 2.0 * np.pi / self.n_alpha
        carrier = f * np.exp(-1j * nk * z * np.cos(alpha)) * d_a / (2.0 * np.pi)
        sa, ca = np.sin(alpha), np.cos(alpha)
        y = np.atleast_1d(y)
        u = np.zeros(y.size, np.complex128)
        dz = np.zeros(y.size, np.complex128)
        for start in range(0, y.size, chunk):
            i = slice(start, start + chunk)
            e = carrier[None, :] * np.exp(-1j * nk * y[i][:, None] * sa[None, :])
            u[i] = e.sum(axis=1)
            dz[i] = (e * (-1j * nk * ca[None, :])).sum(axis=1)
        return u, dz
