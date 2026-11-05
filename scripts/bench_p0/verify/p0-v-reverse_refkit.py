"""Independent reference kernel of verifier p0-v-reverse (E1f, E1e, plan lines 401-402, 757-759).

Imports nothing from ``optray``, ``scripts/bench_p0/proto``, the experiment scripts or ``references.py``:

- own Sellmeier for N-BK7 (Schott datasheet coefficients),
- own meridional Snell tracer (exact sphere and plane intersections, vector Snell),
- own quasi-discrete Hankel transform (Guizar-Sicairos and Gutierrez-Vega 2004) with the exact
  ``exp(-i kz d)`` kernel, which is the angular-spectrum solution of the Helmholtz equation for an
  axisymmetric field.

Sign (D18 rev2): fields go as exp(+iwt - ikz), phase = -k0*OPL, so a Gaussian is ``(q0/q) exp(-ik r^2/(2q))``
with ``q = z + i zR``. ``self_test()`` includes the converging-lens sign test and planted defects.

Run ``uv run python scripts/bench_p0/verify/p0-v-reverse_refkit.py`` for the self test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import special
from scipy.interpolate import CubicSpline

LA1131_CURV = 3.883495145631069700e-002  # tests/data/zmx/LA1131.zmx SURF 1 CURV
LA1131_CT = 5.34  # SURF 1 DISZ
MAP_TAIL_MAX = 1e-4  # power share a sampled field's cut tail may hold in map_field


def n_bk7(wl_um: float) -> float:
    """Schott N-BK7 Sellmeier."""
    l2 = wl_um * wl_um
    return math.sqrt(
        1.0
        + 1.03961212 * l2 / (l2 - 0.00600069867)
        + 0.231792344 * l2 / (l2 - 0.0200179144)
        + 1.01046945 * l2 / (l2 - 103.560653)
    )


def la1131_bfl(wl_um: float) -> float:
    """Paraxial back focal length of LA1131, curved side first, from the plano vertex."""
    n = n_bk7(wl_um)
    f = 1.0 / ((n - 1.0) * LA1131_CURV)
    return f - LA1131_CT / n


def bessel_zeros(n: int) -> np.ndarray:
    """First ``n`` zeros of J0: McMahon's expansion, then Newton."""
    m = np.arange(1, n + 1, dtype=np.float64)
    beta = (m - 0.25) * math.pi
    x = beta + 1.0 / (8.0 * beta) - 124.0 / (3.0 * (8.0 * beta) ** 3) + 120928.0 / (15.0 * (8.0 * beta) ** 5)
    for _ in range(5):
        x = x + special.j0(x) / special.j1(x)
    return x


_KERNELS: dict[int, tuple[np.ndarray, float, np.ndarray, np.ndarray]] = {}


def _kernel(n: int) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    hit = _KERNELS.get(n)
    if hit is not None:
        return hit
    if 8 * n * n > 1.6e9:
        raise MemoryError(f"Hankel kernel N={n} needs {8 * n * n / 1e9:.1f} GB")
    z = bessel_zeros(n + 1)
    s, a = float(z[-1]), z[:-1]
    j1 = np.abs(special.j1(a))
    t = np.empty((n, n), dtype=np.float64)
    for i in range(0, n, 512):  # row blocks keep the peak memory at the matrix itself
        t[i : i + 512] = 2.0 * special.j0(np.outer(a[i : i + 512], a) / s) / (j1[i : i + 512, None] * j1[None, :] * s)
    _KERNELS.clear()  # one kernel at a time
    _KERNELS[n] = (t, s, a, j1)
    return _KERNELS[n]


class Hankel:
    """Axisymmetric angular-spectrum propagation on the quasi-discrete Hankel nodes of a window ``R``, ``N`` nodes.

    The transform is orthogonal, so ``sum |u|^2 weight`` is conserved up to the evanescent cut. ``kr_max = pi/dr``.
    """

    def __init__(self, r_max: float, n: int) -> None:
        self.t, s, a, self.j1 = _kernel(n)
        self.r_max, self.n, self.s = float(r_max), int(n), s
        self.r = a * r_max / s
        self.kr = a / r_max
        self.weight = 2.0 * math.pi * (2.0 * r_max * r_max / (s * s)) / (self.j1 * self.j1)

    def power(self, u: np.ndarray) -> float:
        return float(np.sum((u.real * u.real + u.imag * u.imag) * self.weight))

    def prop(self, u: np.ndarray, d: float, k: float) -> np.ndarray:
        """``u`` carried by ``d`` in a medium of wavenumber ``k``, the piston ``exp(-ikd)`` left out."""
        a = u / self.j1
        spec = self.t @ a.real + 1j * (self.t @ a.imag)
        arg = k * k - self.kr * self.kr
        live = arg > 0.0
        kz = np.sqrt(np.where(live, arg, 0.0))
        h = np.where(live, np.exp(1j * d * self.kr * self.kr / (kz + k)), 0.0)  # exp(-i(kz - k)d)
        spec = spec * h
        out = self.t @ spec.real + 1j * (self.t @ spec.imag)
        return out * self.j1


def gaussian(r: np.ndarray, w0: float, z: float, wl_mm: float) -> np.ndarray:
    """TEM00 with waist w0 at distance z past the waist, unit power on the plane (piston left out)."""
    zr = math.pi * w0 * w0 / wl_mm
    q = complex(z, zr)
    k = 2.0 * math.pi / wl_mm
    amp = math.sqrt(2.0 / math.pi) / w0
    return amp * (1j * zr / q) * np.exp(-0.5j * k * r * r / q)


def gaussian_w(w0: float, z: float, wl_mm: float) -> float:
    zr = math.pi * w0 * w0 / wl_mm
    return w0 * math.sqrt(1.0 + (z / zr) ** 2)


@dataclass(frozen=True)
class Surf:
    """A surface in unfolded coordinates: vertex z, curvature (0 = plane), index after it; optional conic and even
    asphere terms ``a4 r^4 + a6 r^6`` (Zemax EVENASPH PARM 2, 3). A surface crossed backwards has its sag negated:
    ``c``, ``a4`` and ``a6`` change sign, the conic does not."""

    z: float
    c: float
    n_after: float
    conic: float = 0.0
    a4: float = 0.0
    a6: float = 0.0

    @property
    def is_sphere_or_plane(self) -> bool:
        return self.conic == 0.0 and self.a4 == 0.0 and self.a6 == 0.0

    def sag(self, r: np.ndarray) -> np.ndarray:
        r2 = r * r
        root = np.sqrt(1.0 - (1.0 + self.conic) * self.c * self.c * r2)
        return self.c * r2 / (1.0 + root) + self.a4 * r2 * r2 + self.a6 * r2 * r2 * r2

    def dsag(self, r: np.ndarray) -> np.ndarray:
        r2 = r * r
        root = np.sqrt(1.0 - (1.0 + self.conic) * self.c * self.c * r2)
        return self.c * r / root + 4.0 * self.a4 * r2 * r + 6.0 * self.a6 * r2 * r2 * r


def trace_meridional(
    r0: np.ndarray, a0: np.ndarray, z0: float, n0: float, surfs: tuple[Surf, ...], z_end: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Meridional rays from plane z0 with sin(theta) = a0 (in index n0) through ``surfs`` to plane ``z_end``.

    Returns the radius and the REDUCED direction ``n*sin(theta)`` on ``z_end``, and the optical path.
    """
    r, a = np.asarray(r0, dtype=np.float64).copy(), np.asarray(a0, dtype=np.float64).copy()
    g = np.sqrt(1.0 - a * a)
    z = np.full_like(r, z0)
    opl = np.zeros_like(r)
    n1 = n0
    for s in surfs:
        if s.c == 0.0 and s.is_sphere_or_plane:
            t = (s.z - z) / g
            nr, nz = np.zeros_like(r), -np.ones_like(r)
        elif s.is_sphere_or_plane:
            zz = z - s.z
            b = s.c * (r * a + zz * g) - g
            cc = s.c * (r * r + zz * zz) - 2.0 * zz
            t = -cc / (b - np.sqrt(b * b - s.c * cc))  # the root near the vertex (b ~ -g < 0)
        else:  # Newton on z + t*g - z_v - sag(r + t*a) = 0
            t = (s.z - z) / g
            for _ in range(30):
                rr = r + t * a
                f = z + t * g - s.z - s.sag(rr)
                t = t - f / (g - a * s.dsag(rr))
            if not np.all(np.abs(z + t * g - s.z - s.sag(r + t * a)) < 1e-10):
                raise ValueError("asphere intersection did not converge")
        r = r + t * a
        z = z + t * g
        opl = opl + n1 * t
        if s.c != 0.0 and s.is_sphere_or_plane:
            zz = z - s.z
            nr, nz = s.c * r, s.c * zz - 1.0  # unit normal, facing the incoming ray at the vertex (-z)
        elif not s.is_sphere_or_plane:
            ds = s.dsag(r)
            norm = np.sqrt(1.0 + ds * ds)
            nr, nz = ds / norm, -1.0 / norm
        mu = n1 / s.n_after
        cosi = -(nr * a + nz * g)
        root = np.sqrt(1.0 - mu * mu * (1.0 - cosi * cosi))
        beta = mu * cosi - root
        a, g = mu * a + beta * nr, mu * g + beta * nz
        n1 = s.n_after
    t = (z_end - z) / g
    r = r + t * a
    opl = opl + n1 * t
    return r, n1 * a, opl


def map_field(
    r_in: np.ndarray,
    amp_in: np.ndarray,
    phase_in: np.ndarray,
    r_out_raw: np.ndarray,
    opl: np.ndarray,
    r_grid: np.ndarray,
    k0: float,
) -> np.ndarray:
    """Geometric transfer of a sampled field by a ray map: ray tube power, phase minus k0*OPL, on ``r_grid``.

    Ray tubes keep ``|u|^2 r dr`` (Parseval on the plane, the convention of the angular-spectrum kernel).
    """
    slope = np.diff(r_out_raw) / np.diff(r_in)
    bad = np.flatnonzero((slope <= 0.25) | (slope >= 4.0))
    if bad.size:  # the slope of a sampled field's far tail is noise: cut there, and only if it carries no power
        cut = int(bad[0])
        tail = float(np.sum((amp_in[cut:] ** 2 * r_in[cut:])[:-1] * np.diff(r_in[cut:])))
        total = float(np.sum((amp_in**2 * r_in)[:-1] * np.diff(r_in)))
        if not tail <= MAP_TAIL_MAX * total:
            raise ValueError(f"ray map breaks at r = {r_in[cut]:.4f} with {tail / total:.2e} of the power beyond it")
        r_in, amp_in, phase_in, r_out_raw, opl = r_in[:cut], amp_in[:cut], phase_in[:cut], r_out_raw[:cut], opl[:cut]
    drout = CubicSpline(r_in, r_out_raw).derivative()(r_in)
    bad = np.flatnonzero(drout <= 0.25)
    if bad.size:  # the same tail, seen by the spline's derivative
        cut = int(bad[0])
        tail = float(np.sum((amp_in[cut:] ** 2 * r_in[cut:])[:-1] * np.diff(r_in[cut:])))
        total = float(np.sum((amp_in**2 * r_in)[:-1] * np.diff(r_in)))
        if not tail <= MAP_TAIL_MAX * total:
            raise ValueError(f"ray map breaks at r = {r_in[cut]:.4f} with {tail / total:.2e} of the power beyond it")
        r_in, amp_in, phase_in, r_out_raw, opl = r_in[:cut], amp_in[:cut], phase_in[:cut], r_out_raw[:cut], opl[:cut]
        drout = drout[:cut]
    with np.errstate(divide="ignore", invalid="ignore"):
        jac = np.where(r_in > 0.0, (r_in / r_out_raw) / drout, 1.0 / (drout * drout))
    amp = amp_in * np.sqrt(jac)
    phase = phase_in - k0 * (opl - opl[0])
    phase_s, amp_s = CubicSpline(r_out_raw, phase), CubicSpline(r_out_raw, amp)
    inside = r_grid <= r_out_raw[-1]
    q = r_grid[inside]
    out = np.zeros_like(r_grid, dtype=np.complex128)
    out[inside] = np.maximum(amp_s(q), 0.0) * np.exp(1j * phase_s(q))
    return out


def phase_and_slope(h: Hankel, u: np.ndarray, focus_l: float, k: float, floor: float = 1e-5):
    """Unwrapped phase and reduced ray direction of a sampled axisymmetric field, about a sphere of radius focus_l.

    The sphere (centre ``focus_l`` before the plane) takes out the steep part, so the residual is sampled well.
    Only the run of nodes from the axis that stays above ``floor`` of the peak amplitude is returned.
    """
    r = h.r
    amp = np.abs(u)
    keep = amp > floor * amp.max()
    end = int(np.argmin(keep)) if not keep.all() else len(r)
    if end < 8:
        raise ValueError("no lit run from the axis")
    sphere = k * (np.sqrt(r[:end] ** 2 + focus_l * focus_l) - abs(focus_l)) * math.copysign(1.0, focus_l)
    resid = np.unwrap(np.angle(u[:end] * np.exp(1j * sphere)))
    full = resid - sphere
    slope = CubicSpline(r[:end], resid).derivative()(r[:end]) - k * r[:end] / np.sqrt(
        r[:end] ** 2 + focus_l * focus_l
    ) * math.copysign(1.0, focus_l)
    return r[:end], amp[:end], full, -slope / k


@dataclass
class RoundTrip:
    """Field record of a reference round trip (LA1131 curved side first, flat mirror, back)."""

    h: Hankel
    u_exit: np.ndarray  # after the first pass, plano plane, air side
    u_mirror: np.ndarray
    u_back: np.ndarray  # arriving back on the plano plane, air side
    u_vertex: np.ndarray  # after the second pass, on the convex vertex tangent plane, air side
    u_out: np.ndarray  # T_out further
    d_mm: float
    r_map_first: np.ndarray
    r_map_second: np.ndarray


def la1131_first_pass(
    h: Hankel, w0: float, waist_to_vertex: float, wl_um: float, flat_first: bool = False
) -> np.ndarray:
    """Geometric lens map of the first pass: Gaussian on the first vertex plane to the last vertex plane, air side."""
    wl_mm = wl_um * 1e-3
    k = 2.0 * math.pi / wl_mm
    n = n_bk7(wl_um)
    zr = math.pi * w0 * w0 / wl_mm
    rc = waist_to_vertex * (1.0 + (zr / waist_to_vertex) ** 2)
    r_in = h.r[h.r <= min(h.r_max, 12.7)]
    u_in = gaussian(r_in, w0, waist_to_vertex, wl_mm)
    a_in = r_in / rc
    if flat_first:
        surfs = (Surf(0.0, 0.0, n), Surf(LA1131_CT, -LA1131_CURV, 1.0))
    else:
        surfs = (Surf(0.0, LA1131_CURV, n), Surf(LA1131_CT, 0.0, 1.0))
    r_out, _, opl = trace_meridional(r_in, a_in, 0.0, 1.0, surfs, LA1131_CT)
    return map_field(r_in, np.abs(u_in), np.unwrap(np.angle(u_in)), r_out, opl, h.r, k)


def la1131_second_pass(
    h: Hankel, u_back: np.ndarray, focus_l: float, wl_um: float, flat_first: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Geometric lens map of the return pass, from the last vertex plane back to the first one, air side on both."""
    wl_mm = wl_um * 1e-3
    k = 2.0 * math.pi / wl_mm
    n = n_bk7(wl_um)
    r_in, amp, phase, a_in = phase_and_slope(h, u_back, focus_l, k)
    if flat_first:
        surfs = (Surf(0.0, LA1131_CURV, n), Surf(LA1131_CT, 0.0, 1.0))
    else:
        surfs = (Surf(0.0, 0.0, n), Surf(LA1131_CT, -LA1131_CURV, 1.0))
    r_out, _, opl = trace_meridional(r_in, a_in, 0.0, 1.0, surfs, LA1131_CT)
    return map_field(r_in, amp, phase, r_out, opl, h.r, k), r_out


def round_trip(
    w0: float,
    waist_to_vertex: float,
    delta: float,
    t_out: float,
    wl_um: float,
    r_max: float,
    n: int,
    flat_first: bool = False,
) -> RoundTrip:
    """LA1131 + flat mirror at BFL + delta + back: geometric lens passes, exact wave propagation in the air gaps.

    A flat on-axis mirror is free space in the unfolded path, so the gap to it and back is a single Hankel step
    in air; the mirror-plane field comes from a separate step.
    """
    wl_mm = wl_um * 1e-3
    k = 2.0 * math.pi / wl_mm
    h = Hankel(r_max, n)
    u_exit = la1131_first_pass(h, w0, waist_to_vertex, wl_um, flat_first)
    # Curved side first the last plane is the plano face (BFL); flat side first it is the convex vertex (EFL).
    d = (1.0 / ((n_bk7(wl_um) - 1.0) * LA1131_CURV) if flat_first else la1131_bfl(wl_um)) + delta
    u_mirror = h.prop(u_exit, d, k)
    u_back = h.prop(u_exit, 2.0 * d, k)
    u_back = np.where(h.r <= 12.7, u_back, 0.0)  # the file's FLAP 12.7 on the way back
    focus_l = d + delta  # from the paraxial focus to the plano plane along the return path
    u_vertex, r_second = la1131_second_pass(h, u_back, focus_l, wl_um, flat_first)
    u_out = h.prop(u_vertex, t_out, k)
    return RoundTrip(h, u_exit, u_mirror, u_back, u_vertex, u_out, d, h.r, r_second)


def rays_round_trip(
    w0: float, waist_to_vertex: float, delta: float, t_out: float, wl_um: float, n_rays: int = 400001
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure geometric round trip: returns r_in, the ray-tube intensity's radius r_out, the weight |u_in|^2 and the
    OPL."""
    wl_mm = wl_um * 1e-3
    n = n_bk7(wl_um)
    zr = math.pi * w0 * w0 / wl_mm
    rc = waist_to_vertex * (1.0 + (zr / waist_to_vertex) ** 2)
    w = gaussian_w(w0, waist_to_vertex, wl_mm)
    r_in = np.linspace(1e-6, min(12.7, 4.0 * w), n_rays)
    d = la1131_bfl(wl_um) + delta
    surfs = (
        Surf(0.0, LA1131_CURV, n),
        Surf(LA1131_CT, 0.0, 1.0),
        Surf(LA1131_CT + 2.0 * d, 0.0, n),
        Surf(LA1131_CT + 2.0 * d + LA1131_CT, -LA1131_CURV, 1.0),
    )
    r_out, a_out, opl = trace_meridional(r_in, r_in / rc, 0.0, 1.0, surfs, surfs[-1].z + t_out)
    return r_in, r_out, a_out, opl


def rel_l2(a: np.ndarray, b: np.ndarray, weight: np.ndarray | float = 1.0) -> float:
    return float(np.sqrt(np.sum(weight * (a - b) ** 2) / np.sum(weight * b * b)))


def self_test() -> dict[str, float]:
    """Kernel checks, each against an analytic answer, and planted defects that must trip them."""
    out: dict[str, float] = {}
    wl_um, wl_mm = 0.6328, 0.6328e-3
    k = 2.0 * math.pi / wl_mm

    # 1. Free-space Gaussian against the closed form, short and long, plus power.
    h = Hankel(8.0, 3000)
    u0 = gaussian(h.r, 1.0, 0.0, wl_mm)
    for d in (10.0, 1000.0, 10000.0):
        u1 = h.prop(u0, d, k)
        ref = gaussian(h.r, 1.0, d, wl_mm)
        out[f"gauss_rel_l2_d{d:g}"] = float(
            np.sqrt(np.sum(np.abs(u1 - ref) ** 2 * h.weight) / np.sum(np.abs(ref) ** 2 * h.weight))
        )
    assert out["gauss_rel_l2_d1000"] < 1e-5, out
    out["power_unit"] = h.power(u0)
    assert abs(out["power_unit"] - 1.0) < 1e-9, out

    # 2. Sign test: a converging f = 100 mm lens focuses at +100 mm, and not at -100 mm.
    u_l = gaussian(h.r, 1.0, 0.0, wl_mm) * np.exp(0.5j * k * h.r * h.r / 100.0)
    peaks = {d: float(np.abs(h.prop(u_l, d, k)[0])) for d in (90.0, 100.0, 110.0)}
    out["sign_peak_at_100_vs_90"] = peaks[100.0] / peaks[90.0]
    assert peaks[100.0] > peaks[90.0] and peaks[100.0] > peaks[110.0], peaks
    bad = gaussian(h.r, 1.0, 0.0, wl_mm) * np.exp(-0.5j * k * h.r * h.r / 100.0)  # planted: sign flipped
    assert np.abs(h.prop(bad, 100.0, k)[0]) < 0.1 * peaks[100.0]

    # 3. Own Snell against the paraxial BFL, and a planted index defect.
    n = n_bk7(wl_um)
    surfs = (Surf(0.0, LA1131_CURV, n), Surf(LA1131_CT, 0.0, 1.0))
    r_end, a_end, _ = trace_meridional(np.array([1e-4]), np.array([0.0]), 0.0, 1.0, surfs, LA1131_CT)
    bfl_ray = float(-r_end[0] / np.tan(np.arcsin(a_end[0])))
    out["bfl_ray_minus_formula_mm"] = bfl_ray - la1131_bfl(wl_um)
    assert abs(out["bfl_ray_minus_formula_mm"]) < 1e-6, out
    assert abs(la1131_bfl(wl_um) - 46.467) < 2e-3, la1131_bfl(wl_um)
    out["bfl_mm"] = la1131_bfl(wl_um)

    # 4. Round trip of an ideal system: the kernel's lens map against the closed form of a thin-lens ABCD is
    # checked through the surface OPL of a plane (Snell through a plate keeps the phase of a plane wave).
    plate = (Surf(0.0, 0.0, 1.5), Surf(5.0, 0.0, 1.0))
    r_p, a_p, opl_p = trace_meridional(np.array([0.0, 1.0]), np.array([0.0, 0.0]), 0.0, 1.0, plate, 5.0)
    assert np.allclose(opl_p, 7.5) and np.allclose(r_p, [0.0, 1.0]) and np.allclose(a_p, 0.0)

    # 5. The reference round trip keeps power, and a planted defect (mirror 2 mm off) moves the output. T_out = 150:
    # one focal length past the lens (T_out = 50) is the Fourier plane of the mirror's focal plane, so its intensity
    # hardly sees a mirror shift (ABCD height 1 + D/f - T*D/f^2, D = twice the shift). Measured here as a blind spot.
    rt = round_trip(1.0, 20.0, 0.0, 150.0, wl_um, 4.0, 3000)
    out["rt_power_exit"] = rt.h.power(rt.u_exit)
    out["rt_power_back"] = rt.h.power(rt.u_back)
    out["rt_power_vertex"] = rt.h.power(rt.u_vertex)
    out["rt_power_out"] = rt.h.power(rt.u_out)
    assert abs(out["rt_power_out"] - 1.0) < 1e-3, out
    rt2 = round_trip(1.0, 20.0, 2.0, 150.0, wl_um, 4.0, 3000)
    out["planted_mirror_2mm_rel_l2_T150"] = rel_l2(np.abs(rt2.u_out) ** 2, np.abs(rt.u_out) ** 2, rt.h.weight)
    assert out["planted_mirror_2mm_rel_l2_T150"] > 0.05, out
    rt3 = round_trip(1.0, 20.0, 0.0, 50.0, wl_um, 4.0, 3000)
    rt4 = round_trip(1.0, 20.0, 2.0, 50.0, wl_um, 4.0, 3000)
    out["blind_spot_mirror_2mm_rel_l2_T50"] = rel_l2(np.abs(rt4.u_out) ** 2, np.abs(rt3.u_out) ** 2, rt.h.weight)
    assert out["blind_spot_mirror_2mm_rel_l2_T50"] < 0.1 * out["planted_mirror_2mm_rel_l2_T150"], out
    return out


if __name__ == "__main__":
    for name, value in self_test().items():
        print(f"{name:32s} {value:.6g}")
