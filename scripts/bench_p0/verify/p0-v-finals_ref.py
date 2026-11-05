"""p0-v-finals: independent dense reference for the S-S and S-TS final grids (plan E2, §6.4, §6.4b, §7).

Written before reading the lane's results or the job code. Imports nothing from ``scripts/bench_p0/proto`` or any
experiment script. Only numpy and scipy.

Scene, from the plan's parameters only (lengths in mm):
  S-MZ: source +x, BS1 (0,0,0), M_A (L+d,0,0), M_B (0,L,0), BS2 (L,L,0), all 45 deg in xy, L = 100, D1 at x = 150.
  Collimator: emitter plane x = -150, ideal lens f = 100 at x = -50. Emitter point field is the exact sphere of
  ``led_section.point_field`` (read as the definition of the source, v1.1, not under test): amplitude
  sqrt(W cos g) (f/rho), W = exp(-2 atan(r/f)^2 / theta0^2), phase -k (rho - f); lens exp(+i k r^2 / 2f).
  S-TS: both arms get a U trombone H = 30 (extra path 60 each); Tb2, Tb3 moved by dt add 2 dt to arm B.

Mirror composition (each reflection written out, see ``mirror_translations``) shows both arms are pure translations:
  arm A: T_A = (-(L + d + t), L + d, 0), arm B: T_B = (-(L + t + 2 dt), L, 0), t = 60 for S-TS and 0 for S-S.
Directions are preserved, so with s_a = 200 - T_a,x the cross term of one emitter e at wavelength lam is
  U_A U_B* = exp(-i k (dx_hat Delta + y_e d / f)) B_{s_a}(r_a) conj(B_{s_b}(r_b)),     Delta = s_a - s_b = d - 2 dt,
with dx_hat = sqrt(1 - |rho_e|^2 / f^2), the beam centre at c_a = T_a,y - L + y_e (1 - s_a / (f dx_hat)).
B_s(r) is the on-axis beam after the lens with carrier removed, propagated by s (exact k_z, Hankel transform).
The shift-and-tilt form is checked against a 2-D FFT ASM of an off-axis emitter in ``selfcheck``.

Run: ``uv run python scripts/bench_p0/verify/p0-v-finals_ref.py``
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import j0

F_MM = 100.0
THETA0 = 0.02
L_MM = 100.0
LAM0_UM = 0.53
FWHM_UM = 0.03
_FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


def mirror_translations(d: float, dt: float, t_on: bool) -> tuple[np.ndarray, np.ndarray]:
    """Compose every reflection numerically on two probe points. Each arm must come out a pure translation."""

    def reflect(p, q, n):
        n = np.asarray(n, float) / np.linalg.norm(n)
        return p - 2.0 * np.outer((p - q) @ n, n)

    r2 = 1.0
    o = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    a = reflect(o, np.array([L_MM + d, 0.0, 0.0]), (-r2, r2, 0.0))  # M_A: +x -> +y
    b = reflect(o, np.array([0.0, 0.0, 0.0]), (-r2, r2, 0.0))  # BS1 R: +x -> +y
    b = reflect(b, np.array([0.0, L_MM, 0.0]), (r2, -r2, 0.0))  # M_B: +y -> +x
    if t_on:
        a = reflect(a, np.array([100.0, 35.0, 0.0]), (0.0, -r2, r2))  # Ta1: +y -> +z
        a = reflect(a, np.array([100.0, 35.0, 30.0]), (0.0, r2, -r2))  # Ta2: +z -> +y
        a = reflect(a, np.array([100.0, 65.0, 30.0]), (0.0, r2, r2))  # Ta3: +y -> -z
        a = reflect(a, np.array([100.0, 65.0, 0.0]), (0.0, -r2, -r2))  # Ta4: -z -> +y
        b = reflect(b, np.array([35.0, 100.0, 0.0]), (-r2, 0.0, r2))  # Tb1: +x -> +z
        b = reflect(b, np.array([35.0, 100.0, 30.0 + dt]), (r2, 0.0, -r2))  # Tb2: +z -> +x
        b = reflect(b, np.array([65.0, 100.0, 30.0 + dt]), (r2, 0.0, r2))  # Tb3: +x -> -z
        b = reflect(b, np.array([65.0, 100.0, 0.0]), (-r2, 0.0, -r2))  # Tb4: -z -> +x
    a = reflect(a, np.array([L_MM, L_MM, 0.0]), (r2, -r2, 0.0))  # BS2 R: +y -> +x
    for arm in (a, b):
        rot = arm[1:] - arm[0]
        if np.max(np.abs(rot - np.eye(3))) > 1e-12:
            raise AssertionError("an arm is not a pure translation")
    return a[0].copy(), b[0].copy()


@dataclass(frozen=True)
class Frame:
    """One frame. ``a_x`` is the emitter width along the shear axis (global y), ``a_y`` along global z."""

    a_x: float
    a_y: float
    d: float
    dt: float = 0.0
    trombone: bool = False

    @property
    def s_a(self) -> float:
        return 200.0 - mirror_translations(self.d, self.dt, self.trombone)[0][0]

    @property
    def s_b(self) -> float:
        return 200.0 - mirror_translations(self.d, self.dt, self.trombone)[1][0]

    @property
    def delta(self) -> float:
        return self.s_a - self.s_b


class Beam:
    """On-axis emitter beam after the lens, carrier removed, propagated by s. Hankel transforms on Gauss nodes."""

    def __init__(self, f=F_MM, theta0=THETA0, r_src=20.0, n_r=1600, kap_max=30.0, n_kap=1600, r_out=24.0, h=0.005):
        self.f, self.theta0, self.h = f, theta0, h
        x, w = leggauss(n_r)
        self.r = 0.5 * r_src * (x + 1.0)
        self.wr = 0.5 * r_src * w * self.r
        x, w = leggauss(n_kap)
        self.kap = 0.5 * kap_max * (x + 1.0)
        self.wk = 0.5 * kap_max * w * self.kap
        self.fwd = j0(np.outer(self.kap, self.r))
        self.r_grid = (np.arange(int(r_out / h) + 4) - 1.0) * h  # one ghost point below r = 0
        self.inv = j0(np.outer(np.abs(self.r_grid), self.kap))
        self._cache: dict[tuple, np.ndarray] = {}

    def at_lens(self, r: np.ndarray, k: float, aberration: bool = True) -> np.ndarray:
        """Field just after the lens. ``aberration=False`` replaces the exact sphere by the paraxial one."""
        f = self.f
        rho = np.hypot(r, f)
        amp = np.exp(-(np.arctan(r / f) ** 2) / self.theta0**2) * (f / rho) ** 1.5
        if not aberration:
            return np.exp(-((r / f) ** 2) / self.theta0**2) + 0j
        # rho - f - r^2/2f without cancellation
        sag = r * r / (rho + f)
        return amp * np.exp(-1j * k * (sag - r * r / (2.0 * f)))

    def beam(self, lam_um: float, s: float, aberration: bool = True) -> np.ndarray:
        key = (lam_um, s, aberration)
        if key not in self._cache:
            if len(self._cache) > 400:
                self._cache.clear()
            k = 2.0 * math.pi / (lam_um * 1e-3)
            spec = self.fwd @ (self.wr * self.at_lens(self.r, k, aberration))
            h = np.exp(-1j * s * (np.sqrt(k * k - self.kap**2) - k))
            self._cache[key] = self.inv @ (self.wk * spec * h)
        return self._cache[key]

    def lookup(self, table: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Catmull-Rom on the uniform r grid (even function, one ghost point below 0)."""
        x = np.minimum(r / self.h + 1.0, table.size - 2.0 - 1e-9)
        i = x.astype(np.int64)
        t = x - i
        p0, p1, p2, p3 = table[i - 1], table[i], table[i + 1], table[i + 2]
        return p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))


def gl_nodes(a: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre emitter nodes over the width a, weights summing to 1. a = 0 gives one node."""
    if a == 0.0:
        return np.zeros(1), np.ones(1)
    x, w = leggauss(n)
    return 0.5 * a * x, 0.5 * w


def midpoint_nodes(a: float, m: int) -> tuple[np.ndarray, np.ndarray]:
    return ((np.arange(m) + 0.5) / m - 0.5) * a, np.full(m, 1.0 / m)


def spectrum_nodes(n: int = 48, half_sigmas: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """Wavelengths and weights (sum 1) of the 530/30 nm wavelength Gaussian on a uniform-in-sigma integral."""
    s_lam = FWHM_UM / _FWHM_PER_SIGMA
    s0 = 1.0 / LAM0_UM
    ss = s_lam / LAM0_UM**2
    x, w = leggauss(n)
    sig = s0 + half_sigmas * ss * x
    lam = 1.0 / sig
    wt = w * np.exp(-0.5 * ((lam - LAM0_UM) / s_lam) ** 2) * lam**2
    return lam, wt / wt.sum()


def emitter_nodes_for(fr: Frame, extra: int = 0) -> tuple[tuple, tuple]:
    """Enough Gauss nodes for the phase and the beam shift of the frame (doubling tests this)."""
    u = abs(fr.a_x * fr.d) / (LAM0_UM * 1e-3 * F_MM)
    u2 = abs(fr.a_x * fr.delta) * fr.a_x / (8.0 * F_MM**2 * LAM0_UM * 1e-3)
    nx = 16 + int(math.pi * (u + u2)) + extra
    ny = 16 + extra
    return gl_nodes(fr.a_x, nx), gl_nodes(fr.a_y, ny)


def cross_terms(
    fr: Frame,
    eta: np.ndarray,
    zeta: np.ndarray,
    beam: Beam,
    lam: np.ndarray | None = None,
    wlam: np.ndarray | None = None,
    nodes: tuple | None = None,
    shift_scale: float = 1.0,
    aberration: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(J, I_a, I_b) at pixels (eta, zeta), eta = y - L along the shear, zeta = z, weights normalized to 1.

    J = sum_lam sum_e w U_A U_B*. ``shift_scale`` scales the beam motion with x_e (0 = the plan's "no beam shift"
    defect, -1 = sign flip) and is the planted-defect handle.
    """
    if lam is None:
        lam, wlam = np.array([LAM0_UM]), np.array([1.0])
    (ye, wy), (ze, wz) = nodes if nodes is not None else emitter_nodes_for(fr)
    f = beam.f
    s_a, s_b, delta, d = fr.s_a, fr.s_b, fr.delta, fr.d
    j = np.zeros(eta.shape, np.complex128)
    ia = np.zeros(eta.shape, np.float64)
    ib = np.zeros(eta.shape, np.float64)
    tables = [(beam.beam(float(ll), s_a, aberration), beam.beam(float(ll), s_b, aberration)) for ll in lam]
    for y, wj in zip(ye, wy, strict=True):
        for z, wi in zip(ze, wz, strict=True):
            dxh = math.sqrt(1.0 - (y * y + z * z) / f**2)
            cay = shift_scale * y * (1.0 - s_a / (f * dxh)) + d
            cby = shift_scale * y * (1.0 - s_b / (f * dxh))
            caz = shift_scale * z * (1.0 - s_a / (f * dxh))
            cbz = shift_scale * z * (1.0 - s_b / (f * dxh))
            ra = np.hypot(eta - cay, zeta - caz)
            rb = np.hypot(eta - cby, zeta - cbz)
            opd = dxh * delta + y * d / f
            for (ta, tb), ll, wl in zip(tables, lam, wlam, strict=True):
                ua = beam.lookup(ta, ra)
                ub = beam.lookup(tb, rb)
                ph = -2.0 * math.pi / (float(ll) * 1e-3) * opd
                e = wj * wi * wl
                j += e * complex(math.cos(ph), math.sin(ph)) * ua * np.conj(ub)
                ia += e * (ua.real**2 + ua.imag**2)
                ib += e * (ub.real**2 + ub.imag**2)
    return j, ia, ib


def phase_only_v(a: float, d: float, delta: float, lam: np.ndarray, wlam: np.ndarray, n: int = 4000) -> float:
    """The plan's formula V(Delta, d) = |int S (1/a) int exp(i 2 pi (Delta cos alpha + d sin alpha)/lam)|."""
    xe, we = gl_nodes(a, n)
    alpha = xe / F_MM
    total = 0.0j
    for ll, wl in zip(lam, wlam, strict=True):
        k = 2.0 * math.pi / (float(ll) * 1e-3)
        total += wl * np.sum(we * np.exp(1j * k * (delta * np.cos(alpha) + d * np.sin(alpha))))
    return abs(total)


def field_grid(n: int, half: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Pixel centres (i - n//2) dx, dx = 2 half / n (the Field.u convention named in sources/led.py)."""
    dx = 2.0 * half / n
    c = (np.arange(n) - n // 2) * dx
    return c, c.copy(), dx


def v_area(j: np.ndarray, ia: np.ndarray, ib: np.ndarray, d: float, w: float = 2.0) -> float:
    return float(abs(j.sum()) / (0.5 * (ia + ib).sum()) / math.exp(-(d * d) / (2.0 * w * w)))


# --- self checks --------------------------------------------------------------------------------------------------


def _asm_offaxis_vs_formula(
    beam: Beam, y_e: float, s: float, lam: float = LAM0_UM, n: int = 2048, dx: float = 0.02
) -> tuple[float, float]:
    """2-D FFT ASM of an off-axis emitter through the lens vs the shift-and-tilt form. Own FFT code, f64."""
    f, th = F_MM, THETA0
    k = 2.0 * math.pi / (lam * 1e-3)
    c = (np.arange(n) - n // 2) * dx
    y, z = np.meshgrid(c, c, indexing="ij")
    r2 = (y - y_e) ** 2 + z**2
    rho = np.sqrt(r2 + f * f)
    amp = np.exp(-(np.arctan(np.sqrt(r2) / f) ** 2) / th**2) * (f / rho) ** 1.5
    u = amp * np.exp(-1j * k * (rho - f)) * np.exp(1j * k * (y * y + z * z) / (2.0 * f))
    fy = 2.0 * math.pi * np.fft.fftfreq(n, dx)
    ky, kz = np.meshgrid(fy, fy, indexing="ij")
    prop = np.exp(-1j * s * np.sqrt(k * k - ky * ky - kz * kz + 0j))
    v = np.fft.ifft2(np.fft.fft2(u) * prop)
    t = -y_e / f
    dxh = math.sqrt(1.0 - t * t)
    cy = y_e * (1.0 - s / (f * dxh))
    rr = np.hypot(y - cy, z)
    formula = (
        beam.lookup(beam.beam(lam, s), rr.ravel()).reshape(rr.shape)
        * np.exp(-1j * k * (t * (y - y_e) + dxh * s))
        * np.exp(1j * k * y_e * y_e / (2.0 * f))
    )
    # carry out the comparison where the beam has power; the phase is the point of this check
    mask = np.abs(formula) > 0.02
    rel = np.linalg.norm(v[mask] - formula[mask]) / np.linalg.norm(formula[mask])
    ang = np.angle(v[mask] * np.conj(formula[mask]))
    return float(rel), float(np.abs(ang).max())


def selfcheck() -> int:
    bad = 0

    def report(name: str, value: float, limit: float) -> None:
        nonlocal bad
        ok = value <= limit
        bad += 0 if ok else 1
        print(f"{'ok ' if ok else 'BAD'} {name}: {value:.3e} (limit {limit:.1e})")

    # translation composition
    ta, tb = mirror_translations(0.5, 0.0, False)
    report("arm A translation", float(np.abs(ta - [-100.5, 100.5, 0.0]).max()), 1e-12)
    report("arm B translation", float(np.abs(tb - [-100.0, 100.0, 0.0]).max()), 1e-12)
    ta, tb = mirror_translations(0.5, 2.0, True)
    report("trombone arm A", float(np.abs(ta - [-160.5, 100.5, 0.0]).max()), 1e-12)
    report("trombone arm B", float(np.abs(tb - [-164.0, 100.0, 0.0]).max()), 1e-12)

    beam = Beam()
    # sign test: a converging f = 100 mm lens focuses at +100 mm (preamble), own Hankel code
    k = 2.0 * math.pi / (LAM0_UM * 1e-3)
    w_in = 2.0
    zs = np.linspace(80.0, 120.0, 81)
    x, wq = leggauss(4000)
    kap_max = k * 12.0 / F_MM  # the band of the lens phase out to r = 12 mm
    kap = 0.5 * kap_max * (x + 1.0)
    wk = 0.5 * kap_max * wq * kap
    lens = np.exp(-((beam.r / w_in) ** 2)) * np.exp(1j * k * beam.r**2 / (2 * F_MM))
    spec = j0(np.outer(kap, beam.r)) @ (beam.wr * lens)
    good = [abs(np.sum(wk * spec * np.exp(-1j * z * (np.sqrt(k * k - kap**2) - k)))) for z in zs]
    report("sign test: f=+100 focus at +100 (|z_peak-100|)", abs(float(zs[int(np.argmax(good))]) - 100.0), 0.5)
    flip = [abs(np.sum(wk * spec * np.exp(+1j * z * (np.sqrt(k * k - kap**2) - k)))) for z in zs]
    report("  sign test can fail: peak with flipped H / peak", float(np.max(flip) / np.max(good)), 0.2)

    # Hankel vs analytic q (paraxial source, no quartic term)
    s = 300.0
    r = np.linspace(0.0, 8.0, 2001)
    wa = THETA0 * F_MM
    zr = math.pi * wa**2 / (LAM0_UM * 1e-3)
    # the field at the lens is real here: a Gaussian waist at the lens plane
    q0 = 1j * zr
    ana = (q0 / (q0 + s)) * np.exp(-1j * k * r**2 / (2.0 * (q0 + s)))
    got = beam.lookup(beam.beam(LAM0_UM, s, False), r)
    report(
        "Hankel vs analytic Gaussian q, rel L2 (s=300)", float(np.linalg.norm(got - ana) / np.linalg.norm(ana)), 1e-9
    )
    bad_ana = (q0 / (q0 + s)) * np.exp(-1j * k * r**2 / (2.0 * (q0 + s + 3.0)))
    report(
        "  same estimator trips on s off by 3 mm (1/value)",
        float(np.linalg.norm(got - ana) / np.linalg.norm(got - bad_ana)),
        0.5,
    )

    # off-axis shift-and-tilt form vs a 2-D FFT ASM, both emitter sizes, both signs
    for y_e in (0.1, -0.1, 0.5, -0.5):
        for s_ in (300.0, 362.2):
            rel, ang = _asm_offaxis_vs_formula(beam, y_e, s_)
            report(f"2-D ASM vs formula rel L2, y_e={y_e}, s={s_}", rel, 2e-5)
            report(f"2-D ASM vs formula max phase (rad), y_e={y_e}, s={s_}", ang, 2e-4)

    # the plan's far table and its S-TS table
    one = (np.array([LAM0_UM]), np.array([1.0]))
    for u, want in zip((2.5, 5.5, 10.5, 30.5, 41.5), (0.1273, 0.0579, 0.0303, 0.0104, 0.0077), strict=True):
        got_v = phase_only_v(1.0, u * LAM0_UM * 1e-3 * F_MM, u * LAM0_UM * 1e-3 * F_MM, *one)
        report(f"plan far table u={u}", abs(got_v - want), 2e-3)
    lam, wl = spectrum_nodes()
    table = {
        0: (1.0000, 0.8496, 0.5222, 0.0769, 0.0001),
        66: (0.9009, 0.7655, 0.4707, 0.0694, 0.0001),
        133: (0.6338, 0.5388, 0.3319, 0.0493, 0.0000),
        265: (0.0000, 0.0116, 0.0143, 0.0042, 0.0000),
        400: (0.2094, 0.1784, 0.1105, 0.0168, 0.0000),
        663: (0.1250, 0.1069, 0.0669, 0.0105, 0.0000),
        1391: (0.0395, 0.0350, 0.0241, 0.0051, 0.0000),
    }
    worst = 0.0
    for d_um, row in table.items():
        for dl, want in zip((0.0, 2.0, 4.0, 8.0, 16.0), row, strict=True):
            worst = max(worst, abs(phase_only_v(0.2, d_um * 1e-3, dl * 1e-3, lam, wl, n=256) - want))
    report("plan S-TS table, worst cell", worst, 1.5e-4)
    print("selfcheck failures:", bad)
    return bad


if __name__ == "__main__":
    sys.exit(1 if selfcheck() else 0)
