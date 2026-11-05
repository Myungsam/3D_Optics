"""Verifier p0-v-lens: references for E1g and E1d (plan lines 196-203, 400, 403). numpy only, no optray, no proto.

Run: ``uv run python scripts/bench_p0/verify/p0-v-lens_refs.py`` prints the reference numbers and planted defects.

E1g model (plan line 197, ``zmx_types.py:350-354``): in the lens local frame ``t' = t - (x, y)/f``, so parallel input of
slope t reaches the one point ``F = (f*t, f)``. The reference does not use the operator under test:
- ``fan``: Gauss-Hermite ray fan through ``deflect``, intersected with planes normal to the outgoing chief;
- ``rs_field``: first-kind Rayleigh-Sommerfeld integral from the lens plane. The boundary value is the sphere around F,
  ``exp(+i k |P - F|)`` for f > 0 (D18), with amplitude from flux conservation along each ray.

E1d model: exact mirror images of the waist and the closed form ``(i zR / q) exp(-i k zeta - i k rho^2 / (2 q))``.
"""

from __future__ import annotations

import numpy as np

LAM_MM = 0.6328e-3


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.sqrt(v @ v)


def _pair(d: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal pair normal to ``d``; the first axis lies in the plane of d and the slope direction when t != 0."""
    seed = np.array([t[0], t[1], 0.0]) if t @ t > 0 else np.array([1.0, 0.0, 0.0])
    e1 = seed - (seed @ d) * d
    e1 = _unit(e1)
    return e1, np.cross(d, e1)


class Oblique:
    """Geometry of one ideal lens crossing. ``t`` = input chief slope, ``h`` = chief height on the lens, both"
    " 2-vectors."""

    def __init__(self, f: float, h: tuple[float, float], t: tuple[float, float], w: float, lam: float = LAM_MM) -> None:
        self.f, self.w, self.lam = float(f), float(w), float(lam)
        self.h = np.asarray(h, float)
        self.t = np.asarray(t, float)
        self.k = 2.0 * np.pi / lam
        self.tp = self.t - self.h / f
        self.c_in = 1.0 / np.sqrt(1.0 + self.t @ self.t)
        self.c_out = 1.0 / np.sqrt(1.0 + self.tp @ self.tp)
        self.u = np.array([*self.t, 1.0]) * self.c_in
        self.v = np.array([*self.tp, 1.0]) * self.c_out
        self.P0 = np.array([*self.h, 0.0])
        self.F = np.array([*(f * self.t), f])
        self.e1, self.e2 = _pair(self.u, self.t)
        self.g1, self.g2 = _pair(self.v, self.tp if self.tp @ self.tp > 0 else self.t)
        self.Zf = f / self.c_out  # plan line 199, f/cos(theta')

    def lens_hit(self, xi: np.ndarray, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Point on the lens plane of the input ray at (xi, eta) in the cross-section through the vertex crossing."""
        p = [self.P0[i] + xi * self.e1[i] + eta * self.e2[i] for i in range(3)]
        s = -p[2] / self.u[2]
        return p[0] + s * self.u[0], p[1] + s * self.u[1]

    def to_plane(self, x: np.ndarray, y: np.ndarray, Z: float) -> tuple[np.ndarray, np.ndarray]:
        """Ray from the lens point (x, y) with deflected slope, cut by the plane normal to v at distance Z from P0."""
        sx, sy = self.t[0] - x / self.f, self.t[1] - y / self.f
        q0 = (x - self.P0[0]) * self.v[0] + (y - self.P0[1]) * self.v[1]
        s = (Z - q0) / (sx * self.v[0] + sy * self.v[1] + self.v[2])
        d = [x + s * sx - self.P0[0], y + s * sy - self.P0[1], s]
        return (
            d[0] * self.g1[0] + d[1] * self.g1[1] + d[2] * self.g1[2],
            d[0] * self.g2[0] + d[1] * self.g2[1] + d[2] * self.g2[2],
        )


def fan(ob: Oblique, Z: float, n: int = 48) -> dict[str, float]:
    """Gaussian-weighted ray fan: centroid and rms size in the chief's normal plane at Z (intensity exp(-2 rho^2 /"
    " w^2))."""
    nodes, weights = np.polynomial.hermite.hermgauss(n)
    a, b = np.meshgrid(nodes * ob.w / np.sqrt(2.0), nodes * ob.w / np.sqrt(2.0), indexing="ij")
    wt = np.outer(weights, weights) / np.pi
    x, y = ob.lens_hit(a, b)
    g1, g2 = ob.to_plane(x, y, Z)
    m1, m2 = float((wt * g1).sum()), float((wt * g2).sum())
    return {
        "c1": m1,
        "c2": m2,
        "s1": float(np.sqrt((wt * (g1 - m1) ** 2).sum())),
        "s2": float(np.sqrt((wt * (g2 - m2) ** 2).sum())),
    }


def fan_second_order(ob: Oblique, Z: float) -> float:
    """Centroid along g1 to leading order for an in-plane tilt: (c'^2 D/f)(c' sin(theta')/f)<d^2>, <d^2> = w^2/(4"
    " c^2)."""
    sp = np.sqrt(1.0 - ob.c_out**2)  # g1 runs along the outgoing slope, so sin(theta') is positive on that axis
    delta2 = ob.w**2 / (4.0 * ob.c_in**2)
    return (ob.c_out**2 * (ob.Zf - Z) / ob.f) * (ob.c_out * sp / ob.f) * delta2


def beam_size(ob: Oblique, Z: float) -> tuple[float, float, float, float]:
    """Gaussian w_x, w_y at Z and the focal Rayleigh ranges for the true exit widths w*c'/c and w."""
    wx0, wy0 = ob.w * ob.c_out / ob.c_in, ob.w
    wx = np.hypot(wx0 * (1.0 - Z / ob.Zf), ob.lam * Z / (np.pi * wx0))
    wy = np.hypot(wy0 * (1.0 - Z / ob.Zf), ob.lam * Z / (np.pi * wy0))
    zrx = ob.lam * ob.Zf**2 / (np.pi * wx0**2)
    zry = ob.lam * ob.Zf**2 / (np.pi * wy0**2)
    return float(wx), float(wy), float(zrx), float(zry)


def rs_field(
    ob: Oblique,
    Z: float,
    g1: np.ndarray,
    g2: np.ndarray,
    *,
    n_lens: int = 256,
    span: float = 4.5,
    flux: bool = True,
    oblique: bool = True,
    F_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mask=None,
    amplitude=None,
) -> np.ndarray:
    """First-kind Rayleigh-Sommerfeld field on the plane at Z, on points g1[i], g2[j] of the plane's own axes.

    ``flux`` keeps ray power: |U|^2 cos(out) = I cos(in) per unit lens area. ``oblique`` keeps the kernel's cos(chi).
    ``F_shift`` plants a focus defect. ``mask(x, y)`` multiplies the amplitude on the lens. ``amplitude(xi, eta)``
    replaces the Gaussian. Direct integration, so the cost is n_lens^2 * len(g1) * len(g2).
    """
    a = np.linspace(-span * ob.w, span * ob.w, n_lens)
    xi, eta = np.meshgrid(a, a, indexing="ij")
    x, y = ob.lens_hit(xi, eta)
    if amplitude is None:
        amp = np.exp(-(xi**2 + eta**2) / ob.w**2)
    else:
        amp = amplitude(xi, eta)
    if flux:
        sx, sy = ob.t[0] - x / ob.f, ob.t[1] - y / ob.f
        amp = amp * np.sqrt(ob.c_in * np.sqrt(1.0 + sx**2 + sy**2))
    if mask is not None:
        amp = amp * mask(x, y)
    F = ob.F + np.asarray(F_shift, float)
    rf = np.sqrt((x - F[0]) ** 2 + (y - F[1]) ** 2 + F[2] ** 2)
    sign = 1.0 if ob.f > 0 else -1.0
    out = np.zeros((g1.size, g2.size), dtype=complex)
    base = ob.P0 + Z * ob.v
    for i, gi in enumerate(g1):
        for j, gj in enumerate(g2):
            D = base + gi * ob.g1 + gj * ob.g2
            r = np.sqrt((D[0] - x) ** 2 + (D[1] - y) ** 2 + D[2] ** 2)
            kern = np.exp(1j * ob.k * (sign * rf - r)) / r
            if oblique:
                kern = kern * (D[2] / r)
            out[i, j] = (amp * kern).sum()
    return out


def moments(g1: np.ndarray, g2: np.ndarray, field: np.ndarray) -> dict[str, float]:
    """Intensity moments in the plane's own axes."""
    inten = np.abs(field) ** 2
    tot = inten.sum()
    m1 = float((inten.sum(axis=1) * g1).sum() / tot)
    m2 = float((inten.sum(axis=0) * g2).sum() / tot)
    s1 = float(np.sqrt((inten.sum(axis=1) * (g1 - m1) ** 2).sum() / tot))
    s2 = float(np.sqrt((inten.sum(axis=0) * (g2 - m2) ** 2).sum() / tot))
    return {"c1": m1, "c2": m2, "s1": s1, "s2": s2, "power": float(tot * (g1[1] - g1[0]) * (g2[1] - g2[0]))}


def rs_plane(ob: Oblique, Z: float, *, n_det: int = 40, reach: float = 4.0, **kwargs) -> dict[str, float]:
    """Moments of the RS field on a window of +-reach * w(Z) around the chief."""
    wx, wy, _, _ = beam_size(ob, Z)
    g1 = np.linspace(-reach * wx, reach * wx, n_det)
    g2 = np.linspace(-reach * wy, reach * wy, n_det)
    return moments(g1, g2, rs_field(ob, Z, g1, g2, **kwargs))


def waist_fit(zs: np.ndarray, s2: np.ndarray) -> float:
    """Vertex of the parabola through s^2(Z). Free-space second moments are exactly quadratic in Z."""
    p = np.polyfit(zs - zs.mean(), s2, 2)
    return float(zs.mean() - p[1] / (2.0 * p[0]))


# --- E1d --------------------------------------------------------------------------------------------------------------


def reflect_point(p: np.ndarray, o: np.ndarray, n: np.ndarray) -> np.ndarray:
    return p - 2.0 * ((p - o) @ n) * n


def reflect_dir(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    return d - 2.0 * (d @ n) * n


def rot(axis: np.ndarray, ang: float, v: np.ndarray) -> np.ndarray:
    """Rodrigues rotation."""
    axis = _unit(axis)
    return v * np.cos(ang) + np.cross(axis, v) * np.sin(ang) + axis * (axis @ v) * (1.0 - np.cos(ang))


def gaussian_at(
    points: np.ndarray, waist: np.ndarray, axis: np.ndarray, w0: float, lam: float = LAM_MM
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form TEM00 with phase, exp(+i w t - i k z) convention; returns (complex field, zeta). Gouy is"
    " +atan(z/zR)."""
    k = 2.0 * np.pi / lam
    zr = k * w0**2 / 2.0
    d = points - waist
    zeta = d @ axis
    rho2 = (d * d).sum(axis=-1) - zeta**2
    q = zeta + 1j * zr
    return (1j * zr / q) * np.exp(-1j * k * zeta - 1j * k * rho2 / (2.0 * q)), zeta


def mich_arms(alpha: float, *, m1_y: float = 100.0, m2_z: float = 100.0, waist_z: float = -50.0, dy: float = -50.0):
    """S-Mich (plan line 744), tilt about x, exact images. Returns [(waist image, axis)] for M1, M2, and the detector y.

    BS (0,0,0) normal (0,-1,1)/sqrt2; M1 (0,m1_y,0) normal -y; M2 (0,0,m2_z) normal -z; detector y = dy, normal +y.
    """
    bs_o, bs_n = np.zeros(3), _unit(np.array([0.0, -1.0, 1.0]))
    w = np.array([0.0, 0.0, waist_z])
    d = np.array([0.0, 0.0, 1.0])
    # arm 1: BS reflect, M1 reflect (tilted), BS transmit
    m1_n = rot(np.array([1.0, 0.0, 0.0]), alpha, np.array([0.0, -1.0, 0.0]))
    m1_o = np.array([0.0, m1_y, 0.0])
    w1 = reflect_point(reflect_point(w, bs_o, bs_n), m1_o, m1_n)
    d1 = reflect_dir(reflect_dir(d, bs_n), m1_n)
    # arm 2: BS transmit, M2 reflect, BS reflect
    m2_n, m2_o = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, m2_z])
    w2 = reflect_point(reflect_point(w, m2_o, m2_n), bs_o, bs_n)
    d2 = reflect_dir(reflect_dir(d, m2_n), bs_n)
    return [(w1, d1), (w2, d2)], dy


def fringe_grid(half: float, n: int, dy: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detector plane y = dy; coordinates (x, z). Pixel centres on the convention linspace with endpoint False."""
    a = -half + (np.arange(n) + 0.5) * (2.0 * half / n)
    X, Z = np.meshgrid(a, a, indexing="ij")
    return a, np.stack([X, np.full_like(X, dy), Z], axis=-1), X


def fft_spacing(a: np.ndarray, fringe: np.ndarray, guess: float) -> float:
    """Fringe period along axis 1 from a windowed FFT peak near ``guess`` with a log parabola, marginalised over axis 0.
    ``fringe`` is the interference term alone, so the envelope cannot pull the peak."""
    dx = a[1] - a[0]
    win = np.hanning(a.size)
    prof = fringe * np.outer(win, win)
    pad = 8 * a.size
    spec = (np.abs(np.fft.rfft(prof, n=pad, axis=1)) ** 2).sum(axis=0)
    centre = pad * dx / guess
    lo, hi = int(0.7 * centre), int(1.3 * centre) + 2
    i = lo + int(np.argmax(spec[lo:hi]))
    y0, y1, y2 = np.log(spec[i - 1 : i + 2])
    freq = (i + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)) / (pad * dx)
    return 1.0 / freq


def main() -> None:
    np.set_printoptions(precision=6, suppress=False)
    print("== E1g reference ==")
    # Plan's quoted focus: h = 5, theta = 10 deg gives 102.529 only when the lens adds to the tilt.
    for h in (5.0, -5.0):
        ob = Oblique(100.0, (h, 0.0), (np.tan(np.deg2rad(10.0)), 0.0), 1.0)
        print(f"h={h:+.1f} theta=10 deg: f/cos(theta')={ob.Zf:.3f} mm, cos ratio c'/c={ob.c_out / ob.c_in:.5f}")

    print("\nFan vs second-order closed form vs RS (centroid along g1, um), +- 2 zR around f/cos(theta')")
    rows = [
        (1.0, 0.0, 5.0),
        (1.0, 0.0, 10.0),
        (1.0, 0.0, 20.0),
        (2.0, 0.0, 20.0),
        (1.0, 5.0, 10.0),
        (1.0, -5.0, 10.0),
    ]
    for w, h, deg in rows:
        ob = Oblique(100.0, (h, 0.0), (np.tan(np.deg2rad(deg)), 0.0), w)
        _, _, zrx, zry = beam_size(ob, ob.Zf)
        for n in (-2.0, 2.0):
            Z = ob.Zf + n * zrx
            fn = fan(ob, Z)
            rs = rs_plane(ob, Z, n_lens=192)
            print(
                f"w={w} h={h:+.0f} th={deg:>4.1f} Z={Z:9.4f} (zRx={zrx:6.3f}): fan {fn['c1'] * 1e3:+.5f}"
                f" closed {fan_second_order(ob, Z) * 1e3:+.5f} RS {rs['c1'] * 1e3:+.5f} um"
            )

    print("\nPlanted defects on the RS estimator (w=1, h=0, theta=20, Z = Zf - 2 zR)")
    ob = Oblique(100.0, (0.0, 0.0), (np.tan(np.deg2rad(20.0)), 0.0), 1.0)
    _, _, zrx, _ = beam_size(ob, ob.Zf)
    Z = ob.Zf - 2.0 * zrx
    base = rs_plane(ob, Z, n_lens=192)["c1"]
    v = ob.g1 * 1e-4  # 0.1 um of focus shift along g1, in lens coordinates
    shifted = rs_plane(ob, Z, n_lens=192, F_shift=tuple(v))["c1"]
    noflux = rs_plane(ob, Z, n_lens=192, flux=False)["c1"]
    noob = rs_plane(ob, Z, n_lens=192, oblique=False)["c1"]
    print(f"base {base * 1e3:+.5f} um; F moved 0.1 um: {shifted * 1e3:+.5f}; no flux factor: {noflux * 1e3:+.5f};")
    print(f"no obliquity: {noob * 1e3:+.5f}; expected fan {fan(ob, Z)['c1'] * 1e3:+.5f}")

    print("\nFocus with fans and RS: waist by parabola of s^2(Z) (5 planes, +-2 zR), mm against f/cos(theta')")
    for w, h, deg in [(1.0, 0.0, 10.0), (1.0, 0.0, 20.0), (1.0, 5.0, 10.0), (1.0, -5.0, 10.0), (2.0, 5.0, 10.0)]:
        ob = Oblique(100.0, (h, 0.0), (np.tan(np.deg2rad(deg)), 0.0), w)
        _, _, zrx, zry = beam_size(ob, ob.Zf)
        zs = ob.Zf + np.linspace(-2.0, 2.0, 5) * zrx
        sx, sy = [], []
        for Z in zs:
            m = rs_plane(ob, float(Z), n_lens=160, n_det=32, reach=4.5)
            sx.append(m["s1"] ** 2)
            sy.append(m["s2"] ** 2)
        zx, zy = waist_fit(zs, np.array(sx)), waist_fit(zs, np.array(sy))
        fmin = fan(ob, ob.Zf)
        print(
            f"w={w} h={h:+.0f} th={deg:>4.1f}: Zf={ob.Zf:9.4f} fan rms at Zf {max(fmin['s1'], fmin['s2']):.2e} mm;"
            f" RS waist x {zx - ob.Zf:+.4f} y {zy - ob.Zf:+.4f} mm; zR x {zrx:.3f} y {zry:.3f};"
            f" expected shift -Zf^3.. x {-(ob.Zf * zrx / (ob.Zf + 0)) * (zrx / ob.Zf):+.4f}"
        )

    print("\n== E1d reference ==")
    for w0 in (2.0, 3.2, 8.0):
        zr = np.pi * w0**2 / LAM_MM
        R = 300.0 * (1.0 + (zr / 300.0) ** 2)
        print(
            f"w0={w0}: zR={zr:.1f} mm, R(300)={R:.5g} mm, S/(2 alpha R) = 150/R = {150.0 / R * 100:.5f} % (spacing +)"
        )
    for alpha, w0, half, n in [
        (1e-4, 8.0, 24.0, 256),
        (5e-4, 2.0, 6.0, 512),
        (1e-3, 2.0, 6.0, 512),
        (2e-3, 2.0, 6.0, 512),
    ]:
        arms, dy = mich_arms(alpha)
        a, pts, _ = fringe_grid(half, n, dy)
        u1, _ = gaussian_at(pts, arms[0][0], arms[0][1], w0)
        u2, _ = gaussian_at(pts, arms[1][0], arms[1][1], w0)
        lam_formula = LAM_MM / np.sin(2.0 * alpha)
        spacing = fft_spacing(a, 2.0 * (u1 * np.conj(u2)).real, lam_formula)
        phase = np.angle(u1 * np.conj(u2))
        gx = np.unwrap(phase[n // 2, :])
        slope = np.polyfit(a, gx, 1)[0]
        print(
            f"alpha={alpha * 1e3:.1f} mrad w0={w0}: lambda/sin(2a) = {lam_formula * 1e3:.3f} um; FFT"
            f" {spacing * 1e3:.3f} um"
            f" ({(spacing / lam_formula - 1) * 100:+.4f} %); exact phase gradient {2 * np.pi / abs(slope) * 1e3:.3f} um"
            f" ({(2 * np.pi / abs(slope) / lam_formula - 1) * 100:+.5f} %)"
        )
    print("Gouy difference, closed form, +atan convention (arm length L against 300 mm):")
    for w0 in (0.2, 0.3, 0.5, 1.0, 2.0):
        zr = np.pi * w0**2 / LAM_MM
        for dl in (100.0, 200.0, 400.0):
            print(
                f"  w0={w0} +{dl:.0f} mm (one way): atan((300+2dl)/zR) - atan(300/zR) = "
                f"{np.arctan((300 + 2 * dl) / zr) - np.arctan(300 / zr):+.4f}; "
                f"atan((300+dl)/zR) - atan(300/zR) = {np.arctan((300 + dl) / zr) - np.arctan(300 / zr):+.4f}"
            )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import common

    with common.cpu_slots(1):
        main()
