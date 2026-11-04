"""Verifier p0-v-time, independent references for temporal coherence (plan 3.3, 6.3, 6.5, 7).

Everything here is written from the plan's formulas and scene coordinates. It imports numpy only: no
`optray`, no `scripts/bench_p0/proto/*`, no `references.py`. It prints numbers and is the thing the
checks in `p0-v-time_checks.py` compare the job against.

Re-run: uv run python scripts/bench_p0/verify/p0-v-time_refs.py
"""

from __future__ import annotations

import math

import numpy as np

LAM0_UM = 0.53
DLAM_UM = 0.03

# N-BK7, Schott catalogue Sellmeier coefficients (lambda in um), typed in from the data sheet.
BK7_B = (1.03961212, 0.231792344, 1.01046945)
BK7_C = (0.00600069867, 0.0200179144, 103.560653)


def s_lam(lam, lam0=LAM0_UM, dlam=DLAM_UM):
    """Wavelength Gaussian with FWHM dlam."""
    return np.exp(-4.0 * math.log(2.0) * ((lam - lam0) / dlam) ** 2)


def s_sigma(sig, lam0=LAM0_UM, dlam=DLAM_UM):
    """The same spectrum per unit wavenumber: S_sigma = S_lam(1/sigma) * lam**2."""
    lam = 1.0 / sig
    return s_lam(lam, lam0, dlam) * lam**2


def n_bk7(lam):
    lam2 = lam * lam
    n2 = 1.0 + sum(b * lam2 / (lam2 - c) for b, c in zip(BK7_B, BK7_C, strict=True))
    return np.sqrt(n2)


def dn_dlam(lam):
    """Analytic first derivative of the Sellmeier n(lam)."""
    lam2 = lam * lam
    dn2 = sum(-2.0 * b * c * lam / (lam2 - c) ** 2 for b, c in zip(BK7_B, BK7_C, strict=True))
    return dn2 / (2.0 * n_bk7(lam))


def d2n_dlam2(lam):
    """Analytic second derivative of the Sellmeier n(lam)."""
    lam2 = lam * lam
    d2n2 = sum(
        -2.0 * b * c / (lam2 - c) ** 2 + 8.0 * b * c * lam2 / (lam2 - c) ** 3 for b, c in zip(BK7_B, BK7_C, strict=True)
    )
    n = n_bk7(lam)
    dn = dn_dlam(lam)
    return (d2n2 - 2.0 * dn * dn) / (2.0 * n)


def band(lam0=LAM0_UM, dlam=DLAM_UM):
    """(sigma0, Delta_sigma, s_sigma, Delta_FWHM) to first order in dlam/lam0, as plan 6.3 writes them."""
    sig0 = 1.0 / lam0
    dsig = dlam / lam0**2
    ss = dsig / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return sig0, dsig, ss, (4.0 * math.log(2.0) / math.pi) / dsig


def dense_sigma(lam0=LAM0_UM, dlam=DLAM_UM, n=2**20, halfwidth_fwhm=6.0):
    """A dense uniform wavenumber grid wide enough that S falls under 1e-43 at both ends."""
    lo = 1.0 / (lam0 + halfwidth_fwhm * dlam)
    hi = 1.0 / max(lam0 - halfwidth_fwhm * dlam, 0.2)
    sig = np.linspace(lo, hi, n)
    return sig, s_sigma(sig, lam0, dlam)


def gamma_dense(delta_um, lam0=LAM0_UM, dlam=DLAM_UM, opl_um=None, n=2**20):
    """gamma(delta) = sum S e^(-i2pi sigma (delta + opl(sigma))) / sum S on the dense grid.

    The sign follows the binding convention, phase = -k0 OPL. opl_um is a callable of sigma, for the glass arm.
    """
    delta = np.atleast_1d(np.asarray(delta_um, dtype=np.float64))
    sig, s = dense_sigma(lam0, dlam, n)
    norm = s.sum()
    phase0 = np.zeros_like(sig) if opl_um is None else sig * opl_um(sig)
    out = np.empty(delta.shape, dtype=np.complex128)
    # Chunked product, one row at a time would be slow and a full matrix would be 16 B * n * len(delta).
    step = 64
    for i in range(0, delta.size, step):
        d = delta[i : i + step]
        out[i : i + step] = np.exp(-2j * np.pi * np.outer(d, sig) - 2j * np.pi * phase0) @ s / norm
    return out


def gamma_band(delta_um, n_sigma, lam0=LAM0_UM, dlam=DLAM_UM, opl_um=None, halfband_s=4.5):
    """The trapezoid the rule prescribes: uniform sigma, sigma0 +- 4.5 s_sigma, end weights one half."""
    sig0, _, ss, _ = band(lam0, dlam)
    sig = np.linspace(sig0 - halfband_s * ss, sig0 + halfband_s * ss, int(n_sigma))
    w = s_sigma(sig, lam0, dlam)
    w[0] *= 0.5
    w[-1] *= 0.5
    w = w / w.sum()
    delta = np.atleast_1d(np.asarray(delta_um, dtype=np.float64))
    phase0 = np.zeros_like(sig) if opl_um is None else sig * opl_um(sig)
    return np.exp(-2j * np.pi * (np.outer(delta, sig) + phase0)) @ w


def n_rule(d_max_um, lam0=LAM0_UM, dlam=DLAM_UM):
    """N_sigma = ceil(9 s_sigma (D_max + 3 Delta_FWHM)) + 1 (plan line 241)."""
    _, _, ss, dfwhm = band(lam0, dlam)
    return math.ceil(9.0 * ss * (d_max_um + 3.0 * dfwhm)) + 1


def michelson_opd_um(x_mm, alpha_rad, m1_mm=100.0, bs_to_d_mm=50.0):
    """Arm a minus arm b OPD at detector x for a plane wave, from the plan's S-Mich coordinates.

    BS(0,0,0), M1(0,100,0) tilted by alpha about its vertex, M2(0,0,100), D(0,-50,0). Arm b is 100 + 100 + 50. Arm a
    runs 100 to the M1 vertex and leaves along (sin 2a, -cos 2a), so a detector point at (x, -50) sits at
    x sin 2a + (100 + 50) cos 2a past the vertex along that ray direction.
    """
    two = 2.0 * alpha_rad
    return 1e3 * (x_mm * math.sin(two) + (m1_mm + bs_to_d_mm) * (math.cos(two) - 1.0))


def glass_opl(l_um):
    """Extra OPL of a round-trip glass length l_um against air: (n(sigma) - 1) l."""

    def f(sig):
        return (n_bk7(1.0 / sig) - 1.0) * l_um

    return f


def glass_group(sig, l_um):
    """d/dsigma [sigma (n - 1) l] = (n_g - 1) l at wavenumber sigma, from the analytic dn/dlam."""
    lam = 1.0 / sig
    return (n_bk7(lam) - lam * dn_dlam(lam) - 1.0) * l_um


def spread_one_sided(l_um, lam0=LAM0_UM, dlam=DLAM_UM):
    """(low side, high side) of D_g(sigma) - D_g(sigma0) over sigma0 +- 4.5 s_sigma, dense."""
    sig0, _, ss, _ = band(lam0, dlam)
    sig = np.linspace(sig0 - 4.5 * ss, sig0 + 4.5 * ss, 20001)
    d = glass_group(sig, l_um) - glass_group(np.array([sig0]), l_um)[0]
    return float(d.min()), float(d.max())


def fwhm_of(delta, v):
    """FWHM around the peak by linear interpolation."""
    i = int(np.argmax(v))
    half = 0.5 * v[i]
    a = i
    while a > 0 and v[a] > half:
        a -= 1
    b = i
    while b < v.size - 1 and v[b] > half:
        b += 1
    left = delta[a] + (half - v[a]) * (delta[a + 1] - delta[a]) / (v[a + 1] - v[a])
    right = delta[b - 1] + (half - v[b - 1]) * (delta[b] - delta[b - 1]) / (v[b] - v[b - 1])
    return float(right - left)


def peak_of(delta, v):
    """Peak position and value, by a parabola through the three samples around the maximum."""
    i = int(np.argmax(v))
    i = min(max(i, 1), v.size - 2)
    y0, y1, y2 = v[i - 1], v[i], v[i + 1]
    denom = y0 - 2.0 * y1 + y2
    frac = 0.5 * (y0 - y2) / denom
    return float(delta[i] + frac * (delta[1] - delta[0])), float(y1 - 0.25 * (y0 - y2) * frac)


def main() -> None:
    sig0, dsig, ss, dfwhm = band()
    sig, s = dense_sigma()
    mean = (sig * s).sum() / s.sum()
    sd = math.sqrt(((sig - mean) ** 2 * s).sum() / s.sum())
    print(f"band: sigma0 {sig0:.6f} Dsigma {dsig:.6f} s_sigma {ss:.6f} DFWHM {dfwhm:.4f}")
    print(f"dense S_sigma: mean {mean:.6f} sd {sd:.6f}")
    print(f"band edges in lambda: {1 / (sig0 + 4.5 * ss):.5f} .. {1 / (sig0 - 4.5 * ss):.5f}")
    dd = np.linspace(0.0, 20.0, 4001)
    g = np.abs(gamma_dense(dd, n=2**16))
    print(f"dense FWHM of |gamma| {2 * dd[np.argmin(np.abs(g - 0.5))]:.4f} um")
    for k in (1, 2, 3, 6):
        v = abs(gamma_dense(k * dfwhm, n=2**18)[0])
        print(f"|gamma({k} DFWHM)| dense {v:.3e}")

    print("\nrule N vs D_max")
    for d in (0, 3, 6, 12, 24, 25.2, 49.5, 49.58, 90, 150, 250, 337, 1000):
        print(f"  D_max {d:8.2f}  N {n_rule(d)}")

    print("\nS-T exact frame, x = +-6 mm")
    for a in (0.0, 0.25e-3, 0.5e-3, 1e-3, 2e-3):
        lo, hi = michelson_opd_um(-6.0, a), michelson_opd_um(6.0, a)
        d = max(abs(lo), abs(hi))
        print(f"  alpha {a * 1e3:5.2f} mrad: D {lo:9.4f} .. {hi:9.4f}  D_max {d:8.4f} N {n_rule(d)}")

    print("\nN-BK7 at 530 nm (own Sellmeier)")
    n0 = float(n_bk7(LAM0_UM))
    dn = float(dn_dlam(LAM0_UM))
    d2n = float(d2n_dlam2(LAM0_UM))
    ng = n0 - LAM0_UM * dn
    print(f"  n {n0:.6f} n_g {ng:.6f} dn/dl {dn:.6f} d2n/dl2 {d2n:.5f}")
    print("  L(mm)  Dpeak   beta_s2   W/W0   Vpeak | low, high side of spread | window half width")
    for l_mm in (1.0, 2.0, 5.0, 10.0, 50.0):
        l_um = l_mm * 1e3
        beta = 2.0 * np.pi * l_um * LAM0_UM**3 * d2n
        bs2 = beta * ss**2
        lo, hi = spread_one_sided(l_um)
        sp = max(abs(lo), hi)
        print(
            f"  {l_mm:5.1f} {(ng - 1) * l_um:9.2f} {bs2:7.3f} {math.sqrt(1 + bs2**2):6.3f} {(1 + bs2**2) ** -0.25:6.3f}"
            f" | {lo:9.3f} {hi:9.3f} (full {hi - lo:8.3f}) | {sp + 6 * dfwhm:8.3f} | cap {2 * sp + 6 * dfwhm:8.3f}"
        )

    print("\nN-BK7 dense FT (over the full spectrum, not cut to 4.5 s)")
    for l_mm in (1.0, 2.0, 5.0, 10.0):
        l_um = l_mm * 1e3
        c = (ng - 1.0) * l_um
        off = np.linspace(-200.0, 200.0, 801)
        # gamma has the shape e^{-i2pi sigma (delta + (n-1) L)}; delta = -group delay at the peak.
        gam = np.abs(gamma_dense(-(c + off), opl_um=glass_opl(l_um), n=2**15))
        pk, vp = peak_of(off, gam)
        print(f"  L {l_mm:4.1f}: peak at table Dpeak {pk:+8.4f} um, V_peak {vp:.5f}, W {fwhm_of(off, gam):.4f}")


if __name__ == "__main__":
    main()
