"""Verifier p0-v-time, the sampling rule against dense FT with no job involved (plan 3.3, F17, F17a, F28, F32).

Tests, with numpy only and this lane's own references:
  table   rule N against dense FT, small, mid and large D_max, five bandwidths, plus the smallest N that still passes
  frame   the 66 +- 24 um frame: window on and off at N = 21, 32, 48
  glass   N-BK7 L = 1, 2, 5, 10, 50 mm: per-frame D_max, the window, the cap and the cap defect
  bands   bandwidths 2 to 200 nm and L = 0.1 to 50 mm: the cap's N inside the window, what the window throws away
  caps    L = 10: the rule's and the cap's N at the plan's -213 um and the lanes' -145 and -240 um frames
  forbidden  plan 654: quantile and Gauss-Hermite samples, the dense FWHM
  scans   the lane's stored OPD scan of S-T point by point against own dense |gamma|

Re-run: uv run python scripts/bench_p0/verify/p0-v-time_rule.py [table|frame|glass|bands|caps|forbidden|scans]
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("vt_refs", Path(__file__).with_name("p0-v-time_refs.py"))
assert spec is not None and spec.loader is not None
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

DENSE = 2**15


def tol(v):
    """Plan 6.4: |V - V_ref| <= 0.02 max(V_ref, 0.2)."""
    return 0.02 * np.maximum(v, 0.2)


def rule_table() -> None:
    print("rule N vs dense FT: max ||gamma_N| - |gamma_dense|| and complex error over |D| <= D_max")
    for dlam in (0.001, 0.010, 0.030, 0.050, 0.100):
        _, _, _, dfwhm = R.band(R.LAM0_UM, dlam)
        for ratio in (0.0, 0.1, 0.36, 0.73, 1.0, 3.0, 6.0, 12.0, 60.0, 120.0):
            d_max = ratio * dfwhm
            n = R.n_rule(d_max, R.LAM0_UM, dlam)
            d = np.linspace(-d_max, d_max, 801) if d_max > 0 else np.array([0.0])
            ref = R.gamma_dense(d, R.LAM0_UM, dlam, n=DENSE)
            got = R.gamma_band(d, n, R.LAM0_UM, dlam)
            err = np.abs(np.abs(got) - np.abs(ref))
            cerr = np.abs(got - ref)
            # Smallest N on the rule's band that still holds the tolerance over the whole range.
            nmin = n
            for trial in range(n - 1, 1, -1):
                g = R.gamma_band(d, trial, R.LAM0_UM, dlam)
                if np.any(np.abs(np.abs(g) - np.abs(ref)) > tol(np.abs(ref))):
                    break
                nmin = trial
            print(
                f"  dlam {dlam * 1e3:5.0f} nm  D_max {ratio:6.2f} DFWHM ({d_max:9.2f} um): N {n:5d}"
                f"  err |V| {err.max():.2e}  err complex {cerr.max():.2e}  N min for tol {nmin:5d}"
            )


def frame_66() -> None:
    print("\nframe 66 +- 24 um, no glass, per-D (no beam envelope here)")
    _, _, _, dfwhm = R.band()
    window = 6.0 * dfwhm
    d = np.linspace(42.0, 90.0, 1921)
    ref = np.abs(R.gamma_dense(d, n=DENSE))
    print(f"  window half width {window:.3f} um, max dense |gamma| on frame {ref.max():.3e}")
    for n, win in ((21, True), (21, False), (32, True), (32, False), (35, False), (48, False), (48, True)):
        v = np.abs(R.gamma_band(d, n))
        if win:
            v = np.where(np.abs(d) > window, 0.0, v)
        i = int(np.argmax(v))
        print(f"  N {n:3d} window {'on ' if win else 'off'}: max V {v[i]:.3e} at D {d[i]:.2f}")


def glass() -> None:
    print("\nN-BK7, frames around the group-delay peak (offset x = D - D_peak); dense FT over the whole spectrum")
    sig0, _, ss, dfwhm = R.band()
    for l_mm in (1.0, 2.0, 5.0, 10.0, 50.0):
        l_um = l_mm * 1e3
        lo, hi = R.spread_one_sided(l_um)
        sp = max(abs(lo), hi)
        win = sp + 6.0 * dfwhm
        cap = 2.0 * sp + 6.0 * dfwhm
        c = float(R.glass_group(np.array([sig0]), l_um)[0])

        def opl(sig, l_um=l_um, c=c):
            return (R.n_bk7(1.0 / sig) - 1.0) * l_um - c

        x = np.linspace(-1.3 * cap, 1.3 * cap, 1201)
        ref = R.gamma_dense(-x, opl_um=opl, n=DENSE)
        print(f"  L {l_mm:4.1f}: spread {lo:8.3f} {hi:8.3f} window {win:8.3f} cap {cap:8.3f}")
        for name, d_max in (
            ("rule cap", cap),
            ("defect spread+6D", sp + 6.0 * dfwhm),
            ("defect spread", sp),
            ("defect center only", 6.0 * dfwhm),
        ):
            n = R.n_rule(d_max)
            got = R.gamma_band(-x, n, opl_um=opl)
            inside = np.abs(x) <= win
            err = np.abs(np.abs(got) - np.abs(ref))
            i_in = int(np.argmax(np.where(inside, err, 0.0)))
            i_out = int(np.argmax(np.where(inside, 0.0, err)))
            print(
                f"     {name:20s} D_max {d_max:8.2f} N {n:4d} alias {(n - 1) / (9 * ss):8.2f}:"
                f" inside window err {err[i_in]:.2e} at {x[i_in]:8.2f}; outside window err {err[i_out]:.2e} at"
                f" {x[i_out]:8.2f}"
            )
        for off in (-300.0, -213.0, -180.0, -145.0, -100.0, -60.0, 0.0, 60.0, 100.0, 145.0, 213.0):
            if abs(off) > 1.5 * cap:
                continue
            xf = np.linspace(off - 24.0, off + 24.0, 481)
            sigb = np.linspace(sig0 - 4.5 * ss, sig0 + 4.5 * ss, 2001)
            db = R.glass_group(sigb, l_um) - c
            d_frame = max(np.abs(xf.min() - db).max(), np.abs(xf.max() - db).max())
            n_frame = R.n_rule(d_frame)
            n_cap = R.n_rule(min(d_frame, cap))
            rf = R.gamma_dense(-xf, opl_um=opl, n=DENSE)
            gf = R.gamma_band(-xf, n_frame, opl_um=opl)
            gc = R.gamma_band(-xf, n_cap, opl_um=opl)
            inw = np.abs(xf) <= win
            ec = np.abs(np.abs(gc) - np.abs(rf))
            print(
                f"     frame {off:7.1f} +-24: D_max {d_frame:8.2f} N {n_frame:4d} max dense V {np.abs(rf).max():.2e}"
                f" err {np.abs(np.abs(gf) - np.abs(rf)).max():.2e} | capped N {n_cap:4d}:"
                f" err in window {(ec[inw].max() if inw.any() else 0.0):.2e},"
                f" err beyond window {(ec[~inw].max() if (~inw).any() else 0.0):.2e}"
            )


def bands() -> None:
    """Outside the job's scenes: other bandwidths and lengths, the band as the job's Band defines it (half-power points
    in sigma). Inside the window the rule's N against dense FT; what the window throws away; the cap's defect."""
    print("\nbandwidth x length, window and cap on the job's definition of the band")
    for dlam in (0.002, 0.010, 0.030, 0.100, 0.200):
        half = 0.5 * dlam
        dsig = 1.0 / (R.LAM0_UM - half) - 1.0 / (R.LAM0_UM + half)
        ss = dsig / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        sig0 = 1.0 / R.LAM0_UM
        dfwhm = (4.0 * math.log(2.0) / math.pi) / dsig
        for l_mm in (0.1, 2.0, 10.0, 50.0):
            l_um = l_mm * 1e3
            sig = np.linspace(sig0 - 4.5 * ss, sig0 + 4.5 * ss, 20001)
            if 1.0 / sig[-1] < 0.31 or 1.0 / sig[0] > 2.5:
                print(f"  dlam {dlam * 1e3:4.0f} nm L {l_mm:5.1f}: band leaves the glass's range, skipped")
                continue
            c = float(R.glass_group(np.array([sig0]), l_um)[0])
            g = R.glass_group(sig, l_um) - c
            sp = float(np.abs(g).max())
            win = sp + 6.0 * dfwhm
            cap = 2.0 * sp + 6.0 * dfwhm

            def opl(s, l_um=l_um, c=c):
                return (R.n_bk7(1.0 / s) - 1.0) * l_um - c

            x_in = np.linspace(-win, win, 801)
            x_out = np.concatenate([np.linspace(-1.5 * win, -win, 200), np.linspace(win, 1.5 * win, 200)])
            sig_d = np.linspace(max(sig0 - 12.0 * ss, 1.0 / 2.5), min(sig0 + 12.0 * ss, 1.0 / 0.31), DENSE)
            w_d = R.s_sigma(sig_d, R.LAM0_UM, dlam)
            w_d = w_d / w_d.sum()
            phase = np.exp(-2j * np.pi * sig_d * opl(sig_d))

            def dense(x, sig_d=sig_d, w_d=w_d, phase=phase):
                return np.exp(2j * np.pi * np.outer(x, sig_d)) @ (w_d * phase)

            ref_in = np.abs(dense(x_in))
            ref_out = np.abs(dense(x_out))

            def nodes(n, ss=ss, sig0=sig0, dlam=dlam):
                s = np.linspace(sig0 - 4.5 * ss, sig0 + 4.5 * ss, n)
                w = R.s_sigma(s, R.LAM0_UM, dlam)
                w[0] *= 0.5
                w[-1] *= 0.5
                return s, w / w.sum()

            n_cap = math.ceil(9.0 * ss * (cap + 3.0 * dfwhm)) + 1
            s, w = nodes(n_cap)
            got = np.abs(np.exp(2j * np.pi * np.outer(x_in, s)) @ (w * np.exp(-2j * np.pi * s * opl(s))))
            err = float(np.abs(got - ref_in).max())
            n_def = math.ceil(9.0 * ss * (win + 3.0 * dfwhm)) + 1
            s, w = nodes(n_def)
            got = np.abs(np.exp(2j * np.pi * np.outer(x_in, s)) @ (w * np.exp(-2j * np.pi * s * opl(s))))
            err_def = float(np.abs(got - ref_in).max())
            print(
                f"  dlam {dlam * 1e3:4.0f} nm L {l_mm:5.1f}: spread {sp:9.2f} window {win:9.2f} cap N {n_cap:5d} err"
                f" {err:.1e}"
                f" | true V past the window {ref_out.max():.1e} | spread + 6D N {n_def:5d} err {err_def:.2e}"
            )


def job_band(dlam: float = 0.03) -> tuple[float, float, float]:
    """sigma0, s_sigma, Delta_FWHM as the job's Band defines them: the half-power points in sigma."""
    half = 0.5 * dlam
    dsig = 1.0 / (R.LAM0_UM - half) - 1.0 / (R.LAM0_UM + half)
    return 1.0 / R.LAM0_UM, dsig / (2.0 * math.sqrt(2.0 * math.log(2.0))), (4.0 * math.log(2.0) / math.pi) / dsig


def caps() -> None:
    """L = 10 at alpha = 0, one OPD per frame: |gamma| with the rule's N, the cap's N, against dense, window on and"
    " off."""
    print("\nL = 10, cap controls (alpha 0): V at offset x from the plan's table peak, with and without the window")
    sig0, ss, dfwhm = job_band()
    l_um = 10e3
    sig = np.linspace(sig0 - 4.5 * ss, sig0 + 4.5 * ss, 20001)
    table_peak = (1.54926 - 1.0) * l_um
    c = float(R.glass_group(np.array([sig0]), l_um)[0])
    g = R.glass_group(sig, l_um) - table_peak
    d_g = c - table_peak
    sp = float(np.abs(g - d_g).max())
    win = sp + 6.0 * dfwhm
    cap = 2.0 * sp + 6.0 * dfwhm
    print(
        f"  D_g at sigma0 {d_g:.4f} spread {sp:.3f} window {win:.3f} cap {cap:.3f}; plan's table peak {table_peak:.1f}"
    )
    n_rule = math.ceil(9.0 * ss * (cap + 3.0 * dfwhm)) + 1
    n_cap = math.ceil(9.0 * ss * (win + 3.0 * dfwhm)) + 1

    def opl(s):
        return (R.n_bk7(1.0 / s) - 1.0) * l_um - table_peak

    sig_d, w_d = R.dense_sigma(n=DENSE)
    w_d = w_d / w_d.sum()
    phase_d = np.exp(-2j * np.pi * sig_d * opl(sig_d))

    def nodes(n):
        s = np.linspace(sig0 - 4.5 * ss, sig0 + 4.5 * ss, n)
        w = R.s_sigma(s)
        w[0] *= 0.5
        w[-1] *= 0.5
        return s, w / w.sum()

    for x in (-240.0, -213.0, -180.0, -160.0, -150.0, -145.0, -121.0, -100.0, 0.0):
        dense = abs(complex(np.exp(2j * np.pi * x * sig_d) @ (w_d * phase_d)))
        row = []
        for n in (n_rule, n_cap):
            s, w = nodes(n)
            v = abs(complex(np.exp(2j * np.pi * x * s) @ (w * np.exp(-2j * np.pi * s * opl(s)))))
            use = abs(v - dense) / (0.02 * max(dense, 0.2))
            row.append(f"N {n:3d}: V {v:.4f} use {use:7.2f}")
        inside = abs(x - d_g) <= win
        print(f"  x {x:7.1f}: dense {dense:.2e} inside window {inside} | " + " | ".join(row))


def forbidden() -> None:
    """Plan 654, F7, F15: the forbidden quadratures, own Gauss-Hermite on the wavelength Gaussian, the dense FWHM. The
    quantile samples come from v1.1's sample_spectrum (`optray` is the thing measured there, the sum is own)."""
    print("\nforbidden quadratures")
    sig0, ss, dfwhm = job_band()
    d = np.linspace(4.0, 4.3, 3001)
    g = np.abs(R.gamma_dense(d, n=2**13))
    half = float(d[int(np.argmin(np.abs(g - 0.5)))])
    print(
        f"  dense half width {half:.4f} um, FWHM {2.0 * half:.4f}; closed form first order 8.2635, half-power points"
        f" {dfwhm:.4f}"
    )
    start = 3.0 * dfwhm
    scan = np.arange(start, 200.0, 0.02)
    s_lam = R.DLAM_UM / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    for n in (9, 15, 21, 51):
        x, w = np.polynomial.hermite.hermgauss(n)
        w = w / math.sqrt(math.pi)
        lam = R.LAM0_UM + math.sqrt(2.0) * s_lam * x
        v = np.abs(np.exp(-2j * np.pi * np.outer(scan, 1.0 / lam)) @ w)
        print(
            f"  Gauss-Hermite in lambda N {n:2d}: largest |gamma| past 3 DFWHM {v.max():.3f} at"
            f" {scan[int(np.argmax(v))]:.2f} um"
        )
    from optray.contracts.source_imaging_types import Spectrum
    from optray.sources.led import sample_spectrum

    wl, w = sample_spectrum(Spectrum(R.LAM0_UM, R.DLAM_UM, 9))
    print(
        f"  quantile n = 9: |gamma| at {half:.3f} um {abs(complex(np.exp(-2j * np.pi * half / wl) @ w)):.4f}, dense"
        " 0.5000"
    )


def _lane_detail(name: str, branch: str) -> dict:
    """A lane's detail file: from the tree once merged, from its branch before that."""
    path = Path(__file__).resolve().parents[1] / "results" / f"{name}.detail.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    text = subprocess.run(
        ["git", "show", f"{branch}:scripts/bench_p0/results/{name}.detail.json"], capture_output=True, check=True
    ).stdout
    return json.loads(text.decode("utf-8"))


def scans() -> None:
    """The stored scan of S-T (41 OPD points through the job) against own dense |gamma|, point by point, and its"
    " FWHM."""
    print("\nS-T's OPD scan, job values from the lane's detail file against own dense |gamma|")
    detail = _lane_detail("E2.S-T", "lane/p0-e2-st")
    scan = next(r for r in detail["scans"] if r["kind"] == "s_t_envelope")
    opd = np.array(scan["opd_um"])
    v = np.array(scan["v"])
    ref = np.abs(R.gamma_dense(opd, n=2**14))
    use = np.abs(v - ref) / (0.02 * np.maximum(ref, 0.2))
    print(
        f"  {opd.size} points, {opd.min():.2f} .. {opd.max():.2f} um: largest |V - ref| {np.abs(v - ref).max():.2e},"
        f" usage {use.max():.4f}"
    )
    d = np.linspace(4.1, 4.16, 601)
    half = float(d[int(np.argmin(np.abs(np.abs(R.gamma_dense(d, n=2**14)) - 0.5)))])
    print(
        f"  FWHM stored {scan['fwhm_um']:.5f} um, own dense {2.0 * half:.5f} um, deviation"
        f" {abs(scan['fwhm_um'] - 2.0 * half) / (2.0 * half):.2e}"
    )


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "scans"):
        scans()
    if which in ("all", "forbidden"):
        forbidden()
    if which in ("all", "table"):
        rule_table()
    if which in ("all", "frame"):
        frame_66()
    if which in ("all", "glass"):
        glass()
    if which in ("all", "bands"):
        bands()
    if which in ("all", "caps"):
        caps()


if __name__ == "__main__":
    main()
