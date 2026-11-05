"""Verifier p0-v-time: intensity gates and the demodulation estimator, own data first (plan 6.3, 664; E2.S-T notes).

Sections:
  alias    own maps with an own trapezoid at the lane's planted N: V and |gamma| at 49 um, usage per intensity gate
  demod    own demodulation (written here) on own exact intensity: the estimator's bias at widths 0.2, 0.3, 0.4 and the
           first-order formula for it; `metrics.demodulate` on the same data as what is tested
  transfer what the same-estimator comparison passes: planted V bumps of width s against the filter's sigma_x, planted
           phase errors, carrier errors, against the direct per-pixel V and against I rel L2
  plants   defects planted in the running job by monkeypatch, none of them in the driver's own controls, read through
           `e2_samples.score`: the spectrum's Jacobian, centre, width, a narrow band, the estimator, a carrier wrong by
           little
  rerun    the lane's final rows again on this tree
  sd       S-D at alpha 0: the job frame by frame against own |gamma|; plants: window, OPL fit, the plate's GVD

Re-run: uv run python scripts/bench_p0/verify/p0-v-time_gates.py alias demod transfer plants rerun sd
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import numpy as np  # noqa: E402

GATES = (0.1, 1e-2, 1e-3, 5e-4, 1e-4, 1e-5, 1e-6, 1e-8)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


W = None
R = None


def trapezoid(n: int):
    """The rule's band as the job's Band reads it (exact half-power points), n nodes; own code."""
    half = 0.5 * R.DLAM_UM
    dsig = 1.0 / (R.LAM0_UM - half) - 1.0 / (R.LAM0_UM + half)
    ss = dsig / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    sig0 = 1.0 / R.LAM0_UM
    sig = np.linspace(sig0 - 4.5 * ss, sig0 + 4.5 * ss, n)
    w = R.s_sigma(sig)
    w[0] *= 0.5
    w[-1] *= 0.5
    return sig, w / w.sum()


def line(rows) -> str:
    return "  ".join(f"{r['frac']:.0e}:{r['usage']:.3g}" for r in rows)


def alias() -> None:
    print("own maps (gauss field: the reference's model), own trapezoid N, against own dense")
    for alpha, off, n_list, win in (
        (2.0, 33.0, (21, 32), True),
        (2.0, 6.0, (14, 16, 18, 26), False),
        (2.0, 0.0, (12, 22), False),
        (2.0, 23.9, (21, 32), False),
    ):
        frame = W.Frame(alpha, off)
        dense = W.own_maps(frame, 512, "gauss")
        for n in n_list:
            m = W.own_maps(frame, 512, "gauss", sigmas=trapezoid(n))
            mutual = np.where(np.abs(m.opd_um) <= 49.54, m.mutual, 0.0) if win else m.mutual
            total = m.ia + m.ib
            v = 2.0 * np.abs(mutual) / total
            rows = W.usage_table(v, dense.v_map, dense.intensity, GATES)
            k = int(np.argmax(np.where(np.abs(dense.opd_um - 49.0) < 0.05, dense.intensity, -1.0)))
            gamma = np.abs(mutual) / np.sqrt(m.ia * m.ib)
            print(
                f"  alpha {alpha} offset {off} N {n} window {win}: {line(rows)};"
                f" at OPD 49 brightest: V {v.flat[k]:.3f} |gamma| {gamma.flat[k]:.3f} I/peak"
                f" {dense.intensity.flat[k] / dense.intensity.max():.2e}"
            )


def ladder() -> None:
    """N from the rule downward on own analytic beams (no FFT, under 20 s): usage per gate against own dense |gamma|."""
    print("own ladder: Gaussian beams, own trapezoid; usage at I >= 10 %, 1e-3, 1e-4 and the lowest N each gate takes")
    w_mm = W.THETA * W.F_MM
    for alpha, off, n_rule in ((1.0, 0.0, 17), (2.0, 0.0, 22), (2.0, 6.0, 26)):
        frame = W.Frame(alpha, off)
        pa, pb, _ = W.unfolded(frame, 512)
        ia = 0.25 * np.exp(-2.0 * (pa[..., 0] ** 2 + pa[..., 1] ** 2) / w_mm**2)
        ib = 0.25 * np.exp(-2.0 * (pb[..., 0] ** 2 + pb[..., 1] ** 2) / w_mm**2)
        d_row = ((pa[..., 2] - pb[..., 2]) * 1e3)[:, 256]
        g_dense = R.gamma_dense(d_row, n=2**14)[:, None]
        amp = 2.0 * np.sqrt(ia * ib) / (ia + ib)
        v_ref = amp * np.abs(g_dense)
        i_ref = ia + ib + 2.0 * np.sqrt(ia * ib) * g_dense.real
        rows = []
        for n in range(n_rule, 5, -1):
            sig, w = trapezoid(n)
            g = (np.exp(-2j * np.pi * np.outer(d_row, sig)) @ w)[:, None]
            use = np.abs(amp * np.abs(g) - v_ref) / (0.02 * np.maximum(v_ref, 0.2))
            rows.append((n, [float(use[i_ref >= f * i_ref.max()].max()) for f in (0.1, 1e-3, 1e-4)]))
        low = []
        for k in range(3):
            lowest = None
            for n, uses in rows:
                if uses[k] > 1.0:
                    break
                lowest = n
            low.append(lowest)
        text = " ".join(f"{n}:{u[0]:.2f}/{u[1]:.2f}/{u[2]:.2f}" for n, u in rows)
        print(f"  alpha {alpha} offset {off}: lowest N at 10 %, 1e-3, 1e-4: {low}; N:usages {text}")
    print(
        "the share of the I >= 10 % pixels the window blanks, alpha 2, by the chief's group OPD (d_g, the lane's key)"
    )
    window = 6.0 * (4.0 * math.log(2.0) / math.pi) / (1.0 / (R.LAM0_UM - 0.015) - 1.0 / (R.LAM0_UM + 0.015))
    for off in (0.0, 3.0, 6.0, 12.0, 18.0, 23.9, 28.0, 33.0, 40.0, 50.0, 75.0, 150.0, 413.0):
        frame = W.Frame(2.0, off)
        pa, pb, _ = W.unfolded(frame, 512)
        ia = 0.25 * np.exp(-2.0 * (pa[..., 0] ** 2 + pa[..., 1] ** 2) / w_mm**2)
        ib = 0.25 * np.exp(-2.0 * (pb[..., 0] ** 2 + pb[..., 1] ** 2) / w_mm**2)
        d = (pa[..., 2] - pb[..., 2]) * 1e3
        g = R.gamma_dense(d[:, 256], n=2**13)[:, None]
        intensity = ia + ib + 2.0 * np.sqrt(ia * ib) * g.real
        lit = intensity >= 0.1 * intensity.max()
        print(
            f"  offset {off:5.1f} (d_g {2.0 * off + 1.2:6.1f} um):"
            f" {np.count_nonzero(np.abs(d[lit]) > window) / lit.sum():.0%} of {lit.sum()} pixels"
        )


def own_demod(image, background, d_mm, carrier, width):
    """Gaussian low-pass of sigma width*|f| around the carrier; the DC lobe removed with the background. Own code."""
    ny, nx = image.shape
    axis = (np.arange(nx) - nx // 2) * d_mm
    xx, yy = np.meshgrid(axis, axis)
    fx, fy = carrier
    f = math.hypot(fx, fy)
    fxs = np.fft.fftfreq(nx, d_mm)[None, :]
    fys = np.fft.fftfreq(ny, d_mm)[:, None]
    lp = np.exp(-0.5 * (fxs**2 + fys**2) / (width * f) ** 2)
    c = np.fft.ifft2(np.fft.fft2((image - background) * np.exp(-2j * np.pi * (fx * xx + fy * yy))) * lp)
    b = np.fft.ifft2(np.fft.fft2(background) * lp).real
    return 2.0 * np.abs(c) / np.where(np.abs(b) > 1e-12 * np.abs(b).max(), b, np.inf)


def carrier_of(frame: W.Frame, n: int):
    """The exact carrier: OPD slope along the detector's rows, cycles/mm at sigma0 (tilt only along v)."""
    d = W.opd_um(frame, n)
    pitch = 2.0 * frame.det_half_mm / n
    slope = (d[n // 2 + 1, n // 2] - d[n // 2 - 1, n // 2]) / (2.0 * pitch)  # um per mm along the row index
    return (0.0, abs(slope) / R.LAM0_UM)


def demod() -> None:
    from proto import metrics as mt

    print("the estimator on own exact gauss data; usage at I >= gate, own demod | metrics.demodulate")
    print("first order: V_d - V = sigma_x^2 [d(ln b)/dv dV/dv + V''/2], sigma_x = 1/(2 pi width f)")
    peak = (R.n_bk7(R.LAM0_UM) - R.LAM0_UM * R.dn_dlam(R.LAM0_UM) - 1.0) * 1e3
    for alpha, off, l_mm in (
        (0.25, 0.0, 0.0),
        (0.5, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (2.0, 0.0, 0.0),
        (2.0, 6.0, 0.0),
        (2.0, 0.5 * peak * 1.0, 1.0),
        (2.0, 0.5 * peak * 2.0, 2.0),
        (2.0, 0.5 * peak * 10.0, 10.0),
    ):
        frame = W.Frame(alpha, off, l_mm)
        n = 512
        d_mm = 2.0 * frame.det_half_mm / n
        m = W.own_maps(frame, n, "gauss")
        background = m.ia + m.ib
        image = m.intensity
        carrier = carrier_of(frame, n)
        for width in (0.2, 0.3, 0.4, 0.8):
            mine = own_demod(image, background, d_mm, carrier, width)
            theirs = mt.demodulate(image, d_mm, d_mm, carrier, background, relative_width=width).v_map
            f = math.hypot(*carrier)
            sx = 1.0 / (2.0 * math.pi * width * f)
            v = m.v_map
            dv = np.gradient(v, d_mm, axis=0)
            ddv = np.gradient(dv, d_mm, axis=0)
            dlnb = np.gradient(np.log(np.maximum(background, 1e-300)), d_mm, axis=0)
            predicted = sx * sx * (dlnb * dv + 0.5 * ddv)
            lit = image >= 0.1 * image.max()
            use_mine = np.abs(mine - v) / (0.02 * np.maximum(v, 0.2))
            use_theirs = np.abs(theirs - v) / (0.02 * np.maximum(v, 0.2))
            use_first = np.abs(predicted) / (0.02 * np.maximum(v, 0.2))
            k = int(np.argmax(np.where(lit, use_mine, -1.0)))
            print(
                f"  alpha {alpha} offset {off:.1f} L {l_mm} width {width}: sigma_x {sx:.3f} mm;"
                f" own {use_mine.flat[k]:.3f} metrics {float(use_theirs[lit].max()):.3f} first order"
                f" {float(use_first[lit].max()):.3f};"
                f" worst pixel V {v.flat[k]:.3f}, V_d {mine.flat[k]:.3f}, OPD {m.opd_um.flat[k]:.2f}"
            )
    print("the spacing criterion on own exact data: fringe_period against lam0 / (2 sin alpha), the driver's reference")
    print("the local carrier of a skewed spectrum moves with the OPD, so a frame off centre has a spacing of its own")
    for alpha, off in (
        (2.0, 0.0),
        (2.0, 3.0),
        (2.0, 6.0),
        (2.0, 7.0),
        (2.0, 8.0),
        (2.0, 9.0),
        (1.0, 3.0),
        (1.0, 5.0),
        (1.0, 6.0),
        (1.0, 7.0),
        (0.5, 2.0),
        (0.5, 4.0),
    ):
        frame = W.Frame(alpha, off)
        n = 256
        d_mm = 2.0 * frame.det_half_mm / n
        m = W.own_maps(frame, n, "gauss")
        background = m.ia + m.ib
        lit_v = float(m.v_map[background >= 0.1 * background.max()].max())
        reference = R.LAM0_UM / (2.0 * math.sin(alpha * 1e-3))
        try:
            est = mt.fringe_period(m.intensity, d_mm, d_mm, background)
            print(
                f"  alpha {alpha} offset {off}: V on lit pixels up to {lit_v:.3f} (driver's test needs 0.2); period"
                f" {est.period_um:.3f} vs"
                f" {reference:.3f} um, deviation {abs(est.period_um - reference) / reference:.4f} ({est.method})"
            )
        except mt.FringeNotFound as ex:
            print(f"  alpha {alpha} offset {off}: V on lit pixels up to {lit_v:.3f}; no fringe found: {ex}")


def transfer() -> None:
    print(
        "planted on own exact maps, alpha 2, offset 6: job = exact with M changed. Gate = own demod job vs own demod"
        " exact"
    )
    print("direct = per-pixel V from M against exact (64 stride and all pixels); I = rel L2 of the intensity")
    frame = W.Frame(2.0, 6.0)
    n = 512
    d_mm = 2.0 * frame.det_half_mm / n
    m = W.own_maps(frame, n, "gauss")
    axis = (np.arange(n) - n // 2) * d_mm
    v_axis = axis[:, None]
    background = m.ia + m.ib
    carrier = carrier_of(frame, n)
    exact = own_demod(m.intensity, background, d_mm, carrier, 0.2)
    lit = m.intensity >= 0.1 * m.intensity.max()
    tol = 0.02 * np.maximum(m.v_map, 0.2)
    tol_gate = 0.02 * np.maximum(exact, 0.2)
    f = math.hypot(*carrier)
    sx = 1.0 / (2.0 * math.pi * 0.2 * f)
    print(f"  carrier {f:.3f}/mm, sigma_x {sx:.3f} mm, lit |v| <= about 2.1 mm")

    def report(name: str, mutual: np.ndarray) -> None:
        image = background + 2.0 * mutual.real
        v = 2.0 * np.abs(mutual) / background
        gate = float((np.abs(own_demod(image, background, d_mm, carrier, 0.2) - exact) / tol_gate)[lit].max())
        direct = float((np.abs(v - m.v_map) / tol)[lit].max())
        stride = float((np.abs(v - m.v_map) / tol)[::8, ::8][lit[::8, ::8]].max())
        rel = float(np.linalg.norm(image - m.intensity) / np.linalg.norm(m.intensity))
        print(f"    {name:44s} gate {gate:7.3f}  direct {direct:7.3f}  64-grid {stride:7.3f}  I rel L2 {rel:.2e}")

    print("  V bump: M * (1 - eps exp(-(v - v0)^2 / 2 s^2)), v0 = 1 mm, eps = 5 %")
    for s in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        report(f"s = {s} mm", m.mutual * (1.0 - 0.05 * np.exp(-((v_axis - 1.0) ** 2) / (2.0 * s * s))))
    print("  phase error, |M| kept")
    for name, phase in (
        ("quadratic 0.5 rad at v = 2 mm", 0.5 * (v_axis / 2.0) ** 2),
        ("quadratic 2 rad at v = 2 mm", 2.0 * (v_axis / 2.0) ** 2),
        ("ripple 0.5 rad, period 1 mm", 0.5 * np.sin(2.0 * np.pi * v_axis / 1.0)),
        ("ripple 0.5 rad, period 0.2 mm", 0.5 * np.sin(2.0 * np.pi * v_axis / 0.2)),
        ("carrier +0.5 % (linear phase)", 2.0 * np.pi * 0.005 * f * v_axis),
        ("carrier +0.1 % (linear phase)", 2.0 * np.pi * 0.001 * f * v_axis),
        ("piston 0.5 rad", np.full((n, 1), 0.5)),
    ):
        report(name, m.mutual * np.exp(1j * phase))
    print("  a smooth scale of the term")
    for eps in (0.01, 0.02, 0.05):
        report(f"M * (1 - {eps})", m.mutual * (1.0 - eps))
    print("  frame-level mistakes")
    report("OPD +0.2 um", m.mutual * np.exp(-2j * np.pi * (1.0 / R.LAM0_UM) * 0.2))
    planted = W.own_maps(W.Frame(2.0, 6.05), n, "gauss", sigmas=W.sigma_nodes(frame, n))
    report("M1 0.05 um off, group delay and all", planted.mutual)
    planted = W.own_maps(W.Frame(2.0, 6.5), n, "gauss", sigmas=W.sigma_nodes(frame, n))
    report("M1 0.5 um off, group delay and all", planted.mutual)


def plants() -> None:
    import e2_samples as e2
    from proto import sampling
    from proto.fringe_job import JobConfig, plan_job, run_job, run_scene
    from proto.sampling import Band

    from tests.data import bench_scenes as bs

    brute = frozenset({"L2", "L4"})
    point = frozenset({"L1", "L2", "L3", "L4"})
    density0 = Band.density
    half_s = sampling.BAND_HALF_WIDTH_S

    def no_jacobian(self, sigma):
        return density0(self, sigma) / (1.0 / np.asarray(sigma, dtype=np.float64)) ** 2

    def shifted(nm):
        def f(self, sigma):
            lam = 1.0 / np.asarray(sigma, dtype=np.float64)
            s_lam = self.fwhm_um / sampling.FWHM_PER_SIGMA
            return np.exp(-0.5 * ((lam - self.center_um - nm * 1e-3) / s_lam) ** 2) * lam * lam

        return f

    def wider(factor):
        def f(self, sigma):
            lam = 1.0 / np.asarray(sigma, dtype=np.float64)
            s_lam = factor * self.fwhm_um / sampling.FWHM_PER_SIGMA
            return np.exp(-0.5 * ((lam - self.center_um) / s_lam) ** 2) * lam * lam

        return f

    frames = [(0.5, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 6.0)]
    plantings = [
        ("none (the correct job)", None, None),
        ("spectrum without the lam^2 Jacobian", no_jacobian, None),
        ("spectrum centre +1 nm in the weights", shifted(1.0), None),
        ("spectrum centre +3 nm in the weights", shifted(3.0), None),
        ("spectrum FWHM +3 %", wider(1.03), None),
        ("spectrum FWHM +10 %", wider(1.10), None),
        ("band cut to +-3 s_sigma", None, 3.0),
        ("band cut to +-2 s_sigma", None, 2.0),
    ]
    print("job with a planted defect, through e2_samples.score; gates: V 10 %, V 1e-3, I rel L2, demod same estimator")
    for name, density, cut in plantings:
        for alpha, off in frames:
            scene = bs.s_t(alpha, off)
            reference = e2.reference_maps(scene)
            Band.density = density0 if density is None else density
            sampling.BAND_HALF_WIDTH_S = half_s if cut is None else cut
            try:
                result = run_scene(scene, JobConfig(field_n=128, det_n=512, levels=brute, surface_model="straight"))
                s = e2.score(result, scene, reference)
            finally:
                Band.density = density0
                sampling.BAND_HALF_WIDTH_S = half_s
            print(
                f"  {name:38s} alpha {alpha} offset {off}: N {result.n_sigma:3d} V10% {s['v_pixel_usage']:7.3f} V1e-3"
                f" {s['v_pixel_usage_dim']:7.3f}"
                f" Irel {s['i_rel_l2_ref']:.2e} demod {s.get('v_demod_usage', float('nan')):7.3f}"
                f" spacing {s.get('fringe_period_dev', float('nan')):.2e}"
            )
    # The planted N of the lane, and the steps around it, through the driver's score.
    print("fixed N at alpha 2, offset 6 through the driver's score (rule N 26)")
    scene = bs.s_t(2.0, 6.0)
    reference = e2.reference_maps(scene)
    for n in (26, 18, 17, 16, 15, 14, 13):
        result = run_scene(scene, JobConfig(field_n=128, det_n=512, levels=brute, surface_model="straight", n_sigma=n))
        s = e2.score(result, scene, reference)
        print(
            f"  N {n}: V10% {s['v_pixel_usage']:.3f} V1e-3 {s['v_pixel_usage_dim']:.3f} Irel {s['i_rel_l2_ref']:.2e}"
            f" demod same-estimator {s.get('v_demod_usage', float('nan')):.3f} abs"
            f" {s.get('v_demod_abs_usage', float('nan')):.3f}"
            f" bias {s.get('v_demod_bias_usage', float('nan')):.3f}"
        )
    # A defect in the estimator itself: both sides of the same-estimator gate carry it.
    from proto import metrics as mt

    original = mt.Demodulated.v_map
    print("the estimator planted: v_map scaled, through the driver's score at alpha 1 and 2")
    for factor in (1.0, 0.9, 1.1, 1.3):
        mt.Demodulated.v_map = property(lambda self, f=factor, g=original: f * g.fget(self))
        try:
            for alpha, off in ((1.0, 0.0), (2.0, 6.0)):
                scene = bs.s_t(alpha, off)
                result = run_scene(scene, JobConfig(field_n=128, det_n=512, levels=brute, surface_model="straight"))
                s = e2.score(result, scene, e2.reference_maps(scene))
                print(
                    f"  v_map x {factor}, alpha {alpha} offset {off}: same-estimator {s['v_demod_usage']:.3f}"
                    f" abs {s['v_demod_abs_usage']:.3f} bias {s['v_demod_bias_usage']:.3f}"
                )
        finally:
            mt.Demodulated.v_map = original
    # A wrong carrier in L3: the table's sigma0 and the carrier disagree; V cannot see it.
    print("L3 with a carrier wrong by a little: Gamma's envelope right, carrier exp(-i2pi sigma0 (1 + e) Delta)")
    for eps in (0.0, 2e-4, 1e-3, 3e-3, 1e-2):
        for alpha, off in ((2.0, 0.0), (2.0, 6.0)):
            scene = bs.s_t(alpha, off)
            reference = e2.reference_maps(scene)
            plan = plan_job(scene, JobConfig(field_n=128, det_n=512, levels=point, n_env=1, surface_model="straight"))
            real = plan.band
            from proto import compose as cmp

            call0 = cmp.CarrierFreeLUT.__call__

            def call(self, delta_um, e=eps, call0=call0):
                d = np.asarray(delta_um, dtype=np.float64)
                return call0(self, d) * np.exp(-2j * np.pi * self.sigma0 * e * d)

            cmp.CarrierFreeLUT.__call__ = call
            try:
                result = run_job(plan)
                s = e2.score(result, scene, reference)
            finally:
                cmp.CarrierFreeLUT.__call__ = call0
            _ = real
            print(
                f"  e {eps:.1e} alpha {alpha} offset {off}: V10% {s['v_pixel_usage']:.3f} V1e-3"
                f" {s['v_pixel_usage_dim']:.3f}"
                f" Irel {s['i_rel_l2_ref']:.2e} demod {s.get('v_demod_usage', float('nan')):.3f}"
                f" spacing {s.get('fringe_period_dev', float('nan')):.2e}"
            )


def rerun() -> None:
    """The lane's final rows run again on this tree: every S-T case at its final combination, through score.
    Lane values from results/E2.S-T.json of lane/p0-e2-st (b479d3f), before the same-estimator gate."""
    import e2_samples as e2
    from proto.fringe_job import JobConfig, run_scene

    from tests.data import bench_scenes as bs

    point = frozenset({"L1", "L2", "L3", "L4"})
    lane = {
        (0.0, 0.0): (2.341e-4, 6.350e-3),
        (0.25, 0.0): (4.894e-4, 4.069e-3),
        (0.5, 0.0): (8.210e-4, 4.344e-3),
        (1.0, 0.0): (1.232e-3, 5.330e-3),
        (2.0, 0.0): (1.254e-3, 8.360e-3),
        (2.0, 33.0): (2.169e-4, 6.003e-8),
        (2.0, 6.0): (1.405e-3, 2.627e-2),
    }
    print("final rows again: own run (lane) for I rel L2 and V usage at 10 %")
    for (alpha, off), (rel, use) in lane.items():
        scene = bs.s_t(alpha, off)
        config = JobConfig(field_n=128, det_n=256, levels=point, n_env=1, surface_model="straight")
        result = run_scene(scene, config)
        s = e2.score(result, scene, e2.reference_maps(scene))
        print(
            f"  alpha {alpha} offset {off}: N {result.n_sigma} det {result.det.nx} I rel L2 {s['i_rel_l2_ref']:.3e}"
            f" ({rel:.3e})"
            f" V usage {s['v_pixel_usage']:.3e} ({use:.3e}); usage at 1e-3 {s['v_pixel_usage_dim']:.3f};"
            f" spacing dev {s.get('fringe_period_dev', float('nan')):.2e} same-estimator"
            f" {s.get('v_demod_usage', float('nan')):.3f}"
            f" abs {s.get('v_demod_abs_usage', float('nan')):.3f} bias {s.get('v_demod_bias_usage', float('nan')):.3f}"
        )
    print(
        "the straddling frame 66 +- 24 um on every pixel: largest V per gate (lane: rule 5.0e-6 at 1e-4, 1.9e-4 at"
        " 1e-8)"
    )
    scene = bs.s_t(2.0, 33.0)
    frame = W.Frame(2.0, 33.0)
    i_ref = W.own_maps(frame, 512, "gauss").intensity
    for name, change in (("rule", {}), ("fixed N 21", {"n_sigma": 21})):
        config = JobConfig(field_n=128, det_n=512, levels=frozenset({"L2", "L4"}), surface_model="straight", **change)
        result = run_scene(scene, config)
        ia, ib = result.arm_intensity
        m = result.mutual[(0, 1)]
        v = 2.0 * np.abs(m) / (ia + ib)
        kept = m != 0.0
        rows = []
        for frac in (0.1, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10):
            lit = i_ref >= frac * i_ref.max()
            rows.append(f"{frac:.0e}: V {v[lit].max():.2e} kept {int(np.count_nonzero(kept[lit]))}/{int(lit.sum())}")
        print(f"  {name}: N {result.n_sigma}: " + "; ".join(rows))
    print(
        "S-D off the peak, alpha 2, through the driver's score: the fringes there have the carrier of sigma*(x), not"
        " sigma0"
    )
    config = JobConfig(field_n=128, det_n=512, levels=point, n_env=1, l3_rule=True, surface_model="straight")
    for l_mm, x in ((10.0, 0.0), (10.0, 15.0), (10.0, -15.0), (10.0, 30.0), (10.0, -30.0), (5.0, 15.0), (2.0, 5.0)):
        scene = bs.s_d(l_mm, 2.0, x)
        result = run_scene(scene, config)
        s = e2.score(result, scene, e2.reference_maps(scene))
        print(
            f"  L {l_mm} x {x}: N {result.n_sigma} V10% {s['v_pixel_usage']:.3f} V1e-3 {s['v_pixel_usage_dim']:.3f}"
            f" Irel {s['i_rel_l2_ref']:.2e}"
            f" lit V up to {s['v_pixel_lit_max']:.3f} spacing dev {s.get('fringe_period_dev', float('nan')):.4f}"
            f" same-estimator {s.get('v_demod_usage', float('nan')):.3f}"
        )


def single() -> None:
    """The lane sets the straddling frame's V at dim pixels down to single-precision fields. Own route in double and in
    single precision, the rule's N, the window on: largest V per gate on the kept pixels."""
    frame = W.Frame(2.0, 33.0)
    sigmas = trapezoid(32)
    for n_field_note, flag in (("double", False), ("single", True)):
        m = W.own_maps(frame, 256, "sphere", sigmas=sigmas, single=flag)
        total = m.ia + m.ib
        keep = np.abs(m.opd_um) <= 49.54
        v = np.where(keep, 2.0 * np.abs(m.mutual) / np.where(total > 0.0, total, np.inf), 0.0)
        rows = []
        for frac in (1e-4, 1e-6, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12):
            lit = m.intensity >= frac * m.intensity.max()
            rows.append(f"{frac:.0e}: {v[lit].max():.2e}")
        print(
            f"  {n_field_note}: "
            + "; ".join(rows)
            + " (lane, job: 1e-4 5.0e-06, 1e-8 1.9e-04, 1e-10 2.7e-03, 1e-11 3.2e-02)"
        )


def sd_scan() -> None:
    """S-D, alpha = 0: L1 + L3 under its rule, frame by frame across the window and past it, against own |gamma|,
    own Sellmeier, whole spectrum. Then plants: the spread halved (window and cap), a low-order OPL fit, one
    pass of the plate lost in OPL, the group index +1.5 % (the plan's Q8 defect, here at L = 2)."""
    from proto import accel, fringe_job
    from proto import metrics as mt
    from proto.fringe_job import JobConfig, plan_job, run_job, run_scene
    from proto.sampling import FrameDMax

    from tests.data import bench_scenes as bs

    point = frozenset({"L1", "L2", "L3", "L4"})
    config = JobConfig(field_n=64, det_n=64, levels=point, n_env=1, l3_rule=True, surface_model="straight")

    def own_gamma(l_mm: float, x: np.ndarray) -> np.ndarray:
        table_peak = (bs.NG_BK7_530 - 1.0) * l_mm * 1e3

        def opl(s):
            return (R.n_bk7(1.0 / s) - 1.0) * l_mm * 1e3 - table_peak

        return np.abs(R.gamma_dense(-x, opl_um=opl, n=2**14))

    print("job V at alpha 0 against own |gamma|: frames across the window")
    for l_mm, xs in (
        (2.0, (-90.0, -69.0, -50.0, -30.0, -15.0, -8.0, 0.0, 8.0, 15.0, 30.0, 50.0, 69.0, 90.0)),
        (
            10.0,
            (
                -240.0,
                -213.0,
                -160.0,
                -145.0,
                -120.0,
                -100.0,
                -80.0,
                -60.0,
                -30.0,
                0.0,
                30.0,
                60.0,
                80.0,
                100.0,
                120.0,
                145.0,
                160.0,
                213.0,
            ),
        ),
    ):
        x = np.array(xs)
        ref = own_gamma(l_mm, x)
        rows = []
        for xi, r in zip(xs, ref, strict=True):
            result = run_scene(bs.s_d(l_mm, 0.0, xi), config)
            ia, ib = result.arm_intensity
            v = mt.v_mutual(result.mutual[(0, 1)], ia, ib)
            rows.append(f"{xi:g}: N {result.n_sigma} V {v:.5f} ref {r:.5f} use {abs(v - r) / (0.02 * max(r, 0.2)):.3f}")
        print(f"  L {l_mm}: " + "; ".join(rows))

    print("plants, L = 10, alpha 0, same frames: largest usage over the frames, and where")
    xs = np.array(
        [
            -145.0,
            -120.0,
            -100.0,
            -90.0,
            -80.0,
            -60.0,
            -30.0,
            -10.0,
            0.0,
            10.0,
            30.0,
            60.0,
            80.0,
            90.0,
            100.0,
            120.0,
            145.0,
        ]
    )
    ref = own_gamma(10.0, xs)

    def scan(name: str, build) -> None:
        worst = (0.0, 0.0, 0.0, 0.0)
        notes: dict[str, int] = {}
        n_used = set()
        for xi, r in zip(xs, ref, strict=True):
            result = build(bs.s_d(10.0, 0.0, float(xi)))
            ia, ib = result.arm_intensity
            v = mt.v_mutual(result.mutual[(0, 1)], ia, ib)
            use = abs(v - r) / (0.02 * max(r, 0.2))
            n_used.add(result.n_sigma)
            for k, c in result.warnings.items():
                notes[k] = notes.get(k, 0) + c
            if use > worst[0]:
                worst = (use, float(xi), v, float(r))
        print(
            f"  {name:36s}: worst usage {worst[0]:9.3f} at x {worst[1]:7.1f} (V {worst[2]:.4f}, ref {worst[3]:.4f});"
            f" N {min(n_used)}..{max(n_used)}; warnings {notes}"
        )

    scan("correct", lambda s: run_scene(s, config))

    frame0 = fringe_job.frame_d_max

    def halved(band, group, low, high, *, sigma=None):
        f = frame0(band, group, low, high, sigma=sigma)
        spread = 0.5 * f.d_spread_um
        window = spread + 6.0 * band.delta_fwhm_um
        return FrameDMax(min(f.raw_um, spread + window), f.raw_um, f.d_g_um, spread, window)

    def with_frame(s):
        fringe_job.frame_d_max = halved
        try:
            return run_scene(s, config)
        finally:
            fringe_job.frame_d_max = frame0

    scan("D_spread halved (window and cap)", with_frame)

    fit0 = accel.opl_fit

    def low_order(k):
        def run(s):
            from proto.sampling import fit_chebyshev_opl

            accel.opl_fit = lambda fn, band: fit_chebyshev_opl(fn, band.sigma_lo, band.sigma_hi, start=k, max_k=k)
            try:
                return run_scene(s, config)
            finally:
                accel.opl_fit = fit0

        return run

    for k in (2, 3, 4):
        scan(f"OPL fit of order K = {k}", low_order(k))

    def wrong_glass(extra):
        """The plate arm's OPL with `extra(sigma)` added, in um. The rules ran on the correct plate."""

        def run(s):
            plan = plan_job(s, config)
            fit = plan.arms[1].opl_fit
            real = type(fit).__call__

            class Wrong(type(fit)):
                def __call__(self, sigma):
                    return real(self, sigma) + extra(np.asarray(sigma, dtype=np.float64))

            plan.arms[1].opl_fit = Wrong(
                fit.sigma_lo, fit.sigma_hi, fit.coeffs, fit.k, fit.max_phase_err_rad, fit.converged, fit.n_evals
            )
            return run_job(plan)

        return run

    sig0 = 1.0 / R.LAM0_UM
    h = 1e-4
    slope = float((R.n_bk7(1.0 / (sig0 + h)) - R.n_bk7(1.0 / (sig0 - h))) / (2.0 * h))

    def dispersion(eps):
        """Scale what is left of n(sigma) past its linear part: the group delay at sigma0 stays, GVD moves by eps."""
        return lambda s: eps * (R.n_bk7(1.0 / s) - R.n_bk7(1.0 / sig0) - slope * (s - sig0)) * 1e4

    for eps in (0.01, 0.03, 0.1):
        scan(f"plate OPL: GVD off by {eps:.0%}", wrong_glass(dispersion(eps)))
    scan("plate OPL: group delay +1 um", wrong_glass(lambda s: (s - sig0) / sig0))
    scan("plate OPL: group delay +3 um", wrong_glass(lambda s: 3.0 * (s - sig0) / sig0))


def main() -> None:
    global W, R
    W = _load("p0-v-time_wave")
    R = W.R
    which = sys.argv[1:] or ["ladder", "alias", "demod", "transfer", "plants", "rerun", "sd"]
    if "ladder" in which:
        ladder()  # under 20 s
    if not set(which) - {"ladder"}:
        return
    with common.cpu_slots(1):
        if "alias" in which:
            alias()
        if "demod" in which:
            demod()
        if "transfer" in which:
            transfer()
        if "plants" in which:
            plants()
        if "rerun" in which:
            rerun()
        if "single" in which:
            single()
        if "sd" in which:
            sd_scan()


if __name__ == "__main__":
    main()
