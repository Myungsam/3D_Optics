"""Verifier p0-v-cyl, E1i part: v1.1 (the thing tested) against the references of ``p0-v-cyl_ref.py``.

Plan lines 55 (F38), 405 (E1i), 913 (Q12). From the worktree root, one or more sections::

    uv run python -u scripts/bench_p0/verify/p0-v-cyl_e1i.py <section> [<section> ...]

Sections: refcheck flat ghost strong chain axis default jump flip pose behind reach elliptic cf bits rod rodfine
filedefault catalogue rotated phase. Each prints its table; the run takes one CPU slot. ``src/`` is never changed; CF1
and CF2 are the lane's own ``e1_i_cyl45.counterfactual``, imported as the thing under test. ``p0-v-cyl.md`` cites the
section behind each number.
"""

from __future__ import annotations

import argparse
import importlib
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import numpy as np  # noqa: E402
from scipy.special import erfc  # noqa: E402

import optray.wave.pipeline as pl  # noqa: E402
from optray.contracts.optics_types import Frame  # noqa: E402
from optray.contracts.source_imaging_types import LaserSource, PlaneWaveSource, PointSource  # noqa: E402
from optray.contracts.wave_types import Field, GridSpec, Medium, pilot_from_waist, sphere_exact_phase  # noqa: E402
from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface  # noqa: E402
from optray.engine.session import Session  # noqa: E402
from optray.paraxial.parabasal import parabasal_matrices  # noqa: E402
from optray.wave.pilot import asm_region_s_mm  # noqa: E402
from optray.wave.pilot import propagate as propagate_pilot  # noqa: E402
from optray.wave.propagators.concentric import ConcentricTransfer  # noqa: E402
from optray.zmx.load import load_zmx  # noqa: E402

R = importlib.import_module("p0-v-cyl_ref")

WL = 0.5876  # the file's primary wavelength: what the lane and F38 ran. The plan's row E1i names none (a finding)
GRID_F38 = GridSpec(n=256, preview_n=256, n_max=512)
GRID_USER = GridSpec()


def lane():
    """The lane's script, imported as the thing under test (slow: it imports the bridge)."""
    return importlib.import_module("e1_i_cyl45")


def wait_ready(session: Session, limit_s: float = 900.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit_s:
        st = session.cache_status()
        if st.state == "ready":
            return
        if st.state in ("failed", "cancelled"):
            raise RuntimeError(f"{st.state}: {st.message}")
        time.sleep(0.02)
    raise TimeoutError


def cyl_tz(tz: float):
    """cyl45.zmx with its COORDBRK pair at ``tz`` degrees about z."""
    system = load_zmx(common.zmx_path("cyl45.zmx")).system
    s = list(system.surfaces)
    s[1] = replace(s[1], parm=((1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (5, tz), (6, 0.0)))
    s[4] = replace(s[4], parm=((1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (5, -tz), (6, 1.0)))
    return replace(system, surfaces=tuple(s))


def plano_cylinder(radius: float, t: float, *, half: float = 25.0, tail: float = 10.0):
    """A plano-convex cylinder (the catalogue shape) from ``make_surface``: flat along x, powered along y."""
    parm = tuple((i, 0.0) for i in range(9))
    surfaces = (
        make_surface(0, "STANDARD", thickness=math.inf),
        make_surface(1, "TOROIDAL", curv=1.0 / radius, parm=parm, thickness=t, glass_name="N-BK7", semi_diameter=half),
        make_surface(2, "STANDARD", thickness=tail, semi_diameter=half),
        make_surface(3, "STANDARD", thickness=0.0),
    )
    return build_system(surfaces, wavelengths_um=(WL,), stop_index=1, enpd_mm=None)


def laser(w0=1.0, waist=-10.0, wl=WL, m2=(1.0, 1.0)) -> LaserSource:
    pair = (w0, w0) if isinstance(w0, float | int) else w0
    return LaserSource(wl, (float(pair[0]), float(pair[1])), float(waist), m2)


def open_session(system, source=None, grid=None) -> tuple[Session, pl.PipelineCache]:
    session = Session()
    if grid is not None:
        session.set_grid(grid)
    session.set_system(system)
    if source is not None:
        session.set_source(source)
    wait_ready(session)
    return session, session._full


def axes(f):
    ny, nx = f.u.shape
    return (np.arange(nx) - nx // 2) * f.dx, (np.arange(ny) - ny // 2) * f.dy


def marginals(f):
    i = np.abs(np.asarray(f.u, np.complex128)) ** 2
    x, y = axes(f)
    return x, i.sum(axis=0) * f.dy, y, i.sum(axis=1) * f.dx


def widths(f) -> tuple[float, float]:
    x, mx, y, my = marginals(f)
    return R.moments(x, mx)[1], R.moments(y, my)[1]


def power(f) -> float:
    return float((np.abs(np.asarray(f.u, np.complex128)) ** 2).sum() * f.dx * f.dy)


def power_beyond(x, m, half: float) -> float:
    return float(m[np.abs(x) > half].sum() / m.sum())


def core_half_width(x, m) -> float:
    """From the peak to the first crossing of 1/e^2 of it: what a person reads off the section."""
    mm = m / m.max()
    c = int(np.argmax(mm))
    j = c
    while j + 1 < mm.size and mm[j] > math.exp(-2.0):
        j += 1
    return abs(float(x[j] - x[c]))


def codes(warnings) -> str:
    return ",".join(sorted({w[0] for w in warnings})) or "-"


def n_glass(wl: float = WL) -> float:
    system = load_zmx(common.zmx_path("cyl45.zmx")).system
    return float(pl._resolve("default_glass_provider")().indices(system, wl)[2])


def flat_truth(w0, n, waist, s, wl=WL, t=3.0) -> float:
    return R.flat_axis_analytic(w0, wl, -waist + (s / n if s <= t else t / n + (s - t)))


def law(n, waist, s, t=3.0) -> float:
    """1 + d/R of the hop that reaches s: from the a2 entry plane in the glass, from the exit plane behind it."""
    return 1.0 + s / (n * -waist) if s <= t else 1.0 + (s - t) / (-waist + t / n)


# ------------------------------------------------------------------------------------------------- reference checks


def sec_refcheck() -> None:
    wl = 0.6328
    n = R.n_bk7(wl)
    k0 = 2.0 * math.pi / (wl * 1e-3)
    print(f"n_bk7({wl}) = {n:.6f}, optray {n_glass(wl):.6f}")

    print("-- flat axis: dense ASM vs analytic, three sizes; planted: geometric path instead of the reduced one")
    for w0, legs in (
        (0.05, [(1.0, 20.0), (n, 2.7)]),
        (1.0, [(1.0, 20.0), (n, 3.0), (1.0, 40.0)]),
        (5.0, [(1.0, 1000.0)]),
    ):
        dense = R.flat_axis(w0, wl, legs)
        analytic = R.flat_axis_analytic(w0, wl, sum(ln / ni for ni, ln in legs))
        planted = R.flat_axis_analytic(w0, wl, sum(ln for _, ln in legs))
        print(f"  w0 {w0}: dense {dense:.8f} analytic {analytic:.8f} rel {dense / analytic - 1:+.2e}", end="")
        print(f"; planted {planted:.8f} rel {planted / analytic - 1:+.2e}")

    print("-- Kirchhoff in free space vs the analytic Gaussian; planted: a backward normal derivative")
    w0 = 1.0
    front = R.sheet_plane(0.0, 4.0, 15001)
    R.gaussian_on(front, w0, -20.0, k0)
    y = np.linspace(-4, 4, 801)
    u, _, _ = R.propagate(front, y, np.full_like(y, 100.0), k0, delta=0.08)
    z_r = math.pi * w0**2 / (wl * 1e-3)
    q = 120.0 + 1j * z_r
    exact = np.sqrt(1j * z_r / q) * np.exp(-1j * k0 * 120.0 - 0.5j * k0 * y**2 / q)
    print(f"  w {R.moments(y, np.abs(u) ** 2)[1]:.7f} vs {R.flat_axis_analytic(w0, wl, 120.0):.7f}", end="")
    print(f"; complex rel L2 {np.linalg.norm(u - exact) / np.linalg.norm(exact):.2e}")
    saved = front.dz.copy()
    front.dz = -saved
    bad, _, _ = R.propagate(front, y, np.full_like(y, 100.0), k0, delta=8.0)
    front.dz = saved
    print(f"  planted: complex rel L2 {np.linalg.norm(bad - exact) / np.linalg.norm(exact):.2e}")

    print("-- cylinder strong axis by Kirchhoff vs ABCD (weak lens, w0 1, waist -20); planted: R 1 % long")
    k_front, k_back = R.cylinder_scene(wl, 1.0, -20.0, 50.0, 3.0, n)
    q_in = complex(20.0, z_r)
    y = np.linspace(-4, 4, 801)
    for s, sheet, nn in ((2.7, k_front, n), (43.0, k_back, 1.0)):
        _, flux = R.flux_marginal(sheet, y, s, nn, k0, delta=0.08)
        q_s = 1.0 / (1.0 / q_in - (n - 1.0) / 50.0) + (s / n if s <= 3.0 else 3.0 / n + (s - 3.0))
        w_abcd = math.sqrt(wl * 1e-3 / (math.pi * -(1.0 / q_s).imag))
        print(f"  s {s}: Kirchhoff {R.moments(y, flux)[1]:.5f} ABCD {w_abcd:.5f}", end="")
        print(f" power {flux.sum() * (y[1] - y[0]):.5f} of {math.sqrt(math.pi / 2):.5f}")
    _, k_back2 = R.cylinder_scene(wl, 1.0, -20.0, 50.5, 3.0, n)
    _, flux = R.flux_marginal(k_back2, y, 43.0, 1.0, k0, delta=0.08)
    print(f"  planted R 50.5: s 43 {R.moments(y, flux)[1]:.5f}")

    print("-- rod: Debye p = 1 vs the thin-lens Gaussian at a small beam; planted: n + 0.01")
    a, w_small = 1.5, 0.05
    d_small = R.RodDebye(wl, w_small, -20.0, a, n, fresnel=False)
    f_e = n * a / (2.0 * (n - 1.0))
    q_foc = 1.0 / (1.0 / complex(20.0 + a, math.pi * w_small**2 / (wl * 1e-3)) - 1.0 / f_e)
    planes = (a + f_e - 0.05, a + f_e, a + f_e + 0.05)
    y = np.arange(-0.04, 0.04, 2e-4)
    for s in planes:
        u, _ = d_small.outside(y, s)
        w_g = math.sqrt(wl * 1e-3 / (math.pi * -(1.0 / (q_foc + (s - a))).imag))
        print(f"  w0 {w_small} s {s:.4f}: Debye {R.moments(y, np.abs(u) ** 2)[1]:.6f} Gaussian {w_g:.6f}")
    u, _ = R.RodDebye(wl, w_small, -20.0, a, n + 0.01, fresnel=False).outside(y, planes[1])
    print(f"  planted n + 0.01 at the middle plane: {R.moments(y, np.abs(u) ** 2)[1]:.6f}")

    print("-- rod: Debye without Fresnel loss, TE, TM, against Kirchhoff (two methods, nothing shared)")
    for w0, s, half, dy in ((0.3, 3.7, 0.5, 5e-4), (0.3, 5.0, 1.2, 2e-3), (0.5, 5.0, 2.0, 2e-3)):
        y = np.arange(-half, half + dy / 2, dy)
        flux = {}
        for tag, kw in (("flux", {"fresnel": False}), ("te", {"polarization": "te"}), ("tm", {"polarization": "tm"})):
            u, dz = R.RodDebye(wl, w0, -20.0, a, n, **kw).outside(y, s)
            flux[tag] = -np.imag(np.conj(u) * dz) / k0
        _, k_b = R.rod_scene(wl, w0, -20.0, a, n)
        _, s_k = R.flux_marginal(k_b, y, s, 1.0, k0, delta=0.4)
        cells = [f"{tag} {R.moments(y, v)[1]:.5f} P {v.sum() * dy:.5f}" for tag, v in flux.items()]
        rel = np.linalg.norm(s_k - flux["flux"]) / np.linalg.norm(flux["flux"])
        print(f"  w0 {w0} s {s}: {'; '.join(cells)}", end="")
        print(f"; Kirchhoff {R.moments(y, s_k)[1]:.5f} P {s_k.sum() * dy:.5f}", end="")
        print(f" of {w0 * math.sqrt(math.pi / 2):.5f}; profile rel L2 {rel:.4f}")


# ------------------------------------------------------------------------------------------------------- flat axis


def sec_flat() -> None:
    n = n_glass()
    print(f"cyl45 tz = 0, lambda {WL}, n {n:.5f}, flat axis along x. 2 sigma of the marginal, ISO = Session radius")
    print("grid w0 waist s zR/|z| | truth law 2sigma ISO core P(>2.5w) | warnings")
    cases = [(1.0, sw) for sw in (-1.0, -2.0, -5.0, -10.0, -20.0, -35.0, -50.0, -100.0, -200.0, -1000.0)]
    cases += [(0.5, -2.0), (0.5, -10.0), (0.5, -50.0), (2.0, -10.0), (2.0, -100.0), (2.0, -400.0)]
    cases += [(0.2, -10.0), (0.1, -10.0)]
    for label, grid in (("F38", GRID_F38), ("user", GRID_USER)):
        for w0, waist in cases:
            session, cache = open_session(cyl_tz(0.0), laser(w0, waist), grid)
            z_r = math.pi * w0**2 / (WL * 1e-3)
            for s in (2.7, 13.0, 43.0):
                f = cache.at(s)
                x, mx, _, _ = marginals(f)
                truth = flat_truth(w0, n, waist, s)
                sec = session.section_at(s)
                ratio = z_r / (-waist + (3.0 / n if s >= 3 else 0.0))
                head = f"{label:4s} {w0:3.1f} {waist:7.1f} {s:5.1f} {ratio:6.0f}"
                nums = f"{truth:6.4f} {law(n, waist, s):6.3f} {R.moments(x, mx)[1]:7.3f} {sec.radius_wave_mm[0]:7.3f}"
                tail = f"{core_half_width(x, mx):6.3f} {power_beyond(x, mx, 2.5 * truth):8.2e}"
                print(f"{head} | {nums} {tail} | {codes(sec.warnings)}")
            session.close()


def sec_ghost() -> None:
    """The mechanism in closed form. The residual's chirp x / (lambda_m R) passes Nyquist at x_c = lambda_m R / (2 dx),
    dx the pitch on the hop's input plane. Inside x_c the transfer is right; outside it the power is aliased, so what
    leaves the core is erfc(sqrt(2) x_c / w), with no fit. A second moment can't see this; nor does 1 + d/R."""
    n = n_glass()
    print("grid w0 waist s | x_c P(|x|>x_c): closed form, measured | 2 sigma, law, truth | core half-width")
    cases = [(1.0, sw) for sw in (-1.0, -2.0, -5.0, -10.0, -20.0, -35.0, -50.0)]
    cases += [(2.0, -10.0), (2.0, -100.0), (0.5, -2.0), (0.5, -10.0)]
    for label, grid in (("F38", GRID_F38), ("user", GRID_USER)):
        for w0, waist in cases:
            session, cache = open_session(cyl_tz(0.0), laser(w0, waist), grid)
            for s in (2.7, 43.0):
                f = cache.at(s)
                x, mx, _, _ = marginals(f)
                if f.representation != "sphere_exact":
                    print(f" {label:4s} {w0} {waist:6.1f} {s:5.1f}: rep {f.representation}")
                    continue
                r2 = f.ref_R[0]
                r1 = r2 - (s if s < 3.0 else s - 3.0)
                wl_m = WL * 1e-3 / (n if s < 3.0 else 1.0)
                x_c = wl_m * abs(r1) / (2.0 * f.dx * r1 / r2)
                want = float(erfc(math.sqrt(2.0) * x_c / w0))
                head = f" {label:4s} {w0} {waist:6.1f} {s:5.1f}"
                nums = f"{x_c:6.3f} {want:9.2e} {power_beyond(x, mx, x_c):9.2e}"
                wide = f"{R.moments(x, mx)[1]:7.3f} {w0 * law(n, waist, s):7.3f} {flat_truth(w0, n, waist, s):6.3f}"
                print(f"{head} | {nums} | {wide} | {core_half_width(x, mx):6.3f}")
            session.close()
    print("-- where the power goes on the user grid, w0 1, waist -10: share per 1 mm bin from -6 mm")
    session, cache = open_session(cyl_tz(0.0), laser(1.0, -10.0), GRID_USER)
    edges = np.arange(-6.0, 6.01, 1.0)
    for s in (2.7, 13.0, 43.0):
        x, mx, _, _ = marginals(cache.at(s))
        print(f"  s {s}: {np.round(np.histogram(x, edges, weights=mx)[0] / mx.sum(), 3).tolist()}")
    erfs = np.vectorize(math.erf)(np.sqrt(2.0) * edges)
    print(f"  truth: {np.round(np.diff(0.5 * (1.0 + erfs)), 3).tolist()}")
    session.close()


def sec_strong() -> None:
    n = n_glass()
    k0 = 2.0 * math.pi / (WL * 1e-3)
    print(f"cyl45 tz = 0: strong axis (y), v1.1 on the user grid vs Kirchhoff, lambda {WL}, n {n:.5f}")
    for w0, waist in ((1.0, -10.0), (1.0, -100.0), (0.5, -10.0), (2.0, -10.0)):
        k_front, k_back = R.cylinder_scene(WL, w0, waist, 50.0, 3.0, n)
        session, cache = open_session(cyl_tz(0.0), laser(w0, waist), GRID_USER)
        y = np.linspace(-3.2 * w0, 3.2 * w0, 801)
        for s in (2.7, 13.0, 43.0, 80.0):
            sheet, nn = (k_front, n) if s < 3.0 else (k_back, 1.0)
            ref = R.moments(y, R.flux_marginal(sheet, y, s, nn, k0, delta=0.08)[1])[1]
            got = widths(cache.at(s))[1]
            ideal = session.section_at(s).radius_ideal_mm[1]
            print(f" w0 {w0} waist {waist:6.1f} s {s:5.1f}: Kirchhoff {ref:.5f} v1.1 {got:.5f}", end="")
            print(f" ideal {ideal:.5f} rel {got / ref - 1:+.2e}")
        session.close()


def sec_chain() -> None:
    """Where the flat axis goes wrong, without the lane's helpers: the a2 entry plane, a2 straight to the plane, and
    v1.1's concentric transfer alone on a rising sample count."""
    n = n_glass()
    w0, waist = 1.0, -10.0
    session, cache = open_session(cyl_tz(0.0), laser(w0, waist), GRID_F38)
    interior = next(p for p in cache._pieces if isinstance(p, pl._Interior))
    f0 = interior.entry(0)[0].field
    print(f"a2 entry plane s = 0: ref_R {f0.ref_R} wx {widths(f0)[0]:.6f} truth {flat_truth(w0, n, waist, 0.0):.6f}")
    direct = interior.build(2.7)(*interior.start).field
    print(f"a2 straight to s = 2.7: wx {widths(direct)[0]:.6f} truth {flat_truth(w0, n, waist, 2.7):.6f}")
    hop = cache.at(2.7)
    print(f"v1.1's hop to s = 2.7: wx {widths(hop)[0]:.6f}", end="")
    print(f"; dx {hop.dx:.5f} / entry dx {f0.dx:.5f} = {hop.dx / f0.dx:.4f}")
    session.close()
    print("ConcentricTransfer alone: a Gaussian with a flat wavefront along x, reference R = 10 n in glass, d = 2.7")
    print(" nx dx | residual step at x = 2 w (rad) | wx out, law, truth")
    wl_m = WL * 1e-3 / n
    frame = Frame(tuple(tuple(float(v) for v in row) for row in np.eye(4)))
    r1 = 10.0 * n
    k0 = 2.0 * math.pi / (WL * 1e-3)
    for nx in (256, 512, 1024, 2048, 4096, 8192, 16384):
        half = 3.5 * w0
        dx, ny = 2.0 * half / nx, 64
        dy = 2.0 * half / ny
        xg, yg = np.meshgrid((np.arange(nx) - nx // 2) * dx, (np.arange(ny) - ny // 2) * dy)
        ref = (r1, -100.0)
        wave = np.exp(-(xg * xg + yg * yg) / (w0 * w0)) * np.exp(-0.5j * k0 * n * yg * yg / ref[1])
        u = (wave * np.exp(-1j * sphere_exact_phase(xg, yg, ref, k0, n))).astype(np.complex64)
        f = Field(u, dx, dy, WL, n, 0.0, "sphere_exact", None, ref, frame)
        pilot = pilot_from_waist((w0, 0.05), (-r1, 100.0), 0.0, n, WL, frame)
        out = ConcentricTransfer()(f, pilot, 2.7, Medium(n, None)).field
        step = 2.0 * math.pi * (2.0 * w0) * dx / (wl_m * r1)
        print(f" {nx:6d} {dx:.5f} | {step:8.2f} | {widths(out)[0]:8.4f} {1.0 + 2.7 / r1:.4f} 1.0000")


def sec_axis() -> None:
    """Along s on the user grid, up to and past the focus, against the truth."""
    n = n_glass()
    w0, waist = 1.0, -10.0
    session, _ = open_session(cyl_tz(0.0), laser(w0, waist), GRID_USER)
    session.set_s_end(260.0)
    wait_ready(session)
    cache = session._full
    print("s rep dx | flat: 2 sigma, ISO, truth | strong: 2 sigma, ideal | P/P0 | warnings")
    p0 = None
    for s in (-5.0, 0.0, 0.5, 2.7, 3.0, 3.5, 10.0, 20.0, 43.0, 50.0, 80.0, 90.0, 95.0, 96.0, 97.0, 100.0, 120.0, 200.0):
        f = cache.at(s)
        p0 = power(f) if p0 is None else p0
        wx, wy = widths(f)
        sec = session.section_at(s)
        truth = flat_truth(w0, n, waist, s) if s >= 0 else w0
        flat = f"{wx:8.3f} {sec.radius_wave_mm[0]:8.3f} {truth:7.4f}"
        print(f" {s:6.1f} {f.representation:12s} {f.dx:.4f} | {flat} | {wy:8.4f} {sec.radius_ideal_mm[1]:8.4f}", end="")
        print(f" | {power(f) / p0:.4f} | {codes(sec.warnings)}")
    session.close()


def sec_default() -> None:
    """The user's own paths: the default source, an M2 laser, a plane-wave disc, a point source."""
    n = n_glass()
    print("-- Session's default source: file as it is (tz = 45) and the same cylinder with tz = 0")
    for label, system in (("tz 0", cyl_tz(0.0)), ("file", load_zmx(common.zmx_path("cyl45.zmx")).system)):
        session, cache = open_session(system)
        src = session.source
        print(f" {label}: default source w0 {src.w0_mm} waist {src.waist_s_mm} wl {src.wl_um}")
        for s in (0.5, 2.7, 3.5, 10.0, 20.0):
            sec = session.section_at(s)
            wave = tuple(round(v, 3) for v in sec.radius_wave_mm)
            ideal = tuple(round(v, 3) for v in sec.radius_ideal_mm)
            print(f"   s {s:5.1f} ISO {wave} ideal {ideal} {codes(sec.warnings)}")
        session.close()
    print("-- M2 = 1.5 laser (GSM), tz = 0")
    session, _ = open_session(cyl_tz(0.0), laser(1.0, -10.0, WL, (1.5, 1.5)))
    for s in (2.7, 10.0, 43.0):
        sec = session.section_at(s)
        wave = tuple(round(v, 3) for v in sec.radius_wave_mm)
        ideal = tuple(round(v, 3) for v in sec.radius_ideal_mm)
        print(f"   s {s:5.1f} ISO {wave} ideal {ideal} {codes(sec.warnings)}")
    session.close()
    print("-- plane-wave disc d = 4, tz = 0: 2 sigma of a uniform disc is its radius, 2.0 on the flat axis")
    session, cache = open_session(cyl_tz(0.0), PlaneWaveSource(WL, 4.0))
    for s in (1.5, 2.7, 10.0, 43.0):
        wx, wy = widths(cache.at(s))
        rep = cache.at(s).representation
        print(f"   s {s:5.1f} rep {rep:12s} 2 sigma ({wx:.3f}, {wy:.3f}) {codes(cache.warnings_at(s))}")
    session.close()
    print("-- point source NA 0.02 at 50 mm, tz = 0: flat truth, the cone's radius")
    session, cache = open_session(cyl_tz(0.0), PointSource(WL, (0.0, 0.0), 50.0, 0.02))
    for s in (1.5, 2.7, 10.0, 43.0):
        wx, wy = widths(cache.at(s))
        d = s / n if s <= 3.0 else 3.0 / n + (s - 3.0)
        print(f"   s {s:5.1f} 2 sigma ({wx:.4f}, {wy:.4f}) flat cone {(50.0 + d) * math.tan(math.asin(0.02)):.4f}")
    session.close()


def sec_jump() -> None:
    """cyl45 tz = 0 with its own default source (w0 2, waist on the lens) along s, under v1.1, CF1 and CF2. The route
    turns to ASM where eps_F passes 0.5; the rays are the truth off the focus."""
    e1i = lane()
    n = n_glass()
    planes = (13.0, 40.0, 44.0, 46.0, 47.0, 48.0, 50.0, 55.0, 80.0, 95.0, 98.0, 100.0, 130.0)

    def run(tag):
        session, _ = open_session(cyl_tz(0.0))
        session.set_s_end(250.0)
        wait_ready(session)
        cache = session._full
        for s in planes:
            f = cache.at(s)
            wx, wy = widths(f)
            sec = session.section_at(s)
            rays = ray_width(50.0, 3.0, n, 2.0, s)
            print(f" {tag:4s} s {s:6.1f} {f.representation:12s} dy {f.dy:.5f} | x {wx:8.3f} (truth 2.000) |", end="")
            print(f" y {wy:8.4f} rays {rays:8.4f} ideal {sec.radius_ideal_mm[1]:8.4f} | {codes(sec.warnings)}")
        session.close()

    run("v1.1")
    with e1i.counterfactual():
        run("CF1")
    with e1i.counterfactual(route_too=True):
        run("CF2")


# ----------------------------------------------------------------------------------------------------------- flips


def rotated_truth(f, tz_deg: float, w_flat: float, y_ref, i_ref):
    """The truth at tz: the tz = 0 product rotated, on the field's own grid and frame. Either sense of the labels."""
    x, y = axes(f)
    xx, yy = np.meshgrid(x, y)
    m = np.asarray(f.frame.matrix, dtype=np.float64)
    gx = xx * m[0, 0] + yy * m[0, 1]
    gy = xx * m[1, 0] + yy * m[1, 1]
    th = math.radians(tz_deg)
    got = np.abs(np.asarray(f.u, np.complex128)) ** 2
    gn = got / got.sum()
    best = None
    for sense in (1.0, -1.0):
        xi = math.cos(th) * gx + sense * math.sin(th) * gy
        eta = -sense * math.sin(th) * gx + math.cos(th) * gy
        truth = np.exp(-2.0 * (xi / w_flat) ** 2) * np.interp(eta, y_ref, i_ref, left=0.0, right=0.0)
        tn = truth / truth.sum()
        err = float(np.linalg.norm(gn - tn) / np.linalg.norm(tn))
        wf = 2.0 * math.sqrt(float((gn * xi * xi).sum()))
        ws = 2.0 * math.sqrt(float((gn * eta * eta).sum()))
        if best is None or err < best[0]:
            best = (err, wf, ws, sense)
    return best


def sec_flip() -> None:
    n = n_glass()
    k0 = 2.0 * math.pi / (WL * 1e-3)
    w0, waist = 1.0, -10.0
    k_front, k_back = R.cylinder_scene(WL, w0, waist, 50.0, 3.0, n)
    y_ref = np.linspace(-3.5, 3.5, 701)
    planes = (2.7, 43.0)
    refs = {}
    for s in planes:
        sheet, nn = (k_front, n) if s < 3.0 else (k_back, 1.0)
        refs[s] = R.flux_marginal(sheet, y_ref, s, nn, k0, delta=0.08)[1]
    print("tz scan around 45, control around 30: reference radii, against the rotated tz = 0 truth")
    print("grid tz s | ref_R rep | I rel L2 vs truth | w_flat w_strong (truth) | warnings")
    tzs = (45.0 - 1e-10, 45.0 + 1e-10, 45.0 - 1e-3, 45.0 + 1e-3, 30.0 - 1e-10, 30.0 + 1e-10, 1.75, 2.0)
    for label, grid in (("F38", GRID_F38), ("user", GRID_USER)):
        for tz in tzs:
            session, cache = open_session(cyl_tz(tz), laser(w0, waist), grid)
            for s in planes:
                f = cache.at(s)
                truth = flat_truth(w0, n, waist, s)
                err, wf, ws, _ = rotated_truth(f, tz, truth, y_ref, refs[s])
                rr = None if f.ref_R is None else (round(f.ref_R[0], 2), round(f.ref_R[1], 2))
                head = f"{label:4s} {tz:16.10f} {s:5.1f}"
                print(f"{head} | {rr!s:22s} {f.representation:12s} | {err:7.3f} | {wf:6.3f} {ws:6.3f}", end="")
                print(f" ({truth:.3f} {R.moments(y_ref, refs[s])[1]:.3f}) | {codes(cache.warnings_at(s))}")
            session.close()


def sec_pose() -> None:
    """Flips under rigid poses, on the lane's bridge helper with seeds of my own, against the same file."""
    e1i = lane()
    for tz, n_poses, seed in ((45.0, 20, 1), (0.0, 5, 3), (30.0, 5, 4)):
        good = [r for r in e1i.bridge_random(tz, n_poses, seed) if "rel_raw" in r]
        print(f" tz {tz}: poses {n_poses} rejected {n_poses - len(good)}", end="")
        print(f" swapped {sum(r['swapped'] for r in good)}", end="")
        print(f" worst raw {max(r['rel_raw'] for r in good):.2e} worst I {max(r['rel_intensity'] for r in good):.2e}")
    with e1i.counterfactual():
        good = [r for r in e1i.bridge_random(45.0, 20, 1) if "rel_raw" in r]
        print(f" CF1 tz 45: swapped {sum(r['swapped'] for r in good)}", end="")
        print(f" worst raw {max(r['rel_raw'] for r in good):.2e} worst I {max(r['rel_intensity'] for r in good):.2e}")


# -------------------------------------------------------------------------------------------------------- the reach


def bundled_loadable() -> list[Path]:
    return [path for path in sorted(common.ZMX_DIR.glob("*.zmx")) if load_zmx(path).ok]


def pilot_ratios(system, src) -> list[tuple[int, float, float]]:
    """(surface, zR/|z| of each principal axis) just past each surface, from v1.1's own parabasal matrices: no wave."""
    glass = pl._resolve("default_glass_provider")()
    b = pl._Build(pl.WavePipeline(system, glass, src, GridSpec(n=32, preview_n=32, n_max=64)), None, True)
    s0 = b._prepare()
    mats = parabasal_matrices(b.free, b.chief, b.wl, b.pipe.glass)
    start = b.chief.start_surface
    _, p = b._source(s0, b.chief)
    here = 0
    out = []
    for k in range(start, b.last):
        p = propagate_pilot(p, b.paths[k] - b.paths[here])
        here = k
        m = mats[k - start]
        q = (m[:2, :2] @ p.Q + m[:2, 2:]) @ np.linalg.inv(m[2:, :2] @ p.Q + m[2:, 2:])
        p = replace(p, Q=0.5 * (q + q.T), n=float(b.media[k]))
        ratios = [zr / max(abs(p.s_mm - sw), 1e-30) for sw, zr in zip(p.s_waist_mm, p.zR_mm, strict=True)]
        out.append((k, ratios[0], ratios[1]))
    return out


def sec_reach() -> None:
    """Which bundled files and sources can reach the path at all: past some surface one axis inside its Rayleigh range
    (ratio zR/|z| >= 1) and the other outside it, which is what makes a2 use a sphere on a near-field axis, and what
    widens pop4's ASM region. The flat-axis break-up needs about zR/|z| > 130 on the user grid."""
    round_w = (0.005, 0.02, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
    waists = (-1000.0, -300.0, -100.0, -30.0, -10.0, -3.0, -1.0, 0.0)
    ellipses = ((1.0, 0.02), (2.0, 0.05), (5.0, 0.1), (1.0, 0.2), (0.02, 1.0))
    print("file | tried failed | round: reached, >130, worst | ellipse: reached, >130, worst")
    for path in bundled_loadable():
        system = load_zmx(path).system
        res = {"round": [], "ellipse": []}
        fails = 0
        for kind, beams in (("round", [(w, w) for w in round_w]), ("ellipse", list(ellipses))):
            for wxy in beams:
                for waist in waists:
                    try:
                        rows = pilot_ratios(system, laser(wxy, waist, 0.6328))
                    except Exception:  # noqa: BLE001  a beam the file can't take is a count, not a stop
                        fails += 1
                        continue
                    hits = [max(a, b) for _, a, b in rows if min(a, b) < 1.0 <= max(a, b)]
                    res[kind].append((max(hits, default=0.0), wxy, waist))
        cells = []
        for kind in ("round", "ellipse"):
            vals = res[kind]
            top = max(vals, key=lambda v: v[0]) if vals else (0.0, None, None)
            n_hit, n_big = sum(v[0] >= 1.0 for v in vals), sum(v[0] > 130.0 for v in vals)
            cells.append(f"{n_hit:3d}/{len(vals):3d} {n_big:3d} {top[0]:9.3g} {top[1]} {top[2]}")
        tried = len(res["round"]) + len(res["ellipse"])
        print(f" {path.name:24s} | {tried:3d} {fails:2d} | {cells[0]} | {cells[1]}", flush=True)


def sec_elliptic() -> None:
    """Rotationally symmetric lenses, a plate and a fold mirror with an elliptical laser on the user grid. ``ideal`` is
    right on these axes (no aberration to speak of away from a focus)."""
    print("file w0 waist s rep | x: 2 sigma, ideal | y: 2 sigma, ideal | warnings")
    for name, planes in (
        ("LA1131.zmx", (3.0, 6.0, 20.0, 50.0)),
        ("plate.zmx", (5.0, 12.0, 30.0)),
        ("mirror_fold.zmx", (20.0, 60.0)),
    ):
        system = load_zmx(common.zmx_path(name)).system
        for wxy in ((1.0, 0.02), (2.0, 0.05)):
            for waist in (-3.0, -10.0):
                session, cache = open_session(system, laser(wxy, waist, 0.6328), GRID_USER)
                for s in planes:
                    if s > session.s_range()[1]:
                        continue
                    f = cache.at(s)
                    wx, wy = widths(f)
                    sec = session.section_at(s)
                    ideal = sec.radius_ideal_mm
                    head = f"  {name:16s} {wxy} {waist:6.1f} s {s:6.1f} {f.representation:12s}"
                    print(f"{head} | {wx:8.4f} {ideal[0]:8.4f} | {wy:8.4f} {ideal[1]:8.4f} | {codes(sec.warnings)}")
                session.close()


# ------------------------------------------------------------------------------------------------- a lens behind it


def cyl_lens_system(f_mm=50.0, gap=50.0, tail=100.0):
    tor = load_zmx(common.zmx_path("cyl45.zmx")).system.surfaces[2]
    surfaces = (
        make_surface(0, "STANDARD", thickness=math.inf),
        make_surface(1, "TOROIDAL", curv=tor.curv, parm=tor.parm, thickness=3.0, glass_name="N-BK7", semi_diameter=6.0),
        make_surface(2, "STANDARD", thickness=gap, semi_diameter=6.0),
        paraxial_surface(3, f_mm, tail),
        make_surface(4, "STANDARD", thickness=0.0),
    )
    return build_system(surfaces, wavelengths_um=(WL,), stop_index=1, enpd_mm=4.0)


def sec_behind() -> None:
    n = n_glass()
    f_lens, gap = 50.0, 50.0
    lens_s = 3.0 + gap
    print("cylinder + ideal f 50 lens 50 mm behind: v1.1, CF1, CF2 vs the q-parameter truth")
    print("tag w0 waist s rep | P/P0 | x: 2 sigma, ISO, truth | y: 2 sigma, ISO, truth | warnings")
    e1i = lane()

    def run(tag, w0, waist):
        session, cache = open_session(cyl_lens_system(f_lens, gap), laser(w0, waist), GRID_USER)
        zr = math.pi * w0 * w0 / (WL * 1e-3)
        p_in = power(cache.at(-5.0))
        for s in (2.7, 13.0, 52.9, 53.0, 60.0, 80.0, 95.0, 103.0, 120.0, 153.0):
            f = cache.at(s)
            qf = complex(-waist, zr)
            qs = 1.0 / (1.0 / qf - (n - 1.0) / 50.0)
            d = s / n if s <= 3.0 else 3.0 / n + min(s, lens_s) - 3.0
            qf, qs = qf + d, qs + d
            if s >= lens_s:
                qf, qs = 1.0 / (1.0 / qf - 1.0 / f_lens) + (s - lens_s), 1.0 / (1.0 / qs - 1.0 / f_lens) + (s - lens_s)
            wf = math.sqrt(WL * 1e-3 / (math.pi * -(1.0 / qf).imag))
            wst = math.sqrt(WL * 1e-3 / (math.pi * -(1.0 / qs).imag))
            wx, wy = widths(f)
            sec = session.section_at(s)
            iso = sec.radius_wave_mm
            head = f" {tag:4s} {w0} {waist:6.1f} {s:6.1f} {f.representation:12s} | {power(f) / p_in:6.3f}"
            print(f"{head} | {wx:7.3f} {iso[0]:7.3f} {wf:7.3f} | {wy:7.3f} {iso[1]:7.3f} {wst:7.3f}", end="")
            print(f" | {codes(sec.warnings)}")
        session.close()

    for w0, waist in ((1.0, -10.0), (2.0, -10.0)):
        run("v1.1", w0, waist)
        with e1i.counterfactual():
            run("CF1", w0, waist)
        with e1i.counterfactual(route_too=True):
            run("CF2", w0, waist)


# -------------------------------------------------------------------------------------------------- the counterfactual


def sec_cf() -> None:
    e1i = lane()
    n = n_glass()
    k0 = 2.0 * math.pi / (WL * 1e-3)
    print("CF1 vs my references, user grid. Beyond the lane's range: w0 0.05..5, waists in the glass and past the lens")
    print("w0 waist s rep | flat: 2 sigma, truth, rel | strong: 2 sigma, ideal, Kirchhoff | warnings")
    cases = ((1.0, -10.0), (1.0, 1.5), (1.0, 3.1), (1.0, 50.0), (0.1, -10.0), (0.05, -10.0), (5.0, -100.0))
    with e1i.counterfactual():
        for w0, waist in cases:
            kirch = (w0, waist) == (1.0, -10.0)
            k_front, k_back = R.cylinder_scene(WL, w0, waist, 50.0, 3.0, n) if kirch else (None, None)
            session, cache = open_session(cyl_tz(0.0), laser(w0, waist), GRID_USER)
            for s in (0.5, 2.7, 3.5, 43.0, 90.0):
                f = cache.at(s)
                wx, wy = widths(f)
                d = s / n if s <= 3.0 else 3.0 / n + (s - 3.0)
                if waist <= 0.0:
                    reduced = -waist + d
                elif waist <= 3.0:
                    reduced = d - waist / n
                else:
                    reduced = d - (3.0 / n + waist - 3.0)
                truth = w0 * math.hypot(1.0, reduced / (math.pi * w0 * w0 / (WL * 1e-3)))
                strong = float("nan")
                if k_front is not None and s in (2.7, 43.0):
                    sheet, nn = (k_front, n) if s < 3.0 else (k_back, 1.0)
                    y_r = np.linspace(-3.2 * w0, 3.2 * w0, 801)
                    strong = R.moments(y_r, R.flux_marginal(sheet, y_r, s, nn, k0, delta=0.08)[1])[1]
                sec = session.section_at(s)
                flat = f"{wx:8.4f} {truth:8.4f} {wx / truth - 1:+.1e}"
                print(f" {w0:5.2f} {waist:6.1f} {s:5.1f} {f.representation:12s} | {flat}", end="")
                print(f" | {wy:8.4f} {sec.radius_ideal_mm[1]:8.4f} {strong:8.4f} | {codes(sec.warnings)}")
            session.close()


def sec_bits() -> None:
    """CF1 and CF2 against v1.1 outside the lane's seven files and one beam each: all loadable bundled files except the
    cylinders, three beams, and on the anamorphic files a sweep of w0 across the boundary of one near-field axis."""
    e1i = lane()
    grid = GridSpec(n=128, preview_n=128, n_max=256)
    glass = pl._resolve("default_glass_provider")()

    def snapshot(system, src):
        cache = pl._Build(pl.WavePipeline(system, glass, src, grid), None, True).run()
        lo, hi = cache.s_range()
        out = []
        for s in np.linspace(max(lo, -5.0), min(hi, 400.0), 7):
            f = cache.at(float(s))
            out.append((f.representation, f.ref_R, np.array(f.u, copy=True), f))
        return out

    def compare(system, src, route_too):
        a = snapshot(system, src)
        with e1i.counterfactual(route_too=route_too):
            b = snapshot(system, src)
        same, worst = True, 0.0
        for pa, pb in zip(a, b, strict=True):
            here = pa[0] == pb[0] and pa[1] == pb[1] and pa[2].shape == pb[2].shape and np.array_equal(pa[2], pb[2])
            same &= here
            if not here:
                wa, wb = widths(pa[3]), widths(pb[3])
                worst = max(worst, abs(wa[0] / wb[0] - 1.0), abs(wa[1] / wb[1] - 1.0))
        return same, worst

    print("file w0: bit-identical under CF1 / CF2? if not, the worst relative change of a width")
    anamorphic = ("MPD124-M01.zmx", "PS810-A.zmx", "plate_coordbrk20.zmx", "plate_scbd20.zmx", "mirror_fold.zmx")
    long_sweep = (0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.2, 0.5, 1.0, 5.0)
    for path in bundled_loadable():
        if path.name in ("cyl45.zmx", "45-940.zmx"):
            continue
        system = load_zmx(path).system
        for w0 in long_sweep if path.name in anamorphic else (0.02, 1.0, 5.0):
            src = laser(w0, -20.0, 0.6328)
            row = f"  {path.name:24s} w0 {w0:6.3f}:"
            for tag, route_too in (("CF1", False), ("CF2", True)):
                try:
                    same, worst = compare(system, src, route_too)
                except Exception as exc:  # noqa: BLE001  a beam the file can't take is a line in the table
                    row += f" {tag} failed ({str(exc)[:60]})"
                    continue
                row += f" {tag} " + ("bit-identical" if same else f"DIFFERS, width {worst:.2e}")
            print(row, flush=True)


# ---------------------------------------------------------------------------------------------------------------- rod


def rod_truth(debye, s, half, dy):
    y = np.arange(-half, half + dy / 2, dy)
    u, dz = debye.outside(y, s) if s > 3.0 else debye.inside(y, s)
    return y, -np.imag(np.conj(u) * dz) / debye.k


def rod_grid(s: float, w0: float, a: float = 1.5) -> tuple[float, float]:
    if s < 3.0:
        half = math.sqrt(a * a - (s - a) ** 2) * 0.98
        return half, half / 300.0
    half = min(max(1.2 * w0, 0.2) * (1.0 + abs(s - 3.7) / 1.2), 35.0)
    return half, 5e-4 if abs(s - 3.7) < 0.6 else min(half / 1500.0, 0.004)


def sec_rod() -> None:
    """45-940 against the exact rod: is it wrong, by how much, under which patch, and what route carries the hop."""
    e1i = lane()
    system = load_zmx(common.zmx_path("45-940.zmx")).system
    n = float(pl._resolve("default_glass_provider")().indices(system, WL)[1])
    a = 1.5
    planes = (2.7, 3.7, 6.0, 20.0)
    print(f"45-940, lambda {WL}, n {n:.5f}, strong axis (y). Truth: Debye p = 1, no Fresnel loss (v1.1's rule), and TE")
    print("w0 waist s | truth, TE | v1.1 x(truth) route dy N | CF1 | CF2 | ideal | warnings of v1.1")
    for w0, waist in ((0.1, -10.0), (0.3, -10.0), (0.5, -10.0)):
        debye = R.RodDebye(WL, w0, waist, a, n, fresnel=False)
        debye_te = R.RodDebye(WL, w0, waist, a, n, polarization="te")
        rows = {}

        def run(tag, w0=w0, waist=waist, rows=rows):
            session, cache = open_session(system, laser(w0, waist), GRID_USER)
            for s in planes:
                f = cache.at(s)
                sec = session.section_at(s)
                ideal = sec.radius_ideal_mm[1]
                rows[(tag, s)] = (widths(f)[1], ideal, codes(sec.warnings), f.representation, f.dy, f.u.shape)
            if tag == "v11":
                exit_field, p = cache.at(3.0), cache.pilot_at(3.0)
                _, _, yy, my = marginals(exit_field)
                k0 = exit_field.k0_per_mm
                h = float(np.abs(yy[my > 1e-6 * my.max()]).max())
                r_y = exit_field.ref_R[1] if exit_field.ref_R is not None else float("nan")
                step = k0 * h * exit_field.dy / abs(r_y)
                lo, hi = asm_region_s_mm(p)
                print(f"  w0 {w0} waist {waist}: exit plane R_y {r_y:.3f} h {h:.3f} dy {exit_field.dy:.5f}", end="")
                print(f" -> plane step {step:.1f} rad/px; zR {tuple(round(v, 3) for v in p.zR_mm)}", end="")
                print(f", ASM region ({lo:.1f}, {hi:.1f})")
            session.close()

        run("v11")
        with e1i.counterfactual():
            run("cf1")
        with e1i.counterfactual(route_too=True):
            run("cf2")
        for s in planes:
            half, dy = rod_grid(s, w0)
            y, flux = rod_truth(debye, s, half, dy)
            _, flux_te = rod_truth(debye_te, s, half, dy)
            truth = R.moments(y, flux)[1]
            v, ideal, wc, rep, dy_v, shape = rows[("v11", s)]
            print(f" {w0:4.2f} {waist:6.1f} {s:5.1f} | {truth:8.5f} {R.moments(y, flux_te)[1]:8.5f}", end="")
            print(f" | {v:8.5f} x{v / truth:7.2f} {rep} {dy_v:.5f} {shape[1]}x{shape[0]}", end="")
            print(f" | x{rows[('cf1', s)][0] / truth:7.2f} | x{rows[('cf2', s)][0] / truth:7.2f}", end="")
            print(f" | {ideal:8.5f} | {wc}", flush=True)


def sec_rodfine() -> None:
    """Is 45-940's strong axis wrong because the plane field aliases? Then the same v1.1 code on a pitch that samples
    the wave must land on the truth. Same beam, same route rule; only ``GridSpec`` changes. 4096^2 at pad 2 is 1 GB."""
    system = load_zmx(common.zmx_path("45-940.zmx")).system
    n = float(pl._resolve("default_glass_provider")().indices(system, WL)[1])
    a = 1.5
    planes = (1.5, 2.7, 3.2, 3.7, 4.2, 5.0)
    print("45-940, strong axis, v1.1 with a finer pitch")
    fine = GridSpec(n=2048, preview_n=256, n_max=2048, dx_mm=3e-4, dy_mm=3e-4)
    finer = GridSpec(n=4096, preview_n=256, n_max=4096, dx_mm=3e-4, dy_mm=3e-4)
    for w0, waist, grids in ((0.1, -10.0, (GridSpec(), fine)), (0.2, -10.0, (GridSpec(), finer))):
        debye = R.RodDebye(WL, w0, waist, a, n, fresnel=False)
        truths = {}
        for s in planes:
            half, dy = rod_grid(s, w0)
            y, flux = rod_truth(debye, s, half, dy)
            truths[s] = R.moments(y, flux)[1]
        for grid in grids:
            session, cache = open_session(system, laser(w0, waist), grid)
            for s in planes:
                f = cache.at(s)
                got = widths(f)[1]
                head = f" w0 {w0} grid n {grid.n} pitch {grid.dy_mm} s {s:4.1f}: truth {truths[s]:.5f} v1.1 {got:.5f}"
                print(f"{head} x{got / truths[s]:6.2f} {f.representation} dy {f.dy:.5f}", end="")
                print(f" | {codes(cache.warnings_at(s))}", flush=True)
            session.close()


def sec_filedefault() -> None:
    """The everyday path: open the real cylinder file, change nothing. ``Session``'s default laser (w0 = ENPD / 2, waist
    on the first vertex, the file's primary wavelength), the user grid, against the exact rod."""
    system = load_zmx(common.zmx_path("45-940.zmx")).system
    session, cache = open_session(system)
    src = session.source
    n = float(pl._resolve("default_glass_provider")().indices(system, src.wl_um)[1])
    w0, waist = src.w0_mm[0], src.waist_s_mm
    lo, hi = session.s_range()
    print(f"45-940 as opened: wl {src.wl_um} w0 {src.w0_mm} waist {waist} n {n:.5f} s range ({lo:.2f}, {hi:.2f})")
    print(f"  file warnings at load: {codes(cache.warnings)}")
    debye = R.RodDebye(src.wl_um, w0, waist, 1.5, n, fresnel=False)
    print("s rep N dy | y: 2 sigma, ISO, ideal, truth (Debye), x(truth) | x: 2 sigma, ideal | P/P(in) | warnings")
    p_in = power(cache.at(-5.0))
    for s in (1.5, 2.7, 3.2, 3.7, 4.2, 5.0, 8.0, 20.0):
        f = cache.at(s)
        sec = session.section_at(s)
        half, dy = rod_grid(s, w0)
        half = max(half, 1.2 * w0 * (1.0 + abs(s - 3.7) / 1.2)) if s > 3.0 else half
        y, flux = rod_truth(debye, s, half, dy)
        truth = R.moments(y, flux)[1]
        wx, wy = widths(f)
        grid = f"{f.representation:12s} {f.u.shape[1]}x{f.u.shape[0]} {f.dy:.5f}"
        strong = f"{wy:8.4f} {sec.radius_wave_mm[1]:8.4f} {sec.radius_ideal_mm[1]:8.4f} {truth:8.4f} x{wy / truth:6.2f}"
        print(f" {s:5.1f} {grid} | {strong} | {wx:7.3f} {sec.radius_ideal_mm[0]:7.3f}", end="")
        print(f" | {power(f) / p_in:6.3f} | {codes(sec.warnings)}", flush=True)
    session.close()


# ---------------------------------------------------------------------------------------------- ordinary cylinders


def ray_width(radius: float, t: float, n: float, w_lens: float, s: float, n_rays: int = 40001) -> float:
    """2 sigma of a collimated Gaussian fan through a plano-convex cylinder, by rays: my own Snell, no optray. Off a
    focus this is the wave's width to the digits used here (the tail of ``catalogue`` checks it against Kirchhoff)."""
    y = np.linspace(-3.5 * w_lens, 3.5 * w_lens, n_rays)
    weight = np.exp(-2.0 * (y / w_lens) ** 2)
    c = 1.0 / radius
    keep = np.abs(c * y) < 0.999
    y, weight = y[keep], weight[keep]
    root = np.sqrt(1.0 - (c * y) ** 2)
    sag = c * y * y / (1.0 + root)
    slope = c * y / root
    norm = np.hypot(slope, 1.0)
    nr, nz = -slope / norm, 1.0 / norm
    cos1 = nz
    cos2 = np.sqrt(1.0 - (1.0 - cos1 * cos1) / (n * n))
    eta = 1.0 / n
    dr = (cos2 - eta * cos1) * nr
    dz = eta + (cos2 - eta * cos1) * nz
    if s <= t:
        ys = y + (s - sag) * dr / dz
    else:
        y2 = y + (t - sag) * dr / dz
        sin_air = n * dr
        keep_air = np.abs(sin_air) < 0.999
        ys = y2[keep_air] + (s - t) * sin_air[keep_air] / np.sqrt(1.0 - sin_air[keep_air] ** 2)
        weight = weight[keep_air]
    c0 = float((weight * ys).sum() / weight.sum())
    return 2.0 * math.sqrt(float((weight * (ys - c0) ** 2).sum() / weight.sum()))


def sec_catalogue() -> None:
    """Catalogue-like plano-convex cylinders, the beam waist on the lens (Session's default), v1.1, CF1 and CF2, both
    axes, against truth: the analytic Gaussian on the flat axis, my ray fan on the strong axis off the focus. At the
    focal plane the row divides by the ideal radius (diffraction), not the rays; Kirchhoff in the tail checks both."""
    e1i = lane()
    n = n_glass()
    k0 = 2.0 * math.pi / (WL * 1e-3)
    print("f t w0 NA s | flat/truth: v1.1 CF1 CF2 | strong: truth, /truth: v1.1 CF1 CF2 | rep | warnings")
    for f, t in ((12.7, 3.0), (25.0, 4.0), (50.0, 4.0), (100.0, 4.0), (300.0, 4.0), (1000.0, 3.0)):
        radius = f * (n - 1.0)
        for w0 in (0.5, 1.0, 2.0, 5.0):
            if 3.0 * w0 >= abs(radius):
                continue
            bfl = f - t / n + t
            planes = (0.7 * t, t + 0.5 * (bfl - t), t + 0.9 * (bfl - t), bfl, t + 1.5 * (bfl - t))
            system = plano_cylinder(radius, t, tail=1.6 * f, half=max(3.5 * w0, 5.0))
            rows = {}

            def run(tag, system=system, w0=w0, planes=planes, rows=rows):
                session, cache = open_session(system, laser(w0, 0.0), GRID_USER)
                for s in planes:
                    fld = cache.at(float(s))
                    sec = session.section_at(float(s))
                    rows[(tag, s)] = (*widths(fld), sec.radius_ideal_mm[1], codes(sec.warnings), fld.representation)
                session.close()

            run("v11")
            with e1i.counterfactual():
                run("cf1")
            with e1i.counterfactual(route_too=True):
                run("cf2")
            for s in planes:
                reduced = s / n if s <= t else t / n + (s - t)
                flat = w0 * math.hypot(1.0, reduced / (math.pi * w0 * w0 / (WL * 1e-3)))
                a, b, c = rows[("v11", s)], rows[("cf1", s)], rows[("cf2", s)]
                strong = ray_width(radius, t, n, w0, float(s))
                strong = max(a[2], strong) if s == bfl else strong
                head = f" f {f:6.1f} t {t} w0 {w0:3.1f} NA {w0 / f:5.3f} s {s:7.2f}"
                flats = f"{a[0] / flat:6.2f} {b[0] / flat:6.2f} {c[0] / flat:6.2f}"
                strongs = f"{strong:8.4f} {a[1] / strong:7.2f} {b[1] / strong:7.2f} {c[1] / strong:7.2f}"
                print(f"{head} | {flats} | {strongs} | {a[4]:12s} | {a[3]}; {b[3]}; {c[3]}", flush=True)
    print("-- the ray fan against Kirchhoff (f 25 w0 1: the same f/w as f 50 w0 2)")
    f, t, w0 = 25.0, 4.0, 1.0
    radius = f * (n - 1.0)
    _, back = R.cylinder_scene(WL, w0, -1e-6, radius, t, n, half=2.8 * w0)
    bfl = f - t / n + t
    for s in (t + 0.5 * (bfl - t), t + 0.9 * (bfl - t), bfl, t + 1.5 * (bfl - t)):
        y = np.linspace(-0.1, 0.1, 2001) if abs(s - bfl) < 0.5 else np.linspace(-3.0, 3.0, 1201)
        _, flux = R.flux_marginal(back, y, float(s), 1.0, k0, delta=0.08)
        rays = ray_width(radius, t, n, w0, float(s))
        print(f"  f {f} w0 {w0} s {s:6.2f}: Kirchhoff {R.moments(y, flux)[1]:.5f} rays {rays:.5f}", end="")
        print(f" power {flux.sum() * (y[1] - y[0]):.4f} of {w0 * math.sqrt(math.pi / 2):.4f}")


def rotated_cylinder(radius: float, t: float, tz: float, *, half: float, tail: float):
    """The same plano-convex cylinder inside a COORDBRK pair at ``tz`` degrees about z."""
    parm = tuple((i, 0.0) for i in range(9))
    breaks = ((1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0))
    surfaces = (
        make_surface(0, "STANDARD", thickness=math.inf),
        make_surface(1, "COORDBRK", parm=(*breaks, (5, tz), (6, 0.0)), thickness=0.0),
        make_surface(2, "TOROIDAL", curv=1.0 / radius, parm=parm, thickness=t, glass_name="N-BK7", semi_diameter=half),
        make_surface(3, "STANDARD", thickness=0.0, semi_diameter=half),
        make_surface(4, "COORDBRK", parm=(*breaks, (5, -tz), (6, 1.0)), thickness=tail),
        make_surface(5, "STANDARD", thickness=0.0),
    )
    return build_system(surfaces, wavelengths_um=(WL,), stop_index=None, enpd_mm=None)


def along_axes(f, tz: float) -> tuple[float, float]:
    """2 sigma along the cylinder's flat and powered axes, from the 2-D intensity on the field's own frame."""
    x, y = axes(f)
    xx, yy = np.meshgrid(x, y)
    m = np.asarray(f.frame.matrix, dtype=np.float64)
    gx, gy = xx * m[0, 0] + yy * m[0, 1], xx * m[1, 0] + yy * m[1, 1]
    i = np.abs(np.asarray(f.u, np.complex128)) ** 2
    i = i / i.sum()
    c, s = math.cos(math.radians(tz)), math.sin(math.radians(tz))
    best = None
    for sense in (1.0, -1.0):  # which way tz turns is a label: the sense that makes the powered axis the narrower
        xi = c * gx + sense * s * gy
        eta = -sense * s * gx + c * gy
        wide, narrow = 2.0 * math.sqrt(float((i * xi * xi).sum())), 2.0 * math.sqrt(float((i * eta * eta).sum()))
        if best is None or narrow < best[1]:
            best = (wide, narrow)
    return best


def sec_rotated() -> None:
    """The catalogue cylinder turned about z: does v1.1's routing fit rescue it, and what do CF1 and CF2 do?"""
    e1i = lane()
    n = n_glass()
    f, t, w0 = 25.0, 4.0, 1.0
    radius = f * (n - 1.0)
    bfl = f - t / n + t
    planes = (0.7 * t, t + 0.5 * (bfl - t), t + 0.9 * (bfl - t), t + 1.5 * (bfl - t))
    print(f"f {f} t {t} w0 {w0}, waist on the lens: widths along the cylinder's axes, /truth")
    print("tz s | flat: v1.1 CF1 CF2 | strong: truth, v1.1 CF1 CF2 | warnings of v1.1")
    for tz in (1.0, 5.0, 30.0, 45.0, 90.0):
        system = rotated_cylinder(radius, t, tz, half=5.0, tail=1.6 * f)
        rows = {}

        def run(tag, system=system, tz=tz, rows=rows):
            session, cache = open_session(system, laser(w0, 0.0), GRID_USER)
            for s in planes:
                fld = cache.at(float(s))
                rows[(tag, s)] = (*along_axes(fld, tz), codes(session.section_at(float(s)).warnings))
            session.close()

        failed = []
        for tag, route_too in (("v11", None), ("cf1", False), ("cf2", True)):
            try:
                if route_too is None:
                    run(tag)
                else:
                    with e1i.counterfactual(route_too=route_too):
                        run(tag)
            except RuntimeError as exc:
                failed.append(tag)
                print(f" {tz:5.1f} {tag} build failed: {str(exc)[:110]}", flush=True)
                for s in planes:
                    rows[(tag, s)] = (math.nan, math.nan, "failed")
        for s in planes:
            strong = ray_width(radius, t, n, w0, float(s))
            a, b, c = rows[("v11", s)], rows[("cf1", s)], rows[("cf2", s)]
            flat = f"{a[0] / w0:6.2f} {b[0] / w0:6.2f} {c[0] / w0:6.2f}"
            pow_axis = f"{strong:7.4f} {a[1] / strong:6.2f} {b[1] / strong:6.2f} {c[1] / strong:6.2f}"
            print(f" {tz:5.1f} {s:6.2f} | {flat} | {pow_axis} | {a[2]}", flush=True)


# ------------------------------------------------------------------------------------------------------------- phase


def row_phase(f):
    """The v1.1 complex field along x through the axis, the reference phase put back."""
    x, _ = axes(f)
    line = np.asarray(f.u, np.complex128)[f.u.shape[0] // 2]
    zero = np.zeros_like(x)
    if f.representation == "sphere_exact":
        line = line * np.exp(1j * sphere_exact_phase(x, zero, f.ref_R, f.k0_per_mm, f.n))
    elif f.representation == "sphere_quad":
        q = np.linalg.inv(f.ref_Q).real
        line = line * np.exp(-0.5j * f.k0_per_mm * q[0, 0] * x * x)
    return x, line


def weighted_rms_waves(line, exact, weight) -> float:
    piston = np.angle((line * np.conj(exact) * weight).sum())
    diff = np.angle(line * np.conj(exact) * np.exp(-1j * piston))
    return math.sqrt(float((weight * diff * diff).sum() / weight.sum())) / (2.0 * math.pi)


def sec_phase() -> None:
    """Phase of the flat axis against the analytic Gaussian: v1.1 and CF1. The lane says 0.16 and 0.0003 waves."""
    n = n_glass()
    e1i = lane()
    k0 = 2.0 * math.pi / (WL * 1e-3)

    def run(tag):
        for w0, waist in ((1.0, -10.0), (1.0, -100.0)):
            session, cache = open_session(cyl_tz(0.0), laser(w0, waist), GRID_USER)
            z_r = math.pi * w0 * w0 / (WL * 1e-3)
            for s in (2.7, 13.0, 43.0):
                f = cache.at(s)
                x, line = row_phase(f)
                q = complex(-waist + (s / n if s <= 3.0 else 3.0 / n + (s - 3.0)), z_r)
                exact = np.exp(-0.5j * k0 * x * x / q)  # q is the reduced parameter: k0 in every medium
                rms = weighted_rms_waves(line, exact, np.abs(exact) ** 2)
                print(f" {tag} w0 {w0} waist {waist:6.1f} s {s:5.1f}: RMS {rms:.4f} waves, rep {f.representation}")
            session.close()

    run("v1.1")
    with e1i.counterfactual():
        run("CF1")
    print("planted: a truth with a wrong curvature (R 1000 mm) must trip the estimator")
    session, cache = open_session(cyl_tz(0.0), laser(1.0, -100.0), GRID_USER)
    x, line = row_phase(cache.at(43.0))
    exact = np.exp(-0.5j * k0 * x * x / complex(100.0 + 3.0 / n + 40.0, math.pi / (WL * 1e-3)))
    exact = exact * np.exp(-0.5j * k0 * x * x / 1000.0)
    print(f"  phase RMS {weighted_rms_waves(line, exact, np.exp(-2.0 * x * x)):.3f} waves")
    session.close()


SECTIONS = {
    "refcheck": sec_refcheck,
    "flat": sec_flat,
    "ghost": sec_ghost,
    "strong": sec_strong,
    "chain": sec_chain,
    "axis": sec_axis,
    "default": sec_default,
    "jump": sec_jump,
    "flip": sec_flip,
    "pose": sec_pose,
    "behind": sec_behind,
    "reach": sec_reach,
    "elliptic": sec_elliptic,
    "cf": sec_cf,
    "bits": sec_bits,
    "rod": sec_rod,
    "rodfine": sec_rodfine,
    "filedefault": sec_filedefault,
    "catalogue": sec_catalogue,
    "rotated": sec_rotated,
    "phase": sec_phase,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("section", nargs="+", choices=sorted(SECTIONS))
    args = parser.parse_args()
    with common.cpu_slots(1):
        for name in args.section:
            t0 = time.monotonic()
            print(f"==== {name}", flush=True)
            SECTIONS[name]()
            print(f"==== {name}: {time.monotonic() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
