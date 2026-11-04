"""Verifier p0-v-cyl, E1c part: v1.1 with a hard-edged disc against the Rayleigh-Sommerfeld sum of ``p0-v-cyl_disc.py``.

Plan line 399. From the worktree root::

    uv run python scripts/bench_p0/verify/p0-v-cyl_e1c.py check
    uv run python scripts/bench_p0/verify/p0-v-cyl_e1c.py ideal
    uv run python scripts/bench_p0/verify/p0-v-cyl_e1c.py lens
    uv run python scripts/bench_p0/verify/p0-v-cyl_e1c.py truth
    uv run python scripts/bench_p0/verify/p0-v-cyl_e1c.py clipped
    uv run python scripts/bench_p0/verify/p0-v-cyl_e1c.py window

``check`` needs no ``optray``: it runs the reference against closed forms and plants defects in it. ``ideal`` is the
rigorous case: a PARAXIAL lens with a disc, where the boundary data is exact, hard edge included. ``lens`` is AL100200G,
where the boundary data comes from my own meridional rays (what that can and can't claim: ``p0-v-cyl_disc.py``).
"""

from __future__ import annotations

import argparse
import importlib
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import numpy as np  # noqa: E402

D = importlib.import_module("p0-v-cyl_disc")

WL = 0.532  # the file's primary wavelength, where AL100200G is diffraction limited


def n_bk7(wl_um: float) -> float:
    return importlib.import_module("p0-v-cyl_ref").n_bk7(wl_um)


def sec_check() -> None:
    k = 2.0 * math.pi / (WL * 1e-3)
    print("-- uniform disc on axis against the exact formula, small, mid and large")
    for a, z in ((0.05, 1.0), (1.0, 10.0), (5.0, 100.0), (42.5, 200.0), (42.5, 20.0), (100.0, 50.0)):
        got = D.rs_disc(D.plane_uniform(a, k), [0.0], z)[0]
        want = D.uniform_axis_exact(a, z, k)
        print(f"  a {a:6.2f} z {z:6.1f}: |RS - exact| = {abs(got - want):.2e} (|exact| {abs(want):.3f})")
    print("-- off axis: power through the plane behind a disc, Parseval against the disc's own power")
    a, z = 0.5, 50.0
    x = np.linspace(0.0, 3.0, 601)
    u = D.rs_disc(D.plane_uniform(a, k), x, z)
    print(
        f"  a {a} z {z}: 2 pi int |U|^2 r dr = {2.0 * np.pi * np.trapezoid(np.abs(u) ** 2 * x, x):.5f}"
        f", disc {np.pi * a * a:.5f}"
    )
    print("-- a perfect sphere at NA 0.196: peak against the closed form, first zero against the Airy pattern")
    a, f = 20.0, 100.0
    p = D.plane_sphere(a, f, k)
    peak = abs(D.rs_disc(p, [0.0], f)[0]) ** 2
    print(
        f"  peak {peak:.6e}, closed form (k f ln(1 + a^2/f^2)/2)^2"
        f" = {(k * f * 0.5 * math.log(1.0 + (a / f) ** 2)) ** 2:.6e}"
    )
    na = a / math.hypot(a, f)
    x_zero = 0.6098 * WL * 1e-3 / na
    xs = np.linspace(0.9, 1.1, 21) * x_zero
    i = np.abs(D.rs_disc(p, xs, f)) ** 2 / peak
    print(f"  first minimum at x / (0.61 lambda / NA) = {xs[np.argmin(i)] / x_zero:.3f}, value {i.min():.1e}")
    print("-- planted defects (each must move the number above by far more than its error)")
    good = D.rs_disc(D.plane_uniform(42.5, k), [0.0], 200.0)[0]
    bad = D.rs_disc(D.plane_uniform(42.5, 1.001 * k), [0.0], 200.0)[0] * np.exp(1j * 0.001 * k * 200.0)
    print(f"  k + 0.1 %: moves it by {abs(bad - good):.2e}")
    p_bad = D.plane_sphere(a, f * 1.001, k)
    print(f"  sphere radius + 0.1 %: focus peak {abs(D.rs_disc(p_bad, [0.0], f)[0]) ** 2 / peak:.4f} of the right one")
    print("-- AL100200G boundary data: the wavefront against the sphere, the rim")
    n = n_bk7(WL)
    ex = D.al100200g_exit(WL, n)
    f_b = -ex.rho[1:] / np.tan(np.arcsin(ex.sin_air[1:]))
    print(
        f"  rim rho {ex.rho[-1]:.4f} (file's semi-diameter 41.0568), sin theta {abs(ex.sin_air[-1]):.4f}"
        ", ray intercepts behind the flat: "
        f"{f_b[10]:.4f} ... {f_b[-1]:.4f} (file's image gap 187.4963)"
    )
    z_f = float(f_b[len(f_b) // 2])
    opl_total = ex.opl + np.hypot(ex.rho, z_f)
    print(
        f"  OPL to the point at {z_f:.4f} behind the flat:"
        f" peak to valley {1e6 * (opl_total.max() - opl_total.min()):.1f} nm"
    )
    print(f"  amp 0 / 20 / 40 mm: {ex.amp(np.array([1e-6, 20.0, 40.0]))}")


def row_total(f):
    """The +x row through the axis, reference phase put back: (x, field). The formulas are the contract's (D18, D10)."""
    from optray.contracts.wave_types import sphere_exact_phase

    ny, nx = f.u.shape
    i0 = nx // 2
    x = (np.arange(nx) - i0) * f.dx
    line = np.asarray(f.u, np.complex128)[ny // 2]
    zero = np.zeros_like(x)
    if f.representation == "sphere_exact":
        line = line * np.exp(1j * sphere_exact_phase(x, zero, f.ref_R, f.k0_per_mm, f.n))
    elif f.representation == "sphere_quad":
        q = np.linalg.inv(f.ref_Q).real
        line = line * np.exp(-0.5j * f.k0_per_mm * q[0, 0] * x * x)
    return x[i0:], line[i0:]


def compare(f, plane, z, x_max, *, n_points=100):
    """On the +x row, within x_max: intensity rel L2 (area weighted, one common scale), the I-weighted phase RMS after
    one piston, and the piston against RS's envelope ``U exp(+ikz)`` (rad)."""
    x, got = row_total(f)
    keep = np.flatnonzero(x <= x_max)
    keep = keep[:: max(1, keep.size // n_points)]
    xk = x[keep]
    ref = D.rs_disc(plane, xk, z) * np.exp(1j * plane.k * z)
    got = got[keep]
    area = np.maximum(xk, 0.25 * f.dx)
    weight = np.abs(ref) ** 2 * area
    scale = float((np.abs(got) ** 2 * area).sum() / (np.abs(ref) ** 2 * area).sum())
    i_err = float(np.linalg.norm((np.abs(got) ** 2 / scale - np.abs(ref) ** 2) * np.sqrt(area)))
    i_err /= float(np.linalg.norm(np.abs(ref) ** 2 * np.sqrt(area)))
    piston = float(np.angle((got * np.conj(ref) * weight).sum()))
    diff = np.angle(got * np.conj(ref) * np.exp(-1j * piston))
    rms = math.sqrt(float((weight * diff * diff).sum() / weight.sum()))
    return i_err, rms, scale, piston, xk.size


def beam_reach(a: float, f: float, delta: float, wl_um: float) -> float:
    """Half-width of the row to compare: past the geometric cone by a few Airy radii."""
    return 1.15 * a * abs(delta) / f + 6.0 * wl_um * 1e-3 * f / (2.0 * a)


def ideal_scene(f_mm: float, a: float, tail: float, wl_um: float):
    from optray.contracts.zmx_types import build_system, make_surface, paraxial_surface

    surfaces = (
        make_surface(0, "STANDARD", thickness=math.inf),
        paraxial_surface(1, f_mm, tail, aperture_radius_mm=a, is_stop=True),
        make_surface(2, "STANDARD", thickness=0.0),
    )
    return build_system(surfaces, wavelengths_um=(wl_um,), stop_index=1)


def open_session(system, source, grid=None):
    from optray.engine.session import Session

    session = Session()
    if grid is not None:
        session.set_grid(grid)
    session.set_system(system)
    session.set_source(source)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 900.0:
        st = session.cache_status()
        if st.state == "ready":
            return session, session._full
        if st.state in ("failed", "cancelled"):
            raise RuntimeError(f"{st.state}: {st.message}")
        time.sleep(0.02)
    raise TimeoutError


def row_cells(field, i_err, rms, piston, scale, n_pts) -> str:
    grid = f"{field.representation:12s} {field.u.shape[1]:5d} {field.dx:.5f}"
    return f"{grid} | {i_err:8.4f} {rms:7.4f} {piston:7.3f} {scale:8.4f} n{n_pts}"


def sec_ideal() -> None:
    """A PARAXIAL lens with a hard-edged aperture on it and a laser waist on the lens: the boundary data is exact. Every
    plane is judged by RS: intensity rel L2, phase RMS (rad), absolute piston against RS's envelope."""
    from optray.contracts.source_imaging_types import LaserSource

    wl = 0.6328
    k = 2.0 * math.pi / (wl * 1e-3)
    print("f a r/w delta | rep N dx | I rel L2, phase RMS rad, piston rad, power scale | warnings")
    cases = ((200.0, 42.5, 1.0), (200.0, 20.0, 1.0), (200.0, 20.0, 1.5), (200.0, 20.0, 2.0), (200.0, 20.0, 3.0))
    cases += ((200.0, 5.0, 1.0), (50.0, 5.0, 1.0))
    for f_mm, a, r_over_w in cases:
        w0 = a / r_over_w
        session, cache = open_session(ideal_scene(f_mm, a, 1.5 * f_mm, wl), LaserSource(wl, (w0, w0), 0.0, (1.0, 1.0)))
        plane = D.plane_paraxial(a, f_mm, k, amp=lambda r, w=w0: np.exp(-((r / w) ** 2)))
        for frac in (-0.5, -0.1, -0.02, -0.002, 0.0, 0.002, 0.02, 0.1, 0.25):
            delta = frac * f_mm
            s = f_mm + delta
            field = cache.at(s)
            i_err, rms, scale, piston, n_pts = compare(field, plane, s, beam_reach(a, f_mm, delta, wl))
            warn = sorted({w[0] for w in session.section_at(s).warnings})
            cells = row_cells(field, i_err, rms, piston, scale, n_pts)
            print(f" {f_mm:5.0f} {a:5.1f} {r_over_w:4.1f} {delta:7.2f} | {cells} | {warn}", flush=True)
        session.close()


def sec_lens() -> None:
    """AL100200G: v1.1 through its a2 map to the planes around the focus, RS from my boundary data on the flat back."""
    from optray.contracts.source_imaging_types import PlaneWaveSource
    from optray.zmx.load import load_zmx

    wl = WL
    ex = D.al100200g_exit(wl, n_bk7(wl))
    f_b = 187.4965
    system = load_zmx(common.zmx_path("AL100200G.zmx")).system
    plane = ex.plane()
    a = float(ex.rho[-1])
    print(f"AL100200G, lambda {wl}, rim on the flat back {a:.4f}, focus {f_b} behind it; source a plane-wave disc D 85")
    print("delta | rep N dx | I rel L2, phase RMS rad, piston rad, power scale | warnings")
    session, cache = open_session(system, PlaneWaveSource(wl, 85.0))
    for delta in (-1.0, -0.3, -0.1, -0.05, 0.0, 0.05, 0.1, 0.3, 1.0):
        s = 19.0 + f_b + delta
        if s > session.s_range()[1]:
            continue
        field = cache.at(s)
        i_err, rms, scale, piston, n_pts = compare(field, plane, s - 19.0, beam_reach(a, f_b, delta, wl), n_points=60)
        warn = sorted({w[0] for w in session.section_at(s).warnings})
        print(f" {delta:7.2f} | {row_cells(field, i_err, rms, piston, scale, n_pts)} | {warn}", flush=True)
    session.close()


def sphere_setup(u, dx: float, radius: float, wl: float, w_pilot: float):
    """A field on an exact sphere converging ``radius`` downstream, with the Gaussian pilot of width ``w_pilot``."""
    from optray.contracts.optics_types import Frame
    from optray.contracts.wave_types import Field, PilotState

    frame = Frame(tuple(tuple(float(v) for v in row) for row in np.eye(4)))
    field = Field(u.astype(np.complex64), dx, dx, wl, 1.0, 0.0, "sphere_exact", None, (-radius, -radius), frame)
    q_inv = 1.0 / -radius - 1j * (wl * 1e-3) / (math.pi * w_pilot * w_pilot)
    return field, PilotState(np.diag([1.0 / q_inv, 1.0 / q_inv]), 0.0, 1.0, wl, frame)


def pop4_for(n_grid: int):
    from optray.contracts.wave_types import GridSpec
    from optray.wave.propagators.pop4 import Pop4

    return Pop4(grid=GridSpec(n=n_grid, preview_n=n_grid))


def hard_edge(n_grid: int, dx: float, a: float, amp=None):
    """A disc with its edge antialiased over one pixel, as a sampled hard edge has to be; ``amp`` of the radius."""
    c = (np.arange(n_grid) - n_grid // 2) * dx
    r = np.hypot(*np.meshgrid(c, c))
    disc = np.clip(0.5 + (a - r) / dx, 0.0, 1.0)
    return disc if amp is None else disc * amp(r)


def sec_truth() -> None:
    """A true hard disc on an exact sphere, no lens, no a2: v1.1's pop4 against RS on the +x row. The lane's cones."""
    from optray.contracts.wave_types import Medium

    print("NA a R wl N dz_um | rep N dx | I rel L2, phase RMS rad, piston rad, power scale | warnings")
    cases = (
        (41.0568, 187.4957, 0.532, 1024, (-1000.0, -300.0, -50.0, 0.0, 15.0, 50.0, 300.0, 1000.0)),
        (5.0, 100.0, 0.5876, 512, (-10000.0, -1000.0, 0.0, 300.0, 1000.0, 10000.0)),
        (1.25, 100.0, 0.6328, 512, (-10000.0, 0.0, 3000.0, 10000.0)),
    )
    for a, radius, wl, n_grid, planes in cases:
        na = a / math.hypot(a, radius)
        dx = 2.0 * a / (0.8 * n_grid)
        k = 2.0 * math.pi / (wl * 1e-3)
        field, pilot = sphere_setup(hard_edge(n_grid, dx, a), dx, radius, wl, a)
        plane = D.plane_sphere(a, radius, k)
        pop = pop4_for(n_grid)
        for dz_um in planes:
            z = radius + dz_um * 1e-3
            res = pop(field, pilot, z, Medium(1.0, None))
            reach = 1.2 * na / math.sqrt(1.0 - na * na) * abs(dz_um * 1e-3) + 2.0 * 0.61 * wl * 1e-3 / na
            i_err, rms, scale, piston, n_pts = compare(res.field, plane, z, reach, n_points=60)
            warn = sorted({w[0] for w in res.warnings})
            cells = row_cells(res.field, i_err, rms, piston, scale, n_pts)
            print(f" {na:.4f} {a} {radius} {wl} {n_grid} {dz_um:9.0f} | {cells} | {warn}", flush=True)


def sec_clipped() -> None:
    """A Gaussian cut by a hard edge at r/w on the fast cone, on the sphere, at planes m zR: the lane's table of worst
    RMS over the planes (0.123 at r/w 1, 0.040 at 1.5, 0.010 at 2, 0.004 at 3), with RS as the truth."""
    from optray.contracts.wave_types import Medium

    a_max, radius, wl, n_grid = 41.0568, 187.4957, 0.532, 1024
    k = 2.0 * math.pi / (wl * 1e-3)
    pop = pop4_for(n_grid)
    print("r/w w a | worst phase RMS, worst I rel L2 over m = +-1.5, +-3, +-10, +-30 zR | per plane: m RMS")
    for clip in (1.0, 1.5, 2.0, 3.0):
        w = a_max / max(clip, 1.5)
        a = clip * w
        half = max(1.25 * clip, 3.0) * w
        dx = 2.0 * half / n_grid
        field, pilot = sphere_setup(hard_edge(n_grid, dx, a, lambda r, w=w: np.exp(-((r / w) ** 2))), dx, radius, wl, w)
        plane = D.plane_sphere(a, radius, k, amp=lambda r, w=w: np.exp(-((r / w) ** 2)))
        z_r = (wl * 1e-3) / math.pi * (radius / w) ** 2
        na = a / math.hypot(a, radius)
        rows = []
        for m in (1.5, 3.0, 10.0, 30.0, -1.5, -3.0, -10.0, -30.0):
            z = radius + m * z_r
            res = pop(field, pilot, z, Medium(1.0, None))
            reach = 1.2 * na / math.sqrt(1.0 - na * na) * abs(m * z_r) + 2.0 * 0.61 * wl * 1e-3 / na
            i_err, rms, _, _, _ = compare(res.field, plane, z, reach, n_points=40)
            rows.append((m, rms, i_err))
        per_plane = " ".join(f"{m:+.1f}:{rms:.4f}" for m, rms, _ in rows)
        worst_rms, worst_i = max(r[1] for r in rows), max(r[2] for r in rows)
        print(f" {clip:3.1f} {w:7.3f} {a:7.3f} | {worst_rms:.4f} {worst_i:.4f} | {per_plane}", flush=True)


def table_plane(half, rho, amp, phase, k: float):
    """Boundary data from a radial table of amplitude and unwrapped phase."""
    grad = np.gradient(phase, rho)
    return D.DiscPlane(
        half,
        lambda s: np.interp(s, rho, amp),
        lambda s: np.interp(s, rho, phase),
        lambda s: np.interp(s, rho, grad),
        k,
    )


def sec_window() -> None:
    """Does cutting the steep light cure the leg? My own version of the lane's claim, without its helpers: the field at
    the plane where the concentric leg starts (focus + zR of the disc's pilot), by RS; cut or not above sin(theta_ref) =
    0.3; v1.1's pop4 from that plane; judged against RS from the same cut field. The lane's numbers on this cone: 0.106
    to 0.040 at +1000 um, 0.203 to 0.016 at +10000 um."""
    from optray.contracts.optics_types import Frame
    from optray.contracts.wave_types import Field, Medium, PilotState

    a, radius, wl, n_grid = 5.0, 100.0, 0.5876, 512
    k = 2.0 * math.pi / (wl * 1e-3)
    na = a / math.hypot(a, radius)
    z_r = (wl * 1e-3) / math.pi * (radius / a) ** 2
    r_h = z_r
    z0 = radius + r_h
    r_c = 0.3 * r_h / math.sqrt(1.0 - 0.09)
    hw = 4.0 * r_c
    rho = np.linspace(0.0, hw, 2001)
    u = D.rs_disc(D.plane_sphere(a, radius, k), rho, z0)
    amp, phase = np.abs(u), np.unwrap(np.angle(u)) + k * z0
    dx = 2.0 * hw / n_grid
    c = (np.arange(n_grid) - n_grid // 2) * dx
    r = np.hypot(*np.meshgrid(c, c))
    grid_u = np.interp(r, rho, amp, right=0.0) * np.exp(1j * np.interp(r, rho, phase))
    frame = Frame(tuple(tuple(float(v) for v in row) for row in np.eye(4)))
    q_inv = 1.0 / complex(r_h, z_r)
    pilot = PilotState(np.diag([1.0 / q_inv, 1.0 / q_inv]), 0.0, 1.0, wl, frame)
    print(
        f"a {a} R {radius} wl {wl} NA {na:.3f}: start at focus + zR = {z_r * 1e3:.1f} um, r_c {r_c:.4f}, half {hw:.4f}"
    )
    print("end_um cut | rep N dx | I rel L2, phase RMS rad, piston rad, power scale | warnings")
    for dz_end_um in (1000.0, 10000.0):
        d = radius + dz_end_um * 1e-3 - z0
        for tag, cut_at in (("uncut", math.inf), ("cut", r_c)):
            finite = math.isfinite(cut_at)
            t = np.clip((r - cut_at) / (0.25 * cut_at), 0.0, 1.0) if finite else np.zeros_like(r)
            field_u = grid_u * (0.5 * (1.0 + np.cos(np.pi * t)))
            field = Field(field_u.astype(np.complex64), dx, dx, wl, 1.0, 0.0, "plane", None, None, frame)
            res = pop4_for(n_grid)(field, pilot, d, Medium(1.0, None))
            tt = np.clip((rho - cut_at) / (0.25 * cut_at), 0.0, 1.0) if finite else np.zeros_like(rho)
            start_plane = table_plane(hw, rho, amp * (0.5 * (1.0 + np.cos(np.pi * tt))), phase, k)
            reach = 1.2 * na / math.sqrt(1.0 - na * na) * abs(dz_end_um * 1e-3) + 2.0 * 0.61 * wl * 1e-3 / na
            i_err, rms, scale, piston, n_pts = compare(res.field, start_plane, d, reach, n_points=40)
            warn = sorted({w[0] for w in res.warnings})
            print(
                f"  {dz_end_um:8.0f} {tag:6s} | {row_cells(res.field, i_err, rms, piston, scale, n_pts)} | {warn}",
                flush=True,
            )


SECTIONS = {
    "check": sec_check,
    "ideal": sec_ideal,
    "lens": sec_lens,
    "truth": sec_truth,
    "clipped": sec_clipped,
    "window": sec_window,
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
