"""Verifier p0-v-time: L1' on S-TS, own reference, inside and outside the frames the lanes checked (plan 6.4b, 282).

Own numpy reference: mirrors reflect a detector point into the straight space of the source (plan coordinates of 6.4b);
behind the ideal lens an emitter is a plane wave of direction (-x_e, -y_e, f), its beam a Gaussian about the ray
that left along the source axis (F41). Sum over a dense emitter grid and a dense spectrum. No `proto.*`, no
`references.py` there.

Sections:
  table   the 6.4b table of V(Delta, d) by own dense integrals, against the plan's printed numbers
  tau     accel.EmitterRays against the analytic tilt, at small, mid and large emitter offset
  frames  L0, L1' + L3 and plain L1 + L3 against each other and the own reference, on small grids, frames past the
          scene's a = 0.2 mm and d = 1391 um as well

Re-run: uv run python scripts/bench_p0/verify/p0-v-time_ts.py table tau frames
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import numpy as np  # noqa: E402

F_MM = 100.0
THETA = 0.02
W_MM = 2.0
LAM0, DLAM = 0.53, 0.03


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


R = _load("p0-v-time_refs")


def spectrum(half_s: float = 6.0, n: int = 257) -> tuple[np.ndarray, np.ndarray]:
    sig0, _, ss, _ = R.band()
    sig = np.linspace(sig0 - half_s * ss, sig0 + half_s * ss, n)
    w = R.s_sigma(sig)
    w[0] *= 0.5
    w[-1] *= 0.5
    return sig, w / w.sum()


def table() -> None:
    """Plan 6.4b: V(Delta, d) = |int S (1/a) int exp(i 2 pi (Delta cos a + d sin a) / lam) dx_e dlam|, a = 0.2, f ="
    " 100."""
    printed = {
        0: (1.0000, 0.8496, 0.5222, 0.0769, 0.0001),
        66: (0.9009, 0.7655, 0.4707, 0.0694, 0.0001),
        133: (0.6338, 0.5388, 0.3319, 0.0493, 0.0000),
        265: (0.0000, 0.0116, 0.0143, 0.0042, 0.0000),
        400: (0.2094, 0.1784, 0.1105, 0.0168, 0.0000),
        663: (0.1250, 0.1069, 0.0669, 0.0105, 0.0000),
        1391: (0.0395, 0.0350, 0.0241, 0.0051, 0.0000),
    }
    sig, w = spectrum(n=513)
    alpha = ((np.arange(4001) + 0.5) / 4001 - 0.5) * 0.2 / F_MM
    worst = 0.0
    print("6.4b table: own value (printed), usage of 0.02 max(V, 0.2)")
    for d_um, row in printed.items():
        cells = []
        for delta, value in zip((0.0, 2.0, 4.0, 8.0, 16.0), row, strict=True):
            path = delta * np.cos(alpha) + d_um * np.sin(alpha)
            total = 0.0 + 0.0j
            for start in range(0, alpha.size, 512):
                total += complex(np.sum(np.exp(2j * np.pi * np.outer(path[start : start + 512], sig)) @ w))
            v = abs(total) / alpha.size
            use = abs(v - value) / (0.02 * max(v, 0.2))
            worst = max(worst, use)
            cells.append(f"{v:.4f}({value:.4f})")
        print(f"  d {d_um:5d}: " + " ".join(cells))
    print(f"  worst usage of the printed table against the own integral: {worst:.3f}")


def _reflect(p: np.ndarray, centre, normal) -> np.ndarray:
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    return p - 2.0 * ((p - np.asarray(centre, dtype=np.float64)) @ n)[..., None] * n


def unfold_ts(d_um: float, delta_t_mm: float, n_det: int, half_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """D1 points in the straight space of the source, arm A and arm B (plan 6.4b)."""
    length = 100.0
    d_mm = d_um * 1e-3
    n45 = (1.0, -1.0, 0.0)
    pitch = 2.0 * half_mm / n_det
    axis = (np.arange(n_det) - n_det // 2) * pitch
    u, v = np.meshgrid(axis, axis)
    p = np.stack([np.full(u.shape, length + 50.0), length + u, -v], axis=-1)  # D1: normal -x, u = +y, v = n x u = -z
    arm_a = [
        ((length + d_mm, 0.0, 0.0), n45),
        ((length, 35.0, 0.0), (0.0, -1.0, 1.0)),
        ((length, 35.0, 30.0), (0.0, 1.0, -1.0)),
        ((length, 65.0, 30.0), (0.0, -1.0, -1.0)),
        ((length, 65.0, 0.0), (0.0, 1.0, 1.0)),
        ((length, length, 0.0), n45),
    ]
    arm_b = [
        ((0.0, 0.0, 0.0), n45),
        ((0.0, length, 0.0), n45),
        ((35.0, length, 0.0), (-1.0, 0.0, 1.0)),
        ((35.0, length, 30.0 + delta_t_mm), (1.0, 0.0, -1.0)),
        ((65.0, length, 30.0 + delta_t_mm), (-1.0, 0.0, -1.0)),
        ((65.0, length, 0.0), (1.0, 0.0, 1.0)),
    ]
    out = []
    for arm in (arm_a, arm_b):
        q = p
        for centre, normal in reversed(arm):
            q = _reflect(q, centre, normal)
        out.append(q)
    return out[0], out[1]


def own_ts(d_um: float, delta_t_mm: float, a_mm: float, b_mm: float, n_det: int, half_mm: float, mx: int, my: int):
    """I_a, I_b and the mutual term (coefficient 1/4). Source axis +x; emitter x along +y, y along +z (the scene's)."""
    pa, pb = unfold_ts(d_um, delta_t_mm, n_det, half_mm)
    sig, w = spectrum()
    sig0 = 1.0 / LAM0
    # A carrier-free table of gamma, with a step of a thousandth of the coherence length.
    span = 300.0
    grid = np.arange(-span, span, 8.26 / 1000.0)
    tab = np.empty(grid.size, np.complex128)
    for start in range(0, grid.size, 2048):
        chunk = grid[start : start + 2048]
        tab[start : start + 2048] = np.exp(-2j * np.pi * np.outer(chunk, sig - sig0)) @ w
    lens = np.array([-50.0, 0.0, 0.0])
    xs = ((np.arange(mx) + 0.5) / mx - 0.5) * a_mm
    ys = ((np.arange(my) + 0.5) / my - 0.5) * b_mm
    ia = np.zeros(pa.shape[:2])
    ib = np.zeros(pa.shape[:2])
    mutual = np.zeros(pa.shape[:2], np.complex128)
    ra, rb = pa - lens, pb - lens
    za, zb = ra[..., 0], rb[..., 0]
    xa, ya, xb, yb = ra[..., 1], ra[..., 2], rb[..., 1], rb[..., 2]
    for xe in xs:
        for ye in ys:
            norm = math.sqrt(F_MM**2 + xe**2 + ye**2)
            ua = np.exp(-((xa - xe * (1.0 - za / F_MM)) ** 2 + (ya - ye * (1.0 - za / F_MM)) ** 2) / W_MM**2)
            ub = np.exp(-((xb - xe * (1.0 - zb / F_MM)) ** 2 + (yb - ye * (1.0 - zb / F_MM)) ** 2) / W_MM**2)
            path = ((za - zb) * F_MM - (xa - xb) * xe - (ya - yb) * ye) / norm * 1e3
            env = np.interp(path, grid, tab.real) + 1j * np.interp(path, grid, tab.imag)
            ia += ua * ua
            ib += ub * ub
            mutual += ua * ub * env * np.exp(-2j * np.pi * sig0 * path)
    count = mx * my
    return 0.25 * ia / count, 0.25 * ib / count, 0.25 * mutual / count, (za - zb) * 1e3


def tau() -> None:
    from proto import accel
    from proto.bridge import run_arm
    from proto.fringe_job import JobConfig, plan_job

    from tests.data import bench_scenes as bs

    print("EmitterRays.fit against the analytic plane-wave tilt: tau_a(P) = (P' - lens) . (d(e) - d(0)) in um")
    scene = bs.s_ts(1391.0, bs.delta_t_for_opd_mm(0.0, 1391.0))
    plan = plan_job(
        scene,
        JobConfig(
            field_n=128, det_n=128, levels=frozenset({"L1", "L1p", "L2", "L3", "L4"}), n_env=1, surface_model="straight"
        ),
    )
    _ = run_arm
    for k, arm in enumerate(plan.arms):
        fit = arm.rays.fit(np.array([[0.1, 0.0], [0.1, 0.1], [0.5, 0.0], [1.5, 0.0], [5.0, 0.0]]))
        xi, eta = arm.tau_basis
        n = xi.shape[0]
        det_half = scene.detector.half_width_mm
        pa, pb = unfold_ts(1391.0, bs.delta_t_for_opd_mm(0.0, 1391.0), n, det_half)
        p = (pa if k == 0 else pb) - np.array([-50.0, 0.0, 0.0])
        for e, (xe, ye) in enumerate(((0.1, 0.0), (0.1, 0.1), (0.5, 0.0), (1.5, 0.0), (5.0, 0.0))):
            norm = math.sqrt(F_MM**2 + xe**2 + ye**2)
            analytic = (p[..., 0] * (F_MM / norm - 1.0) - p[..., 1] * xe / norm - p[..., 2] * ye / norm) * 1e3
            got = accel.tau_values(fit.coeffs[e], xi, eta)
            shift = np.mean(got - analytic)
            err = np.abs(got - analytic - shift)
            sel = np.hypot(xi, eta) <= 3.0 * W_MM
            print(
                f"  arm {k} x_e {xe} y_e {ye}: tau range {got.min():9.3f} .. {got.max():9.3f} um; slope part differs by"
                f" {err[sel].max():.2e} um (r <= 3w), piston {shift:.4f} um; 2 pi (sigma - sigma0) at 1 s_sigma:"
                f" {2.0 * np.pi * 0.0454 * err[sel].max():.1e} rad"
            )


def frames() -> None:
    from proto.fringe_job import JobConfig, plan_job, run_scene

    from tests.data import bench_scenes as bs

    brute = frozenset({"L2", "L4"})
    plain = frozenset({"L1", "L2", "L3", "L4"})
    ext = frozenset({"L1", "L1p", "L2", "L3", "L4"})
    cases = [
        # a mm along the shear, b mm across, d um, OPD um, grid: inside the scene's frames, then past them. a = 0.4 with
        # the scene's square emitter takes 930 emitters; a thin one keeps L0 within a slot's fair share.
        (0.2, 0.2, 133.0, 4.0, 128),
        (0.2, 0.2, 1391.0, 0.0, 128),
        (0.2, 0.2, 3000.0, 0.0, 128),
        (0.2, 0.2, 1391.0, 8.0, 128),
        (0.4, 0.01, 1391.0, 4.0, 256),
        (0.4, 0.01, 3000.0, 2.0, 256),
    ]
    only = [c for c in cases if c[0] > 0.2] if "thin" in sys.argv else cases
    print("S-TS frames: job configs against each other and the own reference; usage per I >= 10 %, 1e-3; I rel L2")
    for a_mm, b_mm, d_um, opd_um, grid in only:
        dt = bs.delta_t_for_opd_mm(opd_um, d_um)
        scene = bs.s_ts(d_um, dt)
        scene = replace(scene, source=replace(scene.source, emitter_mm=(a_mm, b_mm)))
        grids = {"field_n": grid, "det_n": grid, "surface_model": "straight"}
        probe = plan_job(scene, JobConfig(levels=ext, n_env=1, **grids))
        mx, my = probe.m
        half = scene.detector.half_width_mm
        ia, ib, mm, _ = own_ts(d_um, dt, a_mm, b_mm, grid, half, max(81, 4 * mx), max(21, 4 * my))
        total = ia + ib
        own_v = 2.0 * np.abs(mm) / total
        own_i = total + 2.0 * mm.real
        lit10 = own_i >= 0.1 * own_i.max()
        lit3 = own_i >= 1e-3 * own_i.max()
        tol = 0.02 * np.maximum(own_v, 0.2)
        print(
            f"\n[a {a_mm} d {d_um} OPD {opd_um}] rule m {probe.m} N {probe.n_sigma_rule} frame"
            f" {probe.frames[(0, 1)].d_max_um:.2f} tau_max {probe.tau_max_um:.2f}"
        )
        maps = {}
        for name, config in (
            ("L1'+L3 env1", JobConfig(levels=ext, n_env=1, **grids)),
            ("L1'+L3 env3", JobConfig(levels=ext, n_env=3, **grids)),
            ("L1+L3 env1", JobConfig(levels=plain, n_env=1, **grids)),
            ("L0", JobConfig(levels=brute, **grids)),
        ):
            result = run_scene(scene, config)
            jia, jib = result.arm_intensity
            jm = result.mutual[(0, 1)]
            jt = jia + jib
            jv = 2.0 * np.abs(jm) / np.where(jt > 0.0, jt, np.inf)
            ji = jt + 2.0 * jm.real
            maps[name] = (ji, jv)
            use = np.abs(jv - own_v) / tol
            print(
                f"  {name:12s} wall {result.seconds['total']:7.1f} s: vs own V {use[lit10].max():.3f} (1e-3"
                f" {use[lit3].max():.3f})"
                f" I rel L2 {np.linalg.norm(ji - own_i) / np.linalg.norm(own_i):.2e} area V"
                f" {2.0 * abs(jm.sum()) / jt.sum():.4f}"
                f" (own {2.0 * abs(mm.sum()) / total.sum():.4f})"
            )
        base_i, base_v = maps["L0"]
        for name in maps:
            ji, jv = maps[name]
            use = np.abs(jv - base_v) / (0.02 * np.maximum(base_v, 0.2))
            lit = base_i >= 0.1 * base_i.max()
            print(
                f"  {name:12s} vs L0: V {use[lit].max():.3f} (1e-3 {use[base_i >= 1e-3 * base_i.max()].max():.3f})"
                f" I rel L2 {np.linalg.norm(ji - base_i) / np.linalg.norm(base_i):.2e}"
            )


def main() -> None:
    which = sys.argv[1:] or ["table", "tau", "frames"]
    if "table" in which:
        table()  # under 20 s
    if "tau" in which:
        tau()  # under 20 s
    if "frames" in which:
        with common.cpu_slots(1):
            frames()


if __name__ == "__main__":
    main()
