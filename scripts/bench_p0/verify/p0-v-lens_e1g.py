"""Verifier p0-v-lens: E1g against the ray fan and a Rayleigh-Sommerfeld wave reference (plan 196-203, 403, AC-62).

Run ``uv run python scripts/bench_p0/verify/p0-v-lens_e1g.py <check>`` with <check> one of:
planes, phase, phasefar, far, warp, fneg, range, clip, shapes, curved, skew, replay, focus, pair, mirror, bits, controls,
all.

The patch is the thing tested, installed with ``paraxial_patch.install()``. The reference never calls it: ``refs`` is
numpy only (``p0-v-lens_refs.py``). Scenes are rebuilt here from the plan's parameters. v1.1 is used for data types,
the pipeline driver and the surface frames. Every estimator has a planted defect in ``controls``.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import traceback
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import common  # noqa: E402
import numpy as np  # noqa: E402
from proto import paraxial_patch  # noqa: E402

import optray.wave.pipeline as pipeline  # noqa: E402
from optray.contracts.source_imaging_types import LaserSource  # noqa: E402
from optray.contracts.wave_types import Field, GridSpec, pilot_from_waist  # noqa: E402
from optray.contracts.zmx_types import Aperture, Decenter, build_system, make_surface, paraxial_surface  # noqa: E402
from optray.geometry.frames import surface_frames  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.optics.paraxial_element import _aperture_mask  # noqa: E402

_spec = importlib.util.spec_from_file_location("v_refs", Path(__file__).with_name("p0-v-lens_refs.py"))
refs = importlib.util.module_from_spec(_spec)
sys.modules["v_refs"] = refs
_spec.loader.exec_module(refs)

WL_UM = 0.6328
WL_MM = WL_UM * 1e-3
K0 = 2.0 * math.pi / WL_MM
Z_LENS = 30.0
GLASS = default_glass_provider()
GRID = GridSpec()
COARSE = GridSpec(n=256, preview_n=256, n_max=512)


def system_for(f, h, tilt_deg, after=400.0, apertures=(), tz_deg=0.0):
    """The chief along +z from s = 0 hits the lens at z = Z_LENS, local (hx, hy); lens tilted (tx, ty, tz) by SCBD."""
    probe = replace(paraxial_surface(2, f, after), before=Decenter(0.0, 0.0, tilt_deg[0], tilt_deg[1], tz_deg, 0))
    surfaces = [make_surface(0, thickness=math.inf), make_surface(1, thickness=Z_LENS), probe, make_surface(3)]
    m = np.asarray(surface_frames(build_system(surfaces, wavelengths_um=(WL_UM,)))[2].matrix, dtype=float)
    rot = m[:3, :3]
    vertex = np.array([0.0, 0.0, Z_LENS]) - rot @ np.array([h[0], h[1], 0.0])
    lens = replace(
        paraxial_surface(2, f, after),
        before=Decenter(float(vertex[0]), float(vertex[1]), tilt_deg[0], tilt_deg[1], tz_deg, 0),
        apertures=tuple(apertures),
    )
    surfaces = [make_surface(0, thickness=math.inf), make_surface(1, thickness=float(vertex[2])), lens, make_surface(3)]
    system = build_system(surfaces, wavelengths_um=(WL_UM,))
    m = np.asarray(surface_frames(system)[2].matrix, dtype=float)
    assert np.allclose(m[:3, 3], vertex, atol=1e-9), "lens vertex is not where the scene put it"
    return system, m[:3, :3], m[:3, 3]


class Case:
    """A built case: the patch's pipeline, and the ray model in the lens's local frame."""

    def __init__(self, f, h, tilt_deg, w, *, grid=GRID, after=400.0, apertures=(), tz_deg=0.0, waist_s=0.0):
        self.system, self.rot, self.vertex = system_for(f, h, tilt_deg, after, apertures, tz_deg)
        d = self.rot.T @ np.array([0.0, 0.0, 1.0])
        t = (d[0] / d[2], d[1] / d[2])
        self.w = w
        self.path_in = Z_LENS - waist_s
        q = self.path_in + 1j * math.pi * w * w / WL_MM
        self.w_lens = math.sqrt(-WL_MM / (math.pi * (1.0 / q).imag))
        self.curv_in = (1.0 / q).real
        self.ob = refs.Oblique(f, tuple(h), t, self.w_lens, WL_MM)
        source = LaserSource(WL_UM, (w, w), waist_s, (1.0, 1.0))
        self.b = pipeline._Build(pipeline.WavePipeline(self.system, GLASS, source, grid), None, False)
        self.cache = self.b.run()
        self.lo, self.hi = self.b.labels[2], self.b.labels[3]
        self.span = self.b.paths[3] - self.b.paths[2]

    def to_local(self, p):
        return (np.asarray(p, dtype=float) - self.vertex) @ self.rot

    def plane(self, Z):
        """Field at chief distance Z behind the lens, its Z read back from the frame."""
        field = self.cache.at(self.lo + Z * (self.hi - self.lo) / self.span)
        m = np.asarray(field.frame.matrix, dtype=float)
        ex, ey, ez, o = (m[:3, i] for i in range(4))
        ol, exl, eyl, ezl = self.to_local(o), ex @ self.rot, ey @ self.rot, ez @ self.rot
        return field, {"o": ol, "ex": exl, "ey": eyl, "ez": ezl, "Z": float((ol - self.ob.P0) @ self.ob.v)}

    def centroid(self, Z):
        field, fr = self.plane(Z)
        i = np.abs(np.asarray(field.u, dtype=np.complex128)) ** 2
        ny, nx = i.shape
        x = (np.arange(nx) - nx // 2) * field.dx
        y = (np.arange(ny) - ny // 2) * field.dy
        tot = i.sum()
        cx, cy = (i.sum(axis=0) @ x) / tot, (i.sum(axis=1) @ y) / tot
        sxx = (i.sum(axis=0) @ (x - cx) ** 2) / tot
        syy = (i.sum(axis=1) @ (y - cy) ** 2) / tot
        c = fr["o"] + cx * fr["ex"] + cy * fr["ey"]
        rel = c - (self.ob.P0 + fr["Z"] * self.ob.v)
        return {
            "Z": fr["Z"],
            "d1": float(rel @ self.ob.g1),
            "d2": float(rel @ self.ob.g2),
            "sxx": float(sxx),
            "syy": float(syy),
            "dx": field.dx,
            "dy": field.dy,
            "dir": float(np.linalg.norm(fr["ez"] - self.ob.v)),
            "n": nx,
        }

    def full_field(self, field):
        ny, nx = field.u.shape
        x = (np.arange(nx) - nx // 2)[None, :] * field.dx
        y = (np.arange(ny) - ny // 2)[:, None] * field.dy
        return x, y, np.asarray(field.u, dtype=np.complex128) * np.exp(1j * pipeline._ref_phase(field, x, y))


def rs_points(ob, pts, *, n_lens=384, span=4.5, sphere=None, amp_fn=None, mask=None, flux=True):
    """RS field at local points ``pts`` (..., 3). ``sphere``: centre to replace F. ``amp_fn(xi, eta, x, y)``: boundary
    complex factor replacing the Gaussian (for example the true curved input). Unit normalisation."""
    a = np.linspace(-span * ob.w, span * ob.w, n_lens)
    xi, eta = np.meshgrid(a, a, indexing="ij")
    x, y = ob.lens_hit(xi, eta)
    amp = np.exp(-(xi**2 + eta**2) / ob.w**2) if amp_fn is None else amp_fn(xi, eta, x, y)
    centre = ob.F if sphere is None else np.asarray(sphere, float)
    if mask is not None:
        amp = amp * mask(x, y)
    if flux:
        # the outgoing direction at each lens point points at the sphere centre
        tx, ty = (centre[0] - x) / centre[2], (centre[1] - y) / centre[2]
        amp = amp * np.sqrt(ob.c_in * np.sqrt(1.0 + tx**2 + ty**2))
    rf = np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + centre[2] ** 2)
    sign = 1.0 if centre[2] > 0 else -1.0
    dA = (a[1] - a[0]) ** 2 / ob.c_in
    pts = np.asarray(pts, float)
    out = np.zeros(pts.shape[:-1], dtype=complex)
    for idx in np.ndindex(out.shape):
        D = pts[idx]
        r = np.sqrt((D[0] - x) ** 2 + (D[1] - y) ** 2 + D[2] ** 2)
        out[idx] = (amp * np.exp(1j * ob.k * (sign * rf - r)) * (D[2] / r) / r).sum() * dA * (1j / ob.lam)
    return out


def check_planes():
    """Patch centroid against the chief, the fan and RS at planes the lane did not scan, in um and in px."""
    print("patch vs chief, fan, RS. Offsets along g1 in um; px of that plane's grid (N shown).")
    print(" f  w  h   th |  Z/Zf Z(mm)   | patch  fan   RS(um)| fan-patch px | sxx/RS syy/RS  | warn")
    cases = [(100.0, 1.0, 0.0, 20.0), (100.0, 2.0, 0.0, 20.0), (100.0, 2.0, 5.0, 10.0), (100.0, 2.0, -5.0, 10.0)]
    for f, w, h, deg in cases:
        for grid in (GRID, COARSE):
            c = Case(f, (h, 0.0), (0.0, deg), w, grid=grid)
            ob = c.ob
            _, _, zrx, _ = refs.beam_size(ob, ob.Zf)
            planes = [0.01, 0.25, 0.5, 1.0 - 2.0 * zrx / ob.Zf, 1.0, 1.0 + 2.0 * zrx / ob.Zf, 1.5, 2.0]
            for frac in planes:
                Z = frac * ob.Zf
                m = c.centroid(Z)
                fn = refs.fan(ob, m["Z"])
                line = (
                    f"{f:5.0f} {w:g} {h:+.0f} {deg:4.0f} | {frac:5.3f} {m['Z']:8.3f} | {m['d1'] * 1e3:+8.4f}"
                    f" {fn['c1'] * 1e3:+8.4f}"
                )
                if grid is GRID:
                    near = abs(m["Z"] - ob.Zf) < 3.0 * zrx  # far planes need a finer lens grid: check_far
                    rs = refs.rs_plane(ob, m["Z"], n_lens=256, n_det=32, reach=4.5) if near else None
                    line += f" {rs['c1'] * 1e3:+8.4f}" if rs else "      --"
                    ratio = f"{m['sxx'] / rs['s1'] ** 2:.4f} {m['syy'] / rs['s2'] ** 2:.4f}" if rs else "   --     --"
                else:
                    line += "      --"
                    ratio = "   --     --"
                print(f"{line} | {(fn['c1'] - m['d1']) / m['dx']:+.3f} px N={m['n']} | {ratio}")
            print("   warn", sorted({code for code, _ in c.cache.warnings}))


def check_phase():
    """Full complex field of the patch against RS near focus: phase RMS (piston removed), amplitude rel L2, V."""
    print("phase of the full field vs RS, weighted by intensity; points: 41 x 41 of the patch grid, +-3 sigma")
    for f, w, h, deg in [
        (100.0, 1.0, 0.0, 20.0),
        (100.0, 2.0, 0.0, 20.0),
        (100.0, 1.0, 5.0, 10.0),
        (100.0, 1.0, -5.0, 10.0),
        (100.0, 2.0, -5.0, 10.0),
        (100.0, 2.0, 20.0, 20.0),
    ]:
        c = Case(f, (h, 0.0), (0.0, deg), w)
        ob = c.ob
        _, _, zrx, _ = refs.beam_size(ob, ob.Zf)
        for off in (-2.0, 0.0, 2.0):
            field, fr = c.plane(ob.Zf + off * zrx)
            x, y, full = c.full_field(field)
            i = np.abs(full) ** 2
            tot = i.sum()
            sx = math.sqrt((i.sum(axis=0) @ x[0] ** 2) / tot)
            sy = math.sqrt((i.sum(axis=1) @ y[:, 0] ** 2) / tot)
            nx, ny = max(1, int(3.0 * sx / field.dx / 20)), max(1, int(3.0 * sy / field.dy / 20))
            ix = np.arange(-20, 21) * nx + full.shape[1] // 2
            iy = np.arange(-20, 21) * ny + full.shape[0] // 2
            X, Y = np.meshgrid(x[0, ix], y[iy, 0])
            pts = fr["o"] + X[..., None] * fr["ex"] + Y[..., None] * fr["ey"]
            n_lens = 256 if w < 1.5 else 384
            truth = rs_points(ob, pts, n_lens=n_lens)
            sub = full[np.ix_(iy, ix)]
            z = truth * np.conj(sub)
            wt = np.abs(sub) ** 2
            piston = np.angle((wt * z / np.abs(z)).sum())
            res = np.angle(z * np.exp(-1j * piston))
            rms = math.sqrt((wt * res**2).sum() / wt.sum()) / (2.0 * math.pi)
            scale = np.sqrt((np.abs(truth) ** 2).sum() / (np.abs(sub) ** 2).sum())
            amp = np.linalg.norm(np.abs(truth) - scale * np.abs(sub)) / np.linalg.norm(np.abs(truth))
            # the pair quantity: a plain reference arm of equal local amplitude on this plane, so only the error counts
            va = 2.0 * np.abs(truth) * np.abs(sub) * scale / (np.abs(truth) ** 2 + (scale * np.abs(sub)) ** 2)
            bright = wt > 0.01 * wt.max()
            print(
                f"f={f:g} w={w:g} h={h:+.0f} th={deg:g} dZ={off:+.0f} zR: phase rms {rms:.2e} waves (limit"
                f" {1 / 31:.3f}),"
                f" amp rel L2 {amp:.2e}, V(truth vs patch) worst lit {1.0 - va[bright].min():.1e}"
            )


def exit_rs(ob, Z, g1, g2, amp_kind, *, n=320, span=4.5):
    """RS from the plane normal to the outgoing chief at the lens, boundary: sphere about the chief focus."""
    w_exit = ob.w * max(1.0, ob.c_out / ob.c_in)
    a = np.linspace(-span * w_exit, span * w_exit, n)
    xp, yp = np.meshgrid(a, a, indexing="ij")
    # in-plane cases only: g1 runs along the outgoing slope, so the second-order coefficient is positive on it
    eps = ob.c_out**2 * math.sqrt(ob.tp @ ob.tp) / ob.f
    if amp_kind == "kept":
        amp = np.exp(-(xp**2 + yp**2) / ob.w**2)
    elif amp_kind == "anamorphic":
        amp = np.exp(-((ob.c_in / ob.c_out * xp) ** 2 + yp**2) / ob.w**2)
    elif amp_kind == "warped":
        delta = xp / (ob.c_out + eps * xp)
        y = yp * (1.0 - eps * delta)
        xi = ob.c_in * delta
        jac = ob.c_in * ob.c_out / (ob.c_out + eps * xp) ** 2 * (1.0 - eps * delta)
        amp = np.exp(-(xi**2 + y**2) / ob.w**2) * np.sqrt(np.abs(jac))
    else:
        raise ValueError(amp_kind)
    rf = np.sqrt(xp**2 + yp**2 + ob.Zf**2)
    amp = amp * np.sqrt(np.sqrt(1.0 + (xp**2 + yp**2) / ob.Zf**2))
    out = np.zeros((g1.size, g2.size), dtype=complex)
    for i, gi in enumerate(g1):
        for j, gj in enumerate(g2):
            r = np.sqrt((gi - xp) ** 2 + (gj - yp) ** 2 + Z**2)
            out[i, j] = (amp * np.exp(1j * ob.k * (rf - r)) * (Z / r) / r).sum()
    return out


def check_warp():
    """Does a kept grid carry the second-order term? Same grid, no new plane: RS from the exit plane with three
    amplitudes: the kept Gaussian (what the patch holds), + cos ratio, + full warp of the ray map."""
    print(
        "centroid along g1 (um) at Z from the exit plane: kept Gaussian, anamorphic, full warp; fan and patch alongside"
    )
    for f, w, h, deg in [(100.0, 2.0, 0.0, 20.0), (100.0, 2.0, 5.0, 10.0), (100.0, 1.0, 0.0, 20.0)]:
        c = Case(f, (h, 0.0), (0.0, deg), w)
        ob = c.ob
        _, _, zrx, _ = refs.beam_size(ob, ob.Zf)
        planes = [ob.Zf - 2.0 * zrx, ob.Zf + 2.0 * zrx]
        if w == 1.0:
            planes.append(0.5 * ob.Zf)  # costs 1e9 kernel evaluations per amplitude
        for Z in planes:
            wx, wy, _, _ = refs.beam_size(ob, Z)
            g1 = np.linspace(-4.5 * wx, 4.5 * wx, 20)
            g2 = np.linspace(-4.5 * wy, 4.5 * wy, 20)
            n = 320 if abs(Z - ob.Zf) < 10.0 else 1600
            vals = {}
            for kind in ("kept", "anamorphic", "warped"):
                vals[kind] = refs.moments(g1, g2, exit_rs(ob, Z, g1, g2, kind, n=n))["c1"] * 1e3
            m = c.centroid(Z)
            print(
                f"f={f:g} w={w:g} h={h:+.0f} th={deg:g} Z={Z:8.3f}: kept {vals['kept']:+.5f} anamorphic "
                f"{vals['anamorphic']:+.5f} warped {vals['warped']:+.5f} | fan {refs.fan(ob, Z)['c1'] * 1e3:+.5f}"
                " patch "
                f"{m['d1'] * 1e3:+.5f}"
            )


def check_fneg():
    """f < 0: focus number (the lane did the sign only), centroid, direction, width, against rays and RS."""
    print("f < 0: virtual focus by the parabola of second moments against f/cos(theta'), centroid vs chief and fan")
    for f, w, h, deg in [
        (-100.0, 1.0, 0.0, 0.0),
        (-100.0, 1.0, 5.0, 0.0),
        (-100.0, 1.0, 0.0, 10.0),
        (-100.0, 1.0, 0.0, 20.0),
        (-100.0, 1.0, 5.0, 10.0),
        (-100.0, 1.0, -5.0, 10.0),
        (-100.0, 2.0, 5.0, 10.0),
        (-50.0, 1.0, 5.0, 20.0),
        (-1000.0, 1.0, 5.0, 10.0),
    ]:
        c = Case(f, (h, 0.0), (0.0, deg), w)
        ob = c.ob
        zs = np.array([20.0, 50.0, 100.0, 150.0, 200.0])
        rows = [c.centroid(float(Z)) for Z in zs]
        zreal = np.array([r["Z"] for r in rows])
        vx = refs.waist_fit(zreal, np.array([r["sxx"] for r in rows]))
        vy = refs.waist_fit(zreal, np.array([r["syy"] for r in rows]))
        # the expected waist of the patch's own kept beam: Q'^-1 = Q_in^-1 - c'/f, with waist at -Re Q'
        qin = c.path_in + 1j * math.pi * w * w / WL_MM
        qp = 1.0 / (1.0 / qin - ob.c_out / f)
        chief_px = max(math.hypot(r["d1"] / r["dx"], r["d2"] / r["dy"]) for r in rows)
        fan_err = max(
            math.hypot(
                (refs.fan(ob, r["Z"])["c1"] - r["d1"]) / r["dx"], (refs.fan(ob, r["Z"])["c2"] - r["d2"]) / r["dy"]
            )
            for r in rows
        )
        fan_um = max(abs(refs.fan(ob, r["Z"])["c1"]) for r in rows) * 1e3
        rs_txt = ""
        if abs(f) == 100.0 and w < 1.5:
            rs = refs.rs_plane(ob, rows[2]["Z"], n_lens=1024, n_det=24, reach=4.5, span=4.0)
            rs_txt = f" sxx@100/RS {rows[2]['sxx'] / rs['s1'] ** 2:.4f}; RS c1@100 {rs['c1'] * 1e3:+.3f} um;"
        print(
            f"f={f:g} w={w:g} h={h:+.0f} th={deg:g}: f/c'={ob.Zf:+.3f}; vertex x {vx:+.3f} y {vy:+.3f}; err x"
            f" {vx - ob.Zf:+.4f};"
            f" expected from q {-qp.real:+.3f}; chief {chief_px:.1e} px; fan-patch {fan_err:.3f} px ({fan_um:.3f} um);"
            f" dir {max(r['dir'] for r in rows):.1e}; dx {rows[2]['dx'] * 1e3:.1f} um;{rs_txt}"
            f" warn {sorted({code for code, _ in c.cache.warnings})}"
        )


def check_range():
    """h, theta, f and w past the row: where does the patch leave its limits or fail outright?"""
    print("past the row. Focus limit is 0.1 mm + 0.1 zR with zR = lambda f^2 / (pi w^2) as the lane used it")
    cases = [
        (100.0, 1.0, 0.0, 45.0),
        (100.0, 1.0, 0.0, 60.0),
        (100.0, 2.0, 0.0, 45.0),
        (100.0, 5.0, 0.0, 20.0),
        (100.0, 5.0, 0.0, 45.0),
        (100.0, 1.0, 30.0, 30.0),
        (100.0, 1.0, 50.0, 0.0),
        (100.0, 1.0, 50.0, 45.0),
        (100.0, 1.0, -50.0, 45.0),
        (100.0, 2.0, -50.0, 45.0),
        (20.0, 1.0, 5.0, 20.0),
        (20.0, 2.0, 0.0, 30.0),
        (50.0, 2.0, 10.0, 30.0),
        (1000.0, 1.0, 5.0, 10.0),
        (1000.0, 1.0, 100.0, 20.0),
        (100.0, 0.5, 5.0, 20.0),
    ]
    for f, w, h, deg in cases:
        try:
            c = Case(f, (h, 0.0), (0.0, deg), w, after=max(400.0, 4.0 * abs(f)))
        except Exception as exc:  # the pipeline may refuse a case; that is itself a result
            print(f"f={f:g} w={w:g} h={h:+.0f} th={deg:g}: BUILD RAISED {type(exc).__name__}: {str(exc)[:120]}")
            continue
        ob = c.ob
        _, _, zrx, zry = refs.beam_size(ob, ob.Zf)
        offs = np.linspace(-2.0, 2.0, 5) * zrx
        rows = []
        for o in offs:
            try:
                rows.append(c.centroid(float(ob.Zf + o)))
            except Exception as exc:
                print(f"  at({o:+.3f}) raised {type(exc).__name__}: {str(exc)[:100]}")
        if len(rows) < 3:
            continue
        zreal = np.array([r["Z"] for r in rows])
        vx = refs.waist_fit(zreal, np.array([r["sxx"] for r in rows]))
        vy = refs.waist_fit(zreal, np.array([r["syy"] for r in rows]))
        qin = c.path_in + 1j * math.pi * w * w / WL_MM
        expected = -(1.0 / (1.0 / qin - ob.c_out / f)).real
        chief_px = max(math.hypot(r["d1"] / r["dx"], r["d2"] / r["dy"]) for r in rows)
        fan_rows = [refs.fan(ob, r["Z"]) for r in rows]
        fan_px = max(abs(fr["c1"] - r["d1"]) / r["dx"] for fr, r in zip(fan_rows, rows, strict=True))
        fan_um = max(abs(fr["c1"]) for fr in fan_rows) * 1e3
        lim = 0.1 + 0.1 * WL_MM * f * f / (math.pi * w * w)
        print(
            f"f={f:g} w={w:g} h={h:+.0f} th={deg:g}: th'={math.degrees(math.acos(ob.c_out)):.1f},"
            f" c'/c={ob.c_out / ob.c_in:.4f},"
            f" Zf={ob.Zf:.3f}; focus err x {vx - ob.Zf:+.4f} y {vy - ob.Zf:+.4f} (lim {lim:.3f}, kept-beam q says"
            f" {expected - ob.Zf:+.4f}); chief {chief_px:.1e} px; fan {fan_um:.4f} um {fan_px:.3f} px; lam/2pi*tan"
            f" {WL_MM / (2 * math.pi) * math.tan(math.acos(ob.c_out)) * 1e3:.4f}; N={rows[0]['n']};"
            f" warn {sorted({code for code, _ in c.cache.warnings})}"
        )


def _hard_quad(ob, inside, n=4001, span=5.0):
    """Power and centroid of the Gaussian through ``inside(x, y)`` with a hard edge: input coords and the exit plane."""
    a = np.linspace(-span * ob.w, span * ob.w, n)
    xi, eta = np.meshgrid(a, a, indexing="ij")
    x, y = ob.lens_hit(xi, eta)
    i = np.exp(-2.0 * (xi**2 + eta**2) / ob.w**2) * inside(x, y)
    tot = np.exp(-2.0 * (xi**2 + eta**2) / ob.w**2).sum()
    kept = i.sum() / tot
    exit1, exit2 = ob.to_plane(x, y, 0.0)
    return {
        "kept": float(kept),
        "xi": float((i * xi).sum() / i.sum()),
        "eta": float((i * eta).sum() / i.sum()),
        "exit1": float((i * exit1).sum() / i.sum()),
        "exit2": float((i * exit2).sum() / i.sum()),
    }


def check_clip():
    """Row (v) centroid: reproduce 0.140 px from the mask alone, then against the outgoing ray map."""
    print("clipped: Gaussian through a vertex-centred disc, r = 2w. Patch centroid just behind the lens, frame x (mm)")
    for w, h, deg in [
        (2.0, 5.0, 10.0),
        (2.0, 5.0, 0.0),
        (2.0, 3.0, 20.0),
        (1.0, 1.0, 10.0),
        (2.0, -3.0, 20.0),
        (2.0, 0.0, 30.0),
    ]:
        r = 2.0 * w
        for grid, name in ((GRID, "N=512"), (COARSE, "N=256"), (GridSpec(n=1024, preview_n=256, n_max=2048), "N=1024")):
            ap = (Aperture("circ", 0.0, r, r, 0.0, 0.0, False),)
            c = Case(100.0, (h, 0.0), (0.0, deg), w, grid=grid, apertures=ap)
            ob = c.ob
            field = c.cache.at(c.lo)
            before = c.cache.at(c.lo - 1e-3)
            i = np.abs(np.asarray(field.u, dtype=np.complex128)) ** 2
            ny, nx = i.shape
            x = (np.arange(nx) - nx // 2) * field.dx
            y = (np.arange(ny) - ny // 2) * field.dy
            X, Y = np.meshgrid(x, y)
            cx = (i * X).sum() / i.sum()
            hard = _hard_quad(ob, lambda xx, yy, r=r: (xx * xx + yy * yy) <= r * r)
            hard["xi"] *= float(np.sign(ob.e1 @ ob.g1))
            # the frame x of the field against g1: same plane and direction
            m = np.asarray(field.frame.matrix, dtype=float)
            ex = m[:3, 0] @ c.rot
            sign = float(np.sign(ex @ ob.g1))
            patch_exit1 = sign * cx
            # mask alone: v1.1's ramp on this very grid with a float64 Gaussian, no operator and no propagation
            ii = np.exp(-2.0 * (X**2 + Y**2) / ob.w**2)
            xl, yl = ob.lens_hit(float(np.sign(ex @ ob.e1)) * X, Y)
            mask = _aperture_mask(ap[0], xl, yl, field.dx, field.dy)
            ramp = ii * mask**2
            ramp_c = (ramp * X).sum() / ramp.sum() * sign
            kept = i.sum() * field.dx * field.dy / (np.abs(np.asarray(before.u)) ** 2).sum() / (before.dx * before.dy)
            print(
                f"w={w:g} h={h:+.0f} th={deg:g} {name:7s} dx={field.dx * 1e3:6.2f} um kept {kept:.5f} vs hard"
                f" {hard['kept']:.5f}; patch {patch_exit1:+.5f}; input-plane hard {hard['xi']:+.5f}"
                f" (diff {(patch_exit1 - hard['xi']) / field.dx:+.3f} px, ramp-only"
                f" {(ramp_c - hard['xi']) / field.dx:+.3f} px);"
                f" ray exit plane {hard['exit1']:+.5f} (diff {(patch_exit1 - hard['exit1']) / field.dx:+.3f} px)"
            )


def check_shapes():
    """Non-circular and decentred apertures on a tilted lens: kept power and centroid against an independent"
    " quadrature."""
    print("kept power, patch vs hard-edge quadrature on the lens plane (local x, y), N=512")
    w = 2.0
    cases = [
        ("rect 3x1.5", Aperture("rect", 0.0, 3.0, 1.5, 0.0, 0.0, False), (1.0, 0.5), (0.0, 20.0), 0.0),
        ("rect 3x1.5 tz=30", Aperture("rect", 0.0, 3.0, 1.5, 0.0, 0.0, False), (1.0, 0.5), (0.0, 20.0), 30.0),
        ("rect 3x1.5 dec", Aperture("rect", 0.0, 3.0, 1.5, 0.7, -0.4, False), (1.0, 0.5), (10.0, 20.0), 0.0),
        ("ellip 4x1.5", Aperture("ellip", 0.0, 4.0, 1.5, 0.0, 0.0, False), (1.0, 0.0), (0.0, 20.0), 0.0),
        ("ellip 4x1.5 dec", Aperture("ellip", 0.0, 4.0, 1.5, 0.5, 0.5, False), (-2.0, 1.0), (15.0, 10.0), 0.0),
        ("ellip 1.5x4", Aperture("ellip", 0.0, 1.5, 4.0, 0.0, 0.0, False), (1.0, 0.0), (0.0, 45.0), 0.0),
        ("annulus 1..4", Aperture("circ", 1.0, 4.0, 4.0, 0.0, 0.0, False), (1.0, 0.0), (0.0, 20.0), 0.0),
        ("obsc r=1", Aperture("circ", 0.0, 1.0, 1.0, 0.0, 0.0, True), (1.0, 0.0), (0.0, 20.0), 0.0),
        ("obsc r=1 on chief", Aperture("circ", 0.0, 1.0, 1.0, 0.0, 0.0, True), (0.0, 0.0), (0.0, 20.0), 0.0),
        ("rect 2x4 th=60", Aperture("rect", 0.0, 2.0, 4.0, 0.0, 0.0, False), (0.0, 0.0), (0.0, 60.0), 0.0),
    ]

    def inside_for(ap):
        def inside(x, y):
            xs, ys = x - ap.dx, y - ap.dy
            if ap.kind == "rect":
                t = (np.abs(xs) <= ap.a) & (np.abs(ys) <= ap.b)
            elif ap.kind == "ellip":
                t = (xs / ap.a) ** 2 + (ys / ap.b) ** 2 <= 1.0
            else:
                t = ((xs**2 + ys**2) <= ap.a**2) & ((xs**2 + ys**2) >= ap.r_min**2)
            return (~t) if ap.obscuration else t

        return inside

    for name, ap, h, tilt, tz in cases:
        c = Case(100.0, h, tilt, w, apertures=(ap,), tz_deg=tz)
        ob = c.ob
        hard = _hard_quad(ob, inside_for(ap))
        field = c.cache.at(c.lo)
        before = c.cache.at(c.lo - 1e-3)
        i = np.abs(np.asarray(field.u, dtype=np.complex128)) ** 2
        ny, nx = i.shape
        x = (np.arange(nx) - nx // 2) * field.dx
        y = (np.arange(ny) - ny // 2) * field.dy
        X, Y = np.meshgrid(x, y)
        m = np.asarray(field.frame.matrix, dtype=float)
        ex, ey = m[:3, 0] @ c.rot, m[:3, 1] @ c.rot
        cx, cy = (i * X).sum() / i.sum(), (i * Y).sum() / i.sum()
        d1 = cx * (ex @ ob.g1) + cy * (ey @ ob.g1)
        d2 = cx * (ex @ ob.g2) + cy * (ey @ ob.g2)
        kept = i.sum() * field.dx * field.dy / (np.abs(np.asarray(before.u)) ** 2).sum() / (before.dx * before.dy)
        lost, lost_ref = 1.0 - kept, 1.0 - hard["kept"]
        print(
            f"{name:18s} h={h} tilt={tilt} tz={tz:g}: kept {kept:.5f} vs {hard['kept']:.5f}"
            f" ({(kept / hard['kept'] - 1) * 100:+.3f} %), lost rel {(lost / lost_ref - 1) * 100:+.3f} %;"
            f" centroid ({d1:+.4f},{d2:+.4f}) vs input-plane ({hard['xi']:+.4f},{hard['eta']:+.4f})"
            f" vs ray exit ({hard['exit1']:+.4f},{hard['exit2']:+.4f}) mm; c'/c {ob.c_out / ob.c_in:.4f}; dx"
            f" {field.dx * 1e3:.1f} um"
        )


def _curved_truth(ob_s, c_path, w_lens):
    """(sphere centre, S point): the stigmatic image of the input's centre of curvature, in local coordinates."""
    d_in = c_path  # distance from S to the chief hit along the chief
    S = ob_s.P0 - d_in * ob_s.u
    z_s = -S[2]
    z_i = 1.0 / (1.0 / ob_s.f - 1.0 / z_s)
    F = np.array([-z_i * S[0] / z_s, -z_i * S[1] / z_s, z_i])
    return S, F


def check_curved():
    """Finding 1. A curved input: waist of RS with the true stigmatic image, against the plan rule and the ray rule."""
    print(
        "curved input, waist 300 mm before the lens, w on the lens about 1 mm. Plan rule vs ray rule vs RS and closed"
        " form"
    )
    for f, w0, to_lens, h, deg in [
        (100.0, 0.06, 300.0, 5.0, 10.0),
        (100.0, 0.06, 300.0, -5.0, 10.0),
        (100.0, 0.06, 300.0, 0.0, 10.0),
        (100.0, 0.06, 300.0, 5.0, 0.0),
        (100.0, 0.06, 300.0, 1.0, 5.0),
        (100.0, 0.12, 600.0, 5.0, 10.0),
        (-100.0, 0.06, 300.0, 5.0, 10.0),
    ]:
        out = {}
        for rule in ("plan", "ray"):
            waist_s = Z_LENS - to_lens
            with paraxial_patch.variant(input_rule=rule):
                c = Case(f, (h, 0.0), (0.0, deg), w0, waist_s=waist_s, after=800.0)
            ob = c.ob
            inv = 1.0 / (to_lens + 1j * math.pi * w0**2 / WL_MM)
            ratio = ob.c_out / ob.c_in
            q_ray = 1.0 / (ratio * inv.real + 1j * inv.imag - ob.c_out / f)
            zr = abs(q_ray.imag)
            centre = -q_ray.real
            offs = np.linspace(-2.0, 2.0, 5) * zr if f > 0 else np.array([20.0, 50.0, 100.0, 150.0, 200.0]) - centre
            rows = [c.centroid(float(centre + o)) for o in offs]
            zs = np.array([r["Z"] for r in rows])
            out[rule] = (
                refs.waist_fit(zs, np.array([r["sxx"] for r in rows])),
                refs.waist_fit(zs, np.array([r["syy"] for r in rows])),
            )
        # the true wave: RS with the true input's curvature and the image sphere
        ob = c.ob
        R = 1.0 / inv.real
        S, F = _curved_truth(ob, R, c.w_lens)
        Zimg = float((F - ob.P0) @ ob.v)
        if f > 0:
            zs = Zimg + np.linspace(-2.0, 2.0, 5) * zr
            sx, sy = [], []
            for Z in zs:
                wx = math.hypot(ratio * c.w_lens * abs(1 - Z / Zimg), WL_MM * Z / (math.pi * ratio * c.w_lens))
                wy = math.hypot(c.w_lens * abs(1 - Z / Zimg), WL_MM * Z / (math.pi * c.w_lens))
                g1 = np.linspace(-4.5 * wx, 4.5 * wx, 28)
                g2 = np.linspace(-4.5 * wy, 4.5 * wy, 28)
                G1, G2 = np.meshgrid(g1, g2, indexing="ij")
                pts = ob.P0 + Z * ob.v + G1[..., None] * ob.g1 + G2[..., None] * ob.g2
                u = rs_points(ob, pts, n_lens=200, sphere=F, flux=True)
                m = refs.moments(g1, g2, u)
                sx.append(m["s1"] ** 2)
                sy.append(m["s2"] ** 2)
            rs_x, rs_y = refs.waist_fit(zs, np.array(sx)), refs.waist_fit(zs, np.array(sy))
        else:
            rs_x = rs_y = float("nan")
        lim = 0.1 + 0.1 * zr
        print(
            f"f={f:g} d={to_lens:g} R={R:.2f} h={h:+.0f} th={deg:g} c'/c={ratio:.5f}: closed ray-rule waist"
            f" {centre:.4f},"
            f" image {Zimg:.4f}; RS x {rs_x:.4f} y {rs_y:.4f}; plan rule x {out['plan'][0]:.4f} y {out['plan'][1]:.4f}"
            f" (err vs RS {out['plan'][0] - rs_y:+.4f}); ray rule x {out['ray'][0]:.4f} (err vs RS"
            f" {out['ray'][0] - rs_y:+.4f});"
            f" limit {lim:.3f}; zR {zr:.3f}"
        )


def _numeric_block(ob, K, eps=1e-4):
    """Numeric D K A^-1 + C A^-1 of the ray map about the chief, for an input with curvature matrix K (frame axes e1,"
    " e2)."""

    def out(xi, eta):
        # one input ray: position (xi, eta) on the input plane, slope K (xi, eta) in frame axes
        d = ob.u + (K[0, 0] * xi + K[0, 1] * eta) * ob.e1 + (K[1, 0] * xi + K[1, 1] * eta) * ob.e2
        d = d / np.sqrt(d @ d)
        p = ob.P0 + xi * ob.e1 + eta * ob.e2
        s = -p[2] / d[2]
        x, y = p[0] + s * d[0], p[1] + s * d[1]
        t = np.array([d[0] / d[2], d[1] / d[2]]) - np.array([x, y]) / ob.f
        dout = np.array([t[0], t[1], 1.0])
        dout = dout / np.sqrt(dout @ dout)
        # position on the plane normal to v through P0, slope in g axes
        q = np.array([x, y, 0.0])
        sout = (ob.P0 - q) @ ob.v / (dout @ ob.v)
        pp = q + sout * dout - ob.P0
        return np.array([pp @ ob.g1, pp @ ob.g2]), np.array([dout @ ob.g1, dout @ ob.g2]) / (dout @ ob.v)

    a = np.zeros((2, 2))
    b = np.zeros((2, 2))
    for j, (xi, eta) in enumerate(((eps, 0.0), (0.0, eps))):
        p1, s1 = out(xi, eta)
        p0, s0 = out(-xi, -eta)
        a[:, j] = (p1 - p0) / (2.0 * eps)
        b[:, j] = (s1 - s0) / (2.0 * eps)
    return b @ np.linalg.inv(a)


def check_skew():
    """The ray rule (c'/c) K of the patch's variant: is it the ray map's curvature for anisotropic K and skew"
    " geometry?"""
    print("output curvature matrix from a numeric Jacobian of the ray map against the variant's rule -c'/f + (c'/c) K")
    for h, t_deg, K in [
        ((5.0, 0.0), (10.0, 0.0), np.diag([1 / 300.0, 1 / 300.0])),
        ((0.0, 5.0), (10.0, 0.0), np.diag([1 / 300.0, 1 / 300.0])),
        ((3.0, 3.0), (10.0, 5.0), np.diag([1 / 300.0, 1 / 300.0])),
        ((5.0, 0.0), (10.0, 0.0), np.diag([1 / 300.0, 0.0])),
        ((0.0, 5.0), (10.0, 0.0), np.diag([1 / 300.0, 0.0])),
        ((3.0, 3.0), (10.0, 5.0), np.diag([1 / 300.0, 0.0])),
        ((3.0, 3.0), (20.0, 0.0), np.array([[1 / 300.0, 1 / 500.0], [1 / 500.0, 0.0]])),
    ]:
        t = (math.tan(math.radians(t_deg[0])), math.tan(math.radians(t_deg[1])))
        ob = refs.Oblique(100.0, h, t, 1.0)
        m = _numeric_block(ob, K)
        # K is in the input axes e1, e2. Carry it to g1, g2 by the minimal rotation u -> v, as transport_basis does
        axis = np.cross(ob.u, ob.v)
        ang = math.atan2(float(np.sqrt(axis @ axis)), float(ob.u @ ob.v))
        e1t = refs.rot(axis, ang, ob.e1) if ang > 0 else ob.e1
        e2t = refs.rot(axis, ang, ob.e2) if ang > 0 else ob.e2
        rot = np.array([[e1t @ ob.g1, e2t @ ob.g1], [e1t @ ob.g2, e2t @ ob.g2]])
        rule = -(ob.c_out / ob.f) * np.eye(2) + (ob.c_out / ob.c_in) * rot @ K @ rot.T
        err = np.abs(m - rule).max()
        print(
            f"h={h} t={t_deg} K=[{K[0, 0]:.5f} {K[0, 1]:.5f}; {K[1, 0]:.5f} {K[1, 1]:.5f}]"
            f" c'/c={ob.c_out / ob.c_in:.5f}:"
            f" |numeric - rule| {err:.3e} /mm; focus error scale at Z = 150: {err * 150**2:.3f} mm"
        )


def _input_field(system, w, waist_s, grid):
    source = LaserSource(WL_UM, (w, w), waist_s, (1.0, 1.0))
    plane = pipeline.WavePipeline(system, GLASS, source, grid).input_plane()
    pilot = pilot_from_waist((w, w), (waist_s, waist_s), plane.s_mm, plane.n, WL_UM, plane.frame)
    ny, nx = plane.shape
    x = (np.arange(nx) - nx // 2)[None, :] * plane.dx_mm
    y = (np.arange(ny) - ny // 2)[:, None] * plane.dy_mm
    u = np.exp(-0.5j * K0 * (x * x + y * y) / complex(pilot.Q[0, 0]))
    field = Field(
        u.astype(np.complex64), plane.dx_mm, plane.dy_mm, WL_UM, plane.n, plane.s_mm, "plane", None, None, plane.frame
    )
    return source, field, pilot


def check_replay():
    """Finding 2. A frozen build, tilted input: wave against my own ray through the lens, with the D block's"
    " prediction."""
    print(
        "replay: centroid at the build's focus plane vs rays, tilt on the input plane s = -10. Rays by deflect, by hand"
    )
    w, waist_s = 2.0, -10.0
    for h, deg in [(0.0, 0.0), (5.0, 0.0), (0.0, 10.0), (0.0, 20.0), (5.0, 10.0), (-5.0, 10.0), (1.0, 5.0), (0.3, 5.0)]:
        system, rot, vertex = system_for(100.0, (h, 0.0), (0.0, deg))
        source, field, pilot = _input_field(system, w, waist_s, GRID)
        pipe = pipeline.WavePipeline(system, GLASS, source, GRID, input_field=(field, pilot))
        b = pipeline._Build(pipe, None, False)
        cache = b.run()
        d = rot.T @ np.array([0.0, 0.0, 1.0])
        ob = refs.Oblique(100.0, (h, 0.0), (d[0] / d[2], d[1] / d[2]), w)
        lo, hi, span = b.labels[2], b.labels[3], b.paths[3] - b.paths[2]
        s = lo + ob.Zf * (hi - lo) / span
        ratio = ob.c_out / ob.c_in
        x = (np.arange(field.u.shape[1]) - field.u.shape[1] // 2)[None, :] * field.dx
        y = (np.arange(field.u.shape[0]) - field.u.shape[0] // 2)[:, None] * field.dy
        for tr in ((5e-4, 0.0), (0.0, 5e-4), (5e-3, 0.0), (0.0, 5e-3), (-5e-3, 0.0)):
            tilted = replace(field, u=(field.u * np.exp(-1j * K0 * (tr[0] * x + tr[1] * y))).astype(np.complex64))
            out = cache.replay(tilted, s)
            warn = sorted({code for code, _ in cache.replay_warnings()})
            i = np.abs(np.asarray(out.u, dtype=np.complex128)) ** 2
            ox = (np.arange(i.shape[1]) - i.shape[1] // 2) * out.dx
            oy = (np.arange(i.shape[0]) - i.shape[0] // 2) * out.dy
            cx, cy = (i.sum(axis=0) @ ox) / i.sum(), (i.sum(axis=1) @ oy) / i.sum()
            m = np.asarray(out.frame.matrix, dtype=float)
            ex, ey, ez, o = (m[:3, j] for j in range(4))
            # my ray, global coordinates
            start = np.array([0.0, 0.0, waist_s])
            dir0 = np.array([tr[0], tr[1], math.sqrt(1.0 - tr[0] ** 2 - tr[1] ** 2)])
            axis = rot[:, 2]
            sl = ((vertex - start) @ axis) / (dir0 @ axis)
            hit = start + sl * dir0
            hl = (hit - vertex) @ rot
            dl = dir0 @ rot
            tl = dl[:2] / dl[2] - hl[:2] / 100.0
            dout = rot @ np.array([tl[0], tl[1], 1.0])
            dout = dout / np.linalg.norm(dout)
            sd = ((o - hit) @ ez) / (dout @ ez)
            land = hit + sd * dout - o
            rx, ry = land @ ex, land @ ey
            # first-order: the lens-plane tilt scaled by the D block; the patch has no D block
            print(
                f"h={h:+.1f} th={deg:g} tr={tr[0] * 1e3:+.1f},{tr[1] * 1e3:+.1f} mrad: wave"
                f" ({cx * 1e3:+9.3f},{cy * 1e3:+9.3f}) ray"
                f" ({rx * 1e3:+9.3f},{ry * 1e3:+9.3f}) um; ray/wave x {rx / cx if abs(cx) > 1e-6 else 0:.5f} y"
                f" {ry / cy if abs(cy) > 1e-6 else 0:.5f}; D in-plane {ratio**2:.5f} out {ratio:.5f}; diff"
                f" {math.hypot((cx - rx) / out.dx, (cy - ry) / out.dy):.3f} px (dx {out.dx * 1e3:.3f} um dy"
                f" {out.dy * 1e3:.3f});"
                f" warn {warn}"
            )


def check_focus():
    """Row (i) to (iii) focus with my own 5-plane fit, against the lane's numbers, the kept beam's q and RS with true
    input curvature. Then v1.1 on the tilted lens (the lane's note against F22)."""
    print("focus vertex relative to f/cos(theta'), mm. RS: stigmatic sphere, w on the lens, input curvature added by q")
    for w in (1.0, 2.0):
        for h, deg in [
            (0.1, 0.0),
            (5.0, 0.0),
            (0.0, 5.0),
            (0.0, 10.0),
            (0.0, 20.0),
            (1.0, 10.0),
            (5.0, 10.0),
            (-5.0, 10.0),
        ]:
            c = Case(100.0, (h, 0.0), (0.0, deg), w)
            ob = c.ob
            _, _, zrx, _ = refs.beam_size(ob, ob.Zf)
            zs = ob.Zf + np.linspace(-2.0, 2.0, 5) * zrx
            rows = [c.centroid(float(Z)) for Z in zs]
            zreal = np.array([r["Z"] for r in rows])
            vx = refs.waist_fit(zreal, np.array([r["sxx"] for r in rows]))
            vy = refs.waist_fit(zreal, np.array([r["syy"] for r in rows]))
            qin = c.path_in + 1j * math.pi * w * w / WL_MM
            kept = -(1.0 / (1.0 / qin - ob.c_out / 100.0)).real
            print(
                f"w={w:g} h={h:+g} th={deg:g}: Zf {ob.Zf:.4f}; patch x {vx - ob.Zf:+.5f} y {vy - ob.Zf:+.5f}; kept q"
                f" {kept - ob.Zf:+.5f};"
                f" difference {vx - kept:+.5f} mm (quartic of the parabolic phase scales as w^2/f:"
                f" {w * w / 100.0 / 4.0:.5f});"
                f" limit {0.1 + 0.1 * WL_MM * 1e4 / (math.pi * w * w):.3f}"
            )
    paraxial_patch.uninstall()
    for deg in (5.0, 10.0, 20.0):
        c = Case(100.0, (0.0, 0.0), (0.0, deg), 1.0)
        zs = 100.0 + np.linspace(-4.0, 4.0, 5)
        rows = [c.centroid(float(Z)) for Z in zs]
        zreal = np.array([r["Z"] for r in rows])
        vx = refs.waist_fit(zreal, np.array([r["sxx"] for r in rows]))
        print(
            f"v1.1 th={deg:g}: vertex along the path {vx:.3f} mm (lane 99.97; f/cos ="
            f" {100.0 / math.cos(math.radians(deg)):.3f})"
        )
    paraxial_patch.install()


def _pair_boundary(rot, vertex, waist_g, axis, w, S, F, P0, h):
    """The true input on the lens plane, with its own sphere and the image sphere's chief value taken out."""

    def boundary(xi, eta, x, y):
        pl = np.stack([x, y, np.zeros_like(x)], axis=-1)
        pg = pl @ rot.T + vertex
        u_in, _ = refs.gaussian_at(pg, waist_g, axis, w, WL_MM)
        rs = np.sqrt((x - S[0]) ** 2 + (y - S[1]) ** 2 + S[2] ** 2)
        rs0 = np.sqrt(((P0 - S) ** 2).sum())
        rf0 = np.sqrt(((P0 - F) ** 2).sum())
        # the sphere phase is added in rs_points, take its value at the chief hit out and put in the plan's piston
        return u_in * np.exp(1j * K0 * (rs - rs0)) * np.exp(-1j * K0 * rf0) * np.exp(0.5j * K0 * h * h / 1000.0)

    return boundary


def check_pair():
    """Row's pair phase, and the lane's not-checked f = 1000 with theta != 0: lens arm against RS along cuts on the
    detector plane normal to the input chief, against the thing under test ``arm_on_detector``."""
    import e1_g_ideal_lens as lane

    print(
        "lens arm, f = 1000, z = 100, w = 1, waist on input plane. RS vs lane's detector evaluation, phase incl. piston"
    )
    w = 1.0
    waist_s = -10.0
    for h, deg in [(0.1, 0.0), (5.0, 0.0), (0.0, 10.0), (5.0, 10.0), (-5.0, 10.0), (0.0, 20.0), (5.0, 20.0)]:
        system, rot, vertex = system_for(1000.0, (h, 0.0), (0.0, deg), after=100.0)
        source, field, pilot = _input_field(system, w, waist_s, lane.PAIR_GRID)
        pipe = pipeline.WavePipeline(system, GLASS, source, lane.PAIR_GRID, input_field=(field, pilot))
        b = pipeline._Build(pipe, None, False)
        cache = b.run()
        fb = cache.at(b.labels[-1])
        opl = float(b.chief.opl[-1, 0])
        d = rot.T @ np.array([0.0, 0.0, 1.0])
        t = (d[0] / d[2], d[1] / d[2])
        L_in = Z_LENS - waist_s
        ob = refs.Oblique(1000.0, (h, 0.0), t, w, WL_MM)
        # detector plane normal to the outgoing chief at Z from the lens, cuts along x and y and a diagonal
        m = np.asarray(fb.frame.matrix, dtype=float)
        o, ex, ey, ez = m[:3, 3], m[:3, 0], m[:3, 1], m[:3, 2]
        Z = (o - (vertex + rot @ np.array([h, 0.0, 0.0]))) @ ez
        a = np.linspace(-2.4, 2.4, 25)
        pts_g = np.concatenate(
            [
                o + a[:, None] * ex,
                o + a[:, None] * ey,
                o + (a[:, None] * ex + a[:, None] * ey) / math.sqrt(2.0),
            ]
        )
        patch = lane.arm_on_detector(fb, opl, pts_g, None)
        pts_l = (pts_g - vertex) @ rot
        waist_g = np.array([0.0, 0.0, waist_s])
        S_axis = np.array([0.0, 0.0, 1.0])
        zr = K0 * w * w / 2.0
        q_in = L_in + 1j * zr
        R_in = 1.0 / (1.0 / q_in).real
        S = ob.P0 - R_in * ob.u
        z_s = -S[2]
        z_i = 1.0 / (1.0 / 1000.0 - 1.0 / z_s)
        F = np.array([-z_i * S[0] / z_s, -z_i * S[1] / z_s, z_i])
        wlens = math.sqrt(-WL_MM / (math.pi * (1.0 / q_in).imag))
        ob2 = refs.Oblique(1000.0, (h, 0.0), t, wlens, WL_MM)

        boundary = _pair_boundary(rot, vertex, waist_g, S_axis, w, S, F, ob.P0, h)
        truth = rs_points(ob2, pts_l, n_lens=1600, span=4.0, sphere=F, amp_fn=boundary)
        # the RS kernel carries exp(-ikr) and the boundary a chief phase; patch carries -k OPL, same zero (waist)
        wt = np.abs(patch) ** 2
        lit = wt > 1e-3 * wt.max()
        z = truth[lit] * np.conj(patch[lit])
        piston = float(np.angle((wt[lit] * z / np.abs(z)).sum()))
        res = np.angle(z * np.exp(-1j * piston))
        rms = math.sqrt((wt[lit] * res**2).sum() / wt[lit].sum())
        ampl = np.linalg.norm(
            np.abs(truth) / np.abs(truth).max() - np.abs(patch) / np.abs(patch).max()
        ) / np.linalg.norm(np.abs(patch) / np.abs(patch).max())
        print(
            f"h={h:+.1f} th={deg:g}: Z={Z:.3f} piston {piston:+.5f} rad; phase rms no piston {rms:.2e} rad, incl."
            f" {math.hypot(piston, rms):.2e} (limit {2 * math.pi / 31:.4f}); amp rel L2 {ampl:.2e}; rep"
            f" {fb.representation};"
            f" warn {sorted({c for c, _ in cache.warnings})}"
        )


def check_far():
    """Fan against RS away from focus, on a lens grid that resolves the kernel, and f < 0 with a beam small enough"
    " to."""
    print("planes away from focus. n_lens from the phase gradient k |1/Z - 1/Zf| (|P| + |P_s|) at 3 w each")
    for f, w, h, deg, Zs, n_lens in [
        (100.0, 1.0, 0.0, 20.0, (53.209, 159.627), 1600),
        (100.0, 1.0, 5.0, 10.0, (51.265,), 1600),
        (-100.0, 0.5, 0.0, 20.0, (50.0, 100.0), 1400),
        (-100.0, 0.5, 2.5, 10.0, (100.0,), 1400),
        (-100.0, 0.5, -2.5, 10.0, (100.0,), 1400),
    ]:
        c = Case(f, (h, 0.0), (0.0, deg), w)
        ob = c.ob
        for Z in Zs:
            m = c.centroid(Z)
            rs = refs.rs_plane(ob, m["Z"], n_lens=n_lens, n_det=20, reach=4.5, span=4.0)
            fn = refs.fan(ob, m["Z"])
            closed = refs.fan_second_order(ob, m["Z"])
            print(
                f"f={f:g} w={w:g} h={h:+g} th={deg:g} Z={m['Z']:.3f} (Zf {ob.Zf:+.3f}): centroid um: patch"
                f" {m['d1'] * 1e3:+.4f} fan"
                f" {fn['c1'] * 1e3:+.4f} closed {closed * 1e3:+.4f} RS {rs['c1'] * 1e3:+.4f}; fan-patch"
                f" {(fn['c1'] - m['d1']) / m['dx']:+.3f} px (dx {m['dx'] * 1e3:.2f} um); offset / w(Z)"
                f" {abs(fn['c1']) / (2.0 * fn['s1']):.2e};"
                f" sxx patch/RS {m['sxx'] / rs['s1'] ** 2:.4f}, syy {m['syy'] / rs['s2'] ** 2:.4f}"
            )


def check_phase_far():
    """Phase of the patch against RS away from focus, along three cuts of the patch's own grid: the row only scanned
    +-2 zR, where the lens phase's quartic term is least visible."""
    print("phase vs RS at far planes, 75 points on three cuts, piston removed")
    for f, w, h, deg, Zs in [
        (100.0, 1.0, 0.0, 20.0, (50.0, 160.0)),
        (100.0, 1.0, 5.0, 10.0, (50.0,)),
        (100.0, 2.0, 0.0, 20.0, (53.0,)),
    ]:
        c = Case(f, (h, 0.0), (0.0, deg), w)
        ob = c.ob
        for Z in Zs:
            field, fr = c.plane(Z)
            x, y, full = c.full_field(field)
            i = np.abs(full) ** 2
            tot = i.sum()
            sx = math.sqrt((i.sum(axis=0) @ x[0] ** 2) / tot)
            sy = math.sqrt((i.sum(axis=1) @ y[:, 0] ** 2) / tot)
            nx, ny = full.shape[1] // 2, full.shape[0] // 2
            step_x, step_y = max(1, int(2.5 * sx / field.dx / 12)), max(1, int(2.5 * sy / field.dy / 12))
            k = np.arange(-12, 13)
            idx = [
                *((ny, nx + a * step_x) for a in k),
                *((ny + a * step_y, nx) for a in k),
                *((ny + a * step_y, nx + a * step_x) for a in k),
            ]
            iy, ix = np.array(idx).T
            X, Y = x[0, ix], y[iy, 0]
            pts = fr["o"] + X[..., None] * fr["ex"] + Y[..., None] * fr["ey"]
            n_lens = 1600 if w < 1.5 else 3000
            truth = rs_points(ob, pts, n_lens=n_lens, span=4.0)
            sub = full[iy, ix]
            zz = truth * np.conj(sub)
            wt = np.abs(sub) ** 2
            piston = np.angle((wt * zz / np.abs(zz)).sum())
            res = np.angle(zz * np.exp(-1j * piston))
            rms = math.sqrt((wt * res**2).sum() / wt.sum()) / (2.0 * math.pi)
            scale = np.sqrt((np.abs(truth) ** 2).sum() / (np.abs(sub) ** 2).sum())
            amp = np.linalg.norm(np.abs(truth) - scale * np.abs(sub)) / np.linalg.norm(np.abs(truth))
            print(
                f"f={f:g} w={w:g} h={h:+g} th={deg:g} Z={fr['Z']:.2f}: phase rms {rms:.2e} waves, max"
                f" {np.abs(res).max() / (2 * math.pi):.2e},"
                f" amp rel L2 {amp:.2e}, rep {field.representation}"
            )


def check_mirror():
    """Row (iv): a mirror before the lens, the lens unmoved. Chief, local slope and h by plain reflection."""
    print(
        "row (iv): mirror 20 mm before the lens, tilted theta/2 from its 45 deg fold; my geometry, the patch under test"
    )
    d = 20.0
    for theta_deg in (5.0, 10.0, 20.0):
        for w in (1.0, 2.0):
            phi = 45.0 + 0.5 * theta_deg
            c_, s_ = math.cos(math.radians(phi)), math.sin(math.radians(phi))
            mirror = make_surface(2, is_mirror=True, thickness=-d * s_, before=Decenter(0.0, 0.0, phi, 0.0, 0.0, 0))
            lens = replace(paraxial_surface(3, 100.0, 300.0), before=Decenter(0.0, d * c_, -90.0 - phi, 0.0, 0.0, 0))
            surfaces = [
                make_surface(0, thickness=math.inf),
                make_surface(1, thickness=Z_LENS),
                mirror,
                lens,
                make_surface(4),
            ]
            system = build_system(surfaces, wavelengths_um=(WL_UM,))
            m = np.asarray(surface_frames(system)[3].matrix, dtype=float)
            rot, vertex = m[:3, :3], m[:3, 3]
            # chief: +z from the origin, reflected by a plane through (0, 0, Z_LENS) with the mirror's tilted normal
            mm = np.asarray(surface_frames(system)[2].matrix, dtype=float)
            n_m = mm[:3, 2]
            d_in = refs.reflect_dir(np.array([0.0, 0.0, 1.0]), n_m)
            origin = np.array([0.0, 0.0, Z_LENS])
            axis = rot[:, 2]
            hit = origin + ((vertex - origin) @ axis) / (d_in @ axis) * d_in
            dl = rot.T @ d_in
            hl = rot.T @ (hit - vertex)
            ob = refs.Oblique(100.0, (hl[0], hl[1]), (dl[0] / dl[2], dl[1] / dl[2]), w, WL_MM)
            source = LaserSource(WL_UM, (w, w), 0.0, (1.0, 1.0))
            b = pipeline._Build(pipeline.WavePipeline(system, GLASS, source, GRID), None, False)
            cache = b.run()
            lo, hi, span = b.labels[3], b.labels[4], b.paths[4] - b.paths[3]
            _, _, zrx, _ = refs.beam_size(ob, ob.Zf)
            rows = []
            for off in np.linspace(-2.0, 2.0, 5):
                field = cache.at(lo + (ob.Zf + off * zrx) * (hi - lo) / span)
                f_m = np.asarray(field.frame.matrix, dtype=float)
                ol = rot.T @ (f_m[:3, 3] - vertex)
                i = np.abs(np.asarray(field.u, dtype=np.complex128)) ** 2
                ny, nx = i.shape
                x = (np.arange(nx) - nx // 2) * field.dx
                yy = (np.arange(ny) - ny // 2) * field.dy
                cx, cy = (i.sum(axis=0) @ x) / i.sum(), (i.sum(axis=1) @ yy) / i.sum()
                exl, eyl, ezl = f_m[:3, 0] @ rot, f_m[:3, 1] @ rot, f_m[:3, 2] @ rot
                cl = ol + cx * exl + cy * eyl
                Z = float((ol - ob.P0) @ ob.v)
                rel = cl - (ob.P0 + Z * ob.v)
                fn = refs.fan(ob, Z)
                rows.append(
                    {
                        "Z": Z,
                        "chief_px": math.hypot(rel @ ob.g1 / field.dx, rel @ ob.g2 / field.dy),
                        "fan_px": abs(rel @ ob.g1 - fn["c1"]) / field.dx,
                        "dir": float(np.linalg.norm(ezl - ob.v)),
                        "sxx": float((i.sum(axis=0) @ (x - cx) ** 2) / i.sum()),
                        "syy": float((i.sum(axis=1) @ (yy - cy) ** 2) / i.sum()),
                    }
                )
            zs = np.array([r["Z"] for r in rows])
            vx = refs.waist_fit(zs, np.array([r["sxx"] for r in rows]))
            vy = refs.waist_fit(zs, np.array([r["syy"] for r in rows]))
            qin = float(np.linalg.norm(hit - origin)) + Z_LENS + 1j * math.pi * w * w / WL_MM
            exp = -(1.0 / (1.0 / qin - ob.c_out / 100.0)).real
            print(
                f"theta={theta_deg:g} w={w:g}: local h={hl[0]:+.3f},{hl[1]:+.3f} slope"
                f" {dl[0] / dl[2]:+.4f},{dl[1] / dl[2]:+.4f};"
                f" Zf {ob.Zf:.4f}; vertex x {vx - ob.Zf:+.4f} y {vy - ob.Zf:+.4f} (kept q {exp - ob.Zf:+.4f}); chief"
                f" {max(r['chief_px'] for r in rows):.1e} px; fan {max(r['fan_px'] for r in rows):.3f} px; dir"
                f" {max(r['dir'] for r in rows):.1e};"
                f" c'/c {ob.c_out / ob.c_in:.4f}; warn {sorted({code for code, _ in cache.warnings})}"
            )


def check_bits():
    """h = 0, theta = 0 bit-identical, on my own builds; thresholds; small steps past them, where a mismatch cannot hide
    behind an answer of exactly 0."""

    def field_bits(f, h, tilt_rad, w, ap=()):
        c = Case(f, h, (0.0, math.degrees(tilt_rad)), w, apertures=ap)
        out = []
        for Z in (0.0, 50.0, 100.0, 150.0):
            fld, _ = c.plane(Z)
            out.append((np.array(fld.u), fld.dx, fld.dy, fld.representation))
        return out

    print("patch off vs on, field bits at Z = 0, 50, 100, 150")
    ap = (Aperture("circ", 0.0, 2.0, 2.0, 0.0, 0.0, False),)
    for name, f, h, t, w, aps in [
        ("on axis", 100.0, (0.0, 0.0), 0.0, 1.0, ()),
        ("on axis, f < 0", -100.0, (0.0, 0.0), 0.0, 1.0, ()),
        ("on axis, aperture", 100.0, (0.0, 0.0), 0.0, 1.0, ap),
        ("h 0.5e-12", 100.0, (0.5e-12, 0.0), 0.0, 1.0, ()),
        ("theta 0.5e-9", 100.0, (0.0, 0.0), 0.5e-9, 1.0, ()),
    ]:
        paraxial_patch.uninstall()
        a = field_bits(f, h, t, w, aps)
        paraxial_patch.install()
        b = field_bits(f, h, t, w, aps)
        same = all(np.array_equal(x[0], y[0]) and x[1:] == y[1:] for x, y in zip(a, b, strict=True))
        print(f"{name}: bit-identical {same}")
    print("just past the thresholds: new path vs v1.1, rel L2 of u at Z = 100 (the lane's h 2e-12 reads exactly 0.0)")
    for h, t in [(2e-12, 0.0), (0.0, 2e-9), (1e-9, 0.0), (0.0, 1e-7), (1e-6, 0.0), (0.0, 1e-5), (1e-4, 1e-4)]:
        paraxial_patch.uninstall()
        a = Case(100.0, (h, 0.0), (0.0, math.degrees(t)), 1.0).plane(100.0)[0]
        paraxial_patch.install()
        b = Case(100.0, (h, 0.0), (0.0, math.degrees(t)), 1.0).plane(100.0)[0]
        ua, ub = np.asarray(a.u, dtype=np.complex128), np.asarray(b.u, dtype=np.complex128)
        rel = np.linalg.norm(ua - ub) / np.linalg.norm(ua) if ua.shape == ub.shape else float("nan")
        dirs = np.linalg.norm(np.asarray(a.frame.matrix)[:3, 2] - np.asarray(b.frame.matrix)[:3, 2])
        print(f"h={h:g} theta={t:g} rad: rel L2 {rel:.2e}, dir change {dirs:.1e}")


def check_controls():
    """Planted defects: each of my estimators must trip."""
    print("controls")
    ob = refs.Oblique(100.0, (0.0, 0.0), (math.tan(math.radians(20.0)), 0.0), 1.0)
    _, _, zrx, _ = refs.beam_size(ob, ob.Zf)
    Z = ob.Zf - 2.0 * zrx
    good = refs.rs_plane(ob, Z, n_lens=160, n_det=32)["c1"]
    moved = refs.rs_plane(ob, Z, n_lens=160, n_det=32, F_shift=tuple(ob.g1 * 1e-4))["c1"]
    print(
        f"RS: focus moved 0.1 um along g1: centroid {good * 1e3:+.4f} -> {moved * 1e3:+.4f} um (expect"
        f" +{0.1 * (2 * zrx / ob.Zf - 1) * -1:.4f} shift)"
    )
    print(
        f"RS: flux factor off: {refs.rs_plane(ob, Z, n_lens=160, n_det=32, flux=False)['c1'] * 1e3:+.4f} um (differs"
        f" from fan {refs.fan(ob, Z)['c1'] * 1e3:+.4f})"
    )
    # the sign test: rays and RS must focus a converging f = 100 lens at +100 mm on axis
    on = refs.Oblique(100.0, (0.0, 0.0), (0.0, 0.0), 1.0)
    zs = 100.0 + np.linspace(-4.0, 4.0, 5)
    s = [refs.rs_plane(on, float(z), n_lens=160, n_det=32)["s1"] ** 2 for z in zs]
    print(f"sign test: RS waist for f=+100 at {refs.waist_fit(zs, np.array(s)):.4f} mm (Gaussian shift -0.0406)")
    # patch: estimator catches v1.1 and C alone
    paraxial_patch.uninstall()
    c = Case(100.0, (5.0, 0.0), (0.0, 10.0), 1.0)
    m = c.centroid(c.ob.Zf)
    print(
        f"v1.1 on the same scene: centroid vs chief {math.hypot(m['d1'] / m['dx'], m['d2'] / m['dy']):.1f} px, dir"
        f" {m['dir']:.3e}"
    )
    paraxial_patch.install()
    with paraxial_patch.variant(curvature="c"):
        c = Case(100.0, (5.0, 0.0), (0.0, 10.0), 1.0)
    rows = [c.centroid(c.ob.Zf + o) for o in np.linspace(-4.0, 4.0, 5)]
    zr = np.array([r["Z"] for r in rows])
    vx = refs.waist_fit(zr, np.array([r["sxx"] for r in rows]))
    vy = refs.waist_fit(zr, np.array([r["syy"] for r in rows]))
    print(f"C alone: x-y focus difference {abs(vx - vy):.3f} mm (trips 0.2 mm)")
    # the kept-beam model: my exit_rs with 'kept' must land on the patch, 'warped' on the fan (run in check_warp)


CHECKS = {
    "planes": check_planes,
    "phase": check_phase,
    "warp": check_warp,
    "fneg": check_fneg,
    "range": check_range,
    "clip": check_clip,
    "shapes": check_shapes,
    "curved": check_curved,
    "skew": check_skew,
    "replay": check_replay,
    "focus": check_focus,
    "pair": check_pair,
    "far": check_far,
    "phasefar": check_phase_far,
    "mirror": check_mirror,
    "bits": check_bits,
    "controls": check_controls,
}


def main() -> None:
    names = sys.argv[1:] or ["all"]
    if names == ["all"]:
        names = list(CHECKS)
    paraxial_patch.install()
    with common.cpu_slots(1):
        for name in names:
            print(f"\n=== {name} ===", flush=True)
            try:
                CHECKS[name]()
            except Exception:  # one check's failure is a result; the others still run
                traceback.print_exc(file=sys.stdout)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
