"""E1f cause: which part of the routing fit at the mirror breaks the next leg (verifier p0-v-reverse).

One case at a time (w0, delta), each case one folded build per counterfactual, against ``refkit.round_trip``:

  asis      v1.1.
  fitoff    ``pipeline.M2_ROUTE_MIN = inf``: no routing fit anywhere (paraxial pilots).
  mirroroff the fit after the lens stays; a flat mirror has none and goes back to the paraxial pilot.
  routepass a flat mirror passes the routing pilot on (Q and M^2 unchanged), as an iris does.
  keepc     the mirror's refit keeps its fitted sphere c, but the imaginary part of its Q comes from the route pilot
            that arrived. If this cures the failure, the short sphere radius is harmless.
  keepg     the mirror's refit keeps its collapsed imaginary part, but its sphere is replaced by a long one (R = 50 mm).
            If this does not cure the failure, the sphere centre is not what blows the window up.
  beamwt    the refit weights its ray fan by the field's own intensity at the fan points, not by the paraxial pilot's.

Run: ``uv run python scripts/bench_p0/verify/p0-v-reverse_e1f_cause.py --w0 2.5 --delta 0 --modes asis,keepc,keepg``.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import numpy as np  # noqa: E402

K = importlib.import_module("p0-v-reverse_refkit")
S = importlib.import_module("p0-v-reverse_scene")

import optray.wave.pipeline as P  # noqa: E402
from optray.wave.pilot_m2 import LIT_WEIGHT  # noqa: E402

ORIG_FIT = P.fit_route
ORIG_ROUTE_FIT = P._Build._route_fit
ORIG_SEG = P._Build._segment
ORIG_RAY_COS = P._ray_cosines
LOG: list[dict] = []


def _q_w(q, k0: float) -> float:
    b = -np.linalg.inv(np.asarray(q)).imag[0, 0]
    return math.sqrt(2.0 / (k0 * b)) if b > 0 else math.inf


def _fit_wrap(xy, u, weight, n, k0, m2_in=1.0):
    r = ORIG_FIT(xy, u, weight, n, k0, m2_in)
    lit = weight >= LIT_WEIGHT * float(weight.max(initial=0.0))
    x = xy[lit, 0]
    w = weight[lit]
    LOG.append(
        {
            "kind": "fit",
            "n_rays": int(len(weight)),
            "n_lit": int(np.count_nonzero(lit)),
            "r_fan_mm": float(np.hypot(xy[:, 0], xy[:, 1]).max()),
            "r_lit_mm": float(np.hypot(xy[lit, 0], xy[lit, 1]).max()),
            "sigma_x_mm": float(math.sqrt(np.sum(w * x * x) / np.sum(w))),
            "m2_in": float(m2_in),
            "m2": None if r is None else float(r.m2),
            "R_fit_mm": None if r is None or r.curvature[0] == 0.0 else 1.0 / r.curvature[0],
            "w_pilot_mm": None if r is None else _q_w(r.q, k0),
            "re_q_mm": None if r is None else float(np.asarray(r.q).real[0, 0]),
            "residual": None if r is None else float(r.residual),
        }
    )
    return r


def _seg_wrap(self, start, lo, hi, length, k_after, bind, analytic=None, m=1.0):
    s = ORIG_SEG(self, start, lo, hi, length, k_after, bind, analytic, m)
    f0, p0 = s.start
    f1 = s.end[0]
    self.last_route = s.end[1]
    LOG.append(
        {
            "kind": "seg",
            "lo": round(lo, 4),
            "hi": round(hi, 4),
            "start_half_mm": 0.5 * f0.u.shape[1] * f0.dx,
            "end_half_mm": 0.5 * f1.u.shape[1] * f1.dx,
            "end_dx_um": f1.dx * 1e3,
            "pilot_waist_minus_lo": P.waist_plane_s_mm(p0) - lo,
            "pilot_w_mm": P._pilot_w(p0)[0],
            "route_m": m,
        }
    )
    return s


def route_as_is(build, field, m2_in: float) -> P.RouteFit:
    """The pilot that arrived, passed on, against the sphere the field is already on: a flat mirror has no power."""
    if field.representation == "sphere_exact":
        c = tuple(0.0 if math.isinf(r) else 1.0 / r for r in field.ref_R)
    else:
        q = np.asarray(field.ref_Q if field.representation == "sphere_quad" else build.last_route.Q)
        q_inv = np.linalg.inv(q).real / field.n
        c = (float(q_inv[0, 0]), float(q_inv[1, 1]))
    return P.RouteFit((float(c[0]), float(c[1])), np.asarray(build.last_route.Q), m2_in, 0.0)


def set_mode(mode: str) -> None:
    P.fit_route = _fit_wrap
    P._Build._segment = _seg_wrap
    P._Build._route_fit = ORIG_ROUTE_FIT
    P.M2_ROUTE_MIN = 2.0
    if mode == "asis":
        return
    if mode == "fitoff":
        P.M2_ROUTE_MIN = math.inf
        return

    def at_mirror(self, op) -> bool:
        return self.surfaces[op.first].is_mirror and op.first == op.end

    if mode == "mirroroff":

        def route_fit(self, op, field, pilot, m2_in):
            return None if at_mirror(self, op) else ORIG_ROUTE_FIT(self, op, field, pilot, m2_in)

    elif mode == "routepass":

        def route_fit(self, op, field, pilot, m2_in):
            if m2_in > 1.0 and at_mirror(self, op):  # with or without a usable fan (w0 >= 3: fit_route says None)
                return route_as_is(self, field, m2_in)
            return ORIG_ROUTE_FIT(self, op, field, pilot, m2_in)

    elif mode == "keepc":

        def route_fit(self, op, field, pilot, m2_in):
            fit = ORIG_ROUTE_FIT(self, op, field, pilot, m2_in)
            if fit is not None and m2_in > 1.0 and at_mirror(self, op):
                g = -np.linalg.inv(np.asarray(self.last_route.Q)).imag
                q_inv = field.n * np.diag(fit.curvature) - 1j * g
                return dataclasses.replace(fit, q=np.linalg.inv(q_inv))
            return fit

    elif mode == "keepg":

        def route_fit(self, op, field, pilot, m2_in):
            fit = ORIG_ROUTE_FIT(self, op, field, pilot, m2_in)
            if fit is not None and m2_in > 1.0 and at_mirror(self, op):
                c = (1.0 / 50.0, 1.0 / 50.0)
                g = -np.linalg.inv(np.asarray(fit.q)).imag
                return dataclasses.replace(fit, curvature=c, q=np.linalg.inv(field.n * np.diag(c) - 1j * g))
            return fit

    elif mode == "beamwt":

        def route_fit(self, op, field, pilot, m2_in):
            if not (m2_in > 1.0 and at_mirror(self, op)):
                return ORIG_ROUTE_FIT(self, op, field, pilot, m2_in)
            # As ORIG_ROUTE_FIT, the fan's weight read from the field itself (nearest pixel).
            hx, hy = self._unclipped_support(op.first, field, pilot)
            g = np.linspace(-1.0, 1.0, P.ROUTE_RAYS)
            gx, gy = np.meshgrid(g * hx, g * hy)
            keep = np.hypot(gx / hx, gy / hy) <= 1.0
            x, y = gx[keep], gy[keep]
            a, b = P._ray_cosines(field, pilot, x, y)
            ny, nx = field.u.shape
            ix = np.clip(np.rint(x / field.dx).astype(int) + nx // 2, 0, nx - 1)
            iy = np.clip(np.rint(y / field.dy).astype(int) + ny // 2, 0, ny - 1)
            u = np.asarray(field.u)
            weight = (u.real.astype(np.float64) ** 2 + u.imag.astype(np.float64) ** 2)[iy, ix]
            ok = weight > 0.0
            ox, oy = self._out_axes(op, field)
            n_out = float(self.media[op.end])
            gz = np.sqrt(np.clip(1.0 - a * a - b * b, 0.0, None))
            ex, ey, ez, _ = P._axes(field.frame)
            d_in = a[:, None] * ex + b[:, None] * ey + gz[:, None] * ez
            nrm = np.asarray(self.frames[op.first])[:3, 2]
            d_out = d_in - 2.0 * (d_in @ nrm)[:, None] * nrm
            xy = np.stack([x[ok], y[ok]], axis=1)
            uu = n_out * np.stack([d_out[ok] @ ox, d_out[ok] @ oy], axis=1)
            return P.fit_route(xy, uu, weight[ok], n_out, pilot.k0_per_mm, m2_in)

    else:
        raise ValueError(mode)
    P._Build._route_fit = route_fit


def run_case(
    w0: float, delta: float, t_out: float, modes: list[str], n: int, model: str, z0: float = 100.0
) -> list[dict]:
    d = S.bfl_la1131() + delta
    n_h = 9000 if w0 > 3.0 else 6000
    rt = K.round_trip(w0, z0, delta, t_out, S.WL, max(3.6 * w0, 3.0), n_h)
    p0 = 0.5 * math.pi * w0 * w0
    u_ref = rt.u_out * math.sqrt(p0)
    rows = []
    set_mode("asis")
    unf = S.build(S.unfolded_la1131(d, t_out), w0, n=n, model=model, waist_s=-z0)
    f_unf = unf.at(unf.s_range()[1])
    unf_ref = S.compare_to_radial(f_unf, rt.h.r, u_ref)["rel_l2"]
    for mode in modes:
        set_mode(mode)
        LOG.clear()
        row = {
            "mode": mode,
            "w0": w0,
            "delta": delta,
            "t_out": t_out,
            "unf_vs_ref": unf_ref,
            "unf_power": S.power(f_unf) / p0,
        }
        try:
            cache = S.build(S.folded_la1131(d, t_out), w0, n=n, model=model, waist_s=-z0)
            s_end = cache.s_range()[1]
            f = cache.at(s_end)
            row.update(
                fold_power=S.power(f) / p0,
                fold_vs_ref=S.compare_to_radial(f, rt.h.r, u_ref)["rel_l2"],
                fold_vs_unf=S.compare_fields(f, f_unf)["rel_l2"],
                warn=S.warn_codes(cache, s_end),
                half_mm=0.5 * f.u.shape[1] * f.dx,
            )
        except Exception as exc:  # the failure is the measurement
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["log"] = list(LOG)
        rows.append(row)
        print(
            f"{mode:10s} w0={w0} d={delta} T={t_out} P {row.get('fold_power', math.nan):.5f} vs_ref "
            f"{row.get('fold_vs_ref', math.nan):.3e} vs_unf {row.get('fold_vs_unf', math.nan):.3e} "
            f"(unf vs ref {unf_ref:.3e}) warn {row.get('warn')} {row.get('error', '')}",
            flush=True,
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w0", type=float, default=2.5)
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--t", type=float, default=100.0)
    ap.add_argument("--z0", type=float, default=100.0)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--model", default="ray")
    ap.add_argument("--modes", default="asis,fitoff,mirroroff,routepass,keepc,keepg,beamwt")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    with common.cpu_slots(1):
        rows = run_case(args.w0, args.delta, args.t, args.modes.split(","), args.n, args.model, args.z0)
    if args.verbose:
        for row in rows:
            print(row["mode"])
            for rec in row["log"]:
                print("   ", {k: (round(v, 7) if isinstance(v, float) else v) for k, v in rec.items()})
    if args.out:
        with open(args.out, "a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
