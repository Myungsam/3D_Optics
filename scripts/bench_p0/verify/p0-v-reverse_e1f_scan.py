"""E1f failure map, rebuilt independently (verifier p0-v-reverse, plan line 402).

LA1131 curved side first, flat mirror BFL + delta past the lens, back through the lens, detector T past it, against
(a) the same path unfolded through the same v1.1 pipeline and (b) ``refkit.round_trip``: own Snell for the lens passes,
own exact Hankel ASM in the air gaps. Every number comes from this script, with no input from the E1f script.

Modes (monkeypatched here only, ``src/`` untouched):
  asis      v1.1 as it is
  fitoff    ``pipeline.M2_ROUTE_MIN = inf``: no routing fit anywhere
  mirroroff the routing fit stays after the lens, none at a flat mirror (the pilot goes back to the paraxial one there)
  routepass a flat mirror passes the routing pilot on, like an iris does (run() keeps r_in and m2)

Run: ``uv run python scripts/bench_p0/verify/p0-v-reverse_e1f_scan.py --mode asis --out <file.jsonl>``
Other flags: ``--w0 1,2 --delta 0,1 --gaps 5,20 --t 100 --z0 100 --n 512 --no-ref --model ray``; ``--gaps`` adds gaps
from
the plano vertex to the ``--delta`` list (from the BFL). The default grid is E1f's own 8 x 20 scan geometry (z0 = T =
100
mm), so the two maps can be read case by case, plus delta = +-10 and +-0.1. The wave reference runs where its window and
Nyquist budget allow (``reference``); elsewhere the case has the unfolded comparison only.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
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


class Log:
    """What the routing did in one build: one record per routing fit and per free segment."""

    def __init__(self) -> None:
        self.fits: list[dict] = []
        self.segs: list[dict] = []

    def clear(self) -> None:
        self.fits.clear()
        self.segs.clear()


LOG = Log()
_ORIG_FIT = P.fit_route
_ORIG_SEG = P._Build._segment
_ORIG_ROUTE_FIT = P._Build._route_fit
_ORIG_RUN = P._Build.run


def _fit_wrap(xy, u, weight, n, k0, m2_in=1.0):
    r = _ORIG_FIT(xy, u, weight, n, k0, m2_in)
    lit = weight >= LIT_WEIGHT * float(weight.max(initial=0.0))
    LOG.fits.append(
        {
            "n_rays": int(len(weight)),
            "n_lit": int(np.count_nonzero(lit)),
            "r_fan": float(np.hypot(xy[:, 0], xy[:, 1]).max()),
            "m2_in": float(m2_in),
            "m2": None if r is None else float(r.m2),
            "c": None if r is None else float(r.curvature[0]),
            "residual": None if r is None else float(r.residual),
            "w_q_mm": None if r is None else _q_w(r.q, k0),
        }
    )
    return r


def _q_w(q, k0) -> float:
    b = -np.linalg.inv(np.asarray(q)).imag[0, 0]
    return math.sqrt(2.0 / (k0 * b)) if b > 0 else math.inf


def _seg_wrap(self, start, lo, hi, length, k_after, bind, analytic=None, m=1.0):
    s = _ORIG_SEG(self, start, lo, hi, length, k_after, bind, analytic, m)
    f0, p0 = s.start
    f1 = s.end[0]
    self.last_route = s.end[1]  # the routing pilot arriving at the next operator (routepass)
    LOG.segs.append(
        {
            "lo": lo,
            "hi": hi,
            "start_half": 0.5 * f0.u.shape[1] * f0.dx,
            "start_dx_um": f0.dx * 1e3,
            "end_half": 0.5 * f1.u.shape[1] * f1.dx,
            "end_dx_um": f1.dx * 1e3,
            "pilot_w": P._pilot_w(p0)[0],
            "pilot_waist": P.waist_plane_s_mm(p0),
            "m": m,
        }
    )
    return s


def _route_as_is(build, field, m2_in: float) -> P.RouteFit:
    """The pilot that arrived, passed on, against the sphere the field is already on: a flat mirror has no power."""
    if field.representation == "sphere_exact":
        c = tuple(0.0 if math.isinf(r) else 1.0 / r for r in field.ref_R)
    else:
        q = np.asarray(field.ref_Q if field.representation == "sphere_quad" else build.last_route.Q)
        q_inv = np.linalg.inv(q).real / field.n
        c = (float(q_inv[0, 0]), float(q_inv[1, 1]))
    return P.RouteFit((float(c[0]), float(c[1])), np.asarray(build.last_route.Q), m2_in, 0.0)


def set_mode(mode: str) -> None:
    """Install the instrumentation and one counterfactual (module docstring)."""
    P.fit_route = _fit_wrap
    P._Build._segment = _seg_wrap
    P._Build._route_fit = _ORIG_ROUTE_FIT
    P.M2_ROUTE_MIN = 2.0
    if mode == "asis":
        return
    if mode == "fitoff":
        P.M2_ROUTE_MIN = math.inf
        return
    if mode == "mirroroff":

        def no_fit_at_mirror(self, op, field, pilot, m2_in):
            if self.surfaces[op.first].is_mirror and op.first == op.end:
                return None
            return _ORIG_ROUTE_FIT(self, op, field, pilot, m2_in)

        P._Build._route_fit = no_fit_at_mirror
        return
    if mode == "routepass":

        def keep_route_at_mirror(self, op, field, pilot, m2_in):
            if m2_in > 1.0 and self.surfaces[op.first].is_mirror and op.first == op.end:
                return _route_as_is(self, field, m2_in)
            return _ORIG_ROUTE_FIT(self, op, field, pilot, m2_in)

        P._Build._route_fit = keep_route_at_mirror
        return
    raise ValueError(mode)


def one_build(system, w0: float, n: int, model: str, z0: float) -> dict:
    LOG.clear()
    t0 = time.perf_counter()
    try:
        cache = S.build(system, w0, n=n, model=model, waist_s=-z0)
    except Exception as exc:  # a build that dies is a result of the map, with its reason
        return {"error": f"{type(exc).__name__}: {exc}", "t_s": time.perf_counter() - t0, "fits": list(LOG.fits)}
    s_end = cache.s_range()[1]
    field = cache.at(s_end)
    return {
        "cache": cache,
        "field": field,
        "s_end": s_end,
        "warn": S.warn_codes(cache, s_end),
        "warn_all": sorted({c for c, _ in cache.warnings}),
        "fits": list(LOG.fits),
        "segs": list(LOG.segs),
        "stats": S.stats(field),
        "t_s": time.perf_counter() - t0,
    }


def reference(
    w0: float, delta: float, t_out: float, z0: float, flat_first: bool = False
) -> tuple[np.ndarray, np.ndarray] | None:
    """Own radial reference, power scaled to the pipeline's unit peak at the source waist (P0 = pi w0^2 / 2). The window
    holds the beam on the way back (grown by the distance past the focus); None when that needs more than the kernel's
    memory or a pitch too coarse for the lit rays (kr_max = pi/dr against k*theta at r = 2.6 w)."""
    bfl = K.la1131_bfl(S.WL)
    grow = max(1.0, abs(bfl + 2.0 * delta) / 50.0)
    r_max = max(3.6 * w0 * grow, 3.0)
    need = r_max / 1.6e-3
    fit = [m for m in (6000, 9000, 13000) if m >= need]  # few sizes: a new kernel costs its J0 table
    if not fit:
        return None
    try:
        rt = K.round_trip(w0, z0, delta, t_out, S.WL, r_max, fit[0], flat_first)
    except ValueError:  # the return beam folds on the plano face: its geometric lens map has no single ray per point
        return None
    return rt.h.r, rt.u_out * math.sqrt(0.5 * math.pi * w0 * w0)


def run_case(
    w0: float, delta: float, t_out: float, n: int, model: str, with_ref: bool, flat_first: bool, z0: float
) -> dict:
    d = (S.efl_la1131() if flat_first else S.bfl_la1131()) + delta
    fold = one_build(S.folded_la1131(d, t_out, flat_first), w0, n, model, z0)
    unf = one_build(S.unfolded_la1131(d, t_out, flat_first), w0, n, model, z0)
    p0 = 0.5 * math.pi * w0 * w0
    rec: dict = {
        "w0": w0,
        "delta": delta,
        "t_out": t_out,
        "n": n,
        "model": model,
        "flat_first": flat_first,
        "fold_t_s": fold["t_s"],
        "unf_t_s": unf["t_s"],
    }
    for name, res in (("fold", fold), ("unf", unf)):
        if "error" in res:
            rec[f"{name}_error"] = res["error"]
            rec[f"{name}_fits"] = res["fits"]
            continue
        rec[f"{name}_power"] = res["stats"]["power"] / p0
        rec[f"{name}_w"] = res["stats"].get("wx")
        rec[f"{name}_half"] = res["stats"].get("half_mm")
        rec[f"{name}_warn"] = res["warn"]
        rec[f"{name}_warn_all"] = res["warn_all"]
        rec[f"{name}_fits"] = res["fits"]
        rec[f"{name}_segs"] = res["segs"]
    if "error" not in fold and "error" not in unf:
        cmp_ = S.compare_fields(fold["field"], unf["field"])
        rec["fold_vs_unf"] = cmp_["rel_l2"]
    if with_ref:
        ref = reference(w0, delta, t_out, z0, flat_first)
        if ref is not None:
            r, u = ref
            for name, res in (("fold", fold), ("unf", unf)):
                if "error" not in res and res["stats"]["power"] > 0.0:
                    rec[f"{name}_vs_ref"] = S.compare_to_radial(res["field"], r, u)["rel_l2"]
                    rec[f"{name}_ref_c"] = S.complex_to_radial(res["field"], r, u)
    return rec


def controls() -> None:
    """Planted defects for the comparison functions: each must trip the 1e-2 limit, and the clean case must not."""
    import dataclasses

    set_mode("asis")
    w0, delta, t_out, z0 = 1.0, 0.0, 100.0, 100.0
    d = S.bfl_la1131() + delta
    fold = S.build(S.folded_la1131(d, t_out), w0, n=512, waist_s=-z0)
    unf = S.build(S.unfolded_la1131(d, t_out), w0, n=512, waist_s=-z0)
    f_f, f_u = fold.at(fold.s_range()[1]), unf.at(unf.s_range()[1])
    r, u = reference(w0, delta, t_out, z0)
    r2, u2 = reference(w0, delta + 0.5, t_out, z0)
    rows = {
        "clean fold vs unfolded": S.compare_fields(f_f, f_u)["rel_l2"],
        "clean fold vs reference": S.compare_to_radial(f_f, r, u)["rel_l2"],
        "clean unfolded vs reference": S.compare_to_radial(f_u, r, u)["rel_l2"],
        "same field against itself (must be 0)": S.compare_fields(f_u, f_u)["rel_l2"],
        "planted: pitch 1 % off": S.compare_fields(dataclasses.replace(f_f, dx=f_f.dx * 1.01, dy=f_f.dy * 1.01), f_u)[
            "rel_l2"
        ],
        "planted: reference with the mirror 0.5 mm off": S.compare_to_radial(f_f, r2, u2)["rel_l2"],
        "planted: reference power x 1.05": S.compare_to_radial(f_f, r, u * math.sqrt(1.05))["rel_l2"],
        "clean complex rel L2 fold": S.complex_to_radial(f_f, r, u)["rel_c"],
        "clean complex rel L2 unfolded": S.complex_to_radial(f_u, r, u)["rel_c"],
        "planted: conjugate reference, complex": S.complex_to_radial(f_u, r, np.conj(u))["rel_c"],
    }
    for name, value in rows.items():
        print(f"{name:52s} {value:.3e}", flush=True)
    assert rows["same field against itself (must be 0)"] < 1e-12
    assert rows["planted: pitch 1 % off"] > 1e-2
    assert rows["planted: reference with the mirror 0.5 mm off"] > 1e-2
    assert rows["planted: reference power x 1.05"] > 1e-2
    assert rows["planted: conjugate reference, complex"] > 10.0 * rows["clean complex rel L2 unfolded"]


def main() -> None:
    if "--controls" in sys.argv:
        with common.cpu_slots(1):
            controls()
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="asis")
    ap.add_argument("--w0", default="0.25,0.5,1,1.5,2,2.5,3,4")
    ap.add_argument("--delta", default="-10,-5,-2,-1,-0.5,-0.167,-0.1,-0.05,0,0.05,0.1,0.167,0.5,1,2,5,10")
    ap.add_argument("--gaps", default="5,20,40,45,60,80,100")
    ap.add_argument("--z0", type=float, default=100.0)
    ap.add_argument("--t", default="100")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--model", default="ray")
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--flat-first", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    set_mode(args.mode)
    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done.add((rec["w0"], rec["delta"], rec["t_out"]))
    w0s = [float(v) for v in args.w0.split(",")]
    focus = S.efl_la1131() if args.flat_first else S.bfl_la1131()
    deltas = [float(v) for v in args.delta.split(",")] if args.delta else []
    deltas += [float(v) - focus for v in args.gaps.split(",")] if args.gaps else []
    ts = [float(v) for v in args.t.split(",")]
    with common.cpu_slots(1):
        for w0 in w0s:
            for t_out in ts:
                for delta in deltas:
                    if (w0, delta, t_out) in done:
                        continue
                    rec = run_case(w0, delta, t_out, args.n, args.model, not args.no_ref, args.flat_first, args.z0)
                    rec["mode"] = args.mode
                    with out.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    print(
                        f"{args.mode} w0={w0} d={delta} T={t_out} fold/unf {rec.get('fold_vs_unf', math.nan):.2e} "
                        f"P_f {rec.get('fold_power', math.nan):.5f} P_u {rec.get('unf_power', math.nan):.5f} "
                        f"ref f {rec.get('fold_vs_ref', math.nan):.2e} u {rec.get('unf_vs_ref', math.nan):.2e} "
                        f"warn {rec.get('fold_warn')} t {rec['fold_t_s']:.1f}+{rec['unf_t_s']:.1f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
