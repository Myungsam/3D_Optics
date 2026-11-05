"""E1e's two numeric claims, against the own wave reference (verifier p0-v-reverse; lead's questions on E1e, plan line
401).

Claim 1: a2's fixed ``n_rays`` goes coarse as the field grid grows: S-L residual 0.00041 rad at 512^2, 0.00555 at
2048^2, back
to 0.00048 with n_rays 256.

Claim 2 (the lane left it unverified): the wave-vs-ray residual grows with aberration across the focus, to 0.065 rad at
S-L w0 2.5, and it is a route's numeric error, not diffraction.

The A arm is the plain forward file of ``e1e_direct``; the reference is ``e1e_ref``'s own Snell + exact Hankel ASM,
which
owes nothing to pop4, a2 or the rays' Gaussian overlay. Each variant is read at the same planes (phase RMS and complex
rel L2 on the lit pixels, free piston), so the plane where the error appears is visible:

  asis      v1.1
  nogate    ``pop4.CAUSTIC_GATE_REL = inf``: no caustic Debye leg (D5); the concentric/ASM legs of D3 instead
  fine      field grid 1024^2, n_max 4096
  rays256   n_rays 256
  fitoff    ``pipeline.M2_ROUTE_MIN = inf``: no routing fit

Also the case the glass table raises: two LA1131, w0 = 2, gap 20, where ``ray`` is 16 % from the reference at a glass
Fresnel number of 29, against pure rays (own Snell, ray-tube intensity).

Run: ``uv run python scripts/bench_p0/verify/p0-v-reverse_e1e_numerics.py --out <file.jsonl>`` (one slot, several
minutes).
"""

from __future__ import annotations

import argparse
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
E = importlib.import_module("p0-v-reverse_e1e_ref")
D = importlib.import_module("p0-v-reverse_e1e_direct")

import optray.wave.pipeline as P  # noqa: E402
import optray.wave.propagators.pop4 as POP4  # noqa: E402
from optray.contracts.wave_types import GridSpec  # noqa: E402
from optray.wave.pipeline import WavePipeline  # noqa: E402

WL = S.WL
WL_MM = WL * 1e-3
K0 = 2.0 * math.pi / WL_MM
ORIG_GATE = POP4.CAUSTIC_GATE_REL


def la_scene() -> tuple:
    n = K.n_bk7(WL)
    lens1, lens2 = E.la_flat_first(n), E.la_curved_first(n)
    f = E.focus_from_exit(*lens1)
    gap = 2.0 * f
    a = 0.5 * (250.0 - 2.0 * K.LA1131_CT - gap)
    return lens1, lens2, f, gap, a, 50.0 + 250.0 + a, a + 50.0


def reference_planes(w0: float, n_h: int = 6000) -> tuple:
    """Own wave at the plane list, on the Hankel nodes, scaled to the pipeline's unit peak at the waist."""
    lens1, lens2, f, gap, a, z_first, z_after = la_scene()
    ct = K.LA1131_CT
    h = K.Hankel(max(3.6 * w0, 3.0), n_h)
    zr = math.pi * w0 * w0 / WL_MM
    rc = z_first * (1.0 + (zr / z_first) ** 2)
    r_in = h.r
    u_in = K.gaussian(r_in, w0, z_first, WL_MM)
    surfs1, ct1 = lens1
    u1 = E._map_plane(h, r_in, np.abs(u_in), np.unwrap(np.angle(u_in)), r_in / rc, surfs1, ct1)
    s_exit = ct  # s of the convex vertex of L1, from the plano vertex
    planes = {
        "L1+5": (s_exit + 5.0, h.prop(u1, 5.0, K0)),
        "focus-25": (s_exit + f - 25.0, h.prop(u1, f - 25.0, K0)),
        "focus+25": (s_exit + f + 25.0, h.prop(u1, f + 25.0, K0)),
        "before L2": (s_exit + gap - 1.0, h.prop(u1, gap - 1.0, K0)),
    }
    u2 = h.prop(u1, gap, K0)
    rr, amp, ph, slope = K.phase_and_slope(h, u2, gap - f, K0)
    surfs2, ct2 = lens2
    u3 = E._map_plane(h, rr, amp, ph, slope, surfs2, ct2)
    s_l2_out = s_exit + gap + ct
    planes["L2+1"] = (s_l2_out + 1.0, h.prop(u3, 1.0, K0))
    planes["detector"] = (s_l2_out + z_after, h.prop(u3, z_after, K0))
    scale = 1.0 / math.sqrt((2.0 / math.pi) / (w0 * w0))
    return h, {k: (s, u * scale) for k, (s, u) in planes.items()}


def build(w0: float, variant: str, n: int = 512, n_max: int = 2048, n_rays: int | None = None):
    lens1, lens2, f, gap, a, z_first, z_after = la_scene()
    system = D.a_arm_la(gap, a, z_after)
    POP4.CAUSTIC_GATE_REL = math.inf if variant == "nogate" else ORIG_GATE
    P.M2_ROUTE_MIN = math.inf if variant == "fitoff" else 2.0
    try:
        grid = GridSpec(n=n, preview_n=min(n, 256), n_max=n_max)
        return WavePipeline(system, S.GLASS, S.laser(w0, -z_first), grid, n_rays=n_rays).build_cache()
    finally:
        POP4.CAUSTIC_GATE_REL = ORIG_GATE
        P.M2_ROUTE_MIN = 2.0


def legs_of(cache) -> list[str]:
    out = []
    for seg in getattr(cache, "chain", ()):
        for prop in (getattr(seg, "plans", None) or {}).values():
            for leg in getattr(prop, "plan", None) or ():
                out.append(str(leg[0]))
    return out


def read_planes(cache, h, planes) -> dict[str, dict[str, float]]:
    out = {}
    for name, (s, u_ref) in planes.items():
        f = cache.at(s)
        c = S.complex_to_radial(f, h.r, u_ref)
        out[name] = {"rms": c["phase_rms"], "rel_c": c["rel_c"], "rel_i": S.compare_to_radial(f, h.r, u_ref)["rel_l2"]}
    return out


def emit(row: dict, out: str | None) -> None:
    print(json.dumps(row, default=float), flush=True)
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=float) + "\n")


def claim1(out: str | None) -> None:
    h, planes = reference_planes(1.0)
    for n, n_rays in ((512, None), (1024, None), (1536, None), (2048, None), (2048, 256), (2048, 512), (512, 256)):
        cache = build(1.0, "asis", n=n, n_rays=n_rays)
        row = read_planes(cache, h, {k: planes[k] for k in ("before L2", "L2+1", "detector")})
        emit(
            {"claim": 1, "w0": 1.0, "n": n, "n_rays": n_rays, **row, "warn": S.warn_codes(cache, cache.s_range()[1])},
            out,
        )


def claim2(out: str | None) -> None:
    for w0 in (1.5, 2.0, 2.5):
        h, planes = reference_planes(w0)
        if w0 == 2.5:  # the reference's own convergence on the same scene
            h9, planes9 = reference_planes(w0, 9000)
            u6, u9 = planes["detector"][1], planes9["detector"][1]
            i9 = np.interp(h.r, h9.r, u9.real) + 1j * np.interp(h.r, h9.r, u9.imag)
            lit = np.abs(u6) ** 2 >= 1e-3 * np.abs(u6).max() ** 2
            z = complex(np.sum(u6[lit] * np.conj(i9[lit]) * h.weight[lit]))
            emit(
                {
                    "claim": "ref convergence",
                    "w0": w0,
                    "phase_rms": float(
                        np.sqrt(
                            np.sum(
                                np.abs(u6[lit]) ** 2
                                * h.weight[lit]
                                * np.angle(u6[lit] * np.conj(i9[lit]) * np.conj(z / abs(z))) ** 2
                            )
                            / np.sum(np.abs(u6[lit]) ** 2 * h.weight[lit])
                        )
                    ),
                },
                out,
            )
            h, planes = reference_planes(w0)
        for variant, kw in (
            ("asis", {}),
            ("nogate", {}),
            ("fine", {"n": 1024, "n_max": 4096}),
            ("rays256", {"n_rays": 256}),
            ("fitoff", {}),
        ):
            try:
                cache = build(w0, variant, **kw)
                row = read_planes(cache, h, planes)
                emit(
                    {
                        "claim": 2,
                        "w0": w0,
                        "variant": variant,
                        "legs": legs_of(cache),
                        **row,
                        "warn": S.warn_codes(cache, cache.s_range()[1]),
                    },
                    out,
                )
            except Exception as exc:  # a variant that dies is a result
                emit({"claim": 2, "w0": w0, "variant": variant, "error": f"{type(exc).__name__}: {exc}"}, out)


def forward_two_lenses(out: str | None) -> None:
    """LA1131 + LA1131, gap 2*20, w0 = 2: ray, thin, fit off, against the own wave and against pure rays."""
    g = importlib.import_module("p0-v-reverse_e1f_glass")
    for w0, gap in ((2.0, 20.0), (1.5, 20.0), (0.5, 20.0)):
        t_out, z0 = 100.0, 100.0
        h, u_ref, _ = g.ref_two_la1131(w0, gap, t_out, max(4.0 * w0, 2.5), 6000, z0)
        scale = math.sqrt(0.5 * math.pi * w0 * w0)
        u_ref = u_ref * scale
        # Pure rays: own Snell through both lenses, ray-tube intensity at the detector, no wave anywhere.
        n = K.n_bk7(WL)
        d2 = K.LA1131_CT + 2.0 * gap
        surfs = (
            K.Surf(0.0, K.LA1131_CURV, n),
            K.Surf(K.LA1131_CT, 0.0, 1.0),
            K.Surf(d2, 0.0, n),
            K.Surf(d2 + K.LA1131_CT, -K.LA1131_CURV, 1.0),
        )
        r_in = np.linspace(1e-6, 3.3 * w0, 200001)
        zr = math.pi * w0 * w0 / WL_MM
        rc = z0 * (1.0 + (zr / z0) ** 2)
        r_out, _, _ = K.trace_meridional(r_in, r_in / rc, 0.0, 1.0, surfs, surfs[-1].z + t_out)
        rr = np.abs(r_out)
        w_in = K.gaussian_w(w0, z0, WL_MM)
        cut, _ = E.monotonic_run(rr, r_in, w_in)
        i_in = np.exp(-2.0 * r_in[:cut] ** 2 / (w_in * w_in)) * (w0 / w_in) ** 2
        i_ray = i_in * r_in[:cut] / rr[:cut] / np.gradient(rr[:cut], r_in[:cut])
        i_on_h = np.interp(h.r, rr[:cut], i_ray, right=0.0)
        row = {
            "claim": "forward two lenses",
            "w0": w0,
            "gap": gap,
            "ref_vs_rays": K.rel_l2(i_on_h, np.abs(u_ref) ** 2, h.weight),
        }
        for model, off in (("ray", False), ("hybrid", False), ("thin", False), ("ray", True)):
            P.M2_ROUTE_MIN = math.inf if off else 2.0
            try:
                cache = S.build(g.two_la1131_file(gap, t_out), w0, n=512, model=model, waist_s=-z0)
                f = cache.at(cache.s_range()[1])
                name = model + ("_fitoff" if off else "")
                row[f"{name}_vs_ref"] = S.compare_to_radial(f, h.r, u_ref)["rel_l2"]
                row[f"{name}_vs_rays"] = S.compare_to_radial(f, h.r, np.sqrt(i_on_h))["rel_l2"]
                row[f"{name}_warn"] = S.warn_codes(cache, cache.s_range()[1])
            finally:
                P.M2_ROUTE_MIN = 2.0
        emit(row, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="1,2,f")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    with common.cpu_slots(1):
        if "1" in args.only:
            claim1(args.out)
        if "2" in args.only:
            claim2(args.out)
        if "f" in args.only:
            forward_two_lenses(args.out)


if __name__ == "__main__":
    main()
