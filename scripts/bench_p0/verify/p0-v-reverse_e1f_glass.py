"""E1f's two v1.1 findings on forward files, with a reference that is not the same model (verifier p0-v-reverse).

Claim A: ``ray`` and ``hybrid`` walk the glass geometrically, so at a low glass Fresnel number they skip its
diffraction,
silently (8 % at w0 = 0.5, gap 20; ``thin`` 1e-4). The file is forward: LA1131 curved side first, a gap of 2*gap, LA1131
flat side first, a detector T past it (the unfolded form of a mirror at ``gap``).

Claim B: in-glass sections past a focus show the wrong power (x2.27), with ``near_caustic`` warning. 45-089, w0 = 0.5,
gap 2 mm, plane s = 8.5 mm of the unfolded file; and LA1131 with its focus in the second glass.

Reference (imports nothing from optray or proto): the first lens by own Snell, then exact Hankel ASM in air, and in
glass
with k = n*k0 (a plane interface keeps the transverse k; no Fresnel loss, as the pipeline). A curved interface at the
second crossing is a phase screen on its vertex tangent plane, (n1 - n2)*sag, valid here because the beam there is far
narrower than the surface's radius; ``--check-screen`` measures how much that assumption moves the answer. Power is the
second reference: nothing clips, so |u|^2 must integrate to the source power on every plane.

Run: ``uv run python scripts/bench_p0/verify/p0-v-reverse_e1f_glass.py --out <file.jsonl>`` (wrap in one CPU slot).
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

from optray.contracts.zmx_types import build_system, make_surface  # noqa: E402

WL = S.WL
WL_MM = WL * 1e-3
K0 = 2.0 * math.pi / WL_MM


def n_baf10(wl: float) -> float:
    l2 = wl * wl
    return math.sqrt(
        1.0
        + 1.5851495 * l2 / (l2 - 0.00926681282)
        + 0.143559385 * l2 / (l2 - 0.0424489805)
        + 1.08521269 * l2 / (l2 - 105.613573)
    )


def n_sf10(wl: float) -> float:
    l2 = wl * wl
    return math.sqrt(
        1.0
        + 1.62153902 * l2 / (l2 - 0.0122241457)
        + 0.256287842 * l2 / (l2 - 0.0595736775)
        + 1.64447552 * l2 / (l2 - 147.468793)
    )


def sag(c: float, r: np.ndarray) -> np.ndarray:
    return c * r * r / (1.0 + np.sqrt(np.maximum(1.0 - c * c * r * r, 0.0)))


def screen(h, u: np.ndarray, c: float, n1: float, n2: float) -> np.ndarray:
    """Surface of curvature c (signed along the path) as a phase screen on its vertex tangent plane."""
    return u * np.exp(-1j * K0 * (n1 - n2) * sag(c, h.r))


def ref_two_la1131(w0: float, gap: float, t_out: float, r_max: float, n_h: int, z0: float = 100.0, planes=()):
    """LA1131 curved first, 2*gap of air, LA1131 flat first, t_out of air. ``planes``: distances into the second glass
    to read out on the way. Returns (h, field at the end, {distance: field})."""
    n = K.n_bk7(WL)
    h = K.Hankel(r_max, n_h)
    u_exit = K.la1131_first_pass(h, w0, z0, WL)
    u_in = h.prop(u_exit, 2.0 * gap, K0)
    out: dict[float, np.ndarray] = {}
    k_g = n * K0
    done = 0.0
    u = u_in
    for d in sorted(planes):
        u = h.prop(u, (d - done) * 1.0, k_g)  # the kernel's distance is geometric; the piston stays out
        out[d] = u
        done = d
    u = h.prop(u, K.LA1131_CT - done, k_g)
    u = screen(h, u, -K.LA1131_CURV, n, 1.0)
    return h, h.prop(u, t_out, K0), out


def ref_two_45089(w0: float, gap: float, t_out: float, r_max: float, n_h: int, planes=()):
    """45-089 forward (own Snell), 2*gap of air, 45-089 backward with the same screens: S3 (air to N-SF10), 1.03 mm,
    S2 (N-SF10 to N-BAF10), 1.97 mm, S1 (N-BAF10 to air), t_out. ``planes``: distance past the re-entry vertex."""
    n1, n2 = n_baf10(WL), n_sf10(WL)
    c1, c2, c3 = 2.421307506053269887e-01, -4.237288135593220151e-01, -4.608294930875579676e-02
    t1, t2 = 1.97, 1.03
    h = K.Hankel(r_max, n_h)
    zr = math.pi * w0 * w0 / WL_MM
    z_first = 20.0
    rc = z_first * (1.0 + (zr / z_first) ** 2)
    r_in = h.r[h.r <= 1.25]
    u_in = K.gaussian(r_in, w0, z_first, WL_MM)
    surfs = (K.Surf(0.0, c1, n1), K.Surf(t1, c2, n2), K.Surf(t1 + t2, c3, 1.0))
    r_out, _, opl = K.trace_meridional(r_in, r_in / rc, 0.0, 1.0, surfs, t1 + t2)
    u1 = K.map_field(r_in, np.abs(u_in), np.unwrap(np.angle(u_in)), r_out, opl, h.r, K0)
    u = h.prop(u1, 2.0 * gap, K0)
    u = screen(h, u, -c3, 1.0, n2)
    out: dict[float, np.ndarray] = {}
    done = 0.0
    for d in sorted(planes):
        if d <= t2:
            u_plane = h.prop(u, d - done, n2 * K0)
            out[d] = u_plane
            u, done = u_plane, d
    u = h.prop(u, t2 - done, n2 * K0)
    u = screen(h, u, -c2, n2, n1)
    done = t2
    for d in sorted(planes):
        if d > t2:
            u_plane = h.prop(u, d - done, n1 * K0)
            out[d] = u_plane
            u, done = u_plane, d
    u = h.prop(u, t1 + t2 - done, n1 * K0)
    u = screen(h, u, -c1, n1, 1.0)
    return h, h.prop(u, t_out, K0), out


def two_la1131_file(gap: float, t_out: float):
    return S.unfolded_la1131(gap, t_out)


def file_45089(gap: float, t_out: float):
    c1, c2, c3 = 2.421307506053269887e-01, -4.237288135593220151e-01, -4.608294930875579676e-02
    sd = {"semi_diameter": 1.25, "semi_diameter_auto": False}
    s = [make_surface(0, thickness=math.inf)]
    s.append(make_surface(1, curv=c1, thickness=1.97, glass_name="N-BAF10", is_stop=True, **sd))
    s.append(make_surface(2, curv=c2, thickness=1.03, glass_name="N-SF10", **sd))
    s.append(make_surface(3, curv=c3, thickness=2.0 * gap, **sd))
    s.append(make_surface(4, curv=-c3, thickness=1.03, glass_name="N-SF10", **sd))
    s.append(make_surface(5, curv=-c2, thickness=1.97, glass_name="N-BAF10", **sd))
    s.append(make_surface(6, curv=-c1, thickness=t_out, **sd))
    s.append(make_surface(7))
    return build_system(s, name="two 45-089", wavelengths_um=(WL,), gcat=("SCHOTT",), stop_index=1)


def thick_block_file(thick: float, t_out: float):
    """One curved face into a long glass block: the focus lies inside the glass, far from every other surface."""
    c = K.LA1131_CURV
    s = [make_surface(0, thickness=math.inf)]
    s.append(
        make_surface(
            1, curv=c, thickness=thick, glass_name="N-BK7", is_stop=True, semi_diameter=12.7, semi_diameter_auto=False
        )
    )
    s.append(make_surface(2, thickness=t_out, semi_diameter=12.7, semi_diameter_auto=False))
    s.append(make_surface(3))
    return build_system(s, name="block", wavelengths_um=(WL,), stop_index=1)


def ref_block(w0: float, planes, thick: float, t_out: float, r_max: float, n_h: int):
    """Own Snell onto the first glass plane past the sag, then exact Hankel in the glass to each plane and on to the
    end."""
    n = K.n_bk7(WL)
    h = K.Hankel(r_max, n_h)
    zr = math.pi * w0 * w0 / WL_MM
    z_first = 20.0
    rc = z_first * (1.0 + (zr / z_first) ** 2)
    r_in = h.r[h.r <= min(12.0, r_max)]
    u_in = K.gaussian(r_in, w0, z_first, WL_MM)
    z_plane = 2.0  # past the sag of any lit ray of these beams
    r_out, _, opl = K.trace_meridional(r_in, r_in / rc, 0.0, 1.0, (K.Surf(0.0, K.LA1131_CURV, n),), z_plane)
    u1 = K.map_field(r_in, np.abs(u_in), np.unwrap(np.angle(u_in)), r_out, opl, h.r, K0)
    out: dict[float, np.ndarray] = {}
    done, u = z_plane, u1
    for d in sorted(planes):
        u = h.prop(u, d - done, n * K0)
        out[d] = u
        done = d
    return h, out


def cemented_block_file(interface: float, thick: float, t_out: float):
    """One curved face, N-BK7 to a flat cemented interface, N-SF10 to a flat exit: a glass gap whose entry surface lies
    past the focus (interface beyond n*f) or before it. Round beam, nothing clips."""
    c = K.LA1131_CURV
    sd = {"semi_diameter": 12.7, "semi_diameter_auto": False}
    s = [make_surface(0, thickness=math.inf)]
    s.append(make_surface(1, curv=c, thickness=interface, glass_name="N-BK7", is_stop=True, **sd))
    s.append(make_surface(2, thickness=thick - interface, glass_name="N-SF10", **sd))
    s.append(make_surface(3, thickness=t_out, **sd))
    s.append(make_surface(4))
    return build_system(s, name="cemented block", wavelengths_um=(WL,), gcat=("SCHOTT",), stop_index=1)


def ref_cemented(w0: float, planes, interface: float, r_max: float, n_h: int):
    """Own Snell onto the glass plane z = 2, exact Hankel with k = n*k0 per glass; a plane interface keeps kr."""
    n1, n2 = K.n_bk7(WL), n_sf10(WL)
    h = K.Hankel(r_max, n_h)
    zr = math.pi * w0 * w0 / WL_MM
    z_first = 20.0
    rc = z_first * (1.0 + (zr / z_first) ** 2)
    r_in = h.r[h.r <= min(12.0, r_max)]
    u_in = K.gaussian(r_in, w0, z_first, WL_MM)
    r_out, _, opl = K.trace_meridional(r_in, r_in / rc, 0.0, 1.0, (K.Surf(0.0, K.LA1131_CURV, n1),), 2.0)
    u = K.map_field(r_in, np.abs(u_in), np.unwrap(np.angle(u_in)), r_out, opl, h.r, K0)
    out: dict[float, np.ndarray] = {}
    done = 2.0
    crossed = False
    for d in sorted(planes):
        if not crossed and d > interface:
            u = h.prop(u, interface - done, n1 * K0)
            done, crossed = interface, True
        u = h.prop(u, d - done, (n2 if crossed else n1) * K0)
        out[d] = u
        done = d
    return h, out


def p0_of(w0: float) -> float:
    return 0.5 * math.pi * w0 * w0


def claim_a(args) -> None:
    gaps = [float(v) for v in args.gaps.split(",")]
    for w0 in [float(v) for v in args.w0.split(",")]:
        for gap in gaps:
            r_max = max(4.0 * w0, 2.5)
            n_h = 6000
            h, u_ref, _ = ref_two_la1131(w0, gap, args.t, r_max, n_h, args.z0)
            u_ref = u_ref * math.sqrt(p0_of(w0))
            # Beam radius at the second glass entry from the reference itself (second moment), and its Fresnel number.
            n = K.n_bk7(WL)
            u_entry = h.prop(K.la1131_first_pass(h, w0, args.z0, WL), 2.0 * gap, K0)
            w_entry = 2.0 * math.sqrt(
                float(np.sum(np.abs(u_entry) ** 2 * h.r**2 * h.weight)) / (2.0 * h.power(u_entry))
            )
            fresnel = w_entry * w_entry / ((WL_MM / n) * K.LA1131_CT)
            row = {"claim": "A", "w0": w0, "gap": gap, "t_out": args.t, "w_entry_mm": w_entry, "glass_fresnel": fresnel}
            fields = {}
            for model in ("ray", "hybrid", "thin"):
                cache = S.build(two_la1131_file(gap, args.t), w0, n=args.n, model=model, waist_s=-args.z0)
                s_end = cache.s_range()[1]
                f = cache.at(s_end)
                fields[model] = f
                cmp_ = S.compare_to_radial(f, h.r, u_ref)
                row[f"{model}_vs_ref"] = cmp_["rel_l2"]
                row[f"{model}_power"] = S.power(f) / p0_of(w0)
                row[f"{model}_warn"] = S.warn_codes(cache, s_end)
            row["ray_vs_thin"] = S.compare_fields(fields["ray"], fields["thin"])["rel_l2"]
            row["hybrid_vs_thin"] = S.compare_fields(fields["hybrid"], fields["thin"])["rel_l2"]
            print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            if args.out:
                with open(args.out, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")


def claim_b(args) -> None:
    # 45-089, the lane's case: path from the first vertex, s = 8.5 is 1.5 mm past the re-entry vertex at s = 7.
    w0, gap, t_out = 0.5, 2.0, 30.0
    t_lens = 3.0
    distances = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5, 2.0, 2.5, 2.9]
    h, u_end, planes = ref_two_45089(w0, gap, t_out, 2.5, 6000, distances)
    scale = math.sqrt(p0_of(w0))
    for model in ("ray", "hybrid", "thin"):
        cache = S.build(file_45089(gap, t_out), w0, n=args.n, model=model)
        s_entry = t_lens + 2.0 * gap
        for d in distances:
            f = cache.at(s_entry + d)
            cmp_ = S.compare_to_radial(f, h.r, planes[d] * scale)
            row = {
                "claim": "B-45-089",
                "model": model,
                "w0": w0,
                "gap": gap,
                "past_reentry_mm": d,
                "s": s_entry + d,
                "power": S.power(f) / p0_of(w0),
                "power_ref": h.power(planes[d]),
                "vs_ref": cmp_["rel_l2"],
                "w_ref": 2.0
                * math.sqrt(float(np.sum(np.abs(planes[d]) ** 2 * h.r**2 * h.weight)) / (2.0 * h.power(planes[d]))),
                "w_field": S.stats(f).get("wx"),
                "warn": S.warn_codes(cache, s_entry + d),
            }
            print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            if args.out:
                with open(args.out, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
        s_end = cache.s_range()[1]
        f = cache.at(s_end)
        cmp_ = S.compare_to_radial(f, h.r, u_end * scale)
        row = {
            "claim": "B-45-089-end",
            "model": model,
            "power": S.power(f) / p0_of(w0),
            "vs_ref": cmp_["rel_l2"],
            "warn": S.warn_codes(cache, s_end),
        }
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    # A single refracting face into a long block: the focus in the glass, far from any second surface.
    for w0 in (0.5, 1.0):
        thick, t_out = 110.0, 20.0
        dist = [5.0, 30.0, 60.0, 70.0, 74.0, 76.0, 78.0, 82.0, 90.0, 105.0]
        h, planes = ref_block(w0, dist, thick, t_out, max(4.0 * w0, 2.5), 6000)
        scale = math.sqrt(p0_of(w0))
        for model in ("ray", "hybrid", "thin"):
            cache = S.build(thick_block_file(thick, t_out), w0, n=args.n, model=model)
            for d in dist:
                f = cache.at(d)
                cmp_ = S.compare_to_radial(f, h.r, planes[d] * scale)
                row = {
                    "claim": "B-block",
                    "model": model,
                    "w0": w0,
                    "s": d,
                    "power": S.power(f) / p0_of(w0),
                    "power_ref": h.power(planes[d]),
                    "vs_ref": cmp_["rel_l2"],
                    "warn": S.warn_codes(cache, d),
                }
                print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
                if args.out:
                    with open(args.out, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row) + "\n")


def claim_b_cemented(args) -> None:
    """Is it the focus in the glass, or the gap whose entry lies past the focus? n1*f = 75.7 mm: the interface at 90 mm
    puts the second gap's entry past the focus, the interface at 60 mm before it."""
    for interface, dist in (
        (90.0, [5.0, 60.0, 74.0, 76.0, 80.0, 89.0, 91.0, 95.0, 100.0, 105.0]),
        (60.0, [5.0, 59.0, 61.0, 70.0, 80.0, 82.0, 84.0, 90.0, 105.0]),
    ):
        for w0 in (0.5, 1.0):
            thick, t_out = 110.0, 20.0
            h, planes = ref_cemented(w0, dist, interface, max(4.0 * w0, 2.5), 6000)
            scale = math.sqrt(p0_of(w0))
            for model in ("ray", "hybrid", "thin"):
                cache = S.build(cemented_block_file(interface, thick, t_out), w0, n=args.n, model=model)
                for d in dist:
                    f = cache.at(d)
                    cmp_ = S.compare_to_radial(f, h.r, planes[d] * scale)
                    row = {
                        "claim": "B-cemented",
                        "interface": interface,
                        "model": model,
                        "w0": w0,
                        "s": d,
                        "power": S.power(f) / p0_of(w0),
                        "power_ref": h.power(planes[d]),
                        "vs_ref": cmp_["rel_l2"],
                        "warn": S.warn_codes(cache, d),
                    }
                    print(
                        json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}),
                        flush=True,
                    )
                    if args.out:
                        with open(args.out, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(row) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--claim", default="ABC")
    ap.add_argument("--w0", default="0.25,0.5,1,2")
    ap.add_argument("--gaps", default="10,20,23,30")
    ap.add_argument("--t", type=float, default=100.0)
    ap.add_argument("--z0", type=float, default=100.0)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    print("n_baf10", n_baf10(WL), "n_sf10", n_sf10(WL), "v1.1", S.GLASS.indices(file_45089(2.0, 30.0), WL)[1:3])
    with common.cpu_slots(1):
        if "A" in args.claim:
            claim_a(args)
        if "B" in args.claim:
            claim_b(args)
        if "C" in args.claim:
            claim_b_cemented(args)


if __name__ == "__main__":
    main()
