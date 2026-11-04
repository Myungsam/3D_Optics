"""E6 verifier p0-v-nonseq, check 02: how often the plan's root rule (plan line 168) misses, from an own reference.

No ``proto`` import. The brute-force finder (``ref.brute_roots``) is the truth. It is checked against the closed-form
quadric roots first, and against a planted defect (the extremum refinement switched off). The plan's rule is written
here from the plan's text: seeds from the quadric, off-branch seeds dropped; if the two kept seeds collapse to one
root, or the only seed is the plane, 16 sections of the chord (64 on ODDASPHE) looking for a sign change.

Run: uv run python scripts/bench_p0/verify/p0-v-nonseq_02_truth.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("nonseq_ref", Path(__file__).with_name("p0-v-nonseq_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["nonseq_ref"] = ref
_spec.loader.exec_module(ref)

from optray.contracts.zmx_types import make_surface  # noqa: E402


def analytic_conic_roots(c: float, k: float, p: np.ndarray, d: np.ndarray) -> list[float]:
    """Roots on the sag branch of ``c(x²+y²) + c(1+k)z² − 2z = 0``. Closed form."""
    cz = c * (1.0 + k)
    a = c * (d[0] ** 2 + d[1] ** 2) + cz * d[2] ** 2
    b = c * (p[0] * d[0] + p[1] * d[1]) + cz * p[2] * d[2] - d[2]
    e = c * (p[0] ** 2 + p[1] ** 2) + cz * p[2] ** 2 - 2.0 * p[2]
    disc = b * b - a * e
    if disc < 0.0:
        return []
    q = -(b + math.copysign(math.sqrt(disc), b))
    out = []
    for t in (e / q if q != 0.0 else math.inf, q / a if a != 0.0 else math.inf):
        if math.isfinite(t) and cz * (p[2] + t * d[2]) <= 1.0:
            out.append(t)
    return sorted(out)


def brute_vs_closed_form(n: int = 400) -> dict[str, float]:
    """Brute force must reproduce the closed-form roots on conics, or it is no reference."""
    rng = np.random.default_rng(3)
    worst, count_mismatch, total = 0.0, 0, 0
    for _ in range(n):
        c = rng.choice([-0.2, -0.05, -0.01, 0.01, 0.05, 0.2])
        k = rng.choice([-5.0, -2.0, -1.0, -0.5, 0.0, 0.5, 2.0])
        s = make_surface(1, "STANDARD", curv=float(c), conic=float(k))
        lim = 1.0 / abs(c) / math.sqrt(1.0 + k) if k > -1.0 else 30.0 / abs(c)
        r = 0.95 * lim
        p = np.array([rng.uniform(-r, r), rng.uniform(-r, r), rng.uniform(-r, r)]) * 0.7
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        w = ref.chord_window(p, d, r)
        if w is None:
            continue
        got = ref.brute_roots(s, p, d, w[0], w[1], n=4001)
        want = [t for t in analytic_conic_roots(float(c), float(k), p, d) if w[0] <= t <= w[1]]
        total += 1
        if len(got) != len(want):
            count_mismatch += 1
            continue
        for a, b in zip(got, want, strict=True):
            worst = max(worst, abs(a - b))
    return {"rays": total, "root_count_mismatch": count_mismatch, "max_abs_diff_mm": worst}


def plan_rule_roots(surface, p: np.ndarray, d: np.ndarray, r_ext: float) -> list[float]:
    """Plan line 168, sign changes only, on the chord inside the extent."""
    w = ref.chord_window(p, d, r_ext)
    if w is None:
        return []
    sections = 64 if surface.kind == "ODDASPHE" else 16
    t = np.linspace(w[0], w[1], sections + 1)
    g = ref.own_g(surface, p, d, t)
    roots = []
    for i in range(sections):
        if np.isfinite(g[i]) and np.isfinite(g[i + 1]) and g[i] * g[i + 1] < 0.0:
            roots.append(0.5 * (t[i] + t[i + 1]))
    return roots


def tangent_truth(surface, ray, r_ext: float) -> list[float]:
    w = ref.chord_window(ray.p, ray.d, r_ext)
    if w is None:
        return []
    near = np.logspace(-9, math.log10(2.0 * r_ext), 300)
    extra = np.concatenate([ray.t_c + near, ray.t_c - near])
    return ref.brute_roots(surface, ray.p, ray.d, w[0], w[1], n=2001, extra=extra)


def plan_rule_on_near_tangent(name: str, surface, r_ext: float, n: int, seed: int) -> dict[str, object]:
    """Miss rate by true chord length. A miss: the truth has two roots on the chord, the rule sees fewer than two."""
    rng = np.random.default_rng(seed)
    edges = [0.0, 1e-6, 1e-4, 1e-2, 1e-1, 0.5, 2.0, 10.0, 1e9]
    bins = [{"truth2": 0, "rule_lt2": 0} for _ in range(len(edges) - 1)]
    no_double, skipped = 0, 0
    for _ in range(n):
        rho = r_ext * 0.95 * math.sqrt(rng.uniform())
        phi = rng.uniform(0.0, 2.0 * math.pi)
        chord = 10.0 ** rng.uniform(-5.0, math.log10(r_ext))
        ray = ref.near_tangent(
            surface,
            rho * math.cos(phi),
            rho * math.sin(phi),
            rng.uniform(0.0, 2.0 * math.pi),
            chord,
            rng.uniform(5.0, 40.0),
        )
        if ray is None:
            skipped += 1
            continue
        truth = tangent_truth(surface, ray, r_ext)
        if len(truth) < 2:
            no_double += 1
            continue
        length = truth[1] - truth[0]
        got = plan_rule_roots(surface, ray.p, ray.d, r_ext)
        for j in range(len(bins)):
            if edges[j] <= length < edges[j + 1]:
                bins[j]["truth2"] += 1
                bins[j]["rule_lt2"] += int(len(got) < 2)
    total = sum(b["truth2"] for b in bins)
    missed = sum(b["rule_lt2"] for b in bins)
    return {
        "surface": name,
        "rays_with_double_root": total,
        "plan_rule_missed": missed,
        "miss_rate": missed / total if total else None,
        "no_double_root": no_double,
        "skipped_flat": skipped,
        "by_chord_mm": [
            {"chord_lo": edges[j], "chord_hi": edges[j + 1], **bins[j]} for j in range(len(bins)) if bins[j]["truth2"]
        ],
    }


def planted_defect(systems) -> dict[str, object]:
    """Turn off the extremum refinement in the reference (a plain 64-section grid). It has to miss, or a truth count that
    matches the rule says nothing."""
    s = systems["AX2510-A"].surfaces[2]
    rng = np.random.default_rng(9)
    both, coarse = 0, 0
    for _ in range(300):
        rho = 12.0 * math.sqrt(rng.uniform())
        phi = rng.uniform(0.0, 2.0 * math.pi)
        ray = ref.near_tangent(s, rho * math.cos(phi), rho * math.sin(phi), rng.uniform(0.0, 6.28), 0.05, 10.0)
        if ray is None:
            continue
        truth = tangent_truth(s, ray, 12.7)
        if len(truth) == 2:
            both += 1
            w = ref.chord_window(ray.p, ray.d, 12.7)
            t = np.linspace(w[0], w[1], 65)
            g = ref.own_g(s, ray.p, ray.d, t)
            coarse += int(np.sum(np.sign(g[:-1]) * np.sign(g[1:]) < 0.0) >= 2)
    return {"double_roots_found_by_reference": both, "found_by_coarse_grid_without_refinement": coarse}


def main() -> None:
    systems = ref.loadable()
    closed = brute_vs_closed_form()
    print("brute vs closed form", closed)
    planted = planted_defect(systems)
    print("planted", planted)
    rows = []
    for name, k, r_ext in (
        ("AX2510-A", 2, 12.7),
        ("AL100200G", 1, 50.0),
        ("AL75150G", 1, 37.5),
        ("LA1131", 1, 12.7),
        ("45-089", 2, 1.25),
        ("MPD124-M01", 2, 76.2),
    ):
        row = plan_rule_on_near_tangent(f"{name}/S{k}", systems[name].surfaces[k], r_ext, 1500, 100 + k)
        rows.append(row)
        print(json.dumps(row))
    out = Path(tempfile.gettempdir()) / "p0-v-nonseq_02_truth.out.json"
    out.write_text(json.dumps({"closed": closed, "planted": planted, "plan_rule": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
