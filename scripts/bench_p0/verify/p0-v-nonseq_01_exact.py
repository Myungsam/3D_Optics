"""E6 verifier p0-v-nonseq, check 01: v1.1 ``trace`` against 60-digit arithmetic, no ``proto`` involved.

(a) cross-checks: own sag vs the v1.1 sag; exact frames vs ``surface_frames``; exact trace vs ``trace`` on
    ordinary rays.
(b) a planted 1e-9 mm defect in the exact trace must show up, so the comparison can fail.
(c) ``plate_coordbrk20``: rays that cross the plane at growing distance, error of ``trace`` against exact.

Run: uv run --with mpmath python scripts/bench_p0/verify/p0-v-nonseq_01_exact.py
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("nonseq_ref", Path(__file__).with_name("p0-v-nonseq_ref.py"))
ref = importlib.util.module_from_spec(_spec)
sys.modules["nonseq_ref"] = ref
_spec.loader.exec_module(ref)

from optray.geometry.frames import surface_frames  # noqa: E402
from optray.trace.tracer import _sag_fn  # noqa: E402


def sag_crosscheck(systems) -> float:
    """max |own_sag − v1.1 sag| over each surface, inside the domain."""
    worst = 0.0
    for system in systems.values():
        for s in system.surfaces[1:]:
            r = max(ref.entrance_radius(system), 1.0)
            x, y = np.meshgrid(np.linspace(-r, r, 41), np.linspace(-r, r, 41))
            a = ref.own_sag(s, x, y)
            b = _sag_fn(s.kind)(s, x, y)[0]
            mask = np.isfinite(a) & np.isfinite(b)
            assert np.array_equal(np.isfinite(a), np.isfinite(b)), (system.name, s.index)
            if mask.any():
                worst = max(worst, float(np.max(np.abs(a[mask] - b[mask]))))
    return worst


def frame_crosscheck(systems) -> float:
    worst = 0.0
    for system in systems.values():
        ex = ref.ExactTrace(system, ref.media_of(system))
        fl = surface_frames(system)
        for s in system.surfaces[1:]:
            m = np.array(fl[s.index].matrix)
            r, o = ex.frames[s.index]
            for i in range(3):
                worst = max(worst, abs(float(o[i]) - m[i, 3]))
                for j in range(3):
                    worst = max(worst, abs(float(r[i][j]) - m[i, j]))
    return worst


def t_guesses(system, run, ray: int) -> dict[int, float]:
    """Per-surface parameter guess that names the root ``trace`` took: the signed hop between rows."""
    out = {}
    start = run.start_surface
    for row, s in enumerate(system.surfaces[start:], start=1):
        hop = float(np.dot(run.pos[row, ray] - run.pos[row - 1, ray], run.dir[row - 1, ray]))
        out[s.index] = hop
    return out


def exact_vs_trace(system, ex, run, pos, d, ray: int) -> dict[str, float]:
    """Max error of the ``trace`` rows of one ray against exact: position, direction, OPL (mm)."""
    guesses = t_guesses(system, run, ray)
    res = ex.trace(pos[ray], d[ray], guesses)
    errs = {"pos": 0.0, "dir": 0.0, "opl": 0.0, "pos_row": -1, "opl_row": -1}
    for row, s in enumerate(system.surfaces[run.start_surface :], start=1):
        p, dd, o, _ = res[s.index]
        ep = max(abs(float(p[i] - float(run.pos[row, ray, i]))) for i in range(3))
        ed = max(abs(float(dd[i] - float(run.dir[row, ray, i]))) for i in range(3))
        eo = abs(float(o - float(run.opl[row, ray])))
        if ep > errs["pos"]:
            errs["pos"], errs["pos_row"] = ep, s.index
        errs["dir"] = max(errs["dir"], ed)
        if eo > errs["opl"]:
            errs["opl"], errs["opl_row"] = eo, s.index
    return errs


def ordinary(systems) -> dict[str, dict[str, float]]:
    out = {}
    for name, system in systems.items():
        wl = system.wavelengths_um[system.primary_wl_index]
        pos, d, _ = ref.own_rays(system, 2000, 11)
        run = ref.seq_run(system, wl, pos, d)
        idx = np.flatnonzero(run.equivalent)
        ex = ref.ExactTrace(system, ref.media_of(system))
        rng = np.random.default_rng(5)
        pick = rng.choice(idx, size=min(60, idx.size), replace=False) if idx.size else []
        w = {"pos": 0.0, "dir": 0.0, "opl": 0.0, "n_equiv": int(idx.size), "n_all": int(pos.shape[0])}
        for ray in pick:
            e = exact_vs_trace(system, ex, run, pos, d, int(ray))
            for key in ("pos", "dir", "opl"):
                w[key] = max(w[key], e[key])
        out[name] = w
    return out


def planted_defect(systems) -> dict[str, float]:
    """Shift LA1131's second surface by 1e-9 mm in the exact trace only. The comparison has to report about 1e-9."""
    system = systems["LA1131"]
    wl = system.wavelengths_um[system.primary_wl_index]
    pos, d, _ = ref.own_rays(system, 500, 13)
    run = ref.seq_run(system, wl, pos, d)
    moved = dataclasses.replace(
        system,
        surfaces=tuple(
            dataclasses.replace(s, thickness=s.thickness + 1e-9) if s.index == 1 else s for s in system.surfaces
        ),
    )
    ex_ok = ref.ExactTrace(system, ref.media_of(system))
    ex_bad = ref.ExactTrace(moved, ref.media_of(system))
    good, bad = 0.0, 0.0
    for ray in np.flatnonzero(run.equivalent)[:40]:
        good = max(good, exact_vs_trace(system, ex_ok, run, pos, d, int(ray))["opl"])
        bad = max(bad, exact_vs_trace(system, ex_bad, run, pos, d, int(ray))["opl"])
    return {"opl_err_clean": good, "opl_err_with_1e-9_shift": bad}


def far_crossings() -> list[dict[str, float]]:
    """plate_coordbrk20: rays through the plate that reach the image plane at growing distance. Errors of ``trace``."""
    system = ref.loadable()["plate_coordbrk20"]
    wl = system.wavelengths_um[system.primary_wl_index]
    ex = ref.ExactTrace(system, ref.media_of(system))
    rng = np.random.default_rng(21)
    rows = []
    # direction almost perpendicular to global z: d_z = 30/L crosses the image plane at about L from the plate
    for target in (1e2, 1e3, 3e3, 1e4, 3e4, 7.4e4, 1e5, 3e5, 1e6):
        worst = {"pos": 0.0, "opl": 0.0, "dir": 0.0}
        kept = 0
        for _ in range(300):
            dz = 30.0 * rng.uniform(0.7, 1.3) / target
            az = rng.normal(-np.pi / 2.0, 0.3)
            st = np.sqrt(1.0 - dz * dz)
            dd = np.array([st * np.cos(az), st * np.sin(az), dz])
            hit = np.array([rng.uniform(-15.0, 15.0), rng.uniform(-15.0, 15.0), 0.0])
            # the point on the tilted front face: z = y·tan(20°)
            hit[2] = hit[1] * np.tan(np.radians(20.0))
            start = hit - 5.0 * dd
            run = ref.seq_run(system, wl, start[None], dd[None])
            if not run.equivalent[0]:
                continue
            kept += 1
            e = exact_vs_trace(system, ex, run, start[None], dd[None], 0)
            for key in worst:
                worst[key] = max(worst[key], e[key])
        rows.append({"crossing_mm": target, "rays": kept, **worst})
    return rows


def main() -> None:
    systems = ref.loadable()
    print("loadable", len(systems))
    print("sag crosscheck max |own - v1.1| mm", sag_crosscheck(systems))
    print("frame crosscheck max", frame_crosscheck(systems))
    print("planted", planted_defect(systems))
    res = ordinary(systems)
    for name, w in res.items():
        print(
            f"{name:20s} equiv {w['n_equiv']:6d}/{w['n_all']:6d}"
            f" pos {w['pos']:.2e} dir {w['dir']:.2e} opl {w['opl']:.2e}"
        )
    far = far_crossings()
    for row in far:
        print(row)
    out = Path(tempfile.gettempdir()) / "p0-v-nonseq_01_exact.out.json"
    out.write_text(json.dumps({"ordinary": res, "far": far}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
