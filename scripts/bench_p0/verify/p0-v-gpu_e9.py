"""Verifier p0-v-gpu, E9 and AC-26: the GPU tracer in f64 and f32 against my own tracers (plan rows 409, 413, line 176).

``proto.fast_gpu`` is the thing under test: its table builder and tracer run here, nothing else of it. The references
are
``p0-v-gpu_tree_ref.py`` (numpy f64 and 40-digit mpmath, own roots, own Snell). The table's numbers (poses, indices) are
inputs: the shapes are cross-checked against my own ZMX parse in ``p0-v-gpu_e5_gpu.py``, part ``rows``.

Each command stays short so it needs no CPU slot (E2 holds them for hours), except where it says so::

    uv run --with mpmath python scripts/bench_p0/verify/p0-v-gpu_e9.py <command>

    f64demo   GPU f64 vs own f64 vs mp on demo_scene, axis-aligned and in a general pose (their 1.83e-10, 1.12e-10 mm)
    f64scene  the same on S-L-AL and S-Mich-L rebuilt from the plan's parameters (their 5.63e-13 mm)
    ladder    the near-tangent rays E9 left out: rod rim ladder, GPU f64 and CPU f64 against mp, by cos i decade
    far N     the escape end points E9 left out: a physical detector that the same rays land on. N = 0 the scene as it
              is, 1 a detector 2000 mm wide at the same place, 2 that one 1000 mm behind the rod
    f32 N     AC-26: GPU f32 vs own f64. N = 0 S-L-AL narrow and full beam, 1 S-Mich-L and demo_scene, 2 the rod alone,
              3 the scene behind the seed values, 4 S-L-AL as bench_scenes has it, full beam and moved out
    cavity    recirculating branching: the lane's closed cavity and an etalon, GPU f64 against my tree
    planted   the estimators of this file on planted defects

Prints one block per command and writes ``%LOCALAPPDATA%/optray/bench_p0/verify/p0-v-gpu/e9_<command>.json``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
from proto import fast_gpu as fg  # noqa: E402


def _load(name: str):
    module_name = name.replace("-", "_")
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


tree = _load("p0-v-gpu_tree_ref")
tr = tree.tr
OUT = Path(common.os.environ["LOCALAPPDATA"]) / "optray" / "bench_p0" / "verify" / "p0-v-gpu"
LIMIT = 1e-9


def bench_from_table(table: fg.FastTable) -> list[tree.Bench]:
    """The table's numbers as my rows. Floats go in as they are: mp.mpf takes them exactly."""
    out = []
    interactions = {
        fg.INT_REFRACT: "refract",
        fg.INT_MIRROR: "mirror",
        fg.INT_SPLIT: "split",
        fg.INT_PARAXIAL: "paraxial",
        fg.INT_ABSORB: "absorb",
    }
    for i, row in enumerate(table.rows):
        s = row.surface
        ext_kind, a, b, cx, cy = row.extent
        if cx != 0.0 or cy != 0.0:
            raise NotImplementedError("a decentred extent: not in the scenes of this file")
        extent = ("rect", a, b) if ext_kind == fg.EXT_RECT else ("circ", a)
        parm = dict(s.parm)
        coef: tuple = ()
        inv_f = 0.0
        if s.kind == "PARAXIAL":
            kind = "plane"
            inv_f = 1.0 / parm[next(iter(parm))]
        elif s.kind == "STANDARD":
            kind = "plane" if s.curv == 0.0 else "conic"
        elif s.kind == "EVENASPH":
            kind = "even"
            coef = tuple(parm.get(j, 0.0) for j in range(1, 9))
        elif s.kind == "ODDASPHE":
            if any(v != 0.0 for j, v in parm.items() if j != 1) or s.curv != 0.0:
                raise NotImplementedError("only a pure cone")
            kind, coef = "cone", (parm[1],)
        elif s.kind == "TOROIDAL":
            if any(v != 0.0 for v in parm.values()):
                raise NotImplementedError("only a plain cylinder")
            kind = "cyl"
        else:
            raise NotImplementedError(s.kind)
        part = tr.Part(
            row.label,
            kind,
            curv=float(s.curv),
            conic=float(s.conic),
            coef=coef,
            rot=tuple(tuple(float(v) for v in r) for r in row.rotation),
            vertex=tuple(float(v) for v in row.origin),
            n_neg=float(row.n_minus),
            n_pos=float(row.n_plus),
            extent=extent,
        )
        out.append(
            tree.Bench(
                part,
                interactions[row.interaction],
                sec_neg=int(row.sec_minus),
                sec_pos=int(row.sec_plus),
                split_r=float(row.split_r),
                inv_f=inv_f,
                bound_centre=tuple(float(v) for v in table.part_bound[i, :3]),
                bound_radius=float(table.part_bound[i, 3]),
            )
        )
    return out


def moved(table: fg.FastTable, rotation: np.ndarray, shift: np.ndarray) -> fg.FastTable:
    """The same bench in another rigid pose. Local frames and shapes untouched."""
    from dataclasses import replace

    rows = [replace(r, rotation=rotation @ r.rotation, origin=rotation @ r.origin + shift) for r in table.rows]

    def spheres(values: np.ndarray) -> np.ndarray:
        out = values.copy()
        out[:, :3] = values[:, :3] @ rotation.T + shift
        return out

    return fg.FastTable(rows, spheres(table.bound), spheres(table.part_bound))


def general_pose(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Mine, not the lane's rigid_motion: a rotation from Rodrigues and a shift of hundreds of mm."""
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(0.5, 2.5)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rotation = np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * k @ k
    return rotation, rng.uniform(-300.0, 300.0, 3)


def gpu_events(
    table: fg.FastTable, pos: np.ndarray, dirs: np.ndarray, real: str, n_events: int, n_rays: int, **kw
) -> tuple[np.ndarray, dict]:
    """The GPU lock is held here only: my own tracers run outside it, so a long reference never blocks another lane."""
    with common.gpu_exclusive():
        device = fg.acquire_device(required_features=["shader-f64"])
        tracer = fg.FastTracer(
            device, real=real, max_segments=0, max_events=n_events, max_rays=n_rays, max_depth=fg.MAX_DEPTH, **kw
        )
        tracer.set_table(table)
        tracer.set_rays(pos, dirs)
        tracer.run()
        return tracer.read_events(), tracer.read_counters()


def matched(gpu: np.ndarray, own: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per event found on both sides, by (root, signature); the rest are counted."""
    key_g = (np.asarray(gpu["tag"][:, 0], np.uint64) << np.uint64(32)) | np.asarray(gpu["tag"][:, 1], np.uint64)
    key_o = (own["root"].astype(np.uint64) << np.uint64(32)) | own["sig"].astype(np.uint64)
    order_g, order_o = np.argsort(key_g), np.argsort(key_o)
    both, ig, io = np.intersect1d(key_g[order_g], key_o[order_o], return_indices=True)
    ig, io = order_g[ig], order_o[io]
    code = own["code"][io].astype(np.uint64)
    return {
        "n_gpu": np.array(len(key_g)),
        "n_own": np.array(len(key_o)),
        "n_both": np.array(len(both)),
        "root": own["root"][io],
        "sig": own["sig"][io],
        "code": code,
        "depth": own["depth"][io],
        "pos": np.linalg.norm(np.asarray(gpu["pos_opl"][ig, :3], np.float64) - own["pos"][io], axis=1),
        "dir": np.linalg.norm(np.asarray(gpu["dir_power"][ig, :3], np.float64) - own["dir"][io], axis=1),
        "opl_signed": np.asarray(gpu["pos_opl"][ig, 3], np.float64) - own["opl"][io],
        "cos_i": own["cos_i"][io],
        "gpu_pos": np.asarray(gpu["pos_opl"][ig, :3], np.float64),
        "gpu_dir": np.asarray(gpu["dir_power"][ig, :3], np.float64),
        "gpu_opl": np.asarray(gpu["pos_opl"][ig, 3], np.float64),
        "own_pos": own["pos"][io],
        "own_dir": own["dir"][io],
        "own_opl": own["opl"][io],
    }


def stats(m: dict[str, np.ndarray], table: fg.FastTable, wl_mm: float | None = None) -> dict[str, Any]:
    physical = m["code"] != np.uint64(tree.CODE_ESCAPE)
    out: dict[str, Any] = {
        "n_gpu": int(m["n_gpu"]),
        "n_own": int(m["n_own"]),
        "unmatched": int(m["n_gpu"] + m["n_own"] - 2 * m["n_both"]),
        "pos_max": float(m["pos"][physical].max(initial=0.0)),
        "pos_p99": float(np.percentile(m["pos"][physical], 99)) if physical.any() else 0.0,
        "pos_over_1e-9": int(np.count_nonzero(m["pos"][physical] > LIMIT)),
        "escape_pos_max": float(m["pos"][~physical].max(initial=0.0)),
        "escape_over_1e-9": int(np.count_nonzero(m["pos"][~physical] > LIMIT)),
        "dir_max": float(m["dir"].max(initial=0.0)),
        "opl_max": float(np.abs(m["opl_signed"][physical]).max(initial=0.0)),
    }
    if physical.any():
        at = int(m["code"][physical][np.argmax(m["pos"][physical])])
        out["worst_at"] = table.rows[at >> 2].label if at < tree.CODE_ESCAPE else "(rim end)"
    if wl_mm is not None and physical.any():
        code = m["code"].astype(np.int64)
        groups = np.unique(np.column_stack((m["sig"].astype(np.int64), code)), axis=0, return_inverse=True)[1].ravel()
        means = np.bincount(groups, weights=m["opl_signed"]) / np.bincount(groups)
        removed = m["opl_signed"] - means[groups]
        out["opl_rms_waves"] = float(np.sqrt(np.mean(removed[physical] ** 2)) / wl_mm)
        out["opl_max_waves"] = float(np.abs(removed[physical]).max() / wl_mm)
        out["opl_raw_rms_waves"] = float(np.sqrt(np.mean(m["opl_signed"][physical] ** 2)) / wl_mm)
        out["opl_raw_max_waves"] = float(np.abs(m["opl_signed"][physical]).max() / wl_mm)
    return out


def mp_check(
    bench: list[tree.Bench],
    pos: np.ndarray,
    dirs: np.ndarray,
    m: dict[str, np.ndarray],
    roots: np.ndarray,
    deadline_s: float = 8.0,
) -> dict[str, Any]:
    """GPU and own f64 against 40 digits, on the roots given: the worst ones first, then a random sample."""
    index = {(int(r), int(s)): j for j, (r, s) in enumerate(zip(m["root"], m["sig"], strict=True))}
    gpu_pos, own_pos, gpu_opl, own_opl, gpu_dir, own_dir, gpu_esc, own_esc = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    n_events, n_missing, n_roots = 0, 0, 0
    start = time.perf_counter()
    for root in roots:
        if time.perf_counter() - start > deadline_s:
            break
        n_roots += 1
        for hop in tree.tree_mp(bench, tuple(pos[root]), tuple(dirs[root]), root=int(root)):
            j = index.get((hop["root"], hop["sig"]))
            if j is None:
                n_missing += 1
                continue
            n_events += 1
            truth_p = hop["pos_mp"]
            gp = float(mp.sqrt(sum((mp.mpf(float(m["gpu_pos"][j, k])) - truth_p[k]) ** 2 for k in range(3))))
            op = float(mp.sqrt(sum((mp.mpf(float(m["own_pos"][j, k])) - truth_p[k]) ** 2 for k in range(3))))
            gd = float(mp.sqrt(sum((mp.mpf(float(m["gpu_dir"][j, k])) - hop["dir_mp"][k]) ** 2 for k in range(3))))
            od = float(mp.sqrt(sum((mp.mpf(float(m["own_dir"][j, k])) - hop["dir_mp"][k]) ** 2 for k in range(3))))
            if hop["code"] == tree.CODE_ESCAPE:
                gpu_esc, own_esc = max(gpu_esc, gp), max(own_esc, op)
            else:
                gpu_pos, own_pos = max(gpu_pos, gp), max(own_pos, op)
                gpu_opl = max(gpu_opl, float(abs(mp.mpf(float(m["gpu_opl"][j])) - hop["opl_mp"])))
                own_opl = max(own_opl, float(abs(mp.mpf(float(m["own_opl"][j])) - hop["opl_mp"])))
            gpu_dir, own_dir = max(gpu_dir, gd), max(own_dir, od)
    return {
        "roots": n_roots,
        "events": n_events,
        "not_in_gpu_or_own": n_missing,
        "gpu_pos_vs_mp": gpu_pos,
        "own_pos_vs_mp": own_pos,
        "gpu_opl_vs_mp": gpu_opl,
        "own_opl_vs_mp": own_opl,
        "gpu_dir_vs_mp": gpu_dir,
        "own_dir_vs_mp": own_dir,
        "gpu_escape_vs_mp": gpu_esc,
        "own_escape_vs_mp": own_esc,
    }


def worst_roots(m: dict[str, np.ndarray], count: int, rng: np.random.Generator) -> np.ndarray:
    """A third by physical position error, a third by direction error, the rest at random, so a deadline keeps all
    three."""
    physical = m["code"] != np.uint64(tree.CODE_ESCAPE)
    by_pos: list[int] = []
    by_dir: list[int] = []
    for order, picked in ((np.argsort(-np.where(physical, m["pos"], 0.0)), by_pos), (np.argsort(-m["dir"]), by_dir)):
        for j in order:
            root = int(m["root"][j])
            if root not in picked:
                picked.append(root)
            if len(picked) >= count // 3:
                break
    chosen = [r for pair in zip(by_pos, by_dir, strict=False) for r in pair]
    chosen = list(dict.fromkeys(chosen))
    extra = rng.choice(np.unique(m["root"]), count - len(chosen), replace=False).tolist()
    return np.array(chosen + extra)


def own_demo(wl_um: float = 0.5876) -> fg.FastTable:
    """demo_scene from the parameters its docstring states, built here: a cross-check of fg.demo_scene."""
    b = fg.TableBuilder()
    leg = 200.0
    n = (1.0, -1.0, 0.0)
    b.lens_ideal("COL", (-60.0, 0.0, 0.0), (1.0, 0.0, 0.0), 19.0, f_mm=1000.0)
    b.splitter("BS1", (0.0, 0.0, 0.0), n, 19.0, r=0.5)
    b.mirror("M_A", (leg, 0.0, 0.0), (-1.0, 1.0, 0.0), 19.0)
    b.mirror("M_B", (0.0, leg, 0.0), n, 19.0)
    b.splitter("BS2", (leg, leg, 0.0), n, 19.0, r=0.5)
    b.zmx("LA", "LA1131.zmx", (leg, 60.0, 0.0), (0.0, 1.0, 0.0), wl_um=wl_um)
    b.zmx("AX", "AX2510-A.zmx", (70.0, leg, 0.0), (1.0, 0.0, 0.0), wl_um=wl_um)
    b.zmx("AL", "AL100200G.zmx", (leg + 40.0, leg, 0.0), (1.0, 0.0, 0.0), wl_um=wl_um)
    b.zmx("TO", "45-940.zmx", (leg + 300.0, leg, 0.0), (1.0, 0.0, 0.0), wl_um=wl_um)
    b.detector("D1", (leg + 480.0, leg, 0.0), (-1.0, 0.0, 0.0), 40.0)
    return b.build()


def beam(centre, axis, n: int, radius: float, theta: float, back_mm: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Own beam sampler: uniform over a disc, uniform slope over a cone. No lane code."""
    rng = np.random.default_rng(seed)
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    phi = rng.uniform(0, 2 * math.pi, n)
    tilt = theta * np.sqrt(rng.uniform(0, 1, n))
    psi = rng.uniform(0, 2 * math.pi, n)
    d = np.sin(tilt)[:, None] * (np.cos(psi)[:, None] * x + np.sin(psi)[:, None] * y) + np.cos(tilt)[:, None] * z
    through = np.asarray(centre, float) + r[:, None] * np.cos(phi)[:, None] * x + r[:, None] * np.sin(phi)[:, None] * y
    return through - back_mm * d, d


def s_l_al_from_plan(wl_um: float = 0.6328) -> fg.FastTable:
    """Plan line 758 and 745 by hand: S-MZ L = 500, two AL100200G in 4f on the A arm's +y leg, flats facing."""
    length = 500.0
    # BFL at the wavelength, from the thin-surface formula on the file's curvature and thickness
    glass = fg.TableBuilder().glass
    from optray.contracts.zmx_types import build_system, make_surface

    system = build_system([make_surface(0), make_surface(1, glass_name="N-BK7"), make_surface(2)])
    n_glass = glass.indices(system, wl_um)[1]
    curv, thick = 9.625146704175739643e-03, 19.0
    efl = 1.0 / ((n_glass - 1.0) * curv)
    bfl = efl - thick / n_glass
    b = fg.TableBuilder(glass)
    b.splitter("BS1", (0.0, 0.0, 0.0), (1.0, -1.0, 0.0), 36.0, r=0.5)
    b.mirror("M_A", (length, 0.0, 0.0), (-1.0, 1.0, 0.0), 36.0)
    b.mirror("M_B", (0.0, length, 0.0), (1.0, -1.0, 0.0), 36.0)
    b.splitter("BS2", (length, length, 0.0), (1.0, -1.0, 0.0), 36.0, r=0.5)
    mid = 250.0
    b.zmx("L1", "AL100200G.zmx", (length, mid - bfl - thick, 0.0), (0.0, 1.0, 0.0), wl_um=wl_um)
    b.zmx("L2", "AL100200G.zmx", (length, mid + bfl + thick, 0.0), (0.0, -1.0, 0.0), wl_um=wl_um)
    b.detector("D1", (length + 50.0, length, 0.0), (-1.0, 0.0, 0.0), 15.0)
    b.detector("D2", (length, length + 50.0, 0.0), (0.0, -1.0, 0.0), 15.0)
    return b.build()


def s_mich_l_from_plan(alpha_mrad: float = 1.0) -> fg.FastTable:
    """Plan line 744 and 752: S-Mich, M1 tilted by alpha about x, BS 15, M 10, detector ±6."""
    a = alpha_mrad * 1e-3
    b = fg.TableBuilder()
    b.splitter("BS", (0.0, 0.0, 0.0), (0.0, -1.0, 1.0), 15.0, r=0.5)
    b.mirror("M1", (0.0, 100.0, 0.0), (0.0, -math.cos(a), math.sin(a)), 10.0)
    b.mirror("M2", (0.0, 0.0, 100.0), (0.0, 0.0, -1.0), 10.0)
    b.detector("D", (0.0, -50.0, 0.0), (0.0, 1.0, 0.0), 6.0)
    return b.build()


def terminal_agreement(gpu: np.ndarray, own: dict[str, np.ndarray]) -> float:
    """|both| / |either| over (root, signature) of the events that end a path (AC-26's signature number)."""

    def ends(root, sig, code):
        code = np.asarray(code, np.uint64)
        variant = code & np.uint64(3)
        stop = code >= np.uint64(tree.CODE_ESCAPE)
        stop = stop | (variant == np.uint64(tree.V_ABSORB)) | (variant == np.uint64(tree.V_STOPPED))
        return (np.asarray(root, np.uint64)[stop] << np.uint64(32)) | np.asarray(sig, np.uint64)[stop]

    a = ends(gpu["tag"][:, 0], gpu["tag"][:, 1], gpu["tag"][:, 2])
    b = ends(own["root"], own["sig"], own["code"])
    return float(len(np.intersect1d(a, b)) / max(len(np.union1d(a, b)), 1))


def run_compare(
    table, pos, dirs, real: str, wl_mm: float | None = None, mp_roots: int = 0, seed: int = 3
) -> dict[str, Any]:
    bench = bench_from_table(table)
    own = tree.tree_np(bench, pos, dirs)
    n_events = int(len(own["root"]) * 1.2) + 2048
    per_gen = np.bincount(own["depth"]).max(initial=0) if len(own["depth"]) else 0
    gpu, counters = gpu_events(table, pos, dirs, real, n_events, int(max(per_gen * 1.5, len(pos))) + 2048)
    m = matched(gpu, own)
    result = stats(m, table, wl_mm)
    result["terminal_agreement"] = terminal_agreement(gpu, own)
    result["counters"] = {
        k: v
        for k, v in counters.items()
        if k in ("rim_absorbed", "medium_mismatch", "tir", "newton_failed", "ray_overflow", "vignetted", "max_newton")
        and v
    }
    if mp_roots:
        rng = np.random.default_rng(seed)
        result["mp"] = mp_check(bench, pos, dirs, m, worst_roots(m, mp_roots, rng))
    return result


def cmd_f64demo() -> dict:
    out = {}
    table = fg.demo_scene()
    mine = own_demo()
    diff = max(
        float(np.abs(a.rotation - b.rotation).max() + np.abs(a.origin - b.origin).max())
        for a, b in zip(table.rows, mine.rows, strict=True)
    )
    out["demo_scene_vs_own_build_max_diff"] = diff
    pos, dirs = fg.demo_rays(50_000, seed=4242)
    out["axis_aligned_50k"] = run_compare(table, pos, dirs, "f64", mp_roots=100)
    rotation, shift = general_pose(61)
    table2 = moved(table, rotation, shift)
    out["general_pose_50k"] = run_compare(table2, pos @ rotation.T + shift, dirs @ rotation.T, "f64", mp_roots=100)
    return out


def cmd_f64scene() -> dict:
    out = {}
    table = s_l_al_from_plan()
    pos, dirs = beam((-50.0, 0.0, 0.0), (1.0, 0.0, 0.0), 100_000, 12.5, 2e-4, 0.0, 71)
    out["S-L-AL w0 5"] = run_compare(table, pos, dirs, "f64", mp_roots=40)
    pos, dirs = beam((-50.0, 0.0, 0.0), (1.0, 0.0, 0.0), 100_000, 35.0, 2e-4, 0.0, 72)
    out["S-L-AL full beam r=35"] = run_compare(table, pos, dirs, "f64", mp_roots=40)
    table = s_mich_l_from_plan()
    pos, dirs = beam((0.0, 0.0, -50.0), (0.0, 0.0, 1.0), 100_000, 5.0, 2e-4, 0.0, 73)
    out["S-Mich-L a=1"] = run_compare(table, pos, dirs, "f64", mp_roots=30)
    return out


def rod_table(position, axis, detector_mm: float = 100.0) -> fg.FastTable:
    b = fg.TableBuilder()
    b.zmx("TO", "45-940.zmx", position, axis, wl_um=0.5876)
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    b.detector("D", np.asarray(position, float) + (3.0 + detector_mm) * z, -z, 400.0)
    return b.build()


def cmd_ladder() -> dict:
    """Rays aimed at the rod's rim, down to the last digit: what |cos i| < 1e-3 leaves out, against 40 digits."""
    out = {}
    n = 1200
    for label, position, axis in (
        ("origin", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ("+500 tilted", (499.93, -499.87, 499.81), (1.0, 2.0, 3.0)),
    ):
        table = rod_table(position, axis)
        rng = np.random.default_rng(90)
        row = table.rows[0]
        gap = 10.0 ** rng.uniform(-13.0, -1.0, n)
        side = rng.choice((-1.0, 1.0), n)
        y = side * 1.5 * (1.0 - gap)
        x = rng.uniform(-4.0, 4.0, n)
        tilt = np.where(rng.uniform(size=n) < 0.5, 0.0, rng.uniform(0.0, 0.3, n))
        psi = rng.uniform(0.0, 2.0 * math.pi, n)
        d_l = np.column_stack((np.sin(tilt) * np.cos(psi), np.sin(tilt) * np.sin(psi), np.cos(tilt)))
        c = float(row.surface.curv)
        z = c * y * y / (1.0 + np.sqrt((1.0 - c * y) * (1.0 + c * y)))
        p_l = np.column_stack((x, y, z)) - 20.0 * d_l
        pos, dirs = row.origin + p_l @ row.rotation.T, d_l @ row.rotation.T
        bench = bench_from_table(table)
        own = tree.tree_np(bench, pos, dirs)
        gpu, _ = gpu_events(table, pos, dirs, "f64", int(len(own["root"]) * 2) + 4096, 3 * n)
        cpu = fg.cpu_trace(table, pos, dirs, max_depth=fg.MAX_DEPTH)
        key_g = (np.asarray(gpu["tag"][:, 0], np.uint64) << np.uint64(32)) | np.asarray(gpu["tag"][:, 1], np.uint64)
        index_g = {int(k): j for j, k in enumerate(key_g)}
        key_c = (cpu.root.astype(np.uint64) << np.uint64(32)) | cpu.sig.astype(np.uint64)
        index_c = {int(k): j for j, k in enumerate(key_c)}
        edges = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 2.0]
        table_rows = [
            {
                "cos_i": [edges[k], edges[k + 1]],
                "n": 0,
                "gpu_pos": 0.0,
                "cpu_pos": 0.0,
                "gpu_dir": 0.0,
                "cpu_dir": 0.0,
                "gpu_over": 0,
                "cpu_over": 0,
            }
            for k in range(len(edges) - 1)
        ]
        missing = {"gpu": 0, "cpu": 0}
        worst: list[dict] = []
        detector = {"n": 0, "gpu_pos": 0.0, "cpu_pos": 0.0}
        for root in range(n):
            for hop in tree.tree_mp(bench, tuple(pos[root]), tuple(dirs[root]), root=root):
                key = (root << 32) | hop["sig"]
                if hop["cos_i"] is None:
                    continue  # no surface here: an escape end point or a rim end
                band = table_rows[int(np.searchsorted(edges, hop["cos_i"], side="right")) - 1]
                band["n"] += 1
                for who, j in (("gpu", index_g.get(key)), ("cpu", index_c.get(key))):
                    if j is None:
                        missing[who] += 1
                        continue
                    if who == "gpu":
                        p_w = gpu["pos_opl"][j, :3].astype(np.float64)
                        d_w = gpu["dir_power"][j, :3].astype(np.float64)
                    else:
                        p_w, d_w = cpu.pos[j], cpu.dir[j]
                    err = float(mp.sqrt(sum((mp.mpf(float(p_w[k])) - hop["pos_mp"][k]) ** 2 for k in range(3))))
                    errd = float(mp.sqrt(sum((mp.mpf(float(d_w[k])) - hop["dir_mp"][k]) ** 2 for k in range(3))))
                    band[f"{who}_pos"] = max(band[f"{who}_pos"], err)
                    band[f"{who}_dir"] = max(band[f"{who}_dir"], errd)
                    band[f"{who}_over"] += int(err > LIMIT)
                    if hop["code"] >> 2 == 2:
                        detector[f"{who}_pos"] = max(detector[f"{who}_pos"], err)
                        detector["n"] += who == "gpu"
                    if who == "gpu" and err > 0.5 * LIMIT:
                        worst.append(
                            {
                                "root": root,
                                "surface": table.rows[hop["code"] >> 2].label,
                                "variant": hop["code"] & 3,
                                "depth": hop["depth"],
                                "cos_i": hop["cos_i"],
                                "gpu_pos_vs_mp": err,
                                "gap_at_rim": float(gap[root]),
                            }
                        )
        worst.sort(key=lambda row: -row["gpu_pos_vs_mp"])
        out[label] = {"bands": table_rows, "missing": missing, "detector": detector, "worst": worst[:12]}
    return out


def cmd_far() -> dict:
    """demo_scene with its detector 1000 mm behind the rod and wide enough for every ray: what the gate's 40 mm left
    out."""
    out = {}
    pick = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    for distance, half in ((180.0, 40.0), (180.0, 2000.0), (1000.0, 3000.0))[pick : pick + 1]:
        b = fg.TableBuilder()
        leg = 200.0
        n = (1.0, -1.0, 0.0)
        b.lens_ideal("COL", (-60.0, 0.0, 0.0), (1.0, 0.0, 0.0), 19.0, f_mm=1000.0)
        b.splitter("BS1", (0.0, 0.0, 0.0), n, 19.0, r=0.5)
        b.mirror("M_A", (leg, 0.0, 0.0), (-1.0, 1.0, 0.0), 19.0)
        b.mirror("M_B", (0.0, leg, 0.0), n, 19.0)
        b.splitter("BS2", (leg, leg, 0.0), n, 19.0, r=0.5)
        b.zmx("LA", "LA1131.zmx", (leg, 60.0, 0.0), (0.0, 1.0, 0.0), wl_um=0.5876)
        b.zmx("AX", "AX2510-A.zmx", (70.0, leg, 0.0), (1.0, 0.0, 0.0), wl_um=0.5876)
        b.zmx("AL", "AL100200G.zmx", (leg + 40.0, leg, 0.0), (1.0, 0.0, 0.0), wl_um=0.5876)
        b.zmx("TO", "45-940.zmx", (leg + 300.0, leg, 0.0), (1.0, 0.0, 0.0), wl_um=0.5876)
        b.detector("D1", (leg + 300.0 + distance, leg, 0.0), (-1.0, 0.0, 0.0), half)
        table = b.build()
        rotation, shift = general_pose(62)
        table = moved(table, rotation, shift)
        pos, dirs = fg.demo_rays(30_000, seed=4243)
        pos, dirs = pos @ rotation.T + shift, dirs @ rotation.T
        out[f"D1 {distance:g} mm behind the rod, half width {half:g}"] = run_compare(
            table, pos, dirs, "f64", mp_roots=60
        )
    return out


def cmd_f32() -> dict:
    """AC-26 against my own f64: their limits are 2.3e-4 mm, 0.13 and 0.66 waves, from reference scenes with no rod."""
    out = {}
    pick = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    wl = 0.6328e-3
    if pick == 0:
        table = s_l_al_from_plan()
        pos, dirs = beam((-50.0, 0.0, 0.0), (1.0, 0.0, 0.0), 30_000, 12.5, 2e-4, 0.0, 81)
        out["S-L-AL w0 5, r <= 12.5"] = run_compare(table, pos, dirs, "f32", wl)
        pos, dirs = beam((-50.0, 0.0, 0.0), (1.0, 0.0, 0.0), 30_000, 35.0, 2e-4, 0.0, 82)
        out["S-L-AL r <= 35 (fills the lens)"] = run_compare(table, pos, dirs, "f32", wl)
    if pick == 1:
        table = s_mich_l_from_plan()
        pos, dirs = beam((0.0, 0.0, -50.0), (0.0, 0.0, 1.0), 30_000, 5.0, 2e-4, 0.0, 83)
        out["S-Mich-L a=1"] = run_compare(table, pos, dirs, "f32", wl)
        table = fg.demo_scene()
        pos, dirs = fg.demo_rays(50_000, seed=84)
        out["demo_scene (E4's own scene)"] = run_compare(table, pos, dirs, "f32", 0.5876e-3)
    if pick == 4:
        # the plan's S-L-AL built here against the lane's resolved scene, and past its checked range: the same scene moved  # noqa: E501
        # out as the lane moved S-L, and three seeds of the beam that fills the lens
        from tests.data import bench_scenes as bs

        mine = s_l_al_from_plan()
        scene = fg.resolve_scene(bs.s_l_al())
        theirs = fg.table_from_scene(scene)
        by_label = {row.label: row for row in theirs.rows}
        out["my S-L-AL vs bench_scenes: largest origin difference, mm"] = max(
            float(np.abs(row.origin - by_label[row.label.replace("L1:", "L1:").replace("L2:", "L2:")].origin).max())
            for row in mine.rows
            if row.label in by_label
        )
        out["labels only in one"] = sorted({r.label for r in mine.rows} ^ set(by_label))
        for seed in (87, 88, 89):
            pos, dirs = beam((-50.0, 0.0, 0.0), (1.0, 0.0, 0.0), 30_000, 35.0, 2e-4, 0.0, seed)
            out[f"bench_scenes S-L-AL r <= 35, seed {seed}"] = run_compare(theirs, pos, dirs, "f32", wl)
        offset = (-450.13, 400.27, 450.31)
        moved_scene = fg.table_from_scene(scene, offset=offset)
        pos, dirs = fg.source_rays(scene.source, 30_000, seed=90)
        out["bench_scenes S-L-AL moved by (-450, 400, 450) mm, its own source"] = run_compare(
            moved_scene, pos + np.asarray(offset), dirs, "f32", wl
        )
    if pick == 3:
        b = fg.TableBuilder()
        b.zmx("L", "LA1131.zmx", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wl_um=0.5876)
        b.detector("IMG", (0.0, 0.0, 5.34 + 46.3), (0.0, 0.0, -1.0), 40.0)
        pos, dirs = beam((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 50_000, 10.0, 0.0, 5.0, 86)
        out["AC-26 seed scene: LA1131, r 10, image plane"] = run_compare(b.build(), pos, dirs, "f32", 0.5876e-3)
    if pick == 2:
        for label, position in (("rod at the origin", (0.0, 0.0, 0.0)), ("rod at -500 mm", (-499.93, 499.87, -499.81))):
            table = rod_table(position, (1.0, 2.0, 3.0))
            pos, dirs = beam(np.asarray(position, float), (1.0, 2.0, 3.0), 50_000, 2.0, 1e-3, 30.0, 85)
            out[f"45-940 alone, beam overfills, {label}"] = run_compare(table, pos, dirs, "f32", 0.5876e-3)
    return out


def cmd_cavity() -> dict:
    """Branching far past series splitters: the lane's closed cavity and a plain etalon, GPU f64 against my tree."""
    import e4_view as e4

    spec = importlib.util.spec_from_file_location("p0_v_gpu_e4_method", HERE / "p0-v-gpu_e4_method.py")
    method = importlib.util.module_from_spec(spec)
    sys.modules["p0_v_gpu_e4_method"] = method
    spec.loader.exec_module(method)
    out = {}
    rays = fg.fan_rays((-60.0, 0.0, 0.0), (1.0, 0.0, 0.0), 500, radius=6.0, theta=2e-3, back_mm=100.0, seed=95)
    for label, table, pos_dirs in (
        ("the lane's closed cavity", e4.cavity_scene(), e4.cavity_rays(120, seed=96)),
        ("etalon R = 0.5", method.etalon_scene(0.5), rays),
        ("etalon R = 0.9", method.etalon_scene(0.9), rays),
    ):
        bench = bench_from_table(table)
        pos, dirs = pos_dirs
        own = tree.tree_np(bench, pos, dirs)
        per_gen = np.bincount(own["depth"]).max(initial=0)
        gpu, counters = gpu_events(
            table, pos, dirs, "f64", int(len(own["root"]) * 1.2) + 2048, int(per_gen * 1.5) + 2048
        )
        row = stats(matched(gpu, own), table)
        row["counters"] = {
            k: counters[k] for k in ("rays_traced", "max_generation", "depth_limited", "low_power", "ray_overflow")
        }
        out[label] = row
    return out


def cmd_planted() -> dict:
    """The estimators above on defects planted in the shader: each must show."""
    out = {}
    table = fg.demo_scene()
    pos, dirs = fg.demo_rays(20_000, seed=4244)
    bench = bench_from_table(table)
    own = tree.tree_np(bench, pos, dirs)
    n_events = int(len(own["root"]) * 1.2) + 2048
    source = (fg.SHADER_DIR / "trace.wgsl").read_text(encoding="utf-8")
    for label, old, new in (
        ("Snell ratio x (1 + 1e-10)", "let mu = n1 / n2;", "let mu = n1 / n2 * (1.0 + 1e-10);"),
        ("ideal lens OPL sign flipped", "let lens_opl = -0.5 * inv_f", "let lens_opl = 0.5 * inv_f"),
    ):
        if old not in source:
            raise ValueError(label)
        gpu, _ = gpu_events(table, pos, dirs, "f64", n_events, 100_000, sources={"trace": source.replace(old, new)})
        out[label] = stats(matched(gpu, own), table)
    return out


COMMANDS = {
    "f64demo": cmd_f64demo,
    "f64scene": cmd_f64scene,
    "ladder": cmd_ladder,
    "far": cmd_far,
    "f32": cmd_f32,
    "cavity": cmd_cavity,
    "planted": cmd_planted,
}


def main() -> None:
    name = sys.argv[1]
    start = time.perf_counter()
    result = COMMANDS[name]()
    print(f"{name}: {time.perf_counter() - start:.1f} s")
    (OUT / f"e9_{'_'.join(sys.argv[1:])}.json").write_text(
        json.dumps(result, indent=1, default=float), encoding="utf-8"
    )
    print(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
