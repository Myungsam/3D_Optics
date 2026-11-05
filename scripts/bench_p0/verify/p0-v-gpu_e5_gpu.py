"""Verifier p0-v-gpu, E5: the lane's WGSL sag and Newton against my mpmath and own-numpy references (plan row 409).

The reference is ``p0-v-gpu_e5_ref.py`` (written first; run it once to make ``e5_ref.npz``) and
``p0-v-gpu_trace_ref.py``.
``proto.fast_gpu`` and the shaders are only the thing under test here, reached through ``SagProbe``.

Re-run::

    uv run --with mpmath python scripts/bench_p0/verify/p0-v-gpu_e5_ref.py
    uv run --with mpmath python scripts/bench_p0/verify/p0-v-gpu_e5_gpu.py mp   # then A, B, C, D, one short run each

Prints: A local probe at my points (uniform, rim ladder down to the last f32 ulps, centre ladder to 1e-44 mm, past the
conic limit). B global probe at ±500 mm, same input and end to end, by |g| band. C Newton out to 85° and 0.001 mm
starts.
D planted defects that must trip the same estimators.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import common  # noqa: E402
import numpy as np  # noqa: E402
from proto import fast_gpu as fg  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ref = _load("p0-v-gpu_e5_ref")
tr = _load("p0-v-gpu_trace_ref")

OUT = ref.OUT
LABEL = {
    "LA1131_s1": ("LA1131.zmx", "S1"),
    "LA1131_s2": ("LA1131.zmx", "S2"),
    "AL100200G_s1": ("AL100200G.zmx", "S1"),
    "AL100200G_s2": ("AL100200G.zmx", "S2"),
    "AX2510-A_s1": ("AX2510-A.zmx", "S1"),
    "AX2510-A_s2": ("AX2510-A.zmx", "S2"),
    "45-940_s1": ("45-940.zmx", "S1"),
    "45-940_s2": ("45-940.zmx", "S2"),
}
AXIS_Z = (0.0, 0.0, 1.0)
PLACEMENTS = {
    "origin": ((0.0, 0.0, 0.0), AXIS_Z),
    "xyz +500": ((499.93, 499.87, 499.81), AXIS_Z),
    "+500 tilted": ((499.93, -499.87, 499.81), (1.0, 2.0, 3.0)),
    "-500 tilted": ((-499.93, 499.87, -499.81), (-2.0, 1.0, 2.0)),
    "+1000 tilted": ((997.13, -1003.37, 991.11), (1.0, 2.0, 3.0)),
    "+100 tilted": ((97.13, -103.37, 91.11), (1.0, 2.0, 3.0)),
}
"""The lane's ±500 cases plus mine outside its range: small (100 mm) and large (1000 mm)."""
Z_LIMIT = 1e-4
SLOPE_LIMIT = 1e-4
NORMAL_PROPOSED = 3.7e-5
GATE_PROPOSED = 5.0


def lens_table(position, axis) -> fg.FastTable:
    builder = fg.TableBuilder()
    for name in ("LA1131.zmx", "AL100200G.zmx", "AX2510-A.zmx", "45-940.zmx"):
        builder.zmx(name, name, position, axis, wl_um=0.5876)
    return builder.build()


def check_rows(table: fg.FastTable, surfaces: list[ref.Surf]) -> dict[str, float]:
    """My parse against the rows the shader is fed: a parse error of mine or theirs shows here."""
    worst = {}
    for surf in surfaces:
        file_name, tag = LABEL[surf.name]
        row = table.rows[table.index(f"{file_name}:{tag}")]
        diff = abs(float(surf.curv) - row.surface.curv) + abs(float(surf.conic) - row.surface.conic)
        ext = row.extent
        diff += abs(ext[1] - surf.semi_x) + abs(ext[2] - surf.semi_y)
        worst[surf.name] = diff
    return worst


def normal_np(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        scale = np.sqrt(1.0 + gx * gx + gy * gy)
        out = np.column_stack((-gx / scale, -gy / scale, 1.0 / scale))
    return out


def angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2.0 * np.arcsin(np.minimum(0.5 * np.linalg.norm(a - b, axis=1), 1.0))


def sag_np(surf: ref.Surf, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Own f64 formula. The conic root is written (1 - c r)(1 + c r) where k = 0, so the rim keeps its digits."""
    c, k = float(surf.curv), float(surf.conic)
    parm = {i: float(v) for i, v in surf.parm}
    with np.errstate(invalid="ignore", divide="ignore"):
        if surf.kind == "TOROIDAL":
            arg = (1.0 - c * y) * (1.0 + c * y)
            root = np.sqrt(arg)
            return c * y * y / (1.0 + root), np.zeros_like(x), c * y / root
        rho2 = x * x + y * y
        arg = 1.0 - (1.0 + k) * c * c * rho2
        root = np.sqrt(arg)
        z = c * rho2 / (1.0 + root)
        over = c / root if c != 0.0 else np.zeros_like(x)
        if surf.kind == "EVENASPH":
            for i, v in parm.items():
                if v != 0.0:
                    z = z + v * rho2**i
                    over = over + 2 * i * v * rho2 ** (i - 1)
        elif surf.kind == "ODDASPHE":
            rho = np.sqrt(rho2)
            for i, v in parm.items():
                if v != 0.0:
                    z = z + v * rho**i
                    over = over + i * v * np.where(rho > 0, rho ** (i - 2.0), 0.0)
    return z, over * x, over * y


def part_a(probe: fg.SagProbe, table: fg.FastTable, surfaces: list[ref.Surf], data: dict) -> dict:
    """Local coordinates: nothing but the WGSL arithmetic and the f32 coefficients."""
    out = {}
    for surf in surfaces:
        file_name, tag = LABEL[surf.name]
        index = table.index(f"{file_name}:{tag}")
        row_out = {}
        for key in sorted({k.split("/")[1] for k in data if k.startswith(surf.name + "/")}):
            pts = data[f"{surf.name}/{key}/pts"]
            pts3 = np.column_stack((pts, np.zeros(len(pts))))
            got = probe.sag(index, pts3, local=True).astype(np.float64)
            z, gx, gy = (data[f"{surf.name}/{key}/{f}"] for f in ("z", "gx", "gy"))
            valid = data[f"{surf.name}/{key}/valid"]
            inside_gpu = got[:, 7] > 0.0
            both = valid & inside_gpu
            finite = both & (got[:, 7] == 1.0)
            zerr = np.abs(got[:, 0] - z)
            with np.errstate(invalid="ignore"):
                gerr = np.maximum(np.abs(got[:, 1] - gx), np.abs(got[:, 2] - gy))
            nerr = angle(got[:, 4:7], normal_np(gx, gy))
            nan = ~np.isfinite(got[:, :7]).all(axis=1)
            mag = np.hypot(gx, gy)
            fail = finite & (gerr > SLOPE_LIMIT)
            entry = {
                "n": int(len(pts)),
                "n_valid_ref": int(valid.sum()),
                "n_inside_gpu": int(inside_gpu.sum()),
                "only_ref": int(np.count_nonzero(valid & ~inside_gpu)),
                "only_gpu": int(np.count_nonzero(inside_gpu & ~valid)),
                "nan_or_inf_in_output": int(np.count_nonzero(nan)),
                "flag2": int(np.count_nonzero(got[:, 7] == 2.0)),
                "z_max": float(zerr[both].max(initial=0.0)),
                "slope_max": float(gerr[finite].max(initial=0.0)),
                "slope_over_1e-4": int(np.count_nonzero(fail)),
                "abs_g_min_at_fail": float(mag[fail].min()) if fail.any() else None,
                "normal_max_rad": float(nerr[both].max(initial=0.0)),
                "normal_over_3.7e-5": int(np.count_nonzero(nerr[both] > NORMAL_PROPOSED)),
            }
            if nerr[both].size:
                at = np.flatnonzero(both)[np.argmax(nerr[both])]
                entry["normal_worst_at"] = [float(pts[at, 0]), float(pts[at, 1]), float(mag[at])]
            row_out[key] = entry
        out[surf.name] = row_out
    return out


BANDS = ((0.0, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 8.0), (8.0, 13.6), (13.6, 100.0), (100.0, np.inf))


def points_global(surf: ref.Surf, rng: np.random.Generator, n: int, rim_n: int) -> np.ndarray:
    """f64 local points: uniform plus a dense sample of the outer part of the rod, where |g| climbs."""
    if surf.kind == "TOROIDAL":
        uniform = np.column_stack(
            (rng.uniform(-surf.semi_x, surf.semi_x, n), rng.uniform(-surf.semi_y, surf.semi_y, n))
        )
        gap = 10.0 ** rng.uniform(-8.0, -0.5, rim_n)
        side = rng.choice((-1.0, 1.0), rim_n)
        rim = np.column_stack((rng.uniform(-surf.semi_x, surf.semi_x, rim_n), side * surf.semi_y * (1.0 - gap)))
        return np.vstack((uniform, rim))
    rho = surf.semi_x * np.sqrt(rng.uniform(0, 1, n))
    phi = rng.uniform(0, 2 * math.pi, n)
    gap = 10.0 ** rng.uniform(-8.0, -1.0, rim_n)
    phi2 = rng.uniform(0, 2 * math.pi, rim_n)
    rim = surf.semi_x * (1.0 - gap)
    tip = 10.0 ** rng.uniform(-7.0, 0.0, rim_n)
    phi3 = rng.uniform(0, 2 * math.pi, rim_n)
    return np.vstack(
        (
            np.column_stack((rho * np.cos(phi), rho * np.sin(phi))),
            np.column_stack((rim * np.cos(phi2), rim * np.sin(phi2))),
            np.column_stack((tip * np.cos(phi3), tip * np.sin(phi3))),
        )
    )


def part_b(device, surfaces: list[ref.Surf], n: int, rim_n: int) -> dict:
    """Global coordinates: same input (rounded global point through the exact frame), and end to end."""
    out: dict = {}
    for place, (position, axis) in PLACEMENTS.items():
        table = lens_table(position, axis)
        probe = fg.SagProbe(device, table)
        rng = np.random.default_rng(77)
        for surf in surfaces:
            file_name, tag = LABEL[surf.name]
            index = table.index(f"{file_name}:{tag}")
            row = table.rows[index]
            xy = points_global(surf, rng, n, rim_n)
            z0, gx0, gy0 = sag_np(surf, xy[:, 0], xy[:, 1])
            local = np.column_stack((xy, np.where(np.isfinite(z0), z0, 0.0)))
            g32 = (row.origin + local @ row.rotation.T).astype(np.float32)
            exact = (g32.astype(np.float64) - row.origin) @ row.rotation
            z1, gx1, gy1 = sag_np(surf, exact[:, 0], exact[:, 1])
            got = probe.sag(index, g32).astype(np.float64)
            flag = got[:, 7]
            both = np.isfinite(z1) & (flag > 0.0)
            z_same = np.abs(got[:, 0] - z1)
            z_e2e = np.abs(got[:, 0] - z0)
            with np.errstate(invalid="ignore"):
                g_same = np.maximum(np.abs(got[:, 1] - gx1), np.abs(got[:, 2] - gy1))
                g_e2e = np.maximum(np.abs(got[:, 1] - gx0), np.abs(got[:, 2] - gy0))
            n_same = angle(got[:, 4:7], normal_np(gx1, gy1))
            n_e2e = angle(got[:, 4:7], normal_np(gx0, gy0))
            mag = np.hypot(gx0, gy0)
            row_bands = []
            for low, high in BANDS:
                pick = both & (mag > low) & (mag <= high) & (flag == 1.0)
                if not pick.any():
                    continue
                row_bands.append(
                    {
                        "abs_g": [low, high if np.isfinite(high) else "inf"],
                        "n": int(pick.sum()),
                        "z_same": float(z_same[pick].max()),
                        "z_e2e": float(z_e2e[pick].max()),
                        "slope_same": float(g_same[pick].max()),
                        "slope_e2e": float(g_e2e[pick].max()),
                        "normal_same": float(n_same[pick].max()),
                        "normal_e2e": float(n_e2e[pick].max()),
                    }
                )
            fail_same = both & (flag == 1.0) & (g_same > SLOPE_LIMIT)
            fail_e2e = both & (flag == 1.0) & (g_e2e > SLOPE_LIMIT)
            fail_z = both & (z_e2e > Z_LIMIT)
            out.setdefault(place, {})[surf.name] = {
                "n": int(len(xy)),
                "n_outside_gpu_but_inside_exact": int(np.count_nonzero(np.isfinite(z0) & ~(flag > 0.0))),
                "g_min_slope_same_over": float(mag[fail_same].min()) if fail_same.any() else None,
                "g_min_slope_e2e_over": float(mag[fail_e2e].min()) if fail_e2e.any() else None,
                "g_min_z_e2e_over": float(mag[fail_z].min()) if fail_z.any() else None,
                "normal_same_max": float(n_same[both].max(initial=0.0)),
                "normal_e2e_max": float(n_e2e[both].max(initial=0.0)),
                "z_same_max": float(z_same[both].max(initial=0.0)),
                "z_e2e_max": float(z_e2e[both].max(initial=0.0)),
                "bands": row_bands,
            }
    return out


def to_part(surf: ref.Surf) -> tr.Part:
    if surf.kind == "TOROIDAL":
        return tr.Part(surf.name, "cyl", curv=surf.curv, conic=surf.conic, extent=("rect", surf.semi_x, surf.semi_y))
    extent = ("circ", surf.semi_x)
    if surf.kind == "STANDARD":
        kind = "plane" if float(surf.curv) == 0.0 else "conic"
        return tr.Part(surf.name, kind, curv=surf.curv, conic=surf.conic, extent=extent)
    if surf.kind == "EVENASPH":
        return tr.Part(
            surf.name, "even", curv=surf.curv, conic=surf.conic, coef=tuple(v for _, v in surf.parm), extent=extent
        )
    if surf.kind == "ODDASPHE":
        nonzero = [(i, v) for i, v in surf.parm if float(v) != 0.0]
        if [i for i, _ in nonzero] != [1]:
            raise NotImplementedError("only the cone term is in the four lenses")
        return tr.Part(surf.name, "cone", coef=(nonzero[0][1],), extent=extent)
    raise NotImplementedError(surf.kind)


def part_c(device, surfaces: list[ref.Surf], n: int) -> dict:
    """Newton: 30, 60 and 85 degrees off axis, starts 0.001 to 10000 mm away, against my closed-form or Newton roots."""
    out: dict = {}
    for place in ("origin", "+500 tilted"):
        position, axis = PLACEMENTS[place]
        table = lens_table(position, axis)
        probe = fg.SagProbe(device, table)
        rng = np.random.default_rng(78)
        for surf in surfaces:
            if float(surf.curv) == 0.0 and surf.kind == "STANDARD":
                continue
            part = to_part(surf)
            file_name, tag = LABEL[surf.name]
            index = table.index(f"{file_name}:{tag}")
            row = table.rows[index]
            for theta_deg in (30.0, 60.0, 85.0):
                xy = points_global(surf, rng, n, n // 4)
                z, gx, gy = sag_np(surf, xy[:, 0], xy[:, 1])
                keep = np.isfinite(z)
                xy, z = xy[keep], z[keep]
                m = len(xy)
                tilt = math.radians(theta_deg) * np.sqrt(rng.uniform(0, 1, m))
                psi = rng.uniform(0, 2 * math.pi, m)
                side = rng.choice((-1.0, 1.0), m)
                d_l = np.column_stack((np.sin(tilt) * np.cos(psi), np.sin(tilt) * np.sin(psi), side * np.cos(tilt)))
                dist = 10.0 ** rng.uniform(-3.0, 4.0, m)
                p_l = np.column_stack((xy, z)) - dist[:, None] * d_l
                pos = row.origin + p_l @ row.rotation.T
                dirs = d_l @ row.rotation.T
                pos32, dir32 = pos.astype(np.float32), dirs.astype(np.float32)
                # the reference sees the f32 ray the GPU sees: the error is the WGSL root, not the upload
                p_exact = (pos32.astype(np.float64) - row.origin) @ row.rotation
                d_exact = dir32.astype(np.float64) @ row.rotation
                d_exact /= np.linalg.norm(d_exact, axis=1, keepdims=True)
                t1, t2 = tr._np_roots(part, p_exact, d_exact)
                ref_t = np.full(m, np.nan)
                for t in sorted(((t1), (t2)), key=lambda a: 0):
                    with np.errstate(invalid="ignore"):
                        ok = np.isfinite(t) & (t > -fg.T_EPS_F32)
                        hit = p_exact + np.nan_to_num(t)[:, None] * d_exact
                        if surf.kind == "TOROIDAL":
                            inside = (np.abs(hit[:, 0]) <= surf.semi_x) & (np.abs(hit[:, 1]) <= surf.semi_y)
                        else:
                            inside = hit[:, 0] ** 2 + hit[:, 1] ** 2 <= surf.semi_x**2
                        better = ok & inside & ~(ref_t <= t)
                        ref_t[better] = t[better]
                g8 = probe.hit(index, pos32, dir32, newton_limit=8).astype(np.float64)
                g32l = probe.hit(index, pos32, dir32, newton_limit=32).astype(np.float64)
                h8, h32 = g8[:, 7] > 0.0, g32l[:, 7] > 0.0
                has_ref = np.isfinite(ref_t)
                both = has_ref & h8
                terr = np.abs(g8[:, 3] - ref_t)
                ref_hit = p_exact + np.nan_to_num(ref_t)[:, None] * d_exact
                perr = np.linalg.norm(g8[:, :3] - ref_hit, axis=1)
                _, gxr, gyr = sag_np(surf, ref_hit[:, 0], ref_hit[:, 1])
                nr = normal_np(gxr, gyr)
                cos_i = np.abs(np.sum(d_exact * nr, axis=1))
                nerr = angle(g8[:, 4:7], nr)
                wrong = both & (terr > 1e-2)
                only_ref = has_ref & ~h8
                only_gpu = h8 & ~has_ref
                clear = both & ~wrong
                out.setdefault(place, {}).setdefault(surf.name, {})[f"{theta_deg:g}deg"] = {
                    "n": int(m),
                    "n_ref_hit": int(has_ref.sum()),
                    "only_ref": int(only_ref.sum()),
                    "only_ref_cos_i_max": float(cos_i[only_ref].max(initial=0.0)),
                    "only_gpu": int(only_gpu.sum()),
                    "wrong_root_over_0.01mm": int(wrong.sum()),
                    "lost_to_8": int(np.count_nonzero(h32 & ~h8)),
                    "evals_taken_max": int(g8[h8, 9].max(initial=0)),
                    "evals_spent_max": int(g8[:, 8].max(initial=0)),
                    "pos_max": float(perr[clear].max(initial=0.0)),
                    "pos_p99": float(np.percentile(perr[clear], 99)) if clear.any() else 0.0,
                    "normal_max": float(nerr[clear].max(initial=0.0)),
                    "cos_i_min_at_clear": float(cos_i[clear].min(initial=1.0)),
                }
    return out


def part_d(device, surfaces: list[ref.Surf], data: dict) -> dict:
    """The same estimators on planted defects: each must trip, or my comparison proves nothing."""
    table = lens_table(*PLACEMENTS["origin"])
    source = (fg.SHADER_DIR / "sag.wgsl").read_text(encoding="utf-8")
    plants = {
        "EVENASPH gradient loses the factor 2": (
            "let f = shape.x + 2.0 * q * dpoly_s(a0, a1, s);\n    return SagOut(shape.x * s / (1.0 + q) + poly_s",
            "let f = shape.x + q * dpoly_s(a0, a1, s);\n    return SagOut(shape.x * s / (1.0 + q) + poly_s",
            "AL100200G_s1",
            "uniform",
        ),
        "conic root without the rim allowance": ("if (q2 < -shape.w) {", "if (q2 < 0.0) {", "45-940_s1", "rim"),
        "cone term dropped from the gradient": ("cone = b0.x / r;", "cone = 0.0;", "AX2510-A_s2", "uniform"),
        "rod sag: q + 1 becomes q + 1.00001": (
            "let zy = shape.x * s / (1.0 + q) + poly_s(a0, a1, s);",
            "let zy = shape.x * s / (1.00001 + q) + poly_s(a0, a1, s);",
            "45-940_s1",
            "uniform",
        ),
    }
    out = {}
    for name, (old, new, surf_name, key) in plants.items():
        if old not in source:
            raise ValueError(name)
        probe = fg.SagProbe(device, table, sources={"sag": source.replace(old, new)})
        one = [s for s in surfaces if s.name == surf_name]
        result = part_a(probe, table, one, {k: v for k, v in data.items() if k.startswith(surf_name + "/")})
        out[name] = result[surf_name][key]
    return out


def mp_recheck(surfaces: list[ref.Surf]) -> dict:
    """The own-numpy formula of parts B and C against the 40-digit one, at the rim where it is hardest."""
    out = {}
    rng = np.random.default_rng(79)
    for surf in surfaces:
        xy = points_global(surf, rng, 2000, 4000)
        z, gx, gy = sag_np(surf, xy[:, 0], xy[:, 1])
        res = ref.evaluate(surf, xy)
        ok = res["valid"] & np.isfinite(z)
        zerr = np.abs(z - res["z"])[ok]
        rel = np.abs(np.hypot(gx, gy) - np.hypot(res["gx"], res["gy"]))[ok] / np.maximum(
            np.hypot(res["gx"], res["gy"])[ok], 1.0
        )
        nerr = angle(normal_np(gx, gy)[ok], normal_np(res["gx"], res["gy"])[ok])
        out[surf.name] = {
            "z": float(zerr.max(initial=0.0)),
            "slope_rel": float(rel.max(initial=0.0)),
            "normal": float(nerr.max(initial=0.0)),
        }
    return out


def part_r(device, surfaces: list[ref.Surf]) -> list[dict]:
    """The rod's rim, f32 ulp by ulp in the local frame, against 40 digits: where does each limit go?"""
    table = lens_table(*PLACEMENTS["origin"])
    probe = fg.SagProbe(device, table)
    rod = next(s for s in surfaces if s.name == "45-940_s1")
    index = table.index("45-940.zmx:S1")
    ys = [np.float32(1.5)]
    for _ in range(4000):
        ys.append(np.nextafter(ys[-1], np.float32(0.0)))
    picks = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048, 4000]
    y = np.array([float(ys[i]) for i in picks])
    pts = np.column_stack((np.zeros_like(y), y))
    res = ref.evaluate(rod, pts)
    got = probe.sag(index, np.column_stack((pts, np.zeros(len(y)))), local=True).astype(np.float64)
    normal = angle(got[:, 4:7], normal_np(res["gx"], res["gy"]))
    rows = []
    for j, i in enumerate(picks):
        rows.append(
            {
                "ulps_inside": i,
                "gap_mm": 1.5 - float(y[j]),
                "true_abs_g": float(res["gy"][j]),
                "flag": float(got[j, 7]),
                "z_err_mm": abs(float(got[j, 0]) - float(res["z"][j])),
                "slope_err": abs(float(got[j, 2]) - float(res["gy"][j])),
                "normal_err_rad": float(normal[j]),
            }
        )
    return rows


def part_s(device, surfaces: list[ref.Surf], seeds: int, n: int) -> dict:
    """AC-27's 100k uniform points, same input, seed after seed: is 3.7e-5 rad (1.5 x one sample's maximum) a bound?"""
    out: dict = {}
    for place in ("+500 tilted", "-500 tilted", "+100 tilted"):
        position, axis = PLACEMENTS[place]
        table = lens_table(position, axis)
        probe = fg.SagProbe(device, table)
        rows = []
        for seed in range(seeds):
            rng = np.random.default_rng(1000 + seed)
            worst_n, worst_z, worst_g = 0.0, 0.0, 0.0
            for surf in surfaces:
                if not surf.name.startswith("45-940"):
                    continue
                file_name, tag = LABEL[surf.name]
                index = table.index(f"{file_name}:{tag}")
                row = table.rows[index]
                xy = np.column_stack(
                    (rng.uniform(-surf.semi_x, surf.semi_x, n), rng.uniform(-surf.semi_y, surf.semi_y, n))
                )
                z0, _, _ = sag_np(surf, xy[:, 0], xy[:, 1])
                local = np.column_stack((xy, z0))
                g32 = (row.origin + local @ row.rotation.T).astype(np.float32)
                exact = (g32.astype(np.float64) - row.origin) @ row.rotation
                z1, gx1, gy1 = sag_np(surf, exact[:, 0], exact[:, 1])
                got = probe.sag(index, g32).astype(np.float64)
                both = np.isfinite(z1) & (got[:, 7] > 0.0)
                worst_n = max(worst_n, float(angle(got[:, 4:7], normal_np(gx1, gy1))[both].max()))
                worst_z = max(worst_z, float(np.abs(got[:, 0] - z1)[both].max()))
                finite = both & (got[:, 7] == 1.0)
                with np.errstate(invalid="ignore"):
                    worst_g = max(worst_g, float(np.abs(got[:, 2] - gy1)[finite].max()))
            rows.append({"seed": seed, "normal_max_rad": worst_n, "z_max_mm": worst_z, "slope_max": worst_g})
        values = np.array([r["normal_max_rad"] for r in rows])
        out[place] = {
            "seeds": seeds,
            "n_per_surface": n,
            "normal_max_each_seed": values.tolist(),
            "seeds_over_3.7e-5": int(np.count_nonzero(values > NORMAL_PROPOSED)),
            "z_max_each_seed": [r["z_max_mm"] for r in rows],
            "seeds_z_over_1e-4": int(sum(r["z_max_mm"] > Z_LIMIT for r in rows)),
        }
    return out


def part_f(device, surfaces: list[ref.Surf], n: int) -> dict:
    """E9's sag rows: the same shader in f64, 53-bit inputs (f32 inputs have exact squares in f64 and would hide
    rounding).

    Also the sag evaluations of the root taken, for rays aimed up to 60 degrees off axis, 1 to 1000 mm away.
    """
    table = lens_table(*PLACEMENTS["origin"])
    probe = fg.SagProbe(device, table, real="f64")
    out: dict = {}
    rng = np.random.default_rng(80)
    for surf in surfaces:
        if float(surf.curv) == 0.0 and surf.kind == "STANDARD":
            continue
        file_name, tag = LABEL[surf.name]
        index = table.index(f"{file_name}:{tag}")
        row = table.rows[index]
        xy = points_global(surf, rng, n, n // 2)
        res = ref.evaluate(surf, xy)
        got = probe.sag(index, np.column_stack((xy, np.zeros(len(xy)))), local=True)
        both = res["valid"] & (got[:, 7] > 0.0)
        z = np.abs(got[:, 0] - res["z"])[both]
        nrm = angle(got[:, 4:7], normal_np(res["gx"], res["gy"]))[both]
        z0 = res["z"].copy()
        keep = res["valid"]
        m = int(np.count_nonzero(keep))
        tilt = math.radians(60.0) * np.sqrt(rng.uniform(0, 1, m))
        psi = rng.uniform(0, 2 * math.pi, m)
        side = rng.choice((-1.0, 1.0), m)
        d_l = np.column_stack((np.sin(tilt) * np.cos(psi), np.sin(tilt) * np.sin(psi), side * np.cos(tilt)))
        dist = 10.0 ** rng.uniform(0.0, 3.0, m)
        p_l = np.column_stack((xy[keep], z0[keep])) - dist[:, None] * d_l
        hits = probe.hit(index, row.origin + p_l @ row.rotation.T, d_l @ row.rotation.T)
        out[surf.name] = {
            "z_max_vs_mp": float(z.max(initial=0.0)),
            "normal_max_vs_mp": float(nrm.max(initial=0.0)),
            "only_ref": int(np.count_nonzero(res["valid"] & ~(got[:, 7] > 0.0))),
            "evals_taken_max": int(hits[hits[:, 7] > 0.0, 9].max(initial=0)),
            "hits_lost": int(np.count_nonzero(~(hits[:, 7] > 0.0))),
        }
    return out


def main() -> None:
    """Each part stays under 20 s so it needs no CPU slot: E2 holds them for hours (verifier brief)."""
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    surfaces = ref.all_surfaces()
    data = dict(np.load(OUT / "e5_ref.npz"))
    report: dict = {}
    if part in ("mp", "all"):
        report["mp_vs_numpy"] = mp_recheck(surfaces)
        print("own numpy vs mp:", json.dumps(report["mp_vs_numpy"]))
    if part != "mp":
        with common.gpu_exclusive():
            device = fg.acquire_device(required_features=["shader-f64"] if part == "F" else ())
            table = lens_table(*PLACEMENTS["origin"])
            report["rows_vs_my_parse"] = check_rows(table, surfaces)
            if part in ("A", "all"):
                report["A_local"] = part_a(fg.SagProbe(device, table), table, surfaces, data)
            if part in ("B", "all"):
                report["B_global"] = part_b(device, surfaces, 60_000, 30_000)
            if part in ("C", "all"):
                report["C_newton"] = part_c(device, surfaces, 12_000)
            if part in ("D", "all"):
                report["D_planted"] = part_d(device, surfaces, data)
            if part == "F":
                report["F_f64"] = part_f(device, surfaces, 6000)
            if part == "R":
                report["R_rim"] = part_r(device, surfaces)
            if part == "S":
                report["S_seeds"] = part_s(device, surfaces, 12, 100_000)
    (OUT / f"e5_gpu_{part}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    if "rows_vs_my_parse" in report:
        print("rows vs my parse:", report["rows_vs_my_parse"])
    if "A_local" in report:
        print("A. local probe, mp reference")
        for name, row in report["A_local"].items():
            for key, entry in row.items():
                print(
                    f"{name:14s} {key:12s} n={entry['n']:6d} inRef={entry['n_valid_ref']:6d} inGpu={entry['n_inside_gpu']:6d} "  # noqa: E501
                    f"onlyR={entry['only_ref']:3d} onlyG={entry['only_gpu']:3d} nan={entry['nan_or_inf_in_output']:3d} "
                    f"flag2={entry['flag2']:3d} z={entry['z_max']:.2e} g={entry['slope_max']:.2e} "
                    f"over={entry['slope_over_1e-4']:5d} gmin={entry['abs_g_min_at_fail']} n={entry['normal_max_rad']:.2e} "  # noqa: E501
                    f"over3.7={entry['normal_over_3.7e-5']:4d} at={entry.get('normal_worst_at')}"
                )
    if "B_global" in report:
        print("B. global probe, by |g| band: same input / end to end")
        for place, rows in report["B_global"].items():
            for name, row in rows.items():
                print(
                    f"{place:13s} {name:14s} z_same={row['z_same_max']:.2e} z_e2e={row['z_e2e_max']:.2e} "
                    f"n_same={row['normal_same_max']:.2e} n_e2e={row['normal_e2e_max']:.2e} "
                    f"gminSameOver={row['g_min_slope_same_over']} gminE2eOver={row['g_min_slope_e2e_over']} "
                    f"gminZe2e={row['g_min_z_e2e_over']} lostInside={row['n_outside_gpu_but_inside_exact']}"
                )
                if name.startswith("45-940"):
                    for b in row["bands"]:
                        print(
                            f"      |g| {b['abs_g']} n={b['n']} z={b['z_same']:.1e}/{b['z_e2e']:.1e} "
                            f"g={b['slope_same']:.1e}/{b['slope_e2e']:.1e} n={b['normal_same']:.1e}/{b['normal_e2e']:.1e}"  # noqa: E501
                        )
    if "C_newton" in report:
        print("C. Newton")
        for place, rows in report["C_newton"].items():
            for name, row in rows.items():
                for theta, entry in row.items():
                    fields = " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in entry.items())
                    print(f"{place:12s} {name:14s} {theta:6s} {fields}")
    if "F_f64" in report:
        print("F. the shader in f64, 53-bit inputs, against 40 digits")
        for name, row in report["F_f64"].items():
            print(name, row)
    if "R_rim" in report:
        print("R. rod rim, local frame, against 40 digits")
        for row in report["R_rim"]:
            print(
                f"ulps {row['ulps_inside']:5d} gap {row['gap_mm']:.3e} |g| {row['true_abs_g']:10.3f} flag {row['flag']:.0f} "  # noqa: E501
                f"z {row['z_err_mm']:.2e} slope {row['slope_err']:.2e} normal {row['normal_err_rad']:.2e}"
            )
    if "S_seeds" in report:
        print("S. seed after seed")
        print(json.dumps(report["S_seeds"], indent=1))
    if "D_planted" in report:
        print("D. planted defects")
        for name, entry in report["D_planted"].items():
            print(name, {k: entry[k] for k in ("z_max", "slope_max", "only_ref", "normal_max_rad")})


if __name__ == "__main__":
    main()
