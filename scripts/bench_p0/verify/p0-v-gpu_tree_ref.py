"""Verifier p0-v-gpu, E9 reference: tree tracers with the plan's bench rules, f64 and 40 digits, no lane code.

Branching at splitters, glass sections (rim, medium mismatch, plan 161-163), the ideal lens (plan 198-199), absorbers.
Built on my ``p0-v-gpu_trace_ref.py``. Nothing here imports ``optray``, ``proto`` or the shaders; the scene's numbers
are
fed in as ``Bench`` rows by whoever calls this. The signature formula is the one the plan's shaders document, so events
can be matched by (root, signature), and it is exercised only as a key: a wrong key shows as unmatched events.

The self test (``uv run --with mpmath python scripts/bench_p0/verify/p0-v-gpu_tree_ref.py``) runs the two tree tracers
against each other on a bench with a splitter, a mirror, a lens with an asphere, a rod and a cone, and against the
sign rule of the preamble (f = 100 mm focuses at +100 mm), and shows that a planted Snell defect trips the comparison.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import mpmath as mp
import numpy as np

HERE = Path(__file__).resolve().parent


def _load_trace_ref():
    name = "p0_v_gpu_trace_ref"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE / "p0-v-gpu_trace_ref.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tr = _load_trace_ref()
Part = tr.Part

SIG_INIT = 2166136261
SIG_PRIME = 16777619
CODE_ESCAPE = 0xFFFFFFFC
CODE_RIM_NONE = 0xFFFFFFFF
V_THROUGH, V_REFLECT, V_ABSORB, V_STOPPED = 0, 1, 2, 3


@dataclass(frozen=True)
class Bench:
    """One surface of a bench. ``part`` holds the shape and pose; the rest is the plan's interaction data."""

    part: Part
    interaction: str  # refract, mirror, split, paraxial, absorb
    sec_neg: int = 0
    sec_pos: int = 0
    split_r: float = 0.0
    inv_f: float = 0.0
    bound_centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bound_radius: float = 0.0


def _sphere_exit_np(p: np.ndarray, d: np.ndarray, centre: np.ndarray, radius: float) -> np.ndarray:
    v = p - centre
    b = np.sum(v * d, axis=1)
    disc = b * b - (np.sum(v * v, axis=1) - radius * radius)
    out = np.zeros(len(p))
    ok = disc > 0.0
    out[ok] = np.maximum(-b[ok] + np.sqrt(disc[ok]), 0.0)
    return out


def _next_sig(sig: np.ndarray, code: int) -> np.ndarray:
    return ((sig ^ np.uint64(code)) * np.uint64(SIG_PRIME)) & np.uint64(0xFFFFFFFF)


def _unit_normal(part: Part, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Toward +z. From (-c x, -c y, q), not from the slopes: dividing by q and back loses the rim's digits."""
    c, k = float(part.curv), float(part.conic)
    if part.kind == "cyl":
        q = np.sqrt((1.0 - c * y) * (1.0 + c * y)) if k == 0.0 else np.sqrt(1.0 - (1.0 + k) * c * c * y * y)
        raw = np.column_stack((np.zeros_like(y), -c * y, q))
    elif part.kind == "conic":
        q = np.sqrt(1.0 - (1.0 + k) * c * c * (x * x + y * y))
        raw = np.column_stack((-c * x, -c * y, q))
    else:
        _, gx, gy = tr._np_sag_grad(part, x, y)
        raw = np.column_stack((-gx, -gy, np.ones_like(x)))
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


def tree_np(
    bench: list[Bench],
    origins: np.ndarray,
    directions: np.ndarray,
    max_depth: int = 32,
    min_power: float = 1e-6,
    t_eps: float = 1e-7,
    escape: float = 1000.0,
    mu_factor: float = 1.0,
) -> dict[str, np.ndarray]:
    """All branches of all rays, f64. One array per field, one element per event. ``mu_factor`` plants a Snell
    defect."""
    rots = [np.array(b.part.rot) for b in bench]
    verts = [np.array(b.part.vertex) for b in bench]
    p = origins.astype(np.float64).copy()
    d = directions.astype(np.float64).copy()
    count = len(p)
    state = {
        "n": np.ones(count),
        "opl": np.zeros(count),
        "root": np.arange(count, dtype=np.int64),
        "sig": np.full(count, SIG_INIT, dtype=np.uint64),
        "last": np.full(count, -1, dtype=np.int64),
        "sec": np.zeros(count, dtype=np.int64),
        "power": np.ones(count),
    }
    fields = ("root", "sig", "code", "depth", "pos", "dir", "opl", "power", "cos_i")
    out: dict[str, list[np.ndarray]] = {k: [] for k in fields}

    def event(idx, pos, opl, dirs, power, sig, code, depth, cos_i):
        out["root"].append(state["root"][idx])
        out["sig"].append(sig)
        out["code"].append(np.full(len(idx), code, dtype=np.uint64))
        out["depth"].append(np.full(len(idx), depth, dtype=np.int64))
        out["pos"].append(pos)
        out["dir"].append(dirs)
        out["opl"].append(opl)
        out["power"].append(power)
        out["cos_i"].append(cos_i)

    for depth in range(max_depth):
        if len(p) == 0:
            break
        m = len(p)
        best_t = np.full(m, np.inf)
        best_i = np.full(m, -1, dtype=np.int64)
        for i, b in enumerate(bench):
            near = np.arange(m)
            if (
                b.bound_radius > 0.0
            ):  # my own cull on the part's sphere, for speed; a wrong cull shows as unmatched events
                v = np.array(b.bound_centre) - p
                along = np.sum(v * d, axis=1)
                near = np.flatnonzero(np.sum(v * v, axis=1) - along * along <= b.bound_radius**2)
                if near.size == 0:
                    continue
            lp = (p[near] - verts[i]) @ rots[i]
            ld = d[near] @ rots[i]
            t1, t2 = tr._np_roots(b.part, lp, ld)
            is_last = state["last"][near] == i
            for t in (t1, t2):
                with np.errstate(invalid="ignore"):
                    hit = lp + np.nan_to_num(t)[:, None] * ld
                    ok = np.isfinite(t) & np.where(is_last, t > t_eps, t > -t_eps)
                    if b.part.extent[0] == "circ":
                        inside = hit[:, 0] ** 2 + hit[:, 1] ** 2 <= b.part.extent[1] ** 2
                    else:
                        inside = (np.abs(hit[:, 0]) <= b.part.extent[1]) & (np.abs(hit[:, 1]) <= b.part.extent[2])
                    better = ok & inside & (t < best_t[near])
                best_t[near[better]] = t[better]
                best_i[near[better]] = i
        child_p, child_d = [], []
        child_state: dict[str, list[np.ndarray]] = {k: [] for k in state}

        def spawn(
            idx,
            pos,
            dirs,
            n,
            opl,
            sig,
            last,
            sec,
            power,
            depth=depth,
            child_p=child_p,
            child_d=child_d,
            child_state=child_state,
            state=state,
        ):
            keep = power >= min_power
            keep = keep & (depth + 1 < max_depth)
            if not np.any(keep):
                return
            child_p.append(pos[keep])
            child_d.append(dirs[keep])
            child_state["n"].append(n[keep])
            child_state["opl"].append(opl[keep])
            child_state["root"].append(state["root"][idx][keep])
            child_state["sig"].append(sig[keep])
            child_state["last"].append(np.full(int(np.count_nonzero(keep)), last, dtype=np.int64))
            child_state["sec"].append(sec[keep])
            child_state["power"].append(power[keep])

        missed = np.flatnonzero(best_i < 0)
        if missed.size:
            glass = state["sec"][missed] != 0
            leave = missed[~glass]
            if leave.size:
                event(
                    leave,
                    p[leave] + escape * d[leave],
                    state["opl"][leave] + state["n"][leave] * escape,
                    d[leave],
                    state["power"][leave],
                    _next_sig(state["sig"][leave], CODE_ESCAPE),
                    CODE_ESCAPE,
                    depth,
                    np.full(leave.size, np.nan),
                )
            rim = missed[glass]
            if rim.size:
                t_end = np.zeros(rim.size)
                for j, index in enumerate(rim):
                    last = state["last"][index]
                    if last >= 0:
                        t_end[j] = _sphere_exit_np(
                            p[index : index + 1],
                            d[index : index + 1],
                            np.array(bench[last].bound_centre),
                            bench[last].bound_radius,
                        )[0]
                event(
                    rim,
                    p[rim] + t_end[:, None] * d[rim],
                    state["opl"][rim] + state["n"][rim] * t_end,
                    d[rim],
                    state["power"][rim],
                    _next_sig(state["sig"][rim], CODE_RIM_NONE),
                    CODE_RIM_NONE,
                    depth,
                    np.full(rim.size, np.nan),
                )
        for i in np.unique(best_i[best_i >= 0]):
            i = int(i)
            b = bench[i]
            idx = np.flatnonzero(best_i == i)
            t = best_t[idx]
            ds = d[idx]
            ld = ds @ rots[i]
            # the local hit from the local ray keeps the surface's own frame digits
            lq = ((p[idx] - verts[i]) @ rots[i]) + t[:, None] * ld
            nl = _unit_normal(b.part, lq[:, 0], lq[:, 1])
            nw = nl @ rots[i].T
            along = np.sum(ds * nw, axis=1)
            q = verts[i] + lq @ rots[i].T
            opl_hit = state["opl"][idx] + state["n"][idx] * t
            cos_i = np.abs(along)
            to_pos = along >= 0.0
            sec_arrive = np.where(to_pos, b.sec_neg, b.sec_pos)
            sec_leave = np.where(to_pos, b.sec_pos, b.sec_neg)
            n1 = np.where(to_pos, float(b.part.n_neg), float(b.part.n_pos))
            n2 = np.where(to_pos, float(b.part.n_pos), float(b.part.n_neg))
            sec = state["sec"][idx]
            sig = state["sig"][idx]
            power = state["power"][idx]
            wrong = sec_arrive != sec
            code_stop = (i << 2) | V_STOPPED
            if wrong.any():
                w = np.flatnonzero(wrong)
                t_end = t[w].copy()
                in_glass = sec[w] != 0
                for j in np.flatnonzero(in_glass):
                    one = idx[w[j]]
                    last = state["last"][one]
                    if last >= 0:
                        t_end[j] = _sphere_exit_np(
                            p[one : one + 1],
                            d[one : one + 1],
                            np.array(bench[last].bound_centre),
                            bench[last].bound_radius,
                        )[0]
                event(
                    idx[w],
                    p[idx[w]] + t_end[:, None] * d[idx[w]],
                    state["opl"][idx[w]] + state["n"][idx[w]] * t_end,
                    d[idx[w]],
                    power[w],
                    _next_sig(sig[w], code_stop),
                    code_stop,
                    depth,
                    cos_i[w],
                )
            go = np.flatnonzero(~wrong)
            if go.size == 0:
                continue
            kind = b.interaction
            code_t, code_r, code_a = (i << 2) | V_THROUGH, (i << 2) | V_REFLECT, (i << 2) | V_ABSORB
            if kind == "absorb":
                s = _next_sig(sig[go], code_a)
                event(idx[go], q[go], opl_hit[go], ds[go], power[go], s, code_a, depth, cos_i[go])
            elif kind == "mirror":
                r = ds[go] - 2.0 * along[go][:, None] * nw[go]
                s = _next_sig(sig[go], code_r)
                event(idx[go], q[go], opl_hit[go], r, power[go], s, code_r, depth, cos_i[go])
                spawn(idx[go], q[go], r, state["n"][idx[go]], opl_hit[go], s, i, sec[go], power[go])
            elif kind == "split":
                s = _next_sig(sig[go], code_t)
                pt = power[go] * (1.0 - b.split_r)
                event(idx[go], q[go], opl_hit[go], ds[go], pt, s, code_t, depth, cos_i[go])
                spawn(idx[go], q[go], ds[go], state["n"][idx[go]], opl_hit[go], s, i, sec[go], pt)
                r = ds[go] - 2.0 * along[go][:, None] * nw[go]
                s = _next_sig(sig[go], code_r)
                pr = power[go] * b.split_r
                event(idx[go], q[go], opl_hit[go], r, pr, s, code_r, depth, cos_i[go])
                spawn(idx[go], q[go], r, state["n"][idx[go]], opl_hit[go], s, i, sec[go], pr)
            elif kind == "paraxial":
                nn = state["n"][idx[go]]
                way = np.where(ld[go, 2] < 0.0, -1.0, 1.0)
                slope = ld[go, :2] / ld[go, 2:3] - lq[go, :2] * (way * b.inv_f / nn)[:, None]
                out_l = np.column_stack((slope, np.ones(go.size)))
                out_l = way[:, None] * out_l / np.linalg.norm(out_l, axis=1, keepdims=True)
                r = out_l @ rots[i].T
                opl_out = opl_hit[go] - 0.5 * b.inv_f * (lq[go, 0] ** 2 + lq[go, 1] ** 2)
                s = _next_sig(sig[go], code_t)
                event(idx[go], q[go], opl_out, r, power[go], s, code_t, depth, cos_i[go])
                spawn(idx[go], q[go], r, nn, opl_out, s, i, sec_leave[go], power[go])
            elif float(b.part.n_neg) == float(b.part.n_pos):
                s = _next_sig(sig[go], code_t)
                event(idx[go], q[go], opl_hit[go], ds[go], power[go], s, code_t, depth, cos_i[go])
                spawn(idx[go], q[go], ds[go], state["n"][idx[go]], opl_hit[go], s, i, sec_leave[go], power[go])
            else:
                mu = mu_factor * n1[go] / n2[go]
                nf = np.where(along[go][:, None] >= 0.0, nw[go], -nw[go])
                ci = cos_i[go]
                arg = 1.0 - mu * mu * (1.0 - ci * ci)
                tir = arg < 0.0
                ct = np.sqrt(np.maximum(arg, 0.0))
                refr = mu[:, None] * ds[go] + (ct - mu * ci)[:, None] * nf
                refr /= np.linalg.norm(refr, axis=1, keepdims=True)
                refl = ds[go] - 2.0 * along[go][:, None] * nw[go]
                ok = ~tir
                if ok.any():
                    g = go[ok]
                    s = _next_sig(sig[g], code_t)
                    event(idx[g], q[g], opl_hit[g], refr[ok], power[g], s, code_t, depth, cos_i[g])
                    spawn(idx[g], q[g], refr[ok], n2[g], opl_hit[g], s, i, sec_leave[g], power[g])
                if tir.any():
                    g = go[tir]
                    s = _next_sig(sig[g], code_r)
                    event(idx[g], q[g], opl_hit[g], refl[tir], power[g], s, code_r, depth, cos_i[g])
                    spawn(idx[g], q[g], refl[tir], state["n"][idx[g]], opl_hit[g], s, i, sec[g], power[g])
        if not child_p:
            break
        p = np.concatenate(child_p)
        d = np.concatenate(child_d)
        state = {k: np.concatenate(v) for k, v in child_state.items()}
    return {k: np.concatenate(v) if v else np.zeros((0, 3) if k in ("pos", "dir") else 0) for k, v in out.items()}


def _mp_newton_even(part: Part, lp: tuple, ld: tuple) -> list[mp.mpf]:
    """Asphere roots by Newton at 40 digits from the base-conic seeds (the 128-bin scan is the cross-check)."""
    c, k = mp.mpf(part.curv), mp.mpf(part.conic)
    ox, oy, oz = lp
    dx, dy, dz = ld
    a = c * (dx * dx + dy * dy + (1 + k) * dz * dz)
    b = c * (ox * dx + oy * dy + (1 + k) * oz * dz) - dz
    cc = c * (ox * ox + oy * oy + (1 + k) * oz * oz) - 2 * oz
    out = []
    for seed in tr._quad_roots(a, b, cc):
        t = seed
        for _ in range(60):
            x, y, z = ox + t * dx, oy + t * dy, oz + t * dz
            s, gx, gy = tr._mp_sag_grad(part, x, y)
            if isinstance(s, mp.mpc):
                t = None
                break
            f = z - s
            df = dz - gx * dx - gy * dy
            if df == 0:
                t = None
                break
            step = f / df
            t -= step
            if abs(step) < mp.mpf("1e-34"):
                break
        if t is not None:
            out.append(t)
    return out


def _mp_sphere_exit(p: tuple, d: tuple, b: Bench) -> mp.mpf:
    v = [p[j] - mp.mpf(b.bound_centre[j]) for j in range(3)]
    dot = sum(v[j] * d[j] for j in range(3))
    disc = dot * dot - (sum(x * x for x in v) - mp.mpf(b.bound_radius) ** 2)
    if disc <= 0:
        return mp.mpf(0)
    return max(-dot + mp.sqrt(disc), mp.mpf(0))


def tree_mp(
    bench: list[Bench],
    origin: tuple,
    direction: tuple,
    root: int = 0,
    max_depth: int = 32,
    min_power: float = 1e-6,
    t_eps: str = "1e-7",
    escape: str = "1000",
) -> list[dict]:
    """One root, all branches, at 40 digits. ``origin`` and ``direction`` are taken exact; the direction is
    normalised."""
    teps = mp.mpf(t_eps)
    norm = mp.sqrt(sum(mp.mpf(v) ** 2 for v in direction))
    d0 = tuple(mp.mpf(v) / norm for v in direction)
    p0 = tuple(mp.mpf(v) for v in origin)
    events: list[dict] = []
    stack = [(p0, d0, mp.mpf(1), mp.mpf(0), SIG_INIT, -1, 0, 0, 1.0)]

    def sig_next(sig: int, code: int) -> int:
        return ((sig ^ code) * SIG_PRIME) & 0xFFFFFFFF

    def record(pos, opl, dirs, sig, code, depth, cos_i, power):
        events.append(
            {
                "root": root,
                "sig": sig,
                "code": code,
                "depth": depth,
                "pos": tuple(float(v) for v in pos),
                "dir": tuple(float(v) for v in dirs),
                "opl": float(opl),
                "pos_mp": pos,
                "dir_mp": dirs,
                "opl_mp": opl,
                "cos_i": None if cos_i is None else float(cos_i),
                "power": power,
            }
        )

    while stack:
        p, d, n, opl, sig, last, sec, depth, power = stack.pop()
        best = None
        for i, b in enumerate(bench):
            lp, ld = tr._to_local(b.part, p, d)
            roots = _mp_newton_even(b.part, lp, ld) if b.part.kind == "even" else tr._mp_roots(b.part, lp, ld)
            for t in roots:
                limit = teps if i == last else -teps
                if t <= limit:
                    continue
                x, y = lp[0] + t * ld[0], lp[1] + t * ld[1]
                if not tr._inside(b.part, x, y):
                    continue
                if best is None or t < best[0]:
                    best = (t, i, lp, ld)
        if best is None:
            if sec == 0:
                esc = mp.mpf(escape)
                end = tuple(p[j] + esc * d[j] for j in range(3))
                record(end, opl + n * esc, d, sig_next(sig, CODE_ESCAPE), CODE_ESCAPE, depth, None, power)
            else:
                t_end = _mp_sphere_exit(p, d, bench[last]) if last >= 0 else mp.mpf(0)
                end = tuple(p[j] + t_end * d[j] for j in range(3))
                record(end, opl + n * t_end, d, sig_next(sig, CODE_RIM_NONE), CODE_RIM_NONE, depth, None, power)
            continue
        t, i, lp, ld = best
        b = bench[i]
        lq = tuple(lp[j] + t * ld[j] for j in range(3))
        _, gx, gy = tr._mp_sag_grad(b.part, lq[0], lq[1])
        scale = mp.sqrt(1 + gx * gx + gy * gy)
        nl = (-gx / scale, -gy / scale, 1 / scale)
        nw = tr._to_world_vec(b.part, nl)
        world = tr._to_world_vec(b.part, lq)
        q = tuple(mp.mpf(b.part.vertex[r]) + world[r] for r in range(3))
        along = sum(d[j] * nw[j] for j in range(3))
        cos_i = abs(along)
        opl_hit = opl + n * t
        to_pos = along >= 0
        sec_arrive = b.sec_neg if to_pos else b.sec_pos
        sec_leave = b.sec_pos if to_pos else b.sec_neg
        n_neg, n_pos = mp.mpf(b.part.n_neg), mp.mpf(b.part.n_pos)
        n1, n2 = (n_neg, n_pos) if to_pos else (n_pos, n_neg)
        code_t, code_r, code_a, code_s = (
            (i << 2) | V_THROUGH,
            (i << 2) | V_REFLECT,
            (i << 2) | V_ABSORB,
            (i << 2) | V_STOPPED,
        )
        if sec_arrive != sec:
            t_end = t
            if sec != 0 and last >= 0:
                t_end = _mp_sphere_exit(p, d, bench[last])
            end = tuple(p[j] + t_end * d[j] for j in range(3))
            record(end, opl + n * t_end, d, sig_next(sig, code_s), code_s, depth, cos_i, power)
            continue

        def spawn(pos, dirs, nn, path, s, lastx, section, pw, depth=depth):
            if pw >= min_power and depth + 1 < max_depth:
                stack.append((pos, dirs, nn, path, s, lastx, section, depth + 1, pw))

        reflected = tuple(d[j] - 2 * along * nw[j] for j in range(3))
        if b.interaction == "absorb":
            record(q, opl_hit, d, sig_next(sig, code_a), code_a, depth, cos_i, power)
        elif b.interaction == "mirror":
            s = sig_next(sig, code_r)
            record(q, opl_hit, reflected, s, code_r, depth, cos_i, power)
            spawn(q, reflected, n, opl_hit, s, i, sec, power)
        elif b.interaction == "split":
            s = sig_next(sig, code_t)
            record(q, opl_hit, d, s, code_t, depth, cos_i, power * (1.0 - b.split_r))
            spawn(q, d, n, opl_hit, s, i, sec, power * (1.0 - b.split_r))
            s = sig_next(sig, code_r)
            record(q, opl_hit, reflected, s, code_r, depth, cos_i, power * b.split_r)
            spawn(q, reflected, n, opl_hit, s, i, sec, power * b.split_r)
        elif b.interaction == "paraxial":
            way = -1 if ld[2] < 0 else 1
            inv_f = mp.mpf(b.inv_f)
            sx = ld[0] / ld[2] - lq[0] * way * inv_f / n
            sy = ld[1] / ld[2] - lq[1] * way * inv_f / n
            scale2 = way / mp.sqrt(sx * sx + sy * sy + 1)
            out_w = tr._to_world_vec(b.part, (sx * scale2, sy * scale2, scale2))
            path = opl_hit - inv_f * (lq[0] ** 2 + lq[1] ** 2) / 2
            s = sig_next(sig, code_t)
            record(q, path, out_w, s, code_t, depth, cos_i, power)
            spawn(q, out_w, n, path, s, i, sec_leave, power)
        else:
            if n1 == n2:
                s = sig_next(sig, code_t)
                record(q, opl_hit, d, s, code_t, depth, cos_i, power)
                spawn(q, d, n, opl_hit, s, i, sec_leave, power)
                continue
            nf = nw if to_pos else tuple(-v for v in nw)
            out_w = tr._refract(d, nf, n1 / n2)
            if out_w is None:
                s = sig_next(sig, code_r)
                record(q, opl_hit, reflected, s, code_r, depth, cos_i, power)
                spawn(q, reflected, n, opl_hit, s, i, sec, power)
            else:
                s = sig_next(sig, code_t)
                record(q, opl_hit, out_w, s, code_t, depth, cos_i, power)
                spawn(q, out_w, n2, opl_hit, s, i, sec_leave, power)
    return events


def demo_like() -> list[Bench]:
    """A bench of my own with every interaction: ideal lens, splitter, asphere lens, cone, rod, mirror, detector."""
    r45 = tr.rot_y(45.0)
    return [
        Bench(Part("lens", "plane", vertex=(0.0, 0.0, -40.0), extent=("circ", 20.0)), "paraxial", inv_f=1.0 / 800.0),
        Bench(Part("bs", "plane", rot=r45, vertex=(0.0, 0.0, 0.0), extent=("circ", 25.0)), "split", split_r=0.3),
        Bench(
            Part(
                "a1",
                "even",
                curv="9.625146704175739643E-03",
                conic="-1",
                coef=("0", "4.7161598299657301e-08", "6.9611893658457779e-13"),
                vertex=(0.0, 0.0, 30.0),
                n_neg="1",
                n_pos="1.5168",
                extent=("circ", 50.0),
            ),
            "refract",
            sec_pos=1,
            bound_centre=(0.0, 0.0, 40.0),
            bound_radius=60.0,
        ),
        Bench(
            Part("a2", "plane", vertex=(0.0, 0.0, 49.0), n_neg="1.5168", n_pos="1", extent=("circ", 41.0)),
            "refract",
            sec_neg=1,
            bound_centre=(0.0, 0.0, 40.0),
            bound_radius=60.0,
        ),
        Bench(
            Part(
                "r1",
                "cyl",
                curv="0.6666666666666666297",
                vertex=(0.0, 0.0, 80.0),
                n_neg="1",
                n_pos="1.5168",
                extent=("rect", 5.0, 1.5),
            ),
            "refract",
            sec_pos=2,
            bound_centre=(0.0, 0.0, 81.5),
            bound_radius=6.0,
        ),
        Bench(
            Part(
                "r2",
                "cyl",
                curv="-0.6666666666666666297",
                vertex=(0.0, 0.0, 83.0),
                n_neg="1.5168",
                n_pos="1",
                extent=("rect", 5.0, 1.5),
            ),
            "refract",
            sec_neg=2,
            bound_centre=(0.0, 0.0, 81.5),
            bound_radius=6.0,
        ),
        Bench(
            Part(
                "c1",
                "cone",
                coef=("-0.1763269807085",),
                vertex=(-40.0, 0.0, 0.0),
                rot=tr.rot_y(-90.0),
                n_neg="1",
                n_pos="1.4585",
                extent=("circ", 12.7),
            ),
            "refract",
            sec_pos=3,
            bound_centre=(-41.0, 0.0, 0.0),
            bound_radius=14.0,
        ),
        Bench(
            Part(
                "c2",
                "plane",
                vertex=(-47.0, 0.0, 0.0),
                rot=tr.rot_y(-90.0),
                n_neg="1.4585",
                n_pos="1",
                extent=("circ", 12.7),
            ),
            "refract",
            sec_neg=3,
            bound_centre=(-41.0, 0.0, 0.0),
            bound_radius=14.0,
        ),
        Bench(Part("m", "plane", vertex=(0.0, 0.0, 300.0), rot=tr.rot_y(10.0), extent=("circ", 60.0)), "mirror"),
        Bench(
            Part("d", "plane", vertex=(-200.0, 0.0, 0.0), rot=tr.rot_y(-90.0), extent=("rect", 200.0, 200.0)), "absorb"
        ),
    ]


def self_test() -> int:
    bench = demo_like()
    rng = np.random.default_rng(11)
    n = 40
    origins = np.column_stack((rng.uniform(-14, 14, n), rng.uniform(-14, 14, n), np.full(n, -80.0)))
    dirs = np.column_stack((rng.uniform(-0.02, 0.02, n), rng.uniform(-0.02, 0.02, n), np.ones(n)))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    def compare(batch: dict[str, np.ndarray]) -> tuple[int, int, float, float]:
        key = {(int(r), int(s)): j for j, (r, s) in enumerate(zip(batch["root"], batch["sig"], strict=True))}
        worst_pos, worst_opl, missing, total = 0.0, 0.0, 0, 0
        for root in range(n):
            for hop in tree_mp(bench, tuple(origins[root]), tuple(dirs[root]), root=root):
                total += 1
                j = key.get((hop["root"], hop["sig"]))
                if j is None:
                    missing += 1
                    continue
                if hop["code"] == CODE_ESCAPE:
                    continue
                worst_pos = max(worst_pos, float(np.linalg.norm(batch["pos"][j] - np.array(hop["pos"]))))
                worst_opl = max(worst_opl, abs(float(batch["opl"][j]) - hop["opl"]))
        return total, missing, worst_pos, worst_opl

    good = tree_np(bench, origins, dirs)
    total, missing, worst_pos, worst_opl = compare(good)
    print(
        f"f64 tree vs 40-digit tree: events {total}, unmatched {missing}, position {worst_pos:.2e}, OPL {worst_opl:.2e} mm"  # noqa: E501
    )
    fails = int(missing != 0) + int(worst_pos > 1e-10) + int(worst_opl > 1e-10)

    planted = tree_np(bench, origins, dirs, mu_factor=1.0 + 1e-9)
    _, missing_p, pos_p, opl_p = compare(planted)
    print(f"planted Snell ratio x (1 + 1e-9): unmatched {missing_p}, position {pos_p:.2e}, OPL {opl_p:.2e} mm")
    fails += int(pos_p <= 1e-9)

    # the sign rule of the preamble: a converging f = 100 mm lens focuses at +100 mm along the propagation, both ways
    for way in (1.0, -1.0):
        lens = [
            Bench(Part("l", "plane", extent=("circ", 20.0)), "paraxial", inv_f=0.01),
            Bench(Part("d", "plane", vertex=(0.0, 0.0, way * 100.0), extent=("rect", 40.0, 40.0)), "absorb"),
        ]
        hops = tree_mp(lens, (5.0, 0.0, -way * 50.0), (0.0, 0.0, way))
        focus = hops[-1]["pos"][0]
        print(f"sign test, way {way:+.0f}: x at +100 mm = {focus:.2e}")
        fails += int(abs(focus) > 1e-15)  # 0.01 is not exact in binary: 5 x 100 x (0.01 - 1/100) = 1e-16
    print("tree self test failures:", fails)
    return fails


if __name__ == "__main__":
    raise SystemExit(self_test())
