"""Verifier p0-v-gpu, E9 reference: own non-sequential f64 and mpmath ray tracers, written before reading the lane's
code.

Plan row E9 (line 413) and lines 174-176. Nothing here imports ``optray``, ``proto`` or the shaders. Two tracers share
only the scene description, and each is the other's cross-check:

- ``trace_mp``: one ray at 40 digits. Closed-form roots for planes, conics, cylinders and cones; bracket and Illinois
  for aspheres. The vector Snell law is written out, with the sign checked by the self test.
- ``trace_np``: numpy f64 batch, the same physics, so that many rays can be compared.

Re-run the self tests: ``uv run --with mpmath python scripts/bench_p0/verify/p0-v-gpu_trace_ref.py``.
The self tests include planted defects (swapped Snell ratio, wrong sign, wrong root) that must trip.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mpmath as mp
import numpy as np

mp.mp.dps = 40


@dataclass(frozen=True)
class Part:
    """A surface placed in the world.

    ``kind``: plane, conic, cyl (conic in y only), even (conic + even polynomial), cone (odd term 1 only).
    ``coef``: even: alpha_i for r^(2 i), i = 1.. ; cone: (beta_1,).
    ``rot`` is the 3x3 local-to-world rotation, rows then columns, ``vertex`` the world position of the local origin.
    ``n_neg``, ``n_pos``: index on the local -z and +z side. ``mode``: refract, mirror or split (reflect + transmit).
    ``extent``: (``circ``, r) or (``rect``, hx, hy), in local x, y around the vertex.
    """

    name: str
    kind: str
    curv: str = "0"
    conic: str = "0"
    coef: tuple[str, ...] = ()
    rot: tuple[tuple[float, ...], ...] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    vertex: tuple[float, float, float] = (0.0, 0.0, 0.0)
    n_neg: str = "1"
    n_pos: str = "1"
    mode: str = "refract"
    extent: tuple = ("circ", 12.7)
    tags: dict = field(default_factory=dict, hash=False, compare=False)


def rot_x(deg: float) -> tuple[tuple[float, ...], ...]:
    a = np.deg2rad(deg)
    return ((1.0, 0.0, 0.0), (0.0, float(np.cos(a)), float(-np.sin(a))), (0.0, float(np.sin(a)), float(np.cos(a))))


def rot_y(deg: float) -> tuple[tuple[float, ...], ...]:
    a = np.deg2rad(deg)
    return ((float(np.cos(a)), 0.0, float(np.sin(a))), (0.0, 1.0, 0.0), (float(-np.sin(a)), 0.0, float(np.cos(a))))


# ---------------------------------------------------------------------------------------------------------------------
# mpmath tracer
# ---------------------------------------------------------------------------------------------------------------------


def _mp_sag_grad(part: Part, x: mp.mpf, y: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    c, k = mp.mpf(part.curv), mp.mpf(part.conic)
    if part.kind == "plane":
        return mp.mpf(0), mp.mpf(0), mp.mpf(0)
    if part.kind == "cyl":
        root = mp.sqrt(1 - (1 + k) * c * c * y * y)
        return c * y * y / (1 + root), mp.mpf(0), c * y / root
    rho2 = x * x + y * y
    if part.kind == "cone":
        beta = mp.mpf(part.coef[0])
        rho = mp.sqrt(rho2)
        if rho == 0:
            return mp.mpf(0), mp.mpf(0), mp.mpf(0)
        return beta * rho, beta * x / rho, beta * y / rho
    root = mp.sqrt(1 - (1 + k) * c * c * rho2)
    z = c * rho2 / (1 + root)
    over = c / root
    if part.kind == "even":
        for i, value in enumerate(part.coef, start=1):
            v = mp.mpf(value)
            z += v * rho2**i
            over += 2 * i * v * rho2 ** (i - 1)
    return z, over * x, over * y


def _inside(part: Part, x: mp.mpf, y: mp.mpf) -> bool:
    if part.extent[0] == "circ":
        return x * x + y * y <= mp.mpf(part.extent[1]) ** 2
    return abs(x) <= mp.mpf(part.extent[1]) and abs(y) <= mp.mpf(part.extent[2])


def _to_local(part: Part, p: tuple, d: tuple) -> tuple[tuple, tuple]:
    rel = [p[i] - mp.mpf(part.vertex[i]) for i in range(3)]
    lp = tuple(sum(mp.mpf(part.rot[r][i]) * rel[r] for r in range(3)) for i in range(3))
    ld = tuple(sum(mp.mpf(part.rot[r][i]) * d[r] for r in range(3)) for i in range(3))
    return lp, ld


def _to_world_vec(part: Part, v: tuple) -> tuple:
    return tuple(sum(mp.mpf(part.rot[r][i]) * v[i] for i in range(3)) for r in range(3))


def _quad_roots(a: mp.mpf, b: mp.mpf, c: mp.mpf) -> list[mp.mpf]:
    """Real roots of a t^2 + 2 b t + c = 0, the form that loses no digits to cancellation."""
    if a == 0:
        return [] if b == 0 else [-c / (2 * b)]
    disc = b * b - a * c
    if disc < 0:
        return []
    root = mp.sqrt(disc)
    q = -(b + mp.sign(b) * root) if b != 0 else root
    return [q / a] + ([c / q] if q != 0 else [])


def _mp_roots(part: Part, lp: tuple, ld: tuple) -> list[mp.mpf]:
    ox, oy, oz = lp
    dx, dy, dz = ld
    c, k = mp.mpf(part.curv), mp.mpf(part.conic)
    if part.kind == "plane" or (part.kind == "conic" and c == 0):
        return [-oz / dz] if dz != 0 else []
    if part.kind in ("conic", "cyl"):
        ex = 0 if part.kind == "cyl" else 1
        a = c * (ex * dx * dx + dy * dy + (1 + k) * dz * dz)
        b = c * (ex * ox * dx + oy * dy + (1 + k) * oz * dz) - dz
        cc = c * (ex * ox * ox + oy * oy + (1 + k) * oz * oz) - 2 * oz
        roots = _quad_roots(a, b, cc)
        return [t for t in roots if (1 + k) * c * (oz + t * dz) <= 1]
    if part.kind == "cone":
        beta = mp.mpf(part.coef[0])
        a = dz * dz - beta * beta * (dx * dx + dy * dy)
        b = oz * dz - beta * beta * (ox * dx + oy * dy)
        cc = oz * oz - beta * beta * (ox * ox + oy * oy)
        return [t for t in _quad_roots(a, b, cc) if (oz + t * dz) * beta >= 0]
    if part.kind == "even":
        return _mp_scan_roots(part, lp, ld)
    raise NotImplementedError(part.kind)


def _slab_range(part: Part, lp: tuple, ld: tuple, zmin: mp.mpf, zmax: mp.mpf) -> tuple[mp.mpf, mp.mpf] | None:
    if part.extent[0] == "circ":
        hx = hy = mp.mpf(part.extent[1])
    else:
        hx, hy = mp.mpf(part.extent[1]), mp.mpf(part.extent[2])
    lo, hi = -mp.inf, mp.inf
    for o, d, a, b in ((lp[0], ld[0], -hx, hx), (lp[1], ld[1], -hy, hy), (lp[2], ld[2], zmin, zmax)):
        if d == 0:
            if o < a or o > b:
                return None
            continue
        t1, t2 = (a - o) / d, (b - o) / d
        lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
    return (lo, hi) if lo <= hi else None


def _mp_scan_roots(part: Part, lp: tuple, ld: tuple) -> list[mp.mpf]:
    """All roots of an asphere on the bounding box of its extent: f64 scan for brackets, then Illinois at 40 digits."""
    if part.extent[0] == "circ":
        edge = mp.mpf(part.extent[1])
    else:
        edge = mp.sqrt(mp.mpf(part.extent[1]) ** 2 + mp.mpf(part.extent[2]) ** 2)
    zmax = _mp_sag_grad(part, edge, mp.mpf(0))[0]
    lower, upper = min(mp.mpf(0), zmax) - 1, max(mp.mpf(0), zmax) + 1
    box = _slab_range(part, lp, ld, lower, upper)
    if box is None:
        return []

    def f(t: mp.mpf) -> mp.mpf:
        x, y, z = lp[0] + t * ld[0], lp[1] + t * ld[1], lp[2] + t * ld[2]
        return z - _mp_sag_grad(part, x, y)[0]

    n_bins = 128
    lo, hi = box
    ts = [lo + (hi - lo) * i / n_bins for i in range(n_bins + 1)]
    fs = [f(t) for t in ts]
    roots = []
    for i in range(n_bins):
        if fs[i] == 0:
            roots.append(ts[i])
        elif fs[i] * fs[i + 1] < 0:
            a, b, fa, fb = ts[i], ts[i + 1], fs[i], fs[i + 1]
            for _ in range(200):
                m = (a * fb - b * fa) / (fb - fa)
                fm = f(m)
                if fm == 0 or abs(b - a) < mp.mpf("1e-34"):
                    a = b = m
                    break
                if fm * fb < 0:
                    a, fa = b, fb
                else:
                    fa = fa / 2
                b, fb = m, fm
            roots.append((a + b) / 2)
    return roots


def _mp_nearest(parts: list[Part], p: tuple, d: tuple, last: int | None, t_eps: mp.mpf) -> tuple | None:
    best = None
    for index, part in enumerate(parts):
        lp, ld = _to_local(part, p, d)
        for t in _mp_roots(part, lp, ld):
            if t <= t_eps or (index == last and t < mp.mpf("1e-6")):
                continue
            x, y = lp[0] + t * ld[0], lp[1] + t * ld[1]
            if not _inside(part, x, y):
                continue
            if best is None or t < best[0]:
                best = (t, index, lp, ld)
    return best


def _refract(d: tuple, nf: tuple, mu: mp.mpf) -> tuple | None:
    """``nf`` is the unit normal with d . nf > 0. Returns None on total internal reflection."""
    cos_i = sum(d[i] * nf[i] for i in range(3))
    arg = 1 - mu * mu * (1 - cos_i * cos_i)
    if arg < 0:
        return None
    cos_t = mp.sqrt(arg)
    return tuple(mu * d[i] + (cos_t - mu * cos_i) * nf[i] for i in range(3))


def trace_mp(
    parts: list[Part],
    origin: tuple,
    direction: tuple,
    n_start: str = "1",
    max_bounces: int = 32,
    split_take: str = "transmit",
    t_eps: str = "1e-9",
) -> list[dict]:
    """Follow one branch of a ray. Returns one record per hit: part index, point, direction after, OPL, cos i, event.

    ``split_take`` chooses the branch at a splitter: ``transmit``, ``reflect``, or a string such as ``rt`` naming the
    choice at each successive splitter (``r`` or ``t``).
    """
    p = tuple(mp.mpf(v) for v in origin)
    norm = mp.sqrt(sum(mp.mpf(v) ** 2 for v in direction))
    d = tuple(mp.mpf(v) / norm for v in direction)
    n = mp.mpf(n_start)
    opl = mp.mpf(0)
    last = None
    splits = 0
    out = []
    for _ in range(max_bounces):
        hit = _mp_nearest(parts, p, d, last, mp.mpf(t_eps))
        if hit is None:
            break
        t, index, lp, ld = hit
        part = parts[index]
        q = tuple(p[i] + t * d[i] for i in range(3))
        x, y = lp[0] + t * ld[0], lp[1] + t * ld[1]
        _, gx, gy = _mp_sag_grad(part, x, y)
        norm_len = mp.sqrt(1 + gx * gx + gy * gy)
        nl = (-gx / norm_len, -gy / norm_len, 1 / norm_len)
        nw = _to_world_vec(part, nl)
        cos_signed = sum(d[i] * nw[i] for i in range(3))
        nf = nw if cos_signed > 0 else tuple(-v for v in nw)
        opl += n * t
        event = part.mode
        going_pos = sum(ld[i] * nl[i] for i in range(3)) > 0
        n_next = mp.mpf(part.n_pos if going_pos else part.n_neg)
        take_reflect = False
        if part.mode == "split":
            choice = (
                split_take[splits]
                if splits < len(split_take) and split_take not in ("transmit", "reflect")
                else ("r" if split_take == "reflect" else "t")
            )
            splits += 1
            take_reflect = choice == "r"
        if part.mode == "mirror" or take_reflect:
            cos_i = sum(d[i] * nf[i] for i in range(3))
            d_new = tuple(d[i] - 2 * cos_i * nf[i] for i in range(3))
            n_new = n
            event = "reflect"
        else:
            d_new = _refract(d, nf, n / n_next)
            if d_new is None:
                cos_i = sum(d[i] * nf[i] for i in range(3))
                d_new = tuple(d[i] - 2 * cos_i * nf[i] for i in range(3))
                n_new = n
                event = "tir"
            else:
                n_new = n_next
                event = "refract" if part.mode != "split" else "transmit"
        out.append(
            {
                "part": index,
                "name": part.name,
                "point": tuple(float(v) for v in q),
                "point_mp": q,
                "dir": tuple(float(v) for v in d_new),
                "dir_mp": d_new,
                "opl": float(opl),
                "opl_mp": opl,
                "cos_i": float(abs(cos_signed)),
                "event": event,
                "n_after": float(n_new),
            }
        )
        p, d, n, last = q, d_new, n_new, index
    return out


# ---------------------------------------------------------------------------------------------------------------------
# numpy f64 tracer, single branch per ray
# ---------------------------------------------------------------------------------------------------------------------


def _np_sag_grad(part: Part, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c, k = float(part.curv), float(part.conic)
    if part.kind == "plane":
        return np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    if part.kind == "cyl":
        root = np.sqrt(1 - (1 + k) * c * c * y * y)
        return c * y * y / (1 + root), np.zeros_like(x), c * y / root
    rho2 = x * x + y * y
    if part.kind == "cone":
        beta = float(part.coef[0])
        rho = np.sqrt(rho2)
        safe = np.where(rho > 0, rho, 1.0)
        return beta * rho, np.where(rho > 0, beta * x / safe, 0.0), np.where(rho > 0, beta * y / safe, 0.0)
    root = np.sqrt(1 - (1 + k) * c * c * rho2)
    z = c * rho2 / (1 + root)
    over = c / root
    if part.kind == "even":
        for i, value in enumerate(part.coef, start=1):
            v = float(value)
            if v == 0.0:
                continue
            z = z + v * rho2**i
            over = over + 2 * i * v * rho2 ** (i - 1)
    return z, over * x, over * y


def _np_quad(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    disc = b * b - a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.sqrt(disc)
        q = -(b + np.where(b >= 0, 1.0, -1.0) * root)
        t1 = q / a
        t2 = c / q
        linear = a == 0
        t1 = np.where(linear, -c / (2 * b), t1)
        t2 = np.where(linear, np.nan, t2)
    return t1, t2


def _np_roots(part: Part, lp: np.ndarray, ld: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Roots from the point of the ray nearest the vertex: a far start would cost the discriminant its digits."""
    t0 = -np.sum(lp * ld, axis=1)
    t1, t2 = _np_roots_near(part, lp + t0[:, None] * ld, ld)
    return t1 + t0, t2 + t0


def _np_roots_near(part: Part, lp: np.ndarray, ld: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ox, oy, oz = lp.T
    dx, dy, dz = ld.T
    c, k = float(part.curv), float(part.conic)
    with np.errstate(divide="ignore", invalid="ignore"):
        if part.kind == "plane" or (part.kind == "conic" and c == 0.0):
            return -oz / dz, np.full_like(oz, np.nan)
        if part.kind in ("conic", "cyl", "even"):
            ex = 0.0 if part.kind == "cyl" else 1.0
            a = c * (ex * dx * dx + dy * dy + (1 + k) * dz * dz)
            b = c * (ex * ox * dx + oy * dy + (1 + k) * oz * dz) - dz
            cc = c * (ex * ox * ox + oy * oy + (1 + k) * oz * oz) - 2 * oz
            t1, t2 = _np_quad(a, b, cc)
            for t in (t1, t2):
                t[(1 + k) * c * (oz + t * dz) > 1] = np.nan
            if part.kind != "even":
                return t1, t2
            return _np_newton(part, lp, ld, t1), _np_newton(part, lp, ld, t2)
        if part.kind == "cone":
            beta = float(part.coef[0])
            a = dz * dz - beta * beta * (dx * dx + dy * dy)
            b = oz * dz - beta * beta * (ox * dx + oy * dy)
            cc = oz * oz - beta * beta * (ox * ox + oy * oy)
            t1, t2 = _np_quad(a, b, cc)
            for t in (t1, t2):
                t[(oz + t * dz) * beta < 0] = np.nan
            return t1, t2
    raise NotImplementedError(part.kind)


def _np_newton(part: Part, lp: np.ndarray, ld: np.ndarray, seed: np.ndarray) -> np.ndarray:
    t = seed.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(30):
            p = lp + t[:, None] * ld
            z, gx, gy = _np_sag_grad(part, p[:, 0], p[:, 1])
            f = p[:, 2] - z
            df = ld[:, 2] - gx * ld[:, 0] - gy * ld[:, 1]
            t = t - f / df
    return t


def trace_np(
    parts: list[Part],
    origins: np.ndarray,
    directions: np.ndarray,
    n_start: float = 1.0,
    max_bounces: int = 32,
    t_eps: float = 1e-9,
    split_take: str = "t",
) -> list[dict[str, np.ndarray]]:
    """Batch of rays, one branch each. Returns per-bounce arrays. ``part`` is -1 where a ray has ended."""
    count = len(origins)
    p = origins.astype(np.float64).copy()
    d = directions.astype(np.float64).copy()
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.full(count, n_start)
    opl = np.zeros(count)
    last = np.full(count, -1)
    n_split = np.zeros(count, dtype=int)
    alive = np.ones(count, dtype=bool)
    rots = [np.array(part.rot) for part in parts]
    verts = [np.array(part.vertex) for part in parts]
    out = []
    for _ in range(max_bounces):
        if not alive.any():
            break
        best_t = np.full(count, np.inf)
        best_part = np.full(count, -1)
        for index, part in enumerate(parts):
            lp = (p - verts[index]) @ rots[index]
            ld = d @ rots[index]
            t1, t2 = _np_roots(part, lp, ld)
            for t in (t1, t2):
                valid = alive & np.isfinite(t) & (t > t_eps)
                valid &= ~((last == index) & (t < 1e-6))
                with np.errstate(invalid="ignore"):
                    x = lp[:, 0] + t * ld[:, 0]
                    y = lp[:, 1] + t * ld[:, 1]
                    if part.extent[0] == "circ":
                        inside = x * x + y * y <= part.extent[1] ** 2
                    else:
                        inside = (np.abs(x) <= part.extent[1]) & (np.abs(y) <= part.extent[2])
                better = valid & inside & (t < best_t)
                best_t[better] = t[better]
                best_part[better] = index
        hit = best_part >= 0
        alive &= hit
        record = {
            "part": np.where(alive, best_part, -1),
            "point": np.full((count, 3), np.nan),
            "dir": np.full((count, 3), np.nan),
            "opl": np.full(count, np.nan),
            "cos_i": np.full(count, np.nan),
            "event": np.full(count, -1),
        }
        for index, part in enumerate(parts):
            sel = alive & (best_part == index)
            if not sel.any():
                continue
            t = best_t[sel]
            q = p[sel] + t[:, None] * d[sel]
            lq = (q - verts[index]) @ rots[index]
            _, gx, gy = _np_sag_grad(part, lq[:, 0], lq[:, 1])
            scale = np.sqrt(1 + gx * gx + gy * gy)
            nl = np.stack((-gx / scale, -gy / scale, 1 / scale), axis=1)
            ld = d[sel] @ rots[index]
            going_pos = np.sum(ld * nl, axis=1) > 0
            nw = nl @ rots[index].T
            cos_signed = np.sum(d[sel] * nw, axis=1)
            nf = np.where(cos_signed[:, None] > 0, nw, -nw)
            cos_i = np.abs(cos_signed)
            opl[sel] += n[sel] * t
            n_next = np.where(going_pos, float(part.n_pos), float(part.n_neg))
            reflect = np.full(t.shape, part.mode == "mirror")
            if part.mode == "split":
                takes = np.array([split_take[min(i, len(split_take) - 1)] == "r" for i in n_split[sel]])
                reflect = takes
                n_split[sel] += 1
            mu = n[sel] / n_next
            arg = 1 - mu * mu * (1 - cos_i * cos_i)
            tir = ~reflect & (arg < 0)
            cos_t = np.sqrt(np.maximum(arg, 0.0))
            refracted = mu[:, None] * d[sel] + (cos_t - mu * cos_i)[:, None] * nf
            mirrored = d[sel] - (2 * cos_i)[:, None] * nf
            mirror_like = reflect | tir
            d_new = np.where(mirror_like[:, None], mirrored, refracted)
            record["point"][sel] = q
            record["dir"][sel] = d_new
            record["opl"][sel] = opl[sel]
            record["cos_i"][sel] = cos_i
            record["event"][sel] = np.where(tir, 2, np.where(reflect, 1, 0))
            p[sel] = q
            d[sel] = d_new
            n[sel] = np.where(mirror_like, n[sel], n_next)
            last[sel] = index
        out.append(record)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Self tests
# ---------------------------------------------------------------------------------------------------------------------


def la1131(z0: float = 0.0, n_glass: str = "1.5168") -> list[Part]:
    """LA1131 from the ZMX: CURV 3.8834951456310697e-2, thickness 5.34, both semi-diameters 12.7."""
    return [
        Part("s1", "conic", curv="3.883495145631069700E-002", n_neg="1", n_pos=n_glass, vertex=(0.0, 0.0, z0)),
        Part("s2", "plane", n_neg=n_glass, n_pos="1", vertex=(0.0, 0.0, z0 + 5.34)),
    ]


def _parax_bfl(parts: list[Part]) -> float:
    rec = trace_mp(parts, (1e-5, 0.0, -10.0), (0.0, 0.0, 1.0))
    q, d = rec[-1]["point"], rec[-1]["dir"]
    return q[2] - q[0] * d[2] / d[0] - 5.34


def self_test() -> list[dict]:
    results = []
    # LA1131 at 587.6 nm: paraxial f = 49.8, bf = 46.3 (nominal). n = 1.5168, R = 25.75.
    bfl = _parax_bfl(la1131())
    results.append(
        {
            "name": "LA1131 paraxial BFL vs thick-lens formula",
            "value": bfl,
            "expect": 25.75 / 0.5168 - 5.34 / 1.5168,
            "tol": 1e-7,
        }
    )
    # plant: the Snell ratio upside down must miss the BFL, by changing the law itself and not the scene
    global _refract
    good_refract = _refract

    def inverted(d, nf, mu):
        return good_refract(d, nf, 1 / mu)

    _refract = inverted
    try:
        bad = _parax_bfl(la1131())
    finally:
        _refract = good_refract
    results.append(
        {
            "name": "planted: inverted Snell ratio misses the BFL",
            "value": bad,
            "expect": 25.75 / 0.5168 - 5.34 / 1.5168,
            "tol": 1e-7,
            "must_fail": True,
        }
    )
    # a flat mirror at 45 degrees sends +z to a world axis, and reflection keeps OPL = path length
    mirror = [Part("m", "plane", rot=rot_y(45.0), vertex=(0.0, 0.0, 50.0), mode="mirror", extent=("circ", 20.0))]
    rec = trace_mp(mirror, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    results.append({"name": "45 degree mirror folds +z to -x", "value": rec[0]["dir"][0], "expect": -1.0, "tol": 1e-14})
    results.append({"name": "mirror OPL", "value": rec[0]["opl"], "expect": 50.0, "tol": 1e-14})
    # Snell against the plain angle law on a tilted plane
    tilted = [
        Part("p", "plane", rot=rot_y(30.0), vertex=(0.0, 0.0, 10.0), n_neg="1", n_pos="1.5", extent=("circ", 50.0))
    ]
    rec = trace_mp(tilted, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    angle = np.degrees(np.arccos(abs(rec[0]["dir"][2])))
    results.append(
        {
            "name": "plain Snell on a 30 degree plane",
            "value": angle,
            "expect": 30.0 - np.degrees(np.arcsin(np.sin(np.radians(30.0)) / 1.5)),
            "tol": 1e-10,
        }
    )
    # f64 batch tracer against the mp tracer on the same rays, asphere included
    rng = np.random.default_rng(5)
    asphere = [
        Part(
            "a1",
            "even",
            curv="9.625146704175739643E-03",
            conic="-1",
            coef=("0", "4.7161598299657301e-08", "6.9611893658457779e-13"),
            n_neg="1",
            n_pos="1.5195",
            extent=("circ", 50.0),
            vertex=(3.0, -2.0, 40.0),
        ),
        Part("a2", "plane", n_neg="1.5195", n_pos="1", extent=("circ", 50.0), vertex=(3.0, -2.0, 59.0)),
    ]
    origins = np.column_stack((rng.uniform(-30, 30, 12), rng.uniform(-30, 30, 12), np.zeros(12)))
    dirs = np.column_stack((rng.uniform(-0.1, 0.1, 12), rng.uniform(-0.1, 0.1, 12), np.ones(12)))
    batch = trace_np(asphere, origins, dirs)
    worst = 0.0
    for i in range(12):
        rec = trace_mp(asphere, tuple(origins[i]), tuple(dirs[i]))
        for j, hop in enumerate(rec):
            worst = max(worst, float(np.max(np.abs(batch[j]["point"][i] - np.array(hop["point"])))))
    results.append({"name": "f64 batch vs mp tracer on an asphere", "value": worst, "expect": 0.0, "tol": 1e-11})
    # planted: the shallower root of a sphere must differ
    sphere = [Part("s", "conic", curv="0.04", n_neg="1", n_pos="1", extent=("circ", 24.0), vertex=(0.0, 0.0, 10.0))]
    rec = trace_mp(sphere, (5.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    results.append(
        {
            "name": "sphere first root against the sag",
            "value": rec[0]["point"][2],
            "expect": 10.0 + 0.04 * 25 / (1 + (1 - 0.04**2 * 25) ** 0.5),
            "tol": 1e-13,
        }
    )
    return results


def main() -> None:
    fails = 0
    for item in self_test():
        passed = not isinstance(item["value"], str) and abs(item["value"] - item["expect"]) <= item["tol"]
        ok = passed != item.get("must_fail", False)
        fails += not ok
        print("ok  " if ok else "FAIL", item)
    print("self test failures:", fails)


if __name__ == "__main__":
    main()
