"""Verifier p0-v-bridge reference: frame chain and scalar Snell tracer written from the plan and Zemax rules.

Nothing here imports ``scripts/bench_p0/proto`` or ``optray.geometry``/``optray.trace``. A ``Surface`` only supplies
numbers, and the caller passes indices. Every routine is scalar and generic over the number type, so the same code runs
in double (``NS_F``) or mpmath (``ns_mp()``, needs ``uv run --with mpmath``).

Rules used (AGENTS.md, plan 3.2):

- frame chain ``S_k = P_k B_k C_k``, ``Q_k = S_k A_k``, ``P_{k+1} = Q_k T(0, 0, DISZ_k)``; SCBD keeps after the surface;
- decenter order 0 shifts then tilts x, y, z in local axes; order 1 tilts z, y, x then shifts;
- +tx turns local z toward -y (right-handed rotation of the axes);
- signed ray paths, OPL = sum n t, mirror keeps the medium, PARAXIAL slopes along the propagation, OPL -r^2/(2f).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class NS_F:  # noqa: N801
    """Double-precision number namespace."""

    f = float
    sqrt = staticmethod(math.sqrt)
    sin = staticmethod(math.sin)
    cos = staticmethod(math.cos)
    radians = staticmethod(math.radians)
    eps = 2.3e-16
    newton_tol = 1e-13


def ns_mp(dps: int = 60):
    """mpmath namespace at ``dps`` digits. Run under ``uv run --with mpmath``."""
    import mpmath

    mpmath.mp.dps = dps

    class NS_MP:  # noqa: N801
        f = mpmath.mpf
        sqrt = staticmethod(mpmath.sqrt)
        sin = staticmethod(mpmath.sin)
        cos = staticmethod(mpmath.cos)
        radians = staticmethod(mpmath.radians)
        eps = mpmath.mpf(10) ** (-dps + 5)
        newton_tol = mpmath.mpf(10) ** (-dps + 10)

    return NS_MP


# --- vectors and rigid frames (R as a tuple of rows, columns = local axes in the parent) ---------------


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(s, a):
    return (s * a[0], s * a[1], s * a[2])


def norm(ns, a):
    return ns.sqrt(dot(a, a))


def unit(ns, a):
    n = norm(ns, a)
    return (a[0] / n, a[1] / n, a[2] / n)


def mat_vec(r, v):
    return tuple(r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2] for i in range(3))


def mat_t_vec(r, v):
    return tuple(r[0][i] * v[0] + r[1][i] * v[1] + r[2][i] * v[2] for i in range(3))


def mat_mat(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def transpose(r):
    return tuple(tuple(r[j][i] for j in range(3)) for i in range(3))


def col(r, j):
    return (r[0][j], r[1][j], r[2][j])


def identity(ns):
    one, zero = ns.f(1), ns.f(0)
    return ((one, zero, zero), (zero, one, zero), (zero, zero, one))


def compose(a, b):
    """``a . b``: ``b`` expressed in ``a``'s local coordinates. A rigid is ``(R, o)``, local to parent."""
    return mat_mat(a[0], b[0]), add(mat_vec(a[0], b[1]), a[1])


def invert(a):
    rt = transpose(a[0])
    o = mat_vec(rt, a[1])
    return rt, (-o[0], -o[1], -o[2])


def advance(a, t):
    return a[0], add(a[1], scale(t, col(a[0], 2)))


def rot(ns, axis: int, deg: float):
    """Right-handed rotation of the local axes about local axis ``axis``."""
    if float(deg) == 0.0:
        return identity(ns)
    a = ns.radians(ns.f(deg))
    c, s = ns.cos(a), ns.sin(a)
    one, zero = ns.f(1), ns.f(0)
    if axis == 0:
        return ((one, zero, zero), (zero, c, -s), (zero, s, c))
    if axis == 1:
        return ((c, zero, s), (zero, one, zero), (-s, zero, c))
    return ((c, -s, zero), (s, c, zero), (zero, zero, one))


def break_transform(ns, dx, dy, tx, ty, tz, order):
    """One SCBD, SCAD or COORDBRK break as a rigid in the old frame."""
    if order == 0:
        r = mat_mat(mat_mat(rot(ns, 0, tx), rot(ns, 1, ty)), rot(ns, 2, tz))
        return r, (ns.f(dx), ns.f(dy), ns.f(0))
    r = mat_mat(mat_mat(rot(ns, 2, tz), rot(ns, 1, ty)), rot(ns, 0, tx))
    return r, mat_vec(r, (ns.f(dx), ns.f(dy), ns.f(0)))


def _decenter(ns, d):
    return (
        (identity(ns), (ns.f(0), ns.f(0), ns.f(0)))
        if d is None
        else break_transform(ns, d.dx, d.dy, d.tx_deg, d.ty_deg, d.tz_deg, d.order)
    )


def surface_chain(ns, surfaces, *, skip_object: bool = True) -> list:
    """Local-to-file frames of surfaces 1..last with ``P_1 = I``; index 0 holds ``None`` (object plane not placed)."""
    pre = (identity(ns), (ns.f(0), ns.f(0), ns.f(0)))
    out: list = [None]
    for s in surfaces[1:]:
        at = compose(pre, _decenter(ns, s.before))
        if s.kind == "COORDBRK":
            values = dict(s.parm)
            order = 0 if values.get(6, 0.0) == 0.0 else 1
            at = compose(at, break_transform(ns, *(values.get(i, 0.0) for i in range(1, 6)), order))
        out.append(at)
        q = compose(at, _decenter(ns, s.after)) if s.after is not None else at
        pre = advance(q, ns.f(s.thickness)) if math.isfinite(s.thickness) else advance(q, ns.f(0))
    if not skip_object:
        raise NotImplementedError("the object plane is not placed by this chain")
    return out


# --- sag with analytic gradient, in the local frame ---------------------------------------------------------


def sag(ns, s, x, y):
    """Return ``(z, dz/dx, dz/dy)`` for a Surface-like ``s`` (kind, curv, conic, parm). Written from the formulas."""
    c, k = ns.f(s.curv), ns.f(s.conic)
    values = {i: ns.f(v) for i, v in s.parm}
    if s.kind in ("COORDBRK", "PARAXIAL"):
        return ns.f(0), ns.f(0), ns.f(0)
    if s.kind == "TOROIDAL":
        s2 = y * y
        q = ns.sqrt(1 - (1 + k) * c * c * s2)
        zy = c * s2 / (1 + q)
        dzy = 2 * y * (c / (2 * q))  # conic: dz/d(s2) = c/(2q)
        p = ns.f(1)
        for i in range(1, 8):
            p = p * s2
            a = values.get(i + 1, ns.f(0))
            zy = zy + a * p
            dzy = dzy + a * 2 * i * p / y if y != 0 else dzy
        big_r = values.get(1, ns.f(0))
        if big_r == 0:
            return zy, ns.f(0), dzy
        w = big_r - zy
        root = ns.sqrt(w * w - x * x)
        sg = 1 if w >= 0 else -1
        return big_r - sg * root, sg * x / root, abs(w) * dzy / root
    s2 = x * x + y * y
    q = ns.sqrt(1 - (1 + k) * c * c * s2)
    z = c * s2 / (1 + q)
    dz_ds = c / (2 * q)
    if s.kind == "EVENASPH":
        p = ns.f(1)
        for i in range(1, 9):
            a = values.get(i, ns.f(0))
            dz_ds = dz_ds + i * a * p
            p = p * s2
            z = z + a * p
    gx, gy = 2 * x * dz_ds, 2 * y * dz_ds
    if s.kind == "ODDASPHE":
        r = ns.sqrt(s2)
        p = ns.f(1)
        for i in range(1, 9):
            b = values.get(i, ns.f(0))
            if b != 0 and r > 0:
                gx = gx + i * b * p * x / r
                gy = gy + i * b * p * y / r
            p = p * r
            z = z + b * p
    elif s.kind not in ("STANDARD", "EVENASPH"):
        raise ValueError(f"reference has no sag for kind {s.kind}")
    return z, gx, gy


def intersect(ns, s, p, d):
    """Signed ``t`` from local ``p`` along local ``d`` to the sag, Newton from the vertex plane, damped into the "
    "domain."""
    t = -p[2] / d[2]
    best = None
    for _ in range(200):
        x, y, z = p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2]
        try:
            zs, gx, gy = sag(ns, s, x, y)
        except ValueError:  # outside the sag domain: back off toward the previous point
            if best is None:
                raise
            t = 0.5 * (t + best)
            continue
        den = d[2] - gx * d[0] - gy * d[1]
        dt = -(z - zs) / den
        best = t
        t = t + dt
        if abs(dt) <= ns.newton_tol:
            return t
    raise ValueError("reference Newton did not converge")


# --- events and the trace ----------------------------------------------------------------------------------


@dataclass
class Event:
    """One surface hit: the Surface-like data, its global frame, indices either side, and the optical action."""

    surf: object
    frame: tuple
    n1: float
    n2: float
    action: str  # "refract", "mirror", "paraxial", "none"
    label: str = ""


def action_of(s) -> str:
    if s.kind == "COORDBRK":
        return "none"
    if s.kind == "PARAXIAL":
        return "paraxial"
    return "mirror" if s.is_mirror else "refract"


def trace_events(ns, events, p0, d0, opl0=None):
    """Trace one ray through ``events`` in the global frame. Returns rows of ``(hit, dir_after, opl)``."""
    p, d = tuple(ns.f(v) for v in p0), tuple(ns.f(v) for v in d0)
    opl = ns.f(0) if opl0 is None else ns.f(opl0)
    rows = []
    for ev in events:
        r, o = ev.frame
        pl, dl = mat_t_vec(r, sub(p, o)), mat_t_vec(r, d)
        t = intersect(ns, ev.surf, pl, dl)
        q = add(pl, scale(t, dl))
        opl = opl + ns.f(ev.n1) * t
        nd = dl
        if ev.action == "paraxial":
            f = ns.f(dict(ev.surf.parm).get(1, math.inf))
            sg = 1 if dl[2] > 0 else -1
            tx = dl[0] / dl[2] - sg * q[0] / (ns.f(ev.n1) * f)
            ty = dl[1] / dl[2] - sg * q[1] / (ns.f(ev.n1) * f)
            v = unit(ns, (tx, ty, ns.f(1)))
            nd = scale(ns.f(sg), v)
            opl = opl - (q[0] * q[0] + q[1] * q[1]) / (2 * f)
        elif ev.action in ("mirror", "refract"):
            _, gx, gy = sag(ns, ev.surf, q[0], q[1])
            nrm = unit(ns, (-gx, -gy, ns.f(1)))
            c = dot(dl, nrm)
            if ev.action == "mirror":
                nd = sub(dl, scale(2 * c, nrm))
            elif ev.n1 != ev.n2:
                if c < 0:
                    nrm, c = scale(ns.f(-1), nrm), -c
                mu = ns.f(ev.n1) / ns.f(ev.n2)
                rad = 1 - mu * mu * (1 - c * c)
                if rad < 0:
                    raise ValueError(f"TIR at {ev.label}")
                nd = add(scale(mu, dl), scale(ns.sqrt(rad) - mu * c, nrm))
        p = add(o, mat_vec(r, q))
        d = mat_vec(r, nd)
        rows.append((p, d, opl))
    return rows


def aim(ns, events, stop_row, p0, target_local=(0.0, 0.0), seed=None, tol=None):
    """Direction from ``p0`` whose ray hits ``events[stop_row]`` at ``target_local``. Newton with a difference "
    "Jacobian."""
    r, o = events[stop_row].frame
    tgt = (ns.f(target_local[0]), ns.f(target_local[1]))
    goal = add(o, mat_vec(r, (tgt[0], tgt[1], ns.f(0))))
    d = unit(ns, sub(goal, tuple(ns.f(v) for v in p0))) if seed is None else tuple(ns.f(v) for v in seed)
    helper = (ns.f(1), ns.f(0), ns.f(0)) if abs(d[0]) < 0.9 else (ns.f(0), ns.f(1), ns.f(0))
    e1 = unit(ns, cross(d, helper))
    e2 = cross(d, e1)
    step = ns.f(1e-7) if ns is NS_F else ns.eps ** (ns.f(1) / 3)
    tol = (ns.f(1e-12) if ns is NS_F else ns.newton_tol * 100) if tol is None else tol

    def residual(u, v):
        direction = unit(ns, add(d, add(scale(u, e1), scale(v, e2))))
        q = trace_events(ns, events[: stop_row + 1], p0, direction)[-1][0]
        local = mat_t_vec(r, sub(q, o))
        return local[0] - tgt[0], local[1] - tgt[1], direction

    u, v = ns.f(0), ns.f(0)
    for _ in range(60):
        a, b, direction = residual(u, v)
        if abs(a) + abs(b) <= tol:
            return direction
        a1, b1, _ = residual(u + step, v)
        a2, b2, _ = residual(u, v + step)
        j11, j21 = (a1 - a) / step, (b1 - b) / step
        j12, j22 = (a2 - a) / step, (b2 - b) / step
        det = j11 * j22 - j12 * j21
        u = u - (a * j22 - b * j12) / det
        v = v - (j11 * b - j21 * a) / det
    raise ValueError("reference aim did not converge")


# --- bench construction: one part (one ZMX or synthetic chain) at a rigid pose ------------------------------


def part_events(ns, system, media, pose, *, first=1, last=None, reverse=False, tag=""):
    """Events of surfaces ``first..last`` of a file posed by ``pose`` (file coordinates to bench). ``media[k]`` is the
    index after surface k (from the glass provider). COORDBRK adds no event. ``reverse`` lists them backward with the
    media swapped, as light does when it crosses the part from behind."""
    surfaces = system.surfaces
    last = len(surfaces) - 1 if last is None else last
    chain = surface_chain(ns, surfaces)
    events = []
    for k in range(first, last + 1):
        s = surfaces[k]
        if s.kind == "COORDBRK":
            continue
        n_before, n_after = media[k - 1], media[k]
        if reverse:
            n_before, n_after = n_after, n_before
        events.append(Event(s, compose(pose, chain[k]), n_before, n_after, action_of(s), f"{tag}{k}"))
    return list(reversed(events)) if reverse else events


def pose_from(ns, rx, ry, rz, t):
    """Rigid pose: rotate about x, y, z local axes, then origin ``t``."""
    r = mat_mat(mat_mat(rot(ns, 0, rx), rot(ns, 1, ry)), rot(ns, 2, rz))
    return r, tuple(ns.f(v) for v in t)


def flat(kind: str = "STANDARD", parm=(), is_mirror: bool = False):
    """A Surface-like flat, for bench mirrors and pass planes that have no file."""

    @dataclass
    class _S:
        kind: str
        curv: float
        conic: float
        parm: tuple
        is_mirror: bool

    return _S(kind, 0.0, 0.0, tuple(parm), is_mirror)


def mirror_pose(ns, position, normal):
    """Rigid frame with its local +z along ``normal`` at ``position`` (a flat mirror's frame is defined by these "
    "only)."""
    z = unit(ns, tuple(ns.f(v) for v in normal))
    helper = (ns.f(1), ns.f(0), ns.f(0)) if abs(z[0]) < 0.9 else (ns.f(0), ns.f(1), ns.f(0))
    x = unit(ns, cross(helper, z))
    y = cross(z, x)
    r = tuple((x[i], y[i], z[i]) for i in range(3))
    return r, tuple(ns.f(v) for v in position)


def to_float_rigid(a):
    return tuple(tuple(float(v) for v in row) for row in a[0]), tuple(float(v) for v in a[1])


def frame_error(a, b) -> tuple[float, float]:
    """(origin distance, largest axis-cosine difference) between two rigids."""
    d = sub(a[1], b[1])
    pos = float(max(abs(v) for v in d))
    ang = float(max(abs(a[0][i][j] - b[0][i][j]) for i in range(3) for j in range(3)))
    return pos, ang


def reflect(ns, v, normal):
    n = unit(ns, normal)
    return sub(v, scale(2 * dot(v, n), n))
