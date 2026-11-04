"""E6 verifier p0-v-nonseq: independent references (plan line 410, F39, §3.1). Library, no main.

Written from the plan and the Surface contract, before reading ``proto/nonseq.py``, ``proto/roots.py``,
``e6_nonseq.py`` or ``results/E6.json``. Nothing here imports ``proto``. From ``optray`` it takes only the
parser, the glass table and the plain data types. The sag formulas, the frame chain, the Snell step and the
root search are written out again.

Three references:

- ``own_sag``: f64 sag from the Zemax formulas, cross-checked against the v1.1 functions at import-free call sites.
- ``brute_roots``: every root of ``g(t) = z(t) - sag(x(t), y(t))`` on a chord, by dense bracketing plus a
  golden-section search of each local extremum of ``g``. No seed, no Newton, no quadric.
- ``ExactTrace`` (needs mpmath, run with ``uv run --with mpmath``): sequential trace at 60 digits. Float inputs are
  taken as exact binary rationals, frames come from the exact degrees, so a difference to it is rounding or a defect.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
BENCH = REPO / "scripts" / "bench_p0"
for _p in (str(REPO), str(BENCH), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from optray.contracts.zmx_types import LensSystem, Surface  # noqa: E402
from optray.glass.catalog import default_glass_provider  # noqa: E402
from optray.zmx.load import load_zmx  # noqa: E402

ZMX_DIR = REPO / "tests" / "data" / "zmx"
PLANE_KINDS = ("COORDBRK", "PARAXIAL")


def slot():
    """``common.cpu_slots(1)``, or nothing with ``P0V_SHORT=1`` for a debug run under the preamble's 20 s."""
    import contextlib
    import os

    if os.environ.get("P0V_SHORT"):
        return contextlib.nullcontext()
    import common

    return common.cpu_slots(1)


def loadable() -> dict[str, LensSystem]:
    """Every copy in tests/data/zmx that loads, by stem."""
    glass = default_glass_provider()
    out = {}
    for path in sorted(ZMX_DIR.glob("*.zmx")):
        res = load_zmx(path, glass=glass)
        if res.ok:
            out[path.stem] = res.system
    return out


def media_of(system: LensSystem, wl_um: float | None = None) -> tuple[float, ...]:
    wl = system.wavelengths_um[system.primary_wl_index] if wl_um is None else wl_um
    return default_glass_provider().indices(system, wl)


# --- f64 sag, own formulas ----------------------------------------------------------------------------------------


def own_sag(surface: Surface, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Local z of the surface at (x, y). NaN outside the conic domain. Same formulas as Zemax, written out."""
    kind = surface.kind
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if kind in PLANE_KINDS:
        return np.zeros(np.broadcast(x, y).shape)
    c, k = surface.curv, surface.conic
    parm = dict(surface.parm)
    if kind == "TOROIDAL":
        if parm.get(1, 0.0) != 0.0:
            raise NotImplementedError("rotation radius != 0 is rejected by the loader (D7)")
        s = y * y
    else:
        s = x * x + y * y
    with np.errstate(invalid="ignore", divide="ignore"):
        z = c * s / (1.0 + np.sqrt(1.0 - (1.0 + k) * c * c * s))
    if kind == "EVENASPH":
        for i in range(1, 9):
            a = parm.get(i, 0.0)
            if a != 0.0:
                z = z + a * s**i
    elif kind == "ODDASPHE":
        r = np.sqrt(s)
        for i in range(1, 9):
            a = parm.get(i, 0.0)
            if a != 0.0:
                z = z + a * r**i
    elif kind == "TOROIDAL":
        for i in range(1, 8):
            a = parm.get(i + 1, 0.0)
            if a != 0.0:
                z = z + a * s**i
    return z


def own_g(surface: Surface, p: np.ndarray, d: np.ndarray, t: np.ndarray) -> np.ndarray:
    """``g(t) = z(t) − sag``; NaN outside the sag domain. ``p``, ``d`` shape (3,), ``t`` any shape."""
    x = p[0] + t * d[0]
    y = p[1] + t * d[1]
    z = p[2] + t * d[2]
    return z - own_sag(surface, x, y)


# --- brute force roots ---------------------------------------------------------------------------------------------


def chord_window(p: np.ndarray, d: np.ndarray, r_max: float) -> tuple[float, float] | None:
    """Ray parameter interval with x² + y² ≤ r_max² (None: never inside)."""
    a = d[0] * d[0] + d[1] * d[1]
    b = p[0] * d[0] + p[1] * d[1]
    c = p[0] * p[0] + p[1] * p[1] - r_max * r_max
    if a == 0.0:
        return None if c > 0.0 else (-math.inf, math.inf)
    disc = b * b - a * c
    if disc < 0.0:
        return None
    root = math.sqrt(disc)
    return (-b - root) / a, (-b + root) / a


def sag_span(surface: Surface, shape: str, a: float, b: float, cx: float, cy: float) -> tuple[float, float]:
    """(zmin, zmax) of the sag inside a range, densely sampled, padded by 2 % of the span plus 1e-3 mm."""
    if shape == "rect":
        x, y = np.meshgrid(np.linspace(-a, a, 401), np.linspace(-b, b, 401))
    else:
        r, phi = np.meshgrid(np.linspace(0.0, 1.0, 513), np.linspace(0.0, 2.0 * np.pi, 180))
        x, y = a * r * np.cos(phi), b * r * np.sin(phi)
    z = own_sag(surface, x + cx, y + cy)
    z = z[np.isfinite(z)]
    if z.size == 0:
        return -math.inf, math.inf
    lo, hi = float(z.min()), float(z.max())
    pad = 0.02 * (hi - lo) + 1e-3
    return lo - pad, hi + pad


def clip_to_slab(p: np.ndarray, d: np.ndarray, lo: float, hi: float, zmin: float, zmax: float) -> tuple[float, float]:
    """[lo, hi] cut to where the ray's z lies in [zmin, zmax]; a ray parallel to the slab keeps [lo, hi] inside it."""
    if not (math.isfinite(zmin) and math.isfinite(zmax)):
        return lo, hi
    if d[2] == 0.0:
        return (lo, hi) if zmin <= p[2] <= zmax else (1.0, 0.0)
    t1, t2 = (zmin - p[2]) / d[2], (zmax - p[2]) / d[2]
    return max(lo, min(t1, t2)), min(hi, max(t1, t2))


def _golden_extremum(fn, lo: float, hi: float, sign: float, iters: int = 80) -> tuple[float, float]:
    """Refine the extremum of ``sign·g`` (a minimum) on [lo, hi]."""
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - phi * (b - a)
    e = a + phi * (b - a)
    fc, fe = sign * fn(c), sign * fn(e)
    for _ in range(iters):
        if not (fc == fc and fe == fe):  # NaN at the sag-domain edge: shrink toward the valid side
            if fc != fc:
                a, c, fc = c, e, fe
                e = a + phi * (b - a)
                fe = sign * fn(e)
            else:
                b, e, fe = e, c, fc
                c = b - phi * (b - a)
                fc = sign * fn(c)
            continue
        if fc < fe:
            b, e, fe = e, c, fc
            c = b - phi * (b - a)
            fc = sign * fn(c)
        else:
            a, c, fc = c, e, fe
            e = a + phi * (b - a)
            fe = sign * fn(e)
        if b - a < 1e-14 * max(1.0, abs(a)):
            break
    t = 0.5 * (a + b)
    return t, fn(t)


def _bisect(fn, lo: float, hi: float, glo: float, iters: int = 200) -> float:
    a, b, ga = lo, hi, glo
    for _ in range(iters):
        m = 0.5 * (a + b)
        if m == a or m == b:
            break
        gm = fn(m)
        if gm == 0.0:
            return m
        if (gm > 0.0) == (ga > 0.0):
            a, ga = m, gm
        else:
            b = m
    return 0.5 * (a + b)


def brute_roots(
    surface: Surface,
    p: np.ndarray,
    d: np.ndarray,
    t_lo: float,
    t_hi: float,
    *,
    n: int = 4001,
    extra: np.ndarray | None = None,
) -> list[float]:
    """All roots of ``g`` on [t_lo, t_hi], sorted. Dense grid (``n`` points plus ``extra``), each sign change bisected,
    each same-sign local extremum of ``|g|`` refined by golden section and split if its sign flips there.

    A NaN stretch (outside the sag domain) separates brackets. A root closer than the grid to a domain edge is only
    found when the grid point next to it is valid, which the dense grid plus ``extra`` makes likely, not certain.
    """
    t = np.linspace(t_lo, t_hi, n)
    if extra is not None:
        e = np.asarray(extra, dtype=np.float64)
        t = np.unique(np.concatenate([t, e[(e >= t_lo) & (e <= t_hi)]]))
    g = own_g(surface, p, d, t)

    def fn(tt: float) -> float:
        return float(own_g(surface, p, d, np.asarray(tt)))

    # a sag-domain edge between two nodes: the slope is infinite there and a root can sit right next to it, so the grid
    # gets nodes that close in on the edge from its finite side
    finite = np.isfinite(g)
    edges = np.flatnonzero(finite[:-1] != finite[1:])
    if edges.size:
        added = []
        for i in edges:
            good, bad = (float(t[i]), float(t[i + 1])) if finite[i] else (float(t[i + 1]), float(t[i]))
            for _ in range(70):
                mid = 0.5 * (good + bad)
                if mid in (good, bad):
                    break
                if math.isfinite(fn(mid)):
                    good = mid
                else:
                    bad = mid
            width = abs(float(t[i + 1]) - float(t[i]))
            step = np.logspace(-15.0, math.log10(max(width, 1e-14)), 60)
            added.append(
                good + (float(t[i]) - good if finite[i] else float(t[i + 1]) - good) / max(width, 1e-300) * step
            )
            added.append(np.array([good]))
        t = np.unique(np.concatenate([t, *added]))
        t = t[(t >= t_lo) & (t <= t_hi)]
        g = own_g(surface, p, d, t)
        finite = np.isfinite(g)

    roots: list[float] = []
    both = finite[:-1] & finite[1:]
    with np.errstate(invalid="ignore"):
        change = both & (np.sign(g[:-1]) * np.sign(g[1:]) < 0.0)
    for i in np.flatnonzero(change):
        roots.append(_bisect(fn, float(t[i]), float(t[i + 1]), float(g[i])))
    roots.extend(float(v) for v in t[finite & (g == 0.0)])
    # same-sign local extrema toward zero
    ag = np.abs(g)
    with np.errstate(invalid="ignore"):
        low = (
            finite[1:-1]
            & finite[:-2]
            & finite[2:]
            & (ag[1:-1] <= ag[:-2])
            & (ag[1:-1] <= ag[2:])
            & (np.sign(g[:-2]) == np.sign(g[1:-1]))
            & (np.sign(g[2:]) == np.sign(g[1:-1]))
            & (g[1:-1] != 0.0)
        )
    for i in np.flatnonzero(low) + 1:
        sign = 1.0 if g[i] > 0.0 else -1.0
        te, ge = _golden_extremum(fn, float(t[i - 1]), float(t[i + 1]), sign)
        if ge == ge and sign * ge < 0.0:
            roots.append(_bisect(fn, float(t[i - 1]), te, float(g[i - 1])))
            roots.append(_bisect(fn, te, float(t[i + 1]), float(ge)))
    return sorted(roots)


def own_grad(surface: Surface, x: float, y: float) -> tuple[float, float]:
    """(dz/dx, dz/dy) at one point, from the formulas (no finite difference)."""
    kind = surface.kind
    if kind in PLANE_KINDS:
        return 0.0, 0.0
    c, k = surface.curv, surface.conic
    parm = dict(surface.parm)
    s = y * y if kind == "TOROIDAL" else x * x + y * y
    q = math.sqrt(max(1.0 - (1.0 + k) * c * c * s, 0.0))
    if q == 0.0:
        return math.inf, math.inf
    dz = c / (1.0 + q) + c**3 * (1.0 + k) * s / (2.0 * q * (1.0 + q) ** 2)
    if kind == "EVENASPH":
        for i in range(1, 9):
            dz += i * parm.get(i, 0.0) * s ** (i - 1)
    elif kind == "TOROIDAL":
        for i in range(1, 8):
            dz += i * parm.get(i + 1, 0.0) * s ** (i - 1)
    elif kind == "ODDASPHE" and s > 0.0:
        r = math.sqrt(s)
        for i in range(1, 9):
            dz += parm.get(i, 0.0) * i * r ** (i - 2) / 2.0
    if kind == "TOROIDAL":
        return 0.0, 2.0 * y * dz
    return 2.0 * x * dz, 2.0 * y * dz


# --- near-tangent and grazing ray construction ---------------------------------------------------------------------


@dataclass(frozen=True)
class TangentRay:
    p: np.ndarray  # local start
    d: np.ndarray  # local unit direction
    t_c: float  # ray parameter of the closest approach to the tangent point
    target_chord: float  # designed chord length (mm); the truth comes from the root search
    curvature: float  # signed second derivative of g along the ray at the tangent point


def tangent_frame(surface: Surface, x0: float, y0: float, h: float = 1e-5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(point on the surface, unit normal, unit tangent basis e1 as column array e1,e2 stacked)."""
    z0 = float(own_sag(surface, np.asarray(x0), np.asarray(y0)))
    zx = float(
        own_sag(surface, np.asarray(x0 + h), np.asarray(y0)) - own_sag(surface, np.asarray(x0 - h), np.asarray(y0))
    )
    zy = float(
        own_sag(surface, np.asarray(x0), np.asarray(y0 + h)) - own_sag(surface, np.asarray(x0), np.asarray(y0 - h))
    )
    gx, gy = zx / (2.0 * h), zy / (2.0 * h)
    nrm = np.array([-gx, -gy, 1.0])
    nrm /= np.linalg.norm(nrm)
    e1 = np.array([1.0, 0.0, gx])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(nrm, e1)
    return np.array([x0, y0, z0]), nrm, np.stack([e1, e2])


def near_tangent(
    surface: Surface,
    x0: float,
    y0: float,
    azimuth: float,
    chord: float,
    lead: float,
) -> TangentRay | None:
    """A ray designed to cut the surface in a chord of about ``chord`` mm near (x0, y0): tangent there with the given
    azimuth in the tangent plane, shifted along the normal by the sagitta toward the side the surface curves to.
    Start ``lead`` mm before the tangent point. None where the curve along the ray is flat (no double root)."""
    point, nrm, basis = tangent_frame(surface, x0, y0)
    tau = math.cos(azimuth) * basis[0] + math.sin(azimuth) * basis[1]
    h = max(1e-3, min(0.05, 0.2 * chord + 1e-3))

    def along(s: float) -> float:
        q = point + s * tau
        return float(q[2] - own_sag(surface, np.asarray(q[0]), np.asarray(q[1])))

    g0, gp, gm = along(0.0), along(h), along(-h)
    if not (g0 == g0 and gp == gp and gm == gm):
        return None
    kappa = (gp + gm - 2.0 * g0) / (h * h)  # d²g/ds² of the tangent line
    if abs(kappa) < 1e-9:
        return None
    # chord c at g'' = kappa needs g(0) = −kappa c²/8 at the closest point; along the normal, g changes by nrm_z-ish
    dgdn = (
        nrm[2]
        - float(
            own_sag(surface, np.asarray(point[0] + 1e-6 * nrm[0]), np.asarray(point[1] + 1e-6 * nrm[1]))
            - own_sag(surface, np.asarray(point[0]), np.asarray(point[1]))
        )
        / 1e-6
    )
    if dgdn == 0.0:
        return None
    shift = (-kappa * chord * chord / 8.0) / dgdn
    start = point + shift * nrm - lead * tau
    return TangentRay(start, tau, lead, chord, kappa)


# --- exact sequential trace (mpmath) -------------------------------------------------------------------------------


class ExactTrace:
    """Sequential trace at 60 digits on one lens, in the same frame rules as ``frames.py`` docstring (SCBD ``keep``).

    Each call traces one ray through ``surfaces[start:]`` by polishing with Newton from a float guess per surface. The
    guess only names the root; the value is exact to the working precision."""

    def __init__(self, system: LensSystem, media: tuple[float, ...], dps: int = 60) -> None:
        import mpmath as mp

        self.mp = mp
        mp.mp.dps = dps
        self.system = system
        self.media = [mp.mpf(m) for m in media]
        self.tol = mp.mpf(10) ** (-(dps - 12))
        self.frames = self._frames()

    # 3-vectors are lists of mpf; a rigid map is (R as list of rows, o)
    def _rot(self, axis: int, deg: float):
        mp = self.mp
        r = [[mp.mpf(1 if i == j else 0) for j in range(3)] for i in range(3)]
        if deg == 0.0:
            return r
        a = mp.radians(mp.mpf(deg))
        c, s = mp.cos(a), mp.sin(a)
        i, j = [(1, 2), (2, 0), (0, 1)][axis]
        r[i][i], r[i][j], r[j][i], r[j][j] = c, -s, s, c
        return r

    @staticmethod
    def _mm(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    @staticmethod
    def _mv(a, v):
        return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]

    def _compose(self, a, b):
        return self._mm(a[0], b[0]), [x + y for x, y in zip(self._mv(a[0], b[1]), a[1], strict=True)]

    def _decenter(self, d):
        mp = self.mp
        ident = [[mp.mpf(1 if i == j else 0) for j in range(3)] for i in range(3)]
        zero = [mp.mpf(0)] * 3
        shift = (ident, [mp.mpf(d.dx), mp.mpf(d.dy), mp.mpf(0)])
        if d.order == 0:
            tilt = self._mm(self._mm(self._rot(0, d.tx_deg), self._rot(1, d.ty_deg)), self._rot(2, d.tz_deg))
            return self._compose(shift, (tilt, zero))
        tilt = self._mm(self._mm(self._rot(2, d.tz_deg), self._rot(1, d.ty_deg)), self._rot(0, d.tx_deg))
        return self._compose((tilt, zero), shift)

    def _frames(self):
        """Local→global (R, o) per surface index, from surface 1 on (P_1 = identity)."""
        from optray.contracts.zmx_types import Decenter

        mp = self.mp
        ident = [[mp.mpf(1 if i == j else 0) for j in range(3)] for i in range(3)]
        pre = (ident, [mp.mpf(0)] * 3)
        out = {}
        for s in self.system.surfaces[1:]:
            at = (ident, [mp.mpf(0)] * 3) if s.before is None else self._decenter(s.before)
            if s.kind == "COORDBRK":
                dx, dy, tx, ty, tz, order = s.parm_dense(6)
                at = self._compose(at, self._decenter(Decenter(dx, dy, tx, ty, tz, 0 if order == 0.0 else 1)))
            here = self._compose(pre, at)
            out[s.index] = here
            post = here if s.after is None else self._compose(here, self._decenter(s.after))
            th = mp.mpf(s.thickness)
            pre = (post[0], [post[1][i] + post[0][i][2] * th for i in range(3)])
        return out

    def sag(self, s: Surface, x, y):
        """(z, dz/dx, dz/dy) in mp."""
        mp = self.mp
        if s.kind in PLANE_KINDS:
            return mp.mpf(0), mp.mpf(0), mp.mpf(0)
        c, k = mp.mpf(s.curv), mp.mpf(s.conic)
        parm = {i: mp.mpf(v) for i, v in s.parm}
        ss = y * y if s.kind == "TOROIDAL" else x * x + y * y
        q = mp.sqrt(1 - (1 + k) * c * c * ss)
        z = c * ss / (1 + q)
        dz_ds = c / (1 + q) + c**3 * (1 + k) * ss / (2 * q * (1 + q) ** 2)
        if s.kind == "EVENASPH":
            for i in range(1, 9):
                a = parm.get(i, 0)
                if a:
                    z += a * ss**i
                    dz_ds += i * a * ss ** (i - 1)
        elif s.kind == "TOROIDAL":
            for i in range(1, 8):
                a = parm.get(i + 1, 0)
                if a:
                    z += a * ss**i
                    dz_ds += i * a * ss ** (i - 1)
        elif s.kind == "ODDASPHE":
            r = mp.sqrt(ss)
            for i in range(1, 9):
                a = parm.get(i, 0)
                if a:
                    z += a * r**i
                    if r > 0:
                        dz_ds += a * i * r ** (i - 2) / 2
        if s.kind == "TOROIDAL":
            return z, mp.mpf(0), 2 * y * dz_ds
        return z, 2 * x * dz_ds, 2 * y * dz_ds

    def to_local(self, k: int, p, d):
        r, o = self.frames[k]
        rel = [p[i] - o[i] for i in range(3)]
        return (
            [sum(r[i][j] * rel[i] for i in range(3)) for j in range(3)],
            [sum(r[i][j] * d[i] for i in range(3)) for j in range(3)],
        )

    def to_global(self, k: int, p, d):
        r, o = self.frames[k]
        return (
            [sum(r[i][j] * p[j] for j in range(3)) + o[i] for i in range(3)],
            [sum(r[i][j] * d[j] for j in range(3)) for i in range(3)],
        )

    def root(self, s: Surface, p, d, t_guess):
        """Newton from ``t_guess`` in the local frame. Returns (t, x, y, z, gx, gy)."""
        mp = self.mp
        t = mp.mpf(t_guess)
        if s.kind in PLANE_KINDS or (s.kind == "STANDARD" and s.curv == 0.0):
            t = -p[2] / d[2]
            return t, p[0] + t * d[0], p[1] + t * d[1], mp.mpf(0), mp.mpf(0), mp.mpf(0)
        for _ in range(200):
            x, y, z = p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2]
            zs, gx, gy = self.sag(s, x, y)
            g = z - zs
            den = d[2] - gx * d[0] - gy * d[1]
            dt = -g / den
            t += dt
            if abs(dt) < self.tol:
                break
        else:
            raise ArithmeticError("exact Newton did not converge")
        x, y, z = p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2]
        zs, gx, gy = self.sag(s, x, y)
        return t, x, y, z, gx, gy

    def trace(self, p0, d0, t_guesses):
        """``t_guesses`` per traced surface (index → local guess). Returns dict index → (pos, dir, opl, t) as mpf lists.

        Starts in the medium before the first surface in ``t_guesses``; the input direction is normalised here."""
        mp = self.mp
        p = [mp.mpf(float(v)) for v in p0]
        d = [mp.mpf(float(v)) for v in d0]
        nd = mp.sqrt(sum(v * v for v in d))
        d = [v / nd for v in d]
        o = mp.mpf(0)
        out = {}
        indices = sorted(t_guesses)
        for k in indices:
            s = self.system.surfaces[k]
            n1 = self.media[k - 1] if k >= 1 else self.media[0]
            n2 = self.media[k]
            pl, dl = self.to_local(k, p, d)
            t, x, y, z, gx, gy = self.root(s, pl, dl, t_guesses[k])
            o += n1 * t
            hit = [x, y, z]
            if s.kind == "COORDBRK" or (not s.is_mirror and n1 == n2):
                dn = dl
            else:
                nv = [-gx, -gy, mp.mpf(1)]
                nn = mp.sqrt(sum(v * v for v in nv))
                nv = [v / nn for v in nv]
                c = sum(dl[i] * nv[i] for i in range(3))
                if s.is_mirror:
                    dn = [dl[i] - 2 * c * nv[i] for i in range(3)]
                else:
                    if c < 0:
                        nv = [-v for v in nv]
                        c = -c
                    mu = n1 / n2
                    kk = 1 - mu * mu * (1 - c * c)
                    if kk < 0:
                        raise ArithmeticError("TIR in the exact trace")
                    w = mp.sqrt(kk) - mu * c
                    dn = [mu * dl[i] + w * nv[i] for i in range(3)]
            p, d = self.to_global(k, hit, dn)
            out[k] = (list(p), list(d), o, t)
        return out


# --- extents, rays and the sequential-equivalent filter, all from the plan's words (§3.1 rows, line 410) -----------


def physical(system: LensSystem, k: int) -> bool:
    """False for COORDBRK (plan: not in the table) and surface 0."""
    return k >= 1 and system.surfaces[k].kind != "COORDBRK"


def own_extent(system: LensSystem, k: int) -> tuple[str, float, float, float, float] | None:
    """Physical extent of surface ``k`` per plan line 158: explicit aperture bound, else non-auto semi-diameter, else
    that value of the same glass section. Auto DIAM is not an extent. None for image planes and air-air surfaces with
    no aperture (compared in E6, no extent) and where nothing states one (the plan's 3w needs a source).

    Returns (shape, a, b, cx, cy), shape "circ" or "rect", centre at the aperture centre."""
    surfaces = system.surfaces
    s = surfaces[k]
    last = len(surfaces) - 1
    clear = [a for a in s.apertures if not a.obscuration]
    if clear:
        a = clear[0]
        if a.kind == "circ":
            return "circ", a.a, a.a, a.dx, a.dy
        return "rect", a.a, a.b, a.dx, a.dy
    before_air = surfaces[k - 1].glass_name is None
    after_air = s.glass_name is None
    if k == last or (before_air and after_air and not s.is_mirror):
        return None
    if not s.semi_diameter_auto and s.semi_diameter > 0.0:
        return "circ", s.semi_diameter, s.semi_diameter, 0.0, 0.0
    # same glass section: neighbours sharing the glass on this surface's glass side
    for j in (k - 1, k + 1):
        if 1 <= j <= last and surfaces[j].kind != "COORDBRK":
            o = surfaces[j]
            shared = (j == k - 1 and not before_air) or (j == k + 1 and not after_air)
            if shared:
                clear_o = [a for a in o.apertures if not a.obscuration]
                if clear_o:
                    a = clear_o[0]
                    if a.kind == "circ":
                        return "circ", a.a, a.a, a.dx, a.dy
                    return "rect", a.a, a.b, a.dx, a.dy
                if not o.semi_diameter_auto and o.semi_diameter > 0.0:
                    return "circ", o.semi_diameter, o.semi_diameter, 0.0, 0.0
    return None


def inside_extent(ext: tuple[str, float, float, float, float], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    shape, a, b, cx, cy = ext
    if shape == "circ":
        return (x - cx) ** 2 + (y - cy) ** 2 <= a * a
    return (np.abs(x - cx) <= a) & (np.abs(y - cy) <= b)


def entrance_radius(system: LensSystem) -> float:
    """Largest stated extent, or half the ENPD, or 5 mm."""
    r = 0.0
    for k in range(1, len(system.surfaces)):
        ext = own_extent(system, k)
        if ext is not None:
            r = max(r, math.hypot(ext[1], ext[2]) if ext[0] == "rect" else ext[1])
    if r == 0.0 and system.enpd_mm:
        r = 0.5 * system.enpd_mm
    return r if r > 0.0 else 5.0


def own_rays(system: LensSystem, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pos, dir, family) with ``n`` rays per family: 0 collimated fans at fixed fields, 1 point sources on and off
    axis, 2 random start and direction over the forward hemisphere. The first surface vertex is the global origin."""
    rng = np.random.default_rng(seed)
    r_in = entrance_radius(system)
    pos, dirs, fam = [], [], []
    # 0: collimated, fields 0..75 deg
    fields = np.radians([0.0, 0.5, 2.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 75.0])
    th = rng.choice(fields, n)
    az = rng.uniform(0.0, 2.0 * np.pi, n)
    d = np.stack([np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), np.cos(th)], axis=1)
    rho = 1.3 * r_in * np.sqrt(rng.uniform(0.0, 1.0, n))
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    target = np.stack([rho * np.cos(phi), rho * np.sin(phi), np.zeros(n)], axis=1)
    pos.append(target - (10.0 + 2.0 * r_in) * d / np.maximum(d[:, 2:3], 0.2))
    dirs.append(d)
    fam.append(np.zeros(n, dtype=np.int8))
    # 1: point sources 1..1000 mm in front
    u = 10.0 ** rng.uniform(0.0, 3.0, n) + 0.2 * r_in
    src = np.stack([rng.normal(0.0, 0.3 * r_in, n), rng.normal(0.0, 0.3 * r_in, n), -u], axis=1)
    rho = 1.1 * r_in * np.sqrt(rng.uniform(0.0, 1.0, n))
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    target = np.stack([rho * np.cos(phi), rho * np.sin(phi), np.zeros(n)], axis=1)
    d = target - src
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    pos.append(src)
    dirs.append(d)
    fam.append(np.ones(n, dtype=np.int8))
    # 2: random over the forward hemisphere
    z = rng.uniform(0.0, 1.0, n)
    az = rng.uniform(0.0, 2.0 * np.pi, n)
    st = np.sqrt(1.0 - z * z)
    d = np.stack([st * np.cos(az), st * np.sin(az), z], axis=1)
    rho = 1.3 * r_in * np.sqrt(rng.uniform(0.0, 1.0, n))
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    p = np.stack([rho * np.cos(phi), rho * np.sin(phi), -rng.uniform(0.5, 3.0 * r_in, n)], axis=1)
    pos.append(p)
    dirs.append(d)
    fam.append(np.full(n, 2, dtype=np.int8))
    return np.concatenate(pos), np.concatenate(dirs), np.concatenate(fam)


@dataclass
class SeqRun:
    """v1.1 ``trace`` on a ray set with the plan's filter applied by this module, not by the code under test."""

    pos: np.ndarray  # (rows, N, 3)
    dir: np.ndarray
    opl: np.ndarray
    fail: np.ndarray
    valid: np.ndarray
    in_range: np.ndarray
    forward: np.ndarray
    start_surface: int

    @property
    def equivalent(self) -> np.ndarray:
        return self.valid & self.in_range & self.forward


def seq_run(system: LensSystem, media_wl: float, pos: np.ndarray, d: np.ndarray, start_surface: int = 1) -> SeqRun:
    """``trace`` from ``start_surface``, then: in range on every surface that has an extent, TIR-free (``valid``), and
    t > 0 on every hop between physical surfaces. COORDBRK rows are not hops."""
    from optray.contracts.optics_types import RayBundle
    from optray.geometry.frames import surface_frames
    from optray.trace.tracer import trace

    res = trace(
        system, RayBundle(pos=pos, dir=d, wl_um=media_wl), default_glass_provider(), start_surface=start_surface
    )
    frames = surface_frames(system)
    n = pos.shape[0]
    in_range = np.ones(n, dtype=bool)
    forward = np.ones(n, dtype=bool)
    prev_row = 0
    with np.errstate(invalid="ignore"):
        for row, surface in enumerate(system.surfaces[start_surface:], start=1):
            k = surface.index
            if not physical(system, k):
                continue
            hop = np.sum((res.pos[row] - res.pos[prev_row]) * res.dir[prev_row], axis=1)
            forward &= hop > 0.0
            prev_row = row
            ext = own_extent(system, k)
            if ext is not None:
                m = np.array(frames[k].matrix)
                local = (res.pos[row] - m[:3, 3]) @ m[:3, :3]
                in_range &= inside_extent(ext, local[:, 0], local[:, 1])
    return SeqRun(res.pos, res.dir, res.opl, res.fail_reason, res.valid, in_range, forward, start_surface)
