"""Rebuild every reference scene of ``tests/data/bench_scenes.py`` with an independent ray kernel.

The kernel below shares no code with ``optray`` or ``bench_scenes``: plain 3-D rays, nearest surface with
``t > 1e-7`` mm (plan §3.1), ideal mirror and splitter, Snell refraction with a Sellmeier N-BK7, sag and Newton for
the conic/asphere read directly from the ZMX text, and the plan's ideal-lens rule ``t′ = t − h/f``.

Each relation lives in a ``check_*`` function so that the positive test and its planted defect run the same code
(preamble rule 5). A scene number that breaks a rule is pinned here with its gap ID from ``PLAN_GAPS``, so changing it
fails the pin instead of passing silently. The numbers in ``PLAN_GAPS`` and ``RESOLVED_GAPS`` are all asserted here.

Re-run: ``uv run pytest tests/unit/infra/test_bench_scenes.py -n 1``.

Checked range: all ``SCAN_CASES`` (α 0.1 to 2 mrad, d 0 to 2.2 mm, Δ_t −0.008 to 2.933 mm, L 1 to 10 mm, h 0.1 to 5 mm).
Not checked: diffraction. Rays only: a Gaussian beam is a 5 w ray ring, ``mutual_v_estimate`` and
``gaussian_beam_visibilities`` are ray and Gaussian models, and the visibility integrals skip the emitter's short axis
(plan §6.4 writes them in 1-D).
"""

from __future__ import annotations

import ast
import json
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from tests.data import bench_scenes
from tests.data.bench_scenes import (
    AL100200G,
    E1G_IDEAL_LENS,
    HENE_UM,
    INPUT_TILT_LIMIT,
    LA1131,
    LED_UM,
    NG_BK7_530,
    PLAN_GAPS,
    RESOLVED_GAPS,
    SCAN_CASES,
    LensValues,
    Scene,
    all_cases,
    beam_shift_mm,
    d_for_u_um,
    delta_t_for_opd_mm,
    e1b_parity,
    e1g_pair,
    field_half_window_mm,
    input_tilt_phase,
    resolve,
    s_d,
    s_ev,
    s_ev_lowtilt,
    s_l,
    s_l_al,
    s_l_b,
    s_li,
    s_mich_l,
    s_ml,
    s_mz_l,
    s_s,
    s_t,
    s_ts,
    s_w,
    s_w_lowtilt,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
ZMX_DIR = REPO_ROOT / "tests" / "data" / "zmx"

T_EPS = 1e-7
AIR = 1.0
BK7_B = (1.03961212, 0.231792344, 1.01046945)  # SCHOTT N-BK7 datasheet
BK7_C = (0.00600069867, 0.0200179144, 103.560653)
# The rule's boundary: a part radius of exactly 5 w counts as containing the beam. Second-order effects on such a part
# (a tilted mirror's 1/cos α, an emitter's 5 µm short axis) reach at most 1e-3 w; the smallest real shortfall is 6e-3 w.
FIVE_W = 5.0 * (1.0 - 2e-4)


def n_bk7(wl_um: float) -> float:
    w2 = wl_um * wl_um
    return math.sqrt(1.0 + sum(b * w2 / (w2 - c) for b, c in zip(BK7_B, BK7_C, strict=True)))


def n_group_bk7(wl_um: float, h: float = 1e-4) -> float:
    return n_bk7(wl_um) - wl_um * (n_bk7(wl_um + h) - n_bk7(wl_um - h)) / (2.0 * h)


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _step(a, t, b):
    return (a[0] + t * b[0], a[1] + t * b[1], a[2] + t * b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _hat(v):
    r = math.sqrt(_dot(v, v))
    return (v[0] / r, v[1] / r, v[2] / r)


def _dist(a, b):
    return math.sqrt(_dot(_sub(a, b), _sub(a, b)))


@dataclass(frozen=True)
class Prescription:
    """First surface and thickness of a plano-convex singlet as the ZMX text gives them."""

    curv: float
    conic: float
    a4: float
    a6: float
    thickness_mm: float
    semi_diameter_mm: float


def read_singlet(name: str) -> Prescription:
    raw = (ZMX_DIR / name).read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8")
    fields: dict[str, list[str]] = {}
    surf = -1
    for line in text.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "SURF":
            surf = int(words[1])
        elif surf == 1 and words[0] in ("CURV", "CONI", "DISZ", "DIAM"):
            fields[words[0]] = words[1:]
        elif surf == 1 and words[0] == "PARM":
            fields[f"PARM{words[1]}"] = words[2:]
    return Prescription(
        curv=float(fields["CURV"][0]),
        conic=float(fields.get("CONI", ["0"])[0]),
        a4=float(fields.get("PARM2", ["0"])[0]),
        a6=float(fields.get("PARM3", ["0"])[0]),
        thickness_mm=float(fields["DISZ"][0]),
        semi_diameter_mm=float(fields["DIAM"][0]),
    )


def paraxial_lens(name: str, wl_um: float) -> tuple[float, float, float]:
    """(EFL, BFL with the curved face first, thickness) of a plano-convex singlet from its ZMX numbers."""
    rx = read_singlet(name)
    n = n_bk7(wl_um)
    efl = 1.0 / ((n - 1.0) * rx.curv)
    return efl, efl - rx.thickness_mm / n, rx.thickness_mm


@dataclass
class Surf:
    pid: str
    kind: str  # mirror, splitter, ideal, glass, det
    c: tuple
    n: tuple
    r: float = 0.0
    f: float = 0.0
    index: float = 1.0
    rx: Prescription | None = None  # curved glass face
    u: tuple = (0.0, 0.0, 0.0)
    v: tuple = (0.0, 0.0, 0.0)
    hw: float = 0.0


def _hit_plane(s: Surf, p, d):
    den = _dot(d, s.n)
    if abs(den) < 1e-14:
        return None
    t = _dot(_sub(s.c, p), s.n) / den
    if t <= T_EPS:
        return None
    q = _step(p, t, d)
    e = _sub(q, s.c)
    if s.kind == "det":
        if abs(_dot(e, s.u)) > s.hw or abs(_dot(e, s.v)) > s.hw:
            return None
    elif _dot(e, e) > s.r * s.r:
        return None
    return t, q, s.n


def _hit_curved(s: Surf, p, d):
    rx = s.rx
    den = _dot(d, s.n)
    t = _dot(_sub(s.c, p), s.n) / den if abs(den) > 1e-14 else 0.0
    kk = 1.0 + rx.conic
    for _ in range(16):
        q = _step(p, t, d)
        e = _sub(q, s.c)
        z = _dot(e, s.n)
        rho = _dot(e, e) - z * z
        arg = 1.0 - kk * rx.curv * rx.curv * rho
        if arg <= 0.0:
            return None
        root = math.sqrt(arg)
        sag = rx.curv * rho / (1.0 + root) + rx.a4 * rho * rho + rx.a6 * rho * rho * rho
        slope = rx.curv / (2.0 * root) + 2.0 * rx.a4 * rho + 3.0 * rx.a6 * rho * rho
        dt = (z - sag) / (den - 2.0 * slope * _dot(_step(e, -z, s.n), d))
        t -= dt
        if abs(dt) < 1e-12:
            break
    else:
        return None  # no root: a paraboloid has no domain limit, so a ray beside it never converges
    if t <= T_EPS:
        return None
    q = _step(p, t, d)
    e = _sub(q, s.c)
    z = _dot(e, s.n)
    rho = _dot(e, e) - z * z
    if rho > s.r * s.r:
        return None
    root = math.sqrt(1.0 - kk * rx.curv * rx.curv * rho)
    slope = rx.curv / (2.0 * root) + 2.0 * rx.a4 * rho + 3.0 * rx.a6 * rho * rho
    return t, q, _hat(_step(s.n, -2.0 * slope, _step(e, -z, s.n)))


def _reflect(d, n):
    return _step(d, -2.0 * _dot(d, n), n)


def _refract(d, nrm, n1, n2):
    if _dot(d, nrm) > 0.0:
        nrm = (-nrm[0], -nrm[1], -nrm[2])
    c = -_dot(d, nrm)
    eta = n1 / n2
    k = 1.0 - eta * eta * (1.0 - c * c)
    if k < 0.0:
        return None
    return _step((eta * d[0], eta * d[1], eta * d[2]), eta * c - math.sqrt(k), nrm)


def _ideal(s: Surf, q, d):
    """t′ = t − h/f in the lens's local slopes; chief OPL −h²/(2f) (plan §3.2)."""
    den = _dot(d, s.n)
    sign = 1.0 if den > 0.0 else -1.0
    h = _sub(q, s.c)
    perp = _step(d, -den, s.n)
    slope = tuple(perp[i] / abs(den) - h[i] / s.f for i in range(3))
    return _hat(_step(slope, sign, s.n)), -_dot(h, h) / (2.0 * s.f)


@dataclass(frozen=True)
class Leaf:
    path: tuple[str, ...]
    detector: str | None
    q: tuple
    d: tuple
    opl: float


def trace(surfs: list[Surf], p, d, n=AIR, path=(), opl=0.0, out=None, depth=0) -> list[Leaf]:
    if out is None:
        out = []
    if depth > 32:
        out.append(Leaf((*path, "DEEP"), None, p, d, opl))
        return out
    best = None
    best_t = math.inf
    for s in surfs:
        hit = _hit_curved(s, p, d) if s.rx is not None else _hit_plane(s, p, d)
        if hit is not None and hit[0] < best_t:
            best, best_t = (s, hit), hit[0]
    if best is None:
        out.append(Leaf((*path, "ESC"), None, p, d, opl))
        return out
    s, (t, q, nrm) = best
    opl += n * t
    if s.kind == "det":
        out.append(Leaf((*path, s.pid), s.pid, q, d, opl))
    elif s.kind == "mirror":
        trace(surfs, q, _reflect(d, nrm), n, (*path, f"{s.pid}:R"), opl, out, depth + 1)
    elif s.kind == "splitter":
        trace(surfs, q, _reflect(d, nrm), n, (*path, f"{s.pid}:R"), opl, out, depth + 1)
        trace(surfs, q, d, n, (*path, f"{s.pid}:T"), opl, out, depth + 1)
    elif s.kind == "ideal":
        d2, extra = _ideal(s, q, d)
        trace(surfs, q, d2, n, (*path, f"{s.pid}:P"), opl + extra, out, depth + 1)
    else:  # glass: a pass counts once, on entry
        n2 = s.index if n == AIR else AIR
        d2 = _refract(d, nrm, n, n2)
        if d2 is None:
            out.append(Leaf((*path, "TIR"), None, q, d, opl))
        else:
            token = (f"{s.pid}:P",) if n == AIR else ()
            trace(surfs, q, d2, n2, (*path, *token), opl, out, depth + 1)
    return out


def resolved(scene: Scene) -> Scene:
    """Fill the scene's lens rule from the kernel's own lens numbers."""
    if scene.rule is None:
        return scene
    efl, bfl, tc = paraxial_lens(scene.rule.zmx, scene.rule.wl_um)
    return resolve(scene, LensValues(efl_mm=efl, bfl_mm=bfl, thickness_mm=tc))


def build_surfaces(scene: Scene, wl_um: float | None = None, unbounded_detector: bool = False) -> list[Surf]:
    wl = scene.source.wl_um if wl_um is None else wl_um
    surfs: list[Surf] = []
    for part in scene.parts:
        c, n = part.position, part.normal
        if part.kind in ("mirror", "splitter"):
            surfs.append(Surf(part.id, part.kind, c, n, part.radius_mm))
        elif part.kind == "lens_ideal":
            surfs.append(Surf(part.id, "ideal", c, n, part.radius_mm, f=part.params["f_mm"]))
        elif part.kind == "plate":
            back = _step(c, part.params["thickness_mm"], n)
            surfs.append(Surf(part.id, "glass", c, n, part.radius_mm, index=n_bk7(wl)))
            surfs.append(Surf(part.id, "glass", back, n, part.radius_mm, index=n_bk7(wl)))
        elif part.kind == "lens_zmx":
            rx = read_singlet(part.params["zmx"])
            back = _step(c, rx.thickness_mm, n)
            surfs.append(Surf(part.id, "glass", c, n, part.radius_mm, index=n_bk7(wl), rx=rx))
            surfs.append(Surf(part.id, "glass", back, n, part.radius_mm, index=n_bk7(wl)))
        else:
            raise AssertionError(f"unknown part kind {part.kind}")
    for det in scene.detectors:
        hw = 1e4 if unbounded_detector else det.half_width_mm
        surfs.append(
            Surf(det.id, "det", det.position, det.normal, u=det.u_axis, v=_cross(det.normal, det.u_axis), hw=hw)
        )
    return surfs


def source_frame(src):
    return src.x_axis, _cross(src.direction, src.x_axis), src.direction


def emitter_points(src) -> list[tuple[float, float]]:
    if src.kind != "led" or src.emitter_mm == (0.0, 0.0):
        return [(0.0, 0.0)]
    ax, ay = src.emitter_mm[0] / 2.0, src.emitter_mm[1] / 2.0
    return [(0.0, 0.0), (ax, ay), (ax, -ay), (-ax, ay), (-ax, -ay)]


def chief_ray(src, xe: float = 0.0, ye: float = 0.0):
    """The beam axis of one emitter point: the emission pattern is about +z (plan F41, ``sources/led.py``)."""
    ex, ey, ez = source_frame(src)
    return _step(_step(src.position, xe, ex), ye, ey), ez


def beam_rays(src, r_over_w: float, n_phi: int = 24):
    """Rays at ``r_over_w`` beam radii: parallel for a laser, slope ``r_over_w·θ`` from each LED emitter corner."""
    ex, ey, ez = source_frame(src)
    rays = []
    for xe, ye in emitter_points(src):
        p0, _ = chief_ray(src, xe, ye)
        for k in range(n_phi):
            cu, cv = math.cos(2.0 * math.pi * k / n_phi), math.sin(2.0 * math.pi * k / n_phi)
            if src.kind == "laser":
                rays.append((_step(_step(p0, r_over_w * src.w_mm * cu, ex), r_over_w * src.w_mm * cv, ey), ez))
            else:
                t = r_over_w * src.theta_rad
                rays.append((p0, _hat(_step(_step(ez, t * cu, ex), t * cv, ey))))
    return rays


def contains_beam(scene: Scene, r_over_w: float, n_phi: int = 24) -> bool:
    """Every ray at ``r_over_w`` reaches an unbounded detector along every arm path."""
    surfs = build_surfaces(scene, unbounded_detector=True)
    wanted = {a.path for a in scene.arms}
    return all(
        wanted <= {leaf.path for leaf in trace(surfs, p, d)} for p, d in beam_rays(scene.source, r_over_w, n_phi)
    )


def clip_radius(scene: Scene, r_max: float = 8.0, n_phi: int = 48) -> float:
    """Largest r/w for which ``contains_beam`` holds, by bisection (resolution 5e-4)."""
    if contains_beam(scene, r_max, n_phi):
        return r_max
    lo, hi = 0.0, r_max
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if contains_beam(scene, mid, n_phi) else (lo, mid)
    return lo


def with_radius(scene: Scene, **radii: float) -> Scene:
    return replace(scene, parts=tuple(replace(p, radius_mm=radii.get(p.id, p.radius_mm)) for p in scene.parts))


def required_radius(scene: Scene, part_id: str, lo: float, hi: float) -> float:
    """Smallest radius of ``part_id`` that contains the beam at 5 w, other parts unchanged."""
    assert contains_beam(with_radius(scene, **{part_id: hi}), FIVE_W, 48)
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if contains_beam(with_radius(scene, **{part_id: mid}), FIVE_W, 48) else (mid, hi)
    return hi


def chief_leaf(scene: Scene, arm, xe: float = 0.0, ye: float = 0.0, wl_um: float | None = None) -> Leaf:
    surfs = build_surfaces(scene, wl_um, unbounded_detector=True)
    p, d = chief_ray(scene.source, xe, ye)
    leaves = [leaf for leaf in trace(surfs, p, d) if leaf.path == arm.path]
    assert leaves, f"{scene.name}: no chief along {arm.path}"
    return leaves[0]


def opd_mm(scene: Scene, arm_a, arm_b, xe: float = 0.0, ye: float = 0.0, wl_um: float | None = None) -> float:
    """OPL(a) − OPL(b) at the detector centre, each arm continued as a plane wave along its chief."""
    centre = next(d.position for d in scene.detectors if d.id == arm_a.detector)
    a, b = chief_leaf(scene, arm_a, xe, ye, wl_um), chief_leaf(scene, arm_b, xe, ye, wl_um)
    return (a.opl + _dot(_sub(centre, a.q), a.d)) - (b.opl + _dot(_sub(centre, b.q), b.d))


def group_opd_mm(scene: Scene, arm_a, arm_b, wl_um: float, h: float = 1e-4) -> float:
    """d(σ·OPD)/dσ from the dispersive chief rays."""
    hi, lo = wl_um + h, wl_um - h
    return (opd_mm(scene, arm_a, arm_b, wl_um=hi) / hi - opd_mm(scene, arm_a, arm_b, wl_um=lo) / lo) / (
        1.0 / hi - 1.0 / lo
    )


def fringe_period_um(scene: Scene, arm_a, arm_b) -> float:
    """Λ = λ / |d_a − d_b| in the detector plane, plan §6.1."""
    normal = next(d.normal for d in scene.detectors if d.id == arm_a.detector)
    a, b = chief_leaf(scene, arm_a), chief_leaf(scene, arm_b)
    diff = _sub(a.d, b.d)
    diff = _step(diff, -_dot(diff, normal), normal)
    return scene.source.wl_um / math.sqrt(_dot(diff, diff))


def moved(scene: Scene, part_id: str, delta: tuple[float, float, float]) -> Scene:
    return replace(
        scene,
        parts=tuple(replace(p, position=_step(p.position, 1.0, delta)) if p.id == part_id else p for p in scene.parts),
    )


def splitter_power(scene: Scene, arm) -> float:
    power = 1.0
    for token in arm.signature:
        if ":" in token:
            part_id, event = token.split(":")
            part = scene.part(part_id)
            if part.kind == "splitter":
                power *= part.params["R"] if event == "R" else 1.0 - part.params["R"]
    return power


def visibility_1d(opd_of_xe, a_mm: float, wl_um: np.ndarray, weights: np.ndarray, n_xe: int = 801) -> float:
    """|∫S(λ) (1/a)∫exp(i2π·OPD(x_e)/λ) dx_e dλ| over an in-plane emitter, from a polynomial fit of the chief OPD."""
    xs = (np.arange(n_xe) + 0.5) / n_xe * a_mm - a_mm / 2.0
    phase = 2.0 * np.pi * np.polyval(opd_of_xe, xs)[None, :] / (wl_um[:, None] * 1e-3)
    return float(abs(np.sum(weights[:, None] * np.mean(np.exp(1j * phase), axis=1, keepdims=True))))


def opd_polynomial(scene: Scene, arm_a, arm_b, a_mm: float, nodes: int = 7, degree: int = 4) -> np.ndarray:
    xs = np.linspace(-a_mm / 2.0, a_mm / 2.0, nodes)
    return np.polyfit(xs, [opd_mm(scene, arm_a, arm_b, xe=float(x)) for x in xs], degree)


def mutual_v_estimate(scene: Scene) -> float:
    """Ray estimate of `mutual` V at D for the lens arm (``arms[0]``) against an undisturbed Gaussian arm.

    I_a maps along the rays by energy conservation; the phase is the OPL at the hit point. Rotationally symmetric lens
    arm only. This is the independent V reference of the lens arms (``targets["v_ray"]``, RESOLVED_GAPS["G05b"]).
    """
    arm = scene.arms[0]
    w, det = scene.source.w_mm, scene.detector
    surfs = build_surfaces(scene, unbounded_detector=True)
    ex, _, ez = source_frame(scene.source)
    rows = []
    for r in np.linspace(1e-4, 3.2, 321) * w:
        leaves = [x for x in trace(surfs, _step(scene.source.position, float(r), ex), ez) if x.path == arm.path]
        rows.append((float(r), _dist(leaves[0].q, det.position), leaves[0].opl))
    r_in, r_out, opl = (np.array(col) for col in zip(*rows, strict=True))
    power = np.exp(-2.0 * r_in**2 / w**2) * r_in * np.gradient(r_in)
    area = r_out * np.gradient(r_out)
    i_a, i_b = power / area, np.exp(-2.0 * r_out**2 / w**2)
    phase = 2.0 * np.pi * (opl - opl[0]) / (scene.source.wl_um * 1e-3)
    return float(abs(np.sum(np.sqrt(i_a * i_b) * np.exp(1j * phase) * area)) / (0.5 * np.sum((i_a + i_b) * area)))


def gaussian_beam_visibilities(scene: Scene, n_e: int = 2001, n_px: int = 1025) -> tuple[float, float, float]:
    """Area V, centre-pixel V, intensity-weighted pixel V of a two-arm LED Michelson with Gaussian beams (F41 model).

    1-D along the emitter's long axis. Each arm has its own beam centre from the kernel's chief rays and its own w at
    the detector, w·√(1 + (L/zR)²) from the waist on the collimator. The phase is the chief OPD; the arms' curvature
    difference is left out (under 0.02 rad at r = w in S-EV′).
    """
    arm_a, arm_b = scene.arms
    a_mm, w, det = scene.source.emitter_mm[0], scene.source.w_mm, scene.detector
    wl_mm = scene.source.wl_um * 1e-3
    z_r = math.pi * w**2 / wl_mm
    xs = (np.arange(n_e) + 0.5) / n_e * a_mm - a_mm / 2.0
    phases = np.exp(2j * np.pi * np.polyval(opd_polynomial(scene, arm_a, arm_b, a_mm), xs) / wl_mm)
    nodes = np.linspace(-a_mm / 2.0, a_mm / 2.0, 5)
    pixels = np.linspace(-1.5 * det.half_width_mm, 1.5 * det.half_width_mm, n_px)
    beams = []
    for arm in (arm_a, arm_b):
        offsets = [_dot(_sub(chief_leaf(scene, arm, xe=float(x)).q, det.position), scene.source.x_axis) for x in nodes]
        centres = np.polyval(np.polyfit(nodes, offsets, 2), xs)
        length = chief_leaf(scene, arm).opl - scene.part("COL").params["f_mm"]
        local_w = w * math.sqrt(1.0 + (length / z_r) ** 2)
        beams.append(np.exp(-((pixels[:, None] - centres[None, :]) ** 2) / local_w**2))
    product = beams[0] * beams[1] * phases[None, :]
    mean = 0.5 * (beams[0] ** 2 + beams[1] ** 2).sum(axis=1)
    v_map = np.abs(product.sum(axis=1)) / mean
    return float(abs(product.sum()) / mean.sum()), float(v_map[n_px // 2]), float((mean * v_map).sum() / mean.sum())


def discs_intersect(a, b) -> bool:
    """Exact test of two flat discs, each (centre, unit normal, radius)."""
    ca, na, ra = a
    cb, nb, rb = b
    line = _cross(na, nb)
    if _dot(line, line) < 1e-18:
        return abs(_dot(_sub(cb, ca), na)) < 1e-9 and _dist(ca, cb) < ra + rb
    cos_ab = _dot(na, nb)
    on_a = _step(nb, -cos_ab, na)
    p = _step(ca, _dot(_sub(cb, ca), nb) / (1.0 - cos_ab * cos_ab), on_a)
    u = _hat(line)
    spans = []
    for c, r in ((ca, ra), (cb, rb)):
        t0 = _dot(_sub(c, p), u)
        foot = _step(p, t0, u)
        if _dist(c, foot) >= r:
            return False
        half = math.sqrt(r * r - _dist(c, foot) ** 2)
        spans.append((t0 - half, t0 + half))
    return max(spans[0][0], spans[1][0]) < min(spans[0][1], spans[1][1])


def scene_discs(scene: Scene) -> list[tuple[str, tuple]]:
    discs = []
    for part in scene.parts:
        discs.append((part.id, (part.position, part.normal, part.radius_mm)))
        if part.kind == "plate":
            discs.append(
                (part.id, (_step(part.position, part.params["thickness_mm"], part.normal), part.normal, part.radius_mm))
            )
        elif part.kind == "lens_zmx":
            tc = read_singlet(part.params["zmx"]).thickness_mm
            discs.append((part.id, (_step(part.position, tc, part.normal), part.normal, part.radius_mm)))
    for det in scene.detectors:
        discs.append((det.id, (det.position, det.normal, det.half_width_mm * math.sqrt(2.0))))
    return discs


def colliding_parts(scene: Scene) -> list[tuple[str, str]]:
    discs = scene_discs(scene)
    return [
        (a[0], b[0])
        for i, a in enumerate(discs)
        for b in discs[i + 1 :]
        if a[0] != b[0] and discs_intersect(a[1], b[1])
    ]


# ---------------------------------------------------------------------------------------------------------------------
# Check functions: the same code runs on the plan's scenes and on the planted defects
# ---------------------------------------------------------------------------------------------------------------------


def check_signatures(scene: Scene) -> None:
    """Exactly the listed arms reach the detectors (chief plus a 1 w ring, all emitter corners)."""
    surfs = build_surfaces(scene)
    rays = [chief_ray(scene.source, xe, ye) for xe, ye in emitter_points(scene.source)]
    rays += beam_rays(scene.source, 1.0, 8)
    seen = {leaf.path for p, d in rays for leaf in trace(surfs, p, d) if leaf.detector}
    assert seen == {arm.path for arm in scene.arms}, f"{scene.name}: {sorted(seen)}"


def check_opd(scene: Scene, arm_a, arm_b, expected_mm: float, tol_mm: float = 1e-9) -> None:
    got = opd_mm(scene, arm_a, arm_b)
    assert abs(got - expected_mm) <= tol_mm, f"{scene.name}: OPD {got} mm, expected {expected_mm} mm"


def check_shear(scene: Scene, arm_a, arm_b, expected: tuple[float, float, float], tol_mm: float = 1e-9) -> None:
    a, b = chief_leaf(scene, arm_a), chief_leaf(scene, arm_b)
    got = _sub(a.q, b.q)
    assert _dist(got, expected) <= tol_mm, f"{scene.name}: shear {got}, expected {expected}"


def check_same_direction(scene: Scene, arm_a, arm_b, tol: float = 1e-12) -> None:
    a, b = chief_leaf(scene, arm_a), chief_leaf(scene, arm_b)
    assert _dist(a.d, b.d) <= tol, f"{scene.name}: arm directions differ {a.d} {b.d}"


def check_fringe_period(scene: Scene, expected_um: float, rel: float = 1e-5) -> None:
    arm_a, arm_b = scene.arms[:2]
    got = fringe_period_um(scene, arm_a, arm_b)
    assert abs(got / expected_um - 1.0) <= rel, f"{scene.name}: Λ = {got} µm, expected {expected_um} µm"


def check_contains_5w(scene: Scene) -> None:
    assert contains_beam(scene, FIVE_W, 48), (
        f"{scene.name}: 5 w ring leaves an arm; clips at r/w = {clip_radius(scene)}"
    )


def check_detector_covers(scene: Scene) -> None:
    for det in scene.detectors:
        assert det.half_width_mm >= 3.0 * scene.source.w_mm, f"{scene.name}: {det.id} ±{det.half_width_mm} < 3 w"
    for arm in scene.arms:
        leaf = chief_leaf(scene, arm)
        det = next(d for d in scene.detectors if d.id == arm.detector)
        offset = _sub(leaf.q, det.position)
        v_axis = _cross(det.normal, det.u_axis)
        assert max(abs(_dot(offset, det.u_axis)), abs(_dot(offset, v_axis))) < det.half_width_mm


def check_afocal(scene: Scene, r_mm: float = 0.01, tol_slope: float = 1e-8, tol_m: float = 1e-4) -> None:
    """A near-axis ray through the lens arm leaves parallel and inverted, against the same arm without its lenses."""
    arm = scene.arms[0]
    ex, _, ez = source_frame(scene.source)
    if scene.source.kind == "laser":
        ray = (_step(scene.source.position, r_mm, ex), ez)
    else:  # a point emitter: the slope that lands at height r_mm on the collimator
        ray = (scene.source.position, _hat(_step(ez, r_mm / scene.part("COL").params["f_mm"], ex)))
    lenses = {p.id for p in scene.parts if p.kind == "lens_zmx"}
    bare = replace(scene, parts=tuple(p for p in scene.parts if p.id not in lenses))
    bare_path = tuple(t for t in arm.path if t.split(":")[0] not in lenses)

    def offset(sc: Scene, path: tuple[str, ...]) -> tuple[tuple, tuple]:
        leaves = trace(build_surfaces(sc, unbounded_detector=True), *ray)
        chief = trace(build_surfaces(sc, unbounded_detector=True), *chief_ray(sc.source))
        leaf = next(x for x in leaves if x.path == path)
        centre = next(x for x in chief if x.path == path)
        return _sub(leaf.q, centre.q), _sub(leaf.d, centre.d)

    (with_lens, slope), (without, _) = offset(scene, arm.path), offset(bare, bare_path)
    magnification = _dot(with_lens, without) / _dot(without, without)
    assert math.sqrt(_dot(slope, slope)) <= tol_slope, f"{scene.name}: exit slope {slope}"
    assert abs(magnification + 1.0) <= tol_m, f"{scene.name}: magnification {magnification}"


CASES = list(all_cases())
CASE_IDS = [label for label, _ in CASES]
RESOLVED_CASES = [(label, resolved(scene)) for label, scene in CASES]

# Accepted scene numbers that break the 5 w containment rule: label -> (gap ID, r/w where the 5 w ring first clips).
KNOWN_RIM_SHORTFALL = {
    "S-EV": ("G09", 4.994),
    "S-LI": ("G11", 4.982),
}
# Field grids that break the §6.4 input-tilt rule on the window holding the walked beam: label -> k·α_max·dx (G22).
KNOWN_INPUT_TILT_BREAK = {"S-EV": 2.321, "S-W": 2.315}


# ---------------------------------------------------------------------------------------------------------------------
# Data shape
# ---------------------------------------------------------------------------------------------------------------------


def test_bench_scenes_is_pure_data():
    tree = ast.parse(Path(bench_scenes.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"__future__", "math", "collections", "dataclasses", "typing"}, imported


def test_every_scene_of_the_plan_is_present():
    assert set(SCAN_CASES) == {
        "S-Mich-L",
        "S-MZ-L",
        "S-T",
        "S-S",
        "S-D",
        "S-L",
        "S-L-AL",
        "S-ML",
        "S-L-B",
        "S-TS",
        "S-EV",
        "S-W",
        "S-EV-lowtilt",
        "S-W-lowtilt",
        "S-LI",
        "E1b",
        "E1g-pair",
    }


@pytest.mark.parametrize(("label", "scene"), CASES, ids=CASE_IDS)
def test_scene_shape(label, scene):
    ids = [p.id for p in scene.parts] + [d.id for d in scene.detectors]
    assert len(ids) == len(set(ids)), label
    for part in scene.parts:
        assert part.kind in ("mirror", "splitter", "lens_ideal", "lens_zmx", "plate"), label
        assert abs(_dot(part.normal, part.normal) - 1.0) < 1e-12, part.id
        assert part.radius_mm > 0.0
        if part.kind == "splitter":
            assert 0.0 < part.params["R"] < 1.0
    for det in scene.detectors:
        assert abs(_dot(det.normal, det.normal) - 1.0) < 1e-12
        assert abs(_dot(det.u_axis, det.normal)) < 1e-12
        assert det.n_px in (256, 512, 1024)
    src = scene.source
    assert src.kind in ("laser", "led")
    assert abs(_dot(src.x_axis, src.direction)) < 1e-12
    assert scene.field_n in (256, 512, 2048)
    assert scene.v_kind
    for arm in scene.arms:
        assert arm.signature == tuple(t for t in arm.path if not t.endswith(":P"))
        assert arm.signature[-1] == arm.detector


def test_scenes_are_plain_data():
    for _, scene in CASES:
        assert json.loads(json.dumps(asdict(scene)))["name"] == scene.name


def test_open_items_are_documented_and_used():
    used = {item for _, scene in CASES for item in scene.open_items}
    assert used == set(PLAN_GAPS)
    assert not used & set(RESOLVED_GAPS)
    assert all(len(text) > 40 for text in (*PLAN_GAPS.values(), *RESOLVED_GAPS.values()))


def test_rules_leave_positions_open_until_resolved():
    assert s_l().part("L1").position is None
    assert s_l().part("L2").position is None
    assert s_ml().part("M1").position is None
    efl, bfl, tc = 50.0, 46.5, 5.0
    pair = resolve(s_l(), LensValues(efl, bfl, tc))
    assert pair.rule is None
    assert pair.part("L1").position == (250.0, 75.0, 0.0)
    assert pair.part("L2").position == (250.0, 175.0, 0.0)
    flats = resolve(s_l_al(), LensValues(efl, bfl, tc))
    assert flats.part("L1").position == (500.0, 198.5, 0.0)
    assert flats.part("L2").position == (500.0, 301.5, 0.0)
    assert resolve(s_ml(), LensValues(efl, bfl, tc)).part("M1").position == (0.0, 101.5, 0.0)


def test_rule_wavelength_follows_the_source():
    assert s_l().rule.wl_um == HENE_UM
    assert s_l_al().rule.wl_um == HENE_UM
    assert s_ml().rule.wl_um == HENE_UM
    assert s_l_b().rule.wl_um == LED_UM


# ---------------------------------------------------------------------------------------------------------------------
# The kernel itself
# ---------------------------------------------------------------------------------------------------------------------


def test_kernel_glass_matches_plan_table():
    assert n_bk7(LED_UM) == pytest.approx(1.519584, abs=2e-6)
    assert n_group_bk7(LED_UM) == pytest.approx(NG_BK7_530, abs=2e-5)


def test_kernel_lens_numbers_match_nominals():
    efl, bfl, _ = paraxial_lens(LA1131, 0.5876)
    assert efl == pytest.approx(49.8, rel=5e-3)
    assert bfl == pytest.approx(46.3, rel=5e-3)
    assert paraxial_lens(AL100200G, 0.532)[0] == pytest.approx(200.0, rel=5e-3)


@pytest.mark.parametrize("name", [LA1131, AL100200G])
def test_kernel_real_ray_focuses_at_the_paraxial_bfl(name):
    wl = 0.5876
    rx = read_singlet(name)
    efl, bfl, tc = paraxial_lens(name, wl)
    surfs = [
        Surf("L", "glass", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), rx.semi_diameter_mm, index=n_bk7(wl), rx=rx),
        Surf("L", "glass", (0.0, 0.0, tc), (0.0, 0.0, 1.0), rx.semi_diameter_mm, index=n_bk7(wl)),
        Surf("D", "det", (0.0, 0.0, 500.0), (0.0, 0.0, -1.0), u=(1.0, 0.0, 0.0), v=(0.0, 1.0, 0.0), hw=1e4),
    ]
    leaf = trace(surfs, (0.01, 0.0, -10.0), (0.0, 0.0, 1.0))[0]
    assert leaf.path == ("L:P", "D")
    crossing = leaf.q[2] - leaf.q[0] * leaf.d[2] / leaf.d[0]
    assert crossing - tc == pytest.approx(bfl, abs=1e-5)


def test_kernel_converging_ideal_lens_focuses_at_plus_f():
    lens = Surf("L", "ideal", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 50.0, f=100.0)
    det = Surf("D", "det", (0.0, 0.0, 100.0), (0.0, 0.0, -1.0), u=(1.0, 0.0, 0.0), v=(0.0, 1.0, 0.0), hw=1e4)
    leaf = trace([lens, det], (3.0, -2.0, -10.0), (0.0, 0.0, 1.0))[0]
    assert leaf.q[0] == pytest.approx(0.0, abs=1e-12)
    assert leaf.q[1] == pytest.approx(0.0, abs=1e-12)


def test_discs_intersect_knows_crossing_from_clear():
    z = (0.0, 0.0, 1.0)
    x = (1.0, 0.0, 0.0)
    assert discs_intersect(((0.0, 0.0, 0.0), z, 5.0), ((0.0, 0.0, 0.0), x, 5.0))
    assert not discs_intersect(((0.0, 0.0, 0.0), z, 5.0), ((6.0, 0.0, 0.0), x, 5.0))
    assert not discs_intersect(((0.0, 0.0, 0.0), z, 5.0), ((0.0, 0.0, 1.0), z, 5.0))
    assert discs_intersect(((0.0, 0.0, 0.0), z, 5.0), ((8.0, 0.0, 0.0), z, 5.0))


# ---------------------------------------------------------------------------------------------------------------------
# Stated numbers (plan 744-764), transcribed here independently of the data module
# ---------------------------------------------------------------------------------------------------------------------

Q = math.sqrt(0.5)

# scene, wavelength, FWHM, w, {part: radius}, detector half width, detector N, field N, V kinds
PLAN_ROWS = [
    (s_mich_l(0.1), 0.6328, 0.0, 8.0, {"BS": 57, "M1": 40, "M2": 40}, 24, 256, 256, ("demod",)),
    (s_mich_l(0.25), 0.6328, 0.0, 3.2, {"BS": 23, "M1": 16, "M2": 16}, 10, 256, 256, ("demod",)),
    (s_mich_l(0.5), 0.6328, 0.0, 2.0, {"BS": 15, "M1": 10, "M2": 10}, 6, 512, 256, ("demod",)),
    (s_mich_l(1.0), 0.6328, 0.0, 2.0, {"BS": 15, "M1": 10, "M2": 10}, 6, 512, 256, ("demod",)),
    (s_mich_l(2.0), 0.6328, 0.0, 2.0, {"BS": 15, "M1": 10, "M2": 10}, 6, 512, 256, ("demod",)),
    (s_mz_l(0.5), 0.6328, 0.0, 2.0, {"BS1": 15, "BS2": 15, "M_A": 15, "M_B": 15}, 6, 512, 256, ("demod",)),
    (s_mz_l(2.0), 0.6328, 0.0, 2.0, {"BS1": 15, "BS2": 15, "M_A": 15, "M_B": 15}, 6, 512, 256, ("demod",)),
    (s_t(), 0.53, 0.03, 2.0, {"BS": 15, "M1": 10, "M2": 10, "COL": 10}, 6, 512, 256, ("demod", "per_pixel")),
    (
        s_s(),
        0.53,
        0.0,
        2.0,
        {"BS1": 19, "BS2": 19, "M_A": 19, "M_B": 19, "COL": 19},
        8,
        256,
        256,
        ("area", "pixel", "intensity"),
    ),
    (s_s(far=True), 0.53, 0.0, 2.0, {"BS1": 19, "M_A": 19, "COL": 19}, 9.5, 256, 512, ("area", "pixel", "intensity")),
    (
        s_d(2.0),
        0.53,
        0.03,
        2.0,
        {"BS": 15, "M1": 10, "M2": 10, "COL": 10, "P": 12.7},
        6,
        512,
        256,
        ("demod", "per_pixel"),
    ),
    (
        s_l(),
        0.6328,
        0.0,
        1.0,
        {"L1": 12.7, "L2": 12.7, "M_A": 8, "M_B": 8, "BS1": 8, "BS2": 8},
        3,
        256,
        512,
        ("mutual",),
    ),
    (s_l_al(), 0.6328, 0.0, 5.0, {"M_A": 36, "M_B": 36, "BS1": 36, "BS2": 36}, 15, 256, 512, ("mutual",)),
    (s_ml(), 0.6328, 0.0, 1.0, {"BS": 8, "M1": 8, "M2": 8, "LA": 12.7}, 3, 256, 512, ("mutual",)),
    (
        s_l_b(),
        0.53,
        0.03,
        1.0,
        {"L1": 12.7, "L2": 12.7, "M_A": 8, "BS1": 8, "Ta1": 8, "Tb3": 8},
        3,
        256,
        512,
        ("mutual",),
    ),
    (
        s_ts(),
        0.53,
        0.03,
        2.0,
        {"M_A": 17, "M_B": 17, "BS1": 17, "BS2": 17, "Ta2": 17, "Tb4": 17, "COL": 17},
        8,
        256,
        256,
        ("mutual_area", "four_step"),
    ),
    (s_ev(), 0.53, 0.0, 2.0, {"BS": 18, "M1": 12, "M2": 12, "COL": 12}, 13, 256, 2048, ("area", "pixel", "intensity")),
    (s_w(), 0.53, 0.0, 2.0, {"BS": 18, "M1": 12, "M2": 12, "COL": 12}, 13, 256, 2048, ("intensity",)),
    (
        s_ev_lowtilt(),
        0.53,
        0.0,
        0.4,
        {"BS": 4, "M1": 3, "M2": 3, "COL": 3},
        2.5,
        256,
        256,
        ("area", "pixel", "intensity"),
    ),
    (s_w_lowtilt(), 0.53, 0.0, 0.4, {"BS": 4, "M1": 3, "M2": 3, "COL": 3}, 2.5, 256, 256, ("intensity",)),
    (s_li(), 0.53, 0.0, 4.0, {"BS": 27, "M1": 15, "M2": 15, "L": 20}, 0.15, 256, 256, ("intensity",)),
    (e1g_pair(5.0), 0.6328, 0.0, 1.0, {"BS1": 8, "M_A": 8, "L": 12.7}, 3, 512, 256, ("demod",)),
]


@pytest.mark.parametrize("row", PLAN_ROWS, ids=[f"{r[0].name}-{i}" for i, r in enumerate(PLAN_ROWS)])
def test_scene_table_numbers(row):
    scene, wl, fwhm, w, radii, half_width, n_px, field_n, v_kind = row
    assert scene.source.wl_um == wl
    assert scene.source.fwhm_um == fwhm
    assert scene.source.w_mm == w
    assert {part_id: scene.part(part_id).radius_mm for part_id in radii} == pytest.approx(radii)
    assert all(d.half_width_mm == half_width and d.n_px == n_px for d in scene.detectors)
    assert scene.field_n == field_n
    assert scene.v_kind == v_kind


def test_s_mich_coordinates():
    scene = s_mich_l(0.5)
    assert scene.part("BS").position == (0.0, 0.0, 0.0)
    assert scene.part("BS").normal == pytest.approx((0.0, -Q, Q))
    assert scene.part("M1").position == (0.0, 100.0, 0.0)
    assert scene.part("M2").position == (0.0, 0.0, 100.0)
    assert scene.part("M2").normal == (0.0, 0.0, -1.0)
    assert scene.detector.position == (0.0, -50.0, 0.0)
    assert scene.detector.normal == (0.0, 1.0, 0.0)
    assert scene.source.position == (0.0, 0.0, -50.0)
    assert scene.source.direction == (0.0, 0.0, 1.0)
    tilted = scene.part("M1").normal
    assert math.acos(-tilted[1]) == pytest.approx(0.5e-3, rel=1e-6)


def test_s_mz_coordinates():
    scene = s_mz_l(0.5)
    assert scene.part("BS1").position == (0.0, 0.0, 0.0)
    assert scene.part("M_A").position == (100.0, 0.0, 0.0)
    assert scene.part("M_B").position == (0.0, 100.0, 0.0)
    assert scene.part("BS2").position == (100.0, 100.0, 0.0)
    assert {d.id: d.position for d in scene.detectors} == {"D1": (150.0, 100.0, 0.0), "D2": (100.0, 150.0, 0.0)}
    assert {d.id: d.normal for d in scene.detectors} == {"D1": (-1.0, 0.0, 0.0), "D2": (0.0, -1.0, 0.0)}
    assert scene.source.position == (-50.0, 0.0, 0.0)
    assert scene.source.direction == (1.0, 0.0, 0.0)
    for part_id in ("BS1", "BS2", "M_A"):  # four normals on one line (F23); M_B carries the tilt
        assert abs(_dot(scene.part(part_id).normal, (Q, -Q, 0.0))) == pytest.approx(1.0)
    assert s_l().part("BS2").position == (250.0, 250.0, 0.0)
    assert s_l().detector.position == (300.0, 250.0, 0.0)
    assert s_l_al().part("BS2").position == (500.0, 500.0, 0.0)


def test_collimator_coordinates():
    mich, mz = s_t(), s_s()
    assert mich.source.position == (0.0, 0.0, -150.0)
    assert mich.part("COL").position == (0.0, 0.0, -50.0)
    assert mich.part("COL").params["f_mm"] == 100.0
    assert mz.source.position == (-150.0, 0.0, 0.0)
    assert mz.part("COL").position == (-50.0, 0.0, 0.0)
    ev = s_ev()
    assert ev.source.position == (0.0, 0.0, -100.0)
    assert ev.part("COL").position == (0.0, 0.0, -50.0)
    assert ev.part("COL").params["f_mm"] == 50.0
    for low in (s_ev_lowtilt(), s_w_lowtilt()):
        assert low.source.position == (0.0, 0.0, -150.0)
        assert low.part("COL").position == (0.0, 0.0, -50.0)
        assert low.part("COL").params["f_mm"] == 100.0
        assert low.source.emitter_mm == (1.0, 0.01)
        assert low.source.theta_rad == pytest.approx(low.source.w_mm / 100.0)


def test_trombone_coordinates_as_stated():
    scene = s_ts()
    stated = {
        "Ta1": (100, 35, 0),
        "Ta2": (100, 35, 30),
        "Ta3": (100, 65, 30),
        "Ta4": (100, 65, 0),
        "Tb1": (35, 100, 0),
        "Tb2": (35, 100, 30),
        "Tb3": (65, 100, 30),
        "Tb4": (65, 100, 0),
    }
    assert {k: scene.part(k).position for k in stated} == pytest.approx(
        {k: tuple(map(float, v)) for k, v in stated.items()}
    )
    shifted = s_ts(delta_t_mm=0.7)
    assert shifted.part("Tb2").position == (35.0, 100.0, 30.7)
    assert shifted.part("Tb3").position == (65.0, 100.0, 30.7)
    assert shifted.part("Tb1").position == scene.part("Tb1").position
    assert shifted.part("Ta2").position == scene.part("Ta2").position
    assert s_ts(d_um=500.0).part("M_A").position == (100.5, 0.0, 0.0)
    assert abs(scene.part("Tb2").normal[2]) == pytest.approx(Q)  # 45° to the travel axis, so only the path changes
    assert abs(scene.part("Tb3").normal[2]) == pytest.approx(Q)


def test_s_d_plate_and_balance_mirror():
    scene = s_d(10.0)
    plate = scene.part("P")
    assert plate.position == (0.0, 0.0, 50.0)
    assert plate.normal == (0.0, 0.0, 1.0)
    assert plate.params == {"thickness_mm": 5.0, "glass": "N-BK7"}
    assert scene.part("M1").position[1] == pytest.approx(100.0 + 5.4926 / 2.0, abs=1e-4)


def test_s_ml_lens_placement():
    scene = s_ml()
    lens = scene.part("LA")
    assert lens.position == (0.0, 50.0, 0.0)
    assert lens.normal == (0.0, 1.0, 0.0)  # SURF 1 (convex) toward BS
    assert lens.params["zmx"] == LA1131


def test_lens_parts_match_their_zmx():
    assert read_singlet(LA1131).semi_diameter_mm == s_l().part("L1").radius_mm
    assert read_singlet(AL100200G).semi_diameter_mm == s_l_al().part("L1").radius_mm
    for convex_facing_scene in (s_l(), s_l_al(convex_facing=True)):
        assert convex_facing_scene.part("L1").normal == (0.0, -1.0, 0.0)  # convex (SURF 1) faces L2
        assert convex_facing_scene.part("L2").normal == (0.0, 1.0, 0.0)  # convex (SURF 1) faces L1
    for flats_facing_scene in (s_l_al(), s_l(convex_facing=False)):
        assert flats_facing_scene.part("L1").normal == (0.0, 1.0, 0.0)  # convex (SURF 1) toward the collimated input
        assert flats_facing_scene.part("L2").normal == (0.0, -1.0, 0.0)  # convex (SURF 1) toward the collimated output


# ---------------------------------------------------------------------------------------------------------------------
# AC-24 signatures
# ---------------------------------------------------------------------------------------------------------------------


def test_ac24_signatures_verbatim():
    assert {a.signature for a in s_mich_l(0.5).arms} == {("BS:R", "M1:R", "BS:T", "D"), ("BS:T", "M2:R", "BS:R", "D")}
    mz = s_mz_l(0.5)
    assert {a.signature for a in mz.arms_at("D1")} == {
        ("BS1:T", "M_A:R", "BS2:R", "D1"),
        ("BS1:R", "M_B:R", "BS2:T", "D1"),
    }
    assert {a.signature for a in mz.arms_at("D2")} == {
        ("BS1:T", "M_A:R", "BS2:T", "D2"),
        ("BS1:R", "M_B:R", "BS2:R", "D2"),
    }
    assert {a.signature for a in s_ts().arms_at("D1")} == {
        ("BS1:T", "M_A:R", "Ta1:R", "Ta2:R", "Ta3:R", "Ta4:R", "BS2:R", "D1"),
        ("BS1:R", "M_B:R", "Tb1:R", "Tb2:R", "Tb3:R", "Tb4:R", "BS2:T", "D1"),
    }


@pytest.mark.parametrize(("label", "scene"), RESOLVED_CASES, ids=CASE_IDS)
def test_signatures_reachable_and_exact(label, scene):
    check_signatures(scene)


@pytest.mark.parametrize("factory", [lambda: s_mich_l(0.5), lambda: s_mz_l(0.5), s_ts, lambda: resolved(s_l())])
def test_signatures_do_not_depend_on_part_order(factory):
    scene = factory()
    parts = list(scene.parts)
    random.Random(24).shuffle(parts)
    check_signatures(replace(scene, parts=tuple(parts)))


def test_arm_powers_clear_the_path_power_floor():
    for _, scene in RESOLVED_CASES:
        powers = [splitter_power(scene, arm) for arm in scene.arms]
        assert min(powers) >= 1e-3 * max(powers), scene.name


def test_mz_ac32_powers():
    """R₁ = 0.8, R₂ = 0.5 at D1: I_A = 0.1, I_B = 0.4, V = 0.8 (plan §6.2)."""
    scene = s_mz_l(0.5, r1=0.8, r2=0.5)
    i_a, i_b = (splitter_power(scene, arm) for arm in scene.arms_at("D1"))
    assert i_a == pytest.approx(0.1)
    assert i_b == pytest.approx(0.4)
    assert 2.0 * math.sqrt(i_a * i_b) / (i_a + i_b) == pytest.approx(0.8)


# ---------------------------------------------------------------------------------------------------------------------
# Arm lengths and OPD relations
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("factory", "total_mm"),
    [
        (lambda: s_mich_l(0.1), 300.0),
        (lambda: s_mz_l(0.1), 300.0),
        (s_ts, 460.0),
        (s_t, 400.0),
        (s_w, 350.0),
        (s_w_lowtilt, 400.0),
    ],
)
def test_arm_lengths(factory, total_mm):
    scene = factory()
    for arm in scene.arms:
        assert chief_leaf(scene, arm).opl == pytest.approx(total_mm, abs=1e-5)


@pytest.mark.parametrize("d_um", [1.0, 66.0, 1457.5, 2199.5])
def test_m_a_move_gives_shear_d_and_opd_d(d_um):
    scene = s_s(d_um)
    d = d_um * 1e-3
    a1, b1, a2, b2 = scene.arms
    check_opd(scene, a1, b1, d)
    check_shear(scene, a1, b1, (0.0, d, 0.0))
    check_same_direction(scene, a1, b1)
    check_opd(scene, a2, b2, d)
    check_shear(scene, a2, b2, (d, 0.0, 0.0))


@pytest.mark.parametrize(
    ("d_um", "delta_t_mm"),
    [
        (0.0, 0.0),
        (0.0, -0.008),
        (0.0, 0.05),
        (66.0, 0.033),
        (133.0, 0.0645),
        (1391.0, 0.6955),
        (1391.0, 0.0),
        (400.0, 0.2),
    ],
)
def test_trombone_opd_is_d_minus_two_delta_t_with_no_extra_shear(d_um, delta_t_mm):
    scene = s_ts(d_um, delta_t_mm)
    a, b = scene.arms_at("D1")
    d = d_um * 1e-3
    check_opd(scene, a, b, d - 2.0 * delta_t_mm)
    check_shear(scene, a, b, (0.0, d, 0.0))
    check_same_direction(scene, a, b)


def test_delta_t_helper_inverts_the_relation():
    assert delta_t_for_opd_mm(4.0, 133.0) == pytest.approx(0.0645)
    assert d_for_u_um(5.5, 0.2) == pytest.approx(1457.5)


@pytest.mark.parametrize(
    ("alpha", "period_um"), [(0.1, 3164.0), (0.25, 1265.6), (0.5, 632.8), (1.0, 316.4), (2.0, 158.2)]
)
@pytest.mark.parametrize("factory", [s_mich_l, s_mz_l])
def test_tilt_gives_the_stated_fringe_period(factory, alpha, period_um):
    scene = factory(alpha)
    check_fringe_period(scene, period_um, rel=1e-5)
    det = scene.detector
    assert period_um / (2.0 * det.half_width_mm / det.n_px) >= 4.0  # px per fringe, plan §6.1
    assert 2.0 * scene.source.w_mm / (period_um * 1e-3) >= 5.0  # fringes across 2w: FFT estimator range


def test_w0_rule_of_e1d():
    """w0 = max(2 mm, 2.53 Λ): 5.06 fringes at α = 0.1 mrad and 0.25 mrad."""
    for alpha, w0 in ((0.1, 8.0), (0.25, 3.2), (0.5, 2.0), (1.0, 2.0), (2.0, 2.0)):
        period_mm = HENE_UM * 1e-3 / (2.0 * math.sin(alpha * 1e-3))
        assert w0 == pytest.approx(max(2.0, 2.53 * period_mm), abs=0.01)
        assert s_mich_l(alpha).source.w_mm == w0
        assert s_mz_l(alpha).source.w_mm == w0
    assert 2.0 * 8.0 / (HENE_UM * 1e-3 / (2.0 * math.sin(0.1e-3))) == pytest.approx(5.06, abs=0.01)


@pytest.mark.parametrize(("alpha", "d_max_um"), [(0.25, 3.0), (0.5, 6.0), (1.0, 12.0), (2.0, 24.0)])
def test_s_t_opd_across_the_frame(alpha, d_max_um):
    """±6 mm spans D_max = 2α·6 mm (plan §6.3)."""
    scene = s_t(alpha)
    a, b = scene.arms
    slope = LED_UM / fringe_period_um(scene, a, b)
    assert slope * 6.0 * 1e3 == pytest.approx(d_max_um, rel=1e-5)


def test_s_t_mirror_move_is_opd_twice_the_move():
    scene = s_t(0.0, 33.0)
    a, b = scene.arms
    check_opd(scene, a, b, 0.066)
    check_shear(scene, a, b, (0.0, 0.0, 0.0))


def test_s_t_spectrum_gives_the_stated_coherence_length():
    """Δ_FWHM = (4 ln 2/π)·λ₀²/Δλ = 8.264 µm for 530/30 nm (plan §6.3)."""
    source = s_t().source
    assert 4.0 * math.log(2.0) / math.pi * source.wl_um**2 / source.fwhm_um == pytest.approx(8.264, abs=1e-3)


@pytest.mark.parametrize(("l_mm", "peak_um"), [(1.0, 549.3), (2.0, 1098.5), (5.0, 2746.3), (10.0, 5492.6)])
def test_s_d_group_opd_vanishes_at_the_balance_position(l_mm, peak_um):
    scene = s_d(l_mm)
    a, b = scene.arms
    assert scene.targets["delta_peak_um"] == pytest.approx(peak_um, abs=0.1)
    assert group_opd_mm(scene, a, b, LED_UM) == pytest.approx(0.0, abs=1e-5)
    framed = s_d(l_mm, opd_offset_um=-213.0)
    assert group_opd_mm(framed, *framed.arms, LED_UM) == pytest.approx(-0.213, abs=1e-5)
    check_shear(scene, a, b, (0.0, 0.0, 0.0))


def test_s_l_lens_arm_is_afocal_and_inverting():
    scene = resolved(s_l())
    check_afocal(scene)
    a, b = scene.arms_at("D1")
    n, tc = n_bk7(HENE_UM), read_singlet(LA1131).thickness_mm
    check_opd(scene, a, b, 2.0 * (n - 1.0) * tc, tol_mm=1e-9)
    assert chief_leaf(scene, b).opl == pytest.approx(600.0, abs=1e-9)
    assert chief_leaf(scene, a).opl == pytest.approx(600.0 + 2.0 * (n - 1.0) * tc, abs=1e-9)


@pytest.mark.parametrize("convex_facing", [False, True])
def test_s_l_al_lens_arm_is_afocal_and_inverting(convex_facing):
    scene = resolved(s_l_al(convex_facing=convex_facing))
    check_afocal(scene, r_mm=0.01)
    a, b = scene.arms_at("D1")
    n, tc = n_bk7(HENE_UM), read_singlet(AL100200G).thickness_mm
    check_opd(scene, a, b, 2.0 * (n - 1.0) * tc, tol_mm=1e-9)


def test_s_l_flats_facing_variant_is_afocal_and_inverting():
    scene = resolved(s_l(convex_facing=False))
    check_afocal(scene)
    check_signatures(scene)
    assert colliding_parts(scene) == []
    check_contains_5w(scene)


@pytest.mark.parametrize(
    "factory",
    [s_l, lambda: s_l(convex_facing=False), s_l_al, lambda: s_l_al(convex_facing=True), s_ml],
    ids=["S-L", "S-L-flats", "S-L-AL", "S-L-AL-convex", "S-ML"],
)
def test_v_reference_of_a_lens_arm_is_the_ray_estimate(factory):
    scene = factory()
    assert mutual_v_estimate(resolved(scene)) == pytest.approx(scene.targets["v_ray"], abs=1e-3)


def test_v_reference_holds_at_zero_m_b_tilt_only():
    assert "v_ray" not in s_l(m_b_tilt_mrad=1.0).targets
    assert "v_ray" not in s_l_al(m_b_tilt_mrad=1.0).targets


def test_s_ml_mirror_at_focus_returns_collimated():
    scene = resolved(s_ml())
    check_afocal(scene)
    _, bfl, tc = paraxial_lens(LA1131, HENE_UM)
    assert scene.part("M1").position == pytest.approx((0.0, 50.0 + tc + bfl, 0.0))
    a, b = scene.arms
    n = n_bk7(HENE_UM)
    assert chief_leaf(scene, a).opl == pytest.approx(100.0 + 2.0 * (50.0 + n * tc + bfl), abs=1e-9)
    assert chief_leaf(scene, b).opl == pytest.approx(300.0, abs=1e-9)


def test_s_l_b_trombone_cancels_the_lens_group_opd():
    """Group OPD 5.866 mm without the trombone move; 0 with Δ_t = 2.933 mm (F40)."""
    balanced = resolved(s_l_b())
    a, b = balanced.arms_at("D1")
    assert group_opd_mm(balanced, a, b, LED_UM) == pytest.approx(0.0, abs=2e-3)
    unbalanced = resolved(s_l_b(delta_t_mm=0.0))
    a0, b0 = unbalanced.arms_at("D1")
    assert group_opd_mm(unbalanced, a0, b0, LED_UM) == pytest.approx(balanced.targets["group_opd_mm"], abs=2e-3)
    check_shear(balanced, a, b, (0.0, 0.0, 0.0), tol_mm=1e-6)
    check_same_direction(balanced, a, b)
    check_afocal(balanced)


def test_s_ev_is_opd_1p2_mm_without_shear_and_gives_the_quoted_visibilities():
    scene = s_ev()
    a, b = scene.arms
    check_opd(scene, a, b, 1.2)
    check_shear(scene, a, b, (0.0, 0.0, 0.0))
    a_mm = scene.source.emitter_mm[0]
    poly = opd_polynomial(scene, a, b, a_mm)
    v_area = visibility_1d(poly, a_mm, np.array([LED_UM]), np.array([1.0]))
    assert v_area == pytest.approx(scene.targets["v_area"], abs=1e-3)
    shift = _dist(chief_leaf(scene, b, xe=a_mm / 2.0).q, chief_leaf(scene, b, xe=-a_mm / 2.0).q)
    assert shift == pytest.approx(scene.targets["beam_shift_S_mm"], abs=1e-9)
    # Pixel V with the real beam centres (F41), each arm's from the kernel's own chief rays.
    area, centre, weighted = gaussian_beam_visibilities(scene)
    assert area == pytest.approx(scene.targets["v_area"], abs=1e-3)
    assert centre == pytest.approx(scene.targets["v_pixel_center"], abs=1e-3)
    assert weighted == pytest.approx(scene.targets["v_pixel_weighted"], abs=1e-3)


def test_s_w_is_balanced_with_the_same_beam_shift():
    scene = s_w()
    a, b = scene.arms
    check_opd(scene, a, b, 0.0)
    q = [chief_leaf(scene, a, xe=x).q for x in (1.0, -1.0)]
    assert _dist(*q) / scene.source.w_mm == pytest.approx(5.0, abs=1e-9)


def test_s_ev_lowtilt_keeps_the_s_ev_phase_and_beam_shift():
    scene, stock = s_ev_lowtilt(), s_ev()
    a, b = scene.arms
    check_opd(scene, a, b, 19.2)
    check_shear(scene, a, b, (0.0, 0.0, 0.0))
    check_same_direction(scene, a, b)
    assert scene.part("M1").position == (0.0, 109.6, 0.0)

    def edge_phase(sc: Scene) -> float:
        """k·OPD·α²/2 from the kernel: α_max is the edge emitter's chief slope after the collimator."""
        half = sc.source.emitter_mm[0] / 2.0
        leaf = chief_leaf(sc, sc.arms[1], xe=half)
        slope = math.sqrt(1.0 - _dot(leaf.d, sc.detector.normal) ** 2)
        return 2.0 * math.pi / (sc.source.wl_um * 1e-3) * opd_mm(sc, *sc.arms) * slope**2 / 2.0

    assert edge_phase(scene) == pytest.approx(2.8452, abs=1e-3)
    assert edge_phase(scene) == pytest.approx(edge_phase(stock), abs=2e-3)  # the rest is S-EV's sin²α against α²
    poly = opd_polynomial(scene, a, b, 1.0)
    assert visibility_1d(poly, 1.0, np.array([LED_UM]), np.array([1.0]), n_xe=4001) == pytest.approx(
        scene.targets["v_area_phase_only"], abs=1e-3
    )
    shift = _dist(chief_leaf(scene, b, xe=0.5).q, chief_leaf(scene, b, xe=-0.5).q)
    assert shift == pytest.approx(scene.targets["beam_shift_S_mm"], abs=1e-9)
    assert shift / scene.source.w_mm == pytest.approx(5.0, abs=1e-9)
    assert chief_leaf(scene, b).opl == pytest.approx(100.0 + 300.0, abs=1e-9)  # L = 300 from the collimator


def test_s_w_lowtilt_is_balanced_with_the_same_beam_shift():
    scene = s_w_lowtilt()
    a, b = scene.arms
    check_opd(scene, a, b, 0.0)
    shift = _dist(chief_leaf(scene, a, xe=0.5).q, chief_leaf(scene, a, xe=-0.5).q)
    assert shift == pytest.approx(scene.targets["beam_shift_S_mm"], abs=1e-9)
    assert shift / scene.source.w_mm == pytest.approx(5.0, abs=1e-9)
    assert visibility_1d(opd_polynomial(scene, a, b, 1.0), 1.0, np.array([LED_UM]), np.array([1.0])) == pytest.approx(
        1.0
    )


def test_low_tilt_radii_sit_above_what_the_5w_ring_needs():
    scene = s_ev_lowtilt()
    assert required_radius(scene, "COL", 2.0, 6.0) == pytest.approx(2.5, abs=0.01)
    assert required_radius(scene, "M1", 2.0, 6.0) == pytest.approx(2.3, abs=0.01)
    assert required_radius(scene, "M2", 2.0, 6.0) == pytest.approx(2.25, abs=0.01)
    assert required_radius(scene, "BS", 2.0, 8.0) == pytest.approx(3.09, abs=0.01)


@pytest.mark.parametrize(
    ("u", "a_mm", "stated"),
    [
        (0.5, 0.2, 0.6366),  # F41
        (1.5, 0.2, 0.2122),  # F41
        (2.5, 1.0, 0.1273),
        (5.5, 1.0, 0.0579),
        (10.5, 1.0, 0.0303),
        (30.5, 1.0, 0.0104),
        (41.5, 1.0, 0.0077),
    ],
)
def test_s_s_half_integer_u_follows_the_stated_values(u, a_mm, stated):
    scene = s_s(d_for_u_um(u, a_mm), far=a_mm == 1.0)
    assert scene.source.emitter_mm == (a_mm, a_mm)
    a, b = scene.arms_at("D1")
    poly = opd_polynomial(scene, a, b, a_mm)
    v = visibility_1d(poly, a_mm, np.array([LED_UM]), np.array([1.0]), n_xe=4001)
    assert abs(v - stated) <= 0.02 * max(stated, 0.2)  # §6.4 tolerance


S_TS_TABLE = {  # plan 677-683: d µm -> V at Δ = 0, 2, 4, 8, 16 µm
    0: (1.0000, 0.8496, 0.5222, 0.0769, 0.0001),
    66: (0.9009, 0.7655, 0.4707, 0.0694, 0.0001),
    133: (0.6338, 0.5388, 0.3319, 0.0493, 0.0000),
    265: (0.0000, 0.0116, 0.0143, 0.0042, 0.0000),
    400: (0.2094, 0.1784, 0.1105, 0.0168, 0.0000),
    663: (0.1250, 0.1069, 0.0669, 0.0105, 0.0000),
    1391: (0.0395, 0.0350, 0.0241, 0.0051, 0.0000),
}


@pytest.mark.parametrize("d_um", list(S_TS_TABLE))
def test_s_ts_scan_reaches_the_table_values(d_um):
    """The scene's d and Δ_t give the plan's V(Δ, d) through ray OPDs; F23's d = Δ dead line is off this scan."""
    wl = np.linspace(LED_UM - 0.06, LED_UM + 0.06, 1201)
    weights = np.exp(-0.5 * ((wl - LED_UM) / (0.03 / 2.3548200450309493)) ** 2)
    weights /= weights.sum()
    for opd_um, stated in zip((0, 2, 4, 8, 16), S_TS_TABLE[d_um], strict=True):
        scene = s_ts(float(d_um), delta_t_for_opd_mm(float(opd_um), float(d_um)))
        a, b = scene.arms_at("D1")
        poly = opd_polynomial(scene, a, b, scene.source.emitter_mm[0])
        got = visibility_1d(poly, scene.source.emitter_mm[0], wl, weights)
        assert got == pytest.approx(stated, abs=1e-3), f"d={d_um} Δ={opd_um}"


@pytest.mark.parametrize("d_um", [66.0, 133.0, 265.0, 400.0])
def test_f23_m_a_move_alone_reaches_no_visibility(d_um):
    """Without the trombone, Δ = d: V = 0 at every d (F23), which is why S-TS needs the independent delay."""
    wl = np.linspace(LED_UM - 0.06, LED_UM + 0.06, 1201)
    weights = np.exp(-0.5 * ((wl - LED_UM) / (0.03 / 2.3548200450309493)) ** 2)
    weights /= weights.sum()
    scene = s_ts(d_um, 0.0)
    a, b = scene.arms_at("D1")
    poly = opd_polynomial(scene, a, b, scene.source.emitter_mm[0])
    assert visibility_1d(poly, scene.source.emitter_mm[0], wl, weights) <= 2e-4


def test_s_s_integer_u_gives_no_visibility():
    """The half-integer table is sensitive to d: an integer u is a sinc zero, not the neighbouring table value."""
    scene = s_s(d_for_u_um(3.0, 1.0), far=True)
    poly = opd_polynomial(scene, *scene.arms_at("D1"), 1.0)
    assert visibility_1d(poly, 1.0, np.array([LED_UM]), np.array([1.0]), n_xe=4001) <= 2e-3


def test_s_l_b_arm_lengths():
    scene = resolved(s_l_b())
    a, b = scene.arms_at("D1")
    tc = read_singlet(LA1131).thickness_mm
    assert chief_leaf(scene, a).opl == pytest.approx(760.0 + 2.0 * (n_bk7(LED_UM) - 1.0) * tc, abs=1e-9)
    assert chief_leaf(scene, b).opl == pytest.approx(760.0 + 2.0 * 2.933, abs=1e-9)


def test_s_li_images_one_to_one_on_the_detector():
    scene = s_li()
    surfs = build_surfaces(scene)
    for arm in scene.arms:
        assert chief_leaf(scene, arm).opl == pytest.approx(800.0, abs=1e-9)
    assert scene.part("L").position == (0.0, -50.0, 0.0)
    assert scene.detector.position == (0.0, -450.0, 0.0)
    ex, ey, _ = source_frame(scene.source)
    for xe, ye in emitter_points(scene.source):
        leaves = {}
        for p, d in beam_rays(
            replace(scene.source, position=_step(_step(scene.source.position, xe, ex), ye, ey), emitter_mm=(0.0, 0.0)),
            1.0,
            8,
        ):
            for leaf in trace(surfs, p, d):
                if leaf.detector:
                    leaves.setdefault(leaf.path, []).append(leaf.q)
        assert set(leaves) == {arm.path for arm in scene.arms}
        for spots in leaves.values():
            assert max(_dist(q, spots[0]) for q in spots) < 1e-9  # stigmatic in the slope model
        assert abs(spots[0][0]) == pytest.approx(abs(xe), abs=1e-9)  # unit magnification
    a, b = scene.arms
    check_opd(scene, a, b, 0.0)


def test_s_li_quoted_sizes():
    scene = s_li()
    lens_w = scene.source.theta_rad * 400.0
    w_local = LED_UM * 1e-3 * 400.0 / (math.pi * lens_w)
    px = 2.0 * scene.detector.half_width_mm / scene.detector.n_px
    assert lens_w == pytest.approx(scene.source.w_mm)
    assert w_local * 1e3 == pytest.approx(scene.targets["w_local_um"], abs=0.05)
    assert scene.source.emitter_mm[0] / w_local == pytest.approx(scene.targets["S_over_w"], abs=0.05)
    assert px * 1e3 == pytest.approx(1.17, abs=0.01)
    assert w_local / px == pytest.approx(14.4, abs=0.1)
    assert scene.source.emitter_mm[0] / 2.0 + 3.0 * w_local <= scene.detector.half_width_mm


@pytest.mark.parametrize("factory", [s_t, s_s, s_ts, s_ev, s_ev_lowtilt, lambda: resolved(s_l_b())])
def test_collimator_output_is_parallel_and_wanders_by_the_stated_rule(factory):
    scene = factory()
    f_mm = scene.part("COL").params["f_mm"]
    surfs = [Surf("COL", "ideal", scene.part("COL").position, scene.part("COL").normal, 1e3, f=f_mm)]
    ex, ey, ez = source_frame(scene.source)
    far = _step(scene.part("COL").position, 500.0, ez)
    surfs.append(Surf("X", "det", far, ez, u=ex, v=ey, hw=1e4))
    assert _dist(scene.part("COL").position, scene.source.position) == pytest.approx(f_mm)
    for r in (0.5, 1.0, 2.0):
        for p, d in beam_rays(replace(scene.source, emitter_mm=(0.0, 0.0)), r, 8):
            leaf = trace(surfs, p, d)[0]
            assert _dist(leaf.d, ez) < 1e-12
            assert _dist(leaf.q, far) == pytest.approx(r * scene.source.w_mm, abs=1e-9)
    xe = 0.1
    leaf = trace(surfs, *chief_ray(scene.source, xe, 0.0))[0]
    assert _dot(_sub(leaf.q, far), ex) == pytest.approx(xe * (1.0 - 500.0 / f_mm), abs=1e-9)  # F41 beam centre


# ---------------------------------------------------------------------------------------------------------------------
# E1b, E1g
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_mirrors", [1, 2, 3])
def test_e1b_mirror_chain(n_mirrors):
    scene = e1b_parity(n_mirrors)
    arm = scene.arms[0]
    assert arm.signature == (*(f"M{i + 1}:R" for i in range(n_mirrors)), "D")
    assert chief_leaf(scene, arm).opl == pytest.approx(50.0 + 50.0 * n_mirrors, abs=1e-9)
    assert scene.source.position[:2] == (0.5, 0.3)
    mirrors = [scene.part(f"M{i + 1}") for i in range(n_mirrors)]
    assert all(m.radius_mm == 15.0 and abs(m.normal[0]) < 1e-12 and abs(abs(m.normal[1]) - Q) < 1e-12 for m in mirrors)
    assert all(_dist(u.position, v.position) == 50.0 for u, v in zip(mirrors, mirrors[1:], strict=False))
    assert _dist(mirrors[-1].position, scene.detector.position) == 50.0
    centre = chief_leaf(scene, arm)
    surfs = build_surfaces(scene, unbounded_detector=True)
    ex, ey, ez = source_frame(scene.source)
    dx = trace(surfs, _step(scene.source.position, 1e-3, ex), ez)[0].q
    dy = trace(surfs, _step(scene.source.position, 1e-3, ey), ez)[0].q
    jac = np.array([_sub(dx, centre.q), _sub(dy, centre.q), tuple(1e-3 * c for c in centre.d)]) * 1e3
    assert np.linalg.det(jac) == pytest.approx((-1.0) ** n_mirrors, abs=1e-9)  # parity flips per reflection
    assert scene.detector.half_width_mm == 4.0
    assert 3.0 * scene.source.w_mm + 0.5 <= scene.detector.half_width_mm


def _focus_along_chief(f_mm: float, h_mm: float, slope: float) -> float:
    """Distance from the lens hit point to where a parallel bundle meets, along the outgoing chief."""
    lens = Surf("L", "ideal", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e3, f=f_mm)
    bundle = []
    for dx, dy in ((0.0, 0.0), (0.7, 0.0), (0.0, 0.7)):
        d = _hat((slope, 0.0, 1.0))
        q = (h_mm + dx, dy, 0.0)
        bundle.append((q, _ideal(lens, q, d)[0]))
    (q0, d0), rest = bundle[0], bundle[1:]
    for q, d in rest:  # same plane z = f for every ray of the fan: stigmatic
        at = _step(q, f_mm / d[2], d)
        assert _dist(at, _step(q0, f_mm / d0[2], d0)) < 1e-9
    return f_mm / d0[2]


@pytest.mark.parametrize(("h_mm", "theta_deg"), list(E1G_IDEAL_LENS["focus_ref_mm"]))
def test_e1g_focus_references(h_mm, theta_deg):
    """Focus at f/cos θ′ (F22, plan §3.2). θ is signed: the (5, −10°) reference is a chief heading toward the axis."""
    got = _focus_along_chief(E1G_IDEAL_LENS["f_mm"], h_mm, math.tan(math.radians(theta_deg)))
    assert got == pytest.approx(E1G_IDEAL_LENS["focus_ref_mm"][(h_mm, theta_deg)], abs=0.01)


def test_e1g_cases_match_the_plan_row():
    cases = E1G_IDEAL_LENS["cases"]
    assert cases["i"] == ((0.1, 0.0), (1.0, 0.0), (5.0, 0.0))
    assert cases["ii"] == ((0.0, 5.0), (0.0, 10.0), (0.0, 20.0))
    assert cases["iii"] == ((1.0, -10.0), (5.0, -10.0))
    assert E1G_IDEAL_LENS["w_mm"] == (1.0, 2.0)
    assert E1G_IDEAL_LENS["wl_um"] == 0.6328


def test_e1g_iv_mirror_tilt_gives_the_stated_incidence():
    """A mirror tilted by θ/2 turns the chief by θ, 20 mm before the unmoved lens: h = D·tan θ with the slope's sign."""
    table = E1G_IDEAL_LENS["iv"]
    distance = table["mirror_to_lens_mm"]
    limit = E1G_IDEAL_LENS["wl_um"] * 1e-3 / 31.0
    rows = zip(table["mirror_tilt_deg"], table["theta_deg"], table["h_mm"], table["focus_ref_mm"], strict=True)
    for tilt, theta, h_stated, focus in rows:
        half = math.radians(tilt)
        normal = (0.0, -math.cos(math.radians(45.0) - half), math.sin(math.radians(45.0) - half))
        out = _reflect((0.0, 0.0, 1.0), normal)
        assert math.degrees(math.atan2(out[2], out[1])) == pytest.approx(theta, abs=1e-9)
        h_mm = distance * out[2] / out[1]
        assert h_mm == pytest.approx(h_stated, abs=1e-3)
        assert _focus_along_chief(E1G_IDEAL_LENS["f_mm"], h_mm, out[2] / out[1]) == pytest.approx(focus, abs=1e-3)
        assert h_mm**4 / (8.0 * E1G_IDEAL_LENS["f_mm"] ** 3) < limit  # §3.2 limit (iii), paraxial_large_h


def test_e1g_v_aperture_keeps_the_stated_power():
    """Radius 2 w about the vertex, beam at h: ∫₀ᵃ (4r/w²)·exp(−2(r² + h²)/w²)·I₀(4rh/w²) dr."""

    def kept(w_mm: float, h_mm: float) -> float:
        a = E1G_IDEAL_LENS["v"]["aperture_radius_over_w"] * w_mm
        r = np.linspace(0.0, a, 40001)
        arg = 4.0 * r * h_mm / w_mm**2
        y = 4.0 * r / w_mm**2 * np.exp(-2.0 * (r**2 + h_mm**2) / w_mm**2) * np.i0(arg)
        return float(np.sum(0.5 * (y[1:] + y[:-1])) * (r[1] - r[0]))

    table = E1G_IDEAL_LENS["v"]
    for (w_mm, h_mm), stated in zip(table["cases"], table["kept_power"], strict=True):
        assert kept(w_mm, h_mm) == pytest.approx(stated, abs=1e-4)
    assert kept(1.0, 5.0) < 1e-9  # why (w, h) = (1, 5) is not a case
    assert kept(1.0, 0.0) == pytest.approx(1.0 - math.exp(-8.0), abs=1e-6)  # the integral itself, on axis


@pytest.mark.parametrize("h_mm", [0.1, 1.0, 5.0])
def test_e1g_pair_lens_position_and_shear(h_mm):
    scene = e1g_pair(h_mm)
    a, b = scene.arms_at("D1")
    lens = scene.part("L")
    assert lens.params["f_mm"] == 1000.0
    # 100 mm from the lens to D1 along the arm
    assert _dist(lens.position, (100.0 + h_mm, 100.0, 0.0)) + 50.0 == pytest.approx(100.0)
    shear = _dist(chief_leaf(scene, a).q, chief_leaf(scene, b).q)
    assert shear == pytest.approx(h_mm * 100.0 / 1000.0, abs=1e-9)
    assert shear <= 0.5


# ---------------------------------------------------------------------------------------------------------------------
# Containment, detector cover, collisions
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("label", "scene"), RESOLVED_CASES, ids=CASE_IDS)
def test_radii_contain_the_beam_at_5w(label, scene):
    if label in KNOWN_RIM_SHORTFALL:
        return  # pinned below with the measured value
    check_contains_5w(scene)


@pytest.mark.parametrize(("label", "gap", "clip"), [(k, *v) for k, v in KNOWN_RIM_SHORTFALL.items()])
def test_pinned_rim_shortfall(label, gap, clip):
    scene = dict(RESOLVED_CASES)[label]
    assert gap in scene.open_items
    assert clip_radius(scene) == pytest.approx(clip, abs=2e-3)
    assert clip < 5.0


def test_g10_s_li_bs_radius_27_holds_the_return_pass():
    scene = s_li()
    assert scene.part("BS").radius_mm == 27.0
    assert required_radius(with_radius(scene, L=25.0), "BS", 12.0, 40.0) == pytest.approx(26.1, abs=0.1)
    assert required_radius(with_radius(scene, BS=40.0), "L", 15.0, 25.0) == pytest.approx(20.07, abs=2e-2)
    # The plan's 12 clips on the return pass; this planted value must stay caught.
    assert clip_radius(with_radius(scene, BS=12.0)) == pytest.approx(2.353, abs=2e-3)
    # Bridge rule 6, (R − |h|)·cos θ < 5·w, with w = θ·path to the BS: first pass 150 mm, return pass 350 mm.
    cos_45 = abs(scene.part("BS").normal[1])
    return_w = scene.source.theta_rad * 350.0
    assert 5.0 * return_w == pytest.approx(17.5)
    assert 12.0 * cos_45 == pytest.approx(8.49, abs=0.01)
    assert 12.0 * cos_45 < 5.0 * return_w  # was an iris
    assert 27.0 * cos_45 >= 5.0 * return_w  # no iris now


def test_s_ev_m1_radius_needed_for_the_rule():
    assert required_radius(s_ev(), "M1", 10.0, 14.0) == pytest.approx(12.01, abs=2e-2)


def test_s_w_has_no_rim_shortfall():
    check_contains_5w(s_w())


@pytest.mark.parametrize(("label", "scene"), RESOLVED_CASES, ids=CASE_IDS)
def test_detector_covers_three_w_and_catches_the_chief(label, scene):
    if scene.name == "S-LI":
        return  # imaging scene: its cover is test_s_li_quoted_sizes
    check_detector_covers(scene)


def kernel_beam_shift_mm(scene: Scene) -> float:
    """Full beam-centre travel over the emitter's long axis at the detector, longest arm, from the chief rays."""
    half = scene.source.emitter_mm[0] / 2.0
    return max(_dist(chief_leaf(scene, arm, xe=half).q, chief_leaf(scene, arm, xe=-half).q) for arm in scene.arms)


def area_v_cover_mm(scene: Scene) -> float:
    """§6.4: S/2 + 3w + |d|, S from the kernel's chief rays."""
    return kernel_beam_shift_mm(scene) / 2.0 + 3.0 * scene.source.w_mm + abs(scene.scan.get("d_um", 0.0)) * 1e-3


AREA_V_NAMES = ("S-S", "S-TS", "S-EV", "S-W", "S-EV-lowtilt", "S-W-lowtilt")
AREA_V_CASES = [c for c in RESOLVED_CASES if c[1].name in AREA_V_NAMES]
FINITE_EMITTER_CASES = [c for c in RESOLVED_CASES if c[1].source.emitter_mm and max(c[1].source.emitter_mm) > 0.0]


@pytest.mark.parametrize(("label", "scene"), AREA_V_CASES, ids=[c[0] for c in AREA_V_CASES])
def test_area_visibility_detector_cover(label, scene):
    assert area_v_cover_mm(scene) <= scene.detector.half_width_mm, label


@pytest.mark.parametrize(
    ("factory", "stated", "need"),
    [
        (lambda: s_s(d_for_u_um(30.5, 1.0), far=True), 8.0, 8.625),
        (lambda: s_s(d_for_u_um(41.5, 1.0), far=True), 8.0, 9.210),
        (s_ts, 6.0, 6.26),
        (lambda: s_ts(133.0, delta_t_for_opd_mm(4.0, 133.0)), 6.0, 6.393),
        (lambda: s_ts(1391.0, delta_t_for_opd_mm(0.0, 1391.0)), 6.0, 7.652),
    ],
    ids=["S-S-u30.5", "S-S-u41.5", "S-TS-d0", "S-TS-d133", "S-TS-d1391"],
)
def test_g03_g08_the_plan_detectors_were_short(factory, stated, need):
    scene = factory()
    assert area_v_cover_mm(scene) == pytest.approx(need, abs=1e-3)
    assert stated < need <= scene.detector.half_width_mm


def test_every_pinned_shortfall_is_a_real_case():
    assert set(KNOWN_RIM_SHORTFALL) <= set(CASE_IDS)
    assert set(KNOWN_INPUT_TILT_BREAK) <= set(CASE_IDS)


@pytest.mark.parametrize(("label", "scene"), FINITE_EMITTER_CASES, ids=[c[0] for c in FINITE_EMITTER_CASES])
def test_beam_shift_helper_agrees_with_the_kernel(label, scene):
    assert beam_shift_mm(scene) == pytest.approx(kernel_beam_shift_mm(scene), abs=1e-3), label


@pytest.mark.parametrize(("label", "scene"), CASES, ids=CASE_IDS)
def test_field_grid_holds_the_input_tilt_rule(label, scene):
    if label in KNOWN_INPUT_TILT_BREAK:
        assert input_tilt_phase(scene) == pytest.approx(KNOWN_INPUT_TILT_BREAK[label], abs=1e-3)  # G22
        assert input_tilt_phase(scene) > INPUT_TILT_LIMIT
        assert not scene.replay_runnable
    else:
        assert input_tilt_phase(scene) <= INPUT_TILT_LIMIT
        assert scene.replay_runnable


@pytest.mark.parametrize(
    ("factory", "half_a_over_path", "dx_mm"),
    [
        (s_s, 1e-3, 12.0 / 256.0),
        (lambda: s_s(far=True), 5e-3, 12.0 / 512.0),
        (s_ts, 1e-3, 12.0 / 256.0),
        (s_ev, 0.02, 12.0 / 2048.0),
        (s_ev_lowtilt, 5e-3, 2.4 / 256.0),
        (s_li, 0.05 / 400.0, 24.0 / 256.0),
    ],
    ids=["S-S", "S-S-far", "S-TS", "S-EV", "S-EV-lowtilt", "S-LI"],
)
def test_input_tilt_helper_with_a_job_pitch(factory, half_a_over_path, dx_mm):
    expected = 2.0 * math.pi / (LED_UM * 1e-3) * half_a_over_path * dx_mm
    assert input_tilt_phase(factory(), dx_mm) == pytest.approx(expected, rel=1e-9)


def test_input_tilt_helper_on_lasers_and_point_emitters_is_zero():
    assert input_tilt_phase(s_mich_l(0.5)) == 0.0
    assert input_tilt_phase(s_t()) == 0.0
    assert input_tilt_phase(s_l_b()) == 0.0  # also works before the lens rule is resolved
    assert field_half_window_mm(s_t()) == 2.5 * s_t().source.w_mm


def test_field_window_reproduces_the_plan_example():
    """S/2 + 2.5 w is §6.4's ±6 mm for S-S far (a = 1 mm), the window its dx ≤ 26 µm, 512² example uses."""
    scene = s_s(far=True)
    assert field_half_window_mm(scene) == pytest.approx(6.0, abs=1e-9)
    assert 2.0 * field_half_window_mm(scene) / scene.field_n * 1e3 <= 26.0


def test_negative_wrong_field_grid_fails_the_input_tilt_rule():
    assert input_tilt_phase(replace(s_s(far=True), field_n=256)) > INPUT_TILT_LIMIT


@pytest.mark.parametrize(("label", "scene"), RESOLVED_CASES, ids=CASE_IDS)
def test_no_part_discs_intersect(label, scene):
    assert colliding_parts(scene) == []


# ---------------------------------------------------------------------------------------------------------------------
# Pinned plan gaps with numbers (PLAN_GAPS)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scene", [s_mich_l(0.5), s_t(2.0), s_d(2.0, alpha_mrad=2.0)], ids=lambda s: s.name)
def test_g01_tilted_m1_sits_under_bridge_rule_6(scene):
    """M1's radius is exactly 5 w, so any tilt gives (R − |h|)·cos θ < 5 w: rule 6 adds an iris (F36: no effect)."""
    m1 = scene.part("M1")
    cos_theta = abs(m1.normal[1])
    assert m1.radius_mm == 5.0 * scene.source.w_mm
    assert m1.radius_mm * cos_theta < 5.0 * scene.source.w_mm
    assert scene.part("M2").radius_mm * abs(scene.part("M2").normal[2]) == 5.0 * scene.source.w_mm  # untilted: no iris


def test_g02_derived_mz_radii_contain_the_beam():
    """α < 0.5: the plan's S-MZ-L row is silent; the rule gives both BS and M the Michelson BS radius."""
    for alpha, radius, half, clip in ((0.1, 57.0, 24.0, 5.034), (0.25, 23.0, 10.0, 5.064)):
        scene = s_mz_l(alpha)
        assert "G02" in scene.open_items
        assert scene.part("M_A").radius_mm == radius
        assert scene.detector.half_width_mm == half
        check_contains_5w(scene)
        assert clip_radius(scene) == pytest.approx(clip, abs=2e-3)
        # The row's M, BS = 15 and ±6 cannot hold this beam: a planted use of them must clip.
        small = with_radius(scene, BS1=15.0, BS2=15.0, M_A=15.0, M_B=15.0)
        with pytest.raises(AssertionError):
            check_contains_5w(small)


def test_g04_s_l_4f_planes_fall_inside_the_section():
    scene = resolved(s_l())
    _, bfl, tc = paraxial_lens(LA1131, HENE_UM)
    front = scene.part("L1").position[1] - tc - bfl
    back = scene.part("L2").position[1] + tc + bfl
    assert 0.0 < front < back < 250.0
    assert scene.part("L1").position[1] + scene.part("L2").position[1] == pytest.approx(250.0)


def test_g05_s_l_al_section_holds_only_the_lens_pair():
    efl, _, _ = paraxial_lens(AL100200G, HENE_UM)
    assert 4.0 * efl == pytest.approx(806.8, abs=0.1)
    lens_ys = [resolved(s_l_al()).part(p).position[1] for p in ("L1", "L2")]
    assert 0.0 < lens_ys[0] < lens_ys[1] < 500.0
    front = lens_ys[0] - efl  # the 4f object plane, one EFL ahead of the first lens
    assert front < 0.0  # off the +y section


def test_g05b_s_l_al_stress_case_cost():
    """convex_facing=True is non-gating: collimated light enters the AL100200G plano side, against its design."""
    design = resolved(s_l_al())
    assert design.part("L1").normal == (0.0, 1.0, 0.0)
    check_contains_5w(design)
    assert clip_radius(design) == pytest.approx(5.091, abs=2e-3)
    scene = resolved(s_l_al(convex_facing=True))
    assert clip_radius(scene) == pytest.approx(4.683, abs=2e-3)
    with pytest.raises(AssertionError):
        check_contains_5w(scene)
    # Rim of the wave: 3 w of input height, against the undisturbed plane wave of the B arm.
    arm = scene.arms[0]
    surfs = build_surfaces(scene, unbounded_detector=True)
    ex, _, ez = source_frame(scene.source)
    leaf = next(x for x in trace(surfs, _step(scene.source.position, 15.0, ex), ez) if x.path == arm.path)
    wave_mm = HENE_UM * 1e-3
    assert (leaf.opl - chief_leaf(scene, arm).opl) / wave_mm == pytest.approx(-17.0, abs=0.1)
    slope = _dist(leaf.d, chief_leaf(scene, arm).d)
    assert slope == pytest.approx(2.8e-3, abs=1e-5)
    px_mm = 2.0 * scene.detector.half_width_mm / scene.detector.n_px
    assert wave_mm / slope / px_mm == pytest.approx(1.93, abs=0.01)


def test_g06_s_ml_bfl_is_a_587_nm_number():
    efl, bfl, tc = paraxial_lens(LA1131, HENE_UM)
    assert paraxial_lens(LA1131, 0.5876)[1] == pytest.approx(s_ml().targets["bfl_stated_mm"], abs=0.01)
    assert bfl == pytest.approx(46.467, abs=1e-3)
    literal = resolve(s_ml(), LensValues(efl, 46.3, tc))
    with pytest.raises(AssertionError):
        check_afocal(literal)
    assert mutual_v_estimate(resolved(s_ml())) == pytest.approx(0.999, abs=2e-3)
    assert mutual_v_estimate(literal) == pytest.approx(0.960, abs=2e-3)
    focus_w = HENE_UM * 1e-3 * efl / (math.pi * 1.0)
    z_r = math.pi * focus_w**2 / (HENE_UM * 1e-3)
    assert z_r == pytest.approx(0.503, abs=1e-3)  # at M1
    assert (bfl - 46.3) / z_r == pytest.approx(0.33, abs=0.01)
    a, b = resolved(s_ml()).arms
    assert resolved(s_ml()).part("M1").position[1] == pytest.approx(101.81, abs=0.01)
    assert opd_mm(resolved(s_ml()), a, b) == pytest.approx(9.11, abs=0.01)


def test_g07_trombone_placement_alternatives_fail():
    """y₁ = 35 (§6.4b unchanged) hits L1; L/2 ± 15 puts the trombone inside the 4f. y₁ = 15 clears both."""
    assert colliding_parts(resolved(s_l_b(trombone_y1_mm=35.0))) == [("Ta4", "L1")]
    inside = resolved(s_l_b(trombone_y1_mm=110.0))
    a_arm = next(
        leaf.path
        for leaf in trace(build_surfaces(inside), *chief_ray(inside.source))
        if "Ta1:R" in leaf.path and leaf.detector
    )
    assert a_arm.index("L1:P") < a_arm.index("Ta1:R") < a_arm.index("L2:P")  # the 4f gap now holds the detour
    with pytest.raises(AssertionError):
        check_signatures(inside)
    check_signatures(resolved(s_l_b()))
    assert colliding_parts(resolved(s_l_b())) == []


def test_g12_plate_axial_place_has_no_opd_effect():
    scene = s_d(2.0)
    a, b = scene.arms
    far = moved(scene, "P", (0.0, 0.0, 20.0))
    assert opd_mm(far, a, b) == pytest.approx(opd_mm(scene, a, b), abs=1e-9)


def test_g13_led_divergence_is_w_over_f():
    assert s_t().source.theta_rad == 0.02  # stated
    assert s_ev().source.theta_rad == 0.04  # stated
    assert s_li().source.theta_rad == 0.01  # stated
    assert s_t().source.theta_rad * s_t().part("COL").params["f_mm"] == s_t().source.w_mm
    for scene in (s_s(), s_ts(), s_l_b()):
        assert scene.source.theta_rad * scene.part("COL").params["f_mm"] == pytest.approx(scene.source.w_mm)


def test_g14_every_scene_with_a_transmissive_part_carries_the_gap():
    for label, scene in CASES:
        crosses = any(token.endswith(":P") for arm in scene.arms for token in arm.path)
        assert ("G14" in scene.open_items) == crosses, label


@pytest.mark.parametrize("factory", [s_mich_l, s_mz_l])
def test_g16_tilted_arm_chief_lands_off_centre(factory):
    scene = factory(2.0)
    arm = next(a for a in scene.arms if any(t in a.signature for t in ("M1:R", "M_B:R")))
    assert _dist(chief_leaf(scene, arm).q, scene.detector.position) == pytest.approx(0.6, abs=1e-3)


def test_g18_ac62_edge_fringe_needs_the_512_detector():
    """AC-62's 190 µm (8 px at 256²) holds near h = 0; at h = 5 the 5 mrad chief tilt gives 71 µm at the far edge."""

    def edge_period_um(h_mm: float, edge_mm: float) -> float:
        scene = e1g_pair(h_mm)
        arm = scene.arms[0]
        surfs = build_surfaces(scene, unbounded_detector=True)
        ex, ey, ez = source_frame(scene.source)
        lo, hi = -8.0, 8.0
        for _ in range(60):  # the input height that lands on the detector edge
            mid = 0.5 * (lo + hi)
            leaf = next(x for x in trace(surfs, _step(scene.source.position, mid, ex), ez) if x.path == arm.path)
            if _dot(_sub(leaf.q, scene.detector.position), scene.detector.u_axis) < edge_mm:
                lo = mid
            else:
                hi = mid
        tilt = math.sqrt(1.0 - leaf.d[0] ** 2)
        return HENE_UM / tilt

    detector = e1g_pair(5.0).detector
    px_um = 2.0 * detector.half_width_mm / detector.n_px * 1e3
    assert detector.n_px == 512
    assert edge_period_um(0.1, 3.0) == pytest.approx(190.0, rel=0.05)
    worst = min(edge_period_um(5.0, 3.0), edge_period_um(5.0, -3.0))
    assert worst == pytest.approx(71.0, abs=1.0)
    assert worst / px_um == pytest.approx(6.1, abs=0.1)
    assert worst / (2.0 * px_um) < 4.0  # 256² would fall below §6.1's 4 px per fringe


def test_g19_e1g_reference_sign():
    """h = 5, θ = 10°: the plan's 102.529 is the chief heading toward the axis; away from it the focus is 100.794."""
    slope = math.tan(math.radians(10.0))
    assert _focus_along_chief(100.0, 5.0, -slope) == pytest.approx(102.529, abs=1e-3)
    assert _focus_along_chief(100.0, 5.0, slope) == pytest.approx(100.794, abs=1e-3)


def test_g20_2048_on_a_3w_window():
    """The numbers behind the decision: on ±3 w, 256² gives 11.1 rad, 1024² fails and 2048² holds the rule."""
    for scene in (s_ev(), s_w()):
        assert scene.field_n == 2048
        three_w = 6.0 * scene.source.w_mm
        assert input_tilt_phase(scene, three_w / 256) == pytest.approx(11.114, abs=1e-3)
        assert input_tilt_phase(scene, three_w / 1024) > INPUT_TILT_LIMIT
        assert input_tilt_phase(scene, three_w / 2048) == pytest.approx(1.389, abs=1e-3)
        assert input_tilt_phase(scene, three_w / 2048) < INPUT_TILT_LIMIT
        assert 256 * input_tilt_phase(scene, three_w / 256) / INPUT_TILT_LIMIT == pytest.approx(1811.0, abs=1.0)
    for fine, value in ((s_s(), 0.556), (s_ts(), 0.556), (s_s(far=True), 1.389)):
        assert input_tilt_phase(fine, 6.0 * fine.source.w_mm / fine.field_n) == pytest.approx(value, abs=1e-3)


def oblique_mm(scene: Scene) -> float:
    """§3.2 limit (ii), ρ²θ²/(2f) to hold under λ/31, at ρ = 3 w and θ at the emitter's edge."""
    f_mm = scene.part("COL").params["f_mm"]
    return (3.0 * scene.source.w_mm * scene.source.emitter_mm[0] / 2.0 / f_mm) ** 2 / (2.0 * f_mm)


def test_g21_low_tilt_walk_off_and_beam_growth():
    scene = s_ev_lowtilt()
    a, b = scene.arms
    walk = _dist(chief_leaf(scene, a, xe=0.5).q, chief_leaf(scene, b, xe=0.5).q)
    assert walk == pytest.approx(0.096, abs=1e-6)
    assert walk / scene.source.w_mm == pytest.approx(0.24, abs=1e-6)
    z_r = math.pi * scene.source.w_mm**2 / (LED_UM * 1e-3)
    assert z_r == pytest.approx(948.0, abs=1.0)
    assert scene.source.w_mm * math.sqrt(1.0 + (319.2 / z_r) ** 2) == pytest.approx(0.42, abs=5e-3)
    area, centre, weighted = gaussian_beam_visibilities(scene)
    # The AC reference is this model; the phase-only value is its cross-check, a third of §6.4's tolerance away.
    assert area == pytest.approx(scene.targets["v_area"], abs=5e-4)
    assert centre == pytest.approx(scene.targets["v_pixel_center"], abs=5e-4)
    assert weighted == pytest.approx(scene.targets["v_pixel_weighted"], abs=5e-4)
    phase_only = scene.targets["v_area_phase_only"]
    assert (phase_only - area) / (0.02 * phase_only) == pytest.approx(0.31, abs=0.02)
    # Stock S-EV: the same model stays on the phase-only value, its walk is 0.012 w.
    stock = s_ev()
    stock_walk = _dist(chief_leaf(stock, stock.arms[0], xe=1.0).q, chief_leaf(stock, stock.arms[1], xe=1.0).q)
    assert stock_walk / stock.source.w_mm == pytest.approx(0.012, abs=1e-6)
    # OPD 19.2 mm exactly keeps S-EV's phase.
    k = 2.0 * math.pi / (LED_UM * 1e-3)
    assert k * 19.2 * 0.005**2 / 2.0 == pytest.approx(k * 1.2 * 0.02**2 / 2.0)
    assert k * 19.2 * 0.005**2 / 2.0 == pytest.approx(2.8452, abs=1e-4)


def test_g22_s_ev_at_2048_on_the_walked_window():
    ev = s_ev()
    half = field_half_window_mm(ev)
    assert half == pytest.approx(10.024, abs=1e-3)
    k_alpha = 2.0 * math.pi / (LED_UM * 1e-3) * 0.02
    assert math.ceil(2.0 * half / (INPUT_TILT_LIMIT / k_alpha)) == 3027
    assert 3027 > 2048  # GRID_N_MAX in the wave contract
    assert (3.0 * ev.source.w_mm - beam_shift_mm(ev) / 2.0) / ev.source.w_mm == pytest.approx(0.488, abs=1e-3)
    limit = LED_UM * 1e-3 / 31.0
    assert limit == pytest.approx(1.71e-5, abs=1e-7)
    assert oblique_mm(ev) == pytest.approx(1.44e-4, rel=1e-6)
    assert oblique_mm(ev) > limit
    assert oblique_mm(s_s(far=True)) == pytest.approx(4.5e-6, rel=1e-6)  # the plan's own S-S number
    assert oblique_mm(s_ev_lowtilt()) == pytest.approx(1.8e-7, rel=1e-6)
    assert input_tilt_phase(s_ev_lowtilt()) == pytest.approx(0.971, abs=1e-3)
    assert input_tilt_phase(s_w_lowtilt()) == pytest.approx(0.926, abs=1e-3)


def test_quoted_emitter_point_counts_follow_the_m_rules():
    """M = ⌈18√u⌉ with u from the edge slope (F30), M = ⌈3S/w⌉ for beam shift (F31)."""
    for scene, opd in ((s_ev(), 1.2), (s_ev_lowtilt(), 19.2)):
        a_mm, f_mm = scene.source.emitter_mm[0], scene.part("COL").params["f_mm"]
        u_slope = opd * (a_mm / 2.0 / f_mm) * a_mm / (LED_UM * 1e-3 * f_mm)
        assert u_slope == pytest.approx(1.81, abs=5e-3)
        assert math.ceil(18.0 * math.sqrt(u_slope)) == scene.targets["m"]
    for scene in (s_w(), s_w_lowtilt()):
        assert math.ceil(3.0 * scene.targets["beam_shift_S_mm"] / scene.source.w_mm) == scene.targets["m"]
    li = s_li()
    w_local_mm = LED_UM * 1e-3 * 400.0 / (math.pi * li.source.w_mm)
    assert math.ceil(3.0 * li.source.emitter_mm[0] / w_local_mm) == li.targets["m"][0]
    assert li.targets["m_brute"] == (2 * li.targets["m"][0], 2 * li.targets["m"][1])


# ---------------------------------------------------------------------------------------------------------------------
# Negative controls: each planted defect must be caught by the check that guards it
# ---------------------------------------------------------------------------------------------------------------------


def test_negative_moving_one_mirror_loses_a_signature():
    scene = s_mich_l(0.5)
    with pytest.raises(AssertionError):
        check_signatures(moved(scene, "M1", (60.0, 0.0, 0.0)))


def test_negative_moving_one_mirror_axially_breaks_the_opd():
    scene = s_mich_l(0.5)
    a, b = scene.arms
    broken = moved(scene, "M2", (0.0, 0.0, 1.0))
    check_opd(scene, a, b, opd_mm(scene, a, b))
    with pytest.raises(AssertionError):
        check_opd(broken, a, b, opd_mm(scene, a, b))


def test_negative_moving_tb2_alone_shears():
    scene = s_ts(0.0, 0.0)
    a, b = scene.arms_at("D1")
    broken = moved(scene, "Tb2", (0.0, 0.0, 0.5))
    check_shear(broken, a, b, (0.0, 0.0, -0.5))
    with pytest.raises(AssertionError):
        check_shear(broken, a, b, (0.0, 0.0, 0.0))


def test_negative_moving_m_b_instead_of_m_a_gives_the_wrong_sign():
    broken = moved(s_s(), "M_B", (0.0, 0.1, 0.0))
    a, b = broken.arms_at("D1")
    check_opd(broken, a, b, -0.1)
    with pytest.raises(AssertionError):
        check_opd(broken, a, b, 0.1)


def test_negative_in_plane_mirror_tilt_gives_447_um():
    """Tilting M_B about the in-surface axis instead of z (F40): Λ = 447.5 µm, not 316.4 µm."""
    scene = s_mz_l(1.0)
    axis = (Q, Q, 0.0)
    n = s_mz_l(0.5).part("BS1").normal
    alpha = 1e-3
    cross = _cross(axis, n)
    tilted = tuple(n[i] * math.cos(alpha) + cross[i] * math.sin(alpha) for i in range(3))
    broken = replace(scene, parts=tuple(replace(p, normal=tilted) if p.id == "M_B" else p for p in scene.parts))
    assert fringe_period_um(broken, *broken.arms[:2]) == pytest.approx(447.5, abs=0.1)
    with pytest.raises(AssertionError):
        check_fringe_period(broken, 316.4)


def test_negative_small_splitter_fails_containment():
    scene = s_mich_l(0.5)
    check_contains_5w(scene)
    with pytest.raises(AssertionError):
        check_contains_5w(with_radius(scene, BS=14.0))  # below 5 w·√2 = 14.14


def test_negative_small_detector_fails_the_three_w_cover():
    scene = s_t()
    check_detector_covers(scene)
    narrow = replace(scene, detectors=(replace(scene.detector, half_width_mm=5.9),))
    with pytest.raises(AssertionError):
        check_detector_covers(narrow)


def test_negative_wrong_lens_gap_is_not_afocal():
    scene = s_l()
    efl, bfl, tc = paraxial_lens(LA1131, HENE_UM)
    check_afocal(resolve(scene, LensValues(efl, bfl, tc)))
    with pytest.raises(AssertionError):
        check_afocal(resolve(scene, LensValues(efl + 0.5, bfl, tc)))


def test_negative_missing_trombone_move_keeps_the_group_opd():
    scene = resolved(s_l_b(delta_t_mm=0.0))
    a, b = scene.arms_at("D1")
    assert abs(group_opd_mm(scene, a, b, LED_UM)) > 5.0


def test_negative_wrong_m1_offset_changes_the_s_ev_visibility():
    scene = s_ev(0.3)
    a, b = scene.arms
    poly = opd_polynomial(scene, a, b, 2.0)
    v = visibility_1d(poly, 2.0, np.array([LED_UM]), np.array([1.0]))
    assert abs(v - 0.6854) > 0.05
