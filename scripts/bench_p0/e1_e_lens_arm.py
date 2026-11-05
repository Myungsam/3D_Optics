"""E1e: real lenses in one arm of a Mach-Zehnder (plan row at line 401, §6.2 at line 645, scenes at 757-758, AC-36 at
780, RK1 at 819; lane sheet row p0-e1e).

Re-run from a clean checkout, no other input: ``uv run python scripts/bench_p0/e1_e_lens_arm.py``. ``--fresh`` empties
the checkpoint first (the final run does that). ``OPTRAY_BENCH_QUICK=1`` is a smoke test on small grids, the gating
scenes and the controls only.

The question: does the wave phase map agree with an independent ray OPD, RMS ≤ λ/31, and V within 2 %? The arms of S-L
and S-L-AL leave BS2 in one direction, so there are no fringes: V comes from ``mutual`` and a 4-step is the cross-check.

The wave side is the real path: ``proto.scene_path.arm_path`` → ``proto.bridge.run_arm`` → ``proto.compose``, on the
scene's grids (field 512², detector 256²; the field grid is ``GridSpec(n=512)``, whatever the pipeline adapts it to).

The ray side imports nothing from ``optray`` or ``proto`` and is checked against ``optray.trace`` only as a second
opinion: its own ZMX text reader, Sellmeier and 3-D trace along ``arm.path``, parallel rays from the waist plane, a
Newton aim per detector pixel. So for pixel P it knows the eikonal S(P), the input ray and, by energy along rays, the
intensity. Two references come out of it:

- ``R1``: the plan's "ray OPD". φ = −k0·(S_a − S_b), plus π per arm whose beam crosses a focus (sign of the ray matrix's
  A element). No diffraction at all. V_R1 is the row's V reference and must reproduce ``scene.targets["v_ray"]``.
- ``R2``: R1 times the arm's paraxial Gaussian diffraction, ``g·exp(−ik·r²/(2q))`` over its ray-only limit, with A, B,
  C, D taken from the same kernel by finite differences. This carries Gouy and the curvature of the free-space walk,
  which the wave has and R1 cannot have. It is a sharper yardstick for finding where the wave differs, not a gating
  limit.

Criteria (gating, S-L and S-L-AL in the design orientation, on the scene's grids), limits from plan line 401:
``|V − V_R1|/V_R1 ≤ 2 %``; RMS of the phase error ≤ λ/31, weighted by |M| over the pixels where both arms are lit (≥
1e-3 of their peak, plan line 268), once with the piston kept (RK1: a route's global phase shows only there) and once
with it removed; the 4-step against ``mutual``, V within the same 2 %, phase within λ/31. The kernel must also reproduce
the pinned ``v_ray`` (±1e-3, ``tests/unit/infra/test_bench_scenes.py``) and ``optray.trace`` (position and OPL ≤ 1e-9
mm). The preamble's sign test (a converging f = 100 mm lens focuses at +100 mm) gates as well.

Not gating, recorded in ``params.stress`` and the detail file: S-L-AL convex-facing (plan: stress only), on its scene
grid and on one that resolves it. In ``params.range``: grids, n_rays, surface models, beam sizes, lens orientation and
decentre, M_B tilt, output D2, wavelength. ``params.interp``: what interpolating the curved residual costs, against
p0-compose's "2.3 % at 4 px per fringe", on these scenes and on the coarsest-sampled beams of the range.

``params.plane_walk``: arm A cut at planes along its way, so R2's residual can be placed. ``params.fresnel_model``: a
third opinion with no rays through a lens and no pipeline (``fresnel_thin_model``), which says how much of that residual
diffraction can explain. ``params.asymmetric_beam``: a beam with a handedness (``asymmetric_input``), because a round
Gaussian cannot show whether the wave inverts the image.

Negative controls: see ``negative_controls``. One is a finding, not a defect: LA1131's own aberration is 0.17 rad RMS
and V_R1 is 1.5 % from 1, so ideal lenses pass both plan limits on S-L (``blind_spot``). The limits cannot tell a lens
that aberrates from one that does not; only the stress scene and R2's residual can. ``params.power`` and ``proposals``
say what would give AC-36's row that power (``power_row``). They are proposals for the G0 report: no limit here changes.

Not checked: M² ≠ 1, a mirror behind the lens (E1f), broadband (E2 S-L-B), detectors tilted against the chief by more
than the M_B and decentre cases give, coatings (Fresnel is off in every scene).
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any
from unittest import mock

import common
import numpy as np
from numpy.typing import NDArray
from proto import compose as cp
from proto import metrics as mt
from proto.bridge import ArmField, BridgeRejected, PathSystem, frame_at, laser_input, pipeline, run_arm
from proto.scene_path import arm_path, lens_values, resolved
from scipy import special

from optray.contracts.optics_types import Frame, RayBundle
from optray.contracts.wave_types import FIELD_DTYPE, Field, GridSpec, PilotState, SurfaceModel
from optray.trace.tracer import trace
from tests.data.bench_scenes import HENE_UM, Arm, Detector, Part, Scene, Source, s_l, s_l_al

F64 = NDArray[np.float64]
C128 = NDArray[np.complex128]

EXP = "E1e"
REV = 1  # in every checkpoint key: bump it when the code behind a value changes

LAMBDA_OVER_31_RAD = 2.0 * math.pi / 31.0  # plan line 401
V_TOL_REL = 0.02  # plan line 401
PIN_TOL = 1e-3  # tests/unit/infra/test_bench_scenes.py: test_v_reference_of_a_lens_arm_is_the_ray_estimate
TRACE_TOL_MM = 1e-9
SIGN_TOL_MM = 0.3  # 0.1 mm + 0.1 zR of the focus (2 mm), the form of plan line 403

GRID_SCENE = 512  # plan 757-758: field 512²
DET_SCENE = 256  # plan 757-758: detector 256²
QUICK_FIELD = 128
QUICK_DET = 64

AIM_TOL_MM = 1e-9
AIM_MAX_ITER = 40
AIM_STUCK_ITER = 5  # iterations without one more pixel landing, before the rest count as having no ray
AIM_BACKTRACK = 8
FD_POS_MM = 1e-4  # Jacobian of the aim: central differences, S(P) stays exact
FD_SLOPE = 1e-6
WIDE_REL = 1e-6  # the second mask of the phase statistics: both arms above this × their peak


# ---- independent ray kernel: no optray, no proto ---------------------------------------------------------------------

BK7_B = (1.03961212, 0.231792344, 1.01046945)  # SCHOTT N-BK7 datasheet
BK7_C = (0.00600069867, 0.0200179144, 103.560653)


def n_bk7(wl_um: float) -> float:
    w2 = wl_um * wl_um
    return math.sqrt(1.0 + sum(b * w2 / (w2 - c) for b, c in zip(BK7_B, BK7_C, strict=True)))


@dataclass(frozen=True)
class Singlet:
    """SURF 1 and its thickness as the file's text gives them; SURF 2 must be flat (LA1131, AL100200G)."""

    curv: float
    conic: float
    a4: float
    a6: float
    thickness_mm: float
    glass: str


def read_singlet(name: str) -> Singlet:
    """The prescription from the ZMX text, not through the parser."""
    raw = common.zmx_path(name).read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8")
    blocks: dict[int, dict[str, str]] = {}
    surf = -1
    for line in text.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "SURF":
            surf = int(words[1])
            blocks[surf] = {}
        elif surf >= 0 and words[0] in ("CURV", "CONI", "DISZ", "GLAS"):
            blocks[surf][words[0]] = words[1]
        elif surf >= 0 and words[0] == "PARM":
            blocks[surf][f"PARM{words[1]}"] = words[2]
    first = blocks[1]
    if float(blocks[2]["CURV"]) != 0.0:
        raise ValueError(f"{name}: the kernel takes a flat SURF 2")
    if first["GLAS"] != "N-BK7":
        raise ValueError(f"{name}: the kernel knows only N-BK7, got {first['GLAS']}")
    return Singlet(
        float(first["CURV"]),
        float(first.get("CONI", "0")),
        float(first.get("PARM2", "0")),
        float(first.get("PARM3", "0")),
        float(first["DISZ"]),
        first["GLAS"],
    )


def _sag(rx: Singlet, rho2: F64) -> tuple[F64, F64]:
    """Sag and d(sag)/d(ρ²): conic plus r⁴ and r⁶ terms, as the ZMX EVENASPH defines them."""
    root = np.sqrt(1.0 - (1.0 + rx.conic) * rx.curv * rx.curv * rho2)
    sag = rx.curv * rho2 / (1.0 + root) + rx.a4 * rho2 * rho2 + rx.a6 * rho2 * rho2 * rho2
    slope = rx.curv / (2.0 * root) + 2.0 * rx.a4 * rho2 + 3.0 * rx.a6 * rho2 * rho2
    return sag, slope


def _dot(a: F64, b: F64) -> F64:
    return np.sum(a * b, axis=-1)


def _hit_plane(p: F64, d: F64, c: F64, n: F64) -> tuple[F64, F64]:
    t = _dot(c - p, n) / _dot(d, n)
    return t, p + t[..., None] * d


def _hit_curved(p: F64, d: F64, c: F64, n: F64, rx: Singlet) -> tuple[F64, F64, F64]:
    """Newton on the path length: ``t``, the hit, the unit normal on the file's +z side."""
    den = _dot(d, n)
    t = _dot(c - p, n) / den
    for _ in range(40):
        e = p + t[..., None] * d - c
        z = _dot(e, n)
        perp = e - z[..., None] * n
        sag, slope = _sag(rx, _dot(perp, perp))
        step = (z - sag) / (den - 2.0 * slope * _dot(perp, d))
        t = t - step
        if not np.nanmax(np.abs(step)) > 1e-13:
            break
    q = p + t[..., None] * d
    e = q - c
    perp = e - _dot(e, n)[..., None] * n
    _, slope = _sag(rx, _dot(perp, perp))
    normal = n - 2.0 * slope[..., None] * perp
    return t, q, normal / np.linalg.norm(normal, axis=-1, keepdims=True)


def _reflect(d: F64, n: F64) -> F64:
    return d - 2.0 * _dot(d, n)[..., None] * n


def _refract(d: F64, normal: F64, n1: float, n2: float) -> F64:
    cos_i = _dot(d, normal)
    normal = np.where(cos_i[..., None] > 0.0, -normal, normal)
    cos_i = np.abs(cos_i)
    eta = n1 / n2
    return eta * d + (eta * cos_i - np.sqrt(1.0 - eta * eta * (1.0 - cos_i * cos_i)))[..., None] * normal


@dataclass(frozen=True, eq=False)
class Op:
    """One event along an arm. ``kind``: mirror, face (``rx`` None for a flat one), ideal."""

    kind: str
    c: F64
    n: F64
    rx: Singlet | None = None
    n1: float = 1.0
    n2: float = 1.0
    f_mm: float = 0.0


def arm_ops(scene: Scene, arm: Arm, wl_um: float) -> tuple[list[Op], Detector]:
    """The events of ``arm.path``; a lens is crossed in file order if the heading runs along its normal."""
    ops: list[Op] = []
    heading = np.asarray(scene.source.direction, dtype=np.float64)
    for token in arm.path[:-1]:
        part_id, _, event = token.partition(":")
        part = scene.part(part_id)
        c = np.asarray(part.position, dtype=np.float64)
        n = np.asarray(part.normal, dtype=np.float64)
        if event == "T":
            continue
        if event == "R":
            ops.append(Op("mirror", c, n))
            heading = _reflect(heading, n)
        elif part.kind == "lens_ideal":
            ops.append(Op("ideal", c, n, f_mm=part.params["f_mm"]))
        else:
            rx = read_singlet(part.params["zmx"])
            index = n_bk7(wl_um)
            back = c + rx.thickness_mm * n
            if float(heading @ n) > 0.0:
                ops += [Op("face", c, n, rx, 1.0, index), Op("face", back, n, None, index, 1.0)]
            else:
                ops += [Op("face", back, n, None, 1.0, index), Op("face", c, n, rx, index, 1.0)]
    return ops, next(d for d in scene.detectors if d.id == arm.detector)


@dataclass(frozen=True, eq=False)
class RayHit:
    """On the detector: pixel coordinates (mm, the scene's u and v), path from the waist plane, and direction."""

    u: F64
    v: F64
    opl: F64
    d: F64


def source_axes(src: Source) -> tuple[F64, F64, F64]:
    ez = np.asarray(src.direction, dtype=np.float64)
    ex = np.asarray(src.x_axis, dtype=np.float64)
    return ex, np.cross(ez, ex), ez


def detector_axes(det: Detector) -> tuple[F64, F64, F64]:
    n = np.asarray(det.normal, dtype=np.float64)
    u = np.asarray(det.u_axis, dtype=np.float64)
    return u, np.cross(n, u), n


def trace_arm(
    scene: Scene,
    arm: Arm,
    x0: F64 | float,
    y0: F64 | float,
    *,
    sx: F64 | float = 0.0,
    sy: F64 | float = 0.0,
    wl_um: float | None = None,
) -> RayHit:
    """Rays from the source plane at (x0, y0) with slopes (sx, sy) along ``arm``; NaN where a ray fails."""
    src = scene.source
    wl = src.wl_um if wl_um is None else wl_um
    ex, ey, ez = source_axes(src)
    x0, y0, sx, sy = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (x0, y0, sx, sy)))
    p = np.asarray(src.position, dtype=np.float64) + x0[..., None] * ex + y0[..., None] * ey
    d = ez + sx[..., None] * ex + sy[..., None] * ey
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    opl = np.zeros(x0.shape)
    ops, det = arm_ops(scene, arm, wl)
    index = 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        for op in ops:
            if op.kind == "mirror":
                t, p = _hit_plane(p, d, op.c, op.n)
                opl = opl + index * t
                d = _reflect(d, op.n)
            elif op.kind == "ideal":
                t, p = _hit_plane(p, d, op.c, op.n)
                opl = opl + index * t
                h = p - op.c
                h = h - _dot(h, op.n)[..., None] * op.n
                along = _dot(d, op.n)
                sign = np.where(along > 0.0, 1.0, -1.0)[..., None]
                slope = (d - along[..., None] * op.n) / np.abs(along)[..., None] - h / op.f_mm
                d = slope + sign * op.n
                d = d / np.linalg.norm(d, axis=-1, keepdims=True)
                opl = opl - _dot(h, h) / (2.0 * op.f_mm)
            else:
                if op.rx is None:
                    t, p = _hit_plane(p, d, op.c, op.n)
                    normal = np.broadcast_to(op.n, p.shape)
                else:
                    t, p, normal = _hit_curved(p, d, op.c, op.n, op.rx)
                opl = opl + op.n1 * t
                d = _refract(d, normal, op.n1, op.n2)
                index = op.n2
        c = np.asarray(det.position, dtype=np.float64)
        u_axis, v_axis, n = detector_axes(det)
        t, p = _hit_plane(p, d, c, n)
        opl = opl + index * t
    e = p - c
    return RayHit(_dot(e, u_axis), _dot(e, v_axis), opl, d)


def transport_matrix(scene: Scene, arm: Arm, wl_um: float | None = None) -> F64:
    """2×2 from source (x, y) to detector (u, v) for vectors carried along the chief, mirrors only. So a lens pair's
    inversion shows as A < 0, not as a change of this matrix."""
    wl = scene.source.wl_um if wl_um is None else wl_um
    ex, ey, _ = source_axes(scene.source)
    ops, det = arm_ops(scene, arm, wl)
    for op in ops:
        if op.kind == "mirror":
            ex, ey = _reflect(ex, op.n), _reflect(ey, op.n)
    u_axis, v_axis, _ = detector_axes(det)
    return np.array([[ex @ u_axis, ey @ u_axis], [ex @ v_axis, ey @ v_axis]])


@dataclass(frozen=True)
class RayMatrix:
    """A, B, C, D about the chief, in air on both ends (reduced angle = slope)."""

    a: float
    b: float
    c: float
    d: float


def ray_matrix(scene: Scene, arm: Arm, wl_um: float | None = None) -> RayMatrix:
    """Finite differences of the kernel about the chief; ½ tr(Rᵀ·block), R = ``transport_matrix``."""
    r = transport_matrix(scene, arm, wl_um)
    chief = trace_arm(scene, arm, 0.0, 0.0, wl_um=wl_um)
    u_axis, v_axis, _ = detector_axes(next(d for d in scene.detectors if d.id == arm.detector))

    def out(x0: float, y0: float, sx: float, sy: float) -> F64:
        hit = trace_arm(scene, arm, x0, y0, sx=sx, sy=sy, wl_um=wl_um)
        along = float(hit.d @ chief.d)
        return np.array([float(hit.u), float(hit.v), float(hit.d @ u_axis) / along, float(hit.d @ v_axis) / along])

    def d_pos(axis: int) -> F64:
        h = (FD_POS_MM, 0.0) if axis == 0 else (0.0, FD_POS_MM)
        return (out(h[0], h[1], 0.0, 0.0) - out(-h[0], -h[1], 0.0, 0.0)) / (2.0 * FD_POS_MM)

    def d_slope(axis: int) -> F64:
        h = (FD_SLOPE, 0.0) if axis == 0 else (0.0, FD_SLOPE)
        return (out(0.0, 0.0, h[0], h[1]) - out(0.0, 0.0, -h[0], -h[1])) / (2.0 * FD_SLOPE)

    by_pos = np.column_stack([d_pos(0), d_pos(1)])
    by_slope = np.column_stack([d_slope(0), d_slope(1)])
    return RayMatrix(
        0.5 * float(np.trace(r.T @ by_pos[:2])),
        0.5 * float(np.trace(r.T @ by_slope[:2])),
        0.5 * float(np.trace(r.T @ by_pos[2:])),
        0.5 * float(np.trace(r.T @ by_slope[2:])),
    )


@dataclass(frozen=True, eq=False)
class RayMap:
    """One arm on the detector pixels: input ray, eikonal, ray intensity (peak 1 at the waist)."""

    x0: F64
    y0: F64
    opl: F64
    intensity: F64
    valid: NDArray[np.bool_]
    matrix: RayMatrix
    chief_u: float
    chief_v: float
    worst_residual_mm: float
    n_iter: int


def _jacobian(scene: Scene, arm: Arm, x: F64, y: F64, wl_um: float | None) -> tuple[F64, F64, F64, F64]:
    h = FD_POS_MM
    plus, minus = trace_arm(scene, arm, x + h, y, wl_um=wl_um), trace_arm(scene, arm, x - h, y, wl_um=wl_um)
    a, c = (plus.u - minus.u) / (2.0 * h), (plus.v - minus.v) / (2.0 * h)
    plus, minus = trace_arm(scene, arm, x, y + h, wl_um=wl_um), trace_arm(scene, arm, x, y - h, wl_um=wl_um)
    b, d = (plus.u - minus.u) / (2.0 * h), (plus.v - minus.v) / (2.0 * h)
    return a, b, c, d


def ray_map(scene: Scene, arm: Arm, u: F64, v: F64, wl_um: float | None = None) -> RayMap:
    """Newton aim per pixel (u, v). A pixel is valid if its ray lands within ``AIM_TOL_MM`` on the chief's sheet of the
    map; a pixel past a fold has no single ray and is left out."""
    chief = trace_arm(scene, arm, 0.0, 0.0, wl_um=wl_um)
    u0, v0 = float(chief.u), float(chief.v)
    a0, b0, c0, d0 = _jacobian(scene, arm, np.zeros(()), np.zeros(()), wl_um)
    det0 = float(a0 * d0 - b0 * c0)
    x = (d0 * (u - u0) - b0 * (v - v0)) / det0
    y = (-c0 * (u - u0) + a0 * (v - v0)) / det0
    used, stuck, fewest = 0, 0, x.size + 1
    while used < AIM_MAX_ITER and stuck < AIM_STUCK_ITER:
        used += 1
        hit = trace_arm(scene, arm, x, y, wl_um=wl_um)
        ru, rv = u - hit.u, v - hit.v
        res = np.hypot(ru, rv)
        still_open = int(np.sum(~(res <= AIM_TOL_MM)))
        if still_open == 0:
            break
        stuck = 0 if still_open < fewest else stuck + 1  # behind a fold a pixel never lands: stop asking
        fewest = min(fewest, still_open)
        a, b, c, d = _jacobian(scene, arm, x, y, wl_um)
        det = a * d - b * c
        dx, dy = (d * ru - b * rv) / det, (-c * ru + a * rv) / det
        dx, dy = np.nan_to_num(dx), np.nan_to_num(dy)
        scale = np.ones(x.shape)
        for _ in range(AIM_BACKTRACK):  # the rim of a strong aberration: never take a step that lands further away
            trial = trace_arm(scene, arm, x + scale * dx, y + scale * dy, wl_um=wl_um)
            worse = ~(np.hypot(u - trial.u, v - trial.v) <= res) & (res > AIM_TOL_MM)
            if not worse.any():
                break
            scale = np.where(worse, 0.5 * scale, scale)
        x, y = x + scale * dx, y + scale * dy
    hit = trace_arm(scene, arm, x, y, wl_um=wl_um)
    res = np.hypot(u - hit.u, v - hit.v)
    a, b, c, d = _jacobian(scene, arm, x, y, wl_um)
    det = a * d - b * c
    valid = (res <= AIM_TOL_MM) & (np.sign(det) == np.sign(det0)) & np.isfinite(hit.opl)
    with np.errstate(invalid="ignore", divide="ignore"):
        intensity = np.where(valid, np.exp(-2.0 * (x * x + y * y) / scene.source.w_mm**2) / np.abs(det), 0.0)
    worst = float(np.max(res[valid])) if valid.any() else math.inf
    return RayMap(x, y, hit.opl, intensity, valid, ray_matrix(scene, arm, wl_um), u0, v0, worst, used)


def splitter_coeff(scene: Scene, arm: Arm) -> complex:
    """``c_a``: r = i√R, t = √T per splitter event (compose's module docstring, plan line 219)."""
    c = 1.0 + 0.0j
    for token in arm.path:
        part_id, _, event = token.partition(":")
        if event not in ("R", "T"):
            continue
        part = scene.part(part_id)
        if part.kind == "splitter":
            c *= 1j * math.sqrt(part.params["R"]) if event == "R" else math.sqrt(1.0 - part.params["R"])
    return c


def ray_field(scene: Scene, arm: Arm, rm: RayMap, u: F64, v: F64, *, diffraction: bool) -> C128:
    """The arm's complex field from its ray map, ``c_a`` included. ``diffraction=False`` is R1, True is R2."""
    wl_um = scene.source.wl_um
    wl_mm = wl_um * 1e-3
    k = 2.0 * math.pi / wl_mm
    m = rm.matrix
    field = splitter_coeff(scene, arm) * np.sqrt(rm.intensity) * np.exp(-1j * k * np.where(rm.valid, rm.opl, 0.0))
    if not diffraction:
        return field * math.copysign(1.0, m.a)
    w0 = scene.source.w_mm
    q0 = 1j * math.pi * w0 * w0 / wl_mm
    q = (m.a * q0 + m.b) / (m.c * q0 + m.d)
    g = 1.0 / (m.a + m.b / q0)
    r2 = (u - rm.chief_u) ** 2 + (v - rm.chief_v) ** 2
    # exact Gaussian over its limit zR → ∞, the part of it the ray map holds already: amplitude 1/A, curvature C/A
    return field * abs(m.a) * g * np.exp(r2 / (m.a * m.a * w0 * w0)) * np.exp(-0.5j * k * r2 * (1.0 / q - m.c / m.a))


@dataclass(frozen=True, eq=False)
class Reference:
    """Ray references of a pair of arms on one detector grid."""

    u: F64
    v: F64
    a: RayMap
    b: RayMap
    r1_a: C128
    r1_b: C128
    r2_a: C128
    r2_b: C128
    v_r1: float
    v_r2: float


def detector_axes_mm(spec: Detector, n_px: int | None = None) -> tuple[F64, F64, float]:
    n = spec.n_px if n_px is None else n_px
    dx = 2.0 * spec.half_width_mm / n
    axis = (np.arange(n) - n // 2) * dx
    u, v = np.meshgrid(axis, axis)
    return u, v, dx


def _v_of(a: C128, b: C128) -> float:
    return 2.0 * abs(complex(np.sum(a * np.conj(b)))) / float(np.sum(np.abs(a) ** 2) + np.sum(np.abs(b) ** 2))


def reference(scene: Scene, arm_a: Arm, arm_b: Arm, spec: Detector, n_px: int | None = None) -> Reference:
    u, v, _ = detector_axes_mm(spec, n_px)
    a = ray_map(scene, arm_a, u, v)
    b = ray_map(scene, arm_b, u, v)
    r1_a = ray_field(scene, arm_a, a, u, v, diffraction=False)
    r1_b = ray_field(scene, arm_b, b, u, v, diffraction=False)
    r2_a = ray_field(scene, arm_a, a, u, v, diffraction=True)
    r2_b = ray_field(scene, arm_b, b, u, v, diffraction=True)
    return Reference(u, v, a, b, r1_a, r1_b, r2_a, r2_b, _v_of(r1_a, r1_b), _v_of(r2_a, r2_b))


# ---- the estimators -----------------------------------------------------------------------------------------------


def phase_stats(mutual: C128, ref_mutual: C128, weight: F64, mask: NDArray[np.bool_]) -> dict[str, float]:
    """The error ``arg(M·conj(M_ref))`` over ``mask``: RMS weighted by ``weight``, with and without its piston,
    unweighted too, and its largest value. ``arg`` of the product, so no phase map is ever unwrapped."""
    e = np.angle(mutual * np.conj(ref_mutual))
    if not mask.any():
        keys = ("rms_abs_rad", "rms_rad", "piston_rad", "max_rad", "rms_flat_rad")
        return {"n": 0, **dict.fromkeys(keys, math.inf)}
    w = np.where(mask, weight, 0.0)
    total = float(np.sum(w))
    piston = float(np.angle(np.sum(w * np.exp(1j * e))))
    rest = np.angle(np.exp(1j * (e - piston)))
    flat_piston = float(np.angle(np.mean(np.exp(1j * e[mask]))))
    flat = np.angle(np.exp(1j * (e[mask] - flat_piston)))
    return {
        "n": int(mask.sum()),
        "rms_abs_rad": math.sqrt(float(np.sum(w * e * e)) / total),
        "rms_rad": math.sqrt(float(np.sum(w * rest * rest)) / total),
        "piston_rad": piston,
        "max_rad": float(np.max(np.abs(rest[mask]))),
        "rms_flat_rad": math.sqrt(float(np.mean(flat * flat))),
    }


def lit_mask(ia: F64, ib: F64, rel: float = cp.LIT_REL) -> NDArray[np.bool_]:
    return (ia >= rel * float(ia.max())) & (ib >= rel * float(ib.max()))


def signal_rms(ref_mutual: C128, weight: F64, mask: NDArray[np.bool_]) -> float:
    """What there is to measure: the weighted RMS of the reference's own phase, piston removed."""
    return phase_stats(ref_mutual, np.ones_like(ref_mutual), weight, mask)["rms_rad"]


def compose_detector(spec: Detector, n_px: int | None = None) -> cp.Detector:
    n = spec.n_px if n_px is None else n_px
    m = frame_at(spec.position, np.asarray(spec.normal, dtype=np.float64), spec.u_axis)
    frame = Frame(tuple(tuple(float(v) for v in row) for row in m))  # type: ignore[arg-type]
    d = 2.0 * spec.half_width_mm / n
    return cp.Detector(frame, n, n, d, d)


def field_steps(field: Field) -> dict[str, float]:
    """Largest phase step per field pixel over the lit part of a residual, and what that is in pixels per fringe."""
    u = np.asarray(field.u)
    intensity = np.abs(u) ** 2
    lit = intensity >= cp.LIT_REL * float(intensity.max())
    gx = np.abs(np.angle(u[:, 1:] * np.conj(u[:, :-1])))[lit[:, 1:] & lit[:, :-1]]
    gy = np.abs(np.angle(u[1:, :] * np.conj(u[:-1, :])))[lit[1:, :] & lit[:-1, :]]
    step = max(float(gx.max(initial=0.0)), float(gy.max(initial=0.0)))
    return {"dx_mm": field.dx, "max_step_rad": step, "px_per_fringe": 2.0 * math.pi / step if step > 0.0 else math.inf}


def ray_slopes(rm: RayMap, u: F64, v: F64, dx: float, k: float, r_mm: float) -> float:
    """Phase slope of an arm relative to its chief (rad/mm) on the ring at ``r_mm``, from the eikonal."""
    n = u.shape[0]
    centre = n // 2
    opl = np.where(rm.valid, rm.opl, np.nan)
    gy, gx = np.gradient(opl, dx)
    sx, sy = k * (gx - gx[centre, centre]), k * (gy - gy[centre, centre])
    r = np.hypot(u - rm.chief_u, v - rm.chief_v)
    values = np.hypot(sx, sy)[np.abs(r - r_mm) <= 1.5 * dx]
    values = values[np.isfinite(values)]
    return float(values.max()) if values.size else math.nan


def upsampled(field: Field, factor: int = 4) -> Field:
    """The same residual on a grid ``factor`` times finer, by zero-padding its spectrum; pixel ``n//2`` stays the
    origin. The stand-in for the exact field: band-limited on its own grid, and far from the window edges."""
    u = np.asarray(field.u, dtype=np.complex128)
    ny, nx = u.shape
    spec = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(u)))
    big = np.zeros((factor * ny, factor * nx), np.complex128)
    y0, x0 = factor * ny // 2 - ny // 2, factor * nx // 2 - nx // 2
    big[y0 : y0 + ny, x0 : x0 + nx] = spec
    out = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(big))) * factor * factor
    return replace(field, u=out.astype(np.complex64), dx=field.dx / factor, dy=field.dy / factor)


# ---- the wave side ------------------------------------------------------------------------------------------------


def _require(thing: Any) -> Any:
    if isinstance(thing, BridgeRejected):
        raise RuntimeError(f"unexpected rejection {thing.code}: {thing.reason}")
    return thing


def field_grid(n: int, n_max: int | None = None) -> GridSpec:
    """The scene's field grid. ``n_max`` above the contract's ``GRID_N_MAX`` only asks whether that cap binds."""
    return GridSpec(n=n) if n_max is None else GridSpec(n=n, n_max=n_max)


def run_arms(
    scene: Scene,
    arms: Sequence[Arm],
    grid: GridSpec,
    surface_model: SurfaceModel = "ray",
    n_rays: int | None = None,
) -> list[ArmField]:
    return [_require(run_arm(_require(arm_path(scene, arm)), grid, surface_model, n_rays=n_rays)) for arm in arms]


def at_detector(scene: Scene, arm: Arm, field: ArmField, det: cp.Detector, **kwargs: Any) -> cp.ArmAtDetector:
    return cp.evaluate_arm(cp.Arm(field.field, field.opl_mm, splitter_coeff(scene, arm)), det, **kwargs)


def _routes(field: ArmField) -> list[str]:
    """The free segments' leg kinds as the build froze them (private attributes, read-only, P0 only)."""
    out = []
    for seg in getattr(field.cache, "chain", ()):
        plans = getattr(seg, "plans", None)
        if not plans:
            continue
        for prop in plans.values():
            for leg in getattr(prop, "plan", None) or ():
                out.append(str(leg[0]))
    return out


def measure_pair(
    scene: Scene,
    pair: tuple[int, int] = (0, 1),
    *,
    field_n: int,
    det_n: int | None,
    surface_model: SurfaceModel = "ray",
    n_rays: int | None = None,
    n_max: int | None = None,
    wave_scene: Scene | None = None,
    keep: bool = False,
) -> dict[str, Any]:
    """One pair of arms against the ray references: all the numbers of one case, plain floats unless ``keep``.
    ``wave_scene``: the wave runs on this scene and the references stay on ``scene``, the way a defect is planted."""
    arm_a, arm_b = scene.arms[pair[0]], scene.arms[pair[1]]
    spec = next(d for d in scene.detectors if d.id == arm_a.detector)
    det = compose_detector(spec, det_n)
    wave = scene if wave_scene is None else wave_scene
    grid = field_grid(field_n, n_max)
    fields = run_arms(wave, (wave.arms[pair[0]], wave.arms[pair[1]]), grid, surface_model, n_rays)
    at_a = at_detector(scene, arm_a, fields[0], det)
    at_b = at_detector(scene, arm_b, fields[1], det)
    ref = reference(scene, arm_a, arm_b, spec, det_n)
    k = 2.0 * math.pi / (scene.source.wl_um * 1e-3)
    mutual = cp.pair_mutual(at_a, at_b)
    ia, ib = at_a.intensity(), at_b.intensity()
    lit_wave = lit_mask(ia, ib)
    lit = lit_wave & ref.a.valid & ref.b.valid
    wide = lit_mask(ia, ib, WIDE_REL) & ref.a.valid & ref.b.valid
    weight = np.abs(mutual)
    m_r1 = ref.r1_a * np.conj(ref.r1_b)
    m_r2 = ref.r2_a * np.conj(ref.r2_b)
    v = mt.v_mutual(mutual, ia, ib)
    w = scene.source.w_mm
    dx_det = det.dx
    chief_mm = float(np.hypot(ref.a.chief_u, ref.a.chief_v))
    v_pixel = float(2.0 * np.sum(weight) / np.sum(ia + ib))
    v_pixel_r1 = float(2.0 * np.sum(np.abs(m_r1)) / np.sum(np.abs(ref.r1_a) ** 2 + np.abs(ref.r1_b) ** 2))
    v_pixel_r2 = float(2.0 * np.sum(np.abs(m_r2)) / np.sum(np.abs(ref.r2_a) ** 2 + np.abs(ref.r2_b) ** 2))
    out: dict[str, Any] = {
        "v": v,
        "v_r1": ref.v_r1,
        "v_r2": ref.v_r2,
        "v_dev_r1": abs(v - ref.v_r1),
        "v_dev_rel_r1": abs(v - ref.v_r1) / ref.v_r1,
        "v_dev_r2": abs(v - ref.v_r2),
        "v_dev_rel_r2": abs(v - ref.v_r2) / ref.v_r2,
        "v_pixel": v_pixel,
        "v_pixel_r1": v_pixel_r1,
        "v_pixel_r2": v_pixel_r2,
        "v_pixel_dev_rel_r1": abs(v_pixel - v_pixel_r1) / v_pixel_r1,
        "v_pixel_dev_rel_r2": abs(v_pixel - v_pixel_r2) / v_pixel_r2,
        "signal_rms_rad": signal_rms(m_r1, weight, lit),
        "n_lit_without_ray": int(np.sum(lit_wave & ~lit)),
        "r1": phase_stats(mutual, m_r1, weight, lit),
        "r2": phase_stats(mutual, m_r2, weight, lit),
        "r1_wide": phase_stats(mutual, m_r1, weight, wide),
        "r2_wide": phase_stats(mutual, m_r2, weight, wide),
        "amp_a_rel_l2_r2": float(np.linalg.norm(np.abs(at_a.amp) - np.abs(ref.r2_a) / abs(at_a.coeff)))
        / float(np.linalg.norm(np.abs(ref.r2_a) / abs(at_a.coeff))),
        "amp_b_rel_l2_r2": float(np.linalg.norm(np.abs(at_b.amp) - np.abs(ref.r2_b) / abs(at_b.coeff)))
        / float(np.linalg.norm(np.abs(ref.r2_b) / abs(at_b.coeff))),
        "n_lit": int(lit.sum()),
        "valid_rays": [int(ref.a.valid.sum()), int(ref.b.valid.sum())],
        "aim_mm": [ref.a.worst_residual_mm, ref.b.worst_residual_mm],
        "abcd_a": dataclasses.asdict(ref.a.matrix),
        "abcd_b": dataclasses.asdict(ref.b.matrix),
        "field": [field_steps(fields[0].field), field_steps(fields[1].field)],
        "field_shape": [list(fields[0].field.u.shape), list(fields[1].field.u.shape)],
        "representation": [fields[0].field.representation, fields[1].field.representation],
        "routes": [_routes(fields[0]), _routes(fields[1])],
        "warnings": [[c for c, _ in fields[0].warnings], [c for c, _ in fields[1].warnings]],
        "compose_warnings": [list(at_a.warnings), list(at_b.warnings)],
        "n_zeta_segments": [at_a.n_segments, at_b.n_segments],
        "opl_mm": [fields[0].opl_mm, fields[1].opl_mm],
        "opl_ray_mm": [float(trace_arm(scene, arm_a, 0.0, 0.0).opl), float(trace_arm(scene, arm_b, 0.0, 0.0).opl)],
        "chief_gap_mm": [fields[0].chief_gap_mm, fields[1].chief_gap_mm],
        "chief_offset_mm": chief_mm,
        "px_per_fringe_detector_lit": _px_per_fringe(mutual, lit, dx_det),
        "slope_rad_per_mm": {
            f"r={f:g}w": ray_slopes(ref.a, ref.u, ref.v, dx_det, k, f * w) for f in (1.0, 1.86, 2.0, 2.5, 3.0)
        },
    }
    dx_a = fields[0].field.dx
    out["px_per_fringe_field_at_r"] = {
        key: 2.0 * math.pi / (value * dx_a) if value > 0.0 else math.inf
        for key, value in out["slope_rad_per_mm"].items()
    }
    out["px_per_fringe_detector_at_r"] = {
        key: 2.0 * math.pi / (value * dx_det) if value > 0.0 else math.inf
        for key, value in out["slope_rad_per_mm"].items()
    }
    if keep:
        out["_keep"] = (fields, at_a, at_b, ref, mutual, det, lit, weight)
    return out


def _px_per_fringe(mutual: C128, lit: NDArray[np.bool_], dx: float) -> float:
    gx = np.abs(np.angle(mutual[:, 1:] * np.conj(mutual[:, :-1])))[lit[:, 1:] & lit[:, :-1]]
    gy = np.abs(np.angle(mutual[1:, :] * np.conj(mutual[:-1, :])))[lit[1:, :] & lit[:-1, :]]
    step = max(float(gx.max(initial=0.0)), float(gy.max(initial=0.0)))
    return 2.0 * math.pi / step if step > 0.0 else math.inf


# ---- 4-step: real mirror moves --------------------------------------------------------------------------------------


def moved(scene: Scene, part_id: str, delta: Sequence[float]) -> Scene:
    def shifted(p: Part) -> Part:
        return replace(p, position=tuple(float(a + b) for a, b in zip(p.position, delta, strict=True)))

    return replace(scene, parts=tuple(shifted(p) if p.id == part_id else p for p in scene.parts))


def stepped(scene: Scene, k: int) -> Scene:
    """M_B moved by ``k``·λ/4 along its incoming beam (+y): OPL_b grows by that much, so ``M = U_a·U_b*`` gains +kπ/2,
    the convention of ``metrics.four_step``. The B beam shifts sideways by the same 0.47 µm at most."""
    return moved(scene, "M_B", (0.0, k * scene.source.wl_um * 1e-3 / 4.0, 0.0))


def four_step_check(
    scene: Scene,
    arm_a: Arm,
    arm_b: Arm,
    field_a: ArmField,
    det: cp.Detector,
    grid: GridSpec,
    mutual: C128,
    ia: F64,
    ib: F64,
    lit: NDArray[np.bool_],
) -> dict[str, float]:
    """Four real runs of arm B, the intensities from ``compose``, against ``mutual`` of the run at k = 0."""
    c_a, c_b = splitter_coeff(scene, arm_a), splitter_coeff(scene, arm_b)
    arm_of_a = cp.Arm(field_a.field, field_a.opl_mm, c_a)
    frames = []
    for k in range(4):
        field_b = run_arms(stepped(scene, k), (arm_b,), grid)[0]
        frames.append(cp.compose([arm_of_a, cp.Arm(field_b.field, field_b.opl_mm, c_b)], det).intensity)
    fs = mt.four_step(*frames)
    area = mt.four_step(*(float(np.sum(f)) for f in frames))
    wrong = mt.four_step(frames[0], frames[3], frames[2], frames[1])  # the steps in the wrong order: a planted defect
    weight = np.abs(mutual)
    v_m = mt.v_mutual(mutual, ia, ib)
    v_map = mt.v_map_from_mutual(mutual, ia, ib)
    phase_area = float(np.angle(np.exp(1j * float(area.phase)) * np.conj(complex(np.sum(mutual)))))
    pixel_error = np.angle(np.exp(1j * fs.phase) * np.conj(mutual))
    return {
        "v_4step": float(area.v),
        "v_mutual": v_m,
        "v_dev_abs": abs(float(area.v) - v_m),
        "v_dev_rel": abs(float(area.v) - v_m) / v_m,
        "phase_area_err_rad": abs(phase_area),
        "phase_pixel_rms_rad": phase_stats(np.exp(1j * fs.phase), mutual, weight, lit)["rms_abs_rad"],
        "phase_pixel_max_rad": float(np.max(np.abs(pixel_error)[lit])),
        "v_pixel_max_dev": float(np.max(np.abs(fs.v - v_map)[lit])),
        "wrong_order_rms_rad": phase_stats(np.exp(1j * wrong.phase), mutual, weight, lit)["rms_abs_rad"],
    }


# ---- interpolation of the residual (the note from p0-compose) --------------------------------------------------------


def _rel_on(a: NDArray, b: NDArray, mask: NDArray[np.bool_]) -> float:
    return mt.rel_l2(a[mask], b[mask])


def interp_bite(
    scene: Scene,
    arm_a: Arm,
    arm_b: Arm,
    fields: Sequence[ArmField],
    det: cp.Detector,
    ref: Reference,
    lit: NDArray[np.bool_],
) -> dict[str, Any]:
    """The cubic B-spline of ``compose`` against the same residual zero-padded ×4 in its spectrum, whose slope per pixel
    is four times smaller (cubic error ÷ 256). Bilinear is the control: the same comparison must show a larger one."""
    c_a, c_b = splitter_coeff(scene, arm_a), splitter_coeff(scene, arm_b)
    fine_a = cp.evaluate_arm(cp.Arm(upsampled(fields[0].field), fields[0].opl_mm, c_a), det)
    fine_b = cp.evaluate_arm(cp.Arm(upsampled(fields[1].field), fields[1].opl_mm, c_b), det)
    m_ref = ref.r1_a * np.conj(ref.r1_b)
    exact_mutual = cp.pair_mutual(fine_a, fine_b)
    exact_v = mt.v_mutual(exact_mutual, fine_a.intensity(), fine_b.intensity())
    exact_rms = phase_stats(exact_mutual, m_ref, np.abs(exact_mutual), lit)["rms_rad"]
    out: dict[str, Any] = {
        "px_per_fringe_lit_field_a": field_steps(fields[0].field)["px_per_fringe"],
        "v_exact": exact_v,
        "rms_r1_exact_rad": exact_rms,
    }
    for name, order in (("cubic", 3), ("bilinear", 1)):
        at_a = cp.evaluate_arm(cp.Arm(fields[0].field, fields[0].opl_mm, c_a), det, order=order)
        at_b = cp.evaluate_arm(cp.Arm(fields[1].field, fields[1].opl_mm, c_b), det, order=order)
        mutual = cp.pair_mutual(at_a, at_b)
        out[name] = {
            "rel_l2_a_lit": _rel_on(at_a.amp, fine_a.amp, lit),
            "rel_l2_b_lit": _rel_on(at_b.amp, fine_b.amp, lit),
            "dv": mt.v_mutual(mutual, at_a.intensity(), at_b.intensity()) - exact_v,
            "drms_r1_rad": phase_stats(mutual, m_ref, np.abs(mutual), lit)["rms_rad"] - exact_rms,
            "phase_rms_vs_exact_rad": phase_stats(mutual, exact_mutual, np.abs(exact_mutual), lit)["rms_abs_rad"],
        }
    return out


def interp_case(base: Scene, field_n: int = GRID_SCENE, det_n: int | None = None) -> dict[str, Any]:
    """``interp_bite`` on a scene outside the gating ones, where the residual is sampled more coarsely."""
    scene = resolved(base)
    case = measure_pair(scene, field_n=field_n, det_n=det_n, keep=True)
    fields, _, _, ref, _, det, lit, _ = case.pop("_keep")
    out = interp_bite(scene, scene.arms[0], scene.arms[1], fields, det, ref, lit)
    out["px_per_fringe_field_at_r"] = case["px_per_fringe_field_at_r"]
    return out


def interp_kernel_table() -> list[dict[str, Any]]:
    """The kernel of ``compose`` on synthetic curved residuals, for reading ``interp_bite``: a quadratic phase (the case
    p0-compose quotes) and a quartic one (spherical aberration) at a given px per fringe at r = w, with S-L's 13.4 px
    per w on arm A and its detector pitch."""
    n, d = 526, 0.0747
    w = 1.0
    axis = (np.arange(n) - n // 2) * d
    x, y = np.meshgrid(axis, axis)
    r2 = x * x + y * y
    q = (np.arange(256) - 128) * 0.0234 + 0.37 * d
    xq, yq = np.meshgrid(q, q)
    rq2 = xq * xq + yq * yq
    rows: list[dict[str, Any]] = []
    for ppf in (4.0, 8.0, 16.0, 32.0, 64.0, 128.0):
        slope = 2.0 * math.pi / (ppf * d)
        for kind, phase, phase_q in (
            ("quadratic", 0.5 * slope * r2 / w, 0.5 * slope * rq2 / w),
            ("quartic", 0.25 * slope * r2 * r2 / w**3, 0.25 * slope * rq2 * rq2 / w**3),
        ):
            u = (np.exp(-r2 / (w * w)) * np.exp(1j * phase)).astype(np.complex64)
            truth = np.exp(-rq2 / (w * w)) * np.exp(1j * phase_q)
            out = cp.InterpMap(u.shape, d, d, xq, yq, 3).apply(u)
            lit = np.abs(truth) ** 2 >= cp.LIT_REL
            rows.append({"kind": kind, "px_per_fringe_at_w": ppf, "rel_l2_lit": mt.rel_l2(out[lit], truth[lit])})
    return rows


# ---- the kernel against the repo's tracer: a second opinion on the reference -----------------------------------------


def kernel_vs_tracer(scene: Scene, arm: Arm) -> dict[str, float]:
    """The same rays through ``optray.trace`` on the bridged system; apertures off, as in the build."""
    path: PathSystem = _require(arm_path(scene, arm))
    w = scene.source.w_mm
    radii = np.linspace(0.0, 3.0 * w, 13)
    angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False) + 0.1
    rr, aa = np.meshgrid(radii, angles)
    x0, y0 = (rr * np.cos(aa)).ravel(), (rr * np.sin(aa)).ravel()
    wl = scene.source.wl_um
    ours = trace_arm(scene, arm, x0, y0)
    free = replace(path.system, surfaces=tuple(replace(s, apertures=()) for s in path.system.surfaces))
    s0 = float(path.source.waist_s_mm)
    rays = RayBundle(np.column_stack([x0, y0, np.full(x0.shape, s0)]), np.tile([0.0, 0.0, 1.0], (x0.size, 1)), wl)
    theirs = trace(free, rays, path.glass)
    pos = theirs.pos[-1] @ path.T_path[:3, :3].T + path.T_path[:3, 3]
    spec = next(d for d in scene.detectors if d.id == arm.detector)
    u_axis, v_axis, _ = detector_axes(spec)
    e = pos - np.asarray(spec.position, dtype=np.float64)
    glass_index = float(np.max(np.asarray(path.glass.indices(path.system, wl), dtype=np.float64)))
    return {
        "rays": int(x0.size),
        "position_mm": float(np.max(np.hypot(e @ u_axis - ours.u, e @ v_axis - ours.v))),
        "opl_mm": float(np.max(np.abs(theirs.opl[-1] - ours.opl))),
        "index_diff": abs(glass_index - n_bk7(wl)) if glass_index > 1.0 else 0.0,
    }


# ---- the sign test (preamble) ----------------------------------------------------------------------------------------


def sign_scene(z_mm: float, half_mm: float, n_px: int) -> Scene:
    """Waist 50 mm before an ideal lens f = 100 at the origin, detector at +z."""
    return Scene(
        "sign",
        {"z_mm": z_mm},
        (Part("L", "lens_ideal", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 12.7, {"f_mm": 100.0}),),
        Source("laser", (0.0, 0.0, -50.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), HENE_UM, 1.0),
        (Detector("D", (0.0, 0.0, z_mm), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), half_mm, n_px),),
        256,
        (Arm("D", ("D",), ("L:P", "D")),),
        ("sign",),
    )


def second_moment_w(field: Field) -> float:
    """``w = 2√⟨x²⟩`` of a field's intensity, larger axis."""
    u = np.abs(np.asarray(field.u)).astype(np.float64) ** 2
    ny, nx = u.shape
    x = (np.arange(nx) - nx // 2) * field.dx
    y = (np.arange(ny) - ny // 2) * field.dy
    total = float(u.sum())
    wx = 2.0 * math.sqrt(float(np.sum(u.sum(axis=0) * x * x)) / total)
    wy = 2.0 * math.sqrt(float(np.sum(u.sum(axis=1) * y * y)) / total)
    return max(wx, wy)


def sign_test(field_n: int = 256, det_n: int = 128) -> dict[str, Any]:
    """A converging f = 100 mm lens must focus at +100 mm, its wave must converge before the focus and diverge after it,
    and the kernel's OPD must say the same. The conjugate is the control: the same estimator must reject it."""
    scene = sign_scene(150.0, 3.0, det_n)
    arm = _require(run_arm(_require(arm_path(scene, 0)), field_grid(field_n)))
    zs = np.linspace(96.0, 104.0, 17)
    ws = np.array([second_moment_w(arm.cache.at(float(z))) for z in zs])
    fit = np.polyfit(zs, ws * ws, 2)
    z_focus = float(-fit[1] / (2.0 * fit[0]))
    w_nominal = scene.source.wl_um * 1e-3 * 100.0 / (math.pi * scene.source.w_mm)
    rows: dict[str, Any] = {"z_focus_mm": z_focus, "w_focus_mm": float(ws.min()), "w_nominal_mm": w_nominal}
    for z, half in ((50.0, 1.5), (150.0, 1.5)):
        spec_scene = sign_scene(z, half, det_n)
        spec = spec_scene.detector
        det = compose_detector(spec)
        here = _require(run_arm(_require(arm_path(spec_scene, 0)), field_grid(field_n)))
        field = cp.evaluate_arm(cp.Arm(here.field, here.opl_mm), det).u()
        u, v, _ = detector_axes_mm(spec)
        rm = ray_map(spec_scene, spec_scene.arms[0], u, v)
        r1 = ray_field(spec_scene, spec_scene.arms[0], rm, u, v, diffraction=False)
        r2 = ray_field(spec_scene, spec_scene.arms[0], rm, u, v, diffraction=True)
        intensity = np.abs(field) ** 2
        lit = (intensity >= cp.LIT_REL * float(intensity.max())) & rm.valid
        weight = np.abs(field)
        c = det_n // 2
        rel = field * np.conj(field[c, c]) / abs(field[c, c])
        rel_r2 = r2 * np.conj(r2[c, c]) / abs(r2[c, c])
        # the sign of the wavefront from the phase step going outward, on a central window where it cannot alias
        centre = cp.Detector(det.frame, det_n, det_n, 0.4 / det_n, 0.4 / det_n)
        near = cp.evaluate_arm(cp.Arm(here.field, here.opl_mm), centre).u()
        step = float(np.angle(np.sum(near[:, c + 3 :] * np.conj(near[:, c + 2 : -1]))))
        rows[f"z{z:g}"] = {
            "matrix": dataclasses.asdict(rm.matrix),
            "r1": phase_stats(field, r1, weight, lit),
            "r2": phase_stats(field, r2, weight, lit),
            "phase_step_outward_rad": step,
            "converges": bool(step > 0.0),
            "conjugate_rms_rad": phase_stats(np.conj(rel), rel_r2, weight, lit)["rms_rad"],
        }
    return rows


# ---- scene variants --------------------------------------------------------------------------------------------------


def with_beam(base: Scene, w0_mm: float) -> Scene:
    """``base`` at another beam size: mirrors and splitters at ≥ 8 w (5 w at 45°, plus margin), detector ±3 w. The lens
    keeps its own radius, so the range stops where it clips (S-L: w0 = 2.5 mm is r/w = 5.08)."""
    parts = tuple(
        replace(p, radius_mm=max(p.radius_mm, 8.0 * w0_mm)) if p.kind in ("mirror", "splitter") else p
        for p in base.parts
    )
    detectors = tuple(replace(d, half_width_mm=3.0 * w0_mm) for d in base.detectors)
    return replace(base, parts=parts, source=replace(base.source, w_mm=w0_mm), detectors=detectors, targets={})


def at_wavelength(base: Scene, wl_um: float) -> Scene:
    """``base`` at another wavelength, the lens gap recomputed there."""
    return replace(base, source=replace(base.source, wl_um=wl_um), rule=replace(base.rule, wl_um=wl_um), targets={})


def ideal_lenses(base: Scene) -> Scene:
    """Each ZMX lens of ``base`` (rule not yet resolved) as an ideal lens of its EFL, ±EFL about the pair's middle: an
    afocal pair with the same beam and no aberration at all."""
    rule = base.rule
    efl = lens_values(rule).efl_mm
    mid = np.asarray(rule.params["mid"], dtype=np.float64)
    axis = np.asarray(rule.params["axis"], dtype=np.float64)

    def swapped(p: Part) -> Part:
        if p.kind != "lens_zmx":
            return p
        place = mid + (-efl if p.id == rule.params["first"] else efl) * axis
        return Part(
            p.id, "lens_ideal", tuple(float(v) for v in place), tuple(rule.params["axis"]), p.radius_mm, {"f_mm": efl}
        )

    return replace(base, parts=tuple(swapped(p) for p in base.parts), rule=None)


# ---- what a gating scene gets ----------------------------------------------------------------------------------------

# What ``_power_notes`` proposes for AC-36's row. Proposals only: the gating limits above stay what the plan says.
POWER_W0_MM = 1.5  # option b, S-L with a stronger aberration; M and BS radius by ``with_beam``
POWER_PHASE_R1_RAD = 0.05  # option c on S-L, piston removed, against R1
POWER_V_REL = 0.01  # option c on S-L
POWER_PHASE_R2_RAD = 0.01  # option d on S-L, piston removed, against R2

DEFOCUS_MM = 0.5  # L2 along its axis, in the wave only: k·δ·σ(r²)/(2f²) is 0.5 rad on S-L and 0.76 rad on S-L-AL
PLANTED_PISTON_RAD = 0.3  # just above λ/31: a route's global phase error of about the size that matters
DECENTRE_MM = 0.05  # S-L's lens sideways: 1 mrad behind it, an arm the kernel and the wave must both turn
ASYM_A, ASYM_B = 0.4, 0.25  # odd parts of the input beam per w, positive out to the lit rim (r = 1.86 w)


def planted_on_arrays(
    at_a: cp.ArmAtDetector,
    at_b: cp.ArmAtDetector,
    mutual: C128,
    m_r1: C128,
    weight: F64,
    lit: NDArray[np.bool_],
    v_r1: float,
) -> dict[str, Any]:
    """Defects planted in the finished maps, so the estimators alone are on trial."""
    ia, ib = at_a.intensity(), at_b.intensity()
    piston = float(np.angle(np.sum(np.where(lit, weight, 0.0) * np.exp(1j * np.angle(m_r1)))))
    relative = np.exp(1j * (np.angle(m_r1) - piston))
    tripled = mutual * relative * relative
    return {
        "conjugate_rms_rad": phase_stats(np.conj(mutual), m_r1, weight, lit)["rms_rad"],
        "minus_abs_rms_rad": phase_stats(-mutual, m_r1, weight, lit)["rms_abs_rad"],
        "minus_rms_rad": phase_stats(-mutual, m_r1, weight, lit)["rms_rad"],
        "piston_abs_rms_rad": phase_stats(
            mutual * complex(math.cos(PLANTED_PISTON_RAD), math.sin(PLANTED_PISTON_RAD)), m_r1, weight, lit
        )["rms_abs_rad"],
        "tripled_rms_rad": phase_stats(tripled, m_r1, weight, lit)["rms_rad"],
        "tripled_v_dev_rel": abs(mt.v_mutual(tripled, ia, ib) - v_r1) / v_r1,
    }


def bundle(base: Scene, field_n: int, det_n: int | None) -> dict[str, Any]:
    """Everything measured on a gating or stress scene, on its own grids."""
    scene = resolved(base)
    arm_a, arm_b = scene.arms[0], scene.arms[1]
    case = measure_pair(scene, field_n=field_n, det_n=det_n, keep=True)
    fields, at_a, at_b, ref, mutual, det, lit, weight = case.pop("_keep")
    ia, ib = at_a.intensity(), at_b.intensity()
    m_r1 = ref.r1_a * np.conj(ref.r1_b)
    nyquist = cp.nyquist_check(
        [[cp.Arm(fields[0].field, fields[0].opl_mm), cp.Arm(fields[1].field, fields[1].opl_mm)]], det
    )
    return {
        "case": case,
        "four_step": four_step_check(scene, arm_a, arm_b, fields[0], det, field_grid(field_n), mutual, ia, ib, lit),
        "interp": interp_bite(scene, arm_a, arm_b, fields, det, ref, lit),
        "tracer": [kernel_vs_tracer(scene, arm_a), kernel_vs_tracer(scene, arm_b)],
        "nyquist": dataclasses.asdict(nyquist),
        "planted": planted_on_arrays(at_a, at_b, mutual, m_r1, weight, lit, ref.v_r1),
        "pinned_v_ray": scene.targets.get("v_ray"),
    }


def wave_only_controls(base: Scene, field_n: int, det_n: int | None, tilt_mrad: float) -> dict[str, Any]:
    """Defects planted in the wave's scene while the references keep the true one."""
    scene = resolved(base)
    axis = np.asarray(scene.part("L2").normal, dtype=np.float64)
    shifted = moved(scene, "L2", tuple(DEFOCUS_MM * axis))
    tilted = resolved(replace(base, parts=tuple(_tilted_m_b(p, tilt_mrad) for p in base.parts)))

    def numbers(wave: Scene) -> dict[str, Any]:
        rec = measure_pair(scene, field_n=field_n, det_n=det_n, wave_scene=wave)
        return {"r1": rec["r1"], "v": rec["v"], "v_dev_rel_r1": rec["v_dev_rel_r1"]}

    return {"defocus": numbers(shifted), "m_b_tilt": numbers(tilted)}


def _tilted_m_b(part: Part, tilt_mrad: float) -> Part:
    """M_B rotated about +z by ``tilt_mrad``, as ``_mz_parts`` tilts it."""
    if part.id != "M_B":
        return part
    a = tilt_mrad * 1e-3
    x, y, z = part.normal
    return replace(part, normal=(x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a), z))


def blind_spot(base: Scene, field_n: int, det_n: int | None) -> dict[str, Any]:
    """Ideal lenses in the wave against the real lens's references: can the plan's limits tell them apart?"""
    scene = resolved(base)
    rec = measure_pair(scene, field_n=field_n, det_n=det_n, wave_scene=resolved(ideal_lenses(base)))
    return {
        "v": rec["v"],
        "v_r1": rec["v_r1"],
        "v_dev_rel_r1": rec["v_dev_rel_r1"],
        "rms_r1_rad": rec["r1"]["rms_rad"],
        "rms_r2_rad": rec["r2"]["rms_rad"],
        "signal_rms_rad": rec["signal_rms_rad"],
        "plan_limits_fire": rec["v_dev_rel_r1"] > V_TOL_REL or rec["r1"]["rms_rad"] > LAMBDA_OVER_31_RAD,
    }


def power_row(base: Scene, field_n: int, det_n: int | None) -> dict[str, Any]:
    """What a candidate for AC-36's row can catch at the plan's limits: the real wave should pass, and three wrong waves
    should not. Half of the lens's aberration missing (planted in the map), all of it missing (ideal lenses), the a1
    oracle ``thin``. ``smallest_error_caught`` is λ/31 over the signal: the fraction of the aberration that can go wrong
    before the phase limit sees it, above 1 when it cannot even see all of it missing. RMS here has its piston removed:
    an ideal lens has no glass path, so its piston means nothing."""

    def fires(v_dev: float, rms: float) -> bool:
        return v_dev > V_TOL_REL or rms > LAMBDA_OVER_31_RAD

    scene = resolved(base)
    case = measure_pair(scene, field_n=field_n, det_n=det_n, keep=True)
    _, at_a, at_b, ref, mutual, _, lit, weight = case.pop("_keep")
    m_r1 = ref.r1_a * np.conj(ref.r1_b)
    piston = float(np.angle(np.sum(np.where(lit, weight, 0.0) * np.exp(1j * np.angle(m_r1)))))
    halved = mutual * np.exp(-0.5j * np.angle(np.exp(1j * (np.angle(m_r1) - piston))))
    half_rms = phase_stats(halved, m_r1, np.abs(halved), lit)["rms_rad"]
    half_v_dev = abs(mt.v_mutual(halved, at_a.intensity(), at_b.intensity()) - ref.v_r1) / ref.v_r1
    ideal = blind_spot(base, field_n, det_n)
    thin = measure_pair(scene, field_n=field_n, det_n=det_n, surface_model="thin")
    return {
        "signal_rms_rad": case["signal_rms_rad"],
        "smallest_error_caught": LAMBDA_OVER_31_RAD / case["signal_rms_rad"],
        "real": {
            "v_dev_rel": case["v_dev_rel_r1"],
            "rms_abs_rad": case["r1"]["rms_abs_rad"],
            "rms_rad": case["r1"]["rms_rad"],
            "r2_rms_rad": case["r2"]["rms_rad"],
            "fires": fires(case["v_dev_rel_r1"], max(case["r1"]["rms_abs_rad"], case["r1"]["rms_rad"])),
        },
        "half_missing": {"v_dev_rel": half_v_dev, "rms_rad": half_rms, "fires": fires(half_v_dev, half_rms)},
        "ideal": {
            "v_dev_rel": ideal["v_dev_rel_r1"],
            "rms_rad": ideal["rms_r1_rad"],
            "r2_rms_rad": ideal["rms_r2_rad"],
            "fires": ideal["plan_limits_fire"],
        },
        "thin": {
            "v_dev_rel": thin["v_dev_rel_r1"],
            "rms_rad": thin["r1"]["rms_rad"],
            "r2_rms_rad": thin["r2"]["rms_rad"],
            "fires": fires(thin["v_dev_rel_r1"], thin["r1"]["rms_rad"]),
        },
    }


def _mirrored(at: cp.ArmAtDetector, axes: tuple[int, ...]) -> cp.ArmAtDetector:
    """The residual mirrored about pixel n//2; both axes together are 180° about the centre."""
    return replace(at, amp=np.roll(np.flip(np.asarray(at.amp), axes), 1, axes))


def asymmetric_input(path: PathSystem, grid: GridSpec) -> tuple[Field, PilotState]:
    """TEM00 times ``1 + a·x/w + b·y/w`` on the input plane: a beam with a handedness, in the source frame's x and y. A
    round Gaussian cannot tell a lens pair's inversion from none, or one mirror's parity from another's."""
    mode, pilot = laser_input(path, pipeline(path, grid).input_plane())
    u = np.asarray(mode.u)
    ny, nx = u.shape
    w = path.source.w0_mm[0]
    x = (np.arange(nx) - nx // 2) * mode.dx
    y = (np.arange(ny) - ny // 2) * mode.dy
    shape = 1.0 + ASYM_A * x[None, :] / w + ASYM_B * y[:, None] / w
    return replace(mode, u=(u * shape).astype(FIELD_DTYPE)), pilot


def asymmetric_check(base: Scene, field_n: int, det_n: int | None) -> dict[str, Any]:
    """The same arms with that beam, against the ray references with the same shape at each pixel's input ray. The lens
    pair's image inversion now moves V: inverted arm A overlaps arm B less, by (1 − ε²/4)/(1 + ε²/4), ε² = a² + b².
    Planted mirror images of arm A must therefore show in V and in the amplitude."""
    scene = resolved(base)
    arm_a, arm_b = scene.arms[0], scene.arms[1]
    spec = scene.detector
    grid = field_grid(field_n)
    det = compose_detector(spec, det_n)
    fields = []
    for arm in (arm_a, arm_b):
        path = _require(arm_path(scene, arm))
        fields.append(_require(run_arm(path, grid, input_field=asymmetric_input(path, grid))))
    at_a = at_detector(scene, arm_a, fields[0], det)
    at_b = at_detector(scene, arm_b, fields[1], det)
    ref = reference(scene, arm_a, arm_b, spec, det_n)
    w = scene.source.w_mm

    def shape(rm: RayMap) -> F64:
        return 1.0 + ASYM_A * rm.x0 / w + ASYM_B * rm.y0 / w

    ref_a, ref_b = ref.r2_a * shape(ref.a), ref.r2_b * shape(ref.b)
    v_ref = _v_of(ref_a, ref_b)
    lit = lit_mask(at_a.intensity(), at_b.intensity()) & ref.a.valid & ref.b.valid

    def numbers(a: cp.ArmAtDetector) -> dict[str, float]:
        mutual = cp.pair_mutual(a, at_b)
        v = mt.v_mutual(mutual, a.intensity(), at_b.intensity())
        stats = phase_stats(mutual, ref_a * np.conj(ref_b), np.abs(mutual), lit)
        amp = np.abs(a.amp) * abs(a.coeff)
        return {
            "v": v,
            "v_dev_rel": abs(v - v_ref) / v_ref,
            "rms_rad": stats["rms_rad"],
            "amp_a_rel_l2_lit": mt.rel_l2(amp[lit], np.abs(ref_a)[lit]),
        }

    return {
        "a": ASYM_A,
        "b": ASYM_B,
        "v_ref": v_ref,
        "wave": numbers(at_a),
        "rot180": numbers(_mirrored(at_a, (0, 1))),
        "mirror_u": numbers(_mirrored(at_a, (1,))),
        "mirror_v": numbers(_mirrored(at_a, (0,))),
    }


def bad_kernel_control(base: Scene, field_n: int, det_n: int | None, dn: float = 3e-3) -> dict[str, float]:
    """The reference's own defect: the kernel's index off by ``dn``. The wave stays true, the estimator must see it."""
    scene = resolved(base)
    fields = run_arms(scene, scene.arms[:2], field_grid(field_n))
    det = compose_detector(scene.detector, det_n)
    at = [at_detector(scene, arm, f, det) for arm, f in zip(scene.arms[:2], fields, strict=True)]
    mutual = cp.pair_mutual(at[0], at[1])
    lit = lit_mask(at[0].intensity(), at[1].intensity())
    true_index = n_bk7
    with mock.patch.dict(globals(), {"n_bk7": lambda wl_um: true_index(wl_um) + dn}):
        ref = reference(scene, scene.arms[0], scene.arms[1], scene.detector, det_n)
    stats = phase_stats(mutual, ref.r1_a * np.conj(ref.r1_b), np.abs(mutual), lit & ref.a.valid & ref.b.valid)
    return {"dn": dn, "rms_abs_rad": stats["rms_abs_rad"], "rms_rad": stats["rms_rad"]}


# ---- where a residual enters, and whether it is physics --------------------------------------------------------------


def plane_walk(base: Scene, field_n: int = GRID_SCENE, n_px: int = DET_SCENE) -> list[dict[str, Any]]:
    """Arm A alone, cut at planes along its way, against R2 there: at which step does the wave leave the eikonal?"""
    scene = resolved(base)
    arm = scene.arms[0]
    x_axis = scene.part("BS2").position[0]
    half = 3.0 * scene.source.w_mm
    thickness = read_singlet(scene.part("L1").params["zmx"]).thickness_mm
    y1 = max(scene.part("L1").position[1], scene.part("L1").position[1] + thickness * scene.part("L1").normal[1])
    y2 = min(scene.part("L2").position[1], scene.part("L2").position[1] + thickness * scene.part("L2").normal[1])
    y3 = max(scene.part("L2").position[1], scene.part("L2").position[1] + thickness * scene.part("L2").normal[1])
    up_to_l1, up_to_l2 = arm.path[:3], arm.path[:4]
    rows = []
    for name, tokens, y in (
        ("L1 뒤 5 mm", up_to_l1, y1 + 5.0),
        ("초점 앞 (간격 25 %)", up_to_l1, y1 + 0.25 * (y2 - y1)),
        ("초점 뒤 (간격 75 %)", up_to_l1, y1 + 0.75 * (y2 - y1)),
        ("L2 앞 1 mm", up_to_l1, y2 - 1.0),
        ("L2 뒤 1 mm", up_to_l2, y3 + 1.0),
        ("L2 뒤 30 mm", up_to_l2, y3 + 30.0),
    ):
        spec = Detector("Dx", (x_axis, y, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), half, n_px)
        cut = replace(scene, detectors=(spec,), arms=(Arm("Dx", ("Dx",), (*tokens, "Dx")),))
        here = _require(run_arm(_require(arm_path(cut, cut.arms[0])), field_grid(field_n)))
        field = cp.evaluate_arm(cp.Arm(here.field, here.opl_mm), compose_detector(spec)).u()
        u, v, _ = detector_axes_mm(spec)
        rm = ray_map(cut, cut.arms[0], u, v)
        intensity = np.abs(field) ** 2
        lit = (intensity >= cp.LIT_REL * float(intensity.max())) & rm.valid
        weight = np.abs(field)
        r2 = phase_stats(field, ray_field(cut, cut.arms[0], rm, u, v, diffraction=True), weight, lit)
        r1 = phase_stats(field, ray_field(cut, cut.arms[0], rm, u, v, diffraction=False), weight, lit)
        rows.append(
            {
                "plane": name,
                "s_mm": here.field.s_mm,
                "representation": here.field.representation,
                "ref_R_mm": here.field.ref_R,
                "dx_mm": here.field.dx,
                "routes": _routes(here),
                "r1_rms_rad": r1["rms_rad"],
                "r2_rms_rad": r2["rms_rad"],
                "r2_piston_rad": r2["piston_rad"],
            }
        )
    return rows


def fresnel_thin_model(
    w_mm: float,
    f_mm: float,
    a_rad_per_mm4: float,
    wl_um: float = HENE_UM,
    *,
    a_reference: float | None = None,
) -> dict[str, float]:
    """A third opinion, no rays through a lens and no pipeline: is the wave behind a focus really the eikonal?

    A thin lens carrying a quartic aberration ``exp(−i·a·r⁴)`` on a Gaussian waist, then the Fresnel integral over 2f by
    direct quadrature of its Hankel form, the 4f's plane of inversion (A = −1, B = 2f, C = −1/f, D = 1). Against it the
    same R2 as the kernel's, in closed form for this model: the paraxial eikonal, its energy along rays, and
    ``g·exp(−ik·r²/2q)`` over its ray-only limit. The model is paraxial on both sides, so what is left is diffraction
    beyond R2, not geometry. ``a_reference``: the reference's own ``a``, a different one being the planted defect."""
    k = 2.0 * math.pi / (wl_um * 1e-3)
    z = 2.0 * f_mm
    a_ref = a_rad_per_mm4 if a_reference is None else a_reference
    r_max = 3.6 * w_mm
    rate = 2.2 * k * r_max / z + k * r_max / f_mm + 4.0 * abs(a_rad_per_mm4) * r_max**3  # steepest phase, rad/mm
    n = int(math.ceil(16.0 * rate * r_max / (2.0 * math.pi)))
    r1 = (np.arange(n) + 0.5) * r_max / n
    dr = r_max / n
    u1 = np.exp(-(r1 * r1) / (w_mm * w_mm)) * np.exp(-1j * a_rad_per_mm4 * r1**4)
    u1 = u1 * np.exp(0.5j * k * r1 * r1 * (1.0 / f_mm - 1.0 / z))
    lit_in = 1.86 * w_mm
    r_in = (np.arange(121) + 0.5) * lit_in / 121
    r2_signed = -r_in + z * 4.0 * a_ref * r_in**3 / k
    slope = -1.0 + z * 12.0 * a_ref * r_in**2 / k
    wave = np.empty(r_in.shape, np.complex128)
    for i, r2 in enumerate(np.abs(r2_signed)):
        wave[i] = 1j * k / z * np.exp(-0.5j * k * r2 * r2 / z) * np.sum(u1 * special.j0(k * r1 * r2 / z) * r1) * dr
    # the eikonal: the phase at the ray's foot plus its free path, the amplitude by energy along the ray
    phase = -a_ref * r_in**4 + 0.5 * k * r_in**2 / f_mm - 0.5 * k * (r2_signed - r_in) ** 2 / z
    amp = np.exp(-(r_in * r_in) / (w_mm * w_mm)) * np.sqrt(r_in / np.abs(r2_signed) / np.abs(slope))
    q0 = 1j * math.pi * w_mm * w_mm / (wl_um * 1e-3)
    a, b, c, d = -1.0, z, -1.0 / f_mm, 1.0
    q = (a * q0 + b) / (c * q0 + d)
    g = 1.0 / (a + b / q0)  # holds the π of the focus, as in ``ray_field``
    r2 = r2_signed * r2_signed
    gain = abs(a) * g * np.exp(r2 / (a * a * w_mm * w_mm)) * np.exp(-0.5j * k * r2 * (1.0 / q - c / a))
    reference_field = amp * np.exp(1j * phase) * gain
    weight = np.abs(wave) ** 2 * np.abs(r2_signed) * np.abs(slope)
    total = float(np.sum(weight))
    e = np.angle(wave * np.conj(reference_field))
    piston = float(np.angle(np.sum(weight * np.exp(1j * e))))
    rest = np.angle(np.exp(1j * (e - piston)))
    signal = a_rad_per_mm4 * r_in**4
    signal = signal - float(np.sum(weight * signal)) / total
    return {
        "w_mm": w_mm,
        "f_mm": f_mm,
        "a_rad_per_mm4": a_rad_per_mm4,
        "n_quadrature": n,
        "signal_rms_rad": math.sqrt(float(np.sum(weight * signal * signal)) / total),
        "rms_rad": math.sqrt(float(np.sum(weight * rest * rest)) / total),
        "piston_rad": piston,
        "max_rad": float(np.max(np.abs(rest))),
        "amp_rel_l2": float(np.linalg.norm(np.abs(wave) - np.abs(reference_field)) / np.linalg.norm(np.abs(wave))),
    }


def quartic_coefficient(scene: Scene) -> float:
    """``a`` of the model above from the scene's own arm A: k·(S − S_chief) against the input radius over the lit radii,
    a parabola in r². The whole arm's aberration goes on the first lens there, so the model errs on the strong side."""
    arm = scene.arms[0]
    k = 2.0 * math.pi / (scene.source.wl_um * 1e-3)
    r = np.linspace(0.05, 1.86, 60) * scene.source.w_mm
    hit = trace_arm(scene, arm, r, np.zeros_like(r))
    chief = trace_arm(scene, arm, 0.0, 0.0)
    return float(np.polyfit(r**2, k * (hit.opl - chief.opl), 2)[0])


def fresnel_rows() -> dict[str, Any]:
    """The model at the beam sizes where the pipeline's residual is largest, each with its scene's own aberration, and
    the same model against a reference that does not know the aberration."""
    rows = []
    for base, sizes in ((s_l(), (1.0, 1.5, 2.0, 2.5)), (s_l_al(convex_facing=True), (5.0, 7.0))):
        efl = lens_values(base.rule).efl_mm
        for w in sizes:
            a = quartic_coefficient(resolved(with_beam(base, w)))
            rows.append({"scene": base.name, **fresnel_thin_model(w, efl, a)})
    last = rows[2]
    control = fresnel_thin_model(last["w_mm"], last["f_mm"], last["a_rad_per_mm4"], a_reference=0.0)
    return {"rows": rows, "control": control}


# ---- the case table --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    """One row of ``params.range``. ``fringes``: the arms differ in direction, so V is read per pixel."""

    name: str
    make: Callable[[], Scene]
    field_n: int = GRID_SCENE
    det_n: int | None = None
    pair: tuple[int, int] = (0, 1)
    surface_model: SurfaceModel = "ray"
    n_rays: int | None = None
    fringes: bool = False
    n_max: int | None = None


def _decentred(base: Scene, part_id: str, delta: tuple[float, float, float]) -> Callable[[], Scene]:
    def make() -> Scene:
        return replace(moved(resolved(base), part_id, delta), targets={})

    return make


def range_cases() -> list[Case]:
    """Grids, ray grids, surface models, beam sizes, orientation, decentre, tilt, the other output, wavelength."""
    cases: list[Case] = []
    for name, factory in (("S-L", s_l), ("S-L-AL", s_l_al)):
        cases += [Case(f"{name} 필드 {n}²", factory, field_n=n) for n in (256, 1024, 2048)]
        cases += [Case(f"{name} 검출 {n}²", factory, det_n=n) for n in (128, 512, 1024)]
        cases += [Case(f"{name} n_rays {n}", factory, n_rays=n) for n in (64, 256)]
        cases += [Case(f"{name} {m}", factory, surface_model=m) for m in ("thin", "hybrid")]
        cases.append(Case(f"{name} D2", factory, pair=(2, 3)))
        cases.append(Case(f"{name} 0.532 µm", lambda f=factory: at_wavelength(f(), 0.532)))
    cases.append(Case("S-L 평면 마주봄", lambda: s_l(convex_facing=False)))
    # S-L's residual grows with the field grid (range table), so: between 1024² and 2048², with room above the cap, and
    # with less aberration or another lens on the same Debye route
    cases += [
        Case("S-L 필드 1536²", s_l, field_n=1536),
        Case("S-L 필드 2048², n_max 4096", s_l, field_n=2048, n_max=4096),
        Case("S-L 필드 2048², n_rays 256", s_l, field_n=2048, n_rays=256),
        Case("S-L 필드 2048², n_rays 512", s_l, field_n=2048, n_rays=512),
        Case("S-L 평면 마주봄 필드 2048²", lambda: s_l(convex_facing=False), field_n=2048),
        Case("S-L-AL 볼록 w0 3 필드 2048²", lambda: with_beam(s_l_al(convex_facing=True), 3.0), field_n=2048),
    ]
    cases += [Case(f"S-L w0 {w:g}", lambda w=w: with_beam(s_l(), w)) for w in (0.25, 0.5, 0.75, 1.5, 2.0, 2.5)]
    cases += [
        Case(f"S-L-AL 볼록 w0 {w:g}", lambda w=w: with_beam(s_l_al(convex_facing=True), w))
        for w in (1.0, 2.0, 3.0, 4.0, 6.0, 7.0)
    ]
    cases += [Case(f"S-L-AL w0 {w:g}", lambda w=w: with_beam(s_l_al(), w)) for w in (2.0, 8.0, 12.0)]
    cases += [
        Case("S-L L1 +x 0.05", _decentred(s_l(), "L1", (DECENTRE_MM, 0.0, 0.0)), fringes=True),
        Case("S-L L2 +z 0.05", _decentred(s_l(), "L2", (0.0, 0.0, DECENTRE_MM)), fringes=True),
        Case("S-L-AL L2 +z 0.25", _decentred(s_l_al(), "L2", (0.0, 0.0, 0.25)), fringes=True),
        Case("S-L M_B 1 mrad", lambda: s_l(m_b_tilt_mrad=1.0), fringes=True),
        Case("S-L-AL M_B 0.25 mrad", lambda: s_l_al(m_b_tilt_mrad=0.25), fringes=True),
    ]
    return cases


def _key(**params: Any) -> dict[str, Any]:
    return {"rev": REV, **params}


def _cached(ckpt: common.Checkpoint, key: dict[str, Any], make: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    found = ckpt.get(key)
    if found is not None:
        return found
    start = time.perf_counter()
    value = make()
    value["wall_s_provisional"] = time.perf_counter() - start
    print(f"{key}: {value['wall_s_provisional']:.1f} s", flush=True)
    return ckpt.put(key, value)


def run_case(ckpt: common.Checkpoint, case: Case) -> dict[str, Any]:
    def make() -> dict[str, Any]:
        scene = resolved(case.make())
        try:
            rec = measure_pair(
                scene,
                case.pair,
                field_n=case.field_n,
                det_n=case.det_n,
                surface_model=case.surface_model,
                n_rays=case.n_rays,
                n_max=case.n_max,
            )
        except (RuntimeError, ValueError) as ex:
            return {"error": str(ex)}
        for name in ("r1", "r2"):  # R1 assumes zR ≫ the path, so a small beam can leave it and stay inside R2
            v_dev = rec[f"v_pixel_dev_rel_{name}"] if case.fringes else rec[f"v_dev_rel_{name}"]
            rms = max(rec[name]["rms_abs_rad"], rec[name]["rms_rad"])
            rec[f"within_limits_{name}"] = v_dev <= V_TOL_REL and rms <= LAMBDA_OVER_31_RAD
        rec["fringes"] = case.fringes
        return rec

    return _cached(
        ckpt,
        _key(
            kind="case",
            name=case.name,
            field_n=case.field_n,
            det_n=case.det_n,
            pair=case.pair,
            model=case.surface_model,
            n_rays=case.n_rays,
        ),
        make,
    )


def compact(rec: dict[str, Any]) -> dict[str, Any]:
    """One row of a table in the result JSON; the whole record stays in the detail file."""
    if "error" in rec:
        return {"error": rec["error"]}
    return {
        "v": rec["v"],
        "v_r1": rec["v_r1"],
        "v_r2": rec["v_r2"],
        "v_dev_rel_r1": rec["v_dev_rel_r1"],
        "v_dev_rel_r2": rec["v_dev_rel_r2"],
        "v_pixel_dev_rel_r1": rec["v_pixel_dev_rel_r1"],
        "v_pixel_dev_rel_r2": rec["v_pixel_dev_rel_r2"],
        "signal_rms_rad": rec["signal_rms_rad"],
        "r1_abs_rms_rad": rec["r1"]["rms_abs_rad"],
        "r1_rms_rad": rec["r1"]["rms_rad"],
        "r1_flat_rms_rad": rec["r1"]["rms_flat_rad"],
        "r2_abs_rms_rad": rec["r2"]["rms_abs_rad"],
        "r2_rms_rad": rec["r2"]["rms_rad"],
        "r2_piston_rad": rec["r2"]["piston_rad"],
        "px_per_fringe_field_a_lit": rec["field"][0]["px_per_fringe"],
        "dx_field_a_mm": rec["field"][0]["dx_mm"],
        "representation_a": rec["representation"][0],
        "routes_a": rec["routes"][0],
        "warnings_a": rec["warnings"][0],
        "n_lit": rec["n_lit"],
        "n_lit_without_ray": rec["n_lit_without_ray"],
        "within_limits_r1": rec.get("within_limits_r1"),
        "within_limits_r2": rec.get("within_limits_r2"),
        "fringes": rec.get("fringes", False),
        "wall_s_provisional": rec.get("wall_s_provisional"),
    }


# ---- the result ------------------------------------------------------------------------------------------------------


def scene_criteria(name: str, b: dict[str, Any]) -> list[common.Criterion]:
    """The plan's limits on one gating scene, and what the references must satisfy for those limits to mean anything."""
    c, f = b["case"], b["four_step"]
    limit = LAMBDA_OVER_31_RAD
    out = [
        common.Criterion(
            "V 편차 (기준 R1)",
            c["v_dev_rel_r1"],
            V_TOL_REL,
            "<=",
            case=name,
            note=f"V {c['v']:.6f}, V_R1 {c['v_r1']:.6f}, V_R2 {c['v_r2']:.6f}",
        ),
        common.Criterion(
            "위상 RMS vs 광선 OPD, piston 포함",
            c["r1"]["rms_abs_rad"],
            limit,
            "<=",
            case=name,
            unit="rad",
            note=f"piston {c['r1']['piston_rad']:+.5f} rad, 초점 통과 π 포함",
        ),
        common.Criterion(
            "위상 RMS vs 광선 OPD, piston 제거",
            c["r1"]["rms_rad"],
            limit,
            "<=",
            case=name,
            unit="rad",
            note=f"신호 RMS {c['signal_rms_rad']:.5f} rad, R2 잔차 {c['r2']['rms_rad']:.5f} rad",
        ),
        common.Criterion(
            "4-step V vs mutual", f["v_dev_rel"], V_TOL_REL, "<=", case=name, note=f"V {f['v_4step']:.6f}"
        ),
        common.Criterion("4-step 위상 vs mutual", f["phase_pixel_rms_rad"], limit, "<=", case=name, unit="rad"),
        common.Criterion(
            "광선 kernel vs optray.trace 위치",
            max(t["position_mm"] for t in b["tracer"]),
            TRACE_TOL_MM,
            "<=",
            case=name,
            unit="mm",
        ),
        common.Criterion(
            "광선 kernel vs optray.trace OPL",
            max(t["opl_mm"] for t in b["tracer"]),
            TRACE_TOL_MM,
            "<=",
            case=name,
            unit="mm",
        ),
        common.Criterion(
            "브리지 주광선 OPL vs 광선 kernel",
            abs(c["opl_mm"][0] - c["opl_ray_mm"][0]),
            TRACE_TOL_MM,
            "<=",
            case=name,
            unit="mm",
        ),
    ]
    if b["pinned_v_ray"] is not None:
        out.append(
            common.Criterion("V_R1 vs 장면 고정값", abs(c["v_r1"] - b["pinned_v_ray"]), PIN_TOL, "<=", case=name)
        )
    return out


def sign_criteria(sign: dict[str, Any]) -> list[common.Criterion]:
    return [
        common.Criterion(
            "부호: f = 100 mm 초점 위치",
            abs(sign["z_focus_mm"] - 100.0),
            SIGN_TOL_MM,
            "<=",
            case="이상 렌즈",
            unit="mm",
            note=f"초점 {sign['z_focus_mm']:.3f} mm",
        ),
        common.Criterion("부호: 초점 앞 수렴", sign["z50"]["converges"], True, "==", case="z = 50 mm"),
        common.Criterion("부호: 초점 뒤 발산", not sign["z150"]["converges"], True, "==", case="z = 150 mm"),
        common.Criterion(
            "부호: 파동 vs 광선 (초점 앞)",
            sign["z50"]["r2"]["rms_abs_rad"],
            LAMBDA_OVER_31_RAD,
            "<=",
            case="z = 50 mm",
            unit="rad",
        ),
        common.Criterion(
            "부호: 파동 vs 광선 (초점 뒤, π 포함)",
            sign["z150"]["r2"]["rms_abs_rad"],
            LAMBDA_OVER_31_RAD,
            "<=",
            case="z = 150 mm",
            unit="rad",
        ),
    ]


def negative_controls(
    gating: dict[str, dict[str, Any]],
    wave_only: dict[str, dict[str, Any]],
    blind: dict[str, dict[str, Any]],
    asym: dict[str, dict[str, Any]],
    bad_kernel: dict[str, float],
    sign: dict[str, Any],
    fresnel_control: dict[str, float],
) -> list[dict[str, Any]]:
    limit = LAMBDA_OVER_31_RAD
    s_l_b = gating["S-L"]
    planted = s_l_b["planted"]
    real_r2 = s_l_b["case"]["r2"]["rms_rad"]
    controls = [
        {
            "name": "위상 부호를 뒤집은 지도 (S-L)",
            "expected": f"piston 제거 RMS > {limit:.4f} rad",
            "observed": f"{planted['conjugate_rms_rad']:.4f} rad",
            "ok": planted["conjugate_rms_rad"] > limit,
        },
        {
            "name": "초점 통과 π를 뺀 지도 (S-L)",
            "expected": "piston 포함 RMS만 걸림",
            "observed": f"포함 {planted['minus_abs_rms_rad']:.3f} rad, 제거 {planted['minus_rms_rad']:.4f} rad",
            "ok": planted["minus_abs_rms_rad"] > limit and planted["minus_rms_rad"] <= limit,
        },
        {
            "name": f"한 route의 전역 위상 {PLANTED_PISTON_RAD} rad (RK1, S-L)",
            "expected": f"piston 포함 RMS > {limit:.4f} rad",
            "observed": f"{planted['piston_abs_rms_rad']:.4f} rad",
            "ok": planted["piston_abs_rms_rad"] > limit,
        },
        {
            "name": "수차를 3배로 심은 지도 (S-L)",
            "expected": f"RMS > {limit:.4f} rad, V 편차 > {V_TOL_REL}",
            "observed": f"{planted['tripled_rms_rad']:.4f} rad, {planted['tripled_v_dev_rel']:.4f}",
            "ok": planted["tripled_rms_rad"] > limit and planted["tripled_v_dev_rel"] > V_TOL_REL,
        },
        {
            "name": "4-step 단계 순서를 바꿈 (S-L)",
            "expected": f"위상 RMS > {limit:.4f} rad",
            "observed": f"{s_l_b['four_step']['wrong_order_rms_rad']:.4f} rad",
            "ok": s_l_b["four_step"]["wrong_order_rms_rad"] > limit,
        },
        {
            "name": f"광선 kernel 굴절률 {bad_kernel['dn']:g} 오차 (기준 쪽 결함, S-L)",
            "expected": f"RMS > {limit:.4f} rad",
            "observed": f"포함 {bad_kernel['rms_abs_rad']:.3f} rad, 제거 {bad_kernel['rms_rad']:.4f} rad",
            "ok": bad_kernel["rms_abs_rad"] > limit,
        },
        {
            "name": "Fresnel 모델: 수차를 모르는 기준",
            "expected": f"RMS > {limit:.4f} rad",
            "observed": f"{fresnel_control['rms_rad']:.3f} rad (신호 {fresnel_control['signal_rms_rad']:.3f} rad)",
            "ok": fresnel_control["rms_rad"] > limit,
        },
        {
            "name": "부호 시험: 공액 파면",
            "expected": f"RMS > {limit:.4f} rad",
            "observed": f"{sign['z50']['conjugate_rms_rad']:.3f} rad",
            "ok": sign["z50"]["conjugate_rms_rad"] > limit,
        },
    ]
    for name, rec in asym.items():
        controls.append(
            {
                "name": f"A 팔 상 뒤집기 3종, 비대칭 빔 ({name}; 원형 빔은 이 결함을 못 본다)",
                "expected": f"셋 다 V 편차 > {V_TOL_REL}, 실제 파동은 그 안",
                "observed": (
                    f"V 기준 {rec['v_ref']:.4f}, 파동 {rec['wave']['v']:.4f} (편차 {rec['wave']['v_dev_rel']:.4f}); "
                    f"180° {rec['rot180']['v_dev_rel']:.4f}, u 거울 {rec['mirror_u']['v_dev_rel']:.4f}, v 거울 "
                    f"{rec['mirror_v']['v_dev_rel']:.4f}"
                ),
                "ok": rec["wave"]["v_dev_rel"] <= V_TOL_REL
                and min(rec[key]["v_dev_rel"] for key in ("rot180", "mirror_u", "mirror_v")) > V_TOL_REL,
            }
        )
    for name, rec in wave_only.items():
        controls.append(
            {
                "name": f"파동만 L2 {DEFOCUS_MM} mm 어긋남 ({name})",
                "expected": f"RMS > {limit:.4f} rad",
                "observed": f"{rec['defocus']['r1']['rms_rad']:.4f} rad, V 편차 {rec['defocus']['v_dev_rel_r1']:.4f}",
                "ok": rec["defocus"]["r1"]["rms_rad"] > limit,
            }
        )
        controls.append(
            {
                "name": f"파동만 M_B 기울임 ({name})",
                "expected": f"RMS > {limit:.4f} rad",
                "observed": f"{rec['m_b_tilt']['r1']['rms_rad']:.3f} rad",
                "ok": rec["m_b_tilt"]["r1"]["rms_rad"] > limit,
            }
        )
    for name, b in gating.items():
        interp = b["interp"]
        controls.append(
            {
                "name": f"쌍선형 보간 ({name})",
                "expected": "같은 비교에서 3차보다 오차가 큼",
                "observed": (
                    f"3차 {interp['cubic']['rel_l2_a_lit']:.2e}, 쌍선형 {interp['bilinear']['rel_l2_a_lit']:.2e}"
                ),
                "ok": interp["bilinear"]["rel_l2_a_lit"] > interp["cubic"]["rel_l2_a_lit"],
            }
        )
    ideal = blind["S-L"]
    controls.append(
        {
            "name": "이상 렌즈 파동 vs LA1131 기준 (S-L): 계획 한도의 맹점",
            "expected": (
                f"계획 한도는 못 잡을 수 있음. R2 잔차가 실제 렌즈({real_r2:.5f} rad)의 10배 이상이면 추정기는 구분함"
            ),
            "observed": (
                f"V 편차 {ideal['v_dev_rel_r1']:.4f}, R1 RMS {ideal['rms_r1_rad']:.4f} rad, 계획 한도 발동 "
                f"{ideal['plan_limits_fire']}, R2 잔차 {ideal['rms_r2_rad']:.4f} rad"
            ),
            "ok": ideal["rms_r2_rad"] >= 10.0 * real_r2,
        }
    )
    return controls


def _walk_text(rows: list[dict[str, Any]]) -> str:
    return ", ".join(f"{row['plane']} {row['r2_rms_rad']:.5f}" for row in rows)


def route_summary(table: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """RK1's table: the worst R2 residual per way of crossing the focus (arm A's first leg that is not an ASM), the main
    path only, because the ``thin`` oracle is not one."""
    out: dict[str, dict[str, Any]] = {}
    for row in table:
        if "error" in row or row["case"].endswith("thin"):
            continue
        focus = next((leg for leg in row["routes_a"] if leg != "asm"), "asm")
        entry = out.setdefault(focus, {"cases": 0, "worst_case": "", "r2_rms_rad": 0.0, "r2_abs_rms_rad": 0.0})
        entry["cases"] += 1
        if row["r2_rms_rad"] >= entry["r2_rms_rad"]:
            entry["worst_case"] = row["case"]
            entry["r2_rms_rad"] = row["r2_rms_rad"]
        entry["r2_abs_rms_rad"] = max(entry["r2_abs_rms_rad"], row["r2_abs_rms_rad"])
    return out


def _wrong_waves(row: dict[str, Any]) -> str:
    """The three wrong waves of one ``power_row``, with whether the plan's limits catch each."""

    def caught(entry: dict[str, Any]) -> str:
        return "걸림" if entry["fires"] else "통과"

    half, ideal, thin = row["half_missing"], row["ideal"], row["thin"]
    return (
        f"수차 절반 누락 V 편차 {half['v_dev_rel']:.3f}, RMS {half['rms_rad']:.3f} rad ({caught(half)}); 이상 렌즈 V "
        f"편차 {ideal['v_dev_rel']:.3f}, RMS {ideal['rms_rad']:.3f} rad ({caught(ideal)}); thin V 편차 "
        f"{thin['v_dev_rel']:.3f}, RMS {thin['rms_rad']:.3f} rad ({caught(thin)})"
    )


def _real_wave(row: dict[str, Any]) -> str:
    real = row["real"]
    return (
        f"실제 파동 V 편차 {real['v_dev_rel']:.4f}, RMS {real['rms_rad']:.4f} rad, piston 포함 "
        f"{real['rms_abs_rad']:.4f} rad, 신호 {row['signal_rms_rad']:.3f} rad, 한도가 보는 수차 오차 "
        f"{100.0 * row['smallest_error_caught']:.0f} %"
    )


def _power_notes(
    power: dict[str, dict[str, Any]], stress: dict[str, dict[str, Any]], table: list[dict[str, Any]]
) -> list[str]:
    """AC-36's row as written, and what would give it power. Proposals only, for the G0 report."""
    s_l_row, al_row, convex, beam = (
        power["S-L"],
        power["S-L-AL"],
        power["S-L-AL 볼록"],
        power[f"S-L w0 {POWER_W0_MM:g}"],
    )
    scene_grid, fine_grid = (stress[name]["case"] for name in stress)
    same = [
        row
        for row in table
        if row["case"].startswith(("S-L 필드", "S-L 검출", "S-L n_rays", "S-L hybrid", "S-L D2")) and "error" not in row
    ]
    worst_rms = max(row["r1_rms_rad"] for row in same)
    worst_v = max(row["v_dev_rel_r1"] for row in same)
    worst_r2 = max(row["r2_rms_rad"] for row in same)
    rim = math.exp(-18.0)
    option_a = "방안 a (추천)" if _power_proposals(power)["ac36.power_recommended"] == "a" else "방안 a"
    return [
        "AC-36 행의 힘 (G0 보고용 제안, 한도는 바꾸지 않음). 지금 행으로는 렌즈의 수차를 시험하지 못한다. S-L: "
        f"{_real_wave(s_l_row)}. {_wrong_waves(s_l_row)}. S-L-AL: 신호 {al_row['signal_rms_rad']:.5f} rad라 누락할 "
        f"수차가 없어 어떤 한도로도 누락은 못 본다. 더해진 오차만 본다: {_wrong_waves(al_row)}.",
        f"{option_a}: 볼록면 마주봄을 게이트 장면으로 더한다. 장면도 한도도 그대로 쓴다. {_real_wave(convex)}. "
        f"{_wrong_waves(convex)}. 계획이 뺀 이유인 3 w의 {scene_grid['px_per_fringe_detector_at_r']['r=3w']:.1f} "
        f"px/무늬는 세기 {rim:.1e}인 테두리 값이다. 양쪽 팔이 켜진 곳에서는 검출면 "
        f"{scene_grid['px_per_fringe_detector_lit']:.1f} px/무늬이고, 512²/256²와 1024²/1024²의 V 차는 "
        f"{abs(scene_grid['v'] - fine_grid['v']):.1e}이다.",
        f"방안 b: 더 센 수차. S-L을 w0 {POWER_W0_MM:g} mm로 (M, BS 반경 {8.0 * POWER_W0_MM:g} mm), 한도 그대로. "
        f"{_real_wave(beam)}. {_wrong_waves(beam)}. 계획의 장면을 바꾸고 route가 바뀌어 R2 잔차가 "
        f"{beam['real']['r2_rms_rad']:.5f} rad로 커진다 (S-L {s_l_row['real']['r2_rms_rad']:.5f} rad).",
        f"방안 c: S-L의 한도를 조인다. R1 기준 RMS {POWER_PHASE_R1_RAD} rad, V {100.0 * POWER_V_REL:g} %로: S-L 격자 "
        f"범위 실제 최악 {worst_rms:.4f} rad, {worst_v:.4f}; thin {s_l_row['thin']['rms_rad']:.4f} rad; 이상 렌즈 "
        f"{s_l_row['ideal']['rms_rad']:.4f} rad, {s_l_row['ideal']['v_dev_rel']:.4f}. 방안 d: R2 기준 RMS "
        f"{POWER_PHASE_R2_RAD} rad로: 실제 최악 {worst_r2:.5f}, thin {s_l_row['thin']['r2_rms_rad']:.4f}, 이상 렌즈 "
        f"{s_l_row['ideal']['r2_rms_rad']:.4f} rad. 둘 다 물리 허용치를 조이는 것이고 S-L-AL의 누락은 여전히 못 "
        "본다. d는 기준도 바꾼다.",
    ]


def _power_proposals(power: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The options of ``_power_notes`` as constants for the G0 report. ``a`` is recommended only if the measured row
    says it holds: the real wave passes and both missing-aberration waves are caught."""
    if not power:
        return {}
    convex = power["S-L-AL 볼록"]
    holds = not convex["real"]["fires"] and convex["half_missing"]["fires"] and convex["ideal"]["fires"]
    return {
        "ac36.power_recommended": "a" if holds else "측정이 a를 지지하지 않음",
        "ac36.power_a_gating_scene": "S-L-AL convex_facing=True, 필드 512², 검출 256², 한도 그대로",
        "ac36.power_b_s_l_w0_mm": POWER_W0_MM,
        "ac36.power_b_s_l_radius_m_bs_mm": 8.0 * POWER_W0_MM,
        "ac36.power_c_s_l_phase_rms_rad": POWER_PHASE_R1_RAD,
        "ac36.power_c_s_l_v_rel": POWER_V_REL,
        "ac36.power_d_s_l_phase_rms_rad_vs_r2": POWER_PHASE_R2_RAD,
    }


def _notes(
    gating: dict[str, dict[str, Any]],
    stress: dict[str, dict[str, Any]],
    blind: dict[str, dict[str, Any]],
    table: list[dict[str, Any]],
    walks: dict[str, list[dict[str, Any]]],
    fresnel: list[dict[str, Any]],
    coarse: dict[str, dict[str, Any]],
    power: dict[str, dict[str, Any]],
) -> list[str]:
    sl, al = gating["S-L"], gating["S-L-AL"]
    ideal = blind["S-L"]
    notes = [
        f"S-L의 V {sl['case']['v']:.5f}가 V_R1 {sl['case']['v_r1']:.5f}보다 낮은 것은 오차가 아니라 회절이다. A 팔 "
        f"유효 거리 {-sl['case']['abcd_a']['b']:.1f} mm와 B 팔 {sl['case']['abcd_b']['b']:.1f} mm의 곡률 차가 수차와 "
        f"같은 부호로 더해진다. 광선에 Gaussian 회절을 얹은 R2는 V {sl['case']['v_r2']:.5f}, 위상 잔차 "
        f"{sl['case']['r2']['rms_rad']:.5f} rad이다.",
        f"계획 한도의 맹점: S-L의 신호(광선 위상 자체)가 {sl['case']['signal_rms_rad']:.3f} rad이고 V_R1이 1에서 "
        f"{1.0 - sl['case']['v_r1']:.4f} 떨어져 있어, 수차가 전혀 없는 이상 렌즈 파동도 V 편차 "
        f"{ideal['v_dev_rel_r1']:.4f}, RMS {ideal['rms_r1_rad']:.4f} rad로 한도 2 %, λ/31을 통과한다. S-L-AL은 신호가 "
        f"{al['case']['signal_rms_rad']:.5f} rad라 더 그렇다 (null 시험). 렌즈 수차 전달을 실제로 시험하는 것은 "
        "비게이트인 볼록면 마주봄과 R2 잔차다.",
    ]
    if power:
        notes += _power_notes(power, stress, table)
    if stress:
        name = next(iter(stress))
        b = stress[name]["case"]
        notes.append(
            f"스트레스 ({name}): 신호 {b['signal_rms_rad']:.3f} rad > λ/31이라 힘이 있는 시험이다. V {b['v']:.5f} vs "
            f"V_R1 {b['v_r1']:.5f}, R1 RMS {b['r1']['rms_rad']:.5f} rad, R2 RMS {b['r2']['rms_rad']:.5f} rad. 이상 "
            f"렌즈는 여기서 걸린다: V 편차 {blind[name]['v_dev_rel_r1']:.3f}, RMS {blind[name]['rms_r1_rad']:.3f} rad."
        )
    interp = sl["interp"]
    notes.append(
        f"p0-compose 메모 (곡률 잔차 보간 2.3 %, 4 px/무늬): S-L A 팔은 lit 경계에서 "
        f"{interp['px_per_fringe_lit_field_a']:.1f} px/무늬, r = w에서 "
        f"{sl['case']['px_per_fringe_field_at_r']['r=1w']:.0f} px/무늬라 게이트 장면에는 영향이 없다. 스펙트럼 ×4 대비 "
        f"rel L2 {interp['cubic']['rel_l2_a_lit']:.1e}, ΔV {interp['cubic']['dv']:+.1e}, 위상 RMS 변화 "
        f"{interp['cubic']['drms_r1_rad']:+.1e} rad. 표: params.interp, params.interp_kernel_table."
    )
    for name, row in coarse.items():
        notes.append(
            f"보간이 가장 성긴 범위 사례 ({name}): lit 경계 {row['px_per_fringe_lit_field_a']:.1f} px/무늬에서 rel L2 "
            f"{row['cubic']['rel_l2_a_lit']:.1e}, ΔV {row['cubic']['dv']:+.1e}, 위상 RMS 변화 "
            f"{row['cubic']['drms_r1_rad']:+.1e} rad."
        )
    for name, rows in walks.items():
        notes.append(f"R2 잔차가 생기는 곳 ({name}, 단일 팔, rad): {_walk_text(rows)}.")
    routes_worst = route_summary(table)
    if routes_worst:
        cells = [
            f"{name} {e['cases']}건, RMS {e['r2_rms_rad']:.5f}, piston 포함 {e['r2_abs_rms_rad']:.5f} "
            f"({e['worst_case']})"
            for name, e in sorted(routes_worst.items(), key=lambda kv: kv[1]["r2_rms_rad"])
        ]
        notes.append("RK1, 초점을 지나는 방식별 파동의 R2 잔차 최대 (rad): " + "; ".join(cells) + ".")
    if fresnel:
        cells = [f"w {r['w_mm']:g} mm: {r['rms_rad']:.1e} (신호 {r['signal_rms_rad']:.2f})" for r in fresnel]
        floor = (
            f"S-L의 R2 잔차 {sl['case']['r2']['rms_rad']:.5f} rad는 이 바닥({fresnel[0]['rms_rad']:.5f} rad)과 같은 "
            "크기다"
        )
        notes.append(
            "광선·파이프라인 없이 얇은 렌즈와 Fresnel 적분만으로 계산한 파동은 초점 뒤에서 R2와 rad 단위로 "
            + "; ".join(cells)
            + f" 차이다. {floor}. 수차가 커지면 파동의 R2 잔차만 늘어나므로 (위 표) 그 증가는 회절이 아니라 초점 "
            "영역을 지나는 route의 수치 오차로 본다 (L2 앞에서 이미 대부분 생김, 원인 후보: pop4._caustic_coupling이 "
            "설명하는 동심 구간의 기울기 이동, 미검증)."
        )
    by_case = {row["case"]: row for row in table}
    if "S-L 필드 2048²" in by_case:
        grown = ["S-L 필드 256²", "S-L 필드 1024²", "S-L 필드 1536²", "S-L 필드 2048²", "S-L 필드 2048², n_max 4096"]
        others = ["S-L 평면 마주봄 필드 2048²", "S-L-AL 필드 2048²", "S-L-AL 볼록 w0 3 필드 2048²"]
        cells = "; ".join(f"{name} {by_case[name]['r2_rms_rad']:.5f}" for name in grown)
        rest = "; ".join(f"{name} {by_case[name]['r2_rms_rad']:.5f}" for name in others)
        at_256 = by_case["S-L 필드 2048², n_rays 256"]["r2_rms_rad"]
        at_512 = by_case["S-L 필드 2048², n_rays 512"]["r2_rms_rad"]
        before, after = walks["S-L 필드 2048²"][3]["r2_rms_rad"], walks["S-L 필드 2048²"][4]["r2_rms_rad"]
        cause = (
            "a2 광선 격자가 원인이다: n_rays는 128로 고정인데 창은 N에 비례해 넓어져 노드 간격이 빔에 비해 성겨진다"
            if at_512 <= 1.5 * sl["case"]["r2"]["rms_rad"]
            else "광선 격자만으로 설명되지 않아 원인은 미확인이다"
        )
        notes.append(
            f"필드 격자를 키우면 S-L의 R2 잔차가 줄지 않고 오히려 커진다 (장면 격자 512²는 "
            f"{sl['case']['r2']['rms_rad']:.5f} rad): {cells}. n_max를 올려도 줄지 않으니 캡 때문은 아니다. 2048²의 "
            f"plane walk에서 L2 앞 {before:.5f}, L2 뒤 {after:.5f} rad로 L2의 a2 연산자에서 생기고, 2048²에서 n_rays를 "
            f"늘리면 256에서 {at_256:.5f}, 512에서 {at_512:.5f} rad다: {cause}. 같은 격자의 다른 사례: {rest}. λ/31에 "
            "비하면 작지만 2048²를 기준 삼는 비교에서는 이 값을 알아야 한다."
        )
        thin, thin_sl = by_case["S-L-AL thin"], by_case["S-L thin"]
        notes.append(
            f"a1 오라클 thin (주 경로 아님, 게이트 아님)은 S-L-AL에서 V 편차 {thin['v_dev_rel_r1']:.3f}, RMS "
            f"{thin['r1_rms_rad']:.3f} rad로 한도 밖이고, S-L에서는 V 편차 {thin_sl['v_dev_rel_r1']:.4f}, RMS "
            f"{thin_sl['r1_rms_rad']:.3f} rad로 한도 안이다."
        )
    outside_r1 = [row["case"] for row in table if row.get("within_limits_r1") is False]
    outside_r2 = [row["case"] for row in table if row.get("within_limits_r2") is False]
    failed = [row["case"] for row in table if "error" in row]
    routes = sorted({leg for row in table for leg in row.get("routes_a", [])})
    notes.append(
        f"범위 표의 route: {routes}. 비게이트 사례 중 한도 밖: R1 기준 {outside_r1 or '없음'} (R1은 zR ≫ 경로 가정), "
        f"R2 기준 {outside_r2 or '없음'}. 실패한 사례: {failed or '없음'}."
    )
    return notes


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fresh", action="store_true", help="empty the checkpoint first (the final run does)")
    args = parser.parse_args(argv)
    quick = common.quick()
    ckpt = common.checkpoint(EXP)
    if args.fresh:
        ckpt.clear()
    field_n, det_n = (QUICK_FIELD, QUICK_DET) if quick else (GRID_SCENE, None)
    scenes = {"S-L": s_l(), "S-L-AL": s_l_al()}
    tilts = {"S-L": 1.0, "S-L-AL": 0.25}
    with common.cpu_slots(1):
        sign = _cached(ckpt, _key(kind="sign", quick=quick), lambda: sign_test(*((64, 32) if quick else (256, 128))))
        gating = {
            name: _cached(ckpt, _key(kind="bundle", name=name, quick=quick), lambda b=base: bundle(b, field_n, det_n))
            for name, base in scenes.items()
        }
        wave_only = {
            name: _cached(
                ckpt,
                _key(kind="wave_only", name=name, quick=quick),
                lambda b=base, t=tilts[name]: wave_only_controls(b, field_n, det_n, t),
            )
            for name, base in scenes.items()
        }
        blind = {
            name: _cached(
                ckpt, _key(kind="blind", name=name, quick=quick), lambda b=base: blind_spot(b, field_n, det_n)
            )
            for name, base in scenes.items()
        }
        asym = {
            name: _cached(
                ckpt, _key(kind="asym", name=name, quick=quick), lambda b=base: asymmetric_check(b, field_n, det_n)
            )
            for name, base in scenes.items()
        }
        bad_kernel = _cached(
            ckpt, _key(kind="bad_kernel", quick=quick), lambda: bad_kernel_control(s_l(), field_n, det_n)
        )
        stress: dict[str, dict[str, Any]] = {}
        ranges: dict[str, dict[str, Any]] = {}
        walks: dict[str, list[dict[str, Any]]] = {}
        coarse: dict[str, dict[str, Any]] = {}
        power: dict[str, dict[str, Any]] = {}
        convex = s_l_al(convex_facing=True)
        if not quick:
            stress = {
                "S-L-AL 볼록 (장면 격자 512²/256²)": _cached(
                    ckpt, _key(kind="stress", grid="scene"), lambda: bundle(convex, GRID_SCENE, None)
                ),
                "S-L-AL 볼록 (해상 격자 1024²/1024²)": _cached(
                    ckpt, _key(kind="stress", grid="fine"), lambda: bundle(convex, 1024, 1024)
                ),
            }
            for name in stress:
                blind[name] = _cached(
                    ckpt, _key(kind="blind", name="convex"), lambda: blind_spot(convex, GRID_SCENE, None)
                )
            ranges = {case.name: run_case(ckpt, case) for case in range_cases()}
            coarse = {
                name: _cached(ckpt, _key(kind="interp", name=name), lambda b=base: interp_case(b))
                for name, base in (
                    ("S-L w0 2", with_beam(s_l(), 2.0)),
                    ("S-L w0 2.5", with_beam(s_l(), 2.5)),
                    ("S-L-AL 볼록 w0 7", with_beam(convex, 7.0)),
                )
            }
            walks = {
                name: _cached(ckpt, _key(kind="walk", name=name), lambda b=base, n=n: {"rows": plane_walk(b, n)})[
                    "rows"
                ]
                for name, base, n in (
                    ("S-L", s_l(), GRID_SCENE),
                    ("S-L w0 2", with_beam(s_l(), 2.0), GRID_SCENE),
                    ("S-L-AL", s_l_al(), GRID_SCENE),
                    ("S-L-AL 볼록", convex, GRID_SCENE),
                    ("S-L 필드 2048²", s_l(), 2048),
                )
            }
            power = {
                name: _cached(ckpt, _key(kind="power", name=name), lambda b=base: power_row(b, GRID_SCENE, None))
                for name, base in (
                    ("S-L", s_l()),
                    ("S-L-AL", s_l_al()),
                    ("S-L-AL 볼록", convex),
                    (f"S-L w0 {POWER_W0_MM:g}", with_beam(s_l(), POWER_W0_MM)),
                    ("S-L-AL 볼록 w0 4", with_beam(convex, 4.0)),
                )
            }
        fresnel = _cached(ckpt, _key(kind="fresnel"), fresnel_rows)
    kernel_table = interp_kernel_table()
    criteria = [c for name, b in gating.items() for c in scene_criteria(name, b)] + sign_criteria(sign)
    controls = negative_controls(
        gating, wave_only, {k: v for k, v in blind.items() if k in scenes}, asym, bad_kernel, sign, fresnel["control"]
    )
    passed = all(c.passed for c in criteria) and all(c["ok"] for c in controls)
    table = [{"case": name, **compact(rec)} for name, rec in ranges.items()]
    sl, al = gating["S-L"]["case"], gating["S-L-AL"]["case"]
    summary = (
        f"S-L: V {sl['v']:.4f} vs 광선 {sl['v_r1']:.4f} (편차 {100.0 * sl['v_dev_rel_r1']:.2f} %), 위상 RMS "
        f"{sl['r1']['rms_abs_rad']:.4f} rad; S-L-AL: V {al['v']:.5f} (편차 {100.0 * al['v_dev_rel_r1']:.3f} %), "
        f"{al['r1']['rms_abs_rad']:.4f} rad. 한도 2 %, λ/31 = {LAMBDA_OVER_31_RAD:.4f} rad. 이상 렌즈도 통과하는 맹점 "
        "있음."
    )
    routes = sorted({leg for row in table for leg in row.get("routes_a", [])})
    common.write_result(
        EXP,
        "합격" if passed else "사용자 보고",
        summary,
        criteria,
        negative_controls=controls,
        proposals=_power_proposals(power),
        checked_range={
            "gating_grid": {"field_n": GRID_SCENE, "detector_n": DET_SCENE},
            "field_n": [256, 512, 1024, 1536, 2048],
            "n_max": [2048, 4096],
            "detector_n": [128, 256, 512, 1024],
            "n_rays": [64, 128, 256],
            "surface_model": ["ray", "hybrid", "thin"],
            "signal_rms_rad": {
                "null": al["signal_rms_rad"],
                "mid": sl["signal_rms_rad"],
                "large": stress[next(iter(stress))]["case"]["signal_rms_rad"] if stress else None,
            },
            "w0_mm": {
                "S-L": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5],
                "S-L-AL 볼록": [1, 2, 3, 4, 5, 6, 7],
                "S-L-AL": [2, 5, 8, 12],
            },
            "wavelength_um": [0.532, HENE_UM],
            "decentre_mm": [DECENTRE_MM, 0.25],
            "m_b_tilt_mrad": [0.25, 1.0],
            "detector": ["D1", "D2"],
            "routes_seen": routes,
            "not_checked": [
                "M² ≠ 1",
                "렌즈 뒤 거울 왕복 (E1f)",
                "광대역 (E2 S-L-B)",
                "기울인 검출면",
                "Fresnel 코팅 (모든 장면에서 끔)",
            ],
        },
        params={
            "limit_rms_rad": LAMBDA_OVER_31_RAD,
            "limit_v_rel": V_TOL_REL,
            "gating": {name: compact(b["case"]) for name, b in gating.items()},
            "four_step": {name: b["four_step"] for name, b in gating.items()},
            "interp": {**{name: b["interp"] for name, b in {**gating, **stress}.items()}, **coarse},
            "interp_kernel_table": kernel_table,
            "nyquist": {name: b["nyquist"] for name, b in {**gating, **stress}.items()},
            "stress": {name: compact(b["case"]) for name, b in stress.items()},
            "blind_spot": blind,
            "asymmetric_beam": asym,
            "sign": sign,
            "range": table,
            "route_summary": route_summary(table),
            "plane_walk": walks,
            "fresnel_model": fresnel["rows"],
            "power": power,
        },
        notes_ko=_notes(gating, stress, blind, table, walks, fresnel["rows"], coarse, power),
    )
    common.write_detail(
        EXP,
        {
            "gating": gating,
            "stress": stress,
            "wave_only": wave_only,
            "asymmetric_beam": asym,
            "bad_kernel": bad_kernel,
            "range": ranges,
        },
    )
    for c in criteria:
        print(f"{'ok  ' if c.passed else 'FAIL'} {c.name} [{c.case}]: {c.value} (limit {c.limit}) {c.note}")
    for c in controls:
        print(f"{'ok  ' if c['ok'] else 'FAIL'} control {c['name']}: {c['observed']}")
    print(f"verdict {'합격' if passed else '사용자 보고'}; {common.result_path(EXP)}")


if __name__ == "__main__":
    main()
