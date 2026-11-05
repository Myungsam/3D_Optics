"""E3: can the fringe preview appear within 0.2 s after a drag stops? Plan line 291, row line 407, lane row p0-preview.

Re-run from a clean checkout, no other input: ``uv run python scripts/bench_p0/e3_preview.py``. ``OPTRAY_BENCH_QUICK=1``
is a smoke test (few scenes, small dense sums, 2 runs per case). ``run_all.py --timed`` (the lead's drain) runs the same
file: only the timed section, through ``common.timed_section``, keeping the accuracy part of the ``E3.json`` it finds.
``--s-li`` re-measures S-LI's arms alone (seconds, deterministic, no slot) and keeps every other number of that
``E3.json``, naming the commit they came from in ``params.full_run_commit`` and in the notes (``update_s_li``).

The two tiers start from a resolved ``Scene`` (positions numeric, as a document holds them, lens files already loaded)
and end in a ready display map:

- **T1** (``preview_t1``): each arm built on the product's 256² preview tier at the centre emitter and wavelength, in
  parallel within the caller's thread budget, then ``compose.evaluate_arm`` on the scene's detector grid. An arm whose
  surfaces are all flat takes ``thin`` (a1), which equals ``ray`` (a2) there to 1e-7 and skips its ray map and routing
  fit (``arm_surface_model``). The field is evaluated bilinearly (``order=1``): û is smooth at the centre emitter.
  ``point_field`` sets an emitter's peak to 1 on each arm's own input plane, and arms can enter on different planes
  (S-LI: a splitter comes first, 150 and 250 mm from the emitter), so each arm is scaled back to the first element's
  plane, ``r_ref/r0`` (``emitter_scale``), which is T0's convention. Without it S-LI's arms differ by (250/150)² in
  power, and its balanced V reads 0.882. Every other timed scene has the scale exactly 1 (``check_s_li``).
- **T0** (``preview_t0``): 64² f64 rays per arm, inside the 3 w circle (a laser's waist positions, an LED's slopes up to
  3θ). Their hits fit polynomials over the detector plane (``arm_maps``): OPL, and the launch coordinate ``q(P)`` of the
  ray through each point. Amplitude = launch weight(q) × ray density |∂q/∂P|, so no fit of its own, and a fan cell whose
  ray was vignetted is dark at its pixels. Rays have no Gouy phase, so the pilot's comes from the parabasal blocks
  (``arm_gouy_rad``); without it S-L's lens arm is off by π. ``near_caustic``: no single-valued ``q(P)`` (S-LI's image
  plane) gives ``Refused``, and the job shows T1. The badge "대략" goes up for an oblique ideal lens (plan line 201) and
  for ``λL/(πw²) > GEOMETRIC_LIMIT``, where rays stop describing the beam (``check_geometric_limit``).

An oblique ideal lens (the chief meets it off its vertex or at an angle: a dragged lens) is rejected by the bridge's
default options. Both tiers then take ``allow_oblique_paraxial=True``, and T1 builds that scene under
``proto.paraxial_patch`` (M1's ``paraxial-offaxis``, E1g), entered before its arm threads start. On-axis scenes stay out
of the patch: it would give the same bits (E1g), but its per-surface parabasal blocks are a prototype cost M1's
threshold check does not have. T0 on such a scene does not read a neighbour ray's OPL, which plan line 201 forbids: that
OPL leaves the stigmatic model at tilt, and fringes made from it drift off the ray directions, where T1 stays
(``check_oblique``). T0's map there is fitted to the rays' directions on the detector plane, Malus's ``∇OPL = n·d``, and
anchored on the chief's OPL (``wavefront_from_directions``).

Both then share ``_finish``: the temporal term of the sampling rules (``fit_opl``: Chebyshev ``OPL_a(σ)``, an arm with
no dispersion takes one trace; per-frame ``D_max``; ``compose.CarrierFreeLUT``; the coherence window) and the spatial
term (``spatial_contrast``). The spatial term comes from Hamilton's point characteristic: ``∂OPL_a/∂x_e = −n0·L_a(P)``,
with ``L_a`` the launch direction cosine of arm a's ray through P, so ``u_i(P) = a_i·|L_a(P) − L_b(P)|/λ`` is a ray
quantity at every pixel. T1 takes it from a 17² fan.

What is measured
    Timing: 20 cold runs per case and tier through ``common.timed_section``, round robin, ``rec.sample()`` clearing the
    FFT layer's caches first. One warm-up per process comes first and is kept apart (``first_ms``): its imports happen
    once per GUI session. Limit: p95 ≤ 200 ms (plan row, spec R10), per case. Provisional runs hold ``cpu_slots(1)``, so
    the arms run one after the other on one thread among the other lanes: an upper bound, not the answer. Beside the
    plan's scenes: S-LI, T1 alone (``T1_ONLY_CASES``), because T0 has no answer on its image plane, and oblique lenses,
    collimator and single arm. ``T0 채택`` covers neither S-LI nor what its "대략" leaves open: ``main`` names them.
    ``budget_probe`` is a run under 20 s with the real budget of 4 threads (2 per arm), no slot held, to see the
    parallel path go: 3 runs per case, provisional all the same.

    Spatial approximation: area V of §6.4 at the plan's u points on S-S, near (0, 0.5, 1.5, 5.5) and far (2.5, 5.5,
    10.5, 30.5, 41.5), against the finished result: a dense emitter sum through ``cache.replay`` (the a2 build, the
    rule's ``M_x``; ``dense_s_s``, checkpointed), with the analytic §6.4a integral beside it. Limit ±0.05 (plan line
    291).

    Beyond the row, so a wrong preview cannot pass on time alone (``params.accuracy.checks``, S-D also as a criterion):
    S-D V against a dense Sellmeier sum over frames at L = 1, 2, 5, 10; S-TS against the §6.4b integral; fringe spacing
    against §6.1; S-T pixel V against the dense FT, window-straddling frame included; S-L and S-L-B against ray
    references; T0 against T1 on every case; ``thin`` vs ``ray``, bilinear vs cubic; u(P) that varies across the beam
    against a dense ray emitter sum (``check_pixel_contrast``); Chebyshev K over 2 to 100 nm (``check_chebyshev``); T0
    against T1 under the patch over the lens's tilt and decentre (``check_oblique``); the limits named below.

Limits found and not hidden: the sinc only sees the slope of the OPD in ``x_e``. An even OPD (S-EV′) has slope 0, so the
preview says V ≈ 1 against 0.68 finished; ``check_even_opd`` measures that and a second-order candidate, not in the
timed path. Centre-emitter intensity has no beam walk, so a scene with S/w ≫ 1 (S-W′) shows a narrower beam
(``check_beam_walk``). The pixel OPD is taken at the centre wavelength (plan's L3 caveat, F26): measured on S-L-B
against a dense ray spectrum.

Not checked: two detectors at once (each costs its own two arms), GUI repaint time, three or more arms, an excluded arm
(a rejected arm gives ``Refused`` here; the job's handling is M1), the T1 operator of M1 itself (the patch stands in for
it), a real drag sequence: "cold" is the FFT layer cleared, the ZMX and glass tables stay loaded.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import common
import numpy as np
from numpy.polynomial import chebyshev
from numpy.typing import NDArray
from proto import compose as cp
from proto import metrics as mt
from proto import paraxial_patch
from proto import sampling as sp
from proto.bridge import (
    BenchOptions,
    BridgeRejected,
    PathSystem,
    build_path_system,
    chief_opl_mm,
    chief_ray,
    emitter_input,
    frame_at,
    pipeline,
    run_arm,
    source_plane_s,
    with_wavelength,
)
from proto.scene_path import arm_elements, resolved, scene_led, scene_source
from scipy import special

from optray.contracts.optics_types import Frame, RayBundle, TraceResult
from optray.contracts.source_imaging_types import LaserSource, PointSource
from optray.contracts.wave_types import GridSpec, SurfaceModel, pilot_from_waist
from optray.paraxial.parabasal import parabasal_matrices, propagate_Q
from optray.sources.led_section import GAUSS_CONE_WIDTHS, cone_na
from optray.trace.tracer import trace
from optray.wave import fft as wfft
from tests._infra import locks
from tests.data.bench_scenes import (
    Arm,
    Detector,
    Part,
    Scene,
    Source,
    beam_shift_mm,
    d_for_u_um,
    delta_t_for_opd_mm,
    e1g_pair,
    field_half_window_mm,
    input_tilt_phase,
    s_d,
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
    s_w_lowtilt,
)

F64 = NDArray[np.float64]
F32 = NDArray[np.float32]
_IDENTITY = Frame(((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)))

LIMIT_MS = 200.0  # plan row at line 407
V_TOL = 0.05  # plan line 291
S_D_TOL_REL = 0.02  # §6.5
FRINGE_TOL_REL = 0.01  # AC-31
T1_GRID = GridSpec()  # the product's preview tier: 256², capped at grid.n
OBLIQUE_OK = BenchOptions(allow_oblique_paraxial=True)
T0_RAYS = 64  # per axis, plan line 291
SLOPE_RAYS = 17  # T1's fan for the emitter slope map
LAUNCH_WIDTHS = 3.0  # a laser's fan reaches this many w; an LED's the pattern's 3θ
FIT_DEGREES = (4, 6, 8, 10, 12)
FIT_RMS_WAVES = 1.0 / 300.0  # the OPL fit stops here: V loss (2π·rms)²/2 = 2e-4
Q_RMS_CELLS = 0.5  # a launch-map fit further off than this many fan cells means no single-valued map
COARSE_N = 129  # smooth maps (amplitude, spatial contrast) are made here, then upsampled
LIT_REL = 1e-3  # both arms above this × their peak: the pixels that bound the LUT (plan line 268)
GEOMETRIC_LIMIT = 0.25  # λL/(πw²) above this: rays stop describing the beam, 3 % of intensity (T0's badge "대략")
DENSE_REV = 2  # checkpoint key: raise when the code behind a dense sum changes (2: the bridge's fixes of E1h)
RUNS = 20  # plan line 417


def scene_detector(scene: Scene) -> cp.Detector:
    """The scene's first detector for ``compose``: frame z along its normal, x along its u axis."""
    d = scene.detector
    m = frame_at(d.position, d.normal, d.u_axis)
    pitch = 2.0 * d.half_width_mm / d.n_px
    return cp.Detector(Frame(tuple(tuple(float(v) for v in row) for row in m)), d.n_px, d.n_px, pitch, pitch)


def arm_coeff(scene: Scene, arm: Arm) -> complex:
    """``c_a`` of plan §3.3: ideal splitters ``r = i√R``, ``t = √T``. Mirrors are 1, Fresnel is off in the scenes."""
    c = 1.0 + 0.0j
    for token in arm.path[:-1]:
        part_id, _, event = token.partition(":")
        part = scene.part(part_id)
        if part.kind == "splitter":
            r = float(part.params.get("R", 0.5))
            c *= 1j * math.sqrt(r) if event == "R" else math.sqrt(1.0 - r)
    return c


def bridged(
    scene: Scene,
    arm: Arm,
    options: BenchOptions = BenchOptions(),  # noqa: B008 - frozen
) -> PathSystem | BridgeRejected:
    """``scene_path.arm_path`` without its second bridge run: an LED gives rule 6 its θ, so the cone NA reaches the path
    only as a field of the source. ``test_e3`` pins the result against ``arm_path``."""
    path = build_path_system(arm_elements(scene, arm), scene_source(scene), options)
    if scene.source.kind != "led" or isinstance(path, BridgeRejected):
        return path
    wanted = cone_na(path.system, scene_led(scene, path))
    return path if wanted == path.source.na else replace(path, source=replace(path.source, na=wanted))


def bridged_arms(scene: Scene, arms: Sequence[Arm], tier: str) -> tuple[list[PathSystem], bool] | Refused:
    """Both arms through the bridge, and whether a chief meets an ideal lens obliquely (module docstring). An arm the
    default options reject that way goes through once more with ``OBLIQUE_OK``, so that case's clock holds two
    bridges."""
    paths, oblique = [], False
    for arm in arms:
        path = bridged(scene, arm)
        if isinstance(path, BridgeRejected) and path.code == "paraxial_oblique":
            path, oblique = bridged(scene, arm, OBLIQUE_OK), True
        if isinstance(path, BridgeRejected):
            return Refused(tier, path.code, path.reason)
        paths.append(path)
    return paths, oblique


def _parallel(fn: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
    """``[fn(x) for x in items]``, one thread per item within the caller's ``fft_threads()``, each under its share of
    the budget (``engine.scheduler.job_fft_threads``); serial when the budget is 1."""
    budget = wfft.fft_threads()
    k = min(len(items), budget)
    if k < 2:
        return [fn(x) for x in items]
    share = max(1, budget // k)

    def run(x: Any) -> Any:
        with wfft.fft_threads_scope(share):
            return fn(x)

    with ThreadPoolExecutor(k) as pool:
        return list(pool.map(run, items))


# --- rays: one arm's maps over the detector plane ------------------------------------------------------------------


class Upsample:
    """Bilinear from ``COARSE_N`` nodes over the detector's axes to its pixels: smooth maps need no pixels of their
    own."""

    def __init__(self, det: cp.Detector, n: int = COARSE_N) -> None:
        xs, ys = det.axes_xy()
        self.xc, self.yc = np.linspace(xs[0], xs[-1], n), np.linspace(ys[0], ys[-1], n)
        fx, fy = (xs - xs[0]) / (self.xc[1] - self.xc[0]), (ys - ys[0]) / (self.yc[1] - self.yc[0])
        self.ix, self.iy = np.minimum(fx.astype(np.int32), n - 2), np.minimum(fy.astype(np.int32), n - 2)
        self.tx, self.ty = (fx - self.ix).astype(np.float32), (fy - self.iy).astype(np.float32)

    def __call__(self, coarse: F32) -> F32:
        rows = coarse[self.iy] * (1.0 - self.ty)[:, None] + coarse[self.iy + 1] * self.ty[:, None]
        return rows[:, self.ix] * (1.0 - self.tx) + rows[:, self.ix + 1] * self.tx


@dataclass(frozen=True, eq=False)
class ArmMaps:
    """Polynomials over the detector plane, from one arm's ray fan. The launch coordinate ``q`` is a laser's waist
    position (mm) or an LED's ray slope (tan), normalized by ``q_half``."""

    span: tuple[float, float, float, float]  # x centre, x half, y centre, y half: the hits' box
    qx_coef: F64
    qy_coef: F64
    g_coef: F64 | None  # (OPL − chief OPL)/n, mm
    n: float
    opl_mm: float
    q_half: float
    w_mm: float | None  # a laser's waist, None for an LED
    theta_rad: float | None
    r0_mm: float  # emitter to the input plane: amplitude 1 on axis there, as point_field
    valid: NDArray[np.bool_]  # per fan cell: the ray got through
    fit_rms_waves: float
    q_rms_cells: float
    degree: int
    hit_span_mm: float
    geometric: float  # λL/(πw²) on the detector
    gouy_rad: float  # the pilot's Gouy phase on the way to the detector, 0 unless want_opl


@dataclass(frozen=True)
class Refused:
    """A tier with no answer for this scene: the job falls back or shows why. A result, not an exception."""

    tier: str
    code: str
    reason: str


def _unit(values: F64, centre: float, half: float) -> F64:
    return (values - centre) / half


def _total_degree(degree: int) -> NDArray[np.bool_]:
    i, j = np.meshgrid(np.arange(degree + 1), np.arange(degree + 1), indexing="ij")
    return (i + j) <= degree


def _fan(scene: Scene, n: int) -> tuple[F64, F64, NDArray[np.bool_], float]:
    """Launch coordinates of ``n²`` cell centres and the circle of the kept ones."""
    src = scene.source
    q_half = LAUNCH_WIDTHS * src.w_mm if src.kind == "laser" else math.tan(GAUSS_CONE_WIDTHS * src.theta_rad)
    q = ((np.arange(n) + 0.5) / n - 0.5) * 2.0 * q_half
    qx, qy = np.meshgrid(q, q)
    return qx, qy, qx * qx + qy * qy <= q_half * q_half, q_half


def arm_gouy_rad(path: PathSystem, chief: TraceResult, theta_rad: float | None) -> float:
    """Gouy phase of the arm's pilot, ``−½·Σ_gaps Σ_i arg(1 + L/q_i)`` with ``q_i`` the eigenvalues of Q (the phase of
    ``q0/q``, D18, F5). Rays have no such term, and a lens arm that crosses a focus differs from an air arm by π:
    S-L's output would come out dark where the wave says bright. A laser starts at its waist, an LED on the input plane,
    where ``point_field`` starts the wave."""
    system, glass, src = path.system, path.glass, path.source
    wl = float(src.wl_um)
    media = glass.indices(system, wl)
    free = replace(system, surfaces=tuple(replace(s, apertures=()) for s in system.surfaces))
    mats = parabasal_matrices(free, chief, wl, glass)
    pos, dirs = chief.pos[:, 0], chief.dir[:, 0]
    n0 = float(media[0])
    if isinstance(src, LaserSource):
        s0 = source_plane_s(system, src)
        q = pilot_from_waist(src.w0_mm, (src.waist_s_mm,) * 2, s0, n0, wl, _IDENTITY).Q
        first_gap = 1
    else:
        r = float((pos[1] - pos[0]) @ dirs[0])
        a = r * math.tan(theta_rad)
        q = (np.eye(2) / (n0 / r - 1j * (wl * 1e-3) / (math.pi * a * a))).astype(np.complex128)
        first_gap = 2
    psi = 0.0
    for k in range(1, len(system.surfaces)):
        if k >= first_gap:
            gap = float((pos[k] - pos[k - 1]) @ dirs[k - 1]) / float(media[k - 1])
            psi -= 0.5 * float(np.angle(1.0 + gap / np.linalg.eigvals(q)).sum())
            q = q + gap * np.eye(2)
        q = propagate_Q(q, mats[k - 1])
        q = 0.5 * (q + q.T)
    return psi


def _trace_fan(
    scene: Scene, path: PathSystem, n: int, emitter_xy: tuple[float, float] = (0.0, 0.0)
) -> tuple[F64, F64, NDArray[np.bool_], float, TraceResult]:
    """One arm's fan through its path: launch coordinates of the kept cells, the circle, ``q_half``, the trace."""
    qx_grid, qy_grid, keep, q_half = _fan(scene, n)
    qx, qy = qx_grid[keep], qy_grid[keep]
    s0 = source_plane_s(path.system, path.source)
    if scene.source.kind == "laser":
        pos = np.stack([qx, qy, np.full(qx.shape, s0)], axis=1)
        dirs = np.tile((0.0, 0.0, 1.0), (qx.size, 1))
    else:
        norm = np.sqrt(1.0 + qx * qx + qy * qy)
        pos = np.tile((emitter_xy[0], emitter_xy[1], s0), (qx.size, 1))
        dirs = np.stack([qx / norm, qy / norm, 1.0 / norm], axis=1)
    return qx, qy, keep, q_half, trace(path.system, RayBundle(pos, dirs, float(path.source.wl_um)), path.glass)


def wavefront_from_directions(
    x: F64,
    y: F64,
    slope_x: F64,
    slope_y: F64,
    weight: F64,
    half: tuple[float, float],
    anchor: tuple[float, float],
    wl_um: float,
    degrees: Sequence[int] = FIT_DEGREES,
) -> tuple[F64, float]:
    """The polynomial ``G`` with ``∇G = (slope_x, slope_y)`` and ``G(anchor) = 0``, in the unit coordinates ``x, y``
    (``half`` their half widths in mm): a wavefront from ray directions alone (Malus, module docstring). Returns its
    Chebyshev table and the weighted slope residual as waves over the larger half width, for the first degree that holds
    ``FIT_RMS_WAVES``."""
    rhs = np.concatenate([slope_x, slope_y])
    total = float(weight.sum())
    table, rms = np.zeros((1, 1)), math.inf
    for degree in degrees:
        tx, ty = chebyshev.chebvander(x, degree), chebyshev.chebvander(y, degree)
        derivative = chebyshev.chebder(np.eye(degree + 1))  # column i holds T_i′ in the T_k basis
        dtx, dty = tx[:, :degree] @ derivative / half[0], ty[:, :degree] @ derivative / half[1]
        mask = _total_degree(degree)
        mask[0, 0] = False  # a gradient does not see the constant
        i, j = np.nonzero(mask)
        a = np.concatenate([dtx[:, i] * ty[:, j], tx[:, i] * dty[:, j]])
        coef = np.linalg.lstsq(a, rhs, rcond=None)[0]
        resid = (a @ coef - rhs).reshape(2, -1)
        rms = math.sqrt(float(weight @ (resid[0] ** 2 + resid[1] ** 2)) / total) * max(half) / (wl_um * 1e-3)
        table = np.zeros(mask.shape)
        table[i, j] = coef
        if rms <= FIT_RMS_WAVES:
            break
    table[0, 0] = -float(chebyshev.chebval2d(anchor[0], anchor[1], table))
    return table, rms


def arm_maps(
    scene: Scene,
    path: PathSystem,
    det: cp.Detector,
    n: int,
    *,
    want_opl: bool = True,
    degrees: Sequence[int] = FIT_DEGREES,
    emitter_xy: tuple[float, float] = (0.0, 0.0),
    from_directions: bool = False,
) -> ArmMaps | Refused:
    """Trace one arm's fan in the path frame and fit its maps on the detector plane. ``emitter_xy`` moves an LED's fan
    off the axis, for ``second_order_factor`` only. ``from_directions``: the OPL map comes from the rays' directions and
    the chief's OPL (module docstring, an oblique ideal lens), not from their OPLs."""
    qx, qy, keep, q_half, rays = _trace_fan(scene, path, n, emitter_xy)
    s0 = source_plane_s(path.system, path.source)
    wl = float(path.source.wl_um)
    ok = rays.valid
    if int(ok.sum()) < 16:
        return Refused("T0", "no_rays", f"{int(ok.sum())}개 광선만 검출면에 닿는다")
    chief = chief_ray(path)
    media = path.glass.indices(path.system, wl)
    n0, n_det = float(media[0]), float(media[-1])
    opl_ref = n0 * (s0 - path.phase_reference.s_mm)
    opl_chief = float(chief.opl[-1, 0]) + opl_ref

    t = path.T_path
    bench = rays.pos[-1, ok] @ t[:3, :3].T + t[:3, 3]
    m = np.asarray(det.frame.matrix, dtype=np.float64)
    rel = bench - m[:3, 3]
    xi, eta = rel @ m[:3, 0], rel @ m[:3, 1]
    x_mid, x_half = 0.5 * (xi.min() + xi.max()), 0.5 * (xi.max() - xi.min())
    y_mid, y_half = 0.5 * (eta.min() + eta.max()), 0.5 * (eta.max() - eta.min())
    span = 2.0 * min(x_half, y_half)  # a line focus has no single-valued map either
    if span <= 2.0 * max(det.dx, det.dy):
        return Refused("T0", "near_caustic", f"광선이 검출면에서 {span:.3g} mm 안으로 모인다")
    x_half, y_half = max(x_half, 1e-9), max(y_half, 1e-9)
    x, y = _unit(xi, x_mid, x_half), _unit(eta, y_mid, y_half)

    q_ok_x, q_ok_y = qx[ok], qy[ok]
    q2 = q_ok_x * q_ok_x + q_ok_y * q_ok_y
    if scene.source.kind == "laser":
        weight = np.exp(-2.0 * q2 / scene.source.w_mm**2)
    else:
        weight = np.exp(-2.0 * np.arctan(np.sqrt(q2)) ** 2 / scene.source.theta_rad**2)
    total = float(weight.sum())
    cx, cy = float(weight @ xi) / total, float(weight @ eta) / total
    w2 = 2.0 * float(weight @ ((xi - cx) ** 2 + (eta - cy) ** 2)) / total
    geometric = (wl * 1e-3) * abs(opl_chief) / (math.pi * max(w2, 1e-12))

    columns = [q_ok_x / q_half, q_ok_y / q_half]
    opl_rays = want_opl and not from_directions
    if opl_rays:
        columns.append((rays.opl[-1, ok] + opl_ref - opl_chief) / n_det)
    rhs = np.stack(columns, axis=1)
    cell = 2.0 / n
    fit_rms, q_rms, degree, coef = math.inf, math.inf, 0, None
    for degree in degrees:
        v = chebyshev.chebvander2d(x, y, [degree, degree])[:, _total_degree(degree).ravel()]
        coef = np.linalg.lstsq(v, rhs, rcond=None)[0]
        resid = v @ coef - rhs
        q_rms = float(np.sqrt(weight @ (resid[:, 0] ** 2 + resid[:, 1] ** 2) / total)) / cell
        fit_rms = float(np.sqrt(weight @ resid[:, 2] ** 2 / total)) * n_det / (wl * 1e-3) if opl_rays else 0.0
        if fit_rms <= FIT_RMS_WAVES:
            break
    if q_rms > Q_RMS_CELLS:
        return Refused("T0", "near_caustic", f"발사 좌표 맞춤 오차 {q_rms:.3g} 칸: 검출면 좌표가 단일 값이 아니다")
    mask = _total_degree(degree)
    tables = []
    for column in coef.T:
        table = np.zeros(mask.shape)
        table[mask] = column
        tables.append(table)
    valid = np.zeros(keep.shape, dtype=bool)
    valid[keep] = ok
    g_table = tables[2] if opl_rays else None
    if want_opl and from_directions:
        out = rays.dir[-1, ok] @ t[:3, :3].T
        hit = chief.pos[-1, 0] @ t[:3, :3].T + t[:3, 3] - m[:3, 3]
        g_table, fit_rms = wavefront_from_directions(
            x,
            y,
            out @ m[:3, 0],
            out @ m[:3, 1],
            weight,
            (x_half, y_half),
            (float(_unit(hit @ m[:3, 0], x_mid, x_half)), float(_unit(hit @ m[:3, 1], y_mid, y_half))),
            wl,
            degrees,
        )
        degree = max(degree, g_table.shape[0] - 1)
    return ArmMaps(
        (x_mid, x_half, y_mid, y_half),
        tables[0],
        tables[1],
        g_table,
        n_det,
        opl_chief,
        q_half,
        scene.source.w_mm if scene.source.kind == "laser" else None,
        scene.source.theta_rad,
        path.source.distance_mm if isinstance(path.source, PointSource) else 1.0,
        valid,
        fit_rms,
        q_rms,
        degree,
        span,
        geometric,
        arm_gouy_rad(path, chief, scene.source.theta_rad) if want_opl else 0.0,
    )


def _launch(maps: ArmMaps, up: Upsample) -> tuple[F64, F64, F64, F64, NDArray[np.bool_]]:
    """Launch coordinate at the coarse nodes (rows y, columns x), with the node coordinates and the hits' box."""
    x_mid, x_half, y_mid, y_half = maps.span
    x, y = _unit(up.xc, x_mid, x_half), _unit(up.yc, y_mid, y_half)
    qx = chebyshev.chebgrid2d(x, y, maps.qx_coef).T * maps.q_half
    qy = chebyshev.chebgrid2d(x, y, maps.qy_coef).T * maps.q_half
    box = (np.abs(x) <= 1.0)[None, :] & (np.abs(y) <= 1.0)[:, None]
    return qx, qy, x, y, box


def t0_arm_at(maps: ArmMaps, det: cp.Detector, up: Upsample, wl_um: float, coeff: complex) -> cp.ArmAtDetector:
    """One arm at the detector from its rays: the launch weight times the ray density ``|∂q/∂(ξ, η)|`` on the coarse
    grid, then the OPL polynomial on every pixel. A pixel whose ray did not get through, or outside the hits' box, is
    0."""
    qx, qy, x, y, box = _launch(maps, up)
    x_half, y_half = maps.span[1], maps.span[3]
    scale = maps.q_half * maps.q_half / (x_half * y_half)
    jac = np.abs(
        chebyshev.chebgrid2d(x, y, chebyshev.chebder(maps.qx_coef, axis=0)).T
        * chebyshev.chebgrid2d(x, y, chebyshev.chebder(maps.qy_coef, axis=1)).T
        - chebyshev.chebgrid2d(x, y, chebyshev.chebder(maps.qx_coef, axis=1)).T
        * chebyshev.chebgrid2d(x, y, chebyshev.chebder(maps.qy_coef, axis=0)).T
    )
    q2 = qx * qx + qy * qy
    if maps.w_mm is not None:
        inten = np.exp(-2.0 * q2 / maps.w_mm**2)
    else:
        angle = np.arctan(np.sqrt(q2))
        inten = np.exp(-2.0 * angle * angle / maps.theta_rad**2) * (1.0 + q2) ** -1.5 * maps.r0_mm**2
    inten = inten * jac * scale
    n_cells = maps.valid.shape[0]
    ix = np.clip(((qx / maps.q_half + 1.0) * 0.5 * n_cells).astype(np.int32), 0, n_cells - 1)
    iy = np.clip(((qy / maps.q_half + 1.0) * 0.5 * n_cells).astype(np.int32), 0, n_cells - 1)
    lit = box & (q2 <= maps.q_half * maps.q_half) & maps.valid[iy, ix]
    amp = up(np.where(lit, np.sqrt(inten), 0.0).astype(np.float32)).astype(np.complex64)
    xs, ys = det.axes_xy()
    g = chebyshev.chebgrid2d(_unit(xs, maps.span[0], x_half), _unit(ys, maps.span[2], y_half), maps.g_coef).T
    return cp.ArmAtDetector(amp, g, maps.n, wl_um, maps.opl_mm, coeff)


# --- what both tiers share ------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Preview:
    tier: str
    intensity: F64
    arm_intensity: tuple[F64, F64]
    mutual: NDArray[np.complex128]  # with the temporal and the spatial contrast
    contrast: F32 | float
    at: tuple[cp.ArmAtDetector, cp.ArmAtDetector]
    n_sigma: int
    k_cheb: tuple[int, ...]
    cheb_err_rad: float
    d_max_um: float
    badges: tuple[str, ...]
    warnings: tuple[str, ...]
    splits_ms: dict[str, float]
    fit_rms_waves: float
    degree: int
    geometric: float
    display: NDArray[np.uint8]
    field_n: tuple[int, ...] = ()  # T1: the grid each arm's field ended on (promotion included)


def opl_function(path: PathSystem) -> Callable[[float], float]:
    """σ (1/µm) → chief OPL (µm), as ``chief_opl_mm``. A laser and an on-axis emitter with the anchor as stop have a
    start ray that does not depend on λ, so a trace replaces the aiming."""
    src = path.source
    fixed = isinstance(src, LaserSource) or (
        isinstance(src, PointSource)
        and src.xy_mm == (0.0, 0.0)
        and path.origin[path.system.stop_index].role == "anchor"
    )
    if not fixed:
        return lambda sigma: 1e3 * chief_opl_mm(path, 1.0 / sigma)
    s0 = source_plane_s(path.system, src)
    free = replace(path.system, surfaces=tuple(replace(s, apertures=()) for s in path.system.surfaces))
    pos, dirs = np.array([[0.0, 0.0, s0]]), np.array([[0.0, 0.0, 1.0]])
    reference = s0 - path.phase_reference.s_mm

    def opl(sigma: float) -> float:
        wl = 1.0 / sigma
        n0 = float(path.glass.indices(path.system, wl)[0])
        return 1e3 * (float(trace(free, RayBundle(pos, dirs, wl), path.glass).opl[-1, 0]) + n0 * reference)

    return opl


def fit_opl(path: PathSystem, band: sp.Band) -> sp.ChebyshevOPL:
    """``OPL_a(σ)`` (plan line 242). An arm with the same media at both band edges has one value: one trace, K = 1."""
    fn = opl_function(path)
    lo, hi = band.sigma_lo, band.sigma_hi
    if np.array_equal(path.glass.indices(path.system, 1.0 / lo), path.glass.indices(path.system, 1.0 / hi)):
        return sp.ChebyshevOPL(lo, hi, np.array([fn(band.sigma0)]), 1, 0.0, True, 1)
    return sp.fit_chebyshev_opl(fn, lo, hi)


@dataclass(frozen=True, eq=False)
class Temporal:
    mutual: NDArray[np.complex128]
    n_sigma: int
    k: tuple[int, ...]
    err_rad: float
    d_max_um: float


def temporal_mutual(
    paths: Sequence[PathSystem],
    at: Sequence[cp.ArmAtDetector],
    intensities: Sequence[F64],
    band: sp.Band,
    *,
    constant_opl: bool = False,
    d_max_um: float | None = None,
) -> Temporal:
    """``M_ab(P)`` by the sampling rules: Chebyshev ``OPL_a(σ)``, per-frame ``D_max``, the carrier-free LUT, the
    coherence window. ``constant_opl`` (no dispersion) and ``d_max_um`` (a fixed frame value) are planted defects."""
    a, b = at
    if band.monochromatic:
        return Temporal(cp.pair_mutual(a, b), 1, (), 0.0, 0.0)
    fits = _parallel(lambda p: fit_opl(p, band), paths)
    sigma = np.linspace(band.sigma_lo, band.sigma_hi, 33)
    group = fits[0].group(sigma) - fits[1].group(sigma)
    delta_um = 1e3 * cp.opd_map(a, b)
    # strict: an arm that left the detector is 0 everywhere and lights nothing, whatever its polynomial says out there
    lit = (intensities[0] > LIT_REL * float(intensities[0].max())) & (
        intensities[1] > LIT_REL * float(intensities[1].max())
    )
    d_min, d_max = (float(delta_um[lit].min()), float(delta_um[lit].max())) if lit.any() else (0.0, 0.0)
    frame = sp.frame_d_max(band, group, d_min, d_max, sigma=sigma)
    nodes = sp.spectrum_nodes(band, d_max_um=frame.d_max_um if d_max_um is None else d_max_um)
    if constant_opl:
        opl_nodes = np.full(nodes.sigma.shape, float(fits[0](band.sigma0) - fits[1](band.sigma0)))
    else:
        opl_nodes = fits[0](nodes.sigma) - fits[1](nodes.sigma)
    lut = cp.CarrierFreeLUT(
        nodes.sigma,
        nodes.weight,
        band.sigma0,
        band.delta_fwhm_um / 16.0,
        d_min,
        d_max,
        opl_ab_um=opl_nodes,
        coeff_ab=a.coeff * np.conj(b.coeff),
    )
    keep = sp.window_mask(delta_um + frame.d_g_um, band, frame.d_spread_um)
    mutual = np.where(keep, cp.lut_mutual(a, b, lut), 0.0)
    return Temporal(mutual, nodes.n, tuple(f.k for f in fits), max(f.max_phase_err_rad for f in fits), frame.d_max_um)


def spatial_contrast(scene: Scene, maps: Sequence[ArmMaps], up: Upsample, *, slope_scale: float = 1.0) -> F32 | float:
    """``sinc(u_x(P))·sinc(u_y(P))`` (plan line 291), ``u_i(P) = a_i·|∂Δ_ab/∂x_e,i|/λ``, with
    ``∂OPL_a/∂x_e = −n0·L_a(P)``: Hamilton's point characteristic, ``L_a`` the launch direction cosine of arm a's ray
    through P. A shear d after a collimator f gives d/f at every pixel, the uniform-rectangle result of §6.4.
    ``slope_scale`` is a planted defect."""
    a_x, a_y = scene.source.emitter_mm or (0.0, 0.0)
    if a_x == 0.0 and a_y == 0.0:
        return 1.0
    sigma0 = 1e3 / scene.source.wl_um  # per mm
    (ax, ay, *_), (bx, by, *_) = (_launch(m, up) for m in maps)
    norm_a, norm_b = np.sqrt(1.0 + ax * ax + ay * ay), np.sqrt(1.0 + bx * bx + by * by)
    u_x = slope_scale * a_x * sigma0 * (ax / norm_a - bx / norm_b)
    u_y = slope_scale * a_y * sigma0 * (ay / norm_a - by / norm_b)
    return up((np.sinc(u_x) * np.sinc(u_y)).astype(np.float32))


@dataclass(frozen=True)
class Defects:
    """Planted defects for the negative controls; the default is the real preview."""

    no_spatial: bool = False
    slope_scale: float = 1.0
    constant_opl: bool = False
    d_max_um: float | None = None
    fit_degrees: Sequence[int] = FIT_DEGREES
    no_gouy: bool = False
    no_patch: bool = False
    neighbour_opl: bool = False
    per_plane_peak: bool = False


NO_DEFECT = Defects()


def _finish(
    tier: str,
    scene: Scene,
    paths: Sequence[PathSystem],
    at: Sequence[cp.ArmAtDetector],
    maps: Sequence[ArmMaps] | None,
    up: Upsample,
    splits: dict[str, float],
    start: float,
    badges: Sequence[str],
    warnings: Sequence[str],
    defects: Defects,
) -> Preview:
    band = sp.Band(scene.source.wl_um, scene.source.fwhm_um)
    ia, ib = at[0].intensity(), at[1].intensity()
    temporal = temporal_mutual(paths, at, (ia, ib), band, constant_opl=defects.constant_opl, d_max_um=defects.d_max_um)
    t_lut = time.perf_counter()
    contrast: F32 | float = 1.0
    if maps is not None and not defects.no_spatial:
        contrast = spatial_contrast(scene, maps, up, slope_scale=defects.slope_scale)
    t_spatial = time.perf_counter()
    mutual = temporal.mutual * contrast
    intensity = ia + ib + 2.0 * mutual.real
    peak = float(intensity.max())
    display = np.clip(intensity * (255.0 / peak if peak > 0.0 else 0.0), 0.0, 255.0).astype(np.uint8)
    t_sum = time.perf_counter()
    splits.update(lut_ms=1e3 * (t_lut - start), spatial_ms=1e3 * (t_spatial - t_lut), sum_ms=1e3 * (t_sum - t_spatial))
    if any(scene.source.emitter_mm or ()) and maps is not None:
        badges = (*badges, "공간 대비 근사")
    return Preview(
        tier,
        intensity,
        (ia, ib),
        mutual,
        contrast,
        (at[0], at[1]),
        temporal.n_sigma,
        temporal.k,
        temporal.err_rad,
        temporal.d_max_um,
        tuple(badges),
        tuple(warnings),
        splits,
        0.0 if maps is None else max(m.fit_rms_waves for m in maps),
        0 if maps is None else max(m.degree for m in maps),
        0.0 if maps is None else max(m.geometric for m in maps),
        display,
    )


# --- T1 and T0 ------------------------------------------------------------------------------------------------------


def arm_surface_model(path: PathSystem) -> SurfaceModel:
    """``thin`` (a1) where every surface of the arm is flat: a flat mirror or plate has no sag, so a1's phase screen is
    a2's map and skips its ray map and routing fit. Anything curved keeps ``ray``. ``test_e3`` pins the difference."""
    for s in path.system.surfaces:
        if s.kind not in ("STANDARD", "PARAXIAL", "COORDBRK") or (s.kind == "STANDARD" and s.curv != 0.0):
            return "ray"
    return "thin"


def t1_build(scene: Scene, path: PathSystem, model: SurfaceModel | None = None) -> Any:
    """One arm on the preview tier at the centre emitter and wavelength: an ``ArmField``, or ``BridgeRejected``."""
    surface_model = arm_surface_model(path) if model is None else model
    given = None
    if scene.source.kind == "led":
        led = scene_led(scene, path)
        plane = pipeline(path, T1_GRID, surface_model).input_plane(True)
        given = emitter_input(path, plane, led, scene.source.wl_um, (0.0, 0.0), na=path.source.na)
    return run_arm(path, T1_GRID, surface_model, preview=True, input_field=given)


def emitter_scale(path: PathSystem, arm: Any) -> float:
    """One emitter has one brightness: amplitude on axis ∝ 1/r, so an arm whose input plane lies ``r0`` from the
    emitter, where ``point_field`` set its peak to 1, is scaled by ``r_ref/r0`` to the first element's plane (module
    docstring). Exactly 1 where the first operator is that element, as in every scene with a collimator first."""
    return path.source.distance_mm / arm.input[0].ref_R[0] if isinstance(path.source, PointSource) else 1.0


def preview_t1(
    scene: Scene,
    *,
    order: int = 1,
    model: SurfaceModel | None = None,
    defects: Defects = NO_DEFECT,
) -> Preview | Refused:
    """T1 (module docstring). ``scene`` is resolved; ``model`` overrides ``arm_surface_model`` for comparisons."""
    start = time.perf_counter()
    splits: dict[str, float] = {}
    det = scene_detector(scene)
    up = Upsample(det)
    arms = scene.arms_at(scene.detector.id)
    if len(arms) != 2:
        return Refused("T1", "arm_count", f"이 시제품은 두 팔만 합한다: {len(arms)}개")
    through = bridged_arms(scene, arms, "T1")
    if isinstance(through, Refused):
        return through
    paths, oblique = through
    t_bridge = time.perf_counter()

    with paraxial_patch.patched() if oblique and not defects.no_patch else contextlib.nullcontext():
        built = _parallel(lambda path: t1_build(scene, path, model), paths)
    t_build = time.perf_counter()
    for arm in built:
        if isinstance(arm, BridgeRejected):
            return Refused("T1", arm.code, arm.reason)
    coeffs = [
        arm_coeff(scene, arm) * (1.0 if defects.per_plane_peak else emitter_scale(path, one))
        for arm, path, one in zip(arms, paths, built, strict=True)
    ]
    at = _parallel(
        lambda i: cp.evaluate_arm(cp.Arm(built[i].field, built[i].opl_mm, coeffs[i]), det, order=order), (0, 1)
    )
    t_eval = time.perf_counter()
    warnings = list(dict.fromkeys(w[0] for a in built for w in a.warnings))
    badges = ["미리보기(파동)"]
    field_n = tuple(a.field.u.shape[0] for a in built)
    maps = None
    if any(scene.source.emitter_mm or ()):
        made = [arm_maps(scene, p, det, SLOPE_RAYS, want_opl=False) for p in paths]
        if any(isinstance(m, Refused) for m in made):  # rays collapse on the detector: the wave still has its answer
            warnings.append("spatial_contrast_unavailable")
            badges.append("공간 대비 없음")
        else:
            maps = made
    t_fan = time.perf_counter()
    splits.update(
        bridge_ms=1e3 * (t_bridge - start),
        build_ms=1e3 * (t_build - t_bridge),
        eval_ms=1e3 * (t_eval - t_build),
        fan_ms=1e3 * (t_fan - t_eval),
    )
    return replace(_finish("T1", scene, paths, at, maps, up, splits, t_fan, badges, warnings, defects), field_n=field_n)


def preview_t0(scene: Scene, *, rays: int = T0_RAYS, defects: Defects = NO_DEFECT) -> Preview | Refused:
    """T0 (module docstring). ``scene`` is resolved."""
    start = time.perf_counter()
    splits: dict[str, float] = {}
    det = scene_detector(scene)
    up = Upsample(det)
    arms = scene.arms_at(scene.detector.id)
    if len(arms) != 2:
        return Refused("T0", "arm_count", f"이 시제품은 두 팔만 합한다: {len(arms)}개")
    badges = ["미리보기(광선 OPD)"]
    through = bridged_arms(scene, arms, "T0")
    if isinstance(through, Refused):
        return through
    paths, oblique = through
    if oblique:
        badges.append("대략")
    t_bridge = time.perf_counter()
    from_directions = oblique and not defects.neighbour_opl
    maps = _parallel(
        lambda p: arm_maps(scene, p, det, rays, degrees=defects.fit_degrees, from_directions=from_directions), paths
    )
    t_trace = time.perf_counter()
    for m in maps:
        if isinstance(m, Refused):
            return m
    if max(m.geometric for m in maps) > GEOMETRIC_LIMIT and "대략" not in badges:
        badges.append("대략")
    coeffs = [arm_coeff(scene, arm) for arm in arms]
    if not defects.no_gouy:
        coeffs = [c * complex(math.cos(m.gouy_rad), math.sin(m.gouy_rad)) for c, m in zip(coeffs, maps, strict=True)]
    at = _parallel(lambda i: t0_arm_at(maps[i], det, up, scene.source.wl_um, coeffs[i]), (0, 1))
    t_map = time.perf_counter()
    splits.update(
        bridge_ms=1e3 * (t_bridge - start), trace_ms=1e3 * (t_trace - t_bridge), map_ms=1e3 * (t_map - t_trace)
    )
    return _finish("T0", scene, paths, at, maps, up, splits, t_map, badges, (), defects)


TIERS: tuple[tuple[str, Callable[[Scene], Preview | Refused]], ...] = (("T1", preview_t1), ("T0", preview_t0))


# --- estimators and references -------------------------------------------------------------------------------------


def preview_v_area(preview: Preview, scene: Scene) -> float:
    """§6.4's area V, with the shear overlap of a scene that has one."""
    ia, ib = preview.arm_intensity
    d_mm = float(scene.scan.get("d_um", 0.0)) * 1e-3
    return mt.v_area(preview.mutual, ia, ib, shear_mm=d_mm, w_mm=scene.source.w_mm)


def s_s_reference(d_um: float, a_mm: float, wl_um: float = 0.53, f_mm: float = 100.0) -> float:
    """§6.4a's dense integral with the exact direction cosines of a square emitter: ``Δ = d·(l_x + l_y)`` for the plane
    wave of the emitter point, ``(l_x, l_y, l_z) ∝ (1, x_e/f, y_e/f)``. It knows nothing of the code under test."""
    t_x = sp.emitter_points(a_mm, 4001) / f_mm
    t_y = sp.emitter_points(a_mm, 401) / f_mm
    k_d = 2.0 * math.pi * d_um / wl_um
    norm = np.sqrt(1.0 + t_x[:, None] ** 2 + t_y[None, :] ** 2)
    return float(np.abs(np.mean(np.exp(1j * k_d * (1.0 + t_x[:, None]) / norm))))


def s_ts_reference(d_um: float, opd_um: float, a_mm: float = 0.2, f_mm: float = 100.0) -> float:
    """§6.4b's dense integral: ``|∫S_λ (1/a)∫exp(i2π(Δ cos α + d sin α)/λ) dx_e dλ|``."""
    nodes = sp.spectrum_nodes(sp.Band(0.53, 0.03), n=801)
    alpha = sp.emitter_points(a_mm, 1601) / f_mm
    path = opd_um * np.cos(alpha) + d_um * np.sin(alpha)
    phase = np.exp(2j * np.pi * nodes.sigma[:, None] * path[None, :])
    return float(np.abs(nodes.weight @ phase.mean(axis=1)))


def dense_s_d(scene: Scene, n: int = 801) -> float:
    """V of a balanced frame without fringes from the dense spectrum: ``|Σ w exp(−i2πσ·OPL_ab(σ))|``, a chief ray traced
    at every node (no Chebyshev, no LUT, no window)."""
    band = sp.Band(scene.source.wl_um, scene.source.fwhm_um)
    nodes = sp.spectrum_nodes(band, n=n)
    a, b = (opl_function(bridged(scene, arm)) for arm in scene.arms_at(scene.detector.id))
    opl_ab = np.array([a(float(s)) - b(float(s)) for s in nodes.sigma])
    return float(abs(nodes.weight @ np.exp(-2j * np.pi * nodes.sigma * opl_ab)))


def dense_s_s(scene: Scene, mx: int, my: int) -> dict[str, Any]:
    """The finished result on S-S as far as area V goes: a2 build at the scene's field grid, every emitter point a
    replay of both arms, ``MutualSum`` over the detector. The field pitch holds ``input_tilt_phase ≤ π/2``."""
    det = scene_detector(scene)
    n = scene.field_n
    dx = 2.0 * field_half_window_mm(scene) / n if scene.scan.get("far") else None
    grid = GridSpec(n=n, preview_n=n, n_max=n, auto_promote=False, dx_mm=dx)
    arms = scene.arms_at(scene.detector.id)
    paths = [bridged(scene, arm) for arm in arms]
    coeffs = [arm_coeff(scene, arm) for arm in arms]
    led = scene_led(scene, paths[0])
    wl = scene.source.wl_um
    planes = [pipeline(p, grid).input_plane(False) for p in paths]
    built = [
        run_arm(p, grid, input_field=emitter_input(p, plane, led, wl, (0.0, 0.0), na=p.source.na))
        for p, plane in zip(paths, planes, strict=True)
    ]
    tilt = input_tilt_phase(scene, built[0].input[0].dx)
    if tilt > math.pi / 2.0:
        raise ValueError(f"{scene.name} {scene.scan}: input tilt {tilt:.3f} rad/px breaks the §6.4 grid rule")
    total = cp.MutualSum(2, det.shape)
    caches = [cp.InterpCache(), cp.InterpCache()]
    a_x, a_y = scene.source.emitter_mm
    notes: dict[str, int] = {}
    for y_e in sp.emitter_points(a_y, my):
        for x_e in sp.emitter_points(a_x, mx):
            at = []
            for i in (0, 1):
                field_in = emitter_input(paths[i], planes[i], led, wl, (float(x_e), float(y_e)), na=paths[i].source.na)
                out = built[i].replay(field_in[0])
                for code, _ in built[i].cache.replay_warnings():
                    notes[code] = notes.get(code, 0) + 1
                at.append(cp.evaluate_arm(cp.Arm(out, built[i].opl_mm, coeffs[i]), det, cache=caches[i]))
            total.add(at, 1.0 / (mx * my))
    d_mm = float(scene.scan.get("d_um", 0.0)) * 1e-3
    ia, ib = total.arm_intensity
    v = mt.v_area(total.mutual[(0, 1)], ia, ib, shear_mm=d_mm, w_mm=scene.source.w_mm)
    return {"v_area": v, "mx": mx, "my": my, "tilt_rad_per_px": tilt, "replay_warnings": notes}


def phase_compare(a: Preview, b: Preview) -> dict[str, float]:
    """T0 against T1 on one scene: phase of the mutual maps (intensity-weighted rms, waves, piston kept), intensity."""
    weight = a.arm_intensity[0] + a.arm_intensity[1]
    ratio = a.mutual * np.conj(b.mutual)
    lit = np.abs(ratio) > 1e-6 * float(np.abs(ratio).max()) if np.any(ratio) else np.zeros(ratio.shape, dtype=bool)
    if not lit.any():
        return {"phase_rms_waves": 0.0, "intensity_rel_l2": mt.rel_l2(a.intensity, b.intensity)}
    wrapped = np.angle(ratio[lit])
    rms = float(np.sqrt(np.sum(weight[lit] * wrapped**2) / np.sum(weight[lit]))) / (2.0 * math.pi)
    return {"phase_rms_waves": rms, "intensity_rel_l2": mt.rel_l2(a.intensity, b.intensity)}


# --- the cases ------------------------------------------------------------------------------------------------------


def _part_changed(scene: Scene, part_id: str, **changes: Any) -> Scene:
    return replace(scene, parts=tuple(replace(p, **changes) if p.id == part_id else p for p in scene.parts))


def tilted_collimator(theta_deg: float = 5.0) -> Scene:
    """S-T α=2 with its collimator turned about x: the oblique lens is common to both arms."""
    theta = math.radians(theta_deg)
    return _part_changed(s_t(2.0), "COL", normal=(0.0, math.sin(theta), math.cos(theta)))


def decentred_collimator(h_mm: float = 0.5) -> Scene:
    """S-T α=2 with its collimator moved off the axis: the chief leaves it at h/f, in both arms."""
    return _part_changed(s_t(2.0), "COL", position=(h_mm, 0.0, -50.0))


def tilted_pair(theta_deg: float = 5.0) -> Scene:
    """``e1g_pair`` (AC-62's weak lens on one arm, f = 1000), its lens turned in the MZ plane instead of decentred."""
    theta = math.radians(theta_deg)
    return _part_changed(e1g_pair(0.0), "L", normal=(math.sin(theta), math.cos(theta), 0.0))


TIMED_CASES: tuple[tuple[str, Callable[[], Scene]], ...] = (
    ("S-Mich-L α=1", lambda: s_mich_l(1.0)),
    ("S-T α=0", lambda: s_t(0.0)),
    ("S-T α=2", lambda: s_t(2.0)),
    ("S-S u=0.5", lambda: s_s(d_for_u_um(0.5, 0.2))),
    ("S-S far u=5.5", lambda: s_s(d_for_u_um(5.5, 1.0), True)),
    ("S-D L=1", lambda: s_d(1.0)),
    ("S-D L=2", lambda: s_d(2.0)),
    ("S-D L=5", lambda: s_d(5.0)),
    ("S-D L=10", lambda: s_d(10.0)),
    ("S-D L=10 α=2", lambda: s_d(10.0, 2.0)),
    ("S-D L=10 −213", lambda: s_d(10.0, 0.0, -213.0)),
    ("S-TS d=133 Δ=4", lambda: s_ts(133.0, delta_t_for_opd_mm(4.0, 133.0))),
    ("S-L", s_l),
    ("S-L-AL", s_l_al),
    ("S-ML", s_ml),
    ("S-L-B", s_l_b),
    ("시준기 5° 기움", tilted_collimator),
    ("시준기 0.5 mm 어긋남", decentred_collimator),
    ("한 팔 렌즈 5 mm 어긋남", lambda: e1g_pair(5.0)),
    ("한 팔 렌즈 5° 기움", tilted_pair),
)
OBLIQUE_LABELS = ("시준기 5° 기움", "시준기 0.5 mm 어긋남", "한 팔 렌즈 5 mm 어긋남", "한 팔 렌즈 5° 기움")
T1_ONLY_CASES: tuple[tuple[str, Callable[[], Scene]], ...] = (("S-LI 결상면", s_li),)  # T0 refuses: no ray map
QUICK_CASES = ("S-T α=2", "S-S u=0.5", "S-D L=10", "S-L", "시준기 5° 기움")

S_S_NEAR = (0.0, 0.5, 1.5, 5.5)  # plan line 662, a = 0.2 mm
S_S_FAR = (2.5, 5.5, 10.5, 30.5, 41.5)  # a = 1 mm


def _s_s_scene(u: float, far: bool) -> Scene:
    return resolved(s_s(d_for_u_um(u, 1.0 if far else 0.2), far))


def _dense_samples(u: float, scene: Scene, far: bool) -> tuple[int, int]:
    """The rule's ``M_x``; ``M_y`` by the rule near, 5 far, where the y row only carries S/w = 1, which an area integral
    does not see (``check_far_my`` holds that against the rule's 15 at u = 2.5)."""
    s_over_w = beam_shift_mm(scene) / scene.source.w_mm
    return sp.m_rule(u, s_over_w).m, 5 if far else sp.m_rule(0.0, s_over_w).m


def measure_s_s(ckpt: common.Checkpoint) -> list[dict[str, Any]]:
    """Both tiers on S-S against the finished area V and §6.4a (the gating numbers of plan line 291)."""
    rows = []
    points = [(u, False) for u in S_S_NEAR] + [(u, True) for u in S_S_FAR]
    if common.quick():
        points = [(0.5, False), (2.5, True)]
    for u, far in points:
        scene = _s_s_scene(u, far)
        mx, my = _dense_samples(u, scene, far)
        if common.quick():
            my = 1
        key = {"kind": "dense_s_s", "u": u, "far": far, "mx": mx, "my": my, "rev": DENSE_REV}
        dense = ckpt.get(key)
        if dense is None:
            dense = ckpt.put(key, dense_s_s(scene, mx, my))
        row = {
            "u": u,
            "far": far,
            "d_um": scene.scan["d_um"],
            "v_finished": dense["v_area"],
            "v_reference": s_s_reference(scene.scan["d_um"], scene.source.emitter_mm[0]),
            "abs_sinc": abs(float(np.sinc(u))),
            "dense": dense,
        }
        for tier, fn in TIERS:
            preview = fn(scene)
            row[f"v_{tier}"] = preview_v_area(preview, scene)
        rows.append(row)
    return rows


def check_far_my(ckpt: common.Checkpoint) -> dict[str, Any]:
    """Does ``M_y = 5`` stand in for the rule's 15 on far S-S? One case, u = 2.5."""
    if common.quick():
        return {"skipped": "quick"}
    scene = _s_s_scene(2.5, True)
    s_over_w = beam_shift_mm(scene) / scene.source.w_mm
    rule = sp.m_rule(2.5, s_over_w).m, sp.m_rule(0.0, s_over_w).m
    key = {"kind": "dense_s_s", "u": 2.5, "far": True, "mx": rule[0], "my": rule[1], "rev": DENSE_REV}
    dense = ckpt.get(key)
    if dense is None:
        dense = ckpt.put(key, dense_s_s(scene, *rule))
    five = ckpt.get({"kind": "dense_s_s", "u": 2.5, "far": True, "mx": rule[0], "my": 5, "rev": DENSE_REV})
    return {"m_rule": rule, "v_rule": dense["v_area"], "v_my5": five["v_area"] if five else None}


def check_s_d() -> list[dict[str, Any]]:
    """V of S-D frames against the dense Sellmeier sum. L = 2, 10 are the row's; the frames test the window side too."""
    cases = [(1.0, 0.0), (2.0, 0.0), (2.0, -15.0), (5.0, 0.0), (10.0, 0.0), (10.0, -30.0), (10.0, 60.0), (10.0, -120.0)]
    if common.quick():
        cases = [(10.0, 0.0)]
    rows = []
    for length, offset in cases:
        scene = resolved(s_d(length, 0.0, offset))
        reference = dense_s_d(scene)
        row = {"L_mm": length, "offset_um": offset, "v_dense": reference}
        for tier, fn in TIERS:
            preview = fn(scene)
            ia, ib = preview.arm_intensity
            row[f"v_{tier}"] = mt.v_mutual(preview.mutual, ia, ib)
            row[f"k_{tier}"] = preview.k_cheb
            row[f"err_{tier}"] = preview.cheb_err_rad
            row[f"n_sigma_{tier}"] = preview.n_sigma
        rows.append(row)
    return rows


def check_s_ts() -> list[dict[str, Any]]:
    """S-TS at points of the §6.4b table: the product of the spatial and temporal terms against their joint integral."""
    points = [
        (0.0, 0.0),
        (0.0, 4.0),
        (66.0, 2.0),
        (133.0, 4.0),
        (265.0, 2.0),
        (400.0, 4.0),
        (663.0, 0.0),
        (1391.0, 0.0),
    ]
    if common.quick():
        points = [(133.0, 4.0)]
    rows = []
    for d_um, opd_um in points:
        scene = resolved(s_ts(d_um, delta_t_for_opd_mm(opd_um, d_um)))
        row = {"d_um": d_um, "opd_um": opd_um, "v_dense": s_ts_reference(d_um, opd_um)}
        for tier, fn in TIERS:
            row[f"v_{tier}"] = preview_v_area(fn(scene), scene)
        rows.append(row)
    return rows


def check_fringes() -> list[dict[str, Any]]:
    """Fringe spacing against §6.1, λ/(2 sin α)."""
    cases: list[tuple[str, Scene, float]] = [
        ("S-Mich-L", s_mich_l(0.5), 0.5),
        ("S-Mich-L", s_mich_l(1.0), 1.0),
        ("S-Mich-L", s_mich_l(2.0), 2.0),
        ("S-MZ-L", s_mz_l(1.0), 1.0),
        ("S-T", s_t(1.0), 1.0),
        ("S-T", s_t(2.0), 2.0),
    ]
    if common.quick():
        cases = cases[1:2]
    rows = []
    for name, scene0, alpha_mrad in cases:
        scene = resolved(scene0)
        det = scene_detector(scene)
        expected = scene.source.wl_um / (2.0 * math.sin(alpha_mrad * 1e-3))
        row = {"scene": name, "alpha_mrad": alpha_mrad, "period_um": expected}
        for tier, fn in TIERS:
            preview = fn(scene)
            ia, ib = preview.arm_intensity
            estimate = mt.fringe_period(preview.intensity, det.dx, det.dy, ia + ib)
            row[f"period_{tier}"] = estimate.period_um
            row[f"rel_err_{tier}"] = abs(estimate.period_um / expected - 1.0)
            row[f"px_{tier}"] = estimate.px_per_fringe
        rows.append(row)
    return rows


def check_s_t_pixels() -> list[dict[str, Any]]:
    """S-T per pixel: V(P) of the preview against the dense FT of the real spectrum at that pixel's OPD (§6.3, §6.4
    limit), the window-straddling frame included. A preview that aliases or takes D_max from the centre fails here."""
    band = sp.Band(0.53, 0.03)
    dense_nodes = sp.spectrum_nodes(band, n=1601)
    cases = [(0.5, 0.0), (2.0, 0.0), (2.0, 33.0)]
    if common.quick():
        cases = cases[1:2]
    rows = []
    for alpha, offset in cases:
        scene = resolved(s_t(alpha, offset))
        row = {"alpha_mrad": alpha, "m1_offset_um": offset}
        for tier, fn in TIERS:
            preview = fn(scene)
            ia, ib = preview.arm_intensity
            a, b = preview.at
            opd_um = 1e3 * (cp.opd_map(a, b) + (a.opl_mm - b.opl_mm))
            reference = sp.gamma_rule(dense_nodes, opd_um[::8, ::8])
            amplitude = 2.0 * np.sqrt(ia * ib)[::8, ::8] / np.where((ia + ib)[::8, ::8] > 0.0, (ia + ib)[::8, ::8], 1.0)
            v_ref = np.abs(reference) * amplitude
            v = mt.v_map_from_mutual(preview.mutual, ia, ib)[::8, ::8]
            compare = mt.compare_v_pixels(v, v_ref, (ia + ib)[::8, ::8])
            row[f"max_abs_err_{tier}"] = compare.max_abs_err
            row[f"max_usage_{tier}"] = compare.max_usage
            row[f"n_sigma_{tier}"] = preview.n_sigma
            row[f"d_max_um_{tier}"] = preview.d_max_um
        rows.append(row)
    return rows


def dense_ray_v(scene: Scene, rays: int = T0_RAYS, n_sigma: int = 41) -> float:
    """V of a lens arm over a dense spectrum: the T0 map per wavelength, a LUT-free sum. It keeps the wavelength
    dependence of the pixel OPD that the preview's single node drops (F26). A ray reference, not a wave one."""
    det = scene_detector(scene)
    up = Upsample(det)
    band = sp.Band(scene.source.wl_um, scene.source.fwhm_um)
    nodes = sp.spectrum_nodes(band, n=n_sigma)
    arms = scene.arms_at(scene.detector.id)
    paths = [bridged(scene, arm) for arm in arms]
    mutual, ia_sum, ib_sum = 0.0, 0.0, 0.0
    for sigma, weight in zip(nodes.sigma, nodes.weight, strict=True):
        at = []
        for path in paths:
            maps = arm_maps(scene, with_wavelength(path, 1.0 / float(sigma)), det, rays)
            if isinstance(maps, Refused):
                raise ValueError(maps.reason)
            at.append(t0_arm_at(maps, det, up, 1.0 / float(sigma), 1.0))
        mutual = mutual + float(weight) * cp.pair_mutual(at[0], at[1])
        ia_sum = ia_sum + float(weight) * at[0].intensity()
        ib_sum = ib_sum + float(weight) * at[1].intensity()
    return mt.v_mutual(mutual, ia_sum, ib_sum)


def check_lens() -> dict[str, Any]:
    """Lens arms: V against the ray reference pinned in the scene, S-L-B against a dense ray spectrum."""
    out: dict[str, Any] = {}
    scene = resolved(s_l())
    row: dict[str, Any] = {"v_ray_target": scene.targets["v_ray"]}
    for tier, fn in TIERS:
        preview = fn(scene)
        row[f"v_{tier}"] = mt.v_mutual(preview.mutual, *preview.arm_intensity)
    out["S-L"] = row
    if common.quick():
        return out
    scene = resolved(s_l_b())
    row = {"v_dense_rays": dense_ray_v(scene)}
    for tier, fn in TIERS:
        preview = fn(scene)
        row[f"v_{tier}"] = mt.v_mutual(preview.mutual, *preview.arm_intensity)
    out["S-L-B"] = row
    return out


def check_tiers(cases: Sequence[tuple[str, Callable[[], Scene]]]) -> list[dict[str, Any]]:
    """T0 against T1 on every timed case: phase rms of the mutual maps, intensity, badges, warnings."""
    rows = []
    for label, factory in cases:
        scene = resolved(factory())
        t1, t0 = preview_t1(scene), preview_t0(scene)
        rows.append(
            {
                "case": label,
                **phase_compare(t0, t1),
                "fit_rms_waves": t0.fit_rms_waves,
                "degree": t0.degree,
                "geometric": t0.geometric,
                "t1_field_n": t1.field_n,
                "k_cheb": t1.k_cheb,
                "n_sigma": t1.n_sigma,
                "cheb_err_rad": t1.cheb_err_rad,
                "t1_warnings": t1.warnings,
                "t0_badges": t0.badges,
                "t1_badges": t1.badges,
                "models": [arm_surface_model(bridged(scene, a, OBLIQUE_OK)) for a in scene.arms_at(scene.detector.id)],
            }
        )
    return rows


def check_extra_scenes() -> list[dict[str, Any]]:
    """Scenes where a ray map could fail: a mirror at a focus, a strong lens pair, a hard clip."""
    rows = []
    cases = [("S-ML", s_ml()), ("S-L-AL", s_l_al()), ("S-T 거울 반경 3", _part_changed(s_t(2.0), "M2", radius_mm=3.0))]
    for label, scene0 in cases[: 1 if common.quick() else None]:
        scene = resolved(scene0)
        t0, t1 = preview_t0(scene), preview_t1(scene)
        row: dict[str, Any] = {"case": label}
        for tier, result in (("T0", t0), ("T1", t1)):
            if isinstance(result, Refused):
                row[tier] = result.code
            else:
                row[tier] = {
                    "v": mt.v_mutual(result.mutual, *result.arm_intensity),
                    "power": [float(result.arm_intensity[0].sum()), float(result.arm_intensity[1].sum())],
                    "badges": result.badges,
                }
        if not isinstance(t0, Refused) and not isinstance(t1, Refused):
            row.update(phase_compare(t0, t1))
        rows.append(row)
    return rows


def lens_shear_scene(u: float = 0.0, f_mm: float = 500.0) -> Scene:
    """S-S with a weak ideal lens on the A arm, on its axis, so the slope difference, and with it u(P), grows across the
    beam: ``a·P·(100/f)/(100·λ)`` on top of the shear's u. No plan scene has this; it is what a dragged lens gives."""
    base = s_s(d_for_u_um(u, 0.2))
    a_arm = next(arm for arm in base.arms_at("D1") if "M_A:R" in arm.path)
    b_arm = next(arm for arm in base.arms_at("D1") if "M_B:R" in arm.path)
    d_mm = float(base.scan["d_um"]) * 1e-3
    lens = Part("L", "lens_ideal", (100.0 + d_mm, 50.0, 0.0), (0.0, 1.0, 0.0), 12.7, {"f_mm": f_mm})
    path = tuple(token for token in a_arm.path[:3]) + ("L:P",) + tuple(a_arm.path[3:])
    return replace(base, parts=(*base.parts, lens), arms=(Arm("D1", a_arm.signature, path), b_arm))


def dense_ray_pixels(scene: Scene, mx: int, my: int, rays: int = SLOPE_RAYS) -> tuple[F64, F64]:
    """V(P) of a dense emitter sum on the ray maps, each emitter point its own fan, and the summed intensity: no sinc,
    and no walk left out. A ray reference for the per-pixel question, not the finished wave result."""
    det = scene_detector(scene)
    up = Upsample(det)
    paths = [bridged(scene, arm) for arm in scene.arms_at(scene.detector.id)]
    coeffs = [arm_coeff(scene, arm) for arm in scene.arms_at(scene.detector.id)]
    mutual: Any = 0.0
    total: Any = 0.0
    a_x, a_y = scene.source.emitter_mm
    for y_e in sp.emitter_points(a_y, my):
        for x_e in sp.emitter_points(a_x, mx):
            at = []
            for path, coeff in zip(paths, coeffs, strict=True):
                maps = arm_maps(scene, path, det, rays, emitter_xy=(float(x_e), float(y_e)))
                at.append(t0_arm_at(maps, det, up, scene.source.wl_um, coeff))
            mutual = mutual + cp.pair_mutual(at[0], at[1])
            total = total + at[0].intensity() + at[1].intensity()
    count = mx * my
    mutual, total = mutual / count, total / count
    return 2.0 * np.abs(mutual) / np.where(total > 0.0, total, np.inf), total


def check_pixel_contrast(
    cases: Sequence[tuple[float, float]] = ((0.0, 500.0), (0.5, 500.0), (0.0, 200.0)),
    samples: tuple[int, int] = (121, 11),
) -> list[dict[str, Any]]:
    """The plan's "픽셀별": does sinc(u(P)) follow a u that changes across the beam? A preview that takes u from the
    chief pixel alone is the planted defect here and must do far worse. A sinc's zero is filled in by the second-order
    term (the two arms have different curvature in ``x_e``), so its error there is the limit of the plan's
    approximation; ``max_abs_err_second_order`` says what the candidate of ``check_even_opd`` makes of it."""
    rows = []
    for u, f_mm in cases[: 1 if common.quick() else None]:
        scene = resolved(lens_shear_scene(u, f_mm))
        det = scene_detector(scene)
        up = Upsample(det)
        reference, total = dense_ray_pixels(scene, *samples)
        lit = total >= 0.1 * float(total.max())
        row: dict[str, Any] = {"u_shear": u, "f_mm": f_mm, "m": samples, "n_pixels": int(lit.sum())}
        for tier, fn in TIERS:
            preview = fn(scene)
            ia, ib = preview.arm_intensity
            compare = mt.compare_v_pixels(mt.v_map_from_mutual(preview.mutual, ia, ib), reference, total)
            row[f"max_abs_err_{tier}"] = compare.max_abs_err
            row[f"contrast_range_{tier}"] = [float(np.min(preview.contrast[lit])), float(np.max(preview.contrast[lit]))]
        base = preview_t0(scene, defects=Defects(no_spatial=True))
        ia, ib = base.arm_intensity
        chief_u = float(np.abs(preview_t0(scene).contrast)[det.ny // 2, det.nx // 2])
        flat = mt.v_map_from_mutual(base.mutual, ia, ib) * chief_u
        row["max_abs_err_chief_only"] = mt.compare_v_pixels(flat, reference, total).max_abs_err
        paths = [bridged(scene, arm) for arm in scene.arms_at(scene.detector.id)]
        second = base.mutual * second_order_factor(scene, paths, det, up)
        row["max_abs_err_second_order"] = mt.compare_v_pixels(
            mt.v_map_from_mutual(second, ia, ib), reference, total
        ).max_abs_err
        rows.append(row)
    return rows


def check_chebyshev() -> list[dict[str, Any]]:
    """F24's range through the bridge: K and the phase error at small, mid and large L and bandwidth."""
    rows = []
    cases = [(0.1, 0.03), (2.0, 0.03), (10.0, 0.03), (50.0, 0.03), (2.0, 0.1), (10.0, 0.1), (50.0, 0.1), (10.0, 0.002)]
    for length, fwhm in cases[: 2 if common.quick() else None]:
        scene = resolved(s_d(length))
        band = sp.Band(0.53, fwhm)
        glass_arm = e3_glass_arm(scene)
        fit = fit_opl(glass_arm, band)
        sigma = np.linspace(band.sigma_lo, band.sigma_hi, 41)
        fn = opl_function(glass_arm)
        exact = np.array([fn(float(v)) for v in sigma])
        rows.append(
            {
                "L_mm": length,
                "fwhm_um": fwhm,
                "k": fit.k,
                "converged": fit.converged,
                "max_phase_err_rad": fit.max_phase_err_rad,
                "phase_err_at_41_points_rad": float(np.max(2.0 * np.pi * sigma * np.abs(fit(sigma) - exact))),
            }
        )
    return rows


def e3_glass_arm(scene: Scene) -> PathSystem:
    """The arm of an S-D scene that crosses the plate."""
    return bridged(scene, next(arm for arm in scene.arms_at(scene.detector.id) if "P:P" in arm.path))


def fringe_per_mm(preview: Preview, det: cp.Detector) -> float | None:
    """Fringes per mm by §6.1's estimator; ``None`` where a map has too few for it to answer."""
    try:
        return 1e3 / mt.fringe_period(preview.intensity, det.dx, det.dy, sum(preview.arm_intensity)).period_um
    except mt.FringeNotFound:
        return None


def ray_fringe_per_mm(scene: Scene, det: cp.Detector, radius_mm: float = 1.0) -> float:
    """The fringe frequency the rays themselves give: |d_a − d_b|/λ from each arm's mean direction within ``radius_mm``
    of the detector's centre. No OPL enters, so it is the referee between T0's and T1's fringes on a uniform frame."""
    means = []
    m = np.asarray(det.frame.matrix, dtype=np.float64)
    for arm in scene.arms_at(scene.detector.id):
        path = bridged(scene, arm, OBLIQUE_OK)
        rays = _trace_fan(scene, path, T0_RAYS)[-1]
        t = path.T_path
        rel = rays.pos[-1, rays.valid] @ t[:3, :3].T + t[:3, 3] - m[:3, 3]
        near = np.hypot(rel @ m[:3, 0], rel @ m[:3, 1]) < radius_mm
        out = rays.dir[-1, rays.valid] @ t[:3, :3].T
        means.append((float(np.mean((out @ m[:3, 0])[near])), float(np.mean((out @ m[:3, 1])[near]))))
    return math.hypot(means[0][0] - means[1][0], means[0][1] - means[1][1]) / (scene.source.wl_um * 1e-3)


def check_oblique() -> list[dict[str, Any]]:
    """T0 (rays, "대략") against T1 (the operator patch) over small, mid and large tilt and decentre, on a lens both
    arms share and on a lens in one arm. Plan line 201 says a neighbour ray's OPL leaves the stigmatic model at tilt;
    this is how far, in the fringes."""
    cases = [
        *((f"시준기 기움 {t}°", tilted_collimator(t)) for t in (2.0, 5.0, 10.0)),
        *((f"시준기 어긋남 {h} mm", decentred_collimator(h)) for h in (0.1, 0.5, 1.0)),
        *((f"한 팔 렌즈 어긋남 {h} mm", e1g_pair(h)) for h in (0.1, 1.0, 5.0)),
        *((f"한 팔 렌즈 기움 {t}°", tilted_pair(t)) for t in (2.0, 5.0, 10.0)),
    ]
    rows = []
    for label, scene0 in cases[:: 3 if common.quick() else 1]:
        scene = resolved(scene0)
        t0, t1 = preview_t0(scene), preview_t1(scene)
        row: dict[str, Any] = {"case": label}
        for tier, result in (("T0", t0), ("T1", t1)):
            if isinstance(result, Refused):
                row[tier] = result.code
            else:
                ia, ib = result.arm_intensity
                weight = ia + ib
                row[tier] = {
                    "v_weighted": float(np.sum(mt.v_map_from_mutual(result.mutual, ia, ib) * weight) / np.sum(weight)),
                    "badges": result.badges,
                    "warnings": result.warnings,
                }
        if not isinstance(t0, Refused) and not isinstance(t1, Refused):
            row.update(phase_compare(t0, t1))
            row["fit_rms_waves"] = t0.fit_rms_waves
            row["degree"] = t0.degree
            planted = preview_t0(scene, defects=Defects(neighbour_opl=True))
            det = scene_detector(scene)
            row["neighbour_opl_phase_rms_waves"] = phase_compare(planted, t1)["phase_rms_waves"]
            row["fringes_per_mm"] = {
                "T1": fringe_per_mm(t1, det),
                "T0": fringe_per_mm(t0, det),
                "T0_neighbour_opl": fringe_per_mm(planted, det),
                "rays": ray_fringe_per_mm(scene, det) if label.startswith("시준기") else None,
            }
        rows.append(row)
    return rows


def check_t1_shortcuts() -> list[dict[str, Any]]:
    """What T1's two shortcuts cost: ``thin`` against ``ray`` where it applies, bilinear against cubic."""
    s_ts_frame = s_ts(133.0, delta_t_for_opd_mm(4.0, 133.0))
    cases = [("S-T α=2", s_t(2.0)), ("S-D L=10", s_d(10.0)), ("S-TS", s_ts_frame), ("S-L", s_l())]
    cases += [("시준기 5° 기움", tilted_collimator()), ("한 팔 렌즈 5 mm 어긋남", e1g_pair(5.0))]
    if common.quick():
        cases = cases[:1]
    rows = []
    for label, scene0 in cases:
        scene = resolved(scene0)
        base = preview_t1(scene)
        ray = preview_t1(scene, model="ray")
        cubic = preview_t1(scene, order=3)
        rows.append(
            {
                "case": label,
                "models": [arm_surface_model(bridged(scene, a, OBLIQUE_OK)) for a in scene.arms_at(scene.detector.id)],
                "mutual_rel_l2_vs_ray": mt.rel_l2(base.mutual, ray.mutual),
                "intensity_rel_l2_vs_ray": mt.rel_l2(base.intensity, ray.intensity),
                "mutual_rel_l2_vs_cubic": mt.rel_l2(base.mutual, cubic.mutual),
                "intensity_rel_l2_vs_cubic": mt.rel_l2(base.intensity, cubic.intensity),
            }
        )
    return rows


def emitter_integral(b: F64, c: F64, a: float) -> NDArray[np.complex128]:
    """``(1/a)∫exp(−i(b·x + c·x²))dx`` over ``[−a/2, a/2]``: Fresnel integrals, ``sinc`` where the chirp is
    negligible."""
    out = np.sinc(b * a / (2.0 * math.pi)) * (1.0 - 1j * c * a * a / 12.0)
    use = np.abs(c) * (0.5 * a) ** 2 >= 1e-4
    sign = np.where(c < 0.0, -1.0, 1.0)  # c < 0 is the conjugate of (−b, −c)
    bb, cc = (sign * b)[use], np.abs(c)[use]
    root = np.sqrt(2.0 * cc / math.pi)
    s1, c1 = special.fresnel(root * (-0.5 * a + bb / (2.0 * cc)))
    s2, c2 = special.fresnel(root * (0.5 * a + bb / (2.0 * cc)))
    value = np.exp(1j * bb * bb / (4.0 * cc)) * np.sqrt(math.pi / (2.0 * cc)) * ((c2 - c1) - 1j * (s2 - s1)) / a
    out[use] = np.where(c[use] < 0.0, np.conj(value), value)
    return out


def second_order_factor(scene: Scene, paths: Sequence[PathSystem], det: cp.Detector, up: Upsample) -> NDArray[Any]:
    """The candidate past the plan's sinc: the OPD to second order in ``x_e``, from fans of the emitter's points ±a/4.
    ``∂²OPL_a/∂x_e² = −n0·∂L_a/∂x_e`` at fixed P, so 4 fans per arm more; each axis's emitter integral is then a Fresnel
    integral instead of a sinc. Launch slopes stand in for the direction cosines: tan θ ≪ 1 in these beams. Not in the
    timed path: E3 measures what it would give and cost."""
    k = 2e3 * math.pi / scene.source.wl_um
    factor: Any = 1.0
    centre = [_launch(arm_maps(scene, p, det, SLOPE_RAYS, want_opl=False), up) for p in paths]
    for axis, a in enumerate(scene.source.emitter_mm):
        if a == 0.0:
            continue
        delta = 0.25 * a
        curves = []
        for p in paths:
            ends = [
                _launch(
                    arm_maps(
                        scene,
                        p,
                        det,
                        SLOPE_RAYS,
                        want_opl=False,
                        emitter_xy=(sign * delta, 0.0) if axis == 0 else (0.0, sign * delta),
                    ),
                    up,
                )[axis]
                for sign in (1.0, -1.0)
            ]
            curves.append((ends[0] - ends[1]) / (2.0 * delta))
        slope = -(centre[0][axis] - centre[1][axis])
        second = -(curves[0] - curves[1])
        factor = factor * emitter_integral(k * slope, 0.5 * k * second, a)
    return up(np.real(factor).astype(np.float32)) + 1j * up(np.imag(factor).astype(np.float32))


def _v_with_factor(scene: Scene, base: Preview, paths: Sequence[PathSystem], up: Upsample) -> tuple[float, float]:
    start = time.perf_counter()
    factor = second_order_factor(scene, paths, scene_detector(scene), up)
    milliseconds = 1e3 * (time.perf_counter() - start)
    ia, ib = base.arm_intensity
    d_mm = float(scene.scan.get("d_um", 0.0)) * 1e-3
    return mt.v_area(base.mutual * factor, ia, ib, shear_mm=d_mm, w_mm=scene.source.w_mm), milliseconds


def check_even_opd() -> dict[str, Any]:
    """The sinc's blind spot: S-EV′ has an even OPD, so ∂Δ/∂x_e = 0 at the centre emitter while the true area V is 0.68.
    The second-order candidate on it, and on S-S, where it must change nothing."""
    scene = resolved(s_ev_lowtilt())
    row: dict[str, Any] = {"v_target": scene.targets["v_area"], "phase_only": scene.targets["v_area_phase_only"]}
    for tier, fn in TIERS:
        row[f"v_{tier}"] = preview_v_area(fn(scene), scene)
    up = Upsample(scene_detector(scene))
    paths = [bridged(scene, arm) for arm in scene.arms_at(scene.detector.id)]
    base = preview_t0(scene, defects=Defects(no_spatial=True))
    row["v_second_order"], row["second_order_ms"] = _v_with_factor(scene, base, paths, up)
    row["s_s"] = []
    for u, far in ((1.5, False), (5.5, False), (2.5, True), (10.5, True)):
        scene = _s_s_scene(u, far)
        up = Upsample(scene_detector(scene))
        paths = [bridged(scene, arm) for arm in scene.arms_at(scene.detector.id)]
        base = preview_t0(scene, defects=Defects(no_spatial=True))
        v, _ = _v_with_factor(scene, base, paths, up)
        row["s_s"].append({"u": u, "far": far, "v_second_order": v, "v_sinc": preview_v_area(preview_t0(scene), scene)})
    return row


def check_beam_walk() -> dict[str, Any]:
    """Centre-emitter intensity has no walk: S-W′ (S/w = 5) against the Gaussian sum over the emitter's long axis."""
    scene = resolved(s_w_lowtilt())
    det = scene_detector(scene)
    xs, ys = det.axes_xy()
    w = scene.source.w_mm
    centres = sp.emitter_points(scene.source.emitter_mm[0], 201) * (1.0 - 300.0 / 100.0)
    walked = np.mean([np.exp(-2.0 * (xs - c) ** 2 / w**2) for c in centres], axis=0)[None, :] * np.exp(
        -2.0 * ys[:, None] ** 2 / w**2
    )
    row: dict[str, Any] = {"s_over_w": beam_shift_mm(scene) / w}
    for tier, fn in TIERS:
        preview = fn(scene)
        ia, ib = preview.arm_intensity
        image = ia + ib + 2.0 * preview.mutual.real
        row[f"intensity_rel_l2_{tier}"] = mt.rel_l2(image / image.sum(), walked / walked.sum())
    return row


def s_li_defocused() -> Scene:
    """S-LI with its detector 150 mm before the image plane: the arms still enter on planes 150 and 250 mm from the
    emitter, and T0 has an answer there to hold T1 against."""
    base = s_li()
    return replace(base, detectors=(replace(base.detector, position=(0.0, -300.0, 0.0), half_width_mm=6.0),))


def _field_power(field: Any) -> float:
    return float(np.sum(np.abs(np.asarray(field.u)) ** 2)) * field.dx * field.dy


def _spot_w_um(intensity: F64, det: cp.Detector) -> float:
    """The 1/e² radius from the second moment, the mean of the two axes."""
    xs, ys = det.axes_xy()
    total = float(intensity.sum())
    moments = []
    for axis, coords in ((0, xs), (1, ys)):
        profile = intensity.sum(axis=axis)
        mean = float(profile @ coords) / total
        moments.append(float(profile @ (coords - mean) ** 2) / total)
    return 1e3 * float(np.mean([2.0 * math.sqrt(m) for m in moments]))


def scale_on_timed_cases() -> dict[str, list[float]]:
    """``emitter_scale`` of each timed case's arms, from the input plane alone (no build): all exactly 1 means this fix
    leaves those scenes' bits, and so the numbers measured before it, as they were."""
    out = {}
    for label, factory in _selected_cases():
        scene = resolved(factory())
        rows = []
        for arm in scene.arms_at(scene.detector.id):
            path = bridged(scene, arm, OBLIQUE_OK)
            if not isinstance(path.source, PointSource):
                rows.append(1.0)
                continue
            plane = pipeline(path, T1_GRID, arm_surface_model(path)).input_plane(True)
            origin = np.asarray(plane.frame.matrix, dtype=np.float64)[:3, 3]
            emitter = np.array([0.0, 0.0, -path.source.distance_mm])
            rows.append(path.source.distance_mm / float(np.linalg.norm(origin - emitter)))
        out[label] = rows
    return out


def check_s_li() -> dict[str, Any]:
    """T1 on S-LI arm by arm. ``p_out_over_p_in``: the build keeps each arm's power, so the path and its input plane
    agree (p0-e2-extra's sphere defect would show here). ``arm_power_ratio`` and ``v_mutual``: the arms are one
    emitter's; a balanced Michelson has V = 1. Off the image plane T0 answers, and it holds T1's arm powers from
    outside."""
    scene = resolved(s_li())
    det = scene_detector(scene)
    arms = []
    for arm in scene.arms_at(scene.detector.id):
        path = bridged(scene, arm)
        built = t1_build(scene, path)
        arms.append(
            {
                "r0_mm": built.input[0].ref_R[0],
                "scale": emitter_scale(path, built),
                "p_out_over_p_in": _field_power(built.field) / _field_power(built.input[0]),
            }
        )
    preview = preview_t1(scene)
    planted = preview_t1(scene, defects=Defects(per_plane_peak=True))
    ia, ib = preview.arm_intensity
    defocused = resolved(s_li_defocused())
    t0, t1 = preview_t0(defocused), preview_t1(defocused)
    return {
        "arms": arms,
        "arm_power_ratio": float(ib.sum()) / float(ia.sum()),
        "v_mutual": mt.v_mutual(preview.mutual, ia, ib),
        "planted_arm_power_ratio": float(planted.arm_intensity[1].sum()) / float(planted.arm_intensity[0].sum()),
        "planted_v_mutual": mt.v_mutual(planted.mutual, *planted.arm_intensity),
        "spot_w_um": [_spot_w_um(ia, det), _spot_w_um(ib, det)],
        "w_local_target_um": scene.targets["w_local_um"],
        "defocused_t1_over_t0_power": [
            float(t1.arm_intensity[k].sum()) / float(t0.arm_intensity[k].sum()) for k in (0, 1)
        ],
        "defocused_t0_vs_t1": phase_compare(t0, t1),
        "scale_on_timed_cases": scale_on_timed_cases(),
    }


def check_refusals() -> dict[str, Any]:
    """S-LI's image plane has no ray map: T0 must refuse, T1 must still answer."""
    scene = resolved(s_li())
    t0, t1 = preview_t0(scene), preview_t1(scene)
    return {
        "s_li_t0": t0.code if isinstance(t0, Refused) else "답함",
        "s_li_t1": t1.code if isinstance(t1, Refused) else "답함",
        "s_li_t1_warnings": () if isinstance(t1, Refused) else t1.warnings,
        "s_li_t1_badges": () if isinstance(t1, Refused) else t1.badges,
    }


def check_geometric_limit() -> list[dict[str, Any]]:
    """T0's beam against T1's as the path grows past zR: the rule behind the badge "대략" (small, mid, large)."""
    rows = []
    for w0 in (2.0, 0.7, 0.5, 0.35, 0.2):
        base = s_mich_l(1.0)
        source = replace(base.source, w_mm=w0)
        scene = resolved(replace(base, source=source, detectors=(replace(base.detector, half_width_mm=6.0),)))
        t0, t1 = preview_t0(scene), preview_t1(scene)
        rows.append(
            {
                "w0_mm": w0,
                "geometric": t0.geometric,
                "badges": t0.badges,
                "intensity_rel_l2": mt.rel_l2(
                    t0.arm_intensity[0] / t0.arm_intensity[0].sum(), t1.arm_intensity[0] / t1.arm_intensity[0].sum()
                ),
            }
        )
    return rows


def sign_scene(f_mm: float = 100.0, w_mm: float = 0.5) -> Scene:
    """Plan preamble's sign test: a collimated laser, a converging ideal lens at z = 0, a detector 50 mm behind it."""
    lens = Part("L", "lens_ideal", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, {"f_mm": f_mm})
    source = Source("laser", (0.0, 0.0, -50.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 0.6328, w_mm)
    detector = Detector("D", (0.0, 0.0, 50.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), 1.0, 512)
    arm = Arm("D", ("L:P", "D"), ("L:P", "D"))
    return Scene("sign", {}, (lens,), source, (detector,), 256, (arm,), ())


def sign_test(*, flip: bool = False) -> dict[str, float]:
    """Propagate T0's field from z = 50 mm by BL-ASM with H = exp(−i k_z Δs) and find its focus along the axis."""
    scene = sign_scene()
    det = scene_detector(scene)
    path = bridged(scene, scene.arms[0])
    maps = arm_maps(scene, path, det, T0_RAYS)
    at = t0_arm_at(maps, det, Upsample(det), scene.source.wl_um, 1.0)
    u = at.u() * np.exp(1j * 2.0 * math.pi / (scene.source.wl_um * 1e-3) * at.opl_mm)  # the piston is of no interest
    if flip:
        u = np.conj(u)
    k = 2.0 * math.pi / (scene.source.wl_um * 1e-3)
    fx = np.fft.fftfreq(det.nx, det.dx)[None, :]
    fy = np.fft.fftfreq(det.ny, det.dy)[:, None]
    kz = np.sqrt(np.maximum(k * k - (2.0 * math.pi * fx) ** 2 - (2.0 * math.pi * fy) ** 2, 0.0))
    spectrum = np.fft.fft2(u)
    steps = np.arange(-100.0, 100.5, 1.0)  # Δs from the detector plane, z = 50 + Δs
    peaks = [float(np.max(np.abs(np.fft.ifft2(spectrum * np.exp(-1j * kz * s))) ** 2)) for s in steps]
    best = int(np.argmax(peaks))
    return {
        "focus_z_mm": 50.0 + float(steps[best]),
        "peak_at_focus": peaks[best],
        "peak_at_detector": float(np.abs(u).max() ** 2),
    }


S_LI_CONTROL = "T1 팔마다 입력면 피크 1로 두기, S-LI: 팔이 150, 250 mm에서 들어간다"


def s_li_control() -> dict[str, Any]:
    scene = resolved(s_li())
    planted = preview_t1(scene, defects=Defects(per_plane_peak=True))
    real = preview_t1(scene)
    planted_v = mt.v_mutual(planted.mutual, *planted.arm_intensity)
    real_v = mt.v_mutual(real.mutual, *real.arm_intensity)
    return {
        "name": S_LI_CONTROL,
        "expected": f"균형 V가 1에서 {V_TOL} 넘게 벗어남, 팔 전력비 (250/150)²",
        "observed": {
            "planted_v": planted_v,
            "planted_ratio": float(planted.arm_intensity[1].sum()) / float(planted.arm_intensity[0].sum()),
            "real_v": real_v,
        },
        "ok": abs(planted_v - 1.0) > V_TOL >= abs(real_v - 1.0),
    }


def measure_negative_controls(rows_s_s: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Planted defects, each through the estimator of the number it would corrupt."""
    controls = []
    by_u = {(r["u"], r["far"]): r for r in rows_s_s}
    u, far = (1.5, False) if (1.5, False) in by_u else next(iter(by_u))
    scene = _s_s_scene(u, far)
    reference = by_u[(u, far)]["v_finished"]
    for tier, fn in TIERS:
        v = preview_v_area(fn(scene, defects=Defects(no_spatial=True)), scene)
        controls.append(
            {
                "name": f"공간 대비 끔, S-S u={u} ({tier})",
                "expected": f"|V − V_완성| > {V_TOL}",
                "observed": {"v": v, "v_finished": reference},
                "ok": abs(v - reference) > V_TOL,
            }
        )
    u, far = (0.5, False)
    scene = _s_s_scene(u, far)
    reference = by_u[(u, far)]["v_finished"]
    v = preview_v_area(preview_t0(scene, defects=Defects(slope_scale=1.5)), scene)
    controls.append(
        {
            "name": "발광점 기울기 1.5배 심기, S-S u=0.5 (T0)",
            "expected": f"|V − V_완성| > {V_TOL}",
            "observed": {"v": v, "v_finished": reference},
            "ok": abs(v - reference) > V_TOL,
        }
    )

    scene = resolved(s_d(10.0))
    reference = dense_s_d(scene)
    for name, defect in (
        ("분산 끔 (OPL_ab 상수), S-D L=10 (T0)", Defects(constant_opl=True)),
        ("프레임 D_max = 0 고정 (N_σ 12), S-D L=10 (T0)", Defects(d_max_um=0.0)),
    ):
        preview = preview_t0(scene, defects=defect)
        v = mt.v_mutual(preview.mutual, *preview.arm_intensity)
        controls.append(
            {
                "name": name,
                "expected": f"|V/V_조밀 − 1| > {S_D_TOL_REL}",
                "observed": {"v": v, "v_dense": reference, "n_sigma": preview.n_sigma},
                "ok": abs(v / reference - 1.0) > S_D_TOL_REL,
            }
        )

    scene = resolved(s_l())
    fine = preview_t0(scene)
    coarse = preview_t0(scene, defects=Defects(fit_degrees=(2,)))
    controls.append(
        {
            "name": "T0 맞춤 차수 2 고정, S-L",
            "expected": f"맞춤 잔차 > {FIT_RMS_WAVES:.4f} 파장으로 드러남",
            "observed": {"fit_rms_waves": coarse.fit_rms_waves, "real": fine.fit_rms_waves},
            "ok": coarse.fit_rms_waves > FIT_RMS_WAVES >= fine.fit_rms_waves,
        }
    )

    t1 = preview_t1(scene)
    without = phase_compare(preview_t0(scene, defects=Defects(no_gouy=True)), t1)
    with_gouy = phase_compare(fine, t1)
    controls.append(
        {
            "name": "T0 Gouy 끔, S-L: 렌즈 팔이 초점을 지나면 파동과 π 어긋난다",
            "expected": "T1 대비 위상 rms > λ/31, Gouy 켜면 ≤ λ/31",
            "observed": {"no_gouy_waves": without["phase_rms_waves"], "with_gouy_waves": with_gouy["phase_rms_waves"]},
            "ok": without["phase_rms_waves"] > 1.0 / 31.0 >= with_gouy["phase_rms_waves"],
        }
    )

    scene = resolved(e1g_pair(5.0))
    old_operator = preview_t1(scene, defects=Defects(no_patch=True))
    controls.append(
        {
            "name": "T1 패치 없이 빗나간 이상 렌즈 빌드, 한 팔 렌즈 5 mm 어긋남: v1.1 연산자가 드러나는가",
            "expected": "빌드가 거부되거나(field z ≠ 주광선) T0와 어긋남",
            "observed": old_operator.code if isinstance(old_operator, Refused) else "답함",
            "ok": isinstance(old_operator, Refused),
        }
    )

    scene = resolved(tilted_collimator())
    det = scene_detector(scene)
    t1, t0 = preview_t1(scene), preview_t0(scene)
    planted = preview_t0(scene, defects=Defects(neighbour_opl=True))
    controls.append(
        {
            "name": "T0가 기운 렌즈 너머 이웃 광선 OPL을 읽게 심기, 시준기 5° 기움 (plan 201행)",
            "expected": "T1 대비 위상 rms > λ/31, 방향 맞춤은 ≤ λ/31",
            "observed": {
                "planted_waves": phase_compare(planted, t1)["phase_rms_waves"],
                "real_waves": phase_compare(t0, t1)["phase_rms_waves"],
                "fringes_per_mm": {
                    "planted": fringe_per_mm(planted, det),
                    "real": fringe_per_mm(t0, det),
                    "T1": fringe_per_mm(t1, det),
                    "rays": ray_fringe_per_mm(scene, det),
                },
            },
            "ok": phase_compare(planted, t1)["phase_rms_waves"]
            > 1.0 / 31.0
            >= phase_compare(t0, t1)["phase_rms_waves"],
        }
    )

    scene = resolved(s_li())
    t0, t1 = preview_t0(scene), preview_t1(scene)
    controls.append(
        {
            "name": "S-LI 결상면: T0 거부가 실제로 걸리는가",
            "expected": "T0 near_caustic, T1은 답함",
            "observed": {
                "t0": t0.code if isinstance(t0, Refused) else "답함",
                "t1": t1.tier if isinstance(t1, Preview) else t1.code,
            },
            "ok": isinstance(t0, Refused) and t0.code == "near_caustic" and isinstance(t1, Preview),
        }
    )

    controls.append(s_li_control())

    good, flipped = sign_test(), sign_test(flip=True)
    controls.append(
        {
            "name": "T0 위상 부호 뒤집기: 수렴 렌즈 f = 100의 초점",
            "expected": "맞는 부호는 z = +100 ± 2 mm, 뒤집으면 검출면 뒤쪽 z = 0 ± 2 mm",
            "observed": {"focus_z_mm": good["focus_z_mm"], "flipped_focus_z_mm": flipped["focus_z_mm"]},
            "ok": abs(good["focus_z_mm"] - 100.0) <= 2.0 and abs(flipped["focus_z_mm"]) <= 2.0,
        }
    )

    scene = resolved(s_t(2.0))
    t1 = preview_t1(scene)
    before = wfft.kernel_cache.info().entries
    wfft.clear_caches()
    after = wfft.kernel_cache.info().entries
    controls.append(
        {
            "name": "cold 시계: 표본 시작 전 FFT 층 캐시 비우기",
            "expected": "빌드 뒤 kernel cache > 0, clear 뒤 0",
            "observed": {"before": before, "after": after, "t1_tier": t1.tier},
            "ok": before > 0 and after == 0,
        }
    )

    samples = []
    for _ in range(3):
        start = time.perf_counter()
        preview_t0(scene)
        time.sleep(0.25)
        samples.append(1e3 * (time.perf_counter() - start))
    planted = common.Criterion("미리보기 p95", float(np.percentile(samples, 95)), LIMIT_MS, "<=")
    controls.append(
        {
            "name": "250 ms 지연 심기: 시간 판정이 떨어지는가",
            "expected": "p95 > 200 ms",
            "observed": {"p95_ms": planted.value},
            "ok": not planted.passed,
        }
    )
    return controls


# --- timing ---------------------------------------------------------------------------------------------------------


def calibration_ms() -> float:
    """A fixed FFT load on this thread: how busy the machine is at this moment, in the same unit for every run."""
    u = np.ones((256, 256), np.complex64)
    start = time.perf_counter()
    for _ in range(20):
        wfft.ifft2(wfft.fft2(u))
    return 1e3 * (time.perf_counter() - start)


def _run_case(tier: str, fn: Callable[[Scene], Preview | Refused], scene: Scene, label: str) -> Preview:
    result = fn(scene)
    if isinstance(result, Refused):  # no reference scene may be refused: a defect, not a sample
        raise ValueError(f"{label}: {tier} refused: {result.code}: {result.reason}")
    return result


def run_timing(
    cases: Sequence[tuple[str, Callable[[], Scene]]],
    runs: int,
    t1_only: Sequence[tuple[str, Callable[[], Scene]]] = T1_ONLY_CASES,
) -> tuple[dict[str, Any], common.TimedRecord]:
    """Round robin over cases and tiers: ``runs`` cold samples of each, the tier order swapped each round. ``t1_only``:
    scenes T0 refuses; a refusal by a tier that should answer raises."""
    prepared = [(label, resolved(factory()), TIERS) for label, factory in cases]
    prepared += [(label, resolved(factory()), TIERS[:1]) for label, factory in t1_only]
    table: dict[str, dict[str, Any]] = {
        label: {tier: {"samples_ms": [], "splits": []} for tier, _ in tiers} for label, _, tiers in prepared
    }
    with common.timed_section() as rec:
        with common.cpu_slots(1):
            load_before = None if rec.official else common.other_cpu()
            calibration = [calibration_ms()]
            for label, scene, tiers in prepared:
                for tier, fn in tiers:
                    wfft.clear_caches()
                    start = time.perf_counter()
                    _run_case(tier, fn, scene, label)
                    table[label][tier]["first_ms"] = 1e3 * (time.perf_counter() - start)
            for k in range(runs):
                for label, scene, tiers in prepared:
                    for tier, fn in tiers if k % 2 == 0 else tiers[::-1]:
                        with rec.sample():
                            preview = _run_case(tier, fn, scene, label)
                        row = table[label][tier]
                        row["samples_ms"].append(rec.samples_ms[-1])
                        row["splits"].append(preview.splits_ms)
            warm_label, warm_scene, _ = prepared[0]
            warm_ms = []
            for _ in range(3):  # no clear: what the FFT layer's caches are worth, against the cold samples above
                start = time.perf_counter()
                _run_case("T1", preview_t1, warm_scene, warm_label)
                warm_ms.append(1e3 * (time.perf_counter() - start))
            calibration.append(calibration_ms())
            load_after = None if rec.official else common.other_cpu()
    for rows in table.values():
        for row in rows.values():
            samples = np.asarray(row["samples_ms"])
            row["p95_ms"] = float(np.percentile(samples, 95))
            row["median_ms"] = float(np.median(samples))
            row["max_ms"] = float(samples.max())
            keys = row["splits"][0]
            row["splits_median_ms"] = {key: float(np.median([s[key] for s in row["splits"]])) for key in keys}
            del row["splits"]
    return {
        "table": table,
        "warm_t1": {"case": warm_label, "samples_ms": warm_ms},
        "calibration_ms": calibration,
        "load_before": load_before,
        "load_after": load_after,
        "threads": "cpu_slots 무효(4 + 4 예산)" if rec.official else "cpu_slots(1): 1 스레드, 팔 순차",
    }, rec


def budget_probe(
    cases: Sequence[tuple[str, Callable[[], Scene]]],
    runs: int = 3,
    t1_only: Sequence[tuple[str, Callable[[], Scene]]] = T1_ONLY_CASES,
) -> dict[str, Any]:
    """A run under 20 s with the real budget of 4 threads (2 per arm), no slot held; provisional like the rest."""
    if common.official() or common.quick():
        return {"skipped": "공식·quick 실행에서는 돌지 않는다"}
    locks.wait_while_perf_pending()
    out: dict[str, Any] = {"budget_threads": wfft.fft_threads(), "calibration_ms": calibration_ms()}
    for label, factory, tiers in [*((*c, TIERS) for c in cases), *((*c, TIERS[:1]) for c in t1_only)]:
        scene = resolved(factory())
        out[label] = {}
        for tier, fn in tiers:
            samples = []
            for _ in range(runs):
                wfft.clear_caches()
                start = time.perf_counter()
                _run_case(tier, fn, scene, label)
                samples.append(1e3 * (time.perf_counter() - start))
            out[label][tier] = samples
    return out


# --- the result -----------------------------------------------------------------------------------------------------


def run_accuracy() -> dict[str, Any]:
    ckpt = common.checkpoint("E3")
    with common.cpu_slots(1):
        rows_s_s = measure_s_s(ckpt)
        checks = {
            "s_d": check_s_d(),
            "s_ts": check_s_ts(),
            "fringes": check_fringes(),
            "s_t_pixels": check_s_t_pixels(),
            "lens": check_lens(),
            "extra_scenes": check_extra_scenes(),
            "pixel_contrast": check_pixel_contrast(),
            "chebyshev": check_chebyshev(),
            "oblique": check_oblique(),
            "t1_shortcuts": check_t1_shortcuts(),
            "even_opd": check_even_opd(),
            "beam_walk": check_beam_walk(),
            "refusals": check_refusals(),
            "s_li": check_s_li(),
            "geometric_limit": check_geometric_limit(),
            "far_my": check_far_my(ckpt),
            "sign": sign_test(),
        }
        checks["tiers"] = check_tiers(_selected_cases())
        controls = measure_negative_controls(rows_s_s)
    return {"s_s": rows_s_s, "checks": checks, "negative_controls": controls}


def _selected_cases() -> list[tuple[str, Callable[[], Scene]]]:
    return [c for c in TIMED_CASES if not common.quick() or c[0] in QUICK_CASES]


def _accuracy_criteria(accuracy: dict[str, Any]) -> list[common.Criterion]:
    out = []
    for row in accuracy["s_s"]:
        place = "원거리" if row["far"] else "근거리"
        for tier in ("T1", "T0"):
            out.append(
                common.Criterion(
                    "공간 대비 근사 |V − V_완성|",
                    abs(row[f"v_{tier}"] - row["v_finished"]),
                    V_TOL,
                    "<=",
                    case=f"{tier} S-S {place} u={row['u']}",
                    note=f"V {row[f'v_{tier}']:.4f}, 완성 {row['v_finished']:.4f}, §6.4a {row['v_reference']:.4f}",
                )
            )
    for row in accuracy["checks"]["s_d"]:
        for tier in ("T1", "T0"):
            out.append(
                common.Criterion(
                    "S-D 프레임 V 편차 (행 밖, LUT·체비쇼프 확인)",
                    abs(row[f"v_{tier}"] - row["v_dense"]) / max(row["v_dense"], 0.2),
                    S_D_TOL_REL,
                    "<=",
                    case=f"{tier} L={row['L_mm']} 오프셋 {row['offset_um']} µm",
                    note=f"V {row[f'v_{tier}']:.4f}, 조밀 {row['v_dense']:.4f}, K {row[f'k_{tier}']}",
                )
            )
    s_li_row = accuracy["checks"]["s_li"]
    out.append(
        common.Criterion(
            "S-LI 균형 V 편차 (행 밖, 팔 정규화 확인)",
            abs(s_li_row["v_mutual"] - 1.0),
            V_TOL,
            "<=",
            case="T1 S-LI 결상면",
            note=f"V {s_li_row['v_mutual']:.4f}, 팔 전력비 {s_li_row['arm_power_ratio']:.4f}",
        )
    )
    return out


def _timing_note(label: str) -> str:
    if any(label == other for other, _ in T1_ONLY_CASES):
        return "; T0는 거부(near_caustic), 계획 행 밖 장면"
    return "; 계획 행 밖 장면, T1은 paraxial_patch" if label in OBLIQUE_LABELS else ""


def _timing_criteria(table: dict[str, Any]) -> list[common.Criterion]:
    out = []
    for label, rows in table.items():
        for tier, row in rows.items():
            out.append(
                common.Criterion(
                    "미리보기 p95",
                    row["p95_ms"],
                    LIMIT_MS,
                    "<=",
                    case=f"{tier} {label}",
                    unit="ms",
                    note=f"중앙값 {row['median_ms']:.0f}, 첫 실행 {row['first_ms']:.0f}" + _timing_note(label),
                )
            )
    return out


def t0_covers(timing_criteria: Sequence[common.Criterion]) -> bool:
    """T0 makes the limit, and so does each scene it refuses: ``T1_ONLY_CASES`` have no other preview."""
    only_t1 = {f"T1 {label}" for label, _ in T1_ONLY_CASES}
    return all(c.passed for c in timing_criteria if c.case.startswith("T0") or c.case in only_t1)


def decide(accuracy_ok: bool, t1_ok: bool, t0_ok: bool, *, official: bool) -> tuple[str, list[str]]:
    """The plan row: T1 passes, else T0 with its badge is the listed recovery, else the user decides. A provisional time
    miss says nothing yet (one thread among 30 lanes is not the budget); an accuracy miss does not depend on the
    clock."""
    if not accuracy_ok:
        return "사용자 보고", []
    if t1_ok:
        return "합격", []
    if t0_ok:
        return "복구", ["T0 채택: 배지 '미리보기(광선 OPD)', 보고서 기록 (plan 행의 복구)"]
    return ("사용자 보고" if official else "미완료"), []


def write_e3(
    accuracy: dict[str, Any],
    table: dict[str, Any],
    probe: dict[str, Any],
    *,
    official: bool,
    make_timing: Callable[[str, dict[str, tuple[float, str]]], dict[str, Any]],
    extra_notes: Sequence[str] = (),
    full_run_commit: str | None = None,
) -> None:
    """The verdict, the criteria and the notes from one set of numbers, and the two files."""
    accuracy_criteria = _accuracy_criteria(accuracy)
    timing_criteria = _timing_criteria(table)
    accuracy_ok = all(c.passed for c in accuracy_criteria)
    t1_ok = all(c.passed for c in timing_criteria if c.case.startswith("T1"))
    t0_ok = t0_covers(timing_criteria)
    verdict, recovery = decide(accuracy_ok, t1_ok, t0_ok, official=official)

    p95 = {
        tier: max(
            ((row[tier]["p95_ms"], label) for label, row in table.items() if tier in row), key=lambda item: item[0]
        )
        for tier in ("T1", "T0")
    }
    worst_s_s = max(abs(row[f"v_{tier}"] - row["v_finished"]) for row in accuracy["s_s"] for tier in ("T1", "T0"))
    kind = "공식" if official else "임시"
    summary = (
        f"{kind} p95 최악 T1 {p95['T1'][0]:.0f} ms({p95['T1'][1]}), T0 {p95['T0'][0]:.0f} ms({p95['T0'][1]}), "
        f"한도 200 ms; S-S 면적 V 편차 최악 {worst_s_s:.4f} (한도 0.05)"
    )
    adopted = "T1" if t1_ok else "T0"
    even = accuracy["checks"]["even_opd"]
    walk = accuracy["checks"]["beam_walk"]
    notes = [
        "임시 수치는 cpu_slots(1), 다른 lane이 도는 상태의 값이다. 판정은 lead의 공식 측정으로 한다.",
        "시계 범위: 부품 위치가 정해진 뒤 브리지부터 표시용 8비트 지도까지. GUI 다시 그리기는 포함하지 않는다.",
        f"T0는 회절을 모른다: λL/(πw²) > {GEOMETRIC_LIMIT}이면 배지 '대략'을 건다 (geometric_limit).",
        f"sinc는 x_e 기울기만 본다: S-EV′ 미리보기 V {even['v_T0']:.3f}, 목표 {even['v_target']}. "
        f"2차 후보(시간 경로 밖) {even['v_second_order']:.3f}, S-S는 변화 없음 (even_opd).",
        f"중심 발광점 세기에는 빔 이동이 없다: S-W′(S/w {walk['s_over_w']:.0f}) 세기 rel L2 "
        f"T1 {walk['intensity_rel_l2_T1']:.2f}, T0 {walk['intensity_rel_l2_T0']:.2f} (beam_walk).",
    ]
    if "S-T α=2" in probe:
        medians = {
            label: {tier: float(np.median(probe[label][tier])) for tier in ("T1", "T0")}
            for label in ("S-T α=2", "S-D L=10", "S-L")
            if label in probe
        }
        notes.append(f"4 스레드 예산 임시 3회 중앙값(ms, 슬롯 없음, 다른 lane 부하 그대로): {medians}")
    for label, _ in T1_ONLY_CASES:
        budget = f", 4 스레드 임시 중앙값 {float(np.median(probe[label]['T1'])):.0f} ms" if label in probe else ""
        notes.append(
            f"T0 채택이 덮지 않는 장면: {label}. 검출면에서 광선이 모여 T0는 near_caustic으로 거부하고 T1만 답한다. "
            f"T1 p95 {table[label]['T1']['p95_ms']:.0f} ms{budget}, 한도 200 ms. 팔 전력비 "
            f"{accuracy['checks']['s_li']['arm_power_ratio']:.4f}, 균형 V {accuracy['checks']['s_li']['v_mutual']:.4f} "
            f"(입력면 150, 250 mm를 r_ref/r0로 맞춤; 안 맞추면 "
            f"{accuracy['checks']['s_li']['planted_arm_power_ratio']:.2f}, "
            f"{accuracy['checks']['s_li']['planted_v_mutual']:.3f})."
        )
    oblique_rows = [row for row in accuracy["checks"]["oblique"] if "phase_rms_waves" in row]
    if oblique_rows:
        timed = {k: {t: round(v["p95_ms"]) for t, v in table[k].items()} for k in OBLIQUE_LABELS if k in table}
        worst = max(oblique_rows, key=lambda row: row["phase_rms_waves"])
        planted = max(row["neighbour_opl_phase_rms_waves"] for row in oblique_rows)
        notes.append(
            f"이상 렌즈가 기운·어긋난 장면: T1은 proto/paraxial_patch(M1 paraxial-offaxis 전까지), T0는 배지 '대략'"
            f"(plan 201행)이고 이웃 광선 OPL 대신 광선 방향에 맞춘 파면을 쓴다. p95(ms) {timed}. T0-T1 위상 rms 최악 "
            f"{worst['phase_rms_waves']:.4f} 파장({worst['case']}), 이웃 광선 OPL을 읽으면 {planted:.3f} 파장."
        )
    notes.append("S-LI, S-EV′, S-W′와 T0의 '대략' 규칙은 사용자에게 G0 보고로 올린다 (lead 결정 2026-11-04).")
    notes.extend(extra_notes)
    common.write_detail(
        "E3",
        {"timing": table, "budget_probe": probe, "s_s": accuracy["s_s"], "checks": accuracy["checks"]},
    )
    common.write_result(
        "E3",
        verdict,
        summary,
        [*timing_criteria, *accuracy_criteria],
        recovery=recovery,
        proposals={
            "ac38.preview_tier": adopted,
            "ac38.t0_rays_per_axis": T0_RAYS,
            "ac38.t0_geometric_limit": GEOMETRIC_LIMIT,
        },
        negative_controls=accuracy["negative_controls"],
        checked_range={
            "field_grid": "T1 256² (자동 승격 상한 512²), 조밀 합 256²·512²",
            "detector_grid": "각 장면 표의 256²·512²",
            "s_s_u_near": list(S_S_NEAR),
            "s_s_u_far": list(S_S_FAR),
            "s_d_L_mm": [1.0, 2.0, 5.0, 10.0],
            "s_ts_d_um": [0.0, 1391.0],
            "alpha_mrad": [0.0, 2.0],
            "w0_mm_geometric": [0.2, 2.0],
            "oblique_lens": {
                "tilt_deg": [2.0, 10.0],
                "decentre_mm_collimator": [0.1, 1.0],
                "decentre_mm_one_arm": [0.1, 5.0],
            },
            "not_checked": "두 검출면 동시, 세 팔 이상, 제외된 팔, M1의 실제 연산자(패치가 대신함), "
            "GUI 다시 그리기, 실제 끌기 연속",
        },
        timing=make_timing(adopted, p95),
        params={
            "accuracy": {
                "s_s": accuracy["s_s"],
                "checks": accuracy["checks"],
                "negative_controls": accuracy["negative_controls"],
            },
            **({"full_run_commit": full_run_commit} if full_run_commit else {}),
        },
        notes_ko=notes,
    )
    print(summary)
    print(f"verdict {verdict}; {common.result_path('E3')}")


def update_s_li() -> None:
    """``--s-li``: S-LI's arm check and its control measured again, every other number kept from the ``E3.json`` in the
    results folder. ``scale_on_timed_cases`` is what makes that sound: the fix does not touch the other scenes. A timing
    of one scalar's cost is not worth a re-run at a machine's full load; the drain times S-LI anyway."""
    if common.official():
        raise ValueError("--s-li keeps provisional numbers; the drain runs the script without it")
    previous = common.read_result("E3")
    if previous is None:
        raise ValueError(f"--s-li needs a full run's result in {common.results_dir()}")
    detail = json.loads((common.results_dir() / "E3.detail.json").read_text(encoding="utf-8"))
    accuracy = previous["params"]["accuracy"]
    with wfft.fft_threads_scope(1):
        accuracy["checks"]["s_li"] = check_s_li()
        controls = [c for c in accuracy["negative_controls"] if c["name"] != S_LI_CONTROL]
        accuracy["negative_controls"] = [*controls, s_li_control()]
    origin = previous["params"].get("full_run_commit") or previous["env"]["git_commit"]
    write_e3(
        accuracy,
        detail["timing"],
        detail["budget_probe"],
        official=False,
        make_timing=lambda _adopted, _p95: previous["timing"],
        extra_notes=[
            f"S-LI의 팔 점검과 그 음성 대조만 이 커밋에서 다시 쟀다. 시간과 나머지 정확도는 전체 실행 커밋 {origin}의 "
            "값이다: emitter_scale이 다른 시간 장면에서 정확히 1이므로 그 값들은 그대로다 (scale_on_timed_cases)."
        ],
        full_run_commit=origin,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--s-li", action="store_true", help="re-measure S-LI's arms only, keep the other numbers")
    if parser.parse_args(argv).s_li:
        update_s_li()
        return
    previous = common.read_result("E3") if common.official() else None
    kept = (previous or {}).get("params", {}).get("accuracy")
    accuracy = kept if kept else run_accuracy()
    cases = _selected_cases()
    timing, rec = run_timing(cases, 2 if common.quick() else RUNS)
    probe = budget_probe([c for c in cases if c[0] in ("S-T α=2", "S-D L=10", "S-L", "시준기 5° 기움")])
    table = timing["table"]

    def make_timing(adopted: str, p95: dict[str, tuple[float, str]]) -> dict[str, Any]:
        return rec.timing(
            samples_ms=table[p95[adopted][1]][adopted]["samples_ms"],
            adopted=adopted,
            t1_worst=p95["T1"],
            t0_worst=p95["T0"],
            warm_t1=timing["warm_t1"],
            calibration_ms=timing["calibration_ms"],
            load_before=timing["load_before"],
            load_after=timing["load_after"],
            threads=timing["threads"],
        )

    notes = [f"정확도 부분은 이전 E3.json(커밋 {previous['env']['git_commit']})을 그대로 둔다."] if kept else []
    write_e3(accuracy, table, probe, official=rec.official, make_timing=make_timing, extra_notes=notes)


if __name__ == "__main__":
    main()
