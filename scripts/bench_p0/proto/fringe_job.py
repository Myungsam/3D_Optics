"""The whole fringe job over arms × emitters × wavelengths (plan §3.3 lines 205-291, E2); lane sheet row p0-samples.

The driver that runs it scene by scene is ``scripts/bench_p0/e2_samples.py``; its docstring is what a scene lane reads
first. This module is the job itself, usable alone after ``import common``::

    from proto.fringe_job import JobConfig, run_scene
    from tests.data.bench_scenes import s_ts

    levels = frozenset({"L1", "L1p", "L2", "L3", "L4"})
    result = run_scene(s_ts(d_um=133.0), JobConfig(field_n=256, det_n=256, levels=levels, n_env=3))
    result.intensity, result.arm_intensity, result.mutual     # maps (ny, nx), mutual[(0, 1)] complex128
    result.n_sigma, result.m, result.d_max                    # what the rules chose for this frame
    result.seconds                                            # build, input, replay, compose, lut, trace, total

``JobConfig``
    ``field_n`` (None: ``scene.field_n``), ``det_n`` (None: the scene's detector), ``levels`` (subset of ``ALL_LEVELS``:
    ``L1``, ``L1p`` (L1′), ``L2``, ``L3``, ``L4``, ``L5``; without ``L1`` the job is L0), ``delta_sigma_div`` (δσ =
    rule / this; the protocol's base is 2), ``n_sigma`` (fix N_σ, a negative control), ``n_env`` (envelope nodes; None:
    N_σ, each σ built), ``m`` (fix the emitter grid; None: the rule), ``surface_model`` (``"ray"``, ``"thin"``,
    ``"auto"``: thin where ``accel.surface_model_for`` allows; ``"straight"``: ``accel.straight_path`` where it allows,
    otherwise as ``auto``), ``promote`` (grow the detector when the Nyquist check asks), ``workers`` (None:
    ``wave.fft.fft_threads()``, which ``common.cpu_slots(1)`` makes 1), ``defect`` (a planted defect, see below),
    ``allow_tilt_violation`` (run a grid the tilt rule refuses, S-EV and S-W only; ``result.defects`` records it),
    ``lut_per_fwhm`` (L3's grid, samples per Δ_FWHM), ``l3_rule`` (plan line 284 on glass and lens arms: more nodes, or
    L3 off with every σ built, when ``2πσ·|Δ_ab(P; σ) − Δ_ab(P; σ_K)|`` passes 0.05 rad; the protocol's N_env ladder
    leaves it off to measure the true error, the final combination obeys it), ``l5_j_scale`` (a planted wrong J on L5).

Planted defects (``JobConfig.defect``), for the negative controls
    ``no_beam_shift``: every emitter uses the on-axis envelope, its rays' tilt only (F41). ``d_max_center``: D_max from
    the frame's centre pixel (F33). ``d_max_spread_cap``: the cap ``spread + 6Δ_FWHM`` instead of ``2·spread + 6Δ_FWHM``
    (F17, F32). ``no_window``: no coherence window, on L0 and direct L1 (L3's table ends at the window). Two together:
    ``"d_max_spread_cap+no_window"``. Fixed samples use the plain fields: ``n_sigma=21`` (F17a), ``m=(3, 3)``,
    ``m=(M, 3)`` at ``u = M``.

Rules this job enforces
    - Field grid: ``k·α_max·dx ≤ π/2`` is computed from the scene and the grid (``bench_scenes.input_tilt_phase``). A
      pitch that cannot hold it on a window that holds the walked beam raises ``GridRuleViolation``: a defect, not a
      result.
    - Any ``nyquist`` warning of a replay is kept in ``result.warnings`` with the count, and ``result.defects`` says so.
    - A rejected arm (``BridgeRejected``) goes in ``result.rejected``; the job goes on with the others.

Sum (plan §3.3)
    ``I(P) = Σ_e w_e Σ_σ w_σ |Σ_a U_a|²``. The nodes run one after the other and each node's caches are dropped behind
    it; within a node the emitters run on the pool, or the nodes do when there is one emitter. Results are added in a
    fixed order, so the worker count does not change a bit of the sum (``test_fringe_job``). An LED's arms that enter
    on different planes (no collimator first: S-LI) take ``1/r0`` in ``c_a``, since each point field has peak 1 on its
    plane.

Not modelled: a spectrum other than a Gaussian (plan line 246), M² ≠ 1 in the coherent build, a frame that moves with
the wavelength (the path's frame is taken per node, L2 then misses, nothing is interpolated between nodes). τ is fitted
at the centre wavelength: a lens arm's chromatic change of τ is not in L1′.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from optray.contracts.optics_types import Frame
from optray.contracts.source_imaging_types import LedSource
from optray.contracts.wave_types import GRID_N_MAX, Field, GridSpec, InputPlane, PilotState
from optray.wave import fft as wfft
from optray.wave.pipeline import DISC_WINDOW_MARGIN, POINT_MAX_NA
from proto import accel
from proto import compose as cmp
from proto.bridge import (
    ArmField,
    BenchOptions,
    BridgeRejected,
    PathSystem,
    chief_opl_mm,
    emitter_input,
    frame_at,
    pipeline,
    run_arm,
    with_wavelength,
)
from proto.sampling import (
    AxisRule,
    Band,
    FrameDMax,
    SpectralNodes,
    emitter_points,
    frame_d_max,
    m_rule,
    spectrum_nodes,
    u_from_slope,
)
from proto.scene_path import arm_path, resolved, scene_led
from tests.data.bench_scenes import INPUT_TILT_LIMIT, Scene, beam_shift_mm, field_half_window_mm, input_tilt_phase

F64 = NDArray[np.float64]

ALL_LEVELS = frozenset({"L1", "L1p", "L2", "L3", "L4", "L5"})
DEFECTS = frozenset({"no_beam_shift", "d_max_center", "d_max_spread_cap", "no_window"})
SLOPE_STEP_OF_A = 1e-2  # emitter step of the rule's central difference, per emitter size
SLOPE_PROBES = 17  # detector points per axis where the rule's u is taken
LIT_RULE = 1e-3  # both arms at least this × their peak: the rule's pixels (plan line 268)
PROGRESS_S = 60.0  # a long job says where it is at most this often
PLANE_SAME_REL = 1e-12  # input planes this close are one plane: round-off of the path's s


class GridRuleViolation(ValueError):
    """The field grid cannot hold ``k·α_max·dx ≤ π/2`` on a window that holds the walked beam (lane sheet T3)."""


@dataclass(frozen=True)
class JobConfig:
    field_n: int | None = None
    det_n: int | None = None
    levels: frozenset[str] = frozenset({"L2", "L4"})
    delta_sigma_div: float = 1.0
    n_sigma: int | None = None
    n_env: int | None = None
    m: tuple[int, int] | None = None
    surface_model: str = "ray"
    promote: bool = True
    order: int = 3
    workers: int | None = None
    defect: str | None = None
    extent_apertures: bool = True
    allow_tilt_violation: bool = False
    lut_per_fwhm: int = accel.LUT_STEP_OF_FWHM
    l3_rule: bool = False
    l5_j_scale: float = 1.0

    def __post_init__(self) -> None:
        unknown = self.levels - ALL_LEVELS
        if unknown:
            raise ValueError(f"unknown levels {sorted(unknown)}; known: {sorted(ALL_LEVELS)}")
        if self.defect is not None and not set(self.defect.split("+")) <= DEFECTS:
            raise ValueError(f"unknown defect {self.defect!r}; known: {sorted(DEFECTS)}, joined by +")
        if self.surface_model not in ("ray", "thin", "auto", "straight"):
            raise ValueError(f"unknown surface model {self.surface_model!r}")
        if ("L3" in self.levels or "L1p" in self.levels) and "L1" not in self.levels:
            raise ValueError("L3 and L1p sit on top of L1")

    def has_defect(self, name: str) -> bool:
        return self.defect is not None and name in self.defect.split("+")

    def key(self) -> dict[str, Any]:
        """JSON form for a checkpoint key or a report."""
        extra: dict[str, Any] = {"l3_rule": True} if self.l3_rule else {}  # absent by default: older rows stay valid
        if "L5" in self.levels:
            extra["l5_j_scale"] = self.l5_j_scale
        return {
            **extra,
            "field_n": self.field_n,
            "det_n": self.det_n,
            "levels": sorted(self.levels),
            "delta_sigma_div": self.delta_sigma_div,
            "n_sigma": self.n_sigma,
            "n_env": self.n_env,
            "m": None if self.m is None else list(self.m),
            "surface_model": self.surface_model,
            "promote": self.promote,
            "order": self.order,
            "defect": self.defect,
            "allow_tilt_violation": self.allow_tilt_violation,
            "lut_per_fwhm": self.lut_per_fwhm,
        }


@dataclass(frozen=True)
class EmitterRule:
    """The per-axis rule of plan lines 250-259 for one frame; ``None`` on an axis of zero extent."""

    rule_x: AxisRule | None
    rule_y: AxisRule | None
    w_detector_mm: float

    def report(self) -> dict[str, Any]:
        def axis(rule: AxisRule | None) -> dict[str, Any] | None:
            if rule is None:
                return None
            return {
                "m": rule.m,
                "u": rule.u,
                "s_over_w": rule.s_over_w,
                "m_quad": rule.m_quad,
                "m_coherence": rule.m_coherence,
                "m_shift": rule.m_shift,
                "m_local": rule.m_local,
            }

        return {"x": axis(self.rule_x), "y": axis(self.rule_y), "w_detector_mm": self.w_detector_mm}


@dataclass(eq=False)
class _ArmPlan:
    index: int
    label: str
    path: PathSystem
    coeff: complex
    model: str
    plane: InputPlane | None  # None for a laser: run_arm makes its own input
    twin: accel.StraightPath | None = None
    fields: accel.EmitterFields | None = None
    opl_fit: Any | None = None  # ChebyshevOPL (µm) when the band has width
    rays: accel.EmitterRays | None = None
    l5: accel.L5Arm | None = None
    tau: accel.TauFit | None = None
    tau_basis: tuple[F64, F64] | None = None  # (ξ′, η′) of the detector pixels


@dataclass(eq=False)
class JobPlan:
    """Everything the rules decided for this frame, before the sum."""

    scene: Scene
    config: JobConfig
    det: cmp.Detector
    grid: GridSpec
    band: Band
    led: LedSource | None
    arms: list[_ArmPlan]
    rejected: list[tuple[str, str, str]]
    field_tilt_rad: float
    na: float
    rule: EmitterRule
    m: tuple[int, int]
    zero_mutual: bool
    intensity_untrusted: bool
    emitters: F64  # (n, 2) in the source frame
    center_index: int | None
    spectrum: SpectralNodes
    n_sigma_rule: int
    node_sigma: F64
    hats: F64  # (n_nodes, n_sigma): spectral weight belonging to each node
    frames: dict[tuple[int, int], FrameDMax]
    nyquist: cmp.NyquistReport | None
    seconds: dict[str, float]
    warnings: dict[str, int]
    interp: accel.LockedInterpCache
    centre_arms: list[ArmField | accel.StraightArm]  # the centre wavelength's builds, kept from planning
    tau_max_um: float = 0.0
    lut_rule: dict[str, Any] | None = None
    l3_off: bool = False

    @property
    def is_l0(self) -> bool:
        return "L1" not in self.config.levels

    @property
    def uses_lut(self) -> bool:
        return "L3" in self.config.levels and not self.band.monochromatic and not self.l3_off


@dataclass(eq=False)
class FringeResult:
    """The maps and the record of one job. Everything in ``record()`` is JSON data."""

    arm_intensity: tuple[F64, ...]
    mutual: dict[tuple[int, int], NDArray[np.complex128]]
    det: cmp.Detector
    config: JobConfig
    n_sigma: int
    n_sigma_rule: int
    n_nodes: int
    m: tuple[int, int]
    rule: EmitterRule
    d_max: dict[str, dict[str, float]]
    field_tilt_rad: float
    field_dx_mm: float
    n_replays: int
    n_builds: int
    seconds: dict[str, float]
    warnings: dict[str, int]
    defects: tuple[str, ...]
    rejected: tuple[tuple[str, str, str], ...]
    zero_mutual: bool
    intensity_untrusted: bool
    interp_hits: int
    interp_misses: int
    tau_residual_um: float
    lut_rule: dict[str, Any] | None = None

    @property
    def intensity(self) -> F64:
        total = np.sum(self.arm_intensity, axis=0)
        for term in self.mutual.values():
            total = total + 2.0 * term.real
        return total

    def record(self) -> dict[str, Any]:
        return {
            "config": self.config.key(),
            "det_n": self.det.nx,
            "n_sigma": self.n_sigma,
            "n_sigma_rule": self.n_sigma_rule,
            "n_nodes": self.n_nodes,
            "m": list(self.m),
            "rule": self.rule.report(),
            "d_max": self.d_max,
            "field_tilt_rad": self.field_tilt_rad,
            "field_dx_mm": self.field_dx_mm,
            "n_replays": self.n_replays,
            "n_builds": self.n_builds,
            "seconds": self.seconds,
            "warnings": self.warnings,
            "defects": list(self.defects),
            "rejected": [list(r) for r in self.rejected],
            "zero_mutual": self.zero_mutual,
            "intensity_untrusted": self.intensity_untrusted,
            "interp_hits": self.interp_hits,
            "interp_misses": self.interp_misses,
            "tau_residual_um": self.tau_residual_um,
            "lut_rule": self.lut_rule,
        }


# --- small pieces --------------------------------------------------------------------------------------------------


def detector_of(scene: Scene, n: int | None = None) -> cmp.Detector:
    """The compose detector of ``scene.detector``."""
    d = scene.detector
    m = frame_at(d.position, d.normal, d.u_axis)
    size = d.n_px if n is None else n
    pitch = 2.0 * d.half_width_mm / size
    return cmp.Detector(Frame(tuple(tuple(float(v) for v in row) for row in m)), size, size, pitch, pitch)


def arm_coefficient(scene: Scene, path_tokens: Iterable[str]) -> complex:
    """``c_a``: ideal splitter ``r = i√R``, ``t = √T``; everything else 1 (Fresnel off, plan line 742)."""
    coeff = 1.0 + 0.0j
    for token in path_tokens:
        part_id, _, event = token.partition(":")
        part = next((p for p in scene.parts if p.id == part_id), None)
        if part is None or part.kind != "splitter":
            continue
        reflect = float(part.params.get("R", 0.5))
        coeff *= 1j * math.sqrt(reflect) if event == "R" else math.sqrt(1.0 - reflect)
    return coeff


def field_grid(scene: Scene, na: float, distance_mm: float, n: int, *, allow: bool = False) -> tuple[GridSpec, float]:
    """The field grid of this scene at ``n`` and its ``k·α_max·dx`` (lane sheet T3, the field-grid rule).

    The pipeline's own window (``DISC_WINDOW_MARGIN·a``) when the tilt rule holds there and it contains the walked beam;
    otherwise exactly ``field_half_window_mm``, the narrowest window that holds the walked beam."""
    src = scene.source
    if src.kind == "laser" or max(src.emitter_mm or (0.0, 0.0)) == 0.0:
        return GridSpec(n=n, preview_n=n, n_max=max(n, GRID_N_MAX)), 0.0
    half_default = DISC_WINDOW_MARGIN * distance_mm * math.tan(math.asin(min(na, POINT_MAX_NA)))
    half_needed = field_half_window_mm(scene)
    half = max(half_default, half_needed)
    if input_tilt_phase(scene, 2.0 * half / n) > INPUT_TILT_LIMIT:
        half = half_needed
    tilt = input_tilt_phase(scene, 2.0 * half / n)
    if tilt > INPUT_TILT_LIMIT and not allow:
        raise GridRuleViolation(
            f"{scene.name}: field {n}² on ±{half:.3f} mm has k·α_max·dx = {tilt:.3f} rad > π/2; the walked beam needs "
            f"±{half_needed:.3f} mm"
        )
    if half == half_default:
        return GridSpec(n=n, preview_n=n, n_max=n), tilt
    pitch = 2.0 * half / n
    return GridSpec(n=n, preview_n=n, n_max=n, dx_mm=pitch, dy_mm=pitch), tilt


def _count(warnings: dict[str, int], codes: Iterable[str]) -> None:
    for code in codes:
        warnings[code] = warnings.get(code, 0) + 1


def _timed(seconds: dict[str, float], name: str, start: float) -> None:
    seconds[name] = seconds.get(name, 0.0) + time.perf_counter() - start


def _worker_count(config: JobConfig) -> int:
    return wfft.fft_threads() if config.workers is None else config.workers


def _run_pool(fn: Callable[[Any], Any], items: list[Any], workers: int) -> Iterable[Any]:
    """Results in the order of ``items``; each task on a thread budget of 1, so pools never nest."""

    def one(item: Any) -> Any:
        with wfft.fft_threads_scope(1):
            return fn(item)

    if workers <= 1 or len(items) <= 1:
        yield from map(one, items)
        return
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        yield from pool.map(one, items)


# --- one node ------------------------------------------------------------------------------------------------------


def _build_arm(
    plan_arm: _ArmPlan, grid: GridSpec, led: LedSource | None, na: float, wl_um: float
) -> ArmField | accel.StraightArm:
    twin = plan_arm.twin
    path = with_wavelength(plan_arm.path if twin is None else twin.straight, wl_um)
    given: tuple[Field, PilotState] | None = None
    if led is not None:
        given = emitter_input(path, plan_arm.plane, led, wl_um, (0.0, 0.0), na)
    built = run_arm(path, grid, plan_arm.model, input_field=given)
    if isinstance(built, BridgeRejected):
        raise ValueError(f"arm {plan_arm.label} at {wl_um} um: {built.code}: {built.reason}")
    if twin is None:
        return built
    return accel.straight_arm(twin, path, built.cache, built.input, built.warnings)


def _plane_distance(plane: InputPlane, distance_mm: float) -> float:
    """``r0`` of ``led_section.point_field``: the on-axis emitter point to the plane's origin."""
    origin = np.asarray(plane.frame.matrix, dtype=np.float64)[:3, 3]
    return float(np.linalg.norm(origin - np.array([0.0, 0.0, -distance_mm])))


def _source_amplitude(plane: InputPlane, distance_mm: float, reference_mm: float) -> float:
    """A point field has peak 1 on its own plane, wherever that lies. Arms that enter on different planes share the
    source only through ``1/r0`` (a point source's amplitude), taken against the common ``reference_mm``. Exactly 1 when
    the plane is the reference, so every arm with a collimator first keeps its coefficient to the bit."""
    r0 = _plane_distance(plane, distance_mm)
    return 1.0 if math.isclose(r0, reference_mm, rel_tol=PLANE_SAME_REL) else reference_mm / r0


def _lit_mask(a: F64, b: F64) -> NDArray[np.bool_]:
    return (a >= LIT_RULE * float(a.max())) & (b >= LIT_RULE * float(b.max()))


# --- planning ------------------------------------------------------------------------------------------------------


def _beam_width(intensity: F64, dx: float, dy: float) -> float:
    """D4σ/2 of a detector or field map: the 1/e² radius of a Gaussian; the smaller of the two axes."""
    total = float(intensity.sum())
    if total <= 0.0:
        return 0.0
    ny, nx = intensity.shape
    x = (np.arange(nx) - nx // 2) * dx
    y = (np.arange(ny) - ny // 2) * dy
    px, py = intensity.sum(axis=0) / total, intensity.sum(axis=1) / total
    mx, my = float(px @ x), float(py @ y)
    return 2.0 * math.sqrt(min(float(px @ (x - mx) ** 2), float(py @ (y - my) ** 2)))


def _emitter_axis_rule(
    plan_arms: list[_ArmPlan],
    pair_xy: dict[int, tuple[F64, F64]],
    lit: NDArray[np.bool_],
    a_mm: float,
    other_mm: float,
    axis: int,
    lam_min_um: float,
    w_mm: float,
    double_arm: bool,
) -> AxisRule | None:
    """``m_rule`` for one emitter axis, with u taken as the slope at the edge (F30), at every lit probe pixel."""
    if a_mm == 0.0:
        return None
    step = SLOPE_STEP_OF_A * a_mm
    edges = np.array([-0.5, 0.5]) * a_mm
    across = np.array([-0.5, 0.0, 0.5]) * other_mm if other_mm > 0.0 else np.zeros(1)
    points = []
    for edge in edges:
        for far in across:
            for sign in (-1.0, 1.0):
                xy = [0.0, 0.0]
                xy[axis] = edge + sign * step
                xy[1 - axis] = far
                points.append(xy)
    xy = np.array(points)
    fits = [arm.rays.fit(xy) for arm in plan_arms]
    slope = 0.0
    if double_arm and lit.any():
        for k in range(0, xy.shape[0], 2):
            values = []
            for sign_index in (k, k + 1):
                pair = [
                    accel.tau_values(fits[i].coeffs[sign_index], *pair_xy[plan_arms[i].index])[lit]
                    for i in range(len(plan_arms))
                ]
                values.append(pair[0] - pair[1])
            slope = max(slope, float(np.max(np.abs(values[1] - values[0]))) / (2.0 * step))
    u = u_from_slope(a_mm, slope, lam_min_um)
    beam_slope = 0.0
    for fit in fits:
        hits = fit.beam_hit_mm
        for k in range(0, xy.shape[0], 2):
            beam_slope = max(beam_slope, float(np.hypot(*(hits[k + 1] - hits[k]))) / (2.0 * step))
    shift = a_mm * beam_slope
    return m_rule(u, shift / w_mm, 2.0 * shift / w_mm)


def plan_job(scene_in: Scene, config: JobConfig) -> JobPlan:
    """The frame's rules: grid, arms, centre-node build, Nyquist, emitter counts, D_max, N_σ, nodes."""
    seconds: dict[str, float] = {}
    warnings: dict[str, int] = {}
    scene = resolved(scene_in)
    src = scene.source
    detector_id = scene.detector.id
    options = BenchOptions(extent_apertures=config.extent_apertures)
    n_field = scene.field_n if config.field_n is None else config.field_n

    start = time.perf_counter()
    arms: list[_ArmPlan] = []
    rejected: list[tuple[str, str, str]] = []
    grid: GridSpec | None = None
    tilt = 0.0
    na = 0.0
    led: LedSource | None = None
    for k, arm in enumerate(scene.arms_at(detector_id)):
        label = " ".join(arm.signature)
        path = arm_path(scene, arm, options)
        if isinstance(path, BridgeRejected):
            rejected.append((label, path.code, path.reason))
            continue
        if src.kind == "led":
            led = scene_led(scene, path)
            na = path.source.na
        twin = accel.straight_path(path, beam_shift_mm(scene) / 2.0) if config.surface_model == "straight" else None
        build_path = path if twin is None else twin.straight
        if grid is None:
            distance = build_path.source.distance_mm if src.kind == "led" else 0.0
            grid, tilt = field_grid(scene, na, distance, n_field, allow=config.allow_tilt_violation)
        model = config.surface_model if config.surface_model in ("ray", "thin") else accel.surface_model_for(path)
        plane = pipeline(build_path, grid, model).input_plane() if src.kind == "led" else None
        fields = None
        coeff = arm_coefficient(scene, arm.path)
        if plane is not None:
            # The plane this arm's build enters on, from the emitter of the path it builds, folded or straight.
            distance = float(build_path.source.distance_mm)
            plane_led = replace(led, distance_mm=distance)
            if accel.EmitterFields.supported(plane, plane_led):
                r0 = _plane_distance(plane, distance)
                same = next((a.fields for a in arms if a.plane == plane and a.fields and a.fields.r0 == r0), None)
                fields = same or accel.EmitterFields(plane, plane_led, na)
            reference_mm = float(arms[0].path.source.distance_mm if arms else path.source.distance_mm)
            coeff = coeff * _source_amplitude(plane, distance, reference_mm)
        arms.append(_ArmPlan(k, label, path, coeff, model, plane, twin, fields))
    _timed(seconds, "plan_paths", start)
    if not arms:
        raise ValueError(f"{scene.name}: every arm was rejected: {rejected}")

    band = Band(src.wl_um, src.fwhm_um)
    det = detector_of(scene, config.det_n)

    # The centre node: its fields set the Nyquist test, D_max, the rule's beam width.
    start = time.perf_counter()
    centre_arms = [_build_arm(arm, grid, led, na, src.wl_um) for arm in arms]
    _timed(seconds, "build", start)

    # OPL_a(σ), Chebyshev, one fit per arm.
    start = time.perf_counter()
    if not band.monochromatic:
        for arm in arms:
            base = arm.path
            arm.opl_fit = accel.opl_fit(lambda s, p=base: 1e3 * chief_opl_mm(p, 1.0 / s), band)
            if not arm.opl_fit.converged:
                _count(warnings, ["opl_chebyshev"])
    _timed(seconds, "trace", start)

    interp = accel.LockedInterpCache()
    centre_at = [
        cmp.evaluate_arm(cmp.Arm(b.field, b.opl_mm, arm.coeff), det, order=config.order, cache=interp)
        for arm, b in zip(arms, centre_arms, strict=True)
    ]

    # Emitter rays: the rule's u and S, and τ for L1′.
    extent = src.emitter_mm or (0.0, 0.0)
    has_extent = src.kind == "led" and max(extent) > 0.0
    rule = EmitterRule(None, None, 0.0)
    if has_extent:
        start = time.perf_counter()
        for arm, built in zip(arms, centre_arms, strict=True):
            arm.rays = accel.EmitterRays(arm.path, built.field_path, built.opl_mm, src.theta_rad)
        coords = {}
        for arm, built in zip(arms, centre_arms, strict=True):
            xi, eta, zeta, _ = cmp.frame_coordinates(built.field.frame, det)
            ref = cmp.reference_path(built.field, xi, eta, zeta)
            arm.tau_basis = (np.asarray(ref.xi), np.asarray(ref.eta))
            coords[arm.index] = _probe_coords(ref.xi, ref.eta)
        intensities = [at.intensity() for at in centre_at]
        w_mm = min(_beam_width(i, det.dx, det.dy) for i in intensities)
        stride = max(1, det.nx // SLOPE_PROBES)
        lit = (
            _lit_mask(intensities[0][::stride, ::stride], intensities[-1][::stride, ::stride])
            if len(intensities) > 1
            else intensities[0][::stride, ::stride] >= LIT_RULE * float(intensities[0].max())
        )
        lam_min = band.lam_min_um if not band.monochromatic else band.center_um
        common_args = (lam_min, w_mm, len(arms) > 1)
        rule_x = _emitter_axis_rule(arms, coords, lit, extent[0], extent[1], 0, *common_args)
        rule_y = _emitter_axis_rule(arms, coords, lit, extent[1], extent[0], 1, *common_args)
        rule = EmitterRule(rule_x, rule_y, w_mm)
        _timed(seconds, "trace", start)

    if config.m is not None:
        mx = 1 if extent[0] == 0.0 else config.m[0]
        my = 1 if extent[1] == 0.0 else config.m[1]
        zero_mutual, untrusted = False, False
    elif has_extent:
        mx, my, zero_mutual, untrusted = accel.axis_counts(rule.rule_x, rule.rule_y, l4="L4" in config.levels)
    else:
        mx, my, zero_mutual, untrusted = 1, 1, False, False
    if has_extent:
        grid_x = emitter_points(extent[0], mx) if extent[0] > 0.0 else np.zeros(1)
        grid_y = emitter_points(extent[1], my) if extent[1] > 0.0 else np.zeros(1)
        gx, gy = np.meshgrid(grid_x, grid_y)
        emitters = np.stack([gx.ravel(), gy.ravel()], axis=1)
        near = np.flatnonzero(np.hypot(emitters[:, 0], emitters[:, 1]) == 0.0)
        center_index = int(near[0]) if near.size else None
        start = time.perf_counter()
        for arm in arms:
            arm.tau = arm.rays.fit(emitters)
        _timed(seconds, "trace", start)
        if "L5" in config.levels:
            start = time.perf_counter()
            walk = beam_shift_mm(scene) / 2.0
            for arm, built in zip(arms, centre_arms, strict=True):
                if arm.twin is None and accel.straight_path(arm.path, walk) is None:
                    raise accel.LevelNotAvailable(f"L5: arm {arm.label} has glass, a ZMX surface or an iris in reach")

                def make(xy: tuple[float, float], arm: _ArmPlan = arm, built: Any = built) -> Field:
                    wl = built.path.source.wl_um
                    return (
                        arm.fields.field(wl, xy)
                        if arm.fields is not None
                        else emitter_input(built.path, arm.plane, led, wl, xy, na)[0]
                    )

                arm.l5 = accel.l5_arm(built, arm.rays, emitters, extent, make, config.l5_j_scale)
            _timed(seconds, "l5_plan", start)
    else:
        emitters, center_index = np.zeros((1, 2)), 0
    if zero_mutual:
        _count(warnings, ["coherence_undersampled"])
    if untrusted:
        _count(warnings, ["emitter_undersampled"])

    # Nyquist over the centre and the emitter's corners (plan line 271).
    nyquist = None
    if len(arms) > 1:
        start = time.perf_counter()
        probes = [[cmp.Arm(b.field, b.opl_mm, arm.coeff) for arm, b in zip(arms, centre_arms, strict=True)]]
        if has_extent:
            for sx in (-0.5, 0.5):
                for sy in (-0.5, 0.5):
                    xy = (sx * extent[0], sy * extent[1])
                    corner = []
                    for arm, b in zip(arms, centre_arms, strict=True):
                        fin = emitter_input(b.path, arm.plane, led, src.wl_um, xy, na)[0]
                        corner.append(cmp.Arm(b.replay(fin), b.opl_mm, arm.coeff))
                    probes.append(corner)
        sigma_max = band.sigma0 if band.monochromatic else band.sigma_hi
        nyquist = cmp.nyquist_check(probes, det, sigma_max_per_um=sigma_max)
        _timed(seconds, "nyquist", start)
        _count(warnings, nyquist.warnings)
        if config.promote and nyquist.promoted_n is not None:
            det = cmp.promote_detector(det, nyquist)
            interp = accel.LockedInterpCache()
            centre_at = [
                cmp.evaluate_arm(cmp.Arm(b.field, b.opl_mm, arm.coeff), det, order=config.order, cache=interp)
                for arm, b in zip(arms, centre_arms, strict=True)
            ]
            if has_extent:
                for arm, built in zip(arms, centre_arms, strict=True):
                    xi, eta, zeta, _ = cmp.frame_coordinates(built.field.frame, det)
                    ref = cmp.reference_path(built.field, xi, eta, zeta)
                    arm.tau_basis = (np.asarray(ref.xi), np.asarray(ref.eta))

    # D_max per pair (plan line 240) and N_σ.
    frames: dict[tuple[int, int], FrameDMax] = {}
    n_rule = 1
    tau_max = 0.0
    if not band.monochromatic:
        sigma_grid = np.linspace(band.sigma_lo, band.sigma_hi, 33)
        for a in range(len(arms)):
            for b in range(a + 1, len(arms)):
                group = arms[a].opl_fit.group(sigma_grid) - arms[b].opl_fit.group(sigma_grid)
                delta = 1e3 * cmp.opd_map(centre_at[a], centre_at[b])
                if has_extent:
                    tau_ab = _tau_extremes(arms[a], arms[b], extent)
                    tau_max = max(tau_max, tau_ab)
                else:
                    tau_ab = 0.0
                low, high = float(delta.min()) - tau_ab, float(delta.max()) + tau_ab
                if config.has_defect("d_max_center"):
                    mid = float(delta[delta.shape[0] // 2, delta.shape[1] // 2])
                    low, high = mid, mid
                frames[(a, b)] = frame_d_max(band, group, low, high, sigma=sigma_grid)
                if config.has_defect("d_max_spread_cap"):
                    capped = min(frames[(a, b)].raw_um, frames[(a, b)].window_um)
                    frames[(a, b)] = replace(frames[(a, b)], d_max_um=capped)
        d_max = max((f.d_max_um for f in frames.values()), default=0.0)
        steps = (band.sigma_hi - band.sigma_lo) * (abs(d_max) + 3.0 * band.delta_fwhm_um)
        n_rule = math.ceil(steps) + 1
        count = math.ceil(steps * config.delta_sigma_div) + 1 if config.n_sigma is None else config.n_sigma
        spectrum = spectrum_nodes(band, n=count)
    else:
        spectrum = SpectralNodes(np.array([band.sigma0]), np.array([1.0]))

    # Nodes and hats; L3's rule on a glass or lens arm (plan line 284).
    lut_rule = None
    l3_off = False
    if "L1" in config.levels and not band.monochromatic:
        n_env = spectrum.n if config.n_env is None else min(config.n_env, spectrum.n)
        if "L3" in config.levels and config.l3_rule and any(o.role == "zmx" for arm in arms for o in arm.path.origin):
            start = time.perf_counter()
            lut_rule = _lut_rule(arms, grid, led, na, band, det, config, centre_at, n_env, spectrum.n)
            _timed(seconds, "lut_rule", start)
            l3_off = lut_rule["decision"] == "direct"
            n_env = spectrum.n if l3_off else min(int(lut_rule["n_env"]), spectrum.n)
        node_sigma = accel.envelope_nodes(band, n_env) if not l3_off else spectrum.sigma
        hats = cmp.hat_weights(spectrum.sigma, spectrum.weight, node_sigma) if not l3_off else np.diag(spectrum.weight)
    else:
        node_sigma = spectrum.sigma
        hats = np.diag(spectrum.weight)

    return JobPlan(
        scene,
        config,
        det,
        grid,
        band,
        led,
        arms,
        rejected,
        tilt,
        na,
        rule,
        (mx, my),
        zero_mutual,
        untrusted,
        emitters,
        center_index,
        spectrum,
        n_rule,
        node_sigma,
        hats,
        frames,
        nyquist,
        seconds,
        warnings,
        interp,
        centre_arms,
        tau_max,
        lut_rule,
        l3_off,
    )


def _lut_rule(
    arms: list[_ArmPlan],
    grid: GridSpec,
    led: LedSource | None,
    na: float,
    band: Band,
    det: cmp.Detector,
    config: JobConfig,
    centre_at: list[cmp.ArmAtDetector],
    n_env: int,
    n_sigma_points: int,
) -> dict[str, Any]:
    """``accel.lut_decision``, worst pair, from two builds at the band's edges (F26). A plane-reference arm has ``n·G``
    free of σ, and the build at each edge says so itself."""
    per_edge = []
    for sigma in (band.sigma_lo, band.sigma_hi):
        cache = accel.LockedInterpCache()
        built = [_build_arm(arm, grid, led, na, 1.0 / sigma) for arm in arms]
        per_edge.append(
            [
                cmp.evaluate_arm(cmp.Arm(b.field, b.opl_mm, arm.coeff), det, order=config.order, cache=cache)
                for arm, b in zip(arms, built, strict=True)
            ]
        )
    out: dict[str, Any] = {"decision": "ok", "n_env": n_env, "excursion_rad": 0.0, "excursion_given_rad": 0.0}
    for a in range(len(arms)):
        for b in range(a + 1, len(arms)):
            lit = _lit_mask(centre_at[a].intensity(), centre_at[b].intensity())
            low = 1e3 * cmp.opd_map(per_edge[0][a], per_edge[0][b])
            high = 1e3 * cmp.opd_map(per_edge[1][a], per_edge[1][b])
            found = accel.lut_decision(band, low, high, lit, n_env, n_sigma_points)
            if found["excursion_given_rad"] >= out["excursion_given_rad"]:
                out = found
    return out


def _probe_coords(xi: Any, eta: Any) -> tuple[F64, F64]:
    xi = np.asarray(xi)
    eta = np.asarray(eta)
    stride = max(1, xi.shape[0] // SLOPE_PROBES)
    return xi[::stride, ::stride], eta[::stride, ::stride]


def _tau_extremes(a: _ArmPlan, b: _ArmPlan, extent: tuple[float, float]) -> float:
    """``max |τ_ab|`` over the emitters' corners and the detector: the emitter term of D_max (plan line 240)."""
    corners = np.array([[sx * extent[0], sy * extent[1]] for sx in (-0.5, 0.5) for sy in (-0.5, 0.5)])
    fit_a, fit_b = a.rays.fit(corners), b.rays.fit(corners)
    worst = 0.0
    for k in range(corners.shape[0]):
        value = accel.tau_values(fit_a.coeffs[k], *a.tau_basis) - accel.tau_values(fit_b.coeffs[k], *b.tau_basis)
        worst = max(worst, float(np.max(np.abs(value))))
    return worst


# --- the sum -------------------------------------------------------------------------------------------------------


def _keep_mask(plan: JobPlan, pair: tuple[int, int], delta_um: F64, tau_ab: F64 | None) -> NDArray[np.bool_] | None:
    """The coherence window of this emitter and pixel (plan line 244)."""
    if plan.band.monochromatic or plan.config.has_defect("no_window"):
        return None
    frame = plan.frames[pair]
    d = delta_um if tau_ab is None else delta_um + tau_ab
    return np.abs(d + frame.d_g_um) <= frame.window_um


def _no_shift_field(plan_arm: _ArmPlan, built: ArmField, xy_index: int, sigma: float) -> Field:
    """The planted ``no_beam_shift``: the on-axis envelope with this emitter's tilt, nothing else moved."""
    f = built.field
    ny, nx = f.u.shape
    x = (np.arange(nx) - nx // 2) * f.dx
    y = (np.arange(ny) - ny // 2) * f.dy
    tau = accel.tau_values(plan_arm.tau.coeffs[xy_index], x[None, :], y[:, None])
    phase = np.exp(-2j * np.pi * sigma * tau).astype(np.complex64)
    return replace(f, u=np.asarray(f.u) * phase)


def _l5_envelopes(plan: JobPlan, built: list[ArmField]) -> list[tuple[accel.ShiftedEnvelope, cmp.ArmAtDetector]]:
    """L5's on-axis data of one node: what each emitter's shift samples, and the ``G`` and coefficient it keeps."""
    out = []
    for arm, b in zip(plan.arms, built, strict=True):
        _, _, _, cos_theta = cmp.frame_coordinates(b.field.frame, plan.det)
        envelope = accel.ShiftedEnvelope(b.field, *arm.tau_basis, math.sqrt(cos_theta))
        at0 = cmp.evaluate_arm(
            cmp.Arm(b.field, b.opl_mm, arm.coeff), plan.det, order=plan.config.order, cache=plan.interp
        )
        out.append((envelope, at0))
    return out


def _emitter_terms(
    plan: JobPlan,
    node: int,
    built: list[ArmField],
    luts: dict[tuple[int, int], tuple[cmp.CarrierFreeLUT, ...]],
    interp: cmp.InterpCache | None,
    index: int,
    l5: list[tuple[accel.ShiftedEnvelope, cmp.ArmAtDetector]] | None = None,
) -> tuple[list[F64], dict[tuple[int, int], NDArray[np.complex128]], dict[str, float], list[str], int]:
    """One emitter at one node: replays, evaluation, the pair terms. Runs on a pool thread, adds to nothing shared."""
    config = plan.config
    seconds: dict[str, float] = {}
    notes: list[str] = []
    sigma_k = float(plan.node_sigma[node])
    xy = (float(plan.emitters[index, 0]), float(plan.emitters[index, 1]))
    at: list[cmp.ArmAtDetector] = []
    replays = 0
    inputs: dict[int, Field] = {}  # arms on the same plane share one emitter field
    for k, (arm, b) in enumerate(zip(plan.arms, built, strict=True)):
        if l5 is not None:
            start = time.perf_counter()
            envelope, at0 = l5[k]
            shift = arm.l5.shift_mm[index]
            at.append(replace(at0, amp=envelope.at(float(shift[0]), float(shift[1]))))
            _timed(seconds, "l5", start)
            continue
        if index == plan.center_index:
            f = b.field
        elif config.has_defect("no_beam_shift"):
            f = _no_shift_field(arm, b, index, sigma_k)
        else:
            start = time.perf_counter()
            wl = b.path.source.wl_um
            if arm.fields is None:
                fin = emitter_input(b.path, arm.plane, plan.led, wl, xy, plan.na)[0]
            else:
                fin = inputs.get(id(arm.fields))
                if fin is None:
                    fin = inputs[id(arm.fields)] = arm.fields.field(wl, xy)
            _timed(seconds, "input", start)
            start = time.perf_counter()
            f = b.replay(fin)
            _timed(seconds, "replay", start)
            notes.extend(code for code, _ in b.cache.replay_warnings())
            replays += 1
        start = time.perf_counter()
        at_arm = cmp.evaluate_arm(cmp.Arm(f, b.opl_mm, arm.coeff), plan.det, order=config.order, cache=interp)
        _timed(seconds, "compose", start)
        notes.extend(at_arm.warnings)
        at.append(at_arm)

    start = time.perf_counter()
    weight_k = float(plan.hats[node].sum())
    intensities = [weight_k * a.intensity() for a in at]
    _timed(seconds, "compose", start)

    terms: dict[tuple[int, int], NDArray[np.complex128]] = {}
    if plan.zero_mutual:
        return intensities, terms, seconds, notes, replays
    for pair in ((i, j) for i in range(len(at)) for j in range(i + 1, len(at))):
        i, j = pair
        tau_ab = None
        has_tau = plan.arms[i].tau is not None and index != plan.center_index
        if has_tau:
            start = time.perf_counter()
            if l5 is None:
                tau_ab = accel.tau_values(plan.arms[i].tau.coeffs[index], *plan.arms[i].tau_basis) - accel.tau_values(
                    plan.arms[j].tau.coeffs[index], *plan.arms[j].tau_basis
                )
            else:
                tau_ab = accel.tilt_values(plan.arms[i].l5.tilt_um[index], *plan.arms[i].tau_basis) - accel.tilt_values(
                    plan.arms[j].l5.tilt_um[index], *plan.arms[j].tau_basis
                )
            _timed(seconds, "trace", start)
        start = time.perf_counter()
        if plan.uses_lut:
            use_tau = tau_ab if "L1p" in config.levels or l5 is not None else None
            term = accel.lut_term(at[i], at[j], luts[pair][node], sigma_k, use_tau, residual_holds_tau=l5 is None)
            name = "lut"
        elif plan.is_l0 or plan.band.monochromatic or plan.l3_off:
            term = weight_k * cmp.pair_mutual(at[i], at[j])
            delta_um = 1e3 * cmp.opd_map(at[i], at[j])
            if l5 is not None and tau_ab is not None:
                term = term * np.exp(-2j * np.pi * sigma_k * tau_ab)
            keep = _keep_mask(plan, pair, delta_um, tau_ab)
            if keep is not None:
                term = np.where(keep, term, 0.0)
            name = "compose"
        else:
            use_tau = tau_ab if "L1p" in config.levels or l5 is not None else None
            term = _direct_l1(plan, node, at[i], at[j], pair, use_tau, sigma_k, residual_holds_tau=l5 is None)
            name = "compose"
        _timed(seconds, name, start)
        terms[pair] = term
    return intensities, terms, seconds, notes, replays


def _direct_l1(
    plan: JobPlan,
    node: int,
    a: cmp.ArmAtDetector,
    b: cmp.ArmAtDetector,
    pair: tuple[int, int],
    tau_ab: F64 | None,
    sigma_k: float,
    *,
    residual_holds_tau: bool = True,
) -> NDArray[np.complex128]:
    """L1 without L3: the node's σ one at a time. The same ``Σ_σ`` as a LUT, kept for the comparison of the two."""
    i, j = pair
    weights = plan.hats[node]
    delta_um = 1e3 * cmp.opd_map(a, b)
    keep = _keep_mask(plan, pair, delta_um, tau_ab)
    if tau_ab is not None:
        delta_um = delta_um + tau_ab
    base = a.amp.astype(np.complex128) * np.conj(b.amp.astype(np.complex128)) * (a.coeff * np.conj(b.coeff))
    if tau_ab is not None and residual_holds_tau:
        base = base * np.exp(2j * np.pi * sigma_k * tau_ab)
    total = np.zeros(delta_um.shape, np.complex128)
    for sigma, w in zip(plan.spectrum.sigma, weights, strict=True):
        if w == 0.0:
            continue
        opl_ab = float(plan.arms[i].opl_fit(sigma) - plan.arms[j].opl_fit(sigma))
        total += w * np.exp(-2j * np.pi * sigma * (delta_um + opl_ab))
    total *= base
    return total if keep is None else np.where(keep, total, 0.0)


def _pair_luts(plan: JobPlan) -> dict[tuple[int, int], tuple[cmp.CarrierFreeLUT, ...]]:
    out = {}
    for (a, b), frame in plan.frames.items():
        opl_ab = plan.arms[a].opl_fit(plan.spectrum.sigma) - plan.arms[b].opl_fit(plan.spectrum.sigma)
        out[(a, b)] = accel.pair_luts(
            plan.spectrum.sigma,
            plan.hats,
            plan.band.sigma0,
            plan.band.delta_fwhm_um,
            -frame.d_g_um - frame.window_um,
            -frame.d_g_um + frame.window_um,
            opl_ab,
            plan.arms[a].coeff * np.conj(plan.arms[b].coeff),
            per_fwhm=plan.config.lut_per_fwhm,
        )
    return out


def run_job(plan: JobPlan) -> FringeResult:
    """The sum for a finished plan. Call ``run_scene`` unless the plan itself is under test."""
    config = plan.config
    det = plan.det
    seconds = plan.seconds
    warnings = plan.warnings
    workers = _worker_count(config)
    interp = plan.interp if "L2" in config.levels else None
    total = cmp.MutualSum(len(plan.arms), det.shape)
    weights = np.full(plan.emitters.shape[0], 1.0 / plan.emitters.shape[0])
    start = time.perf_counter()
    luts = _pair_luts(plan) if plan.uses_lut else {}
    _timed(seconds, "lut", start)
    n_replays = 0
    n_builds = len(plan.arms)
    centre = plan.centre_arms

    def builds_for(node: int) -> list[ArmField]:
        wl = 1.0 / float(plan.node_sigma[node])
        if math.isclose(wl, plan.band.center_um, rel_tol=1e-14):
            return centre
        return [_build_arm(arm, plan.grid, plan.led, plan.na, wl) for arm in plan.arms]

    def merge(result: tuple) -> None:
        nonlocal n_replays
        (weight, intensities, terms, part, notes, replays) = result
        for name, value in part.items():
            seconds[name] = seconds.get(name, 0.0) + value
        _count(warnings, notes)
        total.add_terms(intensities, terms, weight)
        n_replays += replays

    last_print = time.perf_counter()

    def progress(done: int, size: int, what: str) -> None:
        nonlocal last_print
        now = time.perf_counter()
        if now - last_print >= PROGRESS_S:
            print(f"    {plan.scene.name}: {what} {done}/{size}", flush=True)
            last_print = now

    if plan.emitters.shape[0] == 1:

        def node_task(node: int) -> tuple:
            t0 = time.perf_counter()
            built = builds_for(node)
            part: dict[str, float] = {"build": time.perf_counter() - t0}
            intensities, terms, more, notes, replays = _emitter_terms(plan, node, built, luts, interp, 0)
            for name, value in more.items():
                part[name] = part.get(name, 0.0) + value
            return 1.0, intensities, terms, part, notes, replays

        for k, result in enumerate(_run_pool(node_task, list(range(plan.node_sigma.size)), workers)):
            merge(result)
            progress(k + 1, plan.node_sigma.size, "node")
        centre_is_node = bool(np.any(np.isclose(1.0 / plan.node_sigma, plan.band.center_um, rtol=1e-14, atol=0.0)))
        n_builds = (plan.node_sigma.size + (0 if centre_is_node else 1)) * len(plan.arms)
    else:
        for node in range(plan.node_sigma.size):
            start = time.perf_counter()
            built = builds_for(node)
            _timed(seconds, "build", start)
            if built is not centre:
                n_builds += len(plan.arms)

            l5 = None
            if "L5" in config.levels:
                start = time.perf_counter()
                l5 = _l5_envelopes(plan, built)
                _timed(seconds, "l5", start)

            def task(index: int, node: int = node, built: list[ArmField] = built, l5: Any = l5) -> tuple:
                intensities, terms, part, notes, replays = _emitter_terms(plan, node, built, luts, interp, index, l5)
                return float(weights[index]), intensities, terms, part, notes, replays

            for k, result in enumerate(_run_pool(task, list(range(plan.emitters.shape[0])), workers)):
                merge(result)
                progress(k + 1, plan.emitters.shape[0], f"node {node + 1}/{plan.node_sigma.size}, emitter")

    defects: list[str] = []
    if plan.field_tilt_rad > INPUT_TILT_LIMIT:
        defects.append(f"field tilt rule broken: k·α_max·dx = {plan.field_tilt_rad:.3f} rad")
    if warnings.get("nyquist"):
        defects.append(f"nyquist: {warnings['nyquist']} replay(s)")
    if plan.nyquist is not None and not plan.nyquist.ok and not (config.promote and plan.nyquist.promoted_n):
        defects.append(f"fringe sampling: {plan.nyquist.px_per_fringe:.2f} px/fringe")
    tau_res = max((a.tau.residual_um for a in plan.arms if a.tau is not None), default=0.0)
    d_max = {
        f"{a},{b}": {
            "d_max_um": f.d_max_um,
            "raw_um": f.raw_um,
            "d_g_um": f.d_g_um,
            "d_spread_um": f.d_spread_um,
            "window_um": f.window_um,
        }
        for (a, b), f in plan.frames.items()
    }
    return FringeResult(
        tuple(total.arm_intensity),
        dict(total.mutual),
        det,
        config,
        plan.spectrum.n,
        plan.n_sigma_rule,
        int(plan.node_sigma.size),
        plan.m,
        plan.rule,
        d_max,
        plan.field_tilt_rad,
        float(plan.centre_arms[0].input[0].dx) if plan.centre_arms[0].input else float("nan"),
        n_replays,
        n_builds,
        seconds,
        warnings,
        tuple(defects),
        tuple(plan.rejected),
        plan.zero_mutual,
        plan.intensity_untrusted,
        plan.interp.hits,
        plan.interp.misses,
        tau_res,
        plan.lut_rule,
    )


def l5_validity(plan: JobPlan, fractions: Iterable[float]) -> list[dict[str, Any]]:
    """Where L5 stops holding: at ``fractions`` of the emitter's half size along x, y and the diagonal (1 is the scene's
    edge, more is outside its range), the replayed ``amp·e^{...}`` of each arm against the shifted envelope and its
    tilt, complex rel L2 on the arm's lit pixels (the replay's ``I ≥ 1e-3`` of its peak). Each row says what is near its
    limit there: ``tilt_rad`` against π/2, ``margin_w`` from the walked beam to the field window's edge, in w (F36: 2.5;
    p0-e1b: a beam off its chief needs 1.5). ``plan`` needs L5 in its levels; the centre wavelength is measured."""
    extent = plan.scene.source.emitter_mm or (0.0, 0.0)
    built = plan.centre_arms
    sigma = 1.0 / plan.band.center_um
    envelopes = _l5_envelopes(plan, built)
    w_mm = plan.rule.w_detector_mm
    rows: list[dict[str, Any]] = []
    for fraction in fractions:
        for name, sx, sy in (("x", 1.0, 0.0), ("y", 0.0, 1.0), ("xy", 1.0, 1.0)):
            xy = (0.5 * fraction * sx * extent[0], 0.5 * fraction * sy * extent[1])
            if xy == (0.0, 0.0):
                continue
            errors, tilts, margins, notes = [], [], [], []
            for k, (arm, b) in enumerate(zip(plan.arms, built, strict=True)):
                wl = b.path.source.wl_um
                fin = (
                    arm.fields.field(wl, xy)
                    if arm.fields is not None
                    else emitter_input(b.path, arm.plane, plan.led, wl, xy, plan.na)[0]
                )
                replayed = cmp.evaluate_arm(
                    cmp.Arm(b.replay(fin), b.opl_mm, arm.coeff), plan.det, order=plan.config.order, cache=plan.interp
                )
                notes.extend(code for code, _ in b.cache.replay_warnings())
                point = np.array([xy])
                hit, slopes, opl = arm.rays.beam(point)
                n = b.field.n
                tilt = np.array(
                    [
                        1e3 * (opl[0] - arm.rays.opl_mm - n * float(slopes[0] @ hit[0])),
                        1e3 * n * slopes[0, 0],
                        1e3 * n * slopes[0, 1],
                    ]
                )
                shift = arm.l5.j @ np.asarray(xy)
                envelope, _ = envelopes[k]
                tau = accel.tilt_values(tilt, *arm.tau_basis)
                mine = envelope.at(float(shift[0]), float(shift[1])) * np.exp(-2j * np.pi * sigma * tau)
                truth = np.asarray(replayed.amp, np.complex128)
                lit = np.abs(truth) ** 2 >= 1e-3 * float(np.max(np.abs(truth) ** 2))
                errors.append(float(np.linalg.norm((mine - truth)[lit]) / np.linalg.norm(truth[lit])))
                tilts.append(2.0 * math.pi * sigma * 1e3 * float(np.max(np.abs(slopes))) * b.field.dx)
                half = 0.5 * b.field.u.shape[1] * b.field.dx
                margins.append((half - float(np.max(np.abs(shift)))) / w_mm if w_mm > 0.0 else math.inf)
            rows.append(
                {
                    "fraction": fraction,
                    "axis": name,
                    "xy_mm": list(xy),
                    "rel_l2": max(errors),
                    "tilt_rad": max(tilts),
                    "margin_w": min(margins),
                    "nyquist": "nyquist" in notes,
                    "in_scene": fraction <= 1.0,
                }
            )
    return rows


def run_scene(scene: Scene, config: JobConfig) -> FringeResult:
    """Plan and sum one frame; ``seconds["total"]`` is the wall clock of both."""
    start = time.perf_counter()
    plan = plan_job(scene, config)
    result = run_job(plan)
    result.seconds["total"] = time.perf_counter() - start
    return result


__all__ = [
    "ALL_LEVELS",
    "DEFECTS",
    "EmitterRule",
    "FringeResult",
    "GridRuleViolation",
    "JobConfig",
    "JobPlan",
    "arm_coefficient",
    "detector_of",
    "field_grid",
    "l5_validity",
    "plan_job",
    "run_job",
    "run_scene",
]
