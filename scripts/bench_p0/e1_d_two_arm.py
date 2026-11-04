"""E1d: two arms summed at the detector on real ``WavePipeline`` fields (plan row at line 400, §6.1, §6.2 lines 641-645,
§7 lines 750-753, §3.3 lines 205-235; lane sheet row p0-e1d).

Re-run from a clean checkout, no other input: ``uv run python scripts/bench_p0/e1_d_two_arm.py``. It writes
``results/E1d.json`` and ``results/E1d.detail.json``. ``OPTRAY_BENCH_QUICK=1`` is a smoke test: one angle per scene and
the controls that need no scan. Checkpoints are keyed by a hash of this script and the prototypes it runs, so a changed
file recomputes; ``--fresh`` clears them.

The row: S-Mich-L and S-MZ-L at α ∈ {0.1, 0.5, 1, 2} mrad, with the arms' fields from ``run_arm`` (``input_field``, Gouy
kept, F5), summed by ``compose`` on §7's detector grid. Limits, never relaxed: spacing ±0.5 %, V ±1 %, λ/4 phase ≤ 0.02
rad. α = 0.25 (§7's own row) and D2 of S-MZ-L run under the same limits.

The references share no code with the pipeline, ``compose`` or the estimators:

- ``unfold``: the arm's chief ray from the scene's numbers, planes and reflections only.
- ``reference``: closed-form Gaussian beams on the detector's points, ``U = (q0/q)·exp(−ik(z + r²/2q))``,
  ``q = z + i·zR``.
  D18 rev2's signs: the on-axis phase is +atan(z/zR) and a longer path is a smaller phase.
- Spacing limit: §6.1's plane-wave formula ``Λ = λ/|sin θ₁ − sin θ₂|`` from the unfolded directions. The measured
  spacing is 0.0114 % above it at α = 1 mrad because the two beams have the same curvature R about centres 0.3 mm apart;
  the Gaussian reference holds that term and ``spacing_vs_gaussian_pct`` is the comparison without it.
- V limit: §6.2's local value from analytic Gaussians, because the tilted arm's beam walks (0.6 mm at α = 2): V = 1 only
  where the beams are equally bright. V against a flat 1 is a negative control, not the reference.

Estimators, each with its own planted defect in ``negative_controls``:

- spacing: ``fft_peak`` with and without the background, ``phase_fit`` on the map (the row's added estimator),
  ``linear_phase_fit`` on ``mutual``;
- V: ``demodulate`` per pixel and as an area, with and without the background, ``mutual`` per pixel, ``four_step``;
- phase: the phase of ``mutual``, ``demodulate``, ``phase_fit``, ``fft_peak``, ``four_step``.

``demodulate`` blurs the local V map by σ = 1/(2π·relative_width·f): 0.8 Λ at its default 0.2. The walk grows with α as
the blur shrinks, so at w0 = 2 mm the bias is near 0.5 % from α = 0.5 up. ``v_demod_same_filter_pct`` applies the same
filter to the analytic map, which leaves the fields' own error, and ``v_demod_wide_pct`` is the filter at 0.4, allowed
once the background is removed. The AC-32 splitters steepen V(y), so the default filter is further off there, past this
row's limit. Those variants are not this row's: ``group_criteria(gate_default_filter=False)`` holds them to the wide
filter and to what does not depend on the filter (the area, ``mutual``, the 4-step, the same-filter comparison), and the
default filter's numbers go in ``notes_ko``.

What the row cannot see on its own, measured because rule 5 of the preamble asks every measurement to be able to fail:

- Both arms of the row have one length, so the Gouy phases cancel exactly. ``measure_unequal`` lengthens one arm by 200
  mm at w0 = 0.2, 0.5, 2 mm, where the true Gouy difference is up to 0.21 rad, and sets the F5 routes against it.
- Row V is 1 at the beam centre for any amplitude bug that hits both arms alike. S-MZ-L's AC-32 splitters (R₁, R₂) make
  it 0.8, or 0.591 and 0.965 at the two outputs for (0.8, 0.3).
- The splitter's ``r = i√R`` does not change a Michelson or D1. ``measure_complement`` needs it: D1 and D2 are
  complementary, ``I_D1(u, v) + I_D2(u, −v) = ΣI_arm``, pixel by pixel.
- ``measure_few_fringes``: the estimators from 1.26 fringes (w0 = 2 mm at α = 0.1) up, where the row's ``w0 = max(2 mm,
  2.53Λ)`` keeps the row from going.
- ``measure_grids``: field 128², 256², 512² and detector grids around the row's.
- ``measure_rule6``: M1's radius is exactly 5 w, so bridge rule 6 adds an iris on every tilted Michelson of the row
  (scene gap G01). The same field without it.
- ``measure_f4``: F4's spacing errors come from a spectrum peak read without interpolation, a bin of the padded FFT.

Not checked: Fresnel on (the scenes are Fresnel off), M² ≠ 1, a tilted detector or angles large enough to tell
``λ/sin θ`` from ``λ/(2 sin(θ/2))`` (F12: 1.5 % at 20°, 2e-6 here), lenses in the arms (E1e, E1f), broadband (E2), parts
in general poses (the bridge's own tests).
"""

from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import common
import numpy as np
from numpy.typing import NDArray
from proto.bridge import (
    ArmField,
    BenchOptions,
    BenchSource,
    BridgeRejected,
    IdealLens,
    build_path_system,
    chief_opl_mm,
    frame_at,
    pipeline,
    run_arm,
)
from proto.bridge import Detector as PathDetector
from proto.compose import Arm as ComposeArm
from proto.compose import Composition, compose, evaluate_arm, nyquist_check
from proto.compose import Detector as ComposeDetector
from proto.metrics import (
    MIN_PHASE_FIT_FRINGES,
    FringeEstimate,
    FringeNotFound,
    demodulate,
    fft_peak,
    four_step,
    fringe_period,
    linear_phase_fit,
    phase_fit,
    rel_l2,
    v_map_from_mutual,
)
from proto.scene_path import arm_path

from optray.contracts.optics_types import Frame
from optray.contracts.source_imaging_types import LaserSource
from optray.contracts.wave_types import Field, GridSpec
from tests.data.bench_scenes import HENE_UM, Arm, Part, Scene, s_mich_l, s_mz_l

EXP = "E1d"
SPACING_LIMIT_PCT = 0.5  # plan 400
V_LIMIT_PCT = 1.0  # plan 400
PHASE_LIMIT_RAD = 0.02  # plan 400
CHIEF_LIMIT_MM = 1e-9  # compose's frame check, plan E1a's OPL limit
CHIEF_DIRECTION_LIMIT = 1e-9  # plan E1g's
RULE6_LIMIT = 1e-6  # plan E1a's complex rel L2
F4_ALPHAS = (0.5, 1.0, 2.0)  # plan's F4
F4_PAD = 4
LIT_FRAC = 0.1  # pixels with I1 + I2 at or above this × the map's peak; compare_v_pixels' default
WIDE_FILTER = 0.4  # demodulate's σ/|f| once the background is removed, as phase_fit has it; the default is 0.2

ROW_ALPHAS = (0.1, 0.5, 1.0, 2.0)  # plan 400
TABLE_ALPHA = 0.25  # §7's own row between them
DETECTORS = {"mich": ("D",), "mz": ("D1", "D2")}
SPLITTER_VARIANTS = ((0.8, 0.5), (0.8, 0.3))  # AC-32's, and one with all three V values apart
FEW_FRINGE_ALPHAS = (0.1, 0.125, 0.15, 0.2, 0.25)  # on w0 = 2 mm: 1.26 to 3.16 fringes across 2w
UNEQUAL = ((0.2, 200.0), (0.5, 200.0), (2.0, 200.0))  # (w0 mm, extra path of the M2 arm mm)
STEP_OPD_UM = HENE_UM / 4.0

UM_TO_MM = 1e-3
WL_MM = HENE_UM * UM_TO_MM
K_PER_MM = 2.0 * math.pi / WL_MM

# How a mirror moves to lengthen its arm: (direction, path gained per mm moved). Each is checked by ``unfold``.
MOVES = {
    "M1": ((0.0, 1.0, 0.0), 2.0),
    "M2": ((0.0, 0.0, 1.0), 2.0),
    "M_A": ((1.0, 0.0, 0.0), 1.0),
    "M_B": ((0.0, 1.0, 0.0), 1.0),
}

F64 = NDArray[np.float64]
C128 = NDArray[np.complex128]


# --- scenes ----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    kind: str  # "mich" | "mz"
    alpha_mrad: float
    detector: str
    r1: float = 0.5
    r2: float = 0.5

    @property
    def label(self) -> str:
        splitters = "" if (self.r1, self.r2) == (0.5, 0.5) else f" R={self.r1:g},{self.r2:g}"
        name = "S-Mich-L" if self.kind == "mich" else "S-MZ-L"
        return f"{name} α={self.alpha_mrad:g} {self.detector}{splitters}"

    def key(self) -> dict[str, Any]:
        return {"kind": self.kind, "alpha": self.alpha_mrad, "det": self.detector, "r1": self.r1, "r2": self.r2}


def scene_of(case: Case) -> Scene:
    return s_mich_l(case.alpha_mrad) if case.kind == "mich" else s_mz_l(case.alpha_mrad, case.r1, case.r2)


def with_part(scene: Scene, part_id: str, **changes: Any) -> Scene:
    """``scene`` with one part changed; everything else, the reference included, follows from the data."""
    return replace(scene, parts=tuple(replace(p, **changes) if p.id == part_id else p for p in scene.parts))


def moved(part: Part, direction: tuple[float, float, float], distance_mm: float) -> tuple[float, float, float]:
    return tuple(float(p + distance_mm * d) for p, d in zip(part.position, direction, strict=True))


def arm_mirror(arm: Arm) -> str:
    """The arm's one real mirror in S-Mich and S-MZ."""
    return next(t.partition(":")[0] for t in arm.path if t.partition(":")[0] in MOVES)


def lengthened(scene: Scene, arm: Arm, opd_mm: float) -> Scene:
    """``scene`` with the mirror of ``arm`` moved so that its path grows by ``opd_mm``; ``unfold`` has it exactly."""
    mirror = arm_mirror(arm)
    direction, gain = MOVES[mirror]
    return with_part(scene, mirror, position=moved(scene.part(mirror), direction, opd_mm / gain))


def michelson_normal(alpha_mrad: float) -> tuple[float, float, float]:
    """M1's normal at tilt α about +x, the scene module's rule: (0, −1, 0) rotated by α."""
    a = alpha_mrad * 1e-3
    return (0.0, -math.cos(a), -math.sin(a))


def tilted_michelson(alpha_mrad: float, w0_mm: float = 2.0, m2_extra_path_mm: float = 0.0) -> Scene:
    """S-Mich-L's 512², ±6 mm row at any tilt and w0, the M2 arm longer by ``m2_extra_path_mm``: outside §7's table."""
    base = s_mich_l(1.0)
    scene = replace(with_part(base, "M1", normal=michelson_normal(alpha_mrad)), source=replace(base.source, w_mm=w0_mm))
    return lengthened(scene, scene.arms[1], m2_extra_path_mm) if m2_extra_path_mm else scene


def arm_coefficient(scene: Scene, arm: Arm, *, r_phase: bool = True) -> complex:
    """``c_a``: an ideal splitter is ``r = i√R``, ``t = √T`` (plan line 221). ``r_phase=False`` is a planted defect."""
    c = 1.0 + 0.0j
    for token in arm.path[:-1]:
        part_id, _, event = token.partition(":")
        part = scene.part(part_id)
        if part.kind == "splitter":
            ratio = part.params["R"]
            c *= (1j if r_phase else 1.0) * math.sqrt(ratio) if event == "R" else math.sqrt(1.0 - ratio)
    return c


def _as_frame(matrix: F64) -> Frame:
    return Frame(tuple(tuple(float(v) for v in row) for row in matrix))


def compose_detector(scene: Scene, det_id: str, n_px: int | None = None) -> ComposeDetector:
    sd = next(d for d in scene.detectors if d.id == det_id)
    n = sd.n_px if n_px is None else n_px
    pitch = 2.0 * sd.half_width_mm / n
    return ComposeDetector(_as_frame(frame_at(sd.position, sd.normal, sd.u_axis)), n, n, pitch, pitch)


# --- the independent reference ---------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Chief:
    hit: F64
    direction: F64
    opl_mm: float


def _unit(v) -> F64:
    a = np.asarray(v, dtype=np.float64)
    return a / np.linalg.norm(a)


def unfold(scene: Scene, arm: Arm) -> Chief:
    """The arm's chief from the waist to the detector: plain planes and reflections, nothing from the bridge."""
    here = np.asarray(scene.source.position, dtype=np.float64)
    heading = _unit(scene.source.direction)
    opl = 0.0
    for token in arm.path[:-1]:
        part_id, _, event = token.partition(":")
        if event != "R":
            continue  # a transmitted event of an ideal splitter does not turn the ray
        part = scene.part(part_id)
        normal = _unit(part.normal)
        t = float((np.asarray(part.position, dtype=np.float64) - here) @ normal) / float(heading @ normal)
        here, opl = here + t * heading, opl + t
        heading = heading - 2.0 * float(heading @ normal) * normal
    sd = next(d for d in scene.detectors if d.id == arm.detector)
    normal = _unit(sd.normal)
    t = float((np.asarray(sd.position, dtype=np.float64) - here) @ normal) / float(heading @ normal)
    return Chief(here + t * heading, heading, opl + t)


@dataclass(frozen=True, eq=False)
class Reference:
    """Closed-form arms on the detector's points; ``mutual`` is ``U_a·U_b*`` as ``compose`` defines it."""

    ia: F64
    ib: F64
    mutual: C128
    chiefs: tuple[Chief, Chief]
    plane_wave_period_um: float

    @property
    def background(self) -> F64:
        return self.ia + self.ib

    @property
    def intensity(self) -> F64:
        return self.ia + self.ib + 2.0 * self.mutual.real

    @property
    def v_map(self) -> F64:
        return 2.0 * np.sqrt(self.ia * self.ib) / np.where(self.background > 0.0, self.background, np.inf)


def _gaussian(chief: Chief, w0_mm: float, det: ComposeDetector, z_in_mm: float) -> tuple[F64, F64, F64]:
    """(amplitude, ``z + r²/2R``, Gouy phase) of TEM00 at the detector's points, peak 1 on the input plane ``z_in``."""
    frame = np.asarray(det.frame.matrix, dtype=np.float64)
    x, y = det.axes_xy()
    rel = (frame[:3, 3] - chief.hit)[None, None, :]
    rel = rel + x[None, :, None] * frame[:3, 0][None, None, :] + y[:, None, None] * frame[:3, 1][None, None, :]
    zeta = rel @ chief.direction
    r2 = np.sum(rel * rel, axis=-1) - zeta * zeta
    z = chief.opl_mm + zeta
    z_r = math.pi * w0_mm * w0_mm / WL_MM
    # |q0/q|² = zR²/(z² + zR²), and w² = w0²·(z² + zR²)/zR²
    on_axis = z_r / np.sqrt(z * z + z_r * z_r)
    norm = z_r / math.hypot(z_in_mm, z_r)
    obliquity = math.sqrt(abs(float(chief.direction @ frame[:3, 2])))
    amp = obliquity * on_axis / norm * np.exp(-r2 * on_axis * on_axis / (w0_mm * w0_mm))
    path = z + 0.5 * r2 * z / (z * z + z_r * z_r)
    return amp, path, np.arctan(z / z_r)


def plane_wave_period_um(a: Chief, b: Chief, det: ComposeDetector) -> float:
    """§6.1's general formula, in vector form: the difference of the directions' components in the detector plane."""
    frame = np.asarray(det.frame.matrix, dtype=np.float64)
    diff = a.direction - b.direction
    across = math.hypot(float(diff @ frame[:3, 0]), float(diff @ frame[:3, 1]))
    return HENE_UM / across if across > 0.0 else math.inf


def reference(scene: Scene, det_id: str, det: ComposeDetector, z_in_mm: float) -> Reference:
    arms = scene.arms_at(det_id)
    chiefs = tuple(unfold(scene, arm) for arm in arms)
    coeffs = [arm_coefficient(scene, arm) for arm in arms]
    parts = [_gaussian(chief, scene.source.w_mm, det, z_in_mm) for chief in chiefs]
    (amp_a, path_a, gouy_a), (amp_b, path_b, gouy_b) = parts
    mutual = coeffs[0] * np.conj(coeffs[1]) * amp_a * amp_b * np.exp(1j * (gouy_a - gouy_b))
    mutual = mutual * np.exp(-1j * K_PER_MM * (path_a - path_b))
    ia, ib = abs(coeffs[0]) ** 2 * amp_a * amp_a, abs(coeffs[1]) ** 2 * amp_b * amp_b
    return Reference(ia, ib, mutual, chiefs, plane_wave_period_um(chiefs[0], chiefs[1], det))


# --- one sum ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Planted:
    """Defects a control plants in the real run; the reference does not know them."""

    coeff_scale: tuple[float, float] = (1.0, 1.0)
    opl_shift_mm: tuple[float, float] = (0.0, 0.0)
    route: tuple[str, str] = ("input", "input")  # "analysis": the pipeline's source leg, without ``input_field`` (F5)
    r_phase: bool = True
    no_walk: bool = False  # arm a's field stays on the detector's centre: "no beam shift"


@dataclass(frozen=True, eq=False)
class BuiltArm:
    field: Field
    opl_mm: float
    z_in_mm: float
    gap_mm: float
    warnings: tuple[str, ...]
    apertures: tuple[str, ...] = ()  # parts where bridge rule 6 added an aperture


@dataclass(frozen=True, eq=False)
class Sum:
    scene: Scene
    det_id: str
    det: ComposeDetector
    arms: tuple[BuiltArm, BuiltArm]
    comp: Composition
    ref: Reference

    @property
    def background(self) -> F64:
        return self.comp.arm_intensity[0] + self.comp.arm_intensity[1]

    @property
    def mutual(self) -> C128:
        return self.comp.mutual[(0, 1)]

    @property
    def lit(self) -> NDArray[np.bool_]:
        bg = self.background
        return bg >= LIT_FRAC * float(bg.max())


def build_arm(scene: Scene, arm: Arm, n_field: int, route: str = "input") -> BuiltArm:
    path = arm_path(scene, arm)
    if isinstance(path, BridgeRejected):
        raise RuntimeError(f"{scene.name}: {path.code}: {path.reason}")
    grid = GridSpec(n=n_field, preview_n=n_field, n_max=n_field)
    z_in = pipeline(path, grid).input_plane(False).s_mm - path.source.waist_s_mm
    if route == "analysis":
        cache = pipeline(path, grid).build_cache()
        end = cache.s_range()[1]
        field = path.field_in_bench(cache.at(end))
        codes = tuple(w[0] for w in cache.warnings_at(end))
        return BuiltArm(field, chief_opl_mm(path), z_in, 0.0, codes)
    built: ArmField | BridgeRejected = run_arm(path, grid)
    if isinstance(built, BridgeRejected):
        raise RuntimeError(f"{scene.name}: {built.code}: {built.reason}")
    codes = tuple(w[0] for w in built.warnings)
    added = tuple(row.part for row in path.extents if row.added)
    return BuiltArm(built.field, built.opl_mm, z_in, built.chief_gap_mm, codes, added)


def _on_detector_centre(field: Field, det: ComposeDetector) -> Field:
    matrix = np.array(field.frame.matrix, dtype=np.float64)
    matrix[:3, 3] = np.asarray(det.frame.matrix, dtype=np.float64)[:3, 3]
    return replace(field, frame=_as_frame(matrix))


def sum_arms(
    scene: Scene,
    det_id: str,
    *,
    planted: Planted = Planted(),  # noqa: B008 - frozen
    n_field: int | None = None,
    n_det: int | None = None,
    reference_scene: Scene | None = None,
    keep_b: BuiltArm | None = None,
) -> Sum:
    """The two arms of ``scene`` at ``det_id``. ``reference_scene`` is what the reference believes when a control has
    moved a part; ``keep_b`` reuses an arm whose geometry did not change."""
    arms = scene.arms_at(det_id)
    n = scene.field_n if n_field is None else n_field
    a = build_arm(scene, arms[0], n, planted.route[0])
    b = keep_b if keep_b is not None else build_arm(scene, arms[1], n, planted.route[1])
    det = compose_detector(scene, det_id, n_det)
    composed = []
    for k, (built, arm) in enumerate(((a, arms[0]), (b, arms[1]))):
        coeff = planted.coeff_scale[k] * arm_coefficient(scene, arm, r_phase=planted.r_phase)
        field = _on_detector_centre(built.field, det) if planted.no_walk and k == 0 else built.field
        composed.append(ComposeArm(field, built.opl_mm + planted.opl_shift_mm[k], coeff))
    comp = compose(composed, det)
    ref = reference(scene if reference_scene is None else reference_scene, det_id, det, a.z_in_mm)
    return Sum(scene, det_id, det, (a, b), comp, ref)


# --- measures --------------------------------------------------------------------------------------------------------


def _wrap(angle: float) -> float:
    return float(math.remainder(angle, 2.0 * math.pi))


def phase_stats(values: C128, ref: C128, lit: NDArray[np.bool_]) -> dict[str, float]:
    """Piston, rms about it and the largest error of the phase of ``values`` against ``ref`` over ``lit``."""
    error = np.angle(values * np.conj(ref))[lit]
    weight = np.abs(ref)[lit]
    piston = float(np.angle(np.sum(weight * np.exp(1j * error))))
    rest = np.angle(np.exp(1j * (error - piston)))
    rms = math.sqrt(float(np.sum(weight * rest * rest) / np.sum(weight)))
    return {"piston_rad": piston, "rms_rad": rms, "max_rad": float(np.abs(error).max())}


def v_error_pct(v: F64, v_ref: F64, lit: NDArray[np.bool_]) -> float:
    """The largest ``|V − V_ref|/V_ref`` over ``lit``, in percent."""
    return float(100.0 * np.max(np.abs(v[lit] - v_ref[lit]) / v_ref[lit]))


def _try_estimate(estimator, *args, **kwargs) -> FringeEstimate | None:
    """An estimator that finds no fringe says so; the row must not read a number into that."""
    try:
        return estimator(*args, **kwargs)
    except FringeNotFound:
        return None


def _pct(period_um: float, reference_um: float) -> float:
    return 100.0 * (period_um / reference_um - 1.0)


def spacing_of(s: Sum) -> dict[str, Any]:
    d, intensity, bg = s.det, s.comp.intensity, s.background
    expected = s.ref.plane_wave_period_um
    with_bg = fft_peak(intensity, d.dx, d.dy, bg)
    raw = _try_estimate(fft_peak, intensity, d.dx, d.dy)
    fit = phase_fit(intensity, d.dx, d.dy, bg)
    chooser = fringe_period(intensity, d.dx, d.dy, bg)
    plane = linear_phase_fit(s.mutual, d.dx, d.dy)
    plane_um = 1e3 / math.hypot(plane.fx_per_mm, plane.fy_per_mm)
    ref_plane = linear_phase_fit(s.ref.mutual, d.dx, d.dy)
    gauss_um = 1e3 / math.hypot(ref_plane.fx_per_mm, ref_plane.fy_per_mm)
    return {
        "period_plane_wave_um": expected,
        "period_gaussian_um": gauss_um,
        "n_fringes": with_bg.n_fringes,
        "px_per_fringe": with_bg.px_per_fringe,
        "fft_warnings": list(with_bg.warnings),
        "chooser_method": chooser.method,
        "fit_warnings": list(fit.warnings),
        "fft_um": with_bg.period_um,
        "fft_pct": _pct(with_bg.period_um, expected),
        "fft_raw_pct": None if raw is None else _pct(raw.period_um, expected),
        "phase_fit_pct": _pct(fit.period_um, expected),
        "chooser_pct": _pct(chooser.period_um, expected),
        "mutual_fit_pct": _pct(plane_um, expected),
        "mutual_fit_rms_rad": plane.rms_rad,
        "spacing_vs_gaussian_pct": _pct(plane_um, gauss_um),
    }


def _carrier(s: Sum) -> FringeEstimate:
    return fft_peak(s.comp.intensity, s.det.dx, s.det.dy, s.background)


def _sign_against_reference(estimate: FringeEstimate, ref_mutual: C128, det: ComposeDetector) -> float:
    """An intensity map cannot tell ``f`` from ``−f``: the sign that puts the estimate's phase on the reference's."""
    plane = linear_phase_fit(ref_mutual, det.dx, det.dy)
    dot = estimate.fx_per_mm * plane.fx_per_mm + estimate.fy_per_mm * plane.fy_per_mm
    return 1.0 if dot >= 0.0 else -1.0


def visibility_of(s: Sum) -> dict[str, Any]:
    d, intensity, bg, lit = s.det, s.comp.intensity, s.background, s.lit
    v_ref = s.ref.v_map
    carrier = _carrier(s)
    f = (carrier.fx_per_mm, carrier.fy_per_mm)
    dem = demodulate(intensity, d.dx, d.dy, f, bg)
    dem_wide = demodulate(intensity, d.dx, d.dy, f, bg, relative_width=WIDE_FILTER)
    dem_raw = demodulate(intensity, d.dx, d.dy, f)
    dem_ref = demodulate(s.ref.intensity, d.dx, d.dy, f, s.ref.background)
    ref_area = 2.0 * float(np.sum(np.abs(s.ref.mutual) * s.ref.background)) / float(np.sum(s.ref.background**2))
    area = dem.area_visibility(bg)
    v_mutual_map = v_map_from_mutual(s.mutual, *s.comp.arm_intensity)
    powers = [abs(arm_coefficient(s.scene, arm)) ** 2 for arm in s.scene.arms_at(s.det_id)]
    nominal = 2.0 * math.sqrt(powers[0] * powers[1]) / (powers[0] + powers[1])
    return {
        "v_nominal": nominal,
        "v_area_vs_nominal_pct": 100.0 * (area / nominal - 1.0),
        "v_ref_lit_min": float(v_ref[lit].min()),
        "v_ref_lit_max": float(v_ref[lit].max()),
        "v_ref_area": ref_area,
        "v_area": area,
        "v_area_pct": 100.0 * abs(area / ref_area - 1.0),
        "v_demod_pct": v_error_pct(dem.v_map, v_ref, lit),
        "v_demod_wide_pct": v_error_pct(dem_wide.v_map, v_ref, lit),
        "v_demod_raw_pct": v_error_pct(dem_raw.v_map, v_ref, lit),
        "v_demod_same_filter_pct": v_error_pct(dem.v_map, dem_ref.v_map, lit),
        "v_mutual_pct": v_error_pct(v_mutual_map, v_ref, lit),
        "v_flat_one_pct": v_error_pct(v_mutual_map, np.ones_like(v_ref), lit),
    }


def phase_of(s: Sum) -> dict[str, float]:
    """The phase between the arms on the lit pixels against the reference, with the estimators' absolute phase."""
    d, intensity, bg = s.det, s.comp.intensity, s.background
    stats = phase_stats(s.mutual, s.ref.mutual, s.lit)
    fit = phase_fit(intensity, d.dx, d.dy, bg)
    sign = _sign_against_reference(fit, s.ref.mutual, d)
    ny, nx = intensity.shape
    at_centre = float(np.angle(s.ref.mutual[ny // 2, nx // 2]))
    return {
        "map_piston_rad": stats["piston_rad"],
        "map_rms_rad": stats["rms_rad"],
        "map_max_rad": stats["max_rad"],
        "fit_absolute_rad": _wrap(sign * fit.phase_rad - at_centre),
        "intensity_rel_l2": rel_l2(intensity, s.ref.intensity),
    }


def quarter_wave(s0: Sum, s1: Sum) -> dict[str, Any]:
    """Arm a lengthened by λ/4 (``s1``) against ``s0``: the change of the phase between the arms, read four ways,
    against the reference's own change. The step is a moved mirror, so the expected value is not simply −π/2."""
    d = s0.det
    lit = s0.lit & s1.lit
    expected_map = s1.ref.mutual * np.conj(s0.ref.mutual)
    expected = float(np.angle(np.sum(expected_map[lit])))
    measured = s1.mutual * np.conj(s0.mutual)
    stats = phase_stats(measured, expected_map, lit)
    f0 = _carrier(s0)
    sign = _sign_against_reference(f0, s0.ref.mutual, d)
    f = (f0.fx_per_mm, f0.fy_per_mm)
    c0 = demodulate(s0.comp.intensity, d.dx, d.dy, f, s0.background).c
    c1 = demodulate(s1.comp.intensity, d.dx, d.dy, f, s1.background).c
    dem = float(np.angle(np.sum((c1 * np.conj(c0))[lit])))
    fit0 = phase_fit(s0.comp.intensity, d.dx, d.dy, s0.background)
    fit1 = phase_fit(s1.comp.intensity, d.dx, d.dy, s1.background)
    fft1 = _carrier(s1)
    return {
        "expected_rad": expected,
        "mutual_map_err_rad": stats["piston_rad"],
        "mutual_map_rms_rad": stats["rms_rad"],
        "demod_err_rad": _wrap(sign * dem - expected),
        "phase_fit_err_rad": _wrap(sign * (fit1.phase_rad - fit0.phase_rad) - expected),
        "fft_err_rad": _wrap(sign * (fft1.phase_rad - f0.phase_rad) - expected),
    }


def four_step_of(steps: list[Sum]) -> dict[str, float]:
    """Arm a lengthened by 0, λ/4, λ/2, 3λ/4. Lengthening lowers the phase, so the ``+kπ/2`` order is 0, 3, 2, 1."""
    fs = four_step(*(steps[k].comp.intensity for k in (0, 3, 2, 1)))
    s0 = steps[0]
    lit = s0.lit
    stats = phase_stats(np.exp(1j * fs.phase) * np.abs(s0.ref.mutual), s0.ref.mutual, lit)
    return {
        "four_step_piston_rad": stats["piston_rad"],
        "four_step_rms_rad": stats["rms_rad"],
        "four_step_v_pct": v_error_pct(np.asarray(fs.v), s0.ref.v_map, lit),
    }


def chief_of(s: Sum) -> dict[str, float]:
    opl = max(abs(built.opl_mm - chief.opl_mm) for built, chief in zip(s.arms, s.ref.chiefs, strict=True))
    position = 0.0
    direction = 0.0
    for built, chief in zip(s.arms, s.ref.chiefs, strict=True):
        frame = np.asarray(built.field.frame.matrix, dtype=np.float64)
        position = max(position, float(np.abs(frame[:3, 3] - chief.hit).max()))
        direction = max(direction, float(np.abs(frame[:3, 2] - chief.direction).max()))
    return {
        "chief_opl_mm": opl,
        "chief_position_mm": position,
        "chief_direction": direction,
        "chief_gap_mm": max(built.gap_mm for built in s.arms),
    }


def arm_notes(s: Sum) -> dict[str, Any]:
    report = nyquist_check([[ComposeArm(built.field, built.opl_mm) for built in s.arms]], s.det)
    return {
        "representation": [built.field.representation for built in s.arms],
        "field_n": s.arms[0].field.u.shape[0],
        "field_pitch_mm": s.arms[0].field.dx,
        "detector_n": s.det.nx,
        "detector_pitch_mm": s.det.dx,
        "pipeline_warnings": sorted({code for built in s.arms for code in built.warnings}),
        "compose_warnings": list(s.comp.warnings),
        "rule6_apertures": sorted({part for built in s.arms for part in built.apertures}),
        "nyquist_ok": report.ok,
        "nyquist_px_per_fringe": report.px_per_fringe,
        "chief_shift_mm": float(np.linalg.norm(s.ref.chiefs[0].hit - s.ref.chiefs[1].hit)),
    }


def steps_of(scene: Scene, det_id: str, **kwargs: Any) -> list[Sum]:
    """Arm a at 0, λ/4, λ/2, 3λ/4 more path, real mirror moves, arm b built once."""
    first = sum_arms(scene, det_id, **kwargs)
    arm = scene.arms_at(det_id)[0]
    steps = [first]
    for k in (1, 2, 3):
        moved_scene = lengthened(scene, arm, k * STEP_OPD_UM * UM_TO_MM)
        steps.append(sum_arms(moved_scene, det_id, keep_b=first.arms[1], **kwargs))
    return steps


def measure_case(case: Case) -> dict[str, Any]:
    scene = scene_of(case)
    steps = steps_of(scene, case.detector)
    s0 = steps[0]
    row: dict[str, Any] = {"label": case.label, **case.key()}
    row.update(arm_notes(s0))
    row.update(chief_of(s0))
    row.update(spacing_of(s0))
    row.update(visibility_of(s0))
    row.update(phase_of(s0))
    row.update(quarter_wave(s0, steps[1]))
    row.update(four_step_of(steps))
    return row


def _mz_zero_normal() -> tuple[float, float, float]:
    """M_B's normal at no tilt, the scene module's ``n``."""
    r = math.sqrt(0.5)
    return (r, -r, 0.0)


def measure_zero_tilt() -> list[dict[str, Any]]:
    """α = 0, no fringes: F5's form of the λ/4 check, ``cos Δφ`` of ``mutual``, with either arm lengthened."""
    rows = []
    for name, base, det_ids in (
        ("S-Mich-L", with_part(s_mich_l(1.0), "M1", normal=michelson_normal(0.0)), ("D",)),
        ("S-MZ-L", with_part(s_mz_l(1.0), "M_B", normal=_mz_zero_normal()), ("D1", "D2")),
    ):
        for det_id in det_ids:
            arms = base.arms_at(det_id)
            s0 = sum_arms(base, det_id)
            for which, sign in ((0, -1.0), (1, 1.0)):
                s1 = sum_arms(lengthened(base, arms[which], STEP_OPD_UM * UM_TO_MM), det_id)
                lit = s0.lit & s1.lit
                difference = np.sum((s1.mutual * np.conj(s0.mutual))[lit])
                total = np.sum(s1.mutual[lit])
                total_ref = np.sum(s1.ref.mutual[lit])
                rows.append(
                    {
                        "label": f"{name} α=0 {det_id} arm {'ab'[which]} +λ/4",
                        "step_rad": float(np.angle(difference)),
                        "step_err_rad": _wrap(float(np.angle(difference)) - sign * math.pi / 2.0),
                        "cos_phase": float(total.real / abs(total)),
                        "absolute_err_rad": _wrap(float(np.angle(total)) - float(np.angle(total_ref))),
                        "v_mutual_pct": v_error_pct(
                            v_map_from_mutual(s1.mutual, *s1.comp.arm_intensity), s1.ref.v_map, lit
                        ),
                    }
                )
    return rows


def measure_complement(case: Case) -> dict[str, Any]:
    """D1 and D2 of S-MZ-L are mirror images across BS2, ``(u, v) → (u, −v)``: their fringes must cancel in the sum."""
    return _complement(scene_of(case), case.label, Planted())


def _flipped_v(image: F64) -> F64:
    """``image`` at ``(u, −v)`` on a grid ``(j − n//2)·dv``; row 0 has no partner on an even grid."""
    out = np.zeros_like(image)
    out[1:, :] = image[1:, :][::-1, :]
    return out


def _complement(scene: Scene, label: str, planted: Planted) -> dict[str, Any]:
    d1, d2 = (sum_arms(scene, det_id, planted=planted) for det_id in ("D1", "D2"))
    total = d1.comp.intensity + _flipped_v(d2.comp.intensity)
    arms_only = d1.background + _flipped_v(d2.background)
    lit = arms_only >= LIT_FRAC * float(arms_only.max())
    return {
        "label": label,
        "sum_vs_arms_max": float(np.max(np.abs(total[lit] - arms_only[lit]) / arms_only[lit])),
        "sum_vs_arms_rel_l2": rel_l2(total, arms_only),
        "fringe_depth_d1": float(np.max(np.abs(d1.comp.intensity[lit] - d1.background[lit]) / arms_only[lit])),
    }


def measure_few_fringes() -> list[dict[str, Any]]:
    """Estimators below the row's five fringes: w0 = 2 mm, ±6 mm, 512²."""
    rows = []
    for alpha in FEW_FRINGE_ALPHAS:
        s = sum_arms(tilted_michelson(alpha), "D")
        row = {"alpha_mrad": alpha, **spacing_of(s)}
        row["v_mutual_pct"] = v_error_pct(v_map_from_mutual(s.mutual, *s.comp.arm_intensity), s.ref.v_map, s.lit)
        rows.append(row)
    return rows


def measure_unequal() -> list[dict[str, Any]]:
    """One arm 200 mm longer: the Gouy phases no longer cancel, so ``input_field``'s kept Gouy phase can be wrong."""
    rows = []
    for w0, extra in UNEQUAL:
        for alpha in (0.0, 1.0):
            scene = tilted_michelson(alpha, w0, extra)
            s = sum_arms(scene, "D")
            stats = phase_stats(s.mutual, s.ref.mutual, s.lit)
            a, b = s.ref.chiefs
            z_r = math.pi * w0 * w0 / WL_MM
            analysis = sum_arms(scene, "D", planted=Planted(route=("analysis", "analysis")))
            analysis_stats = phase_stats(analysis.mutual, analysis.ref.mutual, analysis.lit)
            rows.append(
                {
                    "label": f"S-Mich w0={w0:g} α={alpha:g} +{extra:g} mm",
                    "w0_mm": w0,
                    "alpha_mrad": alpha,
                    "extra_path_mm": extra,
                    "z_r_mm": z_r,
                    "gouy_difference_rad": math.atan(a.opl_mm / z_r) - math.atan(b.opl_mm / z_r),
                    "map_piston_rad": stats["piston_rad"],
                    "map_rms_rad": stats["rms_rad"],
                    "map_max_rad": stats["max_rad"],
                    "intensity_rel_l2": rel_l2(s.comp.intensity, s.ref.intensity),
                    "v_mutual_pct": v_error_pct(v_map_from_mutual(s.mutual, *s.comp.arm_intensity), s.ref.v_map, s.lit),
                    "representation": [built.field.representation for built in s.arms],
                    "field_pitch_mm": [built.field.dx for built in s.arms],
                    "pipeline_warnings": sorted({code for built in s.arms for code in built.warnings}),
                    "z_in_mm": s.arms[0].z_in_mm,
                    "analysis_piston_rad": analysis_stats["piston_rad"],
                    "analysis_rms_rad": analysis_stats["rms_rad"],
                }
            )
    return rows


def measure_grids() -> list[dict[str, Any]]:
    """The row's answer against field and detector grids around §7's. Detector grids keep ≥ 4 px per fringe."""
    rows = []
    for alpha, grids in (
        (2.0, ((128, 512), (256, 512), (512, 512), (256, 1024))),
        (0.1, ((128, 256), (256, 256), (512, 256), (256, 128))),
    ):
        for n_field, n_det in grids:
            s = sum_arms(s_mich_l(alpha), "D", n_field=n_field, n_det=n_det)
            row = {"alpha_mrad": alpha, "n_field": n_field, "n_det": n_det, **spacing_of(s), **visibility_of(s)}
            row.update(phase_of(s))
            rows.append(row)
    return rows


def _rule6_row(scene: Scene, arm: Arm) -> dict[str, Any]:
    grid = GridSpec(n=scene.field_n, preview_n=scene.field_n, n_max=scene.field_n)
    path = arm_path(scene, arm)
    bare = arm_path(scene, arm, BenchOptions(extent_apertures=False))
    if isinstance(path, BridgeRejected) or isinstance(bare, BridgeRejected):
        raise RuntimeError(f"{scene.name}: rejected")
    with_iris, without = run_arm(path, grid), run_arm(bare, grid)
    if isinstance(with_iris, BridgeRejected) or isinstance(without, BridgeRejected):
        raise RuntimeError(f"{scene.name}: rejected")
    return {
        "label": f"{scene.name} α={scene.scan['alpha_mrad']:g} {arm_mirror(arm)}",
        "apertures": sorted({row.part for row in path.extents if row.added}),
        "rel_l2": rel_l2(with_iris.field.u, without.field.u),
        "opl_difference_mm": abs(with_iris.opl_mm - without.opl_mm),
    }


def measure_rule6() -> list[dict[str, Any]]:
    """G01: the iris rule 6 adds at r/w = 5 against the same arm without it, on the real complex field."""
    scenes = [s_mich_l(alpha) for alpha in (0.1, 2.0)]
    return [_rule6_row(scene, arm) for scene in scenes for arm in scene.arms]


def measure_f4() -> list[dict[str, Any]]:
    """F4 (plan: −0.19 %, −0.19 %, +0.14 %; 1024², ±6 mm, "FFT 최대값") on the same maps: the plain peak of the fringe
    profile, padded ×``F4_PAD``, moves in bins. Not gating: it says why F4 is not this row's number."""
    rows = []
    for alpha in F4_ALPHAS:
        s = sum_arms(s_mich_l(alpha), "D", n_det=1024)
        profile = (s.comp.intensity - s.background).sum(axis=1)  # S-Mich-L's fringes run along the detector's v
        size = F4_PAD * profile.size
        peak = int(np.argmax(np.abs(np.fft.rfft(profile, size))[1:])) + 1
        period_um = 1e3 * size * s.det.dy / peak
        interpolated = fft_peak(s.comp.intensity, s.det.dx, s.det.dy, s.background).period_um
        rows.append(
            {
                "alpha_mrad": alpha,
                "peak_bin": peak,
                "plain_peak_pct": _pct(period_um, s.ref.plane_wave_period_um),
                "fft_peak_pct": _pct(interpolated, s.ref.plane_wave_period_um),
            }
        )
    return rows


def beam_peak_and_curvature(z_mm: float) -> tuple[float, float]:
    """A waist on a f = 100 mm PARAXIAL lens, detector ``z_mm`` behind it: the peak intensity, and ``a`` of
    ``arg U ≈ a·r²`` near the axis, from ``compose``'s own ``U``."""
    laser = LaserSource(HENE_UM, (1.0, 1.0), 0.0, (1.0, 1.0))
    source = BenchSource(laser, frame_at((0.0, 0.0, -1e-3), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)))
    elements = [
        IdealLens((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 100.0, 25.0, "L"),
        PathDetector((0.0, 0.0, z_mm), (0.0, 0.0, 1.0)),
    ]
    path = build_path_system(elements, source)
    if isinstance(path, BridgeRejected):
        raise RuntimeError(path.reason)
    built = run_arm(path, GridSpec(n=256, preview_n=256, n_max=1024))
    if isinstance(built, BridgeRejected):
        raise RuntimeError(built.reason)
    half, n = 0.15, 128  # a·r² stays under π at half: no unwrapping at z = 50 mm
    pitch = 2.0 * half / n
    det = ComposeDetector(_as_frame(frame_at((0.0, 0.0, z_mm))), n, n, pitch, pitch)
    at = evaluate_arm(ComposeArm(built.field, built.opl_mm), det)
    u = at.u()
    x, y = det.axes_xy()
    r2 = x[None, :] ** 2 + y[:, None] ** 2
    keep = r2 <= half * half
    phase = np.angle(u * np.conj(u[n // 2, n // 2]))
    curvature = float(np.sum(phase[keep] * r2[keep]) / np.sum(r2[keep] ** 2))
    return float(at.intensity().max()), curvature


def measure_sign() -> dict[str, Any]:
    """The preamble's sign test on the chain this experiment uses: f = 100 mm focuses at +100 mm, and 50 mm behind the
    lens the converging wave has ``arg U = +k·r²/(2·50)`` (D18 rev2: exp(+iωt − ikz))."""
    scan = (96.0, 98.0, 100.0, 102.0, 104.0)
    peaks = {z: beam_peak_and_curvature(z)[0] for z in scan}
    _, curvature = beam_peak_and_curvature(50.0)
    return {
        "scan_mm": list(scan),
        "peaks": [peaks[z] for z in scan],
        "focus_mm": max(peaks, key=peaks.get),
        "curvature_at_50mm_rad_per_mm2": curvature,
        "curvature_expected": K_PER_MM / (2.0 * 50.0),
    }


# --- negative controls -----------------------------------------------------------------------------------------------


def _control(name: str, expected: str, observed: Any, ok: bool) -> dict[str, Any]:
    return {"name": name, "expected": expected, "observed": observed, "ok": bool(ok)}


def control_tilt() -> list[dict[str, Any]]:
    """M1 really tilted 1 % too far, the reference at the nominal tilt: every spacing estimator must read about −1 %."""
    scene = s_mich_l(1.0)
    planted = with_part(scene, "M1", normal=michelson_normal(1.01))
    s = sum_arms(planted, "D", reference_scene=scene)
    row = spacing_of(s)
    stats = phase_of(s)
    out = []
    for key, name in (
        ("fft_pct", "fft_peak"),
        ("fft_raw_pct", "fft_peak (배경 없음)"),
        ("phase_fit_pct", "phase_fit"),
        ("mutual_fit_pct", "linear_phase_fit (mutual)"),
    ):
        value = row[key]
        fired = abs(value) > SPACING_LIMIT_PCT and abs(value + 100.0 * (1.0 - 1.0 / 1.01)) < 0.05
        out.append(_control(f"간격 {name}: M1 기울기 +1 %", "약 −0.99 %, ±0.5 % 초과", f"{value:+.4f} %", fired))
    out.append(
        _control(
            "해석 기준: M1 기울기 +1 %",
            "세기 지도 rel L2 > 1e-2 (결함 없을 때 1e-5 아래), 위상 최대 > 0.02 rad",
            f"rel L2 {stats['intensity_rel_l2']:.3f}, 위상 최대 {stats['map_max_rad']:.3f} rad",
            stats["intensity_rel_l2"] > 1e-2 and stats["map_max_rad"] > PHASE_LIMIT_RAD,
        )
    )
    few = tilted_michelson(0.25)
    planted_few = tilted_michelson(0.25 * 1.01)
    s_few = sum_arms(planted_few, "D", reference_scene=few)
    value = spacing_of(s_few)["phase_fit_pct"]
    fired = abs(value) > SPACING_LIMIT_PCT and abs(value + 100.0 * (1.0 - 1.0 / 1.01)) < 0.1
    out.append(_control("간격 phase_fit: 3.2무늬, 기울기 +1 %", "약 −0.99 %, ±0.5 % 초과", f"{value:+.4f} %", fired))
    return out


def control_alias() -> list[dict[str, Any]]:
    """α = 2 mrad on a 64² detector, 0.84 px per fringe: the peak is an alias. The estimator cannot know; the reference
    and ``nyquist_check`` must."""
    s = sum_arms(s_mich_l(2.0), "D", n_det=64)
    estimate = fft_peak(s.comp.intensity, s.det.dx, s.det.dy, s.background)
    report = nyquist_check([[ComposeArm(built.field, built.opl_mm) for built in s.arms]], s.det)
    error = _pct(estimate.period_um, s.ref.plane_wave_period_um)
    observed = (
        f"{estimate.period_um:.1f} µm ({error:+.1f} %), nyquist_ok={report.ok}, {report.px_per_fringe:.2f} px/무늬"
    )
    return [
        _control(
            "간격 fft_peak: 64² 검출면 앨리어싱",
            "참값 158.2 µm와 크게 다르고 nyquist_check가 잡는다",
            observed,
            abs(error) > SPACING_LIMIT_PCT and not report.ok,
        )
    ]


def control_amplitude() -> list[dict[str, Any]]:
    """One arm's coefficient × 0.7, the reference unchanged: V = 2·0.7/(1 + 0.49) = 0.9396 at the centre."""
    planted = Planted(coeff_scale=(1.0, 0.7))
    steps = steps_of(s_mz_l(1.0), "D1", planted=planted)
    s = steps[0]
    v = visibility_of(s)
    fs = four_step_of(steps)
    out = []
    for key, value, name in (
        ("v_demod_pct", v["v_demod_pct"], "복조 픽셀"),
        ("v_demod_raw_pct", v["v_demod_raw_pct"], "복조 픽셀 (배경 없음)"),
        ("v_demod_wide_pct", v["v_demod_wide_pct"], "복조 픽셀 σ = 0.4f"),
        ("v_demod_same_filter_pct", v["v_demod_same_filter_pct"], "복조 픽셀 vs 같은 필터의 해석 지도"),
        ("v_mutual_pct", v["v_mutual_pct"], "mutual 픽셀"),
        ("four_step_v_pct", fs["four_step_v_pct"], "4-step 픽셀"),
        ("v_area_pct", v["v_area_pct"], "복조 면적"),
    ):
        out.append(
            _control(
                f"V {name}: 한 팔 계수 ×0.7",
                "중심 V 0.94, 빔 어긋남이 더해져 밝은 픽셀 최대 약 15 %, ±1 % 초과",
                f"{key} = {value:.2f} %",
                value > V_LIMIT_PCT,
            )
        )
    return out


def control_no_walk() -> list[dict[str, Any]]:
    """Arm a's beam kept on the detector's centre, "no beam shift", at α = 2 mrad: V becomes flat where it should fall
    off to 0.81 on the lit pixels. The local reference must see it, through the fields' intensities alone."""
    steps = steps_of(s_mich_l(2.0), "D", planted=Planted(no_walk=True))
    s = steps[0]
    v = visibility_of(s)
    fs = four_step_of(steps)
    lowest = float(s.ref.v_map[s.lit].min())
    flat = 100.0 * (1.0 / lowest - 1.0)
    expected = f"V가 평평한 1이 되어 지역 기준(최저 {lowest:.4f}) 대비 최대 {flat:.2f} %, ±1 % 초과"
    return [
        _control(f"V {name}: 빔 이동 누락", expected, f"{value:.2f} %", value > V_LIMIT_PCT and abs(value - flat) < 1.0)
        for name, value in (
            ("복조 픽셀", v["v_demod_pct"]),
            ("mutual 픽셀", v["v_mutual_pct"]),
            ("4-step 픽셀", fs["four_step_v_pct"]),
        )
    ]


def control_small_iris() -> dict[str, Any]:
    """``measure_rule6`` reads exactly 0 because an iris at 5 w lies outside the ±3 w window. The same comparison at
    r = 2 w, where the iris clips, must see that."""
    scene = with_part(s_mich_l(2.0), "M1", radius_mm=4.0)
    row = _rule6_row(scene, scene.arms[0])
    return _control(
        "규칙 6 비교: M1 반경 2 w",
        f"조리개가 잘라 복소 u rel L2 > {RULE6_LIMIT:g}",
        f"rel L2 {row['rel_l2']:.2e}, 조리개 {row['apertures']}",
        row["rel_l2"] > RULE6_LIMIT and "M1" in row["apertures"],
    )


def control_no_fringe() -> dict[str, Any]:
    """α = 0, no fringe to find, bright and at quadrature: every spacing estimator on the map must say so rather than
    give a number."""
    scene = with_part(s_mich_l(1.0), "M1", normal=michelson_normal(0.0))
    invented = {}
    for step_um in (0.0, STEP_OPD_UM):
        s = sum_arms(lengthened(scene, scene.arms[0], step_um * UM_TO_MM), "D")
        d, intensity, bg = s.det, s.comp.intensity, s.background
        found = {
            "fft_peak": _try_estimate(fft_peak, intensity, d.dx, d.dy, bg),
            "fft_peak_raw": _try_estimate(fft_peak, intensity, d.dx, d.dy),
            "phase_fit": _try_estimate(phase_fit, intensity, d.dx, d.dy, bg),
            "fringe_period": _try_estimate(fringe_period, intensity, d.dx, d.dy, bg),
        }
        invented.update({f"{name} @ {step_um:g} µm": e.period_um for name, e in found.items() if e is not None})
    return _control(
        "간격: α = 0 (무늬 없음)", "네 추정기 모두 FringeNotFound", invented or "모두 FringeNotFound", not invented
    )


def control_below_range(few: list[dict[str, Any]]) -> dict[str, Any]:
    """Under 1.4 fringes ``phase_fit`` leaves its range. It must warn, and it does miss ±0.5 %: why the row has w0 = 8
    mm."""
    row = few[0]
    warned = "below_phase_fit_range" in row["fit_warnings"]
    return _control(
        f"간격 phase_fit: {row['n_fringes']:.2f}무늬 (범위 밖)",
        "±0.5 % 초과 + below_phase_fit_range 경고",
        f"{row['phase_fit_pct']:+.3f} %, 경고 {warned}, mutual 맞춤 {row['mutual_fit_pct']:+.4f} %",
        abs(row["phase_fit_pct"]) > SPACING_LIMIT_PCT and warned and abs(row["mutual_fit_pct"]) <= SPACING_LIMIT_PCT,
    )


def control_flat_reference(row_alpha_2: dict[str, Any]) -> dict[str, Any]:
    """The walked reference earns its place: at α = 2 mrad a flat V = 1 is more than 1 % wrong on the lit pixels."""
    value = row_alpha_2["v_flat_one_pct"]
    return _control(
        "V 기준: 평평한 V = 1 (α = 2, 빔 어긋남 무시)",
        "밝은 픽셀에서 1 % 초과",
        f"{value:.2f} %, 지역 기준으로는 {row_alpha_2['v_mutual_pct']:.5f} %",
        value > V_LIMIT_PCT,
    )


def control_opl() -> list[dict[str, Any]]:
    """Arm a's OPL off by λ/40 on the λ/4 step only (a wrong OPL, 0.157 rad): every phase estimator must see it. On all
    four steps it must show in the absolute phase of ``mutual`` and in the 4-step."""
    scene = s_mich_l(1.0)
    shift = (WL_MM / 40.0, 0.0)
    amount = 2.0 * math.pi / 40.0
    s0 = sum_arms(scene, "D")
    moved_scene = lengthened(scene, scene.arms[0], STEP_OPD_UM * UM_TO_MM)
    s1 = sum_arms(moved_scene, "D", planted=Planted(opl_shift_mm=shift))
    q = quarter_wave(s0, s1)
    out = []
    for key, name in (
        ("mutual_map_err_rad", "mutual"),
        ("demod_err_rad", "복조"),
        ("phase_fit_err_rad", "phase_fit"),
        ("fft_err_rad", "fft_peak"),
    ):
        value = q[key]
        fired = abs(value) > PHASE_LIMIT_RAD and abs(value + amount) < 0.02
        out.append(_control(f"λ/4 위상 {name}: OPL +λ/40", "−0.157 rad, 0.02 rad 초과", f"{value:+.4f} rad", fired))
    steps = steps_of(scene, "D", planted=Planted(opl_shift_mm=shift))
    fs = four_step_of(steps)
    absolute = phase_of(steps[0])
    for value, name in ((fs["four_step_piston_rad"], "4-step"), (absolute["map_piston_rad"], "mutual 절대")):
        fired = abs(value) > PHASE_LIMIT_RAD and abs(value + amount) < 0.02
        out.append(
            _control(f"위상 {name}: 모든 단계 OPL +λ/40", "−0.157 rad, 0.02 rad 초과", f"{value:+.4f} rad", fired)
        )
    return out


def control_step_error() -> dict[str, Any]:
    """M1 really moved 2 % too far on the λ/4 step: 0.0314 rad, the smallest real step error above the limit."""
    scene = s_mich_l(1.0)
    s0 = sum_arms(scene, "D")
    nominal = lengthened(scene, scene.arms[0], STEP_OPD_UM * UM_TO_MM)
    planted = lengthened(scene, scene.arms[0], 1.02 * STEP_OPD_UM * UM_TO_MM)
    s1 = sum_arms(planted, "D", reference_scene=nominal)
    q = quarter_wave(s0, s1)
    worst = max(abs(q[k]) for k in ("mutual_map_err_rad", "demod_err_rad", "phase_fit_err_rad", "fft_err_rad"))
    least = min(abs(q[k]) for k in ("mutual_map_err_rad", "demod_err_rad", "phase_fit_err_rad", "fft_err_rad"))
    amount = 0.02 * math.pi / 2.0
    return _control(
        "λ/4 위상: 거울 이동 +2 % (실제 이동)",
        f"{amount:.4f} rad, 네 추정기 모두 0.02 rad 초과",
        f"{least:.4f} ~ {worst:.4f} rad",
        least > PHASE_LIMIT_RAD and worst < amount + 0.005,
    )


def control_routes() -> list[dict[str, Any]]:
    """F5: the analysis segment drops Gouy over a leg that differs between the arms (BS against M2: 100 mm). At w0 = 2
    mm that is 5.04 mrad, under the limit but seen; at w0 = 0.5 mm it is 80 mrad and over it."""
    out = []
    for w0, over_limit in ((2.0, False), (0.5, True)):
        scene = tilted_michelson(0.0, w0)
        z_r = math.pi * w0 * w0 / WL_MM
        expected = math.atan(150.0 / z_r) - math.atan(50.0 / z_r)
        kept = phase_stats(*(lambda s: (s.mutual, s.ref.mutual, s.lit))(sum_arms(scene, "D")))
        routed = sum_arms(scene, "D", planted=Planted(route=("analysis", "analysis")))
        stats = phase_stats(routed.mutual, routed.ref.mutual, routed.lit)
        value = stats["piston_rad"]
        fired = abs(value - expected) < 0.2 * expected and (abs(value) > PHASE_LIMIT_RAD) == over_limit
        fired = fired and abs(kept["piston_rad"]) < 0.1 * abs(expected)
        out.append(
            _control(
                f"위상: 분석 구간 경로 (F5), w0 = {w0:g} mm",
                f"{expected * 1e3:.2f} mrad ({'상한 초과' if over_limit else '상한 아래지만 보임'}), input_field 0",
                f"{value * 1e3:.2f} mrad, input_field {kept['piston_rad'] * 1e3:.3f} mrad",
                fired,
            )
        )
    return out


def control_r_phase() -> dict[str, Any]:
    """``r = √R`` without its i: D1 is unchanged and D2 flips, so D1 + D2 keeps fringes at full depth."""
    scene = s_mz_l(1.0)
    good = _complement(scene, "good", Planted())
    bad = _complement(scene, "planted", Planted(r_phase=False))
    return _control(
        "상보성: 분할기 r = √R (i 없음)",
        "D1 + D2에 무늬가 남아 합이 팔 합의 ±(최대 약 100 %)",
        f"최대 {bad['sum_vs_arms_max']:.3f}, 올바른 r = i√R에서 {good['sum_vs_arms_max']:.2e}",
        bad["sum_vs_arms_max"] > 0.5 and good["sum_vs_arms_max"] < 1e-3,
    )


# --- criteria --------------------------------------------------------------------------------------------------------


def _worst(rows: list[dict[str, Any]], key: str) -> tuple[float, str]:
    best, label = -1.0, ""
    for row in rows:
        value = row.get(key)
        if value is not None and abs(value) > best:
            best, label = abs(value), row["label"]
    return best, label


DEFAULT_FILTER_KEYS = ("v_demod_pct", "v_demod_raw_pct")


def group_criteria(rows: list[dict[str, Any]], group: str, gate_default_filter: bool = True) -> list[common.Criterion]:
    """The row's limits over ``rows``; ``value`` is the worst case, the others are in the table.
    ``gate_default_filter=False``: the module docstring's AC-32 variants, where that pixel V is only reported."""
    out = []
    for key, name, limit, unit in (
        ("fft_pct", "간격: FFT 최대 (배경 있음)", SPACING_LIMIT_PCT, "%"),
        ("fft_raw_pct", "간격: FFT 최대 (배경 없음)", SPACING_LIMIT_PCT, "%"),
        ("phase_fit_pct", "간격: 위상 맞춤 phase_fit", SPACING_LIMIT_PCT, "%"),
        ("mutual_fit_pct", "간격: mutual 선형 맞춤", SPACING_LIMIT_PCT, "%"),
        ("v_demod_pct", "V: 복조 픽셀 σ = 0.2f (배경 있음) vs 지역 기준", V_LIMIT_PCT, "%"),
        ("v_demod_raw_pct", "V: 복조 픽셀 σ = 0.2f (배경 없음) vs 지역 기준", V_LIMIT_PCT, "%"),
        ("v_demod_wide_pct", "V: 복조 픽셀 σ = 0.4f (배경 있음) vs 지역 기준", V_LIMIT_PCT, "%"),
        ("v_demod_same_filter_pct", "V: 복조 픽셀 vs 같은 필터의 해석 지도", V_LIMIT_PCT, "%"),
        ("v_area_pct", "V: 복조 면적 vs 지역 기준", V_LIMIT_PCT, "%"),
        ("v_mutual_pct", "V: mutual 픽셀 vs 지역 기준", V_LIMIT_PCT, "%"),
        ("four_step_v_pct", "V: 4-step 픽셀 vs 지역 기준", V_LIMIT_PCT, "%"),
        ("mutual_map_err_rad", "λ/4 위상: mutual 지도", PHASE_LIMIT_RAD, "rad"),
        ("mutual_map_rms_rad", "λ/4 위상: mutual 지도 RMS", PHASE_LIMIT_RAD, "rad"),
        ("demod_err_rad", "λ/4 위상: 복조", PHASE_LIMIT_RAD, "rad"),
        ("phase_fit_err_rad", "λ/4 위상: phase_fit", PHASE_LIMIT_RAD, "rad"),
        ("fft_err_rad", "λ/4 위상: FFT 최대", PHASE_LIMIT_RAD, "rad"),
        ("map_piston_rad", "절대 위상: mutual 지도 piston vs 해석", PHASE_LIMIT_RAD, "rad"),
        ("map_rms_rad", "절대 위상: mutual 지도 RMS vs 해석", PHASE_LIMIT_RAD, "rad"),
        ("fit_absolute_rad", "절대 위상: phase_fit vs 해석", PHASE_LIMIT_RAD, "rad"),
        ("four_step_piston_rad", "절대 위상: 4-step piston vs 해석", PHASE_LIMIT_RAD, "rad"),
        ("four_step_rms_rad", "절대 위상: 4-step RMS vs 해석", PHASE_LIMIT_RAD, "rad"),
        ("chief_opl_mm", "주광선 OPL: 브리지 vs 독립 전개", CHIEF_LIMIT_MM, "mm"),
        ("chief_position_mm", "주광선 위치: 브리지 vs 독립 전개", CHIEF_LIMIT_MM, "mm"),
        ("chief_direction", "주광선 방향: 브리지 vs 독립 전개", CHIEF_DIRECTION_LIMIT, ""),
        ("chief_gap_mm", "frame 원점 vs 주광선", CHIEF_LIMIT_MM, "mm"),
    ):
        if key in DEFAULT_FILTER_KEYS and not gate_default_filter:
            continue
        value, label = _worst(rows, key)
        if value >= 0.0:
            out.append(common.Criterion(name, value, limit, "<=", case=f"{group}: 최악 {label}", unit=unit))
    no_answer = [row["label"] for row in rows if any(row.get(k) is None for k in ("fft_pct", "fft_raw_pct"))]
    out.append(
        common.Criterion("FFT가 무늬를 못 찾은 경우 수", len(no_answer), 0, "==", case=group, note=", ".join(no_answer))
    )
    bad_nyquist = [row["label"] for row in rows if not row["nyquist_ok"]]
    out.append(common.Criterion("Nyquist 위반 수", len(bad_nyquist), 0, "==", case=group, note=", ".join(bad_nyquist)))
    warned = [row["label"] for row in rows if row["pipeline_warnings"] or row["compose_warnings"]]
    out.append(common.Criterion("경고가 난 경우 수", len(warned), 0, "==", case=group, note=", ".join(warned)))
    return out


def extra_criteria(
    zero: list[dict[str, Any]],
    complement: list[dict[str, Any]],
    few: list[dict[str, Any]],
    unequal: list[dict[str, Any]],
    grids: list[dict[str, Any]],
    sign: dict[str, Any],
    rule6: list[dict[str, Any]],
) -> list[common.Criterion]:
    """Same limits outside the row. ``phase_fit`` below its documented 1.4 fringes is reported, not gated."""
    out = []
    value, label = _worst(zero, "step_err_rad")
    out.append(common.Criterion("α = 0: λ/4 단계", value, PHASE_LIMIT_RAD, "<=", case=f"최악 {label}", unit="rad"))
    value, label = _worst(zero, "cos_phase")
    out.append(
        common.Criterion("α = 0: |cos Δφ| (F5 형식)", value, math.sin(PHASE_LIMIT_RAD), "<=", case=f"최악 {label}")
    )
    value, label = _worst(zero, "absolute_err_rad")
    out.append(
        common.Criterion("α = 0: 절대 위상 vs 해석", value, PHASE_LIMIT_RAD, "<=", case=f"최악 {label}", unit="rad")
    )
    value, label = _worst(zero, "v_mutual_pct")
    out.append(common.Criterion("α = 0: V 픽셀 vs 지역 기준", value, V_LIMIT_PCT, "<=", case=f"최악 {label}", unit="%"))
    value, label = _worst(complement, "sum_vs_arms_max")
    out.append(
        common.Criterion(
            "상보성: |I_D1 + I_D2 − ΣI_팔|/ΣI_팔", value, 2.0 * V_LIMIT_PCT / 100.0, "<=", case=f"최악 {label}"
        )
    )
    value, label = max((abs(row["mutual_fit_pct"]), row["n_fringes"]) for row in few)
    out.append(
        common.Criterion(
            "무늬 적음: mutual 선형 맞춤", value, SPACING_LIMIT_PCT, "<=", case=f"최악 {label:.2f}무늬", unit="%"
        )
    )
    in_range = [row for row in few if row["n_fringes"] >= MIN_PHASE_FIT_FRINGES]
    for key, name in (("phase_fit_pct", "phase_fit"), ("chooser_pct", "fringe_period 선택")):
        value, label = max((abs(row[key]), row["n_fringes"]) for row in in_range)
        out.append(
            common.Criterion(
                f"무늬 적음: {name} (≥ {MIN_PHASE_FIT_FRINGES}무늬)",
                value,
                SPACING_LIMIT_PCT,
                "<=",
                case=f"최악 {label:.2f}무늬",
                unit="%",
            )
        )
    below = [row for row in few if row["n_fringes"] < MIN_PHASE_FIT_FRINGES]
    silent = [row["n_fringes"] for row in below if "below_phase_fit_range" not in row["fit_warnings"]]
    out.append(
        common.Criterion(
            f"무늬 적음: {MIN_PHASE_FIT_FRINGES}무늬 아래 경고 없는 경우 수",
            len(silent),
            0,
            "==",
            note=f"아래 범위 {len(below)}건",
        )
    )
    for key, name, limit, unit in (
        ("map_piston_rad", "서로 다른 팔 길이: 위상 piston vs 해석", PHASE_LIMIT_RAD, "rad"),
        ("map_rms_rad", "서로 다른 팔 길이: 위상 RMS vs 해석", PHASE_LIMIT_RAD, "rad"),
        ("v_mutual_pct", "서로 다른 팔 길이: V 픽셀 vs 지역 기준", V_LIMIT_PCT, "%"),
    ):
        value, label = _worst(unequal, key)
        out.append(common.Criterion(name, value, limit, "<=", case=f"최악 {label}", unit=unit))
    rows = [{"label": f"α={r['alpha_mrad']:g} field {r['n_field']} det {r['n_det']}", **r} for r in grids]
    for key, name, limit, unit in (
        ("fft_pct", "격자 변화: FFT 간격", SPACING_LIMIT_PCT, "%"),
        ("v_mutual_pct", "격자 변화: V 픽셀", V_LIMIT_PCT, "%"),
        ("map_piston_rad", "격자 변화: 위상 piston", PHASE_LIMIT_RAD, "rad"),
    ):
        if rows:
            value, label = _worst(rows, key)
            out.append(common.Criterion(name, value, limit, "<=", case=f"최악 {label}", unit=unit))
    value, label = _worst(rule6, "rel_l2")
    out.append(
        common.Criterion("규칙 6 조리개 유무: 복소 u rel L2 (G01)", value, RULE6_LIMIT, "<=", case=f"최악 {label}")
    )
    value, label = _worst(rule6, "opl_difference_mm")
    out.append(
        common.Criterion("규칙 6 조리개 유무: OPL", value, CHIEF_LIMIT_MM, "<=", case=f"최악 {label}", unit="mm")
    )
    out.append(common.Criterion("부호 시험: f = 100 mm 초점", sign["focus_mm"], 100.0, "==", unit="mm"))
    out.append(
        common.Criterion(
            "부호 시험: 수렴파 r² 위상 계수 / (k/2·50)",
            sign["curvature_at_50mm_rad_per_mm2"] / sign["curvature_expected"] - 1.0,
            0.02,
            "abs<=",
        )
    )
    return out


# --- run -------------------------------------------------------------------------------------------------------------


def _code_rev() -> str:
    """Checkpoint key: this script and the prototypes it runs, so a changed file recomputes."""
    digest = hashlib.sha256()
    here = Path(__file__).resolve()
    names = [here, *(here.parent / "proto" / f"{m}.py" for m in ("bridge", "scene_path", "compose", "metrics"))]
    names.append(common.REPO / "tests" / "data" / "bench_scenes.py")
    for path in names:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def row_cases() -> list[Case]:
    alphas = ROW_ALPHAS[2:3] if common.quick() else ROW_ALPHAS
    return [Case(kind, alpha, det) for kind, dets in DETECTORS.items() for alpha in alphas for det in dets]


def table_cases() -> list[Case]:
    return [] if common.quick() else [Case(kind, TABLE_ALPHA, det) for kind, dets in DETECTORS.items() for det in dets]


def splitter_cases() -> list[Case]:
    alphas = (1.0,) if common.quick() else (0.1, TABLE_ALPHA, 0.5, 1.0, 2.0)
    return [Case("mz", alpha, det, r1, r2) for r1, r2 in SPLITTER_VARIANTS for alpha in alphas for det in ("D1", "D2")]


def _measured(ckpt, rev: str, cases: list[Case]) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        key = {"rev": rev, **case.key()}
        row = ckpt.get(key)
        if row is None:
            row = ckpt.put(key, measure_case(case))
        rows.append(row)
    return rows


def _once(ckpt, rev: str, name: str, measure) -> Any:
    key = {"rev": rev, "measure": name}
    value = ckpt.get(key)
    return ckpt.put(key, measure()) if value is None else value


def _table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keep = (
        "label", "n_fringes", "px_per_fringe", "fft_pct", "phase_fit_pct", "mutual_fit_pct", "spacing_vs_gaussian_pct",
        "v_nominal", "v_ref_lit_min", "v_area", "v_ref_area", "v_area_vs_nominal_pct", "v_demod_pct",
        "v_demod_wide_pct", "v_demod_same_filter_pct", "v_demod_raw_pct", "v_mutual_pct", "four_step_v_pct",
        "v_flat_one_pct",
        "mutual_map_err_rad", "demod_err_rad", "phase_fit_err_rad", "fft_err_rad", "map_piston_rad", "map_rms_rad",
        "four_step_piston_rad", "four_step_rms_rad", "intensity_rel_l2", "rule6_apertures",
    )  # fmt: skip
    return [{k: row[k] for k in keep} for row in rows]


def notes_ko(
    row: list[dict[str, Any]],
    splitters: list[dict[str, Any]],
    unequal: list[dict[str, Any]],
    few: list[dict[str, Any]],
    complement: list[dict[str, Any]],
    f4: list[dict[str, Any]],
) -> list[str]:
    """What the numbers mean, from this run's numbers."""
    spacing = max(row, key=lambda r: abs(r["mutual_fit_pct"]))
    gaussian = max(abs(r["spacing_vs_gaussian_pct"]) for r in row)
    v_nominal = min((r for r in row if r["kind"] == "mich"), key=lambda r: r["v_area_vs_nominal_pct"])
    ac32 = [r for r in splitters if (r["r1"], r["r2"]) == SPLITTER_VARIANTS[0]]
    split_nominal = min(ac32, key=lambda r: r["v_area_vs_nominal_pct"])
    small_tilt = min((r["v_area_vs_nominal_pct"] for r in row + ac32 if r["alpha"] <= 1.0), default=0.0)
    wide = max(splitters, key=lambda r: r["v_demod_wide_pct"])
    default = max(splitters, key=lambda r: r["v_demod_pct"])
    same = max(r["v_demod_same_filter_pct"] for r in row + splitters)
    row_default = max(r["v_demod_pct"] for r in row)
    gouy = max(unequal, key=lambda r: abs(r["gouy_difference_rad"]))
    return [
        f"간격 오차 {spacing['mutual_fit_pct']:+.4f} %는 추정기 오차가 아니다. 평면파 식에 없는 물리로, 같은 곡률 R에 "
        f"중심이 어긋난 두 Gaussian의 선형 위상 항이다. 해석 Gaussian 기준과의 차이는 최대 {gaussian:.1e} %.",
        f"AC-32 주의: §6.2대로 지역 기준을 써야 한다. 면적 V를 공칭값과 바로 비교하면 {v_nominal['label']}에서 "
        f"{v_nominal['v_area']:.4f} (공칭 {v_nominal['v_nominal']:g}, {v_nominal['v_area_vs_nominal_pct']:+.2f} %), "
        f"{split_nominal['label']}에서 {split_nominal['v_area']:.4f} (공칭 {split_nominal['v_nominal']:.4g}, "
        f"{split_nominal['v_area_vs_nominal_pct']:+.2f} %)로 AC-32의 ±2 %와 어긋난다. α ≤ 1에서는 최대 "
        f"{small_tilt:+.2f} %. 빔 어긋남(α = 2에서 0.6 mm)이 원인이고 필드 오차가 아니다.",
        f"복조 필터: 기본 σ = 0.2f는 지역 V 지도를 흐려 행에서 최대 {row_default:.3f} %. AC-32 분할기(행 밖, σ = 0.2f "
        f"판정 제외)에서는 더 벗어나 {default['label']} {default['v_demod_pct']:.3f} %, σ = 0.4f로 넓히면 최악 "
        f"{wide['label']} {wide['v_demod_wide_pct']:.3f} %. 같은 필터를 해석 지도에 적용한 비교는 최대 {same:.1e} %이므"
        "로 필드 오차가 아니라 추정기 해상도다. 면적 V는 필터와 무관하게 통과한다. 분할기가 비대칭인 장면에서 복조 "
        "픽셀 V를 판정에 쓰려면 배경을 빼고 σ = 0.4f를 쓰거나 mutual, 4-step을 쓴다.",
        f"행의 두 팔은 길이가 같아 Gouy 차가 정확히 0이다. 그래서 팔 길이 차 200 mm를 따로 쟀다: {gouy['label']}에서 "
        f"참 Gouy 차 {gouy['gouy_difference_rad']:+.4f} rad, input_field 오차 {gouy['map_piston_rad']:.1e} rad, 분석 "
        f"구간 오차 {gouy['analysis_piston_rad']:+.4f} rad. F5의 결정(간섭은 input_field만)이 맞다.",
        f"phase_fit은 {few[0]['n_fringes']:.2f}무늬(w0 = 2 mm, α = 0.1)에서 {few[0]['phase_fit_pct']:+.3f} %로 범위를 "
        f"벗어나고 경고를 낸다. mutual 선형 맞춤은 같은 곳에서 {few[0]['mutual_fit_pct']:+.4f} %. 행의 w0 = 8 mm가 이 "
        "영역을 피한다.",
        *(
            [
                f"F4는 이 행의 값이 아니다: 같은 1024² 지도에서 보간 없는 스펙트럼 최대(×{F4_PAD} 패딩)는 "
                + ", ".join(f"α = {r['alpha_mrad']:g}: {r['plain_peak_pct']:+.2f} %" for r in f4)
                + "로 F4를 재현하고, 이는 FFT 칸의 양자화다. 보간하는 fft_peak는 같은 지도에서 "
                + ", ".join(f"{r['fft_peak_pct']:+.4f} %" for r in f4)
                + "."
            ]
            if f4
            else []
        ),
        "상보성 I_D1 + I_D2 = ΣI_팔은 r = i√R일 때만 성립한다: 최대 "
        f"{max(r['sum_vs_arms_max'] for r in complement):.1e}.",
        "두 번 실패가 없으므로 a3/a2 판단은 필요 없다. 시간 상한이 없는 행이라 공식 시간 측정은 없다. "
        "Fresnel 켬, M² ≠ 1, 기울인 검출면, 렌즈 팔은 이 행이 재지 않았다.",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fresh", action="store_true", help="clear this experiment's checkpoints first")
    args = parser.parse_args()
    quick = common.quick()
    ckpt = common.checkpoint(EXP)
    if args.fresh:
        ckpt.clear()
    rev = _code_rev()
    with common.cpu_slots(1):
        row = _measured(ckpt, rev, row_cases())
        table = _measured(ckpt, rev, table_cases())
        splitters = _measured(ckpt, rev, splitter_cases())
        sign = _once(ckpt, rev, "sign", measure_sign)
        zero = _once(ckpt, rev, "zero", measure_zero_tilt)
        complement_cases = [c for c in splitter_cases() if c.detector == "D1" and c.alpha_mrad in ROW_ALPHAS]
        complement_cases += [Case("mz", alpha, "D1") for alpha in ((1.0,) if quick else ROW_ALPHAS)]
        complement = _once(ckpt, rev, "complement", lambda: [measure_complement(c) for c in complement_cases])
        few = _once(ckpt, rev, "few", measure_few_fringes)
        unequal = _once(ckpt, rev, "unequal", measure_unequal)
        grids = [] if quick else _once(ckpt, rev, "grids", measure_grids)
        rule6 = _once(ckpt, rev, "rule6", measure_rule6)
        f4 = [] if quick else _once(ckpt, rev, "f4", measure_f4)
        controls = _once(
            ckpt,
            rev,
            "controls",
            lambda: [
                *control_tilt(),
                *control_alias(),
                control_small_iris(),
                control_no_fringe(),
                *control_amplitude(),
                *control_no_walk(),
                *control_opl(),
                control_step_error(),
                *control_routes(),
                control_r_phase(),
            ],
        )
    largest = next(r for r in row if r["kind"] == "mich" and r["alpha"] == max(c.alpha_mrad for c in row_cases()))
    controls = [*controls, control_below_range(few), control_flat_reference(largest)]

    criteria = group_criteria(row, "행")
    if table:
        criteria += group_criteria(table, "§7 α = 0.25")
    criteria += group_criteria(splitters, "AC-32 분할기", gate_default_filter=False)
    criteria += extra_criteria(zero, complement, few, unequal, grids, sign, rule6)
    passed = all(c.passed for c in criteria) and all(c["ok"] for c in controls)
    period = max(abs(r[k]) for r in row for k in ("fft_pct", "phase_fit_pct", "mutual_fit_pct"))
    v_worst = max(r[k] for r in row for k in ("v_demod_pct", "v_mutual_pct", "v_area_pct", "four_step_v_pct"))
    phase_worst = max(
        abs(r[k]) for r in row for k in ("mutual_map_err_rad", "demod_err_rad", "phase_fit_err_rad", "fft_err_rad")
    )
    summary = (
        f"Michelson·MZ 실제 파이프라인 두 팔 합: 간격 최악 {period:.3f} % (±{SPACING_LIMIT_PCT:g}), V 최악 "
        f"{v_worst:.3f} % (±{V_LIMIT_PCT:g}), λ/4 위상 최악 {phase_worst:.2e} rad (≤ {PHASE_LIMIT_RAD:g})."
    )
    common.write_detail(
        EXP,
        {
            "row": row,
            "table": table,
            "splitters": splitters,
            "zero_tilt": zero,
            "complement": complement,
            "few_fringes": few,
            "unequal_arms": unequal,
            "grids": grids,
            "sign": sign,
            "rule6": rule6,
            "f4": f4,
        },
    )
    common.write_result(
        EXP,
        "합격" if passed else "사용자 보고",
        summary,
        criteria,
        negative_controls=controls,
        checked_range={
            "alpha_mrad": {"small": 0.1, "mid": [0.25, 0.5, 1.0], "large": 2.0, "zero": 0.0},
            "scenes": ["S-Mich-L D", "S-MZ-L D1", "S-MZ-L D2"],
            "w0_mm": {"row": [2.0, 3.2, 8.0], "unequal_arms": [w for w, _ in UNEQUAL]},
            "splitters_r1_r2": [[0.5, 0.5], *map(list, SPLITTER_VARIANTS)],
            "v_ref_lit": [min(r["v_ref_lit_min"] for r in row + splitters), 1.0],
            "fringes_across_2w": [min(r["n_fringes"] for r in few), max(r["n_fringes"] for r in row)],
            "px_per_fringe": [min(r["px_per_fringe"] for r in row), max(r["px_per_fringe"] for r in row)],
            "gouy_difference_rad": [
                min(abs(r["gouy_difference_rad"]) for r in unequal),
                max(abs(r["gouy_difference_rad"]) for r in unequal),
            ],
            "grids": sorted({(r["n_field"], r["n_det"]) for r in grids}),
            "not_checked": [
                "Fresnel 켬",
                "M² ≠ 1",
                "기울인 검출면, F12를 가를 만큼 큰 각도",
                "렌즈 팔 (E1e, E1f)",
                "광대역 (E2)",
            ],
        },
        params={
            "wavelength_um": HENE_UM,
            "limits": {"spacing_pct": SPACING_LIMIT_PCT, "v_pct": V_LIMIT_PCT, "phase_rad": PHASE_LIMIT_RAD},
            "lit_fraction": LIT_FRAC,
            "code_rev": rev,
            "scene_open_items": sorted(
                {item for c in row_cases() + table_cases() + splitter_cases() for item in scene_of(c).open_items}
            ),
            "row_table": _table(row),
            "table_alpha_025": _table(table),
            "splitter_table": _table(splitters),
            "complement": complement,
            "zero_tilt": zero,
            "unequal_arms": unequal,
            "few_fringes": [
                {
                    k: r[k]
                    for k in (
                        "alpha_mrad",
                        "n_fringes",
                        "fit_warnings",
                        "chooser_method",
                        "phase_fit_pct",
                        "chooser_pct",
                        "mutual_fit_pct",
                    )
                }
                for r in few
            ],
            "grids": [
                {
                    k: r[k]
                    for k in (
                        "alpha_mrad",
                        "n_field",
                        "n_det",
                        "fft_pct",
                        "v_mutual_pct",
                        "map_piston_rad",
                        "map_rms_rad",
                        "intensity_rel_l2",
                    )
                }
                for r in grids
            ],
            "sign": sign,
            "rule6": rule6,
            "f4": f4,
        },
        notes_ko=notes_ko(row, splitters, unequal, few, complement, f4),
    )
    print(summary)
    for c in criteria:
        print(f"{'ok ' if c.passed else 'BAD'} {c.name} [{c.case}] {c.value} {c.op} {c.limit} {c.unit}")
    for c in controls:
        print(f"{'ok ' if c['ok'] else 'BAD'} control {c['name']}: {c['observed']} (기대 {c['expected']})")


if __name__ == "__main__":
    main()
