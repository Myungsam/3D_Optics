"""E1f: a lens crossed backwards after a mirror (plan row at line 402, scene S-ML at line 759, AC-36 at line 780,
bridge rules §3.2-3, 4 at lines 182-183; lane sheet row p0-e1f).

Re-run from a clean checkout, no other input: ``uv run python scripts/bench_p0/e1_f_reverse.py``. Results checkpoint
per case and ``--fresh`` forgets them first. ``--budget-s N`` stops cleanly between cases with exit code 75 and the next
run resumes, so the run fits foreground calls. ``OPTRAY_BENCH_QUICK=1`` is a smoke test on small grids, one or two cases
per family (never a verdict, written outside ``results``).

The row has two halves, and its limits are ``|u|²`` rel L2 ≤ 1e-2, power ±1 %, V ±2 %. AC-36 adds phase RMS ≤ λ/31 for
Michelson + LA1131. A failure is a user report with a3 (plan line 113) as an option: the row lists no recovery.

Round trip. Forward span, flat ``Mirror``, reverse span, through the bridge, against the same system written out by
hand as a straight forward file (``unfolded_path``: no mirror, the second pass has its sags flipped and its media
swapped, no bridge code builds it). Both go through ``run_arm`` from the same TEM00. The reference shares the pipeline,
so three things check it from outside: ABCD (w, Gouy), an own meridional ray kernel in plain numpy, and convergence.

    Compared at the same s: before the mirror (a sanity row), after it, before the re-entry, in the glass, past the
    exit, the end plane. The two fields are put on one grid by ``compose.evaluate_arm`` (a resampling of the folded
    field where the grids differ). One reflection maps ``u_folded(ξ, η)`` to ``u_unfolded(ξ, −η)``, because a mirror
    keeps the frame right-handed (x′ = reflect(x), y′ = z′ × x′). ``frame_error`` proves it on the frames, the decentred
    beam proves it on the field. The difference is measured on three grids: a converged one is not a sampling error.

Michelson + LA1131 (S-ML). Both arms through ``scene_path.arm_path`` and ``compose``. V is ``v_mutual`` against a ray
estimate ``V_ray`` on the same pixels (plan: the reference of a lens arm is not 1). Phase is ``arg M`` against the ray
OPD map, weighted by ``|M|``; its piston goes against ABCD, where the cat's eye adds π of Gouy phase. Cross-checks of
V: the 4-step of §6.2, arithmetically and with M2 really moved, and complex demodulation on real fringes with M2
tilted, from the intensity map alone. The ray map has no Gaussian curvature, so the arms' difference stays in the phase
RMS and the piston, with mean (k/2)·(1/R_a − 1/R_b)·w²/2: that makes both conservative, and it is most of the 0.07 rad
of w0 = 0.5 in ``ml_widths``.

    Physics with an answer other than 1: a cat's eye inverts the beam, so a decentred input gives V = exp(−2d²/w²)
    (``catseye_decentred``), and a tilted M1 shifts the beam by 2α·EFL without fringes (``catseye_tilted``), where a
    plain mirror would give 2α/λ fringes per mm.

Range: the row's own cases are the seed's geometry and S-ML, at w0 = 1 mm. The row states no beam size, so ``scan``
crosses w0 = 0.25..4 mm with mirror gaps of 5..100 mm, 14 of the 20 gaps within 5 mm of the focus. Also: the reverse
span alone, 45-089 and AL100200G, flat side first, tilted and decentred, ``thin`` and ``hybrid``, S-ML with w0 and M1
moved. Every case counts: the verdict is 합격 only if they all pass. The summary separates the row's cases from the
rest, so the lead can see where the line falls. A scan case whose reference itself warns ``nyquist`` or ``energy_loss``
has nothing to be compared with and counts apart (``reference_warned``).

Findings and candidates (a monkeypatch of this script only, ``src/`` does not change in P0): ``route_fit_diagnostics``
reads what the pipeline's routing fit says at a flat mirror on a focus, and measures that fit switched off there.
``reference_checks`` also runs the unfolded file under ``thin``: the ``ray`` element walks the glass geometrically,
which shows when the beam crosses the lens near a focus. That one is in plain forward files too, so no
folded-against-unfolded comparison can see it. ``phase_vs_rays`` says which side of a complex difference is wrong.

Not checked: COORDBRK or TOROIDAL in a reverse span, a curved mirror, a mirror inside a glass run (the bridge refuses a
reverse span over a mirror, ``reverse_mirror``), an LED or point source in the round trip (laser only), a mirror near a
focus with the lens's aperture clipping hard.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any
from unittest import mock

import common
import numpy as np
import psutil
from numpy.typing import NDArray
from proto import compose as cp
from proto.bridge import (
    ArmField,
    BenchOptions,
    BenchSource,
    BridgeRejected,
    Detector,
    Mirror,
    PathSystem,
    PhaseReference,
    ZmxSpan,
    build_path_system,
    default_glass,
    euler_xyz_deg,
    frame_at,
    laser_input,
    pipeline,
    rigid,
    run_arm,
)
from proto.metrics import demodulate, fft_peak, four_step, linear_phase_fit, v_mutual
from proto.scene_path import arm_path, lens_values, load_part, resolved

import optray.wave.pipeline as pipeline_module
from optray.contracts.optics_types import Frame, RayBundle
from optray.contracts.source_imaging_types import LaserSource
from optray.contracts.wave_types import Field, GridSpec, PilotState
from optray.contracts.zmx_types import Decenter, LensSystem, Surface, build_system, make_surface, paraxial_surface
from optray.geometry.frames import surface_frames
from optray.trace.tracer import trace
from tests.data.bench_scenes import LA1131, MIRROR_AT_BFL, LensRule, Scene, s_ml

F64 = NDArray[np.float64]
C128 = NDArray[np.complex128]

EXP = "E1f"
REV = 2  # checkpoint key of the code behind the values
WL_UM = 0.6328
WL_MM = WL_UM * 1e-3
K_PER_MM = 2.0 * math.pi / WL_MM
AC_45089 = "45-089.zmx"
AC_AL = "AL100200G.zmx"
LIMIT_I = 1e-2  # plan line 402
LIMIT_P = 0.01
LIMIT_V = 0.02
LIMIT_PHASE_RAD = 2.0 * math.pi / 31.0  # AC-36, plan line 780: λ/31
LIMIT_PISTON_RAD = 0.05  # plan line 399, E1c's limit on an absolute piston against ABCD
LIMIT_STEP_RAD = 0.02  # plan line 400: λ/4 phase step
LIMIT_FRAME_MM = 1e-9  # plan line 397
LIMIT_OPL_MM = 1e-9
FRINGE_FREE = 0.05  # cat's eye: fringes across 2w must stay under this (this script's own number)
LIMIT_PX = 0.1  # plan line 398: a beam against its ray, in detector pixels
NEAR_FOCUS_MM = 5.0  # a gap this close to the BFL counts as "near the focus" in the scan's table
GLASS_FRESNEL_SMALL = 3.0  # below this the note on the ray model's geometric walk through the glass lists a case
EXIT_OUT_OF_BUDGET = 75
NUMERIC_LOSS_CODES = ("energy_loss", "nyquist")  # warnings that say a result may be wrong
OFF = BenchOptions(extent_apertures=False)
COEFF = 0.5j  # r·t of a 50:50 splitter, both arms (plan §3.3: r = i√R, t = √T)

GRID = GridSpec(n=512, preview_n=512, n_max=2048)
COARSE = GridSpec(n=256, preview_n=256, n_max=1024)
FINE = GridSpec(n=1024, preview_n=1024, n_max=4096)
FINE_CAPPED = GridSpec(
    n=1024, preview_n=1024, n_max=2048
)  # the contract's GRID_N_MAX: a scan of references stays small
QUICK = GridSpec(n=128, preview_n=128, n_max=512)
COMPARE_N = 512
COMPARE_W = 4.0  # compare over ±this many second-moment radii of the reference
QUICK_COMPARE_N = 128

Z0_MM = 100.0  # waist to the lens vertex in S-ML: 50 + 50
BACK_MM = 100.0  # lens vertex to the detector in S-ML: 50 + 50
ARM_B_MM = 300.0  # S-ML's air arm: 50 + 100 + 100 + 50
SEED_Z0_MM, SEED_GAP_MM, SEED_BACK_MM = 30.0, 20.0, 40.0  # the seed's geometry, .omc/research/optical-bench/arch/r.py
ROW_W_MM = 1.0
NOMINAL_BFL_MM = 46.3  # the 587.6 nm value (plan line 759): M1 here is the plan's own defect
M1_OFF_MM = 1.0  # the intensity control's mirror error: 2 zR at M1
SCAN_W = (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
SCAN_GAPS = (5.0, 20.0, 40.0, 45.0, 60.0, 80.0, 100.0)  # far from the focus, mm from the back vertex
SCAN_NEAR = (-5.0, -2.0, -1.0, -0.5, -0.167, -0.05, 0.0, 0.05, 0.167, 0.5, 1.0, 2.0, 5.0)  # from the BFL
TILTS_MRAD = (0.1, 1.0, 5.0)
DECENTRE = (0.5, 0.3)  # mm: a beam only a correct parity can match
CATSEYE_ALPHA_MRAD = 5.0
M2_ALPHA_MRAD = 1.0  # 6.3 fringes across 2w, so the FFT estimator of §6.1 applies
ML_WIDTHS = (0.5, 1.0, 1.5, 2.0, 2.5)
ML_M1_OFFSETS = (-0.5, -0.167, -0.05, 0.05, 0.167, 0.5)
GRID_DEPENDENCE_W = (2.0, 2.5, 3.0)  # the failing range on three grids: is it sampling?


def _grid() -> GridSpec:
    return QUICK if common.quick() else GRID


def _compare_n() -> int:
    return QUICK_COMPARE_N if common.quick() else COMPARE_N


def wrap(phase: Any) -> Any:
    """Into (−π, π]."""
    return np.angle(np.exp(1j * np.asarray(phase)))


# ---- the unfolded reference ------------------------------------------------------------------------------------------


Crossing = tuple[Surface, float]


def crossings(system: LensSystem) -> list[Crossing]:
    """The lens as the file holds it: (surface, z along the travel from the first vertex). ``ValueError`` on what the
    hand-written unfolding does not cover."""
    last = len(system.surfaces) - 2
    z = 0.0
    out: list[Crossing] = []
    for k in range(1, last + 1):
        s = system.surfaces[k]
        if s.kind not in ("STANDARD", "EVENASPH") or s.is_mirror or s.before is not None or s.after is not None:
            raise ValueError(f"{system.name}: surface {k} ({s.kind}) is outside what unfolded_path writes out")
        out.append((replace(s, before=None, after=None, is_stop=False), z))
        z += s.thickness if k < last else 0.0
    return out


def flip(surface: Surface, medium_from: Surface | None, *, keep_sign: bool = False) -> Surface:
    """A surface as a forward file holds it when light crosses it the other way: its sag changes sign and the medium
    after it is the one before it. ``keep_sign`` is the negative control (lens crossed in the wrong orientation)."""
    sign = 1.0 if keep_sign else -1.0
    glass, model = (None, None) if medium_from is None else (medium_from.glass_name, medium_from.model_glass)
    parm = tuple((i, sign * v) for i, v in surface.parm) if surface.kind == "EVENASPH" else surface.parm
    return replace(surface, curv=sign * surface.curv, parm=parm, glass_name=glass, model_glass=model)


def turned(cross: Sequence[Crossing], *, keep_sign: bool = False) -> list[Crossing]:
    """``cross`` walked backwards: flipped surfaces, z again from the first vertex met."""
    total = cross[-1][1]
    return [
        (flip(cross[i][0], cross[i - 1][0] if i > 0 else None, keep_sign=keep_sign), total - cross[i][1])
        for i in range(len(cross) - 1, -1, -1)
    ]


def translate_z(z: float) -> F64:
    m = np.eye(4)
    m[2, 3] = z
    return m


@dataclass(frozen=True)
class MirrorPlane:
    point: tuple[float, float, float]
    normal: tuple[float, float, float]

    def point_image(self, p: F64) -> F64:
        n, m = np.asarray(self.normal), np.asarray(self.point)
        return p - 2.0 * float((p - m) @ n) * n

    def direction_image(self, d: F64) -> F64:
        n = np.asarray(self.normal)
        return d - 2.0 * float(d @ n) * n

    def frame_image(self, frame: F64) -> F64:
        """The right-handed frame of the image of ``frame``: x and y images, z against the image of z, so that light
        coming back along −z runs along +z in the unfolded file."""
        out = np.eye(4)
        out[:3, 0] = self.direction_image(frame[:3, 0])
        out[:3, 1] = self.direction_image(frame[:3, 1])
        out[:3, 2] = -self.direction_image(frame[:3, 2])
        out[:3, 3] = self.point_image(frame[:3, 3])
        return out


def mirror_normal(alpha_mrad: float) -> tuple[float, float, float]:
    """The mirror's normal, tilted about x."""
    a = alpha_mrad * 1e-3
    return (0.0, math.sin(a), math.cos(a))


def chain_system(
    templates: Sequence[Surface], frames: Sequence[F64], name: str, w_mm: float, gcat: tuple[str, ...]
) -> LensSystem:
    """A forward file from surfaces and where they belong: ``thickness`` carries the axial step, ``before`` the rest.
    Written without the bridge; ``surface_frames`` of the result is checked against ``frames``."""
    surfaces = [make_surface(0, thickness=math.inf)]
    pre = np.eye(4)
    for i, (s, f) in enumerate(zip(templates, frames, strict=True)):
        b = np.linalg.inv(pre) @ f
        before = None
        if not np.allclose(b, np.eye(4), atol=1e-14, rtol=0.0):
            before = Decenter(float(b[0, 3]), float(b[1, 3]), *euler_xyz_deg(b[:3, :3]), 0)
        t = float((np.linalg.inv(f) @ frames[i + 1])[2, 3]) if i + 1 < len(frames) else 0.0
        pre = f @ translate_z(t)
        surfaces.append(replace(s, index=i + 1, before=before, after=None, thickness=t, is_stop=i == 0))
    system = build_system(surfaces, name=name, wavelengths_um=(WL_UM,), enpd_mm=2.0 * w_mm, gcat=gcat)
    built = surface_frames(system)
    worst = max(float(np.max(np.abs(np.asarray(built[j + 1].matrix) - f))) for j, f in enumerate(frames))
    if worst > LIMIT_FRAME_MM:
        raise ValueError(f"{name}: unfolded frames are {worst:.3e} mm off where they belong")
    return system


@dataclass(frozen=True)
class Layout:
    """One round trip. Bench: the lens's first vertex at z = 0, light along +z, mirror ``gap`` behind the last vertex,
    the waist ``z0`` before the first vertex and the detector ``back`` before it, on the way back."""

    lens: str
    w_mm: float
    gap: float
    z0: float = Z0_MM
    back: float = BACK_MM
    flat_first: bool = False
    alpha_mrad: float = 0.0
    mirror: bool = True

    @property
    def system(self) -> LensSystem:
        return load_part(self.lens)

    @property
    def first_pass(self) -> list[Crossing]:
        cross = crossings(self.system)
        return turned(cross) if self.flat_first else cross

    @property
    def thickness(self) -> float:
        return self.first_pass[-1][1]

    @property
    def mirror_z(self) -> float:
        return self.thickness + self.gap

    @property
    def plane(self) -> MirrorPlane:
        return MirrorPlane((0.0, 0.0, self.mirror_z), mirror_normal(self.alpha_mrad))


def folded_path(layout: Layout, *, mirror_radius_mm: float | None = None, options: BenchOptions = OFF) -> Any:
    """Through the bridge: forward span, mirror, reverse span (flat side first: the other way round)."""
    system, t = layout.system, layout.thickness
    source = BenchSource(
        LaserSource(WL_UM, (layout.w_mm, layout.w_mm), 0.0, (1.0, 1.0)), frame_at((0, 0, -layout.z0), x=(1, 0, 0))
    )
    pose = rigid(180.0, 0.0, 0.0, (0.0, 0.0, t)) if layout.flat_first else np.eye(4)
    out = ZmxSpan(system, pose, "L", reverse=layout.flat_first)
    back = ZmxSpan(system, pose, "L", reverse=not layout.flat_first)
    mirror = Mirror(layout.plane.point, layout.plane.normal, mirror_radius_mm, "M")
    detector = Detector((0.0, 0.0, -layout.back), (0.0, 0.0, 1.0))
    return build_path_system([out, mirror, back, detector], source, options)


def unfolded_path(layout: Layout, *, keep_sign: bool = False) -> PathSystem:
    """By hand, no bridge: a straight forward file with no mirror. A ``PathSystem`` only so ``run_arm`` reads it out."""
    first = layout.first_pass
    plane = layout.plane
    templates = [s for s, _ in first]
    frames = [translate_z(z) for _, z in first]
    for s, z in turned(first, keep_sign=keep_sign):
        templates.append(s)
        frames.append(plane.frame_image(translate_z(layout.thickness - z)))
    templates.append(make_surface(0))
    frames.append(plane.frame_image(translate_z(-layout.back)))
    system = chain_system(templates, frames, f"unfolded {layout.lens}", layout.w_mm, layout.system.gcat)
    source = LaserSource(WL_UM, (layout.w_mm, layout.w_mm), -layout.z0, (1.0, 1.0))
    return PathSystem(system, source, np.eye(4), PhaseReference(-layout.z0), (), (), 0.0, default_glass(), OFF)


def reverse_alone_paths(layout: Layout) -> tuple[Any, PathSystem]:
    """No mirror: the span walked backwards against its flipped forward copy. Light runs along −z in the file's frame,
    so the bridged path's own frame is the comparison frame."""
    system = layout.system
    t = crossings(system)[-1][1]
    source = BenchSource(
        LaserSource(WL_UM, (layout.w_mm, layout.w_mm), 0.0, (1.0, 1.0)),
        frame_at((0.0, 0.0, t + layout.z0), z=(0.0, 0.0, -1.0), x=(1.0, 0.0, 0.0)),
    )
    bridged = build_path_system(
        [ZmxSpan(system, np.eye(4), "L", reverse=True), Detector((0.0, 0.0, -layout.back), (0.0, 0.0, 1.0))],
        source,
        OFF,
    )
    walked = turned(crossings(system))
    templates = [s for s, _ in walked] + [make_surface(0)]
    frames = [translate_z(z) for _, z in walked] + [translate_z(t + layout.back)]
    laser = LaserSource(WL_UM, (layout.w_mm, layout.w_mm), -layout.z0, (1.0, 1.0))
    file = chain_system(templates, frames, f"forward copy {layout.lens}", layout.w_mm, system.gcat)
    return bridged, PathSystem(file, laser, np.eye(4), PhaseReference(-layout.z0), (), (), 0.0, default_glass(), OFF)


# ---- input fields ----------------------------------------------------------------------------------------------------


def decentred_input(path: PathSystem, grid: GridSpec, xy_mm: tuple[float, float]) -> tuple[Field, PilotState]:
    """The source's TEM00 moved off the axis on its own plane (the waist, so the shift is exact)."""
    mode, pilot = laser_input(path, pipeline(path, grid).input_plane())
    ny, nx = mode.u.shape
    x = (np.arange(nx) - nx // 2) * mode.dx
    y = (np.arange(ny) - ny // 2) * mode.dy
    w = path.source.w0_mm[0]
    x0, y0 = xy_mm
    gain = np.exp((2.0 * x[None, :] * x0 - x0 * x0 + 2.0 * y[:, None] * y0 - y0 * y0) / (w * w))
    return replace(mode, u=(np.asarray(mode.u, np.complex128) * gain).astype(np.complex64)), pilot


# ---- comparing -------------------------------------------------------------------------------------------------------


def power(f: Field) -> float:
    u = np.asarray(f.u)
    return float((u.real.astype(np.float64) ** 2 + u.imag.astype(np.float64) ** 2).sum() * f.dx * f.dy)


def beam_extent(f: Field) -> tuple[float, float]:
    """Largest second-moment radius (w = 2σ) and the distance of the centroid from the frame origin."""
    intensity = np.abs(np.asarray(f.u, np.complex128)) ** 2
    total = float(intensity.sum())
    if total <= 0.0:
        return 0.0, 0.0
    ny, nx = intensity.shape
    x, y = (np.arange(nx) - nx // 2) * f.dx, (np.arange(ny) - ny // 2) * f.dy
    cx, cy = float(intensity.sum(0) @ x) / total, float(intensity.sum(1) @ y) / total
    vx = float(intensity.sum(0) @ (x - cx) ** 2) / total
    vy = float(intensity.sum(1) @ (y - cy) ** 2) / total
    return 2.0 * math.sqrt(max(vx, vy)), math.hypot(cx, cy)


def flip_rows(a: NDArray) -> NDArray:
    """η → −η on the (j − N//2)·dy grid: pixel j takes pixel N − j, the row j = 0 stays."""
    return np.roll(a[::-1, :], 1, axis=0)


def on_grid(f: Field, half_mm: float, n: int, pitch_scale: float = 1.0) -> C128:
    """The whole field (residual and reference) on ±``half_mm`` around its frame's origin, in its frame.
    ``pitch_scale`` reads the field on a wrong grid: the estimator's negative control."""
    d = 2.0 * half_mm / n
    det = cp.Detector(f.frame, n, n, d * pitch_scale, d * pitch_scale)
    return cp.evaluate_arm(cp.Arm(f, 0.0), det).u()


def compare_fields(
    folded: Field, reference: Field, *, reflected: bool = True, pitch_scale: float = 1.0, n: int | None = None
) -> dict[str, Any]:
    """``folded`` against ``reference`` at one plane: rel L2 of ``|u|²``, complex rel L2 after a free piston, power."""
    n = _compare_n() if n is None else n
    w, centre = beam_extent(reference)
    half = COMPARE_W * w + centre
    a = on_grid(folded, half, n, pitch_scale)
    a = flip_rows(a) if reflected else a
    b = on_grid(reference, half, n)
    ia, ib = np.abs(a) ** 2, np.abs(b) ** 2
    overlap = complex(np.sum(a * np.conj(b)))
    unit = overlap / abs(overlap) if abs(overlap) > 0.0 else 1.0 + 0.0j
    p_f, p_r = power(folded), power(reference)
    return {
        "rel_i": float(np.linalg.norm(ia - ib) / np.linalg.norm(ib)),
        "rel_c": float(np.linalg.norm(a * np.conj(unit) - b) / np.linalg.norm(b)),
        "piston_rad": float(np.angle(unit)),
        "power_dev": abs(p_f / p_r - 1.0),
        "power_folded": p_f,
        "power_reference": p_r,
        "n_folded": folded.u.shape[0],
        "n_reference": reference.u.shape[0],
        "dx_folded": folded.dx,
        "dx_reference": reference.dx,
        "rep_folded": folded.representation,
        "rep_reference": reference.representation,
    }


def frame_error(folded: Frame, reference: Frame, plane: MirrorPlane) -> float:
    """Worst distance between the image of a folded field frame and the reference's, with y′ = z′ × x′ on the folded
    side: its image is −y of the reference. This is the claim behind ``flip_rows``."""
    f, r = np.asarray(folded.matrix, np.float64), np.asarray(reference.matrix, np.float64)
    errors = (
        plane.direction_image(f[:3, 0]) - r[:3, 0],
        plane.direction_image(f[:3, 1]) + r[:3, 1],
        plane.direction_image(f[:3, 2]) - r[:3, 2],
        plane.point_image(f[:3, 3]) - r[:3, 3],
    )
    return max(float(np.max(np.abs(e))) for e in errors)


def plane_labels(layout: Layout) -> dict[str, tuple[float, bool]]:
    """{name: (s, after the mirror)}; s counts the vertex path from the first vertex, on both sides."""
    t, gap = layout.thickness, layout.gap
    s_m = t + gap
    near = min(5.0, 0.25 * gap)
    return {
        "before_mirror": (s_m - near, False),
        "after_mirror": (s_m + near, True),
        "before_reentry": (s_m + gap - min(1.0, 0.1 * gap), True),
        "in_glass": (s_m + gap + 0.5 * t, True),
        "past_exit": (s_m + gap + t + 1.0, True),
    }


def codes(warnings: Sequence[tuple[str, str]]) -> list[str]:
    return list(dict.fromkeys(code for code, _ in warnings))


def loud(warnings: Sequence[str]) -> bool:
    return any(code in NUMERIC_LOSS_CODES for code in warnings)


def phase_vs_rays(f: Field, layout: Layout) -> float | None:
    """``|u|²``-weighted RMS of a field's whole phase against the OPL of the plain ray kernel, piston removed, for a
    round beam on LA1131, convex side first. Which side of a complex difference is wrong: this owes nothing to either
    build. ``None`` where the rays cross (no OPL per radius) or the field is empty."""
    if layout.lens != LA1131 or layout.flat_first or layout.alpha_mrad != 0.0 or power(f) <= 0.0:
        return None
    h = np.linspace(1e-4, 3.6, 1081) * layout.w_mm
    y_out, opl = double_pass_rays(h, la1131(), layout.z0, layout.gap, layout.back)
    r_out = np.abs(y_out)
    if not np.all(np.diff(r_out) > 0.0):
        return None
    w, _ = beam_extent(f)
    half = COMPARE_W * w
    n = _compare_n()
    u = on_grid(f, half, n)
    axis = (np.arange(n) - n // 2) * (2.0 * half / n)
    r = np.hypot(axis[None, :], axis[:, None])
    inside = r <= r_out[-1]
    rest = u * np.exp(1j * K_PER_MM * np.interp(r, r_out, opl))
    piston = float(np.angle(complex(rest[inside].sum())))
    weight = (np.abs(u) ** 2) * inside
    remainder = np.angle(rest * np.exp(-1j * piston))
    return math.sqrt(float((weight * remainder**2).sum() / weight.sum()))


def run_pair(layout: Layout, grid: GridSpec, model: str, decentre: tuple[float, float] | None) -> tuple[Any, ArmField]:
    """(bridged folded arm, or the rejection) and the unfolded arm, from the same input."""
    path = folded_path(layout)
    reference_path = unfolded_path(layout)
    start = None if decentre is None else decentred_input(reference_path, grid, decentre)
    reference = run_arm(reference_path, grid, model, input_field=start)
    if isinstance(reference, BridgeRejected):
        raise RuntimeError(f"the reference must run: {reference}")
    if isinstance(path, BridgeRejected):
        return path, reference
    start = None if decentre is None else decentred_input(path, grid, decentre)
    return run_arm(path, grid, model, input_field=start), reference


def round_trip(
    layout: Layout,
    grid: GridSpec | None = None,
    *,
    model: str = "ray",
    decentre: tuple[float, float] | None = None,
    planes: bool = False,
) -> dict[str, Any]:
    """One folded path against its reference, at the end plane and optionally at ``plane_labels``."""
    grid = _grid() if grid is None else grid
    arm, reference = run_pair(layout, grid, model, decentre)
    row: dict[str, Any] = {
        "lens": layout.lens,
        "w_mm": layout.w_mm,
        "gap_mm": layout.gap,
        "z0_mm": layout.z0,
        "back_mm": layout.back,
        "flat_first": layout.flat_first,
        "alpha_mrad": layout.alpha_mrad,
        "model": model,
        "decentre_mm": decentre,
        "grid_n": grid.n,
        "warnings_reference": codes(reference.warnings),
    }
    if isinstance(arm, BridgeRejected):
        row.update({"rejected": arm.code, "reason": arm.reason, "rel_i": 1.0, "rel_c": 1.0, "power_dev": 1.0})
        row.update({"fails": True, "silent": False})
        return row
    row.update(compare_fields(arm.field_path, reference.field_path))
    if decentre is None:
        row["phase_rays_folded_rad"] = phase_vs_rays(arm.field_path, layout)
        row["phase_rays_reference_rad"] = phase_vs_rays(reference.field_path, layout)
    row["warnings"] = codes(arm.warnings)
    row["warning_text"] = [f"{c}: {t}" for c, t in arm.warnings if c in NUMERIC_LOSS_CODES][:6]
    row["frame_err_mm"] = frame_error(arm.field_path.frame, reference.field_path.frame, layout.plane)
    row["opl_err_mm"] = abs(arm.opl_mm - reference.opl_mm)
    row["end_relative_in"] = row["power_folded"] / (0.5 * math.pi * layout.w_mm**2)
    row["fails"] = bool(row["rel_i"] > LIMIT_I or row["power_dev"] > LIMIT_P)
    row["silent"] = bool(row["fails"] and not loud(row["warnings"]))
    if planes:
        row["planes"] = {}
        for name, (s, after) in plane_labels(layout).items():
            f, r = arm.cache.at(s), reference.cache.at(s)
            entry = compare_fields(f, r, reflected=after)
            entry["s_mm"] = s
            entry["frame_err_mm"] = (
                frame_error(f.frame, r.frame, layout.plane)
                if after
                else float(np.max(np.abs(np.asarray(f.frame.matrix) - np.asarray(r.frame.matrix))))
            )
            row["planes"][name] = entry
        for key in ("rel_i", "power_dev"):
            row[f"{key}_worst"] = max(row[key], *(e[key] for e in row["planes"].values()))
    return row


def reverse_alone(layout: Layout, grid: GridSpec | None = None) -> dict[str, Any]:
    """The reverse span with no mirror, at the end plane and in the glass."""
    grid = _grid() if grid is None else grid
    bridged, copy = reverse_alone_paths(layout)
    row: dict[str, Any] = {"lens": layout.lens, "w_mm": layout.w_mm, "grid_n": grid.n}
    if isinstance(bridged, BridgeRejected):
        row.update({"rejected": bridged.code, "reason": bridged.reason, "rel_i": 1.0, "power_dev": 1.0, "rel_c": 1.0})
        return row
    arm, reference = run_arm(bridged, grid), run_arm(copy, grid)
    if isinstance(arm, BridgeRejected) or isinstance(reference, BridgeRejected):
        row.update({"rejected": "pipeline", "reason": str((arm, reference)), "rel_i": 1.0, "power_dev": 1.0})
        row["rel_c"] = 1.0
        return row
    row.update(compare_fields(arm.field_path, reference.field_path, reflected=False))
    row["warnings"] = codes(arm.warnings)
    row["opl_err_mm"] = abs(arm.opl_mm - reference.opl_mm)
    middle = 0.5 * crossings(layout.system)[-1][1]
    inside = compare_fields(arm.cache.at(middle), reference.cache.at(middle), reflected=False)
    row["in_glass_rel_i"] = inside["rel_i"]
    row["in_glass_rel_c"] = inside["rel_c"]
    row["rel_i_worst"] = max(row["rel_i"], inside["rel_i"])
    return row


# ---- independent references: ABCD and an own ray kernel --------------------------------------------------------


@dataclass(frozen=True)
class Singlet:
    """A plano-convex lens, convex side first, in plain numbers."""

    curv: float
    thickness: float
    n: float


def nbk7_index(wl_um: float) -> float:
    """Sellmeier from the bundled fixture record, not through the glass provider."""
    records = json.loads((common.REPO / "tests" / "data" / "glass_fixture.json").read_text(encoding="utf-8"))
    c = next(r["record"]["coefficients"] for r in records if r["record"]["name"] == "N-BK7")
    lam2 = wl_um * wl_um
    return math.sqrt(1.0 + c[0] + sum(c[i] * lam2 / (lam2 - c[i + 1]) for i in range(1, len(c) - 1, 2)))


def la1131() -> Singlet:
    s1 = load_part(LA1131).surfaces[1]
    return Singlet(s1.curv, s1.thickness, nbk7_index(WL_UM))


def free_space(d: float) -> F64:
    return np.array([[1.0, d], [0.0, 1.0]])


def lens_forward(lens: Singlet) -> F64:
    """Reduced ABCD, convex side first, then the flat face."""
    return free_space(lens.thickness / lens.n) @ np.array([[1.0, 0.0], [-(lens.n - 1.0) * lens.curv, 1.0]])


def lens_backward(lens: Singlet) -> F64:
    return np.array([[1.0, 0.0], [-(lens.n - 1.0) * lens.curv, 1.0]]) @ free_space(lens.thickness / lens.n)


def double_pass_abcd(lens: Singlet, z0: float, gap: float, back: float) -> F64:
    return free_space(back) @ lens_backward(lens) @ free_space(2.0 * gap) @ lens_forward(lens) @ free_space(z0)


def on_axis_factor(m: F64, w0_mm: float) -> complex:
    """``U(0)/U_waist(0)`` of a round TEM00 through reduced ABCD ``m``: ``1/(A + B/q0)``, q0 = i·zR. For free space its
    phase is +atan(z/zR), the Gouy phase of D18."""
    z_r = math.pi * w0_mm * w0_mm / WL_MM
    return 1.0 / (m[0, 0] + m[0, 1] / (1j * z_r))


def beam_radius_abcd(m: F64, w0_mm: float) -> float:
    z_r = math.pi * w0_mm * w0_mm / WL_MM
    q0 = 1j * z_r
    q_inv = (m[1, 0] * q0 + m[1, 1]) / (m[0, 0] * q0 + m[0, 1])
    return math.sqrt(-WL_MM / (math.pi * q_inv.imag))


def _snell(dy: F64, dz: F64, ny: F64, nz: F64, n1: float, n2: float) -> tuple[F64, F64]:
    """Vector Snell in (y, z); (ny, nz) is the unit normal against the ray."""
    cos_i = -(dy * ny + dz * nz)
    r = n1 / n2
    a = r * cos_i - np.sqrt(1.0 - r * r * (1.0 - cos_i * cos_i))
    return r * dy + a * ny, r * dz + a * nz


def double_pass_rays(
    h: F64, lens: Singlet, z0: float, gap: float, back: float, *, no_glass: bool = False
) -> tuple[F64, F64]:
    """(signed height at the detector, OPL) of rays parallel to the axis at the waist plane, height ``h``, through the
    singlet, the flat mirror and back, in plain numpy on the unfolded line. ``no_glass`` is a negative control."""
    n = 1.0 if no_glass else lens.n
    r = 1.0 / lens.curv
    t_c = lens.thickness
    zero = np.zeros_like(h)
    z1 = r - np.sqrt(r * r - h * h)
    dy, dz = _snell(zero, zero + 1.0, h / r, (z1 - r) / r, 1.0, n)
    opl = z0 + z1
    t = (t_c - z1) / dz
    y = h + t * dy
    opl = opl + n * t
    dy, dz = _snell(dy, dz, zero, zero - 1.0, n, 1.0)
    t = 2.0 * gap / dz
    y = y + t * dy
    opl = opl + t
    dy, dz = _snell(dy, dz, zero, zero - 1.0, 1.0, n)
    z = t_c + 2.0 * gap
    vertex = z + t_c
    centre = vertex - r
    b = y * dy + (z - centre) * dz
    c = y * y + (z - centre) ** 2 - r * r
    t = -b + np.sqrt(b * b - c)
    y = y + t * dy
    z = z + t * dz
    opl = opl + n * t
    dy, dz = _snell(dy, dz, -y / r, -(z - centre) / r, n, 1.0)
    t = (vertex + back - z) / dz
    return y + t * dy, opl + t


@dataclass(frozen=True, eq=False)
class RayMaps:
    """Ray estimate of the two arms on detector pixels (radial), arm a through the lens, arm b in air."""

    i_a: F64
    i_b: F64
    opd_mm: F64
    v: float
    monotonic: bool


def ray_maps(det: cp.Detector, lens: Singlet, w_mm: float, gap: float, *, z0: float = Z0_MM, back: float = BACK_MM):
    """``I_a`` by energy along the rays, ``I_b`` a Gaussian of ``w_mm``, OPD from the OPL at each pixel's radius."""
    h = np.linspace(1e-4, 3.6, 1081) * w_mm
    y_out, opl = double_pass_rays(h, lens, z0, gap, back)
    r_out = np.abs(y_out)
    monotonic = bool(np.all(np.diff(r_out) > 0.0))
    x_axis, y_axis = det.axes_xy()
    r = np.hypot(x_axis[None, :], y_axis[:, None])
    gain = (h / r_out) * (np.gradient(h) / np.gradient(r_out))
    profile = np.exp(-2.0 * h * h / (w_mm * w_mm)) * np.abs(gain)
    i_a = np.interp(r, r_out, profile, right=0.0) if monotonic else np.full_like(r, np.nan)
    i_b = np.exp(-2.0 * r * r / (w_mm * w_mm))
    opd = np.interp(r, r_out, opl) - ARM_B_MM if monotonic else np.full_like(r, np.nan)
    v = math.nan
    if monotonic:
        mutual = np.sqrt(i_a * i_b) * np.exp(-1j * K_PER_MM * opd)
        v = float(2.0 * abs(complex(mutual.sum())) / float((i_a + i_b).sum()))
    return RayMaps(i_a, i_b, opd, v, monotonic)


def kernel_vs_trace(layout: Layout, heights: Sequence[float]) -> dict[str, float]:
    """The plain kernel against ``trace`` on the unfolded file and on the bridged path: heights and OPL at the end."""
    h = np.asarray(heights, np.float64)
    y_out, opl = double_pass_rays(h, la1131(), layout.z0, layout.gap, layout.back)
    out: dict[str, float] = {}
    for name, path in (("unfolded", unfolded_path(layout)), ("bridged", folded_path(layout))):
        s0 = -layout.z0
        rays = RayBundle(
            np.column_stack([np.zeros_like(h), h, np.full_like(h, s0)]),
            np.tile(np.array([0.0, 0.0, 1.0]), (h.size, 1)),
            WL_UM,
        )
        free = replace(path.system, surfaces=tuple(replace(s, apertures=()) for s in path.system.surfaces))
        result = trace(free, rays, default_glass())
        out[f"{name}_height_mm"] = float(np.max(np.abs(np.abs(result.pos[-1, :, 1]) - np.abs(y_out))))
        out[f"{name}_opl_mm"] = float(np.max(np.abs(result.opl[-1] - opl)))
    return out


def reference_checks(layout: Layout, grid: GridSpec | None = None) -> dict[str, Any]:
    """The unfolded reference alone: against ABCD, against the rays, on two grids. Nothing here touches the bridge."""
    grid = _grid() if grid is None else grid
    finer = COARSE if common.quick() else FINE_CAPPED
    a = run_arm(unfolded_path(layout), grid)
    b = run_arm(unfolded_path(layout), finer)
    thin = run_arm(unfolded_path(layout), grid, "thin")
    fa, fb = a.field_path, b.field_path
    w, _ = beam_extent(fa)
    half = COMPARE_W * w
    n = _compare_n()
    ua, ub = on_grid(fa, half, n), on_grid(fb, half, n)
    ia, ib = np.abs(ua) ** 2, np.abs(ub) ** 2
    it = np.abs(on_grid(thin.field_path, half, n)) ** 2
    unit = complex(np.sum(ua * np.conj(ub)))
    unit = unit / abs(unit)
    lens = la1131()
    det = cp.Detector(fa.frame, n, n, 2.0 * half / n, 2.0 * half / n)
    rays = ray_maps(det, lens, layout.w_mm, layout.gap, z0=layout.z0, back=layout.back)
    m = double_pass_abcd(lens, layout.z0, layout.gap, layout.back)
    w_abcd = beam_radius_abcd(m, layout.w_mm)
    x_axis, y_axis = det.axes_xy()
    r2 = x_axis[None, :] ** 2 + y_axis[:, None] ** 2
    gauss = np.exp(-2.0 * r2 / (w_abcd * w_abcd)) * (layout.w_mm / w_abcd) ** 2
    at_return = free_space(2.0 * layout.gap + lens.thickness / lens.n) @ lens_forward(lens) @ free_space(layout.z0)
    w_return = beam_radius_abcd(at_return, layout.w_mm)
    row = {
        "w_mm": layout.w_mm,
        "gap_mm": layout.gap,
        "z0_mm": layout.z0,
        "back_mm": layout.back,
        "w_at_second_crossing_mm": w_return,
        "glass_fresnel_number": w_return * w_return / (WL_MM / lens.n * lens.thickness),
        "thin_rel_i": float(np.linalg.norm(ia - it) / np.linalg.norm(it)),
        "gauss_abcd_rel_i_thin": float(np.linalg.norm(it - gauss) / np.linalg.norm(gauss)),
        "warnings": codes(a.warnings),
        "grid_n": [grid.n, finer.n],
        "convergence_rel_i": float(np.linalg.norm(ia - ib) / np.linalg.norm(ib)),
        "convergence_rel_c": float(np.linalg.norm(ua * np.conj(unit) - ub) / np.linalg.norm(ub)),
        "power_vs_input": power(fa) / (0.5 * math.pi * layout.w_mm**2),
        "w_second_moment_mm": w,
        "w_abcd_mm": w_abcd,
        "gauss_abcd_rel_i": float(np.linalg.norm(ia - gauss) / np.linalg.norm(ia)),
        "rays_rel_i": float(np.linalg.norm(ia - rays.i_a) / np.linalg.norm(ia)) if rays.monotonic else None,
        "rays_monotonic": rays.monotonic,
        "phase_rays_rad": phase_vs_rays(fa, layout),
    }
    return row


# ---- Michelson + LA1131 ----------------------------------------------------------------------------------------------


def with_part(scene: Scene, part_id: str, **changes: Any) -> Scene:
    return replace(scene, parts=tuple(replace(p, **changes) if p.id == part_id else p for p in scene.parts))


def scaled_ml(w_mm: float) -> Scene:
    """S-ML with another w0: BS and mirrors keep r/w = 8, the detector ±3w, the lens stays what it is."""
    scene = resolved(s_ml())
    parts = tuple(replace(p, radius_mm=8.0 * w_mm) if p.id in ("BS", "M1", "M2") else p for p in scene.parts)
    detector = replace(scene.detector, half_width_mm=3.0 * w_mm)
    source = replace(scene.source, w_mm=w_mm)
    return replace(scene, parts=parts, source=source, detectors=(detector,))


def m1_moved(scene: Scene, delta_mm: float) -> Scene:
    x, y, z = scene.part("M1").position
    return with_part(scene, "M1", position=(x, y + delta_mm, z))


def m1_gap(scene: Scene) -> float:
    """M1 behind the lens's back vertex, from the scene's own numbers."""
    return scene.part("M1").position[1] - scene.part("LA").position[1] - la1131().thickness


def compose_detector(scene: Scene) -> cp.Detector:
    d = scene.detector
    m = frame_at(d.position, d.normal, d.u_axis)
    pitch = 2.0 * d.half_width_mm / d.n_px
    return cp.Detector(Frame(tuple(tuple(float(v) for v in row) for row in m)), d.n_px, d.n_px, pitch, pitch)


@dataclass(frozen=True, eq=False)
class Michelson:
    """Both arms on the detector. ``at`` holds ``ArmAtDetector`` for arm a (lens) and arm b (air)."""

    arms: tuple[ArmField, ArmField]
    at: tuple[cp.ArmAtDetector, cp.ArmAtDetector]
    det: cp.Detector

    @property
    def mutual(self) -> C128:
        return cp.pair_mutual(*self.at)

    @property
    def i_a(self) -> F64:
        return self.at[0].intensity()

    @property
    def i_b(self) -> F64:
        return self.at[1].intensity()

    @property
    def v(self) -> float:
        return v_mutual(self.mutual, self.i_a, self.i_b)

    def intensity(self, step: int = 0) -> F64:
        """``|U_a e^{i·step·π/2} + U_b|²``."""
        return np.abs(self.at[0].u() * np.exp(0.5j * math.pi * step) + self.at[1].u()) ** 2

    @property
    def chief_gap_mm(self) -> float:
        a, b = (np.asarray(arm.field.frame.matrix)[:3, 3] for arm in self.arms)
        return float(np.linalg.norm(a - b))


def run_michelson(scene: Scene, grid: GridSpec, decentre: tuple[float, float] | None = None) -> Any:
    """A ``Michelson``, or the ``BridgeRejected`` of the arm that has no path."""
    scene = resolved(scene)
    det = compose_detector(scene)
    arms = []
    for arm in scene.arms:
        path = arm_path(scene, arm)
        if isinstance(path, BridgeRejected):
            return path
        start = None if decentre is None else decentred_input(path, grid, decentre)
        field_arm = run_arm(path, grid, input_field=start)
        if isinstance(field_arm, BridgeRejected):
            return field_arm
        arms.append(field_arm)
    at = tuple(cp.evaluate_arm(cp.Arm(a.field, a.opl_mm, COEFF), det) for a in arms)
    return Michelson((arms[0], arms[1]), at, det)  # type: ignore[arg-type]


def phase_against_rays(mutual: C128, opd_ray_mm: F64) -> tuple[float, float]:
    """(piston, |M|-weighted RMS) of ``arg M`` against ``−k·OPD_ray``."""
    rest = mutual * np.exp(1j * K_PER_MM * opd_ray_mm)
    piston = float(np.angle(complex(rest.sum())))
    weight = np.abs(rest)
    total = float(weight.sum())
    if total <= 0.0:  # an arm that lost all its power: no phase to speak of
        return 0.0, math.nan
    remainder = np.angle(rest * math.cos(piston) - 1j * rest * math.sin(piston))
    return piston, math.sqrt(float((weight * remainder**2).sum()) / total)


def michelson_row(scene: Scene, grid: GridSpec, name: str) -> dict[str, Any]:
    """V, phase and piston of one on-axis S-ML against the rays and ABCD."""
    run = run_michelson(scene, grid)
    row: dict[str, Any] = {"case": name, "grid_n": grid.n}
    if isinstance(run, BridgeRejected):
        row.update({"rejected": run.code, "reason": run.reason})
        return row
    resolved_scene = resolved(scene)
    lens = la1131()
    w = resolved_scene.source.w_mm
    gap = m1_gap(resolved_scene)
    rays = ray_maps(run.det, lens, w, gap)
    mutual = run.mutual
    piston, rms = phase_against_rays(mutual, rays.opd_mm) if rays.monotonic else (math.nan, math.nan)
    factor_a = on_axis_factor(double_pass_abcd(lens, Z0_MM, gap, BACK_MM), w)
    factor_b = on_axis_factor(free_space(ARM_B_MM), w)
    expected = float(np.angle(factor_a / factor_b))
    steps = [run.intensity(k) for k in range(4)]
    area = four_step(*(s.sum() for s in steps))
    pixels = four_step(*steps)
    lit = run.i_a + run.i_b >= 0.1 * float((run.i_a + run.i_b).max())
    # The row's first half on the bench's own arm: BS fold and all. Two reflections, so no flip; a round beam anyway.
    straight = run_arm(unfolded_path(Layout(LA1131, w, gap)), grid)
    against = compare_fields(run.arms[0].field, straight.field_path, reflected=False)
    row["arm_vs_unfolded"] = {k: against[k] for k in ("rel_i", "rel_c", "power_dev")}
    row.update(
        {
            "w_mm": w,
            "gap_mm": gap,
            "v": run.v,
            "v_ray": rays.v,
            "v_dev": abs(run.v / rays.v - 1.0) if rays.monotonic else None,
            "phase_rms_rad": rms,
            "piston_rad": piston,
            "piston_abcd_rad": expected,
            "piston_err_rad": abs(float(wrap(piston - expected))) if rays.monotonic else None,
            "four_step_v": float(area.v),
            "four_step_v_dev": abs(float(area.v) / run.v - 1.0) if run.v > 0.0 else 1.0,
            "four_step_phase_err_rad": abs(float(wrap(area.phase - np.angle(complex(mutual.sum()))))),
            "four_step_pixel_err_rad": float(np.max(np.abs(wrap(pixels.phase - np.angle(mutual)))[lit])),
            "power_a": power(run.arms[0].field),
            "power_b": power(run.arms[1].field),
            "power_dev": abs(power(run.arms[0].field) / power(run.arms[1].field) - 1.0),
            "opl_a_mm": run.arms[0].opl_mm,
            "opl_b_mm": run.arms[1].opl_mm,
            "chief_gap_a_mm": run.arms[0].chief_gap_mm,
            "chief_gap_b_mm": run.arms[1].chief_gap_mm,
            "field_n_a": run.arms[0].field.u.shape[0],
            "field_dx_a": run.arms[0].field.dx,
            "rep_a": run.arms[0].field.representation,
            "warnings_a": codes(run.arms[0].warnings),
            "warnings_b": codes(run.arms[1].warnings),
            "at_warnings": [run.at[0].warnings, run.at[1].warnings],
            "w_a_abcd_mm": beam_radius_abcd(double_pass_abcd(lens, Z0_MM, gap, BACK_MM), w),
        }
    )
    return row


def four_step_by_moving_m2(grid: GridSpec) -> dict[str, Any]:
    """§6.2's 4-step with M2 really moved by λ/8 per step and arm b built again: intensities only, through the geometry.
    The arithmetic step in ``michelson_row`` cannot see an OPL that ignores a part's position; this one can."""
    scene = resolved(s_ml())
    run = run_michelson(scene, grid)
    u_a = run.at[0].u()
    sums = []
    for k in range(4):
        moved = with_part(scene, "M2", position=(0.0, 0.0, 100.0 + k * WL_MM / 8.0))
        arm_b = run_arm(arm_path(moved, moved.arms[1]), grid)
        u_b = cp.evaluate_arm(cp.Arm(arm_b.field, arm_b.opl_mm, COEFF), run.det).u()
        sums.append(float((np.abs(u_a + u_b) ** 2).sum()))
    area = four_step(*sums)
    return {
        "v": float(area.v),
        "v_mutual": run.v,
        "v_dev": abs(float(area.v) / run.v - 1.0) if run.v > 0.0 else 1.0,
        "phase_rad": float(area.phase),
        "phase_mutual_rad": float(np.angle(complex(run.mutual.sum()))),
        "phase_err_rad": abs(float(wrap(area.phase - np.angle(complex(run.mutual.sum()))))),
    }


def unfolded_michelson_v(w_mm: float, gap: float, grid: GridSpec, half_mm: float, n: int) -> float:
    """V of S-ML with arm a through the hand-written unfolded file and arm b its plain air path, for the failing range:
    which side of the folded-vs-rays difference is wrong. On axis and round, so the parity of the arrays is moot."""
    layout = Layout(LA1131, w_mm, gap)
    arm_a = run_arm(unfolded_path(layout), grid)
    air = build_system(
        [
            make_surface(0, thickness=math.inf),
            make_surface(1, thickness=ARM_B_MM - Z0_MM, is_stop=True),
            make_surface(2),
        ],
        name="air arm",
        wavelengths_um=(WL_UM,),
        enpd_mm=2.0 * w_mm,
    )
    laser = LaserSource(WL_UM, (w_mm, w_mm), -Z0_MM, (1.0, 1.0))
    arm_b = run_arm(PathSystem(air, laser, np.eye(4), PhaseReference(-Z0_MM), (), (), 0.0, default_glass(), OFF), grid)
    d = 2.0 * half_mm / n
    a = cp.evaluate_arm(cp.Arm(arm_a.field_path, arm_a.opl_mm), cp.Detector(arm_a.field_path.frame, n, n, d, d))
    b = cp.evaluate_arm(cp.Arm(arm_b.field_path, arm_b.opl_mm), cp.Detector(arm_b.field_path.frame, n, n, d, d))
    return v_mutual(cp.pair_mutual(a, b), a.intensity(), b.intensity())


def catseye_decentred(grid: GridSpec) -> dict[str, Any]:
    """A cat's eye inverts: arms apart by 2d, V = exp(−(2d)²/(2w²)) = exp(−2d²/w²) with no phase across them."""
    scene = resolved(s_ml())
    run = run_michelson(scene, grid, DECENTRE)
    if isinstance(run, BridgeRejected):
        return {"rejected": run.code, "reason": run.reason}
    w = scene.source.w_mm
    d2 = DECENTRE[0] ** 2 + DECENTRE[1] ** 2
    expected = math.exp(-2.0 * d2 / (w * w))
    return {
        "decentre_mm": DECENTRE,
        "v": run.v,
        "v_analytic": expected,
        "v_dev": abs(run.v / expected - 1.0),
        "v_if_no_inversion": 1.0,
    }


def catseye_tilted(grid: GridSpec, alpha_mrad: float = CATSEYE_ALPHA_MRAD) -> dict[str, Any]:
    """M1 tilted on the focus: the beam shifts by 2α·EFL and stays parallel, so V = exp(−d²/(2w²)) and no fringes."""
    scene = resolved(s_ml())
    a = alpha_mrad * 1e-3
    run = run_michelson(with_part(scene, "M1", normal=(0.0, -math.cos(a), -math.sin(a))), grid)
    if isinstance(run, BridgeRejected):
        return {"rejected": run.code, "reason": run.reason}
    efl = lens_values(LensRule(MIRROR_AT_BFL, LA1131, WL_UM, {})).efl_mm
    w = scene.source.w_mm
    shift = 2.0 * a * efl
    expected = math.exp(-shift * shift / (2.0 * w * w))
    plane = linear_phase_fit(run.mutual, run.det.dx, run.det.dy)
    fringes = 2.0 * w * math.hypot(plane.fx_per_mm, plane.fy_per_mm)
    return {
        "alpha_mrad": alpha_mrad,
        "shift_mm": run.chief_gap_mm,
        "shift_expected_mm": shift,
        "shift_err_mm": abs(run.chief_gap_mm - shift),
        "v": run.v,
        "v_analytic": expected,
        "v_dev": abs(run.v / expected - 1.0),
        "fringes_across_2w": fringes,
        "fringes_if_plain_mirror": 2.0 * w * 2.0 * math.sin(a) / WL_MM,
        "phase_rms_rad": plane.rms_rad,
    }


def fringes_with_m2_tilted(
    grid: GridSpec, alpha_mrad: float = M2_ALPHA_MRAD, *, b_scale: float = 1.0
) -> dict[str, Any]:
    """§6.2 from the intensity map alone: M2 tilted, FFT peak for the spacing, complex demodulation for V, beam shear
    divided out. ``b_scale`` scales arm b's amplitude, a known answer for this estimator."""
    a = alpha_mrad * 1e-3
    scene = with_part(resolved(s_ml()), "M2", normal=(0.0, math.sin(a), -math.cos(a)))
    run = run_michelson(scene, grid)
    if isinstance(run, BridgeRejected):
        return {"rejected": run.code, "reason": run.reason}
    at_b = replace(run.at[1], coeff=b_scale * run.at[1].coeff)
    i_a, i_b = run.at[0].intensity(), at_b.intensity()
    total = np.abs(run.at[0].u() + at_b.u()) ** 2
    estimate = fft_peak(total, run.det.dx, run.det.dy, i_a + i_b)
    demod = demodulate(total, run.det.dx, run.det.dy, (estimate.fx_per_mm, estimate.fy_per_mm), i_a + i_b)
    w = scene.source.w_mm
    shear = run.chief_gap_mm
    overlap = math.exp(-shear * shear / (2.0 * w * w))
    spacing = WL_UM / (2.0 * math.sin(a))
    return {
        "alpha_mrad": alpha_mrad,
        "period_um": estimate.period_um,
        "period_expected_um": spacing,
        "period_dev": abs(estimate.period_um / spacing - 1.0),
        "n_fringes": estimate.n_fringes,
        "px_per_fringe": estimate.px_per_fringe,
        "method": estimate.method,
        "shear_mm": shear,
        "v_area": demod.area_visibility() / overlap,
        "v_overlap": overlap,
    }


def sign_test() -> dict[str, float]:
    """Preamble's sign test: a converging f = 100 mm PARAXIAL lens focuses at +100 mm, and the phase just past it is
    ``+k·r²/(2f)`` under D18 (phase = −k0·OPL)."""
    f = 100.0
    system = build_system(
        [make_surface(0, thickness=math.inf), paraxial_surface(1, f, 2.0 * f, is_stop=True), make_surface(2)],
        name="sign",
        wavelengths_um=(WL_UM,),
        enpd_mm=2.0,
    )
    laser = LaserSource(WL_UM, (1.0, 1.0), -10.0, (1.0, 1.0))
    path = PathSystem(system, laser, np.eye(4), PhaseReference(-10.0), (), (), 0.0, default_glass(), OFF)
    arm = run_arm(path, GridSpec(n=256, preview_n=256, n_max=1024))
    s_values = np.linspace(95.0, 105.0, 41)
    peaks = [float(np.max(np.abs(np.asarray(arm.cache.at(float(s)).u)) ** 2)) for s in s_values]
    focus = float(s_values[int(np.argmax(peaks))])
    near = arm.cache.at(1.0)
    n = 64
    half = 0.5
    u = on_grid(near, half, n)
    r = 12 * 2.0 * half / n  # 12 pixels off the frame's origin, under π of phase
    measured = float(np.angle(u[n // 2, n // 2 + 12] * np.conj(u[n // 2, n // 2])))
    expected = K_PER_MM * r * r / (2.0 * (f - 1.0))  # the plane is 1 mm past the lens: it converges over f − 1
    return {"focus_s_mm": focus, "phase_mm": r, "phase_measured_rad": measured, "phase_expected_rad": expected}


def insensitivity(bfl: float, grid: GridSpec | None = None) -> dict[str, Any]:
    """What ``|u|²`` alone would let through: M1 on the 587.6 nm BFL, against a reference with M1 on the 632.8 nm one.
    A number for the report, not a limit: the row's V catches this mirror (``negative_controls``)."""
    grid = _grid() if grid is None else grid
    layout = Layout(LA1131, ROW_W_MM, bfl)
    moved, reference = run_pair(replace(layout, gap=NOMINAL_BFL_MM), grid, "ray", None)
    row = compare_fields(moved.field_path, reference.field_path)
    return {"gap_mm": NOMINAL_BFL_MM, "bfl_mm": bfl, "rel_i": row["rel_i"], "power_dev": row["power_dev"]}


# ---- the routing fit at a flat mirror ---------------------------------------------------------------------------


def _is_flat_mirror(build: Any, op: Any) -> bool:
    s = build.surfaces[op.first]
    return op.first == op.end and s.is_mirror and s.curv == 0.0


def route_fit_diagnostics(w_mm: float, grid: GridSpec | None = None) -> dict[str, Any]:
    """What the routing fit returns at the flat mirror on the focus, how far the next segment's window blows up, and the
    result with that fit off (candidate, this script only). The field a fan starts from at the waist has no cone."""
    grid = _grid() if grid is None else grid
    gap = lens_values(LensRule(MIRROR_AT_BFL, LA1131, WL_UM, {})).bfl_mm
    layout = Layout(LA1131, w_mm, gap)
    reference = run_arm(unfolded_path(layout), grid)
    original = pipeline_module._Build._route_fit
    seen: list[dict[str, Any]] = []

    def watched(build: Any, op: Any, field: Field, pilot: PilotState, m2_in: float) -> Any:
        fit = original(build, op, field, pilot, m2_in)
        if _is_flat_mirror(build, op):
            seen.append(
                {
                    "m2_in": m2_in,
                    "fit_m2": None if fit is None else fit.m2,
                    "fit_radius_mm": None if fit is None or fit.curvature[0] == 0.0 else 1.0 / fit.curvature[0],
                    "routed": fit is not None and (fit.m2 > pipeline_module.M2_ROUTE_MIN or m2_in > 1.0),
                }
            )
        return fit

    def without(build: Any, op: Any, field: Field, pilot: PilotState, m2_in: float) -> Any:
        return None if _is_flat_mirror(build, op) else original(build, op, field, pilot, m2_in)

    row: dict[str, Any] = {"w_mm": w_mm}
    s_after = layout.mirror_z + 10.0
    with mock.patch.object(pipeline_module._Build, "_route_fit", watched):
        arm = run_arm(folded_path(layout), grid)
    row["at_mirror"] = seen[:1]
    after, reference_after = arm.cache.at(s_after), reference.cache.at(s_after)
    row["window_10mm_after_mm"] = after.dx * after.u.shape[0]
    row["window_10mm_after_reference_mm"] = reference_after.dx * reference_after.u.shape[0]
    row["as_is"] = {
        k: v for k, v in compare_fields(arm.field_path, reference.field_path).items() if k in ("rel_i", "power_dev")
    }
    with mock.patch.object(pipeline_module._Build, "_route_fit", without):
        arm = run_arm(folded_path(layout), grid)
    row["fit_off"] = {
        k: v for k, v in compare_fields(arm.field_path, reference.field_path).items() if k in ("rel_i", "power_dev")
    }
    return row


# ---- planted defects -------------------------------------------------------------------------------------------------


def _control(name: str, expected: str, observed: str, ok: bool) -> dict[str, Any]:
    return {"name": name, "expected": expected, "observed": observed, "ok": bool(ok)}


def _exceeds(name: str, value: float, limit: float) -> dict[str, Any]:
    return _control(name, f"> {limit:g}", f"{value:.3e}", value > limit)


def negative_controls(row_bfl: float, grid: GridSpec | None = None) -> list[dict[str, Any]]:
    """Each estimator catches a planted defect. They run on the row's grid, in every mode."""
    grid = _grid() if grid is None else grid
    lens = la1131()
    controls: list[dict[str, Any]] = []
    layout = Layout(LA1131, ROW_W_MM, row_bfl)
    seed = Layout(LA1131, ROW_W_MM, SEED_GAP_MM, SEED_Z0_MM, SEED_BACK_MM)

    # A round beam cannot see a missing flip or a swapped axis; the decentred one can.
    arm, reference = run_pair(layout, grid, "ray", DECENTRE)
    f, r = arm.field_path, reference.field_path
    good = compare_fields(f, r)
    controls.append(
        _exceeds("패리티: 반사 뒤 행 뒤집기 없음 (비축 빔)", compare_fields(f, r, reflected=False)["rel_i"], LIMIT_I)
    )
    controls.append(
        _control(
            "패리티: 맞는 뒤집기는 같은 빔에서 통과", f"≤ {LIMIT_I:g}", f"{good['rel_i']:.3e}", good["rel_i"] <= LIMIT_I
        )
    )
    # The estimator sees a wrong grid.
    arm, reference = run_pair(layout, grid, "ray", None)
    controls.append(
        _exceeds(
            "비교기: 접힌 필드 격자 1 % 어긋남",
            compare_fields(arm.field_path, reference.field_path, pitch_scale=1.01)["rel_i"],
            LIMIT_I,
        )
    )
    # A reference with the sag not flipped: the lens crossed in the wrong orientation.
    wrong = run_arm(unfolded_path(layout, keep_sign=True), grid)
    controls.append(
        _exceeds(
            "렌즈 방향: 되돌아오는 면의 곡률 부호 그대로",
            compare_fields(arm.field_path, wrong.field_path)["rel_i"],
            LIMIT_I,
        )
    )
    # A mirror 2 zR off moves the output beam's size past the limit. 0.33 zR (the plan's 46.3 mm) does not: see
    # ``insensitivity``, the V criterion catches that one below.
    misplaced, _ = run_pair(replace(layout, gap=row_bfl + M1_OFF_MM), grid, "ray", None)
    controls.append(
        _exceeds(
            f"거울 위치: M1이 {M1_OFF_MM:g} mm 어긋남 (2 zR)",
            compare_fields(misplaced.field_path, reference.field_path)["rel_i"],
            LIMIT_I,
        )
    )
    # A hard edge on the way: the power criterion fires. Seed geometry: the mirror is well off the focus there.
    clipped_path = folded_path(seed, mirror_radius_mm=0.5, options=BenchOptions())
    clipped = run_arm(clipped_path, grid)
    seed_reference = run_arm(unfolded_path(seed), grid)
    controls.append(
        _exceeds(
            "전력: 거울 반경 0.5 mm 구경 (w 약 0.6 mm)",
            compare_fields(clipped.field_path, seed_reference.field_path)["power_dev"],
            LIMIT_P,
        )
    )

    scene = resolved(s_ml())
    ml = run_michelson(scene, grid)
    rays = ray_maps(ml.det, lens, scene.source.w_mm, m1_gap(scene))
    # V: the plan's M1 on the nominal BFL fails ±2 % against S-ML's own reference; and V_ray falls with it.
    moved = m1_moved(scene, NOMINAL_BFL_MM - m1_gap(scene))
    ml_moved = run_michelson(moved, grid)
    controls.append(_exceeds("V: M1이 BFL 46.3 mm이면 S-ML 기준에서 벗어남", abs(ml_moved.v / rays.v - 1.0), LIMIT_V))
    rays_moved = ray_maps(ml.det, lens, scene.source.w_mm, m1_gap(moved))
    controls.append(
        _control(
            "V_ray: 같은 M1에서 광선 V도 떨어짐 (계획 0.960)",
            "0.96 ± 0.01",
            f"{rays_moved.v:.4f}",
            abs(rays_moved.v - 0.96) <= 0.01,
        )
    )
    # Phase RMS: the ray map of another mirror position.
    _, rms = phase_against_rays(ml.mutual, rays_moved.opd_mm)
    controls.append(_exceeds("위상 RMS: 다른 거울 위치의 광선 OPD 지도와 비교", rms, LIMIT_PHASE_RAD))
    # V and phase estimators, known answers on the real fields: a planted half wave of defocus on arm a.
    x_axis, y_axis = ml.det.axes_xy()
    r2 = x_axis[None, :] ** 2 + y_axis[:, None] ** 2
    w = scene.source.w_mm
    defocus = np.exp(1j * math.pi * r2 / (w * w))  # half a wave at r = w
    planted = ml.mutual * defocus
    v_planted = v_mutual(planted, ml.i_a, ml.i_b)
    answer = ml.v / math.sqrt(1.0 + (0.5 * math.pi) ** 2)
    controls.append(
        _control(
            "V 추정기: 반 파장 defocus를 심으면 1/√(1 + (π/2)²)배",
            f"{answer:.4f} ± 2 %",
            f"{v_planted:.4f}",
            abs(v_planted / answer - 1.0) <= LIMIT_V,
        )
    )
    controls.append(_exceeds("위상 RMS: 반 파장 defocus", phase_against_rays(planted, rays.opd_mm)[1], LIMIT_PHASE_RAD))
    # Arm b at half amplitude: V = 2·0.5/(1 + 0.25) = 0.8 of itself, in both estimators.
    half_b = fringes_with_m2_tilted(grid, b_scale=0.5)
    plain = fringes_with_m2_tilted(grid)
    controls.append(
        _control(
            "복조 V 추정기: B 팔 진폭 절반이면 0.8배",
            "0.8 ± 2 %",
            f"{half_b['v_area'] / plain['v_area']:.4f}",
            abs(half_b["v_area"] / plain["v_area"] / 0.8 - 1.0) <= LIMIT_V,
        )
    )
    # Piston: M2 moved by λ/8 is +π/2 on arg M (OPL_b longer by λ/4: −k·(OPL_a − OPL_b) grows).
    ml_step = run_michelson(with_part(scene, "M2", position=(0.0, 0.0, 100.0 + WL_MM / 8.0)), grid)
    step = float(
        wrap(phase_against_rays(ml_step.mutual, rays.opd_mm)[0] - phase_against_rays(ml.mutual, rays.opd_mm)[0])
    )
    controls.append(
        _control(
            "위상 부호: M2를 λ/8 밀면 arg M이 +π/2",
            f"{0.5 * math.pi:.4f} ± {LIMIT_STEP_RAD}",
            f"{step:.4f}",
            abs(step - 0.5 * math.pi) <= LIMIT_STEP_RAD,
        )
    )
    # Piston: without the focus's Gouy π the expectation misses.
    piston, _ = phase_against_rays(ml.mutual, rays.opd_mm)
    controls.append(_exceeds("피스톤: 초점의 Gouy π 없이 기대값 계산", abs(float(wrap(piston))), LIMIT_PISTON_RAD))
    # 4-step: the wrong sign of the step gives the conjugate phase.
    a0, a1, a2, a3 = (ml.intensity(k).sum() for k in (0, 1, 2, 3))
    conjugate = four_step(a0, a3, a2, a1)
    true_phase = float(np.angle(complex(ml.mutual.sum())))
    controls.append(
        _exceeds("4-step: 단계 부호 반대면 위상 틀림", abs(float(wrap(conjugate.phase - true_phase))), LIMIT_STEP_RAD)
    )
    # Inversion: without it a decentred cat's eye would stay at V near 1.
    catseye = catseye_decentred(grid)
    controls.append(
        _exceeds(
            "고양이 눈: 반전이 없다고 보면 비축 V가 어긋남",
            abs(catseye["v"] / catseye["v_if_no_inversion"] - 1.0),
            LIMIT_V,
        )
    )
    # The kernel: no glass is caught against the tracer.
    heights = np.array([0.5, 1.0, 2.0])
    _, opl = double_pass_rays(heights, lens, Z0_MM, row_bfl, BACK_MM)
    _, opl_air = double_pass_rays(heights, lens, Z0_MM, row_bfl, BACK_MM, no_glass=True)
    controls.append(_exceeds("광선 커널: 유리를 빼면 OPL이 달라짐", float(np.max(np.abs(opl - opl_air))), LIMIT_OPL_MM))
    return controls


# ---- the measurement plan --------------------------------------------------------------------------------------------


def bfl_of(lens: str) -> float:
    return lens_values(LensRule(MIRROR_AT_BFL, lens, WL_UM, {})).bfl_mm


def scan_cases(bfl: float) -> list[Layout]:
    gaps = [*SCAN_GAPS, *(bfl + d for d in SCAN_NEAR)]
    return [Layout(LA1131, w, g) for w in SCAN_W for g in gaps]


def other_lens_cases() -> list[tuple[Layout, str, str]]:
    """(layout, surface model, what it adds). 45-089 (f = 6 mm): its r = 1.25 mm apertures keep w = 0.5 clean and clip
    w = 1 by 4.5 %, a hard edge; a mirror past its 4.35 mm BFL would clip the way back, so the off-focus gaps lie before
    the focus. At a gap of 2 mm the way back focuses inside the glass, which ``near_caustic`` warns about."""
    ach, asph = bfl_of(AC_45089), bfl_of(AC_AL)
    return [
        (Layout(AC_45089, 0.2, 1.0, 30.0, 30.0), "ray", "접합 이중렌즈, 유리 안에 초점 없음"),
        (Layout(AC_45089, 0.5, 2.0, 30.0, 30.0), "ray", "접합 이중렌즈, 되돌아오는 초점이 유리 안"),
        (Layout(AC_45089, 0.5, 2.0, 30.0, 30.0), "thin", "접합 이중렌즈, 되돌아오는 초점이 유리 안, thin"),
        (Layout(AC_45089, 0.5, ach, 30.0, 30.0), "ray", "접합 이중렌즈, 거울이 초점 위"),
        (Layout(AC_45089, 1.0, 2.0, 30.0, 30.0), "ray", "접합 이중렌즈, 구경이 4.5 % 자름"),
        (Layout(AC_AL, 5.0, 50.0), "ray", "EVENASPH, 초점 밖"),
        (Layout(AC_AL, 5.0, asph), "ray", "EVENASPH, 거울이 초점 위"),
    ]


class OutOfBudget(Exception):
    """``--budget-s`` ran out between two cases: run again without ``--fresh`` to go on."""


def measure_all(deadline: float | None = None) -> dict[str, Any]:
    ckpt = common.checkpoint(EXP)
    quick = common.quick()
    grid = _grid()
    bfl = bfl_of(LA1131)

    def cached(key: dict[str, Any], make: Any) -> Any:
        params = {**key, "rev": REV, "grid_n": grid.n}
        found = ckpt.get(params)
        if found is not None:
            return found
        if deadline is not None and time.monotonic() > deadline:
            raise OutOfBudget
        return ckpt.put(params, make())

    def few(cases: Sequence[Any]) -> list[Any]:
        """Quick runs take the two ends of a family, so a smoke test still walks every line."""
        return [cases[0], cases[-1]] if quick and len(cases) > 2 else list(cases)

    out: dict[str, Any] = {"bfl_mm": bfl}
    seed = Layout(LA1131, ROW_W_MM, SEED_GAP_MM, SEED_Z0_MM, SEED_BACK_MM)
    catseye = Layout(LA1131, ROW_W_MM, bfl)
    out["row_seed"] = cached({"f": "row_seed"}, lambda: round_trip(seed, planes=True))
    out["row_catseye"] = cached({"f": "row_catseye"}, lambda: round_trip(catseye, planes=True))
    out["sign"] = cached({"f": "sign"}, sign_test)
    out["insensitivity"] = cached({"f": "insensitivity"}, lambda: insensitivity(bfl))
    out["kernel"] = cached({"f": "kernel"}, lambda: kernel_vs_trace(catseye, (0.5, 1.0, 2.0, 3.0)))
    out["row_ml"] = cached({"f": "row_ml"}, lambda: michelson_row(resolved(s_ml()), grid, "S-ML"))
    out["fringes"] = cached({"f": "fringes"}, lambda: fringes_with_m2_tilted(grid))
    out["four_step_moved"] = cached({"f": "four_step_moved"}, lambda: four_step_by_moving_m2(grid))
    out["catseye_decentred"] = cached({"f": "ce_dec"}, lambda: catseye_decentred(grid))
    out["catseye_tilted"] = cached({"f": "ce_tilt"}, lambda: catseye_tilted(grid))
    out["asym"] = [
        cached({"f": "asym", "g": g}, lambda g=g: round_trip(Layout(LA1131, 1.0, g), decentre=DECENTRE))
        for g in (SEED_GAP_MM, bfl)
    ]
    out["convergence"] = [
        cached(
            {"f": "convergence", "name": name, "n": g.n},
            lambda layout=layout, g=g: round_trip(layout, g),
        )
        for name, layout in (("seed", seed), ("catseye", catseye))
        for g in ((QUICK, COARSE) if quick else (COARSE, GRID, FINE))
    ]
    out["ml_grids"] = [
        cached({"f": "ml_grids", "n": g.n}, lambda g=g: michelson_row(resolved(s_ml()), g, f"S-ML {g.n}"))
        for g in ((COARSE,) if quick else (COARSE, FINE))
    ]
    out["scan"] = [
        cached({"f": "scan", "w": c.w_mm, "gap": c.gap}, lambda c=c: round_trip(c))
        for c in ([Layout(LA1131, w, g) for w in (1.0, 2.0) for g in (SEED_GAP_MM, bfl)] if quick else scan_cases(bfl))
    ]
    out["grid_dependence"] = [
        cached({"f": "grid_dependence", "w": w, "n": g.n}, lambda w=w, g=g: round_trip(Layout(LA1131, w, bfl), g))
        for w in few(GRID_DEPENDENCE_W)
        for g in ((COARSE,) if quick else (COARSE, GRID, FINE))
    ]
    out["references"] = [
        cached(
            {"f": "reference", "w": c.w_mm, "gap": c.gap, "z0": c.z0, "back": c.back},
            lambda c=c: reference_checks(c),
        )
        for c in few(
            [
                seed,
                *(Layout(LA1131, w, g) for w in SCAN_W for g in (SEED_GAP_MM, bfl)),
                Layout(LA1131, 0.5, 40.0),
                Layout(LA1131, 0.5, 5.0),
            ]
        )
    ]
    out["reverse_alone"] = [
        cached(
            {"f": "reverse", "lens": lens, "w": w},
            lambda lens=lens, w=w: reverse_alone(Layout(lens, w, 0.0, 30.0, 40.0)),
        )
        for lens, w in few(((LA1131, 1.0), (LA1131, 4.0), (AC_45089, 0.5), (AC_45089, 1.0), (AC_AL, 5.0)))
    ]
    out["other_lenses"] = [
        {
            **cached(
                {"f": "other", "lens": c.lens, "w": c.w_mm, "gap": c.gap, "model": model},
                lambda c=c, model=model: round_trip(c, model=model, planes=True),
            ),
            "what": what,
        }
        for c, model, what in few(other_lens_cases())
    ]
    flat_focus = lens_values(LensRule(MIRROR_AT_BFL, LA1131, WL_UM, {})).efl_mm  # H′ on the convex vertex
    out["flat_first"] = [
        cached(
            {"f": "flat_first", "w": w, "gap": g},
            lambda w=w, g=g: round_trip(Layout(LA1131, w, g, flat_first=True), planes=True),
        )
        for w, g in few(((1.0, 20.0), (1.0, flat_focus), (2.0, 20.0), (2.0, flat_focus)))
    ]
    out["tilted"] = [
        cached(
            {"f": "tilted", "a": a, "g": g},
            lambda a=a, g=g: round_trip(Layout(LA1131, 1.0, g, alpha_mrad=a)),
        )
        for a in few(TILTS_MRAD)
        for g in (SEED_GAP_MM, bfl)
    ]
    out["models"] = [
        cached({"f": "model", "m": m, "g": g}, lambda m=m, g=g: round_trip(Layout(LA1131, 1.0, g), model=m))
        for m in ("hybrid", "thin")
        for g in (SEED_GAP_MM, bfl)
    ]

    def ml_width(w: float) -> dict[str, Any]:
        row = michelson_row(scaled_ml(w), grid, f"w0 = {w:g}")
        half = 3.0 * w
        row["v_unfolded"] = unfolded_michelson_v(w, bfl, grid, half, resolved(s_ml()).detector.n_px)
        return row

    out["ml_widths"] = [cached({"f": "ml_w", "w": w}, lambda w=w: ml_width(w)) for w in few(ML_WIDTHS)]
    out["ml_offsets"] = [
        cached(
            {"f": "ml_m1", "d": d},
            lambda d=d: michelson_row(m1_moved(resolved(s_ml()), d), grid, f"M1 {d:+g} mm"),
        )
        for d in few(ML_M1_OFFSETS)
    ]
    out["route_fit"] = [
        cached({"f": "route_fit", "w": w}, lambda w=w: route_fit_diagnostics(w))
        for w in few((1.0, 1.5, 2.0, 2.5, 3.0, 4.0))
    ]
    out["controls"] = cached({"f": "controls"}, lambda: negative_controls(bfl))
    memory = psutil.Process().memory_info()
    out["peak_memory_gb"] = getattr(memory, "peak_wset", memory.rss) / 2**30
    return out


# ---- the result ------------------------------------------------------------------------------------------------------


def _rejected(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if "rejected" in r]


def _worst(rows: Sequence[dict[str, Any]], key: str, default: float = 0.0) -> float:
    values = [float(r[key]) for r in rows if r.get(key) is not None]
    return max(values) if values else default


def _crit(
    name: str, value: float, limit: float, case: str, unit: str = "", note: str = "", op: str = "<="
) -> common.Criterion:
    return common.Criterion(name, value, limit, op, case=case, unit=unit, note=note)


def row_criteria(m: dict[str, Any]) -> list[common.Criterion]:
    seed, cat, ml = m["row_seed"], m["row_catseye"], m["row_ml"]
    frames = max(seed["frame_err_mm"], cat["frame_err_mm"])
    criteria = [
        _crit("왕복 |u|² rel L2", seed["rel_i_worst"], LIMIT_I, "시드 기하: w0 = 1, 거울 간격 20 mm, 6개 평면 최악"),
        _crit("왕복 |u|² rel L2", cat["rel_i_worst"], LIMIT_I, "S-ML 기하: w0 = 1, 거울이 초점 위, 6개 평면 최악"),
        _crit("왕복 전력 편차", seed["power_dev_worst"], LIMIT_P, "시드 기하, 6개 평면 최악"),
        _crit("왕복 전력 편차", cat["power_dev_worst"], LIMIT_P, "S-ML 기하, 6개 평면 최악"),
        _crit("접힘 frame vs 전개 frame", frames, LIMIT_FRAME_MM, "두 행 끝 평면", "mm", "거울 뒤 y′ = −y의 근거"),
        _crit("주광선 OPL 접힘 vs 전개", max(seed["opl_err_mm"], cat["opl_err_mm"]), LIMIT_OPL_MM, "두 행", "mm"),
    ]
    if "rejected" in ml:
        criteria.append(
            common.Criterion("S-ML 경로", ml["rejected"], "경로 있음", "==", case="두 팔", note=ml["reason"])
        )
        return criteria
    criteria += [
        _crit("S-ML V 편차 vs V_ray", ml["v_dev"], LIMIT_V, f"V {ml['v']:.4f}, V_ray {ml['v_ray']:.4f}"),
        _crit(
            "S-ML 위상 RMS vs 광선 OPD",
            ml["phase_rms_rad"],
            LIMIT_PHASE_RAD,
            "|M| 가중, 검출면 ±3 mm",
            "rad",
            "AC-36 λ/31",
        ),
        _crit(
            "S-ML 피스톤 vs ABCD", ml["piston_err_rad"], LIMIT_PISTON_RAD, "초점의 Gouy π 포함", "rad", "상한은 E1c 행"
        ),
        _crit("S-ML 팔 전력 편차", ml["power_dev"], LIMIT_P, "M1 팔 vs M2 팔"),
        _crit("S-ML 4-step V vs mutual", ml["four_step_v_dev"], LIMIT_V, "§6.2 교차 확인"),
        _crit(
            "S-ML 4-step 위상 vs mutual", ml["four_step_phase_err_rad"], LIMIT_STEP_RAD, "면적", "rad", "상한은 E1d 행"
        ),
        _crit("S-ML 4-step V, M2를 실제로 λ/8씩", m["four_step_moved"]["v_dev"], LIMIT_V, "B 팔 4회 빌드, 세기만"),
        _crit(
            "S-ML 4-step 위상, M2를 실제로 λ/8씩",
            m["four_step_moved"]["phase_err_rad"],
            LIMIT_STEP_RAD,
            "B 팔 4회 빌드, 세기만",
            "rad",
            "상한은 E1d 행",
        ),
        _crit("S-ML M1 팔 |u|² vs 전개계", ml["arm_vs_unfolded"]["rel_i"], LIMIT_I, "BS 접힘까지 포함한 벤치 팔"),
        _crit(
            "S-ML 복조 V 편차 vs V_ray",
            abs(m["fringes"]["v_area"] / ml["v_ray"] - 1.0),
            LIMIT_V,
            "M2 1 mrad, 세기 지도만",
        ),
        _crit("S-ML 무늬 간격 편차", m["fringes"]["period_dev"], 0.005, "M2 1 mrad", "", "상한은 E1d 행"),
    ]
    return criteria


def physics_criteria(m: dict[str, Any]) -> list[common.Criterion]:
    dec, tilt = m["catseye_decentred"], m["catseye_tilted"]
    return [
        _crit(
            "고양이 눈 V, 비축 입력",
            dec["v_dev"],
            LIMIT_V,
            f"V {dec['v']:.4f}, 해석 {dec['v_analytic']:.4f}",
            "",
            "S-ML",
        ),
        _crit(
            "고양이 눈 V, M1 5 mrad",
            tilt["v_dev"],
            LIMIT_V,
            f"V {tilt['v']:.4f}, 해석 {tilt['v_analytic']:.4f}",
            "",
            "S-ML",
        ),
        _crit(
            "고양이 눈 빔 이동",
            tilt["shift_err_mm"],
            LIMIT_PX * 2.0 * resolved(s_ml()).detector.half_width_mm / resolved(s_ml()).detector.n_px,
            f"2α·EFL = {tilt['shift_expected_mm']:.4f} mm",
            "mm",
            "상한은 E1b 행의 0.1 px",
        ),
        _crit(
            "고양이 눈 무늬 수 (2w 안)",
            tilt["fringes_across_2w"],
            FRINGE_FREE,
            f"평면 거울이면 {tilt['fringes_if_plain_mirror']:.1f}",
            "",
            "상한은 이 스크립트의 값",
        ),
        _crit("비축 빔 왕복 |u|² rel L2", _worst(m["asym"], "rel_i"), LIMIT_I, "(0.5, 0.3) mm, 패리티가 맞아야 통과"),
    ]


def _scan_table(scan: Sequence[dict[str, Any]], bfl: float) -> dict[str, dict[str, Any]]:
    """Per w0: the worst near the focus (within ``NEAR_FOCUS_MM`` of the BFL) and the worst far from it. A case whose
    reference itself warns that its number may be wrong has nothing to be compared with: it counts apart."""
    table: dict[str, dict[str, Any]] = {}
    for w in SCAN_W:
        rows = [r for r in scan if r["w_mm"] == w]
        if not rows:
            continue
        unsure = [r for r in rows if loud(r["warnings_reference"])]
        sure = [r for r in rows if not loud(r["warnings_reference"])]
        near = [r for r in sure if abs(r["gap_mm"] - bfl) <= NEAR_FOCUS_MM + 1e-9]
        far = [r for r in sure if abs(r["gap_mm"] - bfl) > NEAR_FOCUS_MM + 1e-9]
        table[f"{w:g}"] = {
            "near_rel_i": _worst(near, "rel_i"),
            "near_power_dev": _worst(near, "power_dev"),
            "far_rel_i": _worst(far, "rel_i"),
            "far_power_dev": _worst(far, "power_dev"),
            "failed_near": sum(1 for r in near if r["fails"]),
            "failed_far": sum(1 for r in far if r["fails"]),
            "silent": sum(1 for r in sure if r["silent"]),
            "worst_silent_rel_i": _worst([r for r in sure if r["silent"]], "rel_i"),
            "rejected": len(_rejected(rows)),
            "cases": len(sure),
            "reference_warned": len(unsure),
            "reference_warned_failed": sum(1 for r in unsure if r["fails"]),
        }
    return table


def range_criteria(m: dict[str, Any]) -> list[common.Criterion]:
    bfl = m["bfl_mm"]
    criteria: list[common.Criterion] = []
    for w, row in _scan_table(m["scan"], bfl).items():
        failed = row["failed_near"] + row["failed_far"]
        note = (
            f"실패 {failed}/{row['cases']}, 경고 없는 실패 {row['silent']}, 예외 {row['rejected']}, "
            f"기준 자체가 경고해 뺀 경우 {row['reference_warned']}"
        )
        criteria.append(_crit("주사 |u|² rel L2, 초점 ±5 mm", row["near_rel_i"], LIMIT_I, f"w0 = {w}", "", note))
        criteria.append(_crit("주사 전력 편차, 초점 ±5 mm", row["near_power_dev"], LIMIT_P, f"w0 = {w}"))
        criteria.append(_crit("주사 |u|² rel L2, 초점 밖", row["far_rel_i"], LIMIT_I, f"w0 = {w}"))
        criteria.append(_crit("주사 전력 편차, 초점 밖", row["far_power_dev"], LIMIT_P, f"w0 = {w}"))
    for family, rows, label in (
        ("역방향 구간만", m["reverse_alone"], "렌즈 3종, 거울 없음"),
        ("다른 렌즈 왕복", m["other_lenses"], "45-089, AL100200G"),
        ("평면 먼저", m["flat_first"], "w0 = 1, 2"),
        ("거울 기울임", m["tilted"], "0.1, 1, 5 mrad"),
        ("표면 모델", m["models"], "hybrid, thin"),
    ):
        rel = max(_worst(rows, "rel_i"), _worst(rows, "rel_i_worst"))
        warned = sum(1 for r in rows if loud(r.get("warnings_reference", [])))
        note = f"기준 자체가 경고한 경우 {warned}/{len(rows)}" if warned else ""
        criteria.append(_crit(f"{family} |u|² rel L2", rel, LIMIT_I, label, "", note))
        dev = max(_worst(rows, "power_dev"), _worst(rows, "power_dev_worst"))
        criteria.append(_crit(f"{family} 전력 편차", dev, LIMIT_P, label))
    for family, rows in (("w0 주사", m["ml_widths"]), ("M1 이동", m["ml_offsets"])):
        for row in rows:
            if "rejected" in row:
                criteria.append(
                    common.Criterion(
                        f"S-ML V, {family}", row["rejected"], "경로 있음", "==", row["case"], note=row["reason"]
                    )
                )
            elif row["v_dev"] is None:
                criteria.append(common.Criterion(f"S-ML V, {family}", "광선이 교차", "광선 V 있음", "==", row["case"]))
            else:
                note = f"V {row['v']:.4f}, V_ray {row['v_ray']:.4f}"
                if "v_unfolded" in row:
                    note += f", 전개 팔 V {row['v_unfolded']:.4f}"
                criteria.append(_crit(f"S-ML V 편차, {family}", row["v_dev"], LIMIT_V, row["case"], "", note))
    return criteria


def findings(m: dict[str, Any]) -> dict[str, Any]:
    """What the run shows outside the row: not this row's limits, and none of it is fixed here (``src/`` is frozen)."""
    bfl = m["bfl_mm"]
    planes = m["row_catseye"]["planes"]
    return {
        "pipeline_exceptions": [
            {"w_mm": r["w_mm"], "gap_mm": r["gap_mm"], "code": r["rejected"], "reason": r["reason"]}
            for r in _rejected(m["scan"])
        ],
        "phase_against_rays_with_the_mirror_on_the_focus": [
            {
                "w_mm": r["w_mm"],
                "folded_rad": r.get("phase_rays_folded_rad"),
                "reference_rad": r.get("phase_rays_reference_rad"),
                "rel_i": r["rel_i"],
                "rel_c": r["rel_c"],
            }
            for r in m["scan"]
            if r["gap_mm"] == bfl
        ],
        "complex_difference_appears_at_the_re_entry": {
            "before_reentry_rel_c": planes["before_reentry"]["rel_c"],
            "in_glass_rel_c": planes["in_glass"]["rel_c"],
        },
        "glass_walk_of_the_ray_model": [
            {
                k: r[k]
                for k in (
                    "w_mm",
                    "gap_mm",
                    "w_at_second_crossing_mm",
                    "glass_fresnel_number",
                    "thin_rel_i",
                    "gauss_abcd_rel_i",
                    "gauss_abcd_rel_i_thin",
                    "warnings",
                )
            }
            for r in m["references"]
            if r["glass_fresnel_number"] < GLASS_FRESNEL_SMALL
        ],
        "sensitivity_of_the_intensity_limit": m["insensitivity"],
    }


def _notes(m: dict[str, Any], found: dict[str, Any]) -> list[str]:
    bfl = m["bfl_mm"]
    sign, insensitive, kernel = m["sign"], m["insensitivity"], m["kernel"]
    notes = [
        f"부호 시험: f = 100 mm PARAXIAL의 초점 s = {sign['focus_s_mm']:.2f} mm, "
        f"렌즈 뒤 r = {sign['phase_mm']:.3f} mm의 위상 {sign['phase_measured_rad']:+.4f} rad "
        f"(기대 {sign['phase_expected_rad']:+.4f}).",
        f"|u|²의 감도: M1을 {insensitive['gap_mm']:g} mm (587.6 nm BFL)에 두어도 끝 평면 rel L2는 "
        f"{insensitive['rel_i']:.2e}로 상한 {LIMIT_I:g} 아래다. "
        "행의 |u|² 기준만으로는 이 거울 오차를 못 잡고 V 기준이 잡는다.",
        "독립 광선 커널 vs trace: "
        + ", ".join(f"{k} {v:.1e} mm" for k, v in kernel.items())
        + ". 커널은 glass_fixture의 Sellmeier와 파일의 곡률·두께만 쓴다.",
        f"메모리 최고 {m['peak_memory_gb']:.2f} GB (FINE 격자 n_max 4096 포함).",
    ]
    table = _scan_table(m["scan"], bfl)
    cells = [
        f"w0 = {w}: 초점 근처 {r['failed_near']}건, 그 밖 {r['failed_far']}건 실패 / {r['cases']}건 "
        f"(경고 없음 {r['silent']}, 최악 rel L2 {r['worst_silent_rel_i']:.1e}), "
        f"기준이 경고해 뺀 경우 {r['reference_warned']}"
        for w, r in table.items()
    ]
    notes.append("주사 요약: " + "; ".join(cells) + ".")
    notes.append(
        "실패의 위치: 평면 거울은 파이프라인에서 소자(스테이션)라 그 평면에서 구간을 끊는다. "
        "거울이 수차 있는 초점 근처면 접힌 쪽은 그 평면에서 다시 경로를 잡고, "
        "전개계는 그 평면에 스테이션이 없어 한 구간으로 초점을 지난다. "
        "수렴과 광선 대조는 references, 격자 의존은 grid_dependence (detail)."
    )
    cells = [
        f"w0 = {r['w_mm']:g}: 접힘 {_num(r['folded_rad'])}, 전개 {_num(r['reference_rad'])} rad"
        for r in found["phase_against_rays_with_the_mirror_on_the_focus"]
    ]
    jump = found["complex_difference_appears_at_the_re_entry"]
    notes.append(
        "거울이 초점 위일 때 위상 vs 광선 RMS: " + ", ".join(cells) + ". |u|²가 맞아도 위상은 어긋날 수 있다. "
        f"w0 = 1에서 복소 rel L2는 재진입 앞 {jump['before_reentry_rel_c']:.1e}, "
        f"유리 안 {jump['in_glass_rel_c']:.1e}이므로 차이는 되돌아오는 렌즈 소자에서 생긴다."
    )
    cells = []
    for r in m["route_fit"]:
        seen = (r["at_mirror"] or [{}])[0]
        cells.append(
            f"w0 = {r['w_mm']:g}: 입사 M² {_num(seen.get('m2_in'))}, 맞춤 M² {_num(seen.get('fit_m2'))}, "
            f"맞춤 반경 {_num(seen.get('fit_radius_mm'))} mm, 거울 10 mm 뒤 창 {r['window_10mm_after_mm']:.4g} mm "
            f"(전개 {r['window_10mm_after_reference_mm']:.4g}), rel L2 그대로 {r['as_is']['rel_i']:.2e} / "
            f"맞춤 끔 {r['fit_off']['rel_i']:.2e}"
        )
    notes.append(
        "원인 추적 (route_fit_diagnostics, 이 스크립트의 monkeypatch, src 변경 없음): "
        "거울 입사 M²가 M2_ROUTE_MIN을 넘은 빔이 오면 파이프라인이 초점 평면에서 라우팅 맞춤을 다시 한다. "
        "그 평면의 부채 광선은 파일럿 파면 법선을 따르므로 실제 원뿔을 잃고, "
        "맞춤 구면 중심이 거울 바로 앞에 놓여 다음 구간의 창이 폭증한다. " + "; ".join(cells) + "."
    )
    for row in found["pipeline_exceptions"]:
        notes.append(
            f"파이프라인 예외 (w0 = {row['w_mm']:g}, 간격 {row['gap_mm']:.3f} mm): {row['reason']}. "
            "브리지가 거부로 받아 작업은 죽지 않지만 팔이 빠진다."
        )
    cells = []
    for r in m["other_lenses"]:
        worst_plane = max(r.get("planes", {}), key=lambda name: r["planes"][name]["rel_i"], default="끝 평면")
        cells.append(
            f"{r['what']} (w0 = {r['w_mm']:g}, 간격 {r['gap_mm']:.3g}): 끝 평면 {r['rel_i']:.1e}, "
            f"최악 {r.get('rel_i_worst', r['rel_i']):.1e} ({worst_plane}), 경고 {r.get('warnings')}"
        )
    notes.append("다른 렌즈 왕복, 경우별: " + "; ".join(cells) + ".")
    walk = found["glass_walk_of_the_ray_model"]
    if walk:
        cells = [
            f"w0 = {r['w_mm']:g}, 간격 {r['gap_mm']:g} mm: Fresnel 수 {r['glass_fresnel_number']:.2f}, "
            f"ray vs thin {r['thin_rel_i']:.1e}, "
            f"ABCD 대비 ray {r['gauss_abcd_rel_i']:.1e} / thin {r['gauss_abcd_rel_i_thin']:.1e}"
            for r in walk
        ]
        notes.append(
            "v1.1 발견 (역방향과 무관, 행 밖, src 변경 없음): "
            "ray·hybrid의 소자 연산자는 유리 안을 기하 사상으로 지난다. "
            "렌즈를 지나는 빔이 초점 근처라 유리의 Fresnel 수 w²/(λ_m·t)가 작으면 유리 안 회절이 빠진다. "
            "전개계도 순방향 파일이므로 같은 값이고, 경고가 없으며, 접힘 vs 전개 비교로는 보이지 않는다. "
            + "; ".join(cells)
            + ". 전개 기준을 쓴 비교는 이 범위에서 '접힘 = 전개'만 말하고 절대값은 말하지 않는다."
        )
    notes.append(
        "사용자 결정 선택지 (행의 w0 = 1 mm 밖을 어떻게 할지): "
        "(1) a1 유지 + 평면 거울이 수차 있는 초점 근처면 경고 또는 거부. 지금은 경고 없이 틀리는 경우가 있다. "
        "(2) 브리지가 평면 거울을 펼침: 거울 스테이션 없이 전개 파일로 계산하고 결과의 frame과 행 뒤집기만 되돌린다. "
        "src 변경 없음이고 기준으로 쓴 전개계가 바로 그 계산이다. 구현과 replay는 측정하지 않았다. "
        "(3) a3 (계획 113행): _Build를 스테이션 목록으로 리팩터링. "
        "거울 평면에 스테이션이 남으면 같은 문제가 남는지는 측정하지 않았다. "
        "(4) M1에서 파이프라인 수정: 초점 위 평면 거울의 라우팅 맞춤. 맞춤을 끈 값은 원인 추적 항목에 있다."
    )
    return notes


def _num(value: Any) -> str:
    return "없음" if value is None else f"{value:.3g}"


def _summary(m: dict[str, Any], row_passed: bool) -> str:
    ml, seed, cat = m["row_ml"], m["row_seed"], m["row_catseye"]
    text = (
        f"계획 행(w0 = 1 mm) {'합격' if row_passed else '불합격'}: 왕복 rel L2 {seed['rel_i_worst']:.1e}(간격 20 mm), "
        f"{cat['rel_i_worst']:.1e}(거울이 초점 위), S-ML V {ml.get('v', math.nan):.4f} vs 광선 "
        f"{ml.get('v_ray', math.nan):.4f}, 위상 RMS {ml.get('phase_rms_rad', math.nan):.3f} rad. "
    )
    table = _scan_table(m["scan"], m["bfl_mm"])
    near = sum(r["failed_near"] for r in table.values())
    far = sum(r["failed_far"] for r in table.values())
    silent = sum(r["silent"] for r in table.values())
    cases = sum(r["cases"] for r in table.values())
    if not near + far:
        return text + f"범위 주사 {cases}건 모두 합격."
    first = min(float(w) for w, r in table.items() if r["failed_near"] + r["failed_far"])
    return (
        text + f"범위 주사: {near + far}/{cases}건 불합격(초점 ±{NEAR_FOCUS_MM:g} mm 안 {near}건, 밖 {far}건), "
        f"w0 ≥ {first:g} mm, 경고 없는 실패 {silent}건."
    )


def main(argv: Sequence[str] = ()) -> None:
    parser = argparse.ArgumentParser(description="E1f: a lens crossed backwards after a mirror")
    parser.add_argument("--fresh", action="store_true", help="forget this experiment's checkpoint first")
    parser.add_argument("--budget-s", type=float, help="stop between cases after this long, exit code 75: run again")
    args = parser.parse_args(argv)
    if args.fresh:
        common.checkpoint(EXP).clear()
    deadline = None if args.budget_s is None else time.monotonic() + args.budget_s
    try:
        with common.cpu_slots(1):
            measured = measure_all(deadline)
    except OutOfBudget:
        print(f"budget used, run again without --fresh; {common.checkpoint(EXP).path}")
        raise SystemExit(EXIT_OUT_OF_BUDGET) from None
    controls = measured["controls"]
    gating = row_criteria(measured) + physics_criteria(measured)
    extra = range_criteria(measured)
    criteria = gating + extra
    row_passed = all(c.passed for c in gating)
    range_passed = all(c.passed for c in extra)
    verdict = "합격" if row_passed and range_passed and all(c["ok"] for c in controls) else "사용자 보고"
    ml = measured["row_ml"]
    found = findings(measured)
    common.write_result(
        EXP,
        verdict,
        _summary(measured, row_passed),
        criteria,
        negative_controls=controls,
        checked_range={
            "w0_mm": list(SCAN_W),
            "mirror_gap_mm": {"far": list(SCAN_GAPS), "from_bfl": list(SCAN_NEAR), "bfl": measured["bfl_mm"]},
            "lenses": [LA1131, AC_45089, AC_AL],
            "orientation": ["볼록면 먼저", "평면 먼저"],
            "mirror_tilt_mrad": list(TILTS_MRAD),
            "input_decentre_mm": list(DECENTRE),
            "surface_models": ["ray", "hybrid", "thin"],
            "grid_n": [COARSE.n, GRID.n, FINE.n],
            "s_ml_w0_mm": list(ML_WIDTHS),
            "s_ml_m1_offset_mm": list(ML_M1_OFFSETS),
            "not_checked": [
                "역방향 구간의 COORDBRK, TOROIDAL",
                "곡면 거울, 유리 안 거울 (브리지가 역방향을 거부: reverse_mirror)",
                "왕복의 LED·점광원 (레이저만)",
                "광대역 S-ML (단일 파장만, E2 범위)",
                "렌즈 구경이 빔을 크게 자르는 초점 위 거울",
                "선택지 (2)의 구현과 replay",
            ],
        },
        proposals={"ac36.s_ml_v_ray": ml.get("v_ray", 0.0), "ac36.s_ml_phase_rms_rad": ml.get("phase_rms_rad", 0.0)},
        params={
            "row_passed": row_passed,
            "range_passed": range_passed,
            "findings": found,
            "scan_table": _scan_table(measured["scan"], measured["bfl_mm"]),
            **{k: measured[k] for k in ("bfl_mm", "row_seed", "row_catseye", "row_ml", "fringes", "sign", "kernel")},
        },
        notes_ko=_notes(measured, found),
    )
    held = ("row_seed", "row_catseye", "row_ml", "controls")
    common.write_detail(EXP, {k: v for k, v in measured.items() if k not in held})
    for c in criteria:
        print(f"{'ok  ' if c.passed else 'FAIL'} {c.name} [{c.case}]: {c.value} (limit {c.limit}) {c.note}")
    for c in controls:
        print(f"{'ok  ' if c['ok'] else 'FAIL'} control {c['name']}: {c['observed']}")
    print(f"verdict {verdict}; {common.result_path(EXP)}")


if __name__ == "__main__":
    main(sys.argv[1:])
