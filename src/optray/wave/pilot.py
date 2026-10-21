"""Pilot Gaussian bookkeeping for the POP segment rules (plan §2.3(b) b3, M4 l.507; D8, RC-1).

This module owns only:

- the pilot maps: free space ``Q′ = Q + ds/n`` and a 4×4 reduced ABCD
  ``Q′ = (A·Q + B)(C·Q + D)⁻¹`` (``[x, y, n·u_x, n·u_y]``, F-asm-7);
- the POP in/out decision per plane and per segment: a plane is ``in`` only if **both**
  pilot axes satisfy ``|s − s_waist_i| ≤ zR_i`` (D8);
- the route of each POP case, including the RC-1 Fresnel-validity switch
  (``ε_F = k_m·|Δs|·sin⁴θ_max/8 > FRESNEL_VALIDITY_MAX_RAD`` -> no Fresnel);
- the RC-1 criteria :func:`fresnel_eps_rad` and :func:`debye_criterion_rad`, used by every propagator;
- the waist-cache helpers (which waist plane a segment caches, near-caustic check).

θ_max: the route decision uses the ``theta_max_rad`` the caller passes (W4 recomputes it from the a2
rays, so it covers the whole traced aperture). The ``theta_max_rad`` / ``eps_F_rad`` that each
propagator reports is its own field-based estimate and is diagnostic only: fresnel1 takes the ray at
``EDGE_RAY_W·w`` of the pilot, fresnel2 the 2σ radius of the sampled field, concentric the residual
support against the reference sphere, debye the pupil support NA. They may differ from each other
and from W4's value.

``s_waist_mm``, ``zR_mm``, ``axes_angle_rad`` and ``pilot_from_waist`` are contract
(``optray.contracts.wave_types``, D8) and are not re-implemented here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike

from optray.contracts.optics_types import Frame
from optray.contracts.wave_types import (
    DEBYE_THRESHOLD_RAD,
    FRESNEL_VALIDITY_MAX_RAD,
    DiagnosticKey,
    OutRoute,
    PilotState,
    PopCase,
    WaveWarning,
)

StepKind = Literal["asm", "fresnel", "concentric", "debye", "element_a2"]
"""One leg of a segment route: ``asm`` plane→plane BL-ASM, ``fresnel`` a single Fresnel leg to or
from the waist plane, or a leg of one of the non-Fresnel ``OutRoute`` values."""

POP_BOUNDARY_TOL_REL = 1e-9
"""``is_in`` accepts ``|s − s_waist| ≤ zR·(1 + tol)``, so a route leg that ends on the Rayleigh
boundary (computed from Q) stays ``in`` despite round-off when the pilot is carried to that plane."""


@dataclass(frozen=True)
class RouteStep:
    kind: StepKind
    s_from_mm: float
    s_to_mm: float


@dataclass(frozen=True)
class SegmentRoute:
    """Route of one segment ``[s0, s0 + ds]`` (plan §2.3(b) table, RC-1).

    - ``in_in``: ``asm`` s0→s1 (same grid). ``out_route`` and ``eps_F_rad`` are None.
    - Fresnel-valid ``out`` cases go through the pilot waist plane ``waist_s_mm``:
      ``in_out`` = asm s0→w, fresnel w→s1; ``out_in`` = fresnel s0→w, asm w→s1;
      ``out_out`` = fresnel s0→w, fresnel w→s1 (also when the waist is virtual, outside the span).
      For ``in_out`` / ``out_in`` the ASM leg ends inside the POP ``in`` region, so ``w`` is the waist
      plane clamped into :func:`in_region_s_mm` (review I2 R3 H1: an astigmatic weighted waist plane
      can lie outside it, and the ASM leg then overshoots ``s1``). Stigmatic: ``w = waist_s_mm``.
    - Fresnel-invalid ``out`` cases never put a reference centre (a pilot waist) inside one
      ``concentric`` / ``element_a2`` leg (review R5). The segment is cut at the ASM region of
      :func:`asm_region_s_mm` (``|s − s_waist| ≤ zR`` for a stigmatic pilot): out legs outside it use
      the out route and end on its boundary, the part inside uses ``asm``. Through a focus:
      concentric s0→w−zR, asm w−zR→w+zR, concentric w+zR→s1. A segment that stays on one side
      outside the region is a single out leg.
    - ``debye`` (``debye_rad > DEBYE_THRESHOLD_RAD``) is the converging final leg into focus: when the
      segment starts outside the region and moves toward it, one Debye step covers the converging
      leg and the region (s0 → the far boundary, or s1 if that comes first); a diverging leg past the
      focus is concentric. A segment without a converging leg ignores ``debye_rad``.

    Steps chain end to end: ``steps[0].s_from_mm == s0``, ``steps[-1].s_to_mm == s0 + ds`` and each
    ``s_to_mm`` is the next ``s_from_mm``.

    ``waist_s_mm`` is always set: it is the plane the field cache stores for this segment,
    even when the route does not visit it. ``diagnostics`` encodes ``pop_case`` and ``route`` as
    indices into ``get_args(PopCase)`` / ``get_args(OutRoute)`` (F-asm-10).
    """

    case: PopCase
    out_route: OutRoute | None
    steps: tuple[RouteStep, ...]
    waist_s_mm: float
    eps_F_rad: float | None
    diagnostics: Mapping[DiagnosticKey, float]
    warnings: tuple[WaveWarning, ...]


def propagate(pilot: PilotState, ds: float) -> PilotState:
    """Free-space pilot over ``ds`` mm in the pilot's medium: ``Q + (ds/n)·I``, ``s_mm + ds``."""
    q = pilot.Q + (ds / pilot.n) * np.eye(2)
    return replace(pilot, Q=q, s_mm=pilot.s_mm + ds, frame=pilot.frame.translated_along_z(ds))


def apply_abcd(pilot: PilotState, m: ArrayLike, n_out: float, frame: Frame | None = None) -> PilotState:
    """Map the pilot through a 4×4 reduced ABCD at a fixed ``s_mm``: ``Q′ = (AQ + B)(CQ + D)⁻¹``.

    ``n_out`` may be negative (reflection, n′ = −n); the reduced Q is continuous through a
    mirror, so the stored index is ``|n_out|``. ``frame`` defaults to the input frame.
    """
    mat = np.asarray(m, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"ABCD matrix must be 4×4, got {mat.shape}")
    a, b, c, d = mat[:2, :2], mat[:2, 2:], mat[2:, :2], mat[2:, 2:]
    q = pilot.Q
    q_out = (a @ q + b) @ np.linalg.inv(c @ q + d)
    q_out = 0.5 * (q_out + q_out.T)  # symplectic maps keep Q symmetric; drop round-off
    return replace(pilot, Q=q_out, n=abs(n_out), frame=pilot.frame if frame is None else frame)


def is_in(pilot: PilotState, s_mm: float | None = None) -> bool:
    """POP ``in`` at plane ``s_mm`` (default ``pilot.s_mm``): both axes ``|s − s_waist_i| ≤ zR_i``.

    The pilot is first carried to ``s_mm`` in its medium, so twisted-astigmatic axes are
    evaluated at that plane. The boundary carries ``POP_BOUNDARY_TOL_REL``.
    """
    p = pilot if s_mm is None else propagate(pilot, s_mm - pilot.s_mm)
    slack = 1.0 + POP_BOUNDARY_TOL_REL
    return all(abs(p.s_mm - sw) <= zr * slack for sw, zr in zip(p.s_waist_mm, p.zR_mm, strict=True))


def pop_case(pilot: PilotState, ds: float) -> PopCase:
    """POP case of the segment from ``pilot.s_mm`` to ``pilot.s_mm + ds``."""
    start = "in" if is_in(pilot) else "out"
    end = "in" if is_in(pilot, pilot.s_mm + ds) else "out"
    return f"{start}_{end}"  # type: ignore[return-value]


def fresnel_eps_rad(n: float, wl0_um: float, ds_mm: float, theta_max_rad: float) -> float:
    """RC-1 ``ε_F = k_m·|Δs|·sin⁴θ_max/8`` with ``k_m = 2π·n/λ0``."""
    k_m = 2.0 * math.pi * n / (wl0_um * 1e-3)
    return k_m * abs(ds_mm) * math.sin(theta_max_rad) ** 4 / 8.0


def debye_criterion_rad(n: float, wl0_um: float, a_mm: float, z_mm: float) -> float:
    """``k_m·a⁴/(8·|z|³)``: semi-aperture ``a`` at distance ``z`` from the focus (plan §2.3(b) Debye)."""
    k_m = 2.0 * math.pi * n / (wl0_um * 1e-3)
    return k_m * a_mm**4 / (8.0 * abs(z_mm) ** 3)


def out_route(eps_F_rad: float, debye_rad: float | None = None, residual_nyquist_ok: bool = True) -> OutRoute:
    """Route of an ``out`` segment after the RC-1 check.

    - ``debye`` when ``debye_rad > DEBYE_THRESHOLD_RAD``. Pass ``debye_rad`` only for the
      converging segment after the last refracting surface (end plane near focus).
    - ``fresnel`` when ``ε_F ≤ FRESNEL_VALIDITY_MAX_RAD``.
    - otherwise ``concentric`` (exact-sphere transfer), or ``element_a2`` when the residual phase
      itself violates Nyquist.
    """
    if debye_rad is not None and debye_rad > DEBYE_THRESHOLD_RAD:
        return "debye"
    if eps_F_rad <= FRESNEL_VALIDITY_MAX_RAD:
        return "fresnel"
    return "concentric" if residual_nyquist_ok else "element_a2"


def segment_route(
    pilot: PilotState,
    ds: float,
    theta_max_rad: float,
    *,
    debye_rad: float | None = None,
    residual_nyquist_ok: bool = True,
) -> SegmentRoute:
    """Route the segment ``[pilot.s_mm, pilot.s_mm + ds]`` in the pilot's medium.

    ``theta_max_rad`` is the largest ray angle to the pilot axis in the segment (from the a2
    rays). ``debye_rad`` and ``residual_nyquist_ok`` feed :func:`out_route`; they are ignored for
    ``in_in``, which has no out leg.
    """
    case = pop_case(pilot, ds)
    s0, s1 = pilot.s_mm, pilot.s_mm + ds
    w = waist_plane_s_mm(pilot)
    diagnostics: dict[DiagnosticKey, float] = {
        "pop_case": float(get_args(PopCase).index(case)),
        "theta_max_rad": theta_max_rad,
    }
    if debye_rad is not None:
        diagnostics["debye_criterion_rad"] = debye_rad
    if case == "in_in":
        return SegmentRoute(case, None, (RouteStep("asm", s0, s1),), w, None, diagnostics, ())

    eps = fresnel_eps_rad(pilot.n, pilot.wl0_um, ds, theta_max_rad)
    lo, hi = asm_region_s_mm(pilot)
    route = out_route(eps, debye_rad, residual_nyquist_ok)
    if route == "debye" and not ((ds > 0.0 and s0 < lo) or (ds < 0.0 and s0 > hi)):
        route = out_route(eps, None, residual_nyquist_ok)  # no converging leg into the focus
    diagnostics["eps_F_rad"] = eps
    diagnostics["route"] = float(get_args(OutRoute).index(route))
    warnings: tuple[WaveWarning, ...] = ()
    if route == "fresnel":
        first: StepKind = "asm" if case == "in_out" else "fresnel"
        second: StepKind = "asm" if case == "out_in" else "fresnel"
        if case != "out_out":
            in_lo, in_hi = in_region_s_mm(pilot)
            w_leg = min(max(w, in_lo), in_hi)
        else:
            w_leg = w
        steps = (RouteStep(first, s0, w_leg), RouteStep(second, w_leg, s1))
    else:
        steps = _split_at_region(route, s0, s1, lo, hi, residual_nyquist_ok)
        warnings = (
            (
                "fresnel_invalid",
                f"Fresnel 근사 부적합 (ε_F = {eps:.3g} rad, 기준 {FRESNEL_VALIDITY_MAX_RAD} rad): {route} 경로 사용",
            ),
        )
    return SegmentRoute(case, route, steps, w, eps, diagnostics, warnings)


def asm_region_s_mm(pilot: PilotState) -> tuple[float, float]:
    """``(lo, hi)``: the planes a Fresnel-invalid route crosses with ASM instead of an out leg.

    Stigmatic: ``s_waist ∓ zR``, exactly the POP ``in`` region (D8). Astigmatic: the union of the
    per-axis near fields and the span between them, ``[min_i(s_waist_i − zR_i), max_i(s_waist_i + zR_i)]``
    (each axis padded by its own Rayleigh range). It contains the POP ``in`` region (both axes in), and
    every out leg outside it is at least ``zR_i`` from the waist of every axis ``i``: the concentric
    radii ``R_i = s − s_waist_i`` keep their sign, and no concentric leg runs inside the near field of
    either axis, where the pilot radius ``s − s_waist_i`` is far from the true wavefront radius
    (review I2 R3 M1: padding by the tighter zR only left the wide axis 2 mm from its waist with
    ``zR = 20 mm``, 3-9× the error of one ASM leg). The price: an ASM leg between separated astigmatic
    waists can be POP ``out`` on one axis (pop4 widens its window for that).
    """
    sw, zr = pilot.s_waist_mm, pilot.zR_mm
    return min(s - z for s, z in zip(sw, zr, strict=True)), max(s + z for s, z in zip(sw, zr, strict=True))


def in_region_s_mm(pilot: PilotState) -> tuple[float, float]:
    """``(lo, hi)``: the POP ``in`` region, where both axes satisfy ``|s − s_waist_i| ≤ zR_i`` (D8).

    ``lo > hi`` when the per-axis near fields do not overlap (no plane is ``in``).
    """
    sw, zr = pilot.s_waist_mm, pilot.zR_mm
    return max(s - z for s, z in zip(sw, zr, strict=True)), min(s + z for s, z in zip(sw, zr, strict=True))


def _split_at_region(
    route: OutRoute, s0: float, s1: float, lo: float, hi: float, residual_nyquist_ok: bool
) -> tuple[RouteStep, ...]:
    """Legs of a Fresnel-invalid segment cut at the ASM region ``[lo, hi]`` (see :class:`SegmentRoute`)."""
    sign = 1.0 if s1 >= s0 else -1.0
    cuts = sorted((b for b in (lo, hi) if min(s0, s1) < b < max(s0, s1)), key=lambda b: sign * b)
    planes = [s0, *cuts, s1]
    out_kind: StepKind = "concentric" if residual_nyquist_ok else "element_a2"
    legs = [
        RouteStep("asm" if lo <= 0.5 * (a + b) <= hi else out_kind, a, b)
        for a, b in zip(planes, planes[1:], strict=False)
    ]
    if route == "debye":  # the first leg converges onto the region: one Debye step covers both
        legs = [RouteStep("debye", s0, legs[min(1, len(legs) - 1)].s_to_mm), *legs[2:]]
    return tuple(legs)


# --- waist cache ------------------------------------------------------------------------


def waist_plane_s_mm(pilot: PilotState) -> float:
    """The single waist plane cached (and visited by Fresnel legs) for this pilot's segment.

    Stigmatic: the waist. Astigmatic: the zR⁻²-weighted mean of the per-axis waists, which
    minimises ``Σ((s − s_waist_i)/zR_i)²`` and so leans toward the tighter (shorter-zR) axis.
    May lie outside the segment (virtual waist).
    """
    sw, zr = pilot.s_waist_mm, pilot.zR_mm
    wts = [1.0 / (z * z) for z in zr]
    return sum(wi * si for wi, si in zip(wts, sw, strict=True)) / sum(wts)


def waist_pilot(pilot: PilotState) -> PilotState:
    """The pilot carried to :func:`waist_plane_s_mm` in its medium."""
    return propagate(pilot, waist_plane_s_mm(pilot) - pilot.s_mm)


def waist_in_span(pilot: PilotState, s_start_mm: float, s_end_mm: float) -> bool:
    """True if any axis waist lies strictly inside ``(s_start, s_end)`` (either order)."""
    lo, hi = min(s_start_mm, s_end_mm), max(s_start_mm, s_end_mm)
    return any(lo < sw < hi for sw in pilot.s_waist_mm)


def near_caustic_warning(pilot: PilotState, s_start_mm: float, s_end_mm: float) -> WaveWarning | None:
    """``near_caustic`` warning when a pilot waist is inside the element span (plan R2)."""
    lo, hi = min(s_start_mm, s_end_mm), max(s_start_mm, s_end_mm)
    inside = [sw for sw in pilot.s_waist_mm if lo < sw < hi]
    if not inside:
        return None
    return ("near_caustic", f"caustic 근접: pilot waist가 소자 내부에 있음 (s = {inside[0]:.3f} mm)")
