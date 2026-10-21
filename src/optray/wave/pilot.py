"""Pilot Gaussian bookkeeping for the POP segment rules (plan §2.3(b) b3, M4 l.507; D8, RC-1).

This module owns only:

- the pilot maps: free space ``Q′ = Q + ds/n`` and a 4×4 reduced ABCD
  ``Q′ = (A·Q + B)(C·Q + D)⁻¹`` (``[x, y, n·u_x, n·u_y]``, F-asm-7);
- the POP in/out decision per plane and per segment: a plane is ``in`` only if **both**
  pilot axes satisfy ``|s − s_waist_i| ≤ zR_i`` (D8);
- the route of each POP case, including the RC-1 Fresnel-validity switch
  (``ε_F = k_m·|Δs|·sin⁴θ_max/8 > FRESNEL_VALIDITY_MAX_RAD`` -> no Fresnel);
- the waist-cache helpers (which waist plane a segment caches, near-caustic check).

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
from the waist plane, or one of the non-Fresnel ``OutRoute`` values covering the whole segment."""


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
    - Fresnel-invalid ``out`` cases use one ``concentric`` / ``debye`` / ``element_a2`` step s0→s1.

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


def _advance_frame(frame: Frame, ds: float) -> Frame:
    """Move the origin (column 3) by ``ds`` along local z (column 2) (F-asm-4)."""
    return Frame(tuple((r[0], r[1], r[2], r[3] + ds * r[2]) for r in frame.matrix))  # type: ignore[arg-type]


def propagate(pilot: PilotState, ds: float) -> PilotState:
    """Free-space pilot over ``ds`` mm in the pilot's medium: ``Q + (ds/n)·I``, ``s_mm + ds``."""
    q = pilot.Q + (ds / pilot.n) * np.eye(2)
    return replace(pilot, Q=q, s_mm=pilot.s_mm + ds, frame=_advance_frame(pilot.frame, ds))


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
    evaluated at that plane.
    """
    p = pilot if s_mm is None else propagate(pilot, s_mm - pilot.s_mm)
    return all(abs(p.s_mm - sw) <= zr for sw, zr in zip(p.s_waist_mm, p.zR_mm, strict=True))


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
    route = out_route(eps, debye_rad, residual_nyquist_ok)
    diagnostics["eps_F_rad"] = eps
    diagnostics["route"] = float(get_args(OutRoute).index(route))
    warnings: tuple[WaveWarning, ...] = ()
    if route == "fresnel":
        first: StepKind = "asm" if case == "in_out" else "fresnel"
        second: StepKind = "asm" if case == "out_in" else "fresnel"
        steps = (RouteStep(first, s0, w), RouteStep(second, w, s1))
    else:
        steps = (RouteStep(route, s0, s1),)
        warnings = (
            (
                "fresnel_invalid",
                f"Fresnel 근사 부적합 (ε_F = {eps:.3g} rad, 기준 {FRESNEL_VALIDITY_MAX_RAD} rad): {route} 경로 사용",
            ),
        )
    return SegmentRoute(case, route, steps, w, eps, diagnostics, warnings)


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
