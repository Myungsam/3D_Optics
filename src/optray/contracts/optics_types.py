"""Geometry, ray tracing and paraxial contract (contract v1; v1.2 adds ``Frame.translated_along_z``).

Implements the plan §3.1 blocks ``geometry/frames.py``, ``geometry/apertures.py``,
``trace/tracer.py``, ``trace/aiming.py``, ``paraxial (M3a)`` and
``paraxial/parabasal.py (M3b)``, decision (e) (reduced ABCD convention, e2),
the M3b perturbation defaults, and I0 decisions D1, D11, D18, D19, D20,
F-geom-1/5/6 and F-asm-7.

The free functions are implemented in their own modules (§3 RC-2); here they
are fixed as callable Protocols (``*Fn``), located via
``engine_api.ENTRYPOINTS``.

Conventions
-----------
- Units: mm for lengths, µm for wavelengths, rad unless a name says ``_deg``.
- Global coordinates are right-handed; the unfolded optical axis starts as +z.
  Ray positions/directions are ``(..., 3)`` float64 in global coordinates;
  directions are unit vectors.
- Phase sign (D18, Siegman): time factor exp(+iωt), propagation exp(−ikz).
  Every phase in the program is ``phase = −k0·OPL`` (OPL in mm, k0 = 2π/λ0).
- s origin (D19): ``s = 0`` at the SURF 1 vertex, measured along the unfolded
  chief-ray path; negative s is upstream.
- Clipping (D20): only ``Surface.apertures`` clip rays (``RayFailure.VIGNETTED``);
  ``semi_diameter`` never does.
- Matrices: 2×2 ABCD and 4×4 parabasal matrices are in reduced form, ``[y, n·u]``
  and ``[x, y, n·u_x, n·u_y]``, det = 1, reflection n′ = −n. Free space is
  ``B = (d/n)·I``. The unreduced Mondal e1 form exists only as 2×2 in
  ``paraxial/mondal.py`` (F-asm-7).
- Frames: a :class:`Frame` is a rigid local→global transform. Surface vertex
  frames come from ``surface_frames``; a field/pilot frame has its origin on the
  chief ray at the plane's s and its local z along the chief ray.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from optray.contracts.glass_types import GlassProvider
from optray.contracts.zmx_types import LensSystem, Surface

Matrix4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]

AxisName = Literal["x", "y"]

PARABASAL_EPS: tuple[float, float] = (1e-3, 1e-5)
"""M3b central-difference perturbation: (position mm, direction rad)."""

INTERSECT_TOL_MM = 1e-12
"""Newton stop: residual |sag − z| along the ray (F-geom-5)."""
INTERSECT_MAX_ITER = 30


@dataclass(frozen=True)
class Frame:
    """Rigid local frame as a 4×4 homogeneous local→global matrix (row-major tuples, hashable).

    Columns 0–2 are the local x, y, z axes in global coordinates; column 3 is the origin.
    Planes in different frames are never summed (§2.3(b) A5).
    """

    matrix: Matrix4

    def translated_along_z(self, ds: float) -> Frame:
        """New frame with the origin (column 3) moved by ``ds`` mm along local z (column 2); the
        axes are unchanged. ``ds`` may be negative. This is the propagator frame step (F-asm-4,
        contract v1.2)."""
        return Frame(tuple((r[0], r[1], r[2], float(r[3] + ds * r[2])) for r in self.matrix))  # type: ignore[arg-type]


IDENTITY_FRAME = Frame(
    (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )
)


class RayFailure(IntEnum):
    OK = 0
    MISSED = 1  # no real root, or the hit falls outside the sag domain (NaN sag)
    TIR = 2
    VIGNETTED = 3  # blocked by an explicit aperture/obscuration (D20); fail_surface says which
    NO_CONVERGENCE = 4  # intersection Newton did not reach INTERSECT_TOL_MM


@dataclass(eq=False)
class RayBundle:
    pos: NDArray[np.float64]  # (N, 3) global, mm
    dir: NDArray[np.float64]  # (N, 3) global unit vectors
    wl_um: float
    opl: NDArray[np.float64] | None = None  # (N,) initial optical path, mm; None = zeros
    surface_index: int = 0  # surface the rays start on (or just before)


@dataclass(eq=False)
class TraceResult:
    """Trace output (D11).

    Row 0 is the input bundle; row k (k ≥ 1) is surface ``start_surface + k − 1``, so
    ``n`` = number of surfaces from ``start_surface`` to the last surface inclusive. Every
    surface gets a row, COORDBRK included (where the ray crosses that surface's local
    z = 0 plane, no refraction). ``opl`` accumulates from row 0. Rows after a ray's
    failure are NaN.
    """

    pos: NDArray[np.float64]  # (n+1, N, 3)
    dir: NDArray[np.float64]  # (n+1, N, 3), direction after refraction/reflection
    opl: NDArray[np.float64]  # (n+1, N), cumulative optical path length, mm
    valid: NDArray[np.bool_]  # (N,)
    fail_reason: NDArray[np.int8]  # (N,), RayFailure values
    fail_surface: NDArray[np.int64]  # (N,), surface index of failure, −1 if valid
    wl_um: float
    start_surface: int


@dataclass(frozen=True)
class Cardinal:
    """Cardinal data; principal planes are in unfolded path coordinate s (mm, D19)."""

    efl_mm: float  # −1/C (e2)
    bfl_mm: float  # −n_img·A/C
    ffl_mm: float
    h_s_mm: float  # front principal plane H
    hp_s_mm: float  # rear principal plane H′
    axis: AxisName
    wl_um: float


ElementMatrix = tuple[str, NDArray[np.float64], float]
"""(label, 2×2 reduced ABCD matrix, s position in mm) as returned by ``element_matrices``."""


# --- Free-function signatures --------------------------------------------------


class SagFn(Protocol):
    """``geometry/sag/<kind>.sag`` (F-geom-1): ``(z, ∂z/∂x, ∂z/∂y)`` at local ``x``, ``y`` (mm,
    broadcastable arrays), NaN outside the sag domain. PARAXIAL and COORDBRK use the plane
    ``z = 0``. Intersection is the tracer's generic Newton, seeded by the sphere/plane solution."""

    def __call__(
        self, surface: Surface, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...


class ParaxialElementFn(Protocol):
    """``optics/paraxial_element.deflect``: ray map for PARAXIAL (D1). In the surface local frame,
    ``n·t′ = n·t − h/f`` with t the slopes along the propagation, t = (dx, dy)/|dz|, h = (x, y)
    (v1.6: f > 0 converges for either sign of dz, Zemax convention); returns renormalised directions.
    ``pos_local``/``dir_local`` are (N, 3); ``n`` is the (air) index on both sides."""

    def __call__(
        self, surface: Surface, pos_local: NDArray[np.float64], dir_local: NDArray[np.float64], n: float
    ) -> NDArray[np.float64]: ...


class ParaxialAbcdFn(Protocol):
    """``optics/paraxial_element.abcd``: reduced 2×2 ``[[1, 0], [−1/f, 1]]`` of a PARAXIAL surface
    (identity for ``f = inf``). ``paraxial/reduced`` calls it lazily for PARAXIAL surfaces."""

    def __call__(self, surface: Surface) -> NDArray[np.float64]: ...


class ToReducedFn(Protocol):
    """``paraxial/mondal.to_reduced``: e1 -> e2, ``M_e2 = diag(1, n_out)·M_e1·diag(1, 1/n_in)``."""

    def __call__(self, M: NDArray[np.float64], n_in: float, n_out: float) -> NDArray[np.float64]: ...


class SurfaceFramesFn(Protocol):
    """``geometry/frames.surface_frames``: global vertex frame per surface (COORDBRK, SCBD before,
    SCAD after; the post-SCBD restore rule is fixed by the F13/F15 oracle)."""

    def __call__(self, system: LensSystem) -> list[Frame]: ...


class ApertureMaskFn(Protocol):
    """``geometry/apertures.aperture_mask``: anti-aliased transmission in [0, 1] of
    ``surface.apertures`` (D20) sampled at local ``x``, ``y`` (mm, broadcastable) with pixel
    pitch ``dx``, ``dy``. No apertures -> all ones."""

    def __call__(
        self,
        surface: Surface,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        dx: float,
        dy: float,
        supersample: int = 4,
    ) -> NDArray[np.float64]: ...


class TraceFn(Protocol):
    """``trace/tracer.trace``: real 3D trace (generic Newton intersection, vector Snell,
    reflection, TIR, apertures only per D20)."""

    def __call__(
        self, system: LensSystem, rays: RayBundle, glass: GlassProvider, *, start_surface: int = 1
    ) -> TraceResult: ...


class AimChiefRayFn(Protocol):
    """``trace/aiming.aim_chief_ray``: one ray from ``obj_point_mm`` (x, y, z global) through the
    stop centre.

    v1.5: for an object at infinity (SURF 0 DISZ = inf) ``obj_point_mm`` is read as
    ``(field_x_deg, field_y_deg, ignored)``; the ray direction is proportional to
    ``(tan hx, tan hy, 1)`` and its launch point lies on the SURF 1 vertex plane (global z = 0, D19).
    Raises ``ValueError`` with the reason when the stop cannot be reached or aiming does not converge.

    v1.7: ``target_local`` is the aim point (x, y) in the STOP surface's local frame; default (0, 0) is
    the stop vertex. Pass the stop aperture centre (its decentre) for systems whose clear aperture is
    decentred from the vertex (OAPs such as MPD124), so the chief ray passes the aperture centre."""

    def __call__(
        self,
        system: LensSystem,
        obj_point_mm: tuple[float, float, float],
        wl_um: float,
        glass: GlassProvider,
        *,
        target_local: tuple[float, float] = (0.0, 0.0),
    ) -> RayBundle: ...


class ElementMatricesFn(Protocol):
    """``paraxial/reduced.element_matrices`` (e2). ``paraxial/mondal.element_matrices`` has the
    same signature and returns the unreduced Mondal e1 form for display and cross-checks."""

    def __call__(
        self, system: LensSystem, wl_um: float, glass: GlassProvider, axis: AxisName
    ) -> list[ElementMatrix]: ...


class CardinalPointsFn(Protocol):
    def __call__(
        self, system: LensSystem, wl_um: float, glass: GlassProvider, axis: AxisName = "y"
    ) -> Cardinal: ...


class ConjugateFn(Protocol):
    """Returns (image position s in mm, lateral magnification), using H and H′."""

    def __call__(
        self, system: LensSystem, wl_um: float, glass: GlassProvider, s_obj_mm: float
    ) -> tuple[float, float]: ...


class ParabasalMatricesFn(Protocol):
    """``paraxial/parabasal.parabasal_matrices``: central differences with Richardson extrapolation at
    eps and eps/2 (16 rays; v1.7, CCR parabasal), ``eps = (mm, rad)``.

    Returns one **refraction-only** reduced 4×4 per traced surface, mapping the input tangent
    plane to the output tangent plane at the chief-ray intersection; entry j is surface
    ``chief.start_surface + j``. Gaps are ``[[I, (L/n)·I], [0, I]]`` with L the chief-ray
    segment length (not returned). ``JacobianSeed(i)`` returns entry ``i − start_surface``.
    """

    def __call__(
        self,
        system: LensSystem,
        chief: TraceResult,
        wl_um: float,
        glass: GlassProvider,
        eps: tuple[float, float] = PARABASAL_EPS,
    ) -> list[NDArray[np.float64]]: ...


class PropagateQFn(Protocol):
    """``Q′ = (A Q + B)(C Q + D)⁻¹`` with 2×2 blocks of the 4×4 ``M4`` (Q reduced, see wave_types)."""

    def __call__(self, Q: NDArray[np.complex128], M4: NDArray[np.float64]) -> NDArray[np.complex128]: ...
