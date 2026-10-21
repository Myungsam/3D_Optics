"""Geometry, ray tracing and paraxial contract (contract v0).

Implements the plan §3.1 blocks ``geometry/frames.py``, ``geometry/apertures.py``,
``trace/tracer.py``, ``trace/aiming.py``, ``paraxial (M3a)`` and
``paraxial/parabasal.py (M3b)``, with decision (e) (reduced ``[y, nθ]`` ABCD
convention, e2) and the M3b perturbation defaults.

The free functions are implemented in their own modules (§3 RC-2); here they
are fixed as callable Protocols (``*Fn``) so lanes and the snapshot test can
check signatures.

Conventions
-----------
- Global coordinates are right-handed, mm; the unfolded optical axis starts as +z.
- Arrays: ray positions/directions are ``(..., 3)`` float64 in global coordinates;
  directions are unit vectors.
- 2×2 ABCD and 4×4 parabasal matrices use reduced coordinates ``[y, nθ]``
  (``[x, y, n·u_x, n·u_y]`` for 4×4), det = 1; reflection uses n′ = −n.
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


@dataclass(frozen=True)
class Frame:
    """Rigid local frame as a 4×4 homogeneous local→global matrix (row-major tuples, hashable).

    Columns 0–2 are the local x, y, z axes in global coordinates; column 3 is the origin.
    Used for surface vertex frames (``surface_frames``) and for the chief-ray intersection
    frame of a ``Field``/``PilotState`` (origin = intersection, z = chief-ray direction).
    Planes in different frames are never summed (§2.3(b) A5).
    """

    matrix: Matrix4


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
    MISSED = 1  # no intersection with the surface
    TIR = 2
    VIGNETTED = 3  # blocked by an aperture/obscuration
    NO_CONVERGENCE = 4  # intersection Newton did not reach 1e-12 mm


@dataclass(eq=False)
class RayBundle:
    pos: NDArray[np.float64]  # (N, 3) global, mm
    dir: NDArray[np.float64]  # (N, 3) global unit vectors
    wl_um: float
    opl: NDArray[np.float64] | None = None  # (N,) initial optical path, mm; None = zeros
    surface_index: int = 0  # surface the rays start on (or just before)


@dataclass(eq=False)
class TraceResult:
    """Row 0 is the input bundle; row k (k ≥ 1) is the intersection with surface
    ``start_surface + k − 1``. Rows after a ray's failure are NaN."""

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
    """Cardinal data; principal planes are in global unfolded path coordinate s (mm)."""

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


class SurfaceFramesFn(Protocol):
    """``geometry/frames.surface_frames``: global vertex frame per surface (COORDBRK, SCBD before,
    SCAD after; the post-SCBD restore rule is fixed by the F13/F15 oracle)."""

    def __call__(self, system: LensSystem) -> list[Frame]: ...


class ApertureMaskFn(Protocol):
    """``geometry/apertures.aperture_mask``: anti-aliased transmission in [0, 1] sampled at local
    coordinates ``x``, ``y`` (mm, broadcastable) with pixel pitch ``dx``, ``dy``."""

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
    """``trace/tracer.trace``: real 3D trace (Newton intersection 1e-12 mm, vector Snell, reflection,
    TIR, apertures)."""

    def __call__(
        self, system: LensSystem, rays: RayBundle, glass: GlassProvider, *, start_surface: int = 1
    ) -> TraceResult: ...


class AimChiefRayFn(Protocol):
    """``trace/aiming.aim_chief_ray``: one ray from ``obj_point_mm`` (x, y, z global) through the
    stop centre."""

    def __call__(
        self,
        system: LensSystem,
        obj_point_mm: tuple[float, float, float],
        wl_um: float,
        glass: GlassProvider,
    ) -> RayBundle: ...


class ElementMatricesFn(Protocol):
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
    """``paraxial/parabasal.parabasal_matrices``: per-surface 4×4 reduced matrices around the chief
    ray by central differences (8 rays), ``eps = (mm, rad)``."""

    def __call__(
        self,
        system: LensSystem,
        chief: TraceResult,
        wl_um: float,
        glass: GlassProvider,
        eps: tuple[float, float] = PARABASAL_EPS,
    ) -> list[NDArray[np.float64]]: ...


class PropagateQFn(Protocol):
    """``Q′ = (A Q + B)(C Q + D)⁻¹`` with 2×2 blocks of the 4×4 ``M4``."""

    def __call__(self, Q: NDArray[np.complex128], M4: NDArray[np.float64]) -> NDArray[np.complex128]: ...
