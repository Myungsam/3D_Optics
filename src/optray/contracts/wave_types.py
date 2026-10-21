"""Wave-propagation contract (contract v0).

Implements plan §3.1 ``optray/contracts/wave_types.py`` (RC-2), the ``wave`` and
``wave/metrics.py`` blocks, and the parameters of §2.3(a) (a2 inverse-aimed
surface operator, a3 hybrid selection, a1 oracle), §2.3(b) (POP 4 cases,
Fresnel validity check RC-1, concentric transfer, Debye step, Nyquist watch)
and §2.3(c) (field cache).

Conventions
-----------
- ``Field.u`` is complex64 with shape ``(ny, nx)``, indexed ``u[iy, ix]``; the
  optical axis (frame origin) is at pixel ``(ny // 2, nx // 2)``.
- ``Field.u`` is the *residual* field relative to the reference named by
  ``representation``; the full field is ``u · exp(i·φ_ref)``.
- Pilot ``Q`` is the 2×2 complex beam-parameter matrix in reduced form
  (q̂ = q/n, e2), so the Gaussian phase is ``exp(−i k0/2 · rᵀ Q⁻¹ r)`` and
  ``Q′ = (AQ + B)(CQ + D)⁻¹`` with the 4×4 parabasal blocks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from optray.contracts.glass_types import GlassProvider
from optray.contracts.optics_types import Frame, TraceResult
from optray.contracts.zmx_types import LensSystem

Representation = Literal["plane", "sphere_exact", "sphere_quad", "pupil_dc"]
"""Reference the residual field is taken against:
``plane`` (none), ``sphere_exact`` (exact sphere, radii ``ref_R``), ``sphere_quad``
(quadratic phase from ``ref_Q``), ``pupil_dc`` (pupil P(α, β) on a direction-cosine grid)."""

SurfaceModel = Literal["ray", "hybrid", "thin"]
"""``ray`` = a2 inverse-aimed operator (main path), ``hybrid`` = a3 measured choice, ``thin`` = a1 oracle."""

PopCase = Literal["in_in", "in_out", "out_in", "out_out"]
"""POP case from the distance to the pilot waist: ``|s − s_waist| ≤ z_R`` is ``in``."""

OutRoute = Literal["fresnel", "concentric", "element_a2", "debye"]
"""Route of an ``out`` segment after the RC-1 Fresnel validity check."""

FIELD_DTYPE = np.complex64

GRID_N_DEFAULT = 512
GRID_N_PREVIEW = 256
GRID_N_MAX = 2048

A2_GRID = 128  # rays per axis traced by the inverse-aimed operator
A2_NEWTON_MAX_ITER = 8
A2_NEWTON_TOL_MM = 1e-9
A2_FD_STEP_MM = 1e-4  # per-ray finite-difference Jacobian refresh
A2_SPLINE_ORDER = 3  # scipy.ndimage.map_coordinates order for input sampling
A3_PROBE_GRID = 32
A3_RMS_THRESHOLD_WAVES = 1.0 / 50.0  # use a1 when RMS(a1 − a2) ≤ λ/50 on the probe
APERTURE_SUPERSAMPLE = 4
FRESNEL_VALIDITY_MAX_RAD = 0.5  # ε_F = k_m·Δs·sin⁴θ_max/8 above this -> no Fresnel
DEBYE_THRESHOLD_RAD = 0.5  # k·a⁴/(8z³) above this in the last converging segment -> Debye
NYQUIST_GRADIENT_LIMIT = math.pi / 2  # max|∇(φ_res + φ_tilt)|·dx must stay below this
ISO11146_WINDOW = 3.0


@dataclass(frozen=True)
class Medium:
    n: float
    glass_name: str | None


@dataclass(frozen=True)
class GridSpec:
    n: int = GRID_N_DEFAULT
    preview_n: int = GRID_N_PREVIEW
    n_max: int = GRID_N_MAX
    auto_promote: bool = True  # double N on Nyquist violation up to n_max (off for AC-18)
    dx_mm: float | None = None  # None = chosen from the pilot
    dy_mm: float | None = None


@dataclass(eq=False)
class Field:
    u: NDArray[np.complex64]
    dx: float  # mm, or dα for pupil_dc
    dy: float
    wl0_um: float  # vacuum wavelength
    n: float  # medium index
    s_mm: float  # unfolded chief-ray path coordinate
    representation: Representation
    ref_Q: NDArray[np.complex128] | None  # 2×2, for sphere_quad
    ref_R: tuple[float, float] | None  # exact sphere radii (x, y), for sphere_exact / pupil_dc focus sphere
    frame: Frame  # chief-ray intersection frame (origin = intersection, z = chief-ray direction)


@dataclass(frozen=True, eq=False)
class PilotState:
    """Frozen but identity-hashed: ``Q`` is an ndarray."""

    Q: NDArray[np.complex128]  # 2×2 reduced complex beam-parameter matrix
    s_waist_mm: float
    zR_mm: tuple[float, float]
    frame: Frame


@dataclass(eq=False)
class PropResult:
    field: Field
    pilot: PilotState
    extras: Mapping[str, Field] = field(default_factory=dict)  # e.g. extras["waist"] for the cache
    diagnostics: Mapping[str, float] = field(default_factory=dict)  # e.g. "theta_max_rad", "eps_F_rad"
    warnings: tuple[str, ...] = ()  # e.g. near-caustic, Nyquist badge


@runtime_checkable
class Propagator(Protocol):
    """One propagation segment of length ``ds`` (mm) in ``medium``
    (``wave/propagators/{asm,fresnel1,fresnel2,debye,concentric,pop4}.py``)."""

    def __call__(self, field: Field, pilot: PilotState, ds: float, medium: Medium) -> PropResult: ...


@runtime_checkable
class CancelToken(Protocol):
    def is_cancelled(self) -> bool: ...


JacobianSeed = Callable[[int], NDArray[np.float64]]
"""Surface index -> 4×4 parabasal block used as the initial Newton Jacobian (W4 wires M3b in)."""


@runtime_checkable
class SurfaceOperator(Protocol):
    """Maps a field on the input tangent plane (through the chief-ray/surface intersection,
    normal to the incoming chief ray) to the output tangent plane (normal to the outgoing one)."""

    surface_index: int
    model: Literal["ray", "thin"]

    def __call__(self, field: Field, pilot: PilotState) -> PropResult: ...


class SurfaceOperatorFactory(Protocol):
    """``wave/surface_op/{inverse_aim,thin,hybrid}.py`` builders.

    ``end_surface_index`` selects element mode (S1 input plane to S2 output plane, RC-1
    alternative 2); ``out_s_mm`` stops at an intermediate plane inside the element.
    Without ``jacobian_seed`` the operator seeds itself by finite differences (RC-3).
    """

    def __call__(
        self,
        system: LensSystem,
        glass: GlassProvider,
        chief: TraceResult,
        surface_index: int,
        wl_um: float,
        *,
        end_surface_index: int | None = None,
        out_s_mm: float | None = None,
        n_rays: int = A2_GRID,
        jacobian_seed: JacobianSeed | None = None,
    ) -> SurfaceOperator: ...


@runtime_checkable
class FieldCache(Protocol):
    """Per-segment surface-exit fields, pilot-waist fields and (concentric/Debye) residual or
    pupil fields; every z query is one transform."""

    is_preview: bool

    def at(self, s_mm: float) -> Field: ...

    def medium_mask(self, s_mm: float) -> NDArray[np.bool_]: ...

    def ideal_at(self, s_mm: float) -> NDArray[np.float64]:
        """Ideal ABCD/Gaussian-q intensity on the same grid as ``at(s_mm)``."""
        ...

    def s_range(self) -> tuple[float, float]: ...


@runtime_checkable
class WavePipeline(Protocol):
    """``wave/pipeline.WavePipeline``; constructed via ``engine_api.WavePipelineFactory``."""

    def build_cache(self, cancel: CancelToken | None = None, preview: bool = False) -> FieldCache: ...


class SecondMomentRadiusFn(Protocol):
    """``wave/metrics.second_moment_radius``: ISO 11146 (x, y) radius in mm with noise-floor removal
    and an iterated 3×D4σ window."""

    def __call__(self, field: Field, *, iso11146_window: float = ISO11146_WINDOW) -> tuple[float, float]: ...
