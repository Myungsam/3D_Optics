"""Wave-propagation contract (contract v1; v1.2 additions marked).

Implements plan §3.1 ``optray/contracts/wave_types.py`` (RC-2), the ``wave`` and
``wave/metrics.py`` blocks, the parameters of §2.3(a) (a2 inverse-aimed surface
operator, a3 hybrid selection, a1 oracle), §2.3(b) (POP 4 cases, Fresnel
validity check RC-1, concentric transfer, Debye step, Nyquist watch) and
§2.3(c) (field cache), with I0 decisions C4, C5, D8–D10, D14, D18, D19 and
F-asm-1..14.

Sign convention (D18 revision 2, Siegman)
-----------------------------------------
- Time factor exp(+iωt), propagation exp(−ikz). Every phase is ``phase = −k0·OPL``;
  the pipeline converts OPL to phase only through this rule.
- ASM: full-field transfer ``H = exp(−i·k_z·Δs)``, ``k_z = √((k0·n)² − kx² − ky²)``;
  evanescent components are removed (band-limited). Because the on-axis carrier
  ``exp(−i·k0·n·Δs)`` is not stored, the envelope kernel is
  ``H_env = exp(−i·(k_z − k0·n)·Δs) = exp(+i·2π·Δs·(n/λ0 − √((n/λ0)² − f²)))``.
- Gaussian beam: ``U ∝ exp(−i·k0/2 · rᵀ Q⁻¹ r)``. Physical q = (s − s_waist) + i·zR and
  Q = q/n, so Im Q ≻ 0; at the waist ``Q = i·zR/n``; free space ``Q′ = Q + d/n``; scalar
  ``Q⁻¹ = n/R − i·λ0/(π·w²)``.
- Exact sphere reference: ``φ_ref = −k0·n·sgn(R)·(√(r² + R²) − |R|)``; R > 0 diverges
  (centre upstream at ``s_mm − R``), R < 0 converges.
- Anamorphic exact reference (v1.2, CCR wave-concentric 1–3): ``sphere_exact`` allows
  ``ref_R = (R_x, R_y)`` with R_x ≠ R_y. With ``t = (x/R_x, y/R_y)`` (constant along each ray
  through the centre) and ``G(t) = √(1 + |t|²) − 1``: ``φ_ref = −k0·n·F``,
  ``F = ½·R_x·(G(t) − G(t_y) + G(t_x)) + ½·R_y·(G(t) + G(t_y) − G(t_x))``
  (:func:`sphere_exact_phase`). R_x = R_y = R gives D18 above; the quadratic term is
  ``(x²/R_x + y²/R_y)/2``; ``F(R + Δs) − F(R) = Δs·G(t)`` along rays.
  The reference axes are the Field frame's x/y axes (no separate reference angle). A producer
  whose principal axes are rotated by θ rotates the output frame by θ about local z, so such a
  plane is in a different ``Frame`` (A5). For a ``plane`` input converted to ``sphere_exact``
  the reference centre is the pilot focus: ``R_i = s_mm − s_waist_i`` (not ``n/Re(Q⁻¹)``).
- Thin element (a1 oracle): ``exp(+i·k0·(n′ − n)·sag)``. PARAXIAL: ``exp(+i·k0·r²/(2f))``.

Carrier and coherent sums (F-asm-2)
-----------------------------------
``Field.u`` is the envelope. The full field is
``u · exp(i·φ_ref(representation)) · exp(−i·k0·OPL_chief)``; the chief-ray carrier is
never stored. Fields may be added coherently only if they share frame, ``s_mm``,
representation/reference, grid and chief path (same source point); anything else is
summed as intensity (GSM modes, LED patches and Abbe points are intensity sums).

Units, grid and frames
----------------------
- mm for lengths, µm for wavelengths (``wl0_mm``/``k0_per_mm`` properties convert).
- ``Field.u`` is complex64 with shape ``(ny, nx)``, indexed ``u[iy, ix]``; the chief ray
  (frame origin) is at pixel ``(ny // 2, nx // 2)``.
- ``s`` is the unfolded chief-ray path coordinate, 0 at the SURF 1 vertex (D19).
- v1.8 label rule (W4, CCR wave-pipeline 1): every plane through the chief-ray hit of surface k (its
  input and output tangent planes) is labelled ``s = vertex_s_mm[k] + z_k``, z_k the local z of the
  hit in surface k's frame (the side-view display rule). Between consecutive stations (source plane
  and hits) s is affine in the chief path length, so labels never jump and every hit plane sits on
  the traced hit. The label equals the unfolded path when the chief meets the vertices.
- ``frame`` (Field and PilotState): origin on the chief ray at ``s_mm``, local z along the
  chief ray. A propagator moves the origin by ``ds`` along local z (column 2) and sets
  ``s_mm += ds`` (F-asm-4).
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
from optray.contracts.zmx_types import LensSystem, Surface

Representation = Literal["plane", "sphere_exact", "sphere_quad", "pupil_dc"]
"""Reference the residual field is taken against:
``plane`` (none), ``sphere_exact`` (exact sphere, signed radii ``ref_R``), ``sphere_quad``
(quadratic phase from ``ref_Q``), ``pupil_dc`` (pupil P(α, β) on a direction-cosine grid)."""

SurfaceModel = Literal["ray", "hybrid", "thin"]
"""``ray`` = a2 inverse-aimed operator (main path), ``hybrid`` = a3 measured choice, ``thin`` = a1 oracle."""

PopCase = Literal["in_in", "in_out", "out_in", "out_out"]
"""POP case: a plane is ``in`` only if both pilot axes satisfy |s − s_waist_i| ≤ zR_i (D8)."""

OutRoute = Literal["fresnel", "concentric", "element_a2", "debye"]
"""Route of an ``out`` segment after the RC-1 Fresnel validity check."""

DiagnosticKey = Literal[
    "theta_max_rad",
    "eps_F_rad",
    "debye_criterion_rad",
    "nyquist_ratio",
    "energy_ratio",
    "newton_max_residual_mm",
    "n_holes",
    "pop_case",
    "route",
    "band_limit_fx_per_mm",
    "band_limit_fy_per_mm",
    "nyquist_fx_per_mm",
    "nyquist_fy_per_mm",
    "pad",
    # v1.12 (W6 perf-surfaceop): an a1/a2 operator's output/input power ratio from its numeric map alone
    # (holes, window, Jacobian), excluding aperture clipping (D20), for the build-side loss ledger
    "map_energy_ratio",
]
"""Keys of ``PropResult.diagnostics`` (F-asm-10). Values are float; ``pop_case`` and ``route``
are indices into ``get_args(PopCase)`` / ``get_args(OutRoute)``. ASM (v1.1b): ``band_limit_f*_per_mm``
(Matsushima limit), ``nyquist_f*_per_mm`` (0.5/d), ``pad`` (padding factor as float)."""

WarningCode = Literal[
    "near_caustic",
    "nyquist",
    "na_gt_0p5",
    "fresnel_invalid",
    "grid_promoted",
    "proxy_glass",
    "molded_glass",
    "birefringent_o_only",
    "model_glass",
    "s_clamped",
    # v1.2: |1 − energy_ratio| > [ac10].tol_rel_power (CCR c-wave-asm 1); v1.7: also power lost by the
    # numerics (map holes, window) or a blocked chief ray / beam in the a2 operator
    "energy_loss",
    "pop_case_mismatch",  # v1.2: a propagator was called on a POP case it does not cover, e.g. ASM off in_in
    # v1.11 (CCR engine-session 3): mask imaging of a laser with M² ≠ 1 is computed with coherent illumination
    "m2_not_modelled",
]
WaveWarning = tuple[WarningCode, str]
"""(code, Korean display text) (F-asm-10)."""

FIELD_DTYPE = np.complex64

GRID_N_DEFAULT = 512
GRID_N_PREVIEW = 256
GRID_N_MAX = 2048

# full-tier rays per axis of the inverse-aimed operator; v1.7: by tier, 64 up to GRID_N_PREVIEW and
# A2_GRID above it (inverse_aim.n_rays_for_grid; SurfaceOperatorFactory n_rays=None)
A2_GRID = 128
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
INDEX_MATCH_TOL = 1e-12  # |field.n − medium.n| allowed by propagators (F-asm-3)
ENERGY_LOSS_WARN_REL = 0.01  # v1.3: |P_out/P_in − 1| above this -> WaveWarning "energy_loss"; = [ac10].tol_rel_power
ISOTROPY_TOL = 1e-12  # PilotState.axes_angle_rad isotropy test (D8)


def _positive(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _readonly_q(q: object, name: str) -> NDArray[np.complex128]:
    arr = np.array(q, dtype=np.complex128)
    if arr.shape != (2, 2):
        raise ValueError(f"{name} must have shape (2, 2), got {arr.shape}")
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True)
class Medium:
    n: float
    glass_name: str | None  # feeds warnings only


@dataclass(frozen=True)
class GridSpec:
    n: int = GRID_N_DEFAULT
    preview_n: int = GRID_N_PREVIEW
    n_max: int = GRID_N_MAX
    # v1.6 (CCR fix-i2-pop4): adapt the grid up to n_max. Double N on a Nyquist violation; pop4 ASM legs widen
    # the window and may coarsen the pitch (band-limited, at most pop4.MAX_PITCH_COARSEN). Off for AC-18.
    auto_promote: bool = True
    dx_mm: float | None = None  # None = chosen from the pilot
    dy_mm: float | None = None
    pad: Literal[1, 2] = 2
    """FFT zero padding: 2 = linear convolution (default everywhere); 1 only for periodic masks
    (AC-15) or when the caller asserts the support is within N/2 (F-asm-9)."""


@dataclass(frozen=True, eq=False)
class Field:
    """Sampled envelope on one plane; frozen and identity-hashed, arrays read-only (F-asm-11).

    ``__post_init__`` raises ``ValueError`` unless ``u`` is 2-D complex64, ``dx``, ``dy``,
    ``wl0_um``, ``n`` are finite and > 0, and the references match ``representation``:
    ``plane`` -> both None; ``sphere_quad`` -> ``ref_Q`` (2, 2), ``ref_R`` None;
    ``sphere_exact``/``pupil_dc`` -> ``ref_R`` set, ``ref_Q`` None. ``u`` (not copied) and
    ``ref_Q`` are made read-only; propagators copy before modifying.

    - ``sphere_quad``: ``φ_ref = −(k0/2)·rᵀ Re(ref_Q⁻¹) r`` (D10).
    - ``sphere_exact``: ``φ_ref`` per D18 with the signed radii ``ref_R``; anamorphic
      (R_x ≠ R_y) along the frame x/y axes per :func:`sphere_exact_phase` (v1.2).
    - ``pupil_dc`` (D9): ``u`` sampled on the (α, β) direction-cosine grid, ``dx``/``dy`` are
      dα/dβ (dimensionless), the centre pixel is the chief-ray direction, ``ref_R`` is the
      signed radius of the sphere P was sampled on (focus at ``s_mm − ref_R``), ``n`` is the
      image-space index.
    """

    u: NDArray[np.complex64]
    dx: float  # mm, or dα for pupil_dc
    dy: float
    wl0_um: float  # vacuum wavelength
    n: float  # medium index
    s_mm: float  # s label (D19; v1.8 label rule in the module docstring)
    representation: Representation
    ref_Q: NDArray[np.complex128] | None  # 2×2 reduced Q, for sphere_quad
    ref_R: tuple[float, float] | None  # signed sphere radii (x, y), for sphere_exact / pupil_dc
    frame: Frame  # origin on the chief ray at s_mm, local z along the chief ray

    def __post_init__(self) -> None:
        u = self.u
        if not isinstance(u, np.ndarray) or u.ndim != 2 or u.dtype != FIELD_DTYPE:
            raise ValueError("Field.u must be a 2-D complex64 ndarray")
        for name in ("dx", "dy", "wl0_um", "n"):
            _positive(name, getattr(self, name))
        rep = self.representation
        if rep == "plane":
            if self.ref_Q is not None or self.ref_R is not None:
                raise ValueError("plane field must have ref_Q and ref_R None")
        elif rep == "sphere_quad":
            if self.ref_Q is None or self.ref_R is not None:
                raise ValueError("sphere_quad field needs ref_Q and ref_R None")
            object.__setattr__(self, "ref_Q", _readonly_q(self.ref_Q, "ref_Q"))
        elif rep in ("sphere_exact", "pupil_dc"):
            if self.ref_R is None or self.ref_Q is not None:
                raise ValueError(f"{rep} field needs ref_R and ref_Q None")
        else:
            raise ValueError(f"unknown representation {rep!r}")
        u.flags.writeable = False

    @property
    def wl0_mm(self) -> float:
        return self.wl0_um * 1e-3

    @property
    def k0_per_mm(self) -> float:
        return 2.0 * math.pi / self.wl0_mm


@dataclass(frozen=True, eq=False)
class PilotState:
    """Pilot Gaussian at plane ``s_mm`` (D8, F-asm-5/6/13); frozen, identity-hashed.

    ``Q`` is the 2×2 reduced complex beam-parameter matrix Q = q/n (D10), stored as a read-only
    complex128 copy. ``s_waist_mm``, ``zR_mm`` and ``axes_angle_rad`` are derived from Q, so
    they cannot disagree with it; with twisted astigmatism they are approximate and are used
    only for the POP case choice.
    """

    Q: NDArray[np.complex128]
    s_mm: float
    n: float  # medium index at s_mm
    wl0_um: float
    frame: Frame

    def __post_init__(self) -> None:
        object.__setattr__(self, "Q", _readonly_q(self.Q, "Q"))
        _positive("n", self.n)
        _positive("wl0_um", self.wl0_um)

    @property
    def wl0_mm(self) -> float:
        return self.wl0_um * 1e-3

    @property
    def k0_per_mm(self) -> float:
        return 2.0 * math.pi / self.wl0_mm

    @property
    def axes_angle_rad(self) -> float:
        """θ in (−π/4, π/4] diagonalising Re(Q⁻¹); Im(Q⁻¹) if Re is isotropic; else 0."""
        q_inv = np.linalg.inv(self.Q)
        for m in (q_inv.real, q_inv.imag):
            a, d = float(m[0, 0]), float(m[1, 1])
            b = 0.5 * float(m[0, 1] + m[1, 0])
            tol = ISOTROPY_TOL * max(1.0, abs(a), abs(d))
            if abs(a - d) > tol or abs(b) > tol:
                theta = 0.5 * math.atan2(2.0 * b, a - d)
                if theta > math.pi / 4:
                    theta -= math.pi / 2
                elif theta <= -math.pi / 4:
                    theta += math.pi / 2
                return theta
        return 0.0

    def _axis_q(self) -> tuple[complex, complex]:
        """Physical q per principal axis: ``n·(R(θ)ᵀ Q R(θ))[i, i]``."""
        c, s = math.cos(self.axes_angle_rad), math.sin(self.axes_angle_rad)
        r = np.array([[c, -s], [s, c]])
        q_rot = r.T @ self.Q @ r
        return complex(self.n * q_rot[0, 0]), complex(self.n * q_rot[1, 1])

    @property
    def s_waist_mm(self) -> tuple[float, float]:
        qx, qy = self._axis_q()
        return (self.s_mm - qx.real, self.s_mm - qy.real)

    @property
    def zR_mm(self) -> tuple[float, float]:
        """Physical Rayleigh ranges (Im Q = zR/n)."""
        qx, qy = self._axis_q()
        return (qx.imag, qy.imag)


def pilot_from_waist(
    w0_mm: tuple[float, float],
    s_waist_mm: tuple[float, float],
    s_mm: float,
    n: float,
    wl0_um: float,
    frame: Frame,
) -> PilotState:
    """``Q = diag((s_mm − s_waist_i)/n + i·zR_i/n)`` with ``zR_i = π·w0_i²·n/λ0`` (D8)."""
    wl0_mm = wl0_um * 1e-3
    diag = [
        (s_mm - sw) / n + 1j * (math.pi * w0 * w0 * n / wl0_mm) / n for w0, sw in zip(w0_mm, s_waist_mm, strict=True)
    ]
    return PilotState(np.diag(diag).astype(np.complex128), s_mm, n, wl0_um, frame)


def sphere_exact_phase(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    ref_R: tuple[float, float],
    k0_per_mm: float,
    n: float,
) -> NDArray[np.float64]:
    """``sphere_exact`` reference phase (rad) at frame-plane points ``x``, ``y`` (mm, broadcastable),
    v1.2: ``φ_ref = −k0·n·F`` with the anamorphic ``F`` of the module docstring (equals D18 for
    R_x = R_y). Transcribed from ``wave/propagators/concentric.reference_opl``."""

    def g(t2: NDArray[np.float64]) -> NDArray[np.float64]:
        return t2 / (np.sqrt(1.0 + t2) + 1.0)  # √(1 + t²) − 1 without cancellation

    rx, ry = ref_R
    if rx == 0.0 or ry == 0.0 or math.isnan(rx) or math.isnan(ry):
        raise ValueError(f"sphere_exact_phase: reference radii must be non-zero, got {ref_R}")
    tx2 = (np.asarray(x, dtype=np.float64) / rx) ** 2
    ty2 = (np.asarray(y, dtype=np.float64) / ry) ** 2
    gt, gx, gy = g(tx2 + ty2), g(tx2), g(ty2)
    # v1.3: an infinite radius (cylindrical reference) contributes its R -> inf limit, which is 0.
    fx = 0.0 if math.isinf(rx) else 0.5 * rx * (gt - gy + gx)
    fy = 0.0 if math.isinf(ry) else 0.5 * ry * (gt + gy - gx)
    return -k0_per_mm * n * (fx + fy)


@dataclass(eq=False)
class PropResult:
    field: Field
    pilot: PilotState
    extras: Mapping[str, Field] = field(default_factory=dict)  # e.g. extras["waist"] for the cache
    diagnostics: Mapping[DiagnosticKey, float] = field(default_factory=dict)
    warnings: tuple[WaveWarning, ...] = ()
    pop_case: PopCase | None = None
    """v1.2 (CCR c-wave-asm 5): typed POP case of the segment, None when the producer does not
    decide one. ``diagnostics["pop_case"]`` (float index) is still emitted for compatibility."""


@runtime_checkable
class Propagator(Protocol):
    """One propagation segment of length ``ds`` (mm) in ``medium``
    (``wave/propagators/{asm,fresnel1,fresnel2,debye,concentric,pop4}.py``).

    - ``ds`` may be negative (out→in, virtual waists); ``ds = 0`` returns an equivalent new
      Field. Output ``s_mm = s_mm + ds`` for field and pilot (F-asm-12).
    - The frame origin moves by ``ds`` along local z for field and pilot (F-asm-4), i.e. the
      output frame is ``frame.translated_along_z(ds)`` unless the producer documents a rotation
      about local z (anamorphic ``sphere_exact``, see the module docstring).
    - Inputs are never mutated; the result holds a new Field and a new PilotState even for
      ``ds = 0`` (v1.2).
    - Input invariants (v1.2, CCR c-wave-asm 3): ``pilot.s_mm == field.s_mm``,
      ``pilot.n == medium.n`` and ``pilot.wl0_um == field.wl0_um``.
    - Invariant ``|field.n − medium.n| ≤ INDEX_MATCH_TOL``, else ``ValueError``; outputs carry
      ``medium.n`` (F-asm-3).
    - Options are bound at construction (class instance or ``functools.partial``); FFTs use
      ``workers=None`` and the scheduler sets ``scipy.fft.set_workers``; no threads (F-asm-8).
    - Carrier and coherent-sum rule: see the module docstring (F-asm-2).
    """

    def __call__(self, field: Field, pilot: PilotState, ds: float, medium: Medium) -> PropResult: ...


@runtime_checkable
class CancelToken(Protocol):
    def is_cancelled(self) -> bool: ...


JacobianSeed = Callable[[int], NDArray[np.float64]]
"""Surface index i -> 4×4 parabasal block, entry ``i − chief.start_surface`` of
``parabasal_matrices`` (W4 wires M3b in)."""


@runtime_checkable
class SurfaceOperator(Protocol):
    """Maps a field on the input tangent plane (through the chief-ray/surface intersection,
    normal to the incoming chief ray) to the output plane (see the factory)."""

    surface_index: int
    model: Literal["ray", "thin"]

    def __call__(self, field: Field, pilot: PilotState) -> PropResult: ...


class SurfaceOperatorFactory(Protocol):
    """``wave/surface_op/{inverse_aim,thin,hybrid}.py`` builders (D14).

    - ``surface_index`` is the first surface traversed; the input plane is its input tangent
      plane.
    - ``end_surface_index=None`` is a single surface; otherwise element mode (RC-1 alternative
      2), inclusive, ending at the output tangent plane of the end surface.
    - ``out_s_mm`` replaces the output plane by the plane normal to the chief ray at unfolded
      ``s = out_s_mm``; outside the traversed span -> ``ValueError``.
    - The result's ``field.s_mm`` is the output plane; ``chief`` must cover every traversed surface.
    - Without ``jacobian_seed`` the operator seeds itself by finite differences (RC-3).
    - v1.7: ``n_rays=None`` picks the ray grid per call by tier (64 up to ``GRID_N_PREVIEW``, else
      ``A2_GRID``); an explicit value overrides it. Operators without rays ignore it.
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
        n_rays: int | None = None,
        jacobian_seed: JacobianSeed | None = None,
    ) -> SurfaceOperator: ...


class ParaxialOperatorFn(Protocol):
    """``optics/paraxial_element.operator``: the ``SurfaceOperator`` of a PARAXIAL surface.

    Input and output planes are the surface's local z = 0 plane. It multiplies by
    ``exp(+i·k0·ρ²/(2f))`` (D18) and by the aperture mask, and maps the pilot with ``abcd``.
    ρ = the field-plane point measured from the field grid centre, which is the surface vertex only when
    the chief ray meets the surface on axis (W7 core L2): an off-vertex chief ray (decentred source) gets
    the lens phase and the apertures centred on itself and no prism term ``−k·h·ρ/f``, and the operator
    returns the input frames unchanged. Valid for on-axis use (every PARAXIAL system in tests/ACs).
    """

    def __call__(self, surface: Surface) -> SurfaceOperator: ...


@runtime_checkable
class FieldCache(Protocol):
    """Per-segment surface-exit fields, pilot-waist fields and (concentric/Debye) residual or
    pupil fields; every z query is one transform."""

    is_preview: bool

    def at(self, s_mm: float, *, cancel: CancelToken | None = None) -> Field:
        """Field at ``s_mm``. At exactly a surface's s it is the field just AFTER that surface
        (post-operator, post-aperture) (v1.2, CCR ac13-led-coherent 2). v1.8: outside ``s_range()``
        the first and last free segments are extrapolated along the chief ray (except behind a point
        source, where there is no field: ``ValueError``); the session clamps. v1.12 (CCR perf-session 1):
        ``cancel`` is a per-query token. A cache whose query takes more than one transform (GsmCache: one
        replay per mode) checks it between steps and raises ``concurrent.futures.CancelledError`` when it
        is set, leaving its per-s LRU unchanged (no partial sum is stored). A one-transform cache may
        ignore it."""
        ...

    def warnings_at(self, s_mm: float, *, cancel: CancelToken | None = None) -> list[WaveWarning]:
        """v1.8 (CCR engine-session 1): warnings of the build that apply to the section at ``s_mm``
        (operators and propagators from the source up to that plane). v1.12: ``cancel`` as in ``at``."""
        ...

    def medium_mask(self, s_mm: float) -> NDArray[np.bool_]: ...

    def ideal_at(self, s_mm: float) -> NDArray[np.float64]:
        """Ideal ABCD/Gaussian-q intensity on the same grid as ``at(s_mm)``."""
        ...

    def s_range(self) -> tuple[float, float]: ...


@runtime_checkable
class WavePipeline(Protocol):
    """``wave/pipeline.WavePipeline``; constructed via ``engine_api.WavePipelineFactory``.
    v1.8: ``build_cache`` raises ``concurrent.futures.CancelledError`` when ``cancel`` is set."""

    def build_cache(self, cancel: CancelToken | None = None, preview: bool = False) -> FieldCache: ...


@dataclass(frozen=True)
class InputPlane:
    """v1.9 (C1): the plane where ``input_field`` enters a pipeline. ``frame`` is the plane's frame
    (origin on the chief ray at ``s_mm``); an ``input_field`` must match ``s_mm``, ``frame``, ``n``,
    ``dx_mm``, ``dy_mm`` and ``shape`` (``(ny, nx)``) of the tier it is built for."""

    s_mm: float
    frame: Frame
    n: float
    dx_mm: float
    dy_mm: float
    shape: tuple[int, int]


@runtime_checkable
class InputFieldPipeline(WavePipeline, Protocol):
    """v1.9 (C1): a pipeline that accepts ``input_field`` (``engine_api.WavePipelineFactory``)."""

    def input_plane(self, preview: bool = False) -> InputPlane: ...


@runtime_checkable
class ReplayableFieldCache(FieldCache, Protocol):
    """v1.9 (C2): isoplanatic reuse (plan l.195). ``replay`` re-runs this build's frozen operator
    chain, pop4 routes and grids for another input on the same input plane (``InputPlane``) and
    returns the field at ``out_s_mm`` (post-surface convention). Grids are not re-adapted; a
    ``nyquist`` warning is emitted (``replay_warnings``) when the input's tilt or curvature breaks
    the frozen sampling. Used for Abbe points, LED patches and GSM modes."""

    def replay(self, field_in: Field, out_s_mm: float) -> Field: ...

    def replay_warnings(self) -> list[WaveWarning]:
        """Warnings of the most recent ``replay`` call made by the calling thread."""
        ...


class ResampleToGridFn(Protocol):
    """v1.9 (C3) ``wave/resample.resample_to_grid``: a Field or an intensity array onto ``grid``'s
    ``n`` (``preview_n`` when ``tier == "preview"``) and ``dx_mm``/``dy_mm`` (None keeps the native
    pitch). Band-limited when the target is finer, area-weighted when coarser; power
    Σ|u|²·dx·dy kept to 1e-3; the chief ray stays at pixel ``(ny // 2, nx // 2)``. A Field keeps its
    ``s_mm``, ``frame``, ``n``, ``wl0_um`` and representation. An intensity array carries no pitch:
    ``src_dx_mm``/``src_dy_mm`` are required for it (``ValueError`` otherwise) and ignored for a Field.
    ``"preview"`` keeps the ``grid.n`` window (pitch scaled by ``n / preview_n``) when the pitch is set."""

    def __call__(
        self,
        data: Field | NDArray[np.float64],
        grid: GridSpec,
        *,
        tier: Literal["preview", "full"] = "full",
        src_dx_mm: float | None = None,
        src_dy_mm: float | None = None,
    ) -> Field | NDArray[np.float64]: ...


class SecondMomentRadiusFn(Protocol):
    """``wave/metrics.second_moment_radius``: ISO 11146 (x, y) radius in mm with noise-floor removal
    and an iterated 3×D4σ window."""

    def __call__(self, field: Field, *, iso11146_window: float = ISO11146_WINDOW) -> tuple[float, float]: ...
