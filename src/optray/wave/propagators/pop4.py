"""POP four-case propagator, plan §2.3(b) table, D8, RC-1 (``ENTRYPOINTS["propagator.pop4"]``).

One free-space segment ``[s, s + ds]`` is routed by :func:`optray.wave.pilot.segment_route` and each
leg is run with the merged propagators; the field is re-referenced between legs only where the next
propagator needs another representation. The result is one ``PropResult`` for the whole segment.

Legs
----
- ``asm``: :class:`AngularSpectrum` on a ``plane`` field. Before the leg the window is widened (zero
  padding, same pitch, up to ``GridSpec.n_max``) on each axis whose beam would outgrow it: the field's
  marginal half-width holding all but ``WINDOW_TAIL_REL`` of the power, times the pilot growth
  ``max(1, w_i(end)/w_i(start))``. This is the W4 item "astigmatic ASM energy loss": an ASM leg between
  separated astigmatic waists on a fixed grid lost 61 % of the power. Off with ``GridSpec.auto_promote``.
  When the padded window would exceed ``GridSpec.n_max`` the pitch is coarsened by an integer factor
  with band-limited resampling (see :func:`_fit_window`): by default to ``SPECTRUM_OVERSAMPLE``× the
  band, further when ``n_max`` still binds (down to one sample per Nyquist interval), and never by more
  than ``MAX_PITCH_COARSEN``; past that the window is capped and the segment warns ``energy_loss``.
  ``GridSpec.auto_promote`` thus means "adapt the ASM grid (widen, then coarsen) up to ``n_max``" here,
  not the contract comment's "double N on Nyquist violation" (CCR ``fix-i2-pop4``); AC-18 turns it off.
- ``fresnel``: :class:`Fresnel1` (``output="auto"``), single step to or from the waist plane. The
  ``out_out`` pair (sphere → waist → sphere) runs as one :class:`TwoStepFresnel` call through the same
  waist plane (``waist_plane_s_mm``), unless one of its steps would alias (the step's output window
  on fresnel2's beam-following grid is longer than its DFT period ``λ_m·|d|/d_in``); the pair then
  runs as two single legs.
- One side of the focus (W5 P3): an ``out_out`` pair whose waist plane lies outside the call's span
  (``(w − a)·(b − w) ≤ 0``, no axis waist inside) runs as one ``concentric`` leg on the exact pilot sphere
  (:func:`_one_side_sphere`) instead of fresnel2 through the virtual waist, whose pilot-following waist grid cuts a
  hard-edged beam's Airy rings (a 2 mm stop 300 mm before its focus: P 0.84 and a centre-peaked blob at s = 100,
  rel. L2 0.52 vs ASM; concentric P 0.998, L2 0.013–0.021). The route stays ``fresnel`` (the RC-1 check). When a
  ``plane``/``sphere_quad`` field would alias on the exact sphere (a parabolic PARAXIAL wavefront at a high NA) or
  the pilot is rotated, the pair stays fresnel2.
- A Fresnel leg runs as ASM only when its own quadratic multiplier aliases (:func:`fresnel_cuts_beam`, > π per pixel
  over the input support: the few-µm leg of review I2 R3 H1, which collapsed the grid to 1e-6 mm). Otherwise Fresnel1
  keeps the centre ``1/pad`` of the alias period ``λ_m·|d|/d_i``; the output support is ``λ_m·|d|·B_g`` (``B_g`` the
  half-band of the pre-chirped input), so the leg runs at pad 1 when ``B_g`` is wider than ``1/pad`` of the grid
  (:func:`fresnel_leg_pad`, rca-mask C2). A build records its leg decisions (``record``) and binds them (``plan``)
  so a replay runs the build's legs.
- ``concentric``: :class:`ConcentricTransfer` (``plane`` or ``sphere_exact`` in).
- ``debye``: :class:`DebyeFocus` on a stigmatic ``sphere_exact`` field. The Debye leg ends at the
  centre of its reference sphere (the focus; for a ``plane`` / ``sphere_quad`` input the pilot waist
  plane) and ASM continues to the end of the route leg (R5 rereview: the Debye focal integral is
  exact only at its centre: for f = 100 mm, w = 0.5 mm, a Debye step to waist + zR is off the analytic
  beam by 4.6e-2 of the peak amplitude, Debye to the waist plus ASM by 9e-5).

Representations: inputs ``plane``, ``sphere_quad`` and ``sphere_exact``. A ``sphere_exact`` input whose
reference centre ``s − R_i`` is more than ``zR_i`` from the pilot waist on some axis is re-referenced to
the pilot sphere (``R_i = s − s_waist_i``; Debye: the single sphere about ``waist_plane_s_mm``) before a
first concentric or Debye leg, which take their radii and centre from the reference (review I2 R3 M2).
When that would add a residual phase step above ``NYQUIST_GRADIENT_LIMIT`` per pixel over the field
support, pop4 raises ``ValueError`` naming both planes instead. ``sphere_exact`` → Fresnel
goes to ``sphere_quad`` with ``Re(ref_Q⁻¹) = diag(n/R_x, n/R_y)`` (the reference's own quadratic
term, so the residual keeps only the quartic excess); ``sphere_quad`` → concentric goes to ``plane``
(concentric then takes radii and axes from the pilot); Debye takes the single sphere about its centre.

Route inputs. ``theta_max_rad`` and ``debye_rad`` default to estimates from the field and the pilot
(W4 binds the a2-ray values instead):

- θ_max: per axis the pilot ray through the field support edge, ``m·(w0/zR)·|z|/√(zR² + z²)`` at the
  segment end farther from the waist (``m`` = support half-width / pilot w, support where
  ``|u| > SUPPORT_REL_AMPLITUDE·max|u|``); for ``sphere_exact`` also ``atan(h/|R|)``.
- θ_max uses the pilot principal axes (``s_waist_mm``, ``zR_mm``, ``axes_angle_rad``) and the support
  projected on them, so it holds for a rotated (off-diagonal) Q; the per-grid-axis pilot width is the
  marginal ``√(λ0/π·[(−Im Q⁻¹)⁻¹]_ii)``.
- Debye criterion ``k_m·a⁴/(8·|R|³)`` (:func:`optray.wave.pilot.debye_criterion_rad`, ``a`` = support
  radius, ``R`` = distance to the focus): only for a stigmatic reference converging in the direction of
  ``ds`` on a segment that reaches the pilot ASM region (``asm_region_s_mm``). Stigmatic means the
  reference radii agree: ``ref_R`` for ``sphere_exact``, the pilot radii ``s − s_waist_i`` otherwise, so
  one beam gets one answer in every representation. It is reported in
  ``diagnostics["debye_criterion_rad"]`` whenever computed.

Diagnostics: ``pop_case``, ``route`` (out cases), ``theta_max_rad``, ``eps_F_rad``,
``debye_criterion_rad``, ``energy_ratio`` (P_out/P_in over the segment, ``P = Σ|u|²·dx·dy``),
``nyquist_ratio`` (max over legs), ``pad``. Warnings: the route's, plus ``grid_promoted`` when an ASM
window was adapted, plus the legs' own, each prefixed with its leg (``[asm 48→100 mm] …``) as a
per-leg trace; dropped are the per-leg ``pop_case_mismatch`` (pop4 covers every case and runs ASM over
out axes on purpose) and ``fresnel_invalid`` (the route already decided with its own θ_max). A leg's
``energy_loss`` is kept even when the segment total is within tolerance (a later leg can gain power
and hide an earlier loss); the segment total is judged once more without a prefix, unless exactly one leg
reported a loss (the total then repeats it: one physical loss, one warning; I5 R3c F4). (Diagnostics take
only float values under contract keys, so the trace lives in the warning texts.) ``extras``: ``waist``
(field on the route's waist plane when a leg ends there, or the two-step Fresnel waist) and ``pupil``
(Debye).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from optray.contracts.wave_types import (
    ENERGY_LOSS_WARN_REL,
    FIELD_DTYPE,
    NYQUIST_GRADIENT_LIMIT,
    DiagnosticKey,
    Field,
    GridSpec,
    Medium,
    PilotState,
    PropResult,
    Representation,
    WaveWarning,
    sphere_exact_phase,
)
from optray.wave import cancel as wcancel
from optray.wave import fft as wfft
from optray.wave.pilot import (
    asm_region_s_mm,
    debye_criterion_rad,
    fresnel_eps_rad,
    segment_route,
    waist_in_span,
    waist_plane_s_mm,
)
from optray.wave.propagators._common import PLANE_MATCH_TOL_MM, check_inputs, make_result
from optray.wave.propagators.asm import AngularSpectrum
from optray.wave.propagators.concentric import ConcentricTransfer
from optray.wave.propagators.debye import (
    AIRY_R1_COEF,
    REF_R_ISOTROPY_TOL,
    DebyeFocus,
    _defocused,
    energy_jacobian,
    pupil_na,
)
from optray.wave.propagators.fresnel1 import Fresnel1
from optray.wave.propagators.fresnel1 import _support_box as _fresnel_support_box
from optray.wave.propagators.fresnel2 import TwoStepFresnel, band_half_width_px, fresnel2_grids

SUPPORT_REL_AMPLITUDE = 1e-4  # |u| above this fraction of max|u| is field support (θ_max, Debye a)
WINDOW_TAIL_REL = 1e-6  # marginal power allowed outside an ASM or Fresnel output window, per axis
# (a Gaussian edge at ≈ 2.4 w). 1e-4 put the edge at 1.9 w, |u| 2 % of the peak, and the ringing of
# that cut tripled the error of the next concentric leg (review I2 R3 M1: 4.6e-4 vs 1.7e-4 waves).
BAND_TAIL_REL = WINDOW_TAIL_REL  # spectral power outside the half-band B a coarsened pitch keeps (W5 P3b D1: what
# the window itself may drop; 1e-8 put a hard-edged spectrum's tail at the grid edge and blocked any coarsening)
FRESNEL_PAD_TAIL_REL = 1e-3  # a Fresnel1 leg drops to pad 1 when its pre-chirped band holds more than this past 1/pad
# (rca-mask C2: 1e-6 also took AC-9's hard-disc Airy focus to pad 1 and broke its focus-pitch tests)
CAUSTIC_GATE_REL = 1e-2  # D5: an inbound concentric leg goes to the caustic Debye leg when e > this · NA
CAUSTIC_SLOPE_QUANTILE = 0.999  # D5: δ_q, the power quantile of the residual slope over |u| ≥ CAUSTIC_LIT_REL·max
CAUSTIC_LIT_REL = 0.1
CAUSTIC_MARGIN = 2.5  # D5 grid: the focal window holds ± this × λ_m·B·|R|
CAUSTIC_OVERSAMPLE = 1.5  # D5 grid: focal pitch λ_m/(2·this·NA)
CAUSTIC_UPSAMPLE = 2  # D5: the residual is FFT-upsampled this × before the pupil interpolation (cubic lost 0.5 %)
LIT_STEP_BLOCK_ROWS = 128  # lit_phase_step splits the rows into ≤ MAX_WORKERS blocks of at least this many rows
MEASURED_STEP_LIMIT = 0.75 * math.pi  # rad/px: a measured wrapped phase step above this is aliasing (lit_phase_step)
HANDOFF_TAIL_REL = 1e-3  # residual spectral power a concentric leg may push out of its scaled window, per axis (D3)
SPECTRUM_OVERSAMPLE = 2.0  # a coarsened ASM pitch still samples the field's band twice over Nyquist
MAX_PITCH_COARSEN = 16  # an ASM window adaptation never makes the pitch more than 16x coarser (I2 R3 L2)
STEP_SKIP_MM = 1e-9  # a Debye centre this close to the leg end is not followed by an ASM leg
INPUT_REPRESENTATIONS: tuple[Representation, ...] = ("plane", "sphere_quad", "sphere_exact")
DROPPED_LEG_WARNINGS = ("pop_case_mismatch", "fresnel_invalid")
SKIP_PHASE_RAD = 1e-2
"""User/lead decision (W6): an ASM leg whose propagation phase ``k_m·|d|·(1 − cos θ)`` stays below this (≈ λ/600 of
residual phase; θ from the windowed field's own band) is the identity and is skipped, unless a pilot waist lies
inside it. The LED full tier's 0.16 µm pilot-waist-to-plane leg (3.3e-3 rad) is the case: 3.4e-4 rel L2."""
ASTIG_SEPARATION_ZR = 1.0  # option (a): principal pilot waists farther apart than this × the larger zR
SINGLE_ASM_ROUTE_NOTE = "단일 ASM 경로 (비점수차 확장 창)"
SKIP_BOUND_RAD = 100.0 * SKIP_PHASE_RAD  # legs whose Nyquist-angle bound exceeds this are not band-checked (cost)
LEG_CACHE_MAX_BYTES = 96 * 2**20
"""Budget of ``leg_cache`` (drain #6): the input copy and output of an ASM leg that another leg follows, 4 MB each at
512²: two per mode of a 9-mode GSM cache and mode 0, with room for a widened window."""
LEG_KEY_SAMPLES = 4096  # strided input samples hashed into a ``leg_cache`` key (a hit is confirmed in full)
ZOOM_CORE_MAX_FRACTION = 0.5
"""Lead decision (W6): a Fresnel1 leg whose input is zero outside a centred core of at most this fraction of each axis
(the pipeline's focus padding, e.g. a 512² core in 1564²) runs as ``Fresnel1(out_grid=…)`` from the core onto the pad
path's own output grid: the same integral, 3.5e-7 from the padded complex64 FFT (pinned ≤ 1e-6 rel L2)."""


def lit_phase_step(u: NDArray) -> float:
    """Largest wrapped phase step (rad per pixel) between x or y neighbours that are both lit (|u| ≥
    ``CAUSTIC_LIT_REL``·max), in one vectorised pass: the measured counterpart of a predicted Nyquist ratio (I5 R3b
    LOW 8, R3d N2), judged against ``MEASURED_STEP_LIMIT``.

    - A wrapped step reads at most π, so the limit must sit below π to see aliasing at all; 3π/4 sits between the π/2
      design margin and the π alias limit (a pad-1 caustic pupil aliases at π).
    - The dim rim below 0.1·max (a hard edge's ringing and sign flips, which read π) carries 3e-5..3e-3 of the power
      (AC-16, AC-10 element outputs): ringing, not aliasing, so it is not read.
    - W6 perf-fft: the rows are split into blocks on ``wave.fft.thread_map``. The peak and the worst step are maxima,
      so the blocks give the single-pass value exactly; a block also reads the y pair into the next block's row 0."""
    a = np.asarray(u)
    ny = a.shape[0]
    k = max(1, min(wfft.MAX_WORKERS, ny // LIT_STEP_BLOCK_ROWS))
    edges = [ny * i // k for i in range(k + 1)]
    blocks = [(r0, r1) for r0, r1 in zip(edges, edges[1:], strict=False) if r1 > r0]

    def intensity(block: tuple[int, int]) -> NDArray:
        x = a[block[0] : block[1]]
        return x.real * x.real + x.imag * x.imag

    parts = wfft.thread_map(intensity, blocks)
    peak = max((float(p.max(initial=0.0)) for p in parts), default=0.0)
    if peak <= 0.0:
        return 0.0
    lit = np.concatenate([p >= CAUSTIC_LIT_REL * CAUSTIC_LIT_REL * peak for p in parts])

    def block_step(block: tuple[int, int]) -> float:
        r0, r1 = block
        r2 = min(r1 + 1, ny)
        b, lb = a[r0:r2], lit[r0:r2]
        worst = 0.0
        for pair, nxt, cur in (
            (lb[: r1 - r0, 1:] & lb[: r1 - r0, :-1], b[: r1 - r0, 1:], b[: r1 - r0, :-1]),
            (lb[1:] & lb[:-1], b[1:], b[:-1]),
        ):
            if pair.any():
                worst = max(worst, float(np.abs(np.angle(nxt[pair] * np.conj(cur[pair]))).max()))
        return worst

    return max(wfft.thread_map(block_step, blocks))


def _coords(shape: tuple[int, ...], dx: float, dy: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ny, nx = shape
    return (np.arange(nx) - nx // 2)[None, :] * dx, (np.arange(ny) - ny // 2)[:, None] * dy


def _power(field: Field) -> float:
    return float(np.sum(np.abs(field.u) ** 2, dtype=np.float64)) * field.dx * field.dy


def _ref_phase(
    rep: Representation,
    ref_q: NDArray[np.complex128] | None,
    ref_r: tuple[float, float] | None,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    k0: float,
    n: float,
) -> NDArray[np.float64]:
    """Reference phase φ_ref of a representation (contract ``Field`` docstring)."""
    if rep == "plane":
        return np.zeros(np.broadcast_shapes(x.shape, y.shape))
    if rep == "sphere_quad":
        c = np.linalg.inv(np.asarray(ref_q, np.complex128)).real
        return -0.5 * k0 * (c[0, 0] * x * x + (c[0, 1] + c[1, 0]) * x * y + c[1, 1] * y * y)
    if rep == "sphere_exact":
        return sphere_exact_phase(x, y, ref_r, k0, n)
    raise ValueError(f"pop4 cannot re-reference a {rep!r} field")


def _rereference(
    field: Field,
    rep: Representation,
    ref_q: NDArray[np.complex128] | None = None,
    ref_r: tuple[float, float] | None = None,
) -> Field:
    """Same full field against another reference: ``u·exp(i·(φ_old − φ_new))``, phases in float64."""
    x, y = _coords(field.u.shape, field.dx, field.dy)
    k0, n = field.k0_per_mm, field.n
    dphi = _ref_phase(field.representation, field.ref_Q, field.ref_R, x, y, k0, n)
    dphi = dphi - _ref_phase(rep, ref_q, ref_r, x, y, k0, n)
    u = (field.u * np.exp(1j * dphi)).astype(FIELD_DTYPE)
    return dataclasses.replace(field, u=u, representation=rep, ref_Q=ref_q, ref_R=ref_r)


def _to_plane(field: Field) -> Field:
    return field if field.representation == "plane" else _rereference(field, "plane")


def _to_fresnel(field: Field, pilot: PilotState) -> Field:
    """``sphere_exact`` → ``sphere_quad`` with ``Re(ref_Q⁻¹) = diag(n/R_x, n/R_y)``; others unchanged.

    ``Im(ref_Q⁻¹)`` is the pilot's, which only keeps ``ref_Q`` invertible for a flat axis (R = ∞).
    """
    if field.representation != "sphere_exact":
        return field
    c = np.diag([0.0 if math.isinf(r) else field.n / r for r in field.ref_R])
    ref_q = np.linalg.inv(c + 1j * np.linalg.inv(np.asarray(pilot.Q)).imag)
    return _rereference(field, "sphere_quad", ref_q=ref_q)


def _single_radius(radii: tuple[float, float]) -> float | None:
    """The common radius of two reference radii that agree within ``REF_R_ISOTROPY_TOL``, else None."""
    rx, ry = (float(r) for r in radii)
    if not (math.isfinite(rx) and math.isfinite(ry)) or abs(rx - ry) > REF_R_ISOTROPY_TOL * max(abs(rx), abs(ry)):
        return None
    return rx


def _stigmatic_radius(field: Field) -> float | None:
    """The single radius of a stigmatic ``sphere_exact`` field, else None."""
    return _single_radius(field.ref_R) if field.representation == "sphere_exact" else None


def _reference_radii(field: Field, pilot: PilotState) -> tuple[float, float]:
    """``ref_R`` of a ``sphere_exact`` field, else the pilot radii ``s − s_waist_i`` (principal axes)."""
    if field.representation == "sphere_exact":
        return field.ref_R
    return tuple(field.s_mm - sw for sw in pilot.s_waist_mm)  # type: ignore[return-value]


def _debye_radius(field: Field, pilot: PilotState) -> float:
    """Signed radius of the Debye reference sphere: the field's own (stigmatic ``sphere_exact``),
    else centred on the pilot waist plane (``R = s − s_waist``)."""
    r = _stigmatic_radius(field)
    return field.s_mm - waist_plane_s_mm(pilot) if r is None else r


def _support_mask(u: NDArray[np.complex64]) -> NDArray[np.bool_]:
    amp = np.abs(u)
    return amp > SUPPORT_REL_AMPLITUDE * float(amp.max()) if amp.size else amp > 0.0


def _onto_pilot_sphere(field: Field, pilot: PilotState, kind: str) -> Field:
    """A ``sphere_exact`` field re-referenced to the pilot sphere when its centre is off the pilot
    waist by more than zR on some axis (module docstring, review I2 R3 M2); otherwise unchanged.

    ``kind`` is the first leg: ``concentric`` takes the per-axis pilot radii, ``debye`` the single
    sphere about ``waist_plane_s_mm``. Raises ``ValueError`` when the re-referenced residual would step
    by more than ``NYQUIST_GRADIENT_LIMIT`` per pixel over the field support.
    """
    if field.representation != "sphere_exact" or pilot.axes_angle_rad != 0.0:
        return field  # a rotated anamorphic reference has no ``ref_R`` form (concentric CCR item 2)
    sw, zr = pilot.s_waist_mm, pilot.zR_mm
    centres = [field.s_mm - r for r in field.ref_R]
    off = [i for i in (0, 1) if not abs(centres[i] - sw[i]) <= zr[i]]
    if not off:
        return field
    if kind == "debye":
        r = field.s_mm - waist_plane_s_mm(pilot)
        target = (r, r)
    else:
        target = (field.s_mm - sw[0], field.s_mm - sw[1])
    x, y = _coords(field.u.shape, field.dx, field.dy)
    k0, n = field.k0_per_mm, field.n
    dphi = sphere_exact_phase(x, y, field.ref_R, k0, n) - sphere_exact_phase(x, y, target, k0, n)
    sup = _support_mask(field.u)
    step = 0.0
    for axis in (0, 1):  # phase step between neighbouring support pixels
        pair = np.logical_and(np.delete(sup, 0, axis=axis), np.delete(sup, -1, axis=axis))
        if pair.any():
            step = max(step, float(np.abs(np.diff(dphi, axis=axis))[pair].max()))
    if step > NYQUIST_GRADIENT_LIMIT:
        i = off[0]
        raise ValueError(
            f"pop4: sphere_exact reference centre s = {centres[i]:.6g} mm is {abs(centres[i] - sw[i]):.3g} mm "
            f"from the pilot waist s = {sw[i]:.6g} mm ({'xy'[i]} axis, zR {zr[i]:.3g} mm); re-referencing to the "
            f"pilot sphere would step the residual phase by {step:.3g} rad per pixel (> {NYQUIST_GRADIENT_LIMIT:.3g})"
        )
    return _rereference(field, "sphere_exact", ref_r=target)


def _one_side_sphere(field: Field, pilot: PilotState) -> Field | None:
    """The field on the exact pilot sphere (``R_i = s − s_waist_i``) for a one-sided concentric leg, or None when
    moving a ``plane``/``sphere_quad`` field there would step the residual by more than ``NYQUIST_GRADIENT_LIMIT``
    per pixel over its support (a parabolic PARAXIAL wavefront at a high NA is not a sphere) or the pilot is rotated
    (no ``ref_R`` form). A ``sphere_exact`` field keeps its own sphere."""
    if field.representation == "sphere_exact":
        return field
    if pilot.axes_angle_rad != 0.0 or field.representation not in ("plane", "sphere_quad"):
        return None
    radii = (field.s_mm - pilot.s_waist_mm[0], field.s_mm - pilot.s_waist_mm[1])
    if not all(math.isfinite(r) and r != 0.0 for r in radii):
        return None
    x, y = _coords(field.u.shape, field.dx, field.dy)
    k0, n = field.k0_per_mm, field.n
    dphi = _ref_phase(field.representation, field.ref_Q, None, x, y, k0, n) - sphere_exact_phase(x, y, radii, k0, n)
    sup = _support_mask(field.u)
    for axis in (0, 1):
        pair = np.logical_and(np.delete(sup, 0, axis=axis), np.delete(sup, -1, axis=axis))
        if pair.any() and float(np.abs(np.diff(dphi, axis=axis))[pair].max()) > NYQUIST_GRADIENT_LIMIT:
            return None
    return _rereference(field, "sphere_exact", ref_r=radii)


def _concentric_handoff(
    field: Field, pilot: PilotState, legs: list[tuple[str, float, float]], n_max: int
) -> tuple[float | None, tuple[int, int] | None, bool]:
    """Cut and padding of an inbound first concentric leg (W5 P3b, arch-caustic D3; module docstring).

    The leg shrinks its window with |R| while the residual's spread does not: per inbound axis the residual half-band
    ``B`` (all but ``HANDOFF_TAIL_REL`` of the marginal spectral power) moves by ``λ_m·B·Δs·|R1|/|R2|`` in the scaled
    frame, so the leg holds it while ``|R| ≥ R_min = λ_m·B·R1² / (H − h + λ_m·B·|R1|)`` (``H`` the half-window,
    ``h`` the residual's ``WINDOW_TAIL_REL`` half-width). In the scaled frame the residual keeps its band ``B``
    (cycles/mm at the input pitch ``d``), so at the cut the plane field steps ``2π·d·(h·R/(λ_m·R1²) + B)`` per pixel:
    within π/2 while ``|R| ≤ R_max = (1/(4d) − B)·λ_m·R1²/h`` (I5 R3b LOW 5: the bound scaled ``B`` by R/|R1| and cut
    where the plane field stepped 2.34 rad/px). When ``R_min > R_max`` the input is zero-padded (same pitch, up to
    ``n_max``) to the ``H`` that gives ``R_min = R_max``. Returns ``(s_cut, (ny, nx), capped)``: the cut and the
    padded shape (None when not needed) and whether the padding was capped short of that (the call warns)."""
    if not legs or legs[0][0] != "concentric":
        return None, None, False
    _, a, b = legs[0]
    if field.representation == "sphere_exact":
        radii = (float(field.ref_R[0]), float(field.ref_R[1]))
        res = np.asarray(field.u, np.complex128)
    elif field.representation == "plane" and pilot.axes_angle_rad == 0.0:
        radii = (field.s_mm - pilot.s_waist_mm[0], field.s_mm - pilot.s_waist_mm[1])
        x, y = _coords(field.u.shape, field.dx, field.dy)
        phase = sphere_exact_phase(x, y, radii, field.k0_per_mm, field.n)
        res = np.asarray(field.u, np.complex128) * np.exp(-1j * phase)
    else:
        return None, None, False
    d = b - a
    if not all(math.isfinite(r) and r != 0.0 for r in radii):
        return None, None, False
    if not any(r * (r + d) > 0.0 and abs(r + d) < abs(r) for r in radii):
        return None, None, False
    wl_m = field.wl0_mm / field.n
    spec = np.fft.fftshift(np.abs(np.fft.fft2(np.fft.ifftshift(res))) ** 2)
    inten = np.abs(res) ** 2
    shape = list(res.shape)
    s_cut, capped = None, False
    for axis, i, pitch in ((1, 0, field.dx), (0, 1, field.dy)):
        r1 = radii[i]
        r2 = r1 + d
        if r1 * r2 <= 0.0 or abs(r2) >= abs(r1):
            continue  # not inbound on this axis
        n_ax = res.shape[axis]
        band = _tail_half_width_px(spec.sum(axis=1 - axis), HANDOFF_TAIL_REL) / (n_ax * pitch)  # cycles/mm
        h = _tail_half_width_px(inten.sum(axis=1 - axis), WINDOW_TAIL_REL) * pitch
        spread = wl_m * band
        big_h = (n_ax // 2) * pitch
        margin = 0.25 / pitch - band  # the edge-frequency budget the R-dependent term may still use
        r_max = margin * wl_m * r1 * r1 / h if margin > 0.0 and h > 0.0 else 0.0
        r_min = spread * r1 * r1 / max(big_h - h + spread * abs(r1), 1e-30)
        if r_min > r_max and r_min > abs(r2):
            h_need = h + spread * r1 * r1 / max(r_max, abs(r2)) - spread * abs(r1)
            n_need = min(n_max, 2 * math.ceil(h_need / pitch) + 2)
            if n_need > n_ax:
                shape[axis] = n_need
                big_h = (n_need // 2) * pitch
                r_min = spread * r1 * r1 / max(big_h - h + spread * abs(r1), 1e-30)
            capped = capped or (r_min > r_max * (1.0 + 1e-9) and r_min > abs(r2))
        if r_min > abs(r2):
            s_i = (a - r1) - math.copysign(r_min, d)  # |R(s_i)| = R_min on the approach side of the centre
            s_i = min(max(s_i, a), b) if d > 0 else max(min(s_i, a), b)
            s_cut = s_i if s_cut is None else (min(s_cut, s_i) if d > 0 else max(s_cut, s_i))
    padded = (shape[0], shape[1]) if tuple(shape) != res.shape else None
    return s_cut, padded, capped and s_cut is not None


def _caustic_coupling(field: Field, r: float, d: float) -> tuple[float, float]:
    """``(e, NA)`` of an inbound concentric leg over ``d`` on a stigmatic sphere of radius ``r`` (W5 P3, arch-caustic
    D5): in the scaled frame a residual slope δ moves by δ·z_eff where a ray moves J·δ·z_eff (J = 1/γ³ radially), so
    the leg's angle error is ``e = δ_q·(1 − γ³)·|d|/|r + d|`` with δ_q the ``CAUSTIC_SLOPE_QUANTILE`` power quantile of
    the residual slope ``|∇φ_res|/k`` over ``|u| ≥ CAUSTIC_LIT_REL·max`` (neighbour products, central differences)
    and ``γ = √(1 − NA²)``, NA from the Debye pupil support."""
    u = np.asarray(field.u, np.complex128)
    if u.shape[0] < 3 or u.shape[1] < 3:
        return 0.0, 0.0
    k = field.k0_per_mm * field.n
    amp = np.abs(u)
    gx = np.abs(np.angle(u[:, 2:] * np.conj(u[:, :-2]))) / (2.0 * field.dx)
    gy = np.abs(np.angle(u[2:, :] * np.conj(u[:-2, :]))) / (2.0 * field.dy)
    g = np.hypot(gx[1:-1, :], gy[:, 1:-1]) / k
    core = amp[1:-1, 1:-1]
    w = (core * core) * (core >= CAUSTIC_LIT_REL * amp.max(initial=0.0))
    if not w.any():
        return 0.0, 0.0
    order = np.argsort(g, axis=None)
    cw = np.cumsum(w.ravel()[order])
    dq = float(g.ravel()[order][min(np.searchsorted(cw, CAUSTIC_SLOPE_QUANTILE * cw[-1]), cw.size - 1)])
    na = pupil_na(field)
    gamma = math.sqrt(max(1.0 - na * na, 0.0))
    return dq * (1.0 - gamma**3) * abs(d) / max(abs(r + d), 1e-30), na


def _caustic_grid(field: Field, n_max: int) -> tuple[tuple[int, int], float, float, int, float]:
    """The caustic Debye focal grid ``((N, N), dx_out, dx_out, N_wanted, fold)`` (D5): pitch
    ``λ_m/(2·CAUSTIC_OVERSAMPLE·NA)``, window ``± CAUSTIC_MARGIN·λ_m·B·|R|`` (``B`` the residual half-band at
    ``HANDOFF_TAIL_REL``, the residual's caustic), at least the input's N. The route Debye (AC-9) keeps its Airy grid.

    When ``N_wanted`` exceeds ``n_max`` (R3d N14, rca-asm53 F1: a capped N at the fine pitch left a window that could
    not hold the caustic; the periodic Debye DFT folded the outside light in with the power kept, and the next ASM leg
    cropped it, P 0.80 and radius −24 % on the LA1131 w = 5 preview), N is capped at the oversample-1.5 pitch when that
    window folds at most ``ENERGY_LOSS_WARN_REL`` of the light; otherwise the pitch drops the oversample to 1
    (λ_m/(2·NA)) first, then N is capped, which lowers the margin. Dropping it always was a bad trade at the full-tier
    cap (I5 V3d F1: a bare LA1131 at w 16 went from +2..9 % to +39..49 % radius, κ 1.5e-5 aliased 0.9 % into a far
    halo, both with a 1.5 window that folds nothing). ``fold`` is the input's angular-spectrum power that lands outside
    the window (:func:`_caustic_fold`), 0 when not capped."""
    radius = abs(float(field.ref_R[0]))
    wl_m = field.wl0_mm / field.n
    na = pupil_na(field)
    u = np.asarray(field.u, np.complex128)
    spec = np.fft.fftshift(np.abs(np.fft.fft2(np.fft.ifftshift(u))) ** 2)
    band = max(
        _tail_half_width_px(spec.sum(axis=1 - axis), HANDOFF_TAIL_REL) / (u.shape[axis] * d)
        for axis, d in ((1, field.dx), (0, field.dy))
    )
    cap = max(n_max, max(u.shape))
    dxo = wl_m / (2.0 * CAUSTIC_OVERSAMPLE * na)
    wanted = max(2 * math.ceil(CAUSTIC_MARGIN * wl_m * band * radius / dxo), max(u.shape))
    wanted += wanted % 2
    if wanted <= cap:
        return (wanted, wanted), dxo, dxo, wanted, 0.0
    fold = _caustic_fold(field, radius, 0.5 * cap * dxo)
    if fold <= ENERGY_LOSS_WARN_REL:  # the capped window at this pitch still holds the caustic (I5 V3d F1)
        return (cap, cap), dxo, dxo, wanted, fold
    dxo = wl_m / (2.0 * na)  # oversample 1: the pupil fills the direction-cosine grid
    n = max(2 * math.ceil(CAUSTIC_MARGIN * wl_m * band * radius / dxo), max(u.shape))
    n = min(n + n % 2, cap)
    return (n, n), dxo, dxo, wanted, _caustic_fold(field, radius, 0.5 * n * dxo)


def _caustic_fold(field: Field, radius: float, half: float) -> float:
    """Fraction of ``field``'s residual power whose angular spectrum lands outside ``±half`` (per axis) at the reference
    centre, ``|R|`` away (frequency ``f`` lands at ``λ_m·f·|R|``, as the window's band ``B`` does): the light a periodic
    focal window of that half-width folds back in (R3d N14). Taken from the input, because the DFT keeps the folded
    power."""
    u = np.asarray(field.u, np.complex128)
    spec = np.abs(np.fft.fft2(u)) ** 2
    total = float(spec.sum())
    if total <= 0.0:
        return 0.0
    f_cut = half / (field.wl0_mm / field.n * radius)
    fx = np.abs(np.fft.fftfreq(u.shape[1], field.dx))[None, :]
    fy = np.abs(np.fft.fftfreq(u.shape[0], field.dy))[:, None]
    return float(spec[(fx > f_cut) | (fy > f_cut)].sum()) / total


def _caustic_debye(field: Field, pilot: PilotState, ds: float, medium: Medium, grid) -> PropResult:
    """The caustic Debye leg on ``grid`` (D5): the input centred onto N and FFT-upsampled ``CAUSTIC_UPSAMPLE``×, its
    pupil P(α, β) (D9: the residual at x = R·α/γ times |R|/γ²) taken by cubic spline (``ndimage.map_coordinates``,
    far cheaper than a cubic grid interpolator), then Debye to the reference centre on the bound focal pitch. The input
    must be a stigmatic ``sphere_exact`` field (its own ``ref_R`` maps the pupil; R3d N13). A capped grid whose window
    folds more than ``ENERGY_LOSS_WARN_REL`` of the light warns ``energy_loss`` with the wanted and the used N and the
    folded fraction (R3d N3/N14: one power warning at the leg that folds, recorded in the grid so a replay says it
    too)."""
    if field.representation != "sphere_exact" or field.ref_R is None or _single_radius(field.ref_R) is None:
        raise ValueError(
            f"pop4: a caustic Debye leg needs a stigmatic sphere_exact field, got {field.representation!r} "
            f"(ref_R {field.ref_R})"
        )
    (n, _), dxo, _, wanted, fold = grid
    u = np.asarray(field.u)
    for axis in (0, 1):
        if u.shape[axis] != n:
            u = _centred_resize(u, n, axis)
    up = CAUSTIC_UPSAMPLE
    spec = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(np.asarray(u, np.complex128))))
    big = np.zeros((n * up, n * up), np.complex128)
    o = (n * up - n) // 2
    big[o : o + n, o : o + n] = spec
    wcancel.poll()
    v = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(big))) * (up * up)
    wcancel.poll()
    dx, dy = field.dx / up, field.dy / up
    radius = float(field.ref_R[0])
    wl_m = field.wl0_mm / field.n
    d_alpha, d_beta = wl_m / (n * dxo), wl_m / (n * dxo)  # pad 1: the focal window n·dxo
    idx = np.arange(n) - n // 2
    a2, b2 = np.meshgrid(idx * d_alpha, idx * d_beta)
    g2 = 1.0 - a2 * a2 - b2 * b2
    inside = g2 > 0.0
    gamma = np.sqrt(np.where(inside, g2, 1.0))
    xs, ys = radius * a2 / gamma, radius * b2 / gamma  # x = sgn(R)·|R|·α/γ
    coords = [ys / dy + v.shape[0] // 2, xs / dx + v.shape[1] // 2]
    sample = {"order": 3, "mode": "constant", "cval": 0.0}
    re = ndimage.map_coordinates(v.real, coords, **sample)
    wcancel.poll()  # each cubic resampling of the upsampled grid takes ~1 s at 4096² (I6 R2)
    p = re + 1j * ndimage.map_coordinates(v.imag, coords, **sample)
    p = p * np.sqrt(energy_jacobian(a2, b2, radius))
    p[~inside] = 0.0
    pupil = dataclasses.replace(field, u=p.astype(FIELD_DTYPE), dx=d_alpha, dy=d_beta, representation="pupil_dc")
    wcancel.poll()
    res = DebyeFocus(pad=1)(pupil, pilot, ds, medium)
    p_in = _power(field)
    ratio = _power(res.field) / p_in if p_in > 0.0 else 1.0
    # R3d N2: DebyeFocus judges a pupil against π/2 over |P| > 1e-4·max, where a pad-1 caustic pupil's sign-flipping rim
    # read 2.00 on every leg; the leg is judged by the shared lit-pixel step against MEASURED_STEP_LIMIT instead
    step = lit_phase_step(_defocused(pupil, ds + radius))
    warnings = tuple(w for w in res.warnings if w[0] != "nyquist")
    if fold > ENERGY_LOSS_WARN_REL:
        text = (
            f"caustic 창 제한: 필요 N {wanted} > 사용 N {n} (상한), 초점 창 밖 빛 {fold:.3g}이 접혀 다음 구간에서 잘림"
        )
        warnings = (*warnings, ("energy_loss", text))
    elif step > MEASURED_STEP_LIMIT:  # the fold note already stands for an over-steep pupil (one cause, one warning)
        warnings = (*warnings, ("nyquist", f"Debye 동공 위상 계단 측정 {step:.2f} rad/px > 3π/4 (pad 1, 초점 창 접힘)"))
    diagnostics = {**res.diagnostics, "energy_ratio": ratio, "nyquist_ratio": step / MEASURED_STEP_LIMIT}
    return dataclasses.replace(res, diagnostics=diagnostics, warnings=warnings)


def _hand_off(legs: list[tuple[str, float, float]], s_cut: float | None) -> list[tuple[str, float, float]]:
    """The legs with the first concentric leg cut at ``s_cut`` and ASM from there (no-op when it is not in it)."""
    if s_cut is None or not legs or legs[0][0] != "concentric":
        return legs
    _, a, b = legs[0]
    if not min(a, b) - STEP_SKIP_MM <= s_cut <= max(a, b) + STEP_SKIP_MM:
        return legs
    if len(legs) >= 2 and legs[1][0] == "asm":
        tail = [("asm", s_cut, legs[1][2]), *legs[2:]]
    else:
        tail = [("asm", s_cut, b), *legs[1:]]
    return tail if abs(s_cut - a) <= STEP_SKIP_MM else [("concentric", a, s_cut), *tail]


def _pad_at_least(field: Field, shape: tuple[int, int]) -> Field:
    """``field`` zero-padded (centred, same pitch) to at least ``shape`` per axis."""
    u = np.asarray(field.u)
    for axis in (0, 1):
        if shape[axis] > u.shape[axis]:
            u = _centred_resize(u, shape[axis], axis)
    return dataclasses.replace(field, u=np.asarray(u, FIELD_DTYPE)) if u.shape != field.u.shape else field


def _to_debye(field: Field, pilot: PilotState) -> Field:
    r = _debye_radius(field, pilot)
    if field.representation == "sphere_exact" and field.ref_R == (r, r):
        return field
    return _rereference(field, "sphere_exact", ref_r=(r, r))


def _support(u: NDArray[np.complex64], dx: float, dy: float, angle: float = 0.0) -> tuple[float, float, float]:
    """Half-widths and radius (mm) of the pixels with ``|u| > SUPPORT_REL_AMPLITUDE·max|u|``; the
    half-widths along the axes ``(cos a, sin a)`` and ``(−sin a, cos a)`` (grid x, y for ``a = 0``)."""
    sup = _support_mask(u)
    if not sup.any():
        return 0.0, 0.0, 0.0
    iy, ix = np.nonzero(sup)
    ny, nx = u.shape
    xs, ys = (ix - nx // 2) * dx, (iy - ny // 2) * dy
    c, s = math.cos(angle), math.sin(angle)
    hu, hv = np.abs(c * xs + s * ys).max(), np.abs(-s * xs + c * ys).max()
    return float(hu), float(hv), float(np.sqrt(xs * xs + ys * ys).max())


def _beam_radii(q: NDArray[np.complex128], wl0_mm: float) -> tuple[float, float]:
    """Pilot marginal 1/e² radius per grid axis, ``√(λ0/π·[(−Im Q⁻¹)⁻¹]_ii)`` (∞ if not confined).

    ``|u|² ∝ exp(k0·rᵀ Im(Q⁻¹) r)``; for a diagonal Q this is ``Im(Q⁻¹)_ii = −λ0/(π·w_i²)``. When
    ``−Im(Q⁻¹)`` is not positive definite (a flat axis) the grid axes are taken one by one.
    """
    a = -np.linalg.inv(q).imag
    a = 0.5 * (a + a.T)
    if np.all(np.linalg.eigvalsh(a) > 0.0):
        cov = np.linalg.inv(a)
        return tuple(math.sqrt(wl0_mm / math.pi * cov[i, i]) for i in (0, 1))  # type: ignore[return-value]
    return tuple(  # type: ignore[return-value]
        math.sqrt(wl0_mm / (math.pi * a[i, i])) if a[i, i] > 0.0 else math.inf for i in (0, 1)
    )


def theta_max_rad(field: Field, pilot: PilotState, ds: float) -> float:
    """θ_max estimate of the segment from the field support and the pilot (module docstring)."""
    hu, hv, _ = _support(field.u, field.dx, field.dy, pilot.axes_angle_rad)
    wl_m = pilot.wl0_mm / pilot.n
    theta = 0.0
    for h, sw, z_r in zip((hu, hv), pilot.s_waist_mm, pilot.zR_mm, strict=True):
        if z_r <= 0.0:
            continue
        z0 = pilot.s_mm - sw
        z = max(abs(z0), abs(z0 + ds))
        divergence = math.sqrt(wl_m / (math.pi * z_r))  # w0/zR
        w = math.sqrt(wl_m * z_r / math.pi) * math.hypot(1.0, z0 / z_r)  # pilot w along this axis at s
        theta = max(theta, math.atan(h / w * divergence * z / math.hypot(z_r, z)))
    hx, hy, _ = _support(field.u, field.dx, field.dy)
    if field.representation == "sphere_exact":
        for h, r in zip((hx, hy), field.ref_R, strict=True):
            if math.isfinite(r):
                theta = max(theta, math.atan(h / abs(r)))
    return theta


def debye_estimate_rad(field: Field, pilot: PilotState, ds: float) -> float | None:
    """Debye criterion of the segment, or None when it has no stigmatic focus ahead in its reach."""
    if _single_radius(_reference_radii(field, pilot)) is None:
        return None
    r = _debye_radius(field, pilot)
    if r == 0.0 or -r * ds <= 0.0:  # focus at s − R must lie ahead in the direction of ds
        return None
    lo, hi = asm_region_s_mm(pilot)
    s1 = field.s_mm + ds
    if (ds > 0.0 and s1 < lo) or (ds < 0.0 and s1 > hi):
        return None
    _, _, a = _support(field.u, field.dx, field.dy)
    return debye_criterion_rad(field.n, field.wl0_um, a, r)


def _tail_half_width_px(marginal: NDArray[np.float64], rel: float) -> int:
    """Smallest k such that the marginal power outside pixels ``c − k .. c + k`` is ≤ rel·total."""
    n = marginal.size
    c = n // 2
    cs = np.concatenate(([0.0], np.cumsum(marginal, dtype=np.float64)))  # float64: a 1e-8 tail is below float32 eps
    total = cs[-1]
    k = np.arange(max(c, n - 1 - c) + 1)
    outside = cs[np.clip(c - k, 0, n)] + (total - cs[np.clip(c + k + 1, 0, n)])
    return int(np.argmax(outside <= rel * total))


def _centred_resize(u: NDArray, n_new: int, axis: int) -> NDArray:
    """Zero-pad or crop ``u`` along ``axis`` to ``n_new`` samples, keeping the centre pixel ``n//2``."""
    n = u.shape[axis]
    shape = list(u.shape)
    shape[axis] = n_new
    out = np.zeros(shape, u.dtype)
    m = min(n, n_new)
    src = [slice(None)] * u.ndim
    dst = [slice(None)] * u.ndim
    src[axis] = slice(n // 2 - m // 2, n // 2 - m // 2 + m)
    dst[axis] = slice(n_new // 2 - m // 2, n_new // 2 - m // 2 + m)
    out[tuple(dst)] = u[tuple(src)]
    return out


class PowerLoss(tuple):
    """A power warning ``(code, text)`` (a plain ``WaveWarning`` to every consumer) that also carries the fraction of
    the power it reports as kept, so a caller that reports the same loss in a sum knows it is already reported
    (I5 R3c F4, R3d N10: one physical loss, one power warning)."""

    kept: float

    def __new__(cls, code: str, text: str, kept: float) -> PowerLoss:
        note = super().__new__(cls, (code, text))
        note.kept = kept
        return note


def _onto_window(
    field: Field, window: tuple[tuple[int, int], float, float], warnings: list[WaveWarning], tag: str
) -> Field:
    """``field`` on a bound ASM window ``(shape, dx, dy)`` (I5 R3b M1): per axis the build's integer pitch factor
    (band-limited, :func:`_decimate`) and its sample count (centred zero-padding or cropping). A crop that drops more
    than ``ENERGY_LOSS_WARN_REL`` of the power warns a power ``nyquist`` (:class:`PowerLoss`); a pitch the field
    cannot reach by an integer factor keeps the field's own: ``grid_promoted`` when it is finer than the build's (a
    replay on its own fresnel2 grid, R3d N1), ``nyquist`` when it is coarser."""
    shape, dx_w, dy_w = window
    u = np.asarray(field.u)
    pitch = [field.dx, field.dy]
    p_in = _power(field)
    for axis, i, target in ((1, 0, dx_w), (0, 1, dy_w)):
        r = round(target / pitch[i])
        if r >= 1 and math.isclose(r * pitch[i], target, rel_tol=1e-9):
            u = _decimate(u, r, shape[axis], axis) if r > 1 else _centred_resize(u, shape[axis], axis)
            pitch[i] = target
        else:  # finer than the build's: a grid adaptation (R3d N1); coarser: under-sampled against it
            code = "grid_promoted" if pitch[i] < target else "nyquist"
            warnings.append((code, f"{tag} replay: 격자 간격 {pitch[i]:.3g} mm가 빌드 창 {target:.3g} mm와 다름"))
    out = dataclasses.replace(field, u=np.asarray(u, FIELD_DTYPE), dx=pitch[0], dy=pitch[1])
    if p_in > 0.0 and 1.0 - _power(out) / p_in > ENERGY_LOSS_WARN_REL:
        kept = _power(out) / p_in
        warnings.append(PowerLoss("nyquist", f"{tag} replay: 고정 ASM 창 밖 전력 {1.0 - kept:.3g}", kept))
    return out


def _decimate(u: NDArray, r: int, n_new: int, axis: int) -> NDArray[np.complex128]:
    """Band-limited resampling along ``axis`` to ``n_new`` samples at ``r``× the pitch.

    The field is padded (or cropped) to ``r·n_new`` samples, whose DFT bins at ``|m| ≤ n_new/2`` are
    exactly the bins of the coarse grid; the rest of the spectrum is dropped (anti-aliasing).
    """
    big = _centred_resize(np.asarray(u, np.complex128), r * n_new, axis)
    spec = np.fft.fft(np.fft.ifftshift(big, axes=axis), axis=axis)
    keep = np.r_[0 : n_new - n_new // 2, r * n_new - n_new // 2 : r * n_new]
    out = np.fft.ifft(np.take(spec, keep, axis=axis), axis=axis) / r  # samples keep their values
    return np.fft.fftshift(out, axes=axis)


def _fit_window(
    field: Field, pilot: PilotState, ds: float, n_max: int, pad: int = 1
) -> tuple[Field, WaveWarning | None]:
    """Widen the window of a ``plane`` field so the beam at ``s + ds`` stays inside it (ASM leg).

    Per axis: zero padding at the same pitch; when that needs more than ``n_max`` samples, the pitch
    is coarsened by an integer factor ``r`` with band-limited resampling, then padded. ``r`` is the
    larger of the factor that gives ``1/(2·B·SPECTRUM_OVERSAMPLE)`` (``B`` = half-band holding all but
    ``BAND_TAIL_REL`` of the power) and the smallest factor that fits the window under ``n_max``,
    but at most ``1/(2·B)`` (one sample per Nyquist interval; ``BAND_TAIL_REL = WINDOW_TAIL_REL``, the
    window's own loss budget, so aliasing that tail costs no more than the window edge may) and
    ``MAX_PITCH_COARSEN``. When even that does not fit, the window is capped at ``n_max``
    (the warning says "창 제한") and the segment's energy check reports the loss. The bands are
    ``fresnel2.band_half_width_px`` (float64, noise-aware; shared with fresnel2's grids): the float32 marginal
    it replaced could not resolve
    a 1e-8 tail (float32 eps 1.2e-7) and read 35 px for a 45 px band (perf-fft repro).

    A widened axis is rounded up to ``wave.fft.fast_pad_cells(N, pad)`` (``pad`` = the ASM leg's FFT padding) when
    that stays within ``n_max`` (W6 perf-fft): 1566 cells at pad 2 were a 3132 = 2²·3³·29 FFT, 1568 is 3136 = 2⁶·7².
    An axis that needs no widening keeps its grid.
    """
    inten = np.abs(field.u).astype(np.float64) ** 2
    if not inten.any():
        return field, None
    q_a = np.asarray(pilot.Q)
    w_a = _beam_radii(q_a, pilot.wl0_mm)
    w_b = _beam_radii(q_a + (ds / pilot.n) * np.eye(2), pilot.wl0_mm)
    u = np.asarray(field.u)
    pitch = [field.dx, field.dy]
    changed = []
    for axis, i in ((1, 0), (0, 1)):  # array axis, pilot/grid axis (x, y)
        n_ax, d = u.shape[axis], pitch[i]
        grow = max(1.0, w_b[i] / w_a[i]) if math.isfinite(w_a[i]) and math.isfinite(w_b[i]) else 1.0
        need_px = _tail_half_width_px(inten.sum(axis=1 - axis), WINDOW_TAIL_REL) * grow
        if need_px <= n_ax // 2 - 1:
            continue
        r = 1
        if 2 * math.ceil(need_px) + 2 > n_max:
            band_px = band_half_width_px(field.u, axis, BAND_TAIL_REL)
            r_band = int(n_ax / (2.0 * band_px * SPECTRUM_OVERSAMPLE))
            r_fit = math.ceil(2.0 * need_px / max(n_max - 4, 1))  # 2·⌈need/r⌉ + 2 ≤ n_max
            r_nyquist = int(n_ax / (2.0 * band_px))
            r = max(1, min(max(r_band, r_fit), r_nyquist, MAX_PITCH_COARSEN))
        want = 2 * math.ceil(need_px / r) + 2
        n_new = max(n_ax // r, min(n_max, want))
        fast = wfft.fast_pad_cells(n_new, pad)
        n_new = fast if fast <= n_max else n_new
        if r == 1:
            u = _centred_resize(u, n_new, axis)
        else:
            u = _decimate(u, r, n_new, axis)
            pitch[i] = d * r
        note = f"{'xy'[i]}: N {n_ax}→{n_new}, 간격 {d:.3g}→{pitch[i]:.3g} mm"
        if r > 1:
            note += f" (×{r} 성김)"
        if want > n_new:
            note += f", 창 제한 (필요 N {want})"
        changed.append(note)
    if not changed:
        return field, None
    text = f"격자 조정: ASM 구간에서 빔이 창을 벗어남 ({'; '.join(changed)}; 최대 N {n_max})"
    new = dataclasses.replace(field, u=np.asarray(u, FIELD_DTYPE), dx=pitch[0], dy=pitch[1])
    return new, ("grid_promoted", text)


def leg_phase_rad(field: Field, d: float, n_medium: float) -> float:
    """Propagation phase ``k_m·|d|·(1 − cos θ)`` of a plane field over ``d`` (the ASM kernel's largest phase on the
    field's band): ``sin θ = λ_m·B`` with ``B`` the per-axis half-band holding all but ``BAND_TAIL_REL`` of the power
    (``fresnel2.band_half_width_px``). A Nyquist-angle bound above ``SKIP_BOUND_RAD`` is returned without the band
    (no FFT for an ordinary leg); ``inf`` when the band reaches the evanescent cut-off."""
    wl_m = field.wl0_mm / n_medium
    k = 2.0 * math.pi / wl_m

    def phase(s2: float) -> float:
        return math.inf if s2 >= 1.0 else k * abs(d) * s2 / (1.0 + math.sqrt(1.0 - s2))  # 1 − cos θ, no cancellation

    bound = phase((wl_m / (2.0 * field.dx)) ** 2 + (wl_m / (2.0 * field.dy)) ** 2)
    if bound > SKIP_BOUND_RAD:
        return bound
    ny, nx = field.u.shape
    bx = band_half_width_px(field.u, 1, BAND_TAIL_REL) / (nx * field.dx)
    by = band_half_width_px(field.u, 0, BAND_TAIL_REL) / (ny * field.dy)
    return min(bound, phase((wl_m * bx) ** 2 + (wl_m * by) ** 2))


def _single_asm_fits(route, field: Field, pilot: PilotState, grid: GridSpec) -> bool:
    """Option (a) (lead decision, W6): a concentric out-route of an astigmatic pilot runs as ONE ASM leg over the whole
    segment when that leg needs no pitch coarsening and keeps the plane field sampled. Conditions:

    - ``grid.auto_promote``; the route is ``concentric``; the pilot's principal axes are the grid axes and its waists
      lie more than ``ASTIG_SEPARATION_ZR`` × the larger zR apart (the beam has no single sphere);
    - one ``_fit_window`` over the segment keeps the pitch and is not capped at ``n_max``;
    - the plane field's phase step at the beam edge, ``k0·|Re(Q⁻¹)_ii|·h_i·d_i``, stays ≤ ``NYQUIST_GRADIENT_LIMIT`` at
      both ends (``h_i`` the support half-width holding all but ``WINDOW_TAIL_REL`` of the power, grown by the pilot
      at the end), and the input plane field's measured lit step does too.

    Otherwise the route's own legs run. Astigmatic test beam (x waist at 50 with zR 2, y waist at 80 with zR 20,
    150 mm): 529 → 40 ms at equal energy, analytic rms 1.67e-4 → 1.57e-4 waves."""
    if not grid.auto_promote or route.out_route != "concentric" or pilot.axes_angle_rad != 0.0:
        return False
    if not any(st.kind == "concentric" for st in route.steps):
        return False
    sw, zr = pilot.s_waist_mm, pilot.zR_mm
    if not abs(sw[0] - sw[1]) > ASTIG_SEPARATION_ZR * max(zr):
        return False
    d = route.steps[-1].s_to_mm - route.steps[0].s_from_mm
    plane = _to_plane(field)
    inten = np.abs(plane.u).astype(np.float64) ** 2
    if not inten.any() or lit_phase_step(plane.u) > NYQUIST_GRADIENT_LIMIT:
        return False
    wide, note = _fit_window(plane, pilot, d, grid.n_max, grid.pad)
    if (wide.dx, wide.dy) != (plane.dx, plane.dy) or (note is not None and "창 제한" in note[1]):
        return False
    q_a = np.asarray(pilot.Q)
    q_b = q_a + (d / pilot.n) * np.eye(2)
    w_a, w_b = _beam_radii(q_a, pilot.wl0_mm), _beam_radii(q_b, pilot.wl0_mm)
    for axis, i, pitch in ((1, 0, plane.dx), (0, 1, plane.dy)):
        h = _tail_half_width_px(inten.sum(axis=1 - axis), WINDOW_TAIL_REL) * pitch
        grow = w_b[i] / w_a[i] if math.isfinite(w_a[i]) and math.isfinite(w_b[i]) else math.inf
        for q, hh in ((q_a, h), (q_b, h * grow)):
            if pilot.k0_per_mm * abs(np.linalg.inv(q).real[i, i]) * hh * pitch > NYQUIST_GRADIENT_LIMIT:
                return False
    return True


def _zero_border_zoom(field: Field, pad: int, d: float, medium: Medium) -> tuple[Field, tuple] | None:
    """``(core, out_grid)`` for a Fresnel1 leg over ``d`` whose input is zero outside a centred core of at most
    ``ZOOM_CORE_MAX_FRACTION`` per axis; ``out_grid`` is the padded path's output grid (shape and pitch
    ``λ_m·|d|/(pad·N·dx)``). The core is a centred crop (pixel N//2 stays the axis), so its coordinates are the
    input's; only zeros are dropped. None when the input fills its window."""
    u = np.asarray(field.u)
    ny, nx = u.shape
    lit = u != 0
    rows, cols = np.flatnonzero(lit.any(axis=1)), np.flatnonzero(lit.any(axis=0))
    if rows.size == 0:
        return None
    size = []
    for idx, n_ax in ((rows, ny), (cols, nx)):
        c = n_ax // 2
        half = max(c - int(idx[0]), int(idx[-1]) - c)
        m = 2 * half + 1 + (n_ax % 2 == 0)  # even length when the axis is even: the crop keeps pixel n//2
        if m > ZOOM_CORE_MAX_FRACTION * n_ax:
            return None
        size.append(m)
    core_u = _centred_resize(_centred_resize(u, size[0], 0), size[1], 1)
    core = dataclasses.replace(field, u=np.asarray(core_u, FIELD_DTYPE))
    wl_m = field.wl0_mm / medium.n
    out_grid = (
        (ny, nx),
        wl_m * abs(d) / (pad * nx * field.dx),
        wl_m * abs(d) / (pad * ny * field.dy),
    )
    return core, out_grid


leg_cache = wfft.KernelCache(LEG_CACHE_MAX_BYTES)
"""Results of ASM legs that another leg follows, keyed by the leg's whole input (drain #6): past a focus, every plane
of a call from the same anchor starts with the same leg through the ASM region (45-089: waist → waist + zR, then
concentric), and a GSM mode replays it once per plane. Stored arrays are read-only; ``wave.fft.clear_caches`` empties
it."""
wfft.on_clear_caches(leg_cache.clear)


def _asm_leg(prop: AngularSpectrum, f_in: Field, pilot: PilotState, d: float, medium: Medium) -> PropResult:
    """``prop(f_in, pilot, d, medium)`` from ``leg_cache``: keyed by everything the leg reads (the grid spec, the
    input's grid, plane, frame, wavelength and index, the pilot, the leg, the medium) and a strided sample of
    ``f_in.u``; a key hit counts only when its stored input equals ``f_in.u`` exactly, so it is the result a fresh
    call gives (otherwise the leg runs and is not stored)."""
    u = np.asarray(f_in.u)
    flat = u.reshape(-1)
    sample = flat[:: max(1, flat.size // LEG_KEY_SAMPLES)]
    key = (
        "pop4-asm-leg", prop, u.shape, str(u.dtype), float(f_in.dx), float(f_in.dy), float(f_in.s_mm),
        float(f_in.wl0_um), float(f_in.n), f_in.frame, np.asarray(pilot.Q, np.complex128).tobytes(),
        float(pilot.s_mm), float(pilot.n), float(pilot.wl0_um), pilot.frame, float(d), medium,
        hash(sample.tobytes()),
    )  # fmt: skip
    built = []

    def build():
        res = prop(f_in, pilot, d, medium)
        built.append((u.copy(), res.field.u, res))
        return built[0]

    entry = leg_cache.get(key, build)
    if not (built and entry is built[0]) and not np.array_equal(entry[0], u):
        return prop(f_in, pilot, d, medium)
    return entry[2]


def _section_leg(seq) -> int | None:
    """Index of the plan's last ``fresnel`` row when every later row is a ``skip`` (its output is the end plane)."""
    for i in range(len(seq) - 1, -1, -1):
        if seq[i][0] == "fresnel":
            return i
        if seq[i][0] != "skip":
            return None
    return None


def _bound_section(
    field: Field, zoom, pilot: PilotState, d: float, medium: Medium, pad: int, out_grid
) -> PropResult | None:
    """The Fresnel leg onto the bound section grid (``Pop4.out_grid``), or None to refuse: a power loss above
    ``ENERGY_LOSS_WARN_REL/2`` (the window clips the beam; the planned leg keeps it and the usual warnings apply) or
    a ``nyquist`` warning (the section pitch under-samples the output)."""
    src = zoom[0] if zoom is not None else field
    res = Fresnel1(pad=pad, out_grid=out_grid)(src, pilot, d, medium)
    p_in = _power(field)
    kept = _power(res.field) / p_in if p_in > 0.0 else 1.0
    if 1.0 - kept > 0.5 * ENERGY_LOSS_WARN_REL or any(code == "nyquist" for code, _ in res.warnings):
        return None
    return res


def _skippable(field: Field, pilot: PilotState, a: float, b: float, medium: Medium) -> bool:
    """A build's ASM leg ``a → b`` is the identity to ``SKIP_PHASE_RAD`` and crosses no pilot waist."""
    if b == a or waist_in_span(pilot, a, b) or not np.abs(field.u).any():
        return False
    return leg_phase_rad(field, b - a, medium.n) < SKIP_PHASE_RAD


def _identity_leg(field: Field, pilot: PilotState, d: float, medium: Medium) -> PropResult:
    """A skipped leg: the same samples relabelled to ``s + d`` (field and pilot, frames along local z)."""
    out = dataclasses.replace(field, n=medium.n, s_mm=field.s_mm + d, frame=field.frame.translated_along_z(d))
    new_pilot = PilotState(
        np.asarray(pilot.Q) + (d / medium.n) * np.eye(2),
        pilot.s_mm + d,
        medium.n,
        pilot.wl0_um,
        pilot.frame.translated_along_z(d),
    )
    return make_result(out, new_pilot, pilot, d, {"energy_ratio": 1.0})


def _fresnel_input(field: Field, pilot: PilotState, d: float) -> tuple[Field, NDArray[np.float64], NDArray]:
    """``(f, a_in, g)`` of a Fresnel1 leg over ``d``: its input ``f`` (``_to_fresnel``), the quadratic multiplier
    ``a_in = (n/d)·I + Re(ref_Q⁻¹)`` it applies, and the pre-chirped input ``g = f.u·exp(−i·k0/2·rᵀ a_in r)`` whose
    spectrum the leg maps onto its output plane (output support ``λ_m·|d|·B_g``)."""
    f = _to_fresnel(field, pilot)
    a = (pilot.n / d) * np.eye(2)
    if f.representation == "sphere_quad":
        c = np.linalg.inv(np.asarray(f.ref_Q, np.complex128)).real
        a = a + 0.5 * (c + c.T)
    x, y = _coords(f.u.shape, f.dx, f.dy)
    g = np.asarray(f.u, np.complex128) * np.exp(
        -0.5j * f.k0_per_mm * (a[0, 0] * x * x + (a[0, 1] + a[1, 0]) * x * y + a[1, 1] * y * y)
    )
    return f, a, g


def fresnel_cuts_beam(field: Field, pilot: PilotState, d: float, pad: int) -> bool:
    """True when a single Fresnel1 step over ``d`` cannot sample it: the leg's own quadratic multiplier
    ``exp(−i·k0/2·rᵀ a_in r)`` steps by more than π per pixel over the input support box (rca-mask C2; the I2 R3 H1
    short leg: a few-µm leg has a huge ``a_in``). ASM is exact there. ``pad`` is kept for the signature: the window
    no longer decides, the leg's pad does (:func:`fresnel_leg_pad`). The pilot-growth window rule it replaced sent
    the m = −1 lens → image leg of a 4f (the beam 2.9 mm wide, its image ±0.45 mm) to a plane ASM that aliased."""
    if d == 0.0 or not np.abs(field.u).any():
        return False
    f, a, _ = _fresnel_input(field, pilot, d)
    hx, hy = _fresnel_support_box(np.asarray(f.u), f.dx, f.dy)
    k0 = f.k0_per_mm
    step = max(k0 * (abs(a[0, 0]) * hx + abs(a[0, 1]) * hy) * f.dx, k0 * (abs(a[1, 0]) * hx + abs(a[1, 1]) * hy) * f.dy)
    return step > math.pi


def fresnel_leg_pad(field: Field, pilot: PilotState, d: float, pad: int) -> int:
    """The FFT padding of a Fresnel1 leg (rca-mask C2): ``pad`` keeps ``1/pad`` of the alias period ``λ_m·|d|/d_i``,
    which holds the output support ``λ_m·|d|·B_g`` while the pre-chirped input's half-band ``B_g`` (all but
    ``FRESNEL_PAD_TAIL_REL`` of its marginal power) is within ``N/(2·pad)`` spectral pixels; otherwise 1 (the whole
    period). A 4f mask → lens leg at pad 2 kept ±1.25 mm of a ±2.45 mm band and lost 3.5 %."""
    if pad == 1 or d == 0.0:
        return pad
    _, _, g = _fresnel_input(field, pilot, d)
    spec = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(g)))) ** 2
    for axis in (1, 0):
        n_ax = g.shape[axis]
        if _tail_half_width_px(spec.sum(axis=1 - axis), FRESNEL_PAD_TAIL_REL) + 1 > n_ax / (2 * pad):
            return 1
    return pad


def _two_step_aliases(field: Field, pilot: PilotState, d1: float, d2: float) -> bool:
    """True when a :class:`TwoStepFresnel` step's output window, on fresnel2's default grids
    (``fresnel2.fresnel2_grids``: band-limited waist pitch, output capped at its period), would be longer than its
    DFT period ``λ_m·|d_k|/d_in`` (W5 P3b c: the same grids TwoStepFresnel runs on)."""
    (dxw, dyw), (dx2, dy2) = fresnel2_grids(field, pilot, d1, d2)
    wl_m = pilot.wl0_mm / pilot.n
    ny, nx = field.u.shape
    for n_ax, p_a, p_m, p_b in ((nx, field.dx, dxw, dx2), (ny, field.dy, dyw, dy2)):
        for dk, p_in, p_out in ((d1, p_a, p_m), (d2, p_m, p_b)):
            if dk != 0.0 and n_ax * p_out > wl_m * abs(dk) / p_in * (1.0 + 1e-12):
                return True
    return False


@dataclass(frozen=True)
class Pop4:
    """``Propagator`` for one segment in any POP case (module docstring).

    ``theta_max_rad`` / ``debye_rad`` override the estimates (W4 binds the a2-ray values);
    ``grid.pad`` is the FFT padding of every leg, ``grid.auto_promote`` / ``grid.n_max`` control the
    ASM window widening.
    """

    grid: GridSpec = dataclasses.field(default_factory=GridSpec)
    theta_max_rad: float | None = None
    debye_rad: float | None = None
    handoff: tuple[float | None, tuple[int, int] | None, bool] | None = None
    """W5 P3b D3: a bound concentric → ASM hand-off ``(s_cut, padded shape, capped)`` (:meth:`handoff_plan` of a build
    call; ``capped``: the padding stopped at n_max, the call warns, R3b LOW 5), used as it is instead of planning from
    the call's own field, so a replay keeps the build's cut and grid."""
    plan: tuple[tuple[str, float, float, int, tuple | None], ...] | None = None
    """rca-mask C2 / R3b M1 / R3c F1: a bound leg plan ``(kind, s_from, s_to, pad, window)`` (the decisions a build
    call made, recorded with ``record``; ``window`` = an ASM leg's input ``(shape, dx, dy)`` after its window fit, a
    fresnel2 leg's realised ``(dx_waist, dy_waist, dx_out, dy_out)``, a caustic Debye leg's focal grid
    ``(shape, dx_out, dy_out, N_wanted, fold)``, its fold warned again on replay, a Debye leg's focal pitch
    ``(dx_out,)`` (``DebyeFocus.dx_out_mm``; drain #6: from each input's own NA every replayed mode landed on its own
    grid; an input whose NA overfills it keeps its own grid, ``grid_promoted``); kind ``"skip"``: an ASM leg the build
    found below ``SKIP_PHASE_RAD``, run as the identity on its window), run as it is:
    no leg, alias or pad decision and no grid recompute (prof-mask fix A), so a replay keeps the build's legs, pads
    and grids."""
    record: list | None = dataclasses.field(default=None, compare=False)
    """When a list, each leg's decision ``(kind, s_from, s_to, pad, window)`` is appended (the build's plan)."""
    out_grid: tuple[tuple[int, int], float, float] | None = None
    """W6 section binding (inert by default; the pipeline sets it only for a replay to a bound section plane): with a
    bound ``plan`` whose last ``fresnel`` leg is followed only by ``skip`` legs, that leg runs as
    ``Fresnel1(out_grid=...)`` onto this ``((ny, nx), dx, dy)`` grid. It refuses (the leg runs as planned) when it
    would keep less than ``1 - ENERGY_LOSS_WARN_REL/2`` of the leg's power or warns ``nyquist``."""

    def _route(self, field: Field, pilot: PilotState, ds: float):
        theta = self.theta_max_rad if self.theta_max_rad is not None else theta_max_rad(field, pilot, ds)
        debye_rad = self.debye_rad if self.debye_rad is not None else debye_estimate_rad(field, pilot, ds)
        route = segment_route(pilot, ds, theta, debye_rad=debye_rad)
        first = route.steps[0].kind
        cur = _onto_pilot_sphere(field, pilot, first) if first in ("concentric", "debye") else field
        return theta, debye_rad, route, cur

    def handoff_plan(
        self, field: Field, pilot: PilotState, ds: float
    ) -> tuple[float | None, tuple[int, int] | None, bool] | None:
        """The concentric → ASM hand-off this call would make (``_concentric_handoff``); None with ``auto_promote``
        off (the hand-off is a window adaptation; AC-18 keeps the route's legs) or nothing to route."""
        if ds == 0.0 or not self.grid.auto_promote or field.representation not in INPUT_REPRESENTATIONS:
            return None
        _, _, route, cur = self._route(field, pilot, ds)
        return _concentric_handoff(cur, pilot, self._legs(route, cur, pilot), self.grid.n_max)

    def _legs(self, route, field: Field, pilot: PilotState) -> list[tuple[str, float, float]]:
        legs = [(st.kind, st.s_from_mm, st.s_to_mm) for st in route.steps]
        if _single_asm_fits(route, field, pilot, self.grid):  # option (a), lead decision (W6)
            return [("asm", legs[0][1], legs[-1][2])]
        if route.out_route == "fresnel" and [k for k, _, _ in legs] == ["fresnel", "fresnel"]:
            (_, a, w), (_, _, b) = legs
            one_side = (w - a) * (b - w) <= 0.0 and not waist_in_span(pilot, a, b)
            if one_side and _one_side_sphere(field, pilot) is not None:
                return [("concentric", a, b)]  # one side of the focus: no detour through the virtual waist
            return legs if _two_step_aliases(field, pilot, w - a, b - w) else [("fresnel2", a, b)]
        if legs[0][0] == "debye":
            _, a, b = legs[0]
            centre = a - _debye_radius(field, pilot)
            if (centre - a) * (b - centre) > 0.0 and abs(b - centre) > STEP_SKIP_MM:
                legs[0:1] = [("debye", a, centre), ("asm", centre, b)]
        return self._caustic_legs(legs, field, pilot)

    def _caustic_legs(self, legs, field: Field, pilot: PilotState) -> list[tuple[str, float, float]]:
        """D5 (W5 P3 past focus, arch-caustic): an inbound concentric first leg on a stigmatic ``sphere_exact`` field
        that reaches the caustic (ASM follows, or the D3 hand-off would cut it) runs as a caustic Debye leg to the
        reference centre, then ASM, when its angle error (:func:`_caustic_coupling`) exceeds ``CAUSTIC_GATE_REL``·NA.
        A residual slope the concentric scaled frame moves too little (LA1131 at w = 5 mm: δ_q 5.5 mrad, e/NA 4e-2)
        otherwise shrinks the beam past the focus (−17 % radius at the BFL); a hard disc (δ_q 0) keeps D3. ``e`` is
        taken over the leg's full span: the D3 cut moves with the grid cap, and a cap may shorten the numerical leg but
        never switch the caustic physics off (R3d N12: n_max 1024 cut early, e/NA fell under the gate, D3 gave an ×8
        radius 5 mm past the centre)."""
        if not (
            self.grid.auto_promote and legs and legs[0][0] == "concentric" and field.representation == "sphere_exact"
        ):
            return legs
        r = _single_radius(field.ref_R)
        _, a, b = legs[0]
        if r is None or not (r * (r + (b - a)) > 0.0 and abs(r + (b - a)) < abs(r)):
            return legs  # not inbound on a stigmatic sphere
        s_cut = _concentric_handoff(field, pilot, legs, self.grid.n_max)[0]
        into_caustic = len(legs) >= 2 and legs[1][0] == "asm"
        if s_cut is None and not into_caustic:
            return legs  # a plane before the caustic: the concentric leg alone reaches it
        e, na = _caustic_coupling(field, r, b - a)  # the full leg: the grid cap moves s_cut, not the physics (N12)
        if not e > CAUSTIC_GATE_REL * na:
            return legs
        centre = a - r
        end, rest = (legs[1][2], legs[2:]) if into_caustic else (b, legs[1:])
        out = [("debye_caustic", a, centre)]
        if abs(end - centre) > STEP_SKIP_MM:
            out.append(("asm", centre, end))
        return out + rest

    def __call__(self, field: Field, pilot: PilotState, ds: float, medium: Medium) -> PropResult:
        if field.representation not in INPUT_REPRESENTATIONS:
            raise ValueError(f"pop4 needs one of {INPUT_REPRESENTATIONS}, got {field.representation!r}")
        check_inputs(field, pilot, ds, medium)
        if ds == 0.0:
            same = dataclasses.replace(field)
            return make_result(same, dataclasses.replace(pilot), pilot, ds, {"energy_ratio": 1.0})

        theta, debye_rad, route, cur = self._route(field, pilot, ds)
        pad = self.grid.pad
        props = {
            "asm": AngularSpectrum(grid=self.grid),
            "fresnel": Fresnel1(pad=pad),
            "fresnel2": TwoStepFresnel(),
            "concentric": ConcentricTransfer(pad=pad),
            "debye": DebyeFocus(pad=pad),
        }

        warnings: list[WaveWarning] = list(route.warnings)
        extras: dict[str, Field] = {}
        nyquist = 0.0
        folded = False  # the last leg was a caustic Debye leg that warned its fold (the next ASM crop is that loss)
        cur_pilot = pilot
        if self.plan is None:
            legs = self._legs(route, cur, pilot)
            handoff = self.handoff
            if self.grid.auto_promote and handoff is None:
                handoff = _concentric_handoff(cur, pilot, legs, self.grid.n_max)
        else:  # a bound plan runs as recorded: no leg, alias or pad decision (prof-mask fix A)
            legs, handoff = [], self.handoff
        if self.grid.auto_promote and handoff is not None:
            if handoff[1] is not None:
                before = cur.u.shape
                cur = _pad_at_least(cur, handoff[1])
                if cur.u.shape != before:
                    grown = f"N {before[1]}×{before[0]} → {cur.u.shape[1]}×{cur.u.shape[0]}"
                    text = f"격자 조정: 동심 → ASM 전환 전 창 확대 ({grown})"
                    warnings.append(("grid_promoted", text))
            legs = _hand_off(legs, handoff[0])
            if len(handoff) > 2 and handoff[2] and handoff[0] is not None:
                text = "동심 → ASM 전환: 창 확대가 상한 N에 막혀 전환 평면의 평면 필드가 π/2/px를 넘음"
                warnings.append(("nyquist", text))
        seq = [(k, a, b, pad, None) for k, a, b in legs] if self.plan is None else list(self.plan)
        if route.out_route == "concentric" and seq and all(row[0] in ("asm", "skip") for row in seq):
            route_note = "concentric 경로 사용"  # the route's own note; option (a) ran no concentric leg
            warnings = [(c, t.replace(route_note, SINGLE_ASM_ROUTE_NOTE)) for c, t in warnings]
        bind_at = _section_leg(seq) if self.out_grid is not None and self.plan is not None else None
        on_section = False  # the bound section leg ran: the identity legs after it keep its grid
        for row, (kind, a, b, leg_pad, window) in enumerate(seq):
            wcancel.poll()  # a cancelled build stops between legs (I6 R2; reads the token only)
            d = b - a
            if d == 0.0:
                continue
            if self.plan is None and kind == "fresnel":
                if fresnel_cuts_beam(cur, cur_pilot, d, pad):
                    kind = "asm"
                else:
                    leg_pad = fresnel_leg_pad(cur, cur_pilot, d, pad)
            if kind == "skip" and on_section:
                f_in = _to_plane(cur)
            elif kind in ("asm", "skip"):
                f_in = _to_plane(cur)
                if window is not None:  # a bound plan: the build's window, not one fitted to this input (R3b M1)
                    f_in = _onto_window(f_in, window, warnings, f"[asm {a:.6g}→{b:.6g} mm]")
                elif self.grid.auto_promote:
                    f_in, promoted = _fit_window(f_in, cur_pilot, d, self.grid.n_max, self.grid.pad)
                    if promoted is not None:
                        warnings.append(promoted)
                window = (f_in.u.shape, f_in.dx, f_in.dy)
                if self.plan is None and _skippable(f_in, cur_pilot, a, b, medium):
                    kind = "skip"  # recorded in the plan: a replay follows the build's choice
            elif kind == "debye_caustic":
                f_in = cur
                window = window if window is not None else _caustic_grid(cur, self.grid.n_max)
            elif kind in ("fresnel", "fresnel2"):
                f_in = _to_fresnel(cur, cur_pilot)
            elif kind == "concentric" and route.out_route == "fresnel":  # the one-sided leg (_legs)
                f_in = _one_side_sphere(cur, cur_pilot)
            elif kind == "concentric":
                f_in = cur if cur.representation in ("plane", "sphere_exact") else _to_plane(cur)
            else:
                f_in = _to_debye(cur, cur_pilot)
            if kind == "skip":
                res = _identity_leg(f_in, cur_pilot, d, medium)
            elif kind == "debye_caustic":
                res = _caustic_debye(f_in, cur_pilot, d, medium, window)
            elif kind == "debye" and window is not None:  # the build's focal grid (drain #6): a replay lands on it
                try:
                    res = DebyeFocus(pad=leg_pad, dx_out_mm=window[0])(f_in, cur_pilot, d, medium)
                except ValueError:  # this input's NA overfills the build's direction-cosine grid: its own grid
                    text = "replay: 입력 NA가 고정 Debye 초점 격자의 방향 코사인 범위를 넘음 → 자체 격자"
                    warnings.append(("grid_promoted", f"[debye {a:.6g}→{b:.6g} mm] {text}"))
                    res = props[kind](f_in, cur_pilot, d, medium)
            elif kind == "fresnel2" and window is not None:  # the build's waist and output grids (R3c F1)
                dxw, dyw, dx2, dy2 = window
                d1 = waist_plane_s_mm(cur_pilot) - a
                own = fresnel2_grids(f_in, cur_pilot, d1, d - d1)[0] if abs(d1) > STEP_SKIP_MM else (dxw, dyw)
                wider = [
                    f"{ax} 간격 {o:.3g} > {w:.3g} mm"
                    for ax, o, w in (("x", own[0], dxw), ("y", own[1], dyw))
                    if o > w * (1.0 + 1e-9)
                ]
                if wider:  # input band wider than the build's: its own (finer-output) grids, a grid adaptation (R3d N1)
                    text = f"replay: 입력 대역이 고정 fresnel2 waist 창보다 넓음 ({', '.join(wider)}) → 자체 격자"
                    warnings.append(("grid_promoted", f"[fresnel2 {a:.6g}→{b:.6g} mm] {text}"))
                    res = TwoStepFresnel()(f_in, cur_pilot, d, medium)
                else:
                    res = TwoStepFresnel(dx_waist_mm=dxw, dy_waist_mm=dyw, dx_out_mm=dx2, dy_out_mm=dy2)(
                        f_in, cur_pilot, d, medium
                    )
            else:
                zoom = _zero_border_zoom(f_in, leg_pad, d, medium) if kind == "fresnel" else None
                bound = None
                if row == bind_at:  # the section binding (W6, inert unless bound)
                    bound = _bound_section(f_in, zoom, cur_pilot, d, medium, leg_pad, self.out_grid)
                if bound is not None:
                    res, on_section = bound, True
                elif zoom is not None:  # same leg, same output grid, from the nonzero core (W6 perf-fft)
                    core, out_grid = zoom
                    res = Fresnel1(pad=leg_pad, out_grid=out_grid)(core, cur_pilot, d, medium)
                elif kind == "asm" and row < len(seq) - 1:  # a leg another leg follows: kept (drain #6)
                    res = _asm_leg(props[kind], f_in, cur_pilot, d, medium)  # type: ignore[arg-type]
                else:
                    prop = Fresnel1(pad=leg_pad) if kind == "fresnel" and leg_pad != pad else props[kind]
                    res = prop(f_in, cur_pilot, d, medium)
            if kind == "fresnel2":
                waist_field = res.extras.get("waist")
                if waist_field is not None:
                    window = (waist_field.dx, waist_field.dy, res.field.dx, res.field.dy)
            if kind == "debye" and window is None and self.record is not None:  # DebyeFocus.pupil's focal pitch
                window = (AIRY_R1_COEF * (f_in.wl0_mm / f_in.n) / (pupil_na(f_in) * props[kind].px_per_r1),)
            if self.record is not None:
                self.record.append((kind, a, b, leg_pad, window))
            tag = f"[{kind} {a:.6g}→{b:.6g} mm] "
            dropped = DROPPED_LEG_WARNINGS + (("energy_loss",) if folded and kind == "asm" else ())
            warnings.extend((code, tag + text) for code, text in res.warnings if code not in dropped)
            folded = kind == "debye_caustic" and any(code == "energy_loss" for code, _ in res.warnings)
            nyquist = max(nyquist, res.diagnostics.get("nyquist_ratio", 0.0))
            cur, cur_pilot = res.field, res.pilot
            if abs(cur.s_mm - route.waist_s_mm) <= PLANE_MATCH_TOL_MM:
                extras["waist"] = cur
            extras.update(res.extras)

        p_in = _power(field)
        diagnostics: dict[DiagnosticKey, float] = {
            **route.diagnostics,
            "theta_max_rad": theta,
            "eps_F_rad": fresnel_eps_rad(pilot.n, pilot.wl0_um, ds, theta),
            "energy_ratio": _power(cur) / p_in if p_in > 0.0 else 1.0,
            "nyquist_ratio": nyquist,
            "pad": float(pad),
        }
        if debye_rad is not None:
            diagnostics["debye_criterion_rad"] = debye_rad
        res = make_result(cur, cur_pilot, pilot, ds, diagnostics, tuple(dict.fromkeys(warnings)), extras=extras)
        legs_lost = [w for w in res.warnings if w[0] == "energy_loss" and w[1].startswith("[")]
        if len(legs_lost) == 1:  # one leg lost it: the segment total repeats that loss (I5 R3c F4)
            res = dataclasses.replace(
                res, warnings=tuple(w for w in res.warnings if w[0] != "energy_loss" or w[1].startswith("["))
            )
        return res


pop4 = Pop4()
"""Default POP propagator (``GridSpec()``: pad 2, ASM window widening up to ``GRID_N_MAX``; θ_max and
the Debye criterion estimated from the field)."""
