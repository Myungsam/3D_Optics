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
- ``fresnel``: :class:`Fresnel1` (``output="auto"``), single step to or from the waist plane. The
  ``out_out`` pair (sphere → waist → sphere) runs as one :class:`TwoStepFresnel` call through the same
  waist plane (``waist_plane_s_mm``).
- ``concentric``: :class:`ConcentricTransfer` (``plane`` or ``sphere_exact`` in).
- ``debye``: :class:`DebyeFocus` on a stigmatic ``sphere_exact`` field. The Debye leg ends at the
  centre of its reference sphere (the focus; for a ``plane`` / ``sphere_quad`` input the pilot waist
  plane) and ASM continues to the end of the route leg (R5 rereview: the Debye focal integral is
  exact only at its centre: for f = 100 mm, w = 0.5 mm, a Debye step to waist + zR is off the analytic
  beam by 4.6e-2 of the peak amplitude, Debye to the waist plus ASM by 9e-5).

Representations: inputs ``plane``, ``sphere_quad`` and ``sphere_exact``. ``sphere_exact`` → Fresnel
goes to ``sphere_quad`` with ``Re(ref_Q⁻¹) = diag(n/R_x, n/R_y)`` (the reference's own quadratic
term, so the residual keeps only the quartic excess); ``sphere_quad`` → concentric goes to ``plane``
(concentric then takes radii and axes from the pilot); Debye takes the single sphere about its centre.

Route inputs. ``theta_max_rad`` and ``debye_rad`` default to estimates from the field and the pilot
(W4 binds the a2-ray values instead):

- θ_max: per axis the pilot ray through the field support edge, ``m·(w0/zR)·|z|/√(zR² + z²)`` at the
  segment end farther from the waist (``m`` = support half-width / pilot w, support where
  ``|u| > SUPPORT_REL_AMPLITUDE·max|u|``); for ``sphere_exact`` also ``atan(h/|R|)``.
- Debye criterion ``k_m·a⁴/(8·|R|³)`` (:func:`optray.wave.pilot.debye_criterion_rad`, ``a`` = support
  radius, ``R`` = distance to the focus): only for a stigmatic reference converging in the direction of
  ``ds`` on a segment that reaches the pilot ASM region (``asm_region_s_mm``). It is reported in
  ``diagnostics["debye_criterion_rad"]`` whenever computed.

Diagnostics: ``pop_case``, ``route`` (out cases), ``theta_max_rad``, ``eps_F_rad``,
``debye_criterion_rad``, ``energy_ratio`` (P_out/P_in over the segment, ``P = Σ|u|²·dx·dy``),
``nyquist_ratio`` (max over legs), ``pad``. Warnings: the route's and the legs', except the per-leg
``pop_case_mismatch`` (pop4 covers every case) and per-leg ``energy_loss`` (judged once over the
segment); plus ``grid_promoted`` when an ASM window was widened. ``extras``: ``waist`` (field on
the route's waist plane when a leg ends there, or the two-step Fresnel waist) and ``pupil`` (Debye).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from optray.contracts.wave_types import (
    FIELD_DTYPE,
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
from optray.wave.pilot import (
    asm_region_s_mm,
    debye_criterion_rad,
    fresnel_eps_rad,
    segment_route,
    waist_plane_s_mm,
)
from optray.wave.propagators._common import PLANE_MATCH_TOL_MM, check_inputs, make_result
from optray.wave.propagators.asm import AngularSpectrum
from optray.wave.propagators.concentric import ConcentricTransfer
from optray.wave.propagators.debye import REF_R_ISOTROPY_TOL, DebyeFocus
from optray.wave.propagators.fresnel1 import Fresnel1
from optray.wave.propagators.fresnel2 import TwoStepFresnel

SUPPORT_REL_AMPLITUDE = 1e-4  # |u| above this fraction of max|u| is field support (θ_max, Debye a)
WINDOW_TAIL_REL = 1e-4  # ASM legs: marginal power allowed outside the end-plane window per axis
SPECTRUM_OVERSAMPLE = 2.0  # a coarsened ASM pitch still samples the field's band twice over Nyquist
STEP_SKIP_MM = 1e-9  # a Debye centre this close to the leg end is not followed by an ASM leg
INPUT_REPRESENTATIONS: tuple[Representation, ...] = ("plane", "sphere_quad", "sphere_exact")
DROPPED_LEG_WARNINGS = ("pop_case_mismatch", "energy_loss")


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


def _stigmatic_radius(field: Field) -> float | None:
    """The single radius of a stigmatic ``sphere_exact`` field, else None."""
    if field.representation != "sphere_exact":
        return None
    rx, ry = (float(r) for r in field.ref_R)
    if not (math.isfinite(rx) and math.isfinite(ry)) or abs(rx - ry) > REF_R_ISOTROPY_TOL * max(abs(rx), abs(ry)):
        return None
    return rx


def _debye_radius(field: Field, pilot: PilotState) -> float:
    """Signed radius of the Debye reference sphere: the field's own (stigmatic ``sphere_exact``),
    else centred on the pilot waist plane (``R = s − s_waist``)."""
    r = _stigmatic_radius(field)
    return field.s_mm - waist_plane_s_mm(pilot) if r is None else r


def _to_debye(field: Field, pilot: PilotState) -> Field:
    r = _debye_radius(field, pilot)
    if field.representation == "sphere_exact" and field.ref_R == (r, r):
        return field
    return _rereference(field, "sphere_exact", ref_r=(r, r))


def _support(u: NDArray[np.complex64], dx: float, dy: float) -> tuple[float, float, float]:
    """Half-widths (x, y) and radius (mm) of the pixels with ``|u| > SUPPORT_REL_AMPLITUDE·max|u|``."""
    amp = np.abs(u)
    peak = float(amp.max()) if amp.size else 0.0
    if peak <= 0.0:
        return 0.0, 0.0, 0.0
    iy, ix = np.nonzero(amp > SUPPORT_REL_AMPLITUDE * peak)
    ny, nx = u.shape
    xs, ys = (ix - nx // 2) * dx, (iy - ny // 2) * dy
    return float(np.abs(xs).max()), float(np.abs(ys).max()), float(np.sqrt(xs * xs + ys * ys).max())


def _beam_radii(q: NDArray[np.complex128], wl0_mm: float) -> tuple[float, float]:
    """Pilot 1/e² radius per grid axis from ``Im(Q⁻¹) = −λ0/(π·w²)`` (∞ if not confined)."""
    im = np.linalg.inv(q).imag
    return tuple(  # type: ignore[return-value]
        math.sqrt(wl0_mm / (math.pi * -im[i, i])) if im[i, i] < 0.0 else math.inf for i in (0, 1)
    )


def theta_max_rad(field: Field, pilot: PilotState, ds: float) -> float:
    """θ_max estimate of the segment from the field support and the pilot (module docstring)."""
    hx, hy, _ = _support(field.u, field.dx, field.dy)
    w = _beam_radii(np.asarray(pilot.Q), pilot.wl0_mm)
    wl_m = pilot.wl0_mm / pilot.n
    theta = 0.0
    for i, h in enumerate((hx, hy)):
        q = pilot.n * complex(pilot.Q[i, i])
        z_r = q.imag
        if z_r <= 0.0 or not math.isfinite(w[i]):
            continue
        z = max(abs(q.real), abs(q.real + ds))
        divergence = math.sqrt(wl_m / (math.pi * z_r))  # w0/zR
        theta = max(theta, math.atan(h / w[i] * divergence * z / math.hypot(z_r, z)))
    if field.representation == "sphere_exact":
        for h, r in zip((hx, hy), field.ref_R, strict=True):
            if math.isfinite(r):
                theta = max(theta, math.atan(h / abs(r)))
    return theta


def debye_estimate_rad(field: Field, pilot: PilotState, ds: float) -> float | None:
    """Debye criterion of the segment, or None when it has no stigmatic focus ahead in its reach."""
    if field.representation == "sphere_exact" and _stigmatic_radius(field) is None:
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
    cs = np.concatenate(([0.0], np.cumsum(marginal)))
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


def _fit_window(field: Field, pilot: PilotState, ds: float, n_max: int) -> tuple[Field, WaveWarning | None]:
    """Widen the window of a ``plane`` field so the beam at ``s + ds`` stays inside it (ASM leg).

    Per axis: zero padding at the same pitch; when that needs more than ``n_max`` samples, the pitch
    is coarsened by an integer factor to ``1/(2·B·SPECTRUM_OVERSAMPLE)`` (``B`` = half-band holding
    all but ``WINDOW_TAIL_REL²`` of the power) with band-limited resampling, then padded.
    """
    inten = np.abs(field.u).astype(np.float64) ** 2
    if not inten.any():
        return field, None
    q_a = np.asarray(pilot.Q)
    w_a = _beam_radii(q_a, pilot.wl0_mm)
    w_b = _beam_radii(q_a + (ds / pilot.n) * np.eye(2), pilot.wl0_mm)
    u = np.asarray(field.u)
    pitch = [field.dx, field.dy]
    spec = None
    changed = []
    for axis, i in ((1, 0), (0, 1)):  # array axis, pilot/grid axis (x, y)
        n_ax, d = u.shape[axis], pitch[i]
        grow = max(1.0, w_b[i] / w_a[i]) if math.isfinite(w_a[i]) and math.isfinite(w_b[i]) else 1.0
        need_px = _tail_half_width_px(inten.sum(axis=1 - axis), WINDOW_TAIL_REL) * grow
        if need_px <= n_ax // 2 - 1:
            continue
        r = 1
        if 2 * math.ceil(need_px) + 2 > n_max:
            if spec is None:
                spec = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(field.u)))) ** 2
            band_px = _tail_half_width_px(spec.sum(axis=1 - axis), WINDOW_TAIL_REL**2)
            r = max(1, int(n_ax / (2.0 * max(band_px, 1) * SPECTRUM_OVERSAMPLE)))
        n_new = max(n_ax // r, min(n_max, 2 * math.ceil(need_px / r) + 2))
        if r == 1:
            u = _centred_resize(u, n_new, axis)
        else:
            u = _decimate(u, r, n_new, axis)
            pitch[i] = d * r
        changed.append(f"{'xy'[i]}: N {n_ax}→{n_new}, d {d:.3g}→{pitch[i]:.3g} mm")
    if not changed:
        return field, None
    text = f"격자 조정: ASM 구간에서 빔이 창을 벗어남 ({'; '.join(changed)}; 최대 N {n_max})"
    new = dataclasses.replace(field, u=np.asarray(u, FIELD_DTYPE), dx=pitch[0], dy=pitch[1])
    return new, ("grid_promoted", text)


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

    def _legs(self, route, field: Field, pilot: PilotState) -> list[tuple[str, float, float]]:
        legs = [(st.kind, st.s_from_mm, st.s_to_mm) for st in route.steps]
        if route.out_route == "fresnel" and [k for k, _, _ in legs] == ["fresnel", "fresnel"]:
            return [("fresnel2", legs[0][1], legs[-1][2])]
        if legs[0][0] == "debye":
            _, a, b = legs[0]
            centre = a - _debye_radius(field, pilot)
            if (centre - a) * (b - centre) > 0.0 and abs(b - centre) > STEP_SKIP_MM:
                legs[0:1] = [("debye", a, centre), ("asm", centre, b)]
        return legs

    def __call__(self, field: Field, pilot: PilotState, ds: float, medium: Medium) -> PropResult:
        if field.representation not in INPUT_REPRESENTATIONS:
            raise ValueError(f"pop4 needs one of {INPUT_REPRESENTATIONS}, got {field.representation!r}")
        check_inputs(field, pilot, ds, medium)
        if ds == 0.0:
            same = dataclasses.replace(field)
            return make_result(same, dataclasses.replace(pilot), pilot, ds, {"energy_ratio": 1.0})

        theta = self.theta_max_rad if self.theta_max_rad is not None else theta_max_rad(field, pilot, ds)
        debye_rad = self.debye_rad if self.debye_rad is not None else debye_estimate_rad(field, pilot, ds)
        route = segment_route(pilot, ds, theta, debye_rad=debye_rad)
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
        cur, cur_pilot = field, pilot
        for kind, a, b in self._legs(route, field, pilot):
            d = b - a
            if d == 0.0:
                continue
            if kind == "asm":
                f_in = _to_plane(cur)
                if self.grid.auto_promote:
                    f_in, promoted = _fit_window(f_in, cur_pilot, d, self.grid.n_max)
                    if promoted is not None:
                        warnings.append(promoted)
            elif kind in ("fresnel", "fresnel2"):
                f_in = _to_fresnel(cur, cur_pilot)
            elif kind == "concentric":
                f_in = cur if cur.representation in ("plane", "sphere_exact") else _to_plane(cur)
            else:
                f_in = _to_debye(cur, cur_pilot)
            res = props[kind](f_in, cur_pilot, d, medium)
            warnings.extend(w for w in res.warnings if w[0] not in DROPPED_LEG_WARNINGS)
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
        return make_result(cur, cur_pilot, pilot, ds, diagnostics, tuple(dict.fromkeys(warnings)), extras=extras)


pop4 = Pop4()
"""Default POP propagator (``GridSpec()``: pad 2, ASM window widening up to ``GRID_N_MAX``; θ_max and
the Debye criterion estimated from the field)."""
