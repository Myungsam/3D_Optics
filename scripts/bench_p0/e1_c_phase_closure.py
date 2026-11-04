"""E1c: does the wave engine keep absolute phase across propagation routes? (plan row E1c, line 399; RK1, lines 333-336)

Run from a clean checkout, nothing else needed: ``uv run python scripts/bench_p0/e1_c_phase_closure.py``, about 90
minutes in one CPU slot, checkpointed. ``--fresh`` forgets the checkpoints. ``OPTRAY_BENCH_QUICK=1`` is the smoke test.
Writes ``results/E1c.json`` and ``results/E1c.detail.json`` (every case).

Which number means what
-----------------------
``Field.u`` is an envelope. The full field is ``F = u·exp(i·φ_ref)·exp(−i·k0·OPL_chief)`` (F-asm-2); this experiment
reads ``F·exp(+i·k0·OPL_chief) = u·exp(i·φ_ref)``, which the bridge turns into a detector field by adding its own f64
chief carrier. So every phase below is relative to the chief carrier of the plane it is read on, the "absolute" phase
the two arms of an interferometer subtract. ``φ_ref`` is zero on the axis in every representation, so
``û = u[ny//2, nx//2]`` reads the same quantity in all of them.

- **Same plane.** Every comparison is between fields on one plane, on one target grid of points ``(x, y)`` in it. Each
  field is evaluated there by band-limited interpolation of its own ``u`` on its own grid (:func:`sample_full_field`),
  then ``φ_ref`` of its own representation is added in float64. Nothing is compared pixel by pixel and no representation
  is converted through the code under test.
- **Piston** of F against G: ``arg Σ F·conj(G)``, the phase of the mode overlap. **RMS**: the |G|²-weighted RMS of
  ``arg(F·conj(G))`` after that piston, over ``|G|² ≥ 1e-4·max``. Both are in :func:`compare`.
- **Closure** (hop count ``k`` = 2, 5 against 1): the segment is walked in ``k`` equal hops, re-routed by pop4 at each
  hop, and compared with the one-hop field. It says nothing about an error all walks share.
- **Absolute**, against references that do not use the propagators:

  - :class:`Beam`: the closed-form Gaussian, axis amplitude ``Π √(q_start/q_end)`` per axis over the free gaps. This is
    the ABCD Gouy phase ``−arg(A + B/q)`` the plan names. It tracks the phase through a focus by construction. It is
    paraxial, so past ``k·z·θ⁴/8`` ≈ 0.05 rad it stops being the truth (case ``w5um``); use the next one there.
  - :func:`rayleigh_sommerfeld`: direct quadrature of the first Rayleigh-Sommerfeld integral from the field on the
    segment's start plane. It tests the free segment, whatever the beam. :func:`rs_step` is its sampling check.
  - :func:`exact_line`: the same integral from a true disc (no pixels, no a2) by polar quadrature, on a line of points.
    It is the truth for the hard-disc map and the check of the other two.
  - :func:`ray_axis_value`: the integral on the axis from traced rays alone, for a real lens: ABCD Gouy plus the
    lens's own aberration piston, which ABCD does not know.

- **Sensitivity.** The plan's ASM and concentric cases have Gouy phases of 2 and 17 mrad: they would pass a 0.05 rad
  limit with the Gouy phase thrown away, as F5's analysis segment does. Each plan case therefore has companions in
  group ``plan+`` with a Gouy phase the limit can see, and every record states its ``gouy_rad``.
- **Continuity.** :func:`find_route_changes` sweeps λ (plan) or the plane (added: arms of different lengths land on
  different routes), finds where the leg sequence changes and bisects to δ/x ≤ ``BISECT_REL``, so what is left between
  the two sides is the jump and not the physics of the step.

Findings about the plan's own parameters are written to ``notes_ko``. Above all: ``Fresnel(w0 0.2 mm, 100 mm)`` is not a
Fresnel route at 0.6328 µm: zR = 198.6 mm, so pop4 runs it as ASM. The Fresnel leg is exercised by calling it directly
with those numbers and by the longer or redder cases that do route to it.

What failed, and how it is taken apart
--------------------------------------
Gaussian beams hold on every route. A plane wave filling the lens does not, past a few focal depths.
:func:`run_session_path` reads it through v1.1's own ``Session``; :func:`run_mechanism` changes one thing at a time on
the failing leg (sampling, which light, the reference sphere, the pilot); :func:`run_clipped_gaussian` finds how far
from a Gaussian it starts.

Allowed recovery (lane sheet): a global-phase-only patch, intensity bit-identical. Nothing here is a piston alone, so
none is applied; :func:`run_route_option` measures what a route restriction would give and cost, as plan line 336 asks,
for the user's decision. ``src/`` is not touched.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import common
import numpy as np
import scipy.fft
from numpy.typing import NDArray

from optray.contracts.optics_types import IDENTITY_FRAME, Frame, RayBundle, RayFailure
from optray.contracts.source_imaging_types import LaserSource, PlaneWaveSource
from optray.contracts.wave_types import (
    FIELD_DTYPE,
    Field,
    GridSpec,
    InputPlane,
    Medium,
    PilotState,
    sphere_exact_phase,
)
from optray.contracts.zmx_types import LensSystem, build_system, make_surface, paraxial_surface
from optray.engine.session import Session
from optray.glass.catalog import default_glass_provider
from optray.trace.tracer import trace
from optray.wave import fft as wfft
from optray.wave.pilot import asm_region_s_mm, is_in, waist_plane_s_mm
from optray.wave.pipeline import WavePipeline, _disc
from optray.wave.propagators.asm import AngularSpectrum
from optray.wave.propagators.concentric import ConcentricTransfer
from optray.wave.propagators.fresnel1 import Fresnel1
from optray.wave.propagators.fresnel2 import TwoStepFresnel
from optray.wave.propagators.pop4 import Pop4
from optray.zmx.load import load_zmx

REV = "e1c-1"  # part of every checkpoint key: raise it when the code behind a value changes
LIMIT_RAD = 0.05  # plan line 399: piston, RMS and the wavelength jump
SPLITS = (1, 2, 5)  # plan line 399
FIELD_GRIDS = (128, 256, 512)  # E2's field grids (plan line 406)
WL_HENE_UM = 0.6328
WL_AL100200G_UM = 0.532  # the lens's design wavelength, [ac09.physics].lambda_um
ENPD_AL100200G_MM = 85.0  # the ZMX file's ENPD, [ac09.physics].enpd_mm
GAUSS_WINDOW_W = 3.0  # the pipeline's laser window half-width in beam radii (pipeline.GAUSS_WINDOW_W)
SUPPORT_OVER_W = 3.03  # |u| = 1e-4·max at r = 3.03·w: the field support pop4's criteria read
CONE_TAPER = 0.2  # led_section.CONE_TAPER: the LED cone's raised-cosine roll-off
AIR = Medium(1.0, None)
BISECT_REL = 1e-6  # a route change is bracketed to this δx/x
TARGET_POINTS = 65  # target grid per axis for a closed-form reference
RS_POINTS = 17  # the same for a Rayleigh-Sommerfeld reference, which costs one quadrature per point
RS_POINTS_MAP = 9
COMPARE_FLOOR = 1e-4  # RMS region |G|² ≥ this × max: the lit field, where a phase means something
RS_STEP_OK_RAD = 1.5  # a Rayleigh-Sommerfeld quadrature with a larger step per source pixel is not used as truth


def wrap(phase: float) -> float:
    """``phase`` into [−π, π]."""
    return float(math.remainder(phase, 2.0 * math.pi))


def arg(value: complex) -> float:
    return float(np.angle(value))


def pop4_on(n_grid: int) -> Pop4:
    return Pop4(grid=GridSpec(n=n_grid, preview_n=n_grid))


# ---- the closed-form reference -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Beam:
    """Closed-form Gaussian on one plane: ``F(x, y) = a_x·a_y·exp(−i·k0·n/2·(x²/q_x + y²/q_y))``, physical q = n·Q.

    D18: ``q = (s − s_waist) + i·zR``, ``zR = π·w0²·n/λ0``. A free gap of length d takes ``q`` to ``q + d`` and the axis
    amplitude to ``a·√(q/(q + d))`` per axis, which is the Collins integral's ``1/(A + B/q)``. So ``arg(a_x·a_y)`` is
    the ABCD Gouy phase, ``+atan(z/zR)`` from a waist, carried through a focus without any unwrapping.
    """

    qx: complex
    qy: complex
    ax: complex
    ay: complex
    wl_um: float
    n: float = 1.0

    @classmethod
    def from_waist(
        cls, w0_mm: float | tuple[float, float], z_mm: float | tuple[float, float], wl_um: float, n: float = 1.0
    ) -> Beam:
        """Amplitude 1 and phase 0 on the axis at the waist; ``z`` is the plane's distance past the waist per axis."""
        w0x, w0y = w0_mm if isinstance(w0_mm, tuple) else (w0_mm, w0_mm)
        zx, zy = z_mm if isinstance(z_mm, tuple) else (z_mm, z_mm)
        zrx, zry = (math.pi * w * w * n / (wl_um * 1e-3) for w in (w0x, w0y))
        qx, qy = complex(zx, zrx), complex(zy, zry)
        return cls(qx, qy, np.sqrt(1j * zrx / qx), np.sqrt(1j * zry / qy), wl_um, n)

    def free(self, d_mm: float) -> Beam:
        qx, qy = self.qx + d_mm, self.qy + d_mm
        return dataclasses.replace(
            self, qx=qx, qy=qy, ax=self.ax * np.sqrt(self.qx / qx), ay=self.ay * np.sqrt(self.qy / qy)
        )

    def thin(self, f_mm: float) -> Beam:
        """Ideal thin lens in air, transmission ``exp(+i·k0·r²/(2f))``: ``1/q′ = 1/q − 1/f``, axis value unchanged."""
        return dataclasses.replace(self, qx=1.0 / (1.0 / self.qx - 1.0 / f_mm), qy=1.0 / (1.0 / self.qy - 1.0 / f_mm))

    def through(self, m: NDArray[np.float64], n_out: float) -> Beam:
        """Reduced ABCD ``m``, ``[x, n·u]``, ``Q = q/n``: ``Q′ = (AQ + B)/(CQ + D)``, ``a′ = a·√(1/(A + B/Q))``."""
        (a, b), (c, d) = m

        def one(q: complex, amp: complex) -> tuple[complex, complex]:
            big_q = q / self.n
            return n_out * (a * big_q + b) / (c * big_q + d), amp * np.sqrt(1.0 / (a + b / big_q))

        qx, ax = one(self.qx, self.ax)
        qy, ay = one(self.qy, self.ay)
        return dataclasses.replace(self, qx=qx, qy=qy, ax=ax, ay=ay, n=n_out)

    @property
    def axis(self) -> complex:
        return complex(self.ax * self.ay)

    @property
    def pilot_q(self) -> NDArray[np.complex128]:
        return np.diag([self.qx / self.n, self.qy / self.n]).astype(np.complex128)

    def radii(self) -> tuple[float, float]:
        """1/e² radii: ``w² = −λ0/(π·Im(n/q))``."""
        wl = self.wl_um * 1e-3
        return tuple(math.sqrt(-wl / (math.pi * (self.n / q).imag)) for q in (self.qx, self.qy))  # type: ignore[return-value]

    def at(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.complex128]:
        k = 2.0 * math.pi * self.n / (self.wl_um * 1e-3)
        return self.axis * np.exp(-0.5j * k * (x * x / self.qx + y * y / self.qy))


def beam_field(
    beam: Beam, s_mm: float, n_grid: int, frame: Frame = IDENTITY_FRAME, pitch: tuple[float, float] | None = None
) -> tuple[Field, PilotState]:
    """``beam`` as a field on its own plane, sampled as the pipeline samples a laser plane: window ±3·w, ``plane``
    inside the Rayleigh range, else ``sphere_quad`` about the pilot. The input the plan asks for, Gouy phase kept."""
    pilot = PilotState(beam.pilot_q, s_mm, beam.n, beam.wl_um, frame)
    if pitch is None:
        d = 2.0 * GAUSS_WINDOW_W * max(beam.radii()) / n_grid
        pitch = (d, d)
    dx, dy = pitch
    x = ((np.arange(n_grid) - n_grid // 2) * dx)[None, :]
    y = ((np.arange(n_grid) - n_grid // 2) * dy)[:, None]
    u = beam.at(x, y)
    if is_in(pilot):
        rep, ref_q = "plane", None
    else:
        rep, ref_q = "sphere_quad", np.asarray(pilot.Q)
        c = np.linalg.inv(ref_q).real
        u = u * np.exp(0.5j * pilot.k0_per_mm * (c[0, 0] * x * x + c[1, 1] * y * y))
    field = Field(u.astype(FIELD_DTYPE), dx, dy, beam.wl_um, beam.n, s_mm, rep, ref_q, None, frame)  # type: ignore[arg-type]
    return field, pilot


# ---- reading a field -----------------------------------------------------------------------------------------------


def ref_phase(field: Field, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    """``φ_ref`` from the contract's ``Field`` docstring, in float64 (written here, not taken from pop4)."""
    rep = field.representation
    if rep == "plane":
        return np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)))
    if rep == "sphere_quad":
        c = np.linalg.inv(np.asarray(field.ref_Q)).real
        return -0.5 * field.k0_per_mm * (c[0, 0] * x * x + (c[0, 1] + c[1, 0]) * x * y + c[1, 1] * y * y)
    if rep == "sphere_exact":
        return sphere_exact_phase(x, y, field.ref_R, field.k0_per_mm, field.n)
    raise ValueError(f"no spatial reference phase for {rep!r}")


def window_half(field: Field) -> tuple[float, float]:
    ny, nx = field.u.shape
    return (nx // 2 - 1) * field.dx, (ny // 2 - 1) * field.dy


def sample_full_field(field: Field, xq: NDArray[np.float64], yq: NDArray[np.float64]) -> NDArray[np.complex128]:
    """``u·exp(i·φ_ref)`` at the grid ``yq × xq``: the trigonometric interpolant of ``u`` on the field's own grid, then
    the reference phase of its representation. A target outside the field's window raises instead of wrapping around."""
    u = np.asarray(field.u, np.complex128)
    ny, nx = u.shape
    hx, hy = window_half(field)
    if np.max(np.abs(xq)) > hx * (1.0 + 1e-12) or np.max(np.abs(yq)) > hy * (1.0 + 1e-12):
        raise ValueError(
            f"target ±({np.max(np.abs(xq)):.4g}, {np.max(np.abs(yq)):.4g}) mm lies outside the field window "
            f"±({hx:.4g}, {hy:.4g}) mm"
        )
    spec = scipy.fft.fft2(np.fft.ifftshift(u)) / (nx * ny)
    ex = np.exp(2j * np.pi * np.outer(np.fft.fftfreq(nx, field.dx), xq))
    ey = np.exp(2j * np.pi * np.outer(yq, np.fft.fftfreq(ny, field.dy)))
    v = ey @ spec @ ex
    xg, yg = np.meshgrid(xq, yq)
    return v * np.exp(1j * ref_phase(field, xg, yg))


def axis_value(field: Field) -> complex:
    """û: the envelope at the chief-ray pixel, where ``φ_ref`` = 0 in every representation."""
    ny, nx = field.u.shape
    return complex(field.u[ny // 2, nx // 2])


@dataclass(frozen=True)
class PhaseDiff:
    piston: float
    rms: float
    rel_l2: float  # complex, after the piston: |F·exp(−i·piston) − G| / |G|

    def to_dict(self) -> dict[str, float]:
        return dataclasses.asdict(self)


def compare(
    f: NDArray[np.complex128],
    g: NDArray[np.complex128],
    floor: float = COMPARE_FLOOR,
    area: NDArray[np.float64] | None = None,
) -> PhaseDiff:
    """Piston and RMS of ``f`` against ``g`` on one target (module docstring). ``area`` weighs the points of a line."""
    a = np.ones(g.shape) if area is None else area
    piston = float(np.angle(np.sum(a * np.conj(g) * f)))
    aligned = f * np.exp(-1j * piston)
    weight = np.abs(g) ** 2
    lit = weight >= floor * float(weight.max())
    res = np.angle(aligned[lit] * np.conj(g[lit]))
    w = (a * weight)[lit]
    rms = math.sqrt(float(np.sum(w * res * res)) / float(np.sum(w)))
    rel = math.sqrt(float(np.sum(a * np.abs(aligned - g) ** 2)) / float(np.sum(a * weight)))
    return PhaseDiff(piston, rms, rel)


def target_grid(half: tuple[float, float], points: int = TARGET_POINTS) -> tuple[NDArray, NDArray]:
    return np.linspace(-half[0], half[0], points), np.linspace(-half[1], half[1], points)


# ---- references without a propagator -------------------------------------------------------------------------------


def rayleigh_sommerfeld(
    field: Field, d_mm: float, xq: NDArray[np.float64], yq: NDArray[np.float64], *, lit_rel: float = 1e-6
) -> NDArray[np.complex128]:
    """First Rayleigh-Sommerfeld integral from ``field`` to the plane ``d_mm`` downstream, carrier ``exp(−i·k·d)``
    removed: ``U(P) = (1/2π) ∬ F·(d/ρ)·(i·k + 1/ρ)·exp(−i·k·(ρ − d))/ρ dA``, direct quadrature on the field's own grid
    over ``|u| > lit_rel·max``. This is the kernel ASM's ``exp(−i·k_z·d)`` transforms to, with no FFT, no window and no
    route. The quadrature needs the integrand sampled: :func:`rs_step` says how well."""
    ny, nx = field.u.shape
    xg, yg = np.meshgrid((np.arange(nx) - nx // 2) * field.dx, (np.arange(ny) - ny // 2) * field.dy)
    u = np.asarray(field.u, np.complex128)
    keep = np.abs(u) > lit_rel * float(np.abs(u).max())
    xs, ys = xg[keep], yg[keep]
    source = u[keep] * np.exp(1j * ref_phase(field, xs, ys))
    k = field.k0_per_mm * field.n
    area = field.dx * field.dy / (2.0 * math.pi)
    out = np.empty((yq.size, xq.size), np.complex128)
    for j, yp in enumerate(yq):
        for i, xp in enumerate(xq):
            r2 = (xs - xp) ** 2 + (ys - yp) ** 2
            rho = np.sqrt(r2 + d_mm * d_mm)
            excess = r2 / (rho + abs(d_mm))  # ρ − |d| without cancellation
            kernel = (abs(d_mm) / rho) * (1j * k + 1.0 / rho) * np.exp(-1j * k * excess) / rho
            out[j, i] = area * np.sum(source * kernel)
    return out


def rs_step(field: Field, d_mm: float) -> float:
    """Largest phase step (rad per source pixel) of the Rayleigh-Sommerfeld integrand toward the axis point, over the
    pixels above 1e-2 of the peak: the quadrature's sampling check. π means aliased."""
    ny, nx = field.u.shape
    x = ((np.arange(nx) - nx // 2) * field.dx)[None, :]
    y = ((np.arange(ny) - ny // 2) * field.dy)[:, None]
    r2 = x * x + y * y
    excess = r2 / (np.sqrt(r2 + d_mm * d_mm) + abs(d_mm))
    k = field.k0_per_mm * field.n
    g = np.asarray(field.u, np.complex128) * np.exp(1j * (ref_phase(field, x, y) - k * excess))
    amp = np.abs(g)
    lit = amp > 1e-2 * float(amp.max())
    worst = 0.0
    for axis in (0, 1):
        both = np.delete(lit, 0, axis=axis) & np.delete(lit, -1, axis=axis)
        step = np.angle(np.delete(g, 0, axis=axis) * np.conj(np.delete(g, -1, axis=axis)))
        if both.any():
            worst = max(worst, float(np.abs(step[both]).max()))
    return worst


def exact_line(
    a_mm: float,
    radius_mm: float,
    d_mm: float,
    wl_um: float,
    rs: NDArray[np.float64],
    *,
    amp_of: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
    parabolic: bool = False,
) -> NDArray[np.complex128]:
    """First Rayleigh-Sommerfeld integral at the points ``(r, 0, d)`` from a true disc of radius ``a_mm`` (no pixels)
    with amplitude 1 or ``amp_of(ρ)``, on a sphere converging to ``radius_mm`` (or a parabola of that focal length,
    the ideal lens's phase), by Gauss-Legendre in ρ up to the hard edge and the midpoint rule in ψ, with as many nodes
    as the phase asks for. The truth of the hard-disc map; it uses nothing of the code under test."""
    k = 2.0 * math.pi / (wl_um * 1e-3)
    out = np.empty(rs.size, np.complex128)
    for i, r in enumerate(rs):
        lateral = k * r * a_mm / d_mm
        defocus = k * a_mm * a_mm * abs(1.0 / radius_mm - 1.0 / d_mm) / 2.0
        quartic = k * a_mm**4 / (8.0 * radius_mm**3) if parabolic else 0.0
        n_rho = max(800, int(2.0 * (lateral + defocus + quartic)))
        n_psi = max(64, int(3.0 * lateral))
        nodes, weights = np.polynomial.legendre.leggauss(n_rho)
        rho = 0.5 * a_mm * (nodes + 1.0)
        w_rho = 0.5 * a_mm * weights * rho
        rho2 = rho * rho
        if parabolic:
            phase = k * rho2 / (2.0 * radius_mm)
        else:
            phase = k * rho2 / (np.sqrt(rho2 + radius_mm * radius_mm) + radius_mm)
        amp = np.ones_like(rho) if amp_of is None else amp_of(rho)
        source = amp * np.exp(1j * phase) * w_rho
        cos_psi = np.cos((np.arange(n_psi) + 0.5) * 2.0 * math.pi / n_psi)
        total = 0.0j
        for start in range(0, n_rho, 256):  # blocks: a far point has millions of nodes
            block = slice(start, start + 256)
            r2 = rho2[block, None] + r * r - 2.0 * r * rho[block, None] * cos_psi[None, :]
            big_d = np.sqrt(r2 + d_mm * d_mm)
            kernel = (d_mm / big_d) * (1j * k + 1.0 / big_d) * np.exp(-1j * k * r2 / (big_d + d_mm)) / big_d
            total += np.sum(source[block, None] * kernel)
        out[i] = total / n_psi
    return out


def line_compare(
    field: Field, rs: NDArray[np.float64], truth: NDArray[np.complex128]
) -> tuple[PhaseDiff, NDArray[np.bool_]]:
    """``field`` against :func:`exact_line` values on the x axis, each point weighted by its annulus; the points outside
    the field's window are left out and the mask says which were kept."""
    keep = rs <= window_half(field)[0]
    f = sample_full_field(field, rs[keep], np.array([0.0]))[0]
    return compare(f, truth[keep], area=rs[keep] + 1e-9), keep


def ray_axis_value(
    system: LensSystem,
    k_exit: int,
    wl_um: float,
    s_mm: float,
    a_mm: float,
    w_mm: float | None = None,
    nodes: int = 2000,
) -> tuple[complex, dict[str, Any]]:
    """The Rayleigh-Sommerfeld axis value at ``s_mm`` behind a collimated beam through a lens with a flat exit surface
    ``k_exit``, from traced rays alone: each annulus enters with the phase ``−k0·(OPL − OPL_chief)`` and the amplitude
    ``a(h)·√(dA_in/dA_out)`` a ray map gives (a2's own definition), no FFT and no wave code. Its argument is the ABCD
    Gouy phase plus the lens's aberration piston, which ABCD does not know.

    A ray an aperture of the system blocks carries no light here, as it carries none in the wave field, which the same
    aperture cuts. Returned with the value, so that it is on record: ``blocked_area_fraction`` of the fan,
    ``last_ray_mm`` where it stops, ``blocked_at_surfaces``. Any other failure raises: the reference would not know what
    it means."""

    def rays(h: NDArray[np.float64]) -> Any:
        pos = np.stack((np.zeros_like(h), h, np.full_like(h, -1.0)), axis=1)
        direction = np.tile(np.array([0.0, 0.0, 1.0]), (h.size, 1))
        return trace(system, RayBundle(pos=pos, dir=direction, wl_um=wl_um), GLASS)

    x, weights = np.polynomial.legendre.leggauss(nodes)
    h_all = 0.5 * a_mm * (x + 1.0)
    dh_all = 0.5 * a_mm * weights
    fan = rays(h_all)
    blocked = ~fan.valid
    reasons = {RayFailure(int(code)) for code in fan.fail_reason[blocked]}
    if reasons - {RayFailure.VIGNETTED}:
        raise ValueError(f"a ray of the fan failed: {sorted(r.name for r in reasons)}")
    h, dh = h_all[fan.valid], dh_all[fan.valid]
    p, opl = fan.pos[k_exit][fan.valid], fan.opl[k_exit][fan.valid]
    inner = rays(h * (1.0 - 1e-6))  # inward: the marginal ray can be the last one the exit aperture passes
    chief = rays(np.array([1e-9]))
    if not (bool(np.all(inner.valid)) and bool(np.all(chief.valid))):
        raise ValueError("a ray inside the fan's unblocked part failed")
    h_out = p[:, 1]
    jac = (h_out - inner.pos[k_exit][:, 1]) / (1e-6 * h)
    d = s_mm - float(p[0, 2])
    k = 2.0 * math.pi / (wl_um * 1e-3)
    rho = np.sqrt(h_out * h_out + d * d)
    excess = h_out * h_out / (rho + d)
    amp = np.ones_like(h) if w_mm is None else np.exp(-h * h / (w_mm * w_mm))
    phase = -k * (opl - float(chief.opl[k_exit][0]) + excess)
    kernel = (d / rho) * (1j * k + 1.0 / rho) / rho
    value = complex(np.sum(amp * np.sqrt(np.abs(h * h_out * jac)) * np.exp(1j * phase) * kernel * dh))
    return value, {
        "a_mm": a_mm,
        "blocked_area_fraction": float(np.sum((h_all * dh_all)[blocked]) / np.sum(h_all * dh_all)),
        "last_ray_mm": float(h.max()),
        "blocked_at_surfaces": sorted({int(k_s) for k_s in fan.fail_surface[blocked]}),
    }


# ---- walking a segment ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Hop:
    legs: tuple[str, ...]
    case: str | None
    warnings: tuple[str, ...]
    energy_ratio: float
    representation: str
    n: int
    dx: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def walk(
    field: Field, pilot: PilotState, length: float, hops: int, medium: Medium, prop: Callable[..., Any]
) -> tuple[Field, PilotState, list[Hop]]:
    """The segment in ``hops`` equal hops of ``prop`` (each hop routed afresh), and what each hop did."""
    done: list[Hop] = []
    d = length / hops
    for _ in range(hops):
        record: list = []
        call = dataclasses.replace(prop, record=record) if isinstance(prop, Pop4) else prop
        res = call(field, pilot, d, medium)
        field, pilot = res.field, res.pilot
        done.append(
            Hop(
                tuple(row[0] for row in record) or (type(prop).__name__,),
                res.pop_case,
                tuple(sorted({code for code, _ in res.warnings})),
                float(res.diagnostics.get("energy_ratio", math.nan)),
                field.representation,
                field.u.shape[1],
                field.dx,
            )
        )
    return field, pilot, done


def legs_text(hops: Sequence[Hop]) -> str:
    """``fresnel|concentric``: the legs of one hop joined by ``+``, the hops by ``|``."""
    return "|".join("+".join(h.legs) for h in hops)


@contextlib.contextmanager
def planted_piston(cls: type, phase_rad: float) -> Iterator[None]:
    """A defect for the negative controls: every call of the propagator class ``cls`` multiplies its output by
    ``exp(i·phase_rad)``. The FFT-layer caches are emptied on both sides: a cached ASM leg would hide or keep it."""
    original = cls.__call__
    factor = np.complex64(np.exp(1j * phase_rad))

    def patched(self: Any, *args: Any, **kwargs: Any) -> Any:
        res = original(self, *args, **kwargs)
        return dataclasses.replace(res, field=dataclasses.replace(res.field, u=res.field.u * factor))

    wfft.clear_caches()
    cls.__call__ = patched  # type: ignore[method-assign]
    try:
        yield
    finally:
        cls.__call__ = original  # type: ignore[method-assign]
        wfft.clear_caches()


# ---- systems -------------------------------------------------------------------------------------------------------


GLASS = default_glass_provider()


def dummy_gap_system(s_image_mm: float, wl_um: float) -> LensSystem:
    """No optical surface: the pipeline's one gap from the source plane to the image surface at ``s_image_mm``."""
    return build_system(
        [make_surface(0, thickness=0.0), make_surface(1, thickness=s_image_mm, is_stop=True), make_surface(2)],
        wavelengths_um=(wl_um,),
    )


def paraxial_system(f_mm: float, after_mm: float, wl_um: float) -> LensSystem:
    return build_system(
        [make_surface(0, thickness=0.0), paraxial_surface(1, f_mm, after_mm, is_stop=True), make_surface(2)],
        wavelengths_um=(wl_um,),
    )


def input_on_plane(plane: InputPlane, beam: Beam, factor: complex = 1.0) -> tuple[Field, PilotState]:
    """``beam`` on a pipeline's input plane and grid, as ``WavePipeline(input_field=...)`` asks (plan line 233)."""
    if plane.shape[0] != plane.shape[1]:
        raise ValueError(f"square input planes only, got {plane.shape}")
    field, pilot = beam_field(beam, plane.s_mm, plane.shape[0], plane.frame, (plane.dx_mm, plane.dy_mm))
    if factor != 1.0:
        field = dataclasses.replace(field, u=(field.u * np.complex64(factor)).astype(FIELD_DTYPE))
    return field, pilot


def laser_cache(
    system: LensSystem,
    w0_mm: float,
    waist_s_mm: float,
    wl_um: float,
    n_grid: int,
    *,
    s_end_mm: float | None = None,
    factor: complex = 1.0,
) -> tuple[Any, Beam]:
    """A pipeline cache built through ``input_field`` with the Gouy phase kept, and the beam on its input plane."""
    source = LaserSource(wl_um, (w0_mm, w0_mm), waist_s_mm, (1.0, 1.0))
    grid = GridSpec(n=n_grid, preview_n=n_grid)
    plane = WavePipeline(system, GLASS, source, grid).input_plane()
    beam = Beam.from_waist(w0_mm, plane.s_mm - waist_s_mm, wl_um, plane.n)
    pipe = WavePipeline(system, GLASS, source, grid, input_field=input_on_plane(plane, beam, factor), s_end_mm=s_end_mm)
    return pipe.build_cache(), beam


def load_lens(name: str) -> LensSystem:
    res = load_zmx(common.zmx_path(name), glass=GLASS)
    if not res.ok:
        raise ValueError(f"{name}: {res.message}")
    return res.system


def lens_matrix(system: LensSystem, wl_um: float, k_last: int) -> NDArray[np.float64]:
    """Reduced paraxial ABCD from the first vertex plane to the exit vertex plane of surface ``k_last``: written here
    from curvature, thickness and index (EVENASPH's r² term counts as curvature), not from ``paraxial/parabasal``."""
    media = GLASS.indices(system, wl_um)
    m = np.eye(2)
    for k in range(1, k_last + 1):
        s = system.surfaces[k]
        curv = s.curv + 2.0 * dict(s.parm).get(1, 0.0) if s.kind == "EVENASPH" else s.curv
        m = np.array([[1.0, 0.0], [-(float(media[k]) - float(media[k - 1])) * curv, 1.0]]) @ m
        if k < k_last:
            m = np.array([[1.0, s.thickness / float(media[k])], [0.0, 1.0]]) @ m
    return m


def image_s(system: LensSystem) -> float:
    return float(sum(abs(s.thickness) for s in system.surfaces[1:-1]))


def sphere_field(
    amp: NDArray[np.complex64], dx: float, radius_mm: float, wl_um: float, w_pilot_mm: float
) -> tuple[Field, PilotState]:
    """``amp`` on an exact sphere converging ``radius_mm`` downstream (a2 output form); pilot width ``w_pilot_mm``."""
    field = Field(amp, dx, dx, wl_um, 1.0, 0.0, "sphere_exact", None, (-radius_mm, -radius_mm), IDENTITY_FRAME)
    q_inv = 1.0 / -radius_mm - 1j * (wl_um * 1e-3) / (math.pi * w_pilot_mm * w_pilot_mm)
    return field, PilotState(np.diag([1.0 / q_inv, 1.0 / q_inv]), 0.0, 1.0, wl_um, IDENTITY_FRAME)


def disc_on_sphere(a_mm: float, radius_mm: float, wl_um: float, n_grid: int) -> tuple[Field, PilotState]:
    """A hard disc filling 80 % of the grid, with the pilot the pipeline gives one: w = a (D4σ/2 of a disc)."""
    dx = 2.0 * a_mm / (0.8 * n_grid)
    return sphere_field(_disc(a_mm, (n_grid, n_grid), dx, dx), dx, radius_mm, wl_um, a_mm)


def gauss_on_sphere(
    w_mm: float, radius_mm: float, wl_um: float, n_grid: int, clip_over_w: float | None = None
) -> tuple[Field, PilotState]:
    """A Gaussian of radius ``w_mm`` on an exact sphere, its pilot the Gaussian's, optionally cut by a hard edge at
    ``clip_over_w``·w, as an iris cuts a beam (the pilot does not change at an aperture)."""
    half = GAUSS_WINDOW_W * w_mm if clip_over_w is None else max(1.25 * clip_over_w, GAUSS_WINDOW_W) * w_mm
    dx = 2.0 * half / n_grid
    c = (np.arange(n_grid) - n_grid // 2) * dx
    x, y = np.meshgrid(c, c)
    u = np.exp(-(x * x + y * y) / (w_mm * w_mm)).astype(FIELD_DTYPE)
    if clip_over_w is not None:
        u = (u * _disc(clip_over_w * w_mm, (n_grid, n_grid), dx, dx)).astype(FIELD_DTYPE)
    return sphere_field(u, dx, radius_mm, wl_um, w_mm)


def cone_taper(rho: NDArray[np.float64], a_mm: float) -> NDArray[np.float64]:
    """The raised-cosine roll-off of ``led_section.point_field``: 1 up to ``a``, 0 from ``(1 + CONE_TAPER)·a``."""
    t = (rho - a_mm) / (CONE_TAPER * a_mm)
    return np.where(t <= 0.0, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip(t, 0.0, 1.0))))


def soft_cone_on_sphere(a_mm: float, radius_mm: float, wl_um: float, n_grid: int) -> tuple[Field, PilotState]:
    """An LED cone as ``point_field`` makes it: flat to ``a`` with a soft edge, window 1.25·a·(1 + taper), and the
    pilot of the D4σ/2 width of ``|u|²``."""
    dx = 2.0 * 1.25 * (1.0 + CONE_TAPER) * a_mm / n_grid
    c = (np.arange(n_grid) - n_grid // 2) * dx
    x, y = np.meshgrid(c, c)
    u = cone_taper(np.hypot(x, y), a_mm)
    w2 = 2.0 * float(np.sum(u * u * (x * x + y * y))) / float(np.sum(u * u))
    return sphere_field(u.astype(FIELD_DTYPE), dx, radius_mm, wl_um, math.sqrt(w2))


def support_na(field: Field, radius_mm: float) -> float:
    ny, nx = field.u.shape
    amp = np.abs(field.u)
    iy, ix = np.nonzero(amp > 1e-4 * float(amp.max()))
    r = float(np.sqrt((((ix - nx // 2) * field.dx) ** 2 + ((iy - ny // 2) * field.dy) ** 2).max()))
    return r / math.hypot(r, radius_mm)


# ---- one segment, all readings -------------------------------------------------------------------------------------


@dataclass
class Segment:
    """One free segment and the references it has. ``others`` are the same plane reached another way."""

    field: Field
    pilot: PilotState
    length: float
    medium: Medium
    prop: Callable[..., Any]
    half: tuple[float, float]
    beam_start: Beam | None = None
    beam_end: Beam | None = None
    rs_points: int = 0
    others: dict[str, Field] = dataclasses.field(default_factory=dict)
    ray_axis: complex | None = None  # the axis value from rays alone, relative to the start plane's axis value


def diff_dict(f: NDArray[np.complex128], g: NDArray[np.complex128]) -> dict[str, float]:
    return compare(f, g).to_dict()


def measure(seg: Segment, splits: Sequence[int] = SPLITS) -> dict[str, Any]:
    """Walk ``seg`` in each hop count and read every field against every reference it has, on the same plane."""
    walked = {k: walk(seg.field, seg.pilot, seg.length, k, seg.medium, seg.prop) for k in splits}
    ends = [w[0] for w in walked.values()] + list(seg.others.values())
    half = (
        min([seg.half[0], *(window_half(f)[0] for f in ends)]),
        min([seg.half[1], *(window_half(f)[1] for f in ends)]),
    )
    xq, yq = target_grid(half)
    xg, yg = np.meshgrid(xq, yq)
    full = {k: sample_full_field(w[0], xq, yq) for k, w in walked.items()}
    first = min(splits)
    closed = seg.beam_end.at(xg, yg) if seg.beam_end is not None else None
    rs = {}
    if seg.rs_points:
        xr, yr = target_grid(half, seg.rs_points)
        step = rs_step(seg.field, seg.length)
        truth = rayleigh_sommerfeld(seg.field, seg.length, xr, yr)
        c = seg.rs_points // 2
        rs = {
            "points": seg.rs_points,
            "step_rad_per_px": step,
            "valid": step <= RS_STEP_OK_RAD,
            "axis_rad": arg(truth[c, c]),
        }

    def read(field: Field, sampled: NDArray[np.complex128]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        u0 = axis_value(field)
        if closed is not None:
            out["vs_beam"] = diff_dict(sampled, closed)
            out["vs_beam"]["axis"] = wrap(arg(u0) - arg(seg.beam_end.axis))
        if seg.rs_points:
            out["vs_rs"] = diff_dict(sample_full_field(field, xr, yr), truth)
            out["vs_rs"]["axis"] = wrap(arg(u0) - arg(truth[c, c]))
        if seg.ray_axis is not None:
            out["vs_ray_axis"] = wrap(arg(u0) - arg(seg.ray_axis))
        return out

    record: dict[str, Any] = {"half_mm": half, "length_mm": seg.length, "wl_um": seg.field.wl0_um}
    if seg.beam_end is not None and seg.beam_start is not None:
        record["gouy_rad"] = arg(seg.beam_end.axis / seg.beam_start.axis)
    if rs:
        record["rs"] = rs
    record["splits"] = {}
    for k, (field, _, hops) in walked.items():
        row = {
            "legs": legs_text(hops),
            "warnings": sorted({c for h in hops for c in h.warnings}),
            "energy_ratio": float(np.prod([h.energy_ratio for h in hops])),
            "rep": field.representation,
            "n": field.u.shape[1],
            "dx_mm": field.dx,
            "axis_rad": arg(axis_value(field)),
            **read(field, full[k]),
        }
        if k != first:
            row["closure"] = diff_dict(full[k], full[first])
            row["closure"]["axis"] = wrap(arg(axis_value(field)) - arg(axis_value(walked[first][0])))
        record["splits"][str(k)] = row
    record["others"] = {}
    for name, field in seg.others.items():
        sampled = sample_full_field(field, xq, yq)
        record["others"][name] = {
            "vs_one_hop": diff_dict(sampled, full[first]),
            "rep": field.representation,
            "n": field.u.shape[1],
            **read(field, sampled),
        }
    return record


# ---- the segments --------------------------------------------------------------------------------------------------


def free_segment(
    w0: float | tuple[float, float],
    z0: float | tuple[float, float],
    length: float,
    n_grid: int,
    *,
    wl_um: float = WL_HENE_UM,
    prop: Callable[..., Any] | None = None,
    rs_points: int = 0,
    pipeline: bool = False,
) -> Segment:
    """A Gaussian in free space, from ``z0`` past its waist over ``length``, by pop4 or ``prop``. ``pipeline`` adds the
    same plane through ``WavePipeline(input_field=...)``'s one gap (a start at or before the waist only: a laser's input
    plane is never past its waist)."""
    start = Beam.from_waist(w0, z0, wl_um)
    end = start.free(length)
    field, pilot = beam_field(start, 0.0, n_grid)
    others: dict[str, Field] = {}
    if pipeline:
        if not isinstance(w0, float) or not isinstance(z0, float) or z0 > 0.0:
            raise ValueError("the pipeline check takes a stigmatic beam from a start at or before its waist")
        s0 = -10.0
        system = dummy_gap_system(s0 + length, wl_um)
        cache, _ = laser_cache(system, w0, s0 - z0, wl_um, n_grid)
        others["at"] = cache.at(s0 + length)
    rx, ry = end.radii()
    return Segment(
        field, pilot, length, AIR, prop or pop4_on(n_grid), (2.0 * rx, 2.0 * ry), start, end, rs_points, others
    )


def paraxial_segment(w0: float, f_mm: float, d_mm: float, n_grid: int, *, wl_um: float = WL_HENE_UM) -> Segment:
    """Behind an ideal lens at s = 0, waist at s = −10: the pipeline's own start field, pilot and route binding, so a
    hop is what the pipeline's segment would run. ``others["at"]`` is its ``at(s)``, whose anchor may differ."""
    cache, beam = laser_cache(paraxial_system(f_mm, d_mm + 50.0, wl_um), w0, -10.0, wl_um, n_grid)
    after = beam.free(10.0).thin(f_mm)
    end = after.free(d_mm)
    seg = cache.chain[-1]
    field, pilot = seg.start
    prop = dataclasses.replace(seg.prop, handoff=None, plan=None)
    rx, ry = end.radii()
    return Segment(
        field, pilot, d_mm, seg.medium, prop, (2.0 * rx, 2.0 * ry), after, end, others={"at": cache.at(d_mm)}
    )


_LENS_CACHES: dict[tuple, tuple[Any, Beam | None, LensSystem]] = {}


def lens_cache(
    name: str, wl_um: float, n_grid: int, *, enpd_mm: float | None = None, w_fill_mm: float | None = None
) -> tuple[Any, Beam | None, LensSystem]:
    """The lens's pipeline cache with room past its image surface; a plane wave filling ``enpd_mm`` or a Gaussian of
    radius ``w_fill_mm``, waist at s = −10. Kept: one build serves all planes of a case."""
    key = (name, wl_um, n_grid, enpd_mm, w_fill_mm)
    if key not in _LENS_CACHES:
        if len(_LENS_CACHES) >= 2:
            _LENS_CACHES.clear()
        system = load_lens(name)
        s_end = image_s(system) + 30.0
        if enpd_mm is not None:
            grid = GridSpec(n=n_grid, preview_n=n_grid)
            source = PlaneWaveSource(wl_um, enpd_mm)
            cache, beam = WavePipeline(system, GLASS, source, grid, s_end_mm=s_end).build_cache(), None
        else:
            cache, beam = laser_cache(system, w_fill_mm, -10.0, wl_um, n_grid, s_end_mm=s_end)
        _LENS_CACHES[key] = (cache, beam, system)
    return _LENS_CACHES[key]


def lens_segment(
    name: str,
    wl_um: float,
    n_grid: int,
    *,
    dz_mm: float | None = None,
    plane_s_mm: float | None = None,
    enpd_mm: float | None = None,
    w_fill_mm: float | None = None,
    rs_points: int = RS_POINTS,
    half_mm: float | None = None,
    k_exit: int = 2,
) -> tuple[Segment, dict[str, float]]:
    """From the lens's exit plane to the plane ``dz_mm`` past the reference centre (or at ``plane_s_mm``): the
    pipeline's own start field, pilot and route binding, ``others["at"]`` its ``at(s)``. The reference for the axis of
    a measured plane is :func:`ray_axis_value`, and ``literal_abcd`` in the facts is the plan's reference as written,
    the pilot's Gouy phase. Returns the segment and the plane's facts."""
    cache, beam, system = lens_cache(name, wl_um, n_grid, enpd_mm=enpd_mm, w_fill_mm=w_fill_mm)
    seg = cache.chain[-1]
    field, pilot = seg.start
    radius = -float(field.ref_R[0]) if field.representation == "sphere_exact" else waist_plane_s_mm(pilot) - seg.lo
    s_ref = seg.lo + radius
    plane = plane_s_mm if plane_s_mm is not None else s_ref + float(dz_mm)
    length = plane - seg.lo
    prop = dataclasses.replace(seg.prop, handoff=None, plan=None)
    m = lens_matrix(system, wl_um, k_exit)
    w_in = w_fill_mm if w_fill_mm is not None else 0.5 * float(enpd_mm)
    pilot_beam = Beam.from_waist(w_in, 0.0, wl_um).through(m, 1.0).free(length)
    end = beam.free(-cache.plane.s_mm).through(m, 1.0).free(length) if beam is not None else None
    start = beam.free(-cache.plane.s_mm).through(m, 1.0) if beam is not None else None
    na = support_na(field, radius)
    facts = {
        "s_ref_mm": s_ref,
        "radius_mm": radius,
        "na": na,
        "focal_depth_mm": field.wl0_mm / (2.0 * na * na),
        "pilot_zr_mm": pilot.zR_mm[0],
        "literal_abcd_axis_rad": arg(pilot_beam.axis),
        "n_start": field.u.shape[1],
        "dx_start_mm": field.dx,
    }
    half = half_mm if half_mm is not None else 3.0 * 0.61 * field.wl0_mm / na
    ray = None
    if rs_points and system.surfaces[k_exit].curv == 0.0 and name == "AL100200G.zmx":
        a = 0.5 * float(enpd_mm) if enpd_mm is not None else SUPPORT_OVER_W * float(w_fill_mm)
        ray, facts["ray_fan"] = ray_axis_value(system, k_exit, wl_um, plane, a, w_fill_mm)
    others = {"at": cache.at(plane)} if plane <= cache.s_range()[1] else {}
    return (
        Segment(field, pilot, length, seg.medium, prop, (half, half), start, end, rs_points, others, ray),
        facts,
    )


# ---- route changes -------------------------------------------------------------------------------------------------


@dataclass
class Evaluation:
    field: Field | None
    signature: str
    warnings: list[str]


def find_route_changes(
    evaluate: Callable[[float], Evaluation], xs: Sequence[float], half: Callable[[float], float]
) -> list[dict[str, Any]]:
    """Sweep ``x`` (a wavelength or a distance), bisect every change of the leg sequence to δx/x ≤ ``BISECT_REL``, and
    read what changed across it: ``axis`` the wrapped jump of arg û, ``piston``, ``rms`` of the field after it."""
    found: list[dict[str, Any]] = []
    stack = []
    points = [(float(x), evaluate(float(x))) for x in xs]
    for left, right in zip(points, points[1:], strict=False):
        if left[1].signature != right[1].signature:
            stack.append((left, right))
    while stack:
        (xa, ea), (xb, eb) = stack.pop()
        end = (xb, eb)
        while (xb - xa) / xa > BISECT_REL:
            xm = 0.5 * (xa + xb)
            em = evaluate(xm)
            if em.signature == ea.signature:
                xa, ea = xm, em
            else:
                xb, eb = xm, em
        if eb.signature != end[1].signature:  # a third sequence in this interval: the rest is searched too
            stack.append(((xb, eb), end))
        entry: dict[str, Any] = {
            "x": xa,
            "dx_rel": (xb - xa) / xa,
            "from": ea.signature,
            "to": eb.signature,
            "warnings_from": ea.warnings,
            "warnings_to": eb.warnings,
        }
        if ea.field is not None and eb.field is not None:
            h = min(half(xa), *window_half(ea.field), *window_half(eb.field))
            xq, yq = target_grid((h, h), 33)
            d = compare(sample_full_field(eb.field, xq, yq), sample_full_field(ea.field, xq, yq))
            entry.update(
                axis=wrap(arg(axis_value(eb.field)) - arg(axis_value(ea.field))),
                piston=d.piston,
                rms=d.rms,
                rel_l2=d.rel_l2,
                n=(ea.field.u.shape[1], eb.field.u.shape[1]),
                half_mm=h,
            )
        found.append(entry)
    found.sort(key=lambda row: row["x"])
    return found


def evaluation(field: Field, hops: Sequence[Hop]) -> Evaluation:
    return Evaluation(field, legs_text(hops), sorted({c for h in hops for c in h.warnings}))


def guarded(fn: Callable[[float], Evaluation]) -> Callable[[float], Evaluation]:
    """A sweep point that raises is a sequence of its own, recorded, not a crash."""

    def call(x: float) -> Evaluation:
        try:
            return fn(x)
        except ValueError as err:
            return Evaluation(None, f"ValueError: {str(err)[:60]}", [])

    return call


def sweep_free(w0: float, z0: float, length: float, n_grid: int = 256) -> tuple[Callable, Callable]:
    def fn(wl: float) -> Evaluation:
        field, pilot = beam_field(Beam.from_waist(w0, z0, wl), 0.0, n_grid)
        end, _, hops = walk(field, pilot, length, 1, AIR, pop4_on(n_grid))
        return evaluation(end, hops)

    return fn, lambda wl: 1.5 * Beam.from_waist(w0, z0 + length, wl).radii()[0]


def sweep_sphere(amp: str, size: float, radius: float, dz: float, n_grid: int) -> tuple[Callable, Callable]:
    """``amp``: "gauss" (size = w) or "disc" (size = a), on an exact sphere, to the plane ``dz`` past its centre."""

    def fn(wl: float) -> Evaluation:
        if amp == "gauss":
            field, pilot = gauss_on_sphere(size, radius, wl, n_grid)
        else:
            field, pilot = disc_on_sphere(size, radius, wl, n_grid)
        end, _, hops = walk(field, pilot, radius + dz, 1, AIR, pop4_on(n_grid))
        return evaluation(end, hops)

    if amp == "gauss":
        return fn, lambda wl: 2.0 * wl * 1e-3 * radius / (math.pi * size)
    return fn, lambda wl: 1.22 * wl * 1e-3 * radius / size


def sweep_paraxial(w0: float, f_mm: float, d_mm: float, n_grid: int = 256) -> tuple[Callable, Callable]:
    def fn(wl: float) -> Evaluation:
        seg = paraxial_segment(w0, f_mm, d_mm, n_grid, wl_um=wl)
        end, _, hops = walk(seg.field, seg.pilot, seg.length, 1, seg.medium, seg.prop)
        return evaluation(end, hops)

    def half(wl: float) -> float:
        return 1.5 * Beam.from_waist(w0, 10.0, wl).thin(f_mm).free(d_mm).radii()[0]

    return fn, half


def debye_boundary(a_in_mm: float) -> tuple[float, float]:
    """``(λ, s)``: where a beam of support radius ``a_in_mm`` on AL100200G has ``k·a⁴/(8·R³)`` = 0.5 rad on the exit
    plane (paraxial, from :func:`lens_matrix`), and the focus at that λ. The plane must be there: pop4 asks the
    criterion only of a segment that reaches the focal region, and dispersion moves the focus by 10 mm per µm."""
    lens = load_lens("AL100200G.zmx")
    wl = 0.6
    radius = 187.5
    for _ in range(8):
        m = lens_matrix(lens, wl, 2)
        radius = -float(m[0, 0] / m[1, 0])
        wl = 2.0 * math.pi * (a_in_mm * float(m[0, 0])) ** 4 / (4.0 * radius**3) * 1e3
    return wl, float(lens.surfaces[1].thickness) + radius


def sweep_lens(s_mm: float, n_grid: int, *, enpd_mm: float | None = None, w_fill_mm: float | None = None) -> tuple:
    """AL100200G at the fixed plane ``s_mm`` while λ moves: the Debye criterion crosses 0.5 rad on the way."""

    def fn(wl: float) -> Evaluation:
        seg, _ = lens_segment(
            "AL100200G.zmx", wl, n_grid, plane_s_mm=s_mm, enpd_mm=enpd_mm, w_fill_mm=w_fill_mm, rs_points=0
        )
        end, _, hops = walk(seg.field, seg.pilot, seg.length, 1, seg.medium, seg.prop)
        return evaluation(end, hops)

    a = 0.5 * enpd_mm if enpd_mm is not None else SUPPORT_OVER_W * w_fill_mm
    return fn, lambda wl: 1.5 * 1.22 * wl * 1e-3 * 187.5 / a


def sweep_plane_free(w0: float, wl: float, n_grid: int = 256) -> tuple[Callable, Callable]:
    """The same beam and λ, the plane moves: a route change along s."""

    def fn(length: float) -> Evaluation:
        field, pilot = beam_field(Beam.from_waist(w0, 0.0, wl), 0.0, n_grid)
        end, _, hops = walk(field, pilot, length, 1, AIR, pop4_on(n_grid))
        return evaluation(end, hops)

    return fn, lambda length: 1.5 * Beam.from_waist(w0, length, wl).radii()[0]


def sweep_plane_paraxial(w0: float, f_mm: float, n_grid: int = 256) -> tuple[Callable, Callable]:
    def fn(d_mm: float) -> Evaluation:
        seg = paraxial_segment(w0, f_mm, d_mm, n_grid)
        end, _, hops = walk(seg.field, seg.pilot, seg.length, 1, seg.medium, seg.prop)
        return evaluation(end, hops)

    def half(d_mm: float) -> float:
        return 1.5 * Beam.from_waist(w0, 10.0, WL_HENE_UM).thin(f_mm).free(d_mm).radii()[0]

    return fn, half


# ---- what runs -----------------------------------------------------------------------------------------------------


def gaussian_cases(grids: Sequence[int]) -> list[dict[str, Any]]:
    """Every Gaussian case: ``group`` plan (the plan's own numbers, ``route`` one of its four), plan+ (the same routes
    with a Gouy phase the limit can see, or the route the plan meant), ideal_split (an ideal lens's gap walked in hops,
    where the hops mix the exact transfer of its parabolic phase with the Fresnel focus it has by definition; no scene
    splits such a gap unless a mirror sits in the converging beam, and w⁴/f³ runs up to where it stops holding)."""
    cases: list[dict[str, Any]] = []

    def add(name: str, group: str, route: str, build: Callable[[int], Segment], sizes: Sequence[int] = grids) -> None:
        cases.append({"name": name, "group": group, "route": route, "build": build, "grids": tuple(sizes)})

    add("asm_w1_L10", "plan", "ASM", lambda n: free_segment(1.0, 0.0, 10.0, n, pipeline=True))
    add(
        "fresnel_w0.2_L100_forced",
        "plan",
        "Fresnel",
        lambda n: free_segment(0.2, 0.0, 100.0, n, prop=Fresnel1(pad=2, output="sphere_quad")),
    )
    add("concentric_f50_w1_d30", "plan", "concentric", lambda n: paraxial_segment(1.0, 50.0, 30.0, n))
    add("asm_w0.2_L100", "plan+", "ASM", lambda n: free_segment(0.2, 0.0, 100.0, n, pipeline=True))
    add("asm_w2_L100_F5", "plan+", "ASM", lambda n: free_segment(2.0, 0.0, 100.0, n))
    add("asm_through_waist", "plan+", "ASM", lambda n: free_segment(0.2, -150.0, 300.0, n, pipeline=True))
    add(
        "fresnel2_w0.2_L100_forced",
        "plan+",
        "Fresnel",
        lambda n: free_segment(0.2, 0.0, 100.0, n, prop=TwoStepFresnel()),
    )
    add("fresnel_plan_numbers_at_1.3um", "plan+", "Fresnel", lambda n: free_segment(0.2, 0.0, 100.0, n, wl_um=1.3))
    add("fresnel_in_out_L1000", "plan+", "Fresnel", lambda n: free_segment(0.2, 0.0, 1000.0, n, pipeline=True))
    add("fresnel_out_in_to_waist", "plan+", "Fresnel", lambda n: free_segment(0.2, -1000.0, 1000.0, n, pipeline=True))
    add("fresnel2_two_sided", "plan+", "Fresnel", lambda n: free_segment(0.2, -1000.0, 2000.0, n, pipeline=True))
    add("fresnel_w0.05_L500", "plan+", "Fresnel", lambda n: free_segment(0.05, 0.0, 500.0, n))
    add("concentric_one_side", "plan+", "concentric", lambda n: free_segment(0.05, 100.0, 200.0, n))
    add("concentric_f50_w0.2_d30", "plan+", "concentric", lambda n: paraxial_segment(0.2, 50.0, 30.0, n))
    add("concentric_f50_w2_d30", "plan+", "concentric", lambda n: paraxial_segment(2.0, 50.0, 30.0, n))
    add("focus_f100_w1_seed", "ideal_split", "concentric", lambda n: paraxial_segment(1.0, 100.0, 100.0, n))
    add("past_focus_f100_w1", "ideal_split", "concentric", lambda n: paraxial_segment(1.0, 100.0, 140.0, n))
    add("focus_f100_w2_E1g", "ideal_split", "concentric", lambda n: paraxial_segment(2.0, 100.0, 100.0, n))
    add("focus_f200_w4_SLI", "ideal_split", "concentric", lambda n: paraxial_segment(4.0, 200.0, 200.0, n))
    add("focus_f50_w1", "ideal_split", "concentric", lambda n: paraxial_segment(1.0, 50.0, 50.0, n))
    add("past_focus_f50_w1", "ideal_split", "concentric", lambda n: paraxial_segment(1.0, 50.0, 70.0, n))
    add(
        "astigmatic_pop4_beam",
        "plan+",
        "concentric",
        lambda n: free_segment((0.02007, 0.06347), (-50.0, -80.0), 150.0, n),
        (256, 512),
    )
    add("nonparaxial_w13.7um", "plan+", "Fresnel", lambda n: free_segment(0.0137, 0.0, 100.0, n, rs_points=RS_POINTS))
    add(
        "nonparaxial_w5um",
        "plan+",
        "concentric",
        lambda n: free_segment(0.005, 0.0, 100.0, n, rs_points=RS_POINTS),
    )
    add("stress_focus_f50_w1.5", "ideal_split", "concentric", lambda n: paraxial_segment(1.5, 50.0, 50.0, n))
    add("stress_focus_f50_w2_AC8", "ideal_split", "concentric", lambda n: paraxial_segment(2.0, 50.0, 50.0, n))
    add("stress_past_focus_f50_w2", "ideal_split", "concentric", lambda n: paraxial_segment(2.0, 50.0, 70.0, n))
    add("stress_focus_f100_w3", "ideal_split", "concentric", lambda n: paraxial_segment(3.0, 100.0, 100.0, n))
    return cases


def run_lens_gaussian(ckpt: Any, sizes: Sequence[int], quick: bool) -> list[dict[str, Any]]:
    """The Debye route with a Gaussian the lens holds whole (w = ENPD/6, support at ENPD/2): the ABCD Gouy phase holds
    here too, at every plane; then a narrow beam through the thick LA1131, where a2 maps the glass geometrically."""
    records: list[dict[str, Any]] = []
    w = ENPD_AL100200G_MM / 6.0
    zr = 0.033751  # the pilot's zR at 0.532 µm, for choosing the planes only
    for n_grid in sizes:
        for m in (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 3.0, -3.0, 30.0, -30.0)[: 3 if quick else None]:
            key = {"rev": REV, "case": "debye_gauss", "n": n_grid, "dz_over_zr": m}
            rec = ckpt.get(key)
            if rec is None:
                seg, facts = lens_segment(
                    "AL100200G.zmx", WL_AL100200G_UM, n_grid, dz_mm=m * zr, w_fill_mm=w, rs_points=RS_POINTS
                )
                seg.half = (2.0 * seg.beam_end.radii()[0],) * 2
                rec = ckpt.put(key, {**measure(seg), "facts": facts})
            records.append({"name": f"debye_gauss_dz{m:+g}zR", "group": "plan+", "route": "Debye", "n": n_grid, **rec})
    system = load_lens("LA1131.zmx")
    for w0 in (1.0, 0.5, 0.2, 0.1)[: 1 if quick else None]:
        key = {"rev": REV, "case": "la1131_a2", "w0": w0}
        rec = ckpt.get(key)
        if rec is None:
            n_grid = sizes[-1]
            cache, beam = laser_cache(system, w0, -10.0, WL_HENE_UM, n_grid, s_end_mm=image_s(system) + 30.0)
            seg = cache.chain[-1]
            field, pilot = seg.start
            m = lens_matrix(system, WL_HENE_UM, 2)
            start = beam.free(10.0).through(m, 1.0)
            rec = {
                "a2_axis_error_at_exit_rad": wrap(arg(axis_value(field)) - arg(start.axis)),
                "abcd_axis_at_exit_rad": arg(start.axis),
                "glass_B_reduced_mm": float(m[0, 1]),
                "s_exit_mm": seg.lo,
            }
            length = 10.0
            prop = dataclasses.replace(seg.prop, handoff=None, plan=None)
            end = start.free(length)
            segment = Segment(
                field,
                pilot,
                length,
                seg.medium,
                prop,
                (2.0 * end.radii()[0],) * 2,
                start,
                end,
                RS_POINTS,
                {"at": cache.at(seg.lo + length)},
            )
            rec = ckpt.put(key, {**rec, **measure(segment)})
        records.append({"name": f"a2_la1131_w{w0:g}", "group": "a2", "route": "a2", "w0_mm": w0, "n": sizes[-1], **rec})
    return records


def run_disc_plan(ckpt: Any, quick: bool) -> list[dict[str, Any]]:
    """The plan's Debye case exactly: AL100200G, plane wave filling ENPD 85. "Near the focus" is taken as AC-9 takes it:
    the focal depth λ/(2·sin²u′) and two of them to either side, fixed before any number was seen. At 0.532 µm (the
    lens's design wavelength, AC-9) and 0.6328 µm (the plan's other cases)."""
    records: list[dict[str, Any]] = []
    for wl, multiples in (
        (WL_AL100200G_UM, (0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0)),
        (WL_HENE_UM, (0.0, 1.0, -1.0)),
    )[: 1 if quick else None]:
        for m in multiples[: 2 if quick else None]:
            key = {"rev": REV, "case": "debye_disc_plan", "wl": wl, "m": m}
            rec = ckpt.get(key)
            if rec is None:
                _, facts = lens_segment("AL100200G.zmx", wl, 512, dz_mm=0.0, enpd_mm=ENPD_AL100200G_MM, rs_points=0)
                seg, facts = lens_segment(
                    "AL100200G.zmx",
                    wl,
                    512,
                    dz_mm=m * facts["focal_depth_mm"],
                    enpd_mm=ENPD_AL100200G_MM,
                    rs_points=RS_POINTS,
                )
                seg.half = (3.0 * 0.61 * wl * 1e-3 / facts["na"],) * 2
                rec = ckpt.put(key, {**measure(seg), "facts": facts})
            records.append(
                {
                    "name": f"debye_disc_{wl:g}um_dz{m:+g}fd",
                    "group": "plan",
                    "route": "Debye",
                    "wl_um": wl,
                    "dz_over_focal_depth": m,
                    "n": 512,
                    **rec,
                }
            )
    return records


def run_end_plane_check(ckpt: Any, quick: bool) -> list[dict[str, Any]]:
    """The hop from the lens exit is not a construction of this script: a pipeline whose range ends on that plane (the
    bridge's detector plane) returns it from ``at(s_end)``. Same grid and bits as the one-hop walk."""
    records = []
    for m in (1.0,) if quick else (1.0, 2.0):
        key = {"rev": REV, "case": "end_plane", "m": m}
        rec = ckpt.get(key)
        if rec is None:
            seg, facts = lens_segment(
                "AL100200G.zmx", WL_AL100200G_UM, 512, dz_mm=0.0, enpd_mm=ENPD_AL100200G_MM, rs_points=0
            )
            s_end = facts["s_ref_mm"] + m * facts["focal_depth_mm"]
            grid = GridSpec(n=512, preview_n=512)
            source = PlaneWaveSource(WL_AL100200G_UM, ENPD_AL100200G_MM)
            cache = WavePipeline(load_lens("AL100200G.zmx"), GLASS, source, grid, s_end_mm=s_end).build_cache()
            at_end = cache.at(s_end)
            hop, _ = lens_segment(
                "AL100200G.zmx", WL_AL100200G_UM, 512, plane_s_mm=s_end, enpd_mm=ENPD_AL100200G_MM, rs_points=0
            )
            end, _, hops = walk(hop.field, hop.pilot, hop.length, 1, hop.medium, hop.prop)
            same_grid = at_end.u.shape == end.u.shape and at_end.dx == end.dx
            hx = min(window_half(at_end)[0], window_half(end)[0], hop.half[0])
            xq, yq = target_grid((hx, hx), RS_POINTS)
            truth = rayleigh_sommerfeld(hop.field, hop.length, xq, yq)
            rec = ckpt.put(
                key,
                {
                    "legs": legs_text(hops),
                    "same_grid": same_grid,
                    "end_vs_one_hop": compare(
                        sample_full_field(at_end, xq, yq), sample_full_field(end, xq, yq)
                    ).to_dict(),
                    "end_vs_rs": compare(sample_full_field(at_end, xq, yq), truth).to_dict(),
                    "warnings": sorted({c for c, _ in cache.warnings_at(s_end)}),
                },
            )
        records.append({"dz_over_focal_depth": m, **rec})
    return records


def run_disc_map(ckpt: Any, quick: bool) -> list[dict[str, Any]]:
    """How far the hard-disc failure reaches, on the real lens against Rayleigh-Sommerfeld: past the plan's "near"."""
    records = []
    planes = (15.0, 30.0, 50.0, 100.0, 300.0, 1000.0)
    for dz_um in () if quick else tuple(s * p for p in planes for s in (1.0, -1.0)):
        key = {"rev": REV, "case": "disc_map", "dz_um": dz_um}
        rec = ckpt.get(key)
        if rec is None:
            seg, facts = lens_segment(
                "AL100200G.zmx",
                WL_AL100200G_UM,
                512,
                dz_mm=dz_um * 1e-3,
                enpd_mm=ENPD_AL100200G_MM,
                rs_points=RS_POINTS_MAP,
            )
            half = max(3.0 * 0.61 * WL_AL100200G_UM * 1e-3 / facts["na"], 1.2 * facts["na"] * abs(dz_um) * 1e-3)
            seg.half = (half, half)
            rec = ckpt.put(key, {**measure(seg, (1,)), "facts": facts})
        records.append({"name": f"disc_map_dz{dz_um:+g}um", "dz_um": dz_um, **rec})
    return records


TRUTH_CASES = (  # (name, a, R, λ, grid, dz in µm): a true hard disc on an exact sphere, no a2
    ("NA0.214_lens_numbers", 41.0568, 187.4957, 0.532, 1024,
     (0.0, 3.0, 6.0, 15.0, 50.0, 300.0, 1000.0, -6.0, -50.0, -300.0, -1000.0)),
    ("NA0.05", 5.0, 100.0, 0.5876, 512, (0.0, 50.0, 100.0, 300.0, 1000.0, 10000.0, -100.0, -1000.0, -10000.0)),
    ("NA0.0125", 1.25, 100.0, 0.6328, 512, (0.0, 1000.0, 3000.0, 10000.0, -1000.0, -10000.0)),
)  # fmt: skip


def run_disc_truth(ckpt: Any, quick: bool) -> list[dict[str, Any]]:
    """The same failure with nothing else in the way: a true disc against :func:`exact_line`, which also checks the 2-D
    Rayleigh-Sommerfeld quadrature, and the pixels across the beam on the output grid (the mechanism)."""
    records = []
    for name, a, radius, wl, n_grid, planes in TRUTH_CASES[: 1 if quick else None]:
        na = a / math.hypot(a, radius)
        field, pilot = disc_on_sphere(a, radius, wl, n_grid)
        for dz_um in planes[:2] if quick else planes:
            key = {"rev": REV, "case": "disc_truth", "name": name, "dz_um": dz_um}
            rec = ckpt.get(key)
            if rec is None:
                dz = dz_um * 1e-3
                length = radius + dz
                reach = na / math.sqrt(1.0 - na * na) * abs(dz)
                hw = max(2.0 * 0.61 * wl * 1e-3 / na, 1.2 * reach)
                rs = np.linspace(0.0, hw, 33)
                truth = exact_line(a, radius, length, wl, rs)
                quad = rayleigh_sommerfeld(field, length, rs, np.array([0.0]))[0]
                end, _, hops = walk(field, pilot, length, 1, AIR, pop4_on(n_grid))
                diff, keep = line_compare(end, rs, truth)
                rec = ckpt.put(
                    key,
                    {
                        "rs_vs_exact": compare(quad, truth, area=rs + 1e-9).to_dict(),
                        "rs_step_rad_per_px": rs_step(field, length),
                        "pop4_vs_exact": diff.to_dict(),
                        "points_kept": int(keep.sum()),
                        "legs": legs_text(hops),
                        "warnings": sorted({c for h in hops for c in h.warnings}),
                        "n": end.u.shape[1],
                        "dx_mm": end.dx,
                        "px_across_beam": 2.0 * reach / end.dx,
                        "energy_ratio": hops[-1].energy_ratio,
                    },
                )
            records.append({"name": name, "a_mm": a, "radius_mm": radius, "wl_um": wl, "na": na, "dz_um": dz_um, **rec})
    return records


def run_route_option(ckpt: Any, quick: bool) -> list[dict[str, Any]]:
    """Plan line 336's second step, for the user's decision: past a hard disc's focus keep ASM from the focus (no
    concentric leg, bound through ``Pop4.plan``), and what it costs. Exact truth, the lens's numbers, no a2."""
    a, radius, wl, n_grid = 41.0568, 187.4957, 0.532, 1024
    field, pilot = disc_on_sphere(a, radius, wl, n_grid)
    na = a / math.hypot(a, radius)
    grid = GridSpec(n=n_grid, preview_n=n_grid)
    records = []
    for dz_um in (6.0, 15.0) if quick else (6.0, 15.0, 50.0, 300.0, 1000.0):
        key = {"rev": REV, "case": "route_option", "dz_um": dz_um}
        rec = ckpt.get(key)
        if rec is None:
            dz = dz_um * 1e-3
            end_plane = radius + dz
            reach = na / math.sqrt(1.0 - na * na) * dz
            hw = max(2.0 * 0.61 * wl * 1e-3 / na, 1.2 * reach)
            rs = np.linspace(0.0, hw, 33)
            truth = exact_line(a, radius, end_plane, wl, rs)
            rec = {}
            plans = {
                "as_built": None,
                "debye_then_asm": (("debye", 0.0, radius, grid.pad, None), ("asm", radius, end_plane, grid.pad, None)),
            }
            for name, plan in plans.items():
                record: list = []
                prop = dataclasses.replace(Pop4(grid=grid), plan=plan, record=record)
                start = time.perf_counter()
                res = prop(field, pilot, end_plane, AIR)
                seconds = time.perf_counter() - start
                diff, keep = line_compare(res.field, rs, truth)
                rec[name] = {
                    **diff.to_dict(),
                    "points_kept": int(keep.sum()),
                    "legs": "+".join(row[0] for row in record),
                    "n": res.field.u.shape[1],
                    "dx_mm": res.field.dx,
                    "px_across_beam": 2.0 * reach / res.field.dx,
                    "provisional_s": seconds,
                    "warnings": sorted({c for c, _ in res.warnings}),
                }
            rec = ckpt.put(key, rec)
        records.append({"dz_um": dz_um, **rec})
    return records


def handover_plane(field: Field, pilot: PilotState, n_grid: int) -> tuple[Field, PilotState, float]:
    """The field where a past-focus concentric leg starts, the far end of pop4's ASM region, its pilot and the radius
    of its reference sphere there: ``R_h`` = the pilot's zR."""
    hi = asm_region_s_mm(pilot)[1]
    res = pop4_on(n_grid)(field, pilot, hi - pilot.s_mm, AIR)
    return res.field, res.pilot, hi - waist_plane_s_mm(pilot)


def reference_stats(field: Field, r_h: float) -> dict[str, float]:
    """How much of the light lies at a steep angle against the reference sphere of radius ``r_h``, and the ``J = 1/γ³``
    that angle gives: a residual slope δ moves a ray by ``J·δ·d`` where the scaled frame moves it by ``δ·d``
    (``pop4._caustic_coupling``), and this does not depend on the sampling."""
    n = field.u.shape[0]
    x = (np.arange(n) - n // 2) * field.dx
    xg, yg = np.meshgrid(x, x)
    r = np.hypot(xg, yg)
    intensity = np.abs(np.asarray(field.u, np.complex128)) ** 2
    sin_ref = r / np.hypot(r, r_h)
    total = float(intensity.sum())
    out: dict[str, float] = {"handover_radius_mm": r_h, "dx_mm": field.dx, "k_dx_rad": field.k0_per_mm * field.dx}
    for s in (0.3, 0.5, 0.8):
        out[f"power_reference_sin_gt_{s}"] = float(intensity[sin_ref > s].sum()) / total
    return out


def upsampled(field: Field, m: int) -> Field:
    """``field`` on an ``m``× finer grid over the same window, band-limited."""
    if m == 1:
        return field
    ny, nx = field.u.shape
    spec = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(np.asarray(field.u, np.complex128))))
    big = np.zeros((ny * m, nx * m), np.complex128)
    big[(ny * m - ny) // 2 : (ny * m - ny) // 2 + ny, (nx * m - nx) // 2 : (nx * m - nx) // 2 + nx] = spec
    v = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(big))) * (m * m)
    return dataclasses.replace(field, u=v.astype(FIELD_DTYPE), dx=field.dx / m, dy=field.dy / m)


def windowed(field: Field, r_c: float) -> Field:
    """``field`` with a raised-cosine window from ``r_c`` to ``1.25·r_c``."""
    n = field.u.shape[0]
    x = (np.arange(n) - n // 2) * field.dx
    xg, yg = np.meshgrid(x, x)
    t = np.clip((np.hypot(xg, yg) - r_c) / (0.25 * r_c), 0.0, 1.0)
    return dataclasses.replace(field, u=(np.asarray(field.u) * (0.5 * (1.0 + np.cos(np.pi * t)))).astype(FIELD_DTYPE))


def on_sphere(field: Field, radius_mm: float) -> Field:
    """A ``plane`` field as a residual on an exact sphere of radius ``radius_mm``: the same full field."""
    n = field.u.shape[0]
    x = (np.arange(n) - n // 2) * field.dx
    xg, yg = np.meshgrid(x, x)
    phi = sphere_exact_phase(xg, yg, (radius_mm, radius_mm), field.k0_per_mm, field.n)
    u = (np.asarray(field.u, np.complex128) * np.exp(-1j * phi)).astype(FIELD_DTYPE)
    return dataclasses.replace(field, u=u, representation="sphere_exact", ref_R=(radius_mm, radius_mm))


MECHANISM_CASES = (  # (name, a, R, λ, grid, past-focus planes in µm, upsampling factors)
    ("NA0.214_lens_numbers", 41.0568, 187.4957, 0.532, 1024, (15.0, 300.0), (1, 2, 3)),
    ("NA0.05", 5.0, 100.0, 0.5876, 512, (1000.0, 10000.0), (1, 2, 4)),
)


def run_mechanism(ckpt: Any, quick: bool) -> list[dict[str, Any]]:
    """The suspected cause, tested on the failing leg against :func:`exact_line`, one change at a time and nothing else:

    - ``upsample``: the same leg from the same plane, the input m× finer. If the pixels across the beam or an aliased
      residual were the cause (p0-e1i's cure for F38), this would cure it.
    - ``window``: the same leg, with the light at steep reference angles cut off at that plane. The reference is direct
      quadrature of the same cut field, so the cut is not an error. It tells which light the leg gets wrong.
    - ``wider_sphere``: the same plane, the same field, the same transfer, only the reference sphere wider. This is
      "the leg starts on too tight a sphere".
    - ``pilot``: the whole hop as pop4 runs it, the disc's pilot width changed from w = a (the pipeline's choice). This
      moves the hand-over plane out through the route rule itself.
    """
    records = []
    cases = MECHANISM_CASES[1:] if quick else MECHANISM_CASES
    for name, a, radius, wl, n_grid, planes, factors in cases:
        na = a / math.hypot(a, radius)
        field, pilot = disc_on_sphere(a, radius, wl, n_grid)
        for dz_um in planes[:1] if quick else planes:
            key = {"rev": REV, "case": "mechanism", "name": name, "dz_um": dz_um}
            rec = ckpt.get(key)
            if rec is None:
                dz = dz_um * 1e-3
                plane = radius + dz
                reach = na / math.sqrt(1.0 - na * na) * dz
                hw = max(2.0 * 0.61 * wl * 1e-3 / na, 1.2 * reach)
                rs = np.linspace(0.0, hw, 33)
                y0 = np.array([0.0])
                truth = exact_line(a, radius, plane, wl, rs)
                start, start_pilot, r_h = handover_plane(field, pilot, n_grid)
                d = plane - start.s_mm
                leg = ConcentricTransfer(pad=2)
                rec = {
                    "stats": reference_stats(start, r_h),
                    "angular_pitch_over_na": start.dx / r_h / na,
                    "rs_from_handover_vs_exact": compare(
                        rayleigh_sommerfeld(start, d, rs, y0, lit_rel=1e-7)[0], truth, area=rs + 1e-9
                    ).to_dict(),
                    "upsample": [],
                    "window": [],
                    "wider_sphere": [],
                    "pilot": [],
                }
                for m in factors[:2] if quick else factors:
                    wfft.clear_caches()
                    out = leg(upsampled(start, m), start_pilot, d, AIR)
                    diff, keep = line_compare(out.field, rs, truth)
                    rec["upsample"].append(
                        {
                            "m": m,
                            **diff.to_dict(),
                            "px_across_beam": 2.0 * reach / out.field.dx,
                            "energy_ratio": float(out.diagnostics["energy_ratio"]),
                            "nyquist_ratio": float(out.diagnostics["nyquist_ratio"]),
                            "points_kept": int(keep.sum()),
                        }
                    )
                for s in (None, 0.8, 0.5, 0.3):
                    cut = start if s is None else windowed(start, r_h * s / math.sqrt(1.0 - s * s))
                    wfft.clear_caches()
                    out = leg(cut, start_pilot, d, AIR)
                    same = rayleigh_sommerfeld(cut, d, rs, y0, lit_rel=1e-7)[0]
                    diff, _ = line_compare(out.field, rs, same)
                    kept = float(np.sum(np.abs(np.asarray(cut.u, np.complex128)) ** 2))
                    kept /= float(np.sum(np.abs(np.asarray(start.u, np.complex128)) ** 2))
                    rec["window"].append({"sin_ref_max": s, "power_kept": kept, **diff.to_dict()})
                for wider in (1.0, 3.0, 10.0, 30.0, 100.0):
                    wfft.clear_caches()
                    out = leg(on_sphere(start, wider * r_h), start_pilot, d, AIR)
                    diff, keep = line_compare(out.field, rs, truth)
                    rec["wider_sphere"].append(
                        {
                            "radius_over_handover": wider,
                            **diff.to_dict(),
                            "px_across_beam": 2.0 * reach / out.field.dx,
                            "points_kept": int(keep.sum()),
                        }
                    )
                for w_over_a in (1.0, 0.5, 1.0 / SUPPORT_OVER_W, 0.2):
                    disc, own = sphere_field(np.asarray(field.u), field.dx, radius, wl, w_over_a * a)
                    wfft.clear_caches()
                    end, _, hops = walk(disc, own, plane, 1, AIR, pop4_on(n_grid))
                    diff, keep = line_compare(end, rs, truth)
                    rec["pilot"].append(
                        {
                            "w_over_a": w_over_a,
                            "pilot_zr_mm": own.zR_mm[0],
                            **diff.to_dict(),
                            "legs": legs_text(hops),
                            "points_kept": int(keep.sum()),
                        }
                    )
                rec = ckpt.put(key, rec)
            records.append({"name": name, "na": na, "dz_um": dz_um, **rec})
    return records


def pilot_zr(w_mm: float, radius_mm: float, wl_um: float) -> float:
    return complex(1.0 / complex(1.0 / -radius_mm, -(wl_um * 1e-3) / (math.pi * w_mm * w_mm))).imag


CLIP_CONES = (  # (name, largest aperture radius, R, λ, grid, clips r/w): the lens's fast cone and a slow one
    ("NA0.214", 41.0568, 187.4957, 0.532, 1024, (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)),
    ("NA0.05", 5.0, 100.0, 0.5876, 512, (1.0, 1.25, 1.5, 2.0)),
)


def run_clipped_gaussian(ckpt: Any, quick: bool) -> list[dict[str, Any]]:
    """How far from a Gaussian the failure starts: a Gaussian an iris cuts at r/w (plan lines 184-185; rule 6 makes an
    iris of any part that really clips). The pilot stays the Gaussian's, so the concentric leg starts where the
    Gaussian's would. From r/w 1.5 up the cut sits at the largest aperture radius and w shrinks with r/w; below it w
    stays and the cut moves in, so a harder cut is not also a faster beam. Exact truth."""
    records = []
    for name, a_max, radius, wl, n_grid, clips in CLIP_CONES[:1] if quick else CLIP_CONES:
        for clip in clips[:2] if quick else clips:
            w = a_max / max(clip, 1.5)
            a = clip * w
            na = a / math.hypot(a, radius)
            zr = pilot_zr(w, radius, wl)
            field, pilot = gauss_on_sphere(w, radius, wl, n_grid, clip)
            stats_key = {"rev": REV, "case": "clipped_stats", "cone": name, "clip": clip}
            stats = ckpt.get(stats_key)
            if stats is None:
                start, _, r_h = handover_plane(field, pilot, n_grid)
                stats = ckpt.put(stats_key, reference_stats(start, r_h))
            for m in (0.0, 1.5) if quick else (0.0, 1.5, 3.0, 10.0, 30.0, -1.5, -3.0, -10.0, -30.0):
                key = {"rev": REV, "case": "clipped", "cone": name, "clip": clip, "m": m}
                rec = ckpt.get(key)
                if rec is None:
                    dz = m * zr
                    length = radius + dz
                    reach = na / math.sqrt(1.0 - na * na) * abs(dz)
                    hw = max(2.0 * 0.61 * wl * 1e-3 / na, 1.2 * reach)
                    rs = np.linspace(0.0, hw, 33)
                    truth = exact_line(a, radius, length, wl, rs, amp_of=lambda rho, w=w: np.exp(-rho * rho / (w * w)))
                    end, _, hops = walk(field, pilot, length, 1, AIR, pop4_on(n_grid))
                    diff, keep = line_compare(end, rs, truth)
                    rec = ckpt.put(
                        key,
                        {
                            "pop4_vs_exact": diff.to_dict(),
                            "points_kept": int(keep.sum()),
                            "legs": legs_text(hops),
                            "n": end.u.shape[1],
                            "warnings": sorted({c for h in hops for c in h.warnings}),
                        },
                    )
                records.append(
                    {
                        "cone": name,
                        "clip_over_w": clip,
                        "power_cut": math.exp(-2.0 * clip * clip),
                        "w_mm": w,
                        "na": na,
                        "zr_mm": zr,
                        "dz_over_zr": m,
                        "stats": stats,
                        **rec,
                    }
                )
    return records


def run_ideal_lens_iris(ckpt: Any, quick: bool) -> list[dict[str, Any]]:
    """A hard edge as the bench makes one: a plane wave through an iris on an ideal lens, through the pipeline with its
    Fresnel binding. Slow enough (f/40) that parabola, sphere and Fresnel agree to 3 mrad: the truth is not in doubt."""
    a, f_mm, wl, n_grid = 1.25, 100.0, WL_HENE_UM, 512
    na = a / math.hypot(a, f_mm)
    system = build_system(
        [
            make_surface(0, thickness=0.0),
            paraxial_surface(1, f_mm, f_mm + 30.0, aperture_radius_mm=a, is_stop=True),
            make_surface(2),
        ],
        wavelengths_um=(wl,),
    )
    grid = GridSpec(n=n_grid, preview_n=n_grid)
    cache = WavePipeline(system, GLASS, PlaneWaveSource(wl, 2.0 * a), grid).build_cache()
    seg = cache.chain[-1]
    prop = dataclasses.replace(seg.prop, handoff=None, plan=None)
    records = []
    for dz_um in (1000.0, 3000.0) if quick else (0.0, 1000.0, 3000.0, 10000.0, 20000.0, -1000.0, -3000.0, -10000.0):
        key = {"rev": REV, "case": "ideal_lens_iris", "dz_um": dz_um}
        rec = ckpt.get(key)
        if rec is None:
            dz = dz_um * 1e-3
            length = f_mm + dz
            reach = na / math.sqrt(1.0 - na * na) * abs(dz)
            hw = max(2.0 * 0.61 * wl * 1e-3 / na, 1.2 * reach)
            rs = np.linspace(0.0, hw, 33)
            truth = exact_line(a, f_mm, length, wl, rs, parabolic=True)
            end, _, hops = walk(*seg.start, length, 1, seg.medium, prop)
            direct, keep = line_compare(end, rs, truth)
            at_plane = cache.at(length)
            interior, keep_at = line_compare(at_plane, rs, truth)
            rec = ckpt.put(
                key,
                {
                    "direct_vs_exact": direct.to_dict(),
                    "points_kept": int(keep.sum()),
                    "legs": legs_text(hops),
                    "n": end.u.shape[1],
                    "dx_mm": end.dx,
                    "px_across_beam": 2.0 * reach / end.dx,
                    "warnings": sorted({c for h in hops for c in h.warnings}),
                    "at_vs_exact": interior.to_dict(),
                    "at_points_kept": int(keep_at.sum()),
                    "at_rep": at_plane.representation,
                    "at_warnings": sorted({c for c, _ in cache.warnings_at(length)}),
                },
            )
        records.append({"a_mm": a, "f_mm": f_mm, "na": na, "dz_um": dz_um, **rec})
    return records


def session_ready(session: Session, timeout_s: float = 600.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        status = session.cache_status()
        if status.generation == session.generation:
            if status.state == "ready":
                return
            if status.state in ("failed", "cancelled", "idle"):
                raise RuntimeError(f"cache build ended {status.state}: {status.message}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"cache not ready after {timeout_s} s: {status}")
        time.sleep(0.01)


def read_section(session: Session, s_mm: float, na: float, wl_um: float, lo_mm: float) -> dict[str, Any]:
    """What ``section_at`` shows at ``s_mm`` and what ``cache.at`` holds, each on its own pixels, against the direct
    quadrature from the same cache's start field at those same pixels: no interpolation, so a pixel is right or it is
    not. ``intensity_rel_l2`` is on the x axis with the annulus weight, over ±(geometric beam + rings)."""
    cache = session._full
    section = session.section_at(s_mm, tier="full")
    start = cache.chain[-1].start[0]
    length = s_mm - lo_mm
    hw = max(3.0 * 0.61 * wl_um * 1e-3 / na, 1.2 * na * abs(s_mm - (lo_mm - start.ref_R[0])))
    nx = section.wave.shape[1]
    pixels = (np.arange(nx) - nx // 2) * section.dx_mm
    on_axis_row = section.wave[section.wave.shape[0] // 2]
    keep = (pixels >= 0.0) & (pixels <= hw)
    rs, shown = pixels[keep], on_axis_row[keep]
    truth = np.abs(rayleigh_sommerfeld(start, length, rs, np.array([0.0]))[0]) ** 2
    area = rs + 0.5 * section.dx_mm
    rel = math.sqrt(float(np.sum(area * (shown - truth) ** 2) / np.sum(area * truth * truth)))
    field = cache.at(s_mm)
    fx = (np.arange(field.u.shape[1]) - field.u.shape[1] // 2) * field.dx
    keep_f = (fx >= 0.0) & (fx <= hw)
    rf = fx[keep_f]
    held = np.abs(np.asarray(field.u[field.u.shape[0] // 2], np.complex128)[keep_f]) ** 2
    held_truth = np.abs(rayleigh_sommerfeld(start, length, rf, np.array([0.0]))[0]) ** 2
    area_f = rf + 0.5 * field.dx
    return {
        "section_intensity_rel_l2": rel,
        "section_axis_over_truth": float(shown[0] / truth[0]) if truth[0] > 0.0 else math.nan,
        "section_pixels": int(keep.sum()),
        "section_dx_mm": section.dx_mm,
        "section_radius_wave_mm": section.radius_wave_mm[0],
        "at_intensity_rel_l2": math.sqrt(
            float(np.sum(area_f * (held - held_truth) ** 2) / np.sum(area_f * held_truth * held_truth))
        ),
        "at_axis_over_truth": float(held[0] / held_truth[0]) if held_truth[0] > 0.0 else math.nan,
        "at_rep": field.representation,
        "at_n": field.u.shape[1],
        "warnings": sorted({code for code, _ in section.warnings}),
        "rs_step_rad_per_px": rs_step(start, length),
        "geometric_radius_mm": na * abs(s_mm - (lo_mm - start.ref_R[0])),
    }


def run_session_path(ckpt: Any, quick: bool) -> list[dict[str, Any]]:
    """Is the failure what a v1.1 user sees? ``Session`` as the app drives it, AL100200G with a plane wave filling ENPD
    85 and, as the control, the Gaussian of the same cone, at planes around the focus: inside the range (``interior``),
    and with the range end set on the plane (``end``, the z range a user types; the bridge's detector plane too)."""
    wl = WL_AL100200G_UM
    path = common.zmx_path("AL100200G.zmx")
    image = image_s(load_lens("AL100200G.zmx"))
    w = ENPD_AL100200G_MM / 6.0
    sources = (
        ("disc", PlaneWaveSource(wl, ENPD_AL100200G_MM), 0.2139),
        ("gauss_control", LaserSource(wl, (w, w), -10.0, (1.0, 1.0)), SUPPORT_OVER_W * w / 187.5),
    )
    interior = (0.0, 6.0, 15.0, 30.0, 50.0, 100.0, 300.0, 1000.0, -6.0, -15.0, -30.0, -50.0, -100.0, -300.0, -1000.0)
    ends = (6.0, 15.0, 50.0, 300.0)
    records = []
    for name, source, na in sources[:1] if quick else sources:
        planes = [("interior", dz) for dz in (interior[:2] if quick else interior)]
        planes += [("end", dz) for dz in (ends[:1] if quick else ends)]
        pending = [p for p in planes if {"rev": REV, "case": "session", "name": name, "p": p} not in ckpt]
        session_rows: dict[tuple[str, float], Any] = {}
        if pending:
            with contextlib.closing(Session()) as session:
                session.set_grid(GridSpec())
                result = session.open_lens(path)
                if not result.ok:
                    raise ValueError(result.message)
                session.set_source(source)
                session.set_s_end(image + 2.0)
                session_ready(session)
                seg = session._full.chain[-1]
                lo, s_ref = seg.lo, seg.lo - float(seg.start[0].ref_R[0])
                for kind, dz_um in pending:
                    s_mm = s_ref + dz_um * 1e-3
                    if kind == "end":
                        session.set_s_end(s_mm)
                        session_ready(session)
                        lo = session._full.chain[-1].lo
                    session_rows[(kind, dz_um)] = ckpt.put(
                        {"rev": REV, "case": "session", "name": name, "p": (kind, dz_um)},
                        {"s_mm": s_mm, "s_ref_mm": s_ref, **read_section(session, s_mm, na, wl, lo)},
                    )
        for kind, dz_um in planes:
            rec = session_rows.get((kind, dz_um)) or ckpt.get(
                {"rev": REV, "case": "session", "name": name, "p": (kind, dz_um)}
            )
            records.append({"beam": name, "path": kind, "dz_um": dz_um, **rec})
    return records


def run_soft_cone(ckpt: Any, quick: bool) -> list[dict[str, Any]]:
    """A flat-top with the soft edge of an LED cone has a disc's pilot (w ≈ a) but no sharp rim. Is the soft edge
    enough, and if not, is its tight pilot all that is wrong (``pilot``: the same field, the pilot's w narrowed)? Exact
    truth, the numbers of the lens and a slow cone."""
    records = []
    cases = (
        ("NA0.18", 34.214, 187.4957, 0.532, 1024, (0.0, 6.0, 15.0, 50.0, 300.0, 1000.0, -50.0, -300.0)),
        ("NA0.05", 5.0, 100.0, 0.5876, 512, (0.0, 100.0, 300.0, 1000.0, 10000.0, -1000.0)),
    )
    for name, a, radius, wl, n_grid, planes in cases[: 1 if quick else None]:
        outer = (1.0 + CONE_TAPER) * a
        na = a / math.hypot(a, radius)
        field, pilot = soft_cone_on_sphere(a, radius, wl, n_grid)
        for dz_um in planes[:2] if quick else planes:
            key = {"rev": REV, "case": "soft_cone", "name": name, "dz_um": dz_um}
            rec = ckpt.get(key)
            if rec is None:
                dz = dz_um * 1e-3
                length = radius + dz
                reach = outer / math.hypot(outer, radius) * abs(dz)  # the cone's edge at this plane
                hw = max(2.0 * 0.61 * wl * 1e-3 / na, 1.2 * reach)
                rs = np.linspace(0.0, hw, 33)
                truth = exact_line(outer, radius, length, wl, rs, amp_of=lambda rho, a=a: cone_taper(rho, a))
                end, _, hops = walk(field, pilot, length, 1, AIR, pop4_on(n_grid))
                diff, keep = line_compare(end, rs, truth)
                w_own = math.sqrt(-(wl * 1e-3) / (math.pi * np.linalg.inv(pilot.Q)[0, 0].imag))
                narrowed = []
                for factor in (0.5, 1.0 / SUPPORT_OVER_W):
                    _, own = sphere_field(np.asarray(field.u), field.dx, radius, wl, factor * w_own)
                    tight, _, tight_hops = walk(field, own, length, 1, AIR, pop4_on(n_grid))
                    narrowed.append(
                        {
                            "w_factor": factor,
                            **line_compare(tight, rs, truth)[0].to_dict(),
                            "legs": legs_text(tight_hops),
                        }
                    )
                rec = ckpt.put(
                    key,
                    {
                        "pop4_vs_exact": diff.to_dict(),
                        "points_kept": int(keep.sum()),
                        "legs": legs_text(hops),
                        "n": end.u.shape[1],
                        "warnings": sorted({c for h in hops for c in h.warnings}),
                        "pilot": narrowed,
                    },
                )
            records.append({"name": name, "a_mm": a, "radius_mm": radius, "wl_um": wl, "dz_um": dz_um, **rec})
    return records


def run_continuity(ckpt: Any, quick: bool) -> dict[str, list[dict[str, Any]]]:
    """Every route change a sweep finds, plan line 399 (λ) and the plane (added). Grouped by beam: a Gaussian, or a hard
    disc, where Fresnel's own error at its validity limit is the jump."""
    wide = np.geomspace(0.4, 1.7, 29)
    plane = np.geomspace(5.0, 2000.0, 29)
    near = np.geomspace(2.0, 98.0, 29)
    wl_gauss, s_gauss = debye_boundary(SUPPORT_OVER_W * 2.37)
    wl_disc, s_disc = debye_boundary(0.5 * 14.4)
    sweeps: list[tuple[str, str, str, Any, Sequence[float]]] = [
        ("free_w0.2_0_100", "gauss", "lambda", sweep_free(0.2, 0.0, 100.0), wide),
        ("free_w0.2_-150_150", "gauss", "lambda", sweep_free(0.2, -150.0, 300.0), wide),
        ("free_w0.2_50_150", "gauss", "lambda", sweep_free(0.2, 50.0, 100.0), wide),
        ("free_w0.2_-150_-50", "gauss", "lambda", sweep_free(0.2, -150.0, 100.0), wide),
        ("free_w0.012_0_100", "gauss", "lambda", sweep_free(0.012, 0.0, 100.0), wide),
        ("free_w0.01_0_100", "gauss", "lambda", sweep_free(0.010, 0.0, 100.0), wide),
        ("free_w0.015_-100_100", "gauss", "lambda", sweep_free(0.015, -100.0, 200.0), wide),
        ("sphere_gauss_w1.48_R100_focus", "gauss", "lambda", sweep_sphere("gauss", 1.48, 100.0, 0.0, 256), wide),
        ("sphere_gauss_w1.48_R100_+1mm", "gauss", "lambda", sweep_sphere("gauss", 1.48, 100.0, 1.0, 256), wide),
        ("sphere_gauss_w1.48_R100_-1mm", "gauss", "lambda", sweep_sphere("gauss", 1.48, 100.0, -1.0, 256), wide),
        ("paraxial_f50_w1_d30", "gauss", "lambda", sweep_paraxial(1.0, 50.0, 30.0), wide),
        ("paraxial_f50_w0.2_d30", "gauss", "lambda", sweep_paraxial(0.2, 50.0, 30.0), wide),
        ("paraxial_f100_w1_d100", "gauss", "lambda", sweep_paraxial(1.0, 100.0, 100.0), wide),
        (
            "al100200g_gauss_w2.37",
            "gauss",
            "lambda",
            sweep_lens(s_gauss, 256, w_fill_mm=2.37),
            wl_gauss * np.geomspace(0.9, 1.1, 11),
        ),
        ("sphere_disc_a4.48_R100_focus", "disc", "lambda", sweep_sphere("disc", 4.48, 100.0, 0.0, 512), wide),
        ("sphere_disc_a4.48_R100_+0.1mm", "disc", "lambda", sweep_sphere("disc", 4.48, 100.0, 0.1, 512), wide),
        (
            "al100200g_disc_enpd14.4",
            "disc",
            "lambda",
            sweep_lens(s_disc, 256, enpd_mm=14.4),
            wl_disc * np.geomspace(0.9, 1.1, 11),
        ),
        ("plane_free_w0.2", "gauss", "plane", sweep_plane_free(0.2, WL_HENE_UM), plane),
        ("plane_free_w0.05", "gauss", "plane", sweep_plane_free(0.05, WL_HENE_UM), plane),
        ("plane_free_w0.01", "gauss", "plane", sweep_plane_free(0.01, WL_HENE_UM), plane),
        ("plane_paraxial_f100_w1", "gauss", "plane", sweep_plane_paraxial(1.0, 100.0), near),
        ("plane_paraxial_f100_w2", "gauss", "plane", sweep_plane_paraxial(2.0, 100.0), near),
    ]
    out: dict[str, list[dict[str, Any]]] = {"gauss": [], "disc": []}
    smoke = ("free_w0.2_0_100", "sphere_disc_a4.48_R100_focus", "plane_free_w0.2")
    for name, beam, axis, (fn, half), xs in [s for s in sweeps if s[0] in smoke] if quick else sweeps:
        key = {"rev": REV, "case": "continuity", "name": name}
        rows = ckpt.get(key)
        if rows is None:
            rows = ckpt.put(key, find_route_changes(guarded(fn), xs, half))
            _LENS_CACHES.clear()
        for row in rows:
            out[beam].append({"sweep": name, "axis_of_sweep": axis, **row})
    return out


# ---- checks of the pipeline path -----------------------------------------------------------------------------------


def run_pipeline_checks(ckpt: Any, quick: bool) -> dict[str, Any]:
    """What the plan's Gouy multiplication and ``replay`` rest on: a global phase on the input comes out as that phase,
    legs and all, and ``replay`` of the build's input is ``at``."""
    key = {"rev": REV, "case": "pipeline"}
    rec = ckpt.get(key)
    if rec is not None:
        return rec
    phi = 0.7
    factor = complex(np.exp(1j * phi))
    out: dict[str, Any] = {"global_phase": []}
    n_grid = 128 if quick else 256
    systems = [
        ("paraxial_f50_w0.2_d30", paraxial_system(50.0, 80.0, WL_HENE_UM), 0.2, -10.0, WL_HENE_UM, 30.0, None),
        ("paraxial_f50_w1_focus", paraxial_system(50.0, 80.0, WL_HENE_UM), 1.0, -10.0, WL_HENE_UM, 50.0, None),
    ]
    if not quick:
        lens = load_lens("AL100200G.zmx")
        systems.append(
            (
                "al100200g_gauss_focus",
                lens,
                ENPD_AL100200G_MM / 6.0,
                -10.0,
                WL_AL100200G_UM,
                206.4957,
                image_s(lens) + 30.0,
            )
        )
    for name, system, w0, waist, wl, s, s_end in systems:
        base, _ = laser_cache(system, w0, waist, wl, n_grid, s_end_mm=s_end)
        phased, _ = laser_cache(system, w0, waist, wl, n_grid, s_end_mm=s_end, factor=factor)
        a, b = base.at(s), phased.at(s)
        same_grid = a.u.shape == b.u.shape and a.dx == b.dx and a.representation == b.representation
        ua, ub = np.asarray(a.u, np.complex128), np.asarray(b.u, np.complex128)
        back = ub * np.conj(factor)
        out["global_phase"].append(
            {
                "name": name,
                "same_grid": same_grid,
                "axis_error_rad": wrap(arg(axis_value(b)) - arg(axis_value(a)) - phi),
                "rel_l2": float(np.linalg.norm(back - ua) / np.linalg.norm(ua)),
                "intensity_rel_l2": float(
                    np.linalg.norm(np.abs(ub) ** 2 - np.abs(ua) ** 2) / np.linalg.norm(np.abs(ua) ** 2)
                ),
            }
        )
    system = paraxial_system(50.0, 80.0, WL_HENE_UM)
    source = LaserSource(WL_HENE_UM, (0.2, 0.2), -10.0, (1.0, 1.0))
    grid = GridSpec(n=n_grid, preview_n=n_grid)
    plane = WavePipeline(system, GLASS, source, grid).input_plane()
    beam = Beam.from_waist(0.2, 0.0, WL_HENE_UM)
    given = input_on_plane(plane, beam)
    cache = WavePipeline(system, GLASS, source, grid, input_field=given).build_cache()
    built = cache.at(30.0)
    replayed = cache.replay(given[0], 30.0)
    out["replay_equals_at_bits"] = bool(np.array_equal(built.u, replayed.u))
    return ckpt.put(key, out)


# ---- negative controls ---------------------------------------------------------------------------------------------


def control(name: str, expected: str, observed: Any, ok: bool) -> dict[str, Any]:
    return {"name": name, "expected": expected, "observed": observed, "ok": bool(ok)}


def run_negative_controls() -> list[dict[str, Any]]:
    """Each planted defect must move the estimator that is meant to see it, by what was planted."""
    out = []
    n_grid = 256

    # F5: the analytic source leg rebuilds TEM00 on each plane with a real axis value. It is the defect the plan's
    # "input_field only" rule avoids, and the reason the plan's own ASM case cannot see a dropped Gouy phase.
    for w0, length, limit_ok, label in (
        (0.2, 100.0, True, "w0 0.2 mm: 한도가 본다"),
        (1.0, 10.0, False, "계획의 ASM(w0 1 mm, 10 mm): 한도가 못 본다"),
        (2.0, 100.0, False, "F5의 w0 2 mm"),
    ):
        s0 = -10.0
        system = dummy_gap_system(s0 + length + 5.0, WL_HENE_UM)
        source = LaserSource(WL_HENE_UM, (w0, w0), s0, (1.0, 1.0))
        grid = GridSpec(n=n_grid, preview_n=n_grid)
        analytic = WavePipeline(system, GLASS, source, grid).build_cache().at(s0 + length)
        gouy = math.atan(length / (math.pi * w0 * w0 / (WL_HENE_UM * 1e-3)))
        error = wrap(arg(axis_value(analytic)) - gouy)
        ok = abs(abs(error) - gouy) <= 1e-3 * max(gouy, 1e-2) + 1e-5 and (abs(error) > LIMIT_RAD) == limit_ok
        out.append(
            control(
                f"분석 구간(input_field 없음)의 Gouy 누락: {label}",
                f"arg û 오차 = −atan(z/zR) = {-gouy:.5f} rad",
                f"{error:.5f} rad",
                ok,
            )
        )

    # A prefactor dropped from one leg: the absolute check reads π/2, and closure sees it when the walks differ in legs.
    seg = free_segment(0.2, 0.0, 1000.0, n_grid)
    with planted_piston(Fresnel1, -math.pi / 2.0):
        rec = measure(seg)
    absolute = rec["splits"]["1"]["vs_beam"]["piston"]
    out.append(
        control(
            "Fresnel 앞 계수 i 제거(−π/2 심음), 1구간 절대 piston",
            "−π/2 = −1.5708 rad",
            f"{absolute:.4f} rad",
            abs(absolute + math.pi / 2.0) < 1e-3,
        )
    )

    # A small piston per leg: only the five-hop walk adds it past the limit, so the split is what catches it.
    planted = 0.02
    seg = free_segment(0.05, 100.0, 200.0, n_grid)
    with planted_piston(ConcentricTransfer, planted):
        rec = measure(seg)
    closure_2 = rec["splits"]["2"]["closure"]["piston"]
    closure_5 = rec["splits"]["5"]["closure"]["piston"]
    out.append(
        control(
            "동심 구간마다 +0.02 rad 심음: 5등분 폐합만 한도를 넘는다",
            "2등분 +0.02, 5등분 +0.08 rad (1구간 대비)",
            f"2등분 {closure_2:+.4f}, 5등분 {closure_5:+.4f} rad",
            abs(closure_2 - planted) < 1e-3 and abs(closure_5 - 4 * planted) < 1e-3 and abs(closure_5) > LIMIT_RAD,
        )
    )

    # The estimators on known defects, no propagator.
    beam = Beam.from_waist(1.0, 0.0, WL_HENE_UM)
    xq, yq = target_grid((2.0, 2.0))
    xg, yg = np.meshgrid(xq, yq)
    g = beam.at(xg, yg)
    amplitude = 0.3
    defect = amplitude * (xg * xg + yg * yg) / (2.0 * 2.0)
    weight = np.abs(g) ** 2
    d = compare(g * np.exp(1j * (0.04 + defect)), g)
    mean = float(np.sum(weight * defect) / np.sum(weight))
    rms = math.sqrt(float(np.sum(weight * (defect - mean) ** 2) / np.sum(weight)))
    out.append(
        control(
            "심은 piston 0.04와 2차 위상: compare가 값을 읽는다",
            f"piston {0.04 + mean:.4f}, RMS {rms:.4f} rad (5 % 안)",
            f"piston {d.piston:.4f}, RMS {d.rms:.4f} rad",
            abs(d.piston - (0.04 + mean)) < 0.05 * (0.04 + mean) and abs(d.rms - rms) < 0.05 * rms,
        )
    )

    # Representation bookkeeping: a reference 2 % off must show as RMS, on a real field with a strong reference.
    field, _ = beam_field(Beam.from_waist(0.05, 300.0, WL_HENE_UM), 0.0, n_grid)
    wrong = dataclasses.replace(field, ref_Q=np.asarray(field.ref_Q) * 1.02)
    end_beam = Beam.from_waist(0.05, 300.0, WL_HENE_UM)
    half = 2.0 * end_beam.radii()[0]
    xq, yq = target_grid((half, half))
    xg, yg = np.meshgrid(xq, yq)
    good, bad = (
        compare(sample_full_field(field, xq, yq), end_beam.at(xg, yg)),
        compare(sample_full_field(wrong, xq, yq), end_beam.at(xg, yg)),
    )
    out.append(
        control(
            "ref_Q 2 % 틀림: sphere_quad 읽기가 RMS로 드러난다",
            f"RMS > {LIMIT_RAD} rad, 옳은 ref_Q는 ≤ 1e-4",
            f"틀림 {bad.rms:.3f}, 옳음 {good.rms:.1e} rad",
            bad.rms > LIMIT_RAD and good.rms <= 1e-4,
        )
    )

    # The reference integral: right on a known beam, wrong with the sign of its kernel flipped.
    start = Beam.from_waist(0.2, 0.0, WL_HENE_UM)
    end = start.free(100.0)
    field, _ = beam_field(start, 0.0, n_grid)
    half = 2.0 * end.radii()[0]
    xq, yq = target_grid((half, half), 9)
    xg, yg = np.meshgrid(xq, yq)
    closed = end.at(xg, yg)
    right = compare(rayleigh_sommerfeld(field, 100.0, xq, yq), closed)
    conj_input = dataclasses.replace(field, u=np.conj(field.u))
    flipped = compare(np.conj(rayleigh_sommerfeld(conj_input, 100.0, xq, yq)), closed)
    out.append(
        control(
            "Rayleigh-Sommerfeld: 닫힌 해와 일치, 핵 부호를 뒤집으면 어긋남",
            "옳음 piston, RMS ≤ 1e-3; 뒤집음 |piston| > 0.05 rad",
            f"옳음 {right.piston:.1e}, {right.rms:.1e}; 뒤집음 {flipped.piston:.3f}, {flipped.rms:.3f} rad",
            abs(right.piston) <= 1e-3 and right.rms <= 1e-3 and abs(flipped.piston) > LIMIT_RAD,
        )
    )

    # The route-change reader: a piston planted on one route is the jump it reports, and nothing else moves.
    fn, half_fn = sweep_free(0.2, 0.0, 100.0)
    xs = (1.2, 1.3)
    clean = find_route_changes(fn, xs, half_fn)
    with planted_piston(Fresnel1, 0.1):
        dirty = find_route_changes(fn, xs, half_fn)
    out.append(
        control(
            "Fresnel에 +0.1 rad 심음: route가 바뀌는 λ에서 점프로 읽힌다",
            "심기 전 ≤ 1e-3, 심은 뒤 +0.1 rad",
            f"심기 전 {clean[0]['axis']:+.1e}, 심은 뒤 {dirty[0]['axis']:+.4f} rad",
            abs(clean[0]["axis"]) <= 1e-3 and abs(dirty[0]["axis"] - 0.1) < 1e-3,
        )
    )

    # D18 sign: a converging f = 100 mm lens focuses at +100 mm (preamble), and the Gouy phase rises through it.
    cache, _ = laser_cache(paraxial_system(100.0, 150.0, WL_HENE_UM), 1.0, -10.0, WL_HENE_UM, n_grid)
    peaks = {s: abs(axis_value(cache.at(s))) for s in (90.0, 100.0, 110.0)}
    args = {s: arg(axis_value(cache.at(s))) for s in (60.0, 100.0, 140.0)}
    ideal = Beam.from_waist(1.0, 10.0, WL_HENE_UM).thin(100.0)
    wrong_lens = Beam.from_waist(1.0, 10.0, WL_HENE_UM).thin(-100.0)
    out.append(
        control(
            "부호 시험: f = 100 mm 수렴 렌즈가 +100 mm에 초점, Gouy는 증가, f = −100은 초점이 앞",
            "|û|는 100에서 최대, arg û는 60 < 100 < 140, 닫힌 해의 waist +100, −100",
            f"|û| {peaks[90.0]:.3g}/{peaks[100.0]:.3g}/{peaks[110.0]:.3g}, arg {args[60.0]:.3f}/{args[100.0]:.3f}/"
            f"{args[140.0]:.3f}, waist {-ideal.qx.real:.2f}, {-wrong_lens.qx.real:.2f}",
            peaks[100.0] > max(peaks[90.0], peaks[110.0])
            and args[60.0] < args[100.0] < args[140.0]
            and abs(-ideal.qx.real - 100.0) < 0.1
            and -wrong_lens.qx.real < 0.0,
        )
    )
    return out


def run_angular_spectrum_identity() -> dict[str, float]:
    """ASM's axis response to a uniform field is 1: the kernel adds no piston at f = 0, so a piston in ASM can only come
    from the spectrum of the beam. Read directly from the class the routes call."""
    n_grid = 128
    u = np.ones((n_grid, n_grid), FIELD_DTYPE)
    field = Field(u, 0.1, 0.1, WL_HENE_UM, 1.0, 0.0, "plane", None, None, IDENTITY_FRAME)
    pilot = PilotState(Beam.from_waist(5.0, 0.0, WL_HENE_UM).pilot_q, 0.0, 1.0, WL_HENE_UM, IDENTITY_FRAME)
    res = AngularSpectrum(grid=GridSpec(n=n_grid, preview_n=n_grid, pad=1))(field, pilot, 10.0, AIR)
    return {"axis_phase_rad": arg(axis_value(res.field)), "axis_amplitude": abs(axis_value(res.field))}


# ---- the result ----------------------------------------------------------------------------------------------------


def worst_of(rows: Sequence[tuple[float, str]]) -> tuple[float, str]:
    """The largest magnitude and where. An empty list is a coding error, not a pass."""
    if not rows:
        raise ValueError("no value to aggregate")
    return max(rows, key=lambda row: abs(row[0]))


def closure_rows(records: Sequence[dict[str, Any]], field: str) -> list[tuple[float, str]]:
    rows = []
    for rec in records:
        for k, split in rec["splits"].items():
            if "closure" in split:
                rows.append((split["closure"][field], f"{rec['name']} N{rec['n']} k{k} [{split['legs']}]"))
    return rows


def reference_rows(
    records: Sequence[dict[str, Any]], reference: str, field: str, *, one_hop_only: bool = False
) -> list[tuple[float, str]]:
    rows = []
    for rec in records:
        if reference == "vs_rs" and not rec.get("rs", {}).get("valid", False):
            continue
        for k, split in rec["splits"].items():
            if reference in split and (k == "1" or not one_hop_only):
                rows.append((split[reference][field], f"{rec['name']} N{rec['n']} k{k} [{split['legs']}]"))
        for name, other in rec.get("others", {}).items():
            if reference in other:
                rows.append((other[reference][field], f"{rec['name']} N{rec['n']} {name}(s) [{other['rep']}]"))
    return rows


def _criterion(name: str, rows: Sequence[tuple[float, str]], note: str = "") -> common.Criterion:
    value, case = worst_of(rows)
    return common.Criterion(name, abs(value), LIMIT_RAD, "<=", case=case, unit="rad", note=note)


def _jump_rows(rows: Sequence[dict[str, Any]], key: str, axis: str) -> list[tuple[float, str]]:
    return [
        (row[key], f"{row['sweep']} x*={row['x']:.5g} {row['from']} -> {row['to']}")
        for row in rows
        if key in row and row["axis_of_sweep"] == axis
    ]


def build_criteria(
    gauss: Sequence[dict[str, Any]],
    disc: Sequence[dict[str, Any]],
    continuity: dict[str, list[dict[str, Any]]],
) -> list[common.Criterion]:
    gated = [r for r in gauss if r["group"] not in ("ideal_split", "a2")]
    ideal = [r for r in gauss if r["group"] == "ideal_split"]
    criteria: list[common.Criterion] = []
    for route in ("ASM", "Fresnel", "concentric"):
        plan = [r for r in gated if r["group"] == "plan" and r["route"] == route]
        criteria += [
            _criterion(f"계획 {route}: 분할 폐합 piston", closure_rows(plan, "piston")),
            _criterion(f"계획 {route}: 분할 폐합 RMS", closure_rows(plan, "rms")),
            _criterion(f"계획 {route}: 절대 piston vs ABCD Gouy (겹침)", reference_rows(plan, "vs_beam", "piston")),
            _criterion(f"계획 {route}: 절대 arg û vs ABCD Gouy", reference_rows(plan, "vs_beam", "axis")),
        ]
    criteria += [
        _criterion("가우시안 전 route: 분할 폐합 piston", closure_rows(gated, "piston")),
        _criterion("가우시안 전 route: 분할 폐합 RMS", closure_rows(gated, "rms")),
        _criterion(
            "가우시안 전 route: 절대 piston vs ABCD Gouy (겹침), Debye·a2 포함",
            reference_rows([r for r in gated if not r["name"].startswith("nonparaxial")], "vs_beam", "piston")
            + reference_rows(ideal, "vs_beam", "piston", one_hop_only=True),
            "비근축 사례는 닫힌 해가 진리가 아니므로 Rayleigh-Sommerfeld 줄에서 본다",
        ),
        _criterion(
            "가우시안 전 route: 절대 arg û vs ABCD Gouy, Debye·a2 포함",
            reference_rows([r for r in gated if not r["name"].startswith("nonparaxial")], "vs_beam", "axis")
            + reference_rows(ideal, "vs_beam", "axis", one_hop_only=True),
        ),
        _criterion("가우시안: piston vs Rayleigh-Sommerfeld", reference_rows(gated, "vs_rs", "piston")),
        _criterion("가우시안: RMS vs Rayleigh-Sommerfeld", reference_rows(gated, "vs_rs", "rms")),
        _criterion("가우시안: 파장 연속성 arg û 점프", _jump_rows(continuity["gauss"], "axis", "lambda")),
        _criterion("가우시안: 파장 연속성 겹침 piston", _jump_rows(continuity["gauss"], "piston", "lambda")),
        _criterion("가우시안: 파장 연속성 RMS", _jump_rows(continuity["gauss"], "rms", "lambda")),
    ]
    planes = _jump_rows(continuity["gauss"], "axis", "plane")
    if planes:
        criteria.append(_criterion("가우시안: 평면 연속성 arg û 점프 (계획 밖 추가)", planes))
    if ideal:
        note = "포물면 위상의 정확한 전파와 Fresnel 정의의 차이(w⁴/f³에 비례). 1구간과 at(s)는 위 행"
        criteria += [
            _criterion("이상 렌즈 틈을 나눈 hop: 폐합 piston", closure_rows(ideal, "piston"), note),
            _criterion("이상 렌즈 틈을 나눈 hop: 폐합 RMS", closure_rows(ideal, "rms"), note),
            _criterion("이상 렌즈 틈을 나눈 hop: 폐합 arg û", closure_rows(ideal, "axis"), note),
        ]
    near = "초점 심도 ±2배(AC-9의 정의), 평면파 ENPD 85"
    criteria += [
        _criterion("계획 Debye(원판): 분할 폐합 piston", closure_rows(disc, "piston"), near),
        _criterion("계획 Debye(원판): 분할 폐합 RMS", closure_rows(disc, "rms"), near),
        _criterion("계획 Debye(원판): piston vs Rayleigh-Sommerfeld", reference_rows(disc, "vs_rs", "piston"), near),
        _criterion("계획 Debye(원판): RMS vs Rayleigh-Sommerfeld", reference_rows(disc, "vs_rs", "rms"), near),
        _criterion("계획 Debye(원판): arg û vs Rayleigh-Sommerfeld", reference_rows(disc, "vs_rs", "axis"), near),
    ]
    focus = [r for r in disc if r["dz_over_focal_depth"] == 0.0]
    literal = [
        (wrap(r["splits"]["1"]["axis_rad"] - r["facts"]["literal_abcd_axis_rad"]), f"{r['name']} k1 [û − ABCD]")
        for r in focus
    ]
    rays = [(r["splits"]["1"]["vs_ray_axis"], f"{r['name']} k1 [{r['splits']['1']['legs']}]") for r in focus]
    for rec in (r for r in gauss if r["group"] == "a2"):
        criteria.append(
            common.Criterion(
                f"a2가 유리 안 Gouy를 버림: LA1131 w0 = {rec['w0_mm']:g} mm, 렌즈 뒤 면의 arg û vs ABCD",
                abs(rec["a2_axis_error_at_exit_rad"]),
                LIMIT_RAD,
                "<=",
                case=f"B = {rec['glass_B_reduced_mm']:.3f} mm",
                unit="rad",
                note="a2는 유리를 광선으로 옮겨 그 구간의 회절이 없다. 오차 ≈ B/zR",
            )
        )
    criteria += [
        _criterion(
            "계획 Debye(원판): 초점의 arg û vs ABCD Gouy, 계획 문구 그대로",
            literal,
            "렌즈 자체의 수차 piston이라 route 오차가 아니다: 광선 OPD 합산 행과 비교",
        ),
        _criterion(
            "계획 Debye(원판): 초점의 arg û vs ABCD Gouy + 광선 OPD piston",
            rays,
            "광선만으로 계산한 축 위 값(FFT, 파동 코드 없음). 기준 변경이므로 보고",
        ),
        _criterion("원판: 파장 연속성 arg û 점프", _jump_rows(continuity["disc"], "axis", "lambda")),
        _criterion("원판: 파장 연속성 겹침 piston", _jump_rows(continuity["disc"], "piston", "lambda")),
        _criterion("원판: 파장 연속성 RMS", _jump_rows(continuity["disc"], "rms", "lambda")),
    ]
    return criteria


def plan_findings(gauss: Sequence[dict[str, Any]]) -> list[str]:
    asm = next(r for r in gauss if r["name"] == "asm_w0.2_L100")
    return [
        (
            "계획의 Fresnel(w0 0.2 mm, 100 mm)은 0.6328 µm에서 Fresnel route가 아니다: zR = 198.6 mm라 pop4가 "
            f"ASM으로 보낸다(k = 1 다리 {asm['splits']['1']['legs']}). 같은 수치를 Fresnel1에 직접 넣은 사례와, "
            "실제로 Fresnel로 가는 사례(1.3 µm, L = 1000 mm 등)를 함께 돌렸다."
        ),
        (
            "계획의 ASM(w0 1 mm, 10 mm)의 Gouy는 2.0 mrad, 동심(f = 50, w0 1 mm, 30 mm)은 15 mrad라 0.05 rad "
            "한도로는 Gouy를 통째로 버려도 통과한다(음성 대조에 수치). 그래서 plan+ 묶음을 판정에 넣었다."
        ),
    ]


def _um(rows: Sequence[dict[str, Any]], value: Callable[[dict[str, Any]], float]) -> str:
    """``+50 µm 0.32, ...`` in order of the plane."""
    return ", ".join(f"{r['dz_um']:+g} µm {value(r):.2f}" for r in sorted(rows, key=lambda r: r["dz_um"]))


def session_note(rows: Sequence[dict[str, Any]]) -> str:
    """The user's path: where the intensity is wrong, how much, and whether anything tells the user."""

    def section(r: dict[str, Any]) -> float:
        return r["section_intensity_rel_l2"]

    disc = [r for r in rows if r["beam"] == "disc"]
    inside = [r for r in disc if r["path"] == "interior"]
    ends = [r for r in disc if r["path"] == "end"]
    control = [r for r in rows if r["beam"] == "gauss_control"]
    wrong = [r for r in disc if section(r) > LIMIT_RAD]
    codes = sorted({c for r in wrong for c in r["warnings"]})
    silent = not ({"energy_loss", "nyquist"} & set(codes))
    same = all(abs(section(r) - r["at_intensity_rel_l2"]) < 1e-3 for r in disc)
    radii = [r for r in inside if r["geometric_radius_mm"] > 0.0 and section(r) > LIMIT_RAD]
    worst_control = max((section(r) for r in control), default=math.nan)
    return (
        "v1.1 결함 가능성(사용자 확인 필요). AL100200G에 평면파 ENPD 85를 넣으면 v1.1 사용자 경로의 세기가 틀린다 "
        f"(Session.section_at과 cache.at{', 두 값은 같다' if same else ''}). 기준은 같은 시작 필드의 "
        "Rayleigh-Sommerfeld 직접 적분이고, 값은 x축 화소의 rel L2다. "
        f"범위 안 평면: {_um(inside, section)}. 범위 끝을 그 평면에 둔 경우: {_um(ends, section)}. "
        "그 평면들의 ISO 반경/기하 반경: "
        f"{_um(radii, lambda r: r['section_radius_wave_mm'] / r['geometric_radius_mm'])}. "
        f"경고는 {', '.join(codes) or '없음'}{'뿐이라 사용자는 알 수 없다' if silent else ''}. "
        f"같은 원뿔의 가우시안 대조군은 최대 {worst_control:.3f}. "
        f"판독 화소가 최소 {min((r['section_pixels'] for r in disc), default=0)}개까지 줄어드니 값은 크기로만 본다. "
        "AC-9의 원판 시험은 초점과 초점 심도 ±1배의 범위 안 평면만 읽는다(그 평면들은 여기서도 맞다)."
    )


def mechanism_note(rows: Sequence[dict[str, Any]]) -> list[str]:
    """What each change of the failing leg did, and the reading of it."""

    def label(r: dict[str, Any]) -> str:
        return f"{r['name'].split('_')[0]} {r['dz_um']:+g} µm"

    def chain(r: dict[str, Any], key: str) -> str:
        return " → ".join(f"{row['rms']:.3f}" for row in r[key])

    upsample = "; ".join(f"{label(r)}: {chain(r, 'upsample')} (×{r['upsample'][-1]['m']})" for r in rows)
    window = "; ".join(f"{label(r)}: {r['window'][0]['rms']:.3f} → {r['window'][-1]['rms']:.3f}" for r in rows)
    wider = "; ".join(f"{label(r)}: {chain(r, 'wider_sphere')}" for r in rows)
    pilot = "; ".join(f"{label(r)}: {chain(r, 'pilot')}" for r in rows)
    sampled = [r for r in rows if r["upsample"][-1]["rms"] <= LIMIT_RAD]
    still_wide = [r for r in rows if r["wider_sphere"][-1]["rms"] > LIMIT_RAD]
    still_pilot = [r for r in rows if r["pilot"][-1]["rms"] > LIMIT_RAD]
    return [
        (
            f"원인 실험 1(표본). 같은 평면, 같은 구간, 입력만 m배 촘촘하게 한 RMS: {upsample}. "
            + (
                "표본을 늘리면 고쳐지는 평면이 있다."
                if sampled
                else "빔을 가로지르는 화소를 늘려도 좋아지지 않으므로 표본 문제가 아니다. "
                "처음의 가설(빔 지름에 화소 약 9개)은 이 실험으로 틀렸다."
            )
        ),
        (
            "원인 실험 2(어떤 빛). 시작 평면에서 기준구에 대해 sinθ "
            "> 0.3인 빛을 창으로 지우고, 같은 필드의 직접 적분과 "
            f"비교한 RMS: {window}. 기준구에 비스듬한 빛이 잘못 옮겨진다. "
            "pop4._caustic_coupling이 들어오는 구간에 대해 "
            "적어 둔 J = 1/γ³와 같은 항으로 보이며, 나가는 구간에는 이 관문이 없다."
        ),
        (
            f"원인 실험 3(기준구). 같은 평면, 같은 필드, 기준구 반경만 ×1, 3, 10, 30, 100: {wider}. "
            + (
                "기준구를 넓히면 줄지만 "
                + ", ".join(label(r) for r in still_wide)
                + "는 ×100에서도 한도 밖이다. 잔차 기울기가 NA만큼 남아 축척 프레임의 4차 항이 맞지 않기 때문으로 "
                "본다(이 부분은 추론)."
                if still_wide
                else "기준구를 넓히면 모두 한도 안에 든다."
            )
        ),
        (
            "원인 실험 4(파일럿). pop4 그대로, 원판의 파일럿 w만 a의 1, 0.5, 1/3.03, 0.2배로 좁혀 전달 시작점을 "
            f"밀어낸 RMS: {pilot}. "
            + (
                "파일럿만 고쳐서는 " + ", ".join(label(r) for r in still_pilot) + "가 한도 안에 들지 않는다."
                if still_pilot
                else "파일럿만 고쳐도 한도 안에 든다."
            )
        ),
        (
            "E1i(F38)와의 관계: 기전이 둘이다. E1i의 전달은 잔차를 표본화하면 맞아지지만 여기는 표본을 늘려도 좋아지지 "
            "않는다. 또 여기는 a2가 없는 합성 구면에서도 재현되고 다리가 _split_at_region의 debye+asm+concentric이라 "
            "_out_reference와 단측 규칙을 지나지 않는다. 공통점은 전제 하나: 동심 구간이 빔보다 훨씬 좁은 기준구에서 "
            "시작한다는 것."
        ),
    ]


def boundary_note(rows: Sequence[dict[str, Any]]) -> str:
    """The clipped-Gaussian table, in words: worst RMS at any plane of each clip of each cone, and the smallest r/w from
    which every larger clip measured holds the limit."""
    parts = []
    bound = 0.0
    for cone in dict.fromkeys(r["cone"] for r in rows):
        chosen = [r for r in rows if r["cone"] == cone]
        cells = []
        worst_by_clip = {}
        for clip in dict.fromkeys(r["clip_over_w"] for r in chosen):
            same = [r for r in chosen if r["clip_over_w"] == clip]
            worst_by_clip[clip] = max(r["pop4_vs_exact"]["rms"] for r in same)
            sin3 = same[0]["stats"]["power_reference_sin_gt_0.3"]
            cells.append(
                f"r/w {clip:g}: {worst_by_clip[clip]:.3f} (잘린 전력 "
                f"{same[0]['power_cut']:.1%}, sinθ>0.3 빛 {sin3:.1%})"
            )
        parts.append(f"{cone}: " + ", ".join(cells))
        holding = math.inf
        for clip in sorted(worst_by_clip, reverse=True):
            if worst_by_clip[clip] > LIMIT_RAD:
                break
            holding = clip
        bound = max(bound, holding)
    return (
        "경계: 조리개로 자른 가우시안의 평면 ±30 zR 전체 최악 RMS. "
        + "; ".join(parts)
        + f". 측정한 두 원뿔에서 r/w ≥ {bound:g}이면 한도 안이다. 규칙 6은 r/w < 5인 면에 구경을 넣으므로 이런 빔이 "
        "실제로 생긴다. 규칙 9의 경로 밖 클리핑 기준 1 %는 r/w ≈ 1.52에 해당한다. route 제한이 필요하면 이 표가 근거다."
    )


def a2_note(rows: Sequence[dict[str, Any]]) -> str:
    """The a2 operator's axis error against the glass's own B/zR, width by width."""
    if not rows:
        return "a2 유리 안 Gouy: 이 실행에 없음."
    cells = ", ".join(
        f"w0 {r['w0_mm']:g} mm {abs(r['a2_axis_error_at_exit_rad']):.1e} "
        f"(B/zR {r['glass_B_reduced_mm'] / (math.pi * r['w0_mm'] ** 2 / (WL_HENE_UM * 1e-3)):.1e})"
        for r in rows
    )
    return (
        "a2 piston(RK1): a2는 유리를 광선으로 옮겨 유리 안 회절이 "
        "없으므로 그 구간의 Gouy를 버린다. LA1131 뒤 면의 arg û "
        f"오차: {cells} rad. 한도 0.05 rad는 w0 ≈ 0.12 mm이고, 게이트 장면(S-L, S-ML의 w0 1 mm)에서는 "
        "약 65배 아래다. 좁은 빔을 두꺼운 렌즈에 넣는 장면만 해당한다."
    )


def end_plane_note(rows: Sequence[dict[str, Any]]) -> str:
    """A hop from the lens exit is what a pipeline ending on that plane returns: not a construction of this script."""
    if not rows:
        return "구간 끝 평면 확인: 이 실행에 없음."
    identical = all(r["same_grid"] and r["end_vs_one_hop"]["rms"] < 1e-9 for r in rows)
    worst = max(r["end_vs_rs"]["rms"] for r in rows)
    return (
        "구간 끝 평면 확인: 범위 끝을 초점 뒤 평면에 둔 파이프라인의 at(s_end)는 렌즈 출구에서 한 번에 간 hop과 "
        + ("같은 필드다(같은 격자, RMS 차 1e-9 미만)" if identical else "다르다(detail 참조)")
        + f". 그 필드의 직접 적분 대비 RMS는 최대 {worst:.3f} rad. 브리지의 검출면이 이 경로를 탄다."
    )


def map_note(rows: Sequence[dict[str, Any]]) -> str:
    """The real lens, phase against the direct integral, by plane: the hop as built and the query inside the range."""
    if not rows:
        return "실제 렌즈 평면 지도: 이 실행에 없음."
    direct = _um(rows, lambda r: r["splits"]["1"]["vs_rs"]["rms"])
    inside = _um([r for r in rows if "at" in r["others"]], lambda r: r["others"]["at"]["vs_rs"]["rms"])
    return (
        f"실제 렌즈(AL100200G, ENPD 85)의 위상 RMS, 직접 적분 대비. 렌즈 출구에서 한 번에: {direct}. "
        f"범위 안 at(s): {inside}."
    )


def truth_note(rows: Sequence[dict[str, Any]]) -> str:
    """The same failure with no lens and no a2, against the exact integral: worst past and before the focus by cone."""
    if not rows:
        return "정확해 대조: 이 실행에 없음."
    cells = []
    for name in dict.fromkeys(r["name"] for r in rows):
        same = [r for r in rows if r["name"] == name]
        past = max((r["pop4_vs_exact"]["rms"] for r in same if r["dz_um"] > 0.0), default=math.nan)
        before = max((r["pop4_vs_exact"]["rms"] for r in same if r["dz_um"] < 0.0), default=math.nan)
        cells.append(f"{name.split('_')[0]}: 초점 뒤 {past:.3f}, 앞 {before:.3f}")
    reference = max(r["rs_vs_exact"]["rms"] for r in rows if r["rs_step_rad_per_px"] <= RS_STEP_OK_RAD)
    return (
        "렌즈와 a2 없이 참 원판의 정확한 적분과 대조해도 같다(최악 RMS): "
        + "; ".join(cells)
        + f". 2차원 직접 적분은 이 정확해와 RMS {reference:.1e} 안에서 맞아 기준으로 쓸 수 있다."
    )


def compact(obj: Any) -> Any:
    """``obj`` with its floats at five significant digits: the sidecar holds every case and must stay under 1 MB."""
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return float(f"{obj:.5g}") if math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {key: compact(value) for key, value in obj.items()}
    if isinstance(obj, list | tuple):
        return [compact(value) for value in obj]
    return obj


def vignette_note(disc: Sequence[dict[str, Any]]) -> list[str]:
    """Where the ray-only reference lost rays to an aperture of the lens, and what that means for it."""
    notes = []
    for wl in dict.fromkeys(r["wl_um"] for r in disc):
        fan = next(r["facts"]["ray_fan"] for r in disc if r["wl_um"] == wl)
        if fan["blocked_area_fraction"] > 0.0:
            notes.append(
                f"광선 기준의 범위: {wl:g} µm, ENPD 85에서 h > {fan['last_ray_mm']:.3f} mm의 광선(면적 "
                f"{fan['blocked_area_fraction']:.2%})이 면 "
                f"{fan['blocked_at_surfaces']}의 구경에 막힌다. 이 구경 반경은 "
                "설계 파장 0.532 µm의 주변 광선 높이와 같다. 파동 a2도 같은 구경으로 자르므로 광선 기준에서도 "
                "뺐다. 그 파장에서 원판의 가장자리는 광원이 아니라 이 구경이다."
            )
    return notes


def _worst(rec: dict[str, Any], field: str) -> float:
    return max(abs(s["closure"][field]) for s in rec["splits"].values() if "closure" in s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="forget this experiment's checkpoints first")
    args = parser.parse_args()
    quick = common.quick()
    ckpt = common.checkpoint("E1c")
    if args.fresh:
        ckpt.clear()
    grids = (128,) if quick else FIELD_GRIDS
    started = time.perf_counter()
    with common.cpu_slots(1):
        gauss: list[dict[str, Any]] = []
        cases = gaussian_cases(grids)
        for case in cases[:4] if quick else cases:
            for n_grid in case["grids"]:
                if quick:
                    n_grid = grids[0]
                key = {"rev": REV, "case": case["name"], "n": n_grid}
                rec = ckpt.get(key)
                if rec is None:
                    rec = ckpt.put(key, measure(case["build"](n_grid)))
                gauss.append({"name": case["name"], "group": case["group"], "route": case["route"], "n": n_grid, **rec})
        gauss += run_lens_gaussian(ckpt, (256,) if quick else (256, 512), quick)
        disc = run_disc_plan(ckpt, quick)
        end_plane = run_end_plane_check(ckpt, quick)
        disc_map = run_disc_map(ckpt, quick)
        truth = run_disc_truth(ckpt, quick)
        option = run_route_option(ckpt, quick)
        mechanism = run_mechanism(ckpt, quick)
        clipped = run_clipped_gaussian(ckpt, quick)
        soft = run_soft_cone(ckpt, quick)
        iris = run_ideal_lens_iris(ckpt, quick)
        session_path = run_session_path(ckpt, quick)
        continuity = run_continuity(ckpt, quick)
        pipeline = run_pipeline_checks(ckpt, quick)
        identity = run_angular_spectrum_identity()
        controls = run_negative_controls()
    criteria = build_criteria(gauss, disc, continuity)
    failed = [c for c in criteria if not c.passed]
    gaussian_gated_ok = not [c for c in failed if "가우시안" in c.name]
    literal = next(c for c in criteria if "계획 문구 그대로" in c.name)
    rayed = next(c for c in criteria if "광선 OPD piston" in c.name)
    a2_rows = [r for r in gauss if r["group"] == "a2"]
    jump = next(c for c in criteria if c.name == "원판: 파장 연속성 arg û 점프")
    jump_rms = next(c for c in criteria if c.name == "원판: 파장 연속성 RMS")
    soft_worst = max(r["pop4_vs_exact"]["rms"] for r in soft)
    soft_tight = max((row["rms"] for r in soft for row in r["pilot"][-1:]), default=math.nan)
    iris_worst = max(max(r["direct_vs_exact"]["rms"], r["at_vs_exact"]["rms"]) for r in iris)
    iris_over = _um(
        [r for r in iris if max(r["direct_vs_exact"]["rms"], r["at_vs_exact"]["rms"]) > LIMIT_RAD],
        lambda r: max(r["direct_vs_exact"]["rms"], r["at_vs_exact"]["rms"]),
    )
    option_worst = max(r["debye_then_asm"]["rms"] for r in option)
    option_cost = max(r["debye_then_asm"]["provisional_s"] / r["as_built"]["provisional_s"] for r in option)
    ideal_rows = "; ".join(
        f"{r['name']} N{r['n']}: piston {_worst(r, 'piston'):.3f}, "
        f"RMS {_worst(r, 'rms'):.3f}, arg û {_worst(r, 'axis'):.3f}"
        for r in gauss
        if r["group"] == "ideal_split" and r["n"] == max(grids)
    )
    notes = [
        *plan_findings(gauss),
        session_note(session_path),
        *mechanism_note(mechanism),
        boundary_note(clipped),
        (
            f"부드러운 가장자리(LED 원뿔의 raised cosine 20 %)도 원판 파일럿을 쓰면 최악 RMS {soft_worst:.3f}. "
            f"파일럿 w만 1/3.03배로 좁히면 {soft_tight:.3f}"
            + ("로 한도 안이다. " if soft_tight <= LIMIT_RAD else "로 여전히 한도 밖이다. ")
            + "게이트 장면의 LED는 가우시안 방출이라 해당 없지만 Lambertian LED에는 해당될 수 있다."
        ),
        "이상 렌즈 + 조리개(f/40, 파이프라인 경로)의 최악 RMS "
        f"{iris_worst:.3f}. 한도 초과 평면: {iris_over or '없음'}.",
        (
            f"route 제한의 값과 비용(plan 336, 사용자 판단용): 초점 뒤에 동심 구간 없이 ASM만 쓰면 "
            f"{max(r['dz_um'] for r in option):+g} µm까지 RMS "
            f"{option_worst:.3f}, N = 2048, 임시 시간 최대 ×{option_cost:.1f}. 공식 시간이 아니다."
        ),
        (
            f"원판의 Fresnel↔Debye 경계에서 arg û 점프 {jump.value:.3f}, RMS {jump_rms.value:.3f} rad. 균일 원판에서는 "
            "Fresnel이 자기 유효 한계에서 k·a⁴/(8R³)/3 ≈ 0.167 "
            "rad 틀리는 것이 그대로 점프가 된다. 가우시안은 같은 경계에서 "
            "빛이 안쪽에 모여 있어 한도 안이다."
        ),
        (
            "계획 문구 그대로의 '절대 arg û vs ABCD Gouy'는 ENPD 85 "
            f"초점에서 최대 {literal.value:.3f} rad로 한도를 넘지만 "
            "렌즈 자체의 수차 piston이다: 광선만으로 계산한 축 위 값과는 "
            f"{rayed.value:.1e} rad 차이다. 기준을 바꾼 것이므로 "
            "보고한다. 수차가 있는 렌즈의 기준은 ABCD Gouy + 광선 OPD piston이어야 한다."
        ),
        a2_note(a2_rows),
        end_plane_note(end_plane),
        map_note(disc_map),
        truth_note(truth),
        (
            "이상 렌즈 틈을 hop으로 나누면 포물면 위상의 정확한 전파와 Fresnel 정의가 섞여 w⁴/f³에 비례해 벌어진다"
            f"(k = 2, 5 최악): {ideal_rows}. 1구간과 at(s)는 ABCD와 맞으므로 "
            "수렴 빔 안에 면이 끼어 틈이 나뉠 때만 생길 수 있다(거울로는 시험하지 않았다)."
        ),
        *vignette_note(disc),
        "전역 위상 복구는 해당 없음: 원판의 실패는 piston을 빼도 RMS가 남고 세기도 틀린다.",
        (
            "사용자 결정 필요: (1) v1.1에서 평면파·하드 에지 빔의 "
            "초점 앞뒤 평면이 틀리는 것을 결함으로 인정할지, M1에서 "
            "route 제한으로 고칠지. (2) 그 전까지 간섭 판정 범위를 가우시안과 r/w 경계 안으로 제한할지. (3) E1c 계획 "
            "문구의 ABCD Gouy 기준을 위와 같이 바꿀지."
        ),
    ]
    summary = (
        "가우시안은 모든 route에서 절대 위상이 한도 안"
        if gaussian_gated_ok
        else "가우시안에서도 위상 한도 초과가 있음(criteria 참조)"
    )
    summary += (
        ", a2는 좁은 빔(w0 0.1 mm)에서 유리 안 Gouy로 초과, 평면파 원판은 초점 앞뒤 평면과 Fresnel/Debye 경계에서 초과"
        "(세기도 틀림, v1.1 결함 가능성): 사용자 결정 필요"
    )
    checked_range = {
        "lambda_um": [0.4, 1.7],
        "field_grid": list(grids),
        "gouy_rad": [0.002, 3.11],
        "beam_na_1_over_e2": [2e-4, 0.075],
        "hard_disc_na": [0.0125, 0.214],
        "clip_r_over_w": [1.0, 3.0],
        "dz_um_real_lens": [-1000.0, 1000.0],
        "paraxial_f_mm": [50.0, 200.0],
        "paraxial_w_mm": [0.2, 4.0],
        "not_checked": [
            "회전된 비점수차 pilot(주축이 격자축이 아닌 경우)",
            "거울·꺾임이 낀 구간(브리지 없이 합성 계만 사용, E1a·E1f가 본다)",
            "유리 내부 평면의 hop",
            "GSM(M² > 1)과 LED 전체 합",
            "N > 2048",
        ],
    }
    verdict = "합격" if not failed else "사용자 보고"
    common.write_detail(
        "E1c",
        compact(
            {
                "gaussian": gauss,
                "debye_disc_plan": disc,
                "end_plane_check": end_plane,
                "disc_map_real_lens": disc_map,
                "disc_truth": truth,
                "route_option": option,
                "mechanism": mechanism,
                "clipped_gaussian": clipped,
                "soft_cone": soft,
                "ideal_lens_iris": iris,
                "session_path": session_path,
                "continuity": continuity,
                "pipeline_checks": pipeline,
                "asm_axis_identity": identity,
            }
        ),
    )
    common.write_result(
        "E1c",
        verdict,
        summary,
        criteria,
        negative_controls=controls,
        checked_range=checked_range,
        params={
            "limit_rad": LIMIT_RAD,
            "splits": SPLITS,
            "gaussian_cases": len(gauss),
            "seconds": time.perf_counter() - started,
            "end_plane_check": end_plane,
            "pipeline_checks": pipeline,
            "session_path": session_path,
            "route_option": option,
        },
        notes_ko=notes,
    )
    print(f"E1c: {verdict}; {len(failed)} of {len(criteria)} criteria failed; {common.result_path('E1c')}")
    for c in criteria:
        print(f"  {'ok ' if c.passed else 'BAD'} {c.value:.3e} <= {c.limit:g}  {c.name}  [{c.case}]")
    for c in controls:
        print(f"  {'ok ' if c['ok'] else 'BAD'} control: {c['name']}: {c['observed']}")


if __name__ == "__main__":
    main()
