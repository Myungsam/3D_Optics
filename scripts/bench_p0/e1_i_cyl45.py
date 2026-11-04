"""E1i: root cause of the cyl45 oddity F38 (plan row at line 405, F38 at line 55, Q12 at line 913).

Re-run from a clean checkout (about 10 minutes, the AC suite under the counterfactual adds to that)::

    uv run python scripts/bench_p0/e1_i_cyl45.py --fresh --ac-under-cf

``src/`` never changes here. Everything that differs from v1.1 is a context-managed monkeypatch in this file, and the
result JSON says which number was measured under which patch. Sections are checkpointed; ``--fresh`` clears them.

What the sections establish
---------------------------
- ``reproduce``: F38 as written: rigid pose, tz = 45 ± 1e-10°, tz = 0, s = 2.7 width 1.178 vs 1.000.
- ``chain``: where the error is born, link by link: pilot right, a2 entry field right, a2 directly to the plane right,
  the concentric hop wrong; the scaling law ``1 + d/R``; the same transfer alone gives the right beam once its residual
  is sampled; the flip is the range boundary of ``PilotState.axes_angle_rad``.
- ``alternatives``: no bridge, no COORDBRK, no parser, no TOROIDAL, the user's ``Session``, the estimator, the grid.
- ``real_bridge``: cyl45 through the bench's own bridge (``proto.bridge``) against the file at the same s.
- ``impact``: how far it reaches: rotation scan, focus jump, a lens behind the cylinder, GSM, other sources, 45-940.
- ``counterfactual``: the a2 reference replaced (this file only): the anomaly goes, other lenses keep their bits.

Independent oracles, no ``optray`` code in either: :class:`Cylinder` (q parameters of a thick plano-convex cylinder) and
:func:`ray_moment` (second moment of a ray fan through circular faces; it sums rays and inverts nothing, so folds are
fine, and away from a focus it is the truth to well within the differences reported here).

Run under pytest as a plugin (``-p e1_i_cyl45`` with ``OPTRAY_E1I_CF=1``) it installs the counterfactual, which is how
``--ac-under-cf`` runs the physics AC and wave unit suites against it.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import common
import numpy as np
from proto.bridge import BenchOptions, BenchSource, BridgeRejected, build_path_system, whole_file
from proto.bridge import pipeline as bridge_pipeline
from scipy import ndimage

import optray.wave.pilot as pilot_mod
import optray.wave.pipeline as pl
import optray.wave.propagators.pop4 as pop4_mod
import optray.wave.surface_op.inverse_aim as ia
from optray.contracts.optics_types import Frame
from optray.contracts.source_imaging_types import LaserSource, PlaneWaveSource, PointSource
from optray.contracts.wave_types import FIELD_DTYPE, Field, GridSpec, Medium, PilotState, sphere_exact_phase
from optray.contracts.zmx_types import Decenter, LensSystem, build_system, make_surface, paraxial_surface
from optray.engine.session import Session
from optray.geometry.frames import _rotation, surface_frames
from optray.wave import fft as wfft
from optray.wave.pilot import is_in
from optray.wave.propagators.concentric import ConcentricTransfer
from tests.data.bench_scenes import Source as SceneSource

EXP = "E1i"
REV = 1  # part of every checkpoint key: bump when a section's code changes
SECTION_REV = {"real_bridge": 3}  # the only section through proto.bridge: it reruns when the bridge changes
EPS_DEG = 1e-10  # F38's perturbation of tz
GRID_F38 = GridSpec(n=256, preview_n=256, n_max=512)  # the grid F38 was measured on
GRID_USER = GridSpec()  # what Session uses
LIT_RADII = math.sqrt(math.log(1e3))  # support half-width of a TEM00 in w at a2's lit amplitude 1e-3
LAW_LIMIT = 0.03  # experiment-internal, not a plan limit: measured / predicted scale in the strongly aliased regime
CHAIN_LIMIT = 2e-3  # experiment-internal: a link of the chain counts as right when its widths are this close
AC_SUITE = (
    "tests/ac",
    "tests/decisions",
    "tests/integration/test_v11_golden.py",
    "tests/unit/wave",
    "tests/unit/sources",
    "tests/unit/imaging",
    "tests/unit/engine",
)

V11_REFERENCE = ia._out_reference
V11_REGION = pilot_mod.asm_region_s_mm
V11_ONTO = pop4_mod._onto_pilot_sphere


def pick(full: tuple, small: tuple) -> tuple:
    """The full parameter list, or the short one of a smoke test (``common.quick``)."""
    return small if common.quick() else full


# ---- systems and sources -------------------------------------------------------------------------------------------


def glass() -> Any:
    return pl._resolve("default_glass_provider")()


def load(name: str) -> LensSystem:
    return pl._resolve("load_zmx")(common.zmx_path(name)).system


def tz_system(tz: float) -> LensSystem:
    """cyl45.zmx with its COORDBRK pair set to ``tz`` degrees about z (the file holds 45 and −45, restored by order "
    "1)."""
    o = load("cyl45.zmx")
    s = list(o.surfaces)
    s[1] = replace(s[1], parm=((1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (5, tz), (6, 0.0)))
    s[4] = replace(s[4], parm=((1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0), (5, -tz), (6, 1.0)))
    return replace(o, surfaces=tuple(s))


def bare_cylinder() -> LensSystem:
    """The same cylinder from ``make_surface`` alone: no ZMX parser, no COORDBRK, nothing a bridge could touch."""
    tor = load("cyl45.zmx").surfaces[2]
    surfaces = (
        make_surface(0, "STANDARD", thickness=math.inf),
        make_surface(1, "TOROIDAL", curv=tor.curv, parm=tor.parm, thickness=3.0, glass_name="N-BK7", semi_diameter=6.0),
        make_surface(2, "STANDARD", thickness=40.0, semi_diameter=6.0),
        make_surface(3, "STANDARD", thickness=0.0),
    )
    return build_system(surfaces, wavelengths_um=load("cyl45.zmx").wavelengths_um, stop_index=1, enpd_mm=4.0)


def cylinder_plus_lens(f_mm: float = 50.0, gap_mm: float = 50.0, tail_mm: float = 100.0) -> LensSystem:
    """The cylinder, an air gap and an ideal lens: what a beam carries past the cylinder's own span."""
    bare = bare_cylinder()
    surfaces = (
        bare.surfaces[0],
        bare.surfaces[1],
        make_surface(2, "STANDARD", thickness=gap_mm, semi_diameter=6.0),
        paraxial_surface(3, f_mm, tail_mm),
        make_surface(4, "STANDARD", thickness=0.0),
    )
    return build_system(surfaces, wavelengths_um=bare.wavelengths_um, stop_index=1, enpd_mm=4.0)


def wavelength() -> float:
    return float(load("cyl45.zmx").wavelengths_um[0])


def n_bk7() -> float:
    return float(glass().indices(load("cyl45.zmx"), wavelength())[2])


def laser(w0: float | tuple[float, float] = 1.0, waist_s: float = -10.0, wl_um: float | None = None) -> LaserSource:
    pair = (w0, w0) if isinstance(w0, float | int) else w0
    return LaserSource(wavelength() if wl_um is None else wl_um, (float(pair[0]), float(pair[1])), waist_s, (1.0, 1.0))


def build(
    system: LensSystem, source: Any, grid: GridSpec = GRID_F38, *, preview: bool = False, **kw: Any
) -> tuple[pl._Build, pl.PipelineCache]:
    b = pl._Build(pl.WavePipeline(system, glass(), source, grid, **kw), None, preview)
    return b, b.run()


def interior(cache: pl.PipelineCache) -> pl._Interior:
    return next(p for p in cache._pieces if isinstance(p, pl._Interior))


def warn_codes(warnings: Any) -> list[str]:
    return sorted({w[0] for w in warnings})


# ---- independent oracles (no optray code) --------------------------------------------------------------------------


@dataclass(frozen=True)
class Cylinder:
    """Paraxial model of a plano-convex cylinder at s = 0, flat along its local x, powered along its local y, rotated by
    ``tz`` about z. ``q_axes`` are the reduced parameters ``q/n``: ``1/q′ = 1/q − (n−1)·c`` at the curved face,
    ``q + s/n`` in the glass, unchanged at the flat exit face."""

    n: float
    curv: float
    t: float
    wl_um: float
    w0: float
    waist_s: float

    def q_axes(self, s: float) -> tuple[complex, complex]:
        zr = math.pi * self.w0**2 / (self.wl_um * 1e-3)
        q0 = complex(-self.waist_s, zr)
        qp = 1.0 / (1.0 / q0 - (self.n - 1.0) * self.curv)
        d = s / self.n if s <= self.t else self.t / self.n + (s - self.t)
        return q0 + d, qp + d

    def radius(self, q: complex) -> float:
        return math.sqrt((self.wl_um * 1e-3) / (math.pi * -(1.0 / q).imag))

    def axis_widths(self, s: float) -> tuple[float, float]:
        qf, qp = self.q_axes(s)
        return self.radius(qf), self.radius(qp)

    def qinv_global(self, s: float, tz: float) -> np.ndarray:
        rot = _rot2(tz)
        qf, qp = self.q_axes(s)
        return rot @ np.diag([1.0 / qf, 1.0 / qp]) @ rot.T

    def widths_on(self, frame: Frame, s: float, tz: float) -> tuple[float, float]:
        """2σ radii of the beam along the frame's x and y axes (second moments add, ``w²/4`` per principal axis)."""
        rot = _rot2(tz)
        wf, wp = self.axis_widths(s)
        cov = rot @ np.diag([wf * wf, wp * wp]) @ rot.T
        m = np.asarray(frame.matrix, dtype=np.float64)
        ex, ey = m[:2, 0], m[:2, 1]
        return math.sqrt(float(ex @ cov @ ex)), math.sqrt(float(ey @ cov @ ey))


def _rot2(tz: float) -> np.ndarray:
    c, s = math.cos(math.radians(tz)), math.sin(math.radians(tz))
    return np.array([[c, -s], [s, c]])


def cyl_model(w0: float = 1.0, waist_s: float = -10.0) -> Cylinder:
    return Cylinder(n_bk7(), load("cyl45.zmx").surfaces[2].curv, 3.0, wavelength(), w0, waist_s)


def lens_behind(model: Cylinder, f_mm: float, gap_mm: float, s: float) -> tuple[float, float]:
    """Radii on plane s of the cylinder + air gap + ideal lens of :func:`cylinder_plus_lens`, by q parameters."""
    s_lens = model.t + gap_mm
    if s < s_lens:
        return model.axis_widths(s)
    qs = model.q_axes(s_lens)
    return tuple(model.radius(1.0 / (1.0 / q - 1.0 / f_mm) + (s - s_lens)) for q in qs)  # type: ignore[return-value]


def ray_moment(
    c1: float,
    t: float,
    c2: float,
    n: float,
    wl_um: float,
    w0: float,
    waist_s: float,
    planes: tuple[float, ...],
    rim: float,
    m: int = 20001,
) -> dict[float, float]:
    """2σ radius along the powered axis on each plane: a Gaussian-weighted ray fan through two faces of curvature
    ``c1`` at z = 0 and ``c2`` at z = t, air around index ``n``. No wave code and no inversion of the ray map."""
    zr = math.pi * w0 * w0 / (wl_um * 1e-3)
    z = abs(waist_s)
    w_in = w0 * math.sqrt(1.0 + (z / zr) ** 2)
    slope = z / (z * z + zr * zr)  # 1/R of the TEM00 at the first vertex plane
    y0 = np.linspace(-rim, rim, m)
    weight = np.exp(-2.0 * (y0 / w_in) ** 2)
    sy = y0 * slope
    cz = np.sqrt(1.0 - sy * sy)

    def face(y, zp, sy, cz, zv, c, n1, n2):
        if c == 0.0:
            d = (zv - zp) / cz
            y1, z1 = y + d * sy, np.full_like(y, zv)
            ny, nz = np.zeros_like(y), np.ones_like(y)
        else:
            r = 1.0 / c
            zc = zv + r
            oz = zp - zc
            b = y * sy + oz * cz
            root = np.sqrt(b * b - (y * y + oz * oz - r * r))
            d = -b - root if r > 0.0 else -b + root
            y1, z1 = y + d * sy, zp + d * cz
            ny, nz = -y1 * c, -(z1 - zc) * c
            flip = np.where(nz < 0.0, -1.0, 1.0)
            ny, nz = ny * flip, nz * flip
        ci = sy * ny + cz * nz
        mu = n1 / n2
        ct = np.sqrt(1.0 - mu * mu * (1.0 - ci * ci))
        return y1, z1, mu * sy + (ct - mu * ci) * ny, mu * cz + (ct - mu * ci) * nz

    y1, z1, s1, c_1 = face(y0, np.zeros_like(y0), sy, cz, 0.0, c1, 1.0, n)
    y2, z2, s2, c_2 = face(y1, z1, s1, c_1, t, c2, n, 1.0)
    out = {}
    for s in planes:
        yy = y1 + (s - z1) / c_1 * s1 if s < t else y2 + (s - z2) / c_2 * s2
        centre = float((weight * yy).sum() / weight.sum())
        out[s] = 2.0 * math.sqrt(float((weight * (yy - centre) ** 2).sum() / weight.sum()))
    return out


# ---- estimators ----------------------------------------------------------------------------------------------------


def moments(u: np.ndarray, dx: float, dy: float) -> dict[str, float]:
    """2σ radii along the grid axes, cross moment, power and centroid of ``|u|²`` on pitch (dx, dy)."""
    inten = np.abs(np.asarray(u, np.complex128)) ** 2
    ny, nx = inten.shape
    x = (np.arange(nx) - nx // 2) * dx
    y = (np.arange(ny) - ny // 2) * dy
    total = float(inten.sum())
    px, py = inten.sum(axis=0), inten.sum(axis=1)
    cx, cy = float(px @ x) / total, float(py @ y) / total
    sxx, syy = float(px @ (x - cx) ** 2) / total, float(py @ (y - cy) ** 2) / total
    sxy = float((y - cy) @ inten @ (x - cx)) / total
    return {
        "wx": 2.0 * math.sqrt(sxx),
        "wy": 2.0 * math.sqrt(syy),
        "sxy": sxy,
        "power": total * dx * dy,
        "cx": cx,
        "cy": cy,
    }


def field_moments(f: Field) -> dict[str, float]:
    return moments(f.u, f.dx, f.dy)


def field_vs_analytic(f: Field, model: Cylinder, s: float, tz: float) -> tuple[float, float]:
    """``(phase RMS in waves, intensity rel L2)`` of the whole field ``u·exp(iφ_ref)`` against the analytic astigmatic
    Gaussian at the same physical points. The phase RMS is weighted by the analytic intensity over its lit pixels (at
    least 1e-6 of its peak), piston removed."""
    x, y = pl._coords(f.u.shape, f.dx, f.dy)
    m = np.asarray(f.frame.matrix, dtype=np.float64)
    gx, gy = m[0, 0] * x + m[0, 1] * y, m[1, 0] * x + m[1, 1] * y
    qi = model.qinv_global(s, tz)
    k0 = f.k0_per_mm
    analytic = np.exp(-0.5j * k0 * (qi[0, 0] * gx * gx + (qi[0, 1] + qi[1, 0]) * gx * gy + qi[1, 1] * gy * gy))
    full = np.asarray(f.u, np.complex128) * np.exp(1j * pl._ref_phase(f, x, y))
    weight = np.abs(analytic) ** 2
    lit = weight >= 1e-6 * weight.max()
    w = weight[lit]
    unit = np.exp(1j * np.angle(full[lit] * np.conj(analytic[lit])))
    mean = (w * unit).sum() / w.sum()
    phase = np.angle(unit * np.conj(mean))
    rms = math.sqrt(float((w * phase * phase).sum() / w.sum())) / (2.0 * math.pi)
    inten = np.abs(np.asarray(f.u, np.complex128)) ** 2
    scaled = weight * (inten.sum() / weight.sum())
    return rms, float(np.linalg.norm(inten - scaled) / np.linalg.norm(scaled))


def rel_raw(a: Field, b: Field) -> float:
    """``‖u_a − u_b‖/‖u_a‖`` of the stored arrays as they are, F38's measure: NaN when the shapes differ. It ignores the
    pitch and the reference, so it is 0 only for the same stored field."""
    if a.u.shape != b.u.shape:
        return math.nan
    return float(np.linalg.norm(a.u - b.u) / np.linalg.norm(a.u))


def rel_intensity(a: Field, b: Field) -> float:
    """Intensity rel L2 of b on a's grid, linear interpolation at the same physical points (frames must be equal)."""
    ny, nx = a.u.shape
    x, y = pl._coords((ny, nx), a.dx, a.dy)
    yy, xx = np.meshgrid(y.ravel() / b.dy + b.u.shape[0] // 2, x.ravel() / b.dx + b.u.shape[1] // 2, indexing="ij")
    ib = ndimage.map_coordinates(np.abs(np.asarray(b.u, np.complex128)) ** 2, [yy, xx], order=1, mode="constant")
    ia_ = np.abs(np.asarray(a.u, np.complex128)) ** 2
    return float(np.linalg.norm(ia_ - ib) / np.linalg.norm(ia_))


def pilot_widths(p: PilotState) -> tuple[float, float]:
    """Marginal 1/e² radii of a pilot along its frame axes."""
    b = np.linalg.inv(-np.linalg.inv(np.asarray(p.Q)).imag)
    return math.sqrt(p.wl0_mm / math.pi * b[0, 0]), math.sqrt(p.wl0_mm / math.pi * b[1, 1])


def plane_row(cache: pl.PipelineCache, s: float, model: Cylinder, tz: float, *, widths=None) -> dict[str, Any]:
    """One section of a cylinder against the analytic beam."""
    f = cache.at(s)
    m = field_moments(f)
    ax, ay = model.widths_on(f.frame, s, tz) if widths is None else widths
    rms, rel = field_vs_analytic(f, model, s, tz) if widths is None else (math.nan, math.nan)
    return {
        "s": s,
        "rep": f.representation,
        "ref_R": f.ref_R,
        "shape": list(f.u.shape),
        "dx": f.dx,
        "dy": f.dy,
        "wx": m["wx"],
        "wy": m["wy"],
        "sxy": m["sxy"],
        "power": m["power"],
        "ax": ax,
        "ay": ay,
        "err": max(abs(m["wx"] / ax - 1.0), abs(m["wy"] / ay - 1.0)),
        "rms_waves": rms,
        "rel_I": rel,
        "warn": warn_codes(cache.warnings_at(s)),
    }


# ---- the reference under test and its counterfactual -----------------------------------------------------------------


def counterfactual_reference(pilot: PilotState) -> tuple[str, tuple[float, float] | None]:
    """a2's output reference with the two faults of ``inverse_aim._out_reference`` removed; the same as v1.1 otherwise.

    When an axis lies in its own near field, or the pilot's axes are rotated and its radii differ, the radii are the
    true wavefront radii along the frame axes, ``n/Re(Q⁻¹)_ii``, not ``s − s_waist_i`` along the principal axes."""
    if is_in(pilot):
        return "plane", None
    radii = [pilot.s_mm - sw for sw in pilot.s_waist_mm]
    near = any(abs(r) <= z for r, z in zip(radii, pilot.zR_mm, strict=True))
    differ = abs(radii[0] - radii[1]) > ia.ISOTROPY_SNAP_REL * max(abs(radii[0]), abs(radii[1]))
    if not (near or (pilot.axes_angle_rad != 0.0 and differ)):
        return V11_REFERENCE(pilot)
    curv = np.linalg.inv(np.asarray(pilot.Q)).real
    return "sphere_exact", tuple(  # type: ignore[return-value]
        pilot.n / float(curv[i, i]) if abs(float(curv[i, i])) > 1e-14 else 1e14 for i in (0, 1)
    )


def _region_without_near_axis(pilot: PilotState) -> tuple[float, float]:
    """The second counterfactual's ASM region: an axis in its own near field does not widen it (true radii make the
    concentric leg valid there). Otherwise v1.1's."""
    sw, zr = pilot.s_waist_mm, pilot.zR_mm
    near = [abs(pilot.s_mm - w) <= z for w, z in zip(sw, zr, strict=True)]
    if near[0] != near[1]:
        i = 1 if near[0] else 0
        return sw[i] - zr[i], sw[i] + zr[i]
    return V11_REGION(pilot)


def _onto_keeping_true_radii(field: Field, pilot: PilotState, kind: str) -> Field:
    if field.representation == "sphere_exact":
        near = [abs(field.s_mm - w) <= z for w, z in zip(pilot.s_waist_mm, pilot.zR_mm, strict=True)]
        if near[0] != near[1]:
            return field
    return V11_ONTO(field, pilot, kind)


@contextlib.contextmanager
def patched_reference(reference: Callable[[PilotState], tuple[str, Any]]) -> Iterator[None]:
    """``inverse_aim._out_reference`` replaced. A cache's interior planes run a2 on first use, so query inside."""
    old = ia._out_reference
    ia._out_reference = reference
    try:
        yield
    finally:
        ia._out_reference = old


@contextlib.contextmanager
def counterfactual(route_too: bool = False) -> Iterator[None]:
    """CF1: the true reference. ``route_too`` = CF2: also the ASM region of a beam with one near-field axis."""
    with patched_reference(counterfactual_reference):
        if not route_too:
            yield
            return
        pilot_mod.asm_region_s_mm = _region_without_near_axis
        pop4_mod.asm_region_s_mm = _region_without_near_axis
        pop4_mod._onto_pilot_sphere = _onto_keeping_true_radii
        try:
            yield
        finally:
            pilot_mod.asm_region_s_mm = V11_REGION
            pop4_mod.asm_region_s_mm = V11_REGION
            pop4_mod._onto_pilot_sphere = V11_ONTO


def pytest_configure(config: Any) -> None:
    """Plugin hook of ``--ac-under-cf``: install CF1 for the whole session and leave a trace that it really ran."""
    if os.environ.get("OPTRAY_E1I_CF") != "1":
        return
    marker = os.environ.get("OPTRAY_E1I_CF_LOG")

    def logged(pilot: PilotState) -> tuple[str, Any]:
        if marker:
            Path(marker).write_text("called", encoding="utf-8")
        return counterfactual_reference(pilot)

    ia._out_reference = logged


# ---- F38's own bridge prototype (verify_c/bridge3.py), kept to reproduce its numbers; not the bench's bridge --------


def _euler(rm: np.ndarray) -> tuple[float, float, float]:
    b = math.atan2(rm[0, 2], math.hypot(rm[0, 0], rm[0, 1]))
    if math.hypot(rm[0, 0], rm[0, 1]) < 1e-12:
        a, c = math.atan2(rm[2, 1], rm[1, 1]), 0.0
    else:
        a, c = math.atan2(-rm[1, 2], rm[2, 2]), math.atan2(-rm[0, 1], rm[0, 0])
    return math.degrees(a), math.degrees(b), math.degrees(c)


def to_path(orig: LensSystem, pose_m: np.ndarray) -> tuple[LensSystem, float]:
    """The system rebuilt from its surface frames carried through a rigid pose and back (round-off only), every surface
    with its own ``before``/``after``; also the largest frame difference to the original."""
    frames = [np.asarray(f.matrix, dtype=float) for f in surface_frames(orig)]
    inv = np.eye(4)
    inv[:3, :3] = pose_m[:3, :3].T
    inv[:3, 3] = -pose_m[:3, :3].T @ pose_m[:3, 3]
    posed = [inv @ (pose_m @ f) if np.all(np.isfinite(f)) else f for f in frames]
    keep = [k for k in range(1, len(orig.surfaces)) if orig.surfaces[k].kind != "COORDBRK"]
    out = [replace(orig.surfaces[0], index=0)]
    prev = np.eye(4)
    index_of = {k: j + 1 for j, k in enumerate(keep)}
    for j, k in enumerate(keep):
        f = posed[k]
        rel = np.linalg.inv(prev) @ f
        a, b, c = _euler(rel[:3, :3])
        before = Decenter(float(rel[0, 3]), float(rel[1, 3]), a, b, c, 0)
        if j + 1 < len(keep):
            dv = posed[keep[j + 1]][:3, 3] - f[:3, 3]
            t = float(np.linalg.norm(dv))
            if t > 1e-13:
                loc = f[:3, :3].T @ (dv / t)
                b2 = math.atan2(loc[0], math.hypot(loc[1], loc[2]))
                a2 = math.atan2(-loc[1], loc[2])
                after = Decenter(0.0, 0.0, math.degrees(a2), math.degrees(b2), 0.0, 0)
                q = f.copy()
                q[:3, :3] = f[:3, :3] @ _rotation(0, after.tx_deg) @ _rotation(1, after.ty_deg)
            else:
                t, after, q = 0.0, Decenter(0.0, 0.0, 0.0, 0.0, 0.0, 0), f.copy()
            nxt = q.copy()
            nxt[:3, 3] = q[:3, 3] + q[:3, 2] * t
        else:
            t, after, nxt = 0.0, None, f
        out.append(replace(orig.surfaces[k], index=j + 1, before=before, after=after, thickness=t))
        prev = nxt
    system = replace(orig, surfaces=tuple(out), stop_index=index_of.get(orig.stop_index, 1))
    rebuilt = [np.asarray(f.matrix, dtype=float) for f in surface_frames(system)]
    err = max(float(np.abs(rebuilt[j + 1][:3, :] - frames[k][:3, :]).max()) for j, k in enumerate(keep))
    return system, err


def pose(rx: float, ry: float, rz: float, t: tuple[float, float, float]) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = _rotation(0, rx) @ _rotation(1, ry) @ _rotation(2, rz)
    m[:3, 3] = t
    return m


POSES = {
    "I": np.eye(4),
    "gen": pose(33.0, 47.0, -112.0, (500.0, -400.0, 300.0)),
    "ry90": pose(0.0, 90.0, 0.0, (0.0, 0.0, 0.0)),
    "rx180": pose(180.0, 0.0, 0.0, (120.0, 0.0, 0.0)),
}
POSE_PLANES = (0.75, 1.5, 3.0, 13.0, 23.0, 43.0)  # F38's fractions of each gap


def pose_table(tz: float) -> list[dict[str, Any]]:
    """Each rigid pose against the system without one, on the same s."""
    original = tz_system(tz)
    _, c0 = build(original, laser())
    rows = []
    for name, m in pick(tuple(POSES.items()), (("gen", POSES["gen"]),)):
        system, frame_err = to_path(original, m)
        _, c1 = build(system, laser())
        entry0, entry1 = interior(c0).entry(0)[0], interior(c1).entry(0)[0]
        planes = []
        for s in POSE_PLANES:
            a, b = c0.at(s), c1.at(s)
            planes.append(
                {
                    "s": s,
                    "rel_raw": rel_raw(a, b),
                    "same_pitch": math.isclose(a.dx, b.dx, rel_tol=1e-9),
                    "rel_intensity": rel_intensity(a, b),
                    "ref_R": a.ref_R,
                    "ref_R_posed": b.ref_R,
                }
            )
        q0, q1 = np.linalg.inv(entry0.pilot.Q).real, np.linalg.inv(entry1.pilot.Q).real
        rows.append(
            {
                "pose": name,
                "tz": tz,
                "frame_err_mm": frame_err,
                "entry_ref_R": entry0.field.ref_R,
                "entry_ref_R_posed": entry1.field.ref_R,
                "a_minus_d": float(q0[0, 0] - q0[1, 1]),
                "a_minus_d_posed": float(q1[0, 0] - q1[1, 1]),
                "angle_deg": math.degrees(entry0.pilot.axes_angle_rad),
                "angle_deg_posed": math.degrees(entry1.pilot.axes_angle_rad),
                "planes": planes,
            }
        )
    return rows


# ---- sections ------------------------------------------------------------------------------------------------------


def section_reproduce() -> dict[str, Any]:
    rows = []
    fields: dict[float, dict[float, Field]] = {}
    model = cyl_model()
    for tz in pick((0.0, 30.0 - EPS_DEG, 30.0, 30.0 + EPS_DEG, 45.0 - EPS_DEG, 45.0, 45.0 + EPS_DEG), (0.0, 45.0)):
        _, c = build(tz_system(tz), laser())
        entry, _ = interior(c).entry(0)
        fields[tz] = {}
        for s in (1.5, 2.7):
            row = plane_row(c, s, model, tz)
            row.update(
                tz=tz,
                entry_ref_R=entry.field.ref_R,
                entry_angle_deg=math.degrees(entry.pilot.axes_angle_rad),
                entry_s_waist=entry.pilot.s_waist_mm,
            )
            rows.append(row)
            fields[tz][s] = c.at(s)
    pairs = []
    for label, lo, hi in (("45", 45.0 - EPS_DEG, 45.0 + EPS_DEG), ("30", 30.0 - EPS_DEG, 30.0 + EPS_DEG)):
        if lo in fields and hi in fields:
            for s in (1.5, 2.7):
                a, b = fields[lo][s], fields[hi][s]
                pairs.append(
                    {
                        "around": label,
                        "s": s,
                        "rel_raw": rel_raw(a, b),
                        "rel_intensity": rel_intensity(a, b),
                        "ref_R_lo": a.ref_R,
                        "ref_R_hi": b.ref_R,
                        "wx_lo": field_moments(a)["wx"],
                        "wx_hi": field_moments(b)["wx"],
                    }
                )
    return {"tz_rows": rows, "tz_pairs": pairs, "poses": pose_table(45.0), "poses_tz0": pose_table(0.0)}


def concentric_alone(nx: int, ny: int = 128, rx: float | None = None, d: float = 2.7) -> dict[str, Any]:
    """The concentric transfer by itself on an analytic input: flat along x, on the reference along y, with the
    reference radii a2 gives at the entry plane (``rx`` = n·10 mm unless given). ``nx`` samples the residual's chirp."""
    n, wl = n_bk7(), wavelength()
    model = cyl_model()
    qf, qp = model.q_axes(0.0)
    ry = n / (1.0 / qp).real
    rx = n * 10.0 if rx is None else rx
    half = 3.0
    dx, dy = 2.0 * half / nx, 2.0 * half / ny
    x = ((np.arange(nx) - nx // 2) * dx)[None, :]
    y = ((np.arange(ny) - ny // 2) * dy)[:, None]
    k0 = 2.0 * math.pi / (wl * 1e-3)
    full_phase = sphere_exact_phase(np.zeros_like(x), y, (rx, ry), k0, n)
    u = np.exp(-(x * x + y * y)) * np.exp(1j * (full_phase - sphere_exact_phase(x, y, (rx, ry), k0, n)))
    frame = pl._frame(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.zeros(3))
    field = Field(u.astype(FIELD_DTYPE), dx, dy, wl, n, 0.0, "sphere_exact", None, (rx, ry), frame)
    pilot = PilotState(np.diag([qf, qp]).astype(np.complex128), 0.0, n, wl, frame)
    res = ConcentricTransfer()(field, pilot, d, Medium(n, "N-BK7"))
    m = field_moments(res.field)
    wfft.clear_caches()
    h = LIT_RADII
    return {
        "nx": nx,
        "ny": ny,
        "rx": rx,
        "dx_out": res.field.dx,
        "wx": m["wx"],
        "wy": m["wy"],
        "wy_truth": model.axis_widths(d)[1],
        "scale": (rx + d) / rx,
        "predicted_step_rad": k0 * n * h * dx / abs(rx),
        "nyquist_ratio": res.diagnostics["nyquist_ratio"],
        "warn": warn_codes(res.warnings),
    }


def flip_table() -> list[dict[str, Any]]:
    """``PilotState`` alone: which radius ``_out_reference`` puts on frame x, either side of a principal angle."""
    n, wl = n_bk7(), wavelength()
    model = cyl_model()
    frame = pl._frame(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.zeros(3))
    rows = []
    for th in (0.0, 30.0 - EPS_DEG, 30.0, 30.0 + EPS_DEG, 45.0 - EPS_DEG, 45.0, 45.0 + EPS_DEG, 60.0, 90.0):
        rot = _rot2(th)
        qf, qp = model.q_axes(0.0)
        q = rot @ np.diag([qf, qp]) @ rot.T
        p = PilotState(q.astype(np.complex128), 0.0, n, wl, frame)
        rep, ref = V11_REFERENCE(p)
        _, ref_cf = counterfactual_reference(p)
        rows.append(
            {
                "theta_deg": th,
                "axes_angle_deg": math.degrees(p.axes_angle_rad),
                "s_waist": p.s_waist_mm,
                "rep": rep,
                "ref_R": ref,
                "ref_R_counterfactual": ref_cf,
            }
        )
    return rows


def section_chain() -> dict[str, Any]:
    model = cyl_model()
    out: dict[str, Any] = {}

    # Link 0: frames and chief ray of the system against the formula of the rotated cylinder.
    rows = []
    for tz in pick((0.0, 30.0, 45.0), (0.0, 45.0)):
        b, c = build(tz_system(tz), laser())
        m = np.asarray(surface_frames(tz_system(tz))[2].matrix, dtype=float)
        rot = _rot2(tz)
        chief_off = float(np.abs(b.chief.pos[:, 0, :2]).max())
        widths = []
        for s in pick((0.5, 1.5, 2.7, 3.0, 3.5, 10.0, 20.0, 43.0), (2.7, 43.0)):
            p = c.pilot_at(s)
            ax, ay = model.widths_on(p.frame, s, tz)
            px, py = pilot_widths(p)
            widths.append(max(abs(px / ax - 1.0), abs(py / ay - 1.0)))
        rows.append(
            {
                "tz": tz,
                "frame_err": float(np.abs(m[:2, :2] - rot).max()),
                "chief_off_axis_mm": chief_off,
                "pilot_vs_analytic_rel": max(widths),
            }
        )
    out["pilot"] = rows

    # Links 1-3 on the build's own objects: entry plane, a2 straight to the plane, the hop.
    rows = []
    for tz in pick((0.0, 30.0, 45.0), (0.0, 45.0)):
        _, c = build(tz_system(tz), laser())
        inner = interior(c)
        res, hop = inner.entry(0)
        entry = res.field
        m0 = field_moments(entry)
        ax, ay = model.widths_on(entry.frame, 0.0, tz)
        rms, rel = field_vs_analytic(entry, model, 0.0, tz)
        near = [abs(res.pilot.s_mm - w) <= z for w, z in zip(res.pilot.s_waist_mm, res.pilot.zR_mm, strict=True)]
        ratio = float(res.diagnostics["nyquist_ratio"])
        row = {
            "tz": tz,
            "entry_rep": entry.representation,
            "entry_ref_R": entry.ref_R,
            "entry_grid": list(entry.u.shape),
            "entry_err": max(abs(m0["wx"] / ax - 1.0), abs(m0["wy"] / ay - 1.0)),
            "entry_rms_waves": rms,
            "entry_rel_I": rel,
            "nyquist_ratio": ratio,
            "n_needed_per_axis": int(math.ceil(entry.u.shape[1] * ratio)),
            "lit_step_rad": pop4_mod.lit_phase_step(entry.u),
            "pilot_s_waist": res.pilot.s_waist_mm,
            "pilot_zR": res.pilot.zR_mm,
            "axis_in_own_near_field": near,
            "true_radius_flat": 1.0 / (1.0 / model.q_axes(0.0)[0]).real * model.n,
            "planes": [],
        }
        for s in (1.5, 2.7):
            direct = inner.build(inner.a2_s(s))(*inner.start).field
            md = field_moments(direct)
            ax, ay = model.widths_on(direct.frame, s, tz)
            legs: list = []
            d = inner.gap(s)[1]
            hopped = replace(hop, record=legs)(res.field, res.pilot, d, inner.gaps[0][1]).field
            mh = field_moments(hopped)
            lo, hi = pilot_mod.asm_region_s_mm(res.pilot)
            row["planes"].append(
                {
                    "s": s,
                    "a2_direct_err": max(abs(md["wx"] / ax - 1.0), abs(md["wy"] / ay - 1.0)),
                    "a2_direct_wx": md["wx"],
                    "hop_legs": [leg[0] for leg in legs],
                    "hop_wx": mh["wx"],
                    "hop_wy": mh["wy"],
                    "analytic": [ax, ay],
                    "hop_dx_over_entry": hopped.dx / entry.dx,
                    "hop_scale_predicted": (entry.ref_R[0] + d) / entry.ref_R[0],
                    "hop_wx_px": mh["wx"] / hopped.dx,
                    "entry_wx_px": m0["wx"] / entry.dx,
                    "plane_inside_asm_region": bool(lo <= s <= hi),
                }
            )
        rows.append(row)
    out["links"] = rows

    # The law: width = w·(1 + d/R) with R the reference radius, whatever makes that radius.
    rows = []
    n = model.n
    for zw in pick((-1.0, -2.0, -5.0, -10.0, -20.0, -50.0, -100.0, -1000.0, 0.0, 50.0), (-10.0,)):
        m_ = cyl_model(waist_s=zw)
        _, c = build(tz_system(0.0), laser(waist_s=zw))
        row: dict[str, Any] = {"waist_s": zw, "zR_air": math.pi / (wavelength() * 1e-3)}
        for s, r in ((2.7, n * abs(zw)), (43.0, abs(zw) + 3.0 / n)):
            f = c.at(s)
            w = field_moments(f)["wx"]
            d = s if s < 3.0 else s - 3.0
            truth = m_.axis_widths(s)[0]
            pred = truth * (1.0 + d / r) if r > 0.0 else math.nan
            row[f"s{s:g}"] = {
                "wx": w,
                "truth": truth,
                "predicted": pred,
                "ratio_to_pred": w / pred if r > 0.0 else math.nan,
                "err_to_truth": w / truth - 1.0,
                "ref_R": f.ref_R,
                "rep": f.representation,
            }
        rows.append(row)
    out["waist_scan"] = rows

    # The same on the user's grid, which refines up to its cap: where does the defect start?
    rows = []
    cases = (
        (0.5, -2.0),
        (0.5, -5.0),
        (0.5, -10.0),
        (1.0, -10.0),
        (1.0, -20.0),
        (1.0, -50.0),
        (1.0, -100.0),
        (1.0, -200.0),
    )
    for w0, zw in pick(cases, ((1.0, -10.0),)):
        m_ = cyl_model(w0=w0, waist_s=zw)
        _, c = build(tz_system(0.0), laser(w0=w0, waist_s=zw), GRID_USER)
        zr_air = math.pi * w0 * w0 / (wavelength() * 1e-3)
        rows.append(
            {
                "w0": w0,
                "waist_s": zw,
                "zR_over_z": zr_air / abs(zw),
                "err_flat_s2.7": field_moments(c.at(2.7))["wx"] / m_.axis_widths(2.7)[0] - 1.0,
                "err_flat_s43": field_moments(c.at(43.0))["wx"] / m_.axis_widths(43.0)[0] - 1.0,
                "grid": list(c.at(43.0).u.shape),
                "warn": warn_codes(c.warnings_at(43.0)),
            }
        )
    out["waist_scan_user"] = rows

    # Planted radii: the same law for a radius nothing physical produced.
    rows = []
    for rx in pick((n * 5.0, n * 20.0), (n * 5.0,)):
        with patched_reference(lambda p, r=rx: ("sphere_exact", (r, p.s_mm - p.s_waist_mm[1]))):
            _, c = build(tz_system(0.0), laser())
            w = field_moments(c.at(2.7))["wx"]
        rows.append({"planted_rx": rx, "wx": w, "predicted": 1.0 + 2.7 / rx})
    out["planted"] = rows

    # Sampling: the per-pixel step decides, seen along w0 at a fixed distance.
    rows = []
    for w0 in pick((0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0), (1.0,)):
        m_ = cyl_model(w0=w0)
        row = {"w0": w0}
        for label, grid in (("f38", GRID_F38), ("user", GRID_USER)):
            _, c = build(tz_system(0.0), laser(w0=w0), grid)
            inner_res = interior(c).entry(0)[0]
            s_rows = {}
            for s in (2.7, 43.0):
                f = c.at(s)
                mo = field_moments(f)
                truth = m_.axis_widths(s)
                s_rows[f"s{s:g}"] = {
                    "wx": mo["wx"],
                    "wy": mo["wy"],
                    "truth": list(truth),
                    "err_flat": mo["wx"] / truth[0] - 1.0,
                    "err_power": mo["wy"] / truth[1] - 1.0,
                    "rep": f.representation,
                    "power": mo["power"],
                    "warn": warn_codes(c.warnings_at(s)),
                }
            row[label] = {
                "entry_rep": inner_res.field.representation,
                "entry_ref_R": inner_res.field.ref_R,
                "entry_dx": inner_res.field.dx,
                "entry_ratio": float(inner_res.diagnostics["nyquist_ratio"]),
                **s_rows,
            }
        rows.append(row)
    out["w0_scan"] = rows

    # The transfer alone, sampling swept; a true radius needs no sampling at all.
    out["concentric_sweep"] = [
        concentric_alone(nx) for nx in pick((256, 512, 1024, 2048, 4096, 8192, 16384), (256, 8192))
    ]
    out["concentric_true_radius"] = concentric_alone(256, rx=n / (1.0 / cyl_model().q_axes(0.0)[0]).real)
    out["flip"] = flip_table()
    return out


def session_rows(
    system: LensSystem, source: Any, planes: tuple[float, ...], timeout_s: float = 1200.0
) -> list[dict[str, Any]]:
    """The user's own path: ``Session`` (preview, then full, GridSpec() defaults) and its ``section_at``.
    ``source=None`` keeps the default a lens opens with (w0 = ENPD/2, waist at the SURF 1 vertex)."""
    sess = Session()
    try:
        gen = sess.set_system(system)
        if source is not None:
            gen = sess.set_source(source)
        deadline = time.monotonic() + timeout_s
        while True:
            st = sess.cache_status()
            if st.generation == gen and st.state in ("ready", "failed", "cancelled"):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(str(st))
            time.sleep(0.05)
        if st.state != "ready":
            raise RuntimeError(f"session build ended {st.state}: {st.message}")
        src = sess.source
        rows = []
        for s in planes:
            r = sess.section_at(s)
            m = moments(np.sqrt(np.asarray(r.wave)), r.dx_mm, r.dy_mm)
            rows.append(
                {
                    "s": s,
                    "wave": list(r.radius_wave_mm),
                    "ideal": list(r.radius_ideal_mm),
                    "own_moments": [m["wx"], m["wy"]],
                    "shape": list(r.wave.shape),
                    "is_preview": r.is_preview,
                    "warn": warn_codes(r.warnings),
                    "w0": list(src.w0_mm),
                    "waist_s": src.waist_s_mm,
                    "m2": list(src.m2),
                }
            )
        return rows
    finally:
        sess.close()


def changed_since_v11() -> list[str]:
    done = subprocess.run(
        ["git", "diff", "--name-only", "v1.1", "--", "src/optray"],
        cwd=common.REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in done.stdout.splitlines() if line]


def bridge_table(tz: float) -> list[dict[str, Any]]:
    """cyl45 through ``proto.bridge`` (a whole-file span, no extent apertures, as E1a and B′) in each rigid pose,
    against the file at the same s. The source's waist stays 10 mm before SURF 1 in the posed frame."""
    original = tz_system(tz)
    source = laser()
    _, c0 = build(original, source)
    options = BenchOptions(extent_apertures=False)
    rows = []
    for name, m in pick(tuple(POSES.items()), (("gen", POSES["gen"]),)):
        waist = m @ pose(0.0, 0.0, 0.0, (0.0, 0.0, -10.0))
        path = build_path_system([whole_file(original, m)], BenchSource(source, waist), options)
        if isinstance(path, BridgeRejected):
            rows.append({"pose": name, "tz": tz, "rejected": path.code, "reason": path.reason})
            continue
        c1 = bridge_pipeline(path, GRID_F38).build_cache()
        planes = []
        for s in POSE_PLANES:
            a, b = c0.at(s), c1.at(s)
            planes.append(
                {
                    "s": s,
                    "rel_raw": rel_raw(a, b),
                    "rel_intensity": rel_intensity(a, b),
                    "ref_R": a.ref_R,
                    "ref_R_bridge": b.ref_R,
                }
            )
        rows.append({"pose": name, "tz": tz, "planes": planes})
    return rows


def bridge_random(tz: float, n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Seeded random rigid poses through ``proto.bridge``, the file against the bridge at s = 1.5 in the glass: does a
    pose push tz = 45 across the range boundary of ``axes_angle_rad``? Four fixed poses cannot say."""
    original = tz_system(tz)
    source = laser()
    a = build(original, source)[1].at(1.5)
    options = BenchOptions(extent_apertures=False)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n):
        rx, ry, rz = (float(v) for v in rng.uniform(-180.0, 180.0, 3))
        shift = tuple(float(v) for v in rng.uniform(-500.0, 500.0, 3))
        m = pose(rx, ry, rz, shift)  # type: ignore[arg-type]
        path = build_path_system(
            [whole_file(original, m)], BenchSource(source, m @ pose(0.0, 0.0, 0.0, (0.0, 0.0, -10.0))), options
        )
        if isinstance(path, BridgeRejected):
            rows.append({"i": i, "rejected": path.code})
            continue
        b = bridge_pipeline(path, GRID_F38).build_cache().at(1.5)
        rows.append(
            {
                "i": i,
                "pose": [rx, ry, rz, *shift],
                "rel_raw": rel_raw(a, b),
                "rel_intensity": rel_intensity(a, b),
                "swapped": bool(a.ref_R[0] * b.ref_R[0] < 0.0),
                "ref_R": b.ref_R,
            }
        )
    return rows


def section_real_bridge() -> dict[str, Any]:
    out: dict[str, Any] = {"v11": []}
    n_random = 5 if common.quick() else 40
    out["random"] = bridge_random(45.0, n_random)
    with counterfactual():
        out["random_cf"] = bridge_random(45.0, n_random)
    for tz in pick((45.0, 45.0 + EPS_DEG, 30.0, 0.0), (45.0,)):
        out["v11"].extend(bridge_table(tz))
    out["counterfactual"] = []
    with counterfactual():
        for tz in pick((45.0, 30.0, 0.0), (45.0,)):
            out["counterfactual"].extend(bridge_table(tz))
    return out


def section_alternatives() -> dict[str, Any]:
    out: dict[str, Any] = {"src_changed_since_v11": changed_since_v11()}
    model = cyl_model()

    # Bridge, COORDBRK, parser: tz = 0 from the file, through F38's path builder, and with neither.
    _, plain = build(tz_system(0.0), laser())
    variants = {
        "zmx_coordbrk_tz0": plain,
        "path_builder_identity": build(to_path(tz_system(0.0), POSES["I"])[0], laser())[1],
        "make_surface_no_coordbrk": build(bare_cylinder(), laser())[1],
    }
    rows = []
    for name, c in variants.items():
        for s in (2.7, 43.0):
            m = field_moments(c.at(s))
            rows.append(
                {
                    "variant": name,
                    "s": s,
                    "wx": m["wx"],
                    "wy": m["wy"],
                    "truth": list(model.axis_widths(s)),
                    "rel_raw_to_zmx": rel_raw(plain.at(s), c.at(s)),
                }
            )
    out["no_bridge"] = rows

    # TOROIDAL and optical power: a plain plate and an elliptical laser show the same law.
    plate = load("plate.zmx")
    n_plate = float(glass().indices(plate, plate.wavelengths_um[0])[1])
    rows = []
    for w0 in pick(((1.0, 0.02), (1.0, 0.05), (1.0, 0.1), (1.0, 0.5)), ((1.0, 0.02),)):
        _, c = build(plate, laser(w0, wl_um=plate.wavelengths_um[0]))
        for s in (5.0, 20.0, 40.0):
            f = c.at(s)
            m = field_moments(f)
            r = n_plate * 10.0 if s < 10.0 else 10.0 + 10.0 / n_plate
            d = s if s < 10.0 else s - 10.0
            px = pilot_widths(c.pilot_at(s))
            rows.append(
                {
                    "w0": list(w0),
                    "s": s,
                    "wx": m["wx"],
                    "pilot_x": px[0],
                    "wy": m["wy"],
                    "pilot_y": px[1],
                    "predicted_if_aliased": 1.0 + d / r,
                    "rep": f.representation,
                    "ref_R": f.ref_R,
                    "warn": warn_codes(c.warnings_at(s)),
                }
            )
    out["plate_elliptical"] = rows

    # The user's path and its own estimator.
    out["session_laser"] = session_rows(tz_system(0.0), laser(), pick((2.7, 10.0, 43.0), (2.7,)))

    # The grid: no tier resolves it.
    rows = []
    grids = ((256, 512), (512, 2048), (1024, 2048), (2048, 2048))
    for n_, cap in pick(grids, ((256, 512),)):
        _, c = build(tz_system(0.0), laser(), GridSpec(n=n_, preview_n=n_, n_max=cap))
        res = interior(c).entry(0)[0]
        rows.append(
            {
                "n": n_,
                "n_max": cap,
                "grid": list(c.at(43.0).u.shape),
                "s2.7": field_moments(c.at(2.7))["wx"],
                "s43": field_moments(c.at(43.0))["wx"],
                "entry_ratio": float(res.diagnostics["nyquist_ratio"]),
                "warn": warn_codes(c.warnings_at(43.0)),
            }
        )
    _, c = build(tz_system(0.0), laser(), GridSpec(), preview=True)
    rows.append(
        {
            "n": GridSpec().preview_n,
            "n_max": "preview",
            "grid": list(c.at(43.0).u.shape),
            "s2.7": field_moments(c.at(2.7))["wx"],
            "s43": field_moments(c.at(43.0))["wx"],
            "entry_ratio": float(interior(c).entry(0)[0].diagnostics["nyquist_ratio"]),
            "warn": warn_codes(c.warnings_at(43.0)),
        }
    )
    out["grids"] = rows

    # The surface model: the same lens and pop4 with a1's reference (the pilot's true curvature).
    rows = []
    for mod in pick(("ray", "hybrid", "thin"), ("ray", "thin")):
        _, c = build(tz_system(0.0), laser(), GRID_USER, surface_model=mod)
        for s in (2.7, 10.0, 43.0):
            f = c.at(s)
            m = field_moments(f)
            rows.append(
                {
                    "model": mod,
                    "s": s,
                    "wx": m["wx"],
                    "wy": m["wy"],
                    "truth": list(model.axis_widths(s)),
                    "rep": f.representation,
                }
            )
    out["surface_models"] = rows
    return out


@contextlib.contextmanager
def fit_recorder() -> Iterator[list]:
    """Record the embedded M² of every routing fit (``pipeline.fit_route``)."""
    rec: list = []
    old = pl.fit_route

    def wrapped(*args: Any, **kw: Any) -> Any:
        fit = old(*args, **kw)
        rec.append(None if fit is None else fit.m2)
        return fit

    pl.fit_route = wrapped
    try:
        yield rec
    finally:
        pl.fit_route = old


def ac_coverage() -> dict[str, Any]:
    """Which tests name a cylinder, and which of those run the wave path. A text scan of ``tests/`` only."""
    lens = re.compile(r"cyl45|45-940")
    wave = re.compile(r"WavePipeline|build_cache|wave_pipeline|section_at")
    named, run, cases = [], [], []
    for path in sorted((common.REPO / "tests").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(common.REPO).as_posix()
        if lens.search(text):
            named.append(rel)
            if wave.search(text):
                run.append(rel)
        if "anamorphic_cases" in text:
            cases.append(rel)
    constants = tomllib.loads((common.REPO / "tests/data/ac_constants.toml").read_text(encoding="utf-8"))
    scenes = (common.REPO / "tests/data/bench_scenes.py").read_text(encoding="utf-8")
    return {
        "bench_scenes_name_a_cylinder": bool(re.search(r"cyl45|45-940|TOROIDAL", scenes)),
        "bench_scene_zmx_files": sorted(set(re.findall(r'"([A-Za-z0-9_-]+\.zmx)"', scenes))),
        "bench_scene_beam_radius_type": next(str(f.type) for f in dataclasses.fields(SceneSource) if f.name == "w_mm"),
        "tests_naming_a_cylinder": named,
        "of_those_also_naming_the_wave_path": run,
        "py_files_reading_anamorphic_cases": cases,
        "anamorphic_cases": constants["operator"]["concentric"]["anamorphic_cases"],
        "tol_rms_waves_anamorphic": constants["operator"]["concentric"]["tol_rms_waves_anamorphic"],
        "ac10_tol_rel_power": constants["ac10"]["tol_rel_power"],
        "ac11_tol_rel": constants["ac11"]["tol_rel"],
    }


def section_impact() -> dict[str, Any]:
    out: dict[str, Any] = {"ac_coverage": ac_coverage()}
    model = cyl_model()

    # Rotation: the routing fit hides the air side above a threshold, not the glass.
    rows = []
    for tz in pick(
        (
            0.0,
            0.01,
            0.1,
            0.5,
            1.0,
            1.25,
            1.5,
            1.75,
            2.0,
            3.0,
            5.0,
            10.0,
            20.0,
            30.0,
            45.0,
            60.0,
            80.0,
            85.0,
            89.0,
            90.0,
        ),
        (0.0, 1.0, 2.0, 45.0),
    ):
        with fit_recorder() as fits:
            _, c = build(tz_system(tz), laser())
        inside, air = plane_row(c, 2.7, model, tz), plane_row(c, 43.0, model, tz)
        rows.append({"tz": tz, "fit_m2": fits[-1] if fits else None, "glass": inside, "air": air})
    out["tz_scan"] = rows

    # Along the axis at the user's grid: up to the focus, the jump onto the waist anchor, past the focus.
    planes = pick(
        (0.5, 2.7, 3.0, 3.5, 10.0, 20.0, 43.0, 50.0, 80.0, 90.0, 95.0, 96.0, 97.0, 100.0, 120.0, 200.0, 260.0), (43.0,)
    )
    _, c = build(tz_system(0.0), laser(), GRID_USER, s_end_mm=260.0)
    out["axis_scan"] = [plane_row(c, s, model, 0.0) for s in planes]
    out["waists"] = list(c.waist_s_mm)

    # A lens behind the cylinder: the error is what the next element receives.
    system = cylinder_plus_lens()
    planes = pick((3.0, 30.0, 52.9, 53.0, 60.0, 80.0, 100.0, 103.0, 153.0), (52.9,))
    _, c = build(system, laser(), GRID_USER)
    p0 = field_moments(c.at(-5.0))["power"]
    out["behind_lens"] = []
    for s in planes:
        row = plane_row(c, s, model, 0.0, widths=lens_behind(model, 50.0, 50.0, s))
        row["power_ratio"] = row["power"] / p0
        out["behind_lens"].append(row)

    # The default a user gets: file as it is, and the same cylinder unrotated. Then a laser with M² (GSM modes).
    default = pick((0.5, 1.5, 2.7, 3.0, 3.5, 10.0, 20.0), (10.0,))
    out["session_default_tz0"] = session_rows(tz_system(0.0), None, default)
    out["session_default_file"] = session_rows(load("cyl45.zmx"), None, (*default, 1010.0))
    out["session_m2"] = session_rows(
        tz_system(0.0),
        LaserSource(wavelength(), (1.0, 1.0), -10.0, (1.5, 1.5)),
        pick((2.7, 10.0, 43.0), (10.0,)),
    )

    # Other sources through the same cylinder.
    rows = []
    _, c = build(tz_system(0.0), PointSource(wavelength(), (0.0, 0.0), 50.0, 0.02))
    for s in pick((1.5, 2.7, 3.5, 10.0, 43.0), (10.0,)):
        f = c.at(s)
        m = field_moments(f)
        px, py = pilot_widths(c.pilot_at(s))
        rows.append(
            {
                "source": "point NA 0.02 at 50 mm",
                "s": s,
                "wx": m["wx"],
                "wy": m["wy"],
                "reference_x": px,
                "reference_y": py,
                "rep": f.representation,
                "warn": warn_codes(c.warnings_at(s)),
            }
        )
    _, c = build(tz_system(0.0), PlaneWaveSource(wavelength(), 4.0))
    for s in pick((1.5, 2.7, 10.0, 43.0), (10.0,)):
        f = c.at(s)
        m = field_moments(f)
        rows.append(
            {
                "source": "plane wave disc d = 4 mm",
                "s": s,
                "wx": m["wx"],
                "wy": m["wy"],
                "reference_x": 2.0,  # a uniform disc's 2σ radius is its radius; the flat axis keeps it
                "reference_y": None,
                "rep": f.representation,
                "warn": warn_codes(c.warnings_at(s)),
            }
        )
    out["other_sources"] = rows

    # A real cylinder (rod) lens against the ray moment. Its strong axis fails another way: see counterfactual.
    out["lens_45_940"] = rod_table(
        ((0.1, 0.32), (0.5, LIT_RADII * 0.5)), (("f38", GRID_F38), ("user", GRID_USER)), None
    )

    # Side observation, a2's map follows the reference normals, not the envelope's own curvature.
    lens = load("45-940.zmx")
    wl = wavelength()
    n = float(glass().indices(lens, wl)[1])
    rows = []
    for zw in pick((-10.0, -1.0, 0.0), (-10.0,)):
        rays = ray_moment(lens.surfaces[1].curv, 3.0, lens.surfaces[2].curv, n, wl, 0.1, zw, (2.7, 3.0, 6.0), 0.32)
        _, c = build(lens, laser(0.1, zw, wl_um=wl), GRID_USER, s_end_mm=20.0)
        for s in (2.7, 3.0, 6.0):
            rows.append(
                {"waist_s": zw, "s": s, "wy": field_moments(c.at(s))["wy"], "rays": rays[s]}
                | {"ratio": field_moments(c.at(s))["wy"] / rays[s], "rep": c.at(s).representation}
            )
    out["a2_envelope_slope"] = rows

    # Far past a rotated cylinder: the wave is right along its rotated frame, the ideal keeps the unrotated Q.
    _, c = build(load("cyl45.zmx"), LaserSource(wavelength(), (2.0, 2.0), 0.0, (1.0, 1.0)), GRID_USER, s_end_mm=1010.0)
    m_ = cyl_model(w0=2.0, waist_s=0.0)
    rows = []
    for s in pick((20.0, 200.0, 1010.0), (1010.0,)):
        f = c.at(s)
        p = c.pilot_at(s)
        mo = field_moments(f)
        ax, ay = m_.widths_on(f.frame, s, 45.0)
        ideal = moments(np.sqrt(c.ideal_at(s)), f.dx, f.dy)
        rows.append(
            {
                "s": s,
                "rep": f.representation,
                "field_ex": [float(v) for v in np.asarray(f.frame.matrix)[:3, 0]],
                "wave": [mo["wx"], mo["wy"]],
                "analytic": [ax, ay],
                "ideal_section": [ideal["wx"], ideal["wy"]],
                "pilot_angle_deg": math.degrees(p.axes_angle_rad),
            }
        )
    out["rotated_frame_ideal"] = rows
    return out


def rod_table(beams: tuple, grids: tuple, patch: Callable[[], Any] | None) -> list[dict[str, Any]]:
    """45-940 (rod, 3 mm): powered axis against the ray moment; the flat axis and the power on the way."""
    lens = load("45-940.zmx")
    wl = wavelength()
    n = float(glass().indices(lens, wl)[1])
    planes = (0.5, 1.5, 2.7, 3.0, 3.4, 3.7, 4.5, 6.0, 10.0, 20.0)
    planes = pick(planes, (2.7, 10.0))
    rows = []
    for w0, rim in pick(beams, beams[-1:]):
        rays = ray_moment(lens.surfaces[1].curv, 3.0, lens.surfaces[2].curv, n, wl, w0, -10.0, planes, rim)
        for label, grid in pick(grids, grids[:1]):
            with patch() if patch is not None else contextlib.nullcontext():
                _, c = build(lens, laser(w0, wl_um=wl), grid, s_end_mm=20.0)
                row: dict[str, Any] = {"w0": w0, "grid": label, "planes": []}
                for s in planes:
                    f = c.at(s)
                    m = field_moments(f)
                    row["planes"].append(
                        {
                            "s": s,
                            "wy": m["wy"],
                            "wx": m["wx"],
                            "rays": rays[s],
                            "ratio": m["wy"] / rays[s],
                            "power": m["power"],
                            "rep": f.representation,
                            "warn": warn_codes(c.warnings_at(s)),
                        }
                    )
            rows.append(row)
    return rows


BIT_LENSES = (
    ("LA1131.zmx", 1.0),
    ("AL100200G.zmx", 5.0),
    ("45-089.zmx", 1.0),
    ("MPD124-M01.zmx", 2.0),
    ("PS810-A.zmx", 2.0),
    ("plate_coordbrk20.zmx", 1.0),
    ("mirror_fold.zmx", 1.0),
)
GOLDEN_LENSES = ("LA1131.zmx", "AL100200G.zmx", "45-089.zmx", "MPD124-M01.zmx")


def bit_identity(name: str, w: float, grid: GridSpec, n_planes: int = 6) -> dict[str, Any]:
    """Fields and warnings of one lens with and without the counterfactual, on planes through its whole range."""
    system = load(name)
    source = laser(w, wl_um=float(system.wavelengths_um[system.primary_wl_index]))
    _, c0 = build(system, source, grid)
    hi = c0.s_range()[1]
    planes = [float(s) for s in np.linspace(0.0, hi, n_planes + 1)[1:]]
    with counterfactual():
        _, c1 = build(system, source, grid)
        after = {s: (c1.at(s), c1.warnings_at(s)) for s in planes}
    same, worst = True, 0.0
    for s in planes:
        a, (b, warn) = c0.at(s), after[s]
        bits = (
            a.u.shape == b.u.shape
            and a.dx == b.dx
            and a.dy == b.dy
            and a.representation == b.representation
            and a.ref_R == b.ref_R
            and np.array_equal(a.u, b.u)
            and c0.warnings_at(s) == warn
        )
        same &= bits
        if a.u.shape == b.u.shape and not bits:
            worst = max(worst, rel_raw(a, b))
    return {"lens": name, "w0": w, "planes": planes, "bit_identical": bool(same), "worst_rel": worst}


def section_counterfactual() -> dict[str, Any]:
    model = cyl_model()
    out: dict[str, Any] = {}

    # Before and after on one plane: the patch leaves nothing behind.
    _, before = build(tz_system(0.0), laser())
    u_before = np.asarray(before.at(2.7).u).copy()
    with counterfactual():
        _, c = build(tz_system(0.0), laser())
        patched_w = field_moments(c.at(2.7))["wx"]
    _, again = build(tz_system(0.0), laser())
    out["patch_leaves_nothing"] = {
        "v11_again_bit_identical": bool(np.array_equal(u_before, np.asarray(again.at(2.7).u))),
        "wx_patched": patched_w,
        "wx_v11": field_moments(before.at(2.7))["wx"],
    }

    # The tz grid, F38's grid and the user's.
    rows = []
    tzs = pick((0.0, 1.0, 2.0, 30.0, 45.0 - EPS_DEG, 45.0, 45.0 + EPS_DEG, 60.0, 90.0), (0.0, 45.0))
    planes = pick((0.5, 1.5, 2.7, 3.0, 3.5, 10.0, 20.0, 43.0), (2.7, 43.0))
    for label, grid in pick((("f38", GRID_F38), ("user", GRID_USER)), (("f38", GRID_F38),)):
        for tz in tzs:
            with counterfactual():
                _, c = build(tz_system(tz), laser(), grid)
                rows.extend({"grid": label, "tz": tz} | plane_row(c, s, model, tz) for s in planes)
    out["tz_rows"] = rows

    # The flip: the same fields either side of 45°.
    pairs = []
    if not common.quick():
        with counterfactual():
            _, lo = build(tz_system(45.0 - EPS_DEG), laser())
            _, hi = build(tz_system(45.0 + EPS_DEG), laser())
            for s in (1.5, 2.7):
                a, b = lo.at(s), hi.at(s)
                pairs.append({"s": s, "rel_raw": rel_raw(a, b), "ref_R_lo": a.ref_R, "ref_R_hi": b.ref_R})
    out["flip_pairs"] = pairs

    # The rigid pose.
    with counterfactual():
        out["poses"] = pose_table(45.0)

    # The axis at the user's grid, up to and past the focus, and the lens behind the cylinder.
    planes = pick((3.5, 10.0, 20.0, 43.0, 50.0, 80.0, 90.0, 95.0, 96.0, 97.0, 100.0, 120.0, 200.0, 260.0), (43.0,))
    with counterfactual():
        _, c = build(tz_system(0.0), laser(), GRID_USER, s_end_mm=260.0)
        out["axis_scan"] = [plane_row(c, s, model, 0.0) for s in planes]
    planes = pick((3.0, 30.0, 52.9, 53.0, 60.0, 80.0, 100.0, 103.0, 153.0), (52.9,))
    with counterfactual():
        _, c = build(cylinder_plus_lens(), laser(), GRID_USER)
        p0 = field_moments(c.at(-5.0))["power"]
        out["behind_lens"] = []
        for s in planes:
            row = plane_row(c, s, model, 0.0, widths=lens_behind(model, 50.0, 50.0, s))
            row["power_ratio"] = row["power"] / p0
            out["behind_lens"].append(row)

    # The user's path: the default a lens opens with, and a laser with M² (GSM modes).
    with counterfactual():
        out["session_default_tz0"] = session_rows(tz_system(0.0), None, pick((2.7, 10.0, 20.0), (10.0,)))
        out["session_m2"] = session_rows(
            tz_system(0.0),
            LaserSource(wavelength(), (1.0, 1.0), -10.0, (1.5, 1.5)),
            pick((2.7, 10.0, 43.0), (10.0,)),
        )

    # The elliptical beam on a plate.
    plate = load("plate.zmx")
    rows = []
    with counterfactual():
        _, c = build(plate, laser((1.0, 0.02), wl_um=plate.wavelengths_um[0]))
        for s in (5.0, 20.0, 40.0):
            m = field_moments(c.at(s))
            rows.append({"s": s, "wx": m["wx"], "pilot_x": pilot_widths(c.pilot_at(s))[0]})
    out["plate_elliptical"] = rows

    # Everything else keeps its bits (the four golden lenses on the user's grid too; the golden test is p0-golden's).
    rows = [bit_identity(name, w, GRID_F38) for name, w in pick(BIT_LENSES, BIT_LENSES[:1])]
    rows += [
        {"grid": "user"} | bit_identity(name, w, GRID_USER)
        for name, w in pick(tuple(x for x in BIT_LENSES if x[0] in GOLDEN_LENSES), BIT_LENSES[:1])
    ]
    out["bit_identity"] = rows

    # The rod lens: the reference alone does not cure its strong axis, a route change does in the glass only.
    beams = ((0.5, LIT_RADII * 0.5),)
    grids = (("f38", GRID_F38), ("user", GRID_USER))
    out["lens_45_940_cf1"] = rod_table(beams, grids, lambda: counterfactual())
    out["lens_45_940_cf2"] = rod_table(beams, grids, lambda: counterfactual(route_too=True))
    return out


def run_ac_under_cf() -> dict[str, Any]:
    """The physics AC, decision and wave unit suites with CF1 installed, in a subprocess pytest (its own slot).
    Failures, if any, run once more without the patch, so that each one is attributed. A marker file proves the patch
    was called."""
    with tempfile.TemporaryDirectory() as tmp:
        marker = Path(tmp) / "cf_called"
        env = dict(os.environ)
        env["OPTRAY_E1I_CF"] = "1"
        env["OPTRAY_E1I_CF_LOG"] = str(marker)
        env["PYTHONPATH"] = os.pathsep.join([str(common.BENCH_P0), env.get("PYTHONPATH", "")])
        cmd = [sys.executable, "-m", "pytest", *AC_SUITE, "-n", "1", "-q", "--no-header", "-p", "e1_i_cyl45"]
        start = time.monotonic()
        done = subprocess.run(
            cmd, cwd=common.REPO, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        called = marker.exists()
    tail = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else done.stderr[-400:]
    count = {k: int(m.group(1)) if (m := re.search(rf"(\d+) {k}", tail)) else 0 for k in ("passed", "failed", "error")}
    failed = re.findall(r"^(?:FAILED|ERROR) (\S+)", done.stdout, flags=re.M)
    baseline: list[str] = []
    if failed:
        again = subprocess.run(
            [sys.executable, "-m", "pytest", *failed, "-n", "1", "-q", "--no-header"],
            cwd=common.REPO,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        baseline = re.findall(r"^(?:FAILED|ERROR) (\S+)", again.stdout, flags=re.M)
    return {
        "suite": list(AC_SUITE),
        "summary": tail,
        "returncode": done.returncode,
        "cf_was_called": called,
        **count,
        "failed_names": failed,
        "failed_also_without_cf": baseline,
        "wall_s": time.monotonic() - start,
    }


# ---- result --------------------------------------------------------------------------------------------------------


def worst(rows: list[dict[str, Any]], key: str = "err") -> float:
    return max(float(r[key]) for r in rows)


def _max_ratio_err(rows: list[dict[str, Any]], planes: tuple[float, ...] | None = None) -> float:
    return max(abs(float(p["ratio"]) - 1.0) for r in rows for p in r["planes"] if planes is None or p["s"] in planes)


def _row(rows: list[dict[str, Any]], **match: Any) -> dict[str, Any]:
    return next(r for r in rows if all(r.get(k) == v for k, v in match.items()))


def summarize(sec: dict[str, Any], ac: dict[str, Any] | None) -> dict[str, Any]:
    """The numbers the criteria and the Korean notes quote, all from the sections' measured rows."""
    rep, chain, alt, imp, cf = (sec[k] for k in ("reproduce", "chain", "alternatives", "impact", "counterfactual"))
    bridge = sec["real_bridge"]
    v: dict[str, Any] = {}
    row_tz0 = _row(rep["tz_rows"], tz=0.0, s=2.7)
    v["tz0_wx"], v["tz0_ax"] = row_tz0["wx"], row_tz0["ax"]
    row_45 = _row(rep["tz_rows"], tz=45.0, s=2.7)
    v["tz45_wx"], v["tz45_wy"], v["tz45_ax"] = row_45["wx"], row_45["wy"], row_45["ax"]
    pairs_45 = [p for p in rep["tz_pairs"] if p["around"] == "45"]
    pairs_30 = [p for p in rep["tz_pairs"] if p["around"] == "30"]
    v["flip_rel"] = max((p["rel_raw"] for p in pairs_45), default=math.nan)
    v["flip_rel_I"] = max((p["rel_intensity"] for p in pairs_45), default=math.nan)
    v["flip_ref"] = (pairs_45[0]["ref_R_lo"], pairs_45[0]["ref_R_hi"]) if pairs_45 else None
    v["flip_30_rel"] = max((p["rel_raw"] for p in pairs_30), default=math.nan)
    flip_30 = any(p["ref_R_lo"][0] * p["ref_R_hi"][0] < 0.0 for p in pairs_30)
    v["flip_30_swapped"] = flip_30
    v["flip_swapped"] = any(p["ref_R_lo"][0] * p["ref_R_hi"][0] < 0.0 for p in pairs_45)
    rigid = [p for r in rep["poses"] for p in r["planes"]]
    in_glass = [p for p in rigid if p["s"] < 3.0]
    v["pose_rel_raw"] = max((p["rel_raw"] for p in in_glass if p["rel_raw"] == p["rel_raw"]), default=math.nan)
    v["pose_rel_I"] = max(p["rel_intensity"] for p in in_glass)
    v["pose_air_rel"] = max(
        (p["rel_raw"] for p in rigid if p["s"] >= 3.0 and p["rel_raw"] == p["rel_raw"]), default=0.0
    )
    gen = _row(rep["poses"], pose="gen")
    v["pose_flip"] = (gen["entry_ref_R"], gen["entry_ref_R_posed"], gen["a_minus_d"], gen["a_minus_d_posed"])
    v["pose_frame_err"] = max(r["frame_err_mm"] for r in rep["poses"])
    v["pose_tz0_rel"] = max(
        (p["rel_raw"] for r in rep["poses_tz0"] for p in r["planes"] if p["rel_raw"] == p["rel_raw"]), default=0.0
    )

    v["pilot_err"] = max(r["pilot_vs_analytic_rel"] for r in chain["pilot"])
    v["frame_err"] = max(r["frame_err"] for r in chain["pilot"])
    links = chain["links"]
    v["entry_err"] = max(r["entry_err"] for r in links)
    v["entry_rms"] = max(r["entry_rms_waves"] for r in links)
    v["entry_ratio"] = links[0]["nyquist_ratio"]
    v["entry_needed"] = links[0]["n_needed_per_axis"]
    v["entry_ref"] = links[0]["entry_ref_R"]
    v["true_radius"] = links[0]["true_radius_flat"]
    v["zr_flat"] = links[0]["pilot_zR"][0]
    v["direct_err"] = max(p["a2_direct_err"] for r in links for p in r["planes"])
    v["hop_legs"] = sorted({leg for r in links for p in r["planes"] for leg in p["hop_legs"]})
    hop0 = _row(links, tz=0.0)["planes"][-1]
    v["hop_scale"], v["hop_pitch"] = hop0["hop_scale_predicted"], hop0["hop_dx_over_entry"]
    v["hop_px"] = (hop0["entry_wx_px"], hop0["hop_wx_px"])
    v["inside_region"] = all(p["plane_inside_asm_region"] for p in _row(links, tz=0.0)["planes"])

    strong = [r for r in chain["waist_scan"] if r["waist_s"] in (-1.0, -2.0, -5.0, -10.0, -20.0, -50.0)]
    v["law_worst"] = max(abs(r[k]["ratio_to_pred"] - 1.0) for r in strong for k in ("s2.7", "s43"))
    v["law_rows"] = len(strong)
    v["planted_worst"] = max(abs(r["wx"] / r["predicted"] - 1.0) for r in chain["planted"])
    sweep = chain["concentric_sweep"]
    resolved = [r for r in sweep if r["nyquist_ratio"] <= 1.0]
    v["sweep_coarse"] = sweep[0]["wx"]
    v["sweep_coarse_scale"] = sweep[0]["scale"]
    v["sweep_fine"] = resolved[0]["wx"] if resolved else math.nan
    v["sweep_fine_nx"] = resolved[0]["nx"] if resolved else None
    v["sweep_true"] = chain["concentric_true_radius"]["wx"]
    flips = [r for r in chain["flip"] if abs(r["theta_deg"] - 45.0) < 1e-6]
    v["flip_angles"] = [r["axes_angle_deg"] for r in flips]

    v["src_changed"] = alt["src_changed_since_v11"]
    nb = alt["no_bridge"]
    v["no_bridge_wx"] = {r["variant"]: r["wx"] for r in nb if r["s"] == 2.7}
    v["no_bridge_spread"] = max(abs(r["wx"] - _row(nb, variant="zmx_coordbrk_tz0", s=r["s"])["wx"]) for r in nb)
    plate = [r for r in alt["plate_elliptical"] if r["w0"] == [1.0, 0.02]]
    v["plate_law"] = max(abs(r["wx"] / r["predicted_if_aliased"] - 1.0) for r in plate)
    v["plate_rows"] = {r["s"]: r["wx"] for r in plate}
    sess = alt["session_laser"]
    v["session"] = {r["s"]: r["wave"][0] for r in sess}
    v["session_ideal"] = {r["s"]: r["ideal"][0] for r in sess}
    v["session_estimator"] = max(abs(r["own_moments"][0] / r["wave"][0] - 1.0) for r in sess)
    v["grids"] = [(r["n"], r["n_max"], r["s2.7"], r["s43"]) for r in alt["grids"]]
    thin = [r for r in alt["surface_models"] if r["model"] == "thin"]
    v["thin_err"] = max(abs(r["wx"] / r["truth"][0] - 1.0) for r in thin)
    ray = [r for r in alt["surface_models"] if r["model"] == "ray"]
    v["ray_err"] = max(abs(r["wx"] / r["truth"][0] - 1.0) for r in ray)

    v["coverage"] = imp["ac_coverage"]
    scan = imp["tz_scan"]
    v["tz_air"] = {r["tz"]: r["air"]["wx"] for r in scan}
    v["tz_m2"] = {r["tz"]: r["fit_m2"] for r in scan}
    below = [r["tz"] for r in scan if r["tz"] <= 45.0 and r["fit_m2"] <= 2.0]
    above = [r["tz"] for r in scan if r["tz"] <= 45.0 and r["fit_m2"] > 2.0]
    v["tz_last_defect"], v["tz_first_masked"] = max(below), min(above)
    v["tz_glass_worst"] = max(r["glass"]["err"] for r in scan)
    v["tz_air_worst"] = max(r["air"]["err"] for r in scan)
    axis = imp["axis_scan"]
    v["axis"] = {r["s"]: (r["wx"], r["ax"]) for r in axis}
    v["axis_worst"] = worst(axis)
    v["axis_rms"] = max(float(r["rms_waves"]) for r in axis if r["s"] <= 43.0)
    v["axis_warn"] = _row(axis, s=43.0)["warn"]
    beh = imp["behind_lens"]
    v["behind"] = {r["s"]: (r["wx"], r["ax"], r["power_ratio"]) for r in beh}
    v["behind_power"] = max(abs(r["power_ratio"] - 1.0) for r in beh)
    v["default_tz0"] = {r["s"]: (r["wave"][0], r["ideal"][0]) for r in imp["session_default_tz0"]}
    v["default_tz0_w0"] = imp["session_default_tz0"][0]["w0"]
    v["default_file"] = {r["s"]: (r["wave"], r["ideal"]) for r in imp["session_default_file"]}
    v["m2"] = {r["s"]: (r["wave"][0], r["ideal"][0]) for r in imp["session_m2"]}
    point = [r for r in imp["other_sources"] if r["source"].startswith("point")]
    v["point_err"] = max(abs(r["wx"] / r["reference_x"] - 1.0) for r in point)
    disc = [r for r in imp["other_sources"] if r["source"].startswith("plane")]
    v["disc"] = {r["s"]: r["wx"] for r in disc}
    rod = imp["lens_45_940"]
    rod_user = _row(rod, w0=0.5, grid="user")
    v["rod"] = {p["s"]: (p["wy"], p["rays"]) for p in rod_user["planes"]}
    v["rod_worst"] = _max_ratio_err([rod_user])
    v["rod_warn"] = sorted({w for p in rod_user["planes"] for w in p["warn"]})
    small = _row(rod, w0=0.1, grid="user")["planes"]
    v["rod_small"] = max(abs(p["ratio"] - 1.0) for p in small if p["s"] != 3.7)  # diffraction rules that focus plane
    slope = imp["a2_envelope_slope"]
    v["slope"] = {(r["waist_s"], r["s"]): r["ratio"] for r in slope}
    far = imp["rotated_frame_ideal"][-1]
    v["far"] = (far["s"], far["wave"], far["analytic"], far["ideal_section"], far["pilot_angle_deg"], far["field_ex"])

    glass_planes = [(r, p) for r in bridge["v11"] if "planes" in r for p in r["planes"] if p["s"] < 3.0]
    air_planes = [(r, p) for r in bridge["v11"] if "planes" in r for p in r["planes"] if p["s"] >= 3.0]
    v["bridge_rejected"] = [r["pose"] for r in bridge["v11"] + bridge["counterfactual"] if "rejected" in r]
    v["bridge_tz45_glass"] = max(p["rel_raw"] for r, p in glass_planes if r["tz"] in (45.0, 45.0 + EPS_DEG))
    v["bridge_swap_poses"] = sorted(
        {r["pose"] for r, p in glass_planes if r["tz"] == 45.0 and p["ref_R"][0] * p["ref_R_bridge"][0] < 0.0}
    )
    v["bridge_tz0"] = max(p["rel_raw"] for r, p in glass_planes + air_planes if r["tz"] == 0.0)
    v["bridge_tz30"] = max(p["rel_raw"] for r, p in glass_planes if r["tz"] == 30.0)
    v["bridge_cf"] = max(
        p["rel_raw"]
        for r in bridge["counterfactual"]
        if "planes" in r
        for p in r["planes"]
        if p["rel_raw"] == p["rel_raw"]
    )
    kept = [r for r in bridge["random"] if "rel_raw" in r]
    v["bridge_random"] = {
        "n": len(kept),
        "rejected": len(bridge["random"]) - len(kept),
        "swapped": sum(r["swapped"] for r in kept),
        "worst": max(r["rel_raw"] for r in kept),
        "cf_worst": max(r["rel_raw"] for r in bridge["random_cf"] if "rel_raw" in r),
    }
    v["bridge_cf_nan"] = sum(
        p["rel_raw"] != p["rel_raw"] for r in bridge["counterfactual"] if "planes" in r for p in r["planes"]
    )
    v["waist_user"] = [(r["w0"], r["waist_s"], r["zR_over_z"], r["err_flat_s43"]) for r in chain["waist_scan_user"]]
    v["cf_clean"] = cf["patch_leaves_nothing"]["v11_again_bit_identical"]
    rows = cf["tz_rows"]
    v["cf_err"] = worst(rows)
    v["cf_rms"] = max(float(r["rms_waves"]) for r in rows)
    v["cf_rel_I"] = max(float(r["rel_I"]) for r in rows)
    v["cf_user_err"] = (
        worst([r for r in rows if r["grid"] == "user"], "err") if any(r["grid"] == "user" for r in rows) else math.nan
    )
    v["cf_warn"] = sorted({w for r in rows if r["tz"] == 0.0 for w in r["warn"]})
    v["cf_flip"] = max((p["rel_raw"] for p in cf["flip_pairs"]), default=math.nan)
    v["cf_pose"] = max(p["rel_raw"] for r in cf["poses"] for p in r["planes"] if p["rel_raw"] == p["rel_raw"])
    v["cf_pose_nan"] = sum(p["rel_raw"] != p["rel_raw"] for r in cf["poses"] for p in r["planes"])
    v["cf_pose_I"] = max(p["rel_intensity"] for r in cf["poses"] for p in r["planes"])
    axis_cf = cf["axis_scan"]
    v["cf_axis"] = {r["s"]: (r["wx"], r["ax"]) for r in axis_cf}
    v["cf_axis_flat"] = max(abs(r["wx"] / r["ax"] - 1.0) for r in axis_cf)
    v["cf_axis_worst"] = worst(axis_cf)
    v["cf_axis_warn"] = sorted({w for r in axis_cf for w in r["warn"]})
    beh_cf = cf["behind_lens"]
    v["cf_behind"] = {r["s"]: (r["wx"], r["wy"], r["ax"], r["ay"], r["power_ratio"]) for r in beh_cf}
    v["cf_behind_power"] = max(abs(r["power_ratio"] - 1.0) for r in beh_cf)
    v["cf_behind_flat"] = max(abs(r["wx"] / r["ax"] - 1.0) for r in beh_cf)
    v["cf_behind_worst"] = worst(beh_cf)
    v["cf_plate"] = max(abs(r["wx"] / r["pilot_x"] - 1.0) for r in cf["plate_elliptical"])
    v["cf_default"] = {r["s"]: (r["wave"][0], r["ideal"][0]) for r in cf["session_default_tz0"]}
    v["cf_m2"] = {r["s"]: (r["wave"][0], r["ideal"][0]) for r in cf["session_m2"]}
    v["cf_bits"] = all(r["bit_identical"] for r in cf["bit_identity"])
    v["cf_bit_lenses"] = sorted({r["lens"].removesuffix(".zmx") for r in cf["bit_identity"]})
    rod1, rod2 = cf["lens_45_940_cf1"], cf["lens_45_940_cf2"]
    v["rod_cf1"] = {p["s"]: p["ratio"] for p in _row(rod1, grid="user")["planes"]}
    v["rod_cf2"] = {p["s"]: p["ratio"] for p in _row(rod2, grid="user")["planes"]}
    v["rod_cf2_glass"] = max(abs(p["ratio"] - 1.0) for p in _row(rod2, grid="user")["planes"] if p["s"] <= 3.0)
    v["rod_cf2_air"] = max(abs(p["ratio"] - 1.0) for p in _row(rod2, grid="user")["planes"] if p["s"] > 3.0)
    v["ac"] = ac
    return v


def build_criteria(v: dict[str, Any]) -> list[common.Criterion]:
    c = common.Criterion
    cov = v["coverage"]
    ac = v["ac"]
    out = [
        c("F38 재현: tz = 0, s = 2.7 평평한 축 폭 − 1.178", v["tz0_wx"] - 1.178, 0.002, "abs<=", "F38 값과 비교", "mm"),
        c("F38 재현: tz = 45 ± 1e-10°에서 기준 반경이 x, y로 뒤바뀜", v["flip_swapped"], True, "=="),
        c("F38 재현: 강체 포즈 저장 배열 rel L2 − 1.40", v["pose_rel_raw"] - 1.40, 0.05, "abs<=", "유리 안, pose gen"),
        c("대조: tz = 30 ± 1e-10°는 뒤바뀌지 않음", not v["flip_30_swapped"], True, "=="),
        c("v1.1 결함 아님", False, True, "==", note="계획의 합격 조건. 아래 근거로 v1.1 결함이므로 불합격"),
        c(
            "평평한 축 폭 오차, 평면 기준 최악 (v1.1)",
            v["axis_worst"],
            cov["ac11_tol_rel"],
            "<=",
            "cyl45 tz = 0",
            note="AC-11 ±2 %를 참고 한도로 적용",
        ),
        c(
            "빔 전력 보존, 원통 뒤 렌즈 (v1.1)",
            v["behind_power"],
            cov["ac10_tol_rel_power"],
            "<=",
            "cylinder + f 50",
            note="AC-10 ±1 %를 참고 한도로 적용",
        ),
        c(
            "[operator.concentric] 위상 RMS (v1.1)",
            v["axis_rms"],
            cov["tol_rms_waves_anamorphic"],
            "<=",
            "cyl45 tz = 0, s ≤ 43",
            "waves",
            "허용치에 cyl45.zmx가 이름으로 있으나 이를 실행하는 시험이 없음",
        ),
        c(
            "45-940 강한 축 폭 / 광선 2차 모멘트 − 1 (v1.1)",
            v["rod_worst"],
            cov["ac11_tol_rel"],
            "<=",
            "w0 0.5, 기본 격자",
        ),
        c("원인 사슬: pilot vs 해석해", v["pilot_err"], CHAIN_LIMIT, "<=", note="실험 내부 기준"),
        c("원인 사슬: a2 입구 평면 폭 vs 해석해", v["entry_err"], CHAIN_LIMIT, "<=", note="실험 내부 기준"),
        c(
            "원인 사슬: a2 입구 평면 위상 RMS vs 해석해",
            v["entry_rms"],
            cov["tol_rms_waves_anamorphic"],
            "<=",
            unit="waves",
        ),
        c("원인 사슬: a2로 평면까지 직접 간 폭 vs 해석해", v["direct_err"], CHAIN_LIMIT, "<=", note="실험 내부 기준"),
        c(
            "계수 법칙 폭 = 1 + d/R",
            v["law_worst"],
            LAW_LIMIT,
            "<=",
            "허리 −1 … −50 mm, s = 2.7, 43",
            note="실험 내부 기준",
        ),
        c("심은 반경의 계수 법칙", v["planted_worst"], LAW_LIMIT, "<=", note="실험 내부 기준"),
        c(
            "동심 전달 단독, 잔차 해상 시 폭 vs 1",
            abs(v["sweep_fine"] - 1.0),
            CHAIN_LIMIT,
            "<=",
            f"nx {v['sweep_fine_nx']}",
        ),
        c("브리지·COORDBRK·파서 없이 같은 폭 (차이)", v["no_bridge_spread"], 1e-6, "<=", unit="mm"),
        c(
            "실제 브리지: tz = 0, 어느 포즈든 파일과 rel L2",
            v["bridge_tz0"],
            1e-6,
            "<=",
            "proto.bridge, 뒤바뀔 경계가 없는 경우",
            note="계획 상태 B′ 기준값",
        ),
        c(
            "실제 브리지: tz = 45 유리 안 rel L2, 고정 네 포즈 (v1.1)",
            v["bridge_tz45_glass"],
            1e-6,
            "<=",
            "proto.bridge, tz = 45, 45 + 1e-10",
            note=f"뒤바뀐 포즈: {', '.join(v['bridge_swap_poses']) or '없음'}. 무작위 포즈는 다음 행",
        ),
        c(
            "실제 브리지: 무작위 강체 포즈에서 기준이 뒤바뀐 수 (v1.1)",
            v["bridge_random"]["swapped"],
            0,
            "==",
            f"proto.bridge, tz = 45, {v['bridge_random']['n']}개, s = 1.5",
            note=f"그 rel L2 최악 {v['bridge_random']['worst']:.3g}",
        ),
        c(
            "실제 브리지: 무작위 강체 포즈 반사실 rel L2 최악",
            v["bridge_random"]["cf_worst"],
            1e-6,
            "<=",
            f"proto.bridge, tz = 45, {v['bridge_random']['n']}개, s = 1.5",
        ),
        c("실제 브리지: 반사실 rel L2 최악", v["bridge_cf"], 1e-6, "<=", "proto.bridge, tz = 45, 30, 0"),
        c("평판 + 타원 레이저에서 같은 법칙", v["plate_law"], LAW_LIMIT, "<=", "TOROIDAL 아님", note="실험 내부 기준"),
        c("반사실: 폭 오차 최악 (유리 안·공기, tz 전체)", v["cf_err"], CHAIN_LIMIT, "<=", note="실험 내부 기준"),
        c("반사실: 위상 RMS", v["cf_rms"], cov["tol_rms_waves_anamorphic"], "<=", "cyl45 tz 전체", "waves"),
        c("반사실: tz = 45 ± 1e-10° rel L2", v["cf_flip"], 1e-6, "<=", note="v1.1은 위 F38 재현 값"),
        c("반사실: 강체 포즈 rel L2", v["cf_pose"], 1e-6, "<=", note="계획 상태 B′ 기준값"),
        c("반사실: 다른 렌즈 bit 동일", v["cf_bits"], True, "==", ", ".join(v["cf_bit_lenses"])),
    ]
    if ac is None:
        out.append(c("반사실: 물리 AC·wave 단위 시험 실패 수", "미측정", 0, "==", note="--ac-under-cf로 측정"))
    else:
        new_failures = [n for n in ac["failed_names"] if n not in ac["failed_also_without_cf"]]
        out.append(c("반사실: 물리 AC·wave 단위 시험 새 실패 수", len(new_failures), 0, "==", ac["summary"]))
        out.append(c("반사실 패치가 그 실행에서 실제로 호출됨", ac["cf_was_called"], True, "=="))
    return out


def build_controls(sec: dict[str, Any], v: dict[str, Any]) -> list[dict[str, Any]]:
    chain, cf = sec["chain"], sec["counterfactual"]
    gauss = _moment_control()
    la = _la1131_control()
    n_check = _ray_control()
    return [
        {
            "name": "2차 모멘트: 알려진 Gaussian w = 1, 그리고 간격에 심은 +10 %",
            "expected": "1.0000 / 1.1000",
            "observed": f"{gauss[0]:.6f} / {gauss[1]:.6f}",
            "ok": abs(gauss[0] - 1.0) < 1e-4 and abs(gauss[1] - 1.1) < 1e-4,
        },
        {
            "name": "같은 추정기가 구면 렌즈에서는 오차를 보고하지 않음 (LA1131, 초점 전)",
            "expected": "폭 / pilot − 1 ≤ 2e-3 (거짓 경보 없음)",
            "observed": f"{la:.2e}",
            "ok": la <= 2e-3,
        },
        {
            "name": "뒤바뀜 대조: tz = 30 ± 1e-10°",
            "expected": "기준 반경 그대로, rel L2 작음 (45°만 뒤바뀜)",
            "observed": f"뒤바뀜 {v['flip_30_swapped']}, rel L2 {v['flip_30_rel']:.2e} (45°: {v['flip_rel']:.2f})",
            "ok": not v["flip_30_swapped"] and v["flip_30_rel"] < 1e-3 < v["flip_rel"],
        },
        {
            "name": "심은 기준 반경 (5·n, 20·n mm): 폭이 법칙대로 바뀜",
            "expected": "폭 = 1 + 2.7/R, R이 틀리면 틀린 만큼",
            "observed": "; ".join(
                f"R {r['planted_rx']:.2f}: {r['wx']:.4f} vs {r['predicted']:.4f}" for r in chain["planted"]
            ),
            "ok": v["planted_worst"] <= LAW_LIMIT,
        },
        {
            "name": "동심 전달 단독: 잔차가 낮은 해상도면 틀리고, 해상되거나 참 반경이면 맞음",
            "expected": f"거친 격자 ≈ {v['sweep_coarse_scale']:.3f}, 고운 격자·참 반경 ≈ 1",
            "observed": (
                f"{v['sweep_coarse']:.4f} / nx {v['sweep_fine_nx']}: {v['sweep_fine']:.4f} / 참 반경: "
                f"{v['sweep_true']:.4f}"
            ),
            "ok": abs(v["sweep_coarse"] / v["sweep_coarse_scale"] - 1.0) < LAW_LIMIT
            and abs(v["sweep_fine"] - 1.0) <= CHAIN_LIMIT
            and abs(v["sweep_true"] - 1.0) <= CHAIN_LIMIT,
        },
        {
            "name": "광선 2차 모멘트: 약한 원통에서 해석해와 일치, 심은 굴절률 오차 n + 0.05는 드러남",
            "expected": "일치 ≤ 2e-3, 심은 오차 > 2e-3",
            "observed": f"{n_check[0]:.2e} / {n_check[1]:.2e}",
            "ok": n_check[0] <= 2e-3 < n_check[1],
        },
        {
            "name": "반사실 패치를 벗기면 v1.1 값으로 bit 단위 복귀",
            "expected": "True",
            "observed": str(cf["patch_leaves_nothing"]["v11_again_bit_identical"]),
            "ok": bool(cf["patch_leaves_nothing"]["v11_again_bit_identical"]),
        },
    ]


def _moment_control() -> tuple[float, float]:
    x = (np.arange(1024) - 512) * (8.0 / 1024)
    u = np.exp(-(x[None, :] ** 2 + x[:, None] ** 2))
    d = 8.0 / 1024
    return moments(u, d, d)["wx"], moments(u, 1.1 * d, d)["wx"]


def _la1131_control() -> float:
    system = load("LA1131.zmx")
    source = laser(1.0, wl_um=float(system.wavelengths_um[system.primary_wl_index]))
    _, c = build(system, source)
    worst_rel = 0.0
    for s in (1.0, 3.0, 10.0, 20.0, 30.0):
        m = field_moments(c.at(s))
        px, py = pilot_widths(c.pilot_at(s))
        worst_rel = max(worst_rel, abs(m["wx"] / px - 1.0), abs(m["wy"] / py - 1.0))
    return worst_rel


def _ray_control() -> tuple[float, float]:
    model = cyl_model()
    planes = (1.5, 2.7, 10.0, 43.0)
    good = ray_moment(model.curv, 3.0, 0.0, model.n, model.wl_um, 1.0, -10.0, planes, LIT_RADII)
    bad = ray_moment(model.curv, 3.0, 0.0, model.n + 0.05, model.wl_um, 1.0, -10.0, planes, LIT_RADII)
    truth = {s: model.axis_widths(s)[1] for s in planes}
    # the fan is cut at the lit radius: compare the shrink relative to the same fan on an aberration-free plane
    norm = (
        ray_moment(model.curv, 3.0, 0.0, model.n, model.wl_um, 1.0, -10.0, (0.0,), LIT_RADII)[0.0]
        / model.axis_widths(0.0)[1]
    )
    return (
        max(abs(good[s] / (truth[s] * norm) - 1.0) for s in planes),
        max(abs(bad[s] / (truth[s] * norm) - 1.0) for s in planes),
    )


def fmt_ratio_map(rows: dict[float, float]) -> str:
    return ", ".join(f"s {s:g}: ×{r:.2f}" for s, r in rows.items())


def _yes(flag: bool) -> str:
    return "예" if flag else "아니오"


def _ac_line(ac: dict[str, Any] | None) -> str:
    if ac is None:
        return "물리 AC·wave 단위 시험은 아직 반사실 아래서 돌리지 않음 (--ac-under-cf)."
    new = [name for name in ac["failed_names"] if name not in ac["failed_also_without_cf"]]
    names = f" 새 실패: {new}." if new else ""
    return (
        f"같은 패치로 {', '.join(ac['suite'])}를 돌린 결과는 {ac['summary']}이다 (패치 호출 확인 "
        f"{_yes(ac['cf_was_called'])}, 실패 {len(ac['failed_names'])}건 중 패치 없이도 실패 "
        f"{len(ac['failed_also_without_cf'])}건).{names}"
    )


def notes_ko(v: dict[str, Any]) -> list[str]:
    a, ax = v["axis"], v["cf_axis"]
    beh = v["behind"]
    t = v["tz_air"]
    cov = v["coverage"]
    d_tz0 = v["default_tz0"]
    far = v["far"]
    r_flat = v["entry_ref"][0]
    last, first = v["tz_last_defect"], v["tz_first_masked"]
    grids = [(g[0], g[1], round(g[2], 3), round(g[3], 3)) for g in v["grids"]]
    rod = {s: w / rays for s, (w, rays) in v["rod"].items()}
    lo_ref, hi_ref = v["flip_ref"]
    thresholds = ", ".join(
        f"zR/|z| {r:.0f}: {100 * e:+.1f} %" for _, _, r, e in sorted(v["waist_user"], key=lambda x: x[2])
    )
    wave_tests = cov["of_those_also_naming_the_wave_path"]
    swap_poses = ", ".join(v["bridge_swap_poses"]) if v["bridge_swap_poses"] else "없음"
    rnd = v["bridge_random"]
    ok_ratio = max(r for _, _, r, e in v["waist_user"] if abs(e) < 0.01)
    bad_ratio = min(r for _, _, r, e in v["waist_user"] if abs(e) >= 0.01)
    bridge_flip = (
        f"실제 브리지에서도 tz = 45 파일은 포즈에 따라 뒤바뀐다(무작위 강체 포즈 {rnd['n']}개 중 {rnd['swapped']}개, "
        f"rel L2 최악 {rnd['worst']:.2f})."
        if rnd["swapped"]
        else f"실제 브리지는 COORDBRK를 그대로 복사하며, 무작위 강체 포즈 {rnd['n']}개에서 뒤바뀌지 않았다"
        f"(rel L2 최악 {rnd['worst']:.1e})."
    )
    ac50 = (
        f"AC-50b와 B′는 고치지 않으면 tz = 45 cyl45의 유리 안 평면이 포즈에 따라 뒤바뀌어(무작위 포즈 {rnd['n']}개 중 "
        f"{rnd['swapped']}개, rel L2 최악 {rnd['worst']:.2f}) 1e-6을 넘으므로, 계획대로 기록과 함께 제외해야 한다."
        if rnd["swapped"]
        else f"AC-50 B′ 비교 자체는 cyl45에서 통과한다(무작위 포즈 {rnd['n']}개, rel L2 최악 "
        f"{rnd['worst']:.1e}). 그러나 "
        "파일과 브리지가 같이 틀린 값을 주어서 통과하는 것이므로, 이 동등성은 값이 맞다는 근거가 아니다."
    )
    option_c = (
        "해당 평면을 AC-50 동등성에서 기록과 함께 제외하고 README에 제한으로 적는다."
        if rnd["swapped"]
        else "측정 범위에서 AC-50 B′는 통과하므로 제외할 평면은 없고, README에 제한으로 적는다."
    )
    return [
        (
            "[결론] v1.1 결함이다. 브리지 문제가 아니다. src/는 고치지 않았고 측정은 전부 src/ 그대로다. 반사실은 이 "
            f"스크립트 안의 monkeypatch다. v1.1 태그 이후 src 변경은 {v['src_changed']}뿐이라 파동 코드는 v1.1과 "
            "같다."
        ),
        (
            "[현상] 원통 렌즈(cyl45, 허리 s = −10, w0 = 1 mm)의 빛을 모으지 않는 축은 폭이 1.000으로 변하지 않아야 "
            f"한다. tz = 0일 때 유리 안 s = 2.7에서 {v['tz0_wx']:.4f}이고, 렌즈 뒤 공기에서는 기본 격자로 s = 10 "
            f"{a[10.0][0]:.2f}, s = 43 {a[43.0][0]:.2f}, s = 95 {a[95.0][0]:.2f}까지 커진다. 초점 근처 s = 96부터는 "
            f"{a[96.0][0]:.4f}로 갑자기 맞는 값이 된다. s = 43의 경고는 {v['axis_warn']}이고, 폭이 틀렸다는 말은 "
            "없다."
        ),
        (
            "[원인 1, 근본] inverse_aim._out_reference(inverse_aim.py:281-290)는 평면이 POP in이 아니면 두 축 모두 "
            "기준 구면 반경을 R = s − s_waist로 둔다. 이 값은 그 축이 자기 Rayleigh 범위 밖일 때만 파면 반경에 "
            f"가깝다. 평평한 축은 z = {r_flat:.2f} mm, zR = {v['zr_flat']:.0f} mm인 깊은 근접장이라 참 파면 반경이 "
            f"{v['true_radius']:.3g} mm인데 {r_flat:.2f} mm를 쓴다. 그러면 저장되는 잔차에 그 반대 처프가 들어가 "
            f"화소당 위상 계단이 π를 크게 넘는다(Nyquist 비 {v['entry_ratio']:.1f}, 해상하려면 축당 약 "
            f"{v['entry_needed']} 화소, 상한은 2048). pilot.py:223-235가 이미 '근접장에서 s − s_waist는 참 반경과 "
            "멀다'고 적고 있다."
        ),
        (
            "[원인 2, 통로] Pop4._legs의 한쪽 규칙(pop4.py:1105-1109)과 _one_side_sphere(pop4.py:352-353)가 "
            "sphere_exact 필드를 검사 없이 동심 구간으로 넘긴다. pilot.asm_region_s_mm이 막으려던 '근접장 안 동심 "
            f"구간'이 이 길로 들어온다(측정: 구간 {v['hop_legs']}, 그 평면이 ASM 영역 안에 있음 "
            f"{_yes(v['inside_region'])}). 동심 전달은 격자 간격을 (R + d)/R배 키우고, 그만큼을 잔차 ASM이 되돌린다고 "
            f"가정한다. 잔차가 aliasing이면 되돌리지 못한다. 측정: s = 2.7에서 간격 비 {v['hop_pitch']:.4f}, 예측 "
            f"{v['hop_scale']:.4f}. 빔 폭은 화소로 {v['hop_px'][0]:.2f} → {v['hop_px'][1]:.2f}로 그대로라 mm 폭만 "
            "늘어난다. 이 규칙은 W5 P3b(7945127), 기준 반경 규칙은 W3(28a1788)부터 있었고 둘 다 v1.0에 들어 있다."
        ),
        (
            f"[법칙] 폭 = 1 + d/R을 허리 위치 {v['law_rows']}가지, 두 평면에서 최악 {100 * v['law_worst']:.1f} % "
            f"안에서 재현했다. 일부러 심은 반경도 같은 법칙을 따른다(최악 {100 * v['planted_worst']:.2f} %). 동심 "
            f"전달만 따로 돌리면 거친 격자에서 {v['sweep_coarse']:.3f}, 잔차가 해상되는 nx = {v['sweep_fine_nx']}에서 "
            f"{v['sweep_fine']:.4f}, 참 반경이면 256 화소로도 {v['sweep_true']:.4f}이다. 동심 전달 공식 자체는 맞다."
        ),
        (
            "[원인 3, 축 뒤바뀜] PilotState.axes_angle_rad는 (−π/4, π/4]로 접히고(wave_types.py:280-294) "
            "s_waist_mm은 그 주축 순서를 따른다. 그런데 ref_R은 프레임 x, y축 값이다(concentric.py:21-25에 '회전된 "
            "비점수차 기준은 ref_R로 표현 불가'라고 적혀 있다). 그래서 평평한 축의 반경이 tz ≤ 45°면 x로, tz > 45°면 "
            f"y로 간다. tz = 45 ± 1e-10°의 기준은 ({lo_ref[0]:.2f}, {lo_ref[1]:.2f}) ↔ ({hi_ref[0]:.2f}, "
            f"{hi_ref[1]:.2f}), 저장 배열 rel L2 {v['flip_rel']:.2f}, 세기 rel L2 {v['flip_rel_I']:.2f}. F38의 강체 "
            f"포즈는 그때의 프로토타입이 프레임을 다시 조립한 것으로, frame 오차 {v['pose_frame_err']:.1e} mm의 "
            f"반올림만 넣는다. 그 반올림이 Re(Q⁻¹) 대각 차를 {v['pose_flip'][2]:.1e} → {v['pose_flip'][3]:.1e}로 바꿔 "
            f"같은 뒤바뀜을 일으킨다(rel L2 {v['pose_rel_raw']:.2f}, F38의 1.40). tz = 0에는 뒤바뀔 경계가 없어 같은 "
            f"포즈의 rel L2가 {v['pose_tz0_rel']:.1e}이다. {bridge_flip}"
        ),
        (
            "[공기 쪽이 멀쩡해 보인 이유] 소자 뒤 라우팅 맞춤(pipeline.py:1615, 1658)은 M² > 2일 때 필드를 맞춤 "
            "구면으로 다시 기준 잡는다. 회전한 원통은 프레임 축 기준 맞춤의 잔차 때문에 M²가 올라 이 길을 탄다. tz = "
            f"{last:g}°는 M² {v['tz_m2'][last]:.2f}에서 s = 43 폭 {t[last]:.2f}, tz = {first:g}°는 M² "
            f"{v['tz_m2'][first]:.2f}에서 {t[first]:.2f}다. 렌즈를 조금 돌렸을 뿐인데 폭이 몇 배 바뀐다. 유리 안 "
            f"평면은 이 맞춤을 타지 않아 모든 tz에서 틀리고(최악 {100 * v['tz_glass_worst']:.1f} %), F38이 '유리 "
            "안'에서 발견된 이유가 이것이다."
        ),
        (
            "[배제한 대안] (1) 브리지: ZMX 그대로, 그리고 COORDBRK도 파서도 없이 make_surface로 만든 원통에서 같은 "
            f"폭(차이 {v['no_bridge_spread']:.1e} mm). 실제 벤치 브리지(proto.bridge)를 통과시켜도 tz = 0은 어느 "
            f"포즈든 파일과 같은 값, 곧 같은 오차를 준다(rel L2 {v['bridge_tz0']:.1e}). tz = 30은 "
            f"{v['bridge_tz30']:.1e}, tz = 45와 45 + 1e-10은 정해 둔 네 포즈에서 {v['bridge_tz45_glass']:.1e}(뒤바뀐 "
            f"포즈 {swap_poses}). {bridge_flip} (2) TOROIDAL과 렌즈 굴절력: 평판 + 타원 레이저 w0 (1, 0.02)에서 같은 "
            f"법칙(s = 20 폭 {v['plate_rows'][20.0]:.3f}, 최악 {100 * v['plate_law']:.1f} %). (3) pilot, 프레임, 근축 "
            f"행렬: 독립 q 해석해 대비 {v['pilot_err']:.1e}, 프레임 {v['frame_err']:.1e}. (4) a2 광선 사상: 입구 평면 "
            f"폭 오차 {v['entry_err']:.1e}, 위상 RMS {v['entry_rms']:.4f} 파장, a2로 평면까지 직접 가면 "
            f"{v['direct_err']:.1e}. (5) 추정기와 경로: Session.section_at도 같은 값이고(s = 43 "
            f"{v['session'][43.0]:.2f}, 이상값 {v['session_ideal'][43.0]:.2f}), Session의 ISO 반경과 이 스크립트의 "
            f"2차 모멘트 차이는 {v['session_estimator']:.1e}. (6) 격자: (n, 상한, s = 2.7, s = 43) = {grids}, 계층 "
            "상한 안에서 수렴하지 않는다. (7) 표면 모델: 참 곡률을 기준으로 쓰는 thin은 같은 렌즈와 같은 pop4로 "
            f"평평한 축 오차 {100 * v['thin_err']:.2f} %, ray는 {100 * v['ray_err']:.0f} %. (8) 뒤바뀜: tz = 30 ± "
            f"1e-10°는 뒤바뀌지 않고 rel L2 {v['flip_30_rel']:.1e}."
        ),
        (
            f"[영향 범위] tz = 0 원통을 기본 광원(w0 {v['default_tz0_w0'][0]:g} mm, 허리 s = 0)으로 그냥 열면 s = 10 "
            f"{d_tz0[10.0][0]:.2f} vs 이상값 {d_tz0[10.0][1]:.2f}, s = 20 {d_tz0[20.0][0]:.2f} vs "
            f"{d_tz0[20.0][1]:.2f}다. 단면 그림과 파동 vs ABCD 비교에 그대로 보인다. 기본 격자는 상한까지 "
            f"세밀해지므로 조건이 있다. 평평한 축의 zR/|z|가 {ok_ratio:.0f} 이하면 맞고 {bad_ratio:.0f} 이상이면 "
            f"틀린다(s = 43 오차: {thresholds}). M² 레이저(GSM)도 같다(s = 43 {v['m2'][43.0][0]:.2f} vs "
            f"{v['m2'][43.0][1]:.2f}). 뒤에 소자가 있으면 틀린 필드가 그 소자의 입력이 된다: 원통 + f 50 이상 "
            f"렌즈에서 렌즈 입사 s = 52.9 폭 {beh[52.9][0]:.2f}(참값 {beh[52.9][1]:.2f}), 끝 s = 153 "
            f"{beh[153.0][0]:.2f}(참값 {beh[153.0][1]:.2f}), 전력 비 s = 80 {beh[80.0][2]:.2f}, s = 103 "
            f"{beh[103.0][2]:.2f}. 평면파 원반 광원도 같다(s = 43 {v['disc'][43.0]:.2f} vs 2.00). 점 광원은 두 축 "
            f"모두 근접장 밖이라 영향 없음(최악 {100 * v['point_err']:.1f} %). 구면 렌즈, 거울, 평판과 일반 레이저는 "
            "해당 없음(아래 bit 동일). 파일 그대로의 cyl45(tz = 45)와 기본 광원은 허리가 s = 0이라 우연히 피한다(s = "
            f"2.7 {v['default_file'][2.7][0][0]:.3f} vs {v['default_file'][2.7][1][0]:.3f})."
        ),
        (
            "[형제 결함, 45-940] 실제 원통 막대 렌즈 45-940(w0 0.5, 기본 격자)은 다른 길로 틀린다. 평평한 축은 "
            f"라우팅 맞춤 덕분에 맞고, 강한 축이 틀리다. 광선 2차 모멘트 대비 비가 s = 2.7 ×{rod[2.7]:.2f}, s = 3.7 "
            f"×{rod[3.7]:.2f}, s = 20 ×{rod[20.0]:.2f}이다. 평평한 축의 큰 zR이 ASM 영역을 전 구간으로 넓혀, "
            f"aliasing된 평면 필드에 ASM을 돌리기 때문이다. 경고는 {v['rod_warn']}. 약한 빔(w0 0.1)은 초점 평면을 "
            f"빼고 최악 {100 * v['rod_small']:.1f} %다(초점 평면은 회절이 지배해 광선 모멘트로 판정하지 않음)."
        ),
        (
            "[반사실 CF1] _out_reference 한 곳만 바꿔 측정했다. 근접장 축이 있거나 pilot이 회전했으면 프레임 축의 참 "
            "반경 n/Re(Q⁻¹)_ii를 쓴다. tz 전체, 유리 안과 공기, F38 격자와 기본 격자에서 폭 오차 최악 "
            f"{100 * v['cf_err']:.3f} %, 위상 RMS 최악 {v['cf_rms']:.4f} 파장(허용 "
            f"{cov['tol_rms_waves_anamorphic']}), tz = 0 경고 {v['cf_warn']}. 뒤바뀜 사라짐: tz = 45 ± 1e-10° rel L2 "
            f"{v['cf_flip']:.1e}, F38의 강체 포즈 {v['cf_pose']:.1e}, 실제 브리지 {v['bridge_cf']:.1e}. 축 전체에서 "
            f"평평한 축 최악 {100 * v['cf_axis_flat']:.2f} %(s = 95 {ax[95.0][0]:.4f}), 뒤 렌즈 계에서 평평한 축 "
            f"{100 * v['cf_behind_flat']:.1f} %, 강한 축까지 포함 {100 * v['cf_behind_worst']:.1f} %, 전력 최악 "
            f"{100 * v['cf_behind_power']:.2f} %. 사용자 경로에서도 맞다: tz = 0 기본 광원 s = 20 "
            f"{v['cf_default'][20.0][0]:.3f} vs 이상값 {v['cf_default'][20.0][1]:.3f}, M² 레이저 s = 43 "
            f"{v['cf_m2'][43.0][0]:.3f} vs {v['cf_m2'][43.0][1]:.3f}. 실제 브리지의 무작위 포즈 {rnd['n']}개에서는 "
            f"rel L2 최악 {rnd['cf_worst']:.1e}. 다른 렌즈는 bit 동일: {', '.join(v['cf_bit_lenses'])}(F38 격자, "
            f"golden 4종은 기본 격자도). {_ac_line(v['ac'])} 다만 45-940은 CF1로 안 "
            f"고쳐진다({fmt_ratio_map({s: v['rod_cf1'][s] for s in (2.7, 3.7, 20.0)})}). 경로까지 바꾼 CF2는 유리 "
            f"안만 고친다(최악 {100 * v['rod_cf2_glass']:.1f} %). 초점 뒤는 남는다(최악 ×{1 + v['rod_cf2_air']:.2f})."
        ),
        (
            "[AC 영향] 물리 AC와 허용치는 어느 선택에서도 바꾸지 않는다. 이 결함이 AC를 실패시키지 않는 이유는 "
            "원통을 파동 경로로 돌리는 AC가 없기 때문이다. 원통을 이름에 담은 시험 파일 "
            f"{len(cov['tests_naming_a_cylinder'])}개 중 파동 경로를 함께 쓰는 것은 "
            f"{len(wave_tests)}개{f'({wave_tests})' if wave_tests else ''}이고, 나머지는 파서, 기하, pilot, 근축 "
            f"시험이다. [operator.concentric].anamorphic_cases는 {cov['anamorphic_cases']}를 적었지만 이를 읽는 "
            f"파이썬 파일이 {len(cov['py_files_reading_anamorphic_cases'])}개다. 그 허용치 "
            f"{cov['tol_rms_waves_anamorphic']} 파장을 실제 cyl45에 적용하면 v1.1은 {v['axis_rms']:.2f} 파장으로 "
            "불합격이다. 단위 시험은 두 축 모두 근접장 밖인 합성 빔을 plane 입력으로 쓴다. AC-50a(상태 A = v1.1 bit "
            f"동일)는 golden 시험으로 지키며, golden 시험은 위 스위트에 들어 있어 CF1 아래서도 통과한다. {ac50} "
            "check_wave_diff.py는 src/optray/wave 변경에 사유 파일을 요구한다."
        ),
        (
            "[사용자 결정 Q12] 선택지는 셋이다. A(권장): 근본 결함만 고친다. _out_reference 함수 하나와 재현 "
            "시험이다. 위 CF1 수치가 기대값이고, 원통 렌즈 단면과 뒤따르는 소자가 맞아지며, 다른 렌즈는 측정상 bit가 "
            "안 바뀐다. 45-940류의 강한 축은 틀린 채 남으므로 알려진 제한으로 적는다. B: A에 더해 강한 원통 렌즈 "
            "경로까지 고친다. pop4 경로 결정을 바꿔야 하고, 유리 안은 CF2로 맞는 것을 확인했지만 초점 뒤는 아직 "
            f"해법이 없어 추가 설계와 측정이 필요하다. C: 고치지 않는다. {option_c} 원통 렌즈 값은 계속 틀리고(공기 "
            "쪽 몇 배, 뒤 소자의 전력 보존 깨짐) 경고는 지금 그대로다. 어느 쪽이든 다른 P0 실험 수치에는 영향이 "
            f"없다. 벤치 장면 파일에 원통이 없고(검사 결과 원통 있음 {_yes(cov['bench_scenes_name_a_cylinder'])}), "
            f"장면의 ZMX는 {cov['bench_scene_zmx_files']}뿐이며, 빔 반경은 한 "
            f"값({cov['bench_scene_beam_radius_type']})이라 타원 빔도 없다. 계획에서 원통이 나오는 곳은 E5 sag 한 "
            "줄이고 파동을 돌리지 않는다."
        ),
        (
            f"[별개 관찰, F38과 다른 원인] (a) 회전한 원통의 먼 평면에서 파동은 맞지만(s = {far[0]:g}: 파동 "
            f"{far[1][0]:.2f}, {far[1][1]:.2f}, 해석해 {far[2][0]:.2f}, {far[2][1]:.2f}) 이상 단면은 {far[3][0]:.2f}, "
            f"{far[3][1]:.2f}로 어긋난다. 동심 구간이 프레임을 45° 돌리는데 _Segment.ideal_at(pipeline.py:601-605)은 "
            f"Q를 안 돌린 채 프레임만 바꾼다(pilot 각 {far[4]:.1f}°). (b) a2 사상은 포락선 자신의 곡률이 아니라 기준 "
            "법선을 따른다. 45-940, w0 0.1에서 출구 평면 폭이 허리 s = −10일 때 광선 대비 "
            f"×{v['slope'][(-10.0, 3.0)]:.3f}, 허리 s = 0이면 ×{v['slope'][(0.0, 3.0)]:.3f}이다."
        ),
        (
            "[미검증] LED 단면과 마스크 결상을 원통으로 돌린 경우. 둘 다 같은 WavePipeline을 "
            "쓴다(led_section.py:480-488, imager.py:1006). LED 발광점은 점 광원이라 근접장 축이 없고(점 광원 "
            "측정으로 대신), 마스크는 평면파 원반과 같은 조건이라 영향을 받을 것으로 보이지만 돌리지 않았다. 실제 "
            "약한 원통 벤더 파일(아카이브 삭제로 없음, cyl45 tz = 0이 대역)."
        ),
    ]


def checked_range() -> dict[str, Any]:
    return {
        "bridge": "F38의 경로 재구성과 proto.bridge, 강체 포즈 I, gen, ry90, rx180",
        "lens": [
            "cyl45 (tz 스캔)",
            "make_surface 원통",
            "45-940",
            "plate + 타원 레이저",
            "원통 + PARAXIAL f 50",
            *[n for n, _ in BIT_LENSES],
        ],
        "tz_deg": "0 … 90 (20점), 45 ± 1e-10, 30 ± 1e-10",
        "s_mm": "유리 안 0.5 … 2.7, 출구 3.0, 공기 3.5 … 43, 초점 근처 90 … 100, 초점 뒤 120 … 260, 뒤 소자 뒤 153",
        "waist_s_mm": "−1000 … +50 (강한 aliasing −1 … −50, 해상 −100, −1000, 표면 위 0, 수렴 +50)",
        "w0_mm": "0.02 … 2 (작음, 중간, 큼), Session 기본 2",
        "grid": "(256, 512), (512, 2048), (1024, 2048), (2048, 2048), preview 256; 동심 단독 nx 256 … 16384",
        "surface_model": ["ray", "hybrid", "thin"],
        "source": ["레이저 M² = 1", "레이저 M² = 1.5 (Session GSM)", "점 광원", "평면파 원반", "Session 기본"],
        "not_checked": ["LED 단면", "마스크 결상", "실제 약한 원통 벤더 파일"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fresh", action="store_true", help="clear this experiment's checkpoints first")
    parser.add_argument("--ac-under-cf", action="store_true", help="also run the AC and wave unit suites under CF1")
    args = parser.parse_args()
    ckpt = common.checkpoint(EXP)
    if args.fresh:
        ckpt.clear()
    sections: dict[str, Any] = {}
    with common.cpu_slots(1):
        for name, fn in (
            ("reproduce", section_reproduce),
            ("chain", section_chain),
            ("alternatives", section_alternatives),
            ("real_bridge", section_real_bridge),
            ("impact", section_impact),
            ("counterfactual", section_counterfactual),
        ):
            key = {"section": name, "rev": SECTION_REV.get(name, REV)}
            value = ckpt.get(key)
            if value is None:
                start = time.monotonic()
                value = ckpt.put(key, fn())
                print(f"{name}: {time.monotonic() - start:.1f} s", flush=True)
                wfft.clear_caches()
            sections[name] = value
    ac_key = {"section": "ac_under_cf", "rev": REV}
    ac = ckpt.get(ac_key)
    if ac is None and args.ac_under_cf:
        ac = ckpt.put(ac_key, run_ac_under_cf())
    if common.quick():  # a smoke test: the sections ran on their short lists, the quotes need the full ones
        row = _row(sections["reproduce"]["tz_rows"], tz=0.0, s=2.7)
        probe = common.Criterion("스모크: tz = 0, s = 2.7 폭 − 1.178", row["wx"] - 1.178, 0.002, "abs<=", unit="mm")
        common.write_result(EXP, "미완료", "E1i 스모크 실행: 짧은 목록만 돌림", [probe], params={"rev": REV})
        print(common.result_path(EXP))
        return
    values = summarize(sections, ac)
    with common.cpu_slots(1):
        controls = build_controls(sections, values)
    criteria = build_criteria(values)
    summary = (
        "cyl45 이상은 v1.1 결함: a2 기준 반경 R = s − s_waist가 근접장 축에서 틀려 동심 구간이 평평한 축을 1 + d/R배로 "
        f"늘린다(tz = 0, s = 2.7 {values['tz0_wx']:.3f}, s = 43 {values['axis'][43.0][0]:.2f}, 참값 1.00). "
        "브리지 무관, 수정 여부는 사용자 결정(Q12)"
    )
    common.write_detail(EXP, sections)
    common.write_result(
        EXP,
        "사용자 보고",
        summary,
        criteria,
        negative_controls=controls,
        checked_range=checked_range(),
        params={
            "grid_f38": [256, 256, 512],
            "grid_user": "GridSpec()",
            "laser": "w0 1 mm, waist s = −10 unless stated",
            "ac_under_cf": ac,
            "rev": REV,
        },
        notes_ko=notes_ko(values),
    )
    print(common.result_path(EXP))
    for item in criteria:
        print("ok  " if item.passed else "FAIL", item.name, item.value, item.op, item.limit)
    for nc in controls:
        print("ok  " if nc["ok"] else "FAIL", "NC", nc["name"], "|", nc["observed"])


if __name__ == "__main__":
    main()
